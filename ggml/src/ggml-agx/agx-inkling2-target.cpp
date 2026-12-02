#include "agx-inkling2-scratch.h"
#include "agx-inkling2-shaders-target.h"
#include "agx-inkling2-shaders-w61.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

void agx_inkling2_fill_default_hparams(agx_inkling2_hparams * hp) {
    if (!hp) return;
    *hp = agx_inkling2_hparams{};
    for (uint32_t i = 0; i < AGX_INKLING2_MAX_SLOTS; ++i) {
        hp->is_swa[i] = true;
    }
    // Physical layers 5, 11, 17, 23 are full-attention; looped slots 29, 35, 41, 47 mirror 11, 17
    const uint32_t full_slots[] = { 5, 11, 17, 23, 29, 35, 41, 47 };
    for (uint32_t s : full_slots) {
        if (s < AGX_INKLING2_MAX_SLOTS) {
            hp->is_swa[s] = false;
        }
    }
}

uint32_t agx_inkling2_tensor_wtype(const struct ggml_tensor * t, uint32_t * out_row_bytes) {
    if (!t) {
        if (out_row_bytes) *out_row_bytes = 0;
        return AGX_WTYPE_F32;
    }
    if (agx_tensor_is_repacked(t) && t->type == GGML_TYPE_Q8_0) {
        const uint32_t n_chunks = (uint32_t) ((t->ne[0] + AGX_Q8_0_CHUNK_K - 1) / AGX_Q8_0_CHUNK_K);
        if (out_row_bytes) *out_row_bytes = n_chunks * AGX_Q8_0_CHUNK_BYTES;
        return AGX_WTYPE_Q8_0_8BLK;
    }
    if (out_row_bytes) *out_row_bytes = (uint32_t) t->nb[1];
    switch (t->type) {
        case GGML_TYPE_F32:  return AGX_WTYPE_F32;
        case GGML_TYPE_F16:  return AGX_WTYPE_F16;
        case GGML_TYPE_BF16: return AGX_WTYPE_BF16;
        case GGML_TYPE_Q8_0: return AGX_WTYPE_Q8_0_RAW;
        default:             return AGX_WTYPE_F32;
    }
}

static bool compile_inkling2_kernels(agx_inkling2_engine * eng) {
    agx_compiler * comp = eng->ctx->compiler;
    if (!comp) return false;

    auto compile_mode = [&](const char * name, const char * file, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) {
            opts.defines.emplace_back(def);
        }
        return agx_compiler_compile_file(comp, name, file, opts);
    };

    eng->k_prep_conv_clip    = compile_mode("agx_prep_conv_clip",    "fused_loop_prep_qkv_conv.comp", "PREP_MODE=1");
    eng->k_softcap_trunc     = compile_mode("agx_softcap_trunc",     "fused_softcap_argmax.comp",     "SOFTCAP_MODE=0");
    eng->k_softcap_argmax_s1 = compile_mode("agx_softcap_argmax_s1", "fused_softcap_argmax.comp",     "SOFTCAP_MODE=1");
    eng->k_softcap_argmax_s2 = compile_mode("agx_softcap_argmax_s2", "fused_softcap_argmax.comp",     "SOFTCAP_MODE=2");

    agx_compile_opts util_opts;
    util_opts.is_hot_kernel     = true;
    util_opts.strict_zero_spill = true;
    eng->k_embd_rmsnorm = agx_compiler_compile_glsl(comp, "agx_inkling2_embd_rmsnorm", k_glsl_embd_rmsnorm, util_opts);
    eng->k_rmsnorm_f32  = agx_compiler_compile_glsl(comp, "agx_inkling2_rmsnorm_f32",  k_glsl_rmsnorm_f32,  util_opts);
    eng->k_copy_f32     = agx_compiler_compile_glsl(comp, "agx_inkling2_copy_f32",     k_glsl_copy_f32,     util_opts);

    return eng->k_prep_conv_clip &&
           eng->k_softcap_trunc && eng->k_softcap_argmax_s1 && eng->k_softcap_argmax_s2 &&
           eng->k_embd_rmsnorm && eng->k_rmsnorm_f32 && eng->k_copy_f32;
}

agx_inkling2_engine * agx_inkling2_engine_create(agx_backend_context *       ctx,
                                                 const agx_inkling2_hparams & hp,
                                                 uint32_t                    max_batch_tokens) {
    if (!ctx || !ctx->drm || !ctx->compiler) return nullptr;

    auto * eng = new agx_inkling2_engine();
    eng->ctx        = ctx;
    eng->hp         = hp;
    eng->max_tokens = std::max<uint32_t>(1u, max_batch_tokens);

    if (!compile_inkling2_kernels(eng)) {
        AGX_LOG_ERROR("agx_inkling2_engine_create: kernel compilation failed");
        delete eng;
        return nullptr;
    }

    const size_t M      = std::max<size_t>(eng->max_tokens, AGX_SLC_ARENA_MAX_M);
    const size_t part_B = agx_align_up(M * 64u * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t tok_B  = agx_align_up(M * sizeof(int32_t), AGX_CACHE_LINE_BYTES);
    const size_t cnt_B     = M * AGX_CACHE_LINE_BYTES;
    const size_t hm_sync_B = sizeof(AgxHmSyncLayout); // Wave 60: typed 64KB-budget strictly disjoint HM3/HM4 sync layout
    const size_t o_part_val   = 0u;
    const size_t o_part_idx   = o_part_val + part_B;
    const size_t o_greedy_tok = o_part_idx + part_B;
    const size_t o_argmax_cnt = o_greedy_tok + tok_B;
    const size_t o_hm_sync    = o_argmax_cnt + cnt_B;
    const size_t total_B      = o_hm_sync + hm_sync_B;

    eng->slc_bo = agx_bo_alloc(ctx->drm, total_B,
                               AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                               "inkling2-argmax-scratch");
    if (!eng->slc_bo) {
        AGX_LOG_ERROR("agx_inkling2_engine_create: failed to allocate %zu B SLC scratch BO", total_B);
        delete eng;
        return nullptr;
    }

    const uint64_t base_va = eng->slc_bo->gpu_va;
    eng->va_part_val       = base_va + o_part_val;
    eng->va_part_idx       = base_va + o_part_idx;
    eng->va_greedy_tok     = base_va + o_greedy_tok;
    eng->va_argmax_cnt     = base_va + o_argmax_cnt;
    eng->va_hm_sync        = base_va + o_hm_sync;
    return eng;
}

void agx_inkling2_engine_destroy(agx_inkling2_engine * eng) {
    if (!eng) return;
    agx_w61_attnin_destroy_engine(eng);
    if (eng->ctx && eng->ctx->drm) {
        for (uint32_t i = 0; i < AGX_INKLING2_MAX_PHYS_LAYERS; ++i) {
            if (eng->w4_model.layers[i].valid) {
                agx_repack_coalesced_free(eng->ctx->drm, &eng->w4_model.layers[i].w_attn_in);
                eng->w4_model.layers[i].valid = false;
            }
        }
        if (eng->w4_model.ctrl_bf16_bo) {
            agx_bo_free(eng->ctx->drm, eng->w4_model.ctrl_bf16_bo);
            eng->w4_model.ctrl_bf16_bo    = nullptr;
            eng->w4_model.ctrl_bf16_valid = false;
        }
        if (eng->w4_model.conv_proj_f32_bo) {
            agx_bo_free(eng->ctx->drm, eng->w4_model.conv_proj_f32_bo);
            eng->w4_model.conv_proj_f32_bo = nullptr;
            std::memset(eng->w4_model.k_conv_proj_f32_va, 0, sizeof(eng->w4_model.k_conv_proj_f32_va));
            std::memset(eng->w4_model.v_conv_proj_f32_va, 0, sizeof(eng->w4_model.v_conv_proj_f32_va));
            std::memset(eng->w4_model.k_conv_proj_f32_rb, 0, sizeof(eng->w4_model.k_conv_proj_f32_rb));
            std::memset(eng->w4_model.v_conv_proj_f32_rb, 0, sizeof(eng->w4_model.v_conv_proj_f32_rb));
        }
        if (eng->dspark_bound.w2_q4_bo) {
            agx_bo_free(eng->ctx->drm, eng->dspark_bound.w2_q4_bo);
        }
        for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
            if (eng->dspark_bound.w_qkv_bo[i]) {
                agx_bo_free(eng->ctx->drm, eng->dspark_bound.w_qkv_bo[i]);
            }
            if (eng->dspark_bound.w_kv_ctx_bo[i]) {
                agx_bo_free(eng->ctx->drm, eng->dspark_bound.w_kv_ctx_bo[i]);
            }
        }
        if (eng->dspark_scratch_bo) agx_bo_free(eng->ctx->drm, eng->dspark_scratch_bo);
        if (eng->batch_fa_bo)       agx_bo_free(eng->ctx->drm, eng->batch_fa_bo);
        if (eng->states_extra_bo)   agx_bo_free(eng->ctx->drm, eng->states_extra_bo);
        if (eng->prof_args_bo)      agx_bo_free(eng->ctx->drm, eng->prof_args_bo);
        if (eng->slc_bo)            agx_bo_free(eng->ctx->drm, eng->slc_bo);
    }
    delete eng;
}

// ============================================================================
// Direct Pillar 3 Fused Kernel Dispatchers
// ============================================================================

bool agx_inkling2_dispatch_conv_clip_fwht(agx_inkling2_engine *           eng,
                                          agx_cdm_stream *                stream,
                                          const agx_conv_clip_fwht_push & args,
                                          agx_barrier_mode                post_barrier) {
    if (!eng || !stream || args.n_head == 0) return false;
    const uint32_t gx = (args.n_head + 3u) / 4u;
    return agx_cdm_dispatch(stream, eng->k_prep_conv_clip, gx, args.n_seq_tokens, args.n_seqs,
                            &args, sizeof(args), post_barrier);
}

bool agx_inkling2_dispatch_softcap_argmax(agx_inkling2_engine * eng,
                                          agx_cdm_stream *      stream,
                                          uint64_t              src_va,
                                          uint64_t              dst_logits_va,
                                          uint64_t              out_token_va,
                                          uint32_t              n_vocab_unpadded,
                                          uint32_t              src_stride_f32,
                                          uint32_t              n_tokens,
                                          float                 softcap,
                                          bool                  compute_argmax,
                                          agx_barrier_mode      post_barrier) {
    if (!eng || !stream || n_vocab_unpadded == 0 || n_tokens == 0) return false;

    agx_softcap_argmax_push pc{};
    pc.src_va           = src_va;
    pc.dst_logits_va    = dst_logits_va;
    pc.partial_val_va   = eng->va_part_val;
    pc.partial_idx_va   = eng->va_part_idx;
    pc.out_token_va     = out_token_va ? out_token_va : eng->va_greedy_tok;
    pc.n_vocab_unpadded = n_vocab_unpadded;
    pc.src_stride_f32   = src_stride_f32;
    pc.dst_stride_f32   = n_vocab_unpadded;
    pc.n_tokens         = n_tokens;
    pc.n_splits         = 40u; // 40 GPU cores on M4 Max
    pc.flags            = dst_logits_va ? AGX_SOFTCAP_FLAG_WRITE_LOGITS : 0u;
    pc.softcap          = softcap;
    pc.inv_softcap      = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    if (!compute_argmax) {
        const uint32_t gx = (n_vocab_unpadded + 255u) / 256u;
        return agx_cdm_dispatch(stream, eng->k_softcap_trunc, gx, n_tokens, 1, &pc, sizeof(pc), post_barrier);
    }

    if (!agx_cdm_dispatch(stream, eng->k_softcap_argmax_s1, pc.n_splits, n_tokens, 1,
                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }
    return agx_cdm_dispatch(stream, eng->k_softcap_argmax_s2, n_tokens, 1, 1,
                            &pc, sizeof(pc), post_barrier);
}

// ============================================================================
// Helper: Dispatch Dense Weight Projection via Pillar 2 (`agx-gemm`)
// ============================================================================


bool agx_inkling2_precompile_w4(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler) return false;
    if (eng->w4_compiled) return true;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_file = [&](const char * name, const char * file, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_file(comp, name, file, opts);
    };
    auto compile_file_defs = [&](const char * name, const char * file,
                                 std::initializer_list<const char *> defs) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        for (const char * d : defs) {
            if (d && d[0]) opts.defines.emplace_back(d);
        }
        return agx_compiler_compile_file(comp, name, file, opts);
    };
    auto compile_inline = [&](const char * name, const char * glsl) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        return agx_compiler_compile_glsl(comp, name, glsl, opts);
    };

    eng->k_w4_dspark_gru      = compile_file("agx_w4_dspark_gru",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=3");
    eng->k_w4_dspark_w2       = compile_file("agx_w15_dspark_w2",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=1");
    eng->k_w4_dspark_merge    = compile_file("agx_w4_dspark_merge",    "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=2");
    eng->k_w7_dspark_joint_gru= compile_file("agx_w15_dspark_joint_gru","agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=4");
    eng->k_w7_dspark_inp_block= compile_file("agx_w14_dspark_inp_block","agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=5");
    eng->k_w7_dspark_qkv_rope = compile_file("agx_w7_dspark_qkv_rope", "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=6");
    eng->k_w7_dspark_post_op  = compile_file("agx_w7_dspark_post_op",  "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=7");
    eng->k_w12_dspark_gate_up_f16     = compile_file_defs("agx_w15_dspark_gate_up_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=4" });
    eng->k_w14_dspark_gate_up_m5_f16  = compile_file_defs("agx_w15_dspark_gate_up_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=5" });
    eng->k_w12_dspark_gate_up_m8_f16  = compile_file_defs("agx_w15_dspark_gate_up_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=8" });
    eng->k_w14_dspark_gemv_res_norm_m4 = compile_file_defs("agx_w15_dspark_gemv_res_norm_m4", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=4" });
    eng->k_w14_dspark_gemv_res_norm_m5 = compile_file_defs("agx_w15_dspark_gemv_res_norm_m5", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=5" });
    eng->k_w14_dspark_gemv_res_norm_m8 = compile_file_defs("agx_w40_dspark_gemv_res_norm_m8", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=8" });
    eng->k_w14_dspark_qkv_rope_fused_m4 = compile_file_defs("agx_w15_dspark_qkv_rope_fused_m4", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=4" });
    eng->k_w14_dspark_qkv_rope_fused_m5 = compile_file_defs("agx_w15_dspark_qkv_rope_fused_m5", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=5" });
    eng->k_w14_dspark_qkv_rope_fused_m8 = compile_file_defs("agx_w40_dspark_qkv_rope_fused_m8", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=8" });
    eng->k_w8_dspark_prep            = compile_file("agx_w8_dspark_prep",            "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=9");
    eng->k_w8_dspark_inject_mix      = compile_file("agx_w8_dspark_inject_mix",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=10");
    eng->k_w11_dspark_inject_mix_fused = compile_file("agx_w11_dspark_inject_mix_fused", "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=14");
    eng->k_w8_dspark_inject_kv       = compile_file("agx_w11_dspark_inject_kv",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=11");
    eng->k_w9_q8_gemv_m1_f16         = compile_file_defs("agx_w35_q8_gemv_m1_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=1" });
    eng->k_w9_q8_gemv_m3_f16         = compile_file_defs("agx_w34_q8_gemv_m3_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=3" });
    eng->k_w9_q8_gemv_m4_f16         = compile_file_defs("agx_w15_q8_gemv_m4_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=4" });
    eng->k_w9_q8_gemv_m5_f16         = compile_file_defs("agx_w15_q8_gemv_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=5" });
    eng->k_w9_q8_gemv_m6_f16         = compile_file_defs("agx_w40_q8_gemv_m6_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=6" });
    eng->k_w9_q8_gemv_m7_f16         = compile_file_defs("agx_w40_q8_gemv_m7_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=7" });
    eng->k_w9_q8_gemv_m8_f16         = compile_file_defs("agx_w15_q8_gemv_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=8" });
    eng->k_w12_q8_lm_softcap_m1_f16  = compile_file_defs("agx_w35_q8_lm_softcap_m1_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=1", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m3_f16  = compile_file_defs("agx_w37_q8_lm_softcap_m3_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=3", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m4_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m4_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=4", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m5_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=5", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m8_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=8", "SOFTCAP_EPILOGUE=1" });
    eng->k_w9_dspark_w2_q4           = compile_file("agx_w15_dspark_w2_q4",          "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=13");
    eng->k_w4_gather_f32             = compile_inline("agx_w4_gather_f32",           k_glsl_w4_gather_f32);
    eng->k_w4_fill_f32               = compile_inline("agx_w4_fill_f32",             k_glsl_w4_fill_f32);
    eng->k_w4_scatter_rows_f32       = compile_inline("agx_w4_scatter_rows_f32",     k_glsl_w4_scatter_rows_f32);
    eng->k_w12_qkv_prep              = compile_inline("agx_w15_qkv_prep",            k_glsl_w12_qkv_prep);
    eng->k_w43_qkv_prep_m1           = compile_inline("agx_w43_qkv_prep_m1",         k_glsl_w43_qkv_prep_m1);
    {
        agx_compile_opts o_q4;
        o_q4.is_hot_kernel     = true;
        o_q4.strict_zero_spill = true;
        o_q4.defines.emplace_back("N_SG=4");
        eng->k_w52_qkv_prep_m4 = agx_compiler_compile_glsl(
            comp, "agx_w52_qkv_prep_m4", k_agx_w52_qkv_prep_m28_glsl, o_q4);

        agx_compile_opts o_q8;
        o_q8.is_hot_kernel     = true;
        o_q8.strict_zero_spill = true;
        o_q8.defines.emplace_back("N_SG=8");
        eng->k_w52_qkv_prep_m8 = agx_compiler_compile_glsl(
            comp, "agx_w52_qkv_prep_m8", k_agx_w52_qkv_prep_m28_glsl, o_q8);
    }
    eng->k_w43_swa_rel_mask_m1       = compile_inline("agx_w43_swa_rel_mask_m1",     k_glsl_w43_swa_rel_mask_m1);
    eng->k_w45_rel_bias_table_m1     = compile_inline("agx_w45_rel_bias_table_m1",   k_glsl_w45_rel_bias_table_m1);
    eng->k_w50_rel_bias_table_m28    = compile_inline("agx_w50_rel_bias_table_m28",  k_agx_w50_rel_bias_table_m28_glsl);
    eng->k_w50_swa_rel_mask_m28      = compile_inline("agx_w50_swa_rel_mask_m28",    k_agx_w50_swa_rel_mask_m28_glsl);
    {
        agx_compile_opts o_w55_mma;
        o_w55_mma.is_hot_kernel     = true;
        o_w55_mma.strict_zero_spill = true;
        eng->k_w55_nvfp4_wo_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w55_nvfp4_wo_m28_mma_f16", k_agx_w55_nvfp4_wo_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w56_nvfp4_lm_softcap_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w56_nvfp4_lm_softcap_m28_mma_f16", k_glsl_w56_nvfp4_lm_softcap_m28_mma_f16, o_w55_mma);
        eng->k_w56_dspark_lm_nvfp4_m58_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w56_dspark_lm_nvfp4_m58_mma_f16", k_glsl_w56_dspark_lm_nvfp4_m58_mma_f16, o_w55_mma);
        eng->k_w58_q8_wo_m1_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_wo_m1_f16", k_agx_w58_q8_wo_m1_f16_glsl, o_w55_mma);
        eng->k_w58_q8_wo_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_wo_m28_mma_f16", k_agx_w58_q8_wo_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w58_q8_lm_softcap_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_lm_softcap_m28_mma_f16", k_agx_w58_q8_lm_softcap_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w58_dspark_lm_q8_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_dspark_lm_q8_m28_mma_f16", k_glsl_w58_dspark_lm_q8_m28_mma_f16, o_w55_mma);
    }
    eng->k_w15_greedy_argmax         = compile_inline("agx_w15b_greedy_argmax",      k_glsl_w15_greedy_argmax);
    eng->k_w39_nvfp4_wo_m1_f16       = compile_inline("agx_w39_nvfp4_wo_m1_f16",     k_glsl_w39_nvfp4_wo_m1_f16);
    eng->k_w46_nvfp4_lm_softcap_m1_f16  = compile_inline("agx_w46_nvfp4_lm_softcap_m1_f16",  k_glsl_w46_nvfp4_lm_softcap_m1_f16);
    eng->k_w46_q8_lm_softcap_m1_f16     = compile_inline("agx_w46_q8_lm_softcap_m1_f16",     k_glsl_w46_q8_lm_softcap_m1_f16);

    eng->w4_compiled = eng->k_w4_dspark_gru && eng->k_w4_dspark_w2 && eng->k_w4_dspark_merge &&
                       eng->k_w7_dspark_joint_gru && eng->k_w7_dspark_inp_block &&
                       eng->k_w7_dspark_qkv_rope && eng->k_w7_dspark_post_op &&
                       eng->k_w12_dspark_gate_up_f16 && eng->k_w14_dspark_gate_up_m5_f16 &&
                       eng->k_w12_dspark_gate_up_m8_f16 &&
                       eng->k_w14_dspark_gemv_res_norm_m4 && eng->k_w14_dspark_gemv_res_norm_m5 &&
                       eng->k_w14_dspark_qkv_rope_fused_m4 && eng->k_w14_dspark_qkv_rope_fused_m5 &&
                       eng->k_w8_dspark_prep && eng->k_w8_dspark_inject_mix &&
                       eng->k_w11_dspark_inject_mix_fused && eng->k_w8_dspark_inject_kv &&
                       eng->k_w9_q8_gemv_m4_f16 && eng->k_w9_q8_gemv_m5_f16 && eng->k_w9_q8_gemv_m8_f16 &&
                       eng->k_w12_q8_lm_softcap_m4_f16 && eng->k_w12_q8_lm_softcap_m5_f16 && eng->k_w12_q8_lm_softcap_m8_f16 &&
                       eng->k_w9_dspark_w2_q4 &&
                       eng->k_w4_gather_f32 && eng->k_w4_fill_f32 && eng->k_w4_scatter_rows_f32 &&
                       eng->k_w12_qkv_prep && eng->k_w43_swa_rel_mask_m1 && eng->k_w45_rel_bias_table_m1 &&
                       eng->k_w50_rel_bias_table_m28 && eng->k_w50_swa_rel_mask_m28 &&
                       eng->k_w15_greedy_argmax;
    return eng->w4_compiled;
}


static bool ensure_w5_hybrid_m_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler) return false;
    if (eng->w5_hybrid_m_tried) return eng->w5_hybrid_m_ok;
    eng->w5_hybrid_m_tried = true;
    agx_compiler * comp = eng->ctx->compiler;
    {
        auto compile_ain_m = [&](const char * name, std::initializer_list<const char *> defs) -> const agx_kernel * {
            agx_compile_opts opts;
            opts.is_hot_kernel     = true;
            opts.strict_zero_spill = true;
            for (const char * d : defs) {
                opts.defines.emplace_back(d);
            }
            return agx_compiler_compile_file(comp, name, "agx_inkling2_attn_in_b1.comp", opts);
        };
        eng->k_w9_attn_in_m1_f16  = compile_ain_m("agx_w35_attn_in_m1_f16",  { "BATCH_M=1", "USE_F16_X=1" });
        eng->k_w46_attn_in_m1_f16 = compile_ain_m("agx_w46_attn_in_m1_256t", { "BATCH_M=1", "USE_F16_X=1", "W46_WG256=1" });
        eng->k_w46_attn_in_m1_512t  = compile_ain_m("agx_w46_attn_in_m1_512t",  { "BATCH_M=1", "USE_F16_X=1", "W46_WG512=1" });
        eng->k_w48_attn_in_m1_1024t = compile_ain_m("agx_w48_attn_in_m1_1024t", { "BATCH_M=1", "USE_F16_X=1", "W48_WG1024=1" });
        eng->k_w52_attn_in_m4_f16   = compile_ain_m("agx_w52_attn_in_m4_f16",   { "BATCH_M=4", "W52_M48=1" });
        eng->k_w52_attn_in_m8_f16   = compile_ain_m("agx_w52_attn_in_m8_f16",   { "BATCH_M=8", "W52_M48=1" });
        eng->k_w9_attn_in_m3_f16 = compile_ain_m("agx_w34_attn_in_m3_f16", { "BATCH_M=3" });
        eng->k_w9_attn_in_m4_f16 = compile_ain_m("agx_w15_attn_in_m4_f16", { "BATCH_M=4" });
        eng->k_w9_attn_in_m5_f16 = compile_ain_m("agx_w15_attn_in_m5_f16", { "BATCH_M=5" });
        eng->k_w9_attn_in_m6_f16 = compile_ain_m("agx_w40_attn_in_m6_f16", { "BATCH_M=6" });
        eng->k_w9_attn_in_m7_f16 = compile_ain_m("agx_w40_attn_in_m7_f16", { "BATCH_M=7" });
        eng->k_w9_attn_in_m8_f16 = compile_ain_m("agx_w15_attn_in_m8_f16", { "BATCH_M=8" });

        // Wave 61 Lane A: 256T 8-SG Split-K Direct-Reg f32matmad8x8 Q8_0 W_attn_in + concurrent tail
        if (agx_w61_attnin_mma_mode() != 0u) {
            if (auto * w61 = agx_w61_attnin_get_state(eng)) {
                agx_compile_opts o_w61;
                o_w61.is_hot_kernel     = true;
                o_w61.strict_zero_spill = true;
                w61->k_w61_attnin_mma_f16 = agx_compiler_compile_glsl(
                    comp, "agx_w61_q8_attnin_m28_mma_f16", k_agx_w61_q8_attnin_m28_mma_f16_glsl, o_w61);
                w61->k_w61_attnin_tail = agx_compiler_compile_glsl(
                    comp, "agx_w61_attnin_tail_m18", k_agx_w61_attnin_tail_m18_glsl, o_w61);
                w61->compiled = (w61->k_w61_attnin_mma_f16 != nullptr && w61->k_w61_attnin_tail != nullptr);
            }
        }
    }
    agx_w17_hm3_compile(comp, &eng->w17_hm3);
    agx_w17_hm4_compile(comp, &eng->w17_hm4);
    eng->w5_hybrid_m_ok = eng->w17_hm3.ok && eng->w17_hm4.compiled &&
                          eng->k_w9_attn_in_m4_f16 &&
                          eng->k_w9_attn_in_m5_f16 &&
                          eng->k_w9_attn_in_m8_f16;
    return eng->w5_hybrid_m_ok;
}

bool agx_i2_ensure_w15d_batch_fa(agx_inkling2_engine * eng, uint32_t kv_q8) {
    if (!eng || !eng->ctx || !eng->ctx->drm || !eng->ctx->compiler || kv_q8 > 1u) return false;
    if (!eng->batch_fa_bo) {
        const size_t part_B = agx_align_up(
            (size_t) AGX_SLC_ARENA_MAX_M * 24u * AGX_W15_BFA_MAX_SPLITS *
            AGX_W15_BFA_PARTIAL_STRIDE_F32 * sizeof(float),
            AGX_CACHE_LINE_BYTES);
        const size_t cnt_B  = (size_t) AGX_SLC_ARENA_MAX_M * 8u * AGX_CACHE_LINE_BYTES;
        eng->batch_fa_bo = agx_bo_alloc(eng->ctx->drm, part_B + cnt_B,
                                        AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                                        "inkling2-w15d-batch-fa");
        if (!eng->batch_fa_bo) {
            AGX_LOG_ERROR("ensure_w15d_batch_fa: failed to allocate %zu B SLC scratch BO", part_B + cnt_B);
            return false;
        }
        eng->va_batch_fa_part = eng->batch_fa_bo->gpu_va;
        eng->va_batch_fa_cnt  = eng->batch_fa_bo->gpu_va + part_B;
    }
    if (!eng->k_w15d_batch_fa[kv_q8]) {
        const char * nm = kv_q8 ? "agx_w15d_batch_fa_q8" : "agx_w15d_batch_fa_f16";
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        opts.defines.emplace_back("KV_Q8=" + std::to_string(kv_q8));
        eng->k_w15d_batch_fa[kv_q8] = agx_compiler_compile_file(
            eng->ctx->compiler, nm, "agx_inkling2_batch_fa.comp", opts);
    }
    return eng->k_w15d_batch_fa[kv_q8] != nullptr;
}


struct agx_moe_mk_prof_ns {
    uint64_t     grp_ns    = 0;
    uint64_t     s5_ns     = 0;
    uint64_t     s6_ns     = 0;
    uint64_t     reduce_ns = 0;
    const char * mode      = "other";
};
void agx_moe_set_mk_profile(agx_moe_runner * r, agx_moe_mk_prof_ns * prof);

extern "C" bool agx_inkling2_try_execute(agx_backend_context * ctx, struct ggml_cgraph * cgraph) {
    if (!ctx || !ctx->drm || !ctx->stream || !ctx->compiler || !cgraph) {
        return false;
    }
    if (agx_flag_no_megakernel()) {
        return false;
    }

    // 1. Discover Inkling-2-Mini 48-pass decode graph (M=1..8) OR DSpark Inject / Draft graph
    w4_discovered_graph G;
    if (!agx_i2_discover_inkling2_cgraph(cgraph, G)) {
        w8_dspark_inject_graph IG;
        if (agx_i2_discover_dspark_inject_cgraph(cgraph, IG)) {
            return agx_i2_execute_dspark_inject_cgraph(ctx, IG);
        }
        w7_dspark_draft_graph DG;
        if (agx_i2_discover_dspark_draft_cgraph(cgraph, DG)) {
            return agx_i2_execute_dspark_draft_cgraph(ctx, DG);
        }
        return false;
    }

    const uint32_t M  = G.n_tokens;
    const uint32_t D  = 2304u;
    const auto &   hp = G.hp;
    const auto &   W  = G.W;
    if (M == 0u || M > 8u) {
        return false;
    }

    // 2. Ensure engine, kernels, SLC arena, GEMM, KV-hybrid & MoE runners are ready
    const bool   mk_dbg  = agx_flag_mk_debug();
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] eng=%d precompile_w4 failed\n", !!eng);
        return false;
    }
    agx_slc_arena * slc = agx_backend_get_slc_arena(ctx);
    if (!slc || !agx_gemm_init(ctx)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] slc=%d gemm_init failed\n", !!slc);
        return false;
    }
    if (!ctx->kv_hybrid_state) {
        agx_kv_hybrid_config kcfg;
        kcfg.n_slots = 48;
        kcfg.max_full_tokens = 4096;
        ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
        if (!ctx->kv_hybrid_state) {
            if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] kv_hybrid_create failed\n");
            return false;
        }
    }
    if (!ctx->moe_state) {
        ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
        if (!ctx->moe_state) {
            if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] moe_create failed\n");
            return false;
        }
    }
    if (!agx_i2_ensure_w4_bound_model(eng, W)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] ensure_w4_bound_model failed\n");
        return false;
    }

    auto * kv_pool    = static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state);
    auto * moe_runner = static_cast<agx_moe_runner *>(ctx->moe_state);
    agx_cdm_stream * stream = ctx->stream;
    const agx_w4_slc_layout L = agx_w4_partition_slc(slc);

    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_cdm_stream_reset(stream);
    agx_cdm_stats cdm_before{};
    agx_cdm_get_stats(stream, &cdm_before);

    static bool printed_dbg = false;
    if (mk_dbg && !printed_dbg) {
        printed_dbg = true;
        std::fprintf(stderr,
                     "[ggml-agx MK DEBUG] M=%u n_out=%u kv=%s n_kv0=%u n_kv5=%u "
                     "eps=%.1e qk_clip=%.3f rel_clip=%.3f situ=(%.3f,%.3f) rtr_scale=%.4f rtr_eps=%.1e "
                     "tau=(floor=%u,alpha=%.4f) softcap=%.2f k_rot=%d v_rot=%d "
                     "dtypes: emb=%s wq=%s(r%d) rel_b=%s ctrl_d=%s exp0=%s(r%d,gs%d,ds%d,epb%d) exp20=%s(r%d) out=%s(r%d) coal0=%d\n",
                     M, G.n_out, G.passes[0].kv_is_q8 ? "Q8_0" : "F16", G.passes[0].n_kv, G.passes[5].n_kv,
                     hp.f_norm_rms_eps, hp.f_qk_clip, hp.f_relative_clip, hp.situ_beta, hp.situ_linear_beta,
                     hp.expert_weights_scale, hp.expert_weights_norm_eps,
                     hp.n_log_scale_floor, hp.f_log_scale_alpha, hp.f_final_logit_softcapping,
                     (int) G.passes[0].has_k_rot, (int) G.passes[0].has_v_rot,
                     ggml_type_name(W.tok_embd->type),
                     ggml_type_name(W.layers[0].wq->type), (int) agx_tensor_is_repacked(W.layers[0].wq),
                     ggml_type_name(W.layers[0].attn_rel_bias->type),
                     ggml_type_name(W.loop_layers[0].ctrl_down[0]->type),
                     ggml_type_name(W.layers[0].ffn_gate_up_exps->type),
                     (int) agx_tensor_is_repacked(W.layers[0].ffn_gate_up_exps),
                     !!W.layers[0].ffn_gate_up_exps_s, !!W.layers[0].ffn_down_exps_s, !!W.layers[0].ffn_exp_probs_b,
                     ggml_type_name(W.layers[20].ffn_gate_up_exps->type),
                     (int) agx_tensor_is_repacked(W.layers[20].ffn_gate_up_exps),
                     ggml_type_name(W.output->type), (int) agx_tensor_is_repacked(W.output),
                     (int) eng->w4_model.layers[0].valid);
    }

    // Static zero-copy slot mapping inside slc->res_blocks[0..7]:
    //   [0]=h_0, [1]=prelude, [2]=h_12_p0/p2, [3]=h_12_p1, [4]=bank_out, [5]=cur_p2, [6]=h_alt, [7]=ffn_inp
    const uint64_t va_h_0      = L.res_h_0;
    const uint64_t va_prelude  = L.res_prelude;
    const uint64_t va_h12_even = L.res_h12_even;
    const uint64_t va_h12_odd  = L.res_h12_odd;
    const uint64_t va_bank_out = L.res_bank_out;
    const uint64_t va_cur_p2   = L.res_cur_p2;
    const uint64_t va_h_alt    = L.res_h_alt;
    const uint64_t va_ffn_inp  = L.res_ffn_inp;

    // Wave 49: Opt-in per-stage GPU profiler (GGML_AGX_MK_PROFILE=1). Zero overhead when unset/0!
    static const bool mk_profile = agx_env_nonzero("GGML_AGX_MK_PROFILE");
    constexpr size_t PROF_ARGS_TOTAL_B = 131072u;
    constexpr size_t PROF_ARGS_QD_OFF  = 122880u; // Fixed 8KB tail slot for per-layer qd
    size_t prof_args_off = 0u;
    if (mk_profile && !eng->prof_args_bo) {
        eng->prof_args_bo = agx_bo_alloc(ctx->drm, PROF_ARGS_TOTAL_B,
                                         AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                                         "inkling2-mk-prof-args");
        if (!eng->prof_args_bo) {
            AGX_LOG_ERROR("agx_inkling2_try_execute: failed to allocate prof_args_bo");
            return false;
        }
    }
    auto alloc_prof_args = [&](size_t bytes, size_t align, void ** out_cpu) -> uint64_t {
        if (!mk_profile) {
            return agx_cdm_alloc_args(stream, bytes, align, out_cpu);
        }
        const size_t aligned = agx_align_up(prof_args_off, align);
        if (aligned + bytes > PROF_ARGS_QD_OFF || !eng->prof_args_bo || !eng->prof_args_bo->cpu_ptr) {
            return 0ull;
        }
        prof_args_off = aligned + bytes;
        if (out_cpu) {
            *out_cpu = static_cast<uint8_t *>(eng->prof_args_bo->cpu_ptr) + aligned;
        }
        return eng->prof_args_bo->gpu_va + aligned;
    };
    uint64_t prof_step0_ns     = 0;
    uint64_t prof_attn_in_ns   = 0;
    uint64_t prof_qkv_ns       = 0;
    uint64_t prof_rel_ns       = 0;
    uint64_t prof_fa_swa_ns    = 0;
    uint64_t prof_fa_full_ns   = 0;
    uint64_t prof_wo_ns        = 0;
    uint64_t prof_moe_other_ns = 0;
    uint64_t prof_lm_ns        = 0;
    uint64_t prof_greedy_ns    = 0;
    agx_w17_hm3_prof   prof_hm3{};
    agx_w17_hm4_prof   prof_hm4{};
    agx_moe_mk_prof_ns prof_moe{};
    uint32_t prof_uniq_sum = 0u;
    uint32_t prof_uniq_min = 0xFFFFFFFFu;
    uint32_t prof_uniq_max = 0u;
    auto prof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!mk_profile) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };
    struct mk_moe_prof_guard {
        agx_moe_runner * r;
        ~mk_moe_prof_guard() { if (r) agx_moe_set_mk_profile(r, nullptr); }
    } moe_prof_guard{ mk_profile ? moe_runner : nullptr };
    if (mk_profile) {
        agx_moe_set_mk_profile(moe_runner, &prof_moe);
    }

    auto alloc_block_ptrs = [&](const std::vector<uint64_t> & blk_vec) -> uint64_t {
        if (blk_vec.empty()) return 0ull;
        void * cpu_p = nullptr;
        uint64_t va = alloc_prof_args(blk_vec.size() * sizeof(uint64_t), 16, &cpu_p);
        if (!va || !cpu_p) return 0ull;
        // Order: [b_{k-1}, ..., b_0] matching llama_model_inkling2::graph::mix_stack
        auto * dst = static_cast<uint64_t *>(cpu_p);
        for (size_t k = 0; k < blk_vec.size(); ++k) {
            dst[k] = blk_vec[blk_vec.size() - 1u - k];
        }
        return va;
    };

    auto target_l_out_va = [&](uint32_t v, uint64_t cur_va) -> uint64_t {
        if (v == 5u)  return va_prelude;
        if (v == 11u) return va_h12_even;
        if (v == 17u) return va_bank_out;
        if (v == 23u) return va_h12_odd;
        if (v == 29u) return va_bank_out;
        if (v == 35u) return va_h12_even;
        if (v == 41u) return va_cur_p2;
        return (cur_va == slc->h_cur) ? va_h_alt : slc->h_cur;
    };

    static const bool w61_auto_barrier = []() {
        const char * e = std::getenv("GGML_AGX_W61_AUTO_BARRIER");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const uint64_t embd_row_B = (uint64_t) M * D * sizeof(float);

    auto emit_layer_inp_stores = [&](const std::vector<w4_layer_inp_store> & stores, uint64_t src_va) -> bool {
        for (const auto & st : stores) {
            const bool vec4_ok = ((D & 3u) == 0u) && ((st.dst_nb1_B & 15u) == 0u);
            w4_scatter_rows_f32_push sp{
                src_va, st.ids_va, st.dst_va, D, M, st.dst_nb1_B,
                (st.ids_is_i64 ? 1u : 0u) | (vec4_ok ? 2u : 0u)
            };
            const uint32_t gx = vec4_ok ? (((D >> 2u) + 255u) / 256u) : ((D + 255u) / 256u);
            if (w61_auto_barrier) {
                const uint64_t dst_span = (uint64_t) std::max<uint32_t>(M, 1u) * (uint64_t) std::max<uint32_t>(st.dst_nb1_B, D * 4u);
                agx_cdm_auto_barrier(stream,
                                     { { src_va, embd_row_B }, { st.ids_va, (uint64_t) M * (st.ids_is_i64 ? 8u : 4u) } },
                                     { { st.dst_va, dst_span } });
            }
            if (!agx_cdm_dispatch(stream, eng->k_w4_scatter_rows_f32, gx, M, 1u,
                                  &sp, sizeof(sp), AGX_BARRIER_NONE)) {
                return false;
            }
        }
        return true;
    };

    auto emit_step0 = [&]() -> bool {
        if (w61_auto_barrier) {
            agx_cdm_hazard_reset(stream);
        }
        uint32_t emb_rb = 0;
        embd_rmsnorm_push ep{};
        ep.embd_va    = agx_tensor_gpu_va(W.tok_embd);
        ep.tok_ids_va = G.inp_tokens_va;
        ep.norm_w_va  = agx_tensor_gpu_va(W.tok_norm);
        ep.dst_va     = va_h_0;
        ep.n_embd     = D;
        ep.n_tokens   = M;
        ep.wtype      = agx_inkling2_tensor_wtype(W.tok_embd, &emb_rb);
        ep.row_bytes  = emb_rb;
        ep.eps        = hp.f_norm_rms_eps;
        if (w61_auto_barrier) {
            agx_cdm_auto_barrier(stream,
                                 { { G.inp_tokens_va, (uint64_t) M * sizeof(int32_t) } },
                                 { { va_h_0, embd_row_B } });
        }
        if (!agx_cdm_dispatch(stream, eng->k_embd_rmsnorm, M, 1u, 1u, &ep, sizeof(ep), AGX_BARRIER_NONE)) {
            return false;
        }
        for (uint32_t v = 0; v < 48u; ++v) {
            if (G.passes[v].rs_zero_va && G.passes[v].rs_zero_elems > 0u) {
                w4_fill_f32_push fp{ G.passes[v].rs_zero_va, G.passes[v].rs_zero_elems, 0.0f };
                if (w61_auto_barrier) {
                    agx_cdm_auto_barrier(stream, {}, { { fp.dst_va, (uint64_t) fp.n_elems * sizeof(float) } });
                }
                if (!agx_cdm_dispatch(stream, eng->k_w4_fill_f32, (fp.n_elems + 255u) / 256u, 1u, 1u,
                                      &fp, sizeof(fp), AGX_BARRIER_NONE)) {
                    return false;
                }
            }
        }
        if (G.export_tok_norm != 0ull) {
            copy_f32_push cp{ va_h_0, G.export_tok_norm, M * D, 0u };
            if (w61_auto_barrier) {
                agx_cdm_auto_barrier(stream,
                                     { { va_h_0, embd_row_B } },
                                     { { G.export_tok_norm, embd_row_B } });
            } else {
                agx_cdm_barrier_usc(stream);
            }
            if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (M * D + 255u) / 256u, 1u, 1u,
                                  &cp, sizeof(cp), AGX_BARRIER_NONE)) {
                return false;
            }
        }
        if (!w61_auto_barrier) {
            agx_cdm_barrier_usc(stream);
        }

        if (!emit_layer_inp_stores(G.tok_norm_stores, va_h_0)) {
            return false;
        }

        // Layer 0 has no attn_res_query -> single RMSNorm(va_h_0, blk.0.attn_norm) -> L.x_q + L.x_q_f16
        rmsnorm_f32_push np{
            va_h_0, agx_tensor_gpu_va(W.layers[0].attn_norm), L.x_q,
            D, M, hp.f_norm_rms_eps, 0u, L.x_q_f16
        };
        if (w61_auto_barrier) {
            agx_cdm_auto_barrier(stream,
                                 { { va_h_0, embd_row_B } },
                                 { { L.x_q, embd_row_B }, { L.x_q_f16, embd_row_B / 2u } });
        }
        return agx_cdm_dispatch(stream, eng->k_rmsnorm_f32, M, 1u, 1u, &np, sizeof(np), AGX_BARRIER_STRONG_USC);
    };

    {
        // --------------------------------------------------------------------
        // Unified M = 1..8 Wave 17+ Hardware-Scheduled Target Decode Path
        // --------------------------------------------------------------------
        if (hp.gate_rank != 64u || hp.n_expert > 256u || hp.n_expert_used != 8u ||
            !ensure_w5_hybrid_m_kernels(eng)) {
            return false;
        }

        const bool use_ctrl_bf16 = eng->w4_model.ctrl_bf16_valid && eng->w17_hm3.ok && eng->w17_hm4.compiled;
        if (!use_ctrl_bf16) return false;
        bool s6_post_conv_v[48]{};
        if (M == 1u && use_ctrl_bf16 && hp.n_expert_used <= 8u &&
            ((hp.n_expert_used & (hp.n_expert_used - 1u)) == 0u) &&
            ((D & 15u) == 0u) && ((hp.n_ff_exp & 15u) == 0u)) {
            for (uint32_t v = 0u; v < 48u; ++v) {
                const auto & lay = W.layers[G.passes[v].ip];
                agx_weight_layout gl = AGX_WEIGHT_F32, dl = AGX_WEIGHT_F32;
                if (agx_gemm_infer_weight_layout(lay.ffn_gate_up_exps, &gl) &&
                    agx_gemm_infer_weight_layout(lay.ffn_down_exps,    &dl) &&
                    (gl == AGX_WEIGHT_NVFP4_REPACKED || gl == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (dl == AGX_WEIGHT_NVFP4_REPACKED || dl == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (gl != AGX_WEIGHT_NVFP4_REPACKED || (D >= 64u && (D & 63u) == 0u)) &&
                    (dl != AGX_WEIGHT_NVFP4_REPACKED || (hp.n_ff_exp >= 64u && (hp.n_ff_exp & 63u) == 0u))) {
                    s6_post_conv_v[v] = true;
                }
            }
        }

        agx_w5_pass_desc mdescs[48]{};
        bool moe_grp_fused_v[48]{};
        bool moe_red_fused_v[48]{};
        static const bool w61_fuse_moe_grp = []() {
            const char * e = std::getenv("GGML_AGX_W61_FUSE_MOE_GRP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        static const bool w61_fuse_down_red = []() {
            const char * e = std::getenv("GGML_AGX_W61_FUSE_DOWN_RED");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        const bool can_w61_hm3_rtr = (M >= 2u && M <= 8u && hp.n_expert <= 128u && hp.n_expert_used == 8u &&
                                      eng->va_hm_sync != 0ull && ((agx_w56_fuse_mask() & 0x02u) != 0u) &&
                                      eng->w17_hm3.k_w56_hm3_rb != nullptr &&
                                      (((M <= 4u) ? eng->w17_hm3.k_w56_s3_rtr_top8_m4 : eng->w17_hm3.k_w56_s3_rtr_top8_m8) != nullptr));
        const bool can_w61_hm4_s0  = (M >= 2u && M <= 8u && hp.n_expert <= 128u && hp.n_expert_used == 8u &&
                                      eng->va_hm_sync != 0ull && ((agx_w52_nonmoe_mask() & 0x04u) != 0u));
        std::vector<uint64_t> m_blocks;
        m_blocks.reserve(6);
        std::vector<uint64_t> m_bank;
        m_bank.reserve(2);
        uint64_t m_cur_va     = va_h_0;
        bool     m_attn_ready = true;

        for (uint32_t v = 0u; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const agx_inkling2_loop_tensors * loop = P.has_loop ? &W.loop_layers[P.ip - 6u] : nullptr;

            if (!C.valid || !C.in_coal[0] || !C.in_coal[1] || !C.in_coal[2] ||
                !C.in_coal[4] || !C.in_coal[5] || P.v_rot_dim == 128u) {
                return false;
            }
            const size_t k_off = agx_align_up((size_t) M * C.q_prefix_rows * sizeof(float), AGX_CACHE_LINE_BYTES);
            const size_t v_off = k_off + agx_align_up((size_t) M * C.row_cnt[4] * sizeof(float), AGX_CACHE_LINE_BYTES);
            const size_t tot_B = v_off + agx_align_up((size_t) M * C.row_cnt[5] * sizeof(float), AGX_CACHE_LINE_BYTES);
            if (tot_B > AGX_SLC_ARENA_QKV_BUF_BYTES) return false;
            uint32_t rb_tmp = 0u;
            if (!C.in_coal[3] && (!layer.attn_sink_proj || agx_inkling2_tensor_wtype(layer.attn_sink_proj, &rb_tmp) > 2u)) {
                return false;
            }
            const bool has_k_cp_f32 = eng->w4_model.k_conv_proj_f32_va[P.ip] != 0ull;
            const bool has_v_cp_f32 = eng->w4_model.v_conv_proj_f32_va[P.ip] != 0ull;
            if (!P.is_swa && (!layer.attn_k_conv_proj || !layer.attn_v_conv_proj ||
                              (!has_k_cp_f32 && agx_inkling2_tensor_wtype(layer.attn_k_conv_proj, &rb_tmp) > 2u) ||
                              (!has_v_cp_f32 && agx_inkling2_tensor_wtype(layer.attn_v_conv_proj, &rb_tmp) > 2u))) {
                return false;
            }
            if (P.has_loop) {
                for (int c = 0; c < 4; ++c) {
                    if (loop->ctrl_down[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_gain[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_forget[c]->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
            }
            if (v == 18u || v == 30u) {
                m_bank.clear();
                m_bank.push_back((v == 18u) ? va_h12_even : va_h12_odd);
                m_blocks.clear();
                m_blocks.push_back(va_h_0);
                m_cur_va = va_prelude;
                m_attn_ready = false;
            }
            const bool need_qkv_mix = (P.has_loop && !m_attn_ready);
            if (need_qkv_mix && !P.is_swa) return false;

            auto & d = mdescs[v];
            d.x_q_va           = L.x_q;
            d.x_k_va           = (P.is_swa && !P.has_loop) ? L.x_q : L.x_k;
            d.x_v_va           = (P.is_swa && !P.has_loop) ? L.x_q : L.x_v;
            d.qkv_in_va[0]     = L.qkv_in_0;
            d.qkv_in_va[1]     = L.qkv_in_1;
            d.qkv_in_va[2]     = L.qkv_in_2;
            d.attn_out_va      = slc->attn_out;
            d.wo_va            = agx_tensor_gpu_va(layer.wo);
            d.wo_out_va        = L.x_k;
            d.ffn_inp_va       = va_ffn_inp;
            d.router_logits_va = L.router_logits;
            d.router_topk_va   = slc->router_topk;
            d.router_topk_w_va = slc->router_topk_w;
            d.moe_out_va       = L.moe_out;
            d.h_msg_va         = slc->h_msg;
            for (int j = 0; j < 3; ++j) {
                d.ctrl_cat_va[j]  = L.ctrl_cat[j];
                d.ctrl_gate_va[j] = L.ctrl_gate[j];
                d.ctrl_gain_va[j] = L.ctrl_gain[j];
            }
            if (P.has_loop) {
                d.msg_state_va[0] = m_bank[0];
                d.msg_state_va[1] = va_bank_out;
                d.msg_query_va    = agx_tensor_gpu_va(loop->msg_query);
                if (need_qkv_mix) {
                    d.qkv_mix_cur_va   = m_cur_va;
                    d.qkv_mix_bptrs_va = alloc_block_ptrs(m_blocks);
                    d.qkv_mix_query_va = agx_tensor_gpu_va(layer.attn_res_query);
                    d.qkv_mix_n_blocks = (uint32_t) m_blocks.size();
                    if (!d.qkv_mix_bptrs_va) return false;
                }
                if (use_ctrl_bf16) {
                    const uint32_t li = P.ip - 6u;
                    for (int c = 0; c < 4; ++c) {
                        d.ctrl_down_w_va[c]   = eng->w4_model.ctrl_down_bf16_va[li][c];
                        d.ctrl_gain_w_va[c]   = eng->w4_model.ctrl_gain_bf16_va[li][c];
                        d.ctrl_forget_w_va[c] = eng->w4_model.ctrl_forget_bf16_va[li][c];
                    }
                } else {
                    for (int c = 0; c < 4; ++c) {
                        d.ctrl_down_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_down[c]);
                        d.ctrl_gain_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_gain[c]);
                        d.ctrl_forget_w_va[c] = agx_tensor_gpu_va(loop->ctrl_forget[c]);
                    }
                }
                d.attn_norm_w_va[0] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_q_inp_norm);
                d.attn_norm_w_va[1] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_k_inp_norm);
                d.attn_norm_w_va[2] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_v_inp_norm);
            }
            d.ffn_norm_w_va = agx_tensor_gpu_va(layer.ffn_norm);
            d.r_l_va        = P.r_l_va;
            d.s_copy_va     = G.s_copy_va;
            for (int c = 0; c < 4; ++c) d.cell_va[c] = P.cell_va[c];

            const bool new_block = (P.ip % hp.attn_res_block_size == 0u);
            if (new_block) m_blocks.push_back(m_cur_va);
            d.attn_post_conv_w_va  = agx_tensor_gpu_va(layer.attn_post_conv);
            d.attn_res_va          = new_block ? 0ull : m_cur_va;
            d.attn_bptrs_va        = alloc_block_ptrs(m_blocks);
            d.ffn_res_query_va     = agx_tensor_gpu_va(layer.ffn_res_query);
            d.post_attn_mix_out_va = !P.has_loop ? L.x_q : L.qkv_in_0;
            d.post_attn_n_blocks   = (uint32_t) m_blocks.size();
            if (!d.attn_bptrs_va) return false;

            d.router_w_va    = agx_tensor_gpu_va(layer.ffn_gate_inp);
            d.router_wtype   = agx_inkling2_tensor_wtype(layer.ffn_gate_inp, &d.router_row_B);
            d.exp_probs_b_va = layer.ffn_exp_probs_b ? agx_tensor_gpu_va(layer.ffn_exp_probs_b) : 0ull;
            if (d.router_wtype > 2u) return false;

            const uint64_t next_cur_va = target_l_out_va(v, m_cur_va);
            const bool is_pass_reset   = (v == 17u || v == 29u);
            const bool is_final_pass   = (v == 47u);
            d.ffn_post_conv_w_va       = agx_tensor_gpu_va(layer.ffn_post_conv);
            d.next_cur_va              = next_cur_va;
            d.export_l_out_va          = P.export_l_out_va;

            bool post_ffn_do_mix  = false;
            bool post_ffn_do_norm = false;
            bool emit_x_f16       = P.has_loop;
            d.next_mix_f16_va[0]  = L.x_q_f16; // Wave 14: always provide x_q_f16 for HYBRID_MODE=3 M>=5 MoE s2_m8
            if (P.has_loop) {
                d.next_mix_f16_va[1] = L.x_k_f16;
                d.next_mix_f16_va[2] = L.x_v_f16;
            }
            if (is_final_pass) {
                d.ffn_bptrs_va       = alloc_block_ptrs(m_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(W.output_res_query);
                d.next_norm_w_va[0]  = agx_tensor_gpu_va(W.output_norm);
                d.next_mix_out_va[0] = L.x_q;
                d.next_mix_f16_va[0] = L.x_q_f16;
                d.next_mix_export_va = G.export_out_norm;
                d.post_ffn_n_blocks  = (uint32_t) m_blocks.size();
                d.post_ffn_n_queries = 1u;
                post_ffn_do_mix      = true;
                post_ffn_do_norm     = true;
                emit_x_f16           = true;
                if (!d.ffn_bptrs_va) return false;
            } else if (!is_pass_reset) {
                const auto & Pn      = G.passes[v + 1u];
                const auto & Ln      = W.layers[Pn.ip];
                d.ffn_bptrs_va       = alloc_block_ptrs(m_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(Ln.attn_res_query);
                d.post_ffn_n_blocks  = (uint32_t) m_blocks.size();
                d.post_ffn_n_queries = Pn.is_swa ? 1u : 3u;
                post_ffn_do_mix      = true;
                if (Pn.has_loop) {
                    d.next_mix_out_va[0] = L.qkv_in_0;
                    d.next_mix_out_va[1] = L.qkv_in_1;
                    d.next_mix_out_va[2] = L.qkv_in_2;
                } else {
                    d.next_norm_w_va[0]  = agx_tensor_gpu_va(Pn.is_swa ? Ln.attn_norm : Ln.attn_q_inp_norm);
                    d.next_norm_w_va[1]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_k_inp_norm) : 0ull;
                    d.next_norm_w_va[2]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_v_inp_norm) : 0ull;
                    d.next_mix_out_va[0] = L.x_q;
                    d.next_mix_out_va[1] = L.x_k;
                    d.next_mix_out_va[2] = L.x_v;
                    d.next_mix_f16_va[0] = L.x_q_f16;
                    d.next_mix_f16_va[1] = L.x_k_f16;
                    d.next_mix_f16_va[2] = L.x_v_f16;
                    post_ffn_do_norm     = true;
                    emit_x_f16           = true;
                }
                m_attn_ready = true;
                if (!d.ffn_bptrs_va) return false;
            }

            const bool fuse_wo = !use_ctrl_bf16 && (layer.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(layer.wo) &&
                                 (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D);
            d.flags = (P.is_swa         ? AGX_W5_PFLAG_IS_SWA            : 0u) |
                      (need_qkv_mix     ? AGX_W5_PFLAG_NEED_QKV_MIX      : 0u) |
                      (!new_block       ? AGX_W5_PFLAG_POST_ATTN_ADD_RES : 0u) |
                      (!P.has_loop      ? AGX_W5_PFLAG_POST_ATTN_DO_NORM : 0u) |
                      (post_ffn_do_mix  ? AGX_W5_PFLAG_POST_FFN_DO_MIX   : 0u) |
                      (post_ffn_do_norm ? AGX_W5_PFLAG_POST_FFN_DO_NORM  : 0u) |
                      (fuse_wo          ? AGX_W5_PFLAG_FUSE_WO           : 0u) |
                      (emit_x_f16       ? AGX_W5_PFLAG_EMIT_X_F16        : 0u) |
                      (G.is_multi_seq   ? AGX_W15_PFLAG_MULTI_SEQ        : 0u) |
                      (s6_post_conv_v[v] ? AGX_W38_PFLAG_S6_POST_CONV    : 0u);
            d.r_nb1_f32           = P.r_nb1_f32;
            d.n_expert            = hp.n_expert;
            d.n_ff_exp            = hp.n_ff_exp;
            d.post_conv_res_scale = 1.0f / std::sqrt(5.0f);
            d.rms_eps             = hp.f_norm_rms_eps;
            d.router_norm_eps     = hp.expert_weights_norm_eps;
            d.router_w_scale      = (hp.expert_weights_scale != 0.0f) ? hp.expert_weights_scale : 1.0f;
            d.n_tokens            = M;
            d.rollback_slots      = P.rollback_slots;
            d.rollback_stride_f32 = P.rollback_stride_f32;

            if ((w61_fuse_moe_grp && can_w61_hm3_rtr) || (w61_fuse_down_red && can_w61_hm4_s0)) {
                agx_weight_layout gu_l = AGX_WEIGHT_F32, dn_l = AGX_WEIGHT_F32;
                agx_moe_m8_grp_meta gmeta{};
                if (!s6_post_conv_v[v] &&
                    agx_gemm_infer_weight_layout(layer.ffn_gate_up_exps, &gu_l) &&
                    agx_gemm_infer_weight_layout(layer.ffn_down_exps,    &dn_l) &&
                    agx_moe_prepare_m8_grp(moe_runner, M, D, hp.n_ff_exp, hp.n_expert_used, gu_l, dn_l, &gmeta)) {
                    if (w61_fuse_moe_grp && can_w61_hm3_rtr) {
                        d.moe_grp_header_va = gmeta.header_va;
                        d.moe_grp_groups_va = gmeta.groups_va;
                        d.moe_gu_grid_z     = gmeta.gu_grid_z;
                        d.moe_dn_grid_z     = gmeta.dn_grid_z;
                        d.moe_s5_lx         = gmeta.s5_lx;
                        d.moe_s6_lx         = gmeta.s6_lx;
                        moe_grp_fused_v[v]  = true;
                    }
                    const bool nhl = (v < 47u && G.passes[v + 1u].has_loop);
                    if (w61_fuse_down_red && can_w61_hm4_s0 && eng->w17_hm4.k_stage0_m28_w52[nhl ? 1u : 0u] != nullptr) {
                        d.moe_down_bo_va   = gmeta.down_bo_va;
                        moe_red_fused_v[v] = true;
                    }
                }
            }

            m_cur_va = next_cur_va;
        }

        void * md_cpu = nullptr;
        const uint64_t w5m_descs_gpu_va = alloc_prof_args(sizeof(mdescs), AGX_CACHE_LINE_BYTES, &md_cpu);
        if (!w5m_descs_gpu_va || !md_cpu) return false;
        std::memcpy(md_cpu, mdescs, sizeof(mdescs));

        if (!emit_step0()) return false;
        if (!prof_flush(prof_step0_ns)) return false;
        agx_slc_arena_reset_sense_barrier(slc, 40u);

        static const uint32_t w45_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W45_M1");
            if (!e || !*e) return 0x12u;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        static const uint32_t w46_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W46_M1");
            if (!e || !*e) return 0x5Fu;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        static const uint32_t w48_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W48_M1");
            if (!e || !*e) return 0x04u;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        const uint32_t w52_nonmoe     = agx_w52_nonmoe_mask();
        const uint32_t w55_mma_mask   = agx_w55_mma_mask();
        const agx_kernel * k_w52_attn = (M <= 4u) ? eng->k_w52_attn_in_m4_f16 : eng->k_w52_attn_in_m8_f16;
        const bool use_w52_attn_m48   = (M >= 2u && M <= 8u && ((w52_nonmoe & 0x01u) != 0u) && k_w52_attn != nullptr);
        const bool use_w48_attn_1024t = (M == 1u && ((w48_m1_mask & 0x04u) != 0u) && eng->k_w48_attn_in_m1_1024t != nullptr);
        const bool use_w46_attn_512t  = !use_w48_attn_1024t && (M == 1u && ((w46_m1_mask & 0x10u) != 0u) && eng->k_w46_attn_in_m1_512t != nullptr);
        const bool use_w46_attn_256t  = !use_w48_attn_1024t && !use_w46_attn_512t && (M == 1u && ((w46_m1_mask & 4u) != 0u) && eng->k_w46_attn_in_m1_f16 != nullptr);
        const agx_kernel * k_attn_m = use_w52_attn_m48
                                    ? k_w52_attn
                                    : (use_w48_attn_1024t
                                    ? eng->k_w48_attn_in_m1_1024t
                                    : (use_w46_attn_512t
                                    ? eng->k_w46_attn_in_m1_512t
                                    : (use_w46_attn_256t
                                    ? eng->k_w46_attn_in_m1_f16
                                    : ((M == 1u && eng->k_w9_attn_in_m1_f16) ? eng->k_w9_attn_in_m1_f16
                                    : ((M <= 3u && eng->k_w9_attn_in_m3_f16) ? eng->k_w9_attn_in_m3_f16
                                    : ((M <= 4u) ? eng->k_w9_attn_in_m4_f16
                                    : ((M == 5u) ? eng->k_w9_attn_in_m5_f16
                                    : ((M == 6u && eng->k_w9_attn_in_m6_f16) ? eng->k_w9_attn_in_m6_f16
                                    : ((M == 7u && eng->k_w9_attn_in_m7_f16) ? eng->k_w9_attn_in_m7_f16
                                                                             : eng->k_w9_attn_in_m8_f16)))))))));
        const uint32_t w61_attnin_mode = agx_w61_attnin_mma_mode();
        const agx_w61_attnin_state * w61_st = (w61_attnin_mode != 0u) ? agx_w61_attnin_get_state(eng) : nullptr;
        const bool w61_attnin_m_ok = (w61_st != nullptr && w61_st->compiled) &&
                                     ((w61_attnin_mode == 1u && M >= 4u && M <= 8u) ||
                                      (w61_attnin_mode == 3u && M >= 2u && M <= 8u) ||
                                      (w61_attnin_mode == 2u && M >= 1u && M <= 8u));
        const uint64_t states_extra_slot_B = agx_align_up(
            (uint64_t) w4_pass_runtime::MAX_STATES_EXTRA * (6656ull * 3ull) * sizeof(float),
            AGX_CACHE_LINE_BYTES);
        if (G.passes[0].states_extra_n > 0u) {
            if (!eng->k_w4_gather_f32 || !eng->k_copy_f32) {
                return false;
            }
            if (!eng->states_extra_bo) {
                eng->states_extra_bo = agx_bo_alloc(eng->ctx->drm, 2u * states_extra_slot_B,
                                                    AGX_BO_WRITEBACK | AGX_BO_ZERO,
                                                    "inkling2-w64-states-extra");
                if (!eng->states_extra_bo) {
                    AGX_LOG_ERROR("agx_inkling2_try_execute: failed to allocate %zu B states_extra BO",
                                  (size_t) (2u * states_extra_slot_B));
                    return false;
                }
                eng->va_states_extra = eng->states_extra_bo->gpu_va;
            }
        }
        for (uint32_t v = 0u; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const bool same_qkv_inp = (P.is_swa && !P.has_loop);

            // Wave 64 Phase A: Gather build_rs states_extra into ping-pong slot (v & 1) BEFORE attn_in's STRONG_USC barrier.
            // Overlaps 100% with attn_in (AGX_BARRIER_NONE) and completes before qkv_prep/hm3/hm4 mutate r_l[il].
            const uint64_t extra_buf_va = (P.states_extra_n > 0u)
                ? (eng->va_states_extra + (uint64_t) (v & 1u) * states_extra_slot_B)
                : 0ull;
            if (P.states_extra_n > 0u) {
                w4_gather_f32_push ep{};
                ep.src_va     = P.r_l_va;
                ep.ids_va     = G.s_copy_va + (uint64_t) G.n_seqs * sizeof(int32_t);
                ep.dst_va     = extra_buf_va;
                ep.dst2_va    = 0ull;
                ep.n_embd     = P.states_extra_elems;
                ep.n_out      = P.states_extra_n;
                ep.dst_f16_va = 0ull;
                if (!agx_cdm_dispatch(stream, eng->k_w4_gather_f32,
                                      (P.states_extra_elems + 255u) / 256u, P.states_extra_n, 1u,
                                      &ep, sizeof(ep), AGX_BARRIER_NONE)) {
                    return false;
                }
            }

            // Stage 0b: 1-Dispatch Direct-L1 FP16 Coalesced W_attn_in (+ sinks + dyn_conv)
            uint64_t raw_va[6]     = {};
            uint32_t raw_stride[6] = {};
            {
                const size_t k_off = agx_align_up((size_t) M * C.q_prefix_rows * sizeof(float), AGX_CACHE_LINE_BYTES);
                const size_t v_off = k_off + agx_align_up((size_t) M * C.row_cnt[4] * sizeof(float), AGX_CACHE_LINE_BYTES);
                const uint64_t k_va_out = slc->qkv_buf + k_off;
                const uint64_t v_va_out = slc->qkv_buf + v_off;
                for (uint32_t m = 0; m < 4u; ++m) {
                    if (C.in_coal[m]) {
                        raw_va[m]     = slc->qkv_buf + (uint64_t) C.row_off[m] * sizeof(float);
                        raw_stride[m] = C.q_prefix_rows;
                    }
                }
                if (!C.in_coal[3]) {
                    raw_va[3]     = L.fallback_qkv;
                    raw_stride[3] = 24u;
                }
                raw_va[4]     = k_va_out;
                raw_stride[4] = C.row_cnt[4];
                raw_va[5]     = v_va_out;
                raw_stride[5] = C.row_cnt[5];

                uint32_t sink_rb = 0u, dk_rb = 0u, dv_rb = 0u;
                const uint32_t sink_wt = !C.in_coal[3] ? agx_inkling2_tensor_wtype(layer.attn_sink_proj, &sink_rb) : 0u;
                uint32_t dk_wt = 0u, dv_wt = 0u;
                uint64_t dk_va = 0ull, dv_va = 0ull;
                if (!P.is_swa) {
                    if (eng->w4_model.k_conv_proj_f32_va[P.ip] != 0ull) {
                        dk_va = eng->w4_model.k_conv_proj_f32_va[P.ip];
                        dk_rb = eng->w4_model.k_conv_proj_f32_rb[P.ip];
                        dk_wt = AGX_WTYPE_F32;
                    } else {
                        dk_va = agx_tensor_gpu_va(layer.attn_k_conv_proj);
                        dk_wt = agx_inkling2_tensor_wtype(layer.attn_k_conv_proj, &dk_rb);
                    }
                    if (eng->w4_model.v_conv_proj_f32_va[P.ip] != 0ull) {
                        dv_va = eng->w4_model.v_conv_proj_f32_va[P.ip];
                        dv_rb = eng->w4_model.v_conv_proj_f32_rb[P.ip];
                        dv_wt = AGX_WTYPE_F32;
                    } else {
                        dv_va = agx_tensor_gpu_va(layer.attn_v_conv_proj);
                        dv_wt = agx_inkling2_tensor_wtype(layer.attn_v_conv_proj, &dv_rb);
                    }
                }

                const bool use_w61_mma = w61_attnin_m_ok && w61_st->layers[P.ip].valid;
                if (use_w61_mma) {
                    const auto & T = w61_st->layers[P.ip];
                    const uint32_t tail_rows = (!C.in_coal[3] ? 24u : 0u) + (!P.is_swa ? 64u : 0u);

                    // Dispatch tiny 3..11-WG tail FIRST with AGX_BARRIER_NONE so it overlaps 100% with the ~280 MMA WGs!
                    if (tail_rows > 0u) {
                        agx_w61_attnin_tail_push tpc{};
                        tpc.x_q_va         = L.x_q;
                        tpc.x_k_va         = same_qkv_inp ? L.x_q : L.x_k;
                        tpc.x_v_va         = same_qkv_inp ? L.x_q : L.x_v;
                        tpc.sink_proj_va   = !C.in_coal[3] ? agx_tensor_gpu_va(layer.attn_sink_proj) : 0ull;
                        tpc.sinks_va       = !C.in_coal[3] ? raw_va[3] : 0ull;
                        tpc.k_conv_proj_va = dk_va;
                        tpc.v_conv_proj_va = dv_va;
                        tpc.k_dyn_va       = !P.is_swa ? L.k_dyn : 0ull;
                        tpc.v_dyn_va       = !P.is_swa ? L.v_dyn : 0ull;
                        tpc.sink_wtype     = sink_wt;
                        tpc.sink_row_B     = sink_rb;
                        tpc.dyn_k_wtype    = dk_wt;
                        tpc.dyn_k_row_B    = dk_rb;
                        tpc.dyn_v_wtype    = dv_wt;
                        tpc.dyn_v_row_B    = dv_rb;
                        tpc.n_tokens       = M;
                        tpc.pad0           = 0u;
                        if (!agx_cdm_dispatch(stream, w61_st->k_w61_attnin_tail, (tail_rows + 7u) / 8u, 1u, 1u,
                                              &tpc, sizeof(tpc), AGX_BARRIER_NONE)) {
                            return false;
                        }
                    }

                    agx_w61_attnin_mma_push mpc{};
                    mpc.w_tile_va     = T.gpu_va;
                    mpc.x_q_f16_va    = L.x_q_f16;
                    mpc.x_k_f16_va    = same_qkv_inp ? L.x_q_f16 : L.x_k_f16;
                    mpc.x_v_f16_va    = same_qkv_inp ? L.x_q_f16 : L.x_v_f16;
                    mpc.qkv_buf_va    = slc->qkv_buf;
                    mpc.k_raw_va      = k_va_out;
                    mpc.v_raw_va      = v_va_out;
                    mpc.q_prefix_rows = C.q_prefix_rows;
                    mpc.wk_rows       = C.row_cnt[4];
                    mpc.wv_rows       = C.row_cnt[5];
                    mpc.n_tiles_q     = T.n_tiles_q;
                    mpc.n_tiles_k     = T.n_tiles_k;
                    mpc.total_tiles   = T.total_tiles;
                    mpc.M             = M;
                    mpc.pad0          = 0u;

                    if (!agx_cdm_dispatch(stream, w61_st->k_w61_attnin_mma_f16, T.total_tiles, 1u, 1u,
                                          &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    agx_w5_attn_in_push apc{};
                    apc.w_attn_in_va    = C.w_attn_in.gpu_va;
                    apc.x_q_va          = L.x_q;
                    apc.x_k_va          = same_qkv_inp ? L.x_q : L.x_k;
                    apc.x_v_va          = same_qkv_inp ? L.x_q : L.x_v;
                    apc.qkv_buf_va      = slc->qkv_buf;
                    apc.k_raw_va        = k_va_out;
                    apc.v_raw_va        = v_va_out;
                    apc.sink_proj_va    = !C.in_coal[3] ? agx_tensor_gpu_va(layer.attn_sink_proj) : 0ull;
                    apc.sinks_va        = !C.in_coal[3] ? raw_va[3] : 0ull;
                    apc.k_conv_proj_va  = dk_va;
                    apc.v_conv_proj_va  = dv_va;
                    apc.k_dyn_va        = !P.is_swa ? L.k_dyn : 0ull;
                    apc.v_dyn_va        = !P.is_swa ? L.v_dyn : 0ull;
                    apc.q_prefix_rows   = C.q_prefix_rows;
                    apc.wk_rows         = C.row_cnt[4];
                    apc.wv_rows         = C.row_cnt[5];
                    apc.total_coal_rows = C.total_coal_rows;
                    apc.sink_wtype      = sink_wt;
                    apc.sink_row_B      = sink_rb;
                    apc.dyn_k_wtype     = dk_wt;
                    apc.dyn_k_row_B     = dk_rb;
                    apc.dyn_v_wtype     = dv_wt;
                    apc.dyn_v_row_B     = dv_rb;
                    apc.n_tokens        = M;
                    apc.x_is_f16        = 1u;
                    apc.x_q_f16_va      = L.x_q_f16;
                    apc.x_k_f16_va      = same_qkv_inp ? L.x_q_f16 : L.x_k_f16;
                    apc.x_v_f16_va      = same_qkv_inp ? L.x_q_f16 : L.x_v_f16;
                    const uint32_t tot_rows = C.total_coal_rows + (!C.in_coal[3] ? 24u : 0u) + (!P.is_swa ? 64u : 0u);
                    const uint32_t attn_gx  = use_w48_attn_1024t ? ((tot_rows + 63u) / 64u)
                                            : ((use_w46_attn_512t || use_w52_attn_m48) ? ((tot_rows + 31u) / 32u)
                                            : (use_w46_attn_256t ? ((tot_rows + 15u) / 16u) : ((tot_rows + 7u) / 8u)));
                    if (!agx_cdm_dispatch(stream, k_attn_m, attn_gx, 1u, 1u,
                                          &apc, sizeof(apc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
                if (!prof_flush(prof_attn_in_ns)) return false;
            }

            // Stage 1a: Concurrent 40-WG QKV-Prep (AGX_BARRIER_NONE) + 24-head/2-tok uvec4 RelBias
            // Wave 41: For M=1 single-stream SWA with M1_TK4, compute SWA rel_bias + sink INLINE
            // inside M1_TK4 -> eliminates 40x k_w12_swa_rel_mask dispatches & 3.84 MB/tok F16 mask DRAM!
            const uint32_t mask_row_stride       = (P.n_kv + 7u) & ~7u;
            const size_t   mask_need_B           = (size_t) 24u * M * mask_row_stride * sizeof(uint16_t);
            static const bool w41_inline_rb_en = []() {
                const char * e = std::getenv("GGML_AGX_W41_INLINE_RB");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool     use_inline_swa_m1     = w41_inline_rb_en && (M == 1u) && (G.n_stream == 1u) && P.is_swa &&
                                                   P.has_banded_rel && (P.n_kv >= 128u) &&
                                                   (layer.attn_rel_bias->ne[0] > 0) && (layer.attn_rel_bias->ne[0] <= 32) &&
                                                   agx_kv_hybrid_m1_tk4_enabled();
            const bool     use_banded_swa_inline = !use_inline_swa_m1 && P.has_banded_rel && P.is_swa && (P.n_kv <= 4096u) &&
                                                   (mask_need_B <= L.kq_mask_f16_bytes);
            const bool     use_banded_table      = !use_inline_swa_m1 && P.has_banded_rel && !use_banded_swa_inline;
            const bool     use_slc_mask          = (!use_inline_swa_m1) && (!use_banded_table) && (mask_need_B <= L.kq_mask_f16_bytes);
            if (!use_slc_mask && !use_banded_table && G.n_stream > 1u) {
                return false;
            }
            const uint64_t kq_mask_va            = use_slc_mask ? L.kq_mask_f16 : P.graph_mask_va;
            const uint32_t kq_mask_stride        = use_slc_mask ? mask_row_stride : (P.graph_mask_nb1 / 2u);
            const bool     need_pack_qgate       = (raw_stride[1] != 3072u);
            const bool     need_pack_sinks       = use_banded_table && (raw_stride[3] != 24u);
            {
                agx_w4_qkv_prep_desc qd{};
                qd.q_raw_va            = raw_va[0];
                qd.k_raw_va            = raw_va[4];
                qd.v_raw_va            = raw_va[5];
                qd.r_raw_va            = raw_va[2];
                qd.sinks_va            = raw_va[3];
                qd.qgate_raw_va        = raw_va[1];
                qd.qgate_compact_va    = need_pack_qgate ? L.qgate_compact : 0ull;
                qd.k_dyn_va            = P.is_swa ? 0ull : L.k_dyn;
                qd.v_dyn_va            = P.is_swa ? 0ull : L.v_dyn;
                qd.q_clip_va           = agx_tensor_gpu_va(layer.attn_q_clip);
                qd.r_clip_va           = agx_tensor_gpu_va(layer.attn_rel_clip);
                qd.k_conv_w_va         = agx_tensor_gpu_va(layer.attn_k_conv);
                qd.v_conv_w_va         = agx_tensor_gpu_va(layer.attn_v_conv);
                qd.rel_bias_va         = agx_tensor_gpu_va(layer.attn_rel_bias);
                qd.inp_pos_va          = G.inp_pos_va;
                qd.r_l_va              = P.r_l_va;
                qd.s_copy_va           = G.s_copy_va;
                qd.k_cell_va           = P.cell_va[0];
                qd.v_cell_va           = P.cell_va[1];
                qd.k_store_va          = P.k_store_va;
                qd.v_store_va          = P.v_store_va;
                qd.k_idxs_va           = P.k_idxs_va;
                qd.v_idxs_va           = P.v_idxs_va;
                qd.q_out_va            = L.q_out;
                qd.r_out_va            = L.r_out;
                qd.rel_pos_va          = use_banded_swa_inline ? P.rel_pos_pack_va : P.rel_pos_va;
                qd.base_mask_va        = P.base_mask_va;
                qd.kq_mask_out_va      = kq_mask_va;
                qd.q_raw_stride_f32    = raw_stride[0];
                qd.k_raw_stride_f32    = raw_stride[4];
                qd.v_raw_stride_f32    = raw_stride[5];
                qd.r_raw_stride_f32    = raw_stride[2];
                qd.sinks_stride_f32    = raw_stride[3];
                qd.r_nb1_f32           = P.r_nb1_f32;
                qd.rollback_slots      = P.rollback_slots;
                qd.rollback_stride_f32 = P.rollback_stride_f32;
                qd.k_store_nb1_B       = P.k_store_nb1;
                qd.v_store_nb1_B       = P.v_store_nb1;
                qd.k_ids_nb0_B         = P.k_ids_nb0;
                qd.v_ids_nb0_B         = P.v_ids_nb0;
                qd.n_tokens            = M;
                qd.n_conv              = 4u;
                qd.n_rel               = (uint32_t) layer.attn_rel_bias->ne[0];
                qd.n_extent            = (uint32_t) (layer.attn_rel_bias->ne[1] - (G.rel_bias_padded[P.ip] ? 1 : 0));
                qd.n_kv                = P.n_kv;
                qd.n_kv_mask_stride    = kq_mask_stride;
                qd.rpos_nb1_B          = use_banded_swa_inline ? P.n_kv : P.rpos_nb1;
                qd.bmask_nb1_B         = P.bmask_nb1;
                uint32_t rb_tmp = 0u;
                qd.bias_wtype          = agx_inkling2_tensor_wtype(layer.attn_rel_bias, &rb_tmp);
                qd.bias_nb1_B          = rb_tmp;
                qd.flags               = (!P.is_swa ? AGX_W4_QKV_FLAG_IS_FULL_ATTN : 0u) |
                                         (P.k_rot_dim == 128u ? AGX_W4_QKV_FLAG_FWHT_K : 0u) |
                                         (P.k_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_K : 0u) |
                                         (P.v_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_V : 0u) |
                                         (use_banded_swa_inline ? AGX_W10_QKV_FLAG_BANDED_REL_PACK : 0u) |
                                         (P.kv_is_q8 ? AGX_W4_QKV_FLAG_KV_Q8_0 : 0u) |
                                         (P.k_ids_is_i64 ? AGX_W4_QKV_FLAG_K_IDS_I64 : 0u) |
                                         (P.v_ids_is_i64 ? AGX_W4_QKV_FLAG_V_IDS_I64 : 0u) |
                                         (P.bmask_is_f16 ? AGX_W4_QKV_FLAG_BASE_MASK_F16 : 0u) |
                                         (need_pack_qgate ? AGX_W4_QKV_FLAG_PACK_QGATE : 0u) |
                                         (G.is_multi_seq ? AGX_W15_QKV_FLAG_MULTI_SEQ : 0u) |
                                         (G.n_stream > 1u ? AGX_W15_QKV_FLAG_SPLIT_STREAM : 0u);
                qd.r_splits            = 1u;
                qd.conv_res_scale      = 1.0f / std::sqrt((float) ((P.is_swa ? 1u : 2u) * 4u + 1u));
                qd.qk_clip             = hp.f_qk_clip;
                qd.rel_clip            = hp.f_relative_clip;
                qd.rms_eps             = hp.f_norm_rms_eps;
                qd.log_scale_alpha     = hp.f_log_scale_alpha;
                qd.inv_log_floor       = 1.0f / (float) hp.n_log_scale_floor;

                void * d_cpu = nullptr;
                uint64_t d_va = 0ull;
                if (mk_profile) {
                    static_assert(sizeof(qd) <= (PROF_ARGS_TOTAL_B - PROF_ARGS_QD_OFF), "qd fits in tail slot");
                    d_cpu = static_cast<uint8_t *>(eng->prof_args_bo->cpu_ptr) + PROF_ARGS_QD_OFF;
                    d_va  = eng->prof_args_bo->gpu_va + PROF_ARGS_QD_OFF;
                } else {
                    d_va = agx_cdm_alloc_args(stream, sizeof(qd), 16, &d_cpu);
                }
                if (!d_va || !d_cpu) return false;
                std::memcpy(d_cpu, &qd, sizeof(qd));
                agx_w4_desc_va_push pc{ d_va };

                static const uint32_t w43_m1_ctrl_mask = []() -> uint32_t {
                    const char * e = std::getenv("GGML_AGX_W43_M1_CTRL");
                    if (!e || !*e) return 0x1Du;
                    return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
                }();
                const agx_kernel * k_qkv_prep = (M == 1u && ((w43_m1_ctrl_mask & 4u) != 0u) && eng->k_w43_qkv_prep_m1)
                                              ? eng->k_w43_qkv_prep_m1
                                              : ((M >= 5u && M <= 8u && ((w52_nonmoe & 0x08u) != 0u) && eng->k_w52_qkv_prep_m8)
                                              ? eng->k_w52_qkv_prep_m8
                                              : eng->k_w12_qkv_prep);
                if (w61_auto_barrier && !use_inline_swa_m1) {
                    const agx_cdm_buf_access qkv_reads[] = {
                        { raw_va[0], (uint64_t) M * raw_stride[0] * sizeof(float) },
                        { raw_va[4], (uint64_t) M * raw_stride[4] * sizeof(float) },
                        { raw_va[5], (uint64_t) M * raw_stride[5] * sizeof(float) },
                    };
                    const agx_cdm_buf_access qkv_writes[] = {
                        { L.q_out, (uint64_t) M * 24u * 128u * sizeof(float) },
                        { need_pack_qgate ? L.qgate_compact : L.q_out, (uint64_t) M * 24u * 128u * sizeof(float) },
                    };
                    agx_cdm_assert_disjoint(stream, qkv_reads, 3u, qkv_writes, need_pack_qgate ? 2u : 1u, "qkv_prep");
                }
                if (!agx_cdm_dispatch(stream, k_qkv_prep, 40u, 1u, 1u,
                                      &pc, sizeof(pc),
                                      use_inline_swa_m1 ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_NONE)) {
                    return false;
                }
                if (!prof_flush(prof_qkv_ns)) return false;
                if (use_inline_swa_m1) {
                    // Wave 41: SWA rel_bias + sink computed inline inside M1_TK4 (0 swa_rel_mask dispatches!)
                } else if (use_banded_table) {
                    w12_rel_table_m_push rtpc{};
                    rtpc.desc_va      = d_va;
                    rtpc.dst_va       = P.rel_table_va;
                    rtpc.sinks_dst_va = need_pack_sinks ? L.sinks_compact : 0ull;
                    rtpc.eff_rows     = P.rel_table_len;
                    if (w61_auto_barrier) {
                        const agx_cdm_buf_access rel_reads[] = {
                            { raw_va[2], (uint64_t) M * raw_stride[2] * sizeof(float) },
                            { raw_va[3], (uint64_t) M * raw_stride[3] * sizeof(float) },
                        };
                        const agx_cdm_buf_access rel_writes[] = {
                            { P.rel_table_va, (uint64_t) 24u * M * P.rel_table_len * sizeof(uint16_t) },
                            { need_pack_sinks ? L.sinks_compact : P.rel_table_va, (uint64_t) M * 24u * sizeof(float) },
                        };
                        agx_cdm_assert_disjoint(stream, rel_reads, 2u, rel_writes, need_pack_sinks ? 2u : 1u, "rel_bias_table");
                    }
                    if (M == 1u && ((w45_m1_mask & 16u) != 0u) && eng->k_w45_rel_bias_table_m1) {
                        if (!agx_cdm_dispatch(stream, eng->k_w45_rel_bias_table_m1,
                                              (P.rel_table_len + 127u) / 128u, 1u, 24u,
                                              &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                            return false;
                        }
                    } else if (M >= 2u && M <= 8u && ((agx_w50_m48_mask() & 0x02u) != 0u) && eng->k_w50_rel_bias_table_m28) {
                        if (!agx_cdm_dispatch(stream, eng->k_w50_rel_bias_table_m28,
                                              (P.rel_table_len + 127u) / 128u, (M + 1u) / 2u, 24u,
                                              &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                } else if (M == 1u && ((w43_m1_ctrl_mask & 16u) != 0u) && eng->k_w43_swa_rel_mask_m1) {
                    if (!agx_cdm_dispatch(stream, eng->k_w43_swa_rel_mask_m1,
                                          (P.n_kv + 127u) / 128u, 1u, 24u,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else if (M >= 2u && M <= 8u && ((agx_w50_m48_mask() & 0x02u) != 0u) && eng->k_w50_swa_rel_mask_m28) {
                    if (!agx_cdm_dispatch(stream, eng->k_w50_swa_rel_mask_m28,
                                          (P.n_kv + 127u) / 128u, M, 24u,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    return false;
                }
                if (!prof_flush(prof_rel_ns)) return false;
            }

            // Stage 1b: FlashAttention (+ fused FWHT64 + sigmoid(qgate) + OUT_F16!) -> slc->attn_out
            const uint64_t     qgate_cont_va  = need_pack_qgate ? L.qgate_compact : raw_va[1];
            const agx_kernel * k_w31_wo_f16   = (M == 1u && eng->k_w9_q8_gemv_m1_f16) ? eng->k_w9_q8_gemv_m1_f16
                                              : ((M <= 3u && eng->k_w9_q8_gemv_m3_f16) ? eng->k_w9_q8_gemv_m3_f16
                                              : ((M <= 4u) ? eng->k_w9_q8_gemv_m4_f16
                                              : ((M == 5u) ? eng->k_w9_q8_gemv_m5_f16
                                              : ((M == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
                                              : ((M == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                                                       : eng->k_w9_q8_gemv_m8_f16)))));
            const bool         wo_q8_3072     = (layer.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D);
            const bool         wo_nvfp4_3072  = (M == 1u) && (layer.wo->type == GGML_TYPE_NVFP4) &&
                                                agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D) &&
                                                (eng->k_w39_nvfp4_wo_m1_f16 != nullptr);
            const bool         use_w55_wo_mma = (M >= 2u && M <= 8u) && ((w55_mma_mask & 0x01u) != 0u) &&
                                                (eng->k_w55_nvfp4_wo_m28_mma_f16 != nullptr);
            const agx_kernel * k_w52_wo_fp4   = use_w55_wo_mma ? eng->k_w55_nvfp4_wo_m28_mma_f16 : nullptr;
            const bool         wo_nvfp4_w52   = use_w55_wo_mma &&
                                                (layer.wo->type == GGML_TYPE_NVFP4) &&
                                                agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D);
            const bool         use_w31_wo_f16 = wo_q8_3072 && (k_w31_wo_f16 != nullptr);
            const bool         use_w39_wo_fp4 = wo_nvfp4_3072;
            const bool         use_w52_wo_fp4 = wo_nvfp4_w52;
            const bool         use_wo_out_f16 = use_w31_wo_f16 || use_w39_wo_fp4 || use_w52_wo_fp4;
            {
                const uint32_t n_str = G.n_stream;
                const uint64_t sinks_base_va = need_pack_sinks ? L.sinks_compact : raw_va[3];
                if (n_str > 1u) {
                    // Wave 15d: 1-Dispatch, 1-STRONG_USC-Barrier Lock-Free Split-K GQA=3 Multi-Stream FA!
                    // Replaces M*2 serial dispatches/barriers with 1 dispatch + 1 STRONG_USC barrier
                    // (Batch 4x: -336 FA disp/-432 bar; Batch 8x: -720 FA disp/-912 bar) + 3.0x KV reuse
                    // + back-to-back K+V+mask DRAM overlap + 160-WG Batch 2x saturation!
                    const uint32_t kv_q8 = P.kv_is_q8 ? 1u : 0u;
                    if (!agx_i2_ensure_w15d_batch_fa(eng, kv_q8)) {
                        return false;
                    }
                    const uint32_t n_splits = choose_w15d_batch_fa_splits(P.n_kv, n_str);
                    agx_w15_batch_fa_push bfa{};
                    bfa.q_va            = L.q_out;
                    bfa.k_va            = P.k_va;
                    bfa.v_va            = P.v_va;
                    bfa.q_gate_va       = qgate_cont_va;
                    bfa.out_va          = slc->attn_out;
                    bfa.partial_va      = eng->va_batch_fa_part;
                    bfa.done_cnt_va     = eng->va_batch_fa_cnt;
                    bfa.n_streams       = n_str;
                    bfa.n_kv            = P.n_kv;
                    bfa.n_splits        = n_splits;
                    bfa.flags           = (P.v_rot_dim == 64u ? AGX_W15_BFA_FLAG_FWHT64 : 0u) |
                                          (use_wo_out_f16 ? AGX_W15_BFA_FLAG_OUT_F16 : 0u);
                    bfa.k_nb1           = P.k_nb1;
                    bfa.k_nb2           = P.k_nb2;
                    bfa.k_nb3           = P.k_nb3;
                    bfa.v_nb1           = P.v_nb1;
                    bfa.v_nb2           = P.v_nb2;
                    bfa.v_nb3           = P.v_nb3;
                    bfa.kq_scale        = 1.0f / std::sqrt(128.0f);
                    if (use_banded_table) {
                        bfa.flags          |= AGX_W15_BFA_FLAG_BANDED_REL |
                                              (P.bmask_is_f16 ? AGX_W15_BFA_FLAG_BMASK_F16 : 0u);
                        bfa.mask_va         = P.base_mask_va;
                        bfa.mask_nb3_B      = P.bmask_nb1;
                        bfa.rel_table_va    = P.rel_table_va;
                        bfa.rel_pos_pack_va = P.rel_pos_pack_va;
                        bfa.sinks_va        = sinks_base_va;
                        bfa.rel_extent      = P.rel_extent;
                        bfa.rel_table_len   = P.rel_table_len;
                    } else {
                        bfa.flags          |= AGX_W15_BFA_FLAG_REL_TABLE_SINK;
                        bfa.mask_va         = kq_mask_va;
                        bfa.mask_nb3_B      = kq_mask_stride * sizeof(uint16_t);
                        bfa.mask_head_nb_B  = M * kq_mask_stride * sizeof(uint16_t);
                    }
                    if (!agx_cdm_dispatch(stream, eng->k_w15d_batch_fa[kv_q8], 8u, n_str, n_splits,
                                          &bfa, sizeof(bfa), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    agx_attn_stage_args attn{};
                    attn.n_tokens      = M;
                    attn.n_kv          = P.n_kv;
                    attn.n_head_q      = 24u;
                    attn.n_head_kv     = 8u;
                    attn.head_dim      = 128u;
                    attn.kq_scale      = 1.0f / std::sqrt(128.0f);
                    attn.flags         = (P.v_rot_dim == 64u ? AGX_ATTN_FLAG_FWHT64 : 0u) |
                                         AGX_ATTN_FLAG_QGATE_F32 |
                                         (use_wo_out_f16 ? AGX_ATTN_FLAG_OUT_F16 : 0u);
                    attn.q_va          = L.q_out;
                    attn.q_nb1         = 24u * 128u * sizeof(float);
                    attn.q_nb2         = 128u * sizeof(float);
                    attn.out_va        = slc->attn_out;
                    attn.q_gate_va     = qgate_cont_va;
                    attn.ext_k_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                    attn.ext_v_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                    attn.ext_k_va      = P.k_va;
                    attn.ext_v_va      = P.v_va;
                    attn.ext_k_nb1     = P.k_nb1;
                    attn.ext_k_nb2     = P.k_nb2;
                    attn.ext_v_nb1     = P.v_nb1;
                    attn.ext_v_nb2     = P.v_nb2;
                    if (use_inline_swa_m1) {
                        uint32_t rb_nb1_B = 0u;
                        const uint32_t rb_wtype = agx_inkling2_tensor_wtype(layer.attn_rel_bias, &rb_nb1_B);
                        attn.flags             |= AGX_ATTN_FLAG_INLINE_REL_BIAS |
                                                  AGX_ATTN_FLAG_SINK_PER_TOK_HEAD |
                                                  (P.bmask_is_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32);
                        attn.n_rel_extent       = (uint32_t) (layer.attn_rel_bias->ne[1] - (G.rel_bias_padded[P.ip] ? 1 : 0));
                        attn.rel_pos_pack_va    = P.rel_pos_pack_va;
                        attn.rel_cp_off         = 0u;
                        attn.rel_qp_off         = P.n_kv;
                        attn.rel_tm_off         = P.n_kv + M;
                        attn.sinks_va           = raw_va[3];
                        attn.kq_mask_va         = P.base_mask_va;
                        attn.ext_mask_nb1       = P.bmask_nb1;
                        attn.ext_mask_nb2       = 0u;
                        attn.ext_mask_ne2       = 1u;
                        attn.inline_rel_bias_va = agx_tensor_gpu_va(layer.attn_rel_bias);
                        attn.inline_rcur_va     = raw_va[2];
                        attn.inline_rclip_va    = agx_tensor_gpu_va(layer.attn_rel_clip);
                        attn.inline_n_rel       = (uint32_t) layer.attn_rel_bias->ne[0];
                        attn.inline_bias_wtype  = rb_wtype;
                        attn.inline_bias_nb1    = rb_nb1_B;
                        attn.inline_rel_clip    = hp.f_relative_clip;
                    } else if (use_banded_table) {
                        attn.flags          |= AGX_ATTN_FLAG_BANDED_REL_BIAS |
                                               AGX_ATTN_FLAG_SINK_PER_TOK_HEAD |
                                               (P.bmask_is_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32);
                        attn.n_rel_extent    = P.rel_extent;
                        attn.rel_table_len   = P.rel_table_len;
                        attn.rel_table_va    = P.rel_table_va;
                        attn.rel_pos_pack_va = P.rel_pos_pack_va;
                        attn.rel_cp_off      = 0u;
                        attn.rel_qp_off      = P.n_kv;
                        attn.rel_tm_off      = P.n_kv + M;
                        attn.sinks_va        = sinks_base_va;
                        attn.kq_mask_va      = P.base_mask_va;
                        attn.ext_mask_nb1    = P.bmask_nb1;
                        attn.ext_mask_nb2    = 0u;
                        attn.ext_mask_ne2    = 1u;
                    } else {
                        attn.flags          |= AGX_ATTN_FLAG_HAS_MASK_F16 | AGX_ATTN_FLAG_REL_TABLE_SINK;
                        attn.kq_mask_va      = kq_mask_va;
                        attn.ext_mask_nb1    = kq_mask_stride * sizeof(uint16_t);
                        attn.ext_mask_nb2    = M * kq_mask_stride * sizeof(uint16_t);
                        attn.ext_mask_ne2    = 24u;
                    }
                    if (!agx_kv_hybrid_dispatch_full_attn(kv_pool, stream, attn, AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
                if (!prof_flush(P.is_swa ? prof_fa_swa_ns : prof_fa_full_ns)) return false;
            }

            // Stage 1c: W_o GEMM (Wave 58 Q8_0 M=1 & Direct-Reg MMA M=2..8 / Wave 31 Q8_0 / Wave 55 NVFP4)
            if (use_w31_wo_f16) {
                const uint32_t w58_q8 = agx_w58_q8_mask();
                if (M == 1u && ((w58_q8 & 0x01u) != 0u) && eng->k_w58_q8_wo_m1_f16 != nullptr) {
                    agx_w39_nvfp4_gemv_push wpc{};
                    wpc.w_va = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va = slc->attn_out;
                    wpc.y_va = L.x_k;
                    wpc.N    = D;
                    wpc.K    = 3072u;
                    if (!agx_cdm_dispatch(stream, eng->k_w58_q8_wo_m1_f16, (D + 15u) / 16u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else if (M >= 2u && M <= 8u && ((w58_q8 & 0x02u) != 0u) && eng->k_w58_q8_wo_m28_mma_f16 != nullptr) {
                    agx_w50_nvfp4_mma_push wpc{};
                    wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va     = slc->attn_out;
                    wpc.y_va     = L.x_k;
                    wpc.M        = M;
                    wpc.N        = D;
                    wpc.K        = 3072u;
                    wpc.x_stride = 3072u;
                    wpc.y_stride = D;
                    if (!agx_cdm_dispatch(stream, eng->k_w58_q8_wo_m28_mma_f16, (D + 15u) / 16u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    agx_w9_q8_gemv_m_push wpc{};
                    wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va     = slc->attn_out;
                    wpc.y_va     = L.x_k;
                    wpc.M        = M;
                    wpc.N        = D;
                    wpc.K        = 3072u;
                    wpc.x_stride = 3072u;
                    wpc.y_stride = D;
                    if (!agx_cdm_dispatch(stream, k_w31_wo_f16, D / 8u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
            } else if (use_w39_wo_fp4) {
                agx_w39_nvfp4_gemv_push wpc{};
                wpc.w_va = agx_tensor_gpu_va(layer.wo);
                wpc.x_va = slc->attn_out;
                wpc.y_va = L.x_k;
                wpc.N    = D;
                wpc.K    = 3072u;
                if (!agx_cdm_dispatch(stream, eng->k_w39_nvfp4_wo_m1_f16, (D + 15u) / 16u, 1u, 1u,
                                      &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else if (use_w52_wo_fp4) {
                agx_w50_nvfp4_mma_push wpc{};
                wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                wpc.x_va     = slc->attn_out;
                wpc.y_va     = L.x_k;
                wpc.M        = M;
                wpc.N        = D;
                wpc.K        = 3072u;
                wpc.x_stride = 3072u;
                wpc.y_stride = D;
                if (!agx_cdm_dispatch(stream, k_w52_wo_fp4, (D + 15u) / 16u, 1u, 1u,
                                      &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                if (!dispatch_dense_mm(ctx, stream, layer.wo, slc->attn_out, L.x_k, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
            if (!prof_flush(prof_wo_ns)) return false;

            // Stage 1c (Fused W_o) + Stage 2a + FFN Loop Ctrl + Stage 2b (Router):
            // Wave 17: Zero-SENSE_BARRIER, 32-ActSG hardware-scheduled pipeline (replaces 256T HM=3)
            if (use_ctrl_bf16) {
                const uint32_t w56_fuse = agx_w56_fuse_mask();
                const uint64_t hm3_sync_va = ((M == 1u && hp.n_expert <= 128u) ||
                                              (M >= 2u && M <= 8u && (((w52_nonmoe & 0x04u) != 0u) || ((w56_fuse & 0x02u) != 0u))))
                                           ? eng->va_hm_sync : 0ull;
                if (!agx_w17_hm3_dispatch(stream, &eng->w17_hm3, w5m_descs_gpu_va, v, M, P.has_loop,
                                          AGX_BARRIER_STRONG_USC, hm3_sync_va,
                                          mk_profile ? &prof_hm3 : nullptr, hp.n_expert)) {
                    return false;
                }
            }
            if (mk_profile && slc->cpu_base) {
                const int32_t * topk_cpu = reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(slc->cpu_base) + (slc->router_topk - slc->base_va));
                uint64_t seen[4] = { 0ull, 0ull, 0ull, 0ull };
                uint32_t uniq = 0u;
                const uint32_t total_a = M * hp.n_expert_used;
                for (uint32_t a = 0u; a < total_a; ++a) {
                    const int32_t eid = topk_cpu[a];
                    if (eid >= 0 && (uint32_t) eid < hp.n_expert && (uint32_t) eid < 256u) {
                        const uint32_t w = (uint32_t) eid >> 6u;
                        const uint64_t b = 1ull << ((uint32_t) eid & 63u);
                        if ((seen[w] & b) == 0ull) {
                            seen[w] |= b;
                            uniq++;
                        }
                    }
                }
                prof_uniq_sum += uniq;
                if (uniq < prof_uniq_min) prof_uniq_min = uniq;
                if (uniq > prof_uniq_max) prof_uniq_max = uniq;
            }

            // Stage 2c + Stage 3a: Fused 2-Stage MoE (gate_up+SiTU -> slc->moe_inter -> down+wsum -> L.moe_out)
            {
                agx_weight_layout gu_layout = AGX_WEIGHT_F32, dn_layout = AGX_WEIGHT_F32;
                if (!agx_gemm_infer_weight_layout(layer.ffn_gate_up_exps, &gu_layout) ||
                    !agx_gemm_infer_weight_layout(layer.ffn_down_exps,    &dn_layout)) {
                    return false;
                }
                const uint64_t gu_slice = agx_tensor_is_repacked(layer.ffn_gate_up_exps)
                    ? agx_repack_slice_stride(layer.ffn_gate_up_exps->type, layer.ffn_gate_up_exps->ne[0], layer.ffn_gate_up_exps->ne[1])
                    : (uint64_t) layer.ffn_gate_up_exps->nb[2];
                const uint64_t dn_slice = agx_tensor_is_repacked(layer.ffn_down_exps)
                    ? agx_repack_slice_stride(layer.ffn_down_exps->type, layer.ffn_down_exps->ne[0], layer.ffn_down_exps->ne[1])
                    : (uint64_t) layer.ffn_down_exps->nb[2];

                const bool use_moe_x_f16 = (M >= 1u) &&
                    (gu_layout == AGX_WEIGHT_NVFP4_REPACKED || gu_layout == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (dn_layout == AGX_WEIGHT_NVFP4_REPACKED || dn_layout == AGX_WEIGHT_Q8_0_REPACKED);
                agx_moe_stage_args margs{};
                margs.n_tokens         = M;
                margs.n_embd           = D;
                margs.n_ff             = hp.n_ff_exp;
                margs.n_expert         = hp.n_expert;
                margs.top_k            = hp.n_expert_used;
                margs.act_op           = AGX_MOE_ACT_SITU;
                margs.situ_beta        = hp.situ_beta;
                margs.situ_linear_beta = hp.situ_linear_beta;
                margs.exp_scale0       = 1.0f;
                margs.ffn_x_va         = use_moe_x_f16 ? L.x_q_f16 : L.x_q;
                margs.topk_ids_va      = slc->router_topk;
                margs.ids_row_stride   = hp.n_expert_used;
                margs.topk_w_va        = slc->router_topk_w;
                margs.moe_out_va       = L.moe_out;
                margs.gate_up_va       = agx_tensor_gpu_va(layer.ffn_gate_up_exps);
                margs.down_va          = agx_tensor_gpu_va(layer.ffn_down_exps);
                margs.gate_up_slice_B  = gu_slice;
                margs.down_slice_B     = dn_slice;
                margs.gate_up_layout   = gu_layout;
                margs.down_layout      = dn_layout;
                margs.gate_up_scale_va = layer.ffn_gate_up_exps_s ? agx_tensor_gpu_va(layer.ffn_gate_up_exps_s) : 0ull;
                margs.down_scale_va    = layer.ffn_down_exps_s    ? agx_tensor_gpu_va(layer.ffn_down_exps_s)    : 0ull;
                margs.x_is_f16         = use_moe_x_f16;
                margs.accumulate_out   = false;
                margs.moe_inter_va      = slc->moe_inter;
                margs.res_va            = 0ull;
                margs.post_conv_desc_va = s6_post_conv_v[v]
                    ? (w5m_descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc))
                    : 0ull;
                margs.grp_precomputed   = moe_grp_fused_v[v];
                margs.skip_down_reduce  = moe_red_fused_v[v];
                if (!agx_moe_dispatch_fused_situ_down(moe_runner, stream, margs, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                if (!prof_flush(prof_moe_other_ns)) return false;
            }

            // Stage 3b -> NEXT PASS Stage 0a FUSED:
            // Wave 17: Zero-SENSE_BARRIER, 32-ActSG hardware-scheduled pipeline (replaces 256T HM=4)
            const bool next_has_loop = (v < 47u && G.passes[v + 1u].has_loop);
            if (use_ctrl_bf16) {
                const uint64_t hm4_sync_va = ((M == 1u) ||
                                              (M >= 2u && M <= 8u && ((w52_nonmoe & 0x04u) != 0u)))
                                           ? eng->va_hm_sync : 0ull;
                if (!agx_w17_hm4_dispatch(stream, &eng->w17_hm4, w5m_descs_gpu_va, v, M, next_has_loop,
                                          hm4_sync_va, s6_post_conv_v[v],
                                          mk_profile ? &prof_hm4 : nullptr)) {
                    return false;
                }
            }
            if (!emit_layer_inp_stores(P.layer_inp_stores, mdescs[v].next_cur_va)) {
                return false;
            }
            // Wave 64 Phase B: Scatter ping-pong slot (v & 1) to P.states_extra_dst_va (disjoint rows of r_l[il]).
            // Overlaps with next visit's attn_in (which uses slot ((v + 1) & 1) and r_l[il']), drained before lm_head/graph exit.
            if (P.states_extra_n > 0u) {
                const uint32_t n_extra_elems = P.states_extra_n * P.states_extra_elems;
                copy_f32_push cp{ extra_buf_va, P.states_extra_dst_va, n_extra_elems, 0u };
                if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (n_extra_elems + 255u) / 256u, 1u, 1u,
                                      &cp, sizeof(cp), AGX_BARRIER_NONE)) {
                    return false;
                }
            }
            if (v == 47u && !emit_layer_inp_stores(G.out_norm_stores, L.x_q)) {
                return false;
            }
            if (!prof_flush(prof_hm4.s0_ns)) return false;
        }
    }

    // ------------------------------------------------------------------------
    // Final: Optional inp_out_ids Gather + Q8_0 LM Head + Softcap/Trunc -> result_output
    // ------------------------------------------------------------------------
    uint64_t lm_in_va     = L.x_q;
    uint64_t lm_in_f16_va = L.x_q_f16;
    bool     lm_f16_ready = true;
    if (G.inp_out_ids_va != 0ull) {
        const bool emit_lm_f16 = (G.n_out >= 1u && G.n_out <= 8u);
        w4_gather_f32_push gp{};
        gp.src_va     = L.x_q;
        gp.ids_va     = G.inp_out_ids_va;
        gp.dst_va     = L.x_k;
        gp.dst2_va    = G.result_norm_va;
        gp.n_embd     = D;
        gp.n_out      = G.n_out;
        gp.dst_f16_va = emit_lm_f16 ? L.x_k_f16 : 0ull;
        if (!agx_cdm_dispatch(stream, eng->k_w4_gather_f32, (D + 255u) / 256u, G.n_out, 1u,
                              &gp, sizeof(gp), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        lm_in_va     = L.x_k;
        lm_in_f16_va = L.x_k_f16;
        lm_f16_ready = emit_lm_f16;
    } else if (G.result_norm_va != 0ull) {
        copy_f32_push cp{ L.x_q, G.result_norm_va, G.n_out * D, 0u };
        if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (G.n_out * D + 255u) / 256u, 1u, 1u,
                              &cp, sizeof(cp), AGX_BARRIER_NONE)) {
            return false;
        }
    }

    const bool has_greedy_epilogue = !G.greedy_writes.empty() || !G.logits_copies.empty();
    const agx_barrier_mode lm_final_bar = has_greedy_epilogue ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_MEMORY_HOST;

    bool ran_fused_lm_softcap = false;
    {
        static const uint32_t w46_lm_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W46_M1");
            if (!e || !*e) return 0x5Fu;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        agx_weight_layout lm_layout = AGX_WEIGHT_F32;
        if (!agx_gemm_infer_weight_layout(W.output, &lm_layout)) return false;
        const agx_kernel * k_lm_sc = (G.n_out == 1u && eng->k_w12_q8_lm_softcap_m1_f16)
                                   ? eng->k_w12_q8_lm_softcap_m1_f16
                                   : ((G.n_out <= 3u && eng->k_w12_q8_lm_softcap_m3_f16)
                                       ? eng->k_w12_q8_lm_softcap_m3_f16
                                       : ((G.n_out <= 4u) ? eng->k_w12_q8_lm_softcap_m4_f16
                                       : ((G.n_out == 5u && eng->k_w12_q8_lm_softcap_m5_f16)
                                           ? eng->k_w12_q8_lm_softcap_m5_f16
                                           : eng->k_w12_q8_lm_softcap_m8_f16)));
        if (G.n_out == 1u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && ((w46_lm_mask & 8u) != 0u) &&
            eng->k_w46_q8_lm_softcap_m1_f16 != nullptr && G.result_output_va != 0ull) {
            // Wave 46 (Bit 3b): lane8 full-block Q8_0_8BLK LM Head + Softcap (16 rows/WG, ping-pong prefetch!)
            agx_w39_nvfp4_gemv_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w46_q8_lm_softcap_m1_f16, (hp.n_vocab_unpadded + 15u) / 16u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 2u && G.n_out <= 8u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && ((agx_w58_q8_mask() & 0x04u) != 0u) &&
            eng->k_w58_q8_lm_softcap_m28_mma_f16 != nullptr && G.result_output_va != 0ull) {
            // Wave 58 Bit 2: Direct-Reg ZERO-SRAM f32matmad8x8 Q8_0_8BLK LM Head + Softcap + Vocab Truncation
            agx_w50_nvfp4_mma_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w58_q8_lm_softcap_m28_mma_f16, (hp.n_vocab_unpadded + 15u) / 16u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 1u && G.n_out <= 8u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && k_lm_sc != nullptr && G.result_output_va != 0ull) {
            // Fused LM Head + Softcap + Vocab Truncation (-1 dispatch, -1 STRONG_USC, -6.44 MB DRAM)
            agx_w9_q8_gemv_m_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, k_lm_sc, (hp.n_vocab_unpadded + 7u) / 8u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out == 1u &&
                   lm_layout == AGX_WEIGHT_NVFP4_REPACKED && lm_f16_ready &&
                   (D % 64u) == 0u && eng->k_w46_nvfp4_lm_softcap_m1_f16 != nullptr &&
                   G.result_output_va != 0ull) {
            // Wave 46 (Bit 3a): Fused NVFP4 LM Head + Softcap + Vocab Truncation
            const agx_kernel * k_lm_fp4 = eng->k_w46_nvfp4_lm_softcap_m1_f16;
            agx_w39_nvfp4_gemv_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, k_lm_fp4, (hp.n_vocab_unpadded + 63u) / 64u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 2u && G.n_out <= 8u &&
                   lm_layout == AGX_WEIGHT_NVFP4_REPACKED && lm_f16_ready &&
                   (D % 64u) == 0u && ((agx_w56_fuse_mask() & 0x01u) != 0u) &&
                   eng->k_w56_nvfp4_lm_softcap_m28_mma_f16 != nullptr &&
                   G.result_output_va != 0ull) {
            // Wave 56 Bit 0: Direct-Reg ZERO-SRAM-K-Loop f32matmad8x8 NVFP4 LM Head + Softcap + Vocab Truncation
            agx_w50_nvfp4_mma_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w56_nvfp4_lm_softcap_m28_mma_f16, (hp.n_vocab_unpadded + 63u) / 64u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;

        } else {
            agx_gemm_desc d{};
            d.w_va         = agx_tensor_gpu_va(W.output);
            d.x_va         = lm_in_va;
            d.y_va         = G.lm_head_pad_va;
            d.M            = G.n_out;
            d.N            = hp.n_vocab_padded;
            d.K            = D;
            d.layout       = lm_layout;
            d.prec_f32     = (lm_layout != AGX_WEIGHT_NVFP4_REPACKED);
            d.post_barrier = AGX_BARRIER_STRONG_USC;
            if (!agx_gemm_dispatch(ctx, stream, d)) {
                return false;
            }
        }
    }

    if (!ran_fused_lm_softcap && !agx_inkling2_dispatch_softcap_argmax(eng, stream,
            G.lm_head_pad_va, G.result_output_va, 0ull,
            hp.n_vocab_unpadded, hp.n_vocab_padded, G.n_out,
            hp.f_final_logit_softcapping, false, lm_final_bar)) {
        return false;
    }
    if (!prof_flush(prof_lm_ns)) return false;

    // Wave 15: Optional -bs backend greedy sampling epilogue (0 extra submits, 1 lock-free SLC-hot dispatch!)
    if (!G.logits_copies.empty()) {
        for (size_t i = 0; i < G.logits_copies.size(); ++i) {
            const auto & lc = G.logits_copies[i];
            const bool is_last_ep = (i + 1u == G.logits_copies.size()) && G.greedy_writes.empty();
            const uint64_t logits_row_B = (uint64_t) hp.n_vocab_unpadded * sizeof(float);
            copy_f32_push cp{
                G.result_output_va + (uint64_t) lc.row * logits_row_B,
                lc.dst_va, hp.n_vocab_unpadded, 0u
            };
            if (w61_auto_barrier) {
                agx_cdm_auto_barrier(stream,
                                     { { cp.src_va, logits_row_B } },
                                     { { cp.dst_va, logits_row_B } });
            }
            if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (hp.n_vocab_unpadded + 255u) / 256u, 1u, 1u,
                                  &cp, sizeof(cp), is_last_ep ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE)) {
                return false;
            }
        }
    }
    if (!G.greedy_writes.empty()) {
        if (!eng->k_w15_greedy_argmax || G.n_out == 0u || G.n_out > AGX_SLC_ARENA_MAX_M) {
            return false;
        }
        void * wl_cpu = nullptr;
        const size_t wl_B = G.greedy_writes.size() * sizeof(w15_greedy_write_entry);
        const uint64_t wl_va = agx_cdm_alloc_args(stream, wl_B, 16u, &wl_cpu);
        if (!wl_va || !wl_cpu) return false;
        std::memcpy(wl_cpu, G.greedy_writes.data(), wl_B);

        uint64_t rb_va = 0ull;
        if (G.has_greedy_row_bias) {
            void * rb_cpu = nullptr;
            const size_t rb_B = (size_t) G.n_out * sizeof(w15_greedy_row_bias);
            rb_va = agx_cdm_alloc_args(stream, rb_B, 16u, &rb_cpu);
            if (!rb_va || !rb_cpu) return false;
            std::memcpy(rb_cpu, G.greedy_row_bias, rb_B);
        }

        w15_greedy_argmax_push gpc{};
        gpc.logits_va   = G.result_output_va;
        gpc.part_val_va = eng->va_part_val;
        gpc.part_idx_va = eng->va_part_idx;
        gpc.done_cnt_va = eng->va_argmax_cnt;
        gpc.writes_va   = wl_va;
        gpc.row_bias_va = rb_va;
        gpc.n_vocab     = hp.n_vocab_unpadded;
        gpc.n_out       = G.n_out;
        gpc.n_splits    = 40u;
        gpc.n_writes    = (uint32_t) G.greedy_writes.size();
        if (w61_auto_barrier) {
            const uint64_t logits_tot_B = (uint64_t) G.n_out * hp.n_vocab_unpadded * sizeof(float);
            agx_cdm_auto_barrier(stream,
                                 { { gpc.logits_va, logits_tot_B } },
                                 { { gpc.part_val_va, (uint64_t) G.n_out * 64u * sizeof(float) },
                                   { gpc.part_idx_va, (uint64_t) G.n_out * 64u * sizeof(float) } });
        }
        if (!agx_cdm_dispatch(stream, eng->k_w15_greedy_argmax, 40u, G.n_out, 1u,
                              &gpc, sizeof(gpc), AGX_BARRIER_MEMORY_HOST)) {
            return false;
        }
    }
    if (!prof_flush(prof_greedy_ns)) return false;

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    const bool   emit_stats = agx_flag_stats();
    uint64_t gpu_ns = 0;
    if (!mk_profile) {
        if (agx_cdm_submit(stream, true, emit_stats ? &gpu_ns : nullptr) != 0) {
            AGX_LOG_ERROR("agx_inkling2_try_execute: CDM submit failed");
            return false;
        }
    }

    if (mk_profile) {
        const uint64_t fa_ns   = prof_fa_swa_ns + prof_fa_full_ns;
        const uint64_t hm3_ns  = prof_hm3.s0_ns + prof_hm3.ctrl_ns + prof_hm3.router_ns;
        const uint64_t moe_ns  = prof_moe.grp_ns + prof_moe.s5_ns + prof_moe.s6_ns + prof_moe.reduce_ns + prof_moe_other_ns;
        const uint64_t hm4_ns  = prof_hm4.s0_ns + prof_hm4.ctrl_ns;
        const uint64_t sum_ns  = prof_step0_ns + prof_attn_in_ns + prof_qkv_ns + prof_rel_ns +
                                 fa_ns + prof_wo_ns + hm3_ns + moe_ns + hm4_ns + prof_lm_ns + prof_greedy_ns;
        const double   avg_u   = (double) prof_uniq_sum / 48.0;
        const uint32_t min_u   = (prof_uniq_min == 0xFFFFFFFFu) ? 0u : prof_uniq_min;
        std::fprintf(stderr,
                     "[ggml-agx MK_PROFILE] M=%u n_out=%u kv=%s n_kv=%u/%u moe=%s | "
                     "step0=%.3f attn_in=%.3f qkv=%.3f rel=%.3f fa=%.3f(swa=%.3f,full=%.3f) wo=%.3f "
                     "hm3=%.3f(s0=%.3f,ctrl=%.3f,rtr=%.3f) "
                     "moe=%.3f(grp=%.3f,s5=%.3f,s6=%.3f,red=%.3f) "
                     "hm4=%.3f(s0=%.3f,ctrl=%.3f) lm=%.3f greedy=%.3f | "
                     "sum=%.3fms | uniq_exp=%.2f(min=%u,max=%u)\n",
                     M, G.n_out, G.passes[0].kv_is_q8 ? "Q8_0" : "F16",
                     G.passes[0].n_kv, G.passes[5].n_kv, prof_moe.mode,
                     (double) prof_step0_ns     * 1e-6,
                     (double) prof_attn_in_ns   * 1e-6,
                     (double) prof_qkv_ns       * 1e-6,
                     (double) prof_rel_ns       * 1e-6,
                     (double) fa_ns             * 1e-6,
                     (double) prof_fa_swa_ns    * 1e-6,
                     (double) prof_fa_full_ns   * 1e-6,
                     (double) prof_wo_ns        * 1e-6,
                     (double) hm3_ns            * 1e-6,
                     (double) prof_hm3.s0_ns    * 1e-6,
                     (double) prof_hm3.ctrl_ns  * 1e-6,
                     (double) prof_hm3.router_ns * 1e-6,
                     (double) moe_ns            * 1e-6,
                     (double) prof_moe.grp_ns   * 1e-6,
                     (double) prof_moe.s5_ns    * 1e-6,
                     (double) prof_moe.s6_ns    * 1e-6,
                     (double) prof_moe.reduce_ns * 1e-6,
                     (double) hm4_ns            * 1e-6,
                     (double) prof_hm4.s0_ns    * 1e-6,
                     (double) prof_hm4.ctrl_ns  * 1e-6,
                     (double) prof_lm_ns        * 1e-6,
                     (double) prof_greedy_ns    * 1e-6,
                     (double) sum_ns            * 1e-6,
                     avg_u, min_u, prof_uniq_max);
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx MEGAKERNEL STATS] M=%u n_out=%u n_seqs=%u n_str=%u greedy=%u kv=%s "
                     "dispatches=%llu submits=%llu usc_bar=%llu elided=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     M, G.n_out, G.n_seqs, G.n_stream, (unsigned) G.greedy_writes.size(),
                     G.passes[0].kv_is_q8 ? "Q8_0" : "F16",
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.submits             - cdm_before.submits),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (unsigned long long) (cdm_after.elided_barriers     - cdm_before.elided_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }

    return true;
}
