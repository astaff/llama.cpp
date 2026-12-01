#include "agx-gemm.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

// ============================================================================
// Pillar 2: Kernel Cache & Dispatcher (`nvfp4_vecmat`, `mxfp8_q8_vecmat`,
//           and 8x8 `simdgroup_matrix` `agx_mma_gemm`)
// ============================================================================

struct agx_push_cvt_f16 {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_vec4;
    uint32_t _pad;
};
static_assert(sizeof(agx_push_cvt_f16) == 24, "agx_push_cvt_f16 size check");

struct agx_gemm_state {
    std::unordered_map<std::string, const agx_kernel *> cache;

    // Wave 9 B_IS_F16 activation pre-conversion scratch (SLC-pinned <= 24 MiB, hazard-tracked!)
    agx_bo *               x_f16_bo         = nullptr;
    size_t                 x_f16_cap_bytes  = 0;
    const agx_kernel *     k_cvt_f16        = nullptr;
    const agx_cdm_stream * last_stream      = nullptr;
    uint64_t               last_stream_gen  = 0;
    uint64_t               last_strong_bars = UINT64_MAX;
};

static agx_gemm_state * get_gemm_state(agx_backend_context * ctx) {
    if (!ctx) {
        return nullptr;
    }
    if (!ctx->gemm_state) {
        ctx->gemm_state = new agx_gemm_state();
    }
    return static_cast<agx_gemm_state *>(ctx->gemm_state);
}

bool agx_gemm_init(agx_backend_context * ctx) {
    return get_gemm_state(ctx) != nullptr;
}

void agx_gemm_cleanup(agx_backend_context * ctx) {
    if (!ctx || !ctx->gemm_state) {
        return;
    }
    auto * st = static_cast<agx_gemm_state *>(ctx->gemm_state);
    if (st->x_f16_bo && ctx->drm) {
        agx_bo_free(ctx->drm, st->x_f16_bo);
        st->x_f16_bo = nullptr;
        st->x_f16_cap_bytes = 0;
    }
    delete st;
    ctx->gemm_state = nullptr;
}

static bool gemm_ensure_x_f16_bo(agx_backend_context * ctx, agx_gemm_state * st, size_t req_bytes) {
    if (!ctx || !ctx->drm || !st || req_bytes == 0 || req_bytes > 24u * 1024u * 1024u) {
        return false;
    }
    if (st->x_f16_bo && req_bytes <= st->x_f16_cap_bytes) {
        return true;
    }
    if (st->x_f16_bo) {
        agx_bo_free(ctx->drm, st->x_f16_bo);
        st->x_f16_bo = nullptr;
        st->x_f16_cap_bytes = 0;
    }
    const size_t alloc_B = agx_align_up(std::max<size_t>(req_bytes, 256u * 1024u), AGX_PAGE_SIZE);
    st->x_f16_bo = agx_bo_alloc(ctx->drm, alloc_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "gemm-x-f16-slc");
    if (!st->x_f16_bo) {
        return false;
    }
    st->x_f16_cap_bytes = alloc_B;
    return true;
}

static const agx_kernel * gemm_get_cvt_f16_kernel(agx_backend_context * ctx, agx_gemm_state * st) {
    if (!ctx || !ctx->compiler || !st) {
        return nullptr;
    }
    if (!st->k_cvt_f16) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  writeonly buffer BufH4W { f16vec4 v[]; };
layout(push_constant, scalar) uniform PushCvt {
    uint64_t src_va;
    uint64_t dst_va;
    uint     n_vec4;
    uint     _pad;
} pc;
void main() {
    const uint i = gl_GlobalInvocationID.x;
    if (i < pc.n_vec4) {
        BufH4W(pc.dst_va).v[i] = f16vec4(BufV4R(pc.src_va).v[i]);
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_cvt_f16);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        st->k_cvt_f16 = agx_compiler_compile_glsl(ctx->compiler, "agx_gemm_cvt_f32_to_f16_v4", k_src, opts);
    }
    return st->k_cvt_f16;
}

static const agx_kernel * get_or_compile_nvfp4_vecmat(agx_backend_context * ctx,
                                                      bool                  repacked,
                                                      uint32_t              batch_m,
                                                      uint32_t              k_sgs,
                                                      bool                  prec_f32) {
    auto * st = get_gemm_state(ctx);
    if (!st || !ctx->compiler) {
        return nullptr;
    }
    char name[96];
    std::snprintf(name, sizeof(name), "nvfp4_vecmat_r%u_m%u_k%u_p%u",
                  repacked ? 1u : 0u, batch_m, k_sgs, prec_f32 ? 1u : 0u);
    auto it = st->cache.find(name);
    if (it != st->cache.end()) {
        return it->second;
    }

    agx_compile_opts opts;
    opts.defines.push_back(std::string("REPACKED=") + (repacked ? "1" : "0"));
    opts.defines.push_back(std::string("BATCH_M=") + std::to_string(batch_m));
    opts.defines.push_back(std::string("K_SGS=") + std::to_string(k_sgs));
    opts.defines.push_back(std::string("PREC_F32=") + (prec_f32 ? "1" : "0"));
    opts.push_constant_bytes = sizeof(agx_gemm_push_args);
    opts.is_hot_kernel       = true;
    opts.strict_zero_spill   = true;

    const agx_kernel * k = agx_compiler_compile_file(ctx->compiler, name, "nvfp4_vecmat.comp", opts);
    if (k) {
        st->cache.emplace(name, k);
    }
    return k;
}

static uint32_t agx_w42_gemm_qmv_wide_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W42_QMV_WIDE");
        if (!v || !*v) return 5u;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

static const agx_kernel * get_or_compile_nvfp4_qmv_wide(agx_backend_context * ctx,
                                                        uint32_t              k_split) {
    auto * st = get_gemm_state(ctx);
    if (!st || !ctx->compiler) {
        return nullptr;
    }
    char name[96];
    std::snprintf(name, sizeof(name), "agx_w42v4_qmv_wide_dense_ks%u", k_split);
    auto it = st->cache.find(name);
    if (it != st->cache.end()) {
        return it->second;
    }

    agx_compile_opts opts;
    opts.defines.push_back("QMV_MODE=2");
    opts.defines.push_back(std::string("K_SPLIT=") + std::to_string(k_split));
    opts.push_constant_bytes = sizeof(agx_gemm_push_args);
    opts.is_hot_kernel       = true;
    opts.strict_zero_spill   = true;

    const agx_kernel * k = agx_compiler_compile_file(ctx->compiler, name, "agx_nvfp4_qmv_wide.comp", opts);
    if (k) {
        st->cache.emplace(name, k);
    }
    return k;
}

static const agx_kernel * get_or_compile_q8_mxfp8_vecmat(agx_backend_context * ctx,
                                                         uint32_t              quant_mode,
                                                         uint32_t              batch_m,
                                                         bool                  k_split_row,
                                                         uint32_t              wg_sgs = 0u,
                                                         bool                  x_aligned4 = false,
                                                         bool                  batch_z1 = false) {
    auto * st = get_gemm_state(ctx);
    if (!st || !ctx->compiler) {
        return nullptr;
    }
    const bool     w18_m24  = (quant_mode == 0u && !k_split_row && batch_m >= 2u && batch_m <= 4u);
    const bool     shx_path = (quant_mode == 0u && !k_split_row && batch_m > 1u);
    const uint32_t eff_sgs  = wg_sgs ? wg_sgs : (shx_path ? 8u : 4u);
    const bool     eff_a4   = x_aligned4 && shx_path;
    const bool     eff_bz1  = batch_z1 && w18_m24;
    char name[96];
    if (w18_m24) {
        std::snprintf(name, sizeof(name), "agx_w18_q8_vm_m%u_g%u_a%u_z%u",
                      batch_m, eff_sgs, eff_a4 ? 1u : 0u, eff_bz1 ? 1u : 0u);
    } else {
        std::snprintf(name, sizeof(name), "mxfp8_q8_vecmat_q%u_m%u_s%u_g%u_a%u",
                      quant_mode, batch_m, k_split_row ? 1u : 0u, eff_sgs, eff_a4 ? 1u : 0u);
    }
    auto it = st->cache.find(name);
    if (it != st->cache.end()) {
        return it->second;
    }

    agx_compile_opts opts;
    opts.defines.push_back(std::string("QUANT_MODE=") + std::to_string(quant_mode));
    opts.defines.push_back(std::string("BATCH_M=") + std::to_string(batch_m));
    opts.defines.push_back(std::string("K_SPLIT_ROW=") + (k_split_row ? "1" : "0"));
    opts.defines.push_back(std::string("WG_SGS=") + std::to_string(eff_sgs));
    opts.defines.push_back(std::string("X_ALIGNED4=") + (eff_a4 ? "1" : "0"));
    if (w18_m24) {
        opts.defines.push_back(std::string("BATCH_Z1=") + (eff_bz1 ? "1" : "0"));
    }
    opts.push_constant_bytes = sizeof(agx_gemm_push_args);
    opts.is_hot_kernel       = true;
    opts.strict_zero_spill   = true;

    const agx_kernel * k = agx_compiler_compile_file(ctx->compiler, name, "mxfp8_q8_vecmat.comp", opts);
    if (k) {
        st->cache.emplace(name, k);
    }
    return k;
}

static uint32_t agx_w46_pp_gemm_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W46_PP");
        if (!v || !*v) return 0xAu;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

static const agx_kernel * get_or_compile_mma_gemm(agx_backend_context * ctx,
                                                  agx_weight_layout     layout,
                                                  uint32_t              tile_mode,
                                                  bool                  prec_f32,
                                                  bool                  x_aligned4  = false,
                                                  bool                  x_is_f16    = false,
                                                  bool                  k_aligned64 = false,
                                                  bool                  batch_z1    = true) {
    auto * st = get_gemm_state(ctx);
    if (!st || !ctx->compiler) {
        return nullptr;
    }
    const bool is_repacked = (layout == AGX_WEIGHT_NVFP4_REPACKED || layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool pf_t0       = (tile_mode == 0u) && !prec_f32 && is_repacked;
    const bool m8_direct   = (tile_mode == 3u || tile_mode == 4u) && !prec_f32 && is_repacked;
    const bool eff_a4      = x_aligned4  && pf_t0;
    const bool eff_f16     = x_is_f16    && pf_t0;
    const bool eff_k64     = k_aligned64 && pf_t0;
    const bool eff_bz1     = batch_z1    && (pf_t0 || m8_direct);
    const bool w46_bf_fast = !pf_t0 && !m8_direct &&
                             (layout == AGX_WEIGHT_BF16 || layout == AGX_WEIGHT_F32) &&
                             ((agx_w46_pp_gemm_mask() & 0x2u) != 0u);

    char name[96];
    if (pf_t0) {
        std::snprintf(name, sizeof(name), "agx_mma_gemm_w13_w%u_t0_a%u_f%u_k%u_z%u",
                      static_cast<uint32_t>(layout),
                      eff_a4 ? 1u : 0u, eff_f16 ? 1u : 0u,
                      eff_k64 ? 1u : 0u, eff_bz1 ? 1u : 0u);
    } else if (m8_direct) {
        std::snprintf(name, sizeof(name), "agx_mma_gemm_w13_w%u_t%u_z%u",
                      static_cast<uint32_t>(layout), tile_mode, eff_bz1 ? 1u : 0u);
    } else {
        std::snprintf(name, sizeof(name), "agx_mma_gemm_w%u_t%u_p%u_a0%s",
                      static_cast<uint32_t>(layout), tile_mode, prec_f32 ? 1u : 0u,
                      w46_bf_fast ? "_w46b" : "");
    }
    auto it = st->cache.find(name);
    if (it != st->cache.end()) {
        return it->second;
    }

    agx_compile_opts opts;
    opts.defines.push_back(std::string("WEIGHT_MODE=") + std::to_string(static_cast<uint32_t>(layout)));
    opts.defines.push_back(std::string("TILE_MODE=") + std::to_string(tile_mode));
    opts.defines.push_back(std::string("PREC_F32=") + (prec_f32 ? "1" : "0"));
    opts.defines.push_back(std::string("X_ALIGNED4=") + (eff_a4 ? "1" : "0"));
    if (pf_t0) {
        opts.defines.push_back(std::string("X_IS_F16=") + (eff_f16 ? "1" : "0"));
        opts.defines.push_back(std::string("K_ALIGNED64=") + (eff_k64 ? "1" : "0"));
        opts.defines.push_back(std::string("BATCH_Z1=") + (eff_bz1 ? "1" : "0"));
    } else if (m8_direct) {
        opts.defines.push_back(std::string("BATCH_Z1=") + (eff_bz1 ? "1" : "0"));
    } else if (w46_bf_fast) {
        opts.defines.push_back("W46_BF16_F32_FAST=1");
    }
    opts.push_constant_bytes = sizeof(agx_gemm_push_args);
    opts.is_hot_kernel       = true;
    opts.strict_zero_spill   = true;

    const agx_kernel * k = agx_compiler_compile_file(ctx->compiler, name, "agx_mma_gemm.comp", opts);
    if (k) {
        st->cache.emplace(name, k);
    }
    return k;
}

bool agx_gemm_precompile_all(agx_backend_context * ctx) {
    if (!agx_gemm_init(ctx) || !ctx->compiler) {
        return false;
    }
    bool ok = true;
    // NVFP4 repacked vec-mat: B=1 (K_SGS=1 & K_SGS=4), B=4 (DSpark verify)
    ok &= (get_or_compile_nvfp4_vecmat(ctx, true, 1u, 1u, false) != nullptr);
    ok &= (get_or_compile_nvfp4_vecmat(ctx, true, 1u, 4u, false) != nullptr);
    ok &= (get_or_compile_nvfp4_vecmat(ctx, true, 4u, 4u, false) != nullptr);
    // Wave 42: Full-supertile contiguous-burst 32-ActSG M=1 NVFP4 dense GEMV
    ok &= (get_or_compile_nvfp4_qmv_wide(ctx, 1u) != nullptr);

    // Q8_0 repacked, BF16, F16, F32 B=1 vec-mat + narrow-N K-split (ctrl_down, router)
    for (uint32_t qm : {0u, 4u, 5u, 6u}) {
        ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, qm, 1u, false) != nullptr);
    }
    for (uint32_t qm : {0u, 4u, 6u}) {
        ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, qm, 1u, true) != nullptr);
    }
    // Wave 18 Q8_0 repacked B=2..4 (DSpark M=2..4 verify, Batch 2x/4x, LM head)
    ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, 0u, 2u, false, 4u, true, true) != nullptr);
    ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, 0u, 2u, false, 8u, true, true) != nullptr);
    ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, 0u, 4u, false, 4u, true, true) != nullptr);
    ok &= (get_or_compile_q8_mxfp8_vecmat(ctx, 0u, 4u, false, 8u, true, true) != nullptr);

    // Wave 12 hot repacked MMA tiles:
    //   - t3/t4 (M=5..8 direct-register 32/30 ActSGs!)
    //   - t0 (default prefill 128T 64x32 SH_X_PAIR_SWIZ=1 K_PAIRS=1, 4,096 B -> 20 ActSGs, 0-imad Q8_0!)
    //   - t1 (medium M=9..48)
    for (agx_weight_layout wl : {AGX_WEIGHT_NVFP4_REPACKED, AGX_WEIGHT_Q8_0_REPACKED}) {
        ok &= (get_or_compile_mma_gemm(ctx, wl, 3u, false, false, false, false, true) != nullptr);
        ok &= (get_or_compile_mma_gemm(ctx, wl, 4u, false, false, false, false, true) != nullptr);
        ok &= (get_or_compile_mma_gemm(ctx, wl, 1u, false) != nullptr);
        ok &= (get_or_compile_mma_gemm(ctx, wl, 0u, false, true, false, true, true) != nullptr);
        ok &= (get_or_compile_mma_gemm(ctx, wl, 0u, false, true, true,  true, true) != nullptr);
    }
    ok &= (gemm_get_cvt_f16_kernel(ctx, get_gemm_state(ctx)) != nullptr);
    // FP32/BF16 full-range 8x8 MMA variants (incl. narrow-N TILE_MODE=2 for 4608x64 ctrl_down!)
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_F32,  0u, true) != nullptr);
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_F32,  2u, true) != nullptr);
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_BF16, 0u, true) != nullptr);
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_BF16, 2u, true) != nullptr);
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_F32,  1u, true) != nullptr);
    ok &= (get_or_compile_mma_gemm(ctx, AGX_WEIGHT_BF16, 1u, true) != nullptr);
    return ok;
}

bool agx_gemm_infer_weight_layout(const struct ggml_tensor * w, agx_weight_layout * out_layout) {
    if (!w || !out_layout) {
        return false;
    }
    const bool repacked = agx_tensor_is_repacked(w) && agx_repack_supports_tensor(w);
    switch (w->type) {
        case GGML_TYPE_NVFP4:
            *out_layout = repacked ? AGX_WEIGHT_NVFP4_REPACKED : AGX_WEIGHT_NVFP4_RAW;
            return true;
        case GGML_TYPE_Q8_0:
            *out_layout = repacked ? AGX_WEIGHT_Q8_0_REPACKED : AGX_WEIGHT_Q8_0_RAW;
            return true;
        case GGML_TYPE_F8_E4M3:
            *out_layout = AGX_WEIGHT_F8_E4M3;
            return true;
        case GGML_TYPE_BF16:
            *out_layout = AGX_WEIGHT_BF16;
            return true;
        case GGML_TYPE_F16:
            *out_layout = AGX_WEIGHT_F16;
            return true;
        case GGML_TYPE_F32:
            *out_layout = AGX_WEIGHT_F32;
            return true;
        default:
            return false;
    }
}

bool agx_gemm_dispatch(agx_backend_context * ctx,
                       agx_cdm_stream *      stream,
                       const agx_gemm_desc & desc) {
    if (!ctx || !stream || desc.w_va == 0 || desc.x_va == 0 || desc.y_va == 0 ||
        desc.M == 0 || desc.N == 0 || desc.K == 0) {
        return false;
    }
    if (!agx_gemm_init(ctx)) {
        return false;
    }

    const uint32_t batch_z  = std::max(1u, desc.batch_count);
    const uint32_t x_stride = desc.x_stride_elems ? desc.x_stride_elems : desc.K;
    const uint32_t y_stride = desc.y_stride_elems ? desc.y_stride_elems : desc.N;

    agx_gemm_push_args pc{};
    pc.w_va          = desc.w_va;
    pc.x_va          = desc.x_va;
    pc.y_va          = desc.y_va;
    pc.M             = desc.M;
    pc.N             = desc.N;
    pc.K             = desc.K;
    pc.x_stride      = x_stride;
    pc.y_stride      = y_stride;
    pc.w_slice_bytes = desc.w_slice_bytes;
    pc.x_slice_elems = desc.x_slice_elems;
    pc.y_slice_elems = desc.y_slice_elems;
    pc.w_bcast_div   = std::max(1u, desc.w_bcast_div);

    // M=5..8 Zero-sh_w Direct-Register RT=1 (8M) 8x8 MMA fast path (48/52 GPR32, 2.1 KB SRAM -> 30-32 ActSGs/core):
    //   - TILE_MODE=3 (64N x 8M, 128T): N*batch_z >= 4096 (W_attn_in 8984 -> 141 WGs, LM head -> 3,141 WGs)
    //   - TILE_MODE=4 (32N x 8M,  64T): N*batch_z <  4096 (Wo 2304 -> 72 WGs saturating all 40 cores)
    const bool use_m8_mma = !desc.force_vecmat && !desc.prec_f32 &&
                            (desc.layout == AGX_WEIGHT_NVFP4_REPACKED || desc.layout == AGX_WEIGHT_Q8_0_REPACKED) &&
                            (desc.M >= 5u && desc.M <= 8u) &&
                            (desc.N > 256u) &&
                            (desc.K >= 256u && ((desc.K & 31u) == 0u)) &&
                            (desc.layout == AGX_WEIGHT_Q8_0_REPACKED || (desc.K & 63u) == 0u) &&
                            ((x_stride & 3u) == 0u);
    if (use_m8_mma) {
        const uint32_t tile_mode = (desc.N * batch_z >= 4096u) ? 3u : 4u;
        const uint32_t wg_n      = (tile_mode == 3u) ? 64u : 32u;
        const agx_kernel * k     = get_or_compile_mma_gemm(
            ctx, desc.layout, tile_mode, false, false, false, false, batch_z == 1u);
        if (!k) {
            return false;
        }
        const uint32_t gx = (desc.N + wg_n - 1u) / wg_n;
        return agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), desc.post_barrier);
    }

    // Crossover: M <= 8 -> predicated K-coalesced vec-mat; M >= 9 -> 8x8 MMA GEMM.
    const bool use_mma = desc.force_mma || (!desc.force_vecmat && desc.M >= 9u);

    if (use_mma) {
        // Select tile geometry to saturate all 40 M4 Max cores:
        //   - TILE_MODE=2 (16x16, 2x2): narrow N < 128, or N <= 128 with M < 512 (e.g. 4608x64 ctrl_down)
        //   - TILE_MODE=1 (32x16, 4x1): medium M <= 48 (72-216 WGs on N=2304)
        //   - TILE_MODE=0 (64x32, 128T = 4 SGs, K_PAIRS=1, pair-swizzled 4,096 B SRAM -> 5 WGs/core = 20 ActSGs;
        //                  also used for N=128 @ M>=512 Router -> 128 WGs, 4x less X traffic & 4x MMA reuse!)
        const bool narrow_n_t2   = (desc.N < 128u || (desc.N <= 128u && desc.M < 512u)) && (batch_z <= 2u);
        const uint32_t tile_mode = narrow_n_t2     ? 2u
                                 : (desc.M <= 48u) ? 1u
                                                   : 0u;
        const bool is_repack_f16 = !desc.prec_f32 &&
                                   (desc.layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                    desc.layout == AGX_WEIGHT_Q8_0_REPACKED);
        const bool pf_t0         = (tile_mode == 0u) && is_repack_f16;
        const uint32_t wg_n      = (tile_mode == 2u) ? 16u : (tile_mode == 1u) ? 32u : 64u;
        const uint32_t wg_m      = (tile_mode == 0u) ? 32u : 16u;

        // Pre-convert X F32->F16 into SLC-pinned scratch for N >= 4096, M >= 64
        // (covers W_attn_in 8984 & LM head 201024 while avoiding k_cvt_f16 overhead on smaller matmuls).
        const bool mma_a4   = pf_t0 && ((desc.K & 3u) == 0u) && ((x_stride & 3u) == 0u);
        const bool mma_k64  = pf_t0 && ((desc.K & 63u) == 0u);
        bool       use_f16  = false;
        auto *     st       = get_gemm_state(ctx);
        if (mma_a4 && batch_z == 1u && desc.M >= 64u && desc.N >= 4096u && x_stride == desc.K) {
            const size_t x_elems    = static_cast<size_t>(desc.M) * desc.K;
            const size_t x_f16_B    = x_elems * sizeof(uint16_t);
            const agx_kernel * kcvt = gemm_get_cvt_f16_kernel(ctx, st);
            if (kcvt && gemm_ensure_x_f16_bo(ctx, st, x_f16_B)) {
                if (!agx_cdm_is_empty(stream)) {
                    agx_cdm_stats cst{};
                    agx_cdm_get_stats(stream, &cst);
                    const uint64_t gen  = agx_cdm_stream_record_gen(stream);
                    const uint64_t bars = cst.strong_usc_barriers + cst.memory_host_barriers;
                    if (st->last_stream == stream && st->last_stream_gen == gen && bars == st->last_strong_bars) {
                        agx_cdm_barrier_usc(stream);
                    }
                }
                agx_push_cvt_f16 pcvt{};
                pcvt.src_va = desc.x_va;
                pcvt.dst_va = st->x_f16_bo->gpu_va;
                pcvt.n_vec4 = static_cast<uint32_t>(x_elems >> 2u);
                const uint32_t cvt_gx = (pcvt.n_vec4 + 127u) / 128u;
                if (agx_cdm_dispatch(stream, kcvt, cvt_gx, 1u, 1u,
                                     &pcvt, sizeof(pcvt), AGX_BARRIER_STRONG_USC)) {
                    pc.x_va = st->x_f16_bo->gpu_va;
                    use_f16 = true;
                }
            }
        }

        const agx_kernel * k = get_or_compile_mma_gemm(
            ctx, desc.layout, tile_mode, desc.prec_f32, mma_a4, use_f16, mma_k64, batch_z == 1u);
        if (!k) {
            return false;
        }
        const uint32_t gx = (desc.N + wg_n - 1u) / wg_n;
        const uint32_t gy = (desc.M + wg_m - 1u) / wg_m;
        // 2D WG L2/SLC tile swizzle via pc._pad (8-row / 16-row M-strips under W46 bits 2/3 for SLC W reuse).
        if (pf_t0 && gx >= 32u && gy >= 8u) {
            const uint32_t w46_m = agx_w46_pp_gemm_mask();
            if ((w46_m & 0x8u) != 0u && gy >= 32u) {
                pc._pad = 16u;
            } else if ((w46_m & 0x4u) != 0u && gy >= 16u) {
                pc._pad = 8u;
            } else {
                pc._pad = 4u;
            }
        }
        const bool ok = agx_cdm_dispatch(stream, k, gx, gy, batch_z, &pc, sizeof(pc), desc.post_barrier);
        if (ok && use_f16) {
            agx_cdm_stats cst{};
            agx_cdm_get_stats(stream, &cst);
            st->last_stream      = stream;
            st->last_stream_gen  = agx_cdm_stream_record_gen(stream);
            st->last_strong_bars = cst.strong_usc_barriers + cst.memory_host_barriers;
        }
        return ok;
    }

    // Predicated B=1..8 vec-mat path (quantized specializations {1, 2, 4, 5, 8} to bound cache size)
    // For arbitrary M > 8 with force_vecmat, loop in chunks of 8.
    const uint32_t m_cap  = std::min(desc.M, 8u);
    const uint32_t m_spec = (m_cap <= 1u) ? 1u
                          : (m_cap <= 2u) ? 2u
                          : (m_cap <= 4u) ? 4u
                          : (m_cap == 5u) ? 5u
                                          : 8u;

    if (desc.layout == AGX_WEIGHT_NVFP4_REPACKED || desc.layout == AGX_WEIGHT_NVFP4_RAW) {
        const bool repacked       = (desc.layout == AGX_WEIGHT_NVFP4_REPACKED);
        if (repacked && !desc.prec_f32 && desc.M == 1u) {
            const uint32_t w42_mask = agx_w42_gemm_qmv_wide_mask();
            const bool     is_large = !((desc.N * batch_z) < 10240u && desc.K >= 256u);
            if (is_large && ((w42_mask & 4u) != 0u)) {
                const agx_kernel * k = get_or_compile_nvfp4_qmv_wide(ctx, 1u);
                if (!k) {
                    return false;
                }
                const uint32_t gx = (desc.N + 63u) / 64u;
                return agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), desc.post_barrier);
            }
        }
        const bool fast_shx_batch = repacked && !desc.prec_f32 && (m_spec > 1u) && ((x_stride & 3u) == 0u);
        // fast_shx_batch (M=2..8 repacked): single-dispatch 16 rows/WG (128T, 4-way K-split, 1x W read!)
        // B=1 K_SGS=4: 8 rows/WG (144 WGs on N=1152, 288 on N=2304).
        // B=1 K_SGS=1: repacked fuses s=0&s=1 -> 128 rows/WG (512 WGs on N=65536, 482.30 GB/s!).
        const uint32_t k_sgs = fast_shx_batch
            ? 4u
            : ((repacked && !desc.prec_f32 && m_spec > 1u)
                ? 1u
                : (((desc.N * batch_z) < 10240u && desc.K >= 256u) ? 4u : 1u));

        const agx_kernel * k = get_or_compile_nvfp4_vecmat(ctx, repacked, m_spec, k_sgs, desc.prec_f32);
        if (!k) {
            return false;
        }
        const bool fused_32row = repacked && (k_sgs == 1u) && (m_spec == 1u);
        const uint32_t gx = fast_shx_batch
            ? ((desc.N + 15u) / 16u)
            : ((k_sgs == 4u)
                ? ((desc.N + 7u) / 8u)
                : (fused_32row ? ((desc.N + 127u) / 128u) : ((desc.N + 63u) / 64u)));

        if (desc.M <= 8u) {
            return agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), desc.post_barrier);
        }
        for (uint32_t m0 = 0; m0 < desc.M; m0 += 8u) {
            const uint32_t m_rem = std::min(8u, desc.M - m0);
            pc.x_va = desc.x_va + static_cast<uint64_t>(m0) * x_stride * sizeof(float);
            pc.y_va = desc.y_va + static_cast<uint64_t>(m0) * y_stride * sizeof(float);
            pc.M    = m_rem;
            const agx_barrier_mode bm = (m0 + m_rem >= desc.M) ? desc.post_barrier : AGX_BARRIER_NONE;
            if (!agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), bm)) {
                return false;
            }
        }
        return true;
    }

    // Q8_0 / MXFP8 / F8_E4M3 / BF16 / F16 / F32 vec-mat
    uint32_t quant_mode  = 6u;
    uint32_t rows_per_wg = 4u;
    bool     can_ksplit  = false;
    uint32_t ksplit_min_k = 512u;
    switch (desc.layout) {
        case AGX_WEIGHT_Q8_0_REPACKED:
            quant_mode   = 0u;
            rows_per_wg  = 8u;
            can_ksplit   = ((desc.K & 3u) == 0u && (x_stride & 3u) == 0u);
            ksplit_min_k = 1024u;
            break;
        case AGX_WEIGHT_Q8_0_RAW:       quant_mode = 1u; rows_per_wg = 4u; break;
        case AGX_WEIGHT_MXFP8_REPACKED: quant_mode = 2u; rows_per_wg = 4u; break;
        case AGX_WEIGHT_F8_E4M3:        quant_mode = 3u; rows_per_wg = 4u; break;
        case AGX_WEIGHT_BF16:           quant_mode = 4u; rows_per_wg = 4u; can_ksplit = true; break;
        case AGX_WEIGHT_F16:            quant_mode = 5u; rows_per_wg = 4u; can_ksplit = true; break;
        case AGX_WEIGHT_F32:            quant_mode = 6u; rows_per_wg = 4u; can_ksplit = true; break;
        default: return false;
    }

    // Use K_SPLIT_ROW (all 4 sgs split K over 1 row -> 4x-8x core occupancy!) on narrow-N, large-K
    const bool k_split_row = can_ksplit && (desc.N * batch_z <= 256u) && (desc.K >= ksplit_min_k);
    // For Q8_0 M=2..4 (Wave 18 32-ActSG 2x-prefetch path):
    //   - N*batch_z >= 2048 (Wo 2304 -> 144 WGs single wave, QKV 3072, W_attn_in 8984, LM head 201024):
    //     WG_SGS=8 (256T, 16 rows/WG, DB_2CHK=1 8KB double-buf -> 32 ActSGs, HALF barriers, 2x less X traffic!)
    //   - N*batch_z <  2048 (Wk/Wv 1024 -> 128 WGs): WG_SGS=4 (128T, 8 rows/WG -> 32 ActSGs, even core spread!)
    // For Q8_0 M=5..8 (unchanged): WG_SGS=8 when N*batch_z > 4096, else 4.
    const bool w18_m24 = (quant_mode == 0u && !k_split_row && m_spec >= 2u && m_spec <= 4u);
    const uint32_t wg_sgs = w18_m24
                                ? ((desc.N * batch_z >= 2048u) ? 8u : 4u)
                                : ((quant_mode == 0u && !k_split_row && m_spec > 1u)
                                       ? ((desc.N * batch_z > 4096u) ? 8u : 4u)
                                       : 4u);
    const bool x_aligned4 = (quant_mode == 0u && !k_split_row && m_spec > 1u) &&
                            ((desc.K & 3u) == 0u) && ((x_stride & 3u) == 0u);
    if (quant_mode == 0u && !k_split_row) {
        rows_per_wg = wg_sgs * 2u;
    }
    const agx_kernel * k = get_or_compile_q8_mxfp8_vecmat(
        ctx, quant_mode, m_spec, k_split_row, wg_sgs, x_aligned4, batch_z == 1u);
    if (!k) {
        return false;
    }
    const uint32_t gx = k_split_row ? desc.N : ((desc.N + rows_per_wg - 1u) / rows_per_wg);

    if (desc.M <= 8u) {
        return agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), desc.post_barrier);
    }
    for (uint32_t m0 = 0; m0 < desc.M; m0 += 8u) {
        const uint32_t m_rem = std::min(8u, desc.M - m0);
        pc.x_va = desc.x_va + static_cast<uint64_t>(m0) * x_stride * sizeof(float);
        pc.y_va = desc.y_va + static_cast<uint64_t>(m0) * y_stride * sizeof(float);
        pc.M    = m_rem;
        const agx_barrier_mode bm = (m0 + m_rem >= desc.M) ? desc.post_barrier : AGX_BARRIER_NONE;
        if (!agx_cdm_dispatch(stream, k, gx, 1u, batch_z, &pc, sizeof(pc), bm)) {
            return false;
        }
    }
    return true;
}

bool agx_gemm_dispatch_raw_q8_0(agx_backend_context * ctx,
                                agx_cdm_stream *      stream,
                                uint64_t              w_va,
                                uint64_t              x_va,
                                uint64_t              y_va,
                                uint32_t              M,
                                uint32_t              N,
                                uint32_t              K,
                                agx_barrier_mode      post_barrier,
                                uint32_t              x_stride_elems,
                                uint32_t              y_stride_elems) {
    agx_gemm_desc desc{};
    desc.w_va           = w_va;
    desc.x_va           = x_va;
    desc.y_va           = y_va;
    desc.M              = M;
    desc.N              = N;
    desc.K              = K;
    desc.x_stride_elems = x_stride_elems ? x_stride_elems : K;
    desc.y_stride_elems = y_stride_elems ? y_stride_elems : N;
    desc.batch_count    = 1u;
    desc.w_bcast_div    = 1u;
    desc.layout         = AGX_WEIGHT_Q8_0_REPACKED;
    desc.post_barrier   = post_barrier;
    return agx_gemm_dispatch(ctx, stream, desc);
}

bool agx_gemm_supports_mul_mat(const struct ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT || !dst->src[0] || !dst->src[1]) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous_rows(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((src1->nb[1] % sizeof(float)) != 0 ||
        (src1->nb[2] % sizeof(float)) != 0 ||
        (src1->nb[3] % sizeof(float)) != 0) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0]) {
        return false;
    }
    // Support full 2D, 3D, and 4D broadcast matching ggml MUL_MAT semantics (ne2/ne3 divisible)
    if (src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
        src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }

    agx_weight_layout layout;
    return agx_gemm_infer_weight_layout(src0, &layout);
}

bool agx_gemm_mul_mat(agx_backend_context *      ctx,
                      agx_cdm_stream *           stream,
                      const struct ggml_tensor * dst,
                      agx_barrier_mode           post_barrier) {
    if (!agx_gemm_supports_mul_mat(dst)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    agx_weight_layout layout;
    if (!agx_gemm_infer_weight_layout(src0, &layout)) {
        return false;
    }

    const uint64_t w_va = agx_tensor_gpu_va(src0);
    const uint64_t x_va = agx_tensor_gpu_va(src1);
    const uint64_t y_va = agx_tensor_gpu_va(dst);
    if (w_va == 0 || x_va == 0 || y_va == 0) {
        return false;
    }

    const int64_t K    = src0->ne[0];
    const int64_t N    = src0->ne[1];
    const int64_t M    = src1->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t r2   = ne12 / ne02;
    const int64_t r3   = ne13 / ne03;

    uint64_t w_nb2 = 0;
    uint64_t w_nb3 = 0;
    if (layout == AGX_WEIGHT_NVFP4_REPACKED || layout == AGX_WEIGHT_Q8_0_REPACKED) {
        w_nb2 = static_cast<uint64_t>(agx_repack_slice_stride(src0->type, K, N));
        w_nb3 = w_nb2 * static_cast<uint64_t>(ne02);
    } else {
        w_nb2 = static_cast<uint64_t>(src0->nb[2]);
        w_nb3 = static_cast<uint64_t>(src0->nb[3]);
    }

    const enum ggml_prec p_src0 = ggml_prec_get_src(dst, 0);
    const enum ggml_prec p_src1 = ggml_prec_get_src(dst, 1);

    agx_gemm_desc desc{};
    desc.M              = static_cast<uint32_t>(M);
    desc.N              = static_cast<uint32_t>(N);
    desc.K              = static_cast<uint32_t>(K);
    desc.x_stride_elems = static_cast<uint32_t>(src1->nb[1] / sizeof(float));
    desc.y_stride_elems = static_cast<uint32_t>(dst->nb[1] / sizeof(float));
    desc.w_slice_bytes  = static_cast<uint32_t>(w_nb2);
    desc.x_slice_elems  = static_cast<uint32_t>(src1->nb[2] / sizeof(float));
    desc.y_slice_elems  = static_cast<uint32_t>(dst->nb[2] / sizeof(float));
    desc.batch_count    = static_cast<uint32_t>(ne12);
    desc.w_bcast_div    = static_cast<uint32_t>(r2);
    desc.layout         = layout;
    // Honor GGML precision policy: never downcast src0/src1 to FP16 when F32 or BF16
    // range/precision is requested (prevents FP16 >65504 overflow / NaN on BF16/F32 inputs!).
    desc.prec_f32       = (p_src1 == GGML_PREC_F32 || p_src1 == GGML_PREC_BF16 ||
                           p_src0 == GGML_PREC_F32 || p_src0 == GGML_PREC_BF16 ||
                           src0->type == GGML_TYPE_F32);

    // Fast path for 2D/3D (ne13 == 1): single CDM dispatch
    if (ne13 == 1) {
        desc.w_va         = w_va;
        desc.x_va         = x_va;
        desc.y_va         = y_va;
        desc.post_barrier = post_barrier;
        return agx_gemm_dispatch(ctx, stream, desc);
    }

    // Exact 4D broadcast & arbitrary src1 permutation (e.g. per=[0,2,1,3]) across ne13:
    // Independent i3 slices overlap with AGX_BARRIER_NONE until final slice's post_barrier.
    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        const int64_t w_i3 = i3 / r3;
        desc.w_va         = w_va + static_cast<uint64_t>(w_i3) * w_nb3;
        desc.x_va         = x_va + static_cast<uint64_t>(i3)   * static_cast<uint64_t>(src1->nb[3]);
        desc.y_va         = y_va + static_cast<uint64_t>(i3)   * static_cast<uint64_t>(dst->nb[3]);
        desc.post_barrier = (i3 + 1 == ne13) ? post_barrier : AGX_BARRIER_NONE;
        if (!agx_gemm_dispatch(ctx, stream, desc)) {
            return false;
        }
    }
    return true;
}
