#include "agx-inkling2-scratch.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

static bool agx_dspark_dispatch_markov_head_w7(agx_inkling2_engine *             eng,
                                               agx_cdm_stream *                  stream,
                                               const agx_dspark_mtp_tensors &    w,
                                               uint64_t                          anchor_toks_va,
                                               uint64_t                          base_logits_va,
                                               uint32_t                          base_stride_f32,
                                               uint64_t                          hidden_va,
                                               uint64_t                          f_rnn_va,
                                               uint64_t                          rnn_state_va,
                                               uint64_t                          out_logits_va,
                                               uint64_t                          out_h_nextn_va,
                                               uint32_t                          n_blocks,
                                               uint32_t                          block_drafts,
                                               agx_barrier_mode                  post_barrier,
                                               const agx_w7_dspark_topk_entry *  topk_table = nullptr,
                                               uint32_t                          n_topk_rows = 0u,
                                               bool                              pre_ran_step1_gru = false,
                                               bool                              slot0_written = false,
                                               uint64_t                          w2_done_cnt_va = 0ull,
                                               agx_dspark_mk_prof_ns *           prof = nullptr) {
    if (!eng || !stream || !w.markov_w1 || !w.markov_w2 || n_blocks == 0 || n_blocks > 4 || block_drafts == 0) {
        return false;
    }
    if (!agx_inkling2_precompile_w4(eng)) {
        return false;
    }
    agx_slc_arena * slc = agx_backend_get_slc_arena(eng->ctx);
    if (!slc) return false;
    const agx_w4_slc_layout L = agx_w4_partition_slc(slc);

    auto mk_prof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!prof) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };

    const uint32_t i_beg      = w.sample_from_anchor ? 0u : 1u;
    const uint32_t base_str   = (base_stride_f32 > 0u) ? base_stride_f32 : w.n_vocab;
    const bool     has_frnn   = (w.has_f_rnn && f_rnn_va != 0ull);

    uint64_t topk_table_va = 0ull;
    const bool has_topk_tbl = (topk_table != nullptr && n_topk_rows == n_blocks * block_drafts);
    if (has_topk_tbl) {
        if (prof && prof->topk_tbl_va != 0ull) {
            topk_table_va = prof->topk_tbl_va;
        } else {
            void * tbl_cpu = nullptr;
            topk_table_va = agx_cdm_alloc_args(stream, (size_t) n_topk_rows * sizeof(agx_w7_dspark_topk_entry),
                                               16u, &tbl_cpu);
            if (!topk_table_va || !tbl_cpu) return false;
            std::memcpy(tbl_cpu, topk_table, (size_t) n_topk_rows * sizeof(agx_w7_dspark_topk_entry));
        }
    }
    auto step_has_topk = [&](uint32_t step) -> bool {
        if (!has_topk_tbl) return false;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            if (topk_table[b * block_drafts + step].ids_va != 0ull) return true;
        }
        return false;
    };
    const bool need_slot0_topk = (!w.sample_from_anchor && step_has_topk(0u));

    uint32_t w1_rb = 0, w2_rb = 0;
    const uint32_t w1_wt = agx_inkling2_tensor_wtype(w.markov_w1, &w1_rb);
    const uint32_t w2_wt = agx_inkling2_tensor_wtype(w.markov_w2, &w2_rb);
    if (!agx_gemm_init(eng->ctx)) {
        return false;
    }

    const uint32_t n_splits = 40u;  // 1 WG/core x 512T = 16 SGs/core (Top-1 Pigeonhole + 2x smaller merge!)
    const uint32_t n_cand   = std::min<uint32_t>(64u, w.n_vocab);

    uint32_t jp_rb = 0;
    const uint32_t jp_wt = w.joint_proj ? agx_inkling2_tensor_wtype(w.joint_proj, &jp_rb) : 0u;
    const bool use_fused_joint_gru =
        w.joint_proj != nullptr &&
        (w.joint_proj->type == GGML_TYPE_F32 || w.joint_proj->type == GGML_TYPE_F16 ||
         w.joint_proj->type == GGML_TYPE_BF16 || w.joint_proj->type == GGML_TYPE_Q8_0) &&
        (w.joint_proj->ne[0] % 8 == 0);
    const uint32_t n_joint = 2u * w.rank + (has_frnn ? 2u * w.n_embd : w.n_embd);

    const bool use_w9_q4_mk = (eng->dspark_bound.w2_q4_bo &&
                               eng->dspark_bound.w2_src_va == agx_tensor_gpu_va(w.markov_w2) &&
                               eng->dspark_bound.w2_n_vocab == w.n_vocab &&
                               w.rank == 256u && w.n_vocab <= 204800u &&
                               eng->k_w9_dspark_w2_q4 != nullptr);
    const bool use_w15_direct_gru = use_fused_joint_gru && (eng->k_w7_dspark_joint_gru != nullptr) &&
                                    (w.rank > 0u && w.rank <= 256u);
    const bool skip_markov_init   = pre_ran_step1_gru && slot0_written && !w.sample_from_anchor;
    const bool overlap_slot0_topk = need_slot0_topk && skip_markov_init && use_w9_q4_mk &&
                                    (n_blocks <= 2u) && (i_beg < block_drafts);
    const uint64_t slot0_cand_off = 81920ull; // disjoint upper half of 163,840 B cand_val/cand_idx (n_blocks<=2)

    if (!skip_markov_init) {
        // 1-Dispatch Fused MARKOV_INIT: anchor_toks -> prev_tok + [slot-0 logit copy] + h_nextn[0] zero + step i_beg joint_in pack!
        const bool can_pack_init = (w.joint_proj != nullptr && i_beg < block_drafts && !use_w15_direct_gru);
        agx_w7_dspark_post_op_push ipc{};
        ipc.va0 = anchor_toks_va;
        ipc.va1 = base_logits_va;
        ipc.va2 = out_logits_va;
        ipc.va3 = (rnn_state_va != 0ull) ? out_h_nextn_va : 0ull;
        ipc.va4 = L.dspark_prev;
        ipc.va5 = agx_tensor_gpu_va(w.markov_w1);
        ipc.va6 = hidden_va;
        ipc.va7 = f_rnn_va;
        ipc.va8 = L.dspark_in;
        ipc.op  = 2u; // MARKOV_INIT
        ipc.p0  = w.n_vocab;
        ipc.p1  = base_str;
        ipc.p2  = n_blocks;
        ipc.p3  = block_drafts;
        ipc.p4  = w.n_embd;
        ipc.p5  = w.rank;
        ipc.p6  = w1_wt;
        ipc.p7  = w1_rb;
        ipc.p8  = (w.sample_from_anchor ? 1u : 0u) |
                  (has_frnn ? 2u : 0u) |
                  (can_pack_init ? 4u : 0u) |
                  ((need_slot0_topk || slot0_written) ? 8u : 0u);
        const uint32_t init_wgs = (need_slot0_topk || slot0_written) ? 1u : 160u;
        const agx_barrier_mode init_bar = need_slot0_topk
            ? AGX_BARRIER_NONE
            : ((i_beg < block_drafts) ? AGX_BARRIER_STRONG_USC : post_barrier);
        if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, init_wgs, n_blocks, 1u,
                              &ipc, sizeof(ipc), init_bar)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_init_ns)) return false;
    }

    if (need_slot0_topk && !overlap_slot0_topk) {
        // Concurrent with 1-WG MARKOV_INIT: 40-WG copy slot 0 (or skip copy if slot0_written) + emit top-64, then 1-WG merge -> top_k[0]!
        agx_w4_dspark_w2_push w0{};
        w0.base_va         = slot0_written ? out_logits_va : base_logits_va;
        w0.out_logits_va   = out_logits_va;
        w0.cand_val_va     = L.dspark_cand_val;
        w0.cand_idx_va     = L.dspark_cand_idx;
        w0.rank            = w.rank;
        w0.n_vocab         = w.n_vocab;
        w0.n_blocks        = n_blocks;
        w0.block_drafts    = block_drafts;
        w0.draft_pos       = 0u;
        w0.n_splits        = n_splits;
        w0.flags           = AGX_W4_DSPARK_F_BASE_ONLY | AGX_W4_DSPARK_F_EMIT_TOP64 |
                             (slot0_written ? AGX_W15_DSPARK_F_SKIP_WRITE_OUT : 0u);
        w0.base_stride_f32 = slot0_written ? w.n_vocab : base_str;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_w2, n_splits, n_blocks, 1u,
                              &w0, sizeof(w0), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_w2_ns)) return false;
        agx_w4_dspark_merge_push m0{};
        m0.cand_val_va       = L.dspark_cand_val;
        m0.cand_idx_va       = L.dspark_cand_idx;
        m0.out_topk_table_va = topk_table_va;
        m0.n_embd            = w.n_embd;
        m0.n_blocks          = n_blocks;
        m0.block_drafts      = block_drafts;
        m0.draft_pos         = 0u;
        m0.n_splits          = n_splits;
        m0.n_cand            = n_cand;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                              &m0, sizeof(m0),
                              (i_beg < block_drafts) ? AGX_BARRIER_STRONG_USC : post_barrier)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
    }

    float w2_scale = 1.0f;
    if (w.markov_w2_s && w.markov_w2_s->data && w.markov_w2_s->type == GGML_TYPE_F32) {
        w2_scale = *static_cast<const float *>(w.markov_w2_s->data);
    }

    // Ping-pong state_va across two 4 KiB halves of L.dspark_state (16 KiB) for WAR-free direct-read Mode 4!
    // pre_ran_step1_gru wrote step i_beg's state into L.dspark_state + 4096.
    uint64_t cur_state_va = pre_ran_step1_gru ? (L.dspark_state + 4096ull) : L.dspark_state;
    bool pending_slot0_merge = false;

    const uint32_t active_hint = agx_inkling2_consume_dspark_active_drafts();
    const uint32_t eff_drafts  = (active_hint > i_beg && active_hint < block_drafts) ? active_hint : block_drafts;
    if (prof) {
        prof->eff_drafts = eff_drafts;
        prof->use_q4_mk  = use_w9_q4_mk;
    }

    for (uint32_t i = i_beg; i < eff_drafts; ++i) {
        const bool is_last   = (i + 1u == eff_drafts);
        const bool cur_topk  = step_has_topk(i);
        const bool need_draw = (rnn_state_va != 0ull || !is_last || cur_topk);

        if (pending_slot0_merge) {
            // Overlap 1-WG merge0 (AGX_BARRIER_NONE) concurrently with step i's joint_gru_direct!
            agx_w4_dspark_merge_push m0{};
            m0.cand_val_va       = L.dspark_cand_val + slot0_cand_off;
            m0.cand_idx_va       = L.dspark_cand_idx + slot0_cand_off;
            m0.out_topk_table_va = topk_table_va;
            m0.n_embd            = w.n_embd;
            m0.n_blocks          = n_blocks;
            m0.block_drafts      = block_drafts;
            m0.draft_pos         = 0u;
            m0.n_splits          = n_splits;
            m0.n_cand            = n_cand;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                                  &m0, sizeof(m0), AGX_BARRIER_NONE)) {
                return false;
            }
            if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
            pending_slot0_merge = false;
        }

        if (w.joint_proj && !(i == i_beg && pre_ran_step1_gru)) {
            if (use_w15_direct_gru) {
                // Wave 15: Zero-staging direct-read Mode 4 with ping-pong state_in_va -> state_va (0 WAR race!)
                const uint64_t next_state_va = (cur_state_va == L.dspark_state)
                    ? (L.dspark_state + 4096ull) : L.dspark_state;
                agx_w7_dspark_joint_gru_push jpc{};
                jpc.joint_in_va        = L.dspark_in;
                jpc.joint_w_va         = agx_tensor_gpu_va(w.joint_proj);
                jpc.joint_b_va         = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                jpc.state_va           = next_state_va;
                jpc.markov_out_va      = L.dspark_markov;
                jpc.n_joint            = n_joint;
                jpc.rank               = w.rank;
                jpc.n_blocks           = n_blocks;
                jpc.w_wtype            = jp_wt;
                jpc.w_row_bytes        = jp_rb;
                jpc.zero_state         = (i == i_beg) ? 1u : 0u;
                jpc.state_in_va        = cur_state_va;
                jpc.direct_w1_va       = agx_tensor_gpu_va(w.markov_w1);
                jpc.direct_prev_tok_va = L.dspark_prev;
                jpc.direct_hidden_va   = hidden_va;
                jpc.direct_f_rnn_va    = has_frnn ? f_rnn_va : 0ull;
                jpc.n_embd             = w.n_embd;
                jpc.block_drafts       = block_drafts;
                jpc.draft_pos          = i;
                jpc.w1_wtype           = w1_wt;
                jpc.w1_row_bytes       = w1_rb;
                jpc.direct_flags       = has_frnn ? 2u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, w.rank, n_blocks, 1u,
                                      &jpc, sizeof(jpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                cur_state_va = next_state_va;
            } else if (use_fused_joint_gru && eng->k_w7_dspark_joint_gru) {
                // Legacy staged Mode 4 (when rank > 256)
                agx_w7_dspark_joint_gru_push jpc{};
                jpc.joint_in_va   = L.dspark_in;
                jpc.joint_w_va    = agx_tensor_gpu_va(w.joint_proj);
                jpc.joint_b_va    = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                jpc.state_va      = L.dspark_state;
                jpc.markov_out_va = L.dspark_markov;
                jpc.n_joint       = n_joint;
                jpc.rank          = w.rank;
                jpc.n_blocks      = n_blocks;
                jpc.w_wtype       = jp_wt;
                jpc.w_row_bytes   = jp_rb;
                jpc.zero_state    = (i == i_beg) ? 1u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, w.rank, n_blocks, 1u,
                                      &jpc, sizeof(jpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                if (!dispatch_dense_mm(eng->ctx, stream, w.joint_proj, L.dspark_in, L.dspark_joint_out,
                                       n_blocks, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                agx_w4_dspark_gru_push gpc{};
                gpc.joint_out_va  = L.dspark_joint_out;
                gpc.joint_b_va    = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                gpc.state_va      = L.dspark_state;
                gpc.markov_out_va = L.dspark_markov;
                gpc.rank          = w.rank;
                gpc.n_blocks      = n_blocks;
                gpc.zero_state    = (i == i_beg) ? 1u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_gru, n_blocks, 1u, 1u,
                                      &gpc, sizeof(gpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
            if (prof) {
                ++prof->n_gru;
                if (!mk_prof_flush(prof->mk_gru_ns)) return false;
            }
        }

        if (i == i_beg && overlap_slot0_topk) {
            // Overlap slot 0 top-64 extraction (SKIP_WRITE_OUT, upper cand_val/idx half) concurrently with i==1 w2_q4!
            agx_w4_dspark_w2_push w0{};
            w0.base_va         = out_logits_va;
            w0.out_logits_va   = out_logits_va;
            w0.cand_val_va     = L.dspark_cand_val + slot0_cand_off;
            w0.cand_idx_va     = L.dspark_cand_idx + slot0_cand_off;
            w0.rank            = w.rank;
            w0.n_vocab         = w.n_vocab;
            w0.n_blocks        = n_blocks;
            w0.block_drafts    = block_drafts;
            w0.draft_pos       = 0u;
            w0.n_splits        = n_splits;
            w0.flags           = AGX_W4_DSPARK_F_BASE_ONLY | AGX_W4_DSPARK_F_EMIT_TOP64 |
                                 AGX_W15_DSPARK_F_SKIP_WRITE_OUT;
            w0.base_stride_f32 = w.n_vocab;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_w2, n_splits, n_blocks, 1u,
                                  &w0, sizeof(w0), AGX_BARRIER_NONE)) {
                return false;
            }
            if (prof && !mk_prof_flush(prof->mk_slot0_w2_ns)) return false;
            pending_slot0_merge = true;
        }

        const bool fuse_w15_merge = use_w9_q4_mk && need_draw && (w2_done_cnt_va != 0ull) &&
                                    (use_w15_direct_gru || is_last || w.joint_proj == nullptr);
        if (prof && fuse_w15_merge) prof->fuse_merge = true;

        agx_w4_dspark_w2_push wpc{};
        wpc.markov_va       = L.dspark_markov;
        wpc.w2_va           = agx_tensor_gpu_va(w.markov_w2);
        wpc.w2_wtype        = w2_wt;
        wpc.w2_row_bytes    = w2_rb;
        if (use_w9_q4_mk) {
            wpc.w2_va        = eng->dspark_bound.w2_q4_bo->gpu_va;
            wpc.w2_wtype     = AGX_W8_WTYPE_Q4_32;
            wpc.w2_row_bytes = AGX_W8_Q4_32_R256_ROW_BYTES;
        }
        const uint32_t step_splits = use_w9_q4_mk ? 160u : n_splits;
        wpc.w2_bias_va      = w.markov_w2_b ? agx_tensor_gpu_va(w.markov_w2_b) : 0ull;
        wpc.base_va         = base_logits_va;
        wpc.out_logits_va   = out_logits_va;
        wpc.cand_val_va     = L.dspark_cand_val;
        wpc.cand_idx_va     = L.dspark_cand_idx;
        wpc.rank            = w.rank;
        wpc.n_vocab         = w.n_vocab;
        wpc.n_blocks        = n_blocks;
        wpc.block_drafts    = block_drafts;
        wpc.draft_pos       = i;
        wpc.n_splits        = step_splits;
        wpc.flags           = (w.markov_w2_b ? AGX_W4_DSPARK_F_HAS_W2_BIAS : 0u) |
                              (need_draw ? AGX_W4_DSPARK_F_EMIT_TOP64 : 0u) |
                              (fuse_w15_merge ? AGX_W15_DSPARK_F_FUSED_MERGE : 0u);
        wpc.w2_scale        = w2_scale;
        wpc.softcap         = w.softcap;
        wpc.inv_softcap     = (w.softcap > 0.0f) ? (1.0f / w.softcap) : 0.0f;
        wpc.base_stride_f32 = base_str;
        if (fuse_w15_merge) {
            wpc.done_cnt_va       = w2_done_cnt_va;
            wpc.rnn_state_va      = rnn_state_va;
            wpc.prev_tok_va       = L.dspark_prev;
            wpc.out_pack_va       = out_h_nextn_va;
            wpc.out_topk_table_va = cur_topk ? topk_table_va : 0ull;
            wpc.n_embd            = w.n_embd;
            wpc.n_cand            = n_cand;
        }

        const uint32_t w51_mask = agx_w51_dspark_mask();
        const uint32_t w53_mask = agx_w53_dspark_mask();
        const agx_kernel * k_w2_w53 = (use_w9_q4_mk && ((w53_mask & 0x01u) != 0u) && (i >= 4u)) ? eng->k_w53_dspark_w2_q4 : nullptr;
        const agx_kernel * k_w2_opt = k_w2_w53 ? k_w2_w53 : ((use_w9_q4_mk && ((w51_mask & 0x02u) != 0u)) ? eng->k_w51_dspark_w2_q4 : nullptr);
        const agx_kernel * k_w2 = k_w2_opt ? k_w2_opt : (use_w9_q4_mk ? eng->k_w9_dspark_w2_q4 : eng->k_w4_dspark_w2);
        const bool last_dispatch_of_head = is_last && !pending_slot0_merge && (!need_draw || fuse_w15_merge);
        const agx_barrier_mode w2_bar = last_dispatch_of_head ? post_barrier : AGX_BARRIER_STRONG_USC;
        if (!agx_cdm_dispatch(stream, k_w2, step_splits, n_blocks, 1u,
                              &wpc, sizeof(wpc), w2_bar)) {
            return false;
        }
        if (prof) {
            ++prof->n_w2;
            if (!mk_prof_flush(prof->mk_w2_ns)) return false;
        }

        if (need_draw && !fuse_w15_merge) {
            const bool fuse_next_pack = (!is_last && w.joint_proj != nullptr && !use_w15_direct_gru);
            agx_w4_dspark_merge_push mpc{};
            mpc.cand_val_va       = L.dspark_cand_val;
            mpc.cand_idx_va       = L.dspark_cand_idx;
            mpc.rnn_state_va      = rnn_state_va;
            mpc.prev_tok_va       = L.dspark_prev;
            mpc.out_pack_va       = out_h_nextn_va;
            mpc.next_w1_va        = fuse_next_pack ? agx_tensor_gpu_va(w.markov_w1) : 0ull;
            mpc.next_hidden_va    = fuse_next_pack ? hidden_va : 0ull;
            mpc.next_f_rnn_va     = fuse_next_pack ? f_rnn_va : 0ull;
            mpc.next_state_va     = fuse_next_pack ? cur_state_va : 0ull;
            mpc.next_joint_in_va  = fuse_next_pack ? L.dspark_in : 0ull;
            mpc.out_topk_table_va = cur_topk ? topk_table_va : 0ull;
            mpc.n_embd            = w.n_embd;
            mpc.n_blocks          = n_blocks;
            mpc.block_drafts      = block_drafts;
            mpc.draft_pos         = i;
            mpc.n_splits          = step_splits;
            mpc.n_cand            = n_cand;
            mpc.has_rnn_state     = (rnn_state_va != 0ull) ? 1u : 0u;
            mpc.next_rank         = w.rank;
            mpc.next_w1_wtype     = w1_wt;
            mpc.next_w1_row_bytes = w1_rb;
            mpc.next_flags        = has_frnn ? AGX_W4_DSPARK_F_HAS_FRNN : 0u;
            const agx_barrier_mode m_bar = (is_last && !pending_slot0_merge) ? post_barrier : AGX_BARRIER_STRONG_USC;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                                  &mpc, sizeof(mpc), m_bar)) {
                return false;
            }
            if (prof) {
                ++prof->n_mrg;
                if (!mk_prof_flush(prof->mk_mrg_ns)) return false;
            }
        }
    }

    if (pending_slot0_merge) {
        // Edge case: block_drafts == 2 so i == 1 was the last step
        agx_w4_dspark_merge_push m0{};
        m0.cand_val_va       = L.dspark_cand_val + slot0_cand_off;
        m0.cand_idx_va       = L.dspark_cand_idx + slot0_cand_off;
        m0.out_topk_table_va = topk_table_va;
        m0.n_embd            = w.n_embd;
        m0.n_blocks          = n_blocks;
        m0.block_drafts      = block_drafts;
        m0.draft_pos         = 0u;
        m0.n_splits          = n_splits;
        m0.n_cand            = n_cand;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                              &m0, sizeof(m0), post_barrier)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
    }
    return true;
}

bool agx_dspark_dispatch_markov_head_w4(agx_inkling2_engine *          eng,
                                        agx_cdm_stream *               stream,
                                        const agx_dspark_mtp_tensors & w,
                                        uint64_t                       anchor_toks_va,
                                        uint64_t                       base_logits_va,
                                        uint64_t                       hidden_va,
                                        uint64_t                       f_rnn_va,
                                        uint64_t                       rnn_state_va,
                                        uint64_t                       out_logits_va,
                                        uint64_t                       out_h_nextn_va,
                                        uint32_t                       n_blocks,
                                        uint32_t                       block_drafts,
                                        agx_barrier_mode               post_barrier) {
    return agx_dspark_dispatch_markov_head_w7(eng, stream, w, anchor_toks_va, base_logits_va,
                                              w.n_vocab, hidden_va, f_rnn_va, rnn_state_va,
                                              out_logits_va, out_h_nextn_va, n_blocks, block_drafts,
                                              post_barrier);
}

// ============================================================================
// Wave 4 Graph Auto-Discovery & 48-Pass Inkling-2-Mini Megakernel Execution
// ============================================================================


static void ensure_w51_dspark_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler || eng->w51_dspark_compiled) return;
    eng->w51_dspark_compiled = true;
    const uint32_t mask = agx_w51_dspark_mask();
    if (mask == 0u) return;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_glsl = [&](const char * name, const char * src, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_glsl(comp, name, src, opts);
    };

    if (mask & 0x01u) {
        eng->k_w51_dspark_lm_nvfp4_m4 = compile_glsl("agx_w51_dspark_lm_nvfp4_m4", k_glsl_w51_dspark_lm_nvfp4_m4, nullptr);
    }
    if (mask & 0x02u) {
        eng->k_w51_dspark_w2_q4 = compile_glsl("agx_w51_dspark_w2_q4", k_glsl_w51_dspark_w2_q4, "PLANAR_W2=0");
    }
}

static void ensure_w53_dspark_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler || eng->w53_dspark_compiled) return;
    eng->w53_dspark_compiled = true;
    const uint32_t mask = agx_w53_dspark_mask();
    if (mask == 0u) return;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_glsl = [&](const char * name, const char * src, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_glsl(comp, name, src, opts);
    };

    if (mask & 0x01u) {
        eng->k_w53_dspark_w2_q4 = compile_glsl("agx_w53_dspark_w2_q4", k_glsl_w53_dspark_w2_q4, nullptr);
    }
    if (mask & 0x02u) {
        eng->k_w53_dspark_gate_up_m4 = compile_glsl("agx_w53_dspark_gate_up_m4", k_glsl_w53_dspark_gate_up, "BATCH_CAP=4");
        eng->k_w53_dspark_gate_up_m8 = compile_glsl("agx_w53_dspark_gate_up_m8", k_glsl_w53_dspark_gate_up, "BATCH_CAP=8");
    }
    if (mask & 0x04u) {
        eng->k_w53_dspark_gemv_res_norm_m4 = compile_glsl("agx_w53_dspark_gemv_res_norm_m4", k_glsl_w53_dspark_gemv_res_norm, "BATCH_CAP=4");
        eng->k_w53_dspark_gemv_res_norm_m8 = compile_glsl("agx_w53_dspark_gemv_res_norm_m8", k_glsl_w53_dspark_gemv_res_norm, "BATCH_CAP=8");
    }
    if (mask & 0x08u) {
        eng->k_w53_dspark_qkv_rope_m4 = compile_glsl("agx_w53_dspark_qkv_rope_m4", k_glsl_w53_dspark_qkv_rope_fused, "BATCH_CAP=4");
    }
}

static void ensure_w8_dspark_draft_bound(agx_backend_context *         ctx,
                                         agx_inkling2_engine *         eng,
                                         const w7_dspark_draft_graph & G) {
    if (!ctx || !eng || !eng->k_w8_dspark_prep || G.n_layers == 0u) return;
    auto & B = eng->dspark_bound;
    const uint64_t cur_w2_va = G.markov.markov_w2 ? agx_tensor_gpu_va(G.markov.markov_w2) : 0ull;
    const uint64_t cur_wq0   = G.layers[0].wq ? agx_tensor_gpu_va(G.layers[0].wq) : 0ull;
    if (B.draft_bound && B.w2_src_va == cur_w2_va && B.w2_n_vocab == G.n_vocab && B.wq_src_va[0] == cur_wq0) {
        return;
    }

    if (B.w2_q4_bo) {
        agx_bo_free(ctx->drm, B.w2_q4_bo);
        B.w2_q4_bo = nullptr;
    }
    for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
        if (B.w_qkv_bo[i]) {
            agx_bo_free(ctx->drm, B.w_qkv_bo[i]);
            B.w_qkv_bo[i] = nullptr;
        }
        B.wq_src_va[i]  = 0ull;
        B.w_qkv_rows[i] = 0u;
    }
    B.w2_src_va   = cur_w2_va;
    B.w2_n_vocab  = G.n_vocab;
    B.draft_bound = true;

    struct prep_job {
        agx_w8_dspark_prep_push pc;
        uint32_t                grid_x;
    };
    std::vector<prep_job> jobs;

    // 1. SLC-Pinned Q4_32 markov_w2 (28.81 MB < 48 MiB SLC -> 1.64 TB/s across Markov steps!)
    uint32_t w2_rb = 0;
    const uint32_t w2_wt = agx_inkling2_tensor_wtype(G.markov.markov_w2, &w2_rb);
    if (G.markov.markov_w2 && G.markov.rank == 256u && w2_wt <= 2u && G.n_vocab > 0u && G.n_vocab <= 204800u) {
        const size_t w2_bytes = agx_align_up((size_t) G.n_vocab * AGX_W8_Q4_32_R256_ROW_BYTES, AGX_CACHE_LINE_BYTES);
        B.w2_q4_bo = agx_bo_alloc(ctx->drm, w2_bytes, AGX_BO_SLC_PIN, "dspark-w2-q4-slc");
        if (B.w2_q4_bo) {
            prep_job jb{};
            jb.pc.src0_va = cur_w2_va;
            jb.pc.dst_va  = B.w2_q4_bo->gpu_va;
            jb.pc.op      = 0u;
            jb.pc.n0      = G.n_vocab;
            jb.pc.n1      = w2_wt;
            jb.pc.n2      = w2_rb;
            jb.grid_x     = (G.n_vocab + 31u) / 32u;
            jobs.push_back(jb);
        }
    }

    // 2. Coalesced [wq; wk; wv] (or [wq; wk]) Q8_0_8BLK per draft layer (AGX_BO_SLC_STREAM -> never evicts w2!)
    if ((G.n_embd % 256u) == 0u) {
        const uint32_t row_bytes  = (G.n_embd / 256u) * AGX_Q8_0_CHUNK_BYTES;
        const uint32_t row_uvec4s = row_bytes / 16u;
        for (uint32_t il = 0u; il < G.n_layers && il < AGX_W7_DSPARK_MAX_LAYERS; ++il) {
            const auto & L = G.layers[il];
            B.wq_src_va[il] = L.wq ? agx_tensor_gpu_va(L.wq) : 0ull;
            const bool ok_qk = L.wq && L.wk &&
                               L.wq->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wq) &&
                               L.wk->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wk) &&
                               L.wq->ne[0] == (int64_t) G.n_embd && L.wk->ne[0] == (int64_t) G.n_embd;
            const bool ok_v  = (!L.wv) || (L.wv->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wv) &&
                                           L.wv->ne[0] == (int64_t) G.n_embd);
            if (!ok_qk || !ok_v) continue;
            const uint32_t n0  = (uint32_t) L.wq->ne[1];
            const uint32_t n1  = (uint32_t) L.wk->ne[1];
            const uint32_t n2  = L.wv ? (uint32_t) L.wv->ne[1] : 0u;
            const uint32_t tot = n0 + n1 + n2;
            const size_t   sz  = agx_align_up((size_t) tot * row_bytes, AGX_CACHE_LINE_BYTES);
            B.w_qkv_bo[il] = agx_bo_alloc(ctx->drm, sz, AGX_BO_SLC_STREAM, "dspark-wqkv-coal");
            if (B.w_qkv_bo[il]) {
                B.w_qkv_rows[il] = tot;
                prep_job jb{};
                jb.pc.src0_va    = agx_tensor_gpu_va(L.wq);
                jb.pc.src1_va    = agx_tensor_gpu_va(L.wk);
                jb.pc.src2_va    = L.wv ? agx_tensor_gpu_va(L.wv) : 0ull;
                jb.pc.dst_va     = B.w_qkv_bo[il]->gpu_va;
                jb.pc.op         = 1u;
                jb.pc.n0         = n0;
                jb.pc.n1         = n1;
                jb.pc.n2         = n2;
                jb.pc.row_uvec4s = row_uvec4s;
                jb.grid_x        = (tot * row_uvec4s + 255u) / 256u;
                jobs.push_back(jb);
            }
        }
    }

    if (!jobs.empty()) {
        agx_cdm_stream_reset(ctx->stream);
        bool ok = true;
        for (size_t j = 0; j < jobs.size(); ++j) {
            const agx_barrier_mode bar = (j + 1u == jobs.size()) ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE;
            if (!agx_cdm_dispatch(ctx->stream, eng->k_w8_dspark_prep, jobs[j].grid_x, 1u, 1u,
                                  &jobs[j].pc, sizeof(jobs[j].pc), bar)) {
                ok = false;
                break;
            }
        }
        if (!ok || agx_cdm_submit(ctx->stream, true, nullptr) != 0) {
            AGX_LOG_WARN("ensure_w8_dspark_draft_bound: GPU prep submit failed; falling back to uncoalesced/BF16");
            if (B.w2_q4_bo) {
                agx_bo_free(ctx->drm, B.w2_q4_bo);
                B.w2_q4_bo = nullptr;
            }
            for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
                if (B.w_qkv_bo[i]) {
                    agx_bo_free(ctx->drm, B.w_qkv_bo[i]);
                    B.w_qkv_bo[i] = nullptr;
                }
                B.w_qkv_rows[i] = 0u;
            }
        }
    }
}

// ============================================================================
// Wave 8: Fused 3-Stage DSpark Inject Graph (`build_inject_ctx_mix` -> 5 disp!)
// Kills the 28-dispatch 0.75 ms mystery submit between Target Verify & Draft!
// ============================================================================


static void ensure_w8_dspark_inject_bound(agx_backend_context *          ctx,
                                          agx_inkling2_engine *          eng,
                                          const w8_dspark_inject_graph & G) {
    if (!ctx || !eng || !eng->k_w8_dspark_prep || G.n_layers == 0u) return;
    auto & B = eng->dspark_bound;
    const uint64_t cur_wk0 = G.layers[0].wk_ctx ? agx_tensor_gpu_va(G.layers[0].wk_ctx) : 0ull;
    if (B.inject_bound && B.wk_ctx_va[0] == cur_wk0) {
        return;
    }

    for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
        if (B.w_kv_ctx_bo[i]) {
            agx_bo_free(ctx->drm, B.w_kv_ctx_bo[i]);
            B.w_kv_ctx_bo[i] = nullptr;
        }
        B.wk_ctx_va[i]     = 0ull;
        B.w_kv_ctx_rows[i] = 0u;
    }
    B.inject_bound = true;

    const uint32_t D = G.n_embd;
    if ((D % 256u) != 0u) return;
    const uint32_t row_bytes  = (D / 256u) * AGX_Q8_0_CHUNK_BYTES;
    const uint32_t row_uvec4s = row_bytes / 16u;

    struct prep_job {
        agx_w8_dspark_prep_push pc;
        uint32_t                grid_x;
    };
    std::vector<prep_job> jobs;

    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        const auto & L = G.layers[il];
        B.wk_ctx_va[il] = L.wk_ctx ? agx_tensor_gpu_va(L.wk_ctx) : 0ull;
        const bool ok = L.wk_ctx && L.wv_ctx &&
                        L.wk_ctx->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wk_ctx) &&
                        L.wv_ctx->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wv_ctx);
        if (!ok) continue;
        const uint32_t n0  = (uint32_t) L.wk_ctx->ne[1];
        const uint32_t n1  = (uint32_t) L.wv_ctx->ne[1];
        const uint32_t tot = n0 + n1;
        const size_t   sz  = agx_align_up((size_t) tot * row_bytes, AGX_CACHE_LINE_BYTES);
        // Read only 1x/round -> AGX_BO_SLC_STREAM so it NEVER evicts w2_q4_bo from 48 MiB SLC!
        B.w_kv_ctx_bo[il] = agx_bo_alloc(ctx->drm, sz, AGX_BO_SLC_STREAM, "dspark-wkv-ctx-coal");
        if (B.w_kv_ctx_bo[il]) {
            B.w_kv_ctx_rows[il] = tot;
            prep_job jb{};
            jb.pc.src0_va    = agx_tensor_gpu_va(L.wk_ctx);
            jb.pc.src1_va    = agx_tensor_gpu_va(L.wv_ctx);
            jb.pc.dst_va     = B.w_kv_ctx_bo[il]->gpu_va;
            jb.pc.op         = 1u;
            jb.pc.n0         = n0;
            jb.pc.n1         = n1;
            jb.pc.row_uvec4s = row_uvec4s;
            jb.grid_x        = (tot * row_uvec4s + 255u) / 256u;
            jobs.push_back(jb);
        }
    }

    if (!jobs.empty()) {
        agx_cdm_stream_reset(ctx->stream);
        bool ok = true;
        for (size_t j = 0; j < jobs.size(); ++j) {
            const agx_barrier_mode bar = (j + 1u == jobs.size()) ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE;
            if (!agx_cdm_dispatch(ctx->stream, eng->k_w8_dspark_prep, jobs[j].grid_x, 1u, 1u,
                                  &jobs[j].pc, sizeof(jobs[j].pc), bar)) {
                ok = false;
                break;
            }
        }
        if (!ok || agx_cdm_submit(ctx->stream, true, nullptr) != 0) {
            for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
                if (B.w_kv_ctx_bo[i]) {
                    agx_bo_free(ctx->drm, B.w_kv_ctx_bo[i]);
                    B.w_kv_ctx_bo[i] = nullptr;
                }
                B.w_kv_ctx_rows[i] = 0u;
            }
        }
    }
}

bool agx_i2_execute_dspark_inject_cgraph(agx_backend_context *          ctx,
                                         const w8_dspark_inject_graph & G) {
    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng) || !agx_gemm_init(ctx)) return false;

    const uint32_t M    = G.n_tokens;
    const uint32_t D    = G.n_embd;
    const uint32_t Hkv  = G.n_head_kv;
    const uint32_t hd   = G.head_dim;
    const uint32_t kv_d = Hkv * hd;

    // Keep M <= 64 decode/verify single-chunk; for large-M prefill (M > 64),
    // chunk into 512-token SLC-resident slices (~25.5 MiB SLC_PIN scratch) inside ONE CDM stream.
    const uint32_t M_chunk = (M > 64u) ? std::min<uint32_t>(M, 512u) : M;
    const uint32_t M_cap   = std::max<uint32_t>(M_chunk, 8u);

    const size_t sz_cur_l     = agx_align_up((size_t) M_cap * D * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_cur_f16_l = agx_align_up((size_t) M_cap * D * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv_one    = agx_align_up((size_t) M_cap * kv_d * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv_l      = 2u * sz_kv_one;
    const size_t need_sz      = std::max<size_t>(G.n_layers * (sz_cur_l + sz_kv_l + sz_cur_f16_l), 8u * 1024u * 1024u);

    if (!eng->dspark_scratch_bo || eng->dspark_scratch_bo->size < need_sz) {
        if (eng->dspark_scratch_bo) {
            agx_cdm_wait(ctx->stream, nullptr);
            agx_bo_free(ctx->drm, eng->dspark_scratch_bo);
            eng->dspark_scratch_bo = nullptr;
        }
        const uint32_t bo_flags = (need_sz <= 32u * 1024u * 1024u)
            ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
            : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
        eng->dspark_scratch_bo = agx_bo_alloc(ctx->drm, need_sz, bo_flags, "dspark-draft-scratch");
        if (!eng->dspark_scratch_bo) return false;
    }

    ensure_w8_dspark_inject_bound(ctx, eng, G);

    bool use_coal_kv = ((D % 256u) == 0u);
    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        if (!eng->dspark_bound.w_kv_ctx_bo[il]) use_coal_kv = false;
    }

    const uint64_t sb            = eng->dspark_scratch_bo->gpu_va;
    const uint64_t va_cur_l0     = sb;
    const uint64_t va_kv_l0      = sb + (uint64_t) G.n_layers * sz_cur_l;
    const uint64_t va_cur_f16_l0 = va_kv_l0 + (uint64_t) G.n_layers * sz_kv_l;

    agx_cdm_stream * stream = ctx->stream;
    agx_cdm_stream_reset(stream);

    agx_cdm_stats cdm_before{};
    const bool   emit_stats = (M > 64u && agx_flag_stats());
    if (emit_stats) {
        agx_cdm_get_stats(stream, &cdm_before);
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += M_chunk) {
        const uint32_t mc      = std::min<uint32_t>(M_chunk, M - m0);
        const bool     is_last = (m0 + mc >= M);
        const agx_kernel * k_inj_q8 = (mc <= 4u) ? eng->k_w9_q8_gemv_m4_f16
                                    : ((mc == 5u && eng->k_w9_q8_gemv_m5_f16) ? eng->k_w9_q8_gemv_m5_f16
                                    : ((mc == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
                                    : ((mc == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                                              : eng->k_w9_q8_gemv_m8_f16)));
        const bool use_w12_inj_f16 = (use_coal_kv && mc >= 1u && mc <= 8u && k_inj_q8 != nullptr);

        // Stage 1 (1 dispatch): Gather target features + all [f_rnn, cur_0..L-1] ctx_mix + RMSNorm*w (+ FP16 mirror for M<=8!)
        {
            agx_w8_dspark_inject_mix_push mpc{};
            if (G.embd_rows_va != 0ull) {
                mpc.feat_src_va  = G.feat_src_va;
                mpc.embd_rows_va = G.embd_rows_va + (uint64_t) m0 * sizeof(int32_t);
            } else {
                mpc.feat_src_va  = G.feat_src_va + (uint64_t) m0 * (uint64_t) G.feat_row_f32 * sizeof(float);
                mpc.embd_rows_va = 0ull;
            }
            mpc.n_embd       = D;
            mpc.n_target     = G.n_target;
            mpc.n_tokens     = mc;
            mpc.feat_row_f32 = G.feat_row_f32;
            mpc.rms_eps      = G.rms_eps;

            uint32_t slot   = 0u;
            uint32_t wtypes = 0u;
            uint32_t rb_tmp = 0u;
            if (G.has_f_rnn) {
                mpc.mix_w_va[slot]  = agx_tensor_gpu_va(G.markov_ctx_mix);
                mpc.norm_w_va[slot] = agx_tensor_gpu_va(G.markov_ctx_norm);
                mpc.out_va[slot]    = G.f_rnn_va + (uint64_t) m0 * (uint64_t) D * sizeof(float);
                wtypes |= (agx_inkling2_tensor_wtype(G.markov_ctx_mix, &rb_tmp) & 3u) << (slot * 2u);
                ++slot;
            }
            for (uint32_t il = 0u; il < G.n_layers; ++il) {
                mpc.mix_w_va[slot]   = agx_tensor_gpu_va(G.layers[il].ctx_mix);
                mpc.norm_w_va[slot]  = agx_tensor_gpu_va(G.layers[il].ctx_norm);
                mpc.out_va[slot]     = va_cur_l0 + (uint64_t) il * sz_cur_l;
                mpc.out_f16_va[slot] = use_w12_inj_f16 ? (va_cur_f16_l0 + (uint64_t) il * sz_cur_f16_l) : 0ull;
                wtypes |= (agx_inkling2_tensor_wtype(G.layers[il].ctx_mix, &rb_tmp) & 3u) << (slot * 2u);
                ++slot;
            }
            mpc.n_slots    = slot;
            mpc.mix_wtypes = wtypes;

            const bool use_mix14 = (mc > 32u && D <= 3072u && slot <= 4u &&
                                    eng->k_w11_dspark_inject_mix_fused != nullptr);
            if (use_mix14) {
                if (!agx_cdm_dispatch(stream, eng->k_w11_dspark_inject_mix_fused, mc, 1u, 1u,
                                      &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                if (!agx_cdm_dispatch(stream, eng->k_w8_dspark_inject_mix, slot, mc, 1u,
                                      &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
        }

        // Stage 2 (3 concurrent 0-barrier dispatches): [wk_ctx; wv_ctx] @ cur_il!
        for (uint32_t il = 0u; il < G.n_layers; ++il) {
            const auto & L          = G.layers[il];
            const uint64_t cur_va   = va_cur_l0 + (uint64_t) il * sz_cur_l;
            const uint64_t kv_il_va = va_kv_l0  + (uint64_t) il * sz_kv_l;
            const agx_barrier_mode last_bar = (il + 1u == G.n_layers) ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_NONE;
            if (use_w12_inj_f16) {
                const uint32_t tot_rows = eng->dspark_bound.w_kv_ctx_rows[il];
                agx_w9_q8_gemv_m_push ipc{};
                ipc.w_va     = eng->dspark_bound.w_kv_ctx_bo[il]->gpu_va;
                ipc.x_va     = va_cur_f16_l0 + (uint64_t) il * sz_cur_f16_l;
                ipc.y_va     = kv_il_va;
                ipc.M        = mc;
                ipc.N        = tot_rows;
                ipc.K        = D;
                ipc.x_stride = D;
                ipc.y_stride = tot_rows;
                if (!agx_cdm_dispatch(stream, k_inj_q8, (tot_rows + 7u) / 8u, 1u, 1u,
                                      &ipc, sizeof(ipc), last_bar)) {
                    return false;
                }
            } else if (use_coal_kv) {
                const uint32_t tot_rows = eng->dspark_bound.w_kv_ctx_rows[il];
                if (!agx_gemm_dispatch_raw_q8_0(ctx, stream, eng->dspark_bound.w_kv_ctx_bo[il]->gpu_va,
                                                cur_va, kv_il_va, mc, tot_rows, D, last_bar, D, tot_rows)) {
                    return false;
                }
            } else {
                if (!dispatch_dense_mm(ctx, stream, L.wk_ctx, cur_va, kv_il_va, mc,
                                       L.wv_ctx ? AGX_BARRIER_NONE : last_bar)) {
                    return false;
                }
                if (L.wv_ctx) {
                    if (!dispatch_dense_mm(ctx, stream, L.wv_ctx, cur_va, kv_il_va + sz_kv_one, mc, last_bar)) {
                        return false;
                    }
                }
            }
        }

        // Stage 3 (1 dispatch across all layers!): k_ctx_norm + RoPE + [FWHT128] + K/V SET_ROWS!
        {
            agx_w8_dspark_inject_kv_push kpc{};
            kpc.k_raw_base_va        = va_kv_l0;
            kpc.v_raw_base_va        = use_coal_kv
                ? (va_kv_l0 + (uint64_t) kv_d * sizeof(float))
                : (va_kv_l0 + (G.layers[0].wv_ctx ? sz_kv_one : 0u));
            kpc.inp_pos_va           = G.inp_pos_va ? (G.inp_pos_va + (uint64_t) m0 * sizeof(int32_t)) : 0ull;
            kpc.rope_freq_va         = G.rope_freq_va;
            kpc.n_layers             = G.n_layers;
            kpc.n_head_kv            = Hkv;
            kpc.head_dim             = hd;
            kpc.n_tokens             = mc;
            kpc.layer_raw_stride_f32 = (uint32_t) (sz_kv_l / sizeof(float));
            kpc.k_raw_stride_f32     = use_coal_kv ? (2u * kv_d) : kv_d;
            kpc.v_raw_stride_f32     = use_coal_kv ? (2u * kv_d) : kv_d;
            kpc.k_ids_nb0_B          = G.layers[0].k_ids_nb0;
            kpc.v_ids_nb0_B          = G.layers[0].v_ids_nb0;
            kpc.rope_n_dims          = G.rope_n_dims;
            kpc.rms_eps              = G.rms_eps;
            kpc.theta_scale          = G.theta_scale;
            kpc.freq_scale           = G.freq_scale;
            kpc.attn_factor          = G.attn_factor;
            for (uint32_t il = 0u; il < G.n_layers; ++il) {
                const auto & L        = G.layers[il];
                kpc.k_norm_va[il]     = agx_tensor_gpu_va(L.k_ctx_norm);
                kpc.k_store_va[il]    = L.k_store_va;
                kpc.v_store_va[il]    = L.v_store_va;
                kpc.k_idxs_va[il]     = L.k_idxs_va + (uint64_t) m0 * (uint64_t) L.k_ids_nb0;
                kpc.v_idxs_va[il]     = L.v_idxs_va + (uint64_t) m0 * (uint64_t) L.v_ids_nb0;
                kpc.k_store_nb1_B[il] = L.k_store_nb1;
                kpc.v_store_nb1_B[il] = L.v_store_nb1;
                kpc.layer_flags[il]   = (!L.wv_ctx ? AGX_W7_DSPARK_QKV_SHARED_KV : 0u) |
                                        (L.has_rope ? AGX_W7_DSPARK_QKV_HAS_ROPE : 0u) |
                                        ((G.rope_mode & 2u) ? AGX_W7_DSPARK_QKV_ROPE_NEOX : 0u) |
                                        (L.k_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_K : 0u) |
                                        (L.k_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_K : 0u) |
                                        (L.v_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_V : 0u) |
                                        (L.v_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_V : 0u) |
                                        (L.kv_is_q8 ? AGX_W7_DSPARK_QKV_KV_Q8_0 : 0u) |
                                        (L.k_ids_is_i64 ? AGX_W7_DSPARK_QKV_K_IDS_I64 : 0u) |
                                        (L.v_ids_is_i64 ? AGX_W7_DSPARK_QKV_V_IDS_I64 : 0u);
            }
            const agx_barrier_mode s3_bar = is_last ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_STRONG_USC;
            if (!agx_cdm_dispatch(stream, eng->k_w8_dspark_inject_kv, 2u * Hkv, mc, G.n_layers,
                                  &kpc, sizeof(kpc), s3_bar)) {
                return false;
            }
        }
    }

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    // Async inject when G.has_f_rnn && G.embd_rows_va != 0 && !emit_stats (overlaps with next draft on lazy double-ring!)
    const bool async_inject = (G.has_f_rnn && G.embd_rows_va != 0ull && !emit_stats);
    uint64_t gpu_ns = 0;
    if (agx_cdm_submit(stream, !async_inject, (!async_inject && emit_stats) ? &gpu_ns : nullptr) != 0) {
        AGX_LOG_ERROR("execute_dspark_inject_cgraph: CDM submit failed");
        return false;
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx DSPARK INJECT STATS] M=%u chunk=%u layers=%u coal=%d mix14=%d "
                     "dispatches=%llu usc_bar=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     M, M_chunk, G.n_layers, use_coal_kv ? 1 : 0, (M_chunk > 32u && D <= 3072u) ? 1 : 0,
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }
    return true;
}

bool agx_i2_execute_dspark_draft_cgraph(agx_backend_context *         ctx,
                                        const w7_dspark_draft_graph & G) {
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng)) return false;
    agx_slc_arena * slc = agx_backend_get_slc_arena(ctx);
    if (!slc || !agx_gemm_init(ctx)) return false;
    if (!ctx->kv_hybrid_state) {
        agx_kv_hybrid_config kcfg;
        kcfg.n_slots = 48;
        kcfg.max_full_tokens = 4096;
        ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
        if (!ctx->kv_hybrid_state) return false;
    }

    const uint32_t M     = G.n_tokens;
    const uint32_t M_cap = std::max<uint32_t>(M, 8u);
    const uint32_t D     = G.n_embd;
    const uint32_t Hq    = G.n_head_q;
    const uint32_t Hkv   = G.n_head_kv;
    const uint32_t hd    = G.head_dim;
    const uint32_t F     = G.n_ff;

    // Partition dedicated scratch BO for DSpark draft activations (sized to >= 8 MiB so bo_epoch never bumps!)
    const size_t sz_embd     = agx_align_up((size_t) M_cap * D * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_embd_f16 = agx_align_up((size_t) M_cap * D * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_q        = agx_align_up((size_t) M_cap * Hq * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv       = agx_align_up((size_t) M_cap * Hkv * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_qkv      = agx_align_up((size_t) M_cap * (Hq + 2u * Hkv) * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_gu       = agx_align_up((size_t) M_cap * 2u * F * sizeof(float), AGX_CACHE_LINE_BYTES);
    const uint32_t w51_mask  = agx_w51_dspark_mask();
    if (w51_mask != 0u) {
        ensure_w51_dspark_kernels(eng);
    }
    const uint32_t w53_mask  = agx_w53_dspark_mask();
    if (w53_mask != 0u) {
        ensure_w53_dspark_kernels(eng);
    }

    const size_t sz_inter    = agx_align_up((size_t) M_cap * F * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_inter_f16= agx_align_up((size_t) M_cap * F * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_ss       = agx_align_up((size_t) ((D + 7u) / 8u) * 32u * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_counters = 69u * AGX_CACHE_LINE_BYTES; // [0]=Mode15 done_cnt, [1..64]=Mode16 done_heads, [65..68]=Mode13 fused merge done_cnt[0..3]
    // Wave 60 Bug-2 Fix: ALWAYS isolate va_lm_pad inside dspark_scratch_bo so it is
    // strictly disjoint from every ggml_gallocr output buffer (final_out_va, final_h_nextn_va,
    // topk_rows[0..7]). Previously gallocr could alias lm_head_pad_va with h_nextn/topk,
    // causing Markov steps 0..6 writes to clobber va_lm_pad[7] before step 7 read it!
    const size_t sz_lm_pad   = agx_align_up((size_t) M * G.n_vocab_padded * sizeof(float), AGX_CACHE_LINE_BYTES);
    static const bool dspark_profile = agx_env_nonzero("GGML_AGX_DSPARK_PROFILE");
    const size_t sz_prof_topk = (dspark_profile && G.has_any_topk && !G.topk_rows.empty())
        ? agx_align_up(G.topk_rows.size() * sizeof(agx_w7_dspark_topk_entry), AGX_CACHE_LINE_BYTES) : 0u;

    size_t cur_off = 0;
    auto take_off = [&](size_t sz) -> size_t {
        size_t o = cur_off;
        cur_off += agx_align_up(sz, AGX_CACHE_LINE_BYTES);
        return o;
    };
    const size_t o_cur_a     = take_off(sz_embd);
    const size_t o_cur_b     = take_off(sz_embd);
    const size_t o_norm      = take_off(sz_embd);
    const size_t o_norm_f16  = take_off(sz_embd_f16);
    const size_t o_wo_out    = take_off(sz_embd);
    const size_t o_qkv_raw   = take_off(sz_qkv);
    const size_t o_k_raw_fb  = take_off(sz_kv);
    const size_t o_v_raw_fb  = take_off(sz_kv);
    const size_t o_q_out     = take_off(sz_q);
    const size_t o_attn_out  = take_off(sz_q);
    const size_t o_gu_out    = take_off(sz_gu);
    const size_t o_inter     = take_off(sz_inter);
    const size_t o_inter_f16 = take_off(sz_inter_f16);
    const size_t o_ss        = take_off(sz_ss);
    const size_t o_counters  = take_off(sz_counters);
    const size_t o_lm_pad    = take_off(sz_lm_pad);
    const size_t o_prof_topk = sz_prof_topk ? take_off(sz_prof_topk) : 0u;
    const size_t alloc_sz    = std::max<size_t>(cur_off, 8u * 1024u * 1024u);

    if (!eng->dspark_scratch_bo || eng->dspark_scratch_bo->size < alloc_sz) {
        if (eng->dspark_scratch_bo) {
            agx_cdm_wait(ctx->stream, nullptr);
            agx_bo_free(ctx->drm, eng->dspark_scratch_bo);
            eng->dspark_scratch_bo = nullptr;
        }
        eng->dspark_scratch_bo = agx_bo_alloc(ctx->drm, alloc_sz,
                                              AGX_BO_SLC_PIN | AGX_BO_WRITEBACK,
                                              "dspark-draft-scratch");
        if (!eng->dspark_scratch_bo) return false;
    }

    // Bind SLC-resident Q4_32 markov_w2 (28.81 MB < 48 MiB SLC) + coalesced [wq; wk; wv] once on round 1!
    ensure_w8_dspark_draft_bound(ctx, eng, G);

    const uint64_t sb            = eng->dspark_scratch_bo->gpu_va;
    const uint64_t va_cur_a      = sb + o_cur_a;
    const uint64_t va_cur_b      = sb + o_cur_b;
    const uint64_t va_norm       = sb + o_norm;
    const uint64_t va_norm_f16   = sb + o_norm_f16;
    const uint64_t va_wo_out     = sb + o_wo_out;
    const uint64_t va_qkv_raw    = sb + o_qkv_raw;
    const uint64_t va_k_raw_fb   = sb + o_k_raw_fb;
    const uint64_t va_v_raw_fb   = sb + o_v_raw_fb;
    const uint64_t va_q_out      = sb + o_q_out;
    const uint64_t va_attn_out   = sb + o_attn_out;
    const uint64_t va_gu_out     = sb + o_gu_out;
    const uint64_t va_inter      = sb + o_inter;
    const uint64_t va_inter_f16  = sb + o_inter_f16;
    const uint64_t va_ss         = sb + o_ss;
    const uint64_t va_done_cnt    = sb + o_counters;
    const uint64_t va_done_heads  = sb + o_counters + AGX_CACHE_LINE_BYTES;
    const uint64_t va_w2_done_cnt = sb + o_counters + 65u * AGX_CACHE_LINE_BYTES;
    const uint64_t va_lm_pad      = sb + o_lm_pad;

    auto * kv_pool = static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state);
    agx_cdm_stream * stream = ctx->stream;

    auto try_w9_q8_gemv = [&](uint64_t w_va, uint64_t x_f16_va,
                              uint64_t y_va, uint32_t N, uint32_t K, uint32_t y_str,
                              bool allow_m8, agx_barrier_mode bar,
                              uint64_t slot0_y_va = 0ull, uint32_t slot0_y_str = 0u,
                              uint32_t slot0_blk_drafts = 0u) -> bool {
        if (x_f16_va == 0ull || (K % 256u) != 0u || M == 0u || M > 8u) return false;
        if (M > 5u && !allow_m8) return false;
        const agx_kernel * k = (M <= 4u)
            ? eng->k_w9_q8_gemv_m4_f16
            : ((M == 5u && eng->k_w9_q8_gemv_m5_f16) ? eng->k_w9_q8_gemv_m5_f16
            : ((M == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
            : ((M == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                     : eng->k_w9_q8_gemv_m8_f16)));
        if (!k) return false;
        agx_w9_q8_gemv_m_push pc{};
        pc.w_va             = w_va;
        pc.x_va             = x_f16_va;
        pc.y_va             = y_va;
        pc.M                = M;
        pc.N                = N;
        pc.K                = K;
        pc.x_stride         = K;
        pc.y_stride         = y_str;
        pc.slot0_y_va       = slot0_y_va;
        pc.slot0_y_stride   = slot0_y_str;
        pc.slot0_blk_drafts = slot0_blk_drafts;
        return agx_cdm_dispatch(stream, k, (N + 7u) / 8u, 1u, 1u, &pc, sizeof(pc), bar);
    };

    const bool w53_use_rn  = ((w53_mask & 0x04u) != 0u);
    const bool w53_use_qkv = ((w53_mask & 0x08u) != 0u);
    const bool w53_use_gu  = ((w53_mask & 0x02u) != 0u);

    const agx_kernel * k_gemv_rn = (M <= 4u)
        ? ((w53_use_rn && eng->k_w53_dspark_gemv_res_norm_m4) ? eng->k_w53_dspark_gemv_res_norm_m4 : eng->k_w14_dspark_gemv_res_norm_m4)
        : ((M <= 8u && w53_use_rn && eng->k_w53_dspark_gemv_res_norm_m8) ? eng->k_w53_dspark_gemv_res_norm_m8
        : ((M == 5u) ? eng->k_w14_dspark_gemv_res_norm_m5
        : ((M <= 8u) ? eng->k_w14_dspark_gemv_res_norm_m8 : nullptr)));
    const uint32_t gemv_rn_gx = D / 8u;
    const agx_kernel * k_qkv_rf  = (M <= 4u)
        ? ((w53_use_qkv && eng->k_w53_dspark_qkv_rope_m4) ? eng->k_w53_dspark_qkv_rope_m4 : eng->k_w14_dspark_qkv_rope_fused_m4)
        : ((M == 5u) ? eng->k_w14_dspark_qkv_rope_fused_m5
        : ((M <= 8u) ? eng->k_w14_dspark_qkv_rope_fused_m8 : nullptr));
    uint32_t n_q16_hits = 0u, n_w15_hits = 0u, n_d15_hits = 0u;

    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_cdm_stream_reset(stream);
    agx_cdm_stats cdm_before{};
    agx_cdm_get_stats(stream, &cdm_before);

    agx_dspark_mk_prof_ns dprof{};
    if (dspark_profile && sz_prof_topk > 0u && eng->dspark_scratch_bo->cpu_ptr) {
        std::memcpy(static_cast<uint8_t *>(eng->dspark_scratch_bo->cpu_ptr) + o_prof_topk,
                    G.topk_rows.data(), G.topk_rows.size() * sizeof(agx_w7_dspark_topk_entry));
        dprof.topk_tbl_va = sb + o_prof_topk;
    }
    auto dprof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!dspark_profile) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };

    // Step 0: Fused Input Block (anchor embd + tok_norm + mask_embd + scale + blk.0.attn_norm + counter zero!)
    {
        uint32_t emb_rb = 0, msk_rb = 0;
        agx_w7_dspark_inp_block_push ipc{};
        ipc.tok_embd_va      = agx_tensor_gpu_va(G.tok_embd);
        ipc.tok_ids_va       = G.inp_tokens_va;
        ipc.tok_norm_va      = G.tok_norm ? agx_tensor_gpu_va(G.tok_norm) : 0ull;
        ipc.mask_embd_va     = G.mask_embd ? agx_tensor_gpu_va(G.mask_embd) : 0ull;
        ipc.attn_norm0_va    = agx_tensor_gpu_va(G.layers[0].attn_norm);
        ipc.out_cur_va       = va_cur_a;
        ipc.out_norm_va      = va_norm;
        ipc.out_norm_f16_va  = va_norm_f16;
        ipc.zero_counters_va = va_done_cnt;
        ipc.zero_counters_n  = 69u;
        ipc.n_embd           = D;
        ipc.n_tokens         = M;
        ipc.block_drafts     = G.block_drafts;
        ipc.embd_wtype       = agx_inkling2_tensor_wtype(G.tok_embd, &emb_rb);
        ipc.embd_row_bytes   = emb_rb;
        ipc.mask_wtype       = G.mask_embd ? agx_inkling2_tensor_wtype(G.mask_embd, &msk_rb) : 0u;
        ipc.mask_row_bytes   = msk_rb;
        ipc.embd_scale       = G.embd_scale;
        ipc.rms_eps          = G.rms_eps;
        if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_inp_block, M, 1u, 1u,
                              &ipc, sizeof(ipc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        if (!dprof_flush(dprof.inp_ns)) return false;
    }

    uint64_t inp_l_va = va_cur_a;
    uint64_t alt_l_va = va_cur_b;

    // Step 1: 3-Layer Fused DSpark Draft Body (Wave 14: 5 STRONG_USC/layer = exact TLA+ lower bound!)
    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        const auto & L = G.layers[il];

        // 1a+1b. Fused 32-ActSG Coalesced W_qkv + Head-Local Q/K RMSNorm + RoPE + FWHT + KV-Store (Mode 16)
        const bool use_coal_qkv = (D % 256u) == 0u &&
                                  il < AGX_W7_DSPARK_MAX_LAYERS &&
                                  eng->dspark_bound.w_qkv_bo[il] != nullptr &&
                                  eng->dspark_bound.wq_src_va[il] == agx_tensor_gpu_va(L.wq);
        const uint32_t qkv_flags = (!L.wv ? AGX_W7_DSPARK_QKV_SHARED_KV : 0u) |
                                   (L.has_rope ? AGX_W7_DSPARK_QKV_HAS_ROPE : 0u) |
                                   ((L.rope_mode & 2u) ? AGX_W7_DSPARK_QKV_ROPE_NEOX : 0u) |
                                   (L.k_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_K : 0u) |
                                   (L.k_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_K : 0u) |
                                   (L.v_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_V : 0u) |
                                   (L.v_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_V : 0u) |
                                   (L.kv_is_q8 ? AGX_W7_DSPARK_QKV_KV_Q8_0 : 0u) |
                                   (L.k_ids_is_i64 ? AGX_W7_DSPARK_QKV_K_IDS_I64 : 0u) |
                                   (L.v_ids_is_i64 ? AGX_W7_DSPARK_QKV_V_IDS_I64 : 0u);
        const uint32_t tot_qkv_heads = Hq + (L.wv ? 2u * Hkv : Hkv);
        const bool use_fused_qkv_rope = use_coal_qkv && (hd == 128u) && (M >= 1u && M <= 8u) &&
                                        (k_qkv_rf != nullptr) && (tot_qkv_heads <= 64u) &&
                                        (eng->dspark_bound.w_qkv_rows[il] == tot_qkv_heads * 128u);
        if (use_fused_qkv_rope) {
            agx_w14_dspark_qkv_rope_fused_push fpc{};
            fpc.w_qkv_va      = eng->dspark_bound.w_qkv_bo[il]->gpu_va;
            fpc.x_f16_va      = va_norm_f16;
            fpc.qkv_raw_va    = va_qkv_raw;
            fpc.done_heads_va = va_done_heads;
            fpc.q_norm_va     = agx_tensor_gpu_va(L.attn_q_norm);
            fpc.k_norm_va     = agx_tensor_gpu_va(L.attn_k_norm);
            fpc.inp_pos_va    = G.inp_pos_va;
            fpc.rope_freq_va  = L.rope_freq_va;
            fpc.q_out_va      = va_q_out;
            fpc.k_store_va    = L.k_store_va;
            fpc.v_store_va    = L.v_store_va;
            fpc.k_idxs_va     = L.k_idxs_va;
            fpc.v_idxs_va     = L.v_idxs_va;
            fpc.M             = M;
            fpc.K             = D;
            fpc.tot_rows      = eng->dspark_bound.w_qkv_rows[il];
            fpc.n_head_q      = Hq;
            fpc.n_head_kv     = Hkv;
            fpc.rope_n_dims   = L.rope_n_dims;
            fpc.k_store_nb1_B = L.k_store_nb1;
            fpc.v_store_nb1_B = L.v_store_nb1;
            fpc.k_ids_nb0_B   = L.k_ids_nb0;
            fpc.v_ids_nb0_B   = L.v_ids_nb0;
            fpc.flags         = qkv_flags;
            fpc.rms_eps       = G.rms_eps;
            fpc.theta_scale   = L.theta_scale;
            fpc.freq_scale    = L.freq_scale;
            fpc.attn_factor   = L.attn_factor;
            if (!agx_cdm_dispatch(stream, k_qkv_rf, tot_qkv_heads * 16u, 1u, 1u,
                                  &fpc, sizeof(fpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_q16_hits;
        } else {
            uint64_t q_raw_va = va_qkv_raw;
            uint64_t k_raw_va = va_k_raw_fb;
            uint64_t v_raw_va = L.wv ? va_v_raw_fb : k_raw_va;
            uint32_t q_str = Hq * hd, k_str = Hkv * hd, v_str = Hkv * hd;
            if (use_coal_qkv) {
                const uint32_t tot_rows = eng->dspark_bound.w_qkv_rows[il];
                q_raw_va = va_qkv_raw;
                k_raw_va = va_qkv_raw + (uint64_t) (Hq * hd) * sizeof(float);
                v_raw_va = L.wv ? (k_raw_va + (uint64_t) (Hkv * hd) * sizeof(float)) : k_raw_va;
                q_str = k_str = v_str = tot_rows;
                if (!try_w9_q8_gemv(eng->dspark_bound.w_qkv_bo[il]->gpu_va, va_norm_f16,
                                    va_qkv_raw, tot_rows, D, tot_rows, false, AGX_BARRIER_STRONG_USC)) {
                    if (!agx_gemm_dispatch_raw_q8_0(ctx, stream, eng->dspark_bound.w_qkv_bo[il]->gpu_va,
                                                    va_norm, va_qkv_raw, M, tot_rows, D,
                                                    AGX_BARRIER_STRONG_USC, D, tot_rows)) {
                        return false;
                    }
                }
            } else {
                if (!dispatch_dense_mm(ctx, stream, L.wq, va_norm, q_raw_va, M, AGX_BARRIER_NONE)) return false;
                if (!dispatch_dense_mm(ctx, stream, L.wk, va_norm, k_raw_va, M, L.wv ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC)) return false;
                if (L.wv) {
                    if (!dispatch_dense_mm(ctx, stream, L.wv, va_norm, v_raw_va, M, AGX_BARRIER_STRONG_USC)) return false;
                }
            }

            agx_w7_dspark_qkv_rope_push qpc{};
            qpc.q_raw_va         = q_raw_va;
            qpc.k_raw_va         = k_raw_va;
            qpc.v_raw_va         = v_raw_va;
            qpc.q_norm_va        = agx_tensor_gpu_va(L.attn_q_norm);
            qpc.k_norm_va        = agx_tensor_gpu_va(L.attn_k_norm);
            qpc.inp_pos_va       = G.inp_pos_va;
            qpc.rope_freq_va     = L.rope_freq_va;
            qpc.q_out_va         = va_q_out;
            qpc.k_store_va       = L.k_store_va;
            qpc.v_store_va       = L.v_store_va;
            qpc.k_idxs_va        = L.k_idxs_va;
            qpc.v_idxs_va        = L.v_idxs_va;
            qpc.q_raw_stride_f32 = q_str;
            qpc.k_raw_stride_f32 = k_str;
            qpc.v_raw_stride_f32 = v_str;
            qpc.n_head_q         = Hq;
            qpc.n_head_kv        = Hkv;
            qpc.head_dim         = hd;
            qpc.n_tokens         = M;
            qpc.rope_n_dims      = L.rope_n_dims;
            qpc.k_store_nb1_B    = L.k_store_nb1;
            qpc.v_store_nb1_B    = L.v_store_nb1;
            qpc.k_ids_nb0_B      = L.k_ids_nb0;
            qpc.v_ids_nb0_B      = L.v_ids_nb0;
            qpc.flags            = qkv_flags;
            qpc.rms_eps          = G.rms_eps;
            qpc.theta_scale      = L.theta_scale;
            qpc.freq_scale       = L.freq_scale;
            qpc.attn_factor      = L.attn_factor;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_qkv_rope, Hq + 2u * Hkv, M, 1u,
                                  &qpc, sizeof(qpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.qkv_ns)) return false;

        // 1c. FlashAttention (+ AGX_ATTN_FLAG_OUT_F16 feeding direct-L1 FP16 Wo Q8 GEMV!)
        const bool use_dspark_wo_f16 = (M >= 1u && M <= 8u) &&
                                       (L.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(L.wo) &&
                                       (((uint32_t) L.wo->ne[0] % 256u) == 0u) &&
                                       ((M <= 4u ? eng->k_w9_q8_gemv_m4_f16
                                       : (M == 5u ? eng->k_w9_q8_gemv_m5_f16 : eng->k_w9_q8_gemv_m8_f16)) != nullptr);
        {
            agx_attn_stage_args attn{};
            attn.n_tokens      = M;
            attn.n_kv          = L.n_kv;
            attn.n_head_q      = Hq;
            attn.n_head_kv     = Hkv;
            attn.head_dim      = hd;
            attn.kq_scale      = L.kq_scale;
            attn.max_bias      = L.max_bias;
            attn.logit_softcap = L.logit_softcap;
            attn.flags         = (L.kq_mask_va ? (L.kq_mask_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32) : 0u) |
                                 (L.sinks_va ? AGX_ATTN_FLAG_SINK_PER_HEAD : 0u) |
                                 (L.v_rot_dim == 64u ? AGX_ATTN_FLAG_FWHT64 : 0u) |
                                 (L.max_bias > 0.0f ? AGX_ATTN_FLAG_ALIBI : 0u) |
                                 (L.logit_softcap > 0.0f ? AGX_ATTN_FLAG_SOFTCAP : 0u) |
                                 (use_dspark_wo_f16 ? AGX_ATTN_FLAG_OUT_F16 : 0u);
            attn.q_va          = va_q_out;
            attn.q_nb1         = Hq * hd * sizeof(float);
            attn.q_nb2         = hd * sizeof(float);
            attn.out_va        = va_attn_out;
            attn.sinks_va      = L.sinks_va;
            attn.kq_mask_va    = L.kq_mask_va;
            attn.ext_mask_nb1  = L.kq_mask_nb1;
            attn.ext_mask_nb2  = L.kq_mask_nb2;
            attn.ext_mask_ne2  = L.kq_mask_ne2;
            attn.ext_k_dtype   = L.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
            attn.ext_v_dtype   = L.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
            attn.ext_k_va      = L.k_va;
            attn.ext_v_va      = L.v_va;
            attn.ext_k_nb1     = L.k_nb1;
            attn.ext_k_nb2     = L.k_nb2;
            attn.ext_v_nb1     = L.v_nb1;
            attn.ext_v_nb2     = L.v_nb2;
            if (!agx_kv_hybrid_dispatch_full_attn(kv_pool, stream, attn, AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.fa_ns)) return false;

        // 1d+1e. Wave 15 / Wave 53 Fused 32-ActSG W_o + [post_attn_norm] + ResAdd + FFN RMSNorm + FP16-Mirror
        const agx_kernel * k_gu = (M <= 4u)
            ? ((w53_use_gu && eng->k_w53_dspark_gate_up_m4) ? eng->k_w53_dspark_gate_up_m4 : eng->k_w12_dspark_gate_up_f16)
            : ((M <= 8u && w53_use_gu && eng->k_w53_dspark_gate_up_m8) ? eng->k_w53_dspark_gate_up_m8
            : ((M == 5u && eng->k_w14_dspark_gate_up_m5_f16)
                ? eng->k_w14_dspark_gate_up_m5_f16
                : eng->k_w12_dspark_gate_up_m8_f16));
        const bool use_w12_gu_f16 = (M <= 8u) && ((D % 256u) == 0u) && (k_gu != nullptr) &&
                                    L.ffn_gate->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_gate) &&
                                    L.ffn_up->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_up);
        const bool is_last_layer = (il + 1u == G.n_layers);
        const bool use_fused_dn_rn = use_w12_gu_f16 && (M >= 1u && M <= 8u) && (k_gemv_rn != nullptr) &&
                                     (L.ffn_down->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(L.ffn_down) &&
                                     (((uint32_t) L.ffn_down->ne[0] % 256u) == 0u) &&
                                     ((uint32_t) L.ffn_down->ne[1] == D) &&
                                     (!L.ffn_post_norm || L.ffn_post_norm->type == GGML_TYPE_F32) &&
                                     ((D % 8u) == 0u);

        const bool use_fused_wo_rn = use_dspark_wo_f16 && (k_gemv_rn != nullptr) &&
                                     (!L.attn_post_norm || L.attn_post_norm->type == GGML_TYPE_F32) &&
                                     ((D % 8u) == 0u) && ((uint32_t) L.wo->ne[1] == D);
        if (use_fused_wo_rn) {
            const bool skip_wo_norm_f32 = w53_use_rn && use_w12_gu_f16;
            agx_w14_dspark_gemv_res_norm_push wpc{};
            wpc.w_va            = agx_tensor_gpu_va(L.wo);
            wpc.x_f16_va        = va_attn_out;
            wpc.res_va          = inp_l_va;
            wpc.out_sc_va       = 0ull;
            wpc.next_nw_va      = agx_tensor_gpu_va(L.ffn_norm);
            wpc.out_cur_va      = alt_l_va; // ffn_inp
            wpc.out_norm_va     = skip_wo_norm_f32 ? 0ull : va_norm;  // ffn_norm_out (skip dead F32 if gu reads F16!)
            wpc.export_norm_va  = 0ull;
            wpc.out_norm_f16_va = va_norm_f16;
            wpc.ss_va           = va_ss;
            wpc.done_cnt_va     = va_done_cnt;
            wpc.M               = M;
            wpc.N               = D;
            wpc.K               = (uint32_t) L.wo->ne[0];
            wpc.rms_eps         = G.rms_eps;
            wpc.post_nw_va      = L.attn_post_norm ? agx_tensor_gpu_va(L.attn_post_norm) : 0ull;
            if (!agx_cdm_dispatch(stream, k_gemv_rn, gemv_rn_gx, 1u, 1u,
                                  &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_w15_hits;
        } else {
            if (!(use_dspark_wo_f16 &&
                  try_w9_q8_gemv(agx_tensor_gpu_va(L.wo), va_attn_out, va_wo_out,
                                 (uint32_t) L.wo->ne[1], (uint32_t) L.wo->ne[0],
                                 (uint32_t) L.wo->ne[1], false, AGX_BARRIER_STRONG_USC))) {
                if (!dispatch_dense_mm(ctx, stream, L.wo, va_attn_out, va_wo_out, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            agx_w7_dspark_post_op_push rpc{};
            rpc.va0 = va_wo_out;
            rpc.va1 = inp_l_va;
            rpc.va2 = L.attn_post_norm ? agx_tensor_gpu_va(L.attn_post_norm) : 0ull;
            rpc.va4 = agx_tensor_gpu_va(L.ffn_norm);
            rpc.va5 = alt_l_va; // ffn_inp
            rpc.va6 = va_norm;  // ffn_norm_out
            rpc.va8 = va_norm_f16;
            rpc.op  = 0u; // RES_NORM
            rpc.p0  = D;
            rpc.p1  = M;
            rpc.f0  = G.rms_eps;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, M, 1u, 1u,
                                  &rpc, sizeof(rpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.wo_ns)) return false;

        // 1f+1g. Zero-SRAM Zero-Barrier Direct-L1 FP16 Gate+Up+GLU (or generic fallback for non-Q8_0)
        if (use_w12_gu_f16) {
            const bool skip_gu_y_f32 = w53_use_gu && use_fused_dn_rn;
            agx_w7_dspark_gate_up_glu_push gupc{};
            gupc.wg_va     = agx_tensor_gpu_va(L.ffn_gate);
            gupc.wu_va     = agx_tensor_gpu_va(L.ffn_up);
            gupc.x_va      = va_norm_f16;
            gupc.y_va      = skip_gu_y_f32 ? 0ull : va_inter;
            gupc.y_f16_va  = va_inter_f16;
            gupc.M         = M;
            gupc.N         = F;
            gupc.K         = D;
            gupc.glu_op    = L.glu_op;
            gupc.glu_alpha = L.glu_alpha;
            gupc.glu_limit = L.glu_limit;
            if (!agx_cdm_dispatch(stream, k_gu, (F + 7u) / 8u, 1u, 1u,
                                  &gupc, sizeof(gupc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        } else {
            const uint64_t g_va = va_gu_out;
            const uint64_t u_va = va_gu_out + (uint64_t) M * F * sizeof(float);
            const uint32_t g_str = F, u_str = F;
            if (!dispatch_dense_mm(ctx, stream, L.ffn_gate, va_norm, g_va, M, AGX_BARRIER_NONE)) return false;
            if (!dispatch_dense_mm(ctx, stream, L.ffn_up,   va_norm, u_va, M, AGX_BARRIER_STRONG_USC)) return false;

            agx_w7_dspark_post_op_push gpc{};
            gpc.va0 = g_va;
            gpc.va1 = u_va;
            gpc.va2 = va_inter;
            gpc.op  = 1u; // GLU
            gpc.p0  = F;
            gpc.p1  = M;
            gpc.p2  = g_str;
            gpc.p3  = u_str;
            gpc.p4  = L.glu_op;
            gpc.f0  = L.glu_alpha;
            gpc.f1  = L.glu_limit;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, (F + 255u) / 256u, M, 1u,
                                  &gpc, sizeof(gpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.gu_ns)) return false;

        // 1h+1i. Wave 15 / Wave 53 Fused 32-ActSG FFN Down + [post_ffw_norm] + ResAdd + [out_scale] + Next Attn/Output RMSNorm + FP16
        if (use_fused_dn_rn) {
            const bool next_uses_qkv_f16 = !is_last_layer &&
                                           (D % 256u) == 0u && (hd == 128u) && (M >= 1u && M <= 8u) &&
                                           (k_qkv_rf != nullptr) && ((il + 1u) < AGX_W7_DSPARK_MAX_LAYERS) &&
                                           (eng->dspark_bound.w_qkv_bo[il + 1u] != nullptr) &&
                                           (eng->dspark_bound.wq_src_va[il + 1u] == agx_tensor_gpu_va(G.layers[il + 1u].wq)) &&
                                           ((Hq + (G.layers[il + 1u].wv ? 2u * Hkv : Hkv)) <= 64u) &&
                                           (eng->dspark_bound.w_qkv_rows[il + 1u] == (Hq + (G.layers[il + 1u].wv ? 2u * Hkv : Hkv)) * 128u);
            const bool skip_dn_norm_f32 = w53_use_rn && next_uses_qkv_f16;
            agx_w14_dspark_gemv_res_norm_push dpc{};
            dpc.w_va            = agx_tensor_gpu_va(L.ffn_down);
            dpc.x_f16_va        = va_inter_f16;
            dpc.res_va          = alt_l_va; // ffn_inp
            dpc.out_sc_va       = L.out_scale ? agx_tensor_gpu_va(L.out_scale) : 0ull;
            dpc.next_nw_va      = is_last_layer ? agx_tensor_gpu_va(G.output_norm)
                                                : agx_tensor_gpu_va(G.layers[il + 1u].attn_norm);
            dpc.out_cur_va      = inp_l_va; // l_out -> next layer's inpL
            dpc.out_norm_va     = skip_dn_norm_f32 ? 0ull : va_norm;  // next layer's attn_norm OR result_norm
            dpc.export_norm_va  = is_last_layer ? G.result_norm_va : 0ull;
            dpc.out_norm_f16_va = va_norm_f16;
            dpc.ss_va           = va_ss;
            dpc.done_cnt_va     = va_done_cnt;
            dpc.M               = M;
            dpc.N               = D;
            dpc.K               = (uint32_t) L.ffn_down->ne[0];
            dpc.rms_eps         = G.rms_eps;
            dpc.post_nw_va      = L.ffn_post_norm ? agx_tensor_gpu_va(L.ffn_post_norm) : 0ull;
            if (!agx_cdm_dispatch(stream, k_gemv_rn, gemv_rn_gx, 1u, 1u,
                                  &dpc, sizeof(dpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_d15_hits;
        } else {
            if (!(use_w12_gu_f16 && L.ffn_down->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_down) &&
                  try_w9_q8_gemv(agx_tensor_gpu_va(L.ffn_down), va_inter_f16,
                                 va_wo_out, (uint32_t) L.ffn_down->ne[1], (uint32_t) L.ffn_down->ne[0],
                                 (uint32_t) L.ffn_down->ne[1], false, AGX_BARRIER_STRONG_USC))) {
                if (!dispatch_dense_mm(ctx, stream, L.ffn_down, va_inter, va_wo_out, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            agx_w7_dspark_post_op_push rpc{};
            rpc.va0 = va_wo_out;
            rpc.va1 = alt_l_va; // ffn_inp
            rpc.va2 = L.ffn_post_norm ? agx_tensor_gpu_va(L.ffn_post_norm) : 0ull;
            rpc.va3 = L.out_scale     ? agx_tensor_gpu_va(L.out_scale)     : 0ull;
            rpc.va4 = is_last_layer ? agx_tensor_gpu_va(G.output_norm)
                                    : agx_tensor_gpu_va(G.layers[il + 1u].attn_norm);
            rpc.va5 = inp_l_va; // l_out -> next layer's inpL
            rpc.va6 = va_norm;  // next layer's attn_norm OR result_norm
            rpc.va7 = is_last_layer ? G.result_norm_va : 0ull;
            rpc.va8 = va_norm_f16;
            rpc.op  = 0u; // RES_NORM
            rpc.p0  = D;
            rpc.p1  = M;
            rpc.f0  = G.rms_eps;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, M, 1u, 1u,
                                  &rpc, sizeof(rpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.dn_ns)) return false;
    }

    // Step 2 + Step 3 Wave 15 Overlap:
    //   1) Pre-dispatch step-1 joint_gru_direct (AGX_BARRIER_NONE!) to run CONCURRENTLY behind LM Head
    //      (also initializes L.dspark_prev + zeros h_nextn[0], completely eliminating MARKOV_INIT!).
    //   2) LM Head writes slot 0 directly into G.final_out_va (eliminating 1.6 MB slot-0 DRAM copy!).
    bool pre_ran_step1_gru = false;
    bool slot0_written     = false;
    {
        agx_slc_arena * slc_mk = agx_backend_get_slc_arena(ctx);
        const auto & mw = G.markov;
        const bool can_pre_gru = (slc_mk != nullptr) &&
                                 (mw.joint_proj != nullptr) && (mw.markov_w1 != nullptr) &&
                                 !mw.sample_from_anchor && (G.block_drafts >= 2u) &&
                                 (mw.rank > 0u && mw.rank <= 256u) &&
                                 (eng->k_w7_dspark_joint_gru != nullptr) &&
                                 (mw.joint_proj->type == GGML_TYPE_F32 || mw.joint_proj->type == GGML_TYPE_F16 ||
                                  mw.joint_proj->type == GGML_TYPE_BF16 || mw.joint_proj->type == GGML_TYPE_Q8_0) &&
                                 (mw.joint_proj->ne[0] % 8 == 0);
        if (can_pre_gru) {
            const agx_w4_slc_layout Lmk = agx_w4_partition_slc(slc_mk);
            const bool has_frnn = (mw.has_f_rnn && G.rnn_state_va != 0ull);
            uint32_t jp_rb = 0u, w1_rb = 0u;
            const uint32_t jp_wt = agx_inkling2_tensor_wtype(mw.joint_proj, &jp_rb);
            const uint32_t w1_wt = agx_inkling2_tensor_wtype(mw.markov_w1,  &w1_rb);
            agx_w7_dspark_joint_gru_push jpc{};
            jpc.joint_in_va         = Lmk.dspark_in;
            jpc.joint_w_va          = agx_tensor_gpu_va(mw.joint_proj);
            jpc.joint_b_va          = mw.joint_proj_b ? agx_tensor_gpu_va(mw.joint_proj_b) : 0ull;
            jpc.state_va            = Lmk.dspark_state + 4096ull;
            jpc.markov_out_va       = Lmk.dspark_markov;
            jpc.n_joint             = 2u * mw.rank + (has_frnn ? 2u * mw.n_embd : mw.n_embd);
            jpc.rank                = mw.rank;
            jpc.n_blocks            = G.n_blocks;
            jpc.w_wtype             = jp_wt;
            jpc.w_row_bytes         = jp_rb;
            jpc.zero_state          = 1u;
            jpc.state_in_va         = Lmk.dspark_state;
            jpc.direct_w1_va        = agx_tensor_gpu_va(mw.markov_w1);
            jpc.direct_prev_tok_va  = G.inp_tokens_va;
            jpc.direct_hidden_va    = va_norm;
            jpc.direct_f_rnn_va     = has_frnn ? G.rnn_state_va : 0ull;
            jpc.init_prev_out_va    = Lmk.dspark_prev;
            jpc.init_zero_hnextn_va = (G.rnn_state_va != 0ull) ? G.final_h_nextn_va : 0ull;
            jpc.n_embd              = mw.n_embd;
            jpc.block_drafts        = G.block_drafts;
            jpc.draft_pos           = 1u;
            jpc.w1_wtype            = w1_wt;
            jpc.w1_row_bytes        = w1_rb;
            jpc.direct_flags        = 1u | (has_frnn ? 2u : 0u); // bit0=strided anchor_toks[blk*block_drafts]
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, mw.rank, G.n_blocks, 1u,
                                  &jpc, sizeof(jpc), AGX_BARRIER_NONE)) {
                return false;
            }
            pre_ran_step1_gru = true;
            if (!dprof_flush(dprof.pre_gru_ns)) return false;
        }

        agx_weight_layout lm_layout = AGX_WEIGHT_F32;
        if (!agx_gemm_infer_weight_layout(G.output, &lm_layout)) return false;
        const bool lm_allow_m8 = true;
        const bool route_slot0 = (!mw.sample_from_anchor && G.final_out_va != 0ull && G.block_drafts >= 1u);
        const bool use_w56_dspark_lm = ((agx_w56_fuse_mask() & 0x01u) != 0u &&
                                        lm_layout == AGX_WEIGHT_NVFP4_REPACKED &&
                                        (D % 64u) == 0u && M >= 5u && M <= 8u &&
                                        eng->k_w56_dspark_lm_nvfp4_m58_mma_f16 != nullptr);
        const agx_kernel * k_lm_nvfp4 = use_w56_dspark_lm
            ? eng->k_w56_dspark_lm_nvfp4_m58_mma_f16
            : (((w51_mask & 0x01u) != 0u &&
                lm_layout == AGX_WEIGHT_NVFP4_REPACKED &&
                (D % 64u) == 0u && M >= 1u && M <= 4u)
               ? eng->k_w51_dspark_lm_nvfp4_m4
               : nullptr);
        const bool use_w58_dspark_lm_q8 = ((agx_w58_q8_mask() & 0x04u) != 0u &&
                                           lm_layout == AGX_WEIGHT_Q8_0_REPACKED &&
                                           (D % 256u) == 0u && M >= 2u && M <= 8u &&
                                           eng->k_w58_dspark_lm_q8_m28_mma_f16 != nullptr);
        if (k_lm_nvfp4 != nullptr) {
            agx_w9_q8_gemv_m_push pc{};
            pc.w_va             = agx_tensor_gpu_va(G.output);
            pc.x_va             = va_norm_f16;
            pc.y_va             = va_lm_pad;
            pc.M                = M;
            pc.N                = G.n_vocab;
            pc.K                = D;
            pc.x_stride         = D;
            pc.y_stride         = G.n_vocab_padded;
            pc.slot0_y_va       = route_slot0 ? G.final_out_va : 0ull;
            pc.slot0_y_stride   = route_slot0 ? (G.block_drafts * G.n_vocab) : 0u;
            pc.slot0_blk_drafts = route_slot0 ? G.block_drafts : 0u;
            const uint32_t lm_gx = use_w56_dspark_lm ? ((G.n_vocab + 63u) / 64u) : ((G.n_vocab + 31u) / 32u);
            if (!agx_cdm_dispatch(stream, k_lm_nvfp4, lm_gx, 1u, 1u,
                                  &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            slot0_written = route_slot0;
            dprof.lm_w9   = true;
        } else if (use_w58_dspark_lm_q8) {
            agx_w9_q8_gemv_m_push pc{};
            pc.w_va             = agx_tensor_gpu_va(G.output);
            pc.x_va             = va_norm_f16;
            pc.y_va             = va_lm_pad;
            pc.M                = M;
            pc.N                = G.n_vocab;
            pc.K                = D;
            pc.x_stride         = D;
            pc.y_stride         = G.n_vocab_padded;
            pc.slot0_y_va       = route_slot0 ? G.final_out_va : 0ull;
            pc.slot0_y_stride   = route_slot0 ? (G.block_drafts * G.n_vocab) : 0u;
            pc.slot0_blk_drafts = route_slot0 ? G.block_drafts : 0u;
            if (!agx_cdm_dispatch(stream, eng->k_w58_dspark_lm_q8_m28_mma_f16, (G.n_vocab + 15u) / 16u, 1u, 1u,
                                  &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            slot0_written = route_slot0;
            dprof.lm_w9   = true;
        } else if (lm_layout == AGX_WEIGHT_Q8_0_REPACKED &&
            try_w9_q8_gemv(agx_tensor_gpu_va(G.output), va_norm_f16,
                           va_lm_pad, G.n_vocab, D, G.n_vocab_padded,
                           lm_allow_m8, AGX_BARRIER_STRONG_USC,
                           route_slot0 ? G.final_out_va : 0ull,
                           route_slot0 ? (G.block_drafts * G.n_vocab) : 0u,
                           route_slot0 ? G.block_drafts : 0u)) {
            slot0_written = route_slot0;
            dprof.lm_w9 = true;
        } else {
            agx_gemm_desc d{};
            d.w_va         = agx_tensor_gpu_va(G.output);
            d.x_va         = va_norm;
            d.y_va         = va_lm_pad;
            d.M            = M;
            d.N            = G.n_vocab_padded;
            d.K            = D;
            d.layout       = lm_layout;
            d.prec_f32     = (lm_layout != AGX_WEIGHT_NVFP4_REPACKED) && G.lm_head_prec_f32;
            d.post_barrier = AGX_BARRIER_STRONG_USC;
            if (!agx_gemm_dispatch(ctx, stream, d)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.lm_ns)) return false;
    }

    // Step 3: Fused 4-Step DSpark Markov Head (+ fused last-WG merge + inline backend top_k/top_k_rows!)
    if (!agx_dspark_dispatch_markov_head_w7(eng, stream, G.markov,
                                            G.inp_tokens_va, va_lm_pad, G.n_vocab_padded,
                                            va_norm, G.rnn_state_va, G.rnn_state_va,
                                            G.final_out_va, G.final_h_nextn_va,
                                            G.n_blocks, G.block_drafts,
                                            AGX_BARRIER_MEMORY_HOST,
                                            G.has_any_topk ? G.topk_rows.data() : nullptr,
                                            G.has_any_topk ? (uint32_t) G.topk_rows.size() : 0u,
                                            pre_ran_step1_gru, slot0_written, va_w2_done_cnt,
                                            dspark_profile ? &dprof : nullptr)) {
        return false;
    }

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    const bool   emit_stats = agx_flag_stats();
    uint64_t gpu_ns = 0;
    if (!dspark_profile) {
        if (agx_cdm_submit(stream, true, emit_stats ? &gpu_ns : nullptr) != 0) {
            AGX_LOG_ERROR("execute_dspark_draft_cgraph: CDM submit failed");
            return false;
        }
    }

    if (dspark_profile) {
        const uint64_t body_ns   = dprof.inp_ns + dprof.qkv_ns + dprof.fa_ns + dprof.wo_ns + dprof.gu_ns + dprof.dn_ns;
        const uint64_t markov_ns = dprof.pre_gru_ns + dprof.mk_init_ns + dprof.mk_slot0_w2_ns +
                                   dprof.mk_slot0_mrg_ns + dprof.mk_gru_ns + dprof.mk_w2_ns + dprof.mk_mrg_ns;
        const uint64_t sum_ns    = body_ns + dprof.lm_ns + markov_ns;
        std::fprintf(stderr,
                     "[ggml-agx DSPARK_PROFILE] M=%u blk=%u drafts=%u eff=%u layers=%u n_kv=%u kv=%s "
                     "q16=%u w15=%u d15=%u lm_w9=%u q4=%u fmrg=%u | "
                     "inp=%.3f qkv=%.3f fa=%.3f wo=%.3f gu=%.3f dn=%.3f | "
                     "pre_gru=%.3f lm=%.3f | "
                     "mk_init=%.3f s0_w2=%.3f s0_mrg=%.3f gru=%.3f(%u) w2=%.3f(%u) mrg=%.3f(%u) | "
                     "body=%.3f markov=%.3f sum=%.3fms\n",
                     M, G.n_blocks, G.block_drafts, dprof.eff_drafts, G.n_layers,
                     G.n_layers > 0 ? G.layers[0].n_kv : 0u,
                     G.n_layers > 0 && G.layers[0].kv_is_q8 ? "Q8_0" : "F16",
                     n_q16_hits, n_w15_hits, n_d15_hits, (unsigned) dprof.lm_w9,
                     (unsigned) dprof.use_q4_mk, (unsigned) dprof.fuse_merge,
                     (double) dprof.inp_ns * 1e-6, (double) dprof.qkv_ns * 1e-6,
                     (double) dprof.fa_ns * 1e-6, (double) dprof.wo_ns * 1e-6,
                     (double) dprof.gu_ns * 1e-6, (double) dprof.dn_ns * 1e-6,
                     (double) dprof.pre_gru_ns * 1e-6, (double) dprof.lm_ns * 1e-6,
                     (double) dprof.mk_init_ns * 1e-6, (double) dprof.mk_slot0_w2_ns * 1e-6,
                     (double) dprof.mk_slot0_mrg_ns * 1e-6,
                     (double) dprof.mk_gru_ns * 1e-6, dprof.n_gru,
                     (double) dprof.mk_w2_ns * 1e-6, dprof.n_w2,
                     (double) dprof.mk_mrg_ns * 1e-6, dprof.n_mrg,
                     (double) body_ns * 1e-6, (double) markov_ns * 1e-6, (double) sum_ns * 1e-6);
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx DSPARK MK STATS] layers=%u M=%u blk=%u drafts=%u kv=%s q16=%u w15=%u d15=%u "
                     "dispatches=%llu submits=%llu usc_bar=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     G.n_layers, M, G.n_blocks, G.block_drafts, G.layers[0].kv_is_q8 ? "Q8_0" : "F16",
                     n_q16_hits, n_w15_hits, n_d15_hits,
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.submits             - cdm_before.submits),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }
    return true;
}


static std::atomic<uint32_t> g_dspark_active_drafts{0u};

extern "C" void agx_inkling2_set_dspark_active_drafts(uint32_t n) {
    g_dspark_active_drafts.store(n, std::memory_order_relaxed);
}

extern "C" uint32_t agx_inkling2_consume_dspark_active_drafts(void) {
    return g_dspark_active_drafts.exchange(0u, std::memory_order_relaxed);
}
