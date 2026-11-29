#pragma once

// ============================================================================
// Wave 17 / Wave 19: Zero-SENSE_BARRIER Hardware-Scheduled HM4 Replacement (M = 2..8)
// ============================================================================
// Replaces monolithic 256T 5-sense-barrier `HYBRID_MODE=4` for M = 2..8 with
// ultra-lean, hardware-scheduled 32-ActSG (<= 103 hGPR, 1024T/core) stages
// in `kernels/agx_inkling2_hm4_m.comp`, reading the exact same 1152B
// `agx_w5_pass_desc` via `agx_w5_persist_push` (`descs_va`):
//
//   next_has_loop == false (2 dispatches, 0 sense_barriers):
//     1. Stage 0 (M WGs x 512T):    ffn_post_conv + residual + depth_mix +
//                                   fused in-register RMSNorm + FP16 mirror
//     2. Rollback (18 WGs x 128T):  WAR-safe cell_va[3] shortconv state update
//
//   next_has_loop == true (3 dispatches, 0 sense_barriers — Wave 19 Fused S0+S1!):
//     1. Fused Stage 0+1 (M WGs x 512T): ffn_post_conv + residual + unified
//                                        depth_mix/qkv_mix + in-register norm_cat
//                                        + pass[v+1] msg_mix (ZERO SLC round-trip!)
//     2. Stage 2 (192 WGs x 256T):       3x ctrl_down (2x prefetch, 32 ActSGs)
//     3. Stage 3 ((3*M+6) WGs x 512T):   fused 3x ctrl_up_mix + batch_rmsnorm ->
//                                        x_{q,k,v} + FP16 + concurrent rollback
// ============================================================================

#include "agx-cdm.h"
#include "agx-compiler.h"
#include "kernels/agx_inkling2_w4.h"

#include <cstdint>
#include <initializer_list>

struct agx_w17_hm4_kernels {
    const agx_kernel * k_stage0_nl  = nullptr; // HM4_STAGE=0, HAS_LOOP=0
    const agx_kernel * k_stage01_lp = nullptr; // HM4_STAGE=0, HAS_LOOP=1 (Wave 19 fused S0+S1)
    const agx_kernel * k_stage2[5]  = {};      // HM4_STAGE=2, HAS_LOOP=1, [0:M==1, 1:M<=3, 2:M==4, 3:M==5, 4:M=6..8]
    const agx_kernel * k_stage3      = nullptr; // HM4_STAGE=3, HAS_LOOP=1 (Wave 30: 216-WG x 256T 40-core 3x ctrl_up_mix)
    const agx_kernel * k_stage3_m1   = nullptr; // HM4_STAGE=3, HAS_LOOP=1, BATCH_M=1 (Wave 38B: fused 3x ctrl_up_mix + last-WG RMSNorm)
    const agx_kernel * k_stage3_norm = nullptr; // HM4_STAGE=5, HAS_LOOP=1 (Wave 30: (3*M+6)-WG x 512T batch_rmsnorm + rb)
    const agx_kernel * k_rollback    = nullptr; // HM4_STAGE=4, HAS_LOOP=0
    bool               compiled     = false;
};

static inline bool agx_w17_hm4_compile(agx_compiler * comp, agx_w17_hm4_kernels * k) {
    if (!comp || !k) {
        return false;
    }
    if (k->compiled) {
        return true;
    }

    auto compile_variant = [&](const char * name, std::initializer_list<const char *> defs) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        for (const char * d : defs) {
            if (d && d[0]) {
                opts.defines.emplace_back(d);
            }
        }
        return agx_compiler_compile_file(comp, name, "agx_inkling2_hm4_m.comp", opts);
    };

    k->k_stage0_nl  = compile_variant("agx_w17_hm4_s0_nl",  { "HM4_STAGE=0", "HAS_LOOP=0" });
    k->k_stage01_lp = compile_variant("agx_w19_hm4_s01_lp", { "HM4_STAGE=0", "HAS_LOOP=1" });
    k->k_stage2[0]  = compile_variant("agx_w35_hm4_s2_m1",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage2[1]  = compile_variant("agx_w37_hm4_s2_m3",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=3" });
    k->k_stage2[2]  = compile_variant("agx_w17_hm4_s2_m4",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=4" });
    k->k_stage2[3]  = compile_variant("agx_w17_hm4_s2_m5",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=5" });
    k->k_stage2[4]  = compile_variant("agx_w17_hm4_s2_m8",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=8" });
    k->k_stage3      = compile_variant("agx_w30_hm4_s3_up216",    { "HM4_STAGE=3", "HAS_LOOP=1" });
    k->k_stage3_m1   = compile_variant("agx_w38_hm4_s3_up216_m1", { "HM4_STAGE=3", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage3_norm = compile_variant("agx_w30_hm4_s3_norm",     { "HM4_STAGE=5", "HAS_LOOP=1" });
    k->k_rollback    = compile_variant("agx_w17_hm4_rb",          { "HM4_STAGE=4", "HAS_LOOP=0" });

    k->compiled = (k->k_stage0_nl   != nullptr) &&
                  (k->k_stage01_lp  != nullptr) &&
                  (k->k_stage2[0]   != nullptr) &&
                  (k->k_stage2[1]   != nullptr) &&
                  (k->k_stage2[2]   != nullptr) &&
                  (k->k_stage2[3]   != nullptr) &&
                  (k->k_stage2[4]   != nullptr) &&
                  (k->k_stage3      != nullptr) &&
                  (k->k_stage3_m1   != nullptr) &&
                  (k->k_stage3_norm != nullptr) &&
                  (k->k_rollback    != nullptr);
    return k->compiled;
}

static inline bool agx_w17_hm4_dispatch(agx_cdm_stream *            stream,
                                        const agx_w17_hm4_kernels * k,
                                        uint64_t                    descs_gpu_va,
                                        uint32_t                    v,
                                        uint32_t                    M,
                                        bool                        next_has_loop,
                                        uint64_t                    sync_va      = 0ull,
                                        bool                        s6_post_conv = false) {
    if (!stream || !k || !k->compiled || descs_gpu_va == 0ull || M == 0u || M > 8u) {
        return false;
    }

    const bool fuse_m1 = (M == 1u) && (sync_va != 0ull);

    agx_w5_persist_push ppc{};
    ppc.descs_va   = descs_gpu_va + static_cast<uint64_t>(v) * sizeof(agx_w5_pass_desc);
    ppc.barrier_va = fuse_m1 ? sync_va : 0ull;
    ppc.n_passes   = 1u;

    if (!next_has_loop) {
        // Stage 0 (HAS_LOOP=0): fused ffn_post_conv + residual + depth_mix + RMSNorm + FP16 mirror
        // Wave 38B: When s6_post_conv (M=1), MoE s6 already wrote next_cur_va + cell_va[3] rollback -> skip k_rollback!
        ppc.n_wg = M;
        if (!agx_cdm_dispatch(stream, k->k_stage0_nl, M, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        if (!s6_post_conv) {
            // WAR-safe 18-WG parallel shortconv rollback after all Stage 0 r_l_va reads retire.
            // Wave 25: cell_va[3] is only read on the next decode step (never by pass[v+1] attn_in),
            // so elide STRONG_USC on v < 47 (-11 STRONG_USC barriers overlapped with attn_in[v+1]!).
            ppc.n_wg = 18u;
            if (!agx_cdm_dispatch(stream, k->k_rollback, 18u, 1u, 1u,
                                  &ppc, sizeof(ppc),
                                  (v < 47u) ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        return true;
    }

    // Wave 19 Fused Stage 0+1 (HAS_LOOP=1): ffn_post_conv + residual + unified depth_mix/qkv_mix
    // + in-register norm_cat + pass[v+1] msg_mix in ONE M-WG x 512T dispatch (0 SLC round-trips!)
    ppc.n_wg = M;
    if (!agx_cdm_dispatch(stream, k->k_stage01_lp, M, 1u, 1u,
                          &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }

    // Stage 2: 192-WG x 256T 3x ctrl_down (single-pass across M<=8, 2x DRAM prefetch)
    const uint32_t m_bkt = (M <= 1u) ? 0u : ((M <= 3u) ? 1u : ((M == 4u) ? 2u : ((M == 5u) ? 3u : 4u)));
    ppc.n_wg = 192u;
    if (!agx_cdm_dispatch(stream, k->k_stage2[m_bkt], 192u, 1u, 1u,
                          &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }

    if (fuse_m1) {
        // Stage 3 (Wave 38B M=1): 216-WG x 256T fused 3x ctrl_up_mix + lock-free last-WG RMSNorm (-1 dispatch, -1 STRONG_USC!)
        ppc.n_wg = 216u;
        if (!agx_cdm_dispatch(stream, k->k_stage3_m1, 216u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    } else {
        // Stage 3a (Wave 30): 40-core 216-WG x 256T 3x ctrl_up_mix (reads W once across M<=8 -> ctrl_gain[0..2])
        ppc.n_wg = 216u;
        if (!agx_cdm_dispatch(stream, k->k_stage3, 216u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }

        // Stage 3b (Wave 30): (3*M+6)-WG x 512T in-register batch_rmsnorm -> x_{q,k,v} + FP16 (+ 6 concurrent rollback WGs)
        const uint32_t s3_wgs = 3u * M + 6u;
        ppc.n_wg = s3_wgs;
        if (!agx_cdm_dispatch(stream, k->k_stage3_norm, s3_wgs, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }
    return true;
}
