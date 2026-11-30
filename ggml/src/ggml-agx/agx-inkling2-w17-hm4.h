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
#include "agx-inkling2-scratch.h"
#include "agx-m48-shaders.h"
#include "kernels/agx_inkling2_w4.h"

#include <cstdint>
#include <cstdlib>
#include <initializer_list>

struct agx_w17_hm4_kernels {
    const agx_kernel * k_stage0_nl    = nullptr; // HM4_STAGE=0, HAS_LOOP=0
    const agx_kernel * k_stage01_lp   = nullptr; // HM4_STAGE=0, HAS_LOOP=1 (Wave 19 fused S0+S1)
    const agx_kernel * k_stage0_m1[2] = {};      // Wave 41 v2: M=1 single-dispatch 9-WG x 256T parallel s0
    const agx_kernel * k_stage0_m1_w45[2] = {};  // Wave 45:    M=1 4-SG-pair parallel Phase 1 + fused-Q/in-reg Phase 2 s0
    const agx_kernel * k_stage0_m28_w52[2] = {}; // Wave 52:    M=2..8 (9, M, 1) x 256T W45-style parallel s0
    const agx_kernel * k_stage2[5]    = {};      // HM4_STAGE=2, HAS_LOOP=1, [0:M==1, 1:M<=3, 2:M==4, 3:M==5, 4:M=6..8]
    const agx_kernel * k_stage2_m1_w43 = nullptr; // Wave 43: HM4_STAGE=7 192-WG x 256T uvec4 zero-loop 3x ctrl_down
    const agx_kernel * k_stage2_m1_w46 = nullptr; // Wave 46: HM4_STAGE=12 96-WG x 256T 2-row single-wave 3x ctrl_down
    const agx_kernel * k_stage2_m4_w50 = nullptr; // Wave 50: M=2..4 96-WG x 256T 2-row scalar-reg 3x ctrl_down
    const agx_kernel * k_stage2_m8_w50 = nullptr; // Wave 50: M=5..8 96-WG x 256T 2-row scalar-reg 3x ctrl_down
    const agx_kernel * k_stage3      = nullptr; // HM4_STAGE=3, HAS_LOOP=1 (Wave 30: 216-WG x 256T 40-core 3x ctrl_up_mix)
    const agx_kernel * k_stage3_m1   = nullptr; // HM4_STAGE=3, HAS_LOOP=1, BATCH_M=1 (Wave 38B: fused 3x ctrl_up_mix + last-WG RMSNorm)
    const agx_kernel * k_stage3_m1_w43 = nullptr; // Wave 43: HM4_STAGE=8 216-WG x 256T uvec4 fused 3x ctrl_up_mix + RMSNorm
    const agx_kernel * k_stage3_m1_w46 = nullptr; // Wave 46: HM4_STAGE=11 216-WG x 256T uvec4 fused 3x ctrl_up_mix + RMSNorm (-2 barriers!)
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
        agx_hmsync_add_defines(opts);
        for (const char * d : defs) {
            if (d && d[0]) {
                opts.defines.emplace_back(d);
            }
        }
        return agx_compiler_compile_file(comp, name, "agx_inkling2_hm4_m.comp", opts);
    };

    k->k_stage0_nl    = compile_variant("agx_w17_hm4_s0_nl",      { "HM4_STAGE=0", "HAS_LOOP=0" });
    k->k_stage01_lp   = compile_variant("agx_w19_hm4_s01_lp",     { "HM4_STAGE=0", "HAS_LOOP=1" });
    k->k_stage0_m1[0] = compile_variant("agx_w41_hm4_s0_m1_nl",   { "HM4_STAGE=6", "HAS_LOOP=0", "BATCH_M=1" });
    k->k_stage0_m1[1] = compile_variant("agx_w41_hm4_s0_m1_lp",   { "HM4_STAGE=6", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage0_m1_w45[0] = compile_variant("agx_w45_hm4_s0_m1_nl", { "HM4_STAGE=10", "HAS_LOOP=0", "BATCH_M=1" });
    k->k_stage0_m1_w45[1] = compile_variant("agx_w45_hm4_s0_m1_lp", { "HM4_STAGE=10", "HAS_LOOP=1", "BATCH_M=1" });
    {
        agx_compile_opts o0;
        o0.is_hot_kernel     = true;
        o0.strict_zero_spill = true;
        agx_hmsync_add_defines(o0);
        o0.defines.emplace_back("HAS_LOOP=0");
        k->k_stage0_m28_w52[0] = agx_compiler_compile_glsl(comp, "agx_w52_hm4_s0_m28_nl", k_agx_w52_hm4_s0_m28_glsl, o0);
        agx_compile_opts o1;
        o1.is_hot_kernel     = true;
        o1.strict_zero_spill = true;
        agx_hmsync_add_defines(o1);
        o1.defines.emplace_back("HAS_LOOP=1");
        k->k_stage0_m28_w52[1] = agx_compiler_compile_glsl(comp, "agx_w52_hm4_s0_m28_lp", k_agx_w52_hm4_s0_m28_glsl, o1);
    }
    k->k_stage2[0]  = compile_variant("agx_w35_hm4_s2_m1",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage2[1]  = compile_variant("agx_w37_hm4_s2_m3",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=3" });
    k->k_stage2[2]  = compile_variant("agx_w17_hm4_s2_m4",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=4" });
    k->k_stage2[3]  = compile_variant("agx_w17_hm4_s2_m5",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=5" });
    k->k_stage2[4]  = compile_variant("agx_w17_hm4_s2_m8",  { "HM4_STAGE=2", "HAS_LOOP=1", "BATCH_M=8" });
    k->k_stage2_m1_w43 = compile_variant("agx_w43_hm4_s2_m1",     { "HM4_STAGE=7",  "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage2_m1_w46 = compile_variant("agx_w46_hm4_s2_m1",     { "HM4_STAGE=12", "HAS_LOOP=1", "BATCH_M=1" });
    {
        agx_compile_opts o4;
        o4.is_hot_kernel     = true;
        o4.strict_zero_spill = true;
        o4.defines.emplace_back("BATCH_M=4");
        k->k_stage2_m4_w50 = agx_compiler_compile_glsl(comp, "agx_w50_hm4_s2_m4_v2", k_agx_w50_hm4_s2_m28_glsl, o4);
        agx_compile_opts o8;
        o8.is_hot_kernel     = true;
        o8.strict_zero_spill = true;
        o8.defines.emplace_back("BATCH_M=8");
        k->k_stage2_m8_w50 = agx_compiler_compile_glsl(comp, "agx_w50_hm4_s2_m8_v2", k_agx_w50_hm4_s2_m28_glsl, o8);
    }
    k->k_stage3      = compile_variant("agx_w30_hm4_s3_up216",    { "HM4_STAGE=3", "HAS_LOOP=1" });
    k->k_stage3_m1   = compile_variant("agx_w38_hm4_s3_up216_m1", { "HM4_STAGE=3", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage3_m1_w43 = compile_variant("agx_w43_hm4_s3_up216_m1", { "HM4_STAGE=8",  "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage3_m1_w46 = compile_variant("agx_w46_hm4_s3_up216_m1", { "HM4_STAGE=11", "HAS_LOOP=1", "BATCH_M=1" });
    k->k_stage3_norm = compile_variant("agx_w30_hm4_s3_norm",     { "HM4_STAGE=5", "HAS_LOOP=1" });
    k->k_rollback    = compile_variant("agx_w17_hm4_rb",          { "HM4_STAGE=4", "HAS_LOOP=0" });

    k->compiled = (k->k_stage0_nl    != nullptr) &&
                  (k->k_stage01_lp   != nullptr) &&
                  (k->k_stage0_m1[0] != nullptr) &&
                  (k->k_stage0_m1[1] != nullptr) &&
                  (k->k_stage0_m1_w45[0] != nullptr) &&
                  (k->k_stage0_m1_w45[1] != nullptr) &&
                  (k->k_stage2[0]    != nullptr) &&
                  (k->k_stage2[1]   != nullptr) &&
                  (k->k_stage2[2]   != nullptr) &&
                  (k->k_stage2[3]   != nullptr) &&
                  (k->k_stage2[4]   != nullptr) &&
                  (k->k_stage2_m1_w43 != nullptr) &&
                  (k->k_stage3      != nullptr) &&
                  (k->k_stage3_m1   != nullptr) &&
                  (k->k_stage3_m1_w43 != nullptr) &&
                  (k->k_stage3_norm != nullptr) &&
                  (k->k_rollback    != nullptr);
    return k->compiled;
}

struct agx_w17_hm4_prof {
    uint64_t s0_ns   = 0;
    uint64_t ctrl_ns = 0;
};

static inline bool agx_w17_hm4_prof_flush(agx_cdm_stream * stream, uint64_t * accum_ns) {
    uint64_t ns = 0;
    if (agx_cdm_submit(stream, true, &ns) != 0) {
        return false;
    }
    agx_cdm_stream_reset(stream);
    if (accum_ns) {
        *accum_ns += ns;
    }
    return true;
}

static inline bool agx_w17_hm4_dispatch(agx_cdm_stream *            stream,
                                        const agx_w17_hm4_kernels * k,
                                        uint64_t                    descs_gpu_va,
                                        uint32_t                    v,
                                        uint32_t                    M,
                                        bool                        next_has_loop,
                                        uint64_t                    sync_va      = 0ull,
                                        bool                        s6_post_conv = false,
                                        agx_w17_hm4_prof *          prof         = nullptr) {
    if (!stream || !k || !k->compiled || descs_gpu_va == 0ull || M == 0u || M > 8u) {
        return false;
    }

    const bool fuse_m1 = (M == 1u) && (sync_va != 0ull);

    agx_w5_persist_push ppc{};
    ppc.descs_va   = descs_gpu_va + static_cast<uint64_t>(v) * sizeof(agx_w5_pass_desc);
    ppc.barrier_va = fuse_m1 ? sync_va : 0ull;
    ppc.n_passes   = 1u;

    static const uint32_t w45_m1_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W45_M1");
        if (!e || !*e) return 0x12u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();

    static const bool hm_par_en = []() {
        const char * e = std::getenv("GGML_AGX_W41_HM_PAR");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();

    if (!next_has_loop) {
        // Stage 0 (HAS_LOOP=0): Wave 41 v2 / Wave 45 M=1 single-dispatch 9-WG x 256T parallel s0 (0 extra STRONG_USC!)
        if (fuse_m1 && hm_par_en) {
            const agx_kernel * k_s0 = ((w45_m1_mask & 2u) != 0u && k->k_stage0_m1_w45[0])
                                    ? k->k_stage0_m1_w45[0]
                                    : k->k_stage0_m1[0];
            ppc.n_wg = 9u;
            if (!agx_cdm_dispatch(stream, k_s0, 9u, 1u, 1u,
                                  &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        } else if (!fuse_m1 && M >= 2u && sync_va != 0ull && ((agx_w52_nonmoe_mask() & 0x04u) != 0u) &&
                   k->k_stage0_m28_w52[0] != nullptr) {
            ppc.barrier_va = sync_va;
            ppc.n_wg       = 9u * M;
            if (!agx_cdm_dispatch(stream, k->k_stage0_m28_w52[0], 9u, M, 1u,
                                  &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ppc.barrier_va = 0ull;
        } else {
            ppc.n_wg = M;
            if (!agx_cdm_dispatch(stream, k->k_stage0_nl, M, 1u, 1u,
                                  &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!s6_post_conv) {
            ppc.n_wg = 18u;
            if (!agx_cdm_dispatch(stream, k->k_rollback, 18u, 1u, 1u,
                                  &ppc, sizeof(ppc),
                                  (v < 47u) ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (prof && !agx_w17_hm4_prof_flush(stream, &prof->s0_ns)) {
            return false;
        }
        return true;
    }

    // Wave 41 v2 / Wave 45 M=1 single-dispatch 9-WG x 256T parallel Stage 0+1 (HAS_LOOP=1, 0 extra STRONG_USC!)
    if (fuse_m1 && hm_par_en) {
        const agx_kernel * k_s0 = ((w45_m1_mask & 2u) != 0u && k->k_stage0_m1_w45[1])
                                ? k->k_stage0_m1_w45[1]
                                : k->k_stage0_m1[1];
        ppc.n_wg = 9u;
        if (!agx_cdm_dispatch(stream, k_s0, 9u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    } else if (!fuse_m1 && M >= 2u && sync_va != 0ull && ((agx_w52_nonmoe_mask() & 0x04u) != 0u) &&
               k->k_stage0_m28_w52[1] != nullptr) {
        ppc.barrier_va = sync_va;
        ppc.n_wg       = 9u * M;
        if (!agx_cdm_dispatch(stream, k->k_stage0_m28_w52[1], 9u, M, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        ppc.barrier_va = 0ull;
    } else {
        ppc.n_wg = M;
        if (!agx_cdm_dispatch(stream, k->k_stage01_lp, M, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }
    if (prof && !agx_w17_hm4_prof_flush(stream, &prof->s0_ns)) {
        return false;
    }

    static const uint32_t w43_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W43_M1_CTRL");
        if (!e || !*e) return 0x1Du;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    const bool use_w43_ctrl = fuse_m1 && ((w43_mask & 8u) != 0u);

    static const uint32_t w46_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W46_M1");
        if (!e || !*e) return 0x5Fu;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();

    static const bool w61_fuse_ctrl_norm = []() {
        const char * e = std::getenv("GGML_AGX_W61_FUSE_CTRL_NORM");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const bool fuse_s3_norm = !fuse_m1 && w61_fuse_ctrl_norm && (sync_va != 0ull);
    if (fuse_s3_norm && !s6_post_conv) {
        // Wave 61: Launch 18-WG WAR-safe cell_va[3] rollback concurrently (AGX_BARRIER_NONE!)
        // Overlaps 100% with Stage 2 (3x ctrl_down) so Stage 3 can fuse batch_rmsnorm & drop k_stage3_norm!
        ppc.barrier_va = 0ull;
        ppc.n_wg       = 18u;
        if (!agx_cdm_dispatch(stream, k->k_rollback, 18u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_NONE)) {
            return false;
        }
    }

    // Stage 2: 3x ctrl_down (Wave 46 Bit 6 M=1 / Wave 50 Bit 3 M=2..8: 96-WG x 256T 2-row single wave!)
    const uint32_t m_bkt = (M <= 1u) ? 0u : ((M <= 3u) ? 1u : ((M == 4u) ? 2u : ((M == 5u) ? 3u : 4u)));
    const bool use_w46_s2 = fuse_m1 && ((w46_mask & 0x40u) != 0u) && (k->k_stage2_m1_w46 != nullptr);
    const agx_kernel * k_s2_w50 = (M <= 4u) ? k->k_stage2_m4_w50 : k->k_stage2_m8_w50;
    const bool use_w50_s2 = !fuse_m1 && (M >= 2u) && ((agx_w50_m48_mask() & 0x08u) != 0u) && (k_s2_w50 != nullptr);
    const uint32_t s2_wg  = (use_w46_s2 || use_w50_s2) ? 96u : 192u;
    const agx_kernel * k_s2_sel = use_w46_s2 ? k->k_stage2_m1_w46
                                : (use_w50_s2 ? k_s2_w50
                                : (use_w43_ctrl ? k->k_stage2_m1_w43 : k->k_stage2[m_bkt]));
    ppc.n_wg = s2_wg;
    if (!agx_cdm_dispatch(stream, k_s2_sel,
                          s2_wg, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }

    if (fuse_m1) {
        // Stage 3 (Wave 38B/43/46 Bit 1): 216-WG x 256T fused 3x ctrl_up_mix + lock-free last-WG RMSNorm (-2 barriers!)
        const agx_kernel * k_s3 = (((w46_mask & 2u) != 0u) && k->k_stage3_m1_w46)
                                ? k->k_stage3_m1_w46
                                : (use_w43_ctrl ? k->k_stage3_m1_w43 : k->k_stage3_m1);
        ppc.n_wg = 216u;
        if (!agx_cdm_dispatch(stream, k_s3, 216u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    } else {
        // Stage 3a (Wave 30 / Wave 61 fused last-WG M-token RMSNorm when fuse_s3_norm)
        ppc.barrier_va = fuse_s3_norm ? sync_va : 0ull;
        ppc.n_wg       = 216u;
        if (!agx_cdm_dispatch(stream, k->k_stage3, 216u, 1u, 1u,
                              &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        ppc.barrier_va = 0ull;

        if (!fuse_s3_norm) {
            // Stage 3b (Wave 30): (3*M+6)-WG x 512T in-register batch_rmsnorm -> x_{q,k,v} + FP16 (+ 6 concurrent rollback WGs)
            const uint32_t s3_wgs = 3u * M + 6u;
            ppc.n_wg = s3_wgs;
            if (!agx_cdm_dispatch(stream, k->k_stage3_norm, s3_wgs, 1u, 1u,
                                  &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
    }
    if (prof && !agx_w17_hm4_prof_flush(stream, &prof->ctrl_ns)) {
        return false;
    }
    return true;
}
