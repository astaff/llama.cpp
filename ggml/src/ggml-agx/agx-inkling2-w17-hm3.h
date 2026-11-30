#pragma once

#include "agx-cdm.h"
#include "agx-compiler.h"
#include "agx-m48-shaders.h"
#include "kernels/agx_inkling2_w4.h"

#include <cstdint>
#include <cstdlib>
#include <string>

// ============================================================================
// Wave 17: Zero-SENSE_BARRIER, 32-ActSG (<= 103 hGPR, 1024T/core) M=2..8
// Post-Attention -> FFN Loop Ctrl -> Router GEMM -> Top-8 + Rollback Pipeline
// ============================================================================
// Replaces HYBRID_MODE=3 Phases 1..4 in agx_inkling2_hybrid_b1.comp after
// unfused 32-ActSG W_o (`dispatch_dense_mm`) writes `L.x_k` (`wo_out_va`).
// Uses the exact existing `agx_w5_pass_desc` array via `agx_w5_persist_push`
// (`descs_va`), synchronized strictly by hardware `AGX_BARRIER_STRONG_USC`.
// ============================================================================

struct agx_w17_hm3_kernels {
    const agx_kernel * k_stage0[2]     = {};      // [has_loop]: stage_post_attn + res + depth_mix + (ffn_norm | norm_cat)
    const agx_kernel * k_stage0_m1[2]  = {};      // Wave 41 v2: M=1 single-dispatch 9-WG (+1) x 256T parallel s0
    const agx_kernel * k_stage0_m1_w45[2] = {};   // Wave 45:    M=1 4-SG-pair parallel Phase 1 + in-reg Phase 2 s0
    const agx_kernel * k_stage0_m28_w52[2] = {};  // Wave 52:    M=2..8 (9|10, M, 1) x 256T W45-style parallel s0
    const agx_kernel * k_stage1[6]     = {};      // [m_bkt]:    FFN ctrl_down[3] (64 WGs x 256T, 1-pass M<=8)
    const agx_kernel * k_stage1_m1_w43 = nullptr; // Wave 43:    M=1 64-WG x 512T uvec4 FFN ctrl_down[3]
    const agx_kernel * k_stage1_m1_w46 = nullptr; // Wave 46:    M=1 64-WG x 256T uvec4 FFN ctrl_down[3] (single wave!)
    const agx_kernel * k_stage2        = nullptr; // Wave 30:    40-core 72-WG x 256T FFN ctrl_up_mix (M=2..8)
    const agx_kernel * k_stage2_m1     = nullptr; // Wave 38B:   M=1 72-WG x 256T fused ctrl_up_mix + last-WG RMSNorm
    const agx_kernel * k_stage2_m1_w43 = nullptr; // Wave 43:    M=1 72-WG x 256T uvec4 fused ctrl_up_mix + last-WG RMSNorm
    const agx_kernel * k_stage2_m1_w46 = nullptr; // Wave 46:    M=1 72-WG x 256T uvec4 fused ctrl_up_mix + RMSNorm (-2 barriers!)
    const agx_kernel * k_stage2_norm   = nullptr; // Wave 30:    M-WG x 256T in-register FFN RMSNorm -> x_q + x_q_f16 (M=2..8)
    const agx_kernel * k_stage3_rtr[6] = {};      // [m_bkt]:    Router GEMM (128 WGs x 128T; M=1 fuses Bitonic Top-8!)
    const agx_kernel * k_stage3_rtr_m1_w43 = nullptr; // Wave 43: M=1 64-WG x 512T Router + 1-barrier Top-8
    const agx_kernel * k_stage3_rtr_m1_w46 = nullptr; // Wave 46: M=1 64-WG x 256T Router + Top-8 (-1 barrier!)
    const agx_kernel * k_stage3_rtr_m4_w50 = nullptr; // Wave 50: M=2..4 64-WG x 256T scalar-reg single-wave Router
    const agx_kernel * k_stage3_rtr_m8_w50 = nullptr; // Wave 50: M=5..8 64-WG x 256T scalar-reg single-wave Router
    const agx_kernel * k_stage3_top8   = nullptr; //             Bitonic Top-8 + 9-WG WAR-safe cell_va[2] rollback
    bool               compiled        = false;
    bool               ok              = false;
};

static inline uint32_t agx_w17_hm3_m_bucket(uint32_t M) {
    if (M <= 1u) return 0u;
    if (M == 2u) return 1u;
    if (M == 3u) return 2u;
    if (M == 4u) return 3u;
    if (M == 5u) return 4u;
    return 5u;
}

static inline bool agx_w17_hm3_compile(agx_compiler * comp, agx_w17_hm3_kernels * k) {
    if (!comp || !k) return false;
    if (k->compiled) return k->ok;
    k->compiled = true;

    auto compile_hm3 = [&](const char * name, int stage, int has_loop, int batch_m) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        opts.defines.emplace_back("HM3_STAGE=" + std::to_string(stage));
        opts.defines.emplace_back("HAS_LOOP="  + std::to_string(has_loop));
        if (batch_m > 0) {
            opts.defines.emplace_back("BATCH_M=" + std::to_string(batch_m));
        }
        return agx_compiler_compile_file(comp, name, "agx_inkling2_hm3_m.comp", opts);
    };

    k->k_stage0[0]     = compile_hm3("agx_w17_hm3_s0_nl",      0, 0, 0);
    k->k_stage0[1]     = compile_hm3("agx_w17_hm3_s0_lp",      0, 1, 0);
    k->k_stage0_m1[0]  = compile_hm3("agx_w41_hm3_s0_m1_nl",   6, 0, 1);
    k->k_stage0_m1[1]  = compile_hm3("agx_w41_hm3_s0_m1_lp",   6, 1, 1);
    k->k_stage0_m1_w45[0] = compile_hm3("agx_w45_hm3_s0_m1_nl", 10, 0, 1);
    k->k_stage0_m1_w45[1] = compile_hm3("agx_w45_hm3_s0_m1_lp", 10, 1, 1);
    {
        agx_compile_opts o0;
        o0.is_hot_kernel     = true;
        o0.strict_zero_spill = true;
        o0.defines.emplace_back("HAS_LOOP=0");
        k->k_stage0_m28_w52[0] = agx_compiler_compile_glsl(comp, "agx_w52_hm3_s0_m28_nl", k_agx_w52_hm3_s0_m28_glsl, o0);
        agx_compile_opts o1;
        o1.is_hot_kernel     = true;
        o1.strict_zero_spill = true;
        o1.defines.emplace_back("HAS_LOOP=1");
        k->k_stage0_m28_w52[1] = agx_compiler_compile_glsl(comp, "agx_w52_hm3_s0_m28_lp", k_agx_w52_hm3_s0_m28_glsl, o1);
    }
    k->k_stage1[0]     = compile_hm3("agx_w35_hm3_s1_m1",      1, 1, 1);
    k->k_stage1[1]     = compile_hm3("agx_w17_hm3_s1_m2",      1, 1, 2);
    k->k_stage1[2]     = compile_hm3("agx_w37_hm3_s1_m3",      1, 1, 3);
    k->k_stage1[3]     = compile_hm3("agx_w17_hm3_s1_m4",      1, 1, 4);
    k->k_stage1[4]     = compile_hm3("agx_w17_hm3_s1_m5",      1, 1, 5);
    k->k_stage1[5]     = compile_hm3("agx_w17_hm3_s1_m8",      1, 1, 8);
    k->k_stage1_m1_w43 = compile_hm3("agx_w43_hm3_s1_m1",      8, 1, 1);
    k->k_stage1_m1_w46 = compile_hm3("agx_w46_hm3_s1_m1",     11, 1, 1);
    k->k_stage2        = compile_hm3("agx_w30_hm3_s2_up72",    2, 1, 0);
    k->k_stage2_m1     = compile_hm3("agx_w38_hm3_s2_up72_m1", 2, 1, 1);
    k->k_stage2_m1_w43 = compile_hm3("agx_w43_hm3_s2_up72_m1", 9, 1, 1);
    k->k_stage2_m1_w46 = compile_hm3("agx_w46_hm3_s2_up72_m1",13, 1, 1);
    k->k_stage2_norm   = compile_hm3("agx_w30_hm3_s2_norm",    5, 1, 0);
    k->k_stage3_rtr[0] = compile_hm3("agx_w35_hm3_s3_rtr_m1",  3, 0, 1);
    k->k_stage3_rtr[1] = compile_hm3("agx_w17_hm3_s3_rtr_m2",  3, 0, 2);
    k->k_stage3_rtr[2] = compile_hm3("agx_w37_hm3_s3_rtr_m3",  3, 0, 3);
    k->k_stage3_rtr[3] = compile_hm3("agx_w17_hm3_s3_rtr_m4",  3, 0, 4);
    k->k_stage3_rtr[4] = compile_hm3("agx_w17_hm3_s3_rtr_m5",  3, 0, 5);
    k->k_stage3_rtr[5] = compile_hm3("agx_w17_hm3_s3_rtr_m8",  3, 0, 8);
    k->k_stage3_rtr_m1_w43 = compile_hm3("agx_w43_hm3_s3_rtr_m1",  7, 0, 1);
    k->k_stage3_rtr_m1_w46 = compile_hm3("agx_w46_hm3_s3_rtr_m1", 12, 0, 1);
    {
        agx_compile_opts o4;
        o4.is_hot_kernel     = true;
        o4.strict_zero_spill = true;
        o4.defines.emplace_back("BATCH_M=4");
        k->k_stage3_rtr_m4_w50 = agx_compiler_compile_glsl(comp, "agx_w50_hm3_s3_rtr_m4_v2", k_agx_w50_hm3_s3_rtr_m28_glsl, o4);
        agx_compile_opts o8;
        o8.is_hot_kernel     = true;
        o8.strict_zero_spill = true;
        o8.defines.emplace_back("BATCH_M=8");
        k->k_stage3_rtr_m8_w50 = agx_compiler_compile_glsl(comp, "agx_w50_hm3_s3_rtr_m8_v2", k_agx_w50_hm3_s3_rtr_m28_glsl, o8);
    }
    k->k_stage3_top8   = compile_hm3("agx_w17_hm3_s3_top8_rb", 4, 0, 0);

    k->ok = k->k_stage0[0] && k->k_stage0[1] &&
            k->k_stage0_m1[0] && k->k_stage0_m1[1] &&
            k->k_stage0_m1_w45[0] && k->k_stage0_m1_w45[1] &&
            k->k_stage1[0] && k->k_stage1[1] && k->k_stage1[2] && k->k_stage1[3] && k->k_stage1[4] && k->k_stage1[5] &&
            k->k_stage1_m1_w43 &&
            k->k_stage2 && k->k_stage2_m1 && k->k_stage2_m1_w43 && k->k_stage2_norm &&
            k->k_stage3_rtr[0] && k->k_stage3_rtr[1] && k->k_stage3_rtr[2] && k->k_stage3_rtr[3] && k->k_stage3_rtr[4] && k->k_stage3_rtr[5] &&
            k->k_stage3_rtr_m1_w43 &&
            k->k_stage3_top8;
    return k->ok;
}

struct agx_w17_hm3_prof {
    uint64_t s0_ns     = 0;
    uint64_t ctrl_ns   = 0;
    uint64_t router_ns = 0;
};

static inline bool agx_w17_hm3_prof_flush(agx_cdm_stream * stream, uint64_t * accum_ns) {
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

static inline bool agx_w17_hm3_dispatch(
        agx_cdm_stream *            stream,
        const agx_w17_hm3_kernels * kernels,
        uint64_t                    descs_gpu_va,
        uint32_t                    v,
        uint32_t                    M,
        bool                        has_loop,
        agx_barrier_mode            post_barrier = AGX_BARRIER_STRONG_USC,
        uint64_t                    sync_va      = 0ull,
        agx_w17_hm3_prof *          prof         = nullptr) {
    if (!stream || !kernels || !kernels->ok || M == 0u || M > 8u) {
        return false;
    }

    const uint32_t m_bkt = agx_w17_hm3_m_bucket(M);
    const bool     fuse_m1 = (M == 1u) && (sync_va != 0ull);

    agx_w5_persist_push ppc{};
    ppc.descs_va   = descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc);
    ppc.barrier_va = fuse_m1 ? sync_va : 0ull;
    ppc.n_passes   = 1u;

    static const uint32_t w45_m1_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W45_M1");
        if (!e || !*e) return 0x12u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();

    // Stage 0: Wave 41 v2 / Wave 45 M=1 single-dispatch 9-WG (+1) x 256T parallel s0 (0 extra STRONG_USC!)
    static const bool hm_par_en = []() {
        const char * e = std::getenv("GGML_AGX_W41_HM_PAR");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (fuse_m1 && hm_par_en) {
        const uint32_t s0_wg = has_loop ? 10u : 9u;
        const agx_kernel * k_s0 = ((w45_m1_mask & 2u) != 0u && kernels->k_stage0_m1_w45[has_loop ? 1u : 0u])
                                ? kernels->k_stage0_m1_w45[has_loop ? 1u : 0u]
                                : kernels->k_stage0_m1[has_loop ? 1u : 0u];
        ppc.n_wg = s0_wg;
        if (!agx_cdm_dispatch(stream, k_s0,
                              s0_wg, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    } else if (!fuse_m1 && M >= 2u && sync_va != 0ull && ((agx_w52_nonmoe_mask() & 0x04u) != 0u) &&
               kernels->k_stage0_m28_w52[has_loop ? 1u : 0u] != nullptr) {
        const uint32_t s0_wg = has_loop ? 10u : 9u;
        ppc.barrier_va = sync_va;
        ppc.n_wg       = s0_wg * M;
        if (!agx_cdm_dispatch(stream, kernels->k_stage0_m28_w52[has_loop ? 1u : 0u],
                              s0_wg, M, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        ppc.barrier_va = 0ull;
    } else {
        const uint32_t s0_wg = has_loop ? (2u * M) : M;
        ppc.n_wg = s0_wg;
        if (!agx_cdm_dispatch(stream, kernels->k_stage0[has_loop ? 1u : 0u],
                              s0_wg, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }
    if (prof && !agx_w17_hm3_prof_flush(stream, &prof->s0_ns)) {
        return false;
    }

    static const uint32_t w43_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W43_M1_CTRL");
        if (!e || !*e) return 0x1Du;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    static const uint32_t w46_mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W46_M1");
        if (!e || !*e) return 0x5Fu;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();

    if (has_loop) {
        // Stage 1: High-occupancy 64-WG FFN ctrl_down[3] (Wave 46 Bit 0: 256T single wave!)
        const bool use_w43_ctrl = fuse_m1 && ((w43_mask & 8u) != 0u);
        const agx_kernel * k_s1 = (fuse_m1 && ((w46_mask & 1u) != 0u) && kernels->k_stage1_m1_w46)
                                ? kernels->k_stage1_m1_w46
                                : (use_w43_ctrl ? kernels->k_stage1_m1_w43 : kernels->k_stage1[m_bkt]);
        ppc.n_wg = 64u;
        if (!agx_cdm_dispatch(stream, k_s1,
                              64u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }

        if (fuse_m1) {
            // Stage 2 (Wave 38B/43/46 Bit 1): 72-WG x 256T fused FFN ctrl_up_mix + last-WG RMSNorm (-2 barriers!)
            const agx_kernel * k_s2 = (((w46_mask & 2u) != 0u) && kernels->k_stage2_m1_w46)
                                    ? kernels->k_stage2_m1_w46
                                    : (use_w43_ctrl ? kernels->k_stage2_m1_w43 : kernels->k_stage2_m1);
            ppc.n_wg = 72u;
            if (!agx_cdm_dispatch(stream, k_s2,
                                  72u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        } else {
            // Stage 2a (Wave 30): 40-core 72-WG x 256T FFN ctrl_up_mix (reads W once across M<=8 -> ctrl_gain[0])
            ppc.n_wg = 72u;
            if (!agx_cdm_dispatch(stream, kernels->k_stage2,
                                  72u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            // Stage 2b (Wave 30): M-WG x 256T in-register FFN RMSNorm -> x_q + x_q_f16
            ppc.n_wg = M;
            if (!agx_cdm_dispatch(stream, kernels->k_stage2_norm,
                                  M, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (prof && !agx_w17_hm3_prof_flush(stream, &prof->ctrl_ns)) {
            return false;
        }
    }

    // Stage 3a: Router GEMM (Wave 46 Bit 0: 64-WG x 256T single-wave + -1 barrier Top-8!)
    if (fuse_m1 && ((w43_mask & 1u) != 0u)) {
        const agx_kernel * k_rtr = (((w46_mask & 1u) != 0u) && kernels->k_stage3_rtr_m1_w46)
                                 ? kernels->k_stage3_rtr_m1_w46
                                 : kernels->k_stage3_rtr_m1_w43;
        ppc.n_wg = 64u;
        if (!agx_cdm_dispatch(stream, k_rtr,
                              64u, 1u, 1u, &ppc, sizeof(ppc), post_barrier)) {
            return false;
        }
    } else if (!fuse_m1 && M >= 2u && ((agx_w50_m48_mask() & 0x08u) != 0u) &&
               ((M <= 4u) ? kernels->k_stage3_rtr_m4_w50 : kernels->k_stage3_rtr_m8_w50) != nullptr) {
        const agx_kernel * k_rtr_w50 = (M <= 4u) ? kernels->k_stage3_rtr_m4_w50 : kernels->k_stage3_rtr_m8_w50;
        ppc.n_wg = 64u;
        if (!agx_cdm_dispatch(stream, k_rtr_w50,
                              64u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    } else {
        ppc.n_wg = 128u;
        if (!agx_cdm_dispatch(stream, kernels->k_stage3_rtr[m_bkt],
                              128u, 1u, 1u, &ppc, sizeof(ppc),
                              fuse_m1 ? post_barrier : AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }

    if (!fuse_m1) {
        // Stage 3b: Parallel Bitonic Top-8 (WGs 0..M-1) + 9-WG WAR-safe cell_va[2] rollback (WGs M..M+8)
        const uint32_t s4_wg = M + 9u;
        ppc.n_wg = s4_wg;
        if (!agx_cdm_dispatch(stream, kernels->k_stage3_top8,
                              s4_wg, 1u, 1u, &ppc, sizeof(ppc), post_barrier)) {
            return false;
        }
    }
    if (prof && !agx_w17_hm3_prof_flush(stream, &prof->router_ns)) {
        return false;
    }

    return true;
}
