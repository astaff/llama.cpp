#pragma once

// ============================================================================
// Wave 60: Rust-Inspired Typed Scratch & Sync Layouts (Single Source of Truth)
// ============================================================================
// Replaces raw hardcoded byte offsets (+128/+256/+640/+1024/+2560/+2816/+7808
// in va_hm_sync and manual take_extra()/take_sc()/ex_sizes[]/sc_sizes[] in
// agx_w4_slc_layout) with typed C++ structs, `offsetof()`, and compile-time
// `constexpr` pairwise-disjointness proofs (`static_assert`).
//
// Structurally eliminates Bug 1 (M >= 6 hm3_s0/hm4_s0 per-token counters
// aliasing M=1 hm3_s2 +640..+928 partials) while preserving Wave 52's
// parallel M=2..8 Stage 0 speedup!
// ============================================================================

#include "agx-common.h"
#include "agx-compiler.h"

#include <cstddef>
#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------
// 0. Compile-Time Formal Pairwise-Disjointness Prover
// ----------------------------------------------------------------------------
struct AgxMemRegion {
    uint64_t off;
    uint64_t sz;
};

template <size_t N>
static constexpr bool agx_prove_pairwise_disjoint(const AgxMemRegion (&regs)[N],
                                                  uint64_t cap_bytes,
                                                  uint64_t align_bytes = AGX_CACHE_LINE_BYTES) {
    for (size_t i = 0; i < N; ++i) {
        if (regs[i].sz == 0u) return false;
        if ((regs[i].off % align_bytes) != 0u) return false;
        if (regs[i].off > cap_bytes) return false;
        if (regs[i].sz > cap_bytes - regs[i].off) return false;
        for (size_t j = i + 1u; j < N; ++j) {
            const bool a_before_b = (regs[i].off + regs[i].sz <= regs[j].off);
            const bool b_before_a = (regs[j].off + regs[j].sz <= regs[i].off);
            if (!a_before_b && !b_before_a) {
                return false;
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 1. Typed AgxHmSyncLayout (64 KB SLC BO, 128B-aligned, strictly disjoint)
// ----------------------------------------------------------------------------
// Every HM3/HM4 stage and token slot has its own isolated 128B cache-line
// atomic counter and strictly disjoint partial-sum buffer:
//   - Counters are ONLY ever touched by their owning self-resetting stage.
//   - Partials NEVER alias any counter (even across consecutive M=1 -> M=8 runs).
// ----------------------------------------------------------------------------
static constexpr uint32_t AGX_HMSYNC_MAX_TOKENS       = 8u;
static constexpr uint32_t AGX_HMSYNC_CNT_STRIDE       = 128u;   // 32 x uint32_t (1 cache line)
static constexpr uint32_t AGX_HMSYNC_PART_STRIDE      = 3072u;  // 768 x float (24 cache lines)
static constexpr uint32_t AGX_HMSYNC_CH_PART_STRIDE   = 384u;   // 96 x float  (3 cache lines, >= 72f)
static constexpr uint32_t AGX_HMSYNC_HM4_PART_DM_CAP  = 2560u;  // max S=17: 17*4*9*4 = 2448 B <= 2560 B
static constexpr uint32_t AGX_HMSYNC_HM4_PART_MM_REL  = 2560u;  // 2*5*9*4 = 360 B -> 2560+360 = 2920 B <= 3072 B
static constexpr uint32_t AGX_HMSYNC_TOTAL_CAP        = 65536u; // 64 KB SLC-pinned sync scratch

struct alignas(128) AgxHmSyncLayout {
    alignas(128) uint32_t hm3_s0_cnt[AGX_HMSYNC_MAX_TOKENS][32]; // [0..1024)       M=1..8 per-tok atomic cnt
    alignas(128) uint32_t hm3_s2_cnt[32];                        // [1024..1152)    M=1 s2 FFN ctrl_up_mix cnt
    alignas(128) uint32_t hm3_rtr_cnt[32];                       // [1152..1280)    M=1 & M=2..8 router top-8 cnt
    alignas(128) uint32_t hm4_s0_cnt[AGX_HMSYNC_MAX_TOKENS][32]; // [1280..2304)    M=1..8 per-tok atomic cnt
    alignas(128) uint32_t hm4_s3_cnt[3][32];                     // [2304..2688)    M=1 3-ch s3 ctrl_up_mix cnt
    alignas(128) float    hm3_s0_part[AGX_HMSYNC_MAX_TOKENS][768]; // [2688..27264) 8 x 3072B partials
    alignas(128) float    hm3_s2_part[96];                       // [27264..27648)  M=1 s2 72f partials
    alignas(128) float    hm4_s0_part[AGX_HMSYNC_MAX_TOKENS][768]; // [27648..52224) 8 x 3072B partials
    alignas(128) float    hm4_s3_part[3][96];                    // [52224..53376)  M=1 3-ch 72f partials
};

static_assert(sizeof(AgxHmSyncLayout) <= AGX_HMSYNC_TOTAL_CAP,
              "AgxHmSyncLayout must fit within 64 KB SLC sync budget");
static_assert((sizeof(AgxHmSyncLayout) % AGX_CACHE_LINE_BYTES) == 0u,
              "AgxHmSyncLayout must be 128B-aligned");
static_assert(sizeof(AgxHmSyncLayout::hm3_s0_cnt[0])  == AGX_HMSYNC_CNT_STRIDE, "hm3_s0_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s0_cnt[0])  == AGX_HMSYNC_CNT_STRIDE, "hm4_s0_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s3_cnt[0])  == AGX_HMSYNC_CNT_STRIDE, "hm4_s3_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm3_s0_part[0]) == AGX_HMSYNC_PART_STRIDE, "hm3_s0_part stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s0_part[0]) == AGX_HMSYNC_PART_STRIDE, "hm4_s0_part stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s3_part[0]) == AGX_HMSYNC_CH_PART_STRIDE, "hm4_s3_part stride");
// Bounds proofs for per-token partial-sum payloads (max S = 17, 9 WGs):
static_assert(17u * 2u * 9u * sizeof(float) <= AGX_HMSYNC_PART_STRIDE, "hm3_s0_part fits S<=17");
static_assert(17u * 4u * 9u * sizeof(float) <= AGX_HMSYNC_HM4_PART_DM_CAP, "hm4_s0 part_dm fits S<=17");
static_assert(AGX_HMSYNC_HM4_PART_MM_REL + 2u * 5u * 9u * sizeof(float) <= AGX_HMSYNC_PART_STRIDE,
              "hm4_s0 part_mm fits disjointly after part_dm");
static_assert(72u * sizeof(float) <= AGX_HMSYNC_CH_PART_STRIDE, "s2/s3 72-WG partials fit");

static constexpr bool agx_prove_hmsync_layout() {
    constexpr uint64_t o_h3s0c = offsetof(AgxHmSyncLayout, hm3_s0_cnt);
    constexpr uint64_t o_h3s2c = offsetof(AgxHmSyncLayout, hm3_s2_cnt);
    constexpr uint64_t o_h3rc  = offsetof(AgxHmSyncLayout, hm3_rtr_cnt);
    constexpr uint64_t o_h4s0c = offsetof(AgxHmSyncLayout, hm4_s0_cnt);
    constexpr uint64_t o_h4s3c = offsetof(AgxHmSyncLayout, hm4_s3_cnt);
    constexpr uint64_t o_h3s0p = offsetof(AgxHmSyncLayout, hm3_s0_part);
    constexpr uint64_t o_h3s2p = offsetof(AgxHmSyncLayout, hm3_s2_part);
    constexpr uint64_t o_h4s0p = offsetof(AgxHmSyncLayout, hm4_s0_part);
    constexpr uint64_t o_h4s3p = offsetof(AgxHmSyncLayout, hm4_s3_part);

    // Exhaustive 49-region descriptor table covering EVERY token (0..7) and channel (0..2)
    // across M=1..8 (including part_dm vs part_mm split inside every hm4_s0_part[tok]):
    constexpr AgxMemRegion regs[] = {
        // 8x hm3_s0_cnt[tok]
        { o_h3s0c + 0u * 128u, 128u }, { o_h3s0c + 1u * 128u, 128u },
        { o_h3s0c + 2u * 128u, 128u }, { o_h3s0c + 3u * 128u, 128u },
        { o_h3s0c + 4u * 128u, 128u }, { o_h3s0c + 5u * 128u, 128u },
        { o_h3s0c + 6u * 128u, 128u }, { o_h3s0c + 7u * 128u, 128u },
        // hm3_s2_cnt + hm3_rtr_cnt
        { o_h3s2c, 128u },
        { o_h3rc,  128u },
        // 8x hm4_s0_cnt[tok]
        { o_h4s0c + 0u * 128u, 128u }, { o_h4s0c + 1u * 128u, 128u },
        { o_h4s0c + 2u * 128u, 128u }, { o_h4s0c + 3u * 128u, 128u },
        { o_h4s0c + 4u * 128u, 128u }, { o_h4s0c + 5u * 128u, 128u },
        { o_h4s0c + 6u * 128u, 128u }, { o_h4s0c + 7u * 128u, 128u },
        // 3x hm4_s3_cnt[c]
        { o_h4s3c + 0u * 128u, 128u }, { o_h4s3c + 1u * 128u, 128u }, { o_h4s3c + 2u * 128u, 128u },
        // 8x hm3_s0_part[tok]
        { o_h3s0p + 0u * 3072u, 3072u }, { o_h3s0p + 1u * 3072u, 3072u },
        { o_h3s0p + 2u * 3072u, 3072u }, { o_h3s0p + 3u * 3072u, 3072u },
        { o_h3s0p + 4u * 3072u, 3072u }, { o_h3s0p + 5u * 3072u, 3072u },
        { o_h3s0p + 6u * 3072u, 3072u }, { o_h3s0p + 7u * 3072u, 3072u },
        // hm3_s2_part
        { o_h3s2p, 384u },
        // 8x hm4_s0_part[tok].dm (2560 B) + 8x hm4_s0_part[tok].mm (512 B)
        { o_h4s0p + 0u * 3072u, 2560u }, { o_h4s0p + 0u * 3072u + 2560u, 512u },
        { o_h4s0p + 1u * 3072u, 2560u }, { o_h4s0p + 1u * 3072u + 2560u, 512u },
        { o_h4s0p + 2u * 3072u, 2560u }, { o_h4s0p + 2u * 3072u + 2560u, 512u },
        { o_h4s0p + 3u * 3072u, 2560u }, { o_h4s0p + 3u * 3072u + 2560u, 512u },
        { o_h4s0p + 4u * 3072u, 2560u }, { o_h4s0p + 4u * 3072u + 2560u, 512u },
        { o_h4s0p + 5u * 3072u, 2560u }, { o_h4s0p + 5u * 3072u + 2560u, 512u },
        { o_h4s0p + 6u * 3072u, 2560u }, { o_h4s0p + 6u * 3072u + 2560u, 512u },
        { o_h4s0p + 7u * 3072u, 2560u }, { o_h4s0p + 7u * 3072u + 2560u, 512u },
        // 3x hm4_s3_part[c]
        { o_h4s3p + 0u * 384u, 384u }, { o_h4s3p + 1u * 384u, 384u }, { o_h4s3p + 2u * 384u, 384u },
    };
    return agx_prove_pairwise_disjoint(regs, sizeof(AgxHmSyncLayout), AGX_CACHE_LINE_BYTES);
}
static_assert(agx_prove_hmsync_layout(),
              "Wave 60 Proof: ALL 48 regions of AgxHmSyncLayout (M=1..8) must be 128B-aligned and pairwise disjoint");

// Inject exact offsetof(AgxHmSyncLayout, ...) byte offsets into GLSL shader compilation
static inline void agx_hmsync_add_defines(agx_compile_opts & opts) {
    opts.defines.emplace_back("AGX_HMSYNC_HM3_S0_CNT_OFF="    + std::to_string(offsetof(AgxHmSyncLayout, hm3_s0_cnt)));
    opts.defines.emplace_back("AGX_HMSYNC_HM3_S2_CNT_OFF="    + std::to_string(offsetof(AgxHmSyncLayout, hm3_s2_cnt)));
    opts.defines.emplace_back("AGX_HMSYNC_HM3_RTR_CNT_OFF="   + std::to_string(offsetof(AgxHmSyncLayout, hm3_rtr_cnt)));
    opts.defines.emplace_back("AGX_HMSYNC_HM4_S0_CNT_OFF="    + std::to_string(offsetof(AgxHmSyncLayout, hm4_s0_cnt)));
    opts.defines.emplace_back("AGX_HMSYNC_HM4_S3_CNT_OFF="    + std::to_string(offsetof(AgxHmSyncLayout, hm4_s3_cnt)));
    opts.defines.emplace_back("AGX_HMSYNC_HM3_S0_PART_OFF="   + std::to_string(offsetof(AgxHmSyncLayout, hm3_s0_part)));
    opts.defines.emplace_back("AGX_HMSYNC_HM3_S2_PART_OFF="   + std::to_string(offsetof(AgxHmSyncLayout, hm3_s2_part)));
    opts.defines.emplace_back("AGX_HMSYNC_HM4_S0_PART_OFF="   + std::to_string(offsetof(AgxHmSyncLayout, hm4_s0_part)));
    opts.defines.emplace_back("AGX_HMSYNC_HM4_S3_PART_OFF="   + std::to_string(offsetof(AgxHmSyncLayout, hm4_s3_part)));
    opts.defines.emplace_back("AGX_HMSYNC_HM4_PART_MM_REL="   + std::to_string(AGX_HMSYNC_HM4_PART_MM_REL));
    opts.defines.emplace_back("AGX_HMSYNC_CNT_STRIDE="        + std::to_string(AGX_HMSYNC_CNT_STRIDE));
    opts.defines.emplace_back("AGX_HMSYNC_PART_STRIDE="       + std::to_string(AGX_HMSYNC_PART_STRIDE));
    opts.defines.emplace_back("AGX_HMSYNC_CH_PART_STRIDE="    + std::to_string(AGX_HMSYNC_CH_PART_STRIDE));
}

// ----------------------------------------------------------------------------
// 2. Named Residual-Block Slots & Typed AgxSlcScratchLayout
// ----------------------------------------------------------------------------
enum AgxResBlockSlot : uint32_t {
    AGX_RES_H_0      = 0u,
    AGX_RES_PRELUDE  = 1u,
    AGX_RES_H12_EVEN = 2u,
    AGX_RES_H12_ODD  = 3u,
    AGX_RES_BANK_OUT = 4u,
    AGX_RES_CUR_P2   = 5u,
    AGX_RES_H_ALT    = 6u,
    AGX_RES_FFN_INP  = 7u,
    AGX_RES_COUNT    = 8u,
};
static_assert(AGX_RES_COUNT == AGX_SLC_ARENA_RES_BLOCKS, "AgxResBlockSlot must match AGX_SLC_ARENA_RES_BLOCKS");

static constexpr size_t AGX_SLC_EMBD_BYTES = AGX_SLC_ARENA_H_CUR_BYTES; // 73,728 B (8 * 2304 * 4)

struct alignas(128) AgxSlcCtrlRegion {
    alignas(128) uint8_t x_q[AGX_SLC_EMBD_BYTES];       // 73,728 B
    alignas(128) uint8_t x_k[AGX_SLC_EMBD_BYTES];       // 73,728 B (also wo_out)
    alignas(128) uint8_t x_v[AGX_SLC_EMBD_BYTES];       // 73,728 B (strictly disjoint from moe_out!)
    alignas(128) uint8_t qkv_in_0[AGX_SLC_EMBD_BYTES];  // 73,728 B (also ffn_pre)
};
static_assert(sizeof(AgxSlcCtrlRegion) <= AGX_SLC_ARENA_CTRL_BYTES,
              "AgxSlcCtrlRegion must fit inside slc->ctrl_scratch");

struct alignas(128) AgxSlcRouterRegion {
    alignas(128) uint8_t topk_ids[4096];                // +0
    alignas(128) uint8_t topk_w[4096];                  // +4096 (AGX_SLC_ARENA_ROUTER_W_OFFSET)
    alignas(128) uint8_t router_logits[4096];           // +8192
};
static_assert(offsetof(AgxSlcRouterRegion, topk_w) == AGX_SLC_ARENA_ROUTER_W_OFFSET,
              "AgxSlcRouterRegion::topk_w must match AGX_SLC_ARENA_ROUTER_W_OFFSET");
static_assert(sizeof(AgxSlcRouterRegion) <= AGX_SLC_ARENA_ROUTER_TOPK_BYTES,
              "AgxSlcRouterRegion must fit inside slc->router_topk");

struct alignas(128) AgxSlcExtraRegion {
    alignas(128) uint8_t q_out[98304];
    alignas(128) uint8_t qgate_compact[98304];
    alignas(128) uint8_t r_out[24576];
    alignas(128) uint8_t qkv_in_1[AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t qkv_in_2[AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t moe_out[AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t k_dyn[4096];
    alignas(128) uint8_t v_dyn[4096];
    alignas(128) uint8_t fallback_qkv[AGX_SLC_ARENA_QKV_BUF_BYTES];
    alignas(128) uint8_t dspark_state[16384];
    alignas(128) uint8_t dspark_markov[16384];
    alignas(128) uint8_t dspark_prev[4096];
    alignas(128) uint8_t x_q_f16[AGX_SLC_EMBD_BYTES / 2u];
    alignas(128) uint8_t x_k_f16[AGX_SLC_EMBD_BYTES / 2u];
    alignas(128) uint8_t x_v_f16[AGX_SLC_EMBD_BYTES / 2u];
    alignas(128) uint8_t sinks_compact[1024];
};
static_assert(AGX_SLC_ARENA_OFF_EXTRA_SCRATCH + sizeof(AgxSlcExtraRegion) <= AGX_SLC_ARENA_TOTAL_BYTES,
              "AgxSlcExtraRegion must fit inside slc->extra_scratch");

struct alignas(128) AgxSlcSconvRegion {
    alignas(128) uint8_t ctrl_cat[3][2u * AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t ctrl_gate[3][8192];
    alignas(128) uint8_t ctrl_gain[3][AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t ctrl_forget[3][AGX_SLC_EMBD_BYTES];
    alignas(128) uint8_t dspark_in[98304];
    alignas(128) uint8_t dspark_joint_out[24576];
    alignas(128) uint8_t dspark_cand_val[163840];
    alignas(128) uint8_t dspark_cand_idx[163840];
};
static_assert(sizeof(AgxSlcSconvRegion) < AGX_SLC_ARENA_SCONV_STATE_BYTES,
              "AgxSlcSconvRegion must fit inside slc->sconv_state");
static_assert((AGX_SLC_ARENA_SCONV_STATE_BYTES - sizeof(AgxSlcSconvRegion)) >= 2ULL * 1024ULL * 1024ULL,
              "slc->sconv_state must retain >= 2 MiB for kq_mask_f16");

// Compile-time formal pairwise-disjointness proof over EVERY sub-slice of the 8 MiB SLC Arena
static constexpr bool agx_prove_slc_sublayout() {
    constexpr uint64_t C = AGX_SLC_ARENA_OFF_CTRL_SCRATCH;
    constexpr uint64_t R = AGX_SLC_ARENA_OFF_ROUTER_TOPK;
    constexpr uint64_t E = AGX_SLC_ARENA_OFF_EXTRA_SCRATCH;
    constexpr uint64_t S = AGX_SLC_ARENA_OFF_SCONV_STATE;

    constexpr AgxMemRegion regs[] = {
        // ctrl_scratch (4 regions)
        { C + offsetof(AgxSlcCtrlRegion, x_q),           sizeof(AgxSlcCtrlRegion::x_q) },
        { C + offsetof(AgxSlcCtrlRegion, x_k),           sizeof(AgxSlcCtrlRegion::x_k) },
        { C + offsetof(AgxSlcCtrlRegion, x_v),           sizeof(AgxSlcCtrlRegion::x_v) },
        { C + offsetof(AgxSlcCtrlRegion, qkv_in_0),      sizeof(AgxSlcCtrlRegion::qkv_in_0) },
        // router_topk (3 regions)
        { R + offsetof(AgxSlcRouterRegion, topk_ids),      sizeof(AgxSlcRouterRegion::topk_ids) },
        { R + offsetof(AgxSlcRouterRegion, topk_w),        sizeof(AgxSlcRouterRegion::topk_w) },
        { R + offsetof(AgxSlcRouterRegion, router_logits), sizeof(AgxSlcRouterRegion::router_logits) },
        // extra_scratch (16 regions)
        { E + offsetof(AgxSlcExtraRegion, q_out),         sizeof(AgxSlcExtraRegion::q_out) },
        { E + offsetof(AgxSlcExtraRegion, qgate_compact), sizeof(AgxSlcExtraRegion::qgate_compact) },
        { E + offsetof(AgxSlcExtraRegion, r_out),         sizeof(AgxSlcExtraRegion::r_out) },
        { E + offsetof(AgxSlcExtraRegion, qkv_in_1),      sizeof(AgxSlcExtraRegion::qkv_in_1) },
        { E + offsetof(AgxSlcExtraRegion, qkv_in_2),      sizeof(AgxSlcExtraRegion::qkv_in_2) },
        { E + offsetof(AgxSlcExtraRegion, moe_out),       sizeof(AgxSlcExtraRegion::moe_out) },
        { E + offsetof(AgxSlcExtraRegion, k_dyn),         sizeof(AgxSlcExtraRegion::k_dyn) },
        { E + offsetof(AgxSlcExtraRegion, v_dyn),         sizeof(AgxSlcExtraRegion::v_dyn) },
        { E + offsetof(AgxSlcExtraRegion, fallback_qkv),  sizeof(AgxSlcExtraRegion::fallback_qkv) },
        { E + offsetof(AgxSlcExtraRegion, dspark_state),  sizeof(AgxSlcExtraRegion::dspark_state) },
        { E + offsetof(AgxSlcExtraRegion, dspark_markov), sizeof(AgxSlcExtraRegion::dspark_markov) },
        { E + offsetof(AgxSlcExtraRegion, dspark_prev),   sizeof(AgxSlcExtraRegion::dspark_prev) },
        { E + offsetof(AgxSlcExtraRegion, x_q_f16),       sizeof(AgxSlcExtraRegion::x_q_f16) },
        { E + offsetof(AgxSlcExtraRegion, x_k_f16),       sizeof(AgxSlcExtraRegion::x_k_f16) },
        { E + offsetof(AgxSlcExtraRegion, x_v_f16),       sizeof(AgxSlcExtraRegion::x_v_f16) },
        { E + offsetof(AgxSlcExtraRegion, sinks_compact), sizeof(AgxSlcExtraRegion::sinks_compact) },
        // sconv_state (16 fixed regions + kq_mask_f16 remainder)
        { S + offsetof(AgxSlcSconvRegion, ctrl_cat)    + 0u * sizeof(AgxSlcSconvRegion::ctrl_cat[0]),    sizeof(AgxSlcSconvRegion::ctrl_cat[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_cat)    + 1u * sizeof(AgxSlcSconvRegion::ctrl_cat[0]),    sizeof(AgxSlcSconvRegion::ctrl_cat[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_cat)    + 2u * sizeof(AgxSlcSconvRegion::ctrl_cat[0]),    sizeof(AgxSlcSconvRegion::ctrl_cat[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gate)   + 0u * sizeof(AgxSlcSconvRegion::ctrl_gate[0]),   sizeof(AgxSlcSconvRegion::ctrl_gate[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gate)   + 1u * sizeof(AgxSlcSconvRegion::ctrl_gate[0]),   sizeof(AgxSlcSconvRegion::ctrl_gate[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gate)   + 2u * sizeof(AgxSlcSconvRegion::ctrl_gate[0]),   sizeof(AgxSlcSconvRegion::ctrl_gate[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gain)   + 0u * sizeof(AgxSlcSconvRegion::ctrl_gain[0]),   sizeof(AgxSlcSconvRegion::ctrl_gain[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gain)   + 1u * sizeof(AgxSlcSconvRegion::ctrl_gain[0]),   sizeof(AgxSlcSconvRegion::ctrl_gain[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_gain)   + 2u * sizeof(AgxSlcSconvRegion::ctrl_gain[0]),   sizeof(AgxSlcSconvRegion::ctrl_gain[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_forget) + 0u * sizeof(AgxSlcSconvRegion::ctrl_forget[0]), sizeof(AgxSlcSconvRegion::ctrl_forget[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_forget) + 1u * sizeof(AgxSlcSconvRegion::ctrl_forget[0]), sizeof(AgxSlcSconvRegion::ctrl_forget[0]) },
        { S + offsetof(AgxSlcSconvRegion, ctrl_forget) + 2u * sizeof(AgxSlcSconvRegion::ctrl_forget[0]), sizeof(AgxSlcSconvRegion::ctrl_forget[0]) },
        { S + offsetof(AgxSlcSconvRegion, dspark_in),        sizeof(AgxSlcSconvRegion::dspark_in) },
        { S + offsetof(AgxSlcSconvRegion, dspark_joint_out), sizeof(AgxSlcSconvRegion::dspark_joint_out) },
        { S + offsetof(AgxSlcSconvRegion, dspark_cand_val),  sizeof(AgxSlcSconvRegion::dspark_cand_val) },
        { S + offsetof(AgxSlcSconvRegion, dspark_cand_idx),  sizeof(AgxSlcSconvRegion::dspark_cand_idx) },
        { S + sizeof(AgxSlcSconvRegion), AGX_SLC_ARENA_SCONV_STATE_BYTES - sizeof(AgxSlcSconvRegion) },
    };
    return agx_prove_pairwise_disjoint(regs, AGX_SLC_ARENA_TOTAL_BYTES, AGX_CACHE_LINE_BYTES);
}
static_assert(agx_prove_slc_sublayout(),
              "Wave 60 Proof: ALL 40 regions of AgxSlcScratchLayout (M=1..8) must be 128B-aligned, in-bounds, and pairwise disjoint");

// Resolved GPU VA view of the typed SLC scratch layout (zero manual bump-pointer math!)
struct AgxSlcScratchLayout {
    uint64_t x_q;
    uint64_t x_k;
    uint64_t x_v;
    uint64_t qkv_in_0;
    uint64_t router_logits;

    uint64_t moe_out;

    uint64_t q_out;
    uint64_t qgate_compact;
    uint64_t r_out;
    uint64_t qkv_in_1;
    uint64_t qkv_in_2;
    uint64_t k_dyn;
    uint64_t v_dyn;
    uint64_t fallback_qkv;
    uint64_t dspark_state;
    uint64_t dspark_markov;
    uint64_t dspark_prev;
    uint64_t x_q_f16;
    uint64_t x_k_f16;
    uint64_t x_v_f16;
    uint64_t sinks_compact;

    uint64_t ctrl_cat[3];
    uint64_t ctrl_gate[3];
    uint64_t ctrl_gain[3];
    uint64_t ctrl_forget[3];
    uint64_t dspark_in;
    uint64_t dspark_joint_out;
    uint64_t dspark_cand_val;
    uint64_t dspark_cand_idx;
    uint64_t kq_mask_f16;
    size_t   kq_mask_f16_bytes;

    // Named residual-block VAs (eliminates raw slc->res_blocks[0..7] indexing)
    uint64_t res_h_0;
    uint64_t res_prelude;
    uint64_t res_h12_even;
    uint64_t res_h12_odd;
    uint64_t res_bank_out;
    uint64_t res_cur_p2;
    uint64_t res_h_alt;
    uint64_t res_ffn_inp;
};

using agx_w4_slc_layout = AgxSlcScratchLayout;

static inline AgxSlcScratchLayout agx_w4_partition_slc(const agx_slc_arena * slc) {
    AgxSlcScratchLayout L{};
    const uint64_t C = slc->ctrl_scratch;
    const uint64_t R = slc->router_topk;
    const uint64_t E = slc->extra_scratch;
    const uint64_t S = slc->sconv_state;

    L.x_q              = C + offsetof(AgxSlcCtrlRegion, x_q);
    L.x_k              = C + offsetof(AgxSlcCtrlRegion, x_k);
    L.x_v              = C + offsetof(AgxSlcCtrlRegion, x_v);
    L.qkv_in_0         = C + offsetof(AgxSlcCtrlRegion, qkv_in_0);
    L.router_logits    = R + offsetof(AgxSlcRouterRegion, router_logits);

    L.q_out            = E + offsetof(AgxSlcExtraRegion, q_out);
    L.qgate_compact    = E + offsetof(AgxSlcExtraRegion, qgate_compact);
    L.r_out            = E + offsetof(AgxSlcExtraRegion, r_out);
    L.qkv_in_1         = E + offsetof(AgxSlcExtraRegion, qkv_in_1);
    L.qkv_in_2         = E + offsetof(AgxSlcExtraRegion, qkv_in_2);
    L.moe_out          = E + offsetof(AgxSlcExtraRegion, moe_out);
    L.k_dyn            = E + offsetof(AgxSlcExtraRegion, k_dyn);
    L.v_dyn            = E + offsetof(AgxSlcExtraRegion, v_dyn);
    L.fallback_qkv     = E + offsetof(AgxSlcExtraRegion, fallback_qkv);
    L.dspark_state     = E + offsetof(AgxSlcExtraRegion, dspark_state);
    L.dspark_markov    = E + offsetof(AgxSlcExtraRegion, dspark_markov);
    L.dspark_prev      = E + offsetof(AgxSlcExtraRegion, dspark_prev);
    L.x_q_f16          = E + offsetof(AgxSlcExtraRegion, x_q_f16);
    L.x_k_f16          = E + offsetof(AgxSlcExtraRegion, x_k_f16);
    L.x_v_f16          = E + offsetof(AgxSlcExtraRegion, x_v_f16);
    L.sinks_compact    = E + offsetof(AgxSlcExtraRegion, sinks_compact);

    for (size_t j = 0; j < 3; ++j) {
        L.ctrl_cat[j]    = S + offsetof(AgxSlcSconvRegion, ctrl_cat)    + j * sizeof(AgxSlcSconvRegion::ctrl_cat[0]);
        L.ctrl_gate[j]   = S + offsetof(AgxSlcSconvRegion, ctrl_gate)   + j * sizeof(AgxSlcSconvRegion::ctrl_gate[0]);
        L.ctrl_gain[j]   = S + offsetof(AgxSlcSconvRegion, ctrl_gain)   + j * sizeof(AgxSlcSconvRegion::ctrl_gain[0]);
        L.ctrl_forget[j] = S + offsetof(AgxSlcSconvRegion, ctrl_forget) + j * sizeof(AgxSlcSconvRegion::ctrl_forget[0]);
    }
    L.dspark_in         = S + offsetof(AgxSlcSconvRegion, dspark_in);
    L.dspark_joint_out  = S + offsetof(AgxSlcSconvRegion, dspark_joint_out);
    L.dspark_cand_val   = S + offsetof(AgxSlcSconvRegion, dspark_cand_val);
    L.dspark_cand_idx   = S + offsetof(AgxSlcSconvRegion, dspark_cand_idx);
    L.kq_mask_f16       = S + sizeof(AgxSlcSconvRegion);
    L.kq_mask_f16_bytes = AGX_SLC_ARENA_SCONV_STATE_BYTES - sizeof(AgxSlcSconvRegion);

    L.res_h_0           = slc->res_blocks[AGX_RES_H_0];
    L.res_prelude       = slc->res_blocks[AGX_RES_PRELUDE];
    L.res_h12_even      = slc->res_blocks[AGX_RES_H12_EVEN];
    L.res_h12_odd       = slc->res_blocks[AGX_RES_H12_ODD];
    L.res_bank_out      = slc->res_blocks[AGX_RES_BANK_OUT];
    L.res_cur_p2        = slc->res_blocks[AGX_RES_CUR_P2];
    L.res_h_alt         = slc->res_blocks[AGX_RES_H_ALT];
    L.res_ffn_inp       = slc->res_blocks[AGX_RES_FFN_INP];
    return L;
}
