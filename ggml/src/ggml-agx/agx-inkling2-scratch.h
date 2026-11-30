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
static constexpr uint32_t AGX_HMSYNC_S2_TOK_STRIDE    = 384u;   // 96 x float  (3 cache lines, >= 72f per tok)
static constexpr uint32_t AGX_HMSYNC_CH_PART_STRIDE   = 3072u;  // 8 x 384 B   (24 cache lines, 8 toks x 72f per ch)
static constexpr uint32_t AGX_HMSYNC_HM4_PART_DM_CAP  = 2560u;  // max S=17: 17*4*9*4 = 2448 B <= 2560 B
static constexpr uint32_t AGX_HMSYNC_HM4_PART_MM_REL  = 2560u;  // 2*5*9*4 = 360 B -> 2560+360 = 2920 B <= 3072 B
static constexpr uint32_t AGX_HMSYNC_TOTAL_CAP        = 65536u; // 64 KB SLC-pinned sync scratch

struct alignas(128) AgxHmSyncLayout {
    alignas(128) uint32_t hm3_s0_cnt[AGX_HMSYNC_MAX_TOKENS][32];        // [0..1024)       M=1..8 per-tok atomic cnt
    alignas(128) uint32_t hm3_s2_cnt[32];                               // [1024..1152)    M=1..8 s2 FFN ctrl_up_mix cnt
    alignas(128) uint32_t hm3_rtr_cnt[32];                              // [1152..1280)    M=1..8 router top-8 cnt
    alignas(128) uint32_t hm4_s0_cnt[AGX_HMSYNC_MAX_TOKENS][32];        // [1280..2304)    M=1..8 per-tok atomic cnt
    alignas(128) uint32_t hm4_s3_cnt[3][32];                            // [2304..2688)    M=1..8 3-ch s3 ctrl_up_mix cnt
    alignas(128) float    hm3_s0_part[AGX_HMSYNC_MAX_TOKENS][768];      // [2688..27264)   8 x 3072B partials
    alignas(128) float    hm3_s2_part[AGX_HMSYNC_MAX_TOKENS][96];       // [27264..30336)  M=1..8 s2 8 x 384B partials
    alignas(128) float    hm4_s0_part[AGX_HMSYNC_MAX_TOKENS][768];      // [30336..54912)  8 x 3072B partials
    alignas(128) float    hm4_s3_part[3][AGX_HMSYNC_MAX_TOKENS][96];    // [54912..64128)  M=1..8 3-ch x 8 x 384B partials
};

static_assert(sizeof(AgxHmSyncLayout) <= AGX_HMSYNC_TOTAL_CAP,
              "AgxHmSyncLayout must fit within 64 KB SLC sync budget");
static_assert((sizeof(AgxHmSyncLayout) % AGX_CACHE_LINE_BYTES) == 0u,
              "AgxHmSyncLayout must be 128B-aligned");
static_assert(sizeof(AgxHmSyncLayout::hm3_s0_cnt[0])    == AGX_HMSYNC_CNT_STRIDE, "hm3_s0_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s0_cnt[0])    == AGX_HMSYNC_CNT_STRIDE, "hm4_s0_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s3_cnt[0])    == AGX_HMSYNC_CNT_STRIDE, "hm4_s3_cnt stride");
static_assert(sizeof(AgxHmSyncLayout::hm3_s0_part[0])   == AGX_HMSYNC_PART_STRIDE, "hm3_s0_part stride");
static_assert(sizeof(AgxHmSyncLayout::hm3_s2_part[0])   == AGX_HMSYNC_S2_TOK_STRIDE, "hm3_s2_part tok stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s0_part[0])   == AGX_HMSYNC_PART_STRIDE, "hm4_s0_part stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s3_part[0])   == AGX_HMSYNC_CH_PART_STRIDE, "hm4_s3_part ch stride");
static_assert(sizeof(AgxHmSyncLayout::hm4_s3_part[0][0]) == AGX_HMSYNC_S2_TOK_STRIDE, "hm4_s3_part tok stride");
// Bounds proofs for per-token partial-sum payloads (max S = 17, 9 WGs):
static_assert(17u * 2u * 9u * sizeof(float) <= AGX_HMSYNC_PART_STRIDE, "hm3_s0_part fits S<=17");
static_assert(17u * 4u * 9u * sizeof(float) <= AGX_HMSYNC_HM4_PART_DM_CAP, "hm4_s0 part_dm fits S<=17");
static_assert(AGX_HMSYNC_HM4_PART_MM_REL + 2u * 5u * 9u * sizeof(float) <= AGX_HMSYNC_PART_STRIDE,
              "hm4_s0 part_mm fits disjointly after part_dm");
static_assert(72u * sizeof(float) <= AGX_HMSYNC_S2_TOK_STRIDE, "s2/s3 72-WG per-tok partials fit");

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
        // 8x hm3_s2_part[tok] (M=1..8)
        { o_h3s2p + 0u * 384u, 384u }, { o_h3s2p + 1u * 384u, 384u },
        { o_h3s2p + 2u * 384u, 384u }, { o_h3s2p + 3u * 384u, 384u },
        { o_h3s2p + 4u * 384u, 384u }, { o_h3s2p + 5u * 384u, 384u },
        { o_h3s2p + 6u * 384u, 384u }, { o_h3s2p + 7u * 384u, 384u },
        // 8x hm4_s0_part[tok].dm (2560 B) + 8x hm4_s0_part[tok].mm (512 B)
        { o_h4s0p + 0u * 3072u, 2560u }, { o_h4s0p + 0u * 3072u + 2560u, 512u },
        { o_h4s0p + 1u * 3072u, 2560u }, { o_h4s0p + 1u * 3072u + 2560u, 512u },
        { o_h4s0p + 2u * 3072u, 2560u }, { o_h4s0p + 2u * 3072u + 2560u, 512u },
        { o_h4s0p + 3u * 3072u, 2560u }, { o_h4s0p + 3u * 3072u + 2560u, 512u },
        { o_h4s0p + 4u * 3072u, 2560u }, { o_h4s0p + 4u * 3072u + 2560u, 512u },
        { o_h4s0p + 5u * 3072u, 2560u }, { o_h4s0p + 5u * 3072u + 2560u, 512u },
        { o_h4s0p + 6u * 3072u, 2560u }, { o_h4s0p + 6u * 3072u + 2560u, 512u },
        { o_h4s0p + 7u * 3072u, 2560u }, { o_h4s0p + 7u * 3072u + 2560u, 512u },
        // 3x8 hm4_s3_part[c][tok] (M=1..8)
        { o_h4s3p + 0u * 3072u + 0u * 384u, 384u }, { o_h4s3p + 0u * 3072u + 1u * 384u, 384u },
        { o_h4s3p + 0u * 3072u + 2u * 384u, 384u }, { o_h4s3p + 0u * 3072u + 3u * 384u, 384u },
        { o_h4s3p + 0u * 3072u + 4u * 384u, 384u }, { o_h4s3p + 0u * 3072u + 5u * 384u, 384u },
        { o_h4s3p + 0u * 3072u + 6u * 384u, 384u }, { o_h4s3p + 0u * 3072u + 7u * 384u, 384u },
        { o_h4s3p + 1u * 3072u + 0u * 384u, 384u }, { o_h4s3p + 1u * 3072u + 1u * 384u, 384u },
        { o_h4s3p + 1u * 3072u + 2u * 384u, 384u }, { o_h4s3p + 1u * 3072u + 3u * 384u, 384u },
        { o_h4s3p + 1u * 3072u + 4u * 384u, 384u }, { o_h4s3p + 1u * 3072u + 5u * 384u, 384u },
        { o_h4s3p + 1u * 3072u + 6u * 384u, 384u }, { o_h4s3p + 1u * 3072u + 7u * 384u, 384u },
        { o_h4s3p + 2u * 3072u + 0u * 384u, 384u }, { o_h4s3p + 2u * 3072u + 1u * 384u, 384u },
        { o_h4s3p + 2u * 3072u + 2u * 384u, 384u }, { o_h4s3p + 2u * 3072u + 3u * 384u, 384u },
        { o_h4s3p + 2u * 3072u + 4u * 384u, 384u }, { o_h4s3p + 2u * 3072u + 5u * 384u, 384u },
        { o_h4s3p + 2u * 3072u + 6u * 384u, 384u }, { o_h4s3p + 2u * 3072u + 7u * 384u, 384u },
    };
    return agx_prove_pairwise_disjoint(regs, sizeof(AgxHmSyncLayout), AGX_CACHE_LINE_BYTES);
}
static_assert(agx_prove_hmsync_layout(),
              "Wave 61 Proof: ALL 76 regions of AgxHmSyncLayout (M=1..8) must be 128B-aligned and pairwise disjoint");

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
    opts.defines.emplace_back("AGX_HMSYNC_S2_TOK_STRIDE="     + std::to_string(AGX_HMSYNC_S2_TOK_STRIDE));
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

// ============================================================================
// 3. Shared Engine, Push-Constant, Graph-Discovery & Cross-TU Declarations
// ============================================================================

#include "agx-inkling2.h"
#include "agx-inkling2-w17-hm3.h"
#include "agx-inkling2-w17-hm4.h"
#include "agx-dspark-shaders.h"
#include "agx-graph-exec.h"
#include "agx-gemm.h"
#include "agx-kv-hybrid.h"
#include "agx-moe.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline bool agx_env_nonzero(const char * name) {
    const char * v = std::getenv(name);
    return (v && v[0] && v[0] != '0');
}
static inline bool agx_flag_mk_debug()      { static const bool v = agx_env_nonzero("GGML_AGX_MK_DEBUG");       return v; }
static inline bool agx_flag_stats()         { static const bool v = agx_env_nonzero("GGML_AGX_STATS");          return v; }
static inline bool agx_flag_no_megakernel() { static const bool v = agx_env_nonzero("GGML_AGX_NO_MEGAKERNEL");  return v; }
static inline bool agx_flag_no_repack()     { static const bool v = (std::getenv("GGML_AGX_NO_REPACK") != nullptr); return v; }
static inline uint32_t agx_w51_dspark_mask() {
    static const uint32_t v = []() -> uint32_t {
        const char * s = std::getenv("GGML_AGX_W51_DSPARK");
        if (!s || !s[0]) return 0x03u;
        return static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
    }();
    return v;
}
static inline uint32_t agx_w58_q8_mask() {
    static const uint32_t v = []() -> uint32_t {
        const char * s = std::getenv("GGML_AGX_W58_Q8");
        if (!s || !s[0]) return 0x07u;
        return static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
    }();
    return v;
}

// ============================================================================
// Inline Utility Shaders (Embedding + RMSNorm, Standalone RMSNorm, Copy)
// ============================================================================



struct embd_rmsnorm_push {
    uint64_t embd_va;
    uint64_t tok_ids_va;
    uint64_t norm_w_va;
    uint64_t dst_va;
    uint32_t n_embd;
    uint32_t n_tokens;
    uint32_t wtype;
    uint32_t row_bytes;
    float    eps;
    uint32_t pad0;
};

struct rmsnorm_f32_push {
    uint64_t src_va;
    uint64_t w_va;
    uint64_t dst_va;
    uint32_t n_embd;
    uint32_t n_rows;
    float    eps;
    uint32_t pad0;
    uint64_t dst_f16_va;
};
static_assert(sizeof(rmsnorm_f32_push) == 48, "rmsnorm_f32_push must be 48B");

struct copy_f32_push {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_elems;
    uint32_t pad0;
};


struct w4_gather_f32_push {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint64_t dst2_va;
    uint32_t n_embd;
    uint32_t n_out;
    uint64_t dst_f16_va;
};
static_assert(sizeof(w4_gather_f32_push) == 48, "w4_gather_f32_push must be 48B");

// Wave 12: Split Concurrent M=2..8 QKV-Prep (40 WGs x 128T -> 100% SG utilization, 4x parallel K/V conv,
// intra-WG barrier WAR-free rollback, <= 48 GPR32, dispatched with AGX_BARRIER_NONE concurrently with RelBias!)

struct w12_rel_table_m_push {
    uint64_t desc_va;
    uint64_t dst_va;
    uint64_t sinks_dst_va;
    uint32_t eff_rows;
    uint32_t pad0;
};
static_assert(sizeof(w12_rel_table_m_push) == 32, "w12_rel_table_m_push must be 32B");


struct w4_fill_f32_push {
    uint64_t dst_va;
    uint32_t n_elems;
    float    val;
};


struct w4_scatter_rows_f32_push {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint32_t n_embd;
    uint32_t n_tokens;
    uint32_t dst_nb1_B;
    uint32_t ids_is_i64;
};

struct agx_w39_nvfp4_gemv_push {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint32_t N;
    uint32_t K;
    float    softcap;
    float    inv_softcap;
};

// Wave 39: 256T (8 SGs/WG = 1,152 SGs = 28.8 SGs/core!) Direct-FP16 NVFP4_32x16 W_o M=1 GEMV
//   - Replaces 64T K_SGS=4 (14.4 SGs/core, F32 X) with 2x occupancy + FA OUT_F16 (0 fcvt, 512B coalesced!)
//   - <= 32 GPR32 (<= 64 hGPR -> 4 WGs/core = 32 ActSGs/core!), 512 B SRAM, 0:0 spills

struct w15_greedy_write_entry {
    uint64_t dst_va;
    uint32_t row;
    uint32_t is_val;
};
static_assert(sizeof(w15_greedy_write_entry) == 16u, "w15_greedy_write_entry ABI");

struct w15_greedy_row_bias {
    uint64_t vals_va;
    uint64_t idxs_va;
    uint32_t n_bias;
    uint32_t pad0;
};
static_assert(sizeof(w15_greedy_row_bias) == 24u, "w15_greedy_row_bias ABI");

struct w15_greedy_argmax_push {
    uint64_t logits_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint64_t done_cnt_va;
    uint64_t writes_va;
    uint64_t row_bias_va;
    uint32_t n_vocab;
    uint32_t n_out;
    uint32_t n_splits;
    uint32_t n_writes;
};
static_assert(sizeof(w15_greedy_argmax_push) == 64u, "w15_greedy_argmax_push ABI");

// Coalesced W_attn_in descriptor per physical layer (order: [wq, wqkv_gate, attn_rel, attn_sink_proj, wk, wv])



struct agx_w4_layer_coalesced {
    agx_coalesced_weight w_attn_in{};
    bool     valid             = false;
    uint32_t q_prefix_rows     = 0; // contiguous Q-group rows starting at row 0
    bool     in_coal[6]        = {};
    uint32_t coal_idx[6]       = {};
    uint32_t row_off[6]        = {};
    uint32_t row_cnt[6]        = {};
    size_t   byte_off[6]       = {};
    uint32_t total_coal_rows   = 0;
};

struct agx_w4_bound_model {
    bool     bound             = false;
    uint64_t tok_embd_va       = 0;
    uint64_t output_va         = 0;
    agx_w4_layer_coalesced layers[AGX_INKLING2_MAX_PHYS_LAYERS];

    // Wave 37A: Load-time BF16 (RNE) loop controllers (-113.25 MB/step)
    agx_bo * ctrl_bf16_bo              = nullptr;
    bool     ctrl_bf16_valid           = false;
    uint64_t ctrl_down_bf16_va[12][4]  = {};
    uint64_t ctrl_gain_bf16_va[12][4]  = {};
    uint64_t ctrl_forget_bf16_va[12][4] = {};
};

// Wave 7: DSpark Draft Megakernel max supported layers
#define AGX_W7_DSPARK_MAX_LAYERS 8u

// ============================================================================
// Engine Struct & SLC Scratch Layout
// ============================================================================

struct agx_inkling2_engine {
    agx_backend_context * ctx = nullptr;
    agx_inkling2_hparams  hp;
    uint32_t              max_tokens = 8;

    // Compiled AGX3B Pillar 3 kernels
    const agx_kernel * k_prep_conv_clip     = nullptr;
    const agx_kernel * k_softcap_trunc      = nullptr;
    const agx_kernel * k_softcap_argmax_s1  = nullptr;
    const agx_kernel * k_softcap_argmax_s2  = nullptr;
    const agx_kernel * k_embd_rmsnorm       = nullptr;
    const agx_kernel * k_rmsnorm_f32        = nullptr;
    const agx_kernel * k_copy_f32           = nullptr;

    // Megakernel & DSpark fastpath kernels
    const agx_kernel * k_w4_dspark_gru               = nullptr;
    const agx_kernel * k_w4_dspark_w2                = nullptr;
    const agx_kernel * k_w4_dspark_merge             = nullptr;
    const agx_kernel * k_w7_dspark_joint_gru         = nullptr;
    const agx_kernel * k_w7_dspark_inp_block         = nullptr;
    const agx_kernel * k_w7_dspark_qkv_rope          = nullptr;
    const agx_kernel * k_w7_dspark_post_op           = nullptr;
    const agx_kernel * k_w12_dspark_gate_up_f16      = nullptr;
    const agx_kernel * k_w14_dspark_gate_up_m5_f16   = nullptr;
    const agx_kernel * k_w12_dspark_gate_up_m8_f16   = nullptr;
    const agx_kernel * k_w14_dspark_gemv_res_norm_m4 = nullptr;
    const agx_kernel * k_w14_dspark_gemv_res_norm_m5 = nullptr;
    const agx_kernel * k_w14_dspark_gemv_res_norm_m8 = nullptr;
    const agx_kernel * k_w14_dspark_qkv_rope_fused_m4 = nullptr;
    const agx_kernel * k_w14_dspark_qkv_rope_fused_m5 = nullptr;
    const agx_kernel * k_w14_dspark_qkv_rope_fused_m8 = nullptr;
    const agx_kernel * k_w8_dspark_prep              = nullptr;
    const agx_kernel * k_w8_dspark_inject_mix        = nullptr;
    const agx_kernel * k_w11_dspark_inject_mix_fused = nullptr;
    const agx_kernel * k_w8_dspark_inject_kv         = nullptr;
    const agx_kernel * k_w9_q8_gemv_m1_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m3_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m4_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m5_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m6_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m7_f16           = nullptr;
    const agx_kernel * k_w9_q8_gemv_m8_f16           = nullptr;
    const agx_kernel * k_w12_q8_lm_softcap_m1_f16    = nullptr;
    const agx_kernel * k_w12_q8_lm_softcap_m3_f16    = nullptr;
    const agx_kernel * k_w12_q8_lm_softcap_m4_f16    = nullptr;
    const agx_kernel * k_w12_q8_lm_softcap_m5_f16    = nullptr;
    const agx_kernel * k_w12_q8_lm_softcap_m8_f16    = nullptr;
    const agx_kernel * k_w9_dspark_w2_q4             = nullptr;
    const agx_kernel * k_w51_dspark_lm_nvfp4_m4      = nullptr;
    const agx_kernel * k_w51_dspark_w2_q4            = nullptr;
    bool               w51_dspark_compiled           = false;
    const agx_kernel * k_w53_dspark_w2_q4            = nullptr;
    const agx_kernel * k_w53_dspark_gate_up_m4       = nullptr;
    const agx_kernel * k_w53_dspark_gate_up_m8       = nullptr;
    const agx_kernel * k_w53_dspark_gemv_res_norm_m4 = nullptr;
    const agx_kernel * k_w53_dspark_gemv_res_norm_m8 = nullptr;
    const agx_kernel * k_w53_dspark_qkv_rope_m4      = nullptr;
    bool               w53_dspark_compiled           = false;
    const agx_kernel * k_w4_gather_f32               = nullptr;
    const agx_kernel * k_w4_fill_f32                 = nullptr;
    const agx_kernel * k_w4_scatter_rows_f32         = nullptr;
    const agx_kernel * k_w12_qkv_prep                = nullptr;
    const agx_kernel * k_w43_qkv_prep_m1             = nullptr;
    const agx_kernel * k_w52_qkv_prep_m4             = nullptr;
    const agx_kernel * k_w52_qkv_prep_m8             = nullptr;
    const agx_kernel * k_w43_swa_rel_mask_m1         = nullptr;
    const agx_kernel * k_w45_rel_bias_table_m1       = nullptr;
    const agx_kernel * k_w50_rel_bias_table_m28      = nullptr;
    const agx_kernel * k_w50_swa_rel_mask_m28        = nullptr;
    const agx_kernel * k_w55_nvfp4_wo_m28_mma_f16    = nullptr;
    const agx_kernel * k_w56_nvfp4_lm_softcap_m28_mma_f16 = nullptr;
    const agx_kernel * k_w56_dspark_lm_nvfp4_m58_mma_f16  = nullptr;
    const agx_kernel * k_w58_q8_wo_m1_f16                 = nullptr;
    const agx_kernel * k_w58_q8_wo_m28_mma_f16            = nullptr;
    const agx_kernel * k_w58_q8_lm_softcap_m28_mma_f16    = nullptr;
    const agx_kernel * k_w58_dspark_lm_q8_m28_mma_f16     = nullptr;
    const agx_kernel * k_w15_greedy_argmax           = nullptr;
    const agx_kernel * k_w39_nvfp4_wo_m1_f16         = nullptr;
    const agx_kernel * k_w46_nvfp4_lm_softcap_m1_f16  = nullptr;
    const agx_kernel * k_w46_q8_lm_softcap_m1_f16     = nullptr;
    const agx_kernel * k_w46_attn_in_m1_f16           = nullptr;
    const agx_kernel * k_w46_attn_in_m1_512t          = nullptr;
    const agx_kernel * k_w48_attn_in_m1_1024t         = nullptr;
    const agx_kernel * k_w52_attn_in_m4_f16           = nullptr;
    const agx_kernel * k_w52_attn_in_m8_f16           = nullptr;
    bool               w4_compiled                   = false;

    // 40-WG SENSE_BARRIER Hybrid Megakernel kernels (B=1 512T & M=2..8 256T)
    const agx_kernel * k_w5_attn_in_b1               = nullptr;
    const agx_kernel * k_w9_attn_in_m1_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m3_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m4_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m5_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m6_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m7_f16           = nullptr;
    const agx_kernel * k_w9_attn_in_m8_f16           = nullptr;
    const agx_kernel * k_w15d_batch_fa[2]                = {}; // [kv_q8]: HYBRID_MODE=5 lock-free split-K GQA=3 multi-stream FA
    bool               w5_hybrid_m_tried             = false;
    bool               w5_hybrid_m_ok                = false;
    agx_w17_hm3_kernels w17_hm3;
    agx_w17_hm4_kernels w17_hm4;

    agx_w4_bound_model        w4_model;
    agx_bo *                  dspark_scratch_bo = nullptr;
    agx_bo *                  batch_fa_bo       = nullptr;
    uint64_t                  va_batch_fa_part  = 0;
    uint64_t                  va_batch_fa_cnt   = 0;

    struct {
        agx_bo * w2_q4_bo                                 = nullptr; // 28.81 MB Q4_32 SLC-pinned!
        uint64_t w2_src_va                                = 0;
        uint32_t w2_n_vocab                               = 0;
        agx_bo * w_qkv_bo[AGX_W7_DSPARK_MAX_LAYERS]       = {};      // AGX_BO_SLC_STREAM coalesced [wq; wk; wv]
        uint64_t wq_src_va[AGX_W7_DSPARK_MAX_LAYERS]      = {};
        uint32_t w_qkv_rows[AGX_W7_DSPARK_MAX_LAYERS]     = {};
        bool     draft_bound                              = false;

        agx_bo * w_kv_ctx_bo[AGX_W7_DSPARK_MAX_LAYERS]    = {};      // AGX_BO_SLC_STREAM
        uint64_t wk_ctx_va[AGX_W7_DSPARK_MAX_LAYERS]      = {};
        uint32_t w_kv_ctx_rows[AGX_W7_DSPARK_MAX_LAYERS]  = {};
        bool     inject_bound                             = false;
    } dspark_bound;

    // Minimal SLC-pinned argmax + Wave 38B hm3/hm4 lock-free sync scratch BO
    agx_bo * slc_bo        = nullptr;
    agx_bo * prof_args_bo  = nullptr; // Wave 49: lazily allocated 64KB BO only when GGML_AGX_MK_PROFILE=1
    uint64_t va_part_val   = 0;
    uint64_t va_part_idx   = 0;
    uint64_t va_greedy_tok = 0;
    uint64_t va_argmax_cnt = 0;
    uint64_t va_hm_sync    = 0; // Wave 38B: 2304B (5x128B atomic counters + 4x384B partial sum_sq[72])
};



static inline bool dispatch_dense_mm(agx_backend_context *      ctx,
                              agx_cdm_stream *           stream,
                              const struct ggml_tensor * w,
                              uint64_t                   x_va,
                              uint64_t                   y_va,
                              uint32_t                   M,
                              agx_barrier_mode           post_barrier,
                              bool                       prec_f32 = false) {
    if (!w) return false;
    agx_weight_layout layout = AGX_WEIGHT_F32;
    if (!agx_gemm_infer_weight_layout(w, &layout)) {
        return false;
    }
    agx_gemm_desc d{};
    d.w_va         = agx_tensor_gpu_va(w);
    d.x_va         = x_va;
    d.y_va         = y_va;
    d.M            = M;
    d.N            = (uint32_t) w->ne[1];
    d.K            = (uint32_t) w->ne[0];
    d.layout       = layout;
    d.prec_f32     = prec_f32;
    d.post_barrier = post_barrier;
    return agx_gemm_dispatch(ctx, stream, d);
}

// ============================================================================
// Wave 4 Pillar 3: Precompile, Fused DSpark MTP & 48-Pass Megakernel Engine
// ============================================================================



static inline uint32_t choose_w15d_batch_fa_splits(uint32_t n_kv, uint32_t n_streams) {
    if (n_kv <= 192u) return 1u;
    const uint32_t base_wgs = 8u * n_streams;
    uint32_t target_wgs = 160u;
    if (n_streams <= 2u) {
        // Batch 2x: saturate 4-6 WGs/core (160-240 WGs) to hide DRAM latency!
        target_wgs = (n_kv <= 512u) ? 80u : ((n_kv <= 4096u) ? 160u : 240u);
    } else if (n_streams <= 4u) {
        target_wgs = (n_kv <= 4096u) ? 160u : 320u;
    } else {
        target_wgs = (n_kv <= 16384u) ? 320u : 640u;
    }
    uint32_t sp = (target_wgs + base_wgs - 1u) / base_wgs;
    if ((base_wgs % 40u) != 0u && (base_wgs % 8u) == 0u) {
        const uint32_t sp5 = ((sp + 4u) / 5u) * 5u;
        if (sp5 <= AGX_W15_BFA_MAX_SPLITS && (n_kv / sp5) >= 64u) {
            sp = sp5;
        }
    }
    const uint32_t max_by_kv = std::max<uint32_t>(1u, n_kv / 64u);
    sp = std::min<uint32_t>(sp, max_by_kv);
    sp = std::min<uint32_t>(sp, AGX_W15_BFA_MAX_SPLITS);
    return std::max<uint32_t>(1u, sp);
}




struct agx_dspark_mk_prof_ns {
    uint64_t inp_ns         = 0;
    uint64_t qkv_ns         = 0;
    uint64_t fa_ns          = 0;
    uint64_t wo_ns          = 0;
    uint64_t gu_ns          = 0;
    uint64_t dn_ns          = 0;
    uint64_t pre_gru_ns     = 0;
    uint64_t lm_ns          = 0;
    uint64_t mk_init_ns     = 0;
    uint64_t mk_slot0_w2_ns = 0;
    uint64_t mk_slot0_mrg_ns= 0;
    uint64_t mk_gru_ns      = 0;
    uint64_t mk_w2_ns       = 0;
    uint64_t mk_mrg_ns      = 0;
    uint32_t n_gru          = 0;
    uint32_t n_w2           = 0;
    uint32_t n_mrg          = 0;
    uint32_t eff_drafts     = 0;
    bool     use_q4_mk      = false;
    bool     fuse_merge     = false;
    bool     lm_w9          = false;
    uint64_t topk_tbl_va    = 0; // persistent BO VA when profiling across stream resets
};




struct w4_layer_inp_store {
    uint64_t dst_va     = 0;
    uint64_t ids_va     = 0;
    uint32_t dst_nb1_B  = 0;
    bool     ids_is_i64 = true;
};

struct w4_pass_runtime {
    uint32_t il            = 0;  // logical cache slot 0..47
    uint32_t ip            = 0;  // physical layer 0..23
    bool     is_swa        = true;
    bool     has_loop      = false;
    bool     has_k_rot     = false;
    bool     has_v_rot     = false;
    uint32_t k_rot_dim     = 0;     // 0, 64, or 128
    uint32_t v_rot_dim     = 0;     // 0, 64, or 128
    bool     has_banded_rel = false; // ggml_flash_attn_ext_add_banded_rel_bias (src[6]/src[7] + 2D sinks)
    bool     kv_is_q8      = false;
    bool     k_ids_is_i64  = true;
    bool     v_ids_is_i64  = true;
    bool     bmask_is_f16  = true;

    // External KV cache (llama.cpp's k_l[il] / v_l[il])
    uint64_t k_va          = 0;
    uint64_t v_va          = 0;
    uint32_t k_nb1         = 0;
    uint32_t k_nb2         = 0;
    uint32_t k_nb3         = 0;
    uint32_t v_nb1         = 0;
    uint32_t v_nb2         = 0;
    uint32_t v_nb3         = 0;
    uint32_t n_kv          = 0;
    uint64_t k_store_va    = 0;
    uint64_t v_store_va    = 0;
    uint32_t k_store_nb1   = 0;
    uint32_t v_store_nb1   = 0;
    uint64_t k_idxs_va     = 0;
    uint64_t v_idxs_va     = 0;
    uint32_t k_ids_nb0     = 0;
    uint32_t v_ids_nb0     = 0;

    // Mask & relative pos (legacy kq_b OR O(n_kv) banded rel_table + rel_pos_pack)
    uint64_t rel_pos_va      = 0;
    uint32_t rpos_nb1        = 0;
    uint64_t base_mask_va    = 0;
    uint32_t bmask_nb1       = 0;
    uint64_t graph_mask_va   = 0; // fallback VA of fa->src[3] when n_kv is huge
    uint32_t graph_mask_nb1  = 0;
    uint64_t rel_table_va    = 0; // fa->src[6] [rel_table_len, 24, M] F32
    uint64_t rel_pos_pack_va = 0; // fa->src[7] packed I32 [cell_pos | q_pos | tile64_minmax]
    uint32_t rel_table_len   = 0; // eff_rows <= rel_extent
    uint32_t rel_extent      = 0; // fa->op_params[6]

    // Recurrent shortconv state (llama.cpp's r_l[il])
    uint64_t r_l_va        = 0;
    uint32_t r_nb1_f32     = 0;
    uint64_t cell_va[4]    = {}; // [0]=k, [1]=v, [2]=attn_post, [3]=ffn_post
    uint32_t rollback_slots      = 1;
    uint32_t rollback_stride_f32 = 0;
    uint64_t rs_zero_va    = 0;
    uint32_t rs_zero_elems = 0;

    // Optional DSpark target feature export (l_out of this pass: host OUTPUT or GPU layer_inp_dev SET_ROWS)
    uint64_t export_l_out_va = 0;
    std::vector<w4_layer_inp_store> layer_inp_stores;
};

struct w4_discovered_graph {
    agx_inkling2_hparams       hp;
    agx_inkling2_model_tensors W;
    w4_pass_runtime            passes[48];
    bool                       rel_bias_padded[24] = {};

    uint32_t n_tokens          = 0; // M (1..8)
    uint32_t n_out             = 0; // result_output->ne[1]
    uint32_t n_seqs            = 1; // 1 (single-seq / verify) OR M (continuous batching)
    bool     is_multi_seq      = false;
    uint32_t n_stream          = 1; // 1 (unified KV) OR M (split-stream KV)
    uint64_t inp_tokens_va     = 0;
    uint64_t inp_pos_va        = 0;
    uint64_t s_copy_va         = 0;
    uint64_t inp_out_ids_va    = 0;
    uint64_t lm_head_pad_va    = 0;
    uint64_t result_output_va  = 0;
    uint64_t result_norm_va    = 0; // non-zero if result_norm is marked OUTPUT
    uint64_t export_tok_norm   = 0; // non-zero if t_layer_inp[0] is marked OUTPUT
    uint64_t export_out_norm   = 0; // non-zero if t_layer_inp[48] is marked OUTPUT
    std::vector<w4_layer_inp_store> tok_norm_stores; // DSpark GPU layer_inp_dev SET_ROWS from tok_norm_out
    std::vector<w4_layer_inp_store> out_norm_stores; // DSpark GPU layer_inp_dev SET_ROWS from out_norm_out
    struct w4_logits_copy {
        uint64_t dst_va = 0;
        uint32_t row    = 0;
    };
    std::vector<w15_greedy_write_entry> greedy_writes; // -bs backend greedy OUTPUTs (temp_max_idx, max_logit, greedy_sampled_token)
    std::vector<w4_logits_copy>         logits_copies; // standalone greedy logits_seq OUTPUT views of PAD(result_output)
    w15_greedy_row_bias                 greedy_row_bias[AGX_SLC_ARENA_MAX_M] = {};
    bool                                has_greedy_row_bias = false;
    bool     output_prec_f32   = true;
};



static inline const struct ggml_tensor * w4_root_base(const struct ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static inline const struct ggml_tensor * w4_strip_views(const struct ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                 t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
        t = t->src[0];
    }
    return t;
}



struct w7_dspark_layer_desc {
    const struct ggml_tensor * attn_norm      = nullptr;
    const struct ggml_tensor * wq             = nullptr;
    const struct ggml_tensor * wk             = nullptr;
    const struct ggml_tensor * wv             = nullptr; // nullptr -> shared_kv
    const struct ggml_tensor * wo             = nullptr;
    const struct ggml_tensor * attn_q_norm    = nullptr;
    const struct ggml_tensor * attn_k_norm    = nullptr;
    const struct ggml_tensor * attn_post_norm = nullptr;
    const struct ggml_tensor * ffn_post_norm  = nullptr;
    const struct ggml_tensor * out_scale      = nullptr;
    const struct ggml_tensor * attn_sinks     = nullptr;
    const struct ggml_tensor * ffn_norm       = nullptr;
    const struct ggml_tensor * ffn_gate       = nullptr;
    const struct ggml_tensor * ffn_up         = nullptr;
    const struct ggml_tensor * ffn_down       = nullptr;

    // Attention & KV cache
    uint64_t k_va          = 0;
    uint64_t v_va          = 0;
    uint32_t k_nb1         = 0;
    uint32_t k_nb2         = 0;
    uint32_t v_nb1         = 0;
    uint32_t v_nb2         = 0;
    uint32_t n_kv          = 0;
    bool     kv_is_q8      = false;
    bool     has_k_rot     = false;
    bool     has_v_rot     = false;
    uint32_t k_rot_dim     = 0;
    uint32_t v_rot_dim     = 0;

    uint64_t k_store_va    = 0;
    uint64_t v_store_va    = 0;
    uint32_t k_store_nb1   = 0;
    uint32_t v_store_nb1   = 0;
    uint64_t k_idxs_va     = 0;
    uint64_t v_idxs_va     = 0;
    uint32_t k_ids_nb0     = 0;
    uint32_t v_ids_nb0     = 0;
    bool     k_ids_is_i64  = true;
    bool     v_ids_is_i64  = true;

    uint64_t kq_mask_va    = 0;
    uint32_t kq_mask_nb1   = 0;
    uint32_t kq_mask_nb2   = 0;
    uint32_t kq_mask_ne2   = 1;
    bool     kq_mask_f16   = true;
    uint64_t sinks_va      = 0;
    float    kq_scale      = 0.0f;
    float    max_bias      = 0.0f;
    float    logit_softcap = 0.0f;

    // RoPE
    bool     has_rope      = false;
    uint32_t rope_n_dims   = 0;
    uint32_t rope_mode     = 0;
    float    theta_scale   = 1.0f;
    float    freq_scale    = 1.0f;
    float    attn_factor   = 1.0f;
    uint64_t rope_freq_va  = 0;

    // GLU
    uint32_t glu_op        = 2u; // SWIGLU
    float    glu_alpha     = 1.702f;
    float    glu_limit     = 7.0f;
};

struct w7_dspark_draft_graph {
    uint32_t n_layers       = 0;
    uint32_t n_tokens       = 0;
    uint32_t n_blocks       = 1;
    uint32_t block_drafts   = 0;
    uint32_t n_embd         = 0;
    uint32_t n_head_q       = 0;
    uint32_t n_head_kv      = 0;
    uint32_t head_dim       = 0;
    uint32_t n_ff           = 0;
    uint32_t n_vocab        = 0;
    uint32_t n_vocab_padded = 0;
    float    rms_eps        = 1e-6f;
    float    embd_scale     = 0.0f;

    const struct ggml_tensor * tok_embd    = nullptr;
    const struct ggml_tensor * tok_norm    = nullptr;
    const struct ggml_tensor * mask_embd   = nullptr;
    const struct ggml_tensor * output_norm = nullptr;
    const struct ggml_tensor * output      = nullptr;

    uint64_t inp_tokens_va    = 0;
    uint64_t inp_pos_va       = 0;
    uint64_t rnn_state_va     = 0;
    uint64_t result_norm_va   = 0;
    uint64_t lm_head_pad_va   = 0;
    uint64_t final_out_va     = 0;
    uint64_t final_h_nextn_va = 0;
    bool     lm_pad_aliases_out = false;
    bool     lm_head_prec_f32   = false;

    w7_dspark_layer_desc                  layers[AGX_W7_DSPARK_MAX_LAYERS];
    agx_dspark_mtp_tensors                markov;
    std::vector<agx_w7_dspark_topk_entry> topk_rows;
    bool                                  has_any_topk = false;
};



struct w8_dspark_inject_layer {
    const struct ggml_tensor * ctx_mix    = nullptr;
    const struct ggml_tensor * ctx_norm   = nullptr;
    const struct ggml_tensor * wk_ctx     = nullptr;
    const struct ggml_tensor * wv_ctx     = nullptr;
    const struct ggml_tensor * k_ctx_norm = nullptr;

    uint64_t k_store_va   = 0;
    uint64_t v_store_va   = 0;
    uint32_t k_store_nb1  = 0;
    uint32_t v_store_nb1  = 0;
    uint64_t k_idxs_va    = 0;
    uint64_t v_idxs_va    = 0;
    uint32_t k_ids_nb0    = 0;
    uint32_t v_ids_nb0    = 0;
    bool     k_ids_is_i64 = true;
    bool     v_ids_is_i64 = true;
    bool     kv_is_q8     = false;
    bool     has_k_rot    = false;
    bool     has_v_rot    = false;
    uint32_t k_rot_dim    = 0;
    uint32_t v_rot_dim    = 0;
    bool     has_rope     = false;
};

struct w8_dspark_inject_graph {
    uint32_t n_layers     = 0;
    uint32_t n_tokens     = 0;
    uint32_t n_embd       = 0;
    uint32_t n_target     = 0;
    uint32_t n_head_kv    = 0;
    uint32_t head_dim     = 0;
    uint32_t feat_row_f32 = 0;
    float    rms_eps      = 1e-6f;

    uint32_t rope_n_dims  = 0;
    uint32_t rope_mode    = 0;
    float    theta_scale  = 1.0f;
    float    freq_scale   = 1.0f;
    float    attn_factor  = 1.0f;
    uint64_t rope_freq_va = 0;
    uint64_t inp_pos_va   = 0;

    uint64_t feat_src_va  = 0;
    uint64_t embd_rows_va = 0;
    uint64_t f_rnn_va     = 0;
    bool     has_f_rnn    = false;

    const struct ggml_tensor * markov_ctx_mix  = nullptr;
    const struct ggml_tensor * markov_ctx_norm = nullptr;
    w8_dspark_inject_layer     layers[AGX_W7_DSPARK_MAX_LAYERS];
};



// Cross-TU internal helpers (agx-inkling2-discover.cpp, agx-inkling2-dspark.cpp, agx-inkling2-target.cpp)
bool agx_i2_discover_inkling2_cgraph(const struct ggml_cgraph * cgraph, w4_discovered_graph & out);
bool agx_i2_ensure_w4_bound_model(agx_inkling2_engine * eng, const agx_inkling2_model_tensors & W);
bool agx_i2_discover_dspark_draft_cgraph(const struct ggml_cgraph * cgraph, w7_dspark_draft_graph & out);
bool agx_i2_discover_dspark_inject_cgraph(const struct ggml_cgraph * cgraph, w8_dspark_inject_graph & out);

bool agx_i2_ensure_w15d_batch_fa(agx_inkling2_engine * eng, uint32_t kv_q8);
bool agx_i2_execute_dspark_inject_cgraph(agx_backend_context *          ctx,
                                         const w8_dspark_inject_graph & G);
bool agx_i2_execute_dspark_draft_cgraph(agx_backend_context *         ctx,
                                        const w7_dspark_draft_graph & G);
