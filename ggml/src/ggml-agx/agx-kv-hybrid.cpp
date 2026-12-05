#include "agx-kv-hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================================
// Host-side Reference Helpers: OCP E4M3FN & Orthonormal FWHT64
// ============================================================================

uint8_t agx_fp32_to_e4m3fn(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign_bit = (bits >> 24) & 0x80u;
    if (std::isnan(x)) {
        return static_cast<uint8_t>(sign_bit | 0x7Fu);
    }
    const float ax = std::min(std::fabs(x), 448.0f);
    if (ax < 0.015625f) {
        // Subnormal [0, 2^-6): step = 2^-9 = 1/512
        const float scaled = ax * 512.0f;
        const uint32_t m = static_cast<uint32_t>(std::nearbyintf(scaled));
        if (m >= 8u) {
            return static_cast<uint8_t>(sign_bit | (1u << 3));
        }
        return static_cast<uint8_t>(sign_bit | m);
    }
    uint32_t abits = 0;
    std::memcpy(&abits, &ax, sizeof(abits));
    int32_t  exp_unbiased = static_cast<int32_t>((abits >> 23) & 0xFFu) - 127;
    uint32_t mant23       = abits & 0x7FFFFFu;
    uint32_t rem          = mant23 & 0xFFFFFu;
    uint32_t m3           = mant23 >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            exp_unbiased += 1;
        }
    }
    int32_t e4 = exp_unbiased + 7;
    if (e4 >= 15) {
        return static_cast<uint8_t>(sign_bit | (15u << 3) | 6u);
    }
    return static_cast<uint8_t>(sign_bit | (static_cast<uint32_t>(e4) << 3) | m3);
}

float agx_e4m3fn_to_fp32(uint8_t b) {
    const uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 0u) {
        const float sign = s ? -1.0f : 1.0f;
        return sign * static_cast<float>(m) * (1.0f / 512.0f);
    }
    const uint32_t fbits = s | ((e + 120u) << 23) | (m << 20);
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

void agx_fwht64_f32_ref(float * x, uint32_t n_blocks) {
    constexpr float inv_sqrt64 = 0.125f;
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        float * v = x + blk * 64u;
        for (uint32_t stride = 1u; stride < 64u; stride <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (stride << 1)) {
                for (uint32_t i = 0u; i < stride; ++i) {
                    const float a = v[base + i];
                    const float b = v[base + i + stride];
                    v[base + i]          = a + b;
                    v[base + i + stride] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            v[i] *= inv_sqrt64;
        }
    }
}

// ============================================================================
// Inkling 2 Mini 48-Slot Hybrid Pattern
// ============================================================================
// Physical layers 0..23: 4 blocks of (5 SWA-1024 + 1 Full) -> full at 5, 11, 17, 23.
// Looped core (layers 6..17, 12 layers) executes 3 passes:
//   Pass 0: logical slots 0..23 (full: 5, 11, 17, 23)
//   Pass 1: logical slots 24..35 -> phys 6..17 (full: 29 [phys 11], 35 [phys 17])
//   Pass 2: logical slots 36..47 -> phys 6..17 (full: 41 [phys 11], 47 [phys 17])
// Total: 8 full-attention passes + 40 SWA-1024 ring passes.

void agx_kv_hybrid_fill_inkling2_pattern(bool slot_is_full[AGX_KV_MAX_SLOTS], uint32_t n_slots) {
    std::memset(slot_is_full, 0, AGX_KV_MAX_SLOTS * sizeof(bool));
    const uint32_t full_slots[8] = { 5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u };
    for (uint32_t s : full_slots) {
        if (s < n_slots && s < AGX_KV_MAX_SLOTS) {
            slot_is_full[s] = true;
        }
    }
}

// ============================================================================
// Push-Constant Structs (exact layout match with kernels/fused_*_attn.comp)
// ============================================================================

struct agx_push_swa_attn {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t ks_va;
    uint64_t vs_va;
    uint64_t pos_ring_va;
    uint64_t rel_table_va;
    uint64_t sinks_va;
    uint64_t q_gate_va;
    uint64_t pos_q_va;
    uint64_t out_va;
    uint32_t n_tokens;
    uint32_t swa_window;
    uint32_t n_kv_scan;
    uint32_t n_head_q;
    uint32_t n_head_kv;
    uint32_t n_rel_extent;
    uint32_t pos_q_base;
    uint32_t flags;
    float    kq_scale;
    uint32_t pad0;
};
static_assert(sizeof(agx_push_swa_attn) == 128, "agx_push_swa_attn must match GLSL PushArgs (128B)");

struct agx_push_full_attn {
    uint64_t q_va;
    uint64_t k_or_pt_va;
    uint64_t v_va;
    uint64_t pos_kv_va;
    uint64_t rel_table_va;
    uint64_t sinks_va;
    uint64_t q_gate_va;
    uint64_t pos_q_va;
    uint64_t kq_mask_va;
    uint64_t partial_va;
    uint64_t out_va;

    uint32_t n_tokens;
    uint32_t n_kv;
    uint32_t n_splits;
    uint32_t n_head_q;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rel_extent;
    uint32_t pos_q_base;
    uint32_t flags;
    uint32_t page_v_off_B;
    uint32_t page_ks_off_B;
    uint32_t page_vs_off_B;
    uint32_t ext_k_nb1;
    uint32_t ext_k_nb2;
    uint32_t ext_v_nb1;
    uint32_t ext_v_nb2;
    uint32_t ext_mask_nb1;
    uint32_t ext_mask_nb2;
    uint32_t ext_mask_ne2;
    uint32_t q_nb1;
    uint32_t q_nb2;
    uint32_t mask_n_head_log2;
    float    kq_scale;
    float    logit_softcap;
    float    m0;
    float    m1;

    uint64_t rel_pos_pack_va;
    uint32_t rel_table_len;
    uint32_t rel_cp_off;
    uint32_t rel_qp_off;
    uint32_t rel_tm_off;
    uint32_t n_batches;
    uint32_t batch_q_nb3;
    uint32_t batch_k_nb3;
    uint32_t batch_v_nb3;
    uint32_t batch_mask_nb3;
    uint32_t batch_out_nb3;
    uint32_t batch_qgate_nb3;
    uint32_t batch_rk3;
    uint32_t batch_rv3;
    uint32_t batch_mask_ne3;
};
static_assert(sizeof(agx_push_full_attn) == 256, "agx_push_full_attn must match GLSL PushAttn (256B)");

struct agx_push_kv_append {
    uint64_t k_src_va;
    uint64_t v_src_va;
    uint64_t dst_k_or_pt_va;
    uint64_t dst_v_va;
    uint64_t dst_ks_va;
    uint64_t dst_vs_va;
    uint64_t pos_dst_va;
    uint64_t pos_src_va;
    uint32_t n_tokens;
    uint32_t n_head_kv;
    uint32_t kv_write_base;
    uint32_t ring_mask;
    uint32_t page_v_off_B;
    uint32_t page_ks_off_B;
    uint32_t page_vs_off_B;
    uint32_t flags;
};
static_assert(sizeof(agx_push_kv_append) == 96, "agx_push_kv_append must match GLSL PushAppend (96B)");

// ============================================================================
// Hybrid KV Pool Internal State
// ============================================================================

static uint32_t kv_head_data_bytes(agx_kv_dtype dt, uint32_t head_dim) {
    switch (dt) {
        case AGX_KV_F8_E4M3:     return head_dim;      // 128 B
        case AGX_KV_Q8_0_PLANAR: return head_dim;      // 128 B int8 qs (scales stored separately)
        case AGX_KV_F16:         return head_dim * 2u; // 256 B
        case AGX_KV_F32:         return head_dim * 4u; // 512 B
        case AGX_KV_Q8_0_GGML:   return (head_dim / 32u) * 34u;
    }
    return head_dim;
}

static uint32_t kv_head_scale_bytes(agx_kv_dtype dt, uint32_t head_dim) {
    return (dt == AGX_KV_Q8_0_PLANAR) ? ((head_dim / 32u) * 2u) : 0u; // 8 B for D=128
}

struct agx_kv_hybrid_pool {
    agx_drm_device *     dev      = nullptr;
    agx_compiler *       compiler = nullptr;
    agx_kv_hybrid_config cfg;

    uint32_t n_swa_slots  = 0;
    uint32_t n_full_slots = 0;
    bool     slot_is_full[AGX_KV_MAX_SLOTS] = {};
    uint32_t slot_pool_idx[AGX_KV_MAX_SLOTS] = {};

    // SWA-1024 ring layout (single SLC-pinned BO!)
    size_t   swa_v_off_B      = 0;
    size_t   swa_ks_off_B     = 0;
    size_t   swa_vs_off_B     = 0;
    size_t   swa_slot_stride_B = 0;
    agx_bo * swa_ring_bo      = nullptr; // AGX_BO_SLC_PIN
    agx_bo * swa_pos_bo       = nullptr; // AGX_BO_SLC_PIN: int32[n_swa_slots][swa_window]

    // Full-attention 64-token paged pool (demand-grown SLC-streaming chunks!)
    uint32_t full_max_pages       = 0;
    uint32_t full_allocated_pages = 0;
    uint32_t page_v_off_B         = 0;
    uint32_t page_ks_off_B        = 0;
    uint32_t page_vs_off_B        = 0;
    size_t   page_bytes           = 0;

    agx_bo *              page_table_bo = nullptr; // AGX_BO_SLC_PIN: uint64[n_full_slots][full_max_pages]
    agx_bo *              full_pos_bo   = nullptr; // AGX_BO_SLC_PIN: int32[full_max_pages * 64]
    std::vector<agx_bo *> full_chunk_bos;          // AGX_BO_SLC_STREAM demand-allocated page chunks

    // Split-K Flash-Decoding partial reduction scratch BO (SLC-pinned, grows lazily with M)
    agx_bo * split_partial_bo = nullptr;
    size_t   split_partial_cap_bytes = 0;

    // Compiled kernels (head_slot: 0 = D128, 1 = D64; k_dt/v_dt: 0..4)
    const agx_kernel * k_swa_attn[3]             = {}; // F8_E4M3, Q8_0_PLANAR, F16
    const agx_kernel * k_full_phase1[2][5][5]    = {}; // [head_slot][k_dt][v_dt]
    const agx_kernel * k_full_phase1_gqa3[5][5]       = {}; // D128 GQA=3 grouped decode [k_dt][v_dt] (3.0x KV DRAM win!)
    const agx_kernel * k_full_phase1_m1_tk4[3][5][5]  = {}; // Wave 38A/44: D128 M=1 GQA=3 TK=6 [spec][k_dt][v_dt] (0=gen,1=swa_f16m,2=glb_shm)
    const agx_kernel * k_full_phase1_m1_fp2[3][5][5]  = {}; // Wave 44: D128 M=1 GQA=3 short-ctx (n_kv<=256) fused atomic P2 [spec][k_dt][v_dt]
    const agx_kernel * k_full_phase1_m1_swa[5][5]     = {}; // Wave 41: D128 M=1 GQA=3 inline SWA rel_bias [k_dt][v_dt] (opt-in via W44_FA & 0x20)
    const agx_kernel * k_full_phase2[2]          = {}; // [head_slot]
    const agx_kernel * k_full_phase2_wide[2]     = {}; // [head_slot] 128T 4-SG wide Phase 2 (n_splits >= 32)
    const agx_kernel * k_full_prefill[5][5]          = {}; // D128 Br=16 Bc=64 coopmat prefill [k_dt][v_dt]
    const agx_kernel * k_full_prefill_br32[5][5]     = {}; // D128 Br=32 Bc=64 coopmat prefill [k_dt][v_dt] (Wave 10/12 PP!)
    const agx_kernel * k_full_prefill_br32_inl[5][5] = {}; // D128 Br=32 Bc=64 + BF16 inline MMA rel-bias [k_dt][v_dt] (Wave 12!)
    const agx_kernel * k_full_prefill_m8[5][5]       = {}; // D128 GQA-grouped 8-SG Zero-K/V-SRAM split-K verify BR=16 [k_dt][v_dt]
    const agx_kernel * k_full_prefill_m8_br24[5][5]  = {}; // Wave 40: D128 GQA-grouped 8-SG split-K verify BR=24 (1x KV read M=6..8!)
    const agx_kernel * k_full_prefill_m8_w51[2][3][3][5][5] = {}; // Wave 51: [gqa3 0=gen,1=gqa3][br 0=8,1=16,2=24][spec 0..2][k_dt][v_dt]
    const agx_kernel * k_kv_append[3]            = {}; // F8_E4M3, Q8_0_PLANAR, F16
    const agx_kernel * k_d256_p1[3][3]           = {}; // D256 [k_type: 0=F16,1=Q8_0,2=F32][v_type]
    const agx_kernel * k_d256_p2                 = nullptr;
    const agx_kernel * k_d256_epi_p1[3][3]       = {}; // Wave 4: D256 with inline sigmoid(q_gate) + strided qg + OUT_F16
    const agx_kernel * k_d256_epi_p2             = nullptr;
    const agx_kernel * k_d256_sparse_p1[3][3][2] = {}; // Wave 5: Zero-Mask Index-Direct GQA-8 Coopmat MMA [kt][vt][out_f16]
    const agx_kernel * k_d256_sparse_p2[2]       = {}; // Wave 5: Phase 2 LSE reduce [out_f16]
    const agx_kernel * k_gen_mma[16][2][2]       = {}; // General head_dim (1..128, e.g. D=72 ViT) Coopmat MMA [d_tiles-1][k_f32][v_f32]
};

struct agx_push_fa_gen_mma {
    uint64_t q_va, k_va, v_va, mask_va, sinks_va, out_va;
    uint32_t head_dim, n_tokens, n_kv, n_head_q, n_head_kv, n_batches, rk3, rv3;
    uint32_t mask_ne2, mask_ne3, mask_is_f32, sinks_per_tok;
    uint32_t q_nb1, q_nb2, q_nb3;
    uint32_t k_nb1, k_nb2, k_nb3;
    uint32_t v_nb1, v_nb2, v_nb3;
    uint32_t m_nb1, m_nb2, m_nb3;
    uint32_t out_nb3;
    float    scale, logit_softcap, max_bias, m0, m1;
    uint32_t n_head_log2, pad0;
};
static_assert(sizeof(agx_push_fa_gen_mma) == 176, "agx_push_fa_gen_mma must be 176B");

struct agx_push_fa_d256_sparse {
    uint64_t q_va, k_va, v_va, idx_va, mask_va, sinks_va, qgate_va, partial_va, out_va;
    uint32_t n_tokens, n_kv, k_sel, n_head_q, n_head_kv, n_batches, n_splits, rk3, rv3;
    uint32_t idx_nb1, idx_nb2, idx_nb3, idx_is_u16;
    uint32_t mask_ne2, mask_ne3, mask_is_f32, sinks_per_tok;
    uint32_t q_nb1, q_nb2, q_nb3;
    uint32_t k_nb1, k_nb2, k_nb3;
    uint32_t v_nb1, v_nb2, v_nb3;
    uint32_t m_nb1, m_nb2, m_nb3;
    uint32_t qg_nb1, qg_nb2, qg_nb3;
    uint32_t out_nb3;
    float    scale, logit_softcap, max_bias, m0, m1;
    uint32_t n_head_log2, pad0;
};
static_assert(sizeof(agx_push_fa_d256_sparse) == 232, "agx_push_fa_d256_sparse must be 232B");

struct agx_push_fa_d256_epi {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t mask_va;
    uint64_t sinks_va;
    uint64_t partial_va;
    uint64_t out_va;
    uint64_t q_gate_va;
    uint32_t n_tokens;
    uint32_t n_kv;
    uint32_t n_head_q;
    uint32_t n_head_kv;
    uint32_t n_batches;
    uint32_t n_splits;
    uint32_t rk3;
    uint32_t rv3;
    uint32_t mask_ne2;
    uint32_t mask_ne3;
    uint32_t mask_is_f32;
    uint32_t sinks_per_tok;
    uint32_t q_nb1, q_nb2, q_nb3;
    uint32_t k_nb1, k_nb2, k_nb3;
    uint32_t v_nb1, v_nb2, v_nb3;
    uint32_t m_nb1, m_nb2, m_nb3;
    uint32_t out_nb3;
    uint32_t qg_nb1, qg_nb2, qg_nb3;
    uint32_t out_flags; // bit 0: OUT_F16; bit 1: QGATE_F16
    float    scale;
    float    max_bias;
    float    logit_softcap;
    float    m0;
    float    m1;
    uint32_t n_head_log2;
    uint32_t pad0;
};
static_assert(sizeof(agx_push_fa_d256_epi) <= AGX_MAX_PUSH_BYTES, "agx_push_fa_d256_epi > 256B");

static const char * k_glsl_fa_d256_epi = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require

#ifndef PASS_MODE
#define PASS_MODE 0
#endif
#ifndef K_TYPE
#define K_TYPE 0
#endif
#ifndef V_TYPE
#define V_TYPE 0
#endif

#if PASS_MODE == 0
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
#else
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
#endif

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly  buffer BufF32R  { float    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)           buffer BufF32RW { float    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly  buffer BufV4R   { vec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)           buffer BufV4RW  { vec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly  buffer BufU32R  { uint     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)           buffer BufU32RW { uint     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly  buffer BufU16R  { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly  buffer BufI8R   { int8_t   v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t mask_va;
    uint64_t sinks_va;
    uint64_t partial_va;
    uint64_t out_va;
    uint64_t q_gate_va;
    uint     n_tokens;
    uint     n_kv;
    uint     n_head_q;
    uint     n_head_kv;
    uint     n_batches;
    uint     n_splits;
    uint     rk3;
    uint     rv3;
    uint     mask_ne2;
    uint     mask_ne3;
    uint     mask_is_f32;
    uint     sinks_per_tok;
    uint     q_nb1, q_nb2, q_nb3;
    uint     k_nb1, k_nb2, k_nb3;
    uint     v_nb1, v_nb2, v_nb3;
    uint     m_nb1, m_nb2, m_nb3;
    uint     out_nb3;
    uint     qg_nb1, qg_nb2, qg_nb3;
    uint     out_flags;
    float    scale;
    float    max_bias;
    float    logit_softcap;
    float    m0;
    float    m1;
    uint     n_head_log2;
    uint     pad0;
} pc;

const uint PARTIAL_STRIDE = 260u;

void load_kv_row_f16(uint64_t row_va, uint lane, out vec4 d0, out vec4 d1) {
    BufU32R b = BufU32R(row_va);
    const uint base = lane * 4u;
    d0 = vec4(unpackHalf2x16(b.v[base + 0u]), unpackHalf2x16(b.v[base + 1u]));
    d1 = vec4(unpackHalf2x16(b.v[base + 2u]), unpackHalf2x16(b.v[base + 3u]));
}

void load_kv_row_q8_0(uint64_t row_va, uint lane, out vec4 d0, out vec4 d1) {
    const uint blk = lane >> 2;
    const uint off = (lane & 3u) * 8u;
    const uint64_t bva = row_va + uint64_t(blk) * 34ul;
    const float sc = unpackHalf2x16(uint(BufU16R(bva).v[0])).x;
    BufI8R qs = BufI8R(bva + 2ul);
    d0 = vec4(float(qs.v[off + 0u]), float(qs.v[off + 1u]),
              float(qs.v[off + 2u]), float(qs.v[off + 3u])) * sc;
    d1 = vec4(float(qs.v[off + 4u]), float(qs.v[off + 5u]),
              float(qs.v[off + 6u]), float(qs.v[off + 7u])) * sc;
}

void load_kv_row_f32(uint64_t row_va, uint lane, out vec4 d0, out vec4 d1) {
    BufV4R b = BufV4R(row_va);
    d0 = b.v[lane * 2u + 0u];
    d1 = b.v[lane * 2u + 1u];
}

void load_k_row(uint64_t row_va, uint lane, out vec4 d0, out vec4 d1) {
#if K_TYPE == 0
    load_kv_row_f16(row_va, lane, d0, d1);
#elif K_TYPE == 1
    load_kv_row_q8_0(row_va, lane, d0, d1);
#else
    load_kv_row_f32(row_va, lane, d0, d1);
#endif
}

void load_v_row(uint64_t row_va, uint lane, out vec4 d0, out vec4 d1) {
#if V_TYPE == 0
    load_kv_row_f16(row_va, lane, d0, d1);
#elif V_TYPE == 1
    load_kv_row_q8_0(row_va, lane, d0, d1);
#else
    load_kv_row_f32(row_va, lane, d0, d1);
#endif
}

float read_mask_elem(uint64_t m_row_va, uint kv) {
    if (pc.mask_is_f32 != 0u) return BufF32R(m_row_va).v[kv];
    return unpackHalf2x16(uint(BufU16R(m_row_va).v[kv])).x;
}

void store_final_out(uint b, uint tok, uint h_q, uint lane, vec4 o0, vec4 o1) {
    if (pc.q_gate_va != 0ul) {
        const uint64_t g_row_va = pc.q_gate_va
                                + uint64_t(tok) * uint64_t(pc.qg_nb1)
                                + uint64_t(h_q) * uint64_t(pc.qg_nb2)
                                + uint64_t(b)   * uint64_t(pc.qg_nb3);
        vec4 g0, g1;
        if ((pc.out_flags & 2u) != 0u) {
            load_kv_row_f16(g_row_va, lane, g0, g1);
        } else {
            g0 = BufV4R(g_row_va).v[lane * 2u + 0u];
            g1 = BufV4R(g_row_va).v[lane * 2u + 1u];
        }
        o0 /= (vec4(1.0) + exp(-g0));
        o1 /= (vec4(1.0) + exp(-g1));
    }
    const uint elem_B = ((pc.out_flags & 1u) != 0u) ? 2u : 4u;
    const uint64_t out_row_va = pc.out_va
                              + uint64_t(b) * uint64_t(pc.out_nb3)
                              + uint64_t(tok * pc.n_head_q + h_q) * 256ul * uint64_t(elem_B);
    if ((pc.out_flags & 1u) != 0u) {
        BufU32RW ob = BufU32RW(out_row_va);
        const uint base = lane * 4u;
        ob.v[base + 0u] = packHalf2x16(o0.xy);
        ob.v[base + 1u] = packHalf2x16(o0.zw);
        ob.v[base + 2u] = packHalf2x16(o1.xy);
        ob.v[base + 3u] = packHalf2x16(o1.zw);
    } else {
        BufV4RW(out_row_va).v[lane * 2u + 0u] = o0;
        BufV4RW(out_row_va).v[lane * 2u + 1u] = o1;
    }
}

void main() {
    const uint lane = gl_LocalInvocationID.x;
#if PASS_MODE == 0
    const uint h_q   = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    const uint tb    = gl_WorkGroupID.y;
    const uint split = gl_WorkGroupID.z;
    if (h_q >= pc.n_head_q || tb >= pc.n_tokens * pc.n_batches || split >= pc.n_splits) return;
    const uint tok = tb % pc.n_tokens;
    const uint b   = tb / pc.n_tokens;
    const uint gqa = pc.n_head_q / pc.n_head_kv;
    const uint h_kv = h_q / gqa;
    const uint bk = b / pc.rk3;
    const uint bv = b / pc.rv3;

    const uint64_t q_row_va = pc.q_va + uint64_t(tok) * uint64_t(pc.q_nb1) + uint64_t(h_q) * uint64_t(pc.q_nb2) + uint64_t(b) * uint64_t(pc.q_nb3);
    vec4 q0 = BufV4R(q_row_va).v[lane * 2u + 0u] * pc.scale;
    vec4 q1 = BufV4R(q_row_va).v[lane * 2u + 1u] * pc.scale;
    const uint64_t k_head_va = pc.k_va + uint64_t(h_kv) * uint64_t(pc.k_nb2) + uint64_t(bk) * uint64_t(pc.k_nb3);
    const uint64_t v_head_va = pc.v_va + uint64_t(h_kv) * uint64_t(pc.v_nb2) + uint64_t(bv) * uint64_t(pc.v_nb3);

    uint64_t m_row_va = 0ul;
    if (pc.mask_va != 0ul) {
        m_row_va = pc.mask_va + uint64_t(tok) * uint64_t(pc.m_nb1)
                 + uint64_t(h_q % pc.mask_ne2) * uint64_t(pc.m_nb2)
                 + uint64_t(b   % pc.mask_ne3) * uint64_t(pc.m_nb3);
    }
    float slope = 1.0f;
    if (pc.max_bias > 0.0f) {
        slope = (h_q < pc.n_head_log2) ? pow(pc.m0, float(h_q + 1u)) : pow(pc.m1, float(2u * (h_q - pc.n_head_log2) + 1u));
    }

    const uint kv_per_split = ((pc.n_kv + pc.n_splits - 1u) / pc.n_splits + 31u) & ~31u;
    const uint kv_beg = min(split * kv_per_split, pc.n_kv);
    const uint kv_end = min(kv_beg + kv_per_split, pc.n_kv);

    float m_i = uintBitsToFloat(0xFF800000u);
    float l_i = 0.0f;
    vec4 acc0 = vec4(0.0f);
    vec4 acc1 = vec4(0.0f);
    if (pc.n_splits == 1u && pc.sinks_va != 0ul) {
        const uint sink_idx = (pc.sinks_per_tok != 0u) ? (tb * pc.n_head_q + h_q) : h_q;
        m_i = BufF32R(pc.sinks_va).v[sink_idx];
        l_i = 1.0f;
    }

    for (uint kv_base = kv_beg; kv_base < kv_end; kv_base += 32u) {
        const uint kv_probe = kv_base + lane;
        float m_probe = 0.0f;
        bool is_active = (kv_probe < kv_end);
        if (is_active && m_row_va != 0ul) {
            m_probe = read_mask_elem(m_row_va, kv_probe);
            if (isinf(m_probe) && m_probe < 0.0f) is_active = false;
        }
        uint mask_bits = subgroupBallot(is_active).x;
        if (mask_bits == 0u) continue;
        while (mask_bits != 0u) {
            const uint off = uint(findLSB(mask_bits));
            mask_bits &= mask_bits - 1u;
            const uint kv = kv_base + off;
            vec4 k0, k1;
            load_k_row(k_head_va + uint64_t(kv) * uint64_t(pc.k_nb1), lane, k0, k1);
            float score = subgroupAdd(dot(q0, k0) + dot(q1, k1));
            if (pc.logit_softcap != 0.0f) score = pc.logit_softcap * tanh(score / pc.logit_softcap);
            if (m_row_va != 0ul) {
                float mv = subgroupShuffle(m_probe, off);
                if (pc.max_bias > 0.0f) mv *= slope;
                score += mv;
            }
            if (score > -1e30f) {
                const float m_new = max(m_i, score);
                const float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                const float p     = exp(score - m_new);
                vec4 v0, v1;
                load_v_row(v_head_va + uint64_t(kv) * uint64_t(pc.v_nb1), lane, v0, v1);
                acc0 = acc0 * alpha + v0 * p;
                acc1 = acc1 * alpha + v1 * p;
                l_i  = l_i  * alpha + p;
                m_i  = m_new;
            }
        }
    }

    if (pc.n_splits == 1u) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        store_final_out(b, tok, h_q, lane, acc0 * inv_l, acc1 * inv_l);
    } else {
        const uint slot = (tb * pc.n_head_q + h_q) * pc.n_splits + split;
        const uint64_t p_va = pc.partial_va + uint64_t(slot) * uint64_t(PARTIAL_STRIDE) * 4ul;
        BufV4RW(p_va).v[lane * 2u + 0u] = acc0;
        BufV4RW(p_va).v[lane * 2u + 1u] = acc1;
        if (lane == 0u) {
            BufF32RW(p_va).v[256u] = m_i;
            BufF32RW(p_va).v[257u] = l_i;
        }
    }
#else
    const uint h_q = gl_WorkGroupID.x;
    const uint tb  = gl_WorkGroupID.y;
    if (h_q >= pc.n_head_q || tb >= pc.n_tokens * pc.n_batches) return;
    const uint tok = tb % pc.n_tokens;
    const uint b   = tb / pc.n_tokens;

    float m_max = uintBitsToFloat(0xFF800000u);
    if (pc.sinks_va != 0ul) {
        const uint sink_idx = (pc.sinks_per_tok != 0u) ? (tb * pc.n_head_q + h_q) : h_q;
        m_max = BufF32R(pc.sinks_va).v[sink_idx];
    }
    const uint base_slot = (tb * pc.n_head_q + h_q) * pc.n_splits;
    for (uint s = 0u; s < pc.n_splits; ++s) {
        const uint64_t p_va = pc.partial_va + uint64_t(base_slot + s) * uint64_t(PARTIAL_STRIDE) * 4ul;
        const float ms = BufF32R(p_va).v[256u];
        const float ls = BufF32R(p_va).v[257u];
        if (ls > 0.0f) m_max = max(m_max, ms);
    }
    float l_sum = 0.0f;
    if (pc.sinks_va != 0ul) {
        const uint sink_idx = (pc.sinks_per_tok != 0u) ? (tb * pc.n_head_q + h_q) : h_q;
        l_sum = exp(BufF32R(pc.sinks_va).v[sink_idx] - m_max);
    }
    vec4 acc0 = vec4(0.0f);
    vec4 acc1 = vec4(0.0f);
    for (uint s = 0u; s < pc.n_splits; ++s) {
        const uint64_t p_va = pc.partial_va + uint64_t(base_slot + s) * uint64_t(PARTIAL_STRIDE) * 4ul;
        const float ms = BufF32R(p_va).v[256u];
        const float ls = BufF32R(p_va).v[257u];
        if (ls > 0.0f) {
            const float w = exp(ms - m_max);
            acc0 += BufV4R(p_va).v[lane * 2u + 0u] * w;
            acc1 += BufV4R(p_va).v[lane * 2u + 1u] * w;
            l_sum += ls * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    store_final_out(b, tok, h_q, lane, acc0 * inv_l, acc1 * inv_l);
#endif
}
)GLSL";

struct agx_push_fa_d256 {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t mask_va;
    uint64_t sinks_va;
    uint64_t partial_va;
    uint64_t out_va;
    uint32_t n_tokens;
    uint32_t n_kv;
    uint32_t n_head_q;
    uint32_t n_head_kv;
    uint32_t n_batches;
    uint32_t n_splits;
    uint32_t rk3;
    uint32_t rv3;
    uint32_t mask_ne2;
    uint32_t mask_ne3;
    uint32_t mask_is_f32;
    uint32_t sinks_per_tok;
    uint32_t q_nb1, q_nb2, q_nb3;
    uint32_t k_nb1, k_nb2, k_nb3;
    uint32_t v_nb1, v_nb2, v_nb3;
    uint32_t m_nb1, m_nb2, m_nb3;
    uint32_t out_nb3;
    float    scale;
    float    max_bias;
    float    logit_softcap;
    float    m0;
    float    m1;
    uint32_t n_head_log2;
    uint32_t pad0;
};
static_assert(sizeof(agx_push_fa_d256) <= AGX_MAX_PUSH_BYTES, "agx_push_fa_d256 > 256B");

static bool d256_kv_type_code(enum ggml_type t, uint32_t * out) {
    if (t == GGML_TYPE_F16)  { *out = 0u; return true; }
    if (t == GGML_TYPE_Q8_0) { *out = 1u; return true; }
    if (t == GGML_TYPE_F32)  { *out = 2u; return true; }
    return false;
}

static const agx_kernel * get_d256_p1_kernel(agx_kv_hybrid_pool * pool, uint32_t kt, uint32_t vt) {
    if (kt >= 3u || vt >= 3u || !pool->compiler) return nullptr;
    if (!pool->k_d256_p1[kt][vt]) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("K_TYPE=" + std::to_string(kt));
        opts.defines.push_back("V_TYPE=" + std::to_string(vt));
        opts.push_constant_bytes = sizeof(agx_push_fa_d256);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        const std::string name = "agx_fa_d256_p1_k" + std::to_string(kt) + "_v" + std::to_string(vt);
        pool->k_d256_p1[kt][vt] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "agx_flash_attn_d256.comp", opts);
    }
    return pool->k_d256_p1[kt][vt];
}

static const agx_kernel * get_d256_p2_kernel(agx_kv_hybrid_pool * pool) {
    if (!pool->compiler) return nullptr;
    if (!pool->k_d256_p2) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=1");
        opts.push_constant_bytes = sizeof(agx_push_fa_d256);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        pool->k_d256_p2 = agx_compiler_compile_file(
            pool->compiler, "agx_fa_d256_p2", "agx_flash_attn_d256.comp", opts);
    }
    return pool->k_d256_p2;
}

static const agx_kernel * get_d256_epi_p1_kernel(agx_kv_hybrid_pool * pool, uint32_t kt, uint32_t vt) {
    if (kt >= 3u || vt >= 3u || !pool->compiler) return nullptr;
    if (!pool->k_d256_epi_p1[kt][vt]) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("K_TYPE=" + std::to_string(kt));
        opts.defines.push_back("V_TYPE=" + std::to_string(vt));
        opts.push_constant_bytes = sizeof(agx_push_fa_d256_epi);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        const std::string name = "agx_fa_d256_epi_p1_k" + std::to_string(kt) + "_v" + std::to_string(vt);
        pool->k_d256_epi_p1[kt][vt] = agx_compiler_compile_glsl(
            pool->compiler, name.c_str(), k_glsl_fa_d256_epi, opts);
    }
    return pool->k_d256_epi_p1[kt][vt];
}

static const agx_kernel * get_d256_epi_p2_kernel(agx_kv_hybrid_pool * pool) {
    if (!pool->compiler) return nullptr;
    if (!pool->k_d256_epi_p2) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=1");
        opts.push_constant_bytes = sizeof(agx_push_fa_d256_epi);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        pool->k_d256_epi_p2 = agx_compiler_compile_glsl(
            pool->compiler, "agx_fa_d256_epi_p2", k_glsl_fa_d256_epi, opts);
    }
    return pool->k_d256_epi_p2;
}

static const agx_kernel * get_d256_sparse_p1_kernel(agx_kv_hybrid_pool * pool, uint32_t kt, uint32_t vt, uint32_t out_f16) {
    if (kt >= 3u || vt >= 3u || out_f16 >= 2u || !pool->compiler) return nullptr;
    if (!pool->k_d256_sparse_p1[kt][vt][out_f16]) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("K_TYPE=" + std::to_string(kt));
        opts.defines.push_back("V_TYPE=" + std::to_string(vt));
        opts.defines.push_back("OUT_F16=" + std::to_string(out_f16));
        opts.push_constant_bytes = sizeof(agx_push_fa_d256_sparse);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        const std::string name = "agx_fa_d256_sp_v2_p1_k" + std::to_string(kt)
                               + "_v" + std::to_string(vt) + "_o" + std::to_string(out_f16);
        pool->k_d256_sparse_p1[kt][vt][out_f16] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fa_d256_sparse_mma.comp", opts);
    }
    return pool->k_d256_sparse_p1[kt][vt][out_f16];
}

static const agx_kernel * get_d256_sparse_p2_kernel(agx_kv_hybrid_pool * pool, uint32_t out_f16) {
    if (out_f16 >= 2u || !pool->compiler) return nullptr;
    if (!pool->k_d256_sparse_p2[out_f16]) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=1");
        opts.defines.push_back("OUT_F16=" + std::to_string(out_f16));
        opts.push_constant_bytes = sizeof(agx_push_fa_d256_sparse);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        const std::string name = "agx_fa_d256_sp_v2_p2_o" + std::to_string(out_f16);
        pool->k_d256_sparse_p2[out_f16] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fa_d256_sparse_mma.comp", opts);
    }
    return pool->k_d256_sparse_p2[out_f16];
}

static const agx_kernel * get_gen_mma_kernel(agx_kv_hybrid_pool * pool, uint32_t d_tiles, uint32_t k_is_f32, uint32_t v_is_f32) {
    if (d_tiles == 0u || d_tiles > 16u || k_is_f32 >= 2u || v_is_f32 >= 2u || !pool->compiler) {
        return nullptr;
    }
    const agx_kernel *& slot = pool->k_gen_mma[d_tiles - 1u][k_is_f32][v_is_f32];
    if (!slot) {
        agx_compile_opts opts;
        opts.defines.push_back("D_TILES=" + std::to_string(d_tiles));
        opts.defines.push_back("K_TYPE=" + std::to_string(k_is_f32 ? 2u : 0u));
        opts.defines.push_back("V_TYPE=" + std::to_string(v_is_f32 ? 2u : 0u));
        opts.push_constant_bytes = sizeof(agx_push_fa_gen_mma);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = false;
        const std::string name = "agx_fa_gen_mma_dt" + std::to_string(d_tiles)
                               + "_k" + std::to_string(k_is_f32) + "_v" + std::to_string(v_is_f32);
        slot = agx_compiler_compile_file(pool->compiler, name.c_str(), "agx_flash_attn_gen_mma.comp", opts);
    }
    return slot;
}

static const agx_kernel * get_swa_kernel(agx_kv_hybrid_pool * pool, agx_kv_dtype dt) {
    const uint32_t idx = static_cast<uint32_t>(dt);
    if (idx >= 3u) {
        return nullptr;
    }
    if (!pool->k_swa_attn[idx] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("KV_DTYPE=" + std::to_string(idx));
        opts.defines.push_back("N_SG=4");
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "fused_swa_ring_attn_dt" + std::to_string(idx);
        pool->k_swa_attn[idx] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_swa_ring_attn.comp", opts);
    }
    return pool->k_swa_attn[idx];
}

static const agx_kernel * get_full_phase1_kernel(agx_kv_hybrid_pool * pool,
                                                 uint32_t             head_dim,
                                                 agx_kv_dtype         k_dt,
                                                 agx_kv_dtype         v_dt) {
    const uint32_t hs = (head_dim == 64u) ? 1u : (head_dim == 128u ? 0u : 2u);
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (hs >= 2u || ik >= 5u || iv >= 5u) {
        return nullptr;
    }
    if (!pool->k_full_phase1[hs][ik][iv] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("HEAD_DIM=" + std::to_string(head_dim));
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.defines.push_back("N_SG=4");
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "fused_full_flash_decode_p1w10c_s132_d" + std::to_string(head_dim)
                               + "_k" + std::to_string(ik) + "_v" + std::to_string(iv);
        pool->k_full_phase1[hs][ik][iv] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_full_phase1[hs][ik][iv];
}

static const agx_kernel * get_full_phase1_gqa3_kernel(agx_kv_hybrid_pool * pool,
                                                      agx_kv_dtype         k_dt,
                                                      agx_kv_dtype         v_dt) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (ik >= 5u || iv >= 5u) {
        return nullptr;
    }
    if (!pool->k_full_phase1_gqa3[ik][iv] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("GQA_GRP=3");
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.defines.push_back("N_SG=4");
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "fused_full_flash_decode_p1w10g3_s132_d128_k" + std::to_string(ik)
                               + "_v" + std::to_string(iv);
        pool->k_full_phase1_gqa3[ik][iv] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_full_phase1_gqa3[ik][iv];
}

// Wave 44 FA A/B env toggle (`GGML_AGX_W44_FA`, default 0x1F):
//   bit  0   : 0x01 = specialized lean ActSG=32 SWA (M1_SPEC=1) & Global (M1_SPEC=2) TK=6 kernels [default ON]
//   bit  1   : 0x02 = single-buffered TK=6 (3.14 KB -> 10 WGs/core = 30 SGs/core!) vs 0 = DB TK=6 [default ON]
//   bit  2   : 0x04 = short-ctx (n_kv <= 256) 1-dispatch fused atomic P2 (d0 +0.86 t/s win!) [default ON]
//   bits 3..4: splits profile:
//              0x00 = legacy (10/15/20/25/30/40/60/80/100)
//              0x08 = ActSG=32 wave-matched (5/10/30/30/40/40/45/60/80)
//              0x10 = compact (5/10/20/25/30/35/40/60/80)
//              0x18 = high-occ 10-WG/core (10/15/40/40/45/50/50/80/100) [default]
//   bit  5   : 0x20 = re-enable legacy inline SWA rel_bias (m1swa); 0 = use Wave 43 ActSG=32 swa_rel_mask [default OFF]
static uint32_t w44_fa_mode() {
    static const uint32_t mode = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W44_FA");
        if (!env || !*env) {
            return 0x1Fu;
        }
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mode;
}

// Wave 45 FA A/B env toggle (`GGML_AGX_W45_FA`, default 0x0F):
//   0x00     : exact Wave 44 baseline (A/B reference)
//   bit  0   : 0x01 = Wave 45 lean ActSG=32 M1_TK=6 (3-lane parallel SWA mask + 3x2 half-tile +
//                     split vec2 K/V unpack + deferred b_rt_va + 32-bit Q8_0 KV load + 2-pass FP2 @ d<=256) [default ON]
//   bit  1   : 0x02 = Wave 45 8-SG 2-pass parallel-subgroup-max p2wide_w45 (P2_WIDE=2, 0 exp() in 8-SG loop!) [default ON]
//   bits 2..3: W45 splits profile override:
//              0x00 = exact W44 high-occ (10/15/40/40/45/50/50/80/100, d16384=80)
//              0x04 = ActSG=32 wave-exact (10/15/50/50/50/60/80/100/120, d1024=50/d4096=50/d16384=100)
//              0x08 = d16384=100 only (10/15/40/40/45/50/50/100/120)
//              0x0C = Wave 45 optimal (10/15/40/40/60/60/80/120/120: d1024=40, d4096=60, d16384=120!) [default]
static uint32_t w45_fa_mode() {
    static const uint32_t mode = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W45_FA");
        if (!env || !*env) {
            return 0x0Fu;
        }
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mode;
}

// Wave 47 M=1 Crush bitmask (`GGML_AGX_W47_M1`, default 0x05):
//   bit 0 (0x01): server-context.cpp auto backend greedy sampling + tail-only UTF-8 / fast antiprompt
//   bit 2 (0x04): M=1 FA zero-overhead log2-space exp2 (M1_W47_EXP2=1, -9 fmuls/6 keys, 0 extra GPRs)
static uint32_t w47_m1_mode() {
    static const uint32_t mode = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W47_M1");
        if (!env || !*env) {
            return 0x05u;
        }
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mode;
}

static const agx_kernel * get_full_phase1_m1_tk4_kernel(agx_kv_hybrid_pool * pool,
                                                        agx_kv_dtype         k_dt,
                                                        agx_kv_dtype         v_dt,
                                                        uint32_t             spec = 0u,
                                                        bool                 fused_p2 = false) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (ik >= 5u || iv >= 5u || spec >= 3u) {
        return nullptr;
    }
    const agx_kernel *& slot = fused_p2
        ? pool->k_full_phase1_m1_fp2[spec][ik][iv]
        : pool->k_full_phase1_m1_tk4[spec][ik][iv];
    if (!slot && pool->compiler) {
        const uint32_t mode     = w44_fa_mode();
        const uint32_t w45_mode = w45_fa_mode();
        const uint32_t w45_lean = ((w45_mode & 1u) != 0u) ? 1u : 0u;
        const uint32_t w47_exp2 = (((w47_m1_mode() & 0x04u) != 0u) && (spec == 1u || spec == 2u)) ? 1u : 0u;
        const uint32_t m1_sb    = (((!fused_p2) || (w45_lean != 0u)) && ((mode & 2u) != 0u)) ? 1u : 0u;

        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("GQA_GRP=3");
        opts.defines.push_back("M1_TK4=1");
        opts.defines.push_back("M1_TK=6");
        opts.defines.push_back("M1_SB=" + std::to_string(m1_sb));
        opts.defines.push_back("M1_SPEC=" + std::to_string(spec));
        opts.defines.push_back("M1_W45_LEAN=" + std::to_string(w45_lean));
        opts.defines.push_back("M1_W47_EXP2=" + std::to_string(w47_exp2));
        opts.defines.push_back("M1_FUSED_P2=" + std::to_string(fused_p2 ? 1u : 0u));
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string stag = (spec == 1u) ? "_swam" : ((spec == 2u) ? "_glbs" : "");
        const std::string ltag = std::string(w45_lean ? "_w45v2" : "") + (w47_exp2 ? "_e2" : "");
        const std::string name = std::string("fused_full_flash_decode_m1tk6")
                               + (m1_sb ? "sb" : "db") + stag + ltag + (fused_p2 ? "_fp2" : "_s132")
                               + "_d128_k" + std::to_string(ik) + "_v" + std::to_string(iv);
        slot = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return slot;
}

static const agx_kernel * get_full_phase1_m1_swa_kernel(agx_kv_hybrid_pool * pool,
                                                        agx_kv_dtype         k_dt,
                                                        agx_kv_dtype         v_dt) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (ik >= 5u || iv >= 5u) {
        return nullptr;
    }
    if (!pool->k_full_phase1_m1_swa[ik][iv] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=0");
        opts.defines.push_back("GQA_GRP=3");
        opts.defines.push_back("M1_TK4=1");
        opts.defines.push_back("M1_TK=6");
        opts.defines.push_back("M1_SB=0");
        opts.defines.push_back("M1_FUSED_P2=0");
        opts.defines.push_back("INLINE_SWA_RB=1");
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "fused_full_flash_decode_m1swa_s132_d128_k" + std::to_string(ik)
                               + "_v" + std::to_string(iv);
        pool->k_full_phase1_m1_swa[ik][iv] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_full_phase1_m1_swa[ik][iv];
}

static const agx_kernel * get_full_phase2_kernel(agx_kv_hybrid_pool * pool, uint32_t head_dim) {
    const uint32_t hs = (head_dim == 64u) ? 1u : (head_dim == 128u ? 0u : 2u);
    if (hs >= 2u) {
        return nullptr;
    }
    if (!pool->k_full_phase2[hs] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=1");
        opts.defines.push_back("HEAD_DIM=" + std::to_string(head_dim));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "fused_full_flash_decode_p2w44v4_s132_d" + std::to_string(head_dim);
        pool->k_full_phase2[hs] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_full_phase2[hs];
}

static const agx_kernel * get_full_phase2_wide_kernel(agx_kv_hybrid_pool * pool, uint32_t head_dim) {
    const uint32_t hs = (head_dim == 64u) ? 1u : (head_dim == 128u ? 0u : 2u);
    if (hs >= 2u) {
        return nullptr;
    }
    if (!pool->k_full_phase2_wide[hs] && pool->compiler) {
        const bool w45_p2 = ((w45_fa_mode() & 2u) != 0u);
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=1");
        opts.defines.push_back(w45_p2 ? "P2_WIDE=2" : "P2_WIDE=1");
        opts.defines.push_back("HEAD_DIM=" + std::to_string(head_dim));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = std::string(w45_p2
            ? "fused_full_flash_decode_p2wide_w45_s132_d"
            : "fused_full_flash_decode_p2wide_w44v4_s132_d") + std::to_string(head_dim);
        pool->k_full_phase2_wide[hs] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_full_phase2_wide[hs];
}

static uint32_t w49_ppfa_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W49_PPFA");
        if (!env || !*env) return 0x03u; // 0x01=lean 1-pass FP16 RelBias + hoist Rcur + q_seq, 0x02=log2 exp2
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mask;
}

static const agx_kernel * get_full_prefill_kernel(agx_kv_hybrid_pool * pool,
                                                  agx_kv_dtype         k_dt,
                                                  agx_kv_dtype         v_dt,
                                                  uint32_t             pf_br,
                                                  bool                 inline_rel = false) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (ik >= 5u || iv >= 5u || (pf_br != 16u && pf_br != 32u)) {
        return nullptr;
    }
    const bool use_inl = (pf_br == 32u) && inline_rel;
    const agx_kernel *& slot = use_inl
        ? pool->k_full_prefill_br32_inl[ik][iv]
        : ((pf_br == 32u) ? pool->k_full_prefill_br32[ik][iv] : pool->k_full_prefill[ik][iv]);
    if (!slot && pool->compiler) {
        const uint32_t w49_m = use_inl ? w49_ppfa_mask() : 0u;
        const bool w49_1p    = (w49_m & 0x01u) != 0u;
        const bool w49_log2  = (w49_m & 0x02u) != 0u && w49_1p;
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=3");
        opts.defines.push_back("PF_BR=" + std::to_string(pf_br));
        if (use_inl) {
            opts.defines.push_back("INLINE_REL_MODE=1");
            if (w49_1p)   opts.defines.push_back("W49_PPFA_MODE=1");
            if (w49_log2) opts.defines.push_back("W49_PPFA_LOG2=1");
        }
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.defines.push_back("N_SG=8");
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string w49_tag = use_inl
            ? (w49_1p ? (w49_log2 ? "_inl_w49v2l" : "_inl_w49v2") : "_inl")
            : "";
        const std::string name = "fused_full_flash_prefill_w12_br" + std::to_string(pf_br)
                               + w49_tag
                               + "_d128_k" + std::to_string(ik) + "_v" + std::to_string(iv);
        slot = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return slot;
}

// Wave 51 M=2..8 Long-Context FlashAttention bitmask (`GGML_AGX_W51_FAM48`, default 0x0B):
//   0x00     : exact 95d230f85 baseline (legacy PASS_MODE=4 BR=16/24 + legacy splits)
//   bit  0   : 0x01 = Wave 51 lean specialized PASS_MODE=4 (unified aliased sh4_sp -> ActSG=32 @ BR=8/16,
//                     packed 32-bit sh4_q, PF4_SPEC=1/2 SWA/Global, hoisted div/mod/mva, 0 dynamic arrays) [default ON]
//   bit  1   : 0x02 = Log2-space exp2 (PF4_LOG2=1) on PF4_SPEC=1/2 [default ON]
//   bits 2..3: High-occupancy Split-K schedule override:
//              0x00 = legacy (5/10/15-20/30 @ 512/2k/8k/32k)
//              0x04 = balanced (8/16/16/40/40/60/60 @ 512/1k/2k/4k/8k/16k/32k)
//              0x08 = Wave 51 optimal (8/16/32/40/40/60/80 @ 512/1k/2k/4k/8k/16k/32k) [default]
//              0x0C = ultra-split (8/16/32/40/40/80/120 @ 512/1k/2k/4k/8k/16k/32k)
static uint32_t w51_fam48_mode() {
    static const uint32_t mode = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W51_FAM48");
        if (!env || !*env) {
            return 0x0Bu;
        }
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mode;
}

static const agx_kernel * get_full_prefill_m8_kernel(agx_kv_hybrid_pool * pool,
                                                     agx_kv_dtype         k_dt,
                                                     agx_kv_dtype         v_dt,
                                                     uint32_t             pf4_br = 16u) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    if (ik >= 5u || iv >= 5u) {
        return nullptr;
    }
    const bool is_br24 = (pf4_br == 24u);
    const agx_kernel *& slot = is_br24 ? pool->k_full_prefill_m8_br24[ik][iv]
                                       : pool->k_full_prefill_m8[ik][iv];
    if (!slot && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=4");
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        if (is_br24) {
            opts.defines.push_back("PF4_BR=24");
        }
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = std::string(is_br24 ? "fused_full_flash_m8w40br24_s132_d128_k"
                                                     : "fused_full_flash_m8w10g_s132_d128_k")
                               + std::to_string(ik) + "_v" + std::to_string(iv);
        slot = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return slot;
}

static const agx_kernel * get_full_prefill_m8_w51_kernel(agx_kv_hybrid_pool * pool,
                                                         agx_kv_dtype         k_dt,
                                                         agx_kv_dtype         v_dt,
                                                         uint32_t             pf4_br,
                                                         uint32_t             spec,
                                                         uint32_t             gqa_ratio = 3u) {
    const uint32_t ik = static_cast<uint32_t>(k_dt);
    const uint32_t iv = static_cast<uint32_t>(v_dt);
    const uint32_t br_slot = (pf4_br == 8u) ? 0u : ((pf4_br == 24u) ? 2u : 1u);
    const uint32_t g3_slot = (gqa_ratio == 3u) ? 1u : 0u;
    if (ik >= 5u || iv >= 5u || spec >= 3u) {
        return nullptr;
    }
    const agx_kernel *& slot = pool->k_full_prefill_m8_w51[g3_slot][br_slot][spec][ik][iv];
    if (!slot && pool->compiler) {
        const uint32_t w51_m   = w51_fam48_mode();
        const uint32_t use_l2  = (((w51_m & 0x02u) != 0u) && (spec == 1u || spec == 2u)) ? 1u : 0u;
        const uint32_t eff_br  = (br_slot == 0u) ? 8u : ((br_slot == 2u) ? 24u : 16u);
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=4");
        opts.defines.push_back("PF4_W51=1");
        opts.defines.push_back("PF4_BR=" + std::to_string(eff_br));
        opts.defines.push_back("PF4_SPEC=" + std::to_string(spec));
        opts.defines.push_back("PF4_LOG2=" + std::to_string(use_l2));
        if (g3_slot != 0u) {
            opts.defines.push_back("PF4_GQA=3");
        }
        opts.defines.push_back("HEAD_DIM=128");
        opts.defines.push_back("KV_DTYPE_K=" + std::to_string(ik));
        opts.defines.push_back("KV_DTYPE_V=" + std::to_string(iv));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string stag = (spec == 1u) ? "_swam" : ((spec == 2u) ? "_glbs" : "_gen");
        const std::string gtag = g3_slot ? "_g3" : "";
        const std::string ltag = use_l2 ? "_e2" : "";
        const std::string name = "fused_full_flash_m8w51v2_br" + std::to_string(eff_br)
                               + stag + gtag + ltag + "_s132_d128_k" + std::to_string(ik)
                               + "_v" + std::to_string(iv);
        slot = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return slot;
}

uint32_t agx_kv_hybrid_prefill_br_for_tokens(uint32_t n_tokens) {
    return (n_tokens >= 256u) ? 32u : 16u;
}

bool agx_kv_hybrid_precompile_ext_dtype(agx_kv_hybrid_pool * pool,
                                        uint32_t             head_dim,
                                        agx_kv_dtype         k_dt,
                                        agx_kv_dtype         v_dt) {
    if (!pool || !pool->compiler || (head_dim != 64u && head_dim != 128u)) {
        return false;
    }
    bool ok = true;
    ok &= (get_full_phase1_kernel(pool, head_dim, k_dt, v_dt) != nullptr);
    ok &= (get_full_phase2_kernel(pool, head_dim) != nullptr);
    ok &= (get_full_phase2_wide_kernel(pool, head_dim) != nullptr);
    if (head_dim == 128u) {
        ok &= (get_full_phase1_gqa3_kernel(pool, k_dt, v_dt) != nullptr);
        ok &= (get_full_phase1_m1_tk4_kernel(pool, k_dt, v_dt) != nullptr);
        if (k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
            k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR) {
            ok &= (get_full_prefill_kernel(pool, k_dt, v_dt, 16u, false) != nullptr);
            ok &= (get_full_prefill_kernel(pool, k_dt, v_dt, 32u, false) != nullptr);
            ok &= (get_full_prefill_kernel(pool, k_dt, v_dt, 32u, true)  != nullptr);
            if ((w51_fam48_mode() & 0x01u) != 0u) {
                for (uint32_t br : { 8u, 16u, 24u }) {
                    ok &= (get_full_prefill_m8_w51_kernel(pool, k_dt, v_dt, br, 1u) != nullptr);
                    ok &= (get_full_prefill_m8_w51_kernel(pool, k_dt, v_dt, br, 2u) != nullptr);
                }
            } else {
                ok &= (get_full_prefill_m8_kernel(pool, k_dt, v_dt, 16u) != nullptr);
                ok &= (get_full_prefill_m8_kernel(pool, k_dt, v_dt, 24u) != nullptr);
            }
        }
    }
    return ok;
}

static const agx_kernel * get_kv_append_kernel(agx_kv_hybrid_pool * pool, agx_kv_dtype dt) {
    const uint32_t idx = static_cast<uint32_t>(dt);
    if (idx >= 3u) {
        return nullptr;
    }
    if (!pool->k_kv_append[idx] && pool->compiler) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_MODE=2");
        opts.defines.push_back("KV_DTYPE=" + std::to_string(idx));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string name = "agx_kv_append_dt" + std::to_string(idx);
        pool->k_kv_append[idx] = agx_compiler_compile_file(
            pool->compiler, name.c_str(), "fused_full_flash_decode.comp", opts);
    }
    return pool->k_kv_append[idx];
}

static constexpr size_t AGX_SPLIT_CNT_RESERVE_B = 4096u; // [0, 4096): 32x 128B-isolated self-resetting atomic counters

static bool ensure_split_partial_bo(agx_kv_hybrid_pool * pool, uint32_t n_tokens, uint32_t n_head_q, uint32_t n_splits) {
    // Reserve 4 KiB at offset 0 for self-resetting atomic counters (M1_FUSED_P2);
    // each (tok, h_q, split) stores up to 132 floats (33 vec4s = 128 O + m + l + 2 pad).
    const size_t needed = AGX_SPLIT_CNT_RESERVE_B +
                          static_cast<size_t>(n_tokens) * n_head_q * n_splits * 132u * sizeof(float);
    if (needed <= pool->split_partial_cap_bytes && pool->split_partial_bo) {
        return true;
    }
    if (pool->split_partial_bo) {
        agx_drm_sync_all(pool->dev);
        agx_bo_free(pool->dev, pool->split_partial_bo);
        pool->split_partial_bo = nullptr;
        pool->split_partial_cap_bytes = 0;
    }
    const size_t alloc_bytes = agx_align_up(std::max<size_t>(needed, 1024u * 1024u), AGX_PAGE_SIZE);
    pool->split_partial_bo = agx_bo_alloc(
        pool->dev, alloc_bytes, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO, "kv-splitk-partial");
    if (!pool->split_partial_bo) {
        return false;
    }
    pool->split_partial_cap_bytes = alloc_bytes;
    return true;
}

agx_kv_hybrid_pool * agx_kv_hybrid_create(agx_drm_device *            dev,
                                          agx_compiler *              compiler,
                                          const agx_kv_hybrid_config & cfg) {
    if (!dev || cfg.n_slots == 0 || cfg.n_slots > AGX_KV_MAX_SLOTS ||
        (cfg.swa_window & (cfg.swa_window - 1u)) != 0u || cfg.swa_window == 0u) {
        AGX_LOG_ERROR("agx_kv_hybrid_create: invalid config (slots=%u, swa_window=%u)",
                      cfg.n_slots, cfg.swa_window);
        return nullptr;
    }

    auto * pool = new agx_kv_hybrid_pool();
    pool->dev      = dev;
    pool->compiler = compiler;
    pool->cfg      = cfg;

    if (cfg.use_inkling2_default_pattern) {
        agx_kv_hybrid_fill_inkling2_pattern(pool->slot_is_full, cfg.n_slots);
    } else {
        std::memcpy(pool->slot_is_full, cfg.slot_is_full, sizeof(pool->slot_is_full));
    }

    for (uint32_t s = 0; s < cfg.n_slots; ++s) {
        if (pool->slot_is_full[s]) {
            pool->slot_pool_idx[s] = pool->n_full_slots++;
        } else {
            pool->slot_pool_idx[s] = pool->n_swa_slots++;
        }
    }

    // 1. SWA-1024 Ring Pool layout & SLC-pinned allocation
    const size_t swa_data_B  = static_cast<size_t>(cfg.swa_window) * cfg.n_head_kv *
                               kv_head_data_bytes(cfg.swa_dtype, cfg.head_dim);
    const size_t swa_scale_B = static_cast<size_t>(cfg.swa_window) * cfg.n_head_kv *
                               kv_head_scale_bytes(cfg.swa_dtype, cfg.head_dim);
    pool->swa_v_off_B       = agx_align_up(swa_data_B, AGX_CACHE_LINE_BYTES);
    pool->swa_ks_off_B      = agx_align_up(pool->swa_v_off_B + swa_data_B, AGX_CACHE_LINE_BYTES);
    pool->swa_vs_off_B      = agx_align_up(pool->swa_ks_off_B + swa_scale_B, AGX_CACHE_LINE_BYTES);
    pool->swa_slot_stride_B = agx_align_up(pool->swa_vs_off_B + swa_scale_B, AGX_CACHE_LINE_BYTES);

    if (pool->n_swa_slots > 0) {
        const size_t total_swa_B = pool->swa_slot_stride_B * pool->n_swa_slots;
        pool->swa_ring_bo = agx_bo_alloc(
            dev, total_swa_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO, "kv-swa-40ring");
        if (!pool->swa_ring_bo) {
            AGX_LOG_ERROR("agx_kv_hybrid_create: failed to allocate %.1f MiB SWA ring BO",
                          double(total_swa_B) / (1024.0 * 1024.0));
            agx_kv_hybrid_destroy(pool);
            return nullptr;
        }
        const size_t swa_pos_B = static_cast<size_t>(pool->n_swa_slots) * cfg.swa_window * sizeof(int32_t);
        pool->swa_pos_bo = agx_bo_alloc(
            dev, swa_pos_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "kv-swa-pos");
        if (!pool->swa_pos_bo) {
            agx_kv_hybrid_destroy(pool);
            return nullptr;
        }
    }

    // 2. Full-Attention 64-Token Paged Pool metadata (SLC-pinned page table + pos table)
    const uint32_t max_tok = std::min<uint32_t>(
        std::max<uint32_t>(cfg.max_full_tokens, AGX_KV_PAGE_TOKENS), AGX_KV_MAX_FULL_TOKENS);
    pool->full_max_pages = (max_tok + AGX_KV_PAGE_TOKENS - 1u) / AGX_KV_PAGE_TOKENS;

    const size_t pg_data_B  = static_cast<size_t>(AGX_KV_PAGE_TOKENS) * cfg.n_head_kv *
                              kv_head_data_bytes(cfg.full_dtype, cfg.head_dim);
    const size_t pg_scale_B = static_cast<size_t>(AGX_KV_PAGE_TOKENS) * cfg.n_head_kv *
                              kv_head_scale_bytes(cfg.full_dtype, cfg.head_dim);
    pool->page_v_off_B  = static_cast<uint32_t>(agx_align_up(pg_data_B, AGX_CACHE_LINE_BYTES));
    pool->page_ks_off_B = static_cast<uint32_t>(agx_align_up(pool->page_v_off_B + pg_data_B, AGX_CACHE_LINE_BYTES));
    pool->page_vs_off_B = static_cast<uint32_t>(agx_align_up(pool->page_ks_off_B + pg_scale_B, AGX_CACHE_LINE_BYTES));
    pool->page_bytes    = agx_align_up(pool->page_vs_off_B + pg_scale_B, AGX_CACHE_LINE_BYTES);

    if (pool->n_full_slots > 0) {
        const size_t pt_bytes = static_cast<size_t>(pool->n_full_slots) * pool->full_max_pages * sizeof(uint64_t);
        pool->page_table_bo = agx_bo_alloc(
            dev, pt_bytes, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO, "kv-full-pagetable");
        const size_t pos_bytes = static_cast<size_t>(pool->full_max_pages) * AGX_KV_PAGE_TOKENS * sizeof(int32_t);
        pool->full_pos_bo = agx_bo_alloc(
            dev, pos_bytes, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "kv-full-pos");
        if (!pool->page_table_bo || !pool->full_pos_bo) {
            agx_kv_hybrid_destroy(pool);
            return nullptr;
        }
    }

    agx_kv_hybrid_reset(pool, false);

    // Pre-allocate initial split-K scratch (~3.8 MiB SLC: covers M=5 Hq=24 64 splits & M=1 Hq=24 128 splits)
    ensure_split_partial_bo(pool, 5u, 24u, 64u);

    return pool;
}

void agx_kv_hybrid_destroy(agx_kv_hybrid_pool * pool) {
    if (!pool) {
        return;
    }
    if (pool->swa_ring_bo)      agx_bo_free(pool->dev, pool->swa_ring_bo);
    if (pool->swa_pos_bo)       agx_bo_free(pool->dev, pool->swa_pos_bo);
    if (pool->page_table_bo)    agx_bo_free(pool->dev, pool->page_table_bo);
    if (pool->full_pos_bo)      agx_bo_free(pool->dev, pool->full_pos_bo);
    if (pool->split_partial_bo) agx_bo_free(pool->dev, pool->split_partial_bo);
    for (agx_bo * chunk : pool->full_chunk_bos) {
        agx_bo_free(pool->dev, chunk);
    }
    delete pool;
}

void agx_kv_hybrid_reset(agx_kv_hybrid_pool * pool, bool release_pages) {
    if (!pool) {
        return;
    }
    if (pool->swa_pos_bo && pool->swa_pos_bo->cpu_ptr) {
        std::memset(pool->swa_pos_bo->cpu_ptr, 0xFF, pool->swa_pos_bo->size); // -1 = empty
    }
    if (pool->full_pos_bo && pool->full_pos_bo->cpu_ptr) {
        std::memset(pool->full_pos_bo->cpu_ptr, 0xFF, pool->full_pos_bo->size);
    }
    if (release_pages) {
        for (agx_bo * chunk : pool->full_chunk_bos) {
            agx_bo_free(pool->dev, chunk);
        }
        pool->full_chunk_bos.clear();
        pool->full_allocated_pages = 0;
        if (pool->page_table_bo && pool->page_table_bo->cpu_ptr) {
            std::memset(pool->page_table_bo->cpu_ptr, 0, pool->page_table_bo->size);
        }
    }
}

bool agx_kv_hybrid_ensure_full_capacity(agx_kv_hybrid_pool * pool, uint32_t required_tokens) {
    if (!pool || pool->n_full_slots == 0) {
        return true;
    }
    const uint32_t req_pages = (required_tokens + AGX_KV_PAGE_TOKENS - 1u) / AGX_KV_PAGE_TOKENS;
    if (req_pages <= pool->full_allocated_pages) {
        return true;
    }
    if (req_pages > pool->full_max_pages) {
        AGX_LOG_ERROR("agx_kv_hybrid_ensure_full_capacity: requested %u pages exceeds limit %u",
                      req_pages, pool->full_max_pages);
        return false;
    }

    const uint32_t chunk_pages = std::max<uint32_t>(pool->cfg.page_chunk_pages, 1u);
    auto * pt = static_cast<uint64_t *>(pool->page_table_bo->cpu_ptr);

    while (pool->full_allocated_pages < req_pages) {
        const uint32_t n_add = std::min<uint32_t>(chunk_pages, pool->full_max_pages - pool->full_allocated_pages);
        const size_t chunk_bytes = static_cast<size_t>(pool->n_full_slots) * n_add * pool->page_bytes;

        // Cold streaming BO: bypass SLC residency pin so 16 GiB full-attn KV doesn't evict hot working set!
        agx_bo * chunk_bo = agx_bo_alloc(
            pool->dev, chunk_bytes, AGX_BO_SLC_STREAM | AGX_BO_ZERO, "kv-full-page-chunk");
        if (!chunk_bo) {
            AGX_LOG_ERROR("agx_kv_hybrid_ensure_full_capacity: failed to allocate %.1f MiB full-KV chunk",
                          double(chunk_bytes) / (1024.0 * 1024.0));
            return false;
        }
        pool->full_chunk_bos.push_back(chunk_bo);

        const uint32_t base_pg = pool->full_allocated_pages;
        for (uint32_t s = 0; s < pool->n_full_slots; ++s) {
            for (uint32_t p = 0; p < n_add; ++p) {
                const size_t idx = (static_cast<size_t>(s) * n_add + p);
                pt[static_cast<size_t>(s) * pool->full_max_pages + (base_pg + p)] =
                    chunk_bo->gpu_va + idx * pool->page_bytes;
            }
        }
        pool->full_allocated_pages += n_add;
    }
    return true;
}

void agx_kv_hybrid_get_stats(const agx_kv_hybrid_pool * pool, agx_kv_hybrid_stats * out) {
    if (!pool || !out) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    out->n_swa_slots          = pool->n_swa_slots;
    out->n_full_slots         = pool->n_full_slots;
    out->swa_window           = pool->cfg.swa_window;
    out->full_allocated_pages = pool->full_allocated_pages;
    out->full_max_pages       = pool->full_max_pages;
    out->swa_ring_bytes       = pool->swa_ring_bo ? pool->swa_ring_bo->size : 0;
    out->full_pool_bytes      = static_cast<uint64_t>(pool->n_full_slots) *
                                pool->full_allocated_pages * pool->page_bytes;
    out->full_projected_1m_bytes = static_cast<uint64_t>(pool->n_full_slots) *
                                   AGX_KV_MAX_FULL_PAGES * pool->page_bytes;
    out->metadata_slc_bytes   = (pool->swa_pos_bo ? pool->swa_pos_bo->size : 0) +
                                (pool->page_table_bo ? pool->page_table_bo->size : 0) +
                                (pool->full_pos_bo ? pool->full_pos_bo->size : 0) +
                                (pool->split_partial_bo ? pool->split_partial_bo->size : 0);
}

bool agx_kv_hybrid_slot_is_full(const agx_kv_hybrid_pool * pool, uint32_t logical_slot) {
    return pool && logical_slot < pool->cfg.n_slots && pool->slot_is_full[logical_slot];
}

uint32_t agx_kv_hybrid_slot_pool_idx(const agx_kv_hybrid_pool * pool, uint32_t logical_slot) {
    return (pool && logical_slot < pool->cfg.n_slots) ? pool->slot_pool_idx[logical_slot] : 0u;
}

uint64_t agx_kv_hybrid_swa_slot_va(const agx_kv_hybrid_pool * pool, uint32_t logical_slot) {
    if (!pool || !pool->swa_ring_bo || logical_slot >= pool->cfg.n_slots || pool->slot_is_full[logical_slot]) {
        return 0;
    }
    return pool->swa_ring_bo->gpu_va + static_cast<uint64_t>(pool->slot_pool_idx[logical_slot]) * pool->swa_slot_stride_B;
}

uint64_t agx_kv_hybrid_swa_pos_va(const agx_kv_hybrid_pool * pool, uint32_t logical_slot) {
    if (!pool || !pool->swa_pos_bo || logical_slot >= pool->cfg.n_slots || pool->slot_is_full[logical_slot]) {
        return 0;
    }
    return pool->swa_pos_bo->gpu_va +
           static_cast<uint64_t>(pool->slot_pool_idx[logical_slot]) * pool->cfg.swa_window * sizeof(int32_t);
}

uint64_t agx_kv_hybrid_full_page_table_va(const agx_kv_hybrid_pool * pool, uint32_t logical_slot) {
    if (!pool || !pool->page_table_bo || logical_slot >= pool->cfg.n_slots || !pool->slot_is_full[logical_slot]) {
        return 0;
    }
    return pool->page_table_bo->gpu_va +
           static_cast<uint64_t>(pool->slot_pool_idx[logical_slot]) * pool->full_max_pages * sizeof(uint64_t);
}

uint64_t agx_kv_hybrid_full_pos_va(const agx_kv_hybrid_pool * pool) {
    return (pool && pool->full_pos_bo) ? pool->full_pos_bo->gpu_va : 0;
}

// ============================================================================
// KV Append Dispatch
// ============================================================================

bool agx_kv_hybrid_append(agx_kv_hybrid_pool *     pool,
                          agx_cdm_stream *         stream,
                          const agx_kv_append_args & args,
                          agx_barrier_mode         post_barrier) {
    if (!pool || !stream || args.n_tokens == 0 || args.logical_slot >= pool->cfg.n_slots) {
        return false;
    }

    const bool is_full = pool->slot_is_full[args.logical_slot];
    const agx_kv_dtype dt = is_full ? pool->cfg.full_dtype : pool->cfg.swa_dtype;
    const agx_kernel * k = get_kv_append_kernel(pool, dt);
    if (!k) {
        return false;
    }

    if (is_full) {
        if (!agx_kv_hybrid_ensure_full_capacity(pool, args.kv_write_base + args.n_tokens)) {
            return false;
        }
    }

    agx_push_kv_append pa = {};
    pa.k_src_va      = args.k_new_va;
    pa.v_src_va      = args.v_new_va;
    pa.pos_src_va    = args.pos_va;
    pa.n_tokens      = args.n_tokens;
    pa.n_head_kv     = pool->cfg.n_head_kv;
    pa.kv_write_base = args.kv_write_base;
    pa.flags         = (is_full ? 1u : 0u) | (args.src_is_f16 ? 2u : 0u);

    if (is_full) {
        pa.dst_k_or_pt_va = agx_kv_hybrid_full_page_table_va(pool, args.logical_slot);
        pa.pos_dst_va     = agx_kv_hybrid_full_pos_va(pool);
        pa.page_v_off_B   = pool->page_v_off_B;
        pa.page_ks_off_B  = pool->page_ks_off_B;
        pa.page_vs_off_B  = pool->page_vs_off_B;
    } else {
        const uint64_t slot_va = agx_kv_hybrid_swa_slot_va(pool, args.logical_slot);
        pa.dst_k_or_pt_va = slot_va;
        pa.dst_v_va       = slot_va + pool->swa_v_off_B;
        pa.dst_ks_va      = slot_va + pool->swa_ks_off_B;
        pa.dst_vs_va      = slot_va + pool->swa_vs_off_B;
        pa.pos_dst_va     = agx_kv_hybrid_swa_pos_va(pool, args.logical_slot);
        pa.ring_mask      = pool->cfg.swa_window - 1u;
    }

    return agx_cdm_dispatch(stream, k, pool->cfg.n_head_kv, args.n_tokens, 1u,
                            &pa, sizeof(pa), post_barrier);
}

// ============================================================================
// SWA-1024 Ring Attention & Split-K Flash-Decoding Dispatchers
// ============================================================================

bool agx_kv_hybrid_dispatch_swa_attn(agx_kv_hybrid_pool *        pool,
                                     agx_cdm_stream *            stream,
                                     const agx_attn_stage_args & args,
                                     agx_barrier_mode            post_barrier) {
    if (!pool || !stream || args.n_tokens == 0 || args.n_head_q == 0 ||
        args.head_dim != 128u || args.logical_slot >= pool->cfg.n_slots ||
        pool->slot_is_full[args.logical_slot]) {
        return false;
    }

    const agx_kernel * k = get_swa_kernel(pool, pool->cfg.swa_dtype);
    if (!k) {
        return false;
    }

    const uint64_t slot_va = agx_kv_hybrid_swa_slot_va(pool, args.logical_slot);

    agx_push_swa_attn pc = {};
    pc.q_va         = args.q_va;
    pc.k_va         = slot_va;
    pc.v_va         = slot_va + pool->swa_v_off_B;
    pc.ks_va        = slot_va + pool->swa_ks_off_B;
    pc.vs_va        = slot_va + pool->swa_vs_off_B;
    pc.pos_ring_va  = agx_kv_hybrid_swa_pos_va(pool, args.logical_slot);
    pc.rel_table_va = args.rel_table_va;
    pc.sinks_va     = args.sinks_va;
    pc.q_gate_va    = args.q_gate_va;
    pc.pos_q_va     = args.pos_q_va;
    pc.out_va       = args.out_va;
    pc.n_tokens     = args.n_tokens;
    pc.swa_window   = pool->cfg.swa_window;
    pc.n_kv_scan    = std::min<uint32_t>(args.n_kv > 0 ? args.n_kv : pool->cfg.swa_window, pool->cfg.swa_window);
    pc.n_head_q     = args.n_head_q;
    pc.n_head_kv    = args.n_head_kv;
    pc.n_rel_extent = args.n_rel_extent;
    pc.pos_q_base   = args.pos_q_base;
    pc.flags        = args.flags | AGX_ATTN_FLAG_SWA_RING_KV;
    pc.kq_scale     = args.kq_scale;

    return agx_cdm_dispatch(stream, k, args.n_head_q, args.n_tokens, 1u,
                            &pc, sizeof(pc), post_barrier);
}

static uint32_t choose_flash_decode_splits(uint32_t n_kv, uint32_t n_head_q, uint32_t total_tokens) {
    if (n_kv <= 256u) {
        return 1u;
    }
    // Saturate all 40 M4 Max cores with 64-key aligned splits:
    // - When total WGs already >= 160 (e.g. Batch 8x @ 1k..8k -> 192 WGs), stay single-pass
    //   n_splits=1 (zero Phase-2 reduce, zero split_partial_bo, 16x fewer dispatches & barriers!).
    // - For Batch 4x (96 WGs), 2 splits -> 192 WGs avoids the 16-WG tail wave on 40 cores!
    // - For B=1, cap at 16 splits for <=32k (384 WGs @ Hq=24, 1024..2048 keys/split).
    const uint32_t max_by_kv = std::max<uint32_t>(1u, (n_kv + 63u) / 64u);
    const uint32_t base_wgs  = std::max<uint32_t>(1u, n_head_q * total_tokens);
    if (base_wgs >= 160u && n_kv <= 8192u) {
        return 1u;
    }
    const uint32_t want_splits = (base_wgs >= 160u) ? 1u : ((160u + base_wgs - 1u) / base_wgs);
    uint32_t splits;
    if (n_kv <= 8192u) {
        splits = (base_wgs >= 160u)
            ? 1u
            : std::min<uint32_t>(8u, std::max<uint32_t>(want_splits, (n_kv + 1023u) / 1024u));
    } else if (n_kv <= 32768u) {
        splits = (base_wgs >= 160u)
            ? std::min<uint32_t>(4u, (n_kv + 4095u) / 4096u)
            : std::min<uint32_t>(16u, std::max<uint32_t>(want_splits, (n_kv + 2047u) / 2048u));
    } else {
        splits = std::max<uint32_t>(16u, (n_kv + 2047u) / 2048u);
    }
    splits = std::min<uint32_t>(splits, max_by_kv);
    splits = std::min<uint32_t>(splits, AGX_KV_MAX_SPLITS);
    return std::max<uint32_t>(1u, splits);
}

static uint32_t choose_pf4_br(uint32_t gqa, uint32_t n_tok_v) {
    const uint32_t n_q = gqa * n_tok_v;
    if (((w51_fam48_mode() & 0x01u) != 0u) && n_q <= 8u && gqa <= 8u) {
        return 8u;
    }
    return (n_q > 16u && n_q <= 24u) ? 24u : 16u;
}

static uint32_t compute_pf4_splits(uint32_t n_kv_v, uint32_t n_hq_v, uint32_t n_hkv_v, uint32_t n_tok_v, uint32_t pf4_br = 16u) {
    if (n_kv_v < 128u) {
        return 1u;
    }
    const uint32_t gqa       = (n_hkv_v > 0u) ? std::max<uint32_t>(1u, n_hq_v / n_hkv_v) : 1u;
    const uint32_t m_wg      = std::max<uint32_t>(1u, pf4_br / gqa);
    const uint32_t gy        = (n_tok_v + m_wg - 1u) / m_wg;
    const uint32_t base_wgs  = std::max<uint32_t>(1u, n_hkv_v * gy);
    const uint32_t max_by_kv = std::max<uint32_t>(1u, (n_kv_v + 63u) / 64u);
    const uint32_t w51_sp    = (w51_fam48_mode() >> 2u) & 3u;
    uint32_t target_wgs = 40u;
    if (w51_sp == 1u) {
        // Wave 51 moderate wave-exact: 40 splits @ 32k (320 WGs = 4 full waves @ BR=24, 2 @ BR=16)
        if      (n_kv_v <= 512u)   target_wgs =  64u; //  8 splits @ Hkv=8
        else if (n_kv_v <= 1088u)  target_wgs = 128u; // 16 splits @ Hkv=8 (exact 1 tile/split)
        else if (n_kv_v <= 2048u)  target_wgs = 128u; // 16 splits @ Hkv=8 (exact 2 tiles/split)
        else if (n_kv_v <= 8192u)  target_wgs = 160u; // 20 splits @ Hkv=8 (4 WGs/core exact)
        else if (n_kv_v <= 16384u) target_wgs = 240u; // 30 splits @ Hkv=8 (6 WGs/core exact)
        else                       target_wgs = 320u; // 40 splits @ Hkv=8 (8 WGs/core exact)
    } else if (w51_sp == 2u) {
        // Wave 51 optimal per-BR (default): BR=8/16 (32 ActSG) high-occ, BR=24 (16 ActSG) lean-P2!
        if (pf4_br == 24u) {
            if      (n_kv_v <= 512u)   target_wgs =  64u; //  8 splits @ Hkv=8
            else if (n_kv_v <= 1088u)  target_wgs = 128u; // 16 splits @ Hkv=8
            else if (n_kv_v <= 2048u)  target_wgs = 128u; // 16 splits @ Hkv=8
            else if (n_kv_v <= 8192u)  target_wgs = 160u; // 20 splits @ Hkv=8 (2 full waves)
            else if (n_kv_v <= 16384u) target_wgs = 240u; // 30 splits @ Hkv=8 (3 full waves)
            else                       target_wgs = 320u; // 40 splits @ Hkv=8 (4 full waves)
        } else {
            if      (n_kv_v <= 512u)   target_wgs =  64u; //  8 splits @ Hkv=8
            else if (n_kv_v <= 1088u)  target_wgs = 128u; // 16 splits @ Hkv=8
            else if (n_kv_v <= 2048u)  target_wgs = 256u; // 32 splits @ Hkv=8
            else if (n_kv_v <= 8192u)  target_wgs = 320u; // 40 splits @ Hkv=8 (2 full waves)
            else if (n_kv_v <= 16384u) target_wgs = 480u; // 60 splits @ Hkv=8 (3 full waves)
            else                       target_wgs = 640u; // 80 splits @ Hkv=8 (4 full waves)
        }
    } else if (w51_sp == 3u) {
        // Wave 51 high-split for all BR (80 splits @ 32k)
        if      (n_kv_v <= 512u)   target_wgs =  64u; //  8 splits @ Hkv=8
        else if (n_kv_v <= 1088u)  target_wgs = 128u; // 16 splits @ Hkv=8
        else if (n_kv_v <= 2048u)  target_wgs = 256u; // 32 splits @ Hkv=8
        else if (n_kv_v <= 8192u)  target_wgs = 320u; // 40 splits @ Hkv=8
        else if (n_kv_v <= 16384u) target_wgs = 480u; // 60 splits @ Hkv=8
        else                       target_wgs = 640u; // 80 splits @ Hkv=8
    } else {
        // Legacy Wave 10/40 GQA-grouped 8-SG PASS_MODE=4:
        //   BR=16: 3 WGs/core = 120 concurrent WGs on 40 cores
        //   BR=24: 2 WGs/core =  80 concurrent WGs on 40 cores (1x KV read for M=6..8!)
        // Target exact multiples of 40 cores -> ZERO tail wave!
        if (n_kv_v <= 512u) {
            target_wgs = 40u;
        } else if (n_kv_v <= 2048u) {
            target_wgs = 80u;
        } else if (n_kv_v <= 8192u) {
            target_wgs = (pf4_br == 24u) ? 160u : 120u;
        } else if (n_kv_v <= 32768u) {
            target_wgs = 240u; // 2.0 (BR=16) / 3.0 (BR=24) full waves (30 splits @ Hkv=8)
        } else {
            target_wgs = (pf4_br == 24u) ? 320u : 360u;
        }
    }
    uint32_t sp = (base_wgs >= target_wgs) ? 1u : ((target_wgs + base_wgs - 1u) / base_wgs);
    sp = std::min<uint32_t>(sp, max_by_kv);
    sp = std::min<uint32_t>(sp, AGX_KV_MAX_SPLITS);
    return std::max<uint32_t>(1u, sp);
}

static bool dispatch_splitk_p1_p2(agx_kv_hybrid_pool * pool,
                                  agx_cdm_stream *     stream,
                                  const agx_kernel *   k_p1,
                                  uint32_t             gx_p1,
                                  uint32_t             gy_p1,
                                  uint32_t             p2_tot_tok,
                                  uint32_t             n_splits,
                                  uint32_t             n_head_q,
                                  uint32_t             head_dim,
                                  agx_push_full_attn & pc,
                                  agx_barrier_mode     post_barrier) {
    pc.n_splits = n_splits;
    if (n_splits == 1u) {
        pc.partial_va = 0ull;
        return agx_cdm_dispatch(stream, k_p1, gx_p1, gy_p1, 1u, &pc, sizeof(pc), post_barrier);
    }
    if (!ensure_split_partial_bo(pool, p2_tot_tok, n_head_q, n_splits)) {
        return false;
    }
    const agx_kernel * k_p2 = (n_splits >= 8u)
        ? get_full_phase2_wide_kernel(pool, head_dim)
        : get_full_phase2_kernel(pool, head_dim);
    if (!k_p2) {
        return false;
    }
    pc.partial_va = pool->split_partial_bo->gpu_va + AGX_SPLIT_CNT_RESERVE_B;
    if (!agx_cdm_dispatch(stream, k_p1, gx_p1, gy_p1, n_splits, &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }
    const agx_barrier_mode p2_bar = (post_barrier == AGX_BARRIER_NONE)
        ? AGX_BARRIER_STRONG_USC
        : post_barrier;
    return agx_cdm_dispatch(stream, k_p2, n_head_q, p2_tot_tok, 1u, &pc, sizeof(pc), p2_bar);
}

static bool m1_tk4_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_AGX_M1_TK4");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

bool agx_kv_hybrid_m1_tk4_enabled() {
    // Controls Wave 41 inline SWA rel_bias (agx-inkling2.cpp). Wave 44 defaults INLINE_RB=0
    // (Wave 43 ActSG=32 agx_w43_swa_rel_mask_m1 + specialized m1tk6 beats m1swa by -0.18 ms
    // across d1024..d16384); set GGML_AGX_W44_FA bit 5 (0x20) to opt back into inline m1swa.
    return m1_tk4_enabled() && ((w44_fa_mode() & 0x20u) != 0u);
}

static uint32_t choose_m1_tk4_splits(uint32_t n_kv, uint32_t n_head_kv) {
    // Target exact multiples of 40 cores on M4 Max (n_head_kv=8 -> multiples of 5 splits -> ZERO tail wave!)
    const uint32_t w45_sp  = (w45_fa_mode() >> 2u) & 3u;
    const uint32_t sp_prof = (w44_fa_mode() >> 3u) & 3u;
    uint32_t target_wgs = 80u;
    if (w45_sp == 1u) {
        // Wave 45 ActSG=32 wave-exact: 10 WGs/core (50 splits) @ d1024/d4096, 20 WGs/core (100 splits) @ d16384!
        if      (n_kv <= 256u)   target_wgs =  80u; //  10 splits
        else if (n_kv <= 512u)   target_wgs = 120u; //  15 splits
        else if (n_kv <= 1088u)  target_wgs = 400u; //  50 splits (10 WGs/core = 1.0 wave)
        else if (n_kv <= 2048u)  target_wgs = 400u; //  50 splits
        else if (n_kv <= 4096u)  target_wgs = 400u; //  50 splits (10 WGs/core = 1.0 wave)
        else if (n_kv <= 8192u)  target_wgs = 480u; //  60 splits (12 WGs/core)
        else if (n_kv <= 16384u) target_wgs = 640u; //  80 splits (16 WGs/core)
        else if (n_kv <= 32768u) target_wgs = 800u; // 100 splits (20 WGs/core = 2.0 waves!)
        else                     target_wgs = 960u; // 120 splits
    } else if (w45_sp == 2u) {
        // Wave 45 d16384=100 only (keeps d1024=40, d4096=50 identical to W44!)
        if      (n_kv <= 256u)   target_wgs =  80u; //  10 splits
        else if (n_kv <= 512u)   target_wgs = 120u; //  15 splits
        else if (n_kv <= 1088u)  target_wgs = 320u; //  40 splits
        else if (n_kv <= 2048u)  target_wgs = 320u; //  40 splits
        else if (n_kv <= 4096u)  target_wgs = 360u; //  45 splits
        else if (n_kv <= 8192u)  target_wgs = 400u; //  50 splits
        else if (n_kv <= 16384u) target_wgs = 400u; //  50 splits
        else if (n_kv <= 32768u) target_wgs = 800u; // 100 splits (20 WGs/core = 2.0 waves!)
        else                     target_wgs = 960u; // 120 splits
    } else if (w45_sp == 3u) {
        // Wave 45 optimal (d1024=40, d4096=60, d16384=120)
        if      (n_kv <= 256u)   target_wgs =  80u; //  10 splits
        else if (n_kv <= 512u)   target_wgs = 120u; //  15 splits
        else if (n_kv <= 1088u)  target_wgs = 320u; //  40 splits (exact 0x03 d1024 winner!)
        else if (n_kv <= 2048u)  target_wgs = 320u; //  40 splits
        else if (n_kv <= 4096u)  target_wgs = 480u; //  60 splits
        else if (n_kv <= 8192u)  target_wgs = 480u; //  60 splits (exact 0x0F d4096 winner!)
        else if (n_kv <= 16384u) target_wgs = 640u; //  80 splits
        else if (n_kv <= 32768u) target_wgs = 960u; // 120 splits (exact 0x0F d16384 winner!)
        else                     target_wgs = 960u; // 120 splits
    } else if (sp_prof == 1u) {
        // ActSG=32 Wave-Matched: 6/8/9 WGs/core @ d1024/d4096/d16384
        if      (n_kv <= 256u)   target_wgs =  40u; //  5 splits
        else if (n_kv <= 512u)   target_wgs =  80u; // 10 splits
        else if (n_kv <= 1088u)  target_wgs = 240u; // 30 splits
        else if (n_kv <= 2048u)  target_wgs = 240u; // 30 splits
        else if (n_kv <= 4096u)  target_wgs = 320u; // 40 splits
        else if (n_kv <= 8192u)  target_wgs = 320u; // 40 splits
        else if (n_kv <= 16384u) target_wgs = 360u; // 45 splits
        else if (n_kv <= 32768u) target_wgs = 480u; // 60 splits
        else                     target_wgs = 640u; // 80 splits
    } else if (sp_prof == 2u) {
        // Compact Low-Atomic: 20/30/40 splits
        if      (n_kv <= 256u)   target_wgs =  40u; //  5 splits
        else if (n_kv <= 512u)   target_wgs =  80u; // 10 splits
        else if (n_kv <= 1088u)  target_wgs = 160u; // 20 splits
        else if (n_kv <= 2048u)  target_wgs = 200u; // 25 splits
        else if (n_kv <= 4096u)  target_wgs = 240u; // 30 splits
        else if (n_kv <= 8192u)  target_wgs = 280u; // 35 splits
        else if (n_kv <= 16384u) target_wgs = 320u; // 40 splits
        else if (n_kv <= 32768u) target_wgs = 480u; // 60 splits
        else                     target_wgs = 640u; // 80 splits
    } else if (sp_prof == 3u) {
        // High-Occupancy 10-WG/core (W44 default): d1024=40, d4096=50, d16384=80
        if      (n_kv <= 256u)   target_wgs =  80u; //  10 splits
        else if (n_kv <= 512u)   target_wgs = 120u; //  15 splits
        else if (n_kv <= 1088u)  target_wgs = 320u; //  40 splits (8 WGs/core)
        else if (n_kv <= 2048u)  target_wgs = 320u; //  40 splits
        else if (n_kv <= 4096u)  target_wgs = 360u; //  45 splits (9 WGs/core)
        else if (n_kv <= 8192u)  target_wgs = 400u; //  50 splits (10 WGs/core)
        else if (n_kv <= 16384u) target_wgs = 400u; //  50 splits (10 WGs/core)
        else if (n_kv <= 32768u) target_wgs = 640u; //  80 splits (16 WGs/core)
        else                     target_wgs = 800u; // 100 splits
    } else {
        // Legacy profile (Wave 39/42)
        if      (n_kv <= 256u)   target_wgs =  80u;
        else if (n_kv <= 512u)   target_wgs = 120u;
        else if (n_kv <= 1088u)  target_wgs = 160u;
        else if (n_kv <= 2048u)  target_wgs = 200u;
        else if (n_kv <= 4096u)  target_wgs = 240u;
        else if (n_kv <= 8192u)  target_wgs = 320u;
        else if (n_kv <= 16384u) target_wgs = 480u;
        else if (n_kv <= 32768u) target_wgs = 640u;
        else                     target_wgs = 800u;
    }
    const uint32_t hkv = std::max<uint32_t>(1u, n_head_kv);
    const uint32_t max_by_kv = std::max<uint32_t>(2u, n_kv / 16u);
    uint32_t sp = (target_wgs + hkv - 1u) / hkv;
    sp = std::min<uint32_t>(sp, max_by_kv);
    sp = std::min<uint32_t>(sp, AGX_KV_MAX_SPLITS);
    return std::max<uint32_t>(2u, sp);
}

static uint32_t choose_gqa3_decode_splits(uint32_t n_kv, uint32_t n_head_kv, uint32_t total_tokens) {
    if (n_kv <= 256u) {
        return 1u;
    }
    const uint32_t max_by_kv = std::max<uint32_t>(1u, (n_kv + 63u) / 64u);
    const uint32_t base_wgs  = std::max<uint32_t>(1u, n_head_kv * total_tokens);
    // 4-SG GQA=3 kernel (2,080 B SRAM -> 6-8 WGs/core): launch exact wave multiples of 40 cores!
    uint32_t target_wgs = 40u;
    if (n_kv <= 1024u) {
        target_wgs = 80u;  // 10 splits @ Hkv=8 -> 80 WGs
    } else if (n_kv <= 4096u) {
        target_wgs = 120u; // 15 splits @ Hkv=8 -> 120 WGs
    } else if (n_kv <= 16384u) {
        target_wgs = 160u; // 20 splits @ Hkv=8 -> 160 WGs (4 WGs/core exact!)
    } else if (n_kv <= 32768u) {
        target_wgs = 240u; // 30 splits @ Hkv=8 -> 240 WGs (6 WGs/core exact, 1092 keys/split!)
    } else {
        target_wgs = 360u; // 45 splits @ Hkv=8 -> 360 WGs
    }
    uint32_t sp = (base_wgs >= target_wgs) ? 1u : ((target_wgs + base_wgs - 1u) / base_wgs);
    sp = std::min<uint32_t>(sp, max_by_kv);
    sp = std::min<uint32_t>(sp, AGX_KV_MAX_SPLITS);
    return std::max<uint32_t>(1u, sp);
}

bool agx_kv_hybrid_dispatch_full_attn(agx_kv_hybrid_pool *        pool,
                                      agx_cdm_stream *            stream,
                                      const agx_attn_stage_args & args,
                                      agx_barrier_mode            post_barrier) {
    if (!pool || !stream || args.n_tokens == 0 || args.n_head_q == 0 ||
        (args.head_dim != 64u && args.head_dim != 128u)) {
        return false;
    }

    const bool is_paged = (args.flags & AGX_ATTN_FLAG_PAGED_KV) != 0u;
    if (is_paged && (args.logical_slot >= pool->cfg.n_slots || !pool->slot_is_full[args.logical_slot])) {
        return false;
    }

    const agx_kv_dtype k_dt = is_paged ? pool->cfg.full_dtype : args.ext_k_dtype;
    const agx_kv_dtype v_dt = is_paged ? pool->cfg.full_dtype : args.ext_v_dtype;

    uint32_t n_head_log2 = 1u;
    while ((n_head_log2 << 1) <= args.n_head_q) {
        n_head_log2 <<= 1;
    }
    const float m0 = (args.max_bias > 0.0f) ? std::pow(2.0f, -(args.max_bias       ) / float(n_head_log2)) : 1.0f;
    const float m1 = (args.max_bias > 0.0f) ? std::pow(2.0f, -(args.max_bias * 0.5f) / float(n_head_log2)) : 1.0f;

    agx_push_full_attn pc = {};
    pc.q_va             = args.q_va;
    pc.rel_table_va     = args.rel_table_va;
    pc.sinks_va         = args.sinks_va;
    pc.q_gate_va        = args.q_gate_va;
    pc.pos_q_va         = args.pos_q_va;
    pc.kq_mask_va       = args.kq_mask_va;
    pc.partial_va       = 0;
    pc.out_va           = args.out_va;
    pc.n_tokens         = args.n_tokens;
    pc.n_kv             = args.n_kv;
    pc.n_splits         = 1u;
    pc.n_head_q         = args.n_head_q;
    pc.n_head_kv        = args.n_head_kv;
    pc.head_dim         = args.head_dim;
    pc.n_rel_extent     = args.n_rel_extent;
    pc.pos_q_base       = args.pos_q_base;
    pc.flags            = args.flags | (args.max_bias > 0.0f ? AGX_ATTN_FLAG_ALIBI : 0u);
    const uint32_t q_elem_B = ((args.flags & AGX_ATTN_FLAG_Q_F16) != 0u) ? 2u : 4u;
    pc.q_nb1            = args.q_nb1 ? args.q_nb1 : (args.n_head_q * args.head_dim * q_elem_B);
    pc.q_nb2            = args.q_nb2 ? args.q_nb2 : (args.head_dim * q_elem_B);
    pc.mask_n_head_log2 = n_head_log2;
    pc.kq_scale         = args.kq_scale;
    pc.logit_softcap    = args.logit_softcap;
    pc.m0               = m0;
    pc.m1               = m1;
    pc.rel_pos_pack_va  = args.rel_pos_pack_va;
    pc.rel_table_len    = args.rel_table_len;
    pc.rel_cp_off       = args.rel_cp_off;
    pc.rel_qp_off       = args.rel_qp_off;
    pc.rel_tm_off       = args.rel_tm_off;

    if (is_paged) {
        pc.k_or_pt_va    = agx_kv_hybrid_full_page_table_va(pool, args.logical_slot);
        pc.pos_kv_va     = agx_kv_hybrid_full_pos_va(pool);
        pc.page_v_off_B  = pool->page_v_off_B;
        pc.page_ks_off_B = pool->page_ks_off_B;
        pc.page_vs_off_B = pool->page_vs_off_B;
    } else {
        pc.k_or_pt_va    = args.ext_k_va;
        pc.v_va          = args.ext_v_va;
        pc.ext_k_nb1     = args.ext_k_nb1;
        pc.ext_k_nb2     = args.ext_k_nb2;
        pc.ext_v_nb1     = args.ext_v_nb1;
        pc.ext_v_nb2     = args.ext_v_nb2;
        pc.ext_mask_nb1  = args.ext_mask_nb1;
        pc.ext_mask_nb2  = args.ext_mask_nb2;
        pc.ext_mask_ne2  = args.ext_mask_ne2 ? args.ext_mask_ne2 : 1u;
    }

    // Wave 10/12 Lean 8-SG Zero-K/V-SRAM Coopmat Prefill fastpath:
    //   - M >= 256:      PF_BR=32, Bc=64 (16.00 KiB SRAM = 2 WGs/core, 2.0x fewer KV reads, optional inline BF16 MMA RelBias)
    //   - 16 <= M < 256: PF_BR=16, Bc=64 (10.50 KiB SRAM = 3 WGs/core = 24 SGs/core)
    //   - Zero split_partial_bo allocation!
    if (!is_paged && args.head_dim == 128u && args.n_tokens >= 16u && args.n_kv >= 32u &&
        k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
        k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR &&
        (args.flags & (AGX_ATTN_FLAG_CAUSAL | AGX_ATTN_FLAG_HAS_REL_TABLE)) == 0u) {
        const uint32_t pf_br = agx_kv_hybrid_prefill_br_for_tokens(args.n_tokens);
        const bool want_inl = (pf_br == 32u) && ((args.flags & AGX_ATTN_FLAG_INLINE_REL_BIAS) != 0u) &&
                              args.inline_bias_wtype <= 2u && args.logit_softcap == 0.0f && args.max_bias == 0.0f &&
                              args.inline_rel_bias_va != 0ull && args.inline_rcur_va != 0ull &&
                              args.inline_n_rel >= 4u && args.inline_n_rel <= 32u;
        const agx_kernel * k_pf = get_full_prefill_kernel(pool, k_dt, v_dt, pf_br, want_inl);
        if (want_inl && !k_pf) {
            return false;
        }
        if (k_pf) {
            pc.n_splits   = 1u;
            pc.partial_va = ((args.flags & AGX_ATTN_FLAG_KV_BOUNDS) != 0u) ? args.kv_bounds_va : 0ull;
            if (want_inl) {
                pc.rel_table_va  = args.inline_rel_bias_va;
                pc.pos_kv_va     = args.inline_rcur_va;
                pc.page_v_off_B  = args.inline_n_rel;
                pc.page_ks_off_B = args.inline_bias_wtype;
                pc.page_vs_off_B = args.inline_bias_nb1;
            } else {
                pc.flags &= ~AGX_ATTN_FLAG_INLINE_REL_BIAS;
            }
            const uint32_t grid_y = (args.n_tokens + pf_br - 1u) / pf_br;
            return agx_cdm_dispatch(stream, k_pf, args.n_head_q, grid_y, 1u,
                                    &pc, sizeof(pc), post_barrier);
        }
    }

    // Wave 10 GQA-Grouped Zero-K/V-SRAM 8-SG Split-K Coopmat fastpath (M=2..15 DSpark Verify):
    // Packs all gqa Q-heads into ONE WG per h_kv -> 3.0x KV DRAM reduction, 24 ActSGs/core, 8x fewer barriers!
    const uint32_t gqa_ratio = (args.n_head_kv > 0u) ? (args.n_head_q / args.n_head_kv) : 1u;
    if (!is_paged && args.head_dim == 128u && args.n_tokens >= 2u && args.n_tokens < 16u &&
        args.n_kv >= 32u && gqa_ratio >= 1u && gqa_ratio <= 16u &&
        args.n_head_kv > 0u && (args.n_head_q % args.n_head_kv) == 0u &&
        k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
        k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR &&
        (args.flags & (AGX_ATTN_FLAG_CAUSAL | AGX_ATTN_FLAG_HAS_REL_TABLE)) == 0u) {
        const uint32_t pf4_br     = choose_pf4_br(gqa_ratio, args.n_tokens);
        const uint32_t pf4_splits = compute_pf4_splits(args.n_kv, args.n_head_q, args.n_head_kv, args.n_tokens, pf4_br);
        const agx_kernel * k_pf4  = nullptr;
        if (((w51_fam48_mode() & 0x01u) != 0u) && pf4_splits > 1u) {
            uint32_t pf4_spec = 0u;
            if ((pc.flags & (AGX_ATTN_FLAG_SOFTCAP | AGX_ATTN_FLAG_ALIBI)) == 0u) {
                if (pc.ext_mask_ne2 == args.n_head_q &&
                    pc.kq_mask_va != 0ull &&
                    (pc.flags & AGX_ATTN_FLAG_HAS_MASK_F16) != 0u &&
                    (pc.flags & AGX_ATTN_FLAG_BANDED_REL_BIAS) == 0u) {
                    pf4_spec = 1u; // SWA per-head F16 mask
                } else if (pc.ext_mask_ne2 <= 1u) {
                    pf4_spec = 2u; // Global shared mask + banded
                }
            }
            k_pf4 = get_full_prefill_m8_w51_kernel(pool, k_dt, v_dt, pf4_br, pf4_spec, gqa_ratio);
        } else {
            const uint32_t leg_br = (pf4_br == 24u) ? 24u : 16u;
            k_pf4 = get_full_prefill_m8_kernel(pool, k_dt, v_dt, leg_br);
        }
        if (k_pf4) {
            const uint32_t eff_br = (((w51_fam48_mode() & 0x01u) != 0u) && pf4_splits > 1u)
                ? pf4_br : ((pf4_br == 24u) ? 24u : 16u);
            const uint32_t m_wg   = std::max<uint32_t>(1u, eff_br / gqa_ratio);
            const uint32_t grid_y = (args.n_tokens + m_wg - 1u) / m_wg;
            return dispatch_splitk_p1_p2(pool, stream, k_pf4, args.n_head_kv, grid_y,
                                         args.n_tokens, pf4_splits, args.n_head_q, args.head_dim,
                                         pc, post_barrier);
        }
    }

    // Wave 39/41/44: Cooperative 1x-KV-Load Split-K GQA=3 M=1 FlashAttention (TG=(32,3,1)):
    //   - Default INLINE_RB=0 (Wave 43 ActSG=32 swa_rel_mask_m1) + specialized lean ActSG=32
    //     M1_SPEC=1 (SWA per-head F16 mask) / M1_SPEC=2 (Global shared mask + banded) TK=6
    //   - Short-ctx (n_kv <= 256): 1-dispatch fused atomic P2 (d0 +0.86 t/s / -0.13 ms WIN!)
    //   - Long-ctx  (n_kv >  256): 128-bit vec4 PARTIAL_STRIDE=132 + 4-SG parallel p2wide!
    const uint32_t w44_mode = w44_fa_mode();
    if (m1_tk4_enabled() && !is_paged && args.n_tokens == 1u && args.head_dim == 128u &&
        args.n_head_kv > 0u && args.n_head_q == args.n_head_kv * 3u &&
        args.n_kv >= 128u &&
        (pc.ext_mask_ne2 <= 1u || pc.ext_mask_ne2 == args.n_head_q) &&
        (pc.flags & (AGX_ATTN_FLAG_CAUSAL | AGX_ATTN_FLAG_ALIBI | AGX_ATTN_FLAG_HAS_REL_TABLE)) == 0u) {
        const bool want_inline_swa = ((pc.flags & AGX_ATTN_FLAG_INLINE_REL_BIAS) != 0u) &&
                                     ((pc.flags & AGX_ATTN_FLAG_BANDED_REL_BIAS) == 0u) &&
                                     args.inline_rel_bias_va != 0ull && args.inline_rcur_va != 0ull &&
                                     args.inline_rclip_va != 0ull && args.inline_n_rel > 0u && args.inline_n_rel <= 32u;
        const uint32_t m1_splits = choose_m1_tk4_splits(args.n_kv, args.n_head_kv);
        const bool use_fp2 = !want_inline_swa && ((w44_mode & 4u) != 0u) &&
                             (args.n_kv <= 256u) && (args.n_head_kv <= 32u);
        uint32_t m1_spec = 0u;
        if (!want_inline_swa && ((w44_mode & 1u) != 0u) && ((pc.flags & AGX_ATTN_FLAG_SOFTCAP) == 0u)) {
            if (pc.ext_mask_ne2 == args.n_head_q &&
                (pc.flags & AGX_ATTN_FLAG_HAS_MASK_F16) != 0u &&
                (pc.flags & AGX_ATTN_FLAG_BANDED_REL_BIAS) == 0u) {
                m1_spec = 1u; // SWA per-head F16 mask
            } else if (pc.ext_mask_ne2 <= 1u) {
                m1_spec = 2u; // Global shared mask + banded
            }
        }
        const agx_kernel * k_m1 = want_inline_swa
            ? get_full_phase1_m1_swa_kernel(pool, k_dt, v_dt)
            : get_full_phase1_m1_tk4_kernel(pool, k_dt, v_dt, m1_spec, use_fp2);
        if (k_m1) {
            if (want_inline_swa) {
                pc.rel_table_va  = args.inline_rel_bias_va;
                pc.pos_kv_va     = args.inline_rcur_va;
                pc.pos_q_va      = args.inline_rclip_va;
                pc.page_v_off_B  = args.inline_n_rel;
                pc.page_ks_off_B = args.inline_bias_wtype;
                pc.page_vs_off_B = args.inline_bias_nb1;
                pc.m0            = args.inline_rel_clip;
            }
            if (use_fp2) {
                pc.n_splits = m1_splits;
                if (m1_splits == 1u) {
                    pc.partial_va = 0ull;
                    return agx_cdm_dispatch(stream, k_m1, args.n_head_kv, 1u, 1u,
                                            &pc, sizeof(pc), post_barrier);
                }
                if (!ensure_split_partial_bo(pool, 1u, args.n_head_q, m1_splits)) {
                    return false;
                }
                // [0, 4096): self-resetting atomic counters; [+4096..): coherent partials
                pc.partial_va = pool->split_partial_bo->gpu_va;
                const agx_barrier_mode bar = (post_barrier == AGX_BARRIER_NONE)
                    ? AGX_BARRIER_STRONG_USC
                    : post_barrier;
                return agx_cdm_dispatch(stream, k_m1, args.n_head_kv, 1u, m1_splits,
                                        &pc, sizeof(pc), bar);
            }
            return dispatch_splitk_p1_p2(pool, stream, k_m1, args.n_head_kv, 1u,
                                         1u, m1_splits, args.n_head_q, args.head_dim,
                                         pc, post_barrier);
        }
    }

    // Wave 10 GQA=3 Grouped Split-K Flash-Decode fastpath (M=1 long-ctx: 3.0x KV DRAM reduction!)
    if (!is_paged && args.head_dim == 128u &&
        args.n_head_kv > 0u && args.n_head_q == args.n_head_kv * 3u &&
        args.n_kv >= 512u && pc.ext_mask_ne2 <= 1u &&
        (pc.flags & (AGX_ATTN_FLAG_ALIBI | AGX_ATTN_FLAG_HAS_REL_TABLE)) == 0u) {
        if (const agx_kernel * k_g3 = get_full_phase1_gqa3_kernel(pool, k_dt, v_dt)) {
            const uint32_t g3_splits = choose_gqa3_decode_splits(args.n_kv, args.n_head_kv, args.n_tokens);
            return dispatch_splitk_p1_p2(pool, stream, k_g3, args.n_head_kv, args.n_tokens,
                                         args.n_tokens, g3_splits, args.n_head_q, args.head_dim,
                                         pc, post_barrier);
        }
    }

    const agx_kernel * k_p1 = get_full_phase1_kernel(pool, args.head_dim, k_dt, v_dt);
    if (!k_p1) {
        return false;
    }

    const uint32_t n_splits = choose_flash_decode_splits(args.n_kv, args.n_head_q, args.n_tokens);
    return dispatch_splitk_p1_p2(pool, stream, k_p1, args.n_head_q, args.n_tokens,
                                 args.n_tokens, n_splits, args.n_head_q, args.head_dim,
                                 pc, post_barrier);
}

bool agx_kv_hybrid_dispatch_attn(agx_kv_hybrid_pool *        pool,
                                 agx_cdm_stream *            stream,
                                 const agx_attn_stage_args & args,
                                 agx_barrier_mode            post_barrier) {
    if (!pool) {
        return false;
    }
    if ((args.flags & AGX_ATTN_FLAG_SWA_RING_KV) != 0u ||
        ((args.flags & AGX_ATTN_FLAG_PAGED_KV) == 0u &&
         args.ext_k_va == 0 &&
         !agx_kv_hybrid_slot_is_full(pool, args.logical_slot))) {
        return agx_kv_hybrid_dispatch_swa_attn(pool, stream, args, post_barrier);
    }
    agx_attn_stage_args full_args = args;
    if (full_args.ext_k_va == 0) {
        full_args.flags |= AGX_ATTN_FLAG_PAGED_KV;
    }
    return agx_kv_hybrid_dispatch_full_attn(pool, stream, full_args, post_barrier);
}

// ============================================================================
// Generic GGML_OP_FLASH_ATTN_EXT Bridge (zero-copy external ggml_tensor K/V)
// ============================================================================

static bool ggml_type_to_ext_kv(ggml_type t, agx_kv_dtype * out) {
    switch (t) {
        case GGML_TYPE_F8_E4M3: *out = AGX_KV_F8_E4M3;   return true;
        case GGML_TYPE_F16:     *out = AGX_KV_F16;       return true;
        case GGML_TYPE_F32:     *out = AGX_KV_F32;       return true;
        case GGML_TYPE_Q8_0:    *out = AGX_KV_Q8_0_GGML; return true;
        default:                return false;
    }
}

bool agx_kv_hybrid_supports_ggml_flash_attn(const struct ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q     = dst->src[0]; // [D, N, Hq, B]
    const ggml_tensor * k     = dst->src[1]; // [D, KV, Hkv, B]
    const ggml_tensor * v     = dst->src[2]; // [D, KV, Hkv, B]
    const ggml_tensor * mask  = dst->src[3]; // optional [KV, N, Hmask, B]
    const ggml_tensor * sinks = dst->src[4]; // optional [Hq] or [Hq, N*B]

    if (!q || !k || !v) {
        return false;
    }
    // Reject sparse kv_rows; accept src[6]/src[7] ONLY for banded relative-position bias (op_params[5] == 2)
    if (dst->src[5]) {
        return false;
    }
    const bool has_banded = ggml_flash_attn_ext_has_banded_rel_bias(dst);
    if (!has_banded && (dst->src[6] || dst->src[7])) {
        return false;
    }
    if (has_banded) {
        const ggml_tensor * rtab = dst->src[6];
        const ggml_tensor * rpos = dst->src[7];
        const int32_t extent     = dst->op_params[6];
        if (!rtab || !rpos || !mask || extent <= 0 || extent > 65535) {
            return false;
        }
        if (rtab->type != GGML_TYPE_F32 || !ggml_is_contiguous(rtab) ||
            rtab->ne[0] <= 0 || rtab->ne[0] > 65535 ||
            rtab->ne[1] != q->ne[2] || rtab->ne[2] != q->ne[1] * q->ne[3] || rtab->ne[3] != 1) {
            return false;
        }
        const int64_t n_tiles64 = (k->ne[1] + 63) / 64;
        const int64_t req_pos   = q->ne[3] * k->ne[1] + q->ne[1] * q->ne[3] + q->ne[3] * n_tiles64 * 2;
        if (rpos->type != GGML_TYPE_I32 || !ggml_is_contiguous(rpos) || rpos->ne[0] < req_pos) {
            return false;
        }
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (q->ne[0] != k->ne[0] || k->ne[0] != v->ne[0] || dst->ne[0] != v->ne[0]) {
        return false;
    }
    const bool is_std_d = (q->ne[0] == 64 || q->ne[0] == 128 || q->ne[0] == 256);
    if (!is_std_d) {
        // General head_dim (1..128, e.g. D=72 Vision ViT) single-pass Coopmat MMA FlashAttention
        if (has_banded || q->ne[0] <= 0 || q->ne[0] > 128) {
            return false;
        }
        if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) ||
            (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_F32)) {
            return false;
        }
    }
    if (q->ne[0] == 256) {
        uint32_t kt = 0u, vt = 0u;
        if (has_banded || !d256_kv_type_code(k->type, &kt) || !d256_kv_type_code(v->type, &vt)) {
            return false;
        }
    }
    if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[2] <= 0 ||
        (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    if (k->ne[3] <= 0 || v->ne[3] <= 0 || (q->ne[3] % k->ne[3]) != 0 || (q->ne[3] % v->ne[3]) != 0) {
        return false;
    }
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    agx_kv_dtype k_dt, v_dt;
    if (!ggml_type_to_ext_kv(k->type, &k_dt) || !ggml_type_to_ext_kv(v->type, &v_dt)) {
        return false;
    }
    if (mask) {
        if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) ||
            mask->nb[0] != ggml_type_size(mask->type) || mask->ne[0] < k->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] <= 0 || mask->ne[3] <= 0) {
            return false;
        }
    }
    if (sinks) {
        if (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != q->ne[2]) {
            return false;
        }
        if (sinks->ne[1] != 1 && sinks->ne[1] != q->ne[1] * q->ne[3]) {
            return false;
        }
        if (sinks->ne[2] != 1 || sinks->ne[3] != 1) {
            return false;
        }
    }
    return true;
}

bool agx_kv_hybrid_will_use_prefill_br32(const struct ggml_tensor * dst) {
    if (!agx_kv_hybrid_supports_ggml_flash_attn(dst)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    agx_kv_dtype k_dt = AGX_KV_F32;
    agx_kv_dtype v_dt = AGX_KV_F32;
    if (!ggml_type_to_ext_kv(k->type, &k_dt) || !ggml_type_to_ext_kv(v->type, &v_dt)) {
        return false;
    }
    const uint32_t head_dim = static_cast<uint32_t>(q->ne[0]);
    const uint32_t n_tokens = static_cast<uint32_t>(q->ne[1]);
    const uint32_t n_kv     = static_cast<uint32_t>(k->ne[1]);
    const uint32_t n_batch  = static_cast<uint32_t>(q->ne[3]);
    return n_batch == 1u && head_dim == 128u && n_tokens >= 16u && n_kv >= 32u &&
           k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
           k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR &&
           agx_kv_hybrid_prefill_br_for_tokens(n_tokens) == 32u;
}

bool agx_kv_hybrid_ggml_flash_attn_uses_scratch(const struct ggml_tensor * dst) {
    if (!agx_kv_hybrid_supports_ggml_flash_attn(dst)) {
        return true;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    agx_kv_dtype k_dt = AGX_KV_F32;
    agx_kv_dtype v_dt = AGX_KV_F32;
    ggml_type_to_ext_kv(k->type, &k_dt);
    ggml_type_to_ext_kv(v->type, &v_dt);
    const uint32_t head_dim  = static_cast<uint32_t>(q->ne[0]);
    if (head_dim != 64u && head_dim != 128u && head_dim != 256u) {
        return false; // General head_dim Coopmat MMA is single-pass, never uses split_partial_bo
    }
    const uint32_t n_tokens  = static_cast<uint32_t>(q->ne[1]);
    const uint32_t n_kv      = static_cast<uint32_t>(k->ne[1]);
    const uint32_t n_head_q  = static_cast<uint32_t>(q->ne[2]);
    const uint32_t n_head_kv = static_cast<uint32_t>(k->ne[2]);
    const uint32_t n_batch   = static_cast<uint32_t>(q->ne[3]);
    if (head_dim == 128u && n_tokens >= 16u && n_kv >= 32u &&
        k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
        k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR) {
        return false; // PASS_MODE=3 single-pass coopmat prefill never uses split_partial_bo
    }
    const uint32_t gqa_ratio = (n_head_kv > 0u) ? (n_head_q / n_head_kv) : 1u;
    if (head_dim == 128u && n_tokens >= 2u && n_tokens < 16u && n_kv >= 32u &&
        gqa_ratio >= 1u && gqa_ratio <= 16u &&
        k_dt != AGX_KV_F32 && v_dt != AGX_KV_F32 &&
        k_dt != AGX_KV_Q8_0_PLANAR && v_dt != AGX_KV_Q8_0_PLANAR) {
        const uint32_t pf4_br = choose_pf4_br(gqa_ratio, n_tokens);
        return compute_pf4_splits(n_kv, n_head_q, n_head_kv, n_tokens, pf4_br) > 1u;
    }
    if (m1_tk4_enabled() && n_batch == 1u && n_tokens == 1u && head_dim == 128u &&
        n_head_kv > 0u && n_head_q == n_head_kv * 3u && n_kv >= 128u) {
        return true; // M1_TK4 always uses 16..128 splits
    }
    if (n_batch == 1u && head_dim == 128u &&
        n_head_kv > 0u && n_head_q == n_head_kv * 3u && n_kv >= 512u) {
        return choose_gqa3_decode_splits(n_kv, n_head_kv, n_tokens) > 1u;
    }
    const uint32_t total_tok = (n_batch > 1u) ? (n_tokens * n_batch) : n_tokens;
    if (head_dim == 256u) {
        // Both dense/sparse MMA (hq_grps=n_head_q/8, threshold 64) and scalar epi (hq_grps=ceil(n_head_q/4), threshold 80)
        // use split_partial_bo when n_kv >= 256 and base WGs are below their split-K thresholds.
        const uint32_t hq_g8 = std::max<uint32_t>(1u, n_head_q / 8u);
        const uint32_t hq_g4 = (n_head_q + 3u) / 4u;
        return n_kv >= 256u && ((total_tok * hq_g8 < 64u) || (total_tok * hq_g4 < 80u));
    }
    return choose_flash_decode_splits(n_kv, n_head_q, total_tok) > 1u;
}

extern "C" bool agx_kv_hybrid_dispatch_fa_d256_sparse_mma(
    agx_kv_hybrid_pool *, agx_cdm_stream *, const struct ggml_tensor *,
    const agx_ggml_flash_attn_epi *, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, agx_barrier_mode);

bool agx_kv_hybrid_dispatch_ggml_flash_attn_ext(agx_kv_hybrid_pool *            pool,
                                                agx_cdm_stream *                stream,
                                                const struct ggml_tensor *      dst,
                                                const agx_ggml_flash_attn_epi * epi,
                                                agx_barrier_mode                post_barrier) {
    if (!pool || !stream || !agx_kv_hybrid_supports_ggml_flash_attn(dst)) {
        return false;
    }
    const ggml_tensor * q     = dst->src[0]; // [D, N, Hq, B]
    const ggml_tensor * k     = dst->src[1]; // [D, KV, Hkv, B]
    const ggml_tensor * v     = dst->src[2]; // [D, KV, Hkv, B]
    const ggml_tensor * mask  = dst->src[3]; // optional [KV, N, Hmask, B]
    const ggml_tensor * sinks = dst->src[4]; // optional [Hq] or [Hq, N*B]
    const bool has_banded     = ggml_flash_attn_ext_has_banded_rel_bias(dst);
    const ggml_tensor * rtab  = has_banded ? dst->src[6] : nullptr;
    const ggml_tensor * rpos  = has_banded ? dst->src[7] : nullptr;

    agx_kv_dtype k_dt = AGX_KV_F16;
    agx_kv_dtype v_dt = AGX_KV_F16;
    ggml_type_to_ext_kv(k->type, &k_dt);
    ggml_type_to_ext_kv(v->type, &v_dt);

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const uint64_t base_q_va    = agx_tensor_gpu_va(q);
    const uint64_t base_k_va    = agx_tensor_gpu_va(k);
    const uint64_t base_v_va    = agx_tensor_gpu_va(v);
    const uint64_t base_out_va  = (epi && epi->out_va) ? epi->out_va : agx_tensor_gpu_va(dst);
    const uint64_t out_nb3      = (epi && epi->out_va && epi->out_nb3) ? epi->out_nb3 : static_cast<uint64_t>(dst->nb[3]);
    const uint64_t base_mask_va = mask  ? agx_tensor_gpu_va(mask)  : 0;
    const uint64_t sinks_va     = sinks ? agx_tensor_gpu_va(sinks) : 0;
    const uint64_t base_rtab_va = rtab  ? agx_tensor_gpu_va(rtab)  : 0;
    const uint64_t base_rpos_va = rpos  ? agx_tensor_gpu_va(rpos)  : 0;

    if (!base_q_va || !base_k_va || !base_v_va || !base_out_va || (mask && !base_mask_va) ||
        (sinks && !sinks_va) || (has_banded && (!base_rtab_va || !base_rpos_va))) {
        return false;
    }

    const int64_t  B          = q->ne[3];
    const int64_t  rk3        = q->ne[3] / k->ne[3];
    const int64_t  rv3        = q->ne[3] / v->ne[3];

    // General head_dim (1..128, e.g. D=72 Vision ViT) single-pass Coopmat MMA FlashAttention
    if (q->ne[0] != 64 && q->ne[0] != 128 && q->ne[0] != 256) {
        const uint32_t hdim_u   = static_cast<uint32_t>(q->ne[0]);
        const uint32_t d_tiles  = (hdim_u + 7u) / 8u;
        const uint32_t k_is_f32 = (k->type == GGML_TYPE_F32) ? 1u : 0u;
        const uint32_t v_is_f32 = (v->type == GGML_TYPE_F32) ? 1u : 0u;
        const agx_kernel * k_gen = get_gen_mma_kernel(pool, d_tiles, k_is_f32, v_is_f32);
        if (!k_gen) {
            return false;
        }
        const uint32_t n_tok_u = static_cast<uint32_t>(q->ne[1]);
        const uint32_t n_kv_u  = static_cast<uint32_t>(k->ne[1]);
        const uint32_t n_hq_u  = static_cast<uint32_t>(q->ne[2]);
        const uint32_t n_hkv_u = static_cast<uint32_t>(k->ne[2]);
        const uint32_t n_bat_u = static_cast<uint32_t>(B);

        uint32_t n_head_log2 = 1u;
        while ((n_head_log2 << 1) <= n_hq_u) {
            n_head_log2 <<= 1;
        }
        const float m0 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias       ) / float(n_head_log2)) : 1.0f;
        const float m1 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias * 0.5f) / float(n_head_log2)) : 1.0f;

        agx_push_fa_gen_mma pc = {};
        pc.q_va          = base_q_va;
        pc.k_va          = base_k_va;
        pc.v_va          = base_v_va;
        pc.mask_va       = base_mask_va;
        pc.sinks_va      = sinks_va;
        pc.out_va        = base_out_va;
        pc.head_dim      = hdim_u;
        pc.n_tokens      = n_tok_u;
        pc.n_kv          = n_kv_u;
        pc.n_head_q      = n_hq_u;
        pc.n_head_kv     = n_hkv_u;
        pc.n_batches     = n_bat_u;
        pc.rk3           = static_cast<uint32_t>(rk3);
        pc.rv3           = static_cast<uint32_t>(rv3);
        pc.mask_ne2      = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
        pc.mask_ne3      = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
        pc.mask_is_f32   = (mask && mask->type == GGML_TYPE_F32) ? 1u : 0u;
        pc.sinks_per_tok = (sinks && sinks->ne[1] > 1) ? 1u : 0u;
        pc.q_nb1         = static_cast<uint32_t>(q->nb[1]);
        pc.q_nb2         = static_cast<uint32_t>(q->nb[2]);
        pc.q_nb3         = static_cast<uint32_t>(q->nb[3]);
        pc.k_nb1         = static_cast<uint32_t>(k->nb[1]);
        pc.k_nb2         = static_cast<uint32_t>(k->nb[2]);
        pc.k_nb3         = static_cast<uint32_t>(k->nb[3]);
        pc.v_nb1         = static_cast<uint32_t>(v->nb[1]);
        pc.v_nb2         = static_cast<uint32_t>(v->nb[2]);
        pc.v_nb3         = static_cast<uint32_t>(v->nb[3]);
        pc.m_nb1         = mask ? static_cast<uint32_t>(mask->nb[1]) : 0u;
        pc.m_nb2         = mask ? static_cast<uint32_t>(mask->nb[2]) : 0u;
        pc.m_nb3         = mask ? static_cast<uint32_t>(mask->nb[3]) : 0u;
        pc.out_nb3       = static_cast<uint32_t>(out_nb3);
        pc.scale         = scale;
        pc.logit_softcap = logit_softcap;
        pc.max_bias      = max_bias;
        pc.m0            = m0;
        pc.m1            = m1;
        pc.n_head_log2   = n_head_log2;

        return agx_cdm_dispatch(stream, k_gen, n_hq_u, (n_tok_u + 31u) / 32u, n_bat_u, &pc, sizeof(pc), post_barrier);
    }

    // Dedicated HEAD_DIM=256 QSA/GQA Flash Attention (sparse -inf mask-skipping + Split-K + Wave 4 q_gate/OUT_F16 epilogue)
    if (q->ne[0] == 256) {
        uint32_t kt = 0u, vt = 0u;
        if (!d256_kv_type_code(k->type, &kt) || !d256_kv_type_code(v->type, &vt)) {
            return false;
        }
        const bool use_epi = (epi && epi->q_gate_va != 0ull) || (dst->type == GGML_TYPE_F16) ||
                             (epi && (epi->extra_flags & AGX_ATTN_FLAG_OUT_F16) != 0u);
        const uint32_t n_tok_u   = static_cast<uint32_t>(q->ne[1]);
        const uint32_t n_kv_u    = static_cast<uint32_t>(k->ne[1]);
        const uint32_t n_hq_u    = static_cast<uint32_t>(q->ne[2]);
        const uint32_t n_hkv_u   = static_cast<uint32_t>(k->ne[2]);
        const uint32_t n_bat_u   = static_cast<uint32_t>(B);
        const uint32_t tot_tok   = n_tok_u * n_bat_u;
        const uint32_t hq_grps   = (n_hq_u + 3u) / 4u;
        const uint32_t base_wgs  = std::max<uint32_t>(1u, hq_grps * tot_tok);
        uint32_t n_splits = 1u;
        if (n_kv_u > 256u && base_wgs < 80u) {
            const uint32_t max_by_kv = std::max<uint32_t>(1u, (n_kv_u + 127u) / 128u);
            const uint32_t want      = (160u + base_wgs - 1u) / base_wgs;
            n_splits = std::min<uint32_t>(std::min<uint32_t>(want, 32u), max_by_kv);
        }

        uint32_t n_head_log2 = 1u;
        while ((n_head_log2 << 1) <= n_hq_u) {
            n_head_log2 <<= 1;
        }
        const float m0 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias       ) / float(n_head_log2)) : 1.0f;
        const float m1 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias * 0.5f) / float(n_head_log2)) : 1.0f;

        // Wave 5: Dense D=256 GQA-8 Coopmat 8x8 MMA fastpath (2x less KV bandwidth + hardware MMA!)
        static const uint32_t w5_fa_mask = []() -> uint32_t {
            const char * env = std::getenv("GGML_AGX_W5_FUSE");
            return (env && env[0]) ? (uint32_t) std::strtoul(env, nullptr, 0) : 0x7u;
        }();
        const bool qg_is_f16 = epi && (epi->extra_flags & AGX_ATTN_FLAG_QGATE_F16) != 0u;
        if ((w5_fa_mask & 4u) != 0u && n_kv_u >= 64u && n_hkv_u > 0u &&
            (n_hq_u % n_hkv_u) == 0u && ((n_hq_u / n_hkv_u) % 8u) == 0u && !qg_is_f16) {
            if (agx_kv_hybrid_dispatch_fa_d256_sparse_mma(
                    pool, stream, dst, epi, 0ull, 0u, 0u, 0u, 0u, 0u, post_barrier)) {
                return true;
            }
        }

        if (use_epi) {
            const agx_kernel * k_p1 = get_d256_epi_p1_kernel(pool, kt, vt);
            if (!k_p1) return false;
            const bool qg_f16 = epi && (epi->extra_flags & AGX_ATTN_FLAG_QGATE_F16) != 0u;
            const bool out_f16 = (dst->type == GGML_TYPE_F16) || (epi && (epi->extra_flags & AGX_ATTN_FLAG_OUT_F16) != 0u);
            const uint32_t qg_elem_B = qg_f16 ? 2u : 4u;
            const bool custom_qg_strides = epi && ((epi->extra_flags & AGX_ATTN_FLAG_INLINE_REL_BIAS) == 0u) &&
                                           epi->inline_bias_nb1 != 0u && epi->inline_n_rel != 0u;

            agx_push_fa_d256_epi pc = {};
            pc.q_va          = base_q_va;
            pc.k_va          = base_k_va;
            pc.v_va          = base_v_va;
            pc.mask_va       = base_mask_va;
            pc.sinks_va      = sinks_va;
            pc.out_va        = base_out_va;
            pc.q_gate_va     = epi ? epi->q_gate_va : 0ull;
            pc.n_tokens      = n_tok_u;
            pc.n_kv          = n_kv_u;
            pc.n_head_q      = n_hq_u;
            pc.n_head_kv     = n_hkv_u;
            pc.n_batches     = n_bat_u;
            pc.n_splits      = n_splits;
            pc.rk3           = static_cast<uint32_t>(rk3);
            pc.rv3           = static_cast<uint32_t>(rv3);
            pc.mask_ne2      = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
            pc.mask_ne3      = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
            pc.mask_is_f32   = (mask && mask->type == GGML_TYPE_F32) ? 1u : 0u;
            pc.sinks_per_tok = (sinks && sinks->ne[1] > 1) ? 1u : 0u;
            pc.q_nb1         = static_cast<uint32_t>(q->nb[1]);
            pc.q_nb2         = static_cast<uint32_t>(q->nb[2]);
            pc.q_nb3         = static_cast<uint32_t>(q->nb[3]);
            pc.k_nb1         = static_cast<uint32_t>(k->nb[1]);
            pc.k_nb2         = static_cast<uint32_t>(k->nb[2]);
            pc.k_nb3         = static_cast<uint32_t>(k->nb[3]);
            pc.v_nb1         = static_cast<uint32_t>(v->nb[1]);
            pc.v_nb2         = static_cast<uint32_t>(v->nb[2]);
            pc.v_nb3         = static_cast<uint32_t>(v->nb[3]);
            pc.m_nb1         = mask ? static_cast<uint32_t>(mask->nb[1]) : 0u;
            pc.m_nb2         = mask ? static_cast<uint32_t>(mask->nb[2]) : 0u;
            pc.m_nb3         = mask ? static_cast<uint32_t>(mask->nb[3]) : 0u;
            pc.out_nb3       = static_cast<uint32_t>(out_nb3);
            pc.qg_nb1        = custom_qg_strides ? epi->inline_n_rel    : (n_hq_u * 256u * qg_elem_B);
            pc.qg_nb2        = custom_qg_strides ? epi->inline_bias_nb1 : (256u * qg_elem_B);
            pc.qg_nb3        = (epi && epi->q_gate_va) ? static_cast<uint32_t>(epi->q_gate_nb3) : 0u;
            pc.out_flags     = (out_f16 ? 1u : 0u) | (qg_f16 ? 2u : 0u);
            pc.scale         = scale;
            pc.max_bias      = max_bias;
            pc.logit_softcap = logit_softcap;
            pc.m0            = m0;
            pc.m1            = m1;
            pc.n_head_log2   = n_head_log2;

            if (n_splits == 1u) {
                return agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
            }
            if (!ensure_split_partial_bo(pool, 2u * tot_tok, n_hq_u, n_splits)) return false;
            const agx_kernel * k_p2 = get_d256_epi_p2_kernel(pool);
            if (!k_p2) return false;
            pc.partial_va = pool->split_partial_bo->gpu_va + AGX_SPLIT_CNT_RESERVE_B;
            if (!agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, n_splits, &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            return agx_cdm_dispatch(stream, k_p2, n_hq_u, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
        }

        const agx_kernel * k_p1 = get_d256_p1_kernel(pool, kt, vt);
        if (!k_p1) {
            return false;
        }

        agx_push_fa_d256 pc = {};
        pc.q_va          = base_q_va;
        pc.k_va          = base_k_va;
        pc.v_va          = base_v_va;
        pc.mask_va       = base_mask_va;
        pc.sinks_va      = sinks_va;
        pc.out_va        = base_out_va;
        pc.n_tokens      = n_tok_u;
        pc.n_kv          = n_kv_u;
        pc.n_head_q      = n_hq_u;
        pc.n_head_kv     = n_hkv_u;
        pc.n_batches     = n_bat_u;
        pc.n_splits      = n_splits;
        pc.rk3           = static_cast<uint32_t>(rk3);
        pc.rv3           = static_cast<uint32_t>(rv3);
        pc.mask_ne2      = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
        pc.mask_ne3      = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
        pc.mask_is_f32   = (mask && mask->type == GGML_TYPE_F32) ? 1u : 0u;
        pc.sinks_per_tok = (sinks && sinks->ne[1] > 1) ? 1u : 0u;
        pc.q_nb1         = static_cast<uint32_t>(q->nb[1]);
        pc.q_nb2         = static_cast<uint32_t>(q->nb[2]);
        pc.q_nb3         = static_cast<uint32_t>(q->nb[3]);
        pc.k_nb1         = static_cast<uint32_t>(k->nb[1]);
        pc.k_nb2         = static_cast<uint32_t>(k->nb[2]);
        pc.k_nb3         = static_cast<uint32_t>(k->nb[3]);
        pc.v_nb1         = static_cast<uint32_t>(v->nb[1]);
        pc.v_nb2         = static_cast<uint32_t>(v->nb[2]);
        pc.v_nb3         = static_cast<uint32_t>(v->nb[3]);
        pc.m_nb1         = mask ? static_cast<uint32_t>(mask->nb[1]) : 0u;
        pc.m_nb2         = mask ? static_cast<uint32_t>(mask->nb[2]) : 0u;
        pc.m_nb3         = mask ? static_cast<uint32_t>(mask->nb[3]) : 0u;
        pc.out_nb3       = static_cast<uint32_t>(out_nb3);
        pc.scale         = scale;
        pc.max_bias      = max_bias;
        pc.logit_softcap = logit_softcap;
        pc.m0            = m0;
        pc.m1            = m1;
        pc.n_head_log2   = n_head_log2;

        if (n_splits == 1u) {
            return agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
        }
        // Each D256 split slot uses 260 floats <= 2 * 132 floats
        if (!ensure_split_partial_bo(pool, 2u * tot_tok, n_hq_u, n_splits)) {
            return false;
        }
        const agx_kernel * k_p2 = get_d256_p2_kernel(pool);
        if (!k_p2) {
            return false;
        }
        pc.partial_va = pool->split_partial_bo->gpu_va + AGX_SPLIT_CNT_RESERVE_B;
        if (!agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, n_splits, &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        return agx_cdm_dispatch(stream, k_p2, n_hq_u, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
    }
    const uint32_t n_tiles64  = static_cast<uint32_t>((k->ne[1] + 63) / 64);
    const uint32_t rel_extent = has_banded ? static_cast<uint32_t>(dst->op_params[6]) : 0u;
    const uint32_t rel_t_len  = rtab ? static_cast<uint32_t>(rtab->ne[0]) : 0u;

    // Wave 10 Native Batched B > 1 PASS_MODE=0/1 Fastpath (Batch 8x @ 1k..8k: 192 WGs in ONE pass,
    // 48 dispatches & 48 barriers instead of 768 — 16x reduction, 0 Phase-2, 0 split_partial_bo!)
    const bool p0_shape = (q->ne[1] == 1 || q->ne[0] == 64 ||
                           k_dt == AGX_KV_F32 || v_dt == AGX_KV_F32 || k->ne[1] < 32);
    const bool strides_u32 =
        q->nb[3] <= 0xFFFFFFFFull && k->nb[3] <= 0xFFFFFFFFull && v->nb[3] <= 0xFFFFFFFFull &&
        out_nb3  <= 0xFFFFFFFFull && (!mask || mask->nb[3] <= 0xFFFFFFFFull) &&
        (!epi || !epi->q_gate_va || epi->q_gate_nb3 <= 0xFFFFFFFFull);
    if (B > 1 && p0_shape && strides_u32) {
        const uint32_t n_tok_b  = static_cast<uint32_t>(q->ne[1]);
        const uint32_t n_kv_u   = static_cast<uint32_t>(k->ne[1]);
        const uint32_t n_hq_u   = static_cast<uint32_t>(q->ne[2]);
        const uint32_t n_hkv_u  = static_cast<uint32_t>(k->ne[2]);
        const uint32_t hdim_u   = static_cast<uint32_t>(q->ne[0]);
        const uint32_t n_bat_u  = static_cast<uint32_t>(B);
        const uint32_t tot_tok  = n_tok_b * n_bat_u;

        const agx_kernel * k_p1 = get_full_phase1_kernel(pool, hdim_u, k_dt, v_dt);
        if (!k_p1) {
            return false;
        }
        const uint32_t n_splits = choose_flash_decode_splits(n_kv_u, n_hq_u, tot_tok);

        uint32_t n_head_log2 = 1u;
        while ((n_head_log2 << 1) <= n_hq_u) {
            n_head_log2 <<= 1;
        }
        const float m0 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias       ) / float(n_head_log2)) : 1.0f;
        const float m1 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias * 0.5f) / float(n_head_log2)) : 1.0f;

        uint32_t flags = (logit_softcap != 0.0f ? AGX_ATTN_FLAG_SOFTCAP : 0u)
                       | (max_bias > 0.0f ? AGX_ATTN_FLAG_ALIBI : 0u)
                       | (q->type == GGML_TYPE_F16 ? AGX_ATTN_FLAG_Q_F16 : 0u)
                       | (dst->type == GGML_TYPE_F16 ? AGX_ATTN_FLAG_OUT_F16 : 0u)
                       | (epi ? (epi->extra_flags & ~(AGX_ATTN_FLAG_KV_BOUNDS | AGX_ATTN_FLAG_INLINE_REL_BIAS)) : 0u);

        agx_push_full_attn pc = {};
        pc.q_va             = base_q_va;
        pc.k_or_pt_va       = base_k_va;
        pc.v_va             = base_v_va;
        pc.q_gate_va        = (epi && epi->q_gate_va) ? epi->q_gate_va : 0ull;
        pc.out_va           = base_out_va;
        pc.n_tokens         = n_tok_b;
        pc.n_kv             = n_kv_u;
        pc.n_splits         = n_splits;
        pc.n_head_q         = n_hq_u;
        pc.n_head_kv        = n_hkv_u;
        pc.head_dim         = hdim_u;
        pc.ext_k_nb1        = static_cast<uint32_t>(k->nb[1]);
        pc.ext_k_nb2        = static_cast<uint32_t>(k->nb[2]);
        pc.ext_v_nb1        = static_cast<uint32_t>(v->nb[1]);
        pc.ext_v_nb2        = static_cast<uint32_t>(v->nb[2]);
        pc.q_nb1            = static_cast<uint32_t>(q->nb[1]);
        pc.q_nb2            = static_cast<uint32_t>(q->nb[2]);
        pc.mask_n_head_log2 = n_head_log2;
        pc.kq_scale         = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        pc.logit_softcap    = logit_softcap;
        pc.m0               = m0;
        pc.m1               = m1;
        pc.n_batches        = n_bat_u;
        pc.batch_q_nb3      = static_cast<uint32_t>(q->nb[3]);
        pc.batch_k_nb3      = static_cast<uint32_t>(k->nb[3]);
        pc.batch_v_nb3      = static_cast<uint32_t>(v->nb[3]);
        pc.batch_out_nb3    = static_cast<uint32_t>(out_nb3);
        pc.batch_qgate_nb3  = (epi && epi->q_gate_va) ? static_cast<uint32_t>(epi->q_gate_nb3) : 0u;
        pc.batch_rk3        = static_cast<uint32_t>(rk3);
        pc.batch_rv3        = static_cast<uint32_t>(rv3);
        pc.batch_mask_ne3   = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;

        if (mask) {
            pc.kq_mask_va     = base_mask_va;
            pc.ext_mask_nb1   = static_cast<uint32_t>(mask->nb[1]);
            pc.ext_mask_nb2   = (mask->ne[2] > 1) ? static_cast<uint32_t>(mask->nb[2]) : 0u;
            pc.ext_mask_ne2   = static_cast<uint32_t>(mask->ne[2]);
            pc.batch_mask_nb3 = static_cast<uint32_t>(mask->nb[3]);
            flags |= (mask->type == GGML_TYPE_F16) ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32;
        }
        if (sinks) {
            pc.sinks_va = sinks_va;
            flags |= (sinks->ne[1] > 1) ? AGX_ATTN_FLAG_SINK_PER_TOK_HEAD : AGX_ATTN_FLAG_SINK_PER_HEAD;
        }
        if (has_banded) {
            flags |= AGX_ATTN_FLAG_BANDED_REL_BIAS;
            pc.n_rel_extent    = rel_extent;
            pc.rel_table_len   = rel_t_len;
            pc.rel_table_va    = base_rtab_va;
            pc.rel_pos_pack_va = base_rpos_va;
            pc.rel_cp_off      = 0u;
            pc.rel_qp_off      = static_cast<uint32_t>(B * k->ne[1]);
            pc.rel_tm_off      = static_cast<uint32_t>(B * k->ne[1] + B * q->ne[1]);
        }
        pc.flags = flags;

        return dispatch_splitk_p1_p2(pool, stream, k_p1, n_hq_u, tot_tok, tot_tok,
                                     n_splits, n_hq_u, hdim_u, pc, post_barrier);
    }

    for (int64_t b = 0; b < B; ++b) {
        agx_attn_stage_args args = {};
        args.n_tokens      = static_cast<uint32_t>(q->ne[1]);
        args.n_kv          = static_cast<uint32_t>(k->ne[1]);
        args.n_head_q      = static_cast<uint32_t>(q->ne[2]);
        args.n_head_kv     = static_cast<uint32_t>(k->ne[2]);
        args.head_dim      = static_cast<uint32_t>(q->ne[0]);
        args.kq_scale      = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        args.max_bias      = max_bias;
        args.logit_softcap = logit_softcap;
        args.flags         = (logit_softcap != 0.0f ? AGX_ATTN_FLAG_SOFTCAP : 0u)
                           | (q->type == GGML_TYPE_F16 ? AGX_ATTN_FLAG_Q_F16 : 0u)
                           | (dst->type == GGML_TYPE_F16 ? AGX_ATTN_FLAG_OUT_F16 : 0u)
                           | (epi ? (epi->extra_flags & ~(AGX_ATTN_FLAG_KV_BOUNDS | AGX_ATTN_FLAG_INLINE_REL_BIAS)) : 0u);

        args.q_va          = base_q_va   + static_cast<uint64_t>(b) * q->nb[3];
        args.q_nb1         = static_cast<uint32_t>(q->nb[1]);
        args.q_nb2         = static_cast<uint32_t>(q->nb[2]);
        args.out_va        = base_out_va + static_cast<uint64_t>(b) * out_nb3;
        if (epi && epi->q_gate_va) {
            args.q_gate_va = epi->q_gate_va + static_cast<uint64_t>(b) * epi->q_gate_nb3;
        }
        if (epi && (epi->extra_flags & AGX_ATTN_FLAG_KV_BOUNDS) != 0u && epi->kv_bounds_va && B == 1) {
            args.flags       |= AGX_ATTN_FLAG_KV_BOUNDS;
            args.kv_bounds_va = epi->kv_bounds_va;
        }
        if (epi && (epi->extra_flags & AGX_ATTN_FLAG_INLINE_REL_BIAS) != 0u &&
            B == 1 && has_banded && epi->inline_rel_bias_va && epi->inline_rcur_va &&
            epi->inline_n_rel >= 4u && epi->inline_n_rel <= 32u) {
            args.flags             |= AGX_ATTN_FLAG_INLINE_REL_BIAS;
            args.inline_rel_bias_va = epi->inline_rel_bias_va;
            args.inline_rcur_va     = epi->inline_rcur_va;
            args.inline_n_rel       = epi->inline_n_rel;
            args.inline_bias_wtype  = epi->inline_bias_wtype;
            args.inline_bias_nb1    = epi->inline_bias_nb1;
        }
        args.ext_k_dtype   = k_dt;
        args.ext_v_dtype   = v_dt;
        args.ext_k_va      = base_k_va + static_cast<uint64_t>(b / rk3) * k->nb[3];
        args.ext_v_va      = base_v_va + static_cast<uint64_t>(b / rv3) * v->nb[3];
        args.ext_k_nb1     = static_cast<uint32_t>(k->nb[1]);
        args.ext_k_nb2     = static_cast<uint32_t>(k->nb[2]);
        args.ext_v_nb1     = static_cast<uint32_t>(v->nb[1]);
        args.ext_v_nb2     = static_cast<uint32_t>(v->nb[2]);

        if (mask) {
            args.kq_mask_va   = base_mask_va + static_cast<uint64_t>(b % mask->ne[3]) * mask->nb[3];
            args.ext_mask_nb1 = static_cast<uint32_t>(mask->nb[1]);
            args.ext_mask_nb2 = (mask->ne[2] > 1) ? static_cast<uint32_t>(mask->nb[2]) : 0u;
            args.ext_mask_ne2 = static_cast<uint32_t>(mask->ne[2]);
            args.flags       |= (mask->type == GGML_TYPE_F16) ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32;
        }
        if (sinks) {
            if (sinks->ne[1] > 1) {
                args.sinks_va = sinks_va + static_cast<uint64_t>(b * q->ne[1] * q->ne[2]) * sizeof(float);
                args.flags   |= AGX_ATTN_FLAG_SINK_PER_TOK_HEAD;
            } else {
                args.sinks_va = sinks_va;
                args.flags   |= AGX_ATTN_FLAG_SINK_PER_HEAD;
            }
        }
        if (has_banded) {
            args.flags           |= AGX_ATTN_FLAG_BANDED_REL_BIAS;
            args.n_rel_extent     = rel_extent;
            args.rel_table_len    = rel_t_len;
            args.rel_table_va     = base_rtab_va + static_cast<uint64_t>(b * q->ne[1] * q->ne[2] * rtab->ne[0]) * sizeof(float);
            args.rel_pos_pack_va  = base_rpos_va;
            args.rel_cp_off       = static_cast<uint32_t>(b * k->ne[1]);
            args.rel_qp_off       = static_cast<uint32_t>(B * k->ne[1] + b * q->ne[1]);
            args.rel_tm_off       = static_cast<uint32_t>(B * k->ne[1] + B * q->ne[1] + b * n_tiles64 * 2u);
        }

        const agx_barrier_mode b_bar = (b + 1 == B) ? post_barrier : AGX_BARRIER_NONE;
        if (!agx_kv_hybrid_dispatch_full_attn(pool, stream, args, b_bar)) {
            return false;
        }
    }
    return true;
}

extern "C" bool agx_kv_hybrid_dispatch_fa_d256_sparse_mma(agx_kv_hybrid_pool *            pool,
                                               agx_cdm_stream *                stream,
                                               const struct ggml_tensor *      dst,
                                               const agx_ggml_flash_attn_epi * epi,
                                               uint64_t                        idx_va,
                                               uint32_t                        k_sel,
                                               uint32_t                        idx_nb1,
                                               uint32_t                        idx_nb2,
                                               uint32_t                        idx_nb3,
                                               uint32_t                        idx_is_u16,
                                               agx_barrier_mode                post_barrier) {
    if (!pool || !stream || !dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q     = dst->src[0]; // [256, N, Hq, B]
    const ggml_tensor * k     = dst->src[1]; // [256, KV, Hkv, B]
    const ggml_tensor * v     = dst->src[2]; // [256, KV, Hkv, B]
    const ggml_tensor * mask  = (idx_va != 0ull) ? nullptr : dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!q || !k || !v || q->ne[0] != 256) return false;
    const uint32_t n_hq_u  = static_cast<uint32_t>(q->ne[2]);
    const uint32_t n_hkv_u = static_cast<uint32_t>(k->ne[2]);
    if (n_hkv_u == 0u || (n_hq_u % n_hkv_u) != 0u || ((n_hq_u / n_hkv_u) % 8u) != 0u) {
        return false;
    }
    const uint32_t kt = (k->type == GGML_TYPE_F16) ? 0u : (k->type == GGML_TYPE_Q8_0) ? 1u : (k->type == GGML_TYPE_F32) ? 2u : 99u;
    const uint32_t vt = (v->type == GGML_TYPE_F16) ? 0u : (v->type == GGML_TYPE_Q8_0) ? 1u : (v->type == GGML_TYPE_F32) ? 2u : 99u;
    if (kt >= 3u || vt >= 3u) return false;
    const bool out_f16 = (dst->type == GGML_TYPE_F16) || (epi && (epi->extra_flags & AGX_ATTN_FLAG_OUT_F16) != 0u);
    const agx_kernel * k_p1 = get_d256_sparse_p1_kernel(pool, kt, vt, out_f16 ? 1u : 0u);
    if (!k_p1) return false;

    float scale = 0.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    // NOTE: fa_d256_sparse_mma.comp already divides s0 / pc.logit_softcap inside tanh(); do NOT pre-divide scale!
    uint32_t n_head_log2 = 1u;
    while ((n_head_log2 << 1u) <= n_hq_u) n_head_log2 <<= 1u;
    const float m0 = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float m1 = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2 * 2u));

    const uint32_t n_tok_u = static_cast<uint32_t>(q->ne[1]);
    const uint32_t n_kv_u  = static_cast<uint32_t>(k->ne[1]);
    const uint32_t n_bat_u = static_cast<uint32_t>(q->ne[3]);
    const uint32_t tot_tok = n_tok_u * n_bat_u;
    const uint32_t hq_grps = n_hq_u / 8u;
    const uint32_t eff_k   = (idx_va != 0ull) ? k_sel : n_kv_u;

    uint32_t n_splits = 1u;
    if (tot_tok * hq_grps < 64u && eff_k >= 256u) {
        const uint32_t want = (64u + tot_tok * hq_grps - 1u) / std::max(tot_tok * hq_grps, 1u);
        n_splits = std::min<uint32_t>(want, std::min<uint32_t>(16u, (eff_k + 127u) / 128u));
        if (n_splits < 2u) n_splits = 1u;
    }

    const bool custom_qg_strides = epi && ((epi->extra_flags & AGX_ATTN_FLAG_INLINE_REL_BIAS) == 0u) &&
                                   epi->inline_bias_nb1 != 0u && epi->inline_n_rel != 0u;
    // NOTE: In fa_d256_sparse_mma.comp, qg_nb1 = head stride (h_q), qg_nb2 = token stride (tok)!
    const uint32_t qg_head_stride = custom_qg_strides ? epi->inline_bias_nb1 : (256u * 4u);
    const uint32_t qg_tok_stride  = custom_qg_strides ? epi->inline_n_rel    : (n_hq_u * 256u * 4u);

    const uint64_t base_out_va = (epi && epi->out_va) ? epi->out_va : agx_tensor_gpu_va(dst);
    const uint64_t out_nb3     = (epi && epi->out_va) ? epi->out_nb3 : static_cast<uint64_t>(dst->nb[3]);

    agx_push_fa_d256_sparse pc = {};
    pc.q_va          = agx_tensor_gpu_va(q);
    pc.k_va          = agx_tensor_gpu_va(k);
    pc.v_va          = agx_tensor_gpu_va(v);
    pc.idx_va        = idx_va;
    pc.mask_va       = mask ? agx_tensor_gpu_va(mask) : 0ull;
    pc.sinks_va      = sinks ? agx_tensor_gpu_va(sinks) : 0ull;
    pc.qgate_va      = (epi && epi->q_gate_va) ? epi->q_gate_va : 0ull;
    pc.out_va        = base_out_va;
    pc.n_tokens      = n_tok_u;
    pc.n_kv          = n_kv_u;
    pc.k_sel         = k_sel;
    pc.n_head_q      = n_hq_u;
    pc.n_head_kv     = n_hkv_u;
    pc.n_batches     = n_bat_u;
    pc.n_splits      = n_splits;
    pc.rk3           = static_cast<uint32_t>(std::max<int64_t>(1, q->ne[3] / std::max<int64_t>(1, k->ne[3])));
    pc.rv3           = static_cast<uint32_t>(std::max<int64_t>(1, q->ne[3] / std::max<int64_t>(1, v->ne[3])));
    pc.idx_nb1       = idx_nb1;
    pc.idx_nb2       = idx_nb2;
    pc.idx_nb3       = idx_nb3;
    pc.idx_is_u16    = idx_is_u16;
    pc.mask_ne2      = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
    pc.mask_ne3      = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
    pc.mask_is_f32   = (mask && mask->type == GGML_TYPE_F32) ? 1u : 0u;
    pc.sinks_per_tok = (sinks && sinks->ne[1] > 1) ? 1u : 0u;
    pc.q_nb1         = static_cast<uint32_t>(q->nb[1]);
    pc.q_nb2         = static_cast<uint32_t>(q->nb[2]);
    pc.q_nb3         = static_cast<uint32_t>(q->nb[3]);
    pc.k_nb1         = static_cast<uint32_t>(k->nb[1]);
    pc.k_nb2         = static_cast<uint32_t>(k->nb[2]);
    pc.k_nb3         = static_cast<uint32_t>(k->nb[3]);
    pc.v_nb1         = static_cast<uint32_t>(v->nb[1]);
    pc.v_nb2         = static_cast<uint32_t>(v->nb[2]);
    pc.v_nb3         = static_cast<uint32_t>(v->nb[3]);
    pc.m_nb1         = mask ? static_cast<uint32_t>(mask->nb[1]) : 0u;
    pc.m_nb2         = mask ? static_cast<uint32_t>(mask->nb[2]) : 0u;
    pc.m_nb3         = mask ? static_cast<uint32_t>(mask->nb[3]) : 0u;
    pc.qg_nb1        = qg_head_stride;
    pc.qg_nb2        = qg_tok_stride;
    pc.qg_nb3        = (epi && epi->q_gate_va) ? static_cast<uint32_t>(epi->q_gate_nb3) : 0u;
    pc.out_nb3       = static_cast<uint32_t>(out_nb3);
    pc.scale         = scale;
    pc.logit_softcap = logit_softcap;
    pc.max_bias      = max_bias;
    pc.m0            = m0;
    pc.m1            = m1;
    pc.n_head_log2   = n_head_log2;

    if (n_splits == 1u) {
        return agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
    }
    if (!ensure_split_partial_bo(pool, 2u * tot_tok, n_hq_u, n_splits)) {
        return false;
    }
    const agx_kernel * k_p2 = get_d256_sparse_p2_kernel(pool, out_f16 ? 1u : 0u);
    if (!k_p2) return false;
    pc.partial_va = pool->split_partial_bo->gpu_va + AGX_SPLIT_CNT_RESERVE_B;
    if (!agx_cdm_dispatch(stream, k_p1, hq_grps, tot_tok, n_splits, &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }
    return agx_cdm_dispatch(stream, k_p2, n_hq_u, tot_tok, 1u, &pc, sizeof(pc), post_barrier);
}

bool agx_kv_hybrid_dispatch_ggml_flash_attn(agx_kv_hybrid_pool *       pool,
                                            agx_cdm_stream *           stream,
                                            const struct ggml_tensor * dst,
                                            agx_barrier_mode           post_barrier) {
    return agx_kv_hybrid_dispatch_ggml_flash_attn_ext(pool, stream, dst, nullptr, post_barrier);
}
