#pragma once

#include <cstdint>
#include <cstdlib>

// ============================================================================
// Wave 50: M=2..8 Verify GPU Optimization Bitmask (`GGML_AGX_W50_M48`)
//   0x00 = exact 776fab0d4 baseline
//   0x01 = Bit 0: Direct-FP16 M8_DIRECT MMA for W_o (M=5..8, fixes M=5 cliff)
//                 & fused NVFP4 LM Head + Softcap (M=2..8, fixes M=4 cliff)
//   0x02 = Bit 1: 24-head parallel rel_bias_table for M=2..8 (256B LDS, ActSG=32)
//   0x04 = Bit 2: Grouped MoE (m8grp) for M=6..8 + fast findLSB grouping
//   0x08 = Bit 3: Scalar-register single-wave hm3.rtr (64x256T) & hm4.s2 (96x256T)
// ============================================================================
static inline uint32_t agx_w50_m48_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W50_M48");
        if (!e || !*e) return 0x0Fu;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}

// ============================================================================
// Wave 51: M=2..8 Grouped MoE (`m8grp`) Optimization Bitmask (`GGML_AGX_W51_MOE`)
//   0x00 = exact 95d230f85 baseline
//   0x01 = Bit 0: 64T (2-SG) parallel coalesced `moe_group_m8_w51` (24 GPR32, 411 inst)
//   0x04 = Bit 2: Enable `m8grp` for M=4..8 (extends W50's M=6..8 down to M=4..5)
//   Default = 0x05 (bits 0 + 2; -0.8 to -1.4 ms unprofiled at M=4 & -1.1 ms at M=8)
// ============================================================================
static inline uint32_t agx_w51_moe_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W51_MOE");
        if (!e || !*e) return 0x05u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}

// ============================================================================
// Wave 52: M=2..8 Non-MoE GPU Bloat Killer Bitmask (`GGML_AGX_W52_NONMOE`)
//   0x00 = exact ff6777f43 baseline
//   0x01 = Bit 0: Lean 512T scalar-reg Q8_0_8BLK attn_in for M=2..8 (32 rows/WG)
//   0x02 = Bit 1: 256T (28.8 SGs/core) direct-FP16 NVFP4 W_o for M=2..8
//   0x04 = Bit 2: Parallel (9|10, M, 1) x 256T W45-style hm3.s0 / hm4.s0 M=2..8
//   0x08 = Bit 3: 1-wave 256T parallel-rollback qkv_prep for M=5..8
//   Default = 0x0F (all 4 silicon-gated levers enabled; -0.48 to -1.89 ms/step)
// ============================================================================
static inline uint32_t agx_w52_nonmoe_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W52_NONMOE");
        if (!e || !*e) return 0x0Fu;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}

// ============================================================================
// Wave 55: Direct-Register AGX3B `f32matmad8x8` (`simdgroup_matrix`) Bitmask
//   (`GGML_AGX_W55_MMA`, default 0x01; 0x00 = exact 476147701 baseline)
//   0x01 = Bit 0: Direct-reg ZERO-SRAM-K-loop 8-way Split-K `f32matmad8x8` W_o
//                 (NVFP4, M=2..8; 46 GPR32, 0:0 spills, -0.53 ms W_o / -0.78 ms/step M=8)
// ============================================================================
static inline uint32_t agx_w55_mma_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W55_MMA");
        if (!e || !*e) return 0x01u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}

struct agx_w50_nvfp4_mma_push {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float    softcap;
    float    inv_softcap;
    uint32_t pad0;
};
static_assert(sizeof(agx_w50_nvfp4_mma_push) == 56, "agx_w50_nvfp4_mma_push must be 56B");

// ============================================================================
// Wave 46: Specialized M=2..8 Verify Shaders (DSpark MTP Fastpath)
// ============================================================================
// 1. agx_moe_s6_m48_dedup_nvfp4_w46:
//    - Direct zero-indirect, zero-meta_bo, 4-way warp-ballot deduped NVFP4 Stage 6
//      (Down projection) for M=2..8 (n_slots = M * top_k <= 64).
//    - 32T (1 SG/WG), 0 SRAM, 0 WG barriers, GPR32 <= 52 -> FULL ActSG=32, 0:0 spills!
//    - Reads each unique expert's W_down ONCE per up to 4 shared slots across M=2..8
//      tokens (cuts W_down DRAM traffic by ~40% at M=4 and ~55% at M=8 vs w15b_s6_m24).
//    - Writes exact `precise float(acc * s2)` to SLC-resident F32 down_bo[slot, N];
//      paired with 32T `moe_down_reduce_f32_m8_w41` for 0-ULP sequential weighted sum!

[[maybe_unused]] static const char * k_agx_moe_s6_m48_dedup_nvfp4_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

struct AgxNvfp4Supertile {
    uint16_t d[64];
    uvec4    qs[64];
};

layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer AgxBufNvfp4ST {
    AgxNvfp4Supertile st[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4)   readonly  buffer BufI32R      { int   d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)   readonly  buffer AgxBufF32R   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)   writeonly buffer AgxBufF32W   { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)  readonly  buffer AgxBufM24U4R { uvec4 v[]; };

layout(push_constant, scalar) uniform PushMoe {
    uint64_t header_va;
    uint64_t buckets_va;
    uint64_t sorted_tok_va;
    uint64_t sorted_kslot_va;
    uint64_t sorted_w_va;
    uint64_t x_va;
    uint64_t w_gate_va;
    uint64_t w_up_va;
    uint64_t y_va;
    uint64_t w_slice_B;
    uint     K;
    uint     N;
    uint     n_ff;
    uint     top_k;
    uint     flags;
    float    situ_beta;
    float    situ_linear_beta;
    uint     ids_row_stride;
    uint64_t w_scale_va;
} pc;

f16vec2 agx_e2m1_swar2_to_f16vec2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

float agx_ue4m3_to_f32(uint u) {
    uint u7 = u & 0x7Fu;
    float sub_v  = float(u7) * (1.0 / 512.0);
    float norm_v = uintBitsToFloat(0x3C000000u + (u7 << 20));
    float val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? 0.0 : val;
}

float16_t s6_dot1_u4(uint w32, uvec4 p) {
    const f16vec2 a0 = unpackFloat2x16(p.x), a1 = unpackFloat2x16(p.y);
    const f16vec2 a2 = unpackFloat2x16(p.z), a3 = unpackFloat2x16(p.w);
    f16vec2 s = agx_e2m1_swar2_to_f16vec2(w32) * f16vec2(a0.x, a2.x);
    s = fma(agx_e2m1_swar2_to_f16vec2(w32 >> 4),  f16vec2(a0.y, a2.y), s);
    s = fma(agx_e2m1_swar2_to_f16vec2(w32 >> 8),  f16vec2(a1.x, a3.x), s);
    s = fma(agx_e2m1_swar2_to_f16vec2(w32 >> 12), f16vec2(a1.y, a3.y), s);
    return s.x + s.y;
}

void s6_dot2_u4(uint w32, uvec4 p0, uvec4 p1, inout float16_t s0, inout float16_t s1) {
    const f16vec2 a0 = unpackFloat2x16(p0.x), a1 = unpackFloat2x16(p0.y);
    const f16vec2 a2 = unpackFloat2x16(p0.z), a3 = unpackFloat2x16(p0.w);
    const f16vec2 b0 = unpackFloat2x16(p1.x), b1 = unpackFloat2x16(p1.y);
    const f16vec2 b2 = unpackFloat2x16(p1.z), b3 = unpackFloat2x16(p1.w);
    f16vec2 w  = agx_e2m1_swar2_to_f16vec2(w32);
    f16vec2 r0 = w * f16vec2(a0.x, a2.x);
    f16vec2 r1 = w * f16vec2(b0.x, b2.x);
    w  = agx_e2m1_swar2_to_f16vec2(w32 >> 4);
    r0 = fma(w, f16vec2(a0.y, a2.y), r0);
    r1 = fma(w, f16vec2(b0.y, b2.y), r1);
    w  = agx_e2m1_swar2_to_f16vec2(w32 >> 8);
    r0 = fma(w, f16vec2(a1.x, a3.x), r0);
    r1 = fma(w, f16vec2(b1.x, b3.x), r1);
    w  = agx_e2m1_swar2_to_f16vec2(w32 >> 12);
    r0 = fma(w, f16vec2(a1.y, a3.y), r0);
    r1 = fma(w, f16vec2(b1.y, b3.y), r1);
    s0 += r0.x + r0.y;
    s1 += r1.x + r1.y;
}

void s6_dot_1tok_u4(f16vec2 w0, f16vec2 w1, f16vec2 w2, f16vec2 w3, uvec4 p, inout float16_t s) {
    const f16vec2 a0 = unpackFloat2x16(p.x), a1 = unpackFloat2x16(p.y);
    const f16vec2 a2 = unpackFloat2x16(p.z), a3 = unpackFloat2x16(p.w);
    f16vec2 r = w0 * f16vec2(a0.x, a2.x);
    r = fma(w1, f16vec2(a0.y, a2.y), r);
    r = fma(w2, f16vec2(a1.x, a3.x), r);
    r = fma(w3, f16vec2(a1.y, a3.y), r);
    s += r.x + r.y;
}

void s6_nvfp4_4way_st(uint16_t dp, uvec4 qs, AgxBufM24U4R x_buf8,
                      uint c0, uint c1, uint c2, uint c3,
                      inout float a0, inout float a1, inout float a2, inout float a3) {
    [[dont_unroll]] for (uint h = 0u; h < 2u; ++h) {
        const uint w_a = (h == 0u) ? qs.x : qs.z;
        const uint w_b = (h == 0u) ? qs.y : qs.w;
        float16_t s0 = float16_t(0.0), s1 = float16_t(0.0), s2 = float16_t(0.0), s3 = float16_t(0.0);
        [[dont_unroll]] for (uint st = 0u; st < 2u; ++st) {
            const uint w32 = (st == 0u) ? w_a : w_b;
            const uint off = (h << 1u) + st;
            const f16vec2 w0 = agx_e2m1_swar2_to_f16vec2(w32);
            const f16vec2 w1 = agx_e2m1_swar2_to_f16vec2(w32 >> 4);
            const f16vec2 w2 = agx_e2m1_swar2_to_f16vec2(w32 >> 8);
            const f16vec2 w3 = agx_e2m1_swar2_to_f16vec2(w32 >> 12);
            s6_dot_1tok_u4(w0, w1, w2, w3, x_buf8.v[c0 + off], s0);
            s6_dot_1tok_u4(w0, w1, w2, w3, x_buf8.v[c1 + off], s1);
            s6_dot_1tok_u4(w0, w1, w2, w3, x_buf8.v[c2 + off], s2);
            s6_dot_1tok_u4(w0, w1, w2, w3, x_buf8.v[c3 + off], s3);
        }
        const float sc = agx_ue4m3_to_f32((h == 0u) ? (uint(dp) & 0xFFu) : (uint(dp) >> 8));
        a0 = fma(float(s0), sc, a0); a1 = fma(float(s1), sc, a1);
        a2 = fma(float(s2), sc, a2); a3 = fma(float(s3), sc, a3);
    }
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint slot_id  = gl_WorkGroupID.x;
    const uint wg_row   = gl_WorkGroupID.z;
    const uint n_tokens = uint(pc.header_va);
    const uint n_slots  = n_tokens * pc.top_k;
    if (slot_id >= n_slots || wg_row * 16u >= pc.N) {
        return;
    }

    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const bool contig_ids = (ids_stride == pc.top_k);
    const uint k_shift    = uint(findLSB(pc.top_k));
    const uint k_mask     = pc.top_k - 1u;

    BufI32R ids_b = BufI32R(pc.buckets_va);
    int e_lo = -1;
    if (lane < n_slots) {
        const uint idx = contig_ids ? lane : ((lane >> k_shift) * ids_stride + (lane & k_mask));
        const int  r0  = ids_b.d[idx];
        if (r0 >= 0 && uint(r0) < pc.n_ff) {
            e_lo = r0;
        }
    }
    int e_hi = -1;
    const uint lane_hi = lane + 32u;
    if (lane_hi < n_slots) {
        const uint idx = contig_ids ? lane_hi : ((lane_hi >> k_shift) * ids_stride + (lane_hi & k_mask));
        const int  r0  = ids_b.d[idx];
        if (r0 >= 0 && uint(r0) < pc.n_ff) {
            e_hi = r0;
        }
    }
    const int raw_eid = (slot_id < 32u)
        ? subgroupBroadcast(e_lo, slot_id)
        : subgroupBroadcast(e_hi, slot_id - 32u);
    if (raw_eid < 0) {
        return;
    }

    const uint m_lo  = subgroupBallot(e_lo == raw_eid).x;
    const uint m_hi  = (n_slots > 32u) ? subgroupBallot(e_hi == raw_eid).x : 0u;
    const uint prior = (slot_id < 32u)
        ? bitCount(m_lo & ((1u << slot_id) - 1u))
        : (bitCount(m_lo) + bitCount(m_hi & ((1u << (slot_id - 32u)) - 1u)));
    if ((prior & 3u) != 0u) {
        return;
    }

    uint r_lo = (slot_id < 32u) ? (m_lo & ((~1u) << slot_id)) : 0u;
    uint r_hi = (slot_id < 32u) ? m_hi : (m_hi & ((~1u) << (slot_id - 32u)));
    uint cnt  = 1u;
    uint sl1  = slot_id;
    if (r_lo != 0u)      { sl1 = uint(findLSB(r_lo));       r_lo &= (r_lo - 1u); cnt = 2u; }
    else if (r_hi != 0u) { sl1 = 32u + uint(findLSB(r_hi)); r_hi &= (r_hi - 1u); cnt = 2u; }
    uint sl2  = sl1;
    if (r_lo != 0u)      { sl2 = uint(findLSB(r_lo));       r_lo &= (r_lo - 1u); cnt = 3u; }
    else if (r_hi != 0u) { sl2 = 32u + uint(findLSB(r_hi)); r_hi &= (r_hi - 1u); cnt = 3u; }
    uint sl3  = sl2;
    if (r_lo != 0u)      { sl3 = uint(findLSB(r_lo));                            cnt = 4u; }
    else if (r_hi != 0u) { sl3 = 32u + uint(findLSB(r_hi));                      cnt = 4u; }

    const uint nb_k   = pc.K >> 6;
    const uint st_b   = (wg_row >> 1) * nb_k;
    const uint st_end = st_b + nb_k;
    const uint l_idx  = (wg_row & 1u) * 32u + lane;
    const uint K8     = pc.K >> 3;
    const uint kh_c8  = (lane & 1u) * 4u;
    AgxBufM24U4R  x_buf8 = AgxBufM24U4R(pc.x_va);
    AgxBufNvfp4ST st_buf = AgxBufNvfp4ST(pc.w_gate_va + uint64_t(raw_eid) * pc.w_slice_B);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (cnt == 1u) {
        if (nb_k > 0u) {
            uint     col8 = slot_id * K8 + kh_c8;
            uint16_t dp   = st_buf.st[st_b].d[l_idx];
            uvec4    qs   = st_buf.st[st_b].qs[l_idx];
            for (uint st = st_b; st < st_end; ++st) {
                float16_t d0 = s6_dot1_u4(qs.x, x_buf8.v[col8 + 0u]);
                d0 += s6_dot1_u4(qs.y, x_buf8.v[col8 + 1u]);
                a0 = fma(float(d0), agx_ue4m3_to_f32(uint(dp) & 0xFFu), a0);
                const uint qz  = qs.z;
                const uint qw  = qs.w;
                const uint dhi = uint(dp) >> 8;
                if (st + 1u < st_end) {
                    dp = st_buf.st[st + 1u].d[l_idx];
                    qs = st_buf.st[st + 1u].qs[l_idx];
                }
                float16_t d1 = s6_dot1_u4(qz, x_buf8.v[col8 + 2u]);
                d1 += s6_dot1_u4(qw, x_buf8.v[col8 + 3u]);
                a0 = fma(float(d1), agx_ue4m3_to_f32(dhi), a0);
                col8 += 8u;
            }
        }
    } else if (cnt == 2u) {
        if (nb_k > 0u) {
            uint     c0 = slot_id * K8 + kh_c8;
            uint     c1 = sl1     * K8 + kh_c8;
            uint16_t dp = st_buf.st[st_b].d[l_idx];
            uvec4    qs = st_buf.st[st_b].qs[l_idx];
            for (uint st = st_b; st < st_end; ++st) {
                float16_t s0 = float16_t(0.0), s1 = float16_t(0.0);
                s6_dot2_u4(qs.x, x_buf8.v[c0 + 0u], x_buf8.v[c1 + 0u], s0, s1);
                s6_dot2_u4(qs.y, x_buf8.v[c0 + 1u], x_buf8.v[c1 + 1u], s0, s1);
                const float sc0 = agx_ue4m3_to_f32(uint(dp) & 0xFFu);
                a0 = fma(float(s0), sc0, a0);
                a1 = fma(float(s1), sc0, a1);
                const uint qz  = qs.z;
                const uint qw  = qs.w;
                const uint dhi = uint(dp) >> 8;
                if (st + 1u < st_end) {
                    dp = st_buf.st[st + 1u].d[l_idx];
                    qs = st_buf.st[st + 1u].qs[l_idx];
                }
                s0 = float16_t(0.0); s1 = float16_t(0.0);
                s6_dot2_u4(qz, x_buf8.v[c0 + 2u], x_buf8.v[c1 + 2u], s0, s1);
                s6_dot2_u4(qw, x_buf8.v[c0 + 3u], x_buf8.v[c1 + 3u], s0, s1);
                const float sc1 = agx_ue4m3_to_f32(dhi);
                a0 = fma(float(s0), sc1, a0);
                a1 = fma(float(s1), sc1, a1);
                c0 += 8u; c1 += 8u;
            }
        }
    } else {
        uint c0 = slot_id * K8 + kh_c8;
        uint c1 = sl1     * K8 + kh_c8;
        uint c2 = sl2     * K8 + kh_c8;
        uint c3 = sl3     * K8 + kh_c8;
        for (uint st = st_b; st < st_end; ++st) {
            s6_nvfp4_4way_st(st_buf.st[st].d[l_idx], st_buf.st[st].qs[l_idx],
                             x_buf8, c0, c1, c2, c3, a0, a1, a2, a3);
            c0 += 8u; c1 += 8u; c2 += 8u; c3 += 8u;
        }
    }

    a0 += subgroupShuffleXor(a0, 1u);
    if (cnt >= 2u) a1 += subgroupShuffleXor(a1, 1u);
    if (cnt >= 3u) a2 += subgroupShuffleXor(a2, 1u);
    if (cnt >= 4u) a3 += subgroupShuffleXor(a3, 1u);

    const uint ep_row = wg_row * 16u + (lane >> 1);
    if ((lane & 1u) == 0u && ep_row < pc.N) {
        const float s2 = (pc.w_scale_va != 0ul) ? AgxBufF32R(pc.w_scale_va).v[uint(raw_eid)] : 1.0f;
        AgxBufF32W yb  = AgxBufF32W(pc.y_va);
        precise float sc0 = a0 * s2; yb.v[slot_id * pc.N + ep_row] = sc0;
        if (cnt >= 2u) { precise float sc1 = a1 * s2; yb.v[sl1 * pc.N + ep_row] = sc1; }
        if (cnt >= 3u) { precise float sc2 = a2 * s2; yb.v[sl2 * pc.N + ep_row] = sc2; }
        if (cnt >= 4u) { precise float sc3 = a3 * s2; yb.v[sl3 * pc.N + ep_row] = sc3; }
    }
}
)GLSL";

// ============================================================================
// Wave 50 Bit 0 (0x01): Direct-FP16 M8_DIRECT 8x8 MMA NVFP4_32x16 GEMM
//   - WG_N=32 (64T, 2 SGs): W_o M=5..8 (fixes M=5 full_x_m8==false cliff!)
//   - WG_N=64 (128T, 4 SGs, SOFTCAP_EPILOGUE=1): Fused LM Head + Softcap M=2..8
//     (fixes M=4 cliff & eliminates softcap_argmax + STRONG_USC + DRAM roundtrip!)
//   - Zero dynamic-indexed local arrays, zero K-loop branching (clamped col < M),
//     direct FP16 X loads (half X bandwidth, zero F32->F16 cast), 2,176 B SRAM!

// ============================================================================
// Wave 50 Bit 1 (0x02): 24-Head-Parallel 2-Token-Fused RelBias Table (M=2..8)
//   - Grid: (ceil(eff_rows/128), ceil(M/2), 24), Local: (128, 1, 1)
//   - Replaces serial 24-head w12_rel_bias_table_m (6.1 KB SRAM, vec4 w[8])
//     with 256 B LDS (sh_r0[8] + sh_r1[8]), scalar a0/a1 -> GPR32 <= 30, ActSG=32!
// ============================================================================
[[maybe_unused]] static const char * k_agx_w50_rel_bias_table_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  buffer BufF32                 { float    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32   { float    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4  { vec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32   { int      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufU32   { uint     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly buffer ConstBufU16   { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly buffer ConstBufI8    { int8_t   v[]; };

#define QKV_FLAG_IS_FULL_ATTN (1u << 0)

struct QkvPrepDesc {
    uint64_t q_raw_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t r_raw_va;
    uint64_t sinks_va;
    uint64_t qgate_raw_va;
    uint64_t qgate_compact_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;

    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;

    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t k_cell_va;
    uint64_t v_cell_va;

    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;

    uint64_t q_out_va;
    uint64_t r_out_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_out_va;

    uint     q_raw_stride_f32;
    uint     k_raw_stride_f32;
    uint     v_raw_stride_f32;
    uint     r_raw_stride_f32;
    uint     sinks_stride_f32;
    uint     r_nb1_f32;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     k_store_nb1_B;
    uint     v_store_nb1_B;
    uint     k_ids_nb0_B;
    uint     v_ids_nb0_B;
    uint     n_tokens;
    uint     n_conv;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     n_kv_mask_stride;
    uint     rpos_nb1_B;
    uint     bmask_nb1_B;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     flags;
    uint     r_splits;
    float    conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DescBuf {
    QkvPrepDesc d;
};

layout(push_constant) uniform PushArgs {
    uint64_t desc_va;
    uint64_t dst_va;
    uint64_t sinks_dst_va;
    uint     eff_rows;
    uint     pad0;
} pc;

#define Q_FLD(f) (DescBuf(pc.desc_va).d.f)

shared vec4 sh_r0[8]; // 128 B
shared vec4 sh_r1[8]; // 128 B (256 B total -> ActSG=32!)

void dot_rel_bias_2tok(uint64_t b_va, uint wt, uint n_rel, bool has_t1, out float a0, out float a1) {
    a0 = 0.0;
    a1 = 0.0;
    if (wt == 2u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            const vec4 w0 = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
            const vec4 w1 = vec4(
                uintBitsToFloat((p.z & 0xFFFFu) << 16u),
                uintBitsToFloat(p.z & 0xFFFF0000u),
                uintBitsToFloat((p.w & 0xFFFFu) << 16u),
                uintBitsToFloat(p.w & 0xFFFF0000u));
            a0 += dot(w0, sh_r0[p_i * 2u + 0u]) + dot(w1, sh_r0[p_i * 2u + 1u]);
            if (has_t1) {
                a1 += dot(w0, sh_r1[p_i * 2u + 0u]) + dot(w1, sh_r1[p_i * 2u + 1u]);
            }
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            const float wk = uintBitsToFloat(uint(ConstBufU16(b_va).v[k]) << 16u);
            a0 += wk * sh_r0[k >> 2u][k & 3u];
            if (has_t1) a1 += wk * sh_r1[k >> 2u][k & 3u];
        }
    } else if (wt == 1u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            const vec4 w0 = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
            const vec4 w1 = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
            a0 += dot(w0, sh_r0[p_i * 2u + 0u]) + dot(w1, sh_r0[p_i * 2u + 1u]);
            if (has_t1) {
                a1 += dot(w0, sh_r1[p_i * 2u + 0u]) + dot(w1, sh_r1[p_i * 2u + 1u]);
            }
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            const float wk = unpackHalf2x16(uint(ConstBufU16(b_va).v[k])).x;
            a0 += wk * sh_r0[k >> 2u][k & 3u];
            if (has_t1) a1 += wk * sh_r1[k >> 2u][k & 3u];
        }
    } else if (wt == 0u) {
        const uint n4 = n_rel >> 2u;
        ConstBufVec4 bb = ConstBufVec4(b_va);
        for (uint g = 0u; g < n4; ++g) {
            const vec4 wg = bb.v[g];
            a0 += dot(wg, sh_r0[g]);
            if (has_t1) a1 += dot(wg, sh_r1[g]);
        }
        for (uint k = n4 * 4u; k < n_rel; ++k) {
            const float wk = ConstBufF32(b_va).v[k];
            a0 += wk * sh_r0[k >> 2u][k & 3u];
            if (has_t1) a1 += wk * sh_r1[k >> 2u][k & 3u];
        }
    } else if (wt == 4u) {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint g = 0u; g < 8u; ++g) {
            if ((g << 2u) < n_rel) {
                const uint pk = ConstBufU32(b_va + 16ul).v[g];
                const vec4 wg = vec4(
                    float(bitfieldExtract(int(pk),  0, 8)),
                    float(bitfieldExtract(int(pk),  8, 8)),
                    float(bitfieldExtract(int(pk), 16, 8)),
                    float(bitfieldExtract(int(pk), 24, 8))) * ds;
                a0 += dot(wg, sh_r0[g]);
                if (has_t1) a1 += dot(wg, sh_r1[g]);
            }
        }
    } else {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint k = 0u; k < n_rel; ++k) {
            const float wk = float(ConstBufI8(b_va + 2ul).v[k]) * ds;
            a0 += wk * sh_r0[k >> 2u][k & 3u];
            if (has_t1) a1 += wk * sh_r1[k >> 2u][k & 3u];
        }
    }
}

void main() {
    const uint tid   = gl_LocalInvocationID.x;
    const uint h     = gl_WorkGroupID.z;
    const uint n_tok = Q_FLD(n_tokens);
    const uint tok0  = gl_WorkGroupID.y * 2u;
    if (h >= 24u || tok0 >= n_tok) return;
    const bool has_t1 = (tok0 + 1u < n_tok);

    const uint n_rel   = min(Q_FLD(n_rel), 32u);
    const bool is_full = (Q_FLD(flags) & QKV_FLAG_IS_FULL_ATTN) != 0u;
    if (tid < 32u) {
        const float    rel_clip = Q_FLD(rel_clip);
        const uint     r_str    = Q_FLD(r_raw_stride_f32);
        const uint64_t r_raw_va = Q_FLD(r_raw_va);
        const float lm0 = is_full
            ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok0]) + 1.0) * Q_FLD(inv_log_floor))))
            : 1.0;
        const float rc = (tid < n_rel) ? ConstBufF32(Q_FLD(r_clip_va)).v[h * n_rel + tid] : 0.0;
        const float rv0 = (tid < n_rel) ? (ConstBufF32(r_raw_va).v[tok0 * r_str + h * n_rel + tid] * rc) : 0.0;
        const float sc0 = (rel_clip / max(sqrt(subgroupAdd(rv0 * rv0)), rel_clip)) * lm0;
        sh_r0[tid >> 2u][tid & 3u] = rv0 * sc0;
        if (has_t1) {
            const float lm1 = is_full
                ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok0 + 1u]) + 1.0) * Q_FLD(inv_log_floor))))
                : 1.0;
            const float rv1 = (tid < n_rel) ? (ConstBufF32(r_raw_va).v[(tok0 + 1u) * r_str + h * n_rel + tid] * rc) : 0.0;
            const float sc1 = (rel_clip / max(sqrt(subgroupAdd(rv1 * rv1)), rel_clip)) * lm1;
            sh_r1[tid >> 2u][tid & 3u] = rv1 * sc1;
        }
    }
    if (gl_WorkGroupID.x == 0u && h == 0u && tid < 24u && pc.sinks_dst_va != 0ul) {
        const uint64_t sk_va = Q_FLD(sinks_va);
        const uint     sk_st = Q_FLD(sinks_stride_f32);
        BufF32(pc.sinks_dst_va).v[tok0 * 24u + tid] = ConstBufF32(sk_va).v[tok0 * sk_st + tid];
        if (has_t1) {
            BufF32(pc.sinks_dst_va).v[(tok0 + 1u) * 24u + tid] = ConstBufF32(sk_va).v[(tok0 + 1u) * sk_st + tid];
        }
    }
    barrier();

    const uint e = gl_WorkGroupID.x * 128u + tid;
    if (e >= pc.eff_rows) return;

    const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(e) * uint64_t(Q_FLD(bias_nb1_B));
    float a0, a1;
    dot_rel_bias_2tok(b_va, Q_FLD(bias_wtype), n_rel, has_t1, a0, a1);
    BufF32 ob = BufF32(pc.dst_va);
    ob.v[(tok0 * 24u + h) * pc.eff_rows + e] = a0;
    if (has_t1) {
        ob.v[((tok0 + 1u) * 24u + h) * pc.eff_rows + e] = a1;
    }
}
#undef Q_FLD
)GLSL";

// ============================================================================
// Wave 50 Bit 3a (0x08): Single-Wave 64x256T Scalar-Register HM3 Router (M=2..8)
//   - Eliminates HM3_STAGE=3's dynamic-indexed `acc[m]` scratch emulation at M=6..8
//     (which caused hm3.rtr to jump 0.90 -> 1.44ms at M=8!).
//   - 2 experts/WG (SGs 0..3 = row0, SGs 4..7 = row1) -> 64 WGs = 1 wave on 40 cores!
//   - Explicit scalar accumulators (a0..a3 for BATCH_M=4, a0..a7 for BATCH_M=8),
//     ActSG=32, 0:0 spills, 100% bit-exact FP32 reduction order!

// ============================================================================
// Wave 50 Bit 3b (0x08): Single-Wave 96x256T 2-Row Scalar-Register HM4 s2 (M=2..8)
//   - Replaces 192-WG 2-wave HM4_STAGE=2 with 96-WG single-wave (2 rows/WG),
//     halving ctrl_cat_va L1/SLC reads and eliminating dynamic `acc[m]` arrays!
// ============================================================================
[[maybe_unused]] static const char * k_agx_w50_hm4_s2_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

#ifndef BATCH_M
#define BATCH_M 8
#endif

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4  { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer BufF32W       { float v[]; };

struct W5PassDesc {
    uint64_t x_q_va;
    uint64_t x_k_va;
    uint64_t x_v_va;
    uint64_t qkv_in_va[3];
    uint64_t qkv_buf_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t q_out_va;
    uint64_t attn_out_va;
    uint64_t wo_out_va;
    uint64_t ffn_inp_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint64_t router_logits_va;
    uint64_t router_topk_va;
    uint64_t router_topk_w_va;
    uint64_t moe_inter_va;
    uint64_t moe_out_va;
    uint64_t h_msg_va;
    uint64_t ctrl_cat_va[3];
    uint64_t ctrl_gate_va[3];
    uint64_t ctrl_gain_va[3];
    uint64_t msg_state_va[2];
    uint64_t msg_query_va;
    uint64_t qkv_mix_cur_va;
    uint64_t qkv_mix_bptrs_va;
    uint64_t qkv_mix_query_va;
    uint64_t ctrl_down_w_va[4];
    uint64_t ctrl_gain_w_va[4];
    uint64_t ctrl_forget_w_va[4];
    uint64_t attn_norm_w_va[3];
    uint64_t ffn_norm_w_va;
    uint64_t w_attn_in_va;
    uint64_t wk_byte_off;
    uint64_t wv_byte_off;
    uint64_t sink_proj_va;
    uint64_t sinks_va;
    uint64_t k_conv_proj_va;
    uint64_t v_conv_proj_va;
    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;
    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t cell_va[4];
    uint64_t k_va;
    uint64_t v_va;
    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_va;
    uint64_t wo_va;
    uint64_t attn_post_conv_w_va;
    uint64_t attn_res_va;
    uint64_t attn_bptrs_va;
    uint64_t ffn_res_query_va;
    uint64_t post_attn_mix_out_va;
    uint64_t router_w_va;
    uint64_t exp_probs_b_va;
    uint64_t gu_exps_va;
    uint64_t dn_exps_va;
    uint64_t gu_slice_B;
    uint64_t dn_slice_B;
    uint64_t gu_scale_va;
    uint64_t dn_scale_va;
    uint64_t ffn_post_conv_w_va;
    uint64_t next_cur_va;
    uint64_t export_l_out_va;
    uint64_t ffn_bptrs_va;
    uint64_t next_attn_query_va;
    uint64_t next_norm_w_va[3];
    uint64_t next_mix_out_va[3];
    uint64_t next_mix_export_va;
    uint     flags;
    uint     total_coal_rows;
    uint     q_prefix_rows;
    uint     wk_rows;
    uint     wv_rows;
    uint     q_row_off;
    uint     qgate_row_off;
    uint     r_row_off;
    uint     sink_proj_wtype;
    uint     qkv_mix_n_blocks;
    uint     k_proj_wtype;
    uint     k_proj_row_B;
    uint     v_proj_wtype;
    uint     v_proj_row_B;
    uint     r_nb1_f32;
    uint     k_nb1;
    uint     k_nb2;
    uint     v_nb1;
    uint     v_nb2;
    uint     k_store_nb1;
    uint     v_store_nb1;
    uint     k_ids_nb0;
    uint     v_ids_nb0;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     kq_mask_stride;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     post_attn_n_blocks;
    uint     post_ffn_n_blocks;
    uint     post_ffn_n_queries;
    uint     router_wtype;
    uint     router_row_B;
    uint     n_expert;
    uint     n_ff_exp;
    float    kv_conv_res_scale;
    float    post_conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
    float    router_norm_eps;
    float    router_w_scale;
    float    situ_beta;
    float    situ_linear_beta;
    uint     sink_proj_row_B;
    uint     n_tokens;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     rel_qp_off;
    uint64_t next_mix_f16_va[3];
    uint     reserved[18];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer W5PassDescBuf { W5PassDesc d; };

layout(push_constant) uniform PushArgs {
    uint64_t descs_va;
    uint64_t barrier_va;
    uint     n_passes;
    uint     n_wg;
} pc;

#define D_FLD(va, f) (W5PassDescBuf(va).d.f)

vec4 decode_bf16_uvec2(uvec2 p) {
    return vec4(
        uintBitsToFloat((p.x & 0xFFFFu) << 16u),
        uintBitsToFloat(p.x & 0xFFFF0000u),
        uintBitsToFloat((p.y & 0xFFFFu) << 16u),
        uintBitsToFloat(p.y & 0xFFFF0000u));
}

shared float sh_red[2][BATCH_M][8]; // 256..512 B

void main() {
    const uint wg = gl_WorkGroupID.x;
    if (wg >= 96u) return;

    const uint     tid   = gl_LocalInvocationID.x;
    const uint     sg    = tid >> 5u;
    const uint     ln    = tid & 31u;
    const uint64_t d0_va = pc.descs_va;
    const uint64_t d1_va = pc.descs_va + 1152ul;
    const uint     n_tok = min(D_FLD(d0_va, n_tokens), 8u);
    const uint     nm1   = n_tok - 1u;

    const uint c    = wg >> 5u;         // 0..2
    const uint row0 = (wg & 31u) << 1u;
    const uint row1 = row0 + 1u;

    const uint64_t w_base = D_FLD(d1_va, ctrl_down_w_va)[c] + uint64_t(row0) * 9216ul;
    ConstBufUvec2  wb0    = ConstBufUvec2(w_base);
    ConstBufUvec2  wb1    = ConstBufUvec2(w_base + 9216ul);
    ConstBufVec4   xb     = ConstBufVec4(D_FLD(d1_va, ctrl_cat_va)[c]);
    BufF32W        gb     = BufF32W(D_FLD(d1_va, ctrl_gate_va)[c]);

    float a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
    float a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
#if BATCH_M > 4
    float a04 = 0.0, a05 = 0.0, a06 = 0.0, a07 = 0.0;
    float a14 = 0.0, a15 = 0.0, a16 = 0.0, a17 = 0.0;
#endif

    const uint k_end = (sg < 4u) ? (tid + 1024u) : (tid + 768u);
    [[dont_unroll]] for (uint k0 = tid; k0 <= k_end; k0 += 256u) {
        const vec4 w0 = decode_bf16_uvec2(wb0.v[k0]);
        const vec4 w1 = decode_bf16_uvec2(wb1.v[k0]);
        uint xk = k0;
        vec4 xv;
        xv = xb.v[xk]; a00 += dot(w0, xv); a10 += dot(w1, xv); if (1u < n_tok) xk += 1152u;
        xv = xb.v[xk]; a01 += dot(w0, xv); a11 += dot(w1, xv); if (2u < n_tok) xk += 1152u;
        xv = xb.v[xk]; a02 += dot(w0, xv); a12 += dot(w1, xv); if (3u < n_tok) xk += 1152u;
        xv = xb.v[xk]; a03 += dot(w0, xv); a13 += dot(w1, xv);
#if BATCH_M > 4
        if (4u < n_tok) xk += 1152u; xv = xb.v[xk]; a04 += dot(w0, xv); a14 += dot(w1, xv);
        if (5u < n_tok) xk += 1152u; xv = xb.v[xk]; a05 += dot(w0, xv); a15 += dot(w1, xv);
        if (6u < n_tok) xk += 1152u; xv = xb.v[xk]; a06 += dot(w0, xv); a16 += dot(w1, xv);
        if (7u < n_tok) xk += 1152u; xv = xb.v[xk]; a07 += dot(w0, xv); a17 += dot(w1, xv);
#endif
    }

    float s;
    s = subgroupAdd(a00); if (ln == 0u) sh_red[0][0][sg] = s;
    s = subgroupAdd(a01); if (ln == 0u) sh_red[0][1][sg] = s;
    s = subgroupAdd(a02); if (ln == 0u) sh_red[0][2][sg] = s;
    s = subgroupAdd(a03); if (ln == 0u) sh_red[0][3][sg] = s;
    s = subgroupAdd(a10); if (ln == 0u) sh_red[1][0][sg] = s;
    s = subgroupAdd(a11); if (ln == 0u) sh_red[1][1][sg] = s;
    s = subgroupAdd(a12); if (ln == 0u) sh_red[1][2][sg] = s;
    s = subgroupAdd(a13); if (ln == 0u) sh_red[1][3][sg] = s;
#if BATCH_M > 4
    s = subgroupAdd(a04); if (ln == 0u) sh_red[0][4][sg] = s;
    s = subgroupAdd(a05); if (ln == 0u) sh_red[0][5][sg] = s;
    s = subgroupAdd(a06); if (ln == 0u) sh_red[0][6][sg] = s;
    s = subgroupAdd(a07); if (ln == 0u) sh_red[0][7][sg] = s;
    s = subgroupAdd(a14); if (ln == 0u) sh_red[1][4][sg] = s;
    s = subgroupAdd(a15); if (ln == 0u) sh_red[1][5][sg] = s;
    s = subgroupAdd(a16); if (ln == 0u) sh_red[1][6][sg] = s;
    s = subgroupAdd(a17); if (ln == 0u) sh_red[1][7][sg] = s;
#endif
    barrier();

    if (sg < uint(BATCH_M)) {
        const float tot0 = subgroupAdd((ln < 8u) ? sh_red[0][sg][ln] : 0.0);
        const float tot1 = subgroupAdd((ln < 8u) ? sh_red[1][sg][ln] : 0.0);
        if (ln == 0u && sg < n_tok) {
            gb.v[sg * 64u + row0] = tot0;
            gb.v[sg * 64u + row1] = tot1;
        }
    }
}
#undef D_FLD
)GLSL";

// ============================================================================
// Wave 50 Bit 1b (0x02): 24-Head-Parallel SWA RelBias + Mask (M=2..8, 40 SWA layers!)
//   - Grid: (ceil(n_kv/128), M, 24), Local: (128, 1, 1)
//   - Replaces serial 24-head w12_swa_rel_mask (3,168 B SRAM, vec4 w[8]) with
//     132 B LDS (sh_r4[8] + sh_sink), GPR32 <= 28, ActSG=32, 24x head-parallel!
// ============================================================================
[[maybe_unused]] static const char * k_agx_w50_swa_rel_mask_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32   { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4  { vec4      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32   { int       v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufU32   { uint      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  buffer BufF16                 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly buffer ConstBufF16   { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly buffer ConstBufU16   { uint16_t  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly buffer ConstBufI8    { int8_t    v[]; };

#define QKV_FLAG_IS_FULL_ATTN    (1u << 0)
#define QKV_FLAG_BASE_MASK_F16   (1u << 6)
#define QKV_FLAG_BANDED_REL_PACK (1u << 11)
#define QKV_FLAG_SPLIT_STREAM    (1u << 13)

struct QkvPrepDesc {
    uint64_t q_raw_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t r_raw_va;
    uint64_t sinks_va;
    uint64_t qgate_raw_va;
    uint64_t qgate_compact_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;

    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;

    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t k_cell_va;
    uint64_t v_cell_va;

    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;

    uint64_t q_out_va;
    uint64_t r_out_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_out_va;

    uint     q_raw_stride_f32;
    uint     k_raw_stride_f32;
    uint     v_raw_stride_f32;
    uint     r_raw_stride_f32;
    uint     sinks_stride_f32;
    uint     r_nb1_f32;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     k_store_nb1_B;
    uint     v_store_nb1_B;
    uint     k_ids_nb0_B;
    uint     v_ids_nb0_B;
    uint     n_tokens;
    uint     n_conv;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     n_kv_mask_stride;
    uint     rpos_nb1_B;
    uint     bmask_nb1_B;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     flags;
    uint     r_splits;
    float    conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DescBuf {
    QkvPrepDesc d;
};

layout(push_constant) uniform PushArgs {
    uint64_t desc_va;
} pc;

#define Q_FLD(f) (DescBuf(pc.desc_va).d.f)

shared vec4  sh_r4[8]; // 128 B (128-bit LDS loads!)
shared float sh_sink;  //   4 B

float dot_rel_bias_shr4(uint64_t b_va, uint wt, uint n_rel) {
    float acc = 0.0;
    if (wt == 2u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            const vec4 w0 = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
            const vec4 w1 = vec4(
                uintBitsToFloat((p.z & 0xFFFFu) << 16u),
                uintBitsToFloat(p.z & 0xFFFF0000u),
                uintBitsToFloat((p.w & 0xFFFFu) << 16u),
                uintBitsToFloat(p.w & 0xFFFF0000u));
            acc += dot(w0, sh_r4[p_i * 2u + 0u]) + dot(w1, sh_r4[p_i * 2u + 1u]);
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            acc += uintBitsToFloat(uint(ConstBufU16(b_va).v[k]) << 16u) * sh_r4[k >> 2u][k & 3u];
        }
    } else if (wt == 1u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            acc += dot(vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y)), sh_r4[p_i * 2u + 0u])
                 + dot(vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w)), sh_r4[p_i * 2u + 1u]);
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            acc += unpackHalf2x16(uint(ConstBufU16(b_va).v[k])).x * sh_r4[k >> 2u][k & 3u];
        }
    } else if (wt == 0u) {
        const uint n4 = n_rel >> 2u;
        ConstBufVec4 bb = ConstBufVec4(b_va);
        for (uint g = 0u; g < n4; ++g) {
            acc += dot(bb.v[g], sh_r4[g]);
        }
        for (uint k = n4 * 4u; k < n_rel; ++k) {
            acc += ConstBufF32(b_va).v[k] * sh_r4[k >> 2u][k & 3u];
        }
    } else if (wt == 4u) {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint g = 0u; g < 8u; ++g) {
            if ((g << 2u) < n_rel) {
                const uint pk = ConstBufU32(b_va + 16ul).v[g];
                const vec4 wg = vec4(
                    float(bitfieldExtract(int(pk),  0, 8)),
                    float(bitfieldExtract(int(pk),  8, 8)),
                    float(bitfieldExtract(int(pk), 16, 8)),
                    float(bitfieldExtract(int(pk), 24, 8))) * ds;
                acc += dot(wg, sh_r4[g]);
            }
        }
    } else {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint k = 0u; k < n_rel; ++k) {
            acc += (float(ConstBufI8(b_va + 2ul).v[k]) * ds) * sh_r4[k >> 2u][k & 3u];
        }
    }
    return acc;
}

void main() {
    const uint tid   = gl_LocalInvocationID.x;
    const uint tok   = gl_WorkGroupID.y;
    const uint h     = gl_WorkGroupID.z;
    const uint n_tok = Q_FLD(n_tokens);
    if (h >= 24u || tok >= n_tok) return;

    const uint flags   = Q_FLD(flags);
    const bool is_full = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;
    const uint n_rel   = min(Q_FLD(n_rel), 32u);
    if (tid < 32u) {
        const float rel_clip = Q_FLD(rel_clip);
        const float log_mult = is_full
            ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok]) + 1.0) * Q_FLD(inv_log_floor))))
            : 1.0;
        float rv = 0.0;
        if (tid < n_rel) {
            const uint ch = h * n_rel + tid;
            rv = ConstBufF32(Q_FLD(r_raw_va)).v[tok * Q_FLD(r_raw_stride_f32) + ch] * ConstBufF32(Q_FLD(r_clip_va)).v[ch];
        }
        const float sc = (rel_clip / max(sqrt(subgroupAdd(rv * rv)), rel_clip)) * log_mult;
        sh_r4[tid >> 2u][tid & 3u] = rv * sc;
        if (tid == 0u) {
            sh_sink = ConstBufF32(Q_FLD(sinks_va)).v[tok * Q_FLD(sinks_stride_f32) + h];
        }
    }
    barrier();

    const uint j    = gl_WorkGroupID.x * 128u + tid;
    const uint n_kv = Q_FLD(n_kv);
    if (j >= n_kv) return;

    const bool     bmask_f16    = (flags & QKV_FLAG_BASE_MASK_F16) != 0u;
    const uint64_t bmask_row_va = Q_FLD(base_mask_va) + uint64_t(tok) * uint64_t(Q_FLD(bmask_nb1_B));
    const float    bm           = bmask_f16 ? float(ConstBufF16(bmask_row_va).v[j]) : ConstBufF32(bmask_row_va).v[j];
    const uint     mask_stride  = Q_FLD(n_kv_mask_stride);
    const uint64_t dst_va       = Q_FLD(kq_mask_out_va) + uint64_t((h * n_tok + tok) * mask_stride) * 2ul;

    if (!(bm > -1.0e20)) {
        BufF16(dst_va).v[j] = float16_t(bm);
        return;
    }

    const bool     banded_pack  = (flags & QKV_FLAG_BANDED_REL_PACK) != 0u;
    const bool     split_stream = (flags & QKV_FLAG_SPLIT_STREAM) != 0u;
    const uint64_t rpos_base_va = Q_FLD(rel_pos_va);
    int d_idx;
    if (banded_pack) {
        const uint cp_off = split_stream ? (tok * n_kv) : 0u;
        const uint qp_off = split_stream ? (n_tok * n_kv + tok) : (Q_FLD(rpos_nb1_B) + tok);
        d_idx = ConstBufI32(rpos_base_va).v[qp_off] - ConstBufI32(rpos_base_va).v[cp_off + j];
    } else {
        d_idx = ConstBufI32(rpos_base_va + uint64_t(tok) * uint64_t(Q_FLD(rpos_nb1_B))).v[j];
    }

    if (d_idx >= 0 && uint(d_idx) < Q_FLD(n_extent)) {
        const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(d_idx) * uint64_t(Q_FLD(bias_nb1_B));
        const float acc = dot_rel_bias_shr4(b_va, Q_FLD(bias_wtype), n_rel);
        BufF16(dst_va).v[j] = float16_t((acc - sh_sink) + bm);
    } else {
        BufF16(dst_va).v[j] = float16_t((-sh_sink) + bm);
    }
}
#undef Q_FLD
)GLSL";

// ============================================================================
// Wave 52 Bit 1 (0x02): 256T (28.8 SGs/core) Direct-FP16 NVFP4_32x16 W_o M=2..8
//   - Replaces 72-WG x 64T MMA (3.6 SGs/core, 48 barriers) & M=2..4 F32 dense_mm
//   - Grid: ((N + 15) / 16, 1, 1) = 144 WGs x 256T = 1,152 SGs (28.8 SGs/core!)
//   - Reads W_o ONCE across all M tokens; explicit scalar a0..a3 / a0..a7
//   - 2,048 B SRAM, 1 barrier (M<=4) / 2 barriers (M<=8), <= 48 GPR32 (ActSG=32)

// ============================================================================
// Wave 52 Bit 2a (0x04): Parallel (9|10, M, 1) x 256T W45-style HM3 Stage 0
//   - Replaces M-WG (4..8 cores) serial-s loop with M*9-WG (36..72 WGs = 100% 40 cores!)
//   - 4-SG-pair parallel Phase 1 (4x MLP) + in-register Phase 2 (1,596 B SRAM, ActSG=32)
//   - Per-token atomic counter @ barrier_va + tok*128, partials @ barrier_va + 1024 + tok*3072
// ============================================================================
[[maybe_unused]] static const char * k_agx_w52_hm3_s0_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef HAS_LOOP
#define HAS_LOOP 0
#endif

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer ConstBufI32  { int     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufU64  { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4 { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R      { float   v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufVec4R     { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufVec4W     { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  writeonly buffer BufF16Vec4W  { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32    { uint    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32    { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) coherent  buffer CohBufVec4   { vec4    v[]; };

#define PFLAG_POST_ATTN_ADD_RES (1u << 8)
#define PFLAG_POST_ATTN_DO_NORM (1u << 9)
#define PFLAG_MULTI_SEQ         (1u << 21)

struct W5PassDesc {
    uint64_t x_q_va;
    uint64_t x_k_va;
    uint64_t x_v_va;
    uint64_t qkv_in_va[3];
    uint64_t qkv_buf_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t q_out_va;
    uint64_t attn_out_va;
    uint64_t wo_out_va;
    uint64_t ffn_inp_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint64_t router_logits_va;
    uint64_t router_topk_va;
    uint64_t router_topk_w_va;
    uint64_t moe_inter_va;
    uint64_t moe_out_va;
    uint64_t h_msg_va;
    uint64_t ctrl_cat_va[3];
    uint64_t ctrl_gate_va[3];
    uint64_t ctrl_gain_va[3];
    uint64_t msg_state_va[2];
    uint64_t msg_query_va;
    uint64_t qkv_mix_cur_va;
    uint64_t qkv_mix_bptrs_va;
    uint64_t qkv_mix_query_va;
    uint64_t ctrl_down_w_va[4];
    uint64_t ctrl_gain_w_va[4];
    uint64_t ctrl_forget_w_va[4];
    uint64_t attn_norm_w_va[3];
    uint64_t ffn_norm_w_va;
    uint64_t w_attn_in_va;
    uint64_t wk_byte_off;
    uint64_t wv_byte_off;
    uint64_t sink_proj_va;
    uint64_t sinks_va;
    uint64_t k_conv_proj_va;
    uint64_t v_conv_proj_va;
    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;
    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t cell_va[4];
    uint64_t k_va;
    uint64_t v_va;
    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_va;
    uint64_t wo_va;
    uint64_t attn_post_conv_w_va;
    uint64_t attn_res_va;
    uint64_t attn_bptrs_va;
    uint64_t ffn_res_query_va;
    uint64_t post_attn_mix_out_va;
    uint64_t router_w_va;
    uint64_t exp_probs_b_va;
    uint64_t gu_exps_va;
    uint64_t dn_exps_va;
    uint64_t gu_slice_B;
    uint64_t dn_slice_B;
    uint64_t gu_scale_va;
    uint64_t dn_scale_va;
    uint64_t ffn_post_conv_w_va;
    uint64_t next_cur_va;
    uint64_t export_l_out_va;
    uint64_t ffn_bptrs_va;
    uint64_t next_attn_query_va;
    uint64_t next_norm_w_va[3];
    uint64_t next_mix_out_va[3];
    uint64_t next_mix_export_va;
    uint     flags;
    uint     total_coal_rows;
    uint     q_prefix_rows;
    uint     wk_rows;
    uint     wv_rows;
    uint     q_row_off;
    uint     qgate_row_off;
    uint     r_row_off;
    uint     sink_proj_wtype;
    uint     qkv_mix_n_blocks;
    uint     k_proj_wtype;
    uint     k_proj_row_B;
    uint     v_proj_wtype;
    uint     v_proj_row_B;
    uint     r_nb1_f32;
    uint     k_nb1;
    uint     k_nb2;
    uint     v_nb1;
    uint     v_nb2;
    uint     k_store_nb1;
    uint     v_store_nb1;
    uint     k_ids_nb0;
    uint     v_ids_nb0;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     kq_mask_stride;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     post_attn_n_blocks;
    uint     post_ffn_n_blocks;
    uint     post_ffn_n_queries;
    uint     router_wtype;
    uint     router_row_B;
    uint     n_expert;
    uint     n_ff_exp;
    float    kv_conv_res_scale;
    float    post_conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
    float    router_norm_eps;
    float    router_w_scale;
    float    situ_beta;
    float    situ_linear_beta;
    uint     sink_proj_row_B;
    uint     n_tokens;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     rel_qp_off;
    uint64_t next_mix_f16_va[3];
    uint     reserved[18];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer W5PassDescBuf { W5PassDesc d; };

layout(push_constant) uniform PushArgs {
    uint64_t descs_va;
    uint64_t barrier_va;
    uint     n_passes;
    uint     n_wg;
} pc;

#define D_FLD(va, f) (W5PassDescBuf(va).d.f)

shared float    sh_cur[256];   // 1,024 B
shared float    sh_ss[17][2];  //   136 B
shared float    sh_dq[17][2];  //   136 B
shared float    sh_ir[17];     //    68 B
shared float    sh_pr[17];     //    68 B
shared float    sh_red[8];     //    32 B
shared uint64_t sh_bva[16];    //   128 B
shared uint     sh_is_last;    //     4 B (Total: 1,596 B -> 32 ActSGs!)

void main() {
    const uint     wg         = gl_WorkGroupID.x;
    const uint     tok        = gl_WorkGroupID.y;
    const uint     tid        = gl_LocalInvocationID.x; // 0..255
    const uint     sg         = tid >> 5u;              // 0..7
    const uint     ln         = tid & 31u;              // 0..31
    const uint64_t desc_va    = pc.descs_va;
    const uint     n_tok      = min(D_FLD(desc_va, n_tokens), 8u);
    if (tok >= n_tok) return;

    const uint     D          = 2304u;
    const float    inv_D      = 1.0 / 2304.0;
    const float    inv_sqrt_D = 0.020833333333333332;
    const uint64_t tok_B      = uint64_t(tok * D) * 4ul;

#if HAS_LOOP == 1
    if (wg == 9u) {
        // Folded FFN ctrl norm_cat second half: in-register unweighted RMSNorm(h_msg[tok*4 + 3]) -> ctrl_cat[0][tok*2 + 1]
        const uint64_t src_va = D_FLD(desc_va, h_msg_va) + uint64_t((tok * 4u + 3u) * D) * 4ul;
        const uint64_t dst_va = D_FLD(desc_va, ctrl_cat_va)[0] + uint64_t((tok * 2u + 1u) * D) * 4ul;
        BufVec4R sb = BufVec4R(src_va);
        BufVec4W db = BufVec4W(dst_va);
        const vec4 v0 = sb.v[tid];
        const vec4 v1 = sb.v[tid + 256u];
        const vec4 v2 = (tid < 64u) ? sb.v[tid + 512u] : vec4(0.0);
        const float ss = dot(v0, v0) + dot(v1, v1) + ((tid < 64u) ? dot(v2, v2) : 0.0);
        const float s_sg = subgroupAdd(ss);
        if (ln == 0u) sh_red[sg] = s_sg;
        barrier();
        if (sg == 0u) {
            float tot = subgroupAdd((ln < 8u) ? sh_red[ln] : 0.0);
            if (ln == 0u) sh_red[0] = inversesqrt(tot * inv_D + 1e-6);
        }
        barrier();
        const float rms = sh_red[0];
        db.v[tid]        = v0 * rms;
        db.v[tid + 256u] = v1 * rms;
        if (tid < 64u) db.v[tid + 512u] = v2 * rms;
        return;
    }
#endif
    if (wg >= 9u) return;

    // 1. Parallel 9-WG/token attn_post_conv + residual (1 ch/thread)
    {
        const uint     ch           = wg * 256u + tid;
        const uint     flags        = D_FLD(desc_va, flags);
        const bool     multi_seq    = (flags & PFLAG_MULTI_SEQ) != 0u;
        const int      src_cell     = max(ConstBufI32(D_FLD(desc_va, s_copy_va)).v[multi_seq ? tok : 0u], 0);
        const uint64_t hist_cell_va = D_FLD(desc_va, r_l_va) + uint64_t(src_cell) * uint64_t(D_FLD(desc_va, r_nb1_f32)) * 4ul;
        const bool     add_res      = ((flags & PFLAG_POST_ATTN_ADD_RES) != 0u) && (D_FLD(desc_va, attn_res_va) != 0ul);
        const uint64_t res_va       = D_FLD(desc_va, attn_res_va) + tok_B;
        const float    res_sc       = D_FLD(desc_va, post_conv_res_scale);
        const bool     need_past    = multi_seq || (tok < 3u);
        BufF32R        src_b        = BufF32R(D_FLD(desc_va, wo_out_va));

        float p0 = 0.0, p1 = 0.0, p2 = 0.0;
        if (need_past) {
            BufF32R pb = BufF32R(hist_cell_va + uint64_t((2048u + ch) * 3u) * 4ul);
            p0 = pb.v[0]; p1 = pb.v[1]; p2 = pb.v[2];
        }
        float x3 = (multi_seq || tok < 3u) ? ((multi_seq || tok == 0u) ? p0 : ((tok == 1u) ? p1 : p2))
                                           : src_b.v[(tok - 3u) * D + ch];
        float x2 = (multi_seq || tok < 2u) ? ((multi_seq || tok == 0u) ? p1 : p2)
                                           : src_b.v[(tok - 2u) * D + ch];
        float x1 = (multi_seq || tok < 1u) ? p2
                                           : src_b.v[(tok - 1u) * D + ch];
        float x0 = src_b.v[tok * D + ch];
        vec4  cw = ConstBufVec4(D_FLD(desc_va, attn_post_conv_w_va)).v[ch];
        float out_v = (x0 + (x3 * cw.x + x2 * cw.y + x1 * cw.z + x0 * cw.w)) * res_sc;
        if (add_res) out_v += BufF32R(res_va).v[ch];
        sh_cur[tid] = out_v;
        CohBufF32(D_FLD(desc_va, ffn_inp_va) + tok_B).v[ch] = out_v;
    }

    const uint B = D_FLD(desc_va, post_attn_n_blocks);
    const uint S = B + 1u;
    if (tid < B && tid < 16u) {
        sh_bva[tid] = ConstBufU64(D_FLD(desc_va, attn_bptrs_va)).v[tid] + tok_B;
    }
    barrier();

    // 2. 4-SG-pair parallel depth_mix dot products (ALL 8 SGs active = 4x MLP!)
    {
        const uint pair   = sg >> 1u;
        const uint p_sg   = sg & 1u;
        const uint loc_i4 = (p_sg << 5u) + ln;
        const uint i4     = wg * 64u + loc_i4;
        const vec4 qv     = ConstBufVec4(D_FLD(desc_va, ffn_res_query_va)).v[i4];
        [[dont_unroll]] for (uint s = pair; s < S; s += 4u) {
            vec4 xv;
            if (s < B) {
                xv = BufVec4R(sh_bva[s]).v[i4];
            } else {
                const uint b = loc_i4 << 2u;
                xv = vec4(sh_cur[b], sh_cur[b + 1u], sh_cur[b + 2u], sh_cur[b + 3u]);
            }
            const float sx = subgroupAdd(dot(xv, xv));
            const float sy = subgroupAdd(dot(xv, qv));
            if (ln == 0u) {
                sh_ss[s][p_sg] = sx;
                sh_dq[s][p_sg] = sy;
            }
        }
    }
    barrier();

    const uint64_t cnt_va  = pc.barrier_va + uint64_t(AGX_HMSYNC_HM3_S0_CNT_OFF)  + uint64_t(tok) * uint64_t(AGX_HMSYNC_CNT_STRIDE);
    CohBufF32      part_b  = CohBufF32(pc.barrier_va + uint64_t(AGX_HMSYNC_HM3_S0_PART_OFF) + uint64_t(tok) * uint64_t(AGX_HMSYNC_PART_STRIDE));
    if (tid < S) {
        part_b.v[(tid * 2u + 0u) * 9u + wg] = sh_ss[tid][0] + sh_ss[tid][1];
        part_b.v[(tid * 2u + 1u) * 9u + wg] = sh_dq[tid][0] + sh_dq[tid][1];
    }
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();

    // 3. Per-token atomic last-WG election (9 WGs/token)
    if (tid == 0u) {
        const uint prev    = atomicAdd(CohBufU32(cnt_va).v[0], 1u,
                                       gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                       gl_SemanticsAcquireRelease);
        const uint is_last = (prev + 1u == 9u) ? 1u : 0u;
        if (is_last != 0u) {
            atomicStore(CohBufU32(cnt_va).v[0], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = is_last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // 4. Last WG (256T): reduce 9 partials -> softmax -> in-register depth_mix accum -> RMSNorm!
    for (uint s = sg; s < S; s += 8u) {
        float tot_ss = subgroupAdd((ln < 9u) ? part_b.v[(s * 2u + 0u) * 9u + ln] : 0.0);
        float tot_dq = subgroupAdd((ln < 9u) ? part_b.v[(s * 2u + 1u) * 9u + ln] : 0.0);
        if (ln == 0u) {
            float ir = inversesqrt(tot_ss * inv_D + 1e-6);
            sh_ir[s] = ir;
            sh_pr[s] = tot_dq * ir * inv_sqrt_D;
        }
    }
    barrier();
    if (tid == 0u) {
        float m = sh_pr[0];
        for (uint s = 1u; s < S; ++s) m = max(m, sh_pr[s]);
        float sum_e = 0.0;
        for (uint s = 0u; s < S; ++s) { float e = exp(sh_pr[s] - m); sh_pr[s] = e; sum_e += e; }
        float is = 1.0 / sum_e;
        for (uint s = 0u; s < S; ++s) sh_pr[s] = (sh_pr[s] * is) * sh_ir[s];
    }
    barrier();

    const float wb = sh_pr[B];
    CohBufVec4 cb  = CohBufVec4(D_FLD(desc_va, ffn_inp_va) + tok_B);
    vec4 y0 = wb * cb.v[tid];
    vec4 y1 = wb * cb.v[tid + 256u];
    vec4 y2 = (tid < 64u) ? (wb * cb.v[tid + 512u]) : vec4(0.0);
    [[dont_unroll]] for (uint s = 0u; s < B; ++s) {
        BufVec4R    xb = BufVec4R(sh_bva[s]);
        const float w  = sh_pr[s];
        y0 += w * xb.v[tid];
        y1 += w * xb.v[tid + 256u];
        if (tid < 64u) y2 += w * xb.v[tid + 512u];
    }

#if HAS_LOOP == 1
    {
        BufVec4W db = BufVec4W(D_FLD(desc_va, post_attn_mix_out_va) + tok_B);
        db.v[tid]        = y0;
        db.v[tid + 256u] = y1;
        if (tid < 64u) db.v[tid + 512u] = y2;

        const float ss_y = dot(y0, y0) + dot(y1, y1) + ((tid < 64u) ? dot(y2, y2) : 0.0);
        const float s_sg = subgroupAdd(ss_y);
        if (ln == 0u) sh_red[sg] = s_sg;
        barrier();
        if (sg == 0u) {
            float tot = subgroupAdd((ln < 8u) ? sh_red[ln] : 0.0);
            if (ln == 0u) sh_red[0] = inversesqrt(tot * inv_D + 1e-6);
        }
        barrier();
        const float rms_c = sh_red[0];
        BufVec4W cb0 = BufVec4W(D_FLD(desc_va, ctrl_cat_va)[0] + uint64_t(tok * 2u * D) * 4ul);
        cb0.v[tid]        = y0 * rms_c;
        cb0.v[tid + 256u] = y1 * rms_c;
        if (tid < 64u) cb0.v[tid + 512u] = y2 * rms_c;
    }
#else
    {
        const bool do_norm = (D_FLD(desc_va, flags) & PFLAG_POST_ATTN_DO_NORM) != 0u;
        BufVec4W db = BufVec4W(D_FLD(desc_va, post_attn_mix_out_va) + tok_B);
        if (!do_norm) {
            db.v[tid]        = y0;
            db.v[tid + 256u] = y1;
            if (tid < 64u) db.v[tid + 512u] = y2;
        } else {
            const float ss_y = dot(y0, y0) + dot(y1, y1) + ((tid < 64u) ? dot(y2, y2) : 0.0);
            const float s_sg = subgroupAdd(ss_y);
            if (ln == 0u) sh_red[sg] = s_sg;
            barrier();
            if (sg == 0u) {
                float tot = subgroupAdd((ln < 8u) ? sh_red[ln] : 0.0);
                if (ln == 0u) sh_red[0] = inversesqrt(tot * inv_D + D_FLD(desc_va, rms_eps));
            }
            barrier();
            const float    rms      = sh_red[0];
            ConstBufVec4   nw       = ConstBufVec4(D_FLD(desc_va, ffn_norm_w_va));
            const uint64_t f16_base = D_FLD(desc_va, next_mix_f16_va)[0];
            BufF16Vec4W    fb       = BufF16Vec4W(f16_base + uint64_t(tok * D) * 2ul);

            const vec4 o0 = (y0 * rms) * nw.v[tid];
            db.v[tid] = o0;
            if (f16_base != 0ul) fb.v[tid] = f16vec4(o0);

            const vec4 o1 = (y1 * rms) * nw.v[tid + 256u];
            db.v[tid + 256u] = o1;
            if (f16_base != 0ul) fb.v[tid + 256u] = f16vec4(o1);

            if (tid < 64u) {
                const vec4 o2 = (y2 * rms) * nw.v[tid + 512u];
                db.v[tid + 512u] = o2;
                if (f16_base != 0ul) fb.v[tid + 512u] = f16vec4(o2);
            }
        }
    }
#endif
}
#undef D_FLD
)GLSL";

// ============================================================================
// Wave 52 Bit 2b (0x04): Parallel (9, M, 1) x 256T W45-style HM4 Stage 0
//   - Replaces M-WG (4..8 cores) serial-s / 3x-Q-read loop with M*9-WG (36..72 WGs!)
//   - 4-SG-pair parallel Phase 1 (+ concurrent msg_mix on pair 3 when HAS_LOOP==1)
//   - Fused-Q / in-reg Phase 2 (2,280 B SRAM -> 32 ActSGs!)
//   - Per-token counter @ barrier_va + tok*128, partials @ barrier_va + 1024 + tok*3072
// ============================================================================
[[maybe_unused]] static const char * k_agx_w52_hm4_s0_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef HAS_LOOP
#define HAS_LOOP 0
#endif

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer ConstBufI32  { int     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufU64  { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer ConstBufF32  { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4 { vec4    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer           BufF32       { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer           BufVec4      { vec4    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  buffer           BufF16Vec4   { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32    { uint    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32    { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) coherent  buffer CohBufVec4   { vec4    v[]; };

#define PFLAG_IS_SWA            (1u << 0)
#define PFLAG_NEED_QKV_MIX      (1u << 2)
#define PFLAG_POST_FFN_DO_MIX   (1u << 10)
#define PFLAG_POST_FFN_DO_NORM  (1u << 11)
#define PFLAG_EMIT_X_F16        (1u << 20)
#define PFLAG_MULTI_SEQ         (1u << 21)
#define PFLAG_S6_POST_CONV      (1u << 22)

struct W5PassDesc {
    uint64_t x_q_va;
    uint64_t x_k_va;
    uint64_t x_v_va;
    uint64_t qkv_in_va[3];
    uint64_t qkv_buf_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t q_out_va;
    uint64_t attn_out_va;
    uint64_t wo_out_va;
    uint64_t ffn_inp_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint64_t router_logits_va;
    uint64_t router_topk_va;
    uint64_t router_topk_w_va;
    uint64_t moe_inter_va;
    uint64_t moe_out_va;
    uint64_t h_msg_va;
    uint64_t ctrl_cat_va[3];
    uint64_t ctrl_gate_va[3];
    uint64_t ctrl_gain_va[3];
    uint64_t msg_state_va[2];
    uint64_t msg_query_va;
    uint64_t qkv_mix_cur_va;
    uint64_t qkv_mix_bptrs_va;
    uint64_t qkv_mix_query_va;
    uint64_t ctrl_down_w_va[4];
    uint64_t ctrl_gain_w_va[4];
    uint64_t ctrl_forget_w_va[4];
    uint64_t attn_norm_w_va[3];
    uint64_t ffn_norm_w_va;
    uint64_t w_attn_in_va;
    uint64_t wk_byte_off;
    uint64_t wv_byte_off;
    uint64_t sink_proj_va;
    uint64_t sinks_va;
    uint64_t k_conv_proj_va;
    uint64_t v_conv_proj_va;
    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;
    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t cell_va[4];
    uint64_t k_va;
    uint64_t v_va;
    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_va;
    uint64_t wo_va;
    uint64_t attn_post_conv_w_va;
    uint64_t attn_res_va;
    uint64_t attn_bptrs_va;
    uint64_t ffn_res_query_va;
    uint64_t post_attn_mix_out_va;
    uint64_t router_w_va;
    uint64_t exp_probs_b_va;
    uint64_t gu_exps_va;
    uint64_t dn_exps_va;
    uint64_t gu_slice_B;
    uint64_t dn_slice_B;
    uint64_t gu_scale_va;
    uint64_t dn_scale_va;
    uint64_t ffn_post_conv_w_va;
    uint64_t next_cur_va;
    uint64_t export_l_out_va;
    uint64_t ffn_bptrs_va;
    uint64_t next_attn_query_va;
    uint64_t next_norm_w_va[3];
    uint64_t next_mix_out_va[3];
    uint64_t next_mix_export_va;
    uint     flags;
    uint     total_coal_rows;
    uint     q_prefix_rows;
    uint     wk_rows;
    uint     wv_rows;
    uint     q_row_off;
    uint     qgate_row_off;
    uint     r_row_off;
    uint     sink_proj_wtype;
    uint     qkv_mix_n_blocks;
    uint     k_proj_wtype;
    uint     k_proj_row_B;
    uint     v_proj_wtype;
    uint     v_proj_row_B;
    uint     r_nb1_f32;
    uint     k_nb1;
    uint     k_nb2;
    uint     v_nb1;
    uint     v_nb2;
    uint     k_store_nb1;
    uint     v_store_nb1;
    uint     k_ids_nb0;
    uint     v_ids_nb0;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     kq_mask_stride;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     post_attn_n_blocks;
    uint     post_ffn_n_blocks;
    uint     post_ffn_n_queries;
    uint     router_wtype;
    uint     router_row_B;
    uint     n_expert;
    uint     n_ff_exp;
    float    kv_conv_res_scale;
    float    post_conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
    float    router_norm_eps;
    float    router_w_scale;
    float    situ_beta;
    float    situ_linear_beta;
    uint     sink_proj_row_B;
    uint     n_tokens;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     rel_qp_off;
    uint64_t next_mix_f16_va[3];
    uint64_t moe_grp_header_va;
    uint64_t moe_grp_groups_va;
    uint64_t moe_down_bo_va;
    uint     moe_gu_grid_z;
    uint     moe_dn_grid_z;
    uint     moe_s5_lx;
    uint     moe_s6_lx;
    uint     reserved[8];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer W5PassDescBuf { W5PassDesc d; };

layout(push_constant) uniform PushArgs {
    uint64_t descs_va;
    uint64_t barrier_va;
    uint     n_passes;
    uint     n_wg;
} pc;

#define D_FLD(va, f) (W5PassDescBuf(va).d.f)

const uint  D          = 2304u;
const uint  D4         = 576u;
const float INV_D      = 1.0 / 2304.0;
const float INV_SQRT_D = 0.020833333333333332;

shared float    sh_cur[256];     // 1,024 B
shared float    sh_dm[17][4][2]; //   544 B
shared float    sh_mm[2][5][2];  //    80 B
shared float    sh_ir[17];       //    68 B
shared float    sh_pr[4][17];    //   272 B
shared float    sh_mpr[4][2];    //    32 B
shared float    sh_red[4][8];    //   128 B
shared uint64_t sh_bva[16];      //   128 B
shared float    sh_tw[64];       //   256 B (Wave 61: fused moe_down_reduce weights)
shared uint     sh_tvalid[2];    //     8 B (Wave 61: 64-bit valid-expert mask)
shared uint     sh_is_last;      //     4 B (Total: 2,544 B -> 32 ActSGs!)

float reduce_moe_down(ConstBufF32 down_b, uint t, uint ch) {
    precise float acc = 0.0;
    const uint sb = t * 8u;
    [[unroll]] for (uint k = 0u; k < 8u; ++k) {
        const uint s = sb + k;
        if (((sh_tvalid[s >> 5u] >> (s & 31u)) & 1u) != 0u) {
            precise float prod = down_b.v[s * D + ch] * sh_tw[s];
            acc = acc + prod;
        }
    }
    return acc;
}

void main() {
    const uint     wg     = gl_WorkGroupID.x;
    const uint     tok    = gl_WorkGroupID.y;
    const uint     tid    = gl_LocalInvocationID.x; // 0..255
    const uint     sg     = tid >> 5u;              // 0..7
    const uint     ln     = tid & 31u;              // 0..31
    const uint64_t d0_va  = pc.descs_va;
    const uint     n_tok  = min(D_FLD(d0_va, n_tokens), 8u);
    if (wg >= 9u || tok >= n_tok) return;

    const uint     flags0 = D_FLD(d0_va, flags);
    const uint64_t tok_B  = uint64_t(tok * D) * 4ul;

    // 1. Parallel 9-WG/token ffn_post_conv + residual (or fast load when PFLAG_S6_POST_CONV)
    if ((flags0 & PFLAG_S6_POST_CONV) != 0u) {
#if HAS_LOOP == 0
        if ((flags0 & PFLAG_POST_FFN_DO_MIX) == 0u) return;
#endif
        if (tid < 64u) {
            vec4 v = ConstBufVec4(D_FLD(d0_va, next_cur_va) + tok_B).v[wg * 64u + tid];
            uint b = tid << 2u;
            sh_cur[b + 0u] = v.x; sh_cur[b + 1u] = v.y; sh_cur[b + 2u] = v.z; sh_cur[b + 3u] = v.w;
        }
    } else {
        const uint     ch            = wg * 256u + tid;
        const bool     multi_seq0    = (flags0 & PFLAG_MULTI_SEQ) != 0u;
        const int      src_cell0     = max(ConstBufI32(D_FLD(d0_va, s_copy_va)).v[multi_seq0 ? tok : 0u], 0);
        const uint64_t hist_cell0_va = D_FLD(d0_va, r_l_va) + uint64_t(src_cell0) * uint64_t(D_FLD(d0_va, r_nb1_f32)) * 4ul;
        const uint64_t export_va     = D_FLD(d0_va, export_l_out_va);
        const float    res_sc        = D_FLD(d0_va, post_conv_res_scale);
        const bool     need_past     = multi_seq0 || (tok < 3u);
        const uint64_t down_va       = D_FLD(d0_va, moe_down_bo_va);

        float p0 = 0.0, p1 = 0.0, p2 = 0.0;
        if (need_past) {
            ConstBufF32 pb = ConstBufF32(hist_cell0_va + uint64_t((4352u + ch) * 3u) * 4ul);
            p0 = pb.v[0]; p1 = pb.v[1]; p2 = pb.v[2];
        }
        float x3, x2, x1, x0;
        if (down_va != 0ul) {
            // Wave 61: Fused 0-ULP exact moe_down_reduce directly from SLC-hot down_bo (-48 dispatches, -48 STRONG_USC!)
            const uint n_exp = D_FLD(d0_va, n_expert);
            bool slot_ok = (tid < n_tok * 8u);
            if (slot_ok) {
                int eid = ConstBufI32(D_FLD(d0_va, router_topk_va)).v[tid];
                slot_ok = (eid >= 0 && uint(eid) < n_exp);
                sh_tw[tid] = slot_ok ? ConstBufF32(D_FLD(d0_va, router_topk_w_va)).v[tid] : 0.0;
            }
            const uvec4 vbal = subgroupBallot(slot_ok);
            if (sg < 2u && ln == 0u) {
                sh_tvalid[sg] = vbal.x;
            }
            barrier();

            ConstBufF32 down_b = ConstBufF32(down_va);
            x0 = reduce_moe_down(down_b, tok, ch);
            BufF32(D_FLD(d0_va, moe_out_va)).v[tok * D + ch] = x0;
            x1 = (multi_seq0 || tok < 1u) ? p2 : reduce_moe_down(down_b, tok - 1u, ch);
            x2 = (multi_seq0 || tok < 2u) ? ((multi_seq0 || tok == 0u) ? p1 : p2) : reduce_moe_down(down_b, tok - 2u, ch);
            x3 = (multi_seq0 || tok < 3u) ? ((multi_seq0 || tok == 0u) ? p0 : ((tok == 1u) ? p1 : p2)) : reduce_moe_down(down_b, tok - 3u, ch);
        } else {
            ConstBufF32 src_b = ConstBufF32(D_FLD(d0_va, moe_out_va));
            x3 = (multi_seq0 || tok < 3u) ? ((multi_seq0 || tok == 0u) ? p0 : ((tok == 1u) ? p1 : p2))
                                          : src_b.v[(tok - 3u) * D + ch];
            x2 = (multi_seq0 || tok < 2u) ? ((multi_seq0 || tok == 0u) ? p1 : p2)
                                          : src_b.v[(tok - 2u) * D + ch];
            x1 = (multi_seq0 || tok < 1u) ? p2
                                          : src_b.v[(tok - 1u) * D + ch];
            x0 = src_b.v[tok * D + ch];
        }
        vec4  cw = ConstBufVec4(D_FLD(d0_va, ffn_post_conv_w_va)).v[ch];
        float out_v = (x0 + (x3 * cw.x + x2 * cw.y + x1 * cw.z + x0 * cw.w)) * res_sc
                    + ConstBufF32(D_FLD(d0_va, ffn_inp_va) + tok_B).v[ch];
        sh_cur[tid] = out_v;
        CohBufF32(D_FLD(d0_va, next_cur_va) + tok_B).v[ch] = out_v;
        if (export_va != 0ul) BufF32(export_va + tok_B).v[ch] = out_v;
#if HAS_LOOP == 0
        if ((flags0 & PFLAG_POST_FFN_DO_MIX) == 0u) return;
#endif
    }

#if HAS_LOOP == 1
    const uint64_t d1_va    = d0_va + 1152ul;
    const uint     flags1   = D_FLD(d1_va, flags);
    const bool     need_mix = (flags1 & PFLAG_NEED_QKV_MIX) != 0u;
    const bool     do_mix   = (flags0 & PFLAG_POST_FFN_DO_MIX) != 0u;
    const bool     run_dm   = do_mix || need_mix;
    const uint     B        = need_mix ? D_FLD(d1_va, qkv_mix_n_blocks) : D_FLD(d0_va, post_ffn_n_blocks);
    const uint     Q        = need_mix ? 1u : D_FLD(d0_va, post_ffn_n_queries);
    const uint64_t bptrs_va = need_mix ? D_FLD(d1_va, qkv_mix_bptrs_va) : D_FLD(d0_va, ffn_bptrs_va);
    const uint64_t q_va     = need_mix ? D_FLD(d1_va, qkv_mix_query_va) : D_FLD(d0_va, next_attn_query_va);
#else
    const bool     need_mix = false;
    const bool     run_dm   = true;
    const uint     B        = D_FLD(d0_va, post_ffn_n_blocks);
    const uint     Q        = D_FLD(d0_va, post_ffn_n_queries);
    const uint64_t bptrs_va = D_FLD(d0_va, ffn_bptrs_va);
    const uint64_t q_va     = D_FLD(d0_va, next_attn_query_va);
#endif
    const uint S = B + 1u;
    if (run_dm && tid < B && tid < 16u) {
        sh_bva[tid] = ConstBufU64(bptrs_va).v[tid] + tok_B;
    }
    barrier();

    // 2. 4-SG-pair parallel depth_mix (+ concurrent msg_mix on pair 3 when HAS_LOOP==1!)
    {
        const uint pair   = sg >> 1u;
        const uint p_sg   = sg & 1u;
        const uint loc_i4 = (p_sg << 5u) + ln;
        const uint i4     = wg * 64u + loc_i4;
        const uint b      = loc_i4 << 2u;
        const vec4 cv     = vec4(sh_cur[b], sh_cur[b + 1u], sh_cur[b + 2u], sh_cur[b + 3u]);

#if HAS_LOOP == 1
        if (pair < 3u) {
            if (run_dm) {
                ConstBufVec4 qb = ConstBufVec4(q_va);
                const vec4 q0 = qb.v[i4];
                const vec4 q1 = (Q >= 2u) ? qb.v[D4 + i4] : vec4(0.0);
                const vec4 q2 = (Q >= 3u) ? qb.v[2u * D4 + i4] : vec4(0.0);
                [[dont_unroll]] for (uint s = pair; s < S; s += 3u) {
                    vec4 xv;
                    if (s < B) {
                        const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                        xv = ConstBufVec4(x_va).v[i4];
                    } else {
                        xv = need_mix ? ConstBufVec4(D_FLD(d1_va, qkv_mix_cur_va) + tok_B).v[i4] : cv;
                    }
                    float sx = subgroupAdd(dot(xv, xv));
                    float d0 = subgroupAdd(dot(xv, q0));
                    float d1 = (Q >= 2u) ? subgroupAdd(dot(xv, q1)) : 0.0;
                    float d2 = (Q >= 3u) ? subgroupAdd(dot(xv, q2)) : 0.0;
                    if (ln == 0u) {
                        sh_dm[s][0][p_sg] = sx; sh_dm[s][1][p_sg] = d0;
                        sh_dm[s][2][p_sg] = d1; sh_dm[s][3][p_sg] = d2;
                    }
                }
            }
        } else {
            const uint64_t next_cur_raw = D_FLD(d0_va, next_cur_va);
            const uint64_t ms0_raw      = D_FLD(d1_va, msg_state_va)[0];
            const uint64_t ms1_raw      = D_FLD(d1_va, msg_state_va)[1];
            ConstBufVec4   mqb          = ConstBufVec4(D_FLD(d1_va, msg_query_va));
            const vec4     mq0          = mqb.v[0u * D4 + i4];
            const vec4     mq1          = mqb.v[1u * D4 + i4];
            const vec4     mq2          = mqb.v[2u * D4 + i4];
            const vec4     mq3          = mqb.v[3u * D4 + i4];
            [[unroll]] for (uint s = 0u; s < 2u; ++s) {
                const uint64_t ms_raw = (s == 0u) ? ms0_raw : ms1_raw;
                vec4  xv = (ms_raw == next_cur_raw) ? cv : ConstBufVec4(ms_raw + tok_B).v[i4];
                float r0 = subgroupAdd(dot(xv, xv));
                float r1 = subgroupAdd(dot(xv, mq0));
                float r2 = subgroupAdd(dot(xv, mq1));
                float r3 = subgroupAdd(dot(xv, mq2));
                float r4 = subgroupAdd(dot(xv, mq3));
                if (ln == 0u) {
                    sh_mm[s][0][p_sg] = r0; sh_mm[s][1][p_sg] = r1;
                    sh_mm[s][2][p_sg] = r2; sh_mm[s][3][p_sg] = r3; sh_mm[s][4][p_sg] = r4;
                }
            }
        }
#else
        if (run_dm) {
            ConstBufVec4 qb = ConstBufVec4(q_va);
            const vec4 q0 = qb.v[i4];
            const vec4 q1 = (Q >= 2u) ? qb.v[D4 + i4] : vec4(0.0);
            const vec4 q2 = (Q >= 3u) ? qb.v[2u * D4 + i4] : vec4(0.0);
            [[dont_unroll]] for (uint s = pair; s < S; s += 4u) {
                vec4 xv;
                if (s < B) {
                    const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                    xv = ConstBufVec4(x_va).v[i4];
                } else {
                    xv = cv;
                }
                float sx = subgroupAdd(dot(xv, xv));
                float d0 = subgroupAdd(dot(xv, q0));
                float d1 = (Q >= 2u) ? subgroupAdd(dot(xv, q1)) : 0.0;
                float d2 = (Q >= 3u) ? subgroupAdd(dot(xv, q2)) : 0.0;
                if (ln == 0u) {
                    sh_dm[s][0][p_sg] = sx; sh_dm[s][1][p_sg] = d0;
                    sh_dm[s][2][p_sg] = d1; sh_dm[s][3][p_sg] = d2;
                }
            }
        }
#endif
    }
    barrier();

    const uint64_t cnt_va     = pc.barrier_va + uint64_t(AGX_HMSYNC_HM4_S0_CNT_OFF)  + uint64_t(tok) * uint64_t(AGX_HMSYNC_CNT_STRIDE);
    const uint64_t part_base  = pc.barrier_va + uint64_t(AGX_HMSYNC_HM4_S0_PART_OFF) + uint64_t(tok) * uint64_t(AGX_HMSYNC_PART_STRIDE);
    CohBufF32      part_dm    = CohBufF32(part_base);
    if (run_dm && tid < S) {
        part_dm.v[(tid * 4u + 0u) * 9u + wg] = sh_dm[tid][0][0] + sh_dm[tid][0][1];
        part_dm.v[(tid * 4u + 1u) * 9u + wg] = sh_dm[tid][1][0] + sh_dm[tid][1][1];
        if (Q >= 2u) part_dm.v[(tid * 4u + 2u) * 9u + wg] = sh_dm[tid][2][0] + sh_dm[tid][2][1];
        if (Q >= 3u) part_dm.v[(tid * 4u + 3u) * 9u + wg] = sh_dm[tid][3][0] + sh_dm[tid][3][1];
    }
#if HAS_LOOP == 1
    CohBufF32 part_mm = CohBufF32(part_base + uint64_t(AGX_HMSYNC_HM4_PART_MM_REL));
    if (tid < 2u) {
        [[unroll]] for (uint k = 0u; k < 5u; ++k) {
            part_mm.v[(tid * 5u + k) * 9u + wg] = sh_mm[tid][k][0] + sh_mm[tid][k][1];
        }
    }
#endif
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();

    // 3. Per-token atomic last-WG election (9 WGs/token)
    if (tid == 0u) {
        const uint prev    = atomicAdd(CohBufU32(cnt_va).v[0], 1u,
                                       gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                       gl_SemanticsAcquireRelease);
        const uint is_last = (prev + 1u == 9u) ? 1u : 0u;
        if (is_last != 0u) {
            atomicStore(CohBufU32(cnt_va).v[0], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = is_last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // 4. Last WG (256T): softmax + fused-Q/in-reg accum + batched RMSNorm!
    if (run_dm) {
        for (uint s = sg; s < S; s += 8u) {
            float tot_ss = subgroupAdd((ln < 9u) ? part_dm.v[(s * 4u + 0u) * 9u + ln] : 0.0);
            float tot_d0 = subgroupAdd((ln < 9u) ? part_dm.v[(s * 4u + 1u) * 9u + ln] : 0.0);
            float tot_d1 = (Q >= 2u) ? subgroupAdd((ln < 9u) ? part_dm.v[(s * 4u + 2u) * 9u + ln] : 0.0) : 0.0;
            float tot_d2 = (Q >= 3u) ? subgroupAdd((ln < 9u) ? part_dm.v[(s * 4u + 3u) * 9u + ln] : 0.0) : 0.0;
            if (ln == 0u) {
                float ir = inversesqrt(tot_ss * INV_D + 1e-6);
                float sc = ir * INV_SQRT_D;
                sh_ir[s]    = ir;
                sh_pr[0][s] = tot_d0 * sc;
                if (Q >= 2u) sh_pr[1][s] = tot_d1 * sc;
                if (Q >= 3u) sh_pr[2][s] = tot_d2 * sc;
            }
        }
        barrier();
        if (tid < Q) {
            float m = sh_pr[tid][0];
            for (uint s = 1u; s < S; ++s) m = max(m, sh_pr[tid][s]);
            float sum_e = 0.0;
            for (uint s = 0u; s < S; ++s) { float e = exp(sh_pr[tid][s] - m); sh_pr[tid][s] = e; sum_e += e; }
            float is = 1.0 / sum_e;
            for (uint s = 0u; s < S; ++s) sh_pr[tid][s] = (sh_pr[tid][s] * is) * sh_ir[s];
        }
        barrier();
    }

#if HAS_LOOP == 0
    {
        CohBufVec4 cur_b   = CohBufVec4(D_FLD(d0_va, next_cur_va) + tok_B);
        const bool do_norm = (flags0 & PFLAG_POST_FFN_DO_NORM) != 0u;
        const uint64_t tok_f16_B = uint64_t(tok * D) * 2ul;
        if (Q == 1u) {
            const float wb = sh_pr[0][B];
            vec4 y0 = wb * cur_b.v[tid];
            vec4 y1 = wb * cur_b.v[tid + 256u];
            vec4 y2 = (tid < 64u) ? (wb * cur_b.v[tid + 512u]) : vec4(0.0);
            [[dont_unroll]] for (uint s = 0u; s < B; ++s) {
                const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                ConstBufVec4   xb   = ConstBufVec4(x_va);
                const float    w    = sh_pr[0][s];
                y0 += w * xb.v[tid];
                y1 += w * xb.v[tid + 256u];
                if (tid < 64u) y2 += w * xb.v[tid + 512u];
            }
            BufVec4 db = BufVec4(D_FLD(d0_va, next_mix_out_va)[0] + tok_B);
            if (!do_norm) {
                db.v[tid]        = y0;
                db.v[tid + 256u] = y1;
                if (tid < 64u) db.v[tid + 512u] = y2;
            } else {
                const float ss_y = dot(y0, y0) + dot(y1, y1) + ((tid < 64u) ? dot(y2, y2) : 0.0);
                const float s_sg = subgroupAdd(ss_y);
                if (ln == 0u) sh_red[0][sg] = s_sg;
                barrier();
                if (sg == 0u) {
                    float tot = subgroupAdd((ln < 8u) ? sh_red[0][ln] : 0.0);
                    if (ln == 0u) sh_red[0][0] = inversesqrt(tot * INV_D + D_FLD(d0_va, rms_eps));
                }
                barrier();
                const float    rms     = sh_red[0][0];
                ConstBufVec4   nw      = ConstBufVec4(D_FLD(d0_va, next_norm_w_va)[0]);
                const uint64_t exp_raw = D_FLD(d0_va, next_mix_export_va);
                const uint64_t exp_dst = (exp_raw != 0ul) ? (exp_raw + tok_B) : 0ul;
                const uint64_t f16_raw = ((flags0 & PFLAG_EMIT_X_F16) != 0u) ? D_FLD(d0_va, next_mix_f16_va)[0] : 0ul;
                const uint64_t f16_dst = (f16_raw != 0ul) ? (f16_raw + tok_f16_B) : 0ul;
                BufVec4        eb      = BufVec4(exp_dst);
                BufF16Vec4     fb      = BufF16Vec4(f16_dst);

                const vec4 o0 = (y0 * rms) * nw.v[tid];
                db.v[tid] = o0;
                if (exp_dst != 0ul) eb.v[tid] = o0;
                if (f16_dst != 0ul) fb.v[tid] = f16vec4(o0);

                const vec4 o1 = (y1 * rms) * nw.v[tid + 256u];
                db.v[tid + 256u] = o1;
                if (exp_dst != 0ul) eb.v[tid + 256u] = o1;
                if (f16_dst != 0ul) fb.v[tid + 256u] = f16vec4(o1);

                if (tid < 64u) {
                    const vec4 o2 = (y2 * rms) * nw.v[tid + 512u];
                    db.v[tid + 512u] = o2;
                    if (exp_dst != 0ul) eb.v[tid + 512u] = o2;
                    if (f16_dst != 0ul) fb.v[tid + 512u] = f16vec4(o2);
                }
            }
        } else {
            BufVec4 db0 = BufVec4(D_FLD(d0_va, next_mix_out_va)[0] + tok_B);
            BufVec4 db1 = BufVec4(D_FLD(d0_va, next_mix_out_va)[1] + tok_B);
            BufVec4 db2 = BufVec4(D_FLD(d0_va, next_mix_out_va)[2] + tok_B);
            vec3 ss_y = vec3(0.0);
            [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
                const vec4 cv = cur_b.v[i4];
                vec4 y0 = sh_pr[0][B] * cv;
                vec4 y1 = sh_pr[1][B] * cv;
                vec4 y2 = (Q >= 3u) ? (sh_pr[2][B] * cv) : vec4(0.0);
                [[dont_unroll]] for (uint s = 0u; s < B; ++s) {
                    const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                    const vec4     xv   = ConstBufVec4(x_va).v[i4];
                    y0 += sh_pr[0][s] * xv;
                    y1 += sh_pr[1][s] * xv;
                    if (Q >= 3u) y2 += sh_pr[2][s] * xv;
                }
                db0.v[i4] = y0;
                db1.v[i4] = y1;
                if (Q >= 3u) db2.v[i4] = y2;
                if (do_norm) {
                    ss_y.x += dot(y0, y0);
                    ss_y.y += dot(y1, y1);
                    if (Q >= 3u) ss_y.z += dot(y2, y2);
                }
            }
            if (do_norm) {
                const vec3 s_sg = vec3(subgroupAdd(ss_y.x), subgroupAdd(ss_y.y), subgroupAdd(ss_y.z));
                if (ln == 0u) { sh_red[0][sg] = s_sg.x; sh_red[1][sg] = s_sg.y; sh_red[2][sg] = s_sg.z; }
                barrier();
                if (sg < Q) {
                    const float t = subgroupAdd((ln < 8u) ? sh_red[sg][ln] : 0.0);
                    if (ln == 0u) sh_red[sg][0] = inversesqrt(t * INV_D + D_FLD(d0_va, rms_eps));
                }
                barrier();
                const float    rms0    = sh_red[0][0], rms1 = sh_red[1][0], rms2 = sh_red[2][0];
                ConstBufVec4   nw0     = ConstBufVec4(D_FLD(d0_va, next_norm_w_va)[0]);
                ConstBufVec4   nw1     = ConstBufVec4(D_FLD(d0_va, next_norm_w_va)[1]);
                ConstBufVec4   nw2     = ConstBufVec4(D_FLD(d0_va, next_norm_w_va)[2]);
                const uint64_t exp_raw = D_FLD(d0_va, next_mix_export_va);
                const uint64_t exp_dst = (exp_raw != 0ul) ? (exp_raw + tok_B) : 0ul;
                const bool     emit16  = (flags0 & PFLAG_EMIT_X_F16) != 0u;
                const uint64_t f16_0r  = emit16 ? D_FLD(d0_va, next_mix_f16_va)[0] : 0ul;
                const uint64_t f16_1r  = emit16 ? D_FLD(d0_va, next_mix_f16_va)[1] : 0ul;
                const uint64_t f16_2r  = (emit16 && Q >= 3u) ? D_FLD(d0_va, next_mix_f16_va)[2] : 0ul;
                const uint64_t f16_0   = (f16_0r != 0ul) ? (f16_0r + tok_f16_B) : 0ul;
                const uint64_t f16_1   = (f16_1r != 0ul) ? (f16_1r + tok_f16_B) : 0ul;
                const uint64_t f16_2   = (f16_2r != 0ul) ? (f16_2r + tok_f16_B) : 0ul;
                [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
                    const vec4 o0 = (db0.v[i4] * rms0) * nw0.v[i4];
                    db0.v[i4] = o0;
                    if (exp_dst != 0ul) BufVec4(exp_dst).v[i4] = o0;
                    if (f16_0 != 0ul) BufF16Vec4(f16_0).v[i4] = f16vec4(o0);

                    const vec4 o1 = (db1.v[i4] * rms1) * nw1.v[i4];
                    db1.v[i4] = o1;
                    if (f16_1 != 0ul) BufF16Vec4(f16_1).v[i4] = f16vec4(o1);

                    if (Q >= 3u) {
                        const vec4 o2 = (db2.v[i4] * rms2) * nw2.v[i4];
                        db2.v[i4] = o2;
                        if (f16_2 != 0ul) BufF16Vec4(f16_2).v[i4] = f16vec4(o2);
                    }
                }
            }
        }
    }
#else // HAS_LOOP == 1
    const uint64_t cat_cur_off = uint64_t(tok * 2u * D) * 4ul;
    const uint64_t cat_msg_off = uint64_t((tok * 2u + 1u) * D) * 4ul;
    if (run_dm) {
        CohBufVec4 cur_b  = CohBufVec4((need_mix ? D_FLD(d1_va, qkv_mix_cur_va) : D_FLD(d0_va, next_cur_va)) + tok_B);
        const bool bcast3 = ((flags1 & PFLAG_IS_SWA) != 0u) || need_mix;
        if (Q == 1u) {
            const float wb = sh_pr[0][B];
            vec4 y0 = wb * cur_b.v[tid];
            vec4 y1 = wb * cur_b.v[tid + 256u];
            vec4 y2 = (tid < 64u) ? (wb * cur_b.v[tid + 512u]) : vec4(0.0);
            [[dont_unroll]] for (uint s = 0u; s < B; ++s) {
                const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                ConstBufVec4   xb   = ConstBufVec4(x_va);
                const float    w    = sh_pr[0][s];
                y0 += w * xb.v[tid];
                y1 += w * xb.v[tid + 256u];
                if (tid < 64u) y2 += w * xb.v[tid + 512u];
            }
            BufVec4 db = BufVec4((need_mix ? D_FLD(d1_va, qkv_in_va)[0] : D_FLD(d0_va, next_mix_out_va)[0]) + tok_B);
            db.v[tid]        = y0;
            db.v[tid + 256u] = y1;
            if (tid < 64u) db.v[tid + 512u] = y2;

            const float ss_y = dot(y0, y0) + dot(y1, y1) + ((tid < 64u) ? dot(y2, y2) : 0.0);
            const float s_sg = subgroupAdd(ss_y);
            if (ln == 0u) sh_red[0][sg] = s_sg;
            barrier();
            if (sg == 0u) {
                float tot = subgroupAdd((ln < 8u) ? sh_red[0][ln] : 0.0);
                if (ln == 0u) sh_red[0][0] = inversesqrt(tot * INV_D + 1e-6);
            }
            barrier();
            const float rms = sh_red[0][0];
            const vec4 n0 = y0 * rms;
            const vec4 n1 = y1 * rms;
            const vec4 n2 = y2 * rms;
            if (bcast3) {
                BufVec4 c0 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[0] + cat_cur_off);
                BufVec4 c1 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[1] + cat_cur_off);
                BufVec4 c2 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[2] + cat_cur_off);
                c0.v[tid]        = n0; c1.v[tid]        = n0; c2.v[tid]        = n0;
                c0.v[tid + 256u] = n1; c1.v[tid + 256u] = n1; c2.v[tid + 256u] = n1;
                if (tid < 64u) { c0.v[tid + 512u] = n2; c1.v[tid + 512u] = n2; c2.v[tid + 512u] = n2; }
            } else {
                BufVec4 c0 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[0] + cat_cur_off);
                c0.v[tid]        = n0;
                c0.v[tid + 256u] = n1;
                if (tid < 64u) c0.v[tid + 512u] = n2;
            }
        } else {
            BufVec4 db0 = BufVec4(D_FLD(d0_va, next_mix_out_va)[0] + tok_B);
            BufVec4 db1 = BufVec4(D_FLD(d0_va, next_mix_out_va)[1] + tok_B);
            BufVec4 db2 = BufVec4(D_FLD(d0_va, next_mix_out_va)[2] + tok_B);
            vec3 ss_y = vec3(0.0);
            [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
                const vec4 cv = cur_b.v[i4];
                vec4 y0 = sh_pr[0][B] * cv;
                vec4 y1 = sh_pr[1][B] * cv;
                vec4 y2 = (Q >= 3u) ? (sh_pr[2][B] * cv) : vec4(0.0);
                [[dont_unroll]] for (uint s = 0u; s < B; ++s) {
                    const uint64_t x_va = (s < 16u) ? sh_bva[s] : (ConstBufU64(bptrs_va).v[s] + tok_B);
                    const vec4     xv   = ConstBufVec4(x_va).v[i4];
                    y0 += sh_pr[0][s] * xv;
                    y1 += sh_pr[1][s] * xv;
                    if (Q >= 3u) y2 += sh_pr[2][s] * xv;
                }
                db0.v[i4] = y0; ss_y.x += dot(y0, y0);
                db1.v[i4] = y1; ss_y.y += dot(y1, y1);
                if (Q >= 3u) { db2.v[i4] = y2; ss_y.z += dot(y2, y2); }
            }
            const vec3 s_sg = vec3(subgroupAdd(ss_y.x), subgroupAdd(ss_y.y), subgroupAdd(ss_y.z));
            if (ln == 0u) { sh_red[0][sg] = s_sg.x; sh_red[1][sg] = s_sg.y; sh_red[2][sg] = s_sg.z; }
            barrier();
            if (sg < Q) {
                const float t = subgroupAdd((ln < 8u) ? sh_red[sg][ln] : 0.0);
                if (ln == 0u) sh_red[sg][0] = inversesqrt(t * INV_D + 1e-6);
            }
            barrier();
            const float rms0 = sh_red[0][0], rms1 = sh_red[1][0], rms2 = sh_red[2][0];
            BufVec4 c0 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[0] + cat_cur_off);
            BufVec4 c1 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[1] + cat_cur_off);
            BufVec4 c2 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[2] + cat_cur_off);
            [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
                c0.v[i4] = db0.v[i4] * rms0;
                c1.v[i4] = db1.v[i4] * rms1;
                if (Q >= 3u) c2.v[i4] = db2.v[i4] * rms2;
            }
        }
    }

    // msg_mix softmax + unrolled accum -> h_msg_va[tok, 0..3] & ctrl_cat_va[0..2][tok, 1]
    {
        if (sg < 2u) {
            float t0 = subgroupAdd((ln < 9u) ? part_mm.v[(sg * 5u + 0u) * 9u + ln] : 0.0);
            float t1 = subgroupAdd((ln < 9u) ? part_mm.v[(sg * 5u + 1u) * 9u + ln] : 0.0);
            float t2 = subgroupAdd((ln < 9u) ? part_mm.v[(sg * 5u + 2u) * 9u + ln] : 0.0);
            float t3 = subgroupAdd((ln < 9u) ? part_mm.v[(sg * 5u + 3u) * 9u + ln] : 0.0);
            float t4 = subgroupAdd((ln < 9u) ? part_mm.v[(sg * 5u + 4u) * 9u + ln] : 0.0);
            if (ln == 0u) {
                float ir = inversesqrt(t0 * INV_D + 1e-6);
                float sc = ir * INV_SQRT_D;
                sh_ir[sg]     = ir;
                sh_mpr[0][sg] = t1 * sc;
                sh_mpr[1][sg] = t2 * sc;
                sh_mpr[2][sg] = t3 * sc;
                sh_mpr[3][sg] = t4 * sc;
            }
        }
        barrier();
        if (tid < 4u) {
            float m  = max(sh_mpr[tid][0], sh_mpr[tid][1]);
            float e0 = exp(sh_mpr[tid][0] - m);
            float e1 = exp(sh_mpr[tid][1] - m);
            float is = 1.0 / (e0 + e1);
            sh_mpr[tid][0] = (e0 * is) * sh_ir[0];
            sh_mpr[tid][1] = (e1 * is) * sh_ir[1];
        }
        barrier();

        CohBufVec4 x0b  = CohBufVec4(D_FLD(d1_va, msg_state_va)[0] + tok_B);
        CohBufVec4 x1b  = CohBufVec4(D_FLD(d1_va, msg_state_va)[1] + tok_B);
        BufVec4    hm_b = BufVec4(D_FLD(d1_va, h_msg_va) + uint64_t(tok * 4u * D) * 4ul);
        const float w00 = sh_mpr[0][0], w01 = sh_mpr[0][1];
        const float w10 = sh_mpr[1][0], w11 = sh_mpr[1][1];
        const float w20 = sh_mpr[2][0], w21 = sh_mpr[2][1];
        const float w30 = sh_mpr[3][0], w31 = sh_mpr[3][1];
        vec3 ss_m = vec3(0.0);
        [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
            const vec4 xv0 = x0b.v[i4];
            const vec4 xv1 = x1b.v[i4];
            const vec4 y0  = w00 * xv0 + w01 * xv1; hm_b.v[0u * D4 + i4] = y0; ss_m.x += dot(y0, y0);
            const vec4 y1  = w10 * xv0 + w11 * xv1; hm_b.v[1u * D4 + i4] = y1; ss_m.y += dot(y1, y1);
            const vec4 y2  = w20 * xv0 + w21 * xv1; hm_b.v[2u * D4 + i4] = y2; ss_m.z += dot(y2, y2);
            hm_b.v[3u * D4 + i4] = w30 * xv0 + w31 * xv1;
        }
        const vec3 s_sg = vec3(subgroupAdd(ss_m.x), subgroupAdd(ss_m.y), subgroupAdd(ss_m.z));
        if (ln == 0u) { sh_red[0][sg] = s_sg.x; sh_red[1][sg] = s_sg.y; sh_red[2][sg] = s_sg.z; }
        barrier();
        if (sg < 3u) {
            const float t = subgroupAdd((ln < 8u) ? sh_red[sg][ln] : 0.0);
            if (ln == 0u) sh_red[sg][0] = inversesqrt(t * INV_D + 1e-6);
        }
        barrier();
        const float rms0 = sh_red[0][0], rms1 = sh_red[1][0], rms2 = sh_red[2][0];
        BufVec4 c0 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[0] + cat_msg_off);
        BufVec4 c1 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[1] + cat_msg_off);
        BufVec4 c2 = BufVec4(D_FLD(d1_va, ctrl_cat_va)[2] + cat_msg_off);
        [[dont_unroll]] for (uint i4 = tid; i4 < D4; i4 += 256u) {
            c0.v[i4] = hm_b.v[0u * D4 + i4] * rms0;
            c1.v[i4] = hm_b.v[1u * D4 + i4] * rms1;
            c2.v[i4] = hm_b.v[2u * D4 + i4] * rms2;
        }
    }
#endif
}
#undef D_FLD
)GLSL";

// ============================================================================
// Wave 52 Bit 2c (0x04): Lean 1-Wave Parallel QKV-Prep for M=2..8
//   - N_SG=4 (128T) for M=2..4, N_SG=8 (256T) for M=5..8 (Grid: 40 WGs)
//   - 1 SG per token -> ZERO outer token loop in Q, K, V!
//   - Parallel rollback across ALL N_SG subgroups (4x-8x faster rollback vs sg==0!)
//   - Skips hist_cell_va reads for t >= 3 (!multi_seq) + explicit scalar r0..r3
// ============================================================================
[[maybe_unused]] static const char * k_agx_w52_qkv_prep_m28_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

#ifndef N_SG
#define N_SG 4
#endif

layout(local_size_x = N_SG * 32, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer ConstBufI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  buffer BufU16 { uint16_t v[]; };

#define QKV_FLAG_IS_FULL_ATTN   (1u << 0)
#define QKV_FLAG_FWHT_K         (1u << 1)
#define QKV_FLAG_FWHT_V         (1u << 2)
#define QKV_FLAG_KV_Q8_0        (1u << 3)
#define QKV_FLAG_K_IDS_I64      (1u << 4)
#define QKV_FLAG_V_IDS_I64      (1u << 5)
#define QKV_FLAG_PACK_QGATE     (1u << 8)
#define QKV_FLAG_FWHT64_K       (1u << 9)
#define QKV_FLAG_FWHT64_V       (1u << 10)
#define QKV_FLAG_MULTI_SEQ      (1u << 12)

struct QkvPrepDesc {
    uint64_t q_raw_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t r_raw_va;
    uint64_t sinks_va;
    uint64_t qgate_raw_va;
    uint64_t qgate_compact_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint64_t q_clip_va;
    uint64_t r_clip_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t rel_bias_va;
    uint64_t inp_pos_va;
    uint64_t r_l_va;
    uint64_t s_copy_va;
    uint64_t k_cell_va;
    uint64_t v_cell_va;
    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;
    uint64_t q_out_va;
    uint64_t r_out_va;
    uint64_t rel_pos_va;
    uint64_t base_mask_va;
    uint64_t kq_mask_out_va;
    uint     q_raw_stride_f32;
    uint     k_raw_stride_f32;
    uint     v_raw_stride_f32;
    uint     r_raw_stride_f32;
    uint     sinks_stride_f32;
    uint     r_nb1_f32;
    uint     rollback_slots;
    uint     rollback_stride_f32;
    uint     k_store_nb1_B;
    uint     v_store_nb1_B;
    uint     k_ids_nb0_B;
    uint     v_ids_nb0_B;
    uint     n_tokens;
    uint     n_conv;
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     n_kv_mask_stride;
    uint     rpos_nb1_B;
    uint     bmask_nb1_B;
    uint     bias_wtype;
    uint     bias_nb1_B;
    uint     flags;
    uint     r_splits;
    float    conv_res_scale;
    float    qk_clip;
    float    rel_clip;
    float    rms_eps;
    float    log_scale_alpha;
    float    inv_log_floor;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DescBuf { QkvPrepDesc d; };
layout(push_constant) uniform PushArgs { uint64_t desc_va; } pc;
#define Q_FLD(f) (DescBuf(pc.desc_va).d.f)

shared float sh_ms_sp[32][16];

void fwht_in_reg4(inout float r0, inout float r1, inout float r2, inout float r3, uint lane, bool is_64) {
    const float sc = is_64 ? 0.125 : 0.08838834764831845;
    r0 *= sc; r1 *= sc; r2 *= sc; r3 *= sc;
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        const bool lo = (lane & h) == 0u;
        float b0 = subgroupShuffleXor(r0, h); r0 = lo ? (r0 + b0) : (b0 - r0);
        float b1 = subgroupShuffleXor(r1, h); r1 = lo ? (r1 + b1) : (b1 - r1);
        float b2 = subgroupShuffleXor(r2, h); r2 = lo ? (r2 + b2) : (b2 - r2);
        float b3 = subgroupShuffleXor(r3, h); r3 = lo ? (r3 + b3) : (b3 - r3);
    }
    const float b0 = r0 + r1, b1 = r0 - r1, b2 = r2 + r3, b3 = r2 - r3;
    if (is_64) {
        r0 = b0; r1 = b1; r2 = b2; r3 = b3;
    } else {
        r0 = b0 + b2; r1 = b1 + b3; r2 = b0 - b2; r3 = b1 - b3;
    }
}

void store_kv_q8_blk(uint64_t bva, float val, uint lane) {
    const float amax = subgroupMax(abs(val));
    const float d    = amax * (1.0 / 127.0);
    const float id   = (d != 0.0) ? (1.0 / d) : 0.0;
    const int   q    = clamp(int(round(val * id)), -127, 127);
    if (lane == 0u) BufF16(bva).v[0] = float16_t(d);
    const int q_hi = subgroupShuffleXor(q, 1u);
    if ((lane & 1u) == 0u) {
        BufU16(bva + 2ul).v[lane >> 1u] = uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
    }
}

void store_kv_head4(uint64_t row_va, uint head, float r0, float r1, float r2, float r3, uint lane, bool is_q8) {
    if (!is_q8) {
        BufF16 hb = BufF16(row_va + uint64_t(head * 128u) * 2ul);
        hb.v[0u * 32u + lane] = float16_t(r0);
        hb.v[1u * 32u + lane] = float16_t(r1);
        hb.v[2u * 32u + lane] = float16_t(r2);
        hb.v[3u * 32u + lane] = float16_t(r3);
    } else {
        const uint64_t h_va = row_va + uint64_t(head * 4u) * 34ul;
        store_kv_q8_blk(h_va + 0ul,   r0, lane);
        store_kv_q8_blk(h_va + 34ul,  r1, lane);
        store_kv_q8_blk(h_va + 68ul,  r2, lane);
        store_kv_q8_blk(h_va + 102ul, r3, lane);
    }
}

float eval_conv4_tap(uint64_t raw_va, uint raw_stride_f32, uint ch, uint t,
                     float p0, float p1, float p2, uint lag) {
    if (t >= lag) return ConstBufF32(raw_va).v[(t - lag) * raw_stride_f32 + ch];
    uint idx = 3u - (lag - t);
    return (idx == 0u) ? p0 : ((idx == 1u) ? p1 : p2);
}

void main() {
    const uint wg      = gl_WorkGroupID.x;
    const uint tid     = gl_LocalInvocationID.x;
    const uint sg      = tid >> 5u;
    const uint ln      = tid & 31u;
    const uint n_tok   = Q_FLD(n_tokens);
    const uint flags   = Q_FLD(flags);
    const bool is_full = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;

    if (wg < 24u) {
        if (sg >= n_tok) return;
        const uint     head      = wg;
        const uint     tok       = sg;
        const uint64_t q_raw_va  = Q_FLD(q_raw_va);
        const uint64_t q_clip_va = Q_FLD(q_clip_va);
        const uint64_t q_out_va  = Q_FLD(q_out_va);
        const uint     q_stride  = Q_FLD(q_raw_stride_f32);
        const float    qk_clip   = Q_FLD(qk_clip);
        const bool     fwht_k    = (flags & QKV_FLAG_FWHT_K) != 0u;
        const bool     fwht64_k  = (flags & QKV_FLAG_FWHT64_K) != 0u;
        const bool     pack_qg   = (flags & QKV_FLAG_PACK_QGATE) != 0u && Q_FLD(qgate_compact_va) != 0ul;
        const uint     hbase     = head * 128u + ln;
        const uint     tbase     = tok * q_stride + hbase;

        ConstBufF32 qrb = ConstBufF32(q_raw_va);
        ConstBufF32 qcb = ConstBufF32(q_clip_va);
        float r0 = qrb.v[tbase + 0u]  * qcb.v[hbase + 0u];
        float r1 = qrb.v[tbase + 32u] * qcb.v[hbase + 32u];
        float r2 = qrb.v[tbase + 64u] * qcb.v[hbase + 64u];
        float r3 = qrb.v[tbase + 96u] * qcb.v[hbase + 96u];
        float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        float sc = qk_clip / max(sqrt(subgroupAdd(ss)), qk_clip);
        if (is_full) {
            float pos_p1 = float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok]) + 1.0;
            sc *= 1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, pos_p1 * Q_FLD(inv_log_floor)));
        }
        r0 *= sc; r1 *= sc; r2 *= sc; r3 *= sc;
        if (fwht64_k || fwht_k) fwht_in_reg4(r0, r1, r2, r3, ln, fwht64_k);
        const uint q_base = (tok * 24u + head) * 128u + ln;
        BufF32 qob = BufF32(q_out_va);
        qob.v[q_base + 0u]  = r0;
        qob.v[q_base + 32u] = r1;
        qob.v[q_base + 64u] = r2;
        qob.v[q_base + 96u] = r3;
        if (pack_qg) {
            ConstBufF32 qgb = ConstBufF32(Q_FLD(qgate_raw_va));
            BufF32      qdb = BufF32(Q_FLD(qgate_compact_va));
            qdb.v[q_base + 0u]  = qgb.v[tbase + 0u];
            qdb.v[q_base + 32u] = qgb.v[tbase + 32u];
            qdb.v[q_base + 64u] = qgb.v[tbase + 64u];
            qdb.v[q_base + 96u] = qgb.v[tbase + 96u];
        }
        return;
    }

    if (wg < 40u) {
        const bool     is_v         = (wg >= 32u);
        const uint     head         = is_v ? (wg - 32u) : (wg - 24u);
        const uint64_t raw_va       = is_v ? Q_FLD(v_raw_va)         : Q_FLD(k_raw_va);
        const uint     raw_stride   = is_v ? Q_FLD(v_raw_stride_f32) : Q_FLD(k_raw_stride_f32);
        const uint64_t conv_w_va    = is_v ? Q_FLD(v_conv_w_va)      : Q_FLD(k_conv_w_va);
        const uint64_t dyn_va       = is_v ? Q_FLD(v_dyn_va)         : Q_FLD(k_dyn_va);
        const uint64_t cell_va      = is_v ? Q_FLD(v_cell_va)        : Q_FLD(k_cell_va);
        const uint64_t store_va     = is_v ? Q_FLD(v_store_va)       : Q_FLD(k_store_va);
        const uint64_t idxs_va      = is_v ? Q_FLD(v_idxs_va)        : Q_FLD(k_idxs_va);
        const uint     store_nb1_B  = is_v ? Q_FLD(v_store_nb1_B)    : Q_FLD(k_store_nb1_B);
        const uint     ids_nb0_B    = is_v ? Q_FLD(v_ids_nb0_B)      : Q_FLD(k_ids_nb0_B);
        const bool     ids_i64      = is_v ? ((flags & QKV_FLAG_V_IDS_I64) != 0u) : ((flags & QKV_FLAG_K_IDS_I64) != 0u);
        const bool     do_fwht128   = is_v ? ((flags & QKV_FLAG_FWHT_V) != 0u)    : ((flags & QKV_FLAG_FWHT_K) != 0u);
        const bool     do_fwht64    = is_v ? ((flags & QKV_FLAG_FWHT64_V) != 0u)  : ((flags & QKV_FLAG_FWHT64_K) != 0u);
        const bool     kv_q8        = (flags & QKV_FLAG_KV_Q8_0) != 0u;
        const uint     conv_ch_off  = is_v ? 1024u : 0u;
        const float    conv_res_sc  = Q_FLD(conv_res_scale);
        const float    qk_clip      = Q_FLD(qk_clip);
        const float    rms_eps      = Q_FLD(rms_eps);
        const bool     multi_seq    = (flags & QKV_FLAG_MULTI_SEQ) != 0u;
        const uint     r_nb1        = Q_FLD(r_nb1_f32);
        const int      src_cell0    = max(ConstBufI32(Q_FLD(s_copy_va)).v[0], 0);
        const uint64_t hist_cell0_va = Q_FLD(r_l_va) + uint64_t(src_cell0) * uint64_t(r_nb1) * 4ul;

        if (sg < n_tok) {
            const uint     t            = sg;
            const int      src_cell_t   = multi_seq ? max(ConstBufI32(Q_FLD(s_copy_va)).v[t], 0) : src_cell0;
            const uint64_t hist_cell_va = multi_seq
                ? (Q_FLD(r_l_va) + uint64_t(src_cell_t) * uint64_t(r_nb1) * 4ul)
                : hist_cell0_va;
            const bool     need_past    = multi_seq || (t < 3u);
            const vec4     dw           = (is_full && dyn_va != 0ul) ? ConstBufVec4(dyn_va).v[t * 8u + head] : vec4(0.0);
            const uint     hbase        = head * 128u + ln;

            float r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
            float ss = 0.0;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint ch = hbase + k * 32u;
                float p0 = 0.0, p1 = 0.0, p2 = 0.0;
                if (need_past) {
                    ConstBufF32 pb = ConstBufF32(hist_cell_va + uint64_t((conv_ch_off + ch) * 3u) * 4ul);
                    p0 = pb.v[0]; p1 = pb.v[1]; p2 = pb.v[2];
                }
                float x3 = multi_seq ? p0 : eval_conv4_tap(raw_va, raw_stride, ch, t, p0, p1, p2, 3u);
                float x2 = multi_seq ? p1 : eval_conv4_tap(raw_va, raw_stride, ch, t, p0, p1, p2, 2u);
                float x1 = multi_seq ? p2 : eval_conv4_tap(raw_va, raw_stride, ch, t, p0, p1, p2, 1u);
                float x0 = ConstBufF32(raw_va).v[t * raw_stride + ch];
                vec4  cw = ConstBufVec4(conv_w_va).v[ch];
                float csum = x3 * cw.x + x2 * cw.y + x1 * cw.z + x0 * cw.w;
                if (is_full && dyn_va != 0ul) {
                    csum += x0 * dw.x + x1 * dw.y + x2 * dw.z + x3 * dw.w;
                }
                float v = (x0 + csum) * conv_res_sc;
                if (k == 0u) r0 = v;
                else if (k == 1u) r1 = v;
                else if (k == 2u) r2 = v;
                else r3 = v;
                ss += v * v;
            }
            float sum_sq = subgroupAdd(ss);
            float sc = (!is_v)
                ? (qk_clip / max(sqrt(sum_sq), qk_clip))
                : inversesqrt(sum_sq * (1.0 / 128.0) + rms_eps);
            r0 *= sc; r1 *= sc; r2 *= sc; r3 *= sc;
            if (do_fwht64 || do_fwht128) fwht_in_reg4(r0, r1, r2, r3, ln, do_fwht64);

            const uint64_t id_va = idxs_va + uint64_t(t) * uint64_t(ids_nb0_B);
            int64_t dst_row = ids_i64 ? ConstBufI64(id_va).v[0] : int64_t(ConstBufI32(id_va).v[0]);
            if (dst_row >= 0l) {
                store_kv_head4(store_va + uint64_t(dst_row) * uint64_t(store_nb1_B), head, r0, r1, r2, r3, ln, kv_q8);
            }
        }

        if (cell_va == 0ul) return;
        barrier();

        if (multi_seq) {
            if (sg == 0u) {
                [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                    const uint ch = head * 128u + k * 32u + ln;
                    [[dont_unroll]] for (uint t = 0u; t < n_tok; ++t) {
                        const int sc_t = max(ConstBufI32(Q_FLD(s_copy_va)).v[t], 0);
                        const uint64_t past_va = Q_FLD(r_l_va) + uint64_t(sc_t) * uint64_t(r_nb1) * 4ul +
                                                 uint64_t((conv_ch_off + ch) * 3u) * 4ul;
                        sh_ms_sp[ln][t]      = ConstBufF32(past_va).v[1];
                        sh_ms_sp[ln][8u + t] = ConstBufF32(past_va).v[2];
                    }
                    [[dont_unroll]] for (uint t = 0u; t < n_tok; ++t) {
                        const uint64_t dst_slot_va = cell_va +
                            uint64_t(t) * uint64_t(r_nb1) * 4ul +
                            uint64_t(ch * 3u) * 4ul;
                        BufF32(dst_slot_va).v[0] = sh_ms_sp[ln][t];
                        BufF32(dst_slot_va).v[1] = sh_ms_sp[ln][8u + t];
                        BufF32(dst_slot_va).v[2] = ConstBufF32(raw_va).v[t * raw_stride + ch];
                    }
                }
            }
        } else {
            // WAR-safe parallel rollback across ALL N_SG subgroups:
            // Stage 1: SGs with t_end < 2 read hist_cell0_va BEFORE any SG writes cell_va (slot 0 may alias hist_cell0_va!)
            const uint Kw        = min(Q_FLD(rollback_slots), n_tok);
            const uint rb_stride = Q_FLD(rollback_stride_f32);
            const uint w         = sg;
            const uint t_end     = (n_tok - Kw) + w;
            float p1_0 = 0.0, p2_0 = 0.0, p1_1 = 0.0, p2_1 = 0.0;
            float p1_2 = 0.0, p2_2 = 0.0, p1_3 = 0.0, p2_3 = 0.0;
            if (w < Kw && t_end < 2u) {
                const uint hbase = head * 128u + ln;
                ConstBufF32 pb0 = ConstBufF32(hist_cell0_va + uint64_t((conv_ch_off + hbase + 0u)  * 3u) * 4ul);
                p1_0 = pb0.v[1]; p2_0 = pb0.v[2];
                ConstBufF32 pb1 = ConstBufF32(hist_cell0_va + uint64_t((conv_ch_off + hbase + 32u) * 3u) * 4ul);
                p1_1 = pb1.v[1]; p2_1 = pb1.v[2];
                ConstBufF32 pb2 = ConstBufF32(hist_cell0_va + uint64_t((conv_ch_off + hbase + 64u) * 3u) * 4ul);
                p1_2 = pb2.v[1]; p2_2 = pb2.v[2];
                ConstBufF32 pb3 = ConstBufF32(hist_cell0_va + uint64_t((conv_ch_off + hbase + 96u) * 3u) * 4ul);
                p1_3 = pb3.v[1]; p2_3 = pb3.v[2];
            }
            barrier();
            if (w < Kw) {
                const uint     slot      = (Kw - 1u) - w;
                const uint64_t slot_base = cell_va + uint64_t(slot) * uint64_t(rb_stride) * 4ul;
                const uint     hbase     = head * 128u + ln;
                [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                    const uint  ch = hbase + k * 32u;
                    const float p1 = (k == 0u) ? p1_0 : ((k == 1u) ? p1_1 : ((k == 2u) ? p1_2 : p1_3));
                    const float p2 = (k == 0u) ? p2_0 : ((k == 1u) ? p2_1 : ((k == 2u) ? p2_2 : p2_3));
                    BufF32 db = BufF32(slot_base + uint64_t(ch * 3u) * 4ul);
                    db.v[0] = eval_conv4_tap(raw_va, raw_stride, ch, t_end, 0.0, p1, p2, 2u);
                    db.v[1] = eval_conv4_tap(raw_va, raw_stride, ch, t_end, 0.0, p1, p2, 1u);
                    db.v[2] = ConstBufF32(raw_va).v[t_end * raw_stride + ch];
                }
            }
        }
    }
}
#undef Q_FLD
)GLSL";

// ============================================================================
// Wave 55 Bit 0 (0x01): Direct-Register ZERO-SRAM-K-Loop 8-Way Split-K
//   AGX3B `f32matmad8x8` (`simdgroup_matrix`) NVFP4 W_o (M=2..8)
//   - Grid: ((N + 15) / 16, 1, 1) = 144 WGs x 256T = 1,152 SGs (28.8 SGs/core!)
//   - Direct M4 Max lane->(row,col) register packing (verified via macOS RE & Borealis):
//       row = ((lane & 16) >> 2) | ((lane >> 1) & 3)
//       col = ((lane & 8)  >> 1) | ((lane & 1) << 1) | elem_idx
//   - ZERO shared memory in K-loop, ZERO barriers in K-loop, direct L1-coalesced
//     uvec4 X loads (2 loads/64-K supertile vs 32 loads in scalar w52_wo_m8!),
//     8 hardware `f32matmad8x8` ops per 16x64x8 tile (replaces 256 scalar FMAs!),
//     single epilogue `sh_red[8][16][8]` (4,096 B) + 1 barrier for 8-SG Split-K sum.
//   - Target: <= 44 GPR32 (32 ActSGs/core, 0:0 spills).
// ============================================================================
[[maybe_unused]] static const char * k_agx_w55_nvfp4_wo_m28_mma_f16_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R  { uvec2   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly  buffer BufU8R  { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R  { uvec4   v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float   v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     M;
    uint     N;
    uint     K;
    uint     x_stride;
    uint     y_stride;
    float    softcap;
    float    inv_softcap;
    uint     pad0;
} pc;

shared float sh_red[8][16][8]; // 4,096 B epilogue-only Split-K reduction

f16vec2 w55_e2m1_swar2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9u));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12u));
}

float16_t w55_ue4m3_to_f16(uint u) {
    uint u7 = u & 0x7Fu;
    float16_t sub_v  = unpackFloat2x16(0x2400u | (u7 << 7u)).x - float16_t(0.015625);
    float16_t norm_v = unpackFloat2x16(0x2000u + (u7 << 7u)).x;
    float16_t val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? float16_t(0.0) : val;
}

void w55_wo_mma8_tile(
    uvec2 q, float16_t sc, uvec4 bx0, uvec4 bx1,
    inout coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc)
{
    const f16vec2 a0 = unpackFloat2x16(bx0.x), a1 = unpackFloat2x16(bx0.y);
    const f16vec2 a2 = unpackFloat2x16(bx0.z), a3 = unpackFloat2x16(bx0.w);
    const f16vec2 b0 = unpackFloat2x16(bx1.x), b1 = unpackFloat2x16(bx1.y);
    const f16vec2 b2 = unpackFloat2x16(bx1.z), b3 = unpackFloat2x16(bx1.w);

    {
        const f16vec2 u0 = w55_e2m1_swar2(q.x) * sc;
        const f16vec2 v0 = w55_e2m1_swar2(q.y) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u0.x; ma0[1] = v0.x; mb0[0] = a0.x; mb0[1] = b0.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u0.y; ma1[1] = v0.y; mb1[0] = a2.x; mb1[1] = b2.x;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u1 = w55_e2m1_swar2(q.x >> 4u) * sc;
        const f16vec2 v1 = w55_e2m1_swar2(q.y >> 4u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u1.x; ma0[1] = v1.x; mb0[0] = a0.y; mb0[1] = b0.y;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u1.y; ma1[1] = v1.y; mb1[0] = a2.y; mb1[1] = b2.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u2 = w55_e2m1_swar2(q.x >> 8u) * sc;
        const f16vec2 v2 = w55_e2m1_swar2(q.y >> 8u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u2.x; ma0[1] = v2.x; mb0[0] = a1.x; mb0[1] = b1.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u2.y; ma1[1] = v2.y; mb1[0] = a3.x; mb1[1] = b3.x;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u3 = w55_e2m1_swar2(q.x >> 12u) * sc;
        const f16vec2 v3 = w55_e2m1_swar2(q.y >> 12u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u3.x; ma0[1] = v3.x; mb0[0] = a1.y; mb0[1] = b1.y;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u3.y; ma1[1] = v3.y; mb1[0] = a3.y; mb1[1] = b3.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_id    = gl_SubgroupID;
    const uint half_idx = gl_WorkGroupID.x;
    if (half_idx * 16u >= pc.N) return;

    const uint fm       = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint fn       = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const uint fn2      = fn >> 1u;

    const uint nb_k     = pc.K >> 6u;
    const uint tn       = half_idx >> 1u;
    const uint q2_0     = ((half_idx & 1u) << 6u) + (fm << 2u) + fn2;
    const uint K8       = pc.x_stride >> 3u;
    const uint m_max    = max(pc.M, 1u) - 1u;

    uint64_t st_va  = pc.w_va + uint64_t(tn * nb_k + sg_id) * 1152ul;
    uint64_t d0_va  = st_va + uint64_t(q2_0);
    uint64_t q0_va  = st_va + 128ul + uint64_t(q2_0) * 8ul;

    BufU4R x_buf8   = BufU4R(pc.x_va);
    uint   x0_idx   = min(fn,      m_max) * K8 + sg_id * 8u + fm;
    uint   x1_idx   = min(fn + 1u, m_max) * K8 + sg_id * 8u + fm;

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    [[dont_unroll]] for (uint tk = sg_id; tk < nb_k; tk += 8u) {
        const uvec4 bx0 = x_buf8.v[x0_idx];
        const uvec4 bx1 = x_buf8.v[x1_idx];

        const float16_t sc0 = w55_ue4m3_to_f16(uint(BufU8R(d0_va).v[0]));
        const uvec2     q0  = BufU2R(q0_va).v[0];
        w55_wo_mma8_tile(q0, sc0, bx0, bx1, acc0);

        const float16_t sc1 = w55_ue4m3_to_f16(uint(BufU8R(d0_va).v[32]));
        const uvec2     q1  = BufU2R(q0_va).v[32];
        w55_wo_mma8_tile(q1, sc1, bx0, bx1, acc1);

        d0_va  += 9216ul;
        q0_va  += 9216ul;
        x0_idx += 64u;
        x1_idx += 64u;
    }

    sh_red[sg_id][fm     ][fn     ] = acc0[0];
    sh_red[sg_id][fm     ][fn + 1u] = acc0[1];
    sh_red[sg_id][fm + 8u][fn     ] = acc1[0];
    sh_red[sg_id][fm + 8u][fn + 1u] = acc1[1];
    barrier();

    if (sg_id == 0u) {
        BufF32W yb = BufF32W(pc.y_va);
        const uint r0 = half_idx * 16u + fm;
        const uint r1 = r0 + 8u;
        if (fn < pc.M) {
            const float s0 = sh_red[0][fm     ][fn] + sh_red[1][fm     ][fn] + sh_red[2][fm     ][fn] + sh_red[3][fm     ][fn]
                           + sh_red[4][fm     ][fn] + sh_red[5][fm     ][fn] + sh_red[6][fm     ][fn] + sh_red[7][fm     ][fn];
            const float s1 = sh_red[0][fm + 8u][fn] + sh_red[1][fm + 8u][fn] + sh_red[2][fm + 8u][fn] + sh_red[3][fm + 8u][fn]
                           + sh_red[4][fm + 8u][fn] + sh_red[5][fm + 8u][fn] + sh_red[6][fm + 8u][fn] + sh_red[7][fm + 8u][fn];
            if (r0 < pc.N) yb.v[fn * pc.y_stride + r0] = s0;
            if (r1 < pc.N) yb.v[fn * pc.y_stride + r1] = s1;
        }
        if (fn + 1u < pc.M) {
            const float s0 = sh_red[0][fm     ][fn + 1u] + sh_red[1][fm     ][fn + 1u] + sh_red[2][fm     ][fn + 1u] + sh_red[3][fm     ][fn + 1u]
                           + sh_red[4][fm     ][fn + 1u] + sh_red[5][fm     ][fn + 1u] + sh_red[6][fm     ][fn + 1u] + sh_red[7][fm     ][fn + 1u];
            const float s1 = sh_red[0][fm + 8u][fn + 1u] + sh_red[1][fm + 8u][fn + 1u] + sh_red[2][fm + 8u][fn + 1u] + sh_red[3][fm + 8u][fn + 1u]
                           + sh_red[4][fm + 8u][fn + 1u] + sh_red[5][fm + 8u][fn + 1u] + sh_red[6][fm + 8u][fn + 1u] + sh_red[7][fm + 8u][fn + 1u];
            if (r0 < pc.N) yb.v[(fn + 1u) * pc.y_stride + r0] = s0;
            if (r1 < pc.N) yb.v[(fn + 1u) * pc.y_stride + r1] = s1;
        }
    }
}
)GLSL";

// ============================================================================
// Wave 58 Iter 2 Bit 0 (0x01): M=1 Q8_0_8BLK W_o (256T = 8 SGs = 16 rows/WG, 144 WGs = 28.8 SGs/core)
//   - Lean W48 pattern: lane16, single uvec4 qv + qv_n ping-pong, raw d16 prefetch, uvec4 X loads
//   - Constant +272ul pointer increment, ZERO SRAM, ZERO barriers, <=38 GPR32!
// ============================================================================
[[maybe_unused]] static const char * k_agx_w58_q8_wo_m1_f16_glsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufU16R { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R  { uvec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float    v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     N;
    uint     K;
    float    softcap;
    float    inv_softcap;
} pc;

void w58_q8_dot4_first(uint w, f16vec2 x02, f16vec2 x13, out f16vec2 dp) {
    const uint u = w ^ 0x80808080u;
    dp = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * x02;
    dp = fma(unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x13, dp);
}

void w58_q8_dot4_fma(uint w, f16vec2 x02, f16vec2 x13, inout f16vec2 dp) {
    const uint u = w ^ 0x80808080u;
    dp = fma(unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x02, dp);
    dp = fma(unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x13, dp);
}

void main() {
    const uint lane  = gl_SubgroupInvocationID; // 0..31
    const uint sg_id = gl_SubgroupID;           // 0..7
    const uint row   = (gl_WorkGroupID.x * 8u + sg_id) * 2u + (lane >> 4u);
    if (row >= pc.N) return;

    const uint n_chunks = pc.K >> 8u;
    if (n_chunks == 0u) return;

    const uint     lane16   = lane & 15u;
    const uint     d_slot   = lane16 >> 1u;
    const uint64_t row_base = pc.w_va + uint64_t(row) * uint64_t(n_chunks) * 272ul;
    uint64_t       qs_va    = row_base + 16ul + uint64_t(lane16) * 16ul;
    uint64_t       d_va     = row_base + uint64_t(d_slot) * 2ul;
    BufU4R         x_buf8   = BufU4R(pc.x_va);

    float acc = 0.0;
    uint  xb8 = lane16 * 2u;

    uvec4    qv  = BufU4R(qs_va).v[0];
    uint16_t d16 = BufU16R(d_va).v[0];
    [[dont_unroll]] for (uint c = 0u; c + 1u < n_chunks; ++c) {
        qs_va += 272ul;
        d_va  += 272ul;
        const uvec4    qv_n  = BufU4R(qs_va).v[0];
        const uint16_t d16_n = BufU16R(d_va).v[0];

        f16vec2 dp;
        {
            const uvec4   xp = x_buf8.v[xb8 + 0u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            w58_q8_dot4_first(qv.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            w58_q8_dot4_fma(qv.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 1u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            w58_q8_dot4_fma(qv.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            w58_q8_dot4_fma(qv.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp);
        }
        xb8 += 32u;

        const float d = float(unpackFloat2x16(uint(d16)).x) * 128.0;
        acc = fma(float(dp.x + dp.y), d, acc);
        qv  = qv_n;
        d16 = d16_n;
    }
    {
        f16vec2 dp;
        {
            const uvec4   xp = x_buf8.v[xb8 + 0u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            w58_q8_dot4_first(qv.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            w58_q8_dot4_fma(qv.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 1u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            w58_q8_dot4_fma(qv.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            w58_q8_dot4_fma(qv.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp);
        }
        const float d = float(unpackFloat2x16(uint(d16)).x) * 128.0;
        acc = fma(float(dp.x + dp.y), d, acc);
    }

    acc += subgroupShuffleXor(acc, 1u);
    acc += subgroupShuffleXor(acc, 2u);
    acc += subgroupShuffleXor(acc, 4u);
    acc += subgroupShuffleXor(acc, 8u);
    if (lane16 == 0u) {
        BufF32W(pc.y_va).v[row] = acc;
    }
}
)GLSL";

// ============================================================================
// Wave 58 Bit 1 (0x02): Direct-Reg AGX3B f32matmad8x8 Q8_0_8BLK W_o (M=2..8)
//   - Grid: (ceil(N/16), 1, 1) = 144 WGs, Local: (256, 1, 1) = 8 SGs/WG (28.8 SGs/core)
//   - sg_id (0..7) maps 1-to-1 to the 8 blocks inside each 256-elem Q8_0_8BLK chunk!
//   - Constant +272ul pointer increment per chunk, ZERO SRAM/barriers in K-loop, 4 KB epilogue red.
// ============================================================================
[[maybe_unused]] static const char * k_agx_w58_q8_wo_m28_mma_f16_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufU16R { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R  { uvec2    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R  { uvec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float    v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     M;
    uint     N;
    uint     K;
    uint     x_stride;
    uint     y_stride;
    float    softcap;
    float    inv_softcap;
    uint     pad0;
} pc;

shared float sh_red[8][16][8]; // 4,096 B epilogue-only Split-K reduction

void w58_q8_mma8_tile(
    uvec2 q, float16_t sc,
    f16vec2 p0, f16vec2 p1, f16vec2 r0, f16vec2 r1,
    inout coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc)
{
    {
        const uint u = q.x ^ 0x80808080u;
        const f16vec2 w02 = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        const f16vec2 w13 = (unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = w02.x; ma0[1] = w02.y; mb0[0] = p0.x; mb0[1] = r0.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = w13.x; ma1[1] = w13.y; mb1[0] = p0.y; mb1[1] = r0.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const uint u = q.y ^ 0x80808080u;
        const f16vec2 w46 = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        const f16vec2 w57 = (unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = w46.x; ma0[1] = w46.y; mb0[0] = p1.x; mb0[1] = r1.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = w57.x; ma1[1] = w57.y; mb1[0] = p1.y; mb1[1] = r1.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_id    = gl_SubgroupID;
    const uint half_idx = gl_WorkGroupID.x;
    if (half_idx * 16u >= pc.N) return;

    const uint fm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint fn  = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const uint fn2 = fn >> 1u;
    const bool odd = ((fm & 1u) != 0u);

    const uint     n_chunks  = pc.K >> 8u;
    const uint64_t row_bytes = uint64_t(n_chunks) * 272ul;
    const uint     r0_raw    = half_idx * 16u + fm;
    const uint     r1_raw    = r0_raw + 8u;
    const uint     r0_c      = min(r0_raw, pc.N - 1u);
    const uint     r1_c      = min(r1_raw, pc.N - 1u);
    const uint64_t r8_off    = uint64_t(r1_c - r0_c) * row_bytes;

    uint64_t d0_va  = pc.w_va + uint64_t(r0_c) * row_bytes + uint64_t(sg_id) * 2ul;
    uint64_t qs0_va = pc.w_va + uint64_t(r0_c) * row_bytes + 16ul + uint64_t(sg_id) * 32ul + uint64_t(fn2) * 8ul;

    const uint K8    = pc.x_stride >> 3u;
    const uint m_max = max(pc.M, 1u) - 1u;
    BufU4R x_buf8    = BufU4R(pc.x_va);
    uint   x0_idx    = min(fn,      m_max) * K8 + sg_id * 4u + (fm >> 1u);
    uint   x1_idx    = min(fn + 1u, m_max) * K8 + sg_id * 4u + (fm >> 1u);

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
        const uvec4   bx0 = x_buf8.v[x0_idx];
        const uvec4   bx1 = x_buf8.v[x1_idx];
        const f16vec2 p0  = unpackFloat2x16(odd ? bx0.y : bx0.x);
        const f16vec2 p1  = unpackFloat2x16(odd ? bx0.w : bx0.z);
        const f16vec2 rx0 = unpackFloat2x16(odd ? bx1.y : bx1.x);
        const f16vec2 rx1 = unpackFloat2x16(odd ? bx1.w : bx1.z);

        const float16_t sc0 = unpackFloat2x16(uint(BufU16R(d0_va).v[0])).x * float16_t(128.0);
        const uvec2     q0  = BufU2R(qs0_va).v[0];
        w58_q8_mma8_tile(q0, sc0, p0, p1, rx0, rx1, acc0);

        const float16_t sc1 = unpackFloat2x16(uint(BufU16R(d0_va + r8_off).v[0])).x * float16_t(128.0);
        const uvec2     q1  = BufU2R(qs0_va + r8_off).v[0];
        w58_q8_mma8_tile(q1, sc1, p0, p1, rx0, rx1, acc1);

        d0_va  += 272ul;
        qs0_va += 272ul;
        x0_idx += 32u;
        x1_idx += 32u;
    }

    sh_red[sg_id][fm     ][fn     ] = acc0[0];
    sh_red[sg_id][fm     ][fn + 1u] = acc0[1];
    sh_red[sg_id][fm + 8u][fn     ] = acc1[0];
    sh_red[sg_id][fm + 8u][fn + 1u] = acc1[1];
    barrier();

    if (sg_id == 0u) {
        BufF32W yb = BufF32W(pc.y_va);
        if (fn < pc.M) {
            const float s0 = sh_red[0][fm     ][fn] + sh_red[1][fm     ][fn] + sh_red[2][fm     ][fn] + sh_red[3][fm     ][fn]
                           + sh_red[4][fm     ][fn] + sh_red[5][fm     ][fn] + sh_red[6][fm     ][fn] + sh_red[7][fm     ][fn];
            const float s1 = sh_red[0][fm + 8u][fn] + sh_red[1][fm + 8u][fn] + sh_red[2][fm + 8u][fn] + sh_red[3][fm + 8u][fn]
                           + sh_red[4][fm + 8u][fn] + sh_red[5][fm + 8u][fn] + sh_red[6][fm + 8u][fn] + sh_red[7][fm + 8u][fn];
            if (r0_raw < pc.N) yb.v[fn * pc.y_stride + r0_raw] = s0;
            if (r1_raw < pc.N) yb.v[fn * pc.y_stride + r1_raw] = s1;
        }
        if (fn + 1u < pc.M) {
            const float s0 = sh_red[0][fm     ][fn + 1u] + sh_red[1][fm     ][fn + 1u] + sh_red[2][fm     ][fn + 1u] + sh_red[3][fm     ][fn + 1u]
                           + sh_red[4][fm     ][fn + 1u] + sh_red[5][fm     ][fn + 1u] + sh_red[6][fm     ][fn + 1u] + sh_red[7][fm     ][fn + 1u];
            const float s1 = sh_red[0][fm + 8u][fn + 1u] + sh_red[1][fm + 8u][fn + 1u] + sh_red[2][fm + 8u][fn + 1u] + sh_red[3][fm + 8u][fn + 1u]
                           + sh_red[4][fm + 8u][fn + 1u] + sh_red[5][fm + 8u][fn + 1u] + sh_red[6][fm + 8u][fn + 1u] + sh_red[7][fm + 8u][fn + 1u];
            if (r0_raw < pc.N) yb.v[(fn + 1u) * pc.y_stride + r0_raw] = s0;
            if (r1_raw < pc.N) yb.v[(fn + 1u) * pc.y_stride + r1_raw] = s1;
        }
    }
}
)GLSL";

// ============================================================================
// Wave 58 Iter 3 Bit 2 (0x04): 256T 8-SG Split-K Direct-Reg f32matmad8x8 Q8_0_8BLK LM Head + Softcap (M=2..8)
//   - Exact wo_m28_mma 256T 8-SG Split-K architecture: sg_id (0..7) = 8 blocks of each 256-elem chunk!
//   - All 8 SGs stream all 272 contiguous bytes of chunk c in parallel -> 100% DRAM cache-line utilization!
//   - Grid: (ceil(N/16), 1, 1) = 12,568 WGs, Local: (256, 1, 1), 44 GPR32 (ActSG=32), 4 KB epilogue red.
// ============================================================================
[[maybe_unused]] static const char * k_agx_w58_q8_lm_softcap_m28_mma_f16_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufU16R { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R  { uvec2    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R  { uvec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float    v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     M;
    uint     N;
    uint     K;
    uint     x_stride;
    uint     y_stride;
    float    softcap;
    float    inv_softcap;
    uint     pad0;
} pc;

shared float sh_red[8][16][8]; // 4,096 B epilogue-only Split-K reduction

void w58_q8_mma8_tile(
    uvec2 q, float16_t sc,
    f16vec2 p0, f16vec2 p1, f16vec2 r0, f16vec2 r1,
    inout coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc)
{
    {
        const uint u = q.x ^ 0x80808080u;
        const f16vec2 w02 = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        const f16vec2 w13 = (unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = w02.x; ma0[1] = w02.y; mb0[0] = p0.x; mb0[1] = r0.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = w13.x; ma1[1] = w13.y; mb1[0] = p0.y; mb1[1] = r0.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const uint u = q.y ^ 0x80808080u;
        const f16vec2 w46 = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        const f16vec2 w57 = (unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = w46.x; ma0[1] = w46.y; mb0[0] = p1.x; mb0[1] = r1.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = w57.x; ma1[1] = w57.y; mb1[0] = p1.y; mb1[1] = r1.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_id    = gl_SubgroupID;
    const uint half_idx = gl_WorkGroupID.x;
    if (half_idx * 16u >= pc.N) return;

    const uint fm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint fn  = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const uint fn2 = fn >> 1u;
    const bool odd = ((fm & 1u) != 0u);

    const uint     n_chunks  = pc.K >> 8u;
    const uint64_t row_bytes = uint64_t(n_chunks) * 272ul;
    const uint     r0_raw    = half_idx * 16u + fm;
    const uint     r1_raw    = r0_raw + 8u;
    const uint     r0_c      = min(r0_raw, pc.N - 1u);
    const uint     r1_c      = min(r1_raw, pc.N - 1u);
    const uint64_t r8_off    = uint64_t(r1_c - r0_c) * row_bytes;

    uint64_t d0_va  = pc.w_va + uint64_t(r0_c) * row_bytes + uint64_t(sg_id) * 2ul;
    uint64_t qs0_va = pc.w_va + uint64_t(r0_c) * row_bytes + 16ul + uint64_t(sg_id) * 32ul + uint64_t(fn2) * 8ul;

    const uint K8    = pc.x_stride >> 3u;
    const uint m_max = max(pc.M, 1u) - 1u;
    BufU4R x_buf8    = BufU4R(pc.x_va);
    uint   x0_idx    = min(fn,      m_max) * K8 + sg_id * 4u + (fm >> 1u);
    uint   x1_idx    = min(fn + 1u, m_max) * K8 + sg_id * 4u + (fm >> 1u);

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
        const uvec4   bx0 = x_buf8.v[x0_idx];
        const uvec4   bx1 = x_buf8.v[x1_idx];
        const f16vec2 p0  = unpackFloat2x16(odd ? bx0.y : bx0.x);
        const f16vec2 p1  = unpackFloat2x16(odd ? bx0.w : bx0.z);
        const f16vec2 rx0 = unpackFloat2x16(odd ? bx1.y : bx1.x);
        const f16vec2 rx1 = unpackFloat2x16(odd ? bx1.w : bx1.z);

        const float16_t sc0 = unpackFloat2x16(uint(BufU16R(d0_va).v[0])).x * float16_t(128.0);
        const uvec2     q0  = BufU2R(qs0_va).v[0];
        w58_q8_mma8_tile(q0, sc0, p0, p1, rx0, rx1, acc0);

        const float16_t sc1 = unpackFloat2x16(uint(BufU16R(d0_va + r8_off).v[0])).x * float16_t(128.0);
        const uvec2     q1  = BufU2R(qs0_va + r8_off).v[0];
        w58_q8_mma8_tile(q1, sc1, p0, p1, rx0, rx1, acc1);

        d0_va  += 272ul;
        qs0_va += 272ul;
        x0_idx += 32u;
        x1_idx += 32u;
    }

    sh_red[sg_id][fm     ][fn     ] = acc0[0];
    sh_red[sg_id][fm     ][fn + 1u] = acc0[1];
    sh_red[sg_id][fm + 8u][fn     ] = acc1[0];
    sh_red[sg_id][fm + 8u][fn + 1u] = acc1[1];
    barrier();

    if (sg_id == 0u) {
        BufF32W yb = BufF32W(pc.y_va);
        if (fn < pc.M) {
            float s0 = sh_red[0][fm     ][fn] + sh_red[1][fm     ][fn] + sh_red[2][fm     ][fn] + sh_red[3][fm     ][fn]
                     + sh_red[4][fm     ][fn] + sh_red[5][fm     ][fn] + sh_red[6][fm     ][fn] + sh_red[7][fm     ][fn];
            float s1 = sh_red[0][fm + 8u][fn] + sh_red[1][fm + 8u][fn] + sh_red[2][fm + 8u][fn] + sh_red[3][fm + 8u][fn]
                     + sh_red[4][fm + 8u][fn] + sh_red[5][fm + 8u][fn] + sh_red[6][fm + 8u][fn] + sh_red[7][fm + 8u][fn];
            if (pc.softcap > 0.0) {
                s0 = pc.softcap * tanh(s0 * pc.inv_softcap);
                s1 = pc.softcap * tanh(s1 * pc.inv_softcap);
            }
            if (r0_raw < pc.N) yb.v[fn * pc.y_stride + r0_raw] = s0;
            if (r1_raw < pc.N) yb.v[fn * pc.y_stride + r1_raw] = s1;
        }
        if (fn + 1u < pc.M) {
            float s0 = sh_red[0][fm     ][fn + 1u] + sh_red[1][fm     ][fn + 1u] + sh_red[2][fm     ][fn + 1u] + sh_red[3][fm     ][fn + 1u]
                     + sh_red[4][fm     ][fn + 1u] + sh_red[5][fm     ][fn + 1u] + sh_red[6][fm     ][fn + 1u] + sh_red[7][fm     ][fn + 1u];
            float s1 = sh_red[0][fm + 8u][fn + 1u] + sh_red[1][fm + 8u][fn + 1u] + sh_red[2][fm + 8u][fn + 1u] + sh_red[3][fm + 8u][fn + 1u]
                     + sh_red[4][fm + 8u][fn + 1u] + sh_red[5][fm + 8u][fn + 1u] + sh_red[6][fm + 8u][fn + 1u] + sh_red[7][fm + 8u][fn + 1u];
            if (pc.softcap > 0.0) {
                s0 = pc.softcap * tanh(s0 * pc.inv_softcap);
                s1 = pc.softcap * tanh(s1 * pc.inv_softcap);
            }
            if (r0_raw < pc.N) yb.v[(fn + 1u) * pc.y_stride + r0_raw] = s0;
            if (r1_raw < pc.N) yb.v[(fn + 1u) * pc.y_stride + r1_raw] = s1;
        }
    }
}
)GLSL";
