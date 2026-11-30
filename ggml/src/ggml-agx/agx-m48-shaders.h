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
[[maybe_unused]] static const char * k_agx_w50_nvfp4_m8_mma_f16_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

#ifndef WG_N
#define WG_N 64
#endif
#ifndef SOFTCAP_EPILOGUE
#define SOFTCAP_EPILOGUE 0
#endif

#if WG_N == 64
  #define LOCAL_SIZE_X 128u
#else
  #define LOCAL_SIZE_X 64u
#endif

layout(local_size_x = LOCAL_SIZE_X, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer AgxBufF16Vec4R   { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer AgxBufUvec2FlatR { uvec2   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly  buffer AgxBufU8FlatR    { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer AgxBufF32W       { float   v[]; };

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

shared f16vec4 sh_x[8][34]; // 2,176 B, zero bank conflicts -> 30-32 ActSGs/core!

f16vec2 agx_e2m1_swar2_to_f16vec2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

float16_t agx_ue4m3_to_f16(uint u) {
    uint u7 = u & 0x7Fu;
    float16_t sub_v  = unpackFloat2x16(0x2400u | (u7 << 7)).x - float16_t(0.015625);
    float16_t norm_v = unpackFloat2x16(0x2000u + (u7 << 7)).x;
    float16_t val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? float16_t(0.0) : val;
}

void decode_e2m1_u32_f16x2_scaled(uint w32, float16_t sc, out f16vec4 w0, out f16vec4 w1) {
    f16vec2 v04 = agx_e2m1_swar2_to_f16vec2(w32) * sc;
    f16vec2 v15 = agx_e2m1_swar2_to_f16vec2(w32 >> 4) * sc;
    f16vec2 v26 = agx_e2m1_swar2_to_f16vec2(w32 >> 8) * sc;
    f16vec2 raw37 = unpackFloat2x16(0x38003800u + (((w32 >> 12u) & 0x00070007u) << 9u));
    f16vec2 mag37 = min(raw37, fma(raw37, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    f16vec2 v37   = unpackFloat2x16(packFloat2x16(mag37) | (w32 & 0x80008000u)) * sc;
    w0 = f16vec4(v04.x, v15.x, v26.x, v37.x);
    w1 = f16vec4(v04.y, v15.y, v26.y, v37.y);
}

uint agx_cmat8_row(uint lane) {
    return ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
}

uint agx_cmat8_col0(uint lane) {
    return ((lane & 1u) << 1) | ((lane >> 1) & 4u);
}

void main() {
    const uint tid      = gl_LocalInvocationID.x;
    const uint sg_id    = gl_SubgroupID;
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_n0    = gl_WorkGroupID.x * uint(WG_N) + sg_id * 16u;
    const uint x_stride4 = pc.x_stride >> 2u;
    const uint m_max    = pc.M - 1u;
    const uint x_col0   = tid >> 5u;
    const uint x_k4     = tid & 31u;
    const uint nb_k     = pc.K >> 6u;
    const uint tn       = min(sg_n0 >> 5u, (pc.N - 1u) >> 5u);
    const uint fm       = agx_cmat8_row(lane);
    const uint fn       = agx_cmat8_col0(lane);
    const uint fn2      = fn >> 1u;
    const uint q2_0     = (((sg_n0 >> 4u) & 1u) << 6u) + (fm << 2u) + fn2;
    const uint q2_1     = q2_0 + 32u;

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    AgxBufF16Vec4R   x_buf4 = AgxBufF16Vec4R(pc.x_va);
    AgxBufUvec2FlatR w_q2   = AgxBufUvec2FlatR(pc.w_va);
    AgxBufU8FlatR    w_d8   = AgxBufU8FlatR(pc.w_va);

#if WG_N == 64
    const uint c0_base = min(x_col0,      m_max) * x_stride4 + x_k4;
    const uint c1_base = min(x_col0 + 4u, m_max) * x_stride4 + x_k4;
#else
    const uint c0_base = min(x_col0 + 0u, m_max) * x_stride4 + x_k4;
    const uint c1_base = min(x_col0 + 2u, m_max) * x_stride4 + x_k4;
    const uint c2_base = min(x_col0 + 4u, m_max) * x_stride4 + x_k4;
    const uint c3_base = min(x_col0 + 6u, m_max) * x_stride4 + x_k4;
#endif

    for (uint k_base = 0u; k_base < pc.K; k_base += 128u) {
        const uint kb4 = k_base >> 2u;
#if WG_N == 64
        const f16vec4 tx0 = x_buf4.v[c0_base + kb4];
        const f16vec4 tx1 = x_buf4.v[c1_base + kb4];
        if (k_base > 0u) {
            barrier();
        }
        sh_x[x_col0     ][x_k4] = tx0;
        sh_x[x_col0 + 4u][x_k4] = tx1;
#else
        const f16vec4 tx0 = x_buf4.v[c0_base + kb4];
        const f16vec4 tx1 = x_buf4.v[c1_base + kb4];
        const f16vec4 tx2 = x_buf4.v[c2_base + kb4];
        const f16vec4 tx3 = x_buf4.v[c3_base + kb4];
        if (k_base > 0u) {
            barrier();
        }
        sh_x[x_col0 + 0u][x_k4] = tx0;
        sh_x[x_col0 + 2u][x_k4] = tx1;
        sh_x[x_col0 + 4u][x_k4] = tx2;
        sh_x[x_col0 + 6u][x_k4] = tx3;
#endif
        barrier();

        [[unroll]] for (uint s_kp = 0u; s_kp < 2u; ++s_kp) {
            const uint sub_off = (s_kp << 4u) + (fm << 1u);
            const uint st_idx  = tn * nb_k + (k_base >> 6u) + s_kp;
            const uint q_base  = st_idx * 144u + 16u;
            const uint d_base  = st_idx * 1152u;
            const uvec2 q0     = w_q2.v[q_base + q2_0];
            const uint  d0b    = uint(w_d8.v[d_base + q2_0]);
            const uvec2 q1     = w_q2.v[q_base + q2_1];
            const uint  d1b    = uint(w_d8.v[d_base + q2_1]);
            const float16_t sc0 = agx_ue4m3_to_f16(d0b);
            const float16_t sc1 = agx_ue4m3_to_f16(d1b);
            f16vec4 wa0, wa1, wa2, wa3;
            f16vec4 wb0, wb1, wb2, wb3;
            decode_e2m1_u32_f16x2_scaled(q0.x, sc0, wa0, wa1);
            decode_e2m1_u32_f16x2_scaled(q0.y, sc0, wa2, wa3);
            decode_e2m1_u32_f16x2_scaled(q1.x, sc1, wb0, wb1);
            decode_e2m1_u32_f16x2_scaled(q1.y, sc1, wb2, wb3);

            const f16vec4 ba0 = sh_x[fn + 0u][sub_off + 0u];
            const f16vec4 ba1 = sh_x[fn + 0u][sub_off + 1u];
            const f16vec4 bb0 = sh_x[fn + 1u][sub_off + 0u];
            const f16vec4 bb1 = sh_x[fn + 1u][sub_off + 1u];
            [[unroll]] for (uint s = 0u; s < 4u; ++s) {
                coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0_0, ma1_0, ma0_1, ma1_1;
                coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
                ma0_0[0] = wa0[s]; ma0_0[1] = wa2[s];
                ma1_0[0] = wa1[s]; ma1_0[1] = wa3[s];
                ma0_1[0] = wb0[s]; ma0_1[1] = wb2[s];
                ma1_1[0] = wb1[s]; ma1_1[1] = wb3[s];
                mb0[0]   = ba0[s]; mb0[1]   = bb0[s];
                mb1[0]   = ba1[s]; mb1[1]   = bb1[s];
                acc0 = coopMatMulAdd(ma0_0, mb0, acc0);
                acc1 = coopMatMulAdd(ma0_1, mb0, acc1);
                acc0 = coopMatMulAdd(ma1_0, mb1, acc0);
                acc1 = coopMatMulAdd(ma1_1, mb1, acc1);
            }
        }
    }

    float v00 = acc0[0], v10 = acc1[0], v01 = acc0[1], v11 = acc1[1];
#if SOFTCAP_EPILOGUE != 0
    if (pc.softcap > 0.0) {
        v00 = pc.softcap * tanh(v00 * pc.inv_softcap);
        v10 = pc.softcap * tanh(v10 * pc.inv_softcap);
        v01 = pc.softcap * tanh(v01 * pc.inv_softcap);
        v11 = pc.softcap * tanh(v11 * pc.inv_softcap);
    }
#endif
    AgxBufF32W y_buf = AgxBufF32W(pc.y_va);
    const uint gn0 = sg_n0 + fm;
    const uint gn1 = gn0 + 8u;
    if (fn < pc.M) {
        const uint y_row0 = fn * pc.y_stride;
        if (gn0 < pc.N) y_buf.v[y_row0 + gn0] = v00;
        if (gn1 < pc.N) y_buf.v[y_row0 + gn1] = v10;
    }
    if (fn + 1u < pc.M) {
        const uint y_row1 = (fn + 1u) * pc.y_stride;
        if (gn0 < pc.N) y_buf.v[y_row1 + gn0] = v01;
        if (gn1 < pc.N) y_buf.v[y_row1 + gn1] = v11;
    }
}
)GLSL";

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
[[maybe_unused]] static const char * k_agx_w50_hm3_s3_rtr_m28_glsl = R"GLSL(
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
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufVec4R      { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W       { float v[]; };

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

shared float sh_red[2][BATCH_M][4]; // <= 256 B

void main() {
    const uint     wg      = gl_WorkGroupID.x;
    const uint     tid     = gl_LocalInvocationID.x;
    const uint     sg      = tid >> 5u;
    const uint     ln      = tid & 31u;
    const uint     half_id = sg >> 2u;              // 0..1
    const uint     h_sg    = sg & 3u;               // 0..3
    const uint     tid128  = (h_sg << 5u) | ln;     // 0..127
    if (wg >= 64u) return;

    const uint64_t desc_va = pc.descs_va;
    const uint     n_exp   = D_FLD(desc_va, n_expert);
    const uint     n_tok   = min(D_FLD(desc_va, n_tokens), 8u);
    const uint     nm1     = n_tok - 1u;
    const uint     rw_wt   = D_FLD(desc_va, router_wtype);
    BufVec4R       xb      = BufVec4R(D_FLD(desc_va, x_q_va));

    const uint row_start = wg * 2u + half_id;
    for (uint row = row_start; row < n_exp; row += 128u) {
        const uint64_t r_va = D_FLD(desc_va, router_w_va) + uint64_t(row) * uint64_t(D_FLD(desc_va, router_row_B));
        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
#if BATCH_M > 4
        float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
#endif
        if (rw_wt == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            uvec2 p_cur = wb.v[tid128];
            [[dont_unroll]] for (uint k_cur = tid128; k_cur < 576u; k_cur += 128u) {
                const uvec2 p_nxt = wb.v[min(k_cur + 128u, 575u)];
                const vec4  wv    = decode_bf16_uvec2(p_cur);
                uint xk = k_cur;
                a0 += dot(wv, xb.v[xk]); if (1u < n_tok) xk += 576u;
                a1 += dot(wv, xb.v[xk]); if (2u < n_tok) xk += 576u;
                a2 += dot(wv, xb.v[xk]); if (3u < n_tok) xk += 576u;
                a3 += dot(wv, xb.v[xk]);
#if BATCH_M > 4
                if (4u < n_tok) xk += 576u; a4 += dot(wv, xb.v[xk]);
                if (5u < n_tok) xk += 576u; a5 += dot(wv, xb.v[xk]);
                if (6u < n_tok) xk += 576u; a6 += dot(wv, xb.v[xk]);
                if (7u < n_tok) xk += 576u; a7 += dot(wv, xb.v[xk]);
#endif
                p_cur = p_nxt;
            }
        } else if (rw_wt == 0u) {
            ConstBufVec4 wb = ConstBufVec4(r_va);
            vec4 w_cur = wb.v[tid128];
            [[dont_unroll]] for (uint k_cur = tid128; k_cur < 576u; k_cur += 128u) {
                const vec4 w_nxt = wb.v[min(k_cur + 128u, 575u)];
                uint xk = k_cur;
                a0 += dot(w_cur, xb.v[xk]); if (1u < n_tok) xk += 576u;
                a1 += dot(w_cur, xb.v[xk]); if (2u < n_tok) xk += 576u;
                a2 += dot(w_cur, xb.v[xk]); if (3u < n_tok) xk += 576u;
                a3 += dot(w_cur, xb.v[xk]);
#if BATCH_M > 4
                if (4u < n_tok) xk += 576u; a4 += dot(w_cur, xb.v[xk]);
                if (5u < n_tok) xk += 576u; a5 += dot(w_cur, xb.v[xk]);
                if (6u < n_tok) xk += 576u; a6 += dot(w_cur, xb.v[xk]);
                if (7u < n_tok) xk += 576u; a7 += dot(w_cur, xb.v[xk]);
#endif
                w_cur = w_nxt;
            }
        } else {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            uvec2 p_cur = wb.v[tid128];
            [[dont_unroll]] for (uint k_cur = tid128; k_cur < 576u; k_cur += 128u) {
                const uvec2 p_nxt = wb.v[min(k_cur + 128u, 575u)];
                const vec4  wv    = vec4(unpackHalf2x16(p_cur.x), unpackHalf2x16(p_cur.y));
                uint xk = k_cur;
                a0 += dot(wv, xb.v[xk]); if (1u < n_tok) xk += 576u;
                a1 += dot(wv, xb.v[xk]); if (2u < n_tok) xk += 576u;
                a2 += dot(wv, xb.v[xk]); if (3u < n_tok) xk += 576u;
                a3 += dot(wv, xb.v[xk]);
#if BATCH_M > 4
                if (4u < n_tok) xk += 576u; a4 += dot(wv, xb.v[xk]);
                if (5u < n_tok) xk += 576u; a5 += dot(wv, xb.v[xk]);
                if (6u < n_tok) xk += 576u; a6 += dot(wv, xb.v[xk]);
                if (7u < n_tok) xk += 576u; a7 += dot(wv, xb.v[xk]);
#endif
                p_cur = p_nxt;
            }
        }

        const float s0 = subgroupAdd(a0); if (ln == 0u) sh_red[half_id][0][h_sg] = s0;
        const float s1 = subgroupAdd(a1); if (ln == 0u) sh_red[half_id][1][h_sg] = s1;
        const float s2 = subgroupAdd(a2); if (ln == 0u) sh_red[half_id][2][h_sg] = s2;
        const float s3 = subgroupAdd(a3); if (ln == 0u) sh_red[half_id][3][h_sg] = s3;
#if BATCH_M > 4
        const float s4 = subgroupAdd(a4); if (ln == 0u) sh_red[half_id][4][h_sg] = s4;
        const float s5 = subgroupAdd(a5); if (ln == 0u) sh_red[half_id][5][h_sg] = s5;
        const float s6 = subgroupAdd(a6); if (ln == 0u) sh_red[half_id][6][h_sg] = s6;
        const float s7 = subgroupAdd(a7); if (ln == 0u) sh_red[half_id][7][h_sg] = s7;
#endif
        barrier();

        if (h_sg == 0u && ln < uint(BATCH_M) && ln < n_tok) {
            const float logit = (sh_red[half_id][ln][0] + sh_red[half_id][ln][1])
                              + (sh_red[half_id][ln][2] + sh_red[half_id][ln][3]);
            BufF32W(D_FLD(desc_va, router_logits_va)).v[ln * n_exp + row] = logit;
        }
        if (row + 128u < n_exp) barrier();
    }
}
#undef D_FLD
)GLSL";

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
