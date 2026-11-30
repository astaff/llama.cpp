#pragma once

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

static const char * k_agx_moe_s6_m48_dedup_nvfp4_glsl = R"GLSL(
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
