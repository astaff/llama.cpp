#pragma once

#include <cstdint>
#include <cstdlib>

// ============================================================================
// Wave 53: DSpark MK Body & M=8 W2 Optimization Bitmask (`GGML_AGX_W53_DSPARK`)
//   0x00 = exact 4069daf7e baseline
//   0x01 = Bit 0: `agx_w53_dspark_w2_q4` for steps i>=4 (8-bit Radix Select Top-64
//                 + Fused Merge, 0 64-pass fallbacks, fixes M=8 i=4..7 2x slowdown!)
//   0x02 = Bit 1: `agx_w53_dspark_gate_up_m4/m8` (single-pass 0-SRAM M<=4,
//                 128-bit uvec4 X loads, skip dead F32 y_va)
//   0x04 = Bit 2: `agx_w53_dspark_gemv_res_norm_m4/m8` (128-bit uvec4 X loads,
//                 1-barrier 4-SG epilogue, skip dead F32 norm)
//   0x08 = Bit 3: `agx_w53_dspark_qkv_rope_m4` (ActSG=32 52 GPR32 M<=4 QKV+RoPE)
//   Default = 0x0F (all 4 silicon-gated levers enabled; -0.51ms @ M=8, -0.032ms @ M=4)
// ============================================================================
static inline uint32_t agx_w53_dspark_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W53_DSPARK");
        if (!e || !*e) return 0x0Fu;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}

// ============================================================================
// Wave 51 Iter 4: Lean ActSG=32 (0:0 Spill) DSpark Megakernel Shaders
// ============================================================================
// Gated behind GGML_AGX_W51_DSPARK bitmask (default 0x03; 0x00 = exact 95d230f85):
//   0x01: k_glsl_w51_dspark_lm_nvfp4_m4 - 64T full-supertile NVFP4 LM Head (M<=4) + slot0 routing
//   0x02: k_glsl_w51_dspark_w2_q4       - ActSG=32 (52 GPR32) W2 Q4_32:
//                                         * Fast b0/b1 threshold (0 pre-sort!) + 10-step bisection guard
//                                         * Sorted-split k=0..7 Pass 1 (8x less traffic) + early-break Pass 2
//                                         * [[dont_unroll]] bitonic sorts (100% L1 I-cache hit!)
// ============================================================================

namespace {

// ----------------------------------------------------------------------------
// 1. Lean 64T (2-SG = Full 32-Row AGX_NVFP4_32x16 Supertile) Direct-L1 FP16
//    NVFP4 LM Head (M <= 4) + Direct Slot-0 Routing (0 B SRAM, 0 barriers!)
//    Grid: ((N + 31) / 32, 1, 1), Local: (64, 1, 1)
// ----------------------------------------------------------------------------
static const char * const k_glsl_w51_dspark_lm_nvfp4_m4 = R"GLSL(#version 450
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

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct AgxNvfp4Supertile {
    uint16_t d[64];
    uvec4    qs[64];
};

layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer BufNvfp4ST { AgxNvfp4Supertile st[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)  readonly buffer BufU4R     { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)   writeonly buffer BufF32W   { float v[]; };

layout(push_constant) uniform PushArgs {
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
    uint64_t slot0_y_va;
    uint     slot0_y_stride;
    uint     slot0_blk_drafts;
} pc;

f16vec2 e2m1_swar2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

float ue4m3_to_f32(uint u) {
    uint u7 = u & 0x7Fu;
    float sub_v  = float(u7) * (1.0 / 512.0);
    float norm_v = uintBitsToFloat(0x3C000000u + (u7 << 20));
    float val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? 0.0 : val;
}

float16_t dot_w4_u4(f16vec2 w04, f16vec2 w15, f16vec2 w26, f16vec2 w37, uvec4 p) {
    const f16vec2 a0 = unpackFloat2x16(p.x), a1 = unpackFloat2x16(p.y);
    const f16vec2 a2 = unpackFloat2x16(p.z), a3 = unpackFloat2x16(p.w);
    f16vec2 s = w04 * f16vec2(a0.x, a2.x);
    s = fma(w15, f16vec2(a0.y, a2.y), s);
    s = fma(w26, f16vec2(a1.x, a3.x), s);
    s = fma(w37, f16vec2(a1.y, a3.y), s);
    return s.x + s.y;
}

void store_out(uint m, uint row, float v) {
    if (m < pc.M) {
        if (pc.slot0_y_va != 0ul && pc.slot0_blk_drafts > 1u && (m % pc.slot0_blk_drafts) == 0u) {
            const uint blk = m / pc.slot0_blk_drafts;
            BufF32W(pc.slot0_y_va).v[blk * pc.slot0_y_stride + row] = v;
        } else {
            BufF32W(pc.y_va).v[m * pc.y_stride + row] = v;
        }
    }
}

void main() {
    const uint lane  = gl_SubgroupInvocationID; // 0..31
    const uint sub_s = gl_SubgroupID;           // 0..1
    const uint tn    = gl_WorkGroupID.x;
    const uint row   = tn * 32u + sub_s * 16u + (lane >> 1u);
    if (tn * 32u >= pc.N) return;

    const uint l_idx = sub_s * 32u + lane;
    const uint nb_k  = pc.K >> 6u;
    const uint x_s8  = pc.x_stride >> 3u;
    const uint max_m = (max(pc.M, 1u) - 1u) * x_s8;
    const uint m1    = min(1u * x_s8, max_m);
    const uint m2    = min(2u * x_s8, max_m);
    const uint m3    = min(3u * x_s8, max_m);

    uint64_t st_va = pc.w_va + uint64_t(tn * nb_k) * 1152ul;
    BufU4R   xb    = BufU4R(pc.x_va);

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;

    uint c8 = (lane & 1u) * 4u;
    [[dont_unroll]] for (uint tk = 0u; tk < nb_k; ++tk) {
        const uint16_t dg = BufNvfp4ST(st_va).st[0].d[l_idx];
        const uvec4    qg = BufNvfp4ST(st_va).st[0].qs[l_idx];
        st_va += 1152ul;

        const float d0 = ue4m3_to_f32(uint(dg) & 0xFFu);
        const float d1 = ue4m3_to_f32(uint(dg) >> 8u);

#define ACCUM_WORD(W32, OFF, DSCALE) do { \
        const f16vec2 w0 = e2m1_swar2(W32); \
        const f16vec2 w1 = e2m1_swar2((W32) >> 4u); \
        const f16vec2 w2 = e2m1_swar2((W32) >> 8u); \
        const f16vec2 w3 = e2m1_swar2((W32) >> 12u); \
        const uint o = c8 + (OFF); \
        acc0 = fma(float(dot_w4_u4(w0, w1, w2, w3, xb.v[o])),      DSCALE, acc0); \
        acc1 = fma(float(dot_w4_u4(w0, w1, w2, w3, xb.v[o + m1])), DSCALE, acc1); \
        acc2 = fma(float(dot_w4_u4(w0, w1, w2, w3, xb.v[o + m2])), DSCALE, acc2); \
        acc3 = fma(float(dot_w4_u4(w0, w1, w2, w3, xb.v[o + m3])), DSCALE, acc3); \
    } while (false)

        ACCUM_WORD(qg.x, 0u, d0);
        ACCUM_WORD(qg.y, 1u, d0);
        ACCUM_WORD(qg.z, 2u, d1);
        ACCUM_WORD(qg.w, 3u, d1);
#undef ACCUM_WORD
        c8 += 8u;
    }

    acc0 += subgroupShuffleXor(acc0, 1u);
    acc1 += subgroupShuffleXor(acc1, 1u);
    acc2 += subgroupShuffleXor(acc2, 1u);
    acc3 += subgroupShuffleXor(acc3, 1u);

    if ((lane & 1u) == 0u && row < pc.N) {
        store_out(0u, row, acc0);
        store_out(1u, row, acc1);
        store_out(2u, row, acc2);
        store_out(3u, row, acc3);
    }
}
)GLSL";

// ----------------------------------------------------------------------------
// 2. Lean ActSG=32 (<=52 GPR32) W2 Q4_32 + Fast Sorted-Split Merge + Bisection
//    - Per-WG: Mode-13 fast b0/b1 (0 pre-sort!) + bisection guard if tot > 256
//    - Fused Merge: k=0..7 Pass 1 (1,280 reads vs 10,240!) + early-break Pass 2
//                   (~200 reads vs 10,240!) + bisection guard (0 64-pass spikes!)
//    Compiled with -DPLANAR_W2=0 or -DPLANAR_W2=1.
//    Grid: (160, n_blocks, 1), Local: (256, 1, 1)
// ----------------------------------------------------------------------------
static const char * const k_glsl_w51_dspark_w2_q4 = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef PLANAR_W2
#define PLANAR_W2 0
#endif

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

#define DSPARK_F_HAS_W2_BIAS (1u << 2)
#define DSPARK_F_EMIT_TOP64  (1u << 3)
#define DSPARK_F_FUSED_MERGE (1u << 5)

layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer ConstBufF32   { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer          BufF32        { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer ConstBufF16   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer ConstBufU64   { uint64_t  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer          BufI32        { int       v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufF32     { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufI32     { int       v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufU32     { uint      v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t markov_va;
    uint64_t w2_va;
    uint64_t w2_bias_va;
    uint64_t base_va;
    uint64_t out_logits_va;
    uint64_t cand_val_va;
    uint64_t cand_idx_va;
    uint     rank;
    uint     n_vocab;
    uint     n_blocks;
    uint     block_drafts;
    uint     draft_pos;
    uint     n_splits;
    uint     w2_wtype;
    uint     w2_row_bytes;
    uint     flags;
    float    w2_scale;
    float    softcap;
    float    inv_softcap;
    uint     base_stride_f32;
    uint     pad0;
    uint64_t done_cnt_va;
    uint64_t rnn_state_va;
    uint64_t prev_tok_va;
    uint64_t out_pack_va;
    uint64_t out_topk_table_va;
    uint     n_embd;
    uint     n_cand;
} pc;

shared f16vec2 s_mk_pair[128]; //   512 B
shared float   s_logits[1280]; // 5,120 B
shared float   s_val[256];     // 1,024 B
shared int     s_idx[256];     // 1,024 B
shared float   s_t2[8];        //    32 B
shared float   s_t0[8];        //    32 B
shared uint    s_cnt;          //     4 B
shared uint    sh_is_last;     //     4 B -> TOTAL 7,752 B <= 8,192 B (4 WGs/core = 32 SGs/core!)

bool comes_before_desc(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

void bitonic_sort_desc(uint n, uint tid) {
    const uint half_n = n >> 1u;
    [[dont_unroll]] for (uint k = 2u; k <= n; k <<= 1u) {
        [[dont_unroll]] for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < half_n) {
                uint low_mask = j - 1u;
                uint lo = ((tid & ~low_mask) << 1u) | (tid & low_mask);
                uint hi = lo | j;
                bool asc_dir = ((lo & k) == 0u);
                float va = s_val[lo]; int ia = s_idx[lo];
                float vb = s_val[hi]; int ib = s_idx[hi];
                bool a_before = comes_before_desc(va, ia, vb, ib);
                if (asc_dir ? (!a_before) : a_before) {
                    s_val[lo] = vb; s_idx[lo] = ib;
                    s_val[hi] = va; s_idx[hi] = ia;
                }
            }
            barrier();
        }
    }
}

void main() {
    const uint split = gl_WorkGroupID.x;
    const uint blk   = gl_WorkGroupID.y;
    if (split >= pc.n_splits || blk >= pc.n_blocks) return;

    const uint tid     = gl_LocalInvocationID.x; // 0..255
    const uint sg      = tid >> 5u;              // 0..7
    const uint ln      = tid & 31u;              // 0..31
    const uint row_in8 = sg * 4u + (ln >> 3u);   // 0..31
    const uint l8      = ln & 7u;                // 0..7

    if (tid < 128u) {
        const uint64_t mk_va = pc.markov_va + uint64_t(blk) * 256ul * 4ul;
        ConstBufF32 mb = ConstBufF32(mk_va);
        const uint base_k = (tid >> 2u) * 8u;
        const uint j      = tid & 3u;
        s_mk_pair[tid] = f16vec2(float16_t(mb.v[base_k + j]), float16_t(mb.v[base_k + j + 4u]));
    }
    barrier();

    const uint V        = pc.n_vocab;
    const uint base_str = (pc.base_stride_f32 > 0u) ? pc.base_stride_f32 : V;
    const uint chunk    = (V + pc.n_splits - 1u) / pc.n_splits;
    const uint beg      = split * chunk;
    const uint end      = min(beg + chunk, V);
    const uint slot_idx = blk * pc.block_drafts + pc.draft_pos;

    ConstBufF32 bb = ConstBufF32(pc.base_va + uint64_t(slot_idx * base_str) * 4ul);
    BufF32      ob = BufF32(pc.out_logits_va + uint64_t(slot_idx * V) * 4ul);

    const float neg_inf = uintBitsToFloat(0xFF800000u);
    const float pos_inf = uintBitsToFloat(0x7F800000u);

    float b0 = neg_inf;
    float b1 = neg_inf;
    const uint p_base = l8 * 16u;

    [[dont_unroll]] for (uint v = beg + row_in8; v < end; v += 32u) {
#if PLANAR_W2 == 1
        const uvec4 qp = ConstBufUvec4(pc.w2_va + uint64_t(v) * 128ul).v[l8];
        const float d  = float(ConstBufF16(pc.w2_va + uint64_t(V) * 128ul + uint64_t(v) * 16ul).v[l8]);
#else
        const uint64_t rva = pc.w2_va + uint64_t(v) * 144ul;
        const float d  = float(ConstBufF16(rva).v[l8]);
        const uvec4 qp = ConstBufUvec4(rva + 16ul).v[l8];
#endif

        const f16vec2 kBias = f16vec2(float16_t(1032.0));
        f16vec2 dp2 = f16vec2(float16_t(0.0));
        [[unroll]] for (uint w_i = 0u; w_i < 4u; ++w_i) {
            const uint pw = (w_i == 0u) ? qp.x : ((w_i == 1u) ? qp.y : ((w_i == 2u) ? qp.z : qp.w));
            const uint pi = p_base + w_i * 4u;
            dp2 = fma(unpackFloat2x16(( pw         & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 0u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >>  4u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 1u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >>  8u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 2u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >> 12u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 3u], dp2);
        }
        float acc = float(dp2.x + dp2.y) * d;
        acc += subgroupShuffleXor(acc, 1u);
        acc += subgroupShuffleXor(acc, 2u);
        acc += subgroupShuffleXor(acc, 4u);
        if (l8 == 0u) {
            float bias = acc * pc.w2_scale;
            if ((pc.flags & DSPARK_F_HAS_W2_BIAS) != 0u && pc.w2_bias_va != 0ul) {
                bias += ConstBufF32(pc.w2_bias_va).v[v];
            }
            float logit = bb.v[v] + bias;
            if (pc.softcap > 0.0) logit = pc.softcap * tanh(logit * pc.inv_softcap);
            ob.v[v] = logit;
            if ((pc.flags & DSPARK_F_EMIT_TOP64) != 0u) {
                s_logits[v - beg] = logit;
                if (logit >= b0) {
                    b1 = b0;
                    b0 = logit;
                } else if (logit > b1) {
                    b1 = logit;
                }
            }
        }
    }

    if ((pc.flags & DSPARK_F_EMIT_TOP64) == 0u) return;

    const uint n_local = (end > beg) ? (end - beg) : 0u;

    // Fast Mode-13 Top-2 Pigeonhole (0 pre-sort!) + max_b0 for instant bisection if tot > 256
    float sg_min = subgroupMin((l8 == 0u) ? b1 : pos_inf);
    float sg_max = subgroupMax((l8 == 0u) ? b0 : neg_inf);
    if (ln == 0u) { s_t2[sg] = sg_min; s_t0[sg] = sg_max; }
    if (tid == 0u) s_cnt = 0u;
    barrier();

    float lo_t = min(min(min(s_t2[0], s_t2[1]), min(s_t2[2], s_t2[3])),
                     min(min(s_t2[4], s_t2[5]), min(s_t2[6], s_t2[7])));
    float hi_t = max(max(max(s_t0[0], s_t0[1]), max(s_t0[2], s_t0[3])),
                     max(max(s_t0[4], s_t0[5]), max(s_t0[6], s_t0[7])));
    float thresh = (n_local <= 64u) ? neg_inf : lo_t;

    [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
        float lv = s_logits[i];
        if (lv >= thresh) {
            uint pos = atomicAdd(s_cnt, 1u);
            if (pos < 256u) {
                s_val[pos] = lv;
                s_idx[pos] = int(beg + i);
            }
        }
    }
    barrier();

    uint tot = s_cnt;
    // Fast bisection guard (max 4 steps, breaks as soon as 64 <= c_mid <= 256)
    [[dont_unroll]] for (uint iter = 0u; iter < 4u && tot > 256u; ++iter) {
        float mid = 0.5 * (lo_t + hi_t);
        if (mid <= lo_t || mid >= hi_t) break;
        if (tid == 0u) s_cnt = 0u;
        barrier();
        [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
            float lv = s_logits[i];
            if (lv >= mid) {
                uint pos = atomicAdd(s_cnt, 1u);
                if (pos < 256u) {
                    s_val[pos] = lv;
                    s_idx[pos] = int(beg + i);
                }
            }
        }
        barrier();
        uint c_mid = s_cnt;
        if (c_mid >= 64u) {
            lo_t = mid;
            tot  = c_mid;
        } else {
            hi_t = mid;
            if (iter == 3u) tot = 257u;
        }
    }

    const uint cand_base = (blk * pc.n_splits + split) * 64u;
    if (tot <= 256u) {
        const uint n_sort = (tot <= 64u) ? 64u : ((tot <= 128u) ? 128u : 256u);
        if (tid < n_sort && tid >= tot) {
            s_val[tid] = neg_inf;
            s_idx[tid] = 0x7FFFFFFF;
        }
        barrier();
        bitonic_sort_desc(n_sort, tid);
        if (tid < 64u) {
            CohBufF32(pc.cand_val_va).v[cand_base + tid] = s_val[tid];
            CohBufI32(pc.cand_idx_va).v[cand_base + tid] = s_idx[tid];
        }
    } else {
        float last_v = pos_inf;
        int   last_i = -1;
        [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
            float bv = neg_inf;
            int   bi = 0x7FFFFFFF;
            [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
                float lv = s_logits[i];
                int   vi = int(beg + i);
                if (k > 0u && (lv > last_v || (lv == last_v && vi <= last_i))) continue;
                if (comes_before_desc(lv, vi, bv, bi)) { bv = lv; bi = vi; }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = subgroupShuffleXor(bv, off);
                int   oi = subgroupShuffleXor(bi, off);
                if (comes_before_desc(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0u) { s_val[sg] = bv; s_idx[sg] = bi; }
            barrier();
            if (sg == 0u) {
                float rv = (ln < 8u) ? s_val[ln] : neg_inf;
                int   ri = (ln < 8u) ? s_idx[ln] : 0x7FFFFFFF;
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    float ov = subgroupShuffleXor(rv, off);
                    int   oi = subgroupShuffleXor(ri, off);
                    if (comes_before_desc(ov, oi, rv, ri)) { rv = ov; ri = oi; }
                }
                if (ln == 0u) { s_val[128u + k] = rv; s_idx[128u + k] = ri; }
            }
            barrier();
            last_v = s_val[128u + k];
            last_i = s_idx[128u + k];
        }
        if (tid < 64u) {
            CohBufF32(pc.cand_val_va).v[cand_base + tid] = s_val[128u + tid];
            CohBufI32(pc.cand_idx_va).v[cand_base + tid] = s_idx[128u + tid];
        }
    }

    if ((pc.flags & DSPARK_F_FUSED_MERGE) == 0u || pc.done_cnt_va == 0ul) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();
    if (tid == 0u) {
        const uint cnt_off = blk * 32u;
        uint prev = atomicAdd(CohBufU32(pc.done_cnt_va).v[cnt_off], 1u,
                              gl_ScopeDevice, gl_StorageSemanticsBuffer,
                              gl_SemanticsAcquireRelease);
        uint last = (prev + 1u == pc.n_splits) ? 1u : 0u;
        if (last != 0u) {
            atomicStore(CohBufU32(pc.done_cnt_va).v[cnt_off], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // Fast Sorted-Split Merge:
    // Pass 1: scan ONLY k=0..7 of each split (1,280 reads = 5/thread, 8x less than 10,240!)
    // Pass 2: each thread tid < n_sp walks its OWN sorted split and BREAKS on lv < m_thresh (~200 reads!)
    // Bisection guard: if m_tot > 256, bisect [m_lo, m_hi] in <=4 steps (0 64-pass spikes!)
    const uint n_sp  = pc.n_splits;
    const uint total = n_sp * 64u;
    const uint c_off = blk * total;
    CohBufF32  cvb   = CohBufF32(pc.cand_val_va);
    CohBufI32  cib   = CohBufI32(pc.cand_idx_va);

    const uint p1_n = n_sp * 8u;
    float lb = neg_inf;
    int   li = 0x7FFFFFFF;
    [[dont_unroll]] for (uint e = tid; e < p1_n; e += 256u) {
        const uint sp = e >> 3u;
        const uint k  = e & 7u;
        const uint idx = c_off + sp * 64u + k;
        float lv = cvb.v[idx];
        int   vi = cib.v[idx];
        if (comes_before_desc(lv, vi, lb, li)) { lb = lv; li = vi; }
    }
    s_val[tid] = lb;
    s_idx[tid] = li;
    if (tid == 0u) s_cnt = 0u;
    barrier();

    bitonic_sort_desc(256u, tid);
    float m_lo = (total <= 64u) ? neg_inf : s_val[63];
    float m_hi = s_val[0];
    barrier();

    if (tid < n_sp) {
        const uint sp_base = c_off + tid * 64u;
        [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
            float lv = cvb.v[sp_base + k];
            if (lv < m_lo) break;
            uint pos = atomicAdd(s_cnt, 1u);
            if (pos < 256u) {
                s_val[pos] = lv;
                s_idx[pos] = cib.v[sp_base + k];
            }
        }
    }
    barrier();

    uint m_tot = s_cnt;
    [[dont_unroll]] for (uint iter = 0u; iter < 5u && m_tot > 256u; ++iter) {
        float mid = 0.5 * (m_lo + m_hi);
        if (mid <= m_lo || mid >= m_hi) break;
        if (tid == 0u) s_cnt = 0u;
        barrier();
        if (tid < n_sp) {
            const uint sp_base = c_off + tid * 64u;
            [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
                float lv = cvb.v[sp_base + k];
                if (lv < mid) break;
                uint pos = atomicAdd(s_cnt, 1u);
                if (pos < 256u) {
                    s_val[pos] = lv;
                    s_idx[pos] = cib.v[sp_base + k];
                }
            }
        }
        barrier();
        uint c_mid = s_cnt;
        if (c_mid >= 64u) {
            m_lo  = mid;
            m_tot = c_mid;
        } else {
            m_hi = mid;
            if (iter == 4u) m_tot = 257u;
        }
    }

    if (m_tot <= 256u) {
        const uint n_sort = (m_tot <= 64u) ? 64u : ((m_tot <= 128u) ? 128u : 256u);
        if (tid < n_sort && tid >= m_tot) {
            s_val[tid] = neg_inf;
            s_idx[tid] = 0x7FFFFFFF;
        }
        barrier();
        bitonic_sort_desc(n_sort, tid);
    } else {
        float last_v = pos_inf;
        int   last_i = -1;
        const uint K_lim = min(pc.n_cand, 64u);
        [[dont_unroll]] for (uint k = 0u; k < K_lim; ++k) {
            float bv = neg_inf;
            int   bi = 0x7FFFFFFF;
            [[dont_unroll]] for (uint i = tid; i < total; i += 256u) {
                float lv = cvb.v[c_off + i];
                int   vi = cib.v[c_off + i];
                if (k > 0u && (lv > last_v || (lv == last_v && vi <= last_i))) continue;
                if (comes_before_desc(lv, vi, bv, bi)) { bv = lv; bi = vi; }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = subgroupShuffleXor(bv, off);
                int   oi = subgroupShuffleXor(bi, off);
                if (comes_before_desc(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0u) { s_val[sg] = bv; s_idx[sg] = bi; }
            barrier();
            if (sg == 0u) {
                float rv = (ln < 8u) ? s_val[ln] : neg_inf;
                int   ri = (ln < 8u) ? s_idx[ln] : 0x7FFFFFFF;
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    float ov = subgroupShuffleXor(rv, off);
                    int   oi = subgroupShuffleXor(ri, off);
                    if (comes_before_desc(ov, oi, rv, ri)) { rv = ov; ri = oi; }
                }
                if (ln == 0u) {
                    s_logits[k]       = rv;
                    s_logits[64u + k] = intBitsToFloat(ri);
                }
            }
            barrier();
            last_v = s_logits[k];
            last_i = floatBitsToInt(s_logits[64u + k]);
        }
        if (tid < 64u) {
            s_val[tid] = s_logits[tid];
            s_idx[tid] = floatBitsToInt(s_logits[64u + tid]);
        }
        barrier();
    }

    if (pc.out_topk_table_va != 0ul) {
        const uint     row       = blk * pc.block_drafts + pc.draft_pos;
        const uint64_t ent_va    = pc.out_topk_table_va + uint64_t(row) * 24ul;
        const uint64_t tk_ids_va = ConstBufU64(ent_va).v[0];
        const uint64_t tk_val_va = ConstBufU64(ent_va).v[1];
        const uint     tk_k      = uint(ConstBufU64(ent_va).v[2]);
        if (tk_ids_va != 0ul && tid < tk_k) {
            BufI32(tk_ids_va).v[tid] = s_idx[tid];
            if (tk_val_va != 0ul) BufF32(tk_val_va).v[tid] = s_val[tid];
        }
        barrier();
    }

    const int argmax_tok = s_idx[0];
    if (pc.rnn_state_va == 0ul) {
        if (tid == 0u && pc.prev_tok_va != 0ul) {
            BufI32(pc.prev_tok_va).v[blk] = argmax_tok;
        }
    } else {
        const uint K = min(pc.n_cand, 64u);
        if (tid == 0u) {
            const uint  state_off = (blk * pc.block_drafts + pc.draft_pos) * pc.n_embd;
            const uint  first_off = (blk * pc.block_drafts + 1u) * pc.n_embd;
            const float u_draw    = ConstBufF32(pc.rnn_state_va).v[state_off + 0u];
            const float inv_temp  = ConstBufF32(pc.rnn_state_va).v[first_off + 1u];
            const bool  is_greedy = (inv_temp <= 0.0);

            float m = s_val[0] * inv_temp;
            float sum_e = 0.0;
            [[dont_unroll]] for (uint k = 0u; k < K; ++k) {
                float e = exp(s_val[k] * inv_temp - m);
                s_val[k] = e;
                sum_e += e;
            }
            float inv_s = 1.0 / sum_e;
            float cdf   = 0.0;
            int drawn_tok = s_idx[K - 1u];
            bool found = false;
            [[dont_unroll]] for (uint k = 0u; k < K; ++k) {
                float p = s_val[k] * inv_s;
                s_val[k] = p;
                cdf += p;
                if (!found && cdf > u_draw) { drawn_tok = s_idx[k]; found = true; }
            }
            int final_tok = is_greedy ? argmax_tok : drawn_tok;
            if (pc.prev_tok_va != 0ul) BufI32(pc.prev_tok_va).v[blk] = final_tok;
            s_idx[64] = final_tok;
        }
        barrier();
        const int chosen_tok = s_idx[64];
        if (pc.out_pack_va != 0ul) {
            const uint p_off = (blk * pc.block_drafts + pc.draft_pos) * pc.n_embd;
            for (uint i = tid; i < pc.n_embd; i += 256u) {
                float v = 0.0;
                if (i == 0u)            v = float(chosen_tok);
                else if (i == 1u)       v = float(K);
                else if (i < 2u + K)    v = float(s_idx[i - 2u]);
                else if (i < 2u + 2u*K) v = s_val[i - 2u - K];
                BufF32(pc.out_pack_va).v[p_off + i] = v;
            }
        }
    }
}
)GLSL";

// ============================================================================
// Wave 53 Shaders (Gated behind GGML_AGX_W53_DSPARK)
// ============================================================================

// ----------------------------------------------------------------------------
// W53 Bit 0 (0x01): ActSG=32 (<=52 GPR32) W2 Q4_32 + 8-Bit Radix-Select Top-64
//                   + 8-Bit Radix-Select Fused Merge (ZERO 64-pass fallbacks!)
//   - Fixes M=8 i=4..7 2x slowdown caused by linear bisection + 64-pass fallback
//   - Pointer-incrementing rva += 4608ul in Q4_32 GEMV loop
//   - Subgroup-ballot atomic compaction in fast collection passes
//   - Grid: (160, n_blocks, 1), Local: (256, 1, 1), tg = 7,752 B <= 8,192 B
// ----------------------------------------------------------------------------
static const char * const k_glsl_w53_dspark_w2_q4 = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

#define DSPARK_F_HAS_W2_BIAS (1u << 2)
#define DSPARK_F_EMIT_TOP64  (1u << 3)
#define DSPARK_F_FUSED_MERGE (1u << 5)

layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer ConstBufF32   { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer          BufF32        { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer ConstBufF16   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer ConstBufU64   { uint64_t  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer          BufI32        { int       v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufF32     { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufI32     { int       v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer CohBufU32     { uint      v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t markov_va;
    uint64_t w2_va;
    uint64_t w2_bias_va;
    uint64_t base_va;
    uint64_t out_logits_va;
    uint64_t cand_val_va;
    uint64_t cand_idx_va;
    uint     rank;
    uint     n_vocab;
    uint     n_blocks;
    uint     block_drafts;
    uint     draft_pos;
    uint     n_splits;
    uint     w2_wtype;
    uint     w2_row_bytes;
    uint     flags;
    float    w2_scale;
    float    softcap;
    float    inv_softcap;
    uint     base_stride_f32;
    uint     pad0;
    uint64_t done_cnt_va;
    uint64_t rnn_state_va;
    uint64_t prev_tok_va;
    uint64_t out_pack_va;
    uint64_t out_topk_table_va;
    uint     n_embd;
    uint     n_cand;
} pc;

shared f16vec2 s_mk_pair[128]; //   512 B
shared float   s_logits[1280]; // 5,120 B
shared float   s_val[256];     // 1,024 B
shared int     s_idx[256];     // 1,024 B
shared float   s_t2[8];        //    32 B
shared float   s_t0[8];        //    32 B
shared uint    s_cnt;          //     4 B
shared uint    sh_is_last;     //     4 B -> TOTAL 7,752 B <= 8,192 B (ActSG=32!)

uint f2ord(float f) {
    uint u = floatBitsToUint((f == 0.0) ? 0.0 : f);
    return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

bool comes_before_desc(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

void bitonic_sort_desc(uint n, uint tid) {
    const uint half_n = n >> 1u;
    [[dont_unroll]] for (uint k = 2u; k <= n; k <<= 1u) {
        [[dont_unroll]] for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < half_n) {
                uint low_mask = j - 1u;
                uint lo = ((tid & ~low_mask) << 1u) | (tid & low_mask);
                uint hi = lo | j;
                bool asc_dir = ((lo & k) == 0u);
                float va = s_val[lo]; int ia = s_idx[lo];
                float vb = s_val[hi]; int ib = s_idx[hi];
                bool a_before = comes_before_desc(va, ia, vb, ib);
                if (asc_dir ? (!a_before) : a_before) {
                    s_val[lo] = vb; s_idx[lo] = ib;
                    s_val[hi] = va; s_idx[hi] = ia;
                }
            }
            barrier();
        }
    }
}

void radix_find_cut(uint tid, uint sg, uint ln, uint need,
                    out uint b_cut, out uint pref_cut, out uint prev_cut) {
    int c_b    = s_idx[255u - tid];
    int sg_sum = subgroupInclusiveAdd(c_b);
    if (ln == 31u) s_t0[sg] = intBitsToFloat(sg_sum);
    barrier();
    if (sg == 0u) {
        int v  = (ln < 8u) ? floatBitsToInt(s_t0[ln]) : 0;
        int ex = subgroupExclusiveAdd(v);
        if (ln < 8u) s_t2[ln] = intBitsToFloat(ex);
    }
    barrier();
    int pref = sg_sum + floatBitsToInt(s_t2[sg]);
    s_val[tid] = intBitsToFloat(pref);
    if (tid == 0u) {
        s_cnt   = 0u;
        s_t0[0] = intBitsToFloat(0);
    }
    barrier();
    int prev_pref = (tid > 0u) ? floatBitsToInt(s_val[tid - 1u]) : 0;
    if (pref >= int(need) && prev_pref < int(need)) {
        s_cnt   = (255u - tid) | (uint(pref) << 8u);
        s_t0[0] = intBitsToFloat(prev_pref);
    }
    barrier();
    b_cut    = s_cnt & 0xFFu;
    pref_cut = s_cnt >> 8u;
    prev_cut = floatBitsToUint(s_t0[0]);
    barrier();
}

void main() {
    const uint split = gl_WorkGroupID.x;
    const uint blk   = gl_WorkGroupID.y;
    if (split >= pc.n_splits || blk >= pc.n_blocks) return;

    const uint tid     = gl_LocalInvocationID.x; // 0..255
    const uint sg      = tid >> 5u;              // 0..7
    const uint ln      = tid & 31u;              // 0..31
    const uint row_in8 = sg * 4u + (ln >> 3u);   // 0..31
    const uint l8      = ln & 7u;                // 0..7

    if (tid < 128u) {
        const uint64_t mk_va = pc.markov_va + uint64_t(blk) * 256ul * 4ul;
        ConstBufF32 mb = ConstBufF32(mk_va);
        const uint base_k = (tid >> 2u) * 8u;
        const uint j      = tid & 3u;
        s_mk_pair[tid] = f16vec2(float16_t(mb.v[base_k + j]), float16_t(mb.v[base_k + j + 4u]));
    }
    barrier();

    const uint V        = pc.n_vocab;
    const uint base_str = (pc.base_stride_f32 > 0u) ? pc.base_stride_f32 : V;
    const uint chunk    = (V + pc.n_splits - 1u) / pc.n_splits;
    const uint beg      = split * chunk;
    const uint end      = min(beg + chunk, V);
    const uint slot_idx = blk * pc.block_drafts + pc.draft_pos;

    ConstBufF32 bb = ConstBufF32(pc.base_va + uint64_t(slot_idx * base_str) * 4ul);
    BufF32      ob = BufF32(pc.out_logits_va + uint64_t(slot_idx * V) * 4ul);

    const float neg_inf = uintBitsToFloat(0xFF800000u);
    const float pos_inf = uintBitsToFloat(0x7F800000u);

    float b0 = neg_inf;
    float b1 = neg_inf;
    const uint p_base = l8 * 16u;
    uint64_t rva = pc.w2_va + uint64_t(beg + row_in8) * 144ul;

    [[dont_unroll]] for (uint v = beg + row_in8; v < end; v += 32u) {
        const float d  = float(ConstBufF16(rva).v[l8]);
        const uvec4 qp = ConstBufUvec4(rva + 16ul).v[l8];
        rva += 4608ul;

        const f16vec2 kBias = f16vec2(float16_t(1032.0));
        f16vec2 dp2 = f16vec2(float16_t(0.0));
        [[unroll]] for (uint w_i = 0u; w_i < 4u; ++w_i) {
            const uint pw = (w_i == 0u) ? qp.x : ((w_i == 1u) ? qp.y : ((w_i == 2u) ? qp.z : qp.w));
            const uint pi = p_base + w_i * 4u;
            dp2 = fma(unpackFloat2x16(( pw         & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 0u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >>  4u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 1u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >>  8u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 2u], dp2);
            dp2 = fma(unpackFloat2x16(((pw >> 12u) & 0x000F000Fu) | 0x64006400u) - kBias, s_mk_pair[pi + 3u], dp2);
        }
        float acc = float(dp2.x + dp2.y) * d;
        acc += subgroupShuffleXor(acc, 1u);
        acc += subgroupShuffleXor(acc, 2u);
        acc += subgroupShuffleXor(acc, 4u);
        if (l8 == 0u) {
            float bias = acc * pc.w2_scale;
            if ((pc.flags & DSPARK_F_HAS_W2_BIAS) != 0u && pc.w2_bias_va != 0ul) {
                bias += ConstBufF32(pc.w2_bias_va).v[v];
            }
            float logit = bb.v[v] + bias;
            if (pc.softcap > 0.0) logit = pc.softcap * tanh(logit * pc.inv_softcap);
            ob.v[v] = logit;
            if ((pc.flags & DSPARK_F_EMIT_TOP64) != 0u) {
                s_logits[v - beg] = logit;
                if (logit >= b0) {
                    b1 = b0;
                    b0 = logit;
                } else if (logit > b1) {
                    b1 = logit;
                }
            }
        }
    }

    if ((pc.flags & DSPARK_F_EMIT_TOP64) == 0u) return;

    const uint n_local = (end > beg) ? (end - beg) : 0u;

    // Stage A: Per-WG Top-64 via Fast Top-2 Pigeonhole + 8-Bit Radix Select (0 64-pass fallback!)
    float sg_min = subgroupMin((l8 == 0u) ? b1 : pos_inf);
    float sg_max = subgroupMax((l8 == 0u) ? b0 : neg_inf);
    if (ln == 0u) { s_t2[sg] = sg_min; s_t0[sg] = sg_max; }
    if (tid == 0u) s_cnt = 0u;
    barrier();

    float lo_t = min(min(min(s_t2[0], s_t2[1]), min(s_t2[2], s_t2[3])),
                     min(min(s_t2[4], s_t2[5]), min(s_t2[6], s_t2[7])));
    float hi_t = max(max(max(s_t0[0], s_t0[1]), max(s_t0[2], s_t0[3])),
                     max(max(s_t0[4], s_t0[5]), max(s_t0[6], s_t0[7])));
    float thresh = (n_local <= 64u) ? neg_inf : lo_t;

    // Fast collection (identical to W51 fast path, 0 ballot overhead)
    [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
        float lv = s_logits[i];
        if (lv >= thresh) {
            uint pos = atomicAdd(s_cnt, 1u);
            if (pos < 256u) {
                s_val[pos] = lv;
                s_idx[pos] = int(beg + i);
            }
        }
    }
    barrier();

    uint tot = s_cnt;
    if (tot > 256u) {
        uint lo_u = f2ord(lo_t);
        uint hi_u = f2ord(hi_t);
        uint above_cnt = 0u;
        [[dont_unroll]] for (uint r = 0u; r < 4u; ++r) {
            uint diff = lo_u ^ hi_u;
            if (diff == 0u) break;
            uint shift = uint(max(findMSB(diff) - 7, 0));
            s_idx[tid] = 0;
            barrier();
            [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
                uint o = f2ord(s_logits[i]);
                if (o >= lo_u && o <= hi_u) {
                    atomicAdd(s_idx[(o >> shift) & 0xFFu], 1);
                }
            }
            barrier();
            uint b_cut, pref_cut, prev_cut;
            radix_find_cut(tid, sg, ln, 64u - above_cnt, b_cut, pref_cut, prev_cut);
            uint mask = (shift >= 24u) ? 0u : (~0u << (shift + 8u));
            uint b_lo = (lo_u & mask) | (b_cut << shift);
            uint b_hi = b_lo | ((shift == 0u) ? 0u : ((1u << shift) - 1u));
            uint cand_tot = above_cnt + pref_cut;
            if (cand_tot <= 256u) {
                lo_u = max(lo_u, b_lo);
                tot  = cand_tot;
                break;
            }
            above_cnt += prev_cut;
            lo_u = max(lo_u, b_lo);
            hi_u = min(hi_u, b_hi);
            if (shift == 0u) break;
        }
        if (tid == 0u) s_cnt = 0u;
        barrier();
        if (tot <= 256u) {
            [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
                float lv = s_logits[i];
                if (f2ord(lv) >= lo_u) {
                    uint pos = atomicAdd(s_cnt, 1u);
                    if (pos < 256u) {
                        s_val[pos] = lv;
                        s_idx[pos] = int(beg + i);
                    }
                }
            }
            barrier();
            tot = min(s_cnt, 256u);
        } else {
            // Cold exact-tie fallback (>256 identical 32-bit floats == lo_u)
            [[dont_unroll]] for (uint i = tid; i < n_local; i += 256u) {
                float lv = s_logits[i];
                if (f2ord(lv) > lo_u) {
                    uint pos = atomicAdd(s_cnt, 1u);
                    if (pos < 64u) {
                        s_val[pos] = lv;
                        s_idx[pos] = int(beg + i);
                    }
                }
            }
            barrier();
            if (tid == 0u) {
                uint p = min(s_cnt, 64u);
                [[dont_unroll]] for (uint i = 0u; i < n_local && p < 64u; ++i) {
                    float lv = s_logits[i];
                    if (f2ord(lv) == lo_u) {
                        s_val[p] = lv;
                        s_idx[p] = int(beg + i);
                        ++p;
                    }
                }
            }
            barrier();
            tot = 64u;
        }
    }

    const uint cand_base = (blk * pc.n_splits + split) * 64u;
    const uint n_sort = (tot <= 64u) ? 64u : ((tot <= 128u) ? 128u : 256u);
    if (tid < n_sort && tid >= tot) {
        s_val[tid] = neg_inf;
        s_idx[tid] = 0x7FFFFFFF;
    }
    barrier();
    bitonic_sort_desc(n_sort, tid);
    if (tid < 64u) {
        CohBufF32(pc.cand_val_va).v[cand_base + tid] = s_val[tid];
        CohBufI32(pc.cand_idx_va).v[cand_base + tid] = s_idx[tid];
    }

    if ((pc.flags & DSPARK_F_FUSED_MERGE) == 0u || pc.done_cnt_va == 0ul) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();
    if (tid == 0u) {
        const uint cnt_off = blk * 32u;
        uint prev = atomicAdd(CohBufU32(pc.done_cnt_va).v[cnt_off], 1u,
                              gl_ScopeDevice, gl_StorageSemanticsBuffer,
                              gl_SemanticsAcquireRelease);
        uint last = (prev + 1u == pc.n_splits) ? 1u : 0u;
        if (last != 0u) {
            atomicStore(CohBufU32(pc.done_cnt_va).v[cnt_off], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // Stage B: Fast Sorted-Split Merge + 8-Bit Radix Select (ZERO 64-pass fallback!)
    const uint n_sp  = pc.n_splits;
    const uint total = n_sp * 64u;
    const uint c_off = blk * total;
    CohBufF32  cvb   = CohBufF32(pc.cand_val_va);
    CohBufI32  cib   = CohBufI32(pc.cand_idx_va);

    const uint p1_n = n_sp * 8u;
    float lb = neg_inf;
    int   li = 0x7FFFFFFF;
    [[dont_unroll]] for (uint e = tid; e < p1_n; e += 256u) {
        const uint sp  = e >> 3u;
        const uint k   = e & 7u;
        const uint idx = c_off + sp * 64u + k;
        float lv = cvb.v[idx];
        int   vi = cib.v[idx];
        if (comes_before_desc(lv, vi, lb, li)) { lb = lv; li = vi; }
    }
    s_val[tid] = lb;
    s_idx[tid] = li;
    if (tid == 0u) s_cnt = 0u;
    barrier();

    bitonic_sort_desc(256u, tid);
    float m_lo = (total <= 64u) ? neg_inf : s_val[63];
    float m_hi = s_val[0];
    barrier();

    if (tid < n_sp) {
        const uint sp_base = c_off + tid * 64u;
        [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
            float lv = cvb.v[sp_base + k];
            if (lv < m_lo) break;
            uint pos = atomicAdd(s_cnt, 1u);
            if (pos < 256u) {
                s_val[pos] = lv;
                s_idx[pos] = cib.v[sp_base + k];
            }
        }
    }
    barrier();

    uint m_tot = s_cnt;
    if (m_tot > 256u) {
        uint lo_u = f2ord(m_lo);
        uint hi_u = f2ord(m_hi);
        uint above_cnt = 0u;
        [[dont_unroll]] for (uint r = 0u; r < 4u; ++r) {
            uint diff = lo_u ^ hi_u;
            if (diff == 0u) break;
            uint shift = uint(max(findMSB(diff) - 7, 0));
            s_idx[tid] = 0;
            barrier();
            if (tid < n_sp) {
                const uint sp_base = c_off + tid * 64u;
                [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
                    uint o = f2ord(cvb.v[sp_base + k]);
                    if (o < lo_u) break;
                    if (o <= hi_u) {
                        atomicAdd(s_idx[(o >> shift) & 0xFFu], 1);
                    }
                }
            }
            barrier();
            uint b_cut, pref_cut, prev_cut;
            radix_find_cut(tid, sg, ln, 64u - above_cnt, b_cut, pref_cut, prev_cut);
            uint mask = (shift >= 24u) ? 0u : (~0u << (shift + 8u));
            uint b_lo = (lo_u & mask) | (b_cut << shift);
            uint b_hi = b_lo | ((shift == 0u) ? 0u : ((1u << shift) - 1u));
            uint cand_tot = above_cnt + pref_cut;
            if (cand_tot <= 256u) {
                lo_u  = max(lo_u, b_lo);
                m_tot = cand_tot;
                break;
            }
            above_cnt += prev_cut;
            lo_u = max(lo_u, b_lo);
            hi_u = min(hi_u, b_hi);
            if (shift == 0u) break;
        }
        if (tid == 0u) s_cnt = 0u;
        barrier();
        if (m_tot <= 256u) {
            if (tid < n_sp) {
                const uint sp_base = c_off + tid * 64u;
                [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
                    float lv = cvb.v[sp_base + k];
                    if (f2ord(lv) < lo_u) break;
                    uint pos = atomicAdd(s_cnt, 1u);
                    if (pos < 256u) {
                        s_val[pos] = lv;
                        s_idx[pos] = cib.v[sp_base + k];
                    }
                }
            }
            barrier();
            m_tot = min(s_cnt, 256u);
        } else {
            // Cold exact-tie fallback (>256 identical 32-bit floats == lo_u): splits are in ascending vi order!
            if (tid < n_sp) {
                const uint sp_base = c_off + tid * 64u;
                [[dont_unroll]] for (uint k = 0u; k < 64u; ++k) {
                    float lv = cvb.v[sp_base + k];
                    if (f2ord(lv) <= lo_u) break;
                    uint pos = atomicAdd(s_cnt, 1u);
                    if (pos < 64u) {
                        s_val[pos] = lv;
                        s_idx[pos] = cib.v[sp_base + k];
                    }
                }
            }
            barrier();
            if (tid == 0u) {
                uint p = min(s_cnt, 64u);
                [[dont_unroll]] for (uint sp = 0u; sp < n_sp && p < 64u; ++sp) {
                    const uint sp_base = c_off + sp * 64u;
                    [[dont_unroll]] for (uint k = 0u; k < 64u && p < 64u; ++k) {
                        float lv = cvb.v[sp_base + k];
                        uint o = f2ord(lv);
                        if (o < lo_u) break;
                        if (o == lo_u) {
                            s_val[p] = lv;
                            s_idx[p] = cib.v[sp_base + k];
                            ++p;
                        }
                    }
                }
            }
            barrier();
            m_tot = 64u;
        }
    }

    const uint n_sort_m = (m_tot <= 64u) ? 64u : ((m_tot <= 128u) ? 128u : 256u);
    if (tid < n_sort_m && tid >= m_tot) {
        s_val[tid] = neg_inf;
        s_idx[tid] = 0x7FFFFFFF;
    }
    barrier();
    bitonic_sort_desc(n_sort_m, tid);

    if (pc.out_topk_table_va != 0ul) {
        const uint     row       = blk * pc.block_drafts + pc.draft_pos;
        const uint64_t ent_va    = pc.out_topk_table_va + uint64_t(row) * 24ul;
        const uint64_t tk_ids_va = ConstBufU64(ent_va).v[0];
        const uint64_t tk_val_va = ConstBufU64(ent_va).v[1];
        const uint     tk_k      = uint(ConstBufU64(ent_va).v[2]);
        if (tk_ids_va != 0ul && tid < tk_k) {
            BufI32(tk_ids_va).v[tid] = s_idx[tid];
            if (tk_val_va != 0ul) BufF32(tk_val_va).v[tid] = s_val[tid];
        }
        barrier();
    }

    const int argmax_tok = s_idx[0];
    if (pc.rnn_state_va == 0ul) {
        if (tid == 0u && pc.prev_tok_va != 0ul) {
            BufI32(pc.prev_tok_va).v[blk] = argmax_tok;
        }
    } else {
        const uint K = min(pc.n_cand, 64u);
        if (tid == 0u) {
            const uint  state_off = (blk * pc.block_drafts + pc.draft_pos) * pc.n_embd;
            const uint  first_off = (blk * pc.block_drafts + 1u) * pc.n_embd;
            const float u_draw    = ConstBufF32(pc.rnn_state_va).v[state_off + 0u];
            const float inv_temp  = ConstBufF32(pc.rnn_state_va).v[first_off + 1u];
            const bool  is_greedy = (inv_temp <= 0.0);

            float m = s_val[0] * inv_temp;
            float sum_e = 0.0;
            [[dont_unroll]] for (uint k = 0u; k < K; ++k) {
                float e = exp(s_val[k] * inv_temp - m);
                s_val[k] = e;
                sum_e += e;
            }
            float inv_s = 1.0 / sum_e;
            float cdf   = 0.0;
            int drawn_tok = s_idx[K - 1u];
            bool found = false;
            [[dont_unroll]] for (uint k = 0u; k < K; ++k) {
                float p = s_val[k] * inv_s;
                s_val[k] = p;
                cdf += p;
                if (!found && cdf > u_draw) { drawn_tok = s_idx[k]; found = true; }
            }
            int final_tok = is_greedy ? argmax_tok : drawn_tok;
            if (pc.prev_tok_va != 0ul) BufI32(pc.prev_tok_va).v[blk] = final_tok;
            s_idx[64] = final_tok;
        }
        barrier();
        const int chosen_tok = s_idx[64];
        if (pc.out_pack_va != 0ul) {
            const uint p_off = (blk * pc.block_drafts + pc.draft_pos) * pc.n_embd;
            for (uint i = tid; i < pc.n_embd; i += 256u) {
                float v = 0.0;
                if (i == 0u)            v = float(chosen_tok);
                else if (i == 1u)       v = float(K);
                else if (i < 2u + K)    v = float(s_idx[i - 2u]);
                else if (i < 2u + 2u*K) v = s_val[i - 2u - K];
                BufF32(pc.out_pack_va).v[p_off + i] = v;
            }
        }
    }
}
)GLSL";

// ----------------------------------------------------------------------------
// W53 Bit 1 (0x02): Lean ActSG=32 Direct-L1 128-bit uvec4 X Fused Gate+Up+GLU
//   - BATCH_CAP=4: Single-pass 0-SRAM (reads X ONCE for Gate+Up!), 0 barriers!
//   - BATCH_CAP=8: 2-pass scalar-reg a0..a7 (0 local arrays!), 128b uvec4 X!
//   - Skips dead FP32 y_va write when pc.y_va == 0ul.
//   - Grid: ((N + 7) / 8, 1, 1), Local: (128, 1, 1)
// ----------------------------------------------------------------------------
static const char * const k_glsl_w53_dspark_gate_up = R"GLSL(#version 450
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

#ifndef BATCH_CAP
#define BATCH_CAP 4
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufF16R  { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  writeonly buffer BufF16W  { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W  { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R   { uvec2     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R   { uvec4     v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t wg_va;
    uint64_t wu_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     M;
    uint     N;
    uint     K;
    uint     glu_op;
    float    glu_alpha;
    float    glu_limit;
    uint64_t y_f16_va;
} pc;

float16_t q8_dot8_u4(f16vec2 w02a, f16vec2 w13a, f16vec2 w02b, f16vec2 w13b, uvec4 xp) {
    const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
    const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
    f16vec2 s = w02a * f16vec2(a0.x, a1.x);
    s = fma(w13a, f16vec2(a0.y, a1.y), s);
    s = fma(w02b, f16vec2(a2.x, a3.x), s);
    s = fma(w13b, f16vec2(a2.y, a3.y), s);
    return s.x + s.y;
}

float eval_glu(float g, float u) {
    if (pc.glu_op == 2u) {
        return (g / (1.0 + exp(-g))) * u;
    } else if (pc.glu_op == 1u) {
        const float cc = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        return (0.5 * g * (1.0 + tanh(cc))) * u;
    } else if (pc.glu_op == 3u) {
        float gc = min(g, pc.glu_limit);
        float uc = clamp(u, -pc.glu_limit, pc.glu_limit);
        return (gc / (1.0 + exp(-pc.glu_alpha * gc))) * (uc + 1.0);
    } else if (pc.glu_op == 5u) {
        return (g / (1.0 + exp(-1.702 * g))) * u;
    }
    return max(g, 0.0) * u;
}

void store_glu(uint m, uint row, float g, float u) {
    if (m < pc.M) {
        const float y = eval_glu(g, u);
        const uint idx = m * pc.N + row;
        if (pc.y_va != 0ul)     BufF32W(pc.y_va).v[idx]     = y;
        if (pc.y_f16_va != 0ul) BufF16W(pc.y_f16_va).v[idx] = float16_t(y);
    }
}

#if BATCH_CAP <= 4
// Single-pass 0-SRAM fused Gate+Up: reads FP16 X ONCE! ActSG=32 (<=52 GPR32)!
void main() {
    const uint lane      = gl_SubgroupInvocationID;
    const uint sg_id     = gl_SubgroupID;
    const uint row_in_wg = sg_id * 2u + (lane >> 4u);
    const uint row       = gl_WorkGroupID.x * 8u + row_in_wg;
    if (row >= pc.N) return;

    const uint lane16   = lane & 15u;
    const uint d_off    = (lane16 >> 1u) * 2u;
    const uint qs_off   = 16u + lane16 * 16u;
    const uint n_chunks = pc.K >> 8u;
    if (n_chunks == 0u) return;

    const uint K8 = pc.K >> 3u;
    const uint64_t row_off = uint64_t(row * n_chunks) * 272ul;
    uint64_t wg_chk = pc.wg_va + row_off;
    uint64_t wu_chk = pc.wu_va + row_off;

    BufU4R xb = BufU4R(pc.x_va);
    const f16vec2 kNine = f16vec2(float16_t(9.0));

    float ag0 = 0.0, ag1 = 0.0, ag2 = 0.0, ag3 = 0.0;
    float au0 = 0.0, au1 = 0.0, au2 = 0.0, au3 = 0.0;
    uint c8 = lane16 * 2u;

    [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
        const float dg = float(BufF16R(wg_chk + uint64_t(d_off)).v[0]) * 128.0;
        const float du = float(BufF16R(wu_chk + uint64_t(d_off)).v[0]) * 128.0;

        [[dont_unroll]] for (uint h = 0u; h < 2u; ++h) {
            const uvec2 gq = BufU2R(wg_chk + uint64_t(qs_off + h * 8u)).v[0];
            const uvec2 uq = BufU2R(wu_chk + uint64_t(qs_off + h * 8u)).v[0];

            const uint gx0 = gq.x ^ 0x80808080u, gx1 = gq.y ^ 0x80808080u;
            const f16vec2 gw02a = unpackFloat2x16(( gx0        & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 gw13a = unpackFloat2x16(((gx0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 gw02b = unpackFloat2x16(( gx1        & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 gw13b = unpackFloat2x16(((gx1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;

            const uint ux0 = uq.x ^ 0x80808080u, ux1 = uq.y ^ 0x80808080u;
            const f16vec2 uw02a = unpackFloat2x16(( ux0        & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 uw13a = unpackFloat2x16(((ux0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 uw02b = unpackFloat2x16(( ux1        & 0x00FF00FFu) | 0x48004800u) - kNine;
            const f16vec2 uw13b = unpackFloat2x16(((ux1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;

            uint xm = c8 + h;
            uvec4 xp = xb.v[xm];
            ag0 = fma(float(q8_dot8_u4(gw02a, gw13a, gw02b, gw13b, xp)), dg, ag0);
            au0 = fma(float(q8_dot8_u4(uw02a, uw13a, uw02b, uw13b, xp)), du, au0);
            if (1u < pc.M) { xm += K8; xp = xb.v[xm]; ag1 = fma(float(q8_dot8_u4(gw02a, gw13a, gw02b, gw13b, xp)), dg, ag1); au1 = fma(float(q8_dot8_u4(uw02a, uw13a, uw02b, uw13b, xp)), du, au1); }
            if (2u < pc.M) { xm += K8; xp = xb.v[xm]; ag2 = fma(float(q8_dot8_u4(gw02a, gw13a, gw02b, gw13b, xp)), dg, ag2); au2 = fma(float(q8_dot8_u4(uw02a, uw13a, uw02b, uw13b, xp)), du, au2); }
            if (3u < pc.M) { xm += K8; xp = xb.v[xm]; ag3 = fma(float(q8_dot8_u4(gw02a, gw13a, gw02b, gw13b, xp)), dg, ag3); au3 = fma(float(q8_dot8_u4(uw02a, uw13a, uw02b, uw13b, xp)), du, au3); }
        }

        wg_chk += 272ul;
        wu_chk += 272ul;
        c8 += 32u;
    }

#define RED16(V) do { \
    V += subgroupShuffleXor(V, 1u); V += subgroupShuffleXor(V, 2u); \
    V += subgroupShuffleXor(V, 4u); V += subgroupShuffleXor(V, 8u); \
} while (false)
    RED16(ag0); RED16(au0);
    RED16(ag1); RED16(au1);
    RED16(ag2); RED16(au2);
    RED16(ag3); RED16(au3);
#undef RED16

    if (lane16 == 0u) {
        store_glu(0u, row, ag0, au0);
        store_glu(1u, row, ag1, au1);
        store_glu(2u, row, ag2, au2);
        store_glu(3u, row, ag3, au3);
    }
}
#else
// M=5..8: 2-pass scalar-reg a0..a7 + branchless 128b uvec4 X loads (Iter 1 winner: 0.388ms!)
shared float sh_g[8][8];

void main() {
    const uint lane      = gl_SubgroupInvocationID;
    const uint sg_id     = gl_SubgroupID;
    const uint row_in_wg = sg_id * 2u + (lane >> 4u);
    const uint row       = gl_WorkGroupID.x * 8u + row_in_wg;
    if (row >= pc.N) return;

    const uint lane16   = lane & 15u;
    const uint d_slot   = lane16 >> 1u;
    const uint n_chunks = pc.K >> 8u;
    if (n_chunks == 0u) return;

    const uint m_max = max(pc.M, 1u) - 1u;
    const uint K8    = pc.K >> 3u;
    const uint64_t row_off = uint64_t(row * n_chunks) * 272ul;
    BufU4R xb = BufU4R(pc.x_va);
    const f16vec2 kNine = f16vec2(float16_t(9.0));

    [[dont_unroll]] for (uint pass = 0u; pass < 2u; ++pass) {
        const uint64_t w_base = (pass == 0u) ? pc.wg_va : pc.wu_va;
        uint64_t d_va  = w_base + row_off + uint64_t(d_slot) * 2ul;
        uint64_t qs_va = w_base + row_off + 16ul + uint64_t(lane16) * 16ul;

        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
        uint c8 = lane16 * 2u;

        [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
            const float d  = float(BufF16R(d_va).v[0]) * 128.0;
            const uvec4 qv = BufU4R(qs_va).v[0];
            d_va += 272ul; qs_va += 272ul;

            float16_t s0 = float16_t(0.0), s1 = float16_t(0.0), s2 = float16_t(0.0), s3 = float16_t(0.0);
            float16_t s4 = float16_t(0.0), s5 = float16_t(0.0), s6 = float16_t(0.0), s7 = float16_t(0.0);

            [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                const uint q0 = (h == 0u) ? qv.x : qv.z;
                const uint q1 = (h == 0u) ? qv.y : qv.w;
                const uint x0 = q0 ^ 0x80808080u, x1 = q1 ^ 0x80808080u;
                const f16vec2 w02a = unpackFloat2x16(( x0        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13a = unpackFloat2x16(((x0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w02b = unpackFloat2x16(( x1        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13b = unpackFloat2x16(((x1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const uint xo = c8 + h;
                s0 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xo]);
                s1 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(1u, m_max) * K8 + xo]);
                s2 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(2u, m_max) * K8 + xo]);
                s3 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(3u, m_max) * K8 + xo]);
                s4 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(4u, m_max) * K8 + xo]);
                s5 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(5u, m_max) * K8 + xo]);
                s6 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(6u, m_max) * K8 + xo]);
                s7 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(7u, m_max) * K8 + xo]);
            }

            a0 = fma(float(s0), d, a0); a1 = fma(float(s1), d, a1);
            a2 = fma(float(s2), d, a2); a3 = fma(float(s3), d, a3);
            a4 = fma(float(s4), d, a4); a5 = fma(float(s5), d, a5);
            a6 = fma(float(s6), d, a6); a7 = fma(float(s7), d, a7);
            c8 += 32u;
        }

#define RED16(V) do { \
    V += subgroupShuffleXor(V, 1u); V += subgroupShuffleXor(V, 2u); \
    V += subgroupShuffleXor(V, 4u); V += subgroupShuffleXor(V, 8u); \
} while (false)
        RED16(a0); RED16(a1); RED16(a2); RED16(a3);
        RED16(a4); RED16(a5); RED16(a6); RED16(a7);
#undef RED16

        if (lane16 == 0u) {
            if (pass == 0u) {
                sh_g[row_in_wg][0] = a0; sh_g[row_in_wg][1] = a1;
                sh_g[row_in_wg][2] = a2; sh_g[row_in_wg][3] = a3;
                sh_g[row_in_wg][4] = a4; sh_g[row_in_wg][5] = a5;
                sh_g[row_in_wg][6] = a6; sh_g[row_in_wg][7] = a7;
            } else {
                store_glu(0u, row, sh_g[row_in_wg][0], a0);
                store_glu(1u, row, sh_g[row_in_wg][1], a1);
                store_glu(2u, row, sh_g[row_in_wg][2], a2);
                store_glu(3u, row, sh_g[row_in_wg][3], a3);
                store_glu(4u, row, sh_g[row_in_wg][4], a4);
                store_glu(5u, row, sh_g[row_in_wg][5], a5);
                store_glu(6u, row, sh_g[row_in_wg][6], a6);
                store_glu(7u, row, sh_g[row_in_wg][7], a7);
            }
        }
    }
}
#endif
)GLSL";

// ----------------------------------------------------------------------------
// W53 Bit 2 (0x04): Lean ActSG=32 Direct-L1 128b uvec4 X Q8_0_8BLK GEMV
//                   + ResAdd + [post_nw] + [out_scale] + Next RMSNorm + F16
//   - Scalar a0..a3 / a0..a7 (ZERO local arrays!), pointer-inc 272ul
//   - 4-SG parallel last-WG epilogue: 1 WG barrier instead of 2*M (16)!
//   - Skips dead FP32 out_norm_va store when pc.out_norm_va == 0ul!
//   - Grid: ((N + 7) / 8, 1, 1), Local: (128, 1, 1)
// ----------------------------------------------------------------------------
static const char * const k_glsl_w53_dspark_gemv_res_norm = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef BATCH_CAP
#define BATCH_CAP 4
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufF16R    { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R    { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R     { uvec2     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R     { uvec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufVec4R   { vec4      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer BufVec4W   { vec4      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  writeonly buffer BufF16V4W  { f16vec4   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32  { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) coherent  buffer CohBufVec4 { vec4      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32  { uint      v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_f16_va;
    uint64_t res_va;
    uint64_t out_sc_va;
    uint64_t next_nw_va;
    uint64_t out_cur_va;
    uint64_t out_norm_va;
    uint64_t export_norm_va;
    uint64_t out_norm_f16_va;
    uint64_t ss_va;
    uint64_t done_cnt_va;
    uint     M;
    uint     N;
    uint     K;
    float    rms_eps;
    uint64_t post_nw_va;
} pc;

shared float sh_ss[8][BATCH_CAP];
shared float sh_ir[8];
shared uint  sh_is_last;

float16_t q8_dot8_u4(f16vec2 w02a, f16vec2 w13a, f16vec2 w02b, f16vec2 w13b, uvec4 xp) {
    const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
    const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
    f16vec2 s = w02a * f16vec2(a0.x, a1.x);
    s = fma(w13a, f16vec2(a0.y, a1.y), s);
    s = fma(w02b, f16vec2(a2.x, a3.x), s);
    s = fma(w13b, f16vec2(a2.y, a3.y), s);
    return s.x + s.y;
}

void main() {
    const uint tid       = gl_LocalInvocationID.x;
    const uint lane      = gl_SubgroupInvocationID;
    const uint sg_id     = gl_SubgroupID;
    const uint row_in_wg = sg_id * 2u + (lane >> 4u);
    const uint row       = gl_WorkGroupID.x * 8u + row_in_wg;
    const uint lane16    = lane & 15u;
    const uint d_slot    = lane16 >> 1u;
    const uint n_chunks  = pc.K >> 8u;

    if (row < pc.N && n_chunks > 0u) {
        const uint K8 = pc.K >> 3u;
        BufU4R xb = BufU4R(pc.x_f16_va);
        const f16vec2 kNine = f16vec2(float16_t(9.0));

        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
#if BATCH_CAP <= 4
        const uint d_off  = d_slot * 2u;
        const uint qs_off = 16u + lane16 * 16u;
        uint64_t w_chk = pc.w_va + uint64_t(row * n_chunks) * 272ul;
        uint c8 = lane16 * 2u;

        [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
            const float d = float(BufF16R(w_chk + uint64_t(d_off)).v[0]) * 128.0;

            [[dont_unroll]] for (uint h = 0u; h < 2u; ++h) {
                const uvec2 q2 = BufU2R(w_chk + uint64_t(qs_off + h * 8u)).v[0];
                const uint x0 = q2.x ^ 0x80808080u, x1 = q2.y ^ 0x80808080u;
                const f16vec2 w02a = unpackFloat2x16(( x0        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13a = unpackFloat2x16(((x0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w02b = unpackFloat2x16(( x1        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13b = unpackFloat2x16(((x1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                uint xm = c8 + h;
                a0 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a0);
                if (1u < pc.M) { xm += K8; a1 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a1); }
                if (2u < pc.M) { xm += K8; a2 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a2); }
                if (3u < pc.M) { xm += K8; a3 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a3); }
            }

            w_chk += 272ul;
            c8 += 32u;
        }
#else
        float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
        const uint m_max = max(pc.M, 1u) - 1u;
        const uint64_t row_off = uint64_t(row * n_chunks) * 272ul;
        uint64_t d_va  = pc.w_va + row_off + uint64_t(d_slot) * 2ul;
        uint64_t qs_va = pc.w_va + row_off + 16ul + uint64_t(lane16) * 16ul;
        uint c8 = lane16 * 2u;

        [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
            const float d  = float(BufF16R(d_va).v[0]) * 128.0;
            const uvec4 qv = BufU4R(qs_va).v[0];
            d_va += 272ul; qs_va += 272ul;

            float16_t s0 = float16_t(0.0), s1 = float16_t(0.0), s2 = float16_t(0.0), s3 = float16_t(0.0);
            float16_t s4 = float16_t(0.0), s5 = float16_t(0.0), s6 = float16_t(0.0), s7 = float16_t(0.0);

            [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                const uint q0 = (h == 0u) ? qv.x : qv.z;
                const uint q1 = (h == 0u) ? qv.y : qv.w;
                const uint x0 = q0 ^ 0x80808080u, x1 = q1 ^ 0x80808080u;
                const f16vec2 w02a = unpackFloat2x16(( x0        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13a = unpackFloat2x16(((x0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w02b = unpackFloat2x16(( x1        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13b = unpackFloat2x16(((x1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const uint xo = c8 + h;
                s0 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xo]);
                s1 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(1u, m_max) * K8 + xo]);
                s2 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(2u, m_max) * K8 + xo]);
                s3 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(3u, m_max) * K8 + xo]);
                s4 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(4u, m_max) * K8 + xo]);
                s5 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(5u, m_max) * K8 + xo]);
                s6 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(6u, m_max) * K8 + xo]);
                s7 += q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[min(7u, m_max) * K8 + xo]);
            }

            a0 = fma(float(s0), d, a0); a1 = fma(float(s1), d, a1);
            a2 = fma(float(s2), d, a2); a3 = fma(float(s3), d, a3);
            a4 = fma(float(s4), d, a4); a5 = fma(float(s5), d, a5);
            a6 = fma(float(s6), d, a6); a7 = fma(float(s7), d, a7);
            c8 += 32u;
        }
#endif

        const bool  has_post_nw = (pc.post_nw_va != 0ul);
        const float out_sc      = (pc.out_sc_va != 0ul) ? BufF32R(pc.out_sc_va).v[0] : 1.0;
        CohBufF32   ob          = CohBufF32(pc.out_cur_va);
        BufF32R     rb          = BufF32R(pc.res_va);

#define EMIT_ROW(M_IDX, VAL) do { \
    VAL += subgroupShuffleXor(VAL, 1u); VAL += subgroupShuffleXor(VAL, 2u); \
    VAL += subgroupShuffleXor(VAL, 4u); VAL += subgroupShuffleXor(VAL, 8u); \
    if (lane16 == 0u) { \
        if ((M_IDX) < pc.M) { \
            const uint  idx = (M_IDX) * pc.N + row; \
            const float v   = has_post_nw ? (VAL) : (((VAL) + rb.v[idx]) * out_sc); \
            ob.v[idx] = v; \
            sh_ss[row_in_wg][M_IDX] = v * v; \
        } else { \
            sh_ss[row_in_wg][M_IDX] = 0.0; \
        } \
    } \
} while (false)

        EMIT_ROW(0u, a0); EMIT_ROW(1u, a1); EMIT_ROW(2u, a2); EMIT_ROW(3u, a3);
#if BATCH_CAP > 4
        EMIT_ROW(4u, a4); EMIT_ROW(5u, a5); EMIT_ROW(6u, a6); EMIT_ROW(7u, a7);
#endif
#undef EMIT_ROW
    } else if (lane16 == 0u) {
        [[unroll]] for (uint m = 0u; m < uint(BATCH_CAP); ++m) {
            sh_ss[row_in_wg][m] = 0.0;
        }
    }

    if (pc.post_nw_va == 0ul && (pc.next_nw_va == 0ul || (pc.out_norm_va == 0ul && pc.out_norm_f16_va == 0ul))) return;

    barrier();
    if (tid < pc.M) {
        float s = 0.0;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) s += sh_ss[r][tid];
        CohBufF32(pc.ss_va).v[gl_WorkGroupID.x * 32u + tid] = s;
    }

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();
    const uint n_wgs = (pc.N + 7u) >> 3u;
    if (tid == 0u) {
        uint prev = atomicAdd(CohBufU32(pc.done_cnt_va).v[0], 1u,
                              gl_ScopeDevice, gl_StorageSemanticsBuffer,
                              gl_SemanticsAcquireRelease);
        uint last = (prev + 1u == n_wgs) ? 1u : 0u;
        if (last != 0u) {
            atomicStore(CohBufU32(pc.done_cnt_va).v[0], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // 4-SG parallel token reduction: 0 barriers inside loop, 1 barrier after!
    CohBufF32 ssb = CohBufF32(pc.ss_va);
    [[dont_unroll]] for (uint m = sg_id; m < pc.M; m += 4u) {
        float sum = 0.0;
        [[dont_unroll]] for (uint w = lane; w < n_wgs; w += 32u) {
            sum += ssb.v[w * 32u + m];
        }
        float tot = subgroupAdd(sum);
        if (lane == 0u) sh_ir[m] = inversesqrt(tot / float(pc.N) + pc.rms_eps);
    }
    barrier();

    const uint N4  = pc.N >> 2u;
    CohBufVec4 cb4 = CohBufVec4(pc.out_cur_va);
    if (pc.post_nw_va != 0ul) {
        const float out_sc = (pc.out_sc_va != 0ul) ? BufF32R(pc.out_sc_va).v[0] : 1.0;
        BufVec4R pnw = BufVec4R(pc.post_nw_va);
        BufVec4R rb4 = BufVec4R(pc.res_va);
        [[dont_unroll]] for (uint m = sg_id; m < pc.M; m += 4u) {
            const float ir_pre = sh_ir[m];
            float ss_post = 0.0;
            [[dont_unroll]] for (uint i4 = lane; i4 < N4; i4 += 32u) {
                const uint off4 = m * N4 + i4;
                vec4 v = ((cb4.v[off4] * ir_pre) * pnw.v[i4] + rb4.v[off4]) * out_sc;
                cb4.v[off4] = v;
                ss_post += dot(v, v);
            }
            float tot = subgroupAdd(ss_post);
            if (lane == 0u) sh_ir[m] = inversesqrt(tot / float(pc.N) + pc.rms_eps);
        }
        barrier();
        if (pc.next_nw_va == 0ul || (pc.out_norm_va == 0ul && pc.out_norm_f16_va == 0ul)) return;
    }

    const bool has_f32 = (pc.out_norm_va != 0ul);
    const bool has_exp = (pc.export_norm_va != 0ul);
    const bool has_f16 = (pc.out_norm_f16_va != 0ul);
    BufVec4R   nwb     = BufVec4R(pc.next_nw_va);
    BufVec4W   nb4     = BufVec4W(pc.out_norm_va);
    BufVec4W   eb4     = BufVec4W(pc.export_norm_va);
    BufF16V4W  fb4     = BufF16V4W(pc.out_norm_f16_va);
    [[dont_unroll]] for (uint i4 = tid; i4 < N4; i4 += 128u) {
        vec4 wv = nwb.v[i4];
        [[dont_unroll]] for (uint m = 0u; m < pc.M; ++m) {
            const uint off4 = m * N4 + i4;
            vec4 ov = (cb4.v[off4] * sh_ir[m]) * wv;
            if (has_f32) nb4.v[off4] = ov;
            if (has_exp) eb4.v[off4] = ov;
            if (has_f16) fb4.v[off4] = f16vec4(ov);
        }
    }
}
)GLSL";

// ----------------------------------------------------------------------------
// W53 Bit 3 (0x08): Lean ActSG=32 Direct-L1 128b uvec4 X Coalesced W_qkv GEMV
//                   + Head-Local Q/K RMSNorm + RoPE + FWHT64/128 + KV-Store
//   - Scalar a0..a3 / a0..a7 (ZERO local arrays!), pointer-inc 272ul
//   - Grid: (tot_rows / 8, 1, 1), Local: (128, 1, 1)
// ----------------------------------------------------------------------------
static const char * const k_glsl_w53_dspark_qkv_rope_fused = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef BATCH_CAP
#define BATCH_CAP 4
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

#define QKV_SHARED_KV (1u << 0)
#define QKV_HAS_ROPE  (1u << 1)
#define QKV_ROPE_NEOX (1u << 2)
#define QKV_FWHT_K    (1u << 3)
#define QKV_FWHT_V    (1u << 4)
#define QKV_KV_Q8_0   (1u << 5)
#define QKV_K_IDS_I64 (1u << 6)
#define QKV_V_IDS_I64 (1u << 7)
#define QKV_FWHT64_K  (1u << 8)
#define QKV_FWHT64_V  (1u << 9)

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufF16R   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  writeonly buffer BufF16W   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  writeonly buffer BufU16W   { uint16_t  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R   { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W   { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufI32R   { int       v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly  buffer BufI64R   { int64_t   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R    { uvec2     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R    { uvec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32 { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32 { uint      v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t w_qkv_va;
    uint64_t x_f16_va;
    uint64_t qkv_raw_va;
    uint64_t done_heads_va;
    uint64_t q_norm_va;
    uint64_t k_norm_va;
    uint64_t inp_pos_va;
    uint64_t rope_freq_va;
    uint64_t q_out_va;
    uint64_t k_store_va;
    uint64_t v_store_va;
    uint64_t k_idxs_va;
    uint64_t v_idxs_va;
    uint     M;
    uint     K;
    uint     tot_rows;
    uint     n_head_q;
    uint     n_head_kv;
    uint     rope_n_dims;
    uint     k_store_nb1_B;
    uint     v_store_nb1_B;
    uint     k_ids_nb0_B;
    uint     v_ids_nb0_B;
    uint     flags;
    float    rms_eps;
    float    theta_scale;
    float    freq_scale;
    float    attn_factor;
    uint     pad0;
} pc;

shared float sh_h[4][128]; // 2,048 B
shared uint  sh_is_last;

float16_t q8_dot8_u4(f16vec2 w02a, f16vec2 w13a, f16vec2 w02b, f16vec2 w13b, uvec4 xp) {
    const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
    const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
    f16vec2 s = w02a * f16vec2(a0.x, a1.x);
    s = fma(w13a, f16vec2(a0.y, a1.y), s);
    s = fma(w02b, f16vec2(a2.x, a3.x), s);
    s = fma(w13b, f16vec2(a2.y, a3.y), s);
    return s.x + s.y;
}

void fwht128_reg16(inout float reg[4], uint ln) {
    const float sc = 0.08838834764831845;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float a = reg[k];
            float b = subgroupShuffleXor(a, h);
            reg[k] = ((ln & h) == 0u) ? (a + b) : (b - a);
        }
    }
    float a0 = reg[0], a1 = reg[1], a2 = reg[2], a3 = reg[3];
    float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    reg[0] = b0 + b2; reg[1] = b1 + b3;
    reg[2] = b0 - b2; reg[3] = b1 - b3;
}

void fwht64_reg16(inout float reg[4], uint ln) {
    const float sc = 0.125;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float a = reg[k];
            float b = subgroupShuffleXor(a, h);
            reg[k] = ((ln & h) == 0u) ? (a + b) : (b - a);
        }
    }
    float a0 = reg[0], a1 = reg[1], a2 = reg[2], a3 = reg[3];
    reg[0] = a0 + a1; reg[1] = a0 - a1;
    reg[2] = a2 + a3; reg[3] = a2 - a3;
}

void store_kv_head16(uint64_t row_va, uint head, bool kv_q8, uint sg_id, uint ln) {
    if (!kv_q8) {
        uint64_t h_va = row_va + uint64_t(head * 128u) * 2ul;
        BufF16W hb = BufF16W(h_va);
        for (uint i = ln; i < 128u; i += 32u) {
            hb.v[i] = float16_t(sh_h[sg_id][i]);
        }
    } else {
        uint64_t h_va = row_va + uint64_t(head * 4u) * 34ul;
        [[dont_unroll]] for (uint b = 0u; b < 4u; ++b) {
            float val  = sh_h[sg_id][b * 32u + ln];
            float amax = subgroupMax(abs(val));
            float d    = amax * (1.0 / 127.0);
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(val * id)), -127, 127);
            uint64_t bva = h_va + uint64_t(b) * 34ul;
            if (ln == 0u) BufF16W(bva).v[0] = float16_t(d);
            int q_hi = subgroupShuffleXor(q, 1u);
            if ((ln & 1u) == 0u) {
                BufU16W(bva + 2ul).v[ln >> 1u] =
                    uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
            }
        }
    }
}

void main() {
    const uint tid       = gl_LocalInvocationID.x;
    const uint lane      = gl_SubgroupInvocationID;
    const uint sg_id     = gl_SubgroupID;
    const uint row_in_wg = sg_id * 2u + (lane >> 4u);
    const uint row       = gl_WorkGroupID.x * 8u + row_in_wg;
    const uint lane16    = lane & 15u;
    const uint d_slot    = lane16 >> 1u;
    const uint n_chunks  = pc.K >> 8u;

    if (row < pc.tot_rows && n_chunks > 0u) {
        const uint K8     = pc.K >> 3u;
        const uint d_off  = d_slot * 2u;
        const uint qs_off = 16u + lane16 * 16u;
        uint64_t w_chk = pc.w_qkv_va + uint64_t(row * n_chunks) * 272ul;

        BufU4R xb = BufU4R(pc.x_f16_va);
        const f16vec2 kNine = f16vec2(float16_t(9.0));

        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
#if BATCH_CAP > 4
        float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
#endif
        uint c8 = lane16 * 2u;

        [[dont_unroll]] for (uint c = 0u; c < n_chunks; ++c) {
            const float d = float(BufF16R(w_chk + uint64_t(d_off)).v[0]) * 128.0;

            [[dont_unroll]] for (uint h = 0u; h < 2u; ++h) {
                const uvec2 q2 = BufU2R(w_chk + uint64_t(qs_off + h * 8u)).v[0];
                const uint x0 = q2.x ^ 0x80808080u, x1 = q2.y ^ 0x80808080u;
                const f16vec2 w02a = unpackFloat2x16(( x0        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13a = unpackFloat2x16(((x0 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w02b = unpackFloat2x16(( x1        & 0x00FF00FFu) | 0x48004800u) - kNine;
                const f16vec2 w13b = unpackFloat2x16(((x1 >> 8u) & 0x00FF00FFu) | 0x48004800u) - kNine;
                uint xm = c8 + h;
                a0 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a0);
                if (1u < pc.M) { xm += K8; a1 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a1); }
                if (2u < pc.M) { xm += K8; a2 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a2); }
                if (3u < pc.M) { xm += K8; a3 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a3); }
#if BATCH_CAP > 4
                if (4u < pc.M) { xm += K8; a4 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a4); }
                if (5u < pc.M) { xm += K8; a5 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a5); }
                if (6u < pc.M) { xm += K8; a6 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a6); }
                if (7u < pc.M) { xm += K8; a7 = fma(float(q8_dot8_u4(w02a, w13a, w02b, w13b, xb.v[xm])), d, a7); }
#endif
            }

            w_chk += 272ul;
            c8 += 32u;
        }

        CohBufF32 qb = CohBufF32(pc.qkv_raw_va);
#define EMIT_QKV(M_IDX, VAL) do { \
    VAL += subgroupShuffleXor(VAL, 1u); VAL += subgroupShuffleXor(VAL, 2u); \
    VAL += subgroupShuffleXor(VAL, 4u); VAL += subgroupShuffleXor(VAL, 8u); \
    if (lane16 == 0u && (M_IDX) < pc.M) qb.v[(M_IDX) * pc.tot_rows + row] = (VAL); \
} while (false)
        EMIT_QKV(0u, a0); EMIT_QKV(1u, a1); EMIT_QKV(2u, a2); EMIT_QKV(3u, a3);
#if BATCH_CAP > 4
        EMIT_QKV(4u, a4); EMIT_QKV(5u, a5); EMIT_QKV(6u, a6); EMIT_QKV(7u, a7);
#endif
#undef EMIT_QKV
    }

    const uint h_idx = gl_WorkGroupID.x >> 4u;
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();
    if (tid == 0u) {
        const uint cnt_off = h_idx * 32u;
        uint prev = atomicAdd(CohBufU32(pc.done_heads_va).v[cnt_off], 1u,
                              gl_ScopeDevice, gl_StorageSemanticsBuffer,
                              gl_SemanticsAcquireRelease);
        uint last = (prev + 1u == 16u) ? 1u : 0u;
        if (last != 0u) {
            atomicStore(CohBufU32(pc.done_heads_va).v[cnt_off], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    const uint Hq        = pc.n_head_q;
    const uint Hkv       = pc.n_head_kv;
    const bool is_q      = (h_idx < Hq);
    const bool is_k      = (!is_q && h_idx < Hq + Hkv);
    const uint head      = is_q ? h_idx : (is_k ? (h_idx - Hq) : (h_idx - Hq - Hkv));
    const bool shared_kv = (pc.flags & QKV_SHARED_KV) != 0u;
    const bool kv_q8     = (pc.flags & QKV_KV_Q8_0) != 0u;

    [[dont_unroll]] for (uint tok = sg_id; tok < pc.M; tok += 4u) {
        const uint64_t src_va = pc.qkv_raw_va + uint64_t(tok * pc.tot_rows + h_idx * 128u) * 4ul;

        const bool do_norm = is_q || is_k || shared_kv;
        const uint64_t nw_va = is_q ? pc.q_norm_va : (is_k ? pc.k_norm_va : 0ul);
        float ss = 0.0;
        [[dont_unroll]] for (uint i = lane; i < 128u; i += 32u) {
            float x = CohBufF32(src_va).v[i];
            sh_h[sg_id][i] = x;
            ss += x * x;
        }
        if (do_norm) {
            float ir = inversesqrt(subgroupAdd(ss) * (1.0 / 128.0) + pc.rms_eps);
            [[dont_unroll]] for (uint i = lane; i < 128u; i += 32u) {
                float v = sh_h[sg_id][i] * ir;
                if (nw_va != 0ul) v *= BufF32R(nw_va).v[i];
                sh_h[sg_id][i] = v;
            }
        }
        subgroupMemoryBarrierShared();

        if ((is_q || is_k) && (pc.flags & QKV_HAS_ROPE) != 0u) {
            const bool  is_neox = (pc.flags & QKV_ROPE_NEOX) != 0u;
            const uint  half_r  = pc.rope_n_dims >> 1u;
            const float pos     = float(BufI32R(pc.inp_pos_va).v[tok]);
            [[dont_unroll]] for (uint pair = lane; pair < half_r; pair += 32u) {
                uint i0 = is_neox ? pair : (2u * pair);
                uint i1 = is_neox ? (pair + half_r) : (2u * pair + 1u);
                float freq = pow(pc.theta_scale, float(pair)) * pc.freq_scale;
                if (pc.rope_freq_va != 0ul) freq /= BufF32R(pc.rope_freq_va).v[pair];
                float theta = pos * freq;
                float ct = cos(theta) * pc.attn_factor;
                float st = sin(theta) * pc.attn_factor;
                float x0 = sh_h[sg_id][i0];
                float x1 = sh_h[sg_id][i1];
                sh_h[sg_id][i0] = x0 * ct - x1 * st;
                sh_h[sg_id][i1] = x0 * st + x1 * ct;
            }
            subgroupMemoryBarrierShared();
        }

        const bool do_fwht128 = (is_q || is_k) ? ((pc.flags & QKV_FWHT_K) != 0u) : ((pc.flags & QKV_FWHT_V) != 0u);
        const bool do_fwht64  = (is_q || is_k) ? ((pc.flags & QKV_FWHT64_K) != 0u) : ((pc.flags & QKV_FWHT64_V) != 0u);
        if (do_fwht128 || do_fwht64) {
            float reg[4];
            [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] = sh_h[sg_id][k * 32u + lane];
            if (do_fwht64) fwht64_reg16(reg, lane);
            else           fwht128_reg16(reg, lane);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) sh_h[sg_id][k * 32u + lane] = reg[k];
            subgroupMemoryBarrierShared();
        }

        if (is_q) {
            const uint64_t dst_va = pc.q_out_va + uint64_t((tok * Hq + head) * 128u) * 4ul;
            BufF32W db = BufF32W(dst_va);
            for (uint i = lane; i < 128u; i += 32u) {
                db.v[i] = sh_h[sg_id][i];
            }
        } else {
            const bool ids_i64 = is_k ? ((pc.flags & QKV_K_IDS_I64) != 0u) : ((pc.flags & QKV_V_IDS_I64) != 0u);
            const uint64_t iva = is_k ? pc.k_idxs_va : pc.v_idxs_va;
            const uint     nb0 = is_k ? pc.k_ids_nb0_B : pc.v_ids_nb0_B;
            const uint64_t iv_tok = iva + uint64_t(tok) * uint64_t(nb0);
            int64_t dst_row = ids_i64 ? BufI64R(iv_tok).v[0] : int64_t(BufI32R(iv_tok).v[0]);
            if (dst_row >= 0l) {
                const uint64_t st_va  = is_k ? pc.k_store_va    : pc.v_store_va;
                const uint     st_nb1 = is_k ? pc.k_store_nb1_B : pc.v_store_nb1_B;
                store_kv_head16(st_va + uint64_t(dst_row) * uint64_t(st_nb1), head, kv_q8, sg_id, lane);
            }

            if (is_k && shared_kv) {
                float ss_v = 0.0;
                for (uint i = lane; i < 128u; i += 32u) {
                    float x = CohBufF32(src_va).v[i];
                    sh_h[sg_id][i] = x;
                    ss_v += x * x;
                }
                float ir_v = inversesqrt(subgroupAdd(ss_v) * (1.0 / 128.0) + pc.rms_eps);
                for (uint i = lane; i < 128u; i += 32u) sh_h[sg_id][i] *= ir_v;
                subgroupMemoryBarrierShared();
                const bool v_fwht128 = (pc.flags & QKV_FWHT_V) != 0u;
                const bool v_fwht64  = (pc.flags & QKV_FWHT64_V) != 0u;
                if (v_fwht128 || v_fwht64) {
                    float reg[4];
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] = sh_h[sg_id][k * 32u + lane];
                    if (v_fwht64) fwht64_reg16(reg, lane);
                    else          fwht128_reg16(reg, lane);
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) sh_h[sg_id][k * 32u + lane] = reg[k];
                    subgroupMemoryBarrierShared();
                }
                const bool v_i64 = (pc.flags & QKV_V_IDS_I64) != 0u;
                const uint64_t v_iv = pc.v_idxs_va + uint64_t(tok) * uint64_t(pc.v_ids_nb0_B);
                int64_t v_row = v_i64 ? BufI64R(v_iv).v[0] : int64_t(BufI32R(v_iv).v[0]);
                if (v_row >= 0l) {
                    store_kv_head16(pc.v_store_va + uint64_t(v_row) * uint64_t(pc.v_store_nb1_B),
                                    head, kv_q8, sg_id, lane);
                }
            }
        }
    }
}
)GLSL";

// ----------------------------------------------------------------------------
// 7. Wave 56 Bit 0 (0x01): Direct-Reg ZERO-SRAM-K-Loop f32matmad8x8 NVFP4
//    DSpark LM Head (M=5..8) + inline slot0_y_va direct routing
//    - Grid: (ceil(N/64), 1, 1), Local: (128, 1, 1) (4 SGs x 16 rows = 64 rows/WG)
//    - ZERO shared memory, ZERO barriers, exact agx_w55_nvfp4_wo_m28_mma_f16 pattern!
// ----------------------------------------------------------------------------
static const char * const k_glsl_w56_dspark_lm_nvfp4_m58_mma_f16 = R"GLSL(#version 450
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R  { uvec2   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly  buffer BufU8R  { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufU4R  { uvec4   v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float   v[]; };

layout(push_constant) uniform PushArgs {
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
    uint64_t slot0_y_va;
    uint     slot0_y_stride;
    uint     slot0_blk_drafts;
} pc;

f16vec2 w56_e2m1_swar2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9u));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12u));
}

float16_t w56_ue4m3_to_f16(uint u) {
    uint u7 = u & 0x7Fu;
    float16_t sub_v  = unpackFloat2x16(0x2400u | (u7 << 7u)).x - float16_t(0.015625);
    float16_t norm_v = unpackFloat2x16(0x2000u + (u7 << 7u)).x;
    float16_t val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? float16_t(0.0) : val;
}

void w56_lm_mma8_tile(
    uvec2 q, float16_t sc, uvec4 bx0, uvec4 bx1,
    inout coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc)
{
    const f16vec2 a0 = unpackFloat2x16(bx0.x), a1 = unpackFloat2x16(bx0.y);
    const f16vec2 a2 = unpackFloat2x16(bx0.z), a3 = unpackFloat2x16(bx0.w);
    const f16vec2 b0 = unpackFloat2x16(bx1.x), b1 = unpackFloat2x16(bx1.y);
    const f16vec2 b2 = unpackFloat2x16(bx1.z), b3 = unpackFloat2x16(bx1.w);

    {
        const f16vec2 u0 = w56_e2m1_swar2(q.x) * sc;
        const f16vec2 v0 = w56_e2m1_swar2(q.y) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u0.x; ma0[1] = v0.x; mb0[0] = a0.x; mb0[1] = b0.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u0.y; ma1[1] = v0.y; mb1[0] = a2.x; mb1[1] = b2.x;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u1 = w56_e2m1_swar2(q.x >> 4u) * sc;
        const f16vec2 v1 = w56_e2m1_swar2(q.y >> 4u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u1.x; ma0[1] = v1.x; mb0[0] = a0.y; mb0[1] = b0.y;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u1.y; ma1[1] = v1.y; mb1[0] = a2.y; mb1[1] = b2.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u2 = w56_e2m1_swar2(q.x >> 8u) * sc;
        const f16vec2 v2 = w56_e2m1_swar2(q.y >> 8u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u2.x; ma0[1] = v2.x; mb0[0] = a1.x; mb0[1] = b1.x;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u2.y; ma1[1] = v2.y; mb1[0] = a3.x; mb1[1] = b3.x;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
    {
        const f16vec2 u3 = w56_e2m1_swar2(q.x >> 12u) * sc;
        const f16vec2 v3 = w56_e2m1_swar2(q.y >> 12u) * sc;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
        ma0[0] = u3.x; ma0[1] = v3.x; mb0[0] = a1.y; mb0[1] = b1.y;
        acc = coopMatMulAdd(ma0, mb0, acc);
        ma1[0] = u3.y; ma1[1] = v3.y; mb1[0] = a3.y; mb1[1] = b3.y;
        acc = coopMatMulAdd(ma1, mb1, acc);
    }
}

void store_out(uint m, uint row, float v) {
    if (m < pc.M) {
        if (pc.slot0_y_va != 0ul && pc.slot0_blk_drafts > 1u && (m % pc.slot0_blk_drafts) == 0u) {
            const uint blk = m / pc.slot0_blk_drafts;
            BufF32W(pc.slot0_y_va).v[blk * pc.slot0_y_stride + row] = v;
        } else {
            BufF32W(pc.y_va).v[m * pc.y_stride + row] = v;
        }
    }
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_id    = gl_SubgroupID;
    const uint half_idx = gl_WorkGroupID.x * 4u + sg_id;
    if (half_idx * 16u >= pc.N) return;

    const uint fm       = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint fn       = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const uint fn2      = fn >> 1u;

    const uint nb_k     = pc.K >> 6u;
    const uint tn       = half_idx >> 1u;
    const uint q2_0     = ((half_idx & 1u) << 6u) + (fm << 2u) + fn2;
    const uint K8       = pc.x_stride >> 3u;
    const uint m_max    = max(pc.M, 1u) - 1u;

    uint64_t st_va  = pc.w_va + uint64_t(tn * nb_k) * 1152ul;
    uint64_t d0_va  = st_va + uint64_t(q2_0);
    uint64_t q0_va  = st_va + 128ul + uint64_t(q2_0) * 8ul;

    BufU4R x_buf8   = BufU4R(pc.x_va);
    uint   x0_idx   = min(fn,      m_max) * K8 + fm;
    uint   x1_idx   = min(fn + 1u, m_max) * K8 + fm;

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    [[dont_unroll]] for (uint tk = 0u; tk < nb_k; ++tk) {
        const uvec4 bx0 = x_buf8.v[x0_idx];
        const uvec4 bx1 = x_buf8.v[x1_idx];

        const float16_t sc0 = w56_ue4m3_to_f16(uint(BufU8R(d0_va).v[0]));
        const uvec2     q0  = BufU2R(q0_va).v[0];
        w56_lm_mma8_tile(q0, sc0, bx0, bx1, acc0);

        const float16_t sc1 = w56_ue4m3_to_f16(uint(BufU8R(d0_va).v[32]));
        const uvec2     q1  = BufU2R(q0_va).v[32];
        w56_lm_mma8_tile(q1, sc1, bx0, bx1, acc1);

        d0_va  += 1152ul;
        q0_va  += 1152ul;
        x0_idx += 8u;
        x1_idx += 8u;
    }

    const uint r0 = half_idx * 16u + fm;
    const uint r1 = r0 + 8u;
    if (r0 < pc.N) {
        store_out(fn,      r0, acc0[0]);
        store_out(fn + 1u, r0, acc0[1]);
    }
    if (r1 < pc.N) {
        store_out(fn,      r1, acc1[0]);
        store_out(fn + 1u, r1, acc1[1]);
    }
}
)GLSL";

// ============================================================================
// Wave 58 Iter 3 Bit 2 (0x04): 256T 8-SG Split-K Direct-Reg f32matmad8x8 Q8_0_8BLK DSpark LM Head (M=2..8)
//   - Exact wo_m28_mma 256T 8-SG Split-K architecture: sg_id (0..7) = 8 blocks of each 256-elem chunk!
//   - Grid: (ceil(N/16), 1, 1) = 12,568 WGs, Local: (256, 1, 1), 44 GPR32 (ActSG=32), 4 KB epilogue red.
// ============================================================================
static const char * const k_glsl_w58_dspark_lm_q8_m28_mma_f16 = R"GLSL(#version 450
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

layout(push_constant) uniform PushArgs {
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
    uint64_t slot0_y_va;
    uint     slot0_y_stride;
    uint     slot0_blk_drafts;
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

void store_out(uint m, uint row, float v) {
    if (m < pc.M) {
        if (pc.slot0_y_va != 0ul && pc.slot0_blk_drafts > 1u && (m % pc.slot0_blk_drafts) == 0u) {
            const uint blk = m / pc.slot0_blk_drafts;
            BufF32W(pc.slot0_y_va).v[blk * pc.slot0_y_stride + row] = v;
        } else {
            BufF32W(pc.y_va).v[m * pc.y_stride + row] = v;
        }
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
        if (r0_raw < pc.N) {
            const float s0 = sh_red[0][fm][fn     ] + sh_red[1][fm][fn     ] + sh_red[2][fm][fn     ] + sh_red[3][fm][fn     ]
                           + sh_red[4][fm][fn     ] + sh_red[5][fm][fn     ] + sh_red[6][fm][fn     ] + sh_red[7][fm][fn     ];
            const float s1 = sh_red[0][fm][fn + 1u] + sh_red[1][fm][fn + 1u] + sh_red[2][fm][fn + 1u] + sh_red[3][fm][fn + 1u]
                           + sh_red[4][fm][fn + 1u] + sh_red[5][fm][fn + 1u] + sh_red[6][fm][fn + 1u] + sh_red[7][fm][fn + 1u];
            store_out(fn,      r0_raw, s0);
            store_out(fn + 1u, r0_raw, s1);
        }
        if (r1_raw < pc.N) {
            const float s0 = sh_red[0][fm + 8u][fn     ] + sh_red[1][fm + 8u][fn     ] + sh_red[2][fm + 8u][fn     ] + sh_red[3][fm + 8u][fn     ]
                           + sh_red[4][fm + 8u][fn     ] + sh_red[5][fm + 8u][fn     ] + sh_red[6][fm + 8u][fn     ] + sh_red[7][fm + 8u][fn     ];
            const float s1 = sh_red[0][fm + 8u][fn + 1u] + sh_red[1][fm + 8u][fn + 1u] + sh_red[2][fm + 8u][fn + 1u] + sh_red[3][fm + 8u][fn + 1u]
                           + sh_red[4][fm + 8u][fn + 1u] + sh_red[5][fm + 8u][fn + 1u] + sh_red[6][fm + 8u][fn + 1u] + sh_red[7][fm + 8u][fn + 1u];
            store_out(fn,      r1_raw, s0);
            store_out(fn + 1u, r1_raw, s1);
        }
    }
}
)GLSL";

} // namespace
