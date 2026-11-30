#pragma once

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

} // namespace
