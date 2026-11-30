#pragma once

#include "agx-cdm.h"
#include "agx-compiler.h"
#include "agx-inkling2-scratch.h"
#include "agx-m48-shaders.h"
#include "kernels/agx_inkling2_w4.h"

#include <cstdint>
#include <cstdlib>
#include <string>

#ifndef AGX_W56_FUSE_MASK_DEFINED
#define AGX_W56_FUSE_MASK_DEFINED
// Wave 56 Fusion & Barrier Elision Mask (`GGML_AGX_W56_FUSE`, default 0x03):
//   0x01 = Bit 0: Direct-Reg ZERO-SRAM-K-Loop f32matmad8x8 NVFP4 LM Head
//                 (M=2..8 Target + M=5..8 DSpark)
//   0x02 = Bit 1: M=2..8 HM3 Fused Router + Lock-Free Last-WG M-SG Exact Top-8
//                 + Concurrent 9-WG AGX_BARRIER_NONE cell_va[2] Rollback (-48 STRONG_USC!)
static inline uint32_t agx_w56_fuse_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W56_FUSE");
        if (!e || !*e) return 0x03u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mask;
}
#endif

// ============================================================================
// Wave 56 Bit 1 (0x02): M=2..8 64-WG x 256T Fused Router + Lock-Free Last-WG
//   M-Subgroup Exact Top-8 (n_expert <= 128; -1 dispatch, -1 STRONG_USC!)
// ============================================================================
static const char * const k_agx_w56_hm3_s3_rtr_top8_m28_glsl = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require

#ifndef BATCH_M
#define BATCH_M 8
#endif

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct AgxIndirectGrid {
    uint global_x;
    uint global_y;
    uint global_z;
    uint local_x;
    uint local_y;
    uint local_z;
};

struct AgxMoeM8Group {
    uint expert_id;
    uint count;
    uint slots_lo;
    uint slots_hi;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4  { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer ConstBufF32   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufVec4R      { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W       { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufI32W       { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32     { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32     { uint  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufGrpW       { AgxMoeM8Group g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 128) writeonly buffer BufHdrW {
    uint n_active_experts;
    uint n_vecmat_buckets;
    uint n_gemm_tiles;
    uint total_assignments;
    uint n_tokens;
    uint top_k;
    uint n_expert;
    uint n_skipped;
    AgxIndirectGrid grid_s5;
    AgxIndirectGrid grid_s6;
};

struct W5PassDesc {
    uint64_t x_q_va; uint64_t x_k_va; uint64_t x_v_va;
    uint64_t qkv_in_va[3]; uint64_t qkv_buf_va; uint64_t k_raw_va; uint64_t v_raw_va;
    uint64_t q_out_va; uint64_t attn_out_va; uint64_t wo_out_va; uint64_t ffn_inp_va;
    uint64_t k_dyn_va; uint64_t v_dyn_va; uint64_t router_logits_va; uint64_t router_topk_va;
    uint64_t router_topk_w_va; uint64_t moe_inter_va; uint64_t moe_out_va; uint64_t h_msg_va;
    uint64_t ctrl_cat_va[3]; uint64_t ctrl_gate_va[3]; uint64_t ctrl_gain_va[3];
    uint64_t msg_state_va[2]; uint64_t msg_query_va; uint64_t qkv_mix_cur_va;
    uint64_t qkv_mix_bptrs_va; uint64_t qkv_mix_query_va;
    uint64_t ctrl_down_w_va[4]; uint64_t ctrl_gain_w_va[4]; uint64_t ctrl_forget_w_va[4];
    uint64_t attn_norm_w_va[3]; uint64_t ffn_norm_w_va; uint64_t w_attn_in_va;
    uint64_t wk_byte_off; uint64_t wv_byte_off; uint64_t sink_proj_va; uint64_t sinks_va;
    uint64_t k_conv_proj_va; uint64_t v_conv_proj_va; uint64_t q_clip_va; uint64_t r_clip_va;
    uint64_t k_conv_w_va; uint64_t v_conv_w_va; uint64_t rel_bias_va; uint64_t inp_pos_va;
    uint64_t r_l_va; uint64_t s_copy_va; uint64_t cell_va[4];
    uint64_t k_va; uint64_t v_va; uint64_t k_store_va; uint64_t v_store_va;
    uint64_t k_idxs_va; uint64_t v_idxs_va; uint64_t rel_pos_va; uint64_t base_mask_va;
    uint64_t kq_mask_va; uint64_t wo_va; uint64_t attn_post_conv_w_va; uint64_t attn_res_va;
    uint64_t attn_bptrs_va; uint64_t ffn_res_query_va; uint64_t post_attn_mix_out_va;
    uint64_t router_w_va; uint64_t exp_probs_b_va; uint64_t gu_exps_va; uint64_t dn_exps_va;
    uint64_t gu_slice_B; uint64_t dn_slice_B; uint64_t gu_scale_va; uint64_t dn_scale_va;
    uint64_t ffn_post_conv_w_va; uint64_t next_cur_va; uint64_t export_l_out_va;
    uint64_t ffn_bptrs_va; uint64_t next_attn_query_va; uint64_t next_norm_w_va[3];
    uint64_t next_mix_out_va[3]; uint64_t next_mix_export_va;
    uint flags; uint total_coal_rows; uint q_prefix_rows; uint wk_rows; uint wv_rows;
    uint q_row_off; uint qgate_row_off; uint r_row_off; uint sink_proj_wtype; uint qkv_mix_n_blocks;
    uint k_proj_wtype; uint k_proj_row_B; uint v_proj_wtype; uint v_proj_row_B; uint r_nb1_f32;
    uint k_nb1; uint k_nb2; uint v_nb1; uint v_nb2; uint k_store_nb1; uint v_store_nb1;
    uint k_ids_nb0; uint v_ids_nb0; uint n_rel; uint n_extent; uint n_kv; uint kq_mask_stride;
    uint bias_wtype; uint bias_nb1_B; uint post_attn_n_blocks; uint post_ffn_n_blocks;
    uint post_ffn_n_queries; uint router_wtype; uint router_row_B; uint n_expert; uint n_ff_exp;
    float kv_conv_res_scale; float post_conv_res_scale; float qk_clip; float rel_clip;
    float rms_eps; float log_scale_alpha; float inv_log_floor; float router_norm_eps;
    float router_w_scale; float situ_beta; float situ_linear_beta; uint sink_proj_row_B;
    uint n_tokens; uint rollback_slots; uint rollback_stride_f32; uint rel_qp_off;
    uint64_t next_mix_f16_va[3];
    uint64_t moe_grp_header_va; uint64_t moe_grp_groups_va; uint64_t moe_down_bo_va;
    uint moe_gu_grid_z; uint moe_dn_grid_z; uint moe_s5_lx; uint moe_s6_lx;
    uint reserved[8];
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

shared float sh_red[2][BATCH_M][4];
shared uint  sh_is_last;
shared int   sh_e[64];
shared uint  sh_n0;

void main() {
    const uint wg      = gl_WorkGroupID.x;
    const uint tid     = gl_LocalInvocationID.x;
    const uint sg      = tid >> 5u;
    const uint ln      = tid & 31u;
    const uint half_id = sg >> 2u;
    const uint h_sg    = sg & 3u;
    const uint tid128  = (h_sg << 5u) | ln;
    if (wg >= 64u) return;

    const uint64_t desc_va = pc.descs_va;
    const uint     n_exp   = D_FLD(desc_va, n_expert);
    const uint     n_tok   = min(D_FLD(desc_va, n_tokens), 8u);
    const uint     rw_wt   = D_FLD(desc_va, router_wtype);
    BufVec4R       xb      = BufVec4R(D_FLD(desc_va, x_q_va));

    const uint row = wg * 2u + half_id;
    if (row < n_exp) {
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
    }
    barrier();

    if (row < n_exp && h_sg == 0u && ln < uint(BATCH_M) && ln < n_tok) {
        const float logit = (sh_red[half_id][ln][0] + sh_red[half_id][ln][1])
                          + (sh_red[half_id][ln][2] + sh_red[half_id][ln][3]);
        CohBufF32(D_FLD(desc_va, router_logits_va)).v[ln * n_exp + row] = logit;
    }
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();

    if (tid == 0u) {
        const uint prev = atomicAdd(CohBufU32(pc.barrier_va + uint64_t(AGX_HMSYNC_HM3_RTR_CNT_OFF)).v[0], 1u,
                                    gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                    gl_SemanticsAcquireRelease);
        const uint is_last = (prev + 1u == 64u) ? 1u : 0u;
        if (is_last != 0u) {
            atomicStore(CohBufU32(pc.barrier_va + uint64_t(AGX_HMSYNC_HM3_RTR_CNT_OFF)).v[0], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = is_last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // Last WG: M subgroups run exact Top-8 in parallel (0 shared mem, 0 barriers!)
    if (sg < n_tok) {
        const uint64_t logits_va = D_FLD(desc_va, router_logits_va) + uint64_t(sg * n_exp) * 4ul;
        const uint64_t bias_va   = D_FLD(desc_va, exp_probs_b_va);
        CohBufF32      lb        = CohBufF32(logits_va);
        ConstBufF32    bb        = ConstBufF32(bias_va);

        const float neg_inf = uintBitsToFloat(0xFF800000u);
        float s0 = neg_inf, s1 = neg_inf, s2 = neg_inf, s3 = neg_inf;
        float p0 = 0.0,     p1 = 0.0,     p2 = 0.0,     p3 = 0.0;

        uint e0 = ln;
        if (e0 < n_exp) { float p = 1.0 / (1.0 + exp(-lb.v[e0])); p0 = p; s0 = (bias_va != 0ul) ? (p + bb.v[e0]) : p; }
        uint e1 = ln + 32u;
        if (e1 < n_exp) { float p = 1.0 / (1.0 + exp(-lb.v[e1])); p1 = p; s1 = (bias_va != 0ul) ? (p + bb.v[e1]) : p; }
        uint e2 = ln + 64u;
        if (e2 < n_exp) { float p = 1.0 / (1.0 + exp(-lb.v[e2])); p2 = p; s2 = (bias_va != 0ul) ? (p + bb.v[e2]) : p; }
        uint e3 = ln + 96u;
        if (e3 < n_exp) { float p = 1.0 / (1.0 + exp(-lb.v[e3])); p3 = p; s3 = (bias_va != 0ul) ? (p + bb.v[e3]) : p; }

        int   my_out_i = 0;
        float my_out_p = 0.0;
        float sum_p    = 0.0;

        [[dont_unroll]] for (uint k = 0u; k < 8u; ++k) {
            float lv = s0; int li = int(e0);
            if (s1 > lv) { lv = s1; li = int(e1); }
            if (s2 > lv) { lv = s2; li = int(e2); }
            if (s3 > lv) { lv = s3; li = int(e3); }

            float wv = lv; int wi = li;
            [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1u) {
                float ov = subgroupShuffleXor(wv, mask);
                int   oi = subgroupShuffleXor(wi, mask);
                if ((ov > wv) || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }

            float my_wp = 0.0;
            if      (wi == int(e0)) { my_wp = p0; s0 = neg_inf; }
            else if (wi == int(e1)) { my_wp = p1; s1 = neg_inf; }
            else if (wi == int(e2)) { my_wp = p2; s2 = neg_inf; }
            else if (wi == int(e3)) { my_wp = p3; s3 = neg_inf; }

            float wp = subgroupShuffle(my_wp, uint(wi) & 31u);
            sum_p += wp;
            if (ln == k) {
                my_out_i = wi;
                my_out_p = wp;
            }
        }

        if (ln < 8u) {
            const float inv_s = 1.0 / (sum_p + D_FLD(desc_va, router_norm_eps));
            const float w_sc  = D_FLD(desc_va, router_w_scale);
            BufI32W(D_FLD(desc_va, router_topk_va)   + uint64_t(sg * 8u) * 4ul).v[ln] = my_out_i;
            BufF32W(D_FLD(desc_va, router_topk_w_va) + uint64_t(sg * 8u) * 4ul).v[ln] = (my_out_p * inv_s) * w_sc;
            sh_e[sg * 8u + ln] = (my_out_i >= 0 && uint(my_out_i) < n_exp) ? my_out_i : -1;
        }
    }

    // Wave 61: Optional fused moe_group_m8 epilogue (-48 dispatches, -48 STRONG_USC!)
    const uint64_t hdr_va = D_FLD(desc_va, moe_grp_header_va);
    if (hdr_va != 0ul) {
        const uint n_slots = n_tok * 8u;
        if (tid < 64u && tid >= n_slots) {
            sh_e[tid] = -1;
        }
        barrier();

        int  e         = -1;
        bool is_leader = false;
        uint cnt       = 1u;
        uint sl_lo     = tid;
        if (tid < 64u) {
            e = sh_e[tid];
            uint rank = 0u;
            if (e >= 0) {
                const uint t4 = tid & ~3u;
                for (uint j = 0u; j < t4; j += 4u) {
                    rank += uint(sh_e[j + 0u] == e) + uint(sh_e[j + 1u] == e)
                          + uint(sh_e[j + 2u] == e) + uint(sh_e[j + 3u] == e);
                }
                for (uint j = t4; j < tid; ++j) {
                    rank += uint(sh_e[j] == e);
                }
            }
            is_leader = (e >= 0) && ((rank & 3u) == 0u);
            uint last_sl = tid;
            if (is_leader) {
                for (uint j = tid + 1u; j < n_slots && cnt < 4u; ++j) {
                    if (sh_e[j] == e) {
                        sl_lo  |= (j << (cnt * 8u));
                        last_sl = j;
                        ++cnt;
                    }
                }
                if (cnt == 1u) {
                    sl_lo |= (last_sl << 8u) | (last_sl << 16u) | (last_sl << 24u);
                } else if (cnt == 2u) {
                    sl_lo |= (last_sl << 16u) | (last_sl << 24u);
                } else if (cnt == 3u) {
                    sl_lo |= (last_sl << 24u);
                }
            }
        }
        const uvec4 bal   = subgroupBallot(is_leader);
        const uint  sg_c  = subgroupBallotBitCount(bal);
        const uint  sg_ex = subgroupBallotExclusiveBitCount(bal);
        if (sg == 0u && ln == 0u) {
            sh_n0 = sg_c;
        }
        barrier();

        if (tid < 64u) {
            const uint n0     = sh_n0;
            const uint my_idx = (sg == 0u) ? sg_ex : (n0 + sg_ex);
            if (is_leader) {
                BufGrpW(D_FLD(desc_va, moe_grp_groups_va)).g[my_idx] = AgxMoeM8Group(uint(e), cnt, sl_lo, 0u);
            }
            if (sg == 1u && ln == 0u) {
                const uint n_uniq = n0 + sg_c;
                BufHdrW hdr = BufHdrW(hdr_va);
                hdr.n_active_experts = n_uniq;
                hdr.n_tokens         = n_tok;
                hdr.top_k            = 8u;
                hdr.n_expert         = n_exp;
                const uint safe_n = max(n_uniq, 1u);
                const uint gu_gz  = D_FLD(desc_va, moe_gu_grid_z);
                const uint dn_gz  = D_FLD(desc_va, moe_dn_grid_z);
                const uint s5_lx  = D_FLD(desc_va, moe_s5_lx);
                const uint s6_lx  = D_FLD(desc_va, moe_s6_lx);
                const uint gz_s5  = (n_uniq > 0u) ? gu_gz : 1u;
                const uint gz_s6  = (n_uniq > 0u) ? dn_gz : 1u;
                hdr.grid_s5 = AgxIndirectGrid(safe_n * s5_lx, 1u, gz_s5, s5_lx, 1u, 1u);
                hdr.grid_s6 = AgxIndirectGrid(safe_n * s6_lx, 1u, gz_s6, s6_lx, 1u, 1u);
            }
        }
    }
}
#undef D_FLD
)GLSL";

// ============================================================================
// Wave 56 Bit 1 (0x02): 9-WG Concurrent WAR-Safe cell_va[2] Rollback
//   Dispatched with AGX_BARRIER_NONE right after HM3 Stage 0 so it overlaps
//   100% with ctrl_down / Router (0 extra STRONG_USC barriers!)
// ============================================================================
static const char * const k_agx_w56_hm3_rb_glsl = R"GLSL(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int   v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer BufF32R     { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)          buffer BufF32RW    { float v[]; };

struct W5PassDesc {
    uint64_t x_q_va; uint64_t x_k_va; uint64_t x_v_va;
    uint64_t qkv_in_va[3]; uint64_t qkv_buf_va; uint64_t k_raw_va; uint64_t v_raw_va;
    uint64_t q_out_va; uint64_t attn_out_va; uint64_t wo_out_va; uint64_t ffn_inp_va;
    uint64_t k_dyn_va; uint64_t v_dyn_va; uint64_t router_logits_va; uint64_t router_topk_va;
    uint64_t router_topk_w_va; uint64_t moe_inter_va; uint64_t moe_out_va; uint64_t h_msg_va;
    uint64_t ctrl_cat_va[3]; uint64_t ctrl_gate_va[3]; uint64_t ctrl_gain_va[3];
    uint64_t msg_state_va[2]; uint64_t msg_query_va; uint64_t qkv_mix_cur_va;
    uint64_t qkv_mix_bptrs_va; uint64_t qkv_mix_query_va;
    uint64_t ctrl_down_w_va[4]; uint64_t ctrl_gain_w_va[4]; uint64_t ctrl_forget_w_va[4];
    uint64_t attn_norm_w_va[3]; uint64_t ffn_norm_w_va; uint64_t w_attn_in_va;
    uint64_t wk_byte_off; uint64_t wv_byte_off; uint64_t sink_proj_va; uint64_t sinks_va;
    uint64_t k_conv_proj_va; uint64_t v_conv_proj_va; uint64_t q_clip_va; uint64_t r_clip_va;
    uint64_t k_conv_w_va; uint64_t v_conv_w_va; uint64_t rel_bias_va; uint64_t inp_pos_va;
    uint64_t r_l_va; uint64_t s_copy_va; uint64_t cell_va[4];
    uint64_t k_va; uint64_t v_va; uint64_t k_store_va; uint64_t v_store_va;
    uint64_t k_idxs_va; uint64_t v_idxs_va; uint64_t rel_pos_va; uint64_t base_mask_va;
    uint64_t kq_mask_va; uint64_t wo_va; uint64_t attn_post_conv_w_va; uint64_t attn_res_va;
    uint64_t attn_bptrs_va; uint64_t ffn_res_query_va; uint64_t post_attn_mix_out_va;
    uint64_t router_w_va; uint64_t exp_probs_b_va; uint64_t gu_exps_va; uint64_t dn_exps_va;
    uint64_t gu_slice_B; uint64_t dn_slice_B; uint64_t gu_scale_va; uint64_t dn_scale_va;
    uint64_t ffn_post_conv_w_va; uint64_t next_cur_va; uint64_t export_l_out_va;
    uint64_t ffn_bptrs_va; uint64_t next_attn_query_va; uint64_t next_norm_w_va[3];
    uint64_t next_mix_out_va[3]; uint64_t next_mix_export_va;
    uint flags; uint total_coal_rows; uint q_prefix_rows; uint wk_rows; uint wv_rows;
    uint q_row_off; uint qgate_row_off; uint r_row_off; uint sink_proj_wtype; uint qkv_mix_n_blocks;
    uint k_proj_wtype; uint k_proj_row_B; uint v_proj_wtype; uint v_proj_row_B; uint r_nb1_f32;
    uint k_nb1; uint k_nb2; uint v_nb1; uint v_nb2; uint k_store_nb1; uint v_store_nb1;
    uint k_ids_nb0; uint v_ids_nb0; uint n_rel; uint n_extent; uint n_kv; uint kq_mask_stride;
    uint bias_wtype; uint bias_nb1_B; uint post_attn_n_blocks; uint post_ffn_n_blocks;
    uint post_ffn_n_queries; uint router_wtype; uint router_row_B; uint n_expert; uint n_ff_exp;
    float kv_conv_res_scale; float post_conv_res_scale; float qk_clip; float rel_clip;
    float rms_eps; float log_scale_alpha; float inv_log_floor; float router_norm_eps;
    float router_w_scale; float situ_beta; float situ_linear_beta; uint sink_proj_row_B;
    uint n_tokens; uint rollback_slots; uint rollback_stride_f32; uint rel_qp_off;
    uint64_t next_mix_f16_va[3];
    uint64_t moe_grp_header_va; uint64_t moe_grp_groups_va; uint64_t moe_down_bo_va;
    uint moe_gu_grid_z; uint moe_dn_grid_z; uint moe_s5_lx; uint moe_s6_lx;
    uint reserved[8];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer W5PassDescBuf { W5PassDesc d; };

layout(push_constant) uniform PushArgs {
    uint64_t descs_va;
    uint64_t barrier_va;
    uint     n_passes;
    uint     n_wg;
} pc;

#define D_FLD(va, f) (W5PassDescBuf(va).d.f)
#define PFLAG_MULTI_SEQ (1u << 21u)

shared float sh_buf[2048];

float eval_conv4_tap_r(uint64_t src_va, uint D, uint ch, uint t, float p0, float p1, float p2, uint lag) {
    if (t >= lag) return BufF32R(src_va).v[(t - lag) * D + ch];
    uint idx = 3u - (lag - t);
    return (idx == 0u) ? p0 : ((idx == 1u) ? p1 : p2);
}

void main() {
    const uint rb_wg = gl_WorkGroupID.x;
    if (rb_wg >= 9u) return;

    const uint     tid     = gl_LocalInvocationID.x;
    const uint64_t desc_va = pc.descs_va;
    const uint64_t cell_va = D_FLD(desc_va, cell_va)[2];
    if (cell_va == 0ul) return;

    const uint     n_tok       = min(D_FLD(desc_va, n_tokens), 8u);
    const uint     D           = 2304u;
    const uint     ch_base     = rb_wg * 256u;
    const uint64_t conv_src_va = D_FLD(desc_va, wo_out_va);
    const uint64_t r_l_va      = D_FLD(desc_va, r_l_va);
    const uint64_t s_copy_va   = D_FLD(desc_va, s_copy_va);
    const uint     r_nb1_f32   = D_FLD(desc_va, r_nb1_f32);
    const bool     multi_seq   = (D_FLD(desc_va, flags) & PFLAG_MULTI_SEQ) != 0u;

    if (multi_seq) {
        const uint c_loc  = tid & 127u;
        const uint half_p = tid >> 7u;
        for (uint sub = 0u; sub < 256u; sub += 128u) {
            const uint ch = ch_base + sub + c_loc;
            for (uint t = 0u; t < n_tok; ++t) {
                const int      sc  = max(ConstBufI32(s_copy_va).v[t], 0);
                const uint64_t pva = r_l_va + uint64_t(sc) * uint64_t(r_nb1_f32) * 4ul
                                   + uint64_t((2048u + ch) * 3u) * 4ul;
                sh_buf[tid * 8u + t] = BufF32RW(pva).v[1u + half_p];
            }
            barrier();
            if (tid < 128u) {
                for (uint t = 0u; t < n_tok; ++t) {
                    const uint64_t dst_va = cell_va
                        + uint64_t(t) * uint64_t(r_nb1_f32) * 4ul
                        + uint64_t(ch * 3u) * 4ul;
                    BufF32RW cb = BufF32RW(dst_va);
                    cb.v[0] = sh_buf[tid * 8u + t];
                    cb.v[1] = sh_buf[(128u + tid) * 8u + t];
                    cb.v[2] = BufF32R(conv_src_va).v[t * D + ch];
                }
            }
            barrier();
        }
        return;
    }

    const int      src_cell     = max(ConstBufI32(s_copy_va).v[0], 0);
    const uint64_t hist_cell_va = r_l_va + uint64_t(src_cell) * uint64_t(r_nb1_f32) * 4ul;
    const uint     Kw           = min(D_FLD(desc_va, rollback_slots), n_tok);
    const uint     rb_stride    = D_FLD(desc_va, rollback_stride_f32);
    const uint     ch           = ch_base + tid;
    const uint64_t past_va      = hist_cell_va + uint64_t((2048u + ch) * 3u) * 4ul;
    BufF32RW       pb           = BufF32RW(past_va);
    const float    p0 = pb.v[0], p1 = pb.v[1], p2 = pb.v[2];
    for (uint w = 0u; w < Kw; ++w) {
        const uint     slot        = (Kw - 1u) - w;
        const uint     t_end       = (n_tok - Kw) + w;
        const uint64_t dst_slot_va = cell_va
            + uint64_t(slot) * uint64_t(rb_stride) * 4ul
            + uint64_t(ch * 3u) * 4ul;
        BufF32RW cb = BufF32RW(dst_slot_va);
        cb.v[0] = eval_conv4_tap_r(conv_src_va, D, ch, t_end, p0, p1, p2, 2u);
        cb.v[1] = eval_conv4_tap_r(conv_src_va, D, ch, t_end, p0, p1, p2, 1u);
        cb.v[2] = BufF32R(conv_src_va).v[t_end * D + ch];
    }
}
#undef D_FLD
#undef PFLAG_MULTI_SEQ
)GLSL";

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
    const agx_kernel * k_stage3_top8   = nullptr; //             Bitonic Top-8 + 9-WG WAR-safe cell_va[2] rollback
    const agx_kernel * k_w56_s3_rtr_top8_m4 = nullptr; // Wave 56 Bit 1: M=2..4 64-WG x 256T fused Router + last-WG Top-8
    const agx_kernel * k_w56_s3_rtr_top8_m8 = nullptr; // Wave 56 Bit 1: M=5..8 64-WG x 256T fused Router + last-WG Top-8
    const agx_kernel * k_w56_hm3_rb    = nullptr; // Wave 56 Bit 1: 9-WG x 256T concurrent WAR-safe cell_va[2] rollback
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
        agx_hmsync_add_defines(opts);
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
        agx_hmsync_add_defines(o0);
        o0.defines.emplace_back("HAS_LOOP=0");
        k->k_stage0_m28_w52[0] = agx_compiler_compile_glsl(comp, "agx_w52_hm3_s0_m28_nl", k_agx_w52_hm3_s0_m28_glsl, o0);
        agx_compile_opts o1;
        o1.is_hot_kernel     = true;
        o1.strict_zero_spill = true;
        agx_hmsync_add_defines(o1);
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
    k->k_stage3_top8   = compile_hm3("agx_w17_hm3_s3_top8_rb", 4, 0, 0);
    {
        agx_compile_opts o4;
        o4.is_hot_kernel     = true;
        o4.strict_zero_spill = true;
        agx_hmsync_add_defines(o4);
        o4.defines.emplace_back("BATCH_M=4");
        k->k_w56_s3_rtr_top8_m4 = agx_compiler_compile_glsl(comp, "agx_w56_hm3_s3_rtr_top8_m4", k_agx_w56_hm3_s3_rtr_top8_m28_glsl, o4);

        agx_compile_opts o8;
        o8.is_hot_kernel     = true;
        o8.strict_zero_spill = true;
        agx_hmsync_add_defines(o8);
        o8.defines.emplace_back("BATCH_M=8");
        k->k_w56_s3_rtr_top8_m8 = agx_compiler_compile_glsl(comp, "agx_w56_hm3_s3_rtr_top8_m8", k_agx_w56_hm3_s3_rtr_top8_m28_glsl, o8);

        agx_compile_opts o0;
        o0.is_hot_kernel     = true;
        o0.strict_zero_spill = true;
        k->k_w56_hm3_rb = agx_compiler_compile_glsl(comp, "agx_w56_hm3_rb", k_agx_w56_hm3_rb_glsl, o0);
    }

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
        agx_w17_hm3_prof *          prof         = nullptr,
        uint32_t                    n_expert     = 128u) {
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

    const bool use_w56_rtr_bar  = !fuse_m1 && (M >= 2u) && (sync_va != 0ull) && ((agx_w56_fuse_mask() & 0x02u) != 0u);
    const agx_kernel * k_w56_rtr = (M <= 4u) ? kernels->k_w56_s3_rtr_top8_m4 : kernels->k_w56_s3_rtr_top8_m8;
    const bool use_w56_rtr_top8 = use_w56_rtr_bar && (n_expert <= 128u) && (kernels->k_w56_hm3_rb != nullptr) && (k_w56_rtr != nullptr);

    if (use_w56_rtr_top8) {
        // Wave 56 Bit 1: Launch 9-WG WAR-safe cell_va[2] rollback concurrently (AGX_BARRIER_NONE!)
        // Overlaps 100% with ctrl_down (has_loop) or Router+Top-8 (!has_loop)!
        ppc.n_wg = 9u;
        if (!agx_cdm_dispatch(stream, kernels->k_w56_hm3_rb,
                              9u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_NONE)) {
            return false;
        }
    }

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
            static const bool w61_fuse_ctrl_norm = []() {
                const char * e = std::getenv("GGML_AGX_W61_FUSE_CTRL_NORM");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool fuse_s2_norm = w61_fuse_ctrl_norm && (sync_va != 0ull);
            // Stage 2a (Wave 30 / Wave 61 fused last-WG M-token RMSNorm when sync_va != 0)
            ppc.barrier_va = fuse_s2_norm ? sync_va : 0ull;
            ppc.n_wg       = 72u;
            if (!agx_cdm_dispatch(stream, kernels->k_stage2,
                                  72u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ppc.barrier_va = 0ull;
            if (!fuse_s2_norm) {
                // Stage 2b (Wave 30): M-WG x 256T in-register FFN RMSNorm -> x_q + x_q_f16
                ppc.n_wg = M;
                if (!agx_cdm_dispatch(stream, kernels->k_stage2_norm,
                                      M, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
        }
        if (prof && !agx_w17_hm3_prof_flush(stream, &prof->ctrl_ns)) {
            return false;
        }
    }

    // Stage 3a: Router GEMM (Wave 46 Bit 0 M=1 / Wave 56 Bit 1 M=2..8: fused Router + last-WG Top-8!)
    if (fuse_m1 && ((w43_mask & 1u) != 0u)) {
        const agx_kernel * k_rtr = (((w46_mask & 1u) != 0u) && kernels->k_stage3_rtr_m1_w46)
                                 ? kernels->k_stage3_rtr_m1_w46
                                 : kernels->k_stage3_rtr_m1_w43;
        ppc.n_wg = 64u;
        if (!agx_cdm_dispatch(stream, k_rtr,
                              64u, 1u, 1u, &ppc, sizeof(ppc), post_barrier)) {
            return false;
        }
    } else if (use_w56_rtr_top8) {
        ppc.barrier_va = sync_va;
        ppc.n_wg       = 64u;
        if (!agx_cdm_dispatch(stream, k_w56_rtr,
                              64u, 1u, 1u, &ppc, sizeof(ppc), post_barrier)) {
            return false;
        }
        ppc.barrier_va = 0ull;
    } else {
        ppc.n_wg = 128u;
        if (!agx_cdm_dispatch(stream, kernels->k_stage3_rtr[m_bkt],
                              128u, 1u, 1u, &ppc, sizeof(ppc),
                              fuse_m1 ? post_barrier : AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }

    if (!fuse_m1 && !use_w56_rtr_top8) {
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
