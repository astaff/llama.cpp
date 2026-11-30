#pragma once

// Wave 60: Active Inline GLSL Target Decode Shaders (split from agx-inkling2.cpp)
// Dead w12_swa_rel_mask, w12_rel_bias_table_m, w44_nvfp4_wo_*, w39_nvfp4_lm_* pruned.

[[maybe_unused]] static const char * k_glsl_embd_rmsnorm = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

#define WTYPE_F32       0u
#define WTYPE_F16       1u
#define WTYPE_BF16      2u
#define WTYPE_Q8_0_RAW  3u
#define WTYPE_Q8_0_8BLK 4u

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ConstBufI8 { int8_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t embd_va;
    uint64_t tok_ids_va;
    uint64_t norm_w_va;
    uint64_t dst_va;
    uint     n_embd;
    uint     n_tokens;
    uint     wtype;
    uint     row_bytes;
    float    eps;
    uint     pad0;
} pc;

shared float s_buf[3840];
shared float s_red[8];

float load_row_val(uint64_t row_va, uint wtype, uint k) {
    if (wtype == WTYPE_F32) {
        return ConstBufF32(row_va).v[k];
    } else if (wtype == WTYPE_F16) {
        return unpackHalf2x16(uint(ConstBufU16(row_va).v[k])).x;
    } else if (wtype == WTYPE_BF16) {
        return uintBitsToFloat(uint(ConstBufU16(row_va).v[k]) << 16u);
    } else if (wtype == WTYPE_Q8_0_RAW) {
        uint blk = k >> 5u;
        uint off = k & 31u;
        uint64_t bva = row_va + uint64_t(blk) * 34ul;
        float d = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x;
        return d * float(ConstBufI8(bva + 2ul).v[off]);
    } else {
        uint chunk = k >> 8u;
        uint rem   = k & 255u;
        uint blk   = rem >> 5u;
        uint64_t cva = row_va + uint64_t(chunk) * 272ul;
        float d = unpackHalf2x16(uint(ConstBufU16(cva).v[blk])).x;
        return d * float(ConstBufI8(cva + 16ul).v[rem]);
    }
}

void main() {
    const uint tok = gl_WorkGroupID.x;
    if (tok >= pc.n_tokens) return;
    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;
    const uint D       = pc.n_embd;

    const int tid_val = max(ConstBufI32(pc.tok_ids_va).v[tok], 0);
    const uint64_t row_va = pc.embd_va + uint64_t(tid_val) * uint64_t(pc.row_bytes);
    const uint64_t dst_va = pc.dst_va + uint64_t(tok) * uint64_t(D) * 4ul;

    float ss = 0.0;
    for (uint i = tid; i < D; i += 256u) {
        float v = load_row_val(row_va, pc.wtype, i);
        if (pc.norm_w_va != 0ul) {
            s_buf[i] = v;
            ss += v * v;
        } else {
            BufF32(dst_va).v[i] = v;
        }
    }
    if (pc.norm_w_va == 0ul) return;

    float s = subgroupAdd(ss);
    if (lane_id == 0u) s_red[sg_id] = s;
    barrier();
    if (sg_id == 0u) {
        float v = (lane_id < 8u) ? s_red[lane_id] : 0.0;
        float tot = subgroupAdd(v);
        if (lane_id == 0u) s_red[0] = inversesqrt(tot / float(D) + pc.eps);
    }
    barrier();
    float inv_rms = s_red[0];
    for (uint i = tid; i < D; i += 256u) {
        BufF32(dst_va).v[i] = (s_buf[i] * inv_rms) * ConstBufF32(pc.norm_w_va).v[i];
    }
}
)GLSL";

[[maybe_unused]] static const char * k_glsl_rmsnorm_f32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t w_va;
    uint64_t dst_va;
    uint     n_embd;
    uint     n_rows;
    float    eps;
    uint     pad0;
    uint64_t dst_f16_va;
} pc;

shared float s_red[8];

void main() {
    const uint row = gl_WorkGroupID.x;
    if (row >= pc.n_rows) return;
    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;
    const uint D       = pc.n_embd;

    const uint64_t s_va   = pc.src_va + uint64_t(row) * uint64_t(D) * 4ul;
    const uint64_t d_va   = pc.dst_va + uint64_t(row) * uint64_t(D) * 4ul;
    const uint64_t d16_va = (pc.dst_f16_va != 0ul) ? (pc.dst_f16_va + uint64_t(row) * uint64_t(D) * 2ul) : 0ul;

    float ss = 0.0;
    for (uint i = tid; i < D; i += 256u) {
        float x = ConstBufF32(s_va).v[i];
        ss += x * x;
    }
    float s = subgroupAdd(ss);
    if (lane_id == 0u) s_red[sg_id] = s;
    barrier();
    if (sg_id == 0u) {
        float v = (lane_id < 8u) ? s_red[lane_id] : 0.0;
        float tot = subgroupAdd(v);
        if (lane_id == 0u) s_red[0] = inversesqrt(tot / float(D) + pc.eps);
    }
    barrier();
    float inv_rms = s_red[0];
    if (pc.w_va != 0ul) {
        for (uint i = tid; i < D; i += 256u) {
            float ov = (ConstBufF32(s_va).v[i] * inv_rms) * ConstBufF32(pc.w_va).v[i];
            BufF32(d_va).v[i] = ov;
            if (d16_va != 0ul) BufF16(d16_va).v[i] = float16_t(ov);
        }
    } else {
        for (uint i = tid; i < D; i += 256u) {
            float ov = ConstBufF32(s_va).v[i] * inv_rms;
            BufF32(d_va).v[i] = ov;
            if (d16_va != 0ul) BufF16(d16_va).v[i] = float16_t(ov);
        }
    }
}
)GLSL";

[[maybe_unused]] static const char * k_glsl_copy_f32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     n_elems;
    uint     pad0;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n_elems) {
        BufF32(pc.dst_va).v[i] = ConstBufF32(pc.src_va).v[i];
    }
}
)GLSL";


[[maybe_unused]] static const char * k_glsl_w4_gather_f32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint64_t dst2_va;
    uint     n_embd;
    uint     n_out;
    uint64_t dst_f16_va;
} pc;

void main() {
    const uint col = gl_GlobalInvocationID.x;
    const uint row = gl_WorkGroupID.y;
    if (col >= pc.n_embd || row >= pc.n_out) return;
    const int src_row = max(ConstBufI32(pc.ids_va).v[row], 0);
    const float val = ConstBufF32(pc.src_va).v[uint(src_row) * pc.n_embd + col];
    BufF32(pc.dst_va).v[row * pc.n_embd + col] = val;
    if (pc.dst2_va != 0ul) {
        BufF32(pc.dst2_va).v[row * pc.n_embd + col] = val;
    }
    if (pc.dst_f16_va != 0ul) {
        BufF16(pc.dst_f16_va).v[row * pc.n_embd + col] = float16_t(val);
    }
}
)GLSL";


[[maybe_unused]] static const char * k_glsl_w12_qkv_prep = R"GLSL(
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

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

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DescBuf {
    QkvPrepDesc d;
};

layout(push_constant) uniform PushArgs {
    uint64_t desc_va;
} pc;

#define Q_FLD(f) (DescBuf(pc.desc_va).d.f)

shared float sh_ms_sp[32][16]; // 2,048 B: WAR-free multi-seq rollback staging (p1[0..7], p2[0..7] per lane)

void fwht_in_reg(inout float reg[4], uint lane, bool is_64) {
    const float sc = is_64 ? 0.125 : 0.08838834764831845;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float a = reg[k];
            float b = subgroupShuffleXor(a, h);
            reg[k] = ((lane & h) == 0u) ? (a + b) : (b - a);
        }
    }
    float a0 = reg[0], a1 = reg[1], a2 = reg[2], a3 = reg[3];
    float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    if (is_64) {
        reg[0] = b0; reg[1] = b1;
        reg[2] = b2; reg[3] = b3;
    } else {
        reg[0] = b0 + b2; reg[1] = b1 + b3;
        reg[2] = b0 - b2; reg[3] = b1 - b3;
    }
}

void store_kv_head(uint64_t row_va, uint head, float reg[4], uint lane, bool is_q8) {
    if (!is_q8) {
        uint64_t h_va = row_va + uint64_t(head * 128u) * 2ul;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            BufF16(h_va).v[k * 32u + lane] = float16_t(reg[k]);
        }
    } else {
        uint64_t h_va = row_va + uint64_t(head * 4u) * 34ul;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float val  = reg[k];
            float amax = subgroupMax(abs(val));
            float d    = amax * (1.0 / 127.0);
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(val * id)), -127, 127);
            uint64_t bva = h_va + uint64_t(k) * 34ul;
            if (lane == 0u) BufF16(bva).v[0] = float16_t(d);
            int q_hi = subgroupShuffleXor(q, 1u);
            if ((lane & 1u) == 0u) {
                BufU16(bva + 2ul).v[lane >> 1u] =
                    uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
            }
        }
    }
}

float eval_conv4_tap(uint64_t raw_va, uint raw_stride_f32, uint ch, uint t,
                     float p0, float p1, float p2, uint lag) {
    if (t >= lag) return ConstBufF32(raw_va).v[(t - lag) * raw_stride_f32 + ch];
    uint idx = 3u - (lag - t);
    return (idx == 0u) ? p0 : ((idx == 1u) ? p1 : p2);
}

void main() {
    const uint wg    = gl_WorkGroupID.x;
    const uint tid   = gl_LocalInvocationID.x;
    const uint sg    = tid >> 5u; // 0..3 (4 parallel token-streams per head!)
    const uint ln    = tid & 31u;
    const uint n_tok = Q_FLD(n_tokens);
    const uint flags = Q_FLD(flags);
    const bool is_full = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;

    if (wg < 24u) {
        const uint     head      = wg;
        const uint64_t q_raw_va  = Q_FLD(q_raw_va);
        const uint64_t q_clip_va = Q_FLD(q_clip_va);
        const uint64_t q_out_va  = Q_FLD(q_out_va);
        const uint     q_stride  = Q_FLD(q_raw_stride_f32);
        const float    qk_clip   = Q_FLD(qk_clip);
        const bool     fwht_k    = (flags & QKV_FLAG_FWHT_K) != 0u;
        const bool     fwht64_k  = (flags & QKV_FLAG_FWHT64_K) != 0u;
        const bool     pack_qg   = (flags & QKV_FLAG_PACK_QGATE) != 0u && Q_FLD(qgate_compact_va) != 0ul;
        const uint64_t qg_raw    = Q_FLD(qgate_raw_va);
        const uint64_t qg_dst    = Q_FLD(qgate_compact_va);

        float qc[4];
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            qc[k] = ConstBufF32(q_clip_va).v[head * 128u + k * 32u + ln];
        }
        for (uint tok = sg; tok < n_tok; tok += 4u) {
            float reg[4];
            float ss = 0.0;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint ch = head * 128u + k * 32u + ln;
                float x = ConstBufF32(q_raw_va).v[tok * q_stride + ch] * qc[k];
                reg[k] = x;
                ss += x * x;
            }
            float sc = qk_clip / max(sqrt(subgroupAdd(ss)), qk_clip);
            if (is_full) {
                float pos_p1 = float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok]) + 1.0;
                sc *= 1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, pos_p1 * Q_FLD(inv_log_floor)));
            }
            [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
            if (fwht64_k || fwht_k) fwht_in_reg(reg, ln, fwht64_k);
            const uint q_base = (tok * 24u + head) * 128u;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                BufF32(q_out_va).v[q_base + k * 32u + ln] = reg[k];
            }
            if (pack_qg) {
                [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                    const uint ch = head * 128u + k * 32u + ln;
                    BufF32(qg_dst).v[q_base + k * 32u + ln] = ConstBufF32(qg_raw).v[tok * q_stride + ch];
                }
            }
        }
        return;
    }

    if (wg < 40u) {
        const bool is_v         = (wg >= 32u);
        const uint head         = is_v ? (wg - 32u) : (wg - 24u);
        const uint64_t raw_va   = is_v ? Q_FLD(v_raw_va)         : Q_FLD(k_raw_va);
        const uint raw_stride   = is_v ? Q_FLD(v_raw_stride_f32) : Q_FLD(k_raw_stride_f32);
        const uint64_t conv_w_va= is_v ? Q_FLD(v_conv_w_va)      : Q_FLD(k_conv_w_va);
        const uint64_t dyn_va   = is_v ? Q_FLD(v_dyn_va)         : Q_FLD(k_dyn_va);
        const uint64_t cell_va  = is_v ? Q_FLD(v_cell_va)        : Q_FLD(k_cell_va);
        const uint64_t store_va = is_v ? Q_FLD(v_store_va)       : Q_FLD(k_store_va);
        const uint64_t idxs_va  = is_v ? Q_FLD(v_idxs_va)        : Q_FLD(k_idxs_va);
        const uint store_nb1_B  = is_v ? Q_FLD(v_store_nb1_B)    : Q_FLD(k_store_nb1_B);
        const uint ids_nb0_B    = is_v ? Q_FLD(v_ids_nb0_B)      : Q_FLD(k_ids_nb0_B);
        const bool ids_i64      = is_v ? ((flags & QKV_FLAG_V_IDS_I64) != 0u) : ((flags & QKV_FLAG_K_IDS_I64) != 0u);
        const bool do_fwht128   = is_v ? ((flags & QKV_FLAG_FWHT_V) != 0u)    : ((flags & QKV_FLAG_FWHT_K) != 0u);
        const bool do_fwht64    = is_v ? ((flags & QKV_FLAG_FWHT64_V) != 0u)  : ((flags & QKV_FLAG_FWHT64_K) != 0u);
        const bool kv_q8        = (flags & QKV_FLAG_KV_Q8_0) != 0u;
        const uint conv_ch_off  = is_v ? 1024u : 0u;
        const float conv_res_sc = Q_FLD(conv_res_scale);
        const float qk_clip     = Q_FLD(qk_clip);
        const float rms_eps     = Q_FLD(rms_eps);
        const bool  multi_seq   = (flags & QKV_FLAG_MULTI_SEQ) != 0u;
        const uint  r_nb1       = Q_FLD(r_nb1_f32);

        const int src_cell0 = max(ConstBufI32(Q_FLD(s_copy_va)).v[0], 0);
        const uint64_t hist_cell0_va = Q_FLD(r_l_va) + uint64_t(src_cell0) * uint64_t(r_nb1) * 4ul;

        // 4 SGs process all M tokens of this K/V head IN PARALLEL (shared L1 hist_cell + conv_w)!
        for (uint t = sg; t < n_tok; t += 4u) {
            const int src_cell_t = multi_seq ? max(ConstBufI32(Q_FLD(s_copy_va)).v[t], 0) : src_cell0;
            const uint64_t hist_cell_va = multi_seq
                ? (Q_FLD(r_l_va) + uint64_t(src_cell_t) * uint64_t(r_nb1) * 4ul)
                : hist_cell0_va;
            float reg[4];
            float ss = 0.0;
            vec4 dw = (is_full && dyn_va != 0ul) ? ConstBufVec4(dyn_va).v[t * 8u + head] : vec4(0.0);
            [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint ch = head * 128u + k * 32u + ln;
                const uint64_t past_va = hist_cell_va + uint64_t((conv_ch_off + ch) * 3u) * 4ul;
                float p0 = ConstBufF32(past_va).v[0];
                float p1 = ConstBufF32(past_va).v[1];
                float p2 = ConstBufF32(past_va).v[2];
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
                reg[k] = v;
                ss += v * v;
            }
            float sum_sq = subgroupAdd(ss);
            float sc = (!is_v)
                ? (qk_clip / max(sqrt(sum_sq), qk_clip))
                : inversesqrt(sum_sq * (1.0 / 128.0) + rms_eps);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
            if (do_fwht64 || do_fwht128) fwht_in_reg(reg, ln, do_fwht64);

            const uint64_t id_va = idxs_va + uint64_t(t) * uint64_t(ids_nb0_B);
            int64_t dst_row = ids_i64 ? ConstBufI64(id_va).v[0] : int64_t(ConstBufI32(id_va).v[0]);
            if (dst_row >= 0l) {
                store_kv_head(store_va + uint64_t(dst_row) * uint64_t(store_nb1_B), head, reg, ln, kv_q8);
            }
        }

        // Intra-WG barrier guarantees ALL M tokens finished reading hist_cell_va before WAR-free rollback write!
        barrier();

        if (sg == 0u && cell_va != 0ul) {
            if (multi_seq) {
                // Multi-sequence (n_seqs == M, n_seq_tokens == 1): buffer all (p1, p2) before writing so arbitrary s_copy permutations are WAR-free!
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
            } else {
                const uint Kw        = min(Q_FLD(rollback_slots), n_tok);
                const uint rb_stride = Q_FLD(rollback_stride_f32);
                [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                    const uint ch = head * 128u + k * 32u + ln;
                    const uint64_t past_va = hist_cell0_va + uint64_t((conv_ch_off + ch) * 3u) * 4ul;
                    float p0 = ConstBufF32(past_va).v[0];
                    float p1 = ConstBufF32(past_va).v[1];
                    float p2 = ConstBufF32(past_va).v[2];
                    [[dont_unroll]] for (uint w = 0u; w < Kw; ++w) {
                        const uint slot  = (Kw - 1u) - w;
                        const uint t_end = (n_tok - Kw) + w;
                        const uint64_t dst_slot_va = cell_va +
                            uint64_t(slot) * uint64_t(rb_stride) * 4ul +
                            uint64_t(ch * 3u) * 4ul;
                        BufF32(dst_slot_va).v[0] = eval_conv4_tap(raw_va, raw_stride, ch, t_end, p0, p1, p2, 2u);
                        BufF32(dst_slot_va).v[1] = eval_conv4_tap(raw_va, raw_stride, ch, t_end, p0, p1, p2, 1u);
                        BufF32(dst_slot_va).v[2] = ConstBufF32(raw_va).v[t_end * raw_stride + ch];
                    }
                }
            }
        }
    }
}
#undef Q_FLD
)GLSL";

// Wave 43: Ultra-lean M=1 QKV-Prep (40 WGs x 32T = 1 SG/WG, 0 idle SGs vs 75% idle in w12,
// 0 SRAM, 0 barriers, inline WAR-safe single-pass rollback reusing p1/p2/x0 in registers!)
[[maybe_unused]] static const char * k_glsl_w43_qkv_prep_m1 = R"GLSL(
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

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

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

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DescBuf {
    QkvPrepDesc d;
};

layout(push_constant) uniform PushArgs {
    uint64_t desc_va;
} pc;

#define Q_FLD(f) (DescBuf(pc.desc_va).d.f)

void fwht_in_reg(inout float reg[4], uint lane, bool is_64) {
    const float sc = is_64 ? 0.125 : 0.08838834764831845;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float a = reg[k];
            float b = subgroupShuffleXor(a, h);
            reg[k] = ((lane & h) == 0u) ? (a + b) : (b - a);
        }
    }
    float a0 = reg[0], a1 = reg[1], a2 = reg[2], a3 = reg[3];
    float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    if (is_64) {
        reg[0] = b0; reg[1] = b1;
        reg[2] = b2; reg[3] = b3;
    } else {
        reg[0] = b0 + b2; reg[1] = b1 + b3;
        reg[2] = b0 - b2; reg[3] = b1 - b3;
    }
}

void store_kv_head(uint64_t row_va, uint head, float reg[4], uint lane, bool is_q8) {
    if (!is_q8) {
        uint64_t h_va = row_va + uint64_t(head * 128u) * 2ul;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            BufF16(h_va).v[k * 32u + lane] = float16_t(reg[k]);
        }
    } else {
        uint64_t h_va = row_va + uint64_t(head * 4u) * 34ul;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            float val  = reg[k];
            float amax = subgroupMax(abs(val));
            float d    = amax * (1.0 / 127.0);
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(val * id)), -127, 127);
            uint64_t bva = h_va + uint64_t(k) * 34ul;
            if (lane == 0u) BufF16(bva).v[0] = float16_t(d);
            int q_hi = subgroupShuffleXor(q, 1u);
            if ((lane & 1u) == 0u) {
                BufU16(bva + 2ul).v[lane >> 1u] =
                    uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
            }
        }
    }
}

void main() {
    const uint wg      = gl_WorkGroupID.x;
    const uint ln      = gl_LocalInvocationID.x;
    const uint flags   = Q_FLD(flags);
    const bool is_full = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;

    if (wg < 24u) {
        const uint     head      = wg;
        const uint64_t q_raw_va  = Q_FLD(q_raw_va);
        const uint64_t q_clip_va = Q_FLD(q_clip_va);
        const uint64_t q_out_va  = Q_FLD(q_out_va);
        const float    qk_clip   = Q_FLD(qk_clip);
        const bool     fwht_k    = (flags & QKV_FLAG_FWHT_K) != 0u;
        const bool     fwht64_k  = (flags & QKV_FLAG_FWHT64_K) != 0u;
        const bool     pack_qg   = (flags & QKV_FLAG_PACK_QGATE) != 0u && Q_FLD(qgate_compact_va) != 0ul;
        const uint64_t qg_raw    = Q_FLD(qgate_raw_va);
        const uint64_t qg_dst    = Q_FLD(qgate_compact_va);

        float reg[4];
        float ss = 0.0;
        const uint hbase = head * 128u + ln;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint ch = hbase + k * 32u;
            float x = ConstBufF32(q_raw_va).v[ch] * ConstBufF32(q_clip_va).v[ch];
            reg[k] = x;
            ss += x * x;
        }
        float sc = qk_clip / max(sqrt(subgroupAdd(ss)), qk_clip);
        if (is_full) {
            float pos_p1 = float(ConstBufI32(Q_FLD(inp_pos_va)).v[0]) + 1.0;
            sc *= 1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, pos_p1 * Q_FLD(inv_log_floor)));
        }
        [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
        if (fwht64_k || fwht_k) fwht_in_reg(reg, ln, fwht64_k);
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            BufF32(q_out_va).v[hbase + k * 32u] = reg[k];
        }
        if (pack_qg) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint ch = hbase + k * 32u;
                BufF32(qg_dst).v[ch] = ConstBufF32(qg_raw).v[ch];
            }
        }
        return;
    }

    if (wg < 40u) {
        const bool     is_v         = (wg >= 32u);
        const uint     head         = is_v ? (wg - 32u) : (wg - 24u);
        const uint64_t raw_va       = is_v ? Q_FLD(v_raw_va)         : Q_FLD(k_raw_va);
        const uint64_t conv_w_va    = is_v ? Q_FLD(v_conv_w_va)      : Q_FLD(k_conv_w_va);
        const uint64_t dyn_va       = is_v ? Q_FLD(v_dyn_va)         : Q_FLD(k_dyn_va);
        const uint64_t cell_va      = is_v ? Q_FLD(v_cell_va)        : Q_FLD(k_cell_va);
        const uint64_t store_va     = is_v ? Q_FLD(v_store_va)       : Q_FLD(k_store_va);
        const uint64_t idxs_va      = is_v ? Q_FLD(v_idxs_va)        : Q_FLD(k_idxs_va);
        const uint     store_nb1_B  = is_v ? Q_FLD(v_store_nb1_B)    : Q_FLD(k_store_nb1_B);
        const bool     ids_i64      = is_v ? ((flags & QKV_FLAG_V_IDS_I64) != 0u) : ((flags & QKV_FLAG_K_IDS_I64) != 0u);
        const bool     do_fwht128   = is_v ? ((flags & QKV_FLAG_FWHT_V) != 0u)    : ((flags & QKV_FLAG_FWHT_K) != 0u);
        const bool     do_fwht64    = is_v ? ((flags & QKV_FLAG_FWHT64_V) != 0u)  : ((flags & QKV_FLAG_FWHT64_K) != 0u);
        const bool     kv_q8        = (flags & QKV_FLAG_KV_Q8_0) != 0u;
        const uint     conv_ch_off  = is_v ? 1024u : 0u;
        const float    conv_res_sc  = Q_FLD(conv_res_scale);
        const float    qk_clip      = Q_FLD(qk_clip);
        const float    rms_eps      = Q_FLD(rms_eps);
        const bool     multi_seq    = (flags & QKV_FLAG_MULTI_SEQ) != 0u;
        const bool     do_rb        = (cell_va != 0ul) && (multi_seq || Q_FLD(rollback_slots) >= 1u);
        const int      src_cell0    = max(ConstBufI32(Q_FLD(s_copy_va)).v[0], 0);
        const uint64_t hist_cell_va = Q_FLD(r_l_va) + uint64_t(src_cell0) * uint64_t(Q_FLD(r_nb1_f32)) * 4ul;

        float reg[4];
        float ss = 0.0;
        const vec4 dw = (is_full && dyn_va != 0ul) ? ConstBufVec4(dyn_va).v[head] : vec4(0.0);
        const uint hbase = head * 128u + ln;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint     ch      = hbase + k * 32u;
            const uint64_t past_va = hist_cell_va + uint64_t((conv_ch_off + ch) * 3u) * 4ul;
            ConstBufF32 pb = ConstBufF32(past_va);
            float p0 = pb.v[0], p1 = pb.v[1], p2 = pb.v[2];
            float x0 = ConstBufF32(raw_va).v[ch];
            vec4  cw = ConstBufVec4(conv_w_va).v[ch];
            float csum = p0 * cw.x + p1 * cw.y + p2 * cw.z + x0 * cw.w;
            if (is_full && dyn_va != 0ul) {
                csum += x0 * dw.x + p2 * dw.y + p1 * dw.z + p0 * dw.w;
            }
            float v = (x0 + csum) * conv_res_sc;
            reg[k] = v;
            ss += v * v;
            if (do_rb) {
                BufF32 cb = BufF32(cell_va + uint64_t(ch * 3u) * 4ul);
                cb.v[0] = p1;
                cb.v[1] = p2;
                cb.v[2] = x0;
            }
        }
        float sum_sq = subgroupAdd(ss);
        float sc = (!is_v)
            ? (qk_clip / max(sqrt(sum_sq), qk_clip))
            : inversesqrt(sum_sq * (1.0 / 128.0) + rms_eps);
        [[unroll]] for (uint k = 0u; k < 4u; ++k) reg[k] *= sc;
        if (do_fwht64 || do_fwht128) fwht_in_reg(reg, ln, do_fwht64);

        int64_t dst_row = ids_i64 ? ConstBufI64(idxs_va).v[0] : int64_t(ConstBufI32(idxs_va).v[0]);
        if (dst_row >= 0l) {
            store_kv_head(store_va + uint64_t(dst_row) * uint64_t(store_nb1_B), head, reg, ln, kv_q8);
        }
    }
}
#undef Q_FLD
)GLSL";

// Wave 12: 24-Head-Fused 16B uvec4 SWA RelBias + Mask Shader (24x fewer rel_bias reads, 48x fewer load instrs!)
// Grid: ((n_kv + 127) / 128, M, 1), Local: (128, 1, 1) [3,168 B SRAM, 24 ActSGs, runs CONCURRENTLY with k_w12_qkv_prep!]

[[maybe_unused]] static const char * k_glsl_w43_swa_rel_mask_m1 = R"GLSL(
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

shared float sh_r[32];  // 128 B
shared float sh_sink;   //   4 B

float dot_rel_bias_shr(uint64_t b_va, uint wt, uint n_rel) {
    float acc = 0.0;
    if (wt == 2u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            const uint  k = p_i << 3u;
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
            acc += dot(w0, vec4(sh_r[k], sh_r[k + 1u], sh_r[k + 2u], sh_r[k + 3u]));
            acc += dot(w1, vec4(sh_r[k + 4u], sh_r[k + 5u], sh_r[k + 6u], sh_r[k + 7u]));
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            acc += uintBitsToFloat(uint(ConstBufU16(b_va).v[k]) << 16u) * sh_r[k];
        }
    } else if (wt == 1u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            const uvec4 p = bb.v[p_i];
            const uint  k = p_i << 3u;
            acc += dot(vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y)),
                       vec4(sh_r[k], sh_r[k + 1u], sh_r[k + 2u], sh_r[k + 3u]));
            acc += dot(vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w)),
                       vec4(sh_r[k + 4u], sh_r[k + 5u], sh_r[k + 6u], sh_r[k + 7u]));
        }
        for (uint k = n8 * 8u; k < n_rel; ++k) {
            acc += unpackHalf2x16(uint(ConstBufU16(b_va).v[k])).x * sh_r[k];
        }
    } else if (wt == 0u) {
        const uint n4 = n_rel >> 2u;
        ConstBufVec4 bb = ConstBufVec4(b_va);
        for (uint g = 0u; g < n4; ++g) {
            const uint k = g << 2u;
            acc += dot(bb.v[g], vec4(sh_r[k], sh_r[k + 1u], sh_r[k + 2u], sh_r[k + 3u]));
        }
        for (uint k = n4 * 4u; k < n_rel; ++k) {
            acc += ConstBufF32(b_va).v[k] * sh_r[k];
        }
    } else if (wt == 4u) {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint g = 0u; g < 8u; ++g) {
            const uint k = g << 2u;
            if (k < n_rel) {
                const uint pk = ConstBufU32(b_va + 16ul).v[g];
                const vec4 wg = vec4(
                    float(bitfieldExtract(int(pk),  0, 8)),
                    float(bitfieldExtract(int(pk),  8, 8)),
                    float(bitfieldExtract(int(pk), 16, 8)),
                    float(bitfieldExtract(int(pk), 24, 8))) * ds;
                acc += dot(wg, vec4(sh_r[k], sh_r[k + 1u], sh_r[k + 2u], sh_r[k + 3u]));
            }
        }
    } else {
        const float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint k = 0u; k < n_rel; ++k) {
            acc += (float(ConstBufI8(b_va + 2ul).v[k]) * ds) * sh_r[k];
        }
    }
    return acc;
}

void main() {
    const uint tid      = gl_LocalInvocationID.x;
    const uint h        = gl_WorkGroupID.z;
    if (h >= 24u) return;

    const uint  flags   = Q_FLD(flags);
    const bool  is_full = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;
    const uint  n_rel   = min(Q_FLD(n_rel), 32u);
    if (tid < 32u) {
        const float rel_clip = Q_FLD(rel_clip);
        const float log_mult = is_full
            ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[0]) + 1.0) * Q_FLD(inv_log_floor))))
            : 1.0;
        float rv = 0.0;
        if (tid < n_rel) {
            const uint ch = h * n_rel + tid;
            rv = ConstBufF32(Q_FLD(r_raw_va)).v[ch] * ConstBufF32(Q_FLD(r_clip_va)).v[ch];
        }
        float sc = (rel_clip / max(sqrt(subgroupAdd(rv * rv)), rel_clip)) * log_mult;
        sh_r[tid] = rv * sc;
        if (tid == 0u) {
            sh_sink = ConstBufF32(Q_FLD(sinks_va)).v[h];
        }
    }
    barrier();

    const uint j    = gl_WorkGroupID.x * 128u + tid;
    const uint n_kv = Q_FLD(n_kv);
    if (j >= n_kv) return;

    const bool     bmask_f16   = (flags & QKV_FLAG_BASE_MASK_F16) != 0u;
    const uint64_t bmask_va    = Q_FLD(base_mask_va);
    const float    bm          = bmask_f16 ? float(ConstBufF16(bmask_va).v[j]) : ConstBufF32(bmask_va).v[j];
    const uint     mask_stride = Q_FLD(n_kv_mask_stride);
    const uint64_t dst_va      = Q_FLD(kq_mask_out_va) + uint64_t(h * mask_stride) * 2ul;

    if (!(bm > -1.0e20)) {
        BufF16(dst_va).v[j] = float16_t(bm);
        return;
    }

    const bool     banded_pack  = (flags & QKV_FLAG_BANDED_REL_PACK) != 0u;
    const uint64_t rpos_base_va = Q_FLD(rel_pos_va);
    int d_idx;
    if (banded_pack) {
        const uint qp_off = Q_FLD(rpos_nb1_B);
        d_idx = ConstBufI32(rpos_base_va).v[qp_off] - ConstBufI32(rpos_base_va).v[j];
    } else {
        d_idx = ConstBufI32(rpos_base_va).v[j];
    }

    if (d_idx >= 0 && uint(d_idx) < Q_FLD(n_extent)) {
        const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(d_idx) * uint64_t(Q_FLD(bias_nb1_B));
        const float acc = dot_rel_bias_shr(b_va, Q_FLD(bias_wtype), n_rel);
        BufF16(dst_va).v[j] = float16_t((acc - sh_sink) + bm);
    } else {
        BufF16(dst_va).v[j] = float16_t((-sh_sink) + bm);
    }
}
#undef Q_FLD
)GLSL";


// Wave 12: Concurrent 2-Token-Fused Full-Attn Banded RelBias Table (computes R-norm inline from r_raw ->
// runs CONCURRENTLY with k_w12_qkv_prep, eliminates 8 STRONG_USC barriers + 2x fewer rel_bias DRAM reads!)

[[maybe_unused]] static const char * k_glsl_w45_rel_bias_table_m1 = R"GLSL(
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

shared vec4 sh_r4[8]; // 128 B (128-bit LDS loads!)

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
    const uint tid = gl_LocalInvocationID.x;
    const uint h   = gl_WorkGroupID.z;
    if (h >= 24u) return;

    const uint n_rel   = min(Q_FLD(n_rel), 32u);
    const bool is_full = (Q_FLD(flags) & QKV_FLAG_IS_FULL_ATTN) != 0u;
    if (tid < 32u) {
        const float rel_clip = Q_FLD(rel_clip);
        const float lm0 = is_full
            ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[0]) + 1.0) * Q_FLD(inv_log_floor))))
            : 1.0;
        float rv = 0.0;
        if (tid < n_rel) {
            const uint ch = h * n_rel + tid;
            rv = ConstBufF32(Q_FLD(r_raw_va)).v[ch] * ConstBufF32(Q_FLD(r_clip_va)).v[ch];
        }
        const float sc = (rel_clip / max(sqrt(subgroupAdd(rv * rv)), rel_clip)) * lm0;
        sh_r4[tid >> 2u][tid & 3u] = rv * sc;
    }
    if (gl_WorkGroupID.x == 0u && h == 0u && tid < 24u && pc.sinks_dst_va != 0ul) {
        BufF32(pc.sinks_dst_va).v[tid] = ConstBufF32(Q_FLD(sinks_va)).v[tid];
    }
    barrier();

    const uint e = gl_WorkGroupID.x * 128u + tid;
    if (e >= pc.eff_rows) return;

    const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(e) * uint64_t(Q_FLD(bias_nb1_B));
    BufF32(pc.dst_va).v[h * pc.eff_rows + e] = dot_rel_bias_shr4(b_va, Q_FLD(bias_wtype), n_rel);
}
#undef Q_FLD
)GLSL";



[[maybe_unused]] static const char * k_glsl_w4_fill_f32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t dst_va;
    uint     n_elems;
    float    val;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n_elems) BufF32(pc.dst_va).v[i] = pc.val;
}
)GLSL";


[[maybe_unused]] static const char * k_glsl_w4_scatter_rows_f32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer ConstBufI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint     n_embd;
    uint     n_tokens;
    uint     dst_nb1_B;
    uint     ids_is_i64; // bit0=ids_is_i64, bit1=vec4_mode
} pc;

void main() {
    uint i   = gl_GlobalInvocationID.x;
    uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tokens) return;
    int64_t dst_row = ((pc.ids_is_i64 & 1u) != 0u) ? ConstBufI64(pc.ids_va).v[tok] : int64_t(ConstBufI32(pc.ids_va).v[tok]);
    if (dst_row < 0l) return;
    uint64_t dst_row_va = pc.dst_va + uint64_t(dst_row) * uint64_t(pc.dst_nb1_B);
    if ((pc.ids_is_i64 & 2u) != 0u) {
        uint n4 = pc.n_embd >> 2u;
        if (i < n4) {
            BufVec4(dst_row_va).v[i] = ConstBufVec4(pc.src_va).v[tok * n4 + i];
        }
    } else if (i < pc.n_embd) {
        BufF32(dst_row_va).v[i] = ConstBufF32(pc.src_va).v[tok * pc.n_embd + i];
    }
}
)GLSL";


[[maybe_unused]] static const char * k_glsl_w39_nvfp4_wo_m1_f16 = R"GLSL(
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

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct Nvfp4ST {
    uint16_t d[64];
    uvec4    qs[64];
};
layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer BufNvfp4ST { Nvfp4ST st[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)  readonly buffer BufU4R     { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)   writeonly buffer BufF32W   { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     N;
    uint     K;
    float    softcap;
    float    inv_softcap;
} pc;

shared float sh_red[8][16];

f16vec2 e2m1_swar2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

float ue4m3_f32(uint u) {
    uint u7 = u & 0x7Fu;
    float sub_v  = float(u7) * (1.0 / 512.0);
    float norm_v = uintBitsToFloat(0x3C000000u + (u7 << 20));
    float val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? 0.0 : val;
}

float16_t dot_e2m1_u4(uint w32, uvec4 p) {
    const f16vec2 a0 = unpackFloat2x16(p.x), a1 = unpackFloat2x16(p.y);
    const f16vec2 a2 = unpackFloat2x16(p.z), a3 = unpackFloat2x16(p.w);
    f16vec2 s = e2m1_swar2(w32) * f16vec2(a0.x, a2.x);
    s = fma(e2m1_swar2(w32 >> 4),  f16vec2(a0.y, a2.y), s);
    s = fma(e2m1_swar2(w32 >> 8),  f16vec2(a1.x, a3.x), s);
    s = fma(e2m1_swar2(w32 >> 12), f16vec2(a1.y, a3.y), s);
    return s.x + s.y;
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint sg_id    = gl_SubgroupID;
    const uint half_idx = gl_WorkGroupID.x;
    if (half_idx * 16u >= pc.N) return;

    const uint nb_k   = pc.K >> 6;
    const uint st_b   = (half_idx >> 1) * nb_k;
    const uint l_idx  = (half_idx & 1u) * 32u + lane;
    const uint kh_c8  = (lane & 1u) * 4u;

    BufNvfp4ST st_buf = BufNvfp4ST(pc.w_va);
    BufU4R     x_buf8 = BufU4R(pc.x_va);

    float acc = 0.0;
    for (uint tk = sg_id; tk < nb_k; tk += 8u) {
        const uint16_t dp = st_buf.st[st_b + tk].d[l_idx];
        const uvec4    qs = st_buf.st[st_b + tk].qs[l_idx];
        const uint     c8 = tk * 8u + kh_c8;
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
    }

    acc += subgroupShuffleXor(acc, 1u);
    if ((lane & 1u) == 0u) {
        sh_red[sg_id][lane >> 1] = acc;
    }
    barrier();

    const uint rih = lane >> 1;
    const uint row = half_idx * 16u + rih;
    if (sg_id == 0u && (lane & 1u) == 0u && row < pc.N) {
        float tot = sh_red[0][rih] + sh_red[1][rih] + sh_red[2][rih] + sh_red[3][rih]
                  + sh_red[4][rih] + sh_red[5][rih] + sh_red[6][rih] + sh_red[7][rih];
        BufF32W(pc.y_va).v[row] = tot;
    }
}
)GLSL";

// Wave 44: 288-WG x 64T (2 SGs/WG = 8 rows/WG, 4 rows/SG, 4 K-tiles/step = 128B exact cache line!)
// ZERO SRAM (0 B), ZERO barriers (barr=0), GPR32 <= 32 (ActSG=32), 0:0 spills

[[maybe_unused]] static const char * k_glsl_w46_nvfp4_lm_softcap_m1_f16 = R"GLSL(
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer BufU16R  { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer BufU4R   { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     N;
    uint     K;
    float    softcap;
    float    inv_softcap;
} pc;

f16vec2 e2m1_swar2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

float ue4m3_f32(uint u) {
    uint u7 = u & 0x7Fu;
    float sub_v  = float(u7) * (1.0 / 512.0);
    float norm_v = uintBitsToFloat(0x3C000000u + (u7 << 20));
    float val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? 0.0 : val;
}

float16_t dot_e2m1_u4(uint w32, uvec4 p) {
    const f16vec2 a0 = unpackFloat2x16(p.x), a1 = unpackFloat2x16(p.y);
    const f16vec2 a2 = unpackFloat2x16(p.z), a3 = unpackFloat2x16(p.w);
    f16vec2 s = e2m1_swar2(w32) * f16vec2(a0.x, a2.x);
    s = fma(e2m1_swar2(w32 >> 4),  f16vec2(a0.y, a2.y), s);
    s = fma(e2m1_swar2(w32 >> 8),  f16vec2(a1.x, a3.x), s);
    s = fma(e2m1_swar2(w32 >> 12), f16vec2(a1.y, a3.y), s);
    return s.x + s.y;
}

void main() {
    const uint lane     = gl_SubgroupInvocationID;
    const uint half_idx = gl_WorkGroupID.x * 4u + gl_SubgroupID;
    if (half_idx * 16u >= pc.N) return;

    const uint nb_k  = pc.K >> 6;
    if (nb_k == 0u) return;
    const uint st_b  = (half_idx >> 1) * nb_k;
    const uint l_idx = (half_idx & 1u) * 32u + lane;
    uint       c8    = (lane & 1u) * 4u;

    const uint64_t st_va = pc.w_va + uint64_t(st_b) * 1152ul;
    uint64_t       d_va  = st_va + uint64_t(l_idx) * 2ul;
    uint64_t       qs_va = st_va + 128ul + uint64_t(l_idx) * 16ul;
    BufU4R         x_buf8 = BufU4R(pc.x_va);

    float    acc = 0.0;
    uint16_t dp  = BufU16R(d_va).v[0];
    uvec4    qs  = BufU4R(qs_va).v[0];
    [[dont_unroll]] for (uint tk = 0u; tk + 1u < nb_k; ++tk) {
        d_va  += 1152ul;
        qs_va += 1152ul;
        const uint16_t dp_n = BufU16R(d_va).v[0];
        const uvec4    qs_n = BufU4R(qs_va).v[0];

        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);

        c8 += 8u;
        dp  = dp_n;
        qs  = qs_n;
    }
    {
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
    }

    acc += subgroupShuffleXor(acc, 1u);
    const uint row = half_idx * 16u + (lane >> 1);
    if ((lane & 1u) == 0u && row < pc.N) {
        if (pc.softcap > 0.0) {
            acc = pc.softcap * tanh(acc * pc.inv_softcap);
        }
        BufF32W(pc.y_va).v[row] = acc;
    }
}
)GLSL";

// Wave 56 Bit 0 (0x01): Direct-Reg ZERO-SRAM-K-Loop f32matmad8x8 NVFP4 LM Head + Softcap + Vocab Truncation (M=2..8)
//   - Exact agx_w55_nvfp4_wo_m28_mma_f16 direct-reg MMA pattern, ZERO shared memory, ZERO barriers!
//   - Grid: (ceil(N/64), 1, 1), Local: (128, 1, 1) (4 SGs x 16 rows = 64 rows/WG)
[[maybe_unused]] static const char * k_glsl_w56_nvfp4_lm_softcap_m28_mma_f16 = R"GLSL(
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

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

    BufF32W yb = BufF32W(pc.y_va);
    const uint r0 = half_idx * 16u + fm;
    const uint r1 = r0 + 8u;
    if (fn < pc.M) {
        float v0 = acc0[0];
        float v1 = acc1[0];
        if (pc.softcap > 0.0) {
            v0 = pc.softcap * tanh(v0 * pc.inv_softcap);
            v1 = pc.softcap * tanh(v1 * pc.inv_softcap);
        }
        if (r0 < pc.N) yb.v[fn * pc.y_stride + r0] = v0;
        if (r1 < pc.N) yb.v[fn * pc.y_stride + r1] = v1;
    }
    if (fn + 1u < pc.M) {
        float v0 = acc0[1];
        float v1 = acc1[1];
        if (pc.softcap > 0.0) {
            v0 = pc.softcap * tanh(v0 * pc.inv_softcap);
            v1 = pc.softcap * tanh(v1 * pc.inv_softcap);
        }
        if (r0 < pc.N) yb.v[(fn + 1u) * pc.y_stride + r0] = v0;
        if (r1 < pc.N) yb.v[(fn + 1u) * pc.y_stride + r1] = v1;
    }
}
)GLSL";

// Wave 46 (Bit 3b): Full-block lane8 Q8_0_8BLK LM Head + Softcap (128T = 4 SGs = 16 rows/WG, 0 SRAM, 0 barriers, <=36 GPR32, ActSG=32)
// Halves WGs (12,568 vs 25,136), halves d16 loads/unpacks/FP32 FMAs, uses uvec4 X loads + ping-pong prefetch + pointer increment.
[[maybe_unused]] static const char * k_glsl_w46_q8_lm_softcap_m1_f16 = R"GLSL(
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer BufU16R  { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer BufU4R   { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint     N;
    uint     K;
    float    softcap;
    float    inv_softcap;
} pc;

void q8_dot4_first(uint w, f16vec2 x02, f16vec2 x13, out f16vec2 dp) {
    const uint u = w ^ 0x80808080u;
    dp = (unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0))) * x02;
    dp = fma(unpackFloat2x16(((u >> 8) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x13, dp);
}

void q8_dot4_fma(uint w, f16vec2 x02, f16vec2 x13, inout f16vec2 dp) {
    const uint u = w ^ 0x80808080u;
    dp = fma(unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x02, dp);
    dp = fma(unpackFloat2x16(((u >> 8) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0)), x13, dp);
}

void main() {
    const uint lane  = gl_SubgroupInvocationID; // 0..31
    const uint sg_id = gl_SubgroupID;           // 0..3
    const uint row   = (gl_WorkGroupID.x * 4u + sg_id) * 4u + (lane >> 3u);
    if (row >= pc.N) return;

    const uint n_chunks = pc.K >> 8u;
    if (n_chunks == 0u) return;

    const uint     lane8    = lane & 7u;
    const uint64_t row_base = pc.w_va + uint64_t(row) * uint64_t(n_chunks) * 272ul;
    uint64_t       qs_va    = row_base + 16ul + uint64_t(lane8) * 32ul;
    uint64_t       d_va     = row_base + uint64_t(lane8) * 2ul;
    BufU4R         x_buf8   = BufU4R(pc.x_va);

    float acc = 0.0;
    uint  xb8 = lane8 * 4u;

    uvec4    qv0 = BufU4R(qs_va).v[0];
    uint16_t d16 = BufU16R(d_va).v[0];
    [[dont_unroll]] for (uint c = 0u; c + 1u < n_chunks; ++c) {
        const uvec4 qv1 = BufU4R(qs_va + 16ul).v[0];

        f16vec2 dp0;
        {
            const uvec4   xp = x_buf8.v[xb8 + 0u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_first(qv0.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp0);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv0.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp0);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 1u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_fma(qv0.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp0);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv0.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp0);
        }

        qs_va += 272ul;
        d_va  += 272ul;
        const uvec4    qv0_n = BufU4R(qs_va).v[0];
        const uint16_t d16_n = BufU16R(d_va).v[0];

        f16vec2 dp1;
        {
            const uvec4   xp = x_buf8.v[xb8 + 2u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_first(qv1.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp1);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv1.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp1);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 3u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_fma(qv1.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp1);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv1.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp1);
        }
        xb8 += 32u;

        const float d = float(unpackFloat2x16(uint(d16)).x) * 128.0;
        acc = fma(float(dp0.x + dp0.y) + float(dp1.x + dp1.y), d, acc);
        qv0 = qv0_n;
        d16 = d16_n;
    }
    {
        const uvec4 qv1 = BufU4R(qs_va + 16ul).v[0];
        f16vec2 dp0;
        {
            const uvec4   xp = x_buf8.v[xb8 + 0u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_first(qv0.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp0);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv0.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp0);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 1u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_fma(qv0.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp0);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv0.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp0);
        }
        f16vec2 dp1;
        {
            const uvec4   xp = x_buf8.v[xb8 + 2u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_first(qv1.x, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp1);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv1.y, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp1);
        }
        {
            const uvec4   xp = x_buf8.v[xb8 + 3u];
            const f16vec2 a0 = unpackFloat2x16(xp.x), a1 = unpackFloat2x16(xp.y);
            q8_dot4_fma(qv1.z, f16vec2(a0.x, a1.x), f16vec2(a0.y, a1.y), dp1);
            const f16vec2 a2 = unpackFloat2x16(xp.z), a3 = unpackFloat2x16(xp.w);
            q8_dot4_fma(qv1.w, f16vec2(a2.x, a3.x), f16vec2(a2.y, a3.y), dp1);
        }
        const float d = float(unpackFloat2x16(uint(d16)).x) * 128.0;
        acc = fma(float(dp0.x + dp0.y) + float(dp1.x + dp1.y), d, acc);
    }

    acc += subgroupShuffleXor(acc, 1u);
    acc += subgroupShuffleXor(acc, 2u);
    acc += subgroupShuffleXor(acc, 4u);
    if (lane8 == 0u) {
        if (pc.softcap > 0.0) {
            acc = pc.softcap * tanh(acc * pc.inv_softcap);
        }
        BufF32W(pc.y_va).v[row] = acc;
    }
}
)GLSL";

// Wave 15: 1-Dispatch Lock-Free Last-WG Greedy Argmax (-bs backend sampling for Plain 1x & Batch 2x/4x/8x!)
// Supports optional per-row sparse logit_bias (e.g. --ignore-eos EOG -INF biases) without mutating result_output!
// Grid: (40, n_out, 1), Local: (256, 1, 1). Self-resets per-row counter so it is 100% idempotent across steps.
[[maybe_unused]] static const char * k_glsl_w15_greedy_argmax = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32 { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer BufF32               { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer BufI32               { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufF32   { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufI32   { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufU32   { uint  v[]; };

struct GreedyWriteEntry {
    uint64_t dst_va;
    uint     row;
    uint     is_val;
};

struct GreedyRowBias {
    uint64_t vals_va;
    uint64_t idxs_va;
    uint     n_bias;
    uint     pad0;
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer WriteListBuf {
    GreedyWriteEntry e[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer RowBiasBuf {
    GreedyRowBias r[];
};

layout(push_constant) uniform PushArgs {
    uint64_t logits_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint64_t done_cnt_va;
    uint64_t writes_va;
    uint64_t row_bias_va;
    uint     n_vocab;
    uint     n_out;
    uint     n_splits;
    uint     n_writes;
} pc;

shared float sh_v[8];
shared int   sh_i[8];
shared uint  sh_is_last;
shared int   sh_b_idx[64];
shared float sh_b_val[64];

void main() {
    const uint wg  = gl_WorkGroupID.x;
    const uint row = gl_WorkGroupID.y;
    if (wg >= pc.n_splits || row >= pc.n_out) return;

    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;

    uint n_bias = 0u;
    if (pc.row_bias_va != 0ul) {
        RowBiasBuf rb = RowBiasBuf(pc.row_bias_va);
        n_bias = min(rb.r[row].n_bias, 64u);
        if (n_bias != 0u) {
            if (tid < n_bias) {
                sh_b_idx[tid] = ConstBufI32(rb.r[row].idxs_va).v[tid];
                sh_b_val[tid] = ConstBufF32(rb.r[row].vals_va).v[tid];
            }
            barrier();
        }
    }

    const uint  V       = pc.n_vocab;
    const uint  chunk   = (V + pc.n_splits - 1u) / pc.n_splits;
    const uint  beg     = wg * chunk;
    const uint  end     = min(V, beg + chunk);
    const float neg_inf = uintBitsToFloat(0xFF800000u);

    const uint64_t row_va = pc.logits_va + uint64_t(row) * uint64_t(V) * 4ul;
    ConstBufF32 lb = ConstBufF32(row_va);

    float bv = neg_inf;
    int   bi = 0x7FFFFFFF;
    bool  has_v = false;
    for (uint i = beg + tid; i < end; i += 256u) {
        float val = lb.v[i];
        if (n_bias != 0u) {
            float b_add = 0.0;
            for (uint b = 0u; b < n_bias; ++b) {
                if (int(i) == sh_b_idx[b]) b_add = sh_b_val[b];
            }
            val += b_add;
        }
        if (!has_v || val > bv || (val == bv && int(i) < bi)) {
            bv = val;
            bi = int(i);
            has_v = true;
        }
    }

    float sg_max = subgroupMax(bv);
    int   sg_idx = subgroupMin((has_v && bv == sg_max) ? bi : 0x7FFFFFFF);
    if (ln == 0u) {
        sh_v[sg] = (sg_idx == 0x7FFFFFFF) ? neg_inf : sg_max;
        sh_i[sg] = sg_idx;
    }
    barrier();

    if (sg == 0u) {
        float v = (ln < 8u) ? sh_v[ln] : neg_inf;
        int   i = (ln < 8u) ? sh_i[ln] : 0x7FFFFFFF;
        float wm = subgroupMax(v);
        int   wi = subgroupMin((i != 0x7FFFFFFF && v == wm) ? i : 0x7FFFFFFF);
        if (ln == 0u) {
            CohBufF32(pc.part_val_va).v[row * 64u + wg] = (wi == 0x7FFFFFFF) ? neg_inf : wm;
            CohBufI32(pc.part_idx_va).v[row * 64u + wg] = wi;
            memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                          gl_SemanticsRelease | gl_SemanticsMakeAvailable);
            const uint cnt_off = row * 32u;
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
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    if (sg == 0u) {
        float fv = neg_inf;
        int   fi = 0x7FFFFFFF;
        for (uint s = ln; s < pc.n_splits; s += 32u) {
            float pv = CohBufF32(pc.part_val_va).v[row * 64u + s];
            int   pi = CohBufI32(pc.part_idx_va).v[row * 64u + s];
            if (pi != 0x7FFFFFFF && (fi == 0x7FFFFFFF || pv > fv || (pv == fv && pi < fi))) {
                fv = pv;
                fi = pi;
            }
        }
        float gm = subgroupMax(fv);
        int   gi = subgroupMin((fi != 0x7FFFFFFF && fv == gm) ? fi : 0x7FFFFFFF);
        if (ln == 0u) {
            if (gi == 0x7FFFFFFF) {
                gi = 0;
                gm = lb.v[0];
                if (n_bias != 0u) {
                    float b_add = 0.0;
                    for (uint b = 0u; b < n_bias; ++b) {
                        if (0 == sh_b_idx[b]) b_add = sh_b_val[b];
                    }
                    gm += b_add;
                }
            }
            WriteListBuf wl = WriteListBuf(pc.writes_va);
            for (uint w = 0u; w < pc.n_writes; ++w) {
                if (wl.e[w].row == row) {
                    if (wl.e[w].is_val != 0u) {
                        BufF32(wl.e[w].dst_va).v[0] = gm;
                    } else {
                        BufI32(wl.e[w].dst_va).v[0] = gi;
                    }
                }
            }
        }
    }
}
)GLSL";

