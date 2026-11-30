#include "agx-inkling2.h"
#include "agx-inkling2-w17-hm3.h"
#include "agx-inkling2-w17-hm4.h"
#include "agx-dspark-shaders.h"
#include "agx-graph-exec.h"
#include "agx-gemm.h"
#include "agx-kv-hybrid.h"
#include "agx-moe.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Wave 14: process-lifetime cached lookups for existing AGX env flags (eliminates ~10 getenv scans/round)
static bool agx_env_nonzero(const char * name) {
    const char * v = std::getenv(name);
    return (v && v[0] && v[0] != '0');
}
static bool agx_flag_mk_debug()      { static const bool v = agx_env_nonzero("GGML_AGX_MK_DEBUG");       return v; }
static bool agx_flag_stats()         { static const bool v = agx_env_nonzero("GGML_AGX_STATS");          return v; }
static bool agx_flag_no_megakernel() { static const bool v = agx_env_nonzero("GGML_AGX_NO_MEGAKERNEL");  return v; }
static bool agx_flag_no_repack()     { static const bool v = (std::getenv("GGML_AGX_NO_REPACK") != nullptr); return v; }
static uint32_t agx_w51_dspark_mask() {
    static const uint32_t v = []() -> uint32_t {
        const char * s = std::getenv("GGML_AGX_W51_DSPARK");
        if (!s || !s[0]) return 0x03u;
        return static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
    }();
    return v;
}
static uint32_t agx_w58_q8_mask() {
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

static const char * k_glsl_embd_rmsnorm = R"GLSL(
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

static const char * k_glsl_rmsnorm_f32 = R"GLSL(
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

static const char * k_glsl_copy_f32 = R"GLSL(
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

static const char * k_glsl_w4_gather_f32 = R"GLSL(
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
static const char * k_glsl_w12_qkv_prep = R"GLSL(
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
static const char * k_glsl_w43_qkv_prep_m1 = R"GLSL(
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
static const char * k_glsl_w12_swa_rel_mask = R"GLSL(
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

shared float sh_r[24][32];  // 3,072 B
shared float sh_sink[24];   //    96 B -> 3,168 B total

void load_rel_bias_vec(uint64_t b_va, uint wt, uint n_rel, out vec4 w[8]) {
    [[unroll]] for (uint g = 0u; g < 8u; ++g) w[g] = vec4(0.0);
    if (wt == 2u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            uvec4 p = bb.v[p_i];
            w[p_i * 2u + 0u] = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
            w[p_i * 2u + 1u] = vec4(
                uintBitsToFloat((p.z & 0xFFFFu) << 16u),
                uintBitsToFloat(p.z & 0xFFFF0000u),
                uintBitsToFloat((p.w & 0xFFFFu) << 16u),
                uintBitsToFloat(p.w & 0xFFFF0000u));
        }
        if ((n_rel & 7u) != 0u) {
            for (uint k = n8 * 8u; k < n_rel; ++k) {
                w[k >> 2u][k & 3u] = uintBitsToFloat(uint(ConstBufU16(b_va).v[k]) << 16u);
            }
        }
    } else if (wt == 1u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            uvec4 p = bb.v[p_i];
            w[p_i * 2u + 0u] = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
            w[p_i * 2u + 1u] = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
        }
        if ((n_rel & 7u) != 0u) {
            for (uint k = n8 * 8u; k < n_rel; ++k) {
                w[k >> 2u][k & 3u] = unpackHalf2x16(uint(ConstBufU16(b_va).v[k])).x;
            }
        }
    } else if (wt == 0u) {
        const uint n4 = n_rel >> 2u;
        ConstBufVec4 bb = ConstBufVec4(b_va);
        for (uint g = 0u; g < n4; ++g) w[g] = bb.v[g];
        if ((n_rel & 3u) != 0u) {
            for (uint k = n4 * 4u; k < n_rel; ++k) w[k >> 2u][k & 3u] = ConstBufF32(b_va).v[k];
        }
    } else if (wt == 4u) {
        float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint g = 0u; g < 8u; ++g) {
            if (g * 4u < n_rel) {
                uint pk = ConstBufU32(b_va + 16ul).v[g];
                w[g] = vec4(
                    float(bitfieldExtract(int(pk),  0, 8)),
                    float(bitfieldExtract(int(pk),  8, 8)),
                    float(bitfieldExtract(int(pk), 16, 8)),
                    float(bitfieldExtract(int(pk), 24, 8))) * ds;
            }
        }
    } else {
        float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint k = 0u; k < n_rel; ++k) {
            w[k >> 2u][k & 3u] = float(ConstBufI8(b_va + 2ul).v[k]) * ds;
        }
    }
}

void main() {
    const uint tid   = gl_LocalInvocationID.x; // 0..127
    const uint sg    = tid >> 5u;              // 0..3
    const uint ln    = tid & 31u;              // 0..31
    const uint tok   = gl_WorkGroupID.y;
    const uint n_tok = Q_FLD(n_tokens);
    if (tok >= n_tok) return;

    const uint  flags    = Q_FLD(flags);
    const bool  is_full  = (flags & QKV_FLAG_IS_FULL_ATTN) != 0u;
    const uint  n_rel    = min(Q_FLD(n_rel), 32u);
    const float rel_clip = Q_FLD(rel_clip);
    const float log_mult = is_full
        ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok]) + 1.0) * Q_FLD(inv_log_floor))))
        : 1.0;

    const uint64_t r_raw_va = Q_FLD(r_raw_va);
    const uint64_t r_clip_va= Q_FLD(r_clip_va);
    const uint     r_str    = Q_FLD(r_raw_stride_f32);
    for (uint h = sg; h < 24u; h += 4u) {
        float rv = 0.0;
        if (ln < n_rel) {
            const uint ch = h * n_rel + ln;
            rv = ConstBufF32(r_raw_va).v[tok * r_str + ch] * ConstBufF32(r_clip_va).v[ch];
        }
        float sc = (rel_clip / max(sqrt(subgroupAdd(rv * rv)), rel_clip)) * log_mult;
        sh_r[h][ln] = rv * sc;
    }
    if (tid < 24u) {
        sh_sink[tid] = ConstBufF32(Q_FLD(sinks_va)).v[tok * Q_FLD(sinks_stride_f32) + tid];
    }
    barrier();

    const uint j    = gl_WorkGroupID.x * 128u + tid;
    const uint n_kv = Q_FLD(n_kv);
    if (j >= n_kv) return;

    const bool     bmask_f16    = (flags & QKV_FLAG_BASE_MASK_F16) != 0u;
    const uint64_t bmask_row_va = Q_FLD(base_mask_va) + uint64_t(tok) * uint64_t(Q_FLD(bmask_nb1_B));
    const float    bm           = bmask_f16 ? float(ConstBufF16(bmask_row_va).v[j]) : ConstBufF32(bmask_row_va).v[j];

    const uint     mask_stride  = Q_FLD(n_kv_mask_stride);
    const uint64_t dst_tok0_va  = Q_FLD(kq_mask_out_va) + uint64_t(tok * mask_stride) * 2ul;
    const uint64_t head_step_B  = uint64_t(n_tok * mask_stride) * 2ul;

    if (!(bm > -1.0e20)) {
        const float16_t bmh = float16_t(bm);
        for (uint h = 0u; h < 24u; ++h) {
            BufF16(dst_tok0_va + uint64_t(h) * head_step_B).v[j] = bmh;
        }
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
        vec4 w[8];
        const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(d_idx) * uint64_t(Q_FLD(bias_nb1_B));
        load_rel_bias_vec(b_va, Q_FLD(bias_wtype), n_rel, w);
        const uint n4_eff = (n_rel + 3u) >> 2u;
        for (uint h = 0u; h < 24u; ++h) {
            float acc = 0.0;
            for (uint g = 0u; g < n4_eff; ++g) {
                const uint k = g << 2u;
                acc += dot(w[g], vec4(sh_r[h][k], sh_r[h][k + 1u], sh_r[h][k + 2u], sh_r[h][k + 3u]));
            }
            BufF16(dst_tok0_va + uint64_t(h) * head_step_B).v[j] = float16_t((acc - sh_sink[h]) + bm);
        }
    } else {
        for (uint h = 0u; h < 24u; ++h) {
            BufF16(dst_tok0_va + uint64_t(h) * head_step_B).v[j] = float16_t((-sh_sink[h]) + bm);
        }
    }
}
#undef Q_FLD
)GLSL";

// Wave 43: 24-Head-Parallel M=1 SWA RelBias + Mask (Grid: (ceil(n_kv/128), 1, 24), 128T)
// Eliminates the 1-WG 1-core bottleneck at d0 (n_kv=128) where w12 ran 24 heads serially on 1 core (1.27ms)!
// 132 B SRAM (vs 3,168 B), zero vec4 w[8] 32-GPR array -> GPR32 <= 28, 32 ActSGs, 24x parallel!
static const char * k_glsl_w43_swa_rel_mask_m1 = R"GLSL(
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
static const char * k_glsl_w12_rel_bias_table_m = R"GLSL(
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

shared float sh_r[2][24][32]; // 6,144 B (<= 8 KB: 4 WGs/core!)

void main() {
    const uint tid   = gl_LocalInvocationID.x;
    const uint sg    = tid >> 5u;
    const uint ln    = tid & 31u;
    const uint n_tok = Q_FLD(n_tokens);
    const uint tok0  = gl_WorkGroupID.y * 2u;
    if (tok0 >= n_tok) return;
    const bool has_t1 = (tok0 + 1u < n_tok);

    const uint     n_rel     = min(Q_FLD(n_rel), 32u);
    const bool     is_full   = (Q_FLD(flags) & QKV_FLAG_IS_FULL_ATTN) != 0u;
    const float    rel_clip  = Q_FLD(rel_clip);
    const uint64_t r_raw_va  = Q_FLD(r_raw_va);
    const uint64_t r_clip_va = Q_FLD(r_clip_va);
    const uint     r_str     = Q_FLD(r_raw_stride_f32);

    const float lm0 = is_full
        ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok0]) + 1.0) * Q_FLD(inv_log_floor))))
        : 1.0;
    const float lm1 = (is_full && has_t1)
        ? (1.0 + Q_FLD(log_scale_alpha) * log(max(1.0, (float(ConstBufI32(Q_FLD(inp_pos_va)).v[tok0 + 1u]) + 1.0) * Q_FLD(inv_log_floor))))
        : 1.0;

    for (uint h = sg; h < 24u; h += 4u) {
        float rc = (ln < n_rel) ? ConstBufF32(r_clip_va).v[h * n_rel + ln] : 0.0;
        float rv0 = (ln < n_rel) ? (ConstBufF32(r_raw_va).v[tok0 * r_str + h * n_rel + ln] * rc) : 0.0;
        float sc0 = (rel_clip / max(sqrt(subgroupAdd(rv0 * rv0)), rel_clip)) * lm0;
        sh_r[0][h][ln] = rv0 * sc0;
        if (has_t1) {
            float rv1 = (ln < n_rel) ? (ConstBufF32(r_raw_va).v[(tok0 + 1u) * r_str + h * n_rel + ln] * rc) : 0.0;
            float sc1 = (rel_clip / max(sqrt(subgroupAdd(rv1 * rv1)), rel_clip)) * lm1;
            sh_r[1][h][ln] = rv1 * sc1;
        }
    }
    if (gl_WorkGroupID.x == 0u && tid < 24u && pc.sinks_dst_va != 0ul) {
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

    vec4 w[8];
    [[unroll]] for (uint g = 0u; g < 8u; ++g) w[g] = vec4(0.0);
    const uint64_t b_va = Q_FLD(rel_bias_va) + uint64_t(e) * uint64_t(Q_FLD(bias_nb1_B));
    const uint     wt   = Q_FLD(bias_wtype);
    if (wt == 2u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            uvec4 p = bb.v[p_i];
            w[p_i * 2u + 0u] = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
            w[p_i * 2u + 1u] = vec4(
                uintBitsToFloat((p.z & 0xFFFFu) << 16u),
                uintBitsToFloat(p.z & 0xFFFF0000u),
                uintBitsToFloat((p.w & 0xFFFFu) << 16u),
                uintBitsToFloat(p.w & 0xFFFF0000u));
        }
        if ((n_rel & 7u) != 0u) {
            for (uint k = n8 * 8u; k < n_rel; ++k) {
                w[k >> 2u][k & 3u] = uintBitsToFloat(uint(ConstBufU16(b_va).v[k]) << 16u);
            }
        }
    } else if (wt == 1u) {
        const uint n8 = n_rel >> 3u;
        ConstBufUvec4 bb = ConstBufUvec4(b_va);
        for (uint p_i = 0u; p_i < n8; ++p_i) {
            uvec4 p = bb.v[p_i];
            w[p_i * 2u + 0u] = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
            w[p_i * 2u + 1u] = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
        }
        if ((n_rel & 7u) != 0u) {
            for (uint k = n8 * 8u; k < n_rel; ++k) {
                w[k >> 2u][k & 3u] = unpackHalf2x16(uint(ConstBufU16(b_va).v[k])).x;
            }
        }
    } else if (wt == 0u) {
        const uint n4 = n_rel >> 2u;
        ConstBufVec4 bb = ConstBufVec4(b_va);
        for (uint g = 0u; g < n4; ++g) w[g] = bb.v[g];
        if ((n_rel & 3u) != 0u) {
            for (uint k = n4 * 4u; k < n_rel; ++k) w[k >> 2u][k & 3u] = ConstBufF32(b_va).v[k];
        }
    } else if (wt == 4u) {
        float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint g = 0u; g < 8u; ++g) {
            if (g * 4u < n_rel) {
                uint pk = ConstBufU32(b_va + 16ul).v[g];
                w[g] = vec4(
                    float(bitfieldExtract(int(pk),  0, 8)),
                    float(bitfieldExtract(int(pk),  8, 8)),
                    float(bitfieldExtract(int(pk), 16, 8)),
                    float(bitfieldExtract(int(pk), 24, 8))) * ds;
            }
        }
    } else {
        float ds = unpackHalf2x16(uint(ConstBufU16(b_va).v[0])).x;
        for (uint k = 0u; k < n_rel; ++k) {
            w[k >> 2u][k & 3u] = float(ConstBufI8(b_va + 2ul).v[k]) * ds;
        }
    }

    BufF32 ob = BufF32(pc.dst_va);
    const uint n4_eff  = (n_rel + 3u) >> 2u;
    const uint base_t0 = tok0 * 24u * pc.eff_rows + e;
    const uint base_t1 = (tok0 + 1u) * 24u * pc.eff_rows + e;
    for (uint h = 0u; h < 24u; ++h) {
        float a0 = 0.0;
        float a1 = 0.0;
        for (uint g = 0u; g < n4_eff; ++g) {
            const uint k = g << 2u;
            a0 += dot(w[g], vec4(sh_r[0][h][k], sh_r[0][h][k + 1u], sh_r[0][h][k + 2u], sh_r[0][h][k + 3u]));
            if (has_t1) {
                a1 += dot(w[g], vec4(sh_r[1][h][k], sh_r[1][h][k + 1u], sh_r[1][h][k + 2u], sh_r[1][h][k + 3u]));
            }
        }
        ob.v[base_t0 + h * pc.eff_rows] = a0;
        if (has_t1) {
            ob.v[base_t1 + h * pc.eff_rows] = a1;
        }
    }
}
#undef Q_FLD
)GLSL";


// Wave 45: 24-Head-Parallel M=1 Full-Attn Banded RelBias Table (Grid: (ceil(eff_rows/128), 1, 24), 128T)
// Replaces serial 24-head w12_rel_bias_table_m (6.1 KB SRAM, vec4 w[8] 32-GPR, 29.4 us/call at d1024!)
// with 24x parallel 128 B vec4-LDS sh_r4[8] -> GPR32 <= 28, ActSG=32!
static const char * k_glsl_w45_rel_bias_table_m1 = R"GLSL(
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


struct w12_rel_table_m_push {
    uint64_t desc_va;
    uint64_t dst_va;
    uint64_t sinks_dst_va;
    uint32_t eff_rows;
    uint32_t pad0;
};
static_assert(sizeof(w12_rel_table_m_push) == 32, "w12_rel_table_m_push must be 32B");

static const char * k_glsl_w4_fill_f32 = R"GLSL(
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

struct w4_fill_f32_push {
    uint64_t dst_va;
    uint32_t n_elems;
    float    val;
};

static const char * k_glsl_w4_scatter_rows_f32 = R"GLSL(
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
static const char * k_glsl_w39_nvfp4_wo_m1_f16 = R"GLSL(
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
static const char * k_glsl_w44_nvfp4_wo_288x64_m1_f16 = R"GLSL(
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

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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
    const uint row_base = gl_WorkGroupID.x * 8u;
    if (row_base >= pc.N) return;

    const uint nb_k      = pc.K >> 6;
    const uint k_lane    = lane >> 3;
    const uint row_in_sg = (lane >> 1) & 3u;
    const uint kh        = lane & 1u;
    const uint st_row    = row_base >> 5;
    const uint row_in_st = (row_base & 31u) + sg_id * 4u + row_in_sg;
    const uint l_idx     = row_in_st * 2u + kh;

    uint64_t st_va = pc.w_va + uint64_t(st_row * nb_k + k_lane) * 1152ul;
    uint     c8    = k_lane * 8u + kh * 4u;
    BufU4R   x_buf8 = BufU4R(pc.x_va);

    float acc = 0.0;
    [[dont_unroll]] for (uint tk = k_lane; tk < nb_k; tk += 4u) {
        const uint16_t dp = BufNvfp4ST(st_va).st[0].d[l_idx];
        const uvec4    qs = BufNvfp4ST(st_va).st[0].qs[l_idx];
        st_va += 4608ul;
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
        c8 += 32u;
    }

    acc += subgroupShuffleXor(acc, 1u);
    acc += subgroupShuffleXor(acc, 8u);
    acc += subgroupShuffleXor(acc, 16u);
    if (k_lane == 0u && kh == 0u) {
        const uint row = row_base + sg_id * 4u + row_in_sg;
        if (row < pc.N) {
            BufF32W(pc.y_va).v[row] = acc;
        }
    }
}
)GLSL";

// Wave 44: 288-WG x 128T (4 SGs/WG = 1,152 SGs = 28.8 SGs/core, 2 rows/SG, 8 K-tiles/step)
// ZERO SRAM (0 B), ZERO barriers (barr=0), GPR32 <= 32 (ActSG=32), 0:0 spills
static const char * k_glsl_w44_nvfp4_wo_288x128_m1_f16 = R"GLSL(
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
    const uint row_base = gl_WorkGroupID.x * 8u;
    if (row_base >= pc.N) return;

    const uint nb_k      = pc.K >> 6;
    const uint k_lane    = lane >> 2;
    const uint row_in_sg = (lane >> 1) & 1u;
    const uint kh        = lane & 1u;
    const uint st_row    = row_base >> 5;
    const uint row_in_st = (row_base & 31u) + sg_id * 2u + row_in_sg;
    const uint l_idx     = row_in_st * 2u + kh;

    uint64_t st_va = pc.w_va + uint64_t(st_row * nb_k + k_lane) * 1152ul;
    uint     c8    = k_lane * 8u + kh * 4u;
    BufU4R   x_buf8 = BufU4R(pc.x_va);

    float acc = 0.0;
    [[dont_unroll]] for (uint tk = k_lane; tk < nb_k; tk += 8u) {
        const uint16_t dp = BufNvfp4ST(st_va).st[0].d[l_idx];
        const uvec4    qs = BufNvfp4ST(st_va).st[0].qs[l_idx];
        st_va += 9216ul;
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
        c8 += 64u;
    }

    acc += subgroupShuffleXor(acc, 1u);
    acc += subgroupShuffleXor(acc, 4u);
    acc += subgroupShuffleXor(acc, 8u);
    acc += subgroupShuffleXor(acc, 16u);
    if (k_lane == 0u && kh == 0u) {
        const uint row = row_base + sg_id * 2u + row_in_sg;
        if (row < pc.N) {
            BufF32W(pc.y_va).v[row] = acc;
        }
    }
}
)GLSL";

// Wave 44: 144-WG x 256T (8 SGs/WG = 1,152 SGs = 28.8 SGs/core, ActSG=32, 0:0 spills)
// Interleaved +9216B running-pointer K-streaming (exact w39 DRAM pattern) + [[dont_unroll]] + 16-lane coalesced store
static const char * k_glsl_w44_nvfp4_wo_144x256_m1_f16 = R"GLSL(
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

    uint64_t st_va = pc.w_va + uint64_t(st_b + sg_id) * 1152ul;
    uint     c8    = sg_id * 8u + kh_c8;
    BufU4R   x_buf8 = BufU4R(pc.x_va);

    float acc = 0.0;
    [[dont_unroll]] for (uint tk = sg_id; tk < nb_k; tk += 8u) {
        const uint16_t dp = BufNvfp4ST(st_va).st[0].d[l_idx];
        const uvec4    qs = BufNvfp4ST(st_va).st[0].qs[l_idx];
        st_va += 9216ul;
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
        c8 += 64u;
    }

    acc += subgroupShuffleXor(acc, 1u);
    if ((lane & 1u) == 0u) {
        sh_red[sg_id][lane >> 1] = acc;
    }
    barrier();

    if (sg_id == 0u && lane < 16u) {
        const uint row = half_idx * 16u + lane;
        if (row < pc.N) {
            float tot = ((sh_red[0][lane] + sh_red[1][lane]) + (sh_red[2][lane] + sh_red[3][lane]))
                      + ((sh_red[4][lane] + sh_red[5][lane]) + (sh_red[6][lane] + sh_red[7][lane]));
            BufF32W(pc.y_va).v[row] = tot;
        }
    }
}
)GLSL";

// Wave 39: 128T (4 SGs/WG = 64 rows/WG, 0 SRAM, 0 barriers, <= 28 GPR32 -> 32 SGs/core!)
// Direct-FP16 NVFP4_32x16 LM Head + Fused Softcap + Vocab Truncation (-1 dispatch, -1 STRONG_USC, -512KB DRAM)
static const char * k_glsl_w39_nvfp4_lm_softcap_m1_f16 = R"GLSL(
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

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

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

    const uint nb_k   = pc.K >> 6;
    const uint st_b   = (half_idx >> 1) * nb_k;
    const uint l_idx  = (half_idx & 1u) * 32u + lane;
    uint       c8     = (lane & 1u) * 4u;

    BufNvfp4ST st_buf = BufNvfp4ST(pc.w_va);
    BufU4R     x_buf8 = BufU4R(pc.x_va);

    float acc = 0.0;
    for (uint tk = 0u; tk < nb_k; ++tk) {
        const uint16_t dp = st_buf.st[st_b + tk].d[l_idx];
        const uvec4    qs = st_buf.st[st_b + tk].qs[l_idx];
        float16_t d0 = dot_e2m1_u4(qs.x, x_buf8.v[c8 + 0u]);
        d0 += dot_e2m1_u4(qs.y, x_buf8.v[c8 + 1u]);
        acc = fma(float(d0), ue4m3_f32(uint(dp) & 0xFFu), acc);
        float16_t d1 = dot_e2m1_u4(qs.z, x_buf8.v[c8 + 2u]);
        d1 += dot_e2m1_u4(qs.w, x_buf8.v[c8 + 3u]);
        acc = fma(float(d1), ue4m3_f32(uint(dp) >> 8), acc);
        c8 += 8u;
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

// Wave 46 (Bit 3a): Prefetched Pointer-Increment NVFP4_32x16 LM Head + Softcap (128T = 64 rows/WG, 0 SRAM, 0 barriers)
static const char * k_glsl_w46_nvfp4_lm_softcap_m1_f16 = R"GLSL(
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
static const char * k_glsl_w56_nvfp4_lm_softcap_m28_mma_f16 = R"GLSL(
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
static const char * k_glsl_w46_q8_lm_softcap_m1_f16 = R"GLSL(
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
static const char * k_glsl_w15_greedy_argmax = R"GLSL(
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
    const agx_kernel * k_w4_stage_post_ffn           = nullptr;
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
    const agx_kernel * k_w12_swa_rel_mask            = nullptr;
    const agx_kernel * k_w43_swa_rel_mask_m1         = nullptr;
    const agx_kernel * k_w12_rel_bias_table_m        = nullptr;
    const agx_kernel * k_w45_rel_bias_table_m1       = nullptr;
    const agx_kernel * k_w50_rel_bias_table_m28      = nullptr;
    const agx_kernel * k_w50_swa_rel_mask_m28        = nullptr;
    const agx_kernel * k_w50_nvfp4_wo_m58_mma_f16    = nullptr;
    const agx_kernel * k_w52_nvfp4_wo_m4_f16         = nullptr;
    const agx_kernel * k_w52_nvfp4_wo_m8_f16         = nullptr;
    const agx_kernel * k_w55_nvfp4_wo_m28_mma_f16    = nullptr;
    const agx_kernel * k_w56_nvfp4_lm_softcap_m28_mma_f16 = nullptr;
    const agx_kernel * k_w56_dspark_lm_nvfp4_m58_mma_f16  = nullptr;
    const agx_kernel * k_w58_q8_wo_m1_f16                 = nullptr;
    const agx_kernel * k_w58_q8_wo_m28_mma_f16            = nullptr;
    const agx_kernel * k_w58_q8_lm_softcap_m28_mma_f16    = nullptr;
    const agx_kernel * k_w58_dspark_lm_q8_m28_mma_f16     = nullptr;
    const agx_kernel * k_w50_nvfp4_lm_softcap_m28_mma_f16 = nullptr;
    const agx_kernel * k_w15_greedy_argmax           = nullptr;
    const agx_kernel * k_w39_nvfp4_wo_m1_f16         = nullptr;
    const agx_kernel * k_w44_nvfp4_wo_288x64_m1_f16  = nullptr;
    const agx_kernel * k_w44_nvfp4_wo_288x128_m1_f16 = nullptr;
    const agx_kernel * k_w44_nvfp4_wo_144x256_m1_f16 = nullptr;
    const agx_kernel * k_w39_nvfp4_lm_softcap_m1_f16  = nullptr;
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
    const agx_kernel * k_w5_hybrid_qkv_flash[2]      = {};
    const agx_kernel * k_w5_hybrid_post_attn_rtr[2]  = {};
    const agx_kernel * k_w5_hybrid_post_ffn_ctrl     = nullptr;
    const agx_kernel * k_w5_hybrid_post_attn_rtr_m[2][3] = {}; // [has_loop][0:M<=4, 1:M==5, 2:M=6..8]
    const agx_kernel * k_w5_hybrid_post_ffn_ctrl_m[2]    = {}; // [0:M!=5, 1:M==5]
    const agx_kernel * k_w5_hybrid_post_ffn_nl_m         = nullptr;
    const agx_kernel * k_w15d_batch_fa[2]                = {}; // [kv_q8]: HYBRID_MODE=5 lock-free split-K GQA=3 multi-stream FA
    bool               w5_hybrid_tried[2]            = {};
    bool               w5_hybrid_ok[2]               = {};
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

void agx_inkling2_fill_default_hparams(agx_inkling2_hparams * hp) {
    if (!hp) return;
    *hp = agx_inkling2_hparams{};
    for (uint32_t i = 0; i < AGX_INKLING2_MAX_SLOTS; ++i) {
        hp->is_swa[i] = true;
    }
    // Physical layers 5, 11, 17, 23 are full-attention; looped slots 29, 35, 41, 47 mirror 11, 17
    const uint32_t full_slots[] = { 5, 11, 17, 23, 29, 35, 41, 47 };
    for (uint32_t s : full_slots) {
        if (s < AGX_INKLING2_MAX_SLOTS) {
            hp->is_swa[s] = false;
        }
    }
}

uint32_t agx_inkling2_tensor_wtype(const struct ggml_tensor * t, uint32_t * out_row_bytes) {
    if (!t) {
        if (out_row_bytes) *out_row_bytes = 0;
        return AGX_WTYPE_F32;
    }
    if (agx_tensor_is_repacked(t) && t->type == GGML_TYPE_Q8_0) {
        const uint32_t n_chunks = (uint32_t) ((t->ne[0] + AGX_Q8_0_CHUNK_K - 1) / AGX_Q8_0_CHUNK_K);
        if (out_row_bytes) *out_row_bytes = n_chunks * AGX_Q8_0_CHUNK_BYTES;
        return AGX_WTYPE_Q8_0_8BLK;
    }
    if (out_row_bytes) *out_row_bytes = (uint32_t) t->nb[1];
    switch (t->type) {
        case GGML_TYPE_F32:  return AGX_WTYPE_F32;
        case GGML_TYPE_F16:  return AGX_WTYPE_F16;
        case GGML_TYPE_BF16: return AGX_WTYPE_BF16;
        case GGML_TYPE_Q8_0: return AGX_WTYPE_Q8_0_RAW;
        default:             return AGX_WTYPE_F32;
    }
}

static bool compile_inkling2_kernels(agx_inkling2_engine * eng) {
    agx_compiler * comp = eng->ctx->compiler;
    if (!comp) return false;

    auto compile_mode = [&](const char * name, const char * file, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) {
            opts.defines.emplace_back(def);
        }
        return agx_compiler_compile_file(comp, name, file, opts);
    };

    eng->k_prep_conv_clip    = compile_mode("agx_prep_conv_clip",    "fused_loop_prep_qkv_conv.comp", "PREP_MODE=1");
    eng->k_softcap_trunc     = compile_mode("agx_softcap_trunc",     "fused_softcap_argmax.comp",     "SOFTCAP_MODE=0");
    eng->k_softcap_argmax_s1 = compile_mode("agx_softcap_argmax_s1", "fused_softcap_argmax.comp",     "SOFTCAP_MODE=1");
    eng->k_softcap_argmax_s2 = compile_mode("agx_softcap_argmax_s2", "fused_softcap_argmax.comp",     "SOFTCAP_MODE=2");

    agx_compile_opts util_opts;
    util_opts.is_hot_kernel     = true;
    util_opts.strict_zero_spill = true;
    eng->k_embd_rmsnorm = agx_compiler_compile_glsl(comp, "agx_inkling2_embd_rmsnorm", k_glsl_embd_rmsnorm, util_opts);
    eng->k_rmsnorm_f32  = agx_compiler_compile_glsl(comp, "agx_inkling2_rmsnorm_f32",  k_glsl_rmsnorm_f32,  util_opts);
    eng->k_copy_f32     = agx_compiler_compile_glsl(comp, "agx_inkling2_copy_f32",     k_glsl_copy_f32,     util_opts);

    return eng->k_prep_conv_clip &&
           eng->k_softcap_trunc && eng->k_softcap_argmax_s1 && eng->k_softcap_argmax_s2 &&
           eng->k_embd_rmsnorm && eng->k_rmsnorm_f32 && eng->k_copy_f32;
}

agx_inkling2_engine * agx_inkling2_engine_create(agx_backend_context *       ctx,
                                                 const agx_inkling2_hparams & hp,
                                                 uint32_t                    max_batch_tokens) {
    if (!ctx || !ctx->drm || !ctx->compiler) return nullptr;

    auto * eng = new agx_inkling2_engine();
    eng->ctx        = ctx;
    eng->hp         = hp;
    eng->max_tokens = std::max<uint32_t>(1u, max_batch_tokens);

    if (!compile_inkling2_kernels(eng)) {
        AGX_LOG_ERROR("agx_inkling2_engine_create: kernel compilation failed");
        delete eng;
        return nullptr;
    }

    const size_t M      = std::max<size_t>(eng->max_tokens, AGX_SLC_ARENA_MAX_M);
    const size_t part_B = agx_align_up(M * 64u * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t tok_B  = agx_align_up(M * sizeof(int32_t), AGX_CACHE_LINE_BYTES);
    const size_t cnt_B     = M * AGX_CACHE_LINE_BYTES;
    const size_t hm_sync_B = 256u * AGX_CACHE_LINE_BYTES; // Wave 38B/41/52: 32 KB SLC sync (M<=8 per-tok counters + partials)
    const size_t o_part_val   = 0u;
    const size_t o_part_idx   = o_part_val + part_B;
    const size_t o_greedy_tok = o_part_idx + part_B;
    const size_t o_argmax_cnt = o_greedy_tok + tok_B;
    const size_t o_hm_sync    = o_argmax_cnt + cnt_B;
    const size_t total_B      = o_hm_sync + hm_sync_B;

    eng->slc_bo = agx_bo_alloc(ctx->drm, total_B,
                               AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                               "inkling2-argmax-scratch");
    if (!eng->slc_bo) {
        AGX_LOG_ERROR("agx_inkling2_engine_create: failed to allocate %zu B SLC scratch BO", total_B);
        delete eng;
        return nullptr;
    }

    const uint64_t base_va = eng->slc_bo->gpu_va;
    eng->va_part_val       = base_va + o_part_val;
    eng->va_part_idx       = base_va + o_part_idx;
    eng->va_greedy_tok     = base_va + o_greedy_tok;
    eng->va_argmax_cnt     = base_va + o_argmax_cnt;
    eng->va_hm_sync        = base_va + o_hm_sync;
    return eng;
}

void agx_inkling2_engine_destroy(agx_inkling2_engine * eng) {
    if (!eng) return;
    if (eng->ctx && eng->ctx->drm) {
        for (uint32_t i = 0; i < AGX_INKLING2_MAX_PHYS_LAYERS; ++i) {
            if (eng->w4_model.layers[i].valid) {
                agx_repack_coalesced_free(eng->ctx->drm, &eng->w4_model.layers[i].w_attn_in);
                eng->w4_model.layers[i].valid = false;
            }
        }
        if (eng->w4_model.ctrl_bf16_bo) {
            agx_bo_free(eng->ctx->drm, eng->w4_model.ctrl_bf16_bo);
            eng->w4_model.ctrl_bf16_bo    = nullptr;
            eng->w4_model.ctrl_bf16_valid = false;
        }
        if (eng->dspark_bound.w2_q4_bo) {
            agx_bo_free(eng->ctx->drm, eng->dspark_bound.w2_q4_bo);
        }
        for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
            if (eng->dspark_bound.w_qkv_bo[i]) {
                agx_bo_free(eng->ctx->drm, eng->dspark_bound.w_qkv_bo[i]);
            }
            if (eng->dspark_bound.w_kv_ctx_bo[i]) {
                agx_bo_free(eng->ctx->drm, eng->dspark_bound.w_kv_ctx_bo[i]);
            }
        }
        if (eng->dspark_scratch_bo) agx_bo_free(eng->ctx->drm, eng->dspark_scratch_bo);
        if (eng->batch_fa_bo)       agx_bo_free(eng->ctx->drm, eng->batch_fa_bo);
        if (eng->prof_args_bo)      agx_bo_free(eng->ctx->drm, eng->prof_args_bo);
        if (eng->slc_bo)            agx_bo_free(eng->ctx->drm, eng->slc_bo);
    }
    delete eng;
}

// ============================================================================
// Direct Pillar 3 Fused Kernel Dispatchers
// ============================================================================

bool agx_inkling2_dispatch_conv_clip_fwht(agx_inkling2_engine *           eng,
                                          agx_cdm_stream *                stream,
                                          const agx_conv_clip_fwht_push & args,
                                          agx_barrier_mode                post_barrier) {
    if (!eng || !stream || args.n_head == 0) return false;
    const uint32_t gx = (args.n_head + 3u) / 4u;
    return agx_cdm_dispatch(stream, eng->k_prep_conv_clip, gx, args.n_seq_tokens, args.n_seqs,
                            &args, sizeof(args), post_barrier);
}

bool agx_inkling2_dispatch_softcap_argmax(agx_inkling2_engine * eng,
                                          agx_cdm_stream *      stream,
                                          uint64_t              src_va,
                                          uint64_t              dst_logits_va,
                                          uint64_t              out_token_va,
                                          uint32_t              n_vocab_unpadded,
                                          uint32_t              src_stride_f32,
                                          uint32_t              n_tokens,
                                          float                 softcap,
                                          bool                  compute_argmax,
                                          agx_barrier_mode      post_barrier) {
    if (!eng || !stream || n_vocab_unpadded == 0 || n_tokens == 0) return false;

    agx_softcap_argmax_push pc{};
    pc.src_va           = src_va;
    pc.dst_logits_va    = dst_logits_va;
    pc.partial_val_va   = eng->va_part_val;
    pc.partial_idx_va   = eng->va_part_idx;
    pc.out_token_va     = out_token_va ? out_token_va : eng->va_greedy_tok;
    pc.n_vocab_unpadded = n_vocab_unpadded;
    pc.src_stride_f32   = src_stride_f32;
    pc.dst_stride_f32   = n_vocab_unpadded;
    pc.n_tokens         = n_tokens;
    pc.n_splits         = 40u; // 40 GPU cores on M4 Max
    pc.flags            = dst_logits_va ? AGX_SOFTCAP_FLAG_WRITE_LOGITS : 0u;
    pc.softcap          = softcap;
    pc.inv_softcap      = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    if (!compute_argmax) {
        const uint32_t gx = (n_vocab_unpadded + 255u) / 256u;
        return agx_cdm_dispatch(stream, eng->k_softcap_trunc, gx, n_tokens, 1, &pc, sizeof(pc), post_barrier);
    }

    if (!agx_cdm_dispatch(stream, eng->k_softcap_argmax_s1, pc.n_splits, n_tokens, 1,
                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }
    return agx_cdm_dispatch(stream, eng->k_softcap_argmax_s2, n_tokens, 1, 1,
                            &pc, sizeof(pc), post_barrier);
}

// ============================================================================
// Helper: Dispatch Dense Weight Projection via Pillar 2 (`agx-gemm`)
// ============================================================================

static bool dispatch_dense_mm(agx_backend_context *      ctx,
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

bool agx_inkling2_precompile_w4(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler) return false;
    if (eng->w4_compiled) return true;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_file = [&](const char * name, const char * file, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_file(comp, name, file, opts);
    };
    auto compile_file_defs = [&](const char * name, const char * file,
                                 std::initializer_list<const char *> defs) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        for (const char * d : defs) {
            if (d && d[0]) opts.defines.emplace_back(d);
        }
        return agx_compiler_compile_file(comp, name, file, opts);
    };
    auto compile_inline = [&](const char * name, const char * glsl) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        return agx_compiler_compile_glsl(comp, name, glsl, opts);
    };

    eng->k_w4_stage_post_ffn  = compile_file("agx_w4_stage_post_ffn",  "agx_inkling2_stage_prep.comp", "STAGE_MODE=1");
    eng->k_w4_dspark_gru      = compile_file("agx_w4_dspark_gru",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=3");
    eng->k_w4_dspark_w2       = compile_file("agx_w15_dspark_w2",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=1");
    eng->k_w4_dspark_merge    = compile_file("agx_w4_dspark_merge",    "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=2");
    eng->k_w7_dspark_joint_gru= compile_file("agx_w15_dspark_joint_gru","agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=4");
    eng->k_w7_dspark_inp_block= compile_file("agx_w14_dspark_inp_block","agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=5");
    eng->k_w7_dspark_qkv_rope = compile_file("agx_w7_dspark_qkv_rope", "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=6");
    eng->k_w7_dspark_post_op  = compile_file("agx_w7_dspark_post_op",  "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=7");
    eng->k_w12_dspark_gate_up_f16     = compile_file_defs("agx_w15_dspark_gate_up_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=4" });
    eng->k_w14_dspark_gate_up_m5_f16  = compile_file_defs("agx_w15_dspark_gate_up_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=5" });
    eng->k_w12_dspark_gate_up_m8_f16  = compile_file_defs("agx_w15_dspark_gate_up_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                          { "DSPARK_FUSED_MODE=8", "BATCH_CAP=8" });
    eng->k_w14_dspark_gemv_res_norm_m4 = compile_file_defs("agx_w15_dspark_gemv_res_norm_m4", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=4" });
    eng->k_w14_dspark_gemv_res_norm_m5 = compile_file_defs("agx_w15_dspark_gemv_res_norm_m5", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=5" });
    eng->k_w14_dspark_gemv_res_norm_m8 = compile_file_defs("agx_w40_dspark_gemv_res_norm_m8", "agx_inkling2_dspark_mtp.comp",
                                                           { "DSPARK_FUSED_MODE=15", "BATCH_CAP=8" });
    eng->k_w14_dspark_qkv_rope_fused_m4 = compile_file_defs("agx_w15_dspark_qkv_rope_fused_m4", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=4" });
    eng->k_w14_dspark_qkv_rope_fused_m5 = compile_file_defs("agx_w15_dspark_qkv_rope_fused_m5", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=5" });
    eng->k_w14_dspark_qkv_rope_fused_m8 = compile_file_defs("agx_w40_dspark_qkv_rope_fused_m8", "agx_inkling2_dspark_mtp.comp",
                                                            { "DSPARK_FUSED_MODE=16", "BATCH_CAP=8" });
    eng->k_w8_dspark_prep            = compile_file("agx_w8_dspark_prep",            "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=9");
    eng->k_w8_dspark_inject_mix      = compile_file("agx_w8_dspark_inject_mix",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=10");
    eng->k_w11_dspark_inject_mix_fused = compile_file("agx_w11_dspark_inject_mix_fused", "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=14");
    eng->k_w8_dspark_inject_kv       = compile_file("agx_w11_dspark_inject_kv",      "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=11");
    eng->k_w9_q8_gemv_m1_f16         = compile_file_defs("agx_w35_q8_gemv_m1_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=1" });
    eng->k_w9_q8_gemv_m3_f16         = compile_file_defs("agx_w34_q8_gemv_m3_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=3" });
    eng->k_w9_q8_gemv_m4_f16         = compile_file_defs("agx_w15_q8_gemv_m4_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=4" });
    eng->k_w9_q8_gemv_m5_f16         = compile_file_defs("agx_w15_q8_gemv_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=5" });
    eng->k_w9_q8_gemv_m6_f16         = compile_file_defs("agx_w40_q8_gemv_m6_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=6" });
    eng->k_w9_q8_gemv_m7_f16         = compile_file_defs("agx_w40_q8_gemv_m7_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=7" });
    eng->k_w9_q8_gemv_m8_f16         = compile_file_defs("agx_w15_q8_gemv_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=8" });
    eng->k_w12_q8_lm_softcap_m1_f16  = compile_file_defs("agx_w35_q8_lm_softcap_m1_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=1", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m3_f16  = compile_file_defs("agx_w37_q8_lm_softcap_m3_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=3", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m4_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m4_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=4", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m5_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m5_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=5", "SOFTCAP_EPILOGUE=1" });
    eng->k_w12_q8_lm_softcap_m8_f16  = compile_file_defs("agx_w15_q8_lm_softcap_m8_f16", "agx_inkling2_dspark_mtp.comp",
                                                         { "DSPARK_FUSED_MODE=12", "BATCH_CAP=8", "SOFTCAP_EPILOGUE=1" });
    eng->k_w9_dspark_w2_q4           = compile_file("agx_w15_dspark_w2_q4",          "agx_inkling2_dspark_mtp.comp", "DSPARK_FUSED_MODE=13");
    eng->k_w4_gather_f32             = compile_inline("agx_w4_gather_f32",           k_glsl_w4_gather_f32);
    eng->k_w4_fill_f32               = compile_inline("agx_w4_fill_f32",             k_glsl_w4_fill_f32);
    eng->k_w4_scatter_rows_f32       = compile_inline("agx_w4_scatter_rows_f32",     k_glsl_w4_scatter_rows_f32);
    eng->k_w12_qkv_prep              = compile_inline("agx_w15_qkv_prep",            k_glsl_w12_qkv_prep);
    eng->k_w43_qkv_prep_m1           = compile_inline("agx_w43_qkv_prep_m1",         k_glsl_w43_qkv_prep_m1);
    {
        agx_compile_opts o_q4;
        o_q4.is_hot_kernel     = true;
        o_q4.strict_zero_spill = true;
        o_q4.defines.emplace_back("N_SG=4");
        eng->k_w52_qkv_prep_m4 = agx_compiler_compile_glsl(
            comp, "agx_w52_qkv_prep_m4", k_agx_w52_qkv_prep_m28_glsl, o_q4);

        agx_compile_opts o_q8;
        o_q8.is_hot_kernel     = true;
        o_q8.strict_zero_spill = true;
        o_q8.defines.emplace_back("N_SG=8");
        eng->k_w52_qkv_prep_m8 = agx_compiler_compile_glsl(
            comp, "agx_w52_qkv_prep_m8", k_agx_w52_qkv_prep_m28_glsl, o_q8);
    }
    eng->k_w12_swa_rel_mask          = compile_inline("agx_w15_swa_rel_mask",        k_glsl_w12_swa_rel_mask);
    eng->k_w43_swa_rel_mask_m1       = compile_inline("agx_w43_swa_rel_mask_m1",     k_glsl_w43_swa_rel_mask_m1);
    eng->k_w12_rel_bias_table_m      = compile_inline("agx_w12_rel_bias_table_m",    k_glsl_w12_rel_bias_table_m);
    eng->k_w45_rel_bias_table_m1     = compile_inline("agx_w45_rel_bias_table_m1",   k_glsl_w45_rel_bias_table_m1);
    eng->k_w50_rel_bias_table_m28    = compile_inline("agx_w50_rel_bias_table_m28",  k_agx_w50_rel_bias_table_m28_glsl);
    eng->k_w50_swa_rel_mask_m28      = compile_inline("agx_w50_swa_rel_mask_m28",    k_agx_w50_swa_rel_mask_m28_glsl);
    {
        agx_compile_opts o_wo;
        o_wo.is_hot_kernel     = true;
        o_wo.strict_zero_spill = true;
        o_wo.defines.emplace_back("WG_N=32");
        o_wo.defines.emplace_back("SOFTCAP_EPILOGUE=0");
        eng->k_w50_nvfp4_wo_m58_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w50_nvfp4_wo_m58_mma_f16", k_agx_w50_nvfp4_m8_mma_f16_glsl, o_wo);

        agx_compile_opts o_w52_wo4;
        o_w52_wo4.is_hot_kernel     = true;
        o_w52_wo4.strict_zero_spill = true;
        o_w52_wo4.defines.emplace_back("BATCH_M=4");
        eng->k_w52_nvfp4_wo_m4_f16 = agx_compiler_compile_glsl(
            comp, "agx_w52_nvfp4_wo_m4_f16", k_agx_w52_nvfp4_wo_m28_f16_glsl, o_w52_wo4);

        agx_compile_opts o_w52_wo8;
        o_w52_wo8.is_hot_kernel     = true;
        o_w52_wo8.strict_zero_spill = true;
        o_w52_wo8.defines.emplace_back("BATCH_M=8");
        eng->k_w52_nvfp4_wo_m8_f16 = agx_compiler_compile_glsl(
            comp, "agx_w52_nvfp4_wo_m8_f16", k_agx_w52_nvfp4_wo_m28_f16_glsl, o_w52_wo8);

        agx_compile_opts o_w55_mma;
        o_w55_mma.is_hot_kernel     = true;
        o_w55_mma.strict_zero_spill = true;
        eng->k_w55_nvfp4_wo_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w55_nvfp4_wo_m28_mma_f16", k_agx_w55_nvfp4_wo_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w56_nvfp4_lm_softcap_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w56_nvfp4_lm_softcap_m28_mma_f16", k_glsl_w56_nvfp4_lm_softcap_m28_mma_f16, o_w55_mma);
        eng->k_w56_dspark_lm_nvfp4_m58_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w56_dspark_lm_nvfp4_m58_mma_f16", k_glsl_w56_dspark_lm_nvfp4_m58_mma_f16, o_w55_mma);
        eng->k_w58_q8_wo_m1_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_wo_m1_f16", k_agx_w58_q8_wo_m1_f16_glsl, o_w55_mma);
        eng->k_w58_q8_wo_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_wo_m28_mma_f16", k_agx_w58_q8_wo_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w58_q8_lm_softcap_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_q8_lm_softcap_m28_mma_f16", k_agx_w58_q8_lm_softcap_m28_mma_f16_glsl, o_w55_mma);
        eng->k_w58_dspark_lm_q8_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w58_dspark_lm_q8_m28_mma_f16", k_glsl_w58_dspark_lm_q8_m28_mma_f16, o_w55_mma);

        agx_compile_opts o_lm;
        o_lm.is_hot_kernel     = true;
        o_lm.strict_zero_spill = true;
        o_lm.defines.emplace_back("WG_N=64");
        o_lm.defines.emplace_back("SOFTCAP_EPILOGUE=1");
        eng->k_w50_nvfp4_lm_softcap_m28_mma_f16 = agx_compiler_compile_glsl(
            comp, "agx_w50_nvfp4_lm_softcap_m28_mma_f16", k_agx_w50_nvfp4_m8_mma_f16_glsl, o_lm);
    }
    eng->k_w15_greedy_argmax         = compile_inline("agx_w15b_greedy_argmax",      k_glsl_w15_greedy_argmax);
    eng->k_w39_nvfp4_wo_m1_f16       = compile_inline("agx_w39_nvfp4_wo_m1_f16",     k_glsl_w39_nvfp4_wo_m1_f16);
    eng->k_w44_nvfp4_wo_288x64_m1_f16  = compile_inline("agx_w44_nvfp4_wo_288x64_m1_f16",  k_glsl_w44_nvfp4_wo_288x64_m1_f16);
    eng->k_w44_nvfp4_wo_288x128_m1_f16 = compile_inline("agx_w44_nvfp4_wo_288x128_m1_f16", k_glsl_w44_nvfp4_wo_288x128_m1_f16);
    eng->k_w44_nvfp4_wo_144x256_m1_f16 = compile_inline("agx_w44_nvfp4_wo_144x256_m1_f16", k_glsl_w44_nvfp4_wo_144x256_m1_f16);
    eng->k_w39_nvfp4_lm_softcap_m1_f16  = compile_inline("agx_w39_nvfp4_lm_softcap_m1_f16",  k_glsl_w39_nvfp4_lm_softcap_m1_f16);
    eng->k_w46_nvfp4_lm_softcap_m1_f16  = compile_inline("agx_w46_nvfp4_lm_softcap_m1_f16",  k_glsl_w46_nvfp4_lm_softcap_m1_f16);
    eng->k_w46_q8_lm_softcap_m1_f16     = compile_inline("agx_w46_q8_lm_softcap_m1_f16",     k_glsl_w46_q8_lm_softcap_m1_f16);

    eng->w4_compiled = eng->k_w4_stage_post_ffn &&
                       eng->k_w4_dspark_gru && eng->k_w4_dspark_w2 && eng->k_w4_dspark_merge &&
                       eng->k_w7_dspark_joint_gru && eng->k_w7_dspark_inp_block &&
                       eng->k_w7_dspark_qkv_rope && eng->k_w7_dspark_post_op &&
                       eng->k_w12_dspark_gate_up_f16 && eng->k_w14_dspark_gate_up_m5_f16 &&
                       eng->k_w12_dspark_gate_up_m8_f16 &&
                       eng->k_w14_dspark_gemv_res_norm_m4 && eng->k_w14_dspark_gemv_res_norm_m5 &&
                       eng->k_w14_dspark_qkv_rope_fused_m4 && eng->k_w14_dspark_qkv_rope_fused_m5 &&
                       eng->k_w8_dspark_prep && eng->k_w8_dspark_inject_mix &&
                       eng->k_w11_dspark_inject_mix_fused && eng->k_w8_dspark_inject_kv &&
                       eng->k_w9_q8_gemv_m4_f16 && eng->k_w9_q8_gemv_m5_f16 && eng->k_w9_q8_gemv_m8_f16 &&
                       eng->k_w12_q8_lm_softcap_m4_f16 && eng->k_w12_q8_lm_softcap_m5_f16 && eng->k_w12_q8_lm_softcap_m8_f16 &&
                       eng->k_w9_dspark_w2_q4 &&
                       eng->k_w4_gather_f32 && eng->k_w4_fill_f32 && eng->k_w4_scatter_rows_f32 &&
                       eng->k_w12_qkv_prep && eng->k_w12_swa_rel_mask && eng->k_w12_rel_bias_table_m &&
                       eng->k_w15_greedy_argmax;
    return eng->w4_compiled;
}

static const agx_kernel * compile_w5_hybrid_kernel(
        agx_compiler * comp, const char * name,
        int hybrid_mode, int has_loop, int kv_q8, int batch_m = 0) {
    agx_compile_opts opts;
    opts.is_hot_kernel     = true;
    opts.strict_zero_spill = true;
    opts.defines.emplace_back("HYBRID_MODE=" + std::to_string(hybrid_mode));
    opts.defines.emplace_back("HAS_LOOP="    + std::to_string(has_loop));
    opts.defines.emplace_back("KV_Q8="       + std::to_string(kv_q8));
    if (batch_m > 0) {
        opts.defines.emplace_back("BATCH_M=" + std::to_string(batch_m));
    }
    return agx_compiler_compile_file(comp, name, "agx_inkling2_hybrid_b1.comp", opts);
}

static bool ensure_w5_hybrid_kernels(agx_inkling2_engine * eng, uint32_t kv_q8) {
    if (!eng || !eng->ctx || !eng->ctx->compiler || kv_q8 > 1u) return false;
    if (eng->w5_hybrid_tried[kv_q8]) return eng->w5_hybrid_ok[kv_q8];
    eng->w5_hybrid_tried[kv_q8] = true;
    agx_compiler * comp = eng->ctx->compiler;
    const char * kv_s = kv_q8 ? "q8" : "f16";
    char nm[64];
    std::snprintf(nm, sizeof(nm), "agx_w5_hybrid_qkv_flash_%s", kv_s);
    eng->k_w5_hybrid_qkv_flash[kv_q8] = compile_w5_hybrid_kernel(comp, nm, 0, 0, (int) kv_q8);
    if (!eng->k_w5_attn_in_b1) {
        agx_compile_opts aopts;
        aopts.is_hot_kernel     = true;
        aopts.strict_zero_spill = true;
        eng->k_w5_attn_in_b1 = agx_compiler_compile_file(comp, "agx_w5_attn_in_b1", "agx_inkling2_attn_in_b1.comp", aopts);
    }
    if (!eng->k_w5_hybrid_post_attn_rtr[0]) {
        eng->k_w5_hybrid_post_attn_rtr[0] = compile_w5_hybrid_kernel(comp, "agx_w5_hybrid_post_attn_rtr_nl", 1, 0, 0);
        eng->k_w5_hybrid_post_attn_rtr[1] = compile_w5_hybrid_kernel(comp, "agx_w5_hybrid_post_attn_rtr_lp", 1, 1, 0);
        eng->k_w5_hybrid_post_ffn_ctrl    = compile_w5_hybrid_kernel(comp, "agx_w5_hybrid_post_ffn_ctrl",    2, 1, 0);
    }
    eng->w5_hybrid_ok[kv_q8] = eng->k_w5_hybrid_qkv_flash[kv_q8] &&
                               eng->k_w5_attn_in_b1 &&
                               eng->k_w5_hybrid_post_attn_rtr[0] &&
                               eng->k_w5_hybrid_post_attn_rtr[1] &&
                               eng->k_w5_hybrid_post_ffn_ctrl;
    return eng->w5_hybrid_ok[kv_q8];
}

static bool ensure_w5_hybrid_m_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler) return false;
    if (eng->w5_hybrid_m_tried) return eng->w5_hybrid_m_ok;
    eng->w5_hybrid_m_tried = true;
    agx_compiler * comp = eng->ctx->compiler;
    eng->k_w5_hybrid_post_attn_rtr_m[0][0] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_nl_m4", 3, 0, 0, 4);
    eng->k_w5_hybrid_post_attn_rtr_m[0][1] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_nl_m5", 3, 0, 0, 5);
    eng->k_w5_hybrid_post_attn_rtr_m[0][2] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_nl_m8", 3, 0, 0, 8);
    eng->k_w5_hybrid_post_attn_rtr_m[1][0] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_lp_m4", 3, 1, 0, 4);
    eng->k_w5_hybrid_post_attn_rtr_m[1][1] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_lp_m5", 3, 1, 0, 5);
    eng->k_w5_hybrid_post_attn_rtr_m[1][2] = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_attn_rtr_m_lp_m8", 3, 1, 0, 8);
    eng->k_w5_hybrid_post_ffn_ctrl_m[0]    = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_ffn_ctrl_m4",      4, 1, 0, 4);
    eng->k_w5_hybrid_post_ffn_ctrl_m[1]    = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_ffn_ctrl_m5",      4, 1, 0, 5);
    eng->k_w5_hybrid_post_ffn_nl_m         = compile_w5_hybrid_kernel(comp, "agx_w15_hybrid_post_ffn_nl_m",         4, 0, 0, 4);
    {
        auto compile_ain_m = [&](const char * name, std::initializer_list<const char *> defs) -> const agx_kernel * {
            agx_compile_opts opts;
            opts.is_hot_kernel     = true;
            opts.strict_zero_spill = true;
            for (const char * d : defs) {
                opts.defines.emplace_back(d);
            }
            return agx_compiler_compile_file(comp, name, "agx_inkling2_attn_in_b1.comp", opts);
        };
        eng->k_w9_attn_in_m1_f16  = compile_ain_m("agx_w35_attn_in_m1_f16",  { "BATCH_M=1", "USE_F16_X=1" });
        eng->k_w46_attn_in_m1_f16 = compile_ain_m("agx_w46_attn_in_m1_256t", { "BATCH_M=1", "USE_F16_X=1", "W46_WG256=1" });
        eng->k_w46_attn_in_m1_512t  = compile_ain_m("agx_w46_attn_in_m1_512t",  { "BATCH_M=1", "USE_F16_X=1", "W46_WG512=1" });
        eng->k_w48_attn_in_m1_1024t = compile_ain_m("agx_w48_attn_in_m1_1024t", { "BATCH_M=1", "USE_F16_X=1", "W48_WG1024=1" });
        eng->k_w52_attn_in_m4_f16   = compile_ain_m("agx_w52_attn_in_m4_f16",   { "BATCH_M=4", "W52_M48=1" });
        eng->k_w52_attn_in_m8_f16   = compile_ain_m("agx_w52_attn_in_m8_f16",   { "BATCH_M=8", "W52_M48=1" });
        eng->k_w9_attn_in_m3_f16 = compile_ain_m("agx_w34_attn_in_m3_f16", { "BATCH_M=3" });
        eng->k_w9_attn_in_m4_f16 = compile_ain_m("agx_w15_attn_in_m4_f16", { "BATCH_M=4" });
        eng->k_w9_attn_in_m5_f16 = compile_ain_m("agx_w15_attn_in_m5_f16", { "BATCH_M=5" });
        eng->k_w9_attn_in_m6_f16 = compile_ain_m("agx_w40_attn_in_m6_f16", { "BATCH_M=6" });
        eng->k_w9_attn_in_m7_f16 = compile_ain_m("agx_w40_attn_in_m7_f16", { "BATCH_M=7" });
        eng->k_w9_attn_in_m8_f16 = compile_ain_m("agx_w15_attn_in_m8_f16", { "BATCH_M=8" });
    }
    agx_w17_hm3_compile(comp, &eng->w17_hm3);
    agx_w17_hm4_compile(comp, &eng->w17_hm4);
    eng->w5_hybrid_m_ok = eng->k_w5_hybrid_post_attn_rtr_m[0][0] &&
                          eng->k_w5_hybrid_post_attn_rtr_m[0][1] &&
                          eng->k_w5_hybrid_post_attn_rtr_m[0][2] &&
                          eng->k_w5_hybrid_post_attn_rtr_m[1][0] &&
                          eng->k_w5_hybrid_post_attn_rtr_m[1][1] &&
                          eng->k_w5_hybrid_post_attn_rtr_m[1][2] &&
                          eng->k_w5_hybrid_post_ffn_ctrl_m[0] &&
                          eng->k_w5_hybrid_post_ffn_ctrl_m[1] &&
                          eng->k_w5_hybrid_post_ffn_nl_m &&
                          eng->k_w9_attn_in_m4_f16 &&
                          eng->k_w9_attn_in_m5_f16 &&
                          eng->k_w9_attn_in_m8_f16;
    return eng->w5_hybrid_m_ok;
}

static bool ensure_w15d_batch_fa(agx_inkling2_engine * eng, uint32_t kv_q8) {
    if (!eng || !eng->ctx || !eng->ctx->drm || !eng->ctx->compiler || kv_q8 > 1u) return false;
    if (!eng->batch_fa_bo) {
        const size_t part_B = agx_align_up(
            (size_t) AGX_SLC_ARENA_MAX_M * 24u * AGX_W15_BFA_MAX_SPLITS *
            AGX_W15_BFA_PARTIAL_STRIDE_F32 * sizeof(float),
            AGX_CACHE_LINE_BYTES);
        const size_t cnt_B  = (size_t) AGX_SLC_ARENA_MAX_M * 8u * AGX_CACHE_LINE_BYTES;
        eng->batch_fa_bo = agx_bo_alloc(eng->ctx->drm, part_B + cnt_B,
                                        AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                                        "inkling2-w15d-batch-fa");
        if (!eng->batch_fa_bo) {
            AGX_LOG_ERROR("ensure_w15d_batch_fa: failed to allocate %zu B SLC scratch BO", part_B + cnt_B);
            return false;
        }
        eng->va_batch_fa_part = eng->batch_fa_bo->gpu_va;
        eng->va_batch_fa_cnt  = eng->batch_fa_bo->gpu_va + part_B;
    }
    if (!eng->k_w15d_batch_fa[kv_q8]) {
        const char * nm = kv_q8 ? "agx_w15d_batch_fa_q8" : "agx_w15d_batch_fa_f16";
        eng->k_w15d_batch_fa[kv_q8] = compile_w5_hybrid_kernel(eng->ctx->compiler, nm, 5, 0, (int) kv_q8);
    }
    return eng->k_w15d_batch_fa[kv_q8] != nullptr;
}

static uint32_t choose_w15d_batch_fa_splits(uint32_t n_kv, uint32_t n_streams) {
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

// Static SLC arena sub-layout across `slc->extra_scratch` (2.43 MiB) & `slc->sconv_state` (3.65 MiB)
struct agx_w4_slc_layout {
    uint64_t x_q;               // slc->ctrl_scratch + 0          (73,728 B)
    uint64_t x_k;               // slc->ctrl_scratch + 73,728     (73,728 B) -> also wo_out
    uint64_t x_v;               // slc->ctrl_scratch + 147,456    (73,728 B) -> dedicated next-pass x_v (NO moe_out alias!)
    uint64_t qkv_in_0;          // slc->ctrl_scratch + 221,184    (73,728 B) -> also ffn_pre
    uint64_t router_logits;     // slc->router_topk  + 8,192      (4,096 B)

    uint64_t moe_out;           // extra + ...                    (73,728 B, strictly disjoint from x_v for M=1..8 conv!)

    uint64_t q_out;             // extra + 0                      (98,304 B)
    uint64_t qgate_compact;     // extra + 98,304                 (98,304 B)
    uint64_t r_out;             // extra + 196,608                (24,576 B)
    uint64_t qkv_in_1;          // extra + 221,184                (73,728 B)
    uint64_t qkv_in_2;          // extra + 294,912                (73,728 B)
    uint64_t k_dyn;             // extra + 368,640                (4,096 B)
    uint64_t v_dyn;             // extra + 372,736                (4,096 B)
    uint64_t fallback_qkv;      // extra + 376,832                (287,488 B)
    uint64_t dspark_state;      // extra + ...                    (16,384 B)
    uint64_t dspark_markov;     // extra + ...                    (16,384 B)
    uint64_t dspark_prev;       // extra + ...                    (4,096 B)
    uint64_t x_q_f16;           // Wave 10: FP16 mirror of x_q    (36,864 B, 18 KB @ M=4 < 32 KB L1!)
    uint64_t x_k_f16;           // Wave 10: FP16 mirror of x_k    (36,864 B)
    uint64_t x_v_f16;           // Wave 10: FP16 mirror of x_v    (36,864 B)
    uint64_t sinks_compact;     // Wave 10: packed [M, 24] sinks  (1,024 B)

    // 40-core Loop Controller & DSpark scratch inside `slc->sconv_state` (3,833,856 B, unused by MK!)
    uint64_t ctrl_cat[3];       // 3 * (8 * 4608 * 4 = 147,456 B) = 442,368 B
    uint64_t ctrl_gate[3];      // 3 * (8 *  256 * 4 =   8,192 B) =  24,576 B
    uint64_t ctrl_gain[3];      // 3 * (8 * 2304 * 4 =  73,728 B) = 221,184 B
    uint64_t ctrl_forget[3];    // 3 * (8 * 2304 * 4 =  73,728 B) = 221,184 B
    uint64_t dspark_in;         // 4 * 6144 * 4                   =  98,304 B
    uint64_t dspark_joint_out;  // 4 * 1536 * 4                   =  24,576 B
    uint64_t dspark_cand_val;   // 4 * 160 * 64 * 4               = 163,840 B
    uint64_t dspark_cand_idx;   // 4 * 160 * 64 * 4               = 163,840 B
    uint64_t kq_mask_f16;       // remainder of sconv_state       (~2.47 MiB!)
    size_t   kq_mask_f16_bytes;
};

static agx_w4_slc_layout agx_w4_partition_slc(const agx_slc_arena * slc) {
    agx_w4_slc_layout L{};
    constexpr uint64_t kEmbdB = AGX_SLC_ARENA_H_CUR_BYTES; // 73,728 B
    L.x_q           = slc->ctrl_scratch;
    L.x_k           = slc->ctrl_scratch + kEmbdB;
    L.x_v           = slc->ctrl_scratch + 2u * kEmbdB;
    L.qkv_in_0      = slc->ctrl_scratch + 3u * kEmbdB;
    L.router_logits = slc->router_topk + 8192u;

    uint64_t cur = slc->extra_scratch;
    auto take_extra = [&](size_t sz) -> uint64_t {
        uint64_t va = cur;
        cur += agx_align_up(sz, AGX_CACHE_LINE_BYTES);
        return va;
    };
    L.q_out           = take_extra(98304u);
    L.qgate_compact   = take_extra(98304u);
    L.r_out           = take_extra(24576u);
    L.qkv_in_1        = take_extra(kEmbdB);
    L.qkv_in_2        = take_extra(kEmbdB);
    L.moe_out         = take_extra(kEmbdB);
    L.k_dyn           = take_extra(4096u);
    L.v_dyn           = take_extra(4096u);
    L.fallback_qkv    = take_extra(AGX_SLC_ARENA_QKV_BUF_BYTES);
    L.dspark_state    = take_extra(16384u);
    L.dspark_markov   = take_extra(16384u);
    L.dspark_prev     = take_extra(4096u);
    L.x_q_f16         = take_extra(kEmbdB / 2u);
    L.x_k_f16         = take_extra(kEmbdB / 2u);
    L.x_v_f16         = take_extra(kEmbdB / 2u);
    L.sinks_compact   = take_extra(1024u);

    uint64_t scur = slc->sconv_state;
    auto take_sc = [&](size_t sz) -> uint64_t {
        uint64_t va = scur;
        scur += agx_align_up(sz, AGX_CACHE_LINE_BYTES);
        return va;
    };
    for (int j = 0; j < 3; ++j) L.ctrl_cat[j]    = take_sc(2u * kEmbdB);
    for (int j = 0; j < 3; ++j) L.ctrl_gate[j]   = take_sc(8192u);
    for (int j = 0; j < 3; ++j) L.ctrl_gain[j]   = take_sc(kEmbdB);
    for (int j = 0; j < 3; ++j) L.ctrl_forget[j] = take_sc(kEmbdB);
    L.dspark_in        = take_sc(98304u);
    L.dspark_joint_out = take_sc(24576u);
    L.dspark_cand_val  = take_sc(163840u);
    L.dspark_cand_idx  = take_sc(163840u);
    L.kq_mask_f16      = scur;
    const uint64_t sc_end = slc->sconv_state + AGX_SLC_ARENA_SCONV_STATE_BYTES;
    L.kq_mask_f16_bytes   = (sc_end > scur) ? (size_t) (sc_end - scur) : 0u;
    return L;
}

// Wave 5 Theorem W5.1 & AgxPersistentW5.tla C++ static_assert mirror:
// Proves every sub-slice inside agx_w4_slc_layout is 128B-aligned, pairwise disjoint,
// fits strictly inside its parent arena region, and keeps `moe_out` disjoint from `x_v` (#132).
static constexpr bool agx_w5_verify_w4_sublayout() {
    constexpr uint64_t kEmbdB = AGX_SLC_ARENA_H_CUR_BYTES; // 73,728 B
    constexpr auto a128 = [](uint64_t x) constexpr -> uint64_t {
        return ((x + AGX_CACHE_LINE_BYTES - 1ULL) / AGX_CACHE_LINE_BYTES) * AGX_CACHE_LINE_BYTES;
    };
    // 1. ctrl_scratch sub-slices (x_q, x_k, x_v, qkv_in_0)
    constexpr uint64_t c_base = AGX_SLC_ARENA_OFF_CTRL_SCRATCH;
    constexpr uint64_t x_q = c_base + 0ULL * kEmbdB;
    constexpr uint64_t x_k = c_base + 1ULL * kEmbdB;
    constexpr uint64_t x_v = c_base + 2ULL * kEmbdB;
    constexpr uint64_t q0  = c_base + 3ULL * kEmbdB;
    if ((x_q % 128u) || (x_k % 128u) || (x_v % 128u) || (q0 % 128u)) return false;
    if (q0 + kEmbdB > c_base + AGX_SLC_ARENA_CTRL_BYTES) return false;

    // 2. router_topk sub-slices (ids +0, w +4096, logits +8192)
    if ((8192u % 128u) != 0u) return false;
    if (8192u + 4096u > AGX_SLC_ARENA_ROUTER_TOPK_BYTES) return false;

    // 3. extra_scratch sub-slices (including dedicated moe_out strictly disjoint from x_v!)
    constexpr uint64_t ex_sizes[] = {
        98304u, 98304u, 24576u, kEmbdB, kEmbdB, kEmbdB /* moe_out */,
        4096u, 4096u, AGX_SLC_ARENA_QKV_BUF_BYTES, 16384u, 16384u, 4096u,
        kEmbdB / 2u, kEmbdB / 2u, kEmbdB / 2u, 1024u
    };
    uint64_t cur = AGX_SLC_ARENA_OFF_EXTRA_SCRATCH;
    uint64_t moe_out_off = 0;
    for (size_t i = 0; i < sizeof(ex_sizes) / sizeof(ex_sizes[0]); ++i) {
        if ((cur % 128u) != 0u) return false;
        if (i == 5u) moe_out_off = cur;
        cur += a128(ex_sizes[i]);
    }
    if (cur > AGX_SLC_ARENA_TOTAL_BYTES) return false;
    // Explicit #132 proof: moe_out [moe_out_off, +kEmbdB) is strictly disjoint from x_v [x_v, +kEmbdB)
    if (!(moe_out_off >= x_v + kEmbdB || x_v >= moe_out_off + kEmbdB)) return false;

    // 4. sconv_state sub-slices (ctrl_cat/gate/gain/forget + dspark + kq_mask_f16 >= 2 MiB)
    constexpr uint64_t sc_sizes[] = {
        2u * kEmbdB, 2u * kEmbdB, 2u * kEmbdB,
        8192u, 8192u, 8192u,
        kEmbdB, kEmbdB, kEmbdB,
        kEmbdB, kEmbdB, kEmbdB,
        98304u, 24576u, 163840u, 163840u
    };
    uint64_t scur = AGX_SLC_ARENA_OFF_SCONV_STATE;
    for (uint64_t sz : sc_sizes) {
        if ((scur % 128u) != 0u) return false;
        scur += a128(sz);
    }
    if ((scur % 128u) != 0u) return false;
    constexpr uint64_t sc_end = AGX_SLC_ARENA_OFF_SCONV_STATE + AGX_SLC_ARENA_SCONV_STATE_BYTES;
    if (scur >= sc_end) return false;
    if ((sc_end - scur) < 2ULL * 1024ULL * 1024ULL) return false; // >= 2 MiB for kq_mask_f16
    return true;
}
static_assert(agx_w5_verify_w4_sublayout(),
              "Wave 5 Theorem W5.1: agx_w4_slc_layout sub-slices must be 128B-aligned, disjoint, and moe_out != x_v");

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

static bool agx_dspark_dispatch_markov_head_w7(agx_inkling2_engine *             eng,
                                               agx_cdm_stream *                  stream,
                                               const agx_dspark_mtp_tensors &    w,
                                               uint64_t                          anchor_toks_va,
                                               uint64_t                          base_logits_va,
                                               uint32_t                          base_stride_f32,
                                               uint64_t                          hidden_va,
                                               uint64_t                          f_rnn_va,
                                               uint64_t                          rnn_state_va,
                                               uint64_t                          out_logits_va,
                                               uint64_t                          out_h_nextn_va,
                                               uint32_t                          n_blocks,
                                               uint32_t                          block_drafts,
                                               agx_barrier_mode                  post_barrier,
                                               const agx_w7_dspark_topk_entry *  topk_table = nullptr,
                                               uint32_t                          n_topk_rows = 0u,
                                               bool                              pre_ran_step1_gru = false,
                                               bool                              slot0_written = false,
                                               uint64_t                          w2_done_cnt_va = 0ull,
                                               agx_dspark_mk_prof_ns *           prof = nullptr) {
    if (!eng || !stream || !w.markov_w1 || !w.markov_w2 || n_blocks == 0 || n_blocks > 4 || block_drafts == 0) {
        return false;
    }
    if (!agx_inkling2_precompile_w4(eng)) {
        return false;
    }
    agx_slc_arena * slc = agx_backend_get_slc_arena(eng->ctx);
    if (!slc) return false;
    const agx_w4_slc_layout L = agx_w4_partition_slc(slc);

    auto mk_prof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!prof) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };

    const uint32_t i_beg      = w.sample_from_anchor ? 0u : 1u;
    const uint32_t base_str   = (base_stride_f32 > 0u) ? base_stride_f32 : w.n_vocab;
    const bool     has_frnn   = (w.has_f_rnn && f_rnn_va != 0ull);

    uint64_t topk_table_va = 0ull;
    const bool has_topk_tbl = (topk_table != nullptr && n_topk_rows == n_blocks * block_drafts);
    if (has_topk_tbl) {
        if (prof && prof->topk_tbl_va != 0ull) {
            topk_table_va = prof->topk_tbl_va;
        } else {
            void * tbl_cpu = nullptr;
            topk_table_va = agx_cdm_alloc_args(stream, (size_t) n_topk_rows * sizeof(agx_w7_dspark_topk_entry),
                                               16u, &tbl_cpu);
            if (!topk_table_va || !tbl_cpu) return false;
            std::memcpy(tbl_cpu, topk_table, (size_t) n_topk_rows * sizeof(agx_w7_dspark_topk_entry));
        }
    }
    auto step_has_topk = [&](uint32_t step) -> bool {
        if (!has_topk_tbl) return false;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            if (topk_table[b * block_drafts + step].ids_va != 0ull) return true;
        }
        return false;
    };
    const bool need_slot0_topk = (!w.sample_from_anchor && step_has_topk(0u));

    uint32_t w1_rb = 0, w2_rb = 0;
    const uint32_t w1_wt = agx_inkling2_tensor_wtype(w.markov_w1, &w1_rb);
    const uint32_t w2_wt = agx_inkling2_tensor_wtype(w.markov_w2, &w2_rb);
    if (!agx_gemm_init(eng->ctx)) {
        return false;
    }

    const uint32_t n_splits = 40u;  // 1 WG/core x 512T = 16 SGs/core (Top-1 Pigeonhole + 2x smaller merge!)
    const uint32_t n_cand   = std::min<uint32_t>(64u, w.n_vocab);

    uint32_t jp_rb = 0;
    const uint32_t jp_wt = w.joint_proj ? agx_inkling2_tensor_wtype(w.joint_proj, &jp_rb) : 0u;
    const bool use_fused_joint_gru =
        w.joint_proj != nullptr &&
        (w.joint_proj->type == GGML_TYPE_F32 || w.joint_proj->type == GGML_TYPE_F16 ||
         w.joint_proj->type == GGML_TYPE_BF16 || w.joint_proj->type == GGML_TYPE_Q8_0) &&
        (w.joint_proj->ne[0] % 8 == 0);
    const uint32_t n_joint = 2u * w.rank + (has_frnn ? 2u * w.n_embd : w.n_embd);

    const bool use_w9_q4_mk = (eng->dspark_bound.w2_q4_bo &&
                               eng->dspark_bound.w2_src_va == agx_tensor_gpu_va(w.markov_w2) &&
                               eng->dspark_bound.w2_n_vocab == w.n_vocab &&
                               w.rank == 256u && w.n_vocab <= 204800u &&
                               eng->k_w9_dspark_w2_q4 != nullptr);
    const bool use_w15_direct_gru = use_fused_joint_gru && (eng->k_w7_dspark_joint_gru != nullptr) &&
                                    (w.rank > 0u && w.rank <= 256u);
    const bool skip_markov_init   = pre_ran_step1_gru && slot0_written && !w.sample_from_anchor;
    const bool overlap_slot0_topk = need_slot0_topk && skip_markov_init && use_w9_q4_mk &&
                                    (n_blocks <= 2u) && (i_beg < block_drafts);
    const uint64_t slot0_cand_off = 81920ull; // disjoint upper half of 163,840 B cand_val/cand_idx (n_blocks<=2)

    if (!skip_markov_init) {
        // 1-Dispatch Fused MARKOV_INIT: anchor_toks -> prev_tok + [slot-0 logit copy] + h_nextn[0] zero + step i_beg joint_in pack!
        const bool can_pack_init = (w.joint_proj != nullptr && i_beg < block_drafts && !use_w15_direct_gru);
        agx_w7_dspark_post_op_push ipc{};
        ipc.va0 = anchor_toks_va;
        ipc.va1 = base_logits_va;
        ipc.va2 = out_logits_va;
        ipc.va3 = (rnn_state_va != 0ull) ? out_h_nextn_va : 0ull;
        ipc.va4 = L.dspark_prev;
        ipc.va5 = agx_tensor_gpu_va(w.markov_w1);
        ipc.va6 = hidden_va;
        ipc.va7 = f_rnn_va;
        ipc.va8 = L.dspark_in;
        ipc.op  = 2u; // MARKOV_INIT
        ipc.p0  = w.n_vocab;
        ipc.p1  = base_str;
        ipc.p2  = n_blocks;
        ipc.p3  = block_drafts;
        ipc.p4  = w.n_embd;
        ipc.p5  = w.rank;
        ipc.p6  = w1_wt;
        ipc.p7  = w1_rb;
        ipc.p8  = (w.sample_from_anchor ? 1u : 0u) |
                  (has_frnn ? 2u : 0u) |
                  (can_pack_init ? 4u : 0u) |
                  ((need_slot0_topk || slot0_written) ? 8u : 0u);
        const uint32_t init_wgs = (need_slot0_topk || slot0_written) ? 1u : 160u;
        const agx_barrier_mode init_bar = need_slot0_topk
            ? AGX_BARRIER_NONE
            : ((i_beg < block_drafts) ? AGX_BARRIER_STRONG_USC : post_barrier);
        if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, init_wgs, n_blocks, 1u,
                              &ipc, sizeof(ipc), init_bar)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_init_ns)) return false;
    }

    if (need_slot0_topk && !overlap_slot0_topk) {
        // Concurrent with 1-WG MARKOV_INIT: 40-WG copy slot 0 (or skip copy if slot0_written) + emit top-64, then 1-WG merge -> top_k[0]!
        agx_w4_dspark_w2_push w0{};
        w0.base_va         = slot0_written ? out_logits_va : base_logits_va;
        w0.out_logits_va   = out_logits_va;
        w0.cand_val_va     = L.dspark_cand_val;
        w0.cand_idx_va     = L.dspark_cand_idx;
        w0.rank            = w.rank;
        w0.n_vocab         = w.n_vocab;
        w0.n_blocks        = n_blocks;
        w0.block_drafts    = block_drafts;
        w0.draft_pos       = 0u;
        w0.n_splits        = n_splits;
        w0.flags           = AGX_W4_DSPARK_F_BASE_ONLY | AGX_W4_DSPARK_F_EMIT_TOP64 |
                             (slot0_written ? AGX_W15_DSPARK_F_SKIP_WRITE_OUT : 0u);
        w0.base_stride_f32 = slot0_written ? w.n_vocab : base_str;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_w2, n_splits, n_blocks, 1u,
                              &w0, sizeof(w0), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_w2_ns)) return false;
        agx_w4_dspark_merge_push m0{};
        m0.cand_val_va       = L.dspark_cand_val;
        m0.cand_idx_va       = L.dspark_cand_idx;
        m0.out_topk_table_va = topk_table_va;
        m0.n_embd            = w.n_embd;
        m0.n_blocks          = n_blocks;
        m0.block_drafts      = block_drafts;
        m0.draft_pos         = 0u;
        m0.n_splits          = n_splits;
        m0.n_cand            = n_cand;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                              &m0, sizeof(m0),
                              (i_beg < block_drafts) ? AGX_BARRIER_STRONG_USC : post_barrier)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
    }

    float w2_scale = 1.0f;
    if (w.markov_w2_s && w.markov_w2_s->data && w.markov_w2_s->type == GGML_TYPE_F32) {
        w2_scale = *static_cast<const float *>(w.markov_w2_s->data);
    }

    // Ping-pong state_va across two 4 KiB halves of L.dspark_state (16 KiB) for WAR-free direct-read Mode 4!
    // pre_ran_step1_gru wrote step i_beg's state into L.dspark_state + 4096.
    uint64_t cur_state_va = pre_ran_step1_gru ? (L.dspark_state + 4096ull) : L.dspark_state;
    bool pending_slot0_merge = false;

    const uint32_t active_hint = agx_inkling2_consume_dspark_active_drafts();
    const uint32_t eff_drafts  = (active_hint > i_beg && active_hint < block_drafts) ? active_hint : block_drafts;
    if (prof) {
        prof->eff_drafts = eff_drafts;
        prof->use_q4_mk  = use_w9_q4_mk;
    }

    for (uint32_t i = i_beg; i < eff_drafts; ++i) {
        const bool is_last   = (i + 1u == eff_drafts);
        const bool cur_topk  = step_has_topk(i);
        const bool need_draw = (rnn_state_va != 0ull || !is_last || cur_topk);

        if (pending_slot0_merge) {
            // Overlap 1-WG merge0 (AGX_BARRIER_NONE) concurrently with step i's joint_gru_direct!
            agx_w4_dspark_merge_push m0{};
            m0.cand_val_va       = L.dspark_cand_val + slot0_cand_off;
            m0.cand_idx_va       = L.dspark_cand_idx + slot0_cand_off;
            m0.out_topk_table_va = topk_table_va;
            m0.n_embd            = w.n_embd;
            m0.n_blocks          = n_blocks;
            m0.block_drafts      = block_drafts;
            m0.draft_pos         = 0u;
            m0.n_splits          = n_splits;
            m0.n_cand            = n_cand;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                                  &m0, sizeof(m0), AGX_BARRIER_NONE)) {
                return false;
            }
            if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
            pending_slot0_merge = false;
        }

        if (w.joint_proj && !(i == i_beg && pre_ran_step1_gru)) {
            if (use_w15_direct_gru) {
                // Wave 15: Zero-staging direct-read Mode 4 with ping-pong state_in_va -> state_va (0 WAR race!)
                const uint64_t next_state_va = (cur_state_va == L.dspark_state)
                    ? (L.dspark_state + 4096ull) : L.dspark_state;
                agx_w7_dspark_joint_gru_push jpc{};
                jpc.joint_in_va        = L.dspark_in;
                jpc.joint_w_va         = agx_tensor_gpu_va(w.joint_proj);
                jpc.joint_b_va         = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                jpc.state_va           = next_state_va;
                jpc.markov_out_va      = L.dspark_markov;
                jpc.n_joint            = n_joint;
                jpc.rank               = w.rank;
                jpc.n_blocks           = n_blocks;
                jpc.w_wtype            = jp_wt;
                jpc.w_row_bytes        = jp_rb;
                jpc.zero_state         = (i == i_beg) ? 1u : 0u;
                jpc.state_in_va        = cur_state_va;
                jpc.direct_w1_va       = agx_tensor_gpu_va(w.markov_w1);
                jpc.direct_prev_tok_va = L.dspark_prev;
                jpc.direct_hidden_va   = hidden_va;
                jpc.direct_f_rnn_va    = has_frnn ? f_rnn_va : 0ull;
                jpc.n_embd             = w.n_embd;
                jpc.block_drafts       = block_drafts;
                jpc.draft_pos          = i;
                jpc.w1_wtype           = w1_wt;
                jpc.w1_row_bytes       = w1_rb;
                jpc.direct_flags       = has_frnn ? 2u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, w.rank, n_blocks, 1u,
                                      &jpc, sizeof(jpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                cur_state_va = next_state_va;
            } else if (use_fused_joint_gru && eng->k_w7_dspark_joint_gru) {
                // Legacy staged Mode 4 (when rank > 256)
                agx_w7_dspark_joint_gru_push jpc{};
                jpc.joint_in_va   = L.dspark_in;
                jpc.joint_w_va    = agx_tensor_gpu_va(w.joint_proj);
                jpc.joint_b_va    = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                jpc.state_va      = L.dspark_state;
                jpc.markov_out_va = L.dspark_markov;
                jpc.n_joint       = n_joint;
                jpc.rank          = w.rank;
                jpc.n_blocks      = n_blocks;
                jpc.w_wtype       = jp_wt;
                jpc.w_row_bytes   = jp_rb;
                jpc.zero_state    = (i == i_beg) ? 1u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, w.rank, n_blocks, 1u,
                                      &jpc, sizeof(jpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                if (!dispatch_dense_mm(eng->ctx, stream, w.joint_proj, L.dspark_in, L.dspark_joint_out,
                                       n_blocks, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                agx_w4_dspark_gru_push gpc{};
                gpc.joint_out_va  = L.dspark_joint_out;
                gpc.joint_b_va    = w.joint_proj_b ? agx_tensor_gpu_va(w.joint_proj_b) : 0ull;
                gpc.state_va      = L.dspark_state;
                gpc.markov_out_va = L.dspark_markov;
                gpc.rank          = w.rank;
                gpc.n_blocks      = n_blocks;
                gpc.zero_state    = (i == i_beg) ? 1u : 0u;
                if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_gru, n_blocks, 1u, 1u,
                                      &gpc, sizeof(gpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
            if (prof) {
                ++prof->n_gru;
                if (!mk_prof_flush(prof->mk_gru_ns)) return false;
            }
        }

        if (i == i_beg && overlap_slot0_topk) {
            // Overlap slot 0 top-64 extraction (SKIP_WRITE_OUT, upper cand_val/idx half) concurrently with i==1 w2_q4!
            agx_w4_dspark_w2_push w0{};
            w0.base_va         = out_logits_va;
            w0.out_logits_va   = out_logits_va;
            w0.cand_val_va     = L.dspark_cand_val + slot0_cand_off;
            w0.cand_idx_va     = L.dspark_cand_idx + slot0_cand_off;
            w0.rank            = w.rank;
            w0.n_vocab         = w.n_vocab;
            w0.n_blocks        = n_blocks;
            w0.block_drafts    = block_drafts;
            w0.draft_pos       = 0u;
            w0.n_splits        = n_splits;
            w0.flags           = AGX_W4_DSPARK_F_BASE_ONLY | AGX_W4_DSPARK_F_EMIT_TOP64 |
                                 AGX_W15_DSPARK_F_SKIP_WRITE_OUT;
            w0.base_stride_f32 = w.n_vocab;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_w2, n_splits, n_blocks, 1u,
                                  &w0, sizeof(w0), AGX_BARRIER_NONE)) {
                return false;
            }
            if (prof && !mk_prof_flush(prof->mk_slot0_w2_ns)) return false;
            pending_slot0_merge = true;
        }

        const bool fuse_w15_merge = use_w9_q4_mk && need_draw && (w2_done_cnt_va != 0ull) &&
                                    (use_w15_direct_gru || is_last || w.joint_proj == nullptr);
        if (prof && fuse_w15_merge) prof->fuse_merge = true;

        agx_w4_dspark_w2_push wpc{};
        wpc.markov_va       = L.dspark_markov;
        wpc.w2_va           = agx_tensor_gpu_va(w.markov_w2);
        wpc.w2_wtype        = w2_wt;
        wpc.w2_row_bytes    = w2_rb;
        if (use_w9_q4_mk) {
            wpc.w2_va        = eng->dspark_bound.w2_q4_bo->gpu_va;
            wpc.w2_wtype     = AGX_W8_WTYPE_Q4_32;
            wpc.w2_row_bytes = AGX_W8_Q4_32_R256_ROW_BYTES;
        }
        const uint32_t step_splits = use_w9_q4_mk ? 160u : n_splits;
        wpc.w2_bias_va      = w.markov_w2_b ? agx_tensor_gpu_va(w.markov_w2_b) : 0ull;
        wpc.base_va         = base_logits_va;
        wpc.out_logits_va   = out_logits_va;
        wpc.cand_val_va     = L.dspark_cand_val;
        wpc.cand_idx_va     = L.dspark_cand_idx;
        wpc.rank            = w.rank;
        wpc.n_vocab         = w.n_vocab;
        wpc.n_blocks        = n_blocks;
        wpc.block_drafts    = block_drafts;
        wpc.draft_pos       = i;
        wpc.n_splits        = step_splits;
        wpc.flags           = (w.markov_w2_b ? AGX_W4_DSPARK_F_HAS_W2_BIAS : 0u) |
                              (need_draw ? AGX_W4_DSPARK_F_EMIT_TOP64 : 0u) |
                              (fuse_w15_merge ? AGX_W15_DSPARK_F_FUSED_MERGE : 0u);
        wpc.w2_scale        = w2_scale;
        wpc.softcap         = w.softcap;
        wpc.inv_softcap     = (w.softcap > 0.0f) ? (1.0f / w.softcap) : 0.0f;
        wpc.base_stride_f32 = base_str;
        if (fuse_w15_merge) {
            wpc.done_cnt_va       = w2_done_cnt_va;
            wpc.rnn_state_va      = rnn_state_va;
            wpc.prev_tok_va       = L.dspark_prev;
            wpc.out_pack_va       = out_h_nextn_va;
            wpc.out_topk_table_va = cur_topk ? topk_table_va : 0ull;
            wpc.n_embd            = w.n_embd;
            wpc.n_cand            = n_cand;
        }

        const uint32_t w51_mask = agx_w51_dspark_mask();
        const uint32_t w53_mask = agx_w53_dspark_mask();
        const agx_kernel * k_w2_w53 = (use_w9_q4_mk && ((w53_mask & 0x01u) != 0u) && (i >= 4u)) ? eng->k_w53_dspark_w2_q4 : nullptr;
        const agx_kernel * k_w2_opt = k_w2_w53 ? k_w2_w53 : ((use_w9_q4_mk && ((w51_mask & 0x02u) != 0u)) ? eng->k_w51_dspark_w2_q4 : nullptr);
        const agx_kernel * k_w2 = k_w2_opt ? k_w2_opt : (use_w9_q4_mk ? eng->k_w9_dspark_w2_q4 : eng->k_w4_dspark_w2);
        const bool last_dispatch_of_head = is_last && !pending_slot0_merge && (!need_draw || fuse_w15_merge);
        const agx_barrier_mode w2_bar = last_dispatch_of_head ? post_barrier : AGX_BARRIER_STRONG_USC;
        if (!agx_cdm_dispatch(stream, k_w2, step_splits, n_blocks, 1u,
                              &wpc, sizeof(wpc), w2_bar)) {
            return false;
        }
        if (prof) {
            ++prof->n_w2;
            if (!mk_prof_flush(prof->mk_w2_ns)) return false;
        }

        if (need_draw && !fuse_w15_merge) {
            const bool fuse_next_pack = (!is_last && w.joint_proj != nullptr && !use_w15_direct_gru);
            agx_w4_dspark_merge_push mpc{};
            mpc.cand_val_va       = L.dspark_cand_val;
            mpc.cand_idx_va       = L.dspark_cand_idx;
            mpc.rnn_state_va      = rnn_state_va;
            mpc.prev_tok_va       = L.dspark_prev;
            mpc.out_pack_va       = out_h_nextn_va;
            mpc.next_w1_va        = fuse_next_pack ? agx_tensor_gpu_va(w.markov_w1) : 0ull;
            mpc.next_hidden_va    = fuse_next_pack ? hidden_va : 0ull;
            mpc.next_f_rnn_va     = fuse_next_pack ? f_rnn_va : 0ull;
            mpc.next_state_va     = fuse_next_pack ? cur_state_va : 0ull;
            mpc.next_joint_in_va  = fuse_next_pack ? L.dspark_in : 0ull;
            mpc.out_topk_table_va = cur_topk ? topk_table_va : 0ull;
            mpc.n_embd            = w.n_embd;
            mpc.n_blocks          = n_blocks;
            mpc.block_drafts      = block_drafts;
            mpc.draft_pos         = i;
            mpc.n_splits          = step_splits;
            mpc.n_cand            = n_cand;
            mpc.has_rnn_state     = (rnn_state_va != 0ull) ? 1u : 0u;
            mpc.next_rank         = w.rank;
            mpc.next_w1_wtype     = w1_wt;
            mpc.next_w1_row_bytes = w1_rb;
            mpc.next_flags        = has_frnn ? AGX_W4_DSPARK_F_HAS_FRNN : 0u;
            const agx_barrier_mode m_bar = (is_last && !pending_slot0_merge) ? post_barrier : AGX_BARRIER_STRONG_USC;
            if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                                  &mpc, sizeof(mpc), m_bar)) {
                return false;
            }
            if (prof) {
                ++prof->n_mrg;
                if (!mk_prof_flush(prof->mk_mrg_ns)) return false;
            }
        }
    }

    if (pending_slot0_merge) {
        // Edge case: block_drafts == 2 so i == 1 was the last step
        agx_w4_dspark_merge_push m0{};
        m0.cand_val_va       = L.dspark_cand_val + slot0_cand_off;
        m0.cand_idx_va       = L.dspark_cand_idx + slot0_cand_off;
        m0.out_topk_table_va = topk_table_va;
        m0.n_embd            = w.n_embd;
        m0.n_blocks          = n_blocks;
        m0.block_drafts      = block_drafts;
        m0.draft_pos         = 0u;
        m0.n_splits          = n_splits;
        m0.n_cand            = n_cand;
        if (!agx_cdm_dispatch(stream, eng->k_w4_dspark_merge, n_blocks, 1u, 1u,
                              &m0, sizeof(m0), post_barrier)) {
            return false;
        }
        if (prof && !mk_prof_flush(prof->mk_slot0_mrg_ns)) return false;
    }
    return true;
}

bool agx_dspark_dispatch_markov_head_w4(agx_inkling2_engine *          eng,
                                        agx_cdm_stream *               stream,
                                        const agx_dspark_mtp_tensors & w,
                                        uint64_t                       anchor_toks_va,
                                        uint64_t                       base_logits_va,
                                        uint64_t                       hidden_va,
                                        uint64_t                       f_rnn_va,
                                        uint64_t                       rnn_state_va,
                                        uint64_t                       out_logits_va,
                                        uint64_t                       out_h_nextn_va,
                                        uint32_t                       n_blocks,
                                        uint32_t                       block_drafts,
                                        agx_barrier_mode               post_barrier) {
    return agx_dspark_dispatch_markov_head_w7(eng, stream, w, anchor_toks_va, base_logits_va,
                                              w.n_vocab, hidden_va, f_rnn_va, rnn_state_va,
                                              out_logits_va, out_h_nextn_va, n_blocks, block_drafts,
                                              post_barrier);
}

// ============================================================================
// Wave 4 Graph Auto-Discovery & 48-Pass Inkling-2-Mini Megakernel Execution
// ============================================================================

namespace {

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

static const struct ggml_tensor * w4_root_base(const struct ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static const struct ggml_tensor * w4_strip_views(const struct ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                 t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
        t = t->src[0];
    }
    return t;
}

static void w4_read_scale_params(const struct ggml_tensor * t, float * s, float * b) {
    std::memcpy(s, t->op_params, sizeof(float));
    std::memcpy(b, reinterpret_cast<const char *>(t->op_params) + 4, sizeof(float));
}

static bool w4_tensor_in_va_range(const struct ggml_tensor * t, uint64_t base, uint64_t size) {
    const uint64_t va = agx_tensor_gpu_va(t);
    return va != 0 && va >= base && va < base + size;
}

static bool w4_parse_blk_name(const char * name, int * out_blk, const char ** out_suffix) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return false;
    char * endp = nullptr;
    long idx = std::strtol(name + 4, &endp, 10);
    if (!endp || *endp != '.' || idx < 0 || idx >= (long) AGX_INKLING2_MAX_PHYS_LAYERS) return false;
    *out_blk = (int) idx;
    *out_suffix = endp + 1;
    return true;
}

static void w4_register_weight_tensor(const struct ggml_tensor * t, agx_inkling2_model_tensors & W) {
    if (!t || !t->name[0] || agx_tensor_gpu_va(t) == 0) return;
    const char * nm = t->name;
    if (std::strcmp(nm, "token_embd.weight") == 0)        { W.tok_embd = t; return; }
    if (std::strcmp(nm, "token_embd_norm.weight") == 0 ||
        std::strcmp(nm, "blk.0.token_embd_norm.weight") == 0) { W.tok_norm = t; return; }
    if (std::strcmp(nm, "output.weight") == 0)            { W.output = t; return; }
    if (std::strcmp(nm, "output_norm.weight") == 0)       { W.output_norm = t; return; }
    if (std::strcmp(nm, "output_res_query.weight") == 0)  { W.output_res_query = t; return; }

    int blk = -1;
    const char * sfx = nullptr;
    if (!w4_parse_blk_name(nm, &blk, &sfx)) return;

    auto & L = W.layers[blk];
    if      (std::strcmp(sfx, "attn_q.weight") == 0)          L.wq = t;
    else if (std::strcmp(sfx, "attn_k.weight") == 0)          L.wk = t;
    else if (std::strcmp(sfx, "attn_v.weight") == 0)          L.wv = t;
    else if (std::strcmp(sfx, "attn_output.weight") == 0)     L.wo = t;
    else if (std::strcmp(sfx, "attn_gate.weight") == 0)       L.wqkv_gate = t;
    else if (std::strcmp(sfx, "attn_q_clip.weight") == 0)     L.attn_q_clip = t;
    else if (std::strcmp(sfx, "attn_sink_proj.weight") == 0)  L.attn_sink_proj = t;
    else if (std::strcmp(sfx, "attn_rel.weight") == 0)        L.attn_rel = t;
    else if (std::strcmp(sfx, "attn_rel_bias.weight") == 0)   L.attn_rel_bias = t;
    else if (std::strcmp(sfx, "attn_rel_clip.weight") == 0)   L.attn_rel_clip = t;
    else if (std::strcmp(sfx, "attn_k_conv.weight") == 0)     L.attn_k_conv = t;
    else if (std::strcmp(sfx, "attn_v_conv.weight") == 0)     L.attn_v_conv = t;
    else if (std::strcmp(sfx, "attn_post_conv.weight") == 0)  L.attn_post_conv = t;
    else if (std::strcmp(sfx, "ffn_post_conv.weight") == 0)   L.ffn_post_conv = t;
    else if (std::strcmp(sfx, "attn_norm.weight") == 0)       L.attn_norm = t;
    else if (std::strcmp(sfx, "attn_q_inp_norm.weight") == 0) L.attn_q_inp_norm = t;
    else if (std::strcmp(sfx, "attn_k_inp_norm.weight") == 0) L.attn_k_inp_norm = t;
    else if (std::strcmp(sfx, "attn_v_inp_norm.weight") == 0) L.attn_v_inp_norm = t;
    else if (std::strcmp(sfx, "attn_k_conv_proj.weight") == 0) L.attn_k_conv_proj = t;
    else if (std::strcmp(sfx, "attn_v_conv_proj.weight") == 0) L.attn_v_conv_proj = t;
    else if (std::strcmp(sfx, "attn_res_query.weight") == 0)  L.attn_res_query = t;
    else if (std::strcmp(sfx, "ffn_res_query.weight") == 0)   L.ffn_res_query = t;
    else if (std::strcmp(sfx, "ffn_norm.weight") == 0)        L.ffn_norm = t;
    else if (std::strcmp(sfx, "ffn_gate_inp.weight") == 0)    L.ffn_gate_inp = t;
    else if (std::strcmp(sfx, "exp_probs_b.bias") == 0 ||
             std::strcmp(sfx, "ffn_exp_probs_b.bias") == 0)    L.ffn_exp_probs_b = t;
    else if (std::strcmp(sfx, "ffn_gate_up_exps.weight") == 0) L.ffn_gate_up_exps   = t;
    else if (std::strcmp(sfx, "ffn_down_exps.weight") == 0)    L.ffn_down_exps      = t;
    else if (std::strcmp(sfx, "ffn_gate_up_exps.scale") == 0)  L.ffn_gate_up_exps_s = t;
    else if (std::strcmp(sfx, "ffn_down_exps.scale") == 0)     L.ffn_down_exps_s    = t;
    else if (blk >= 6 && blk < 18) {
        auto & LP = W.loop_layers[blk - 6];
        if      (std::strcmp(sfx, "loop_msg_query.weight") == 0)        LP.msg_query = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_down.weight") == 0)      LP.ctrl_down[0] = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_gain.weight") == 0)      LP.ctrl_gain[0] = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_forget.weight") == 0)    LP.ctrl_forget[0] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_down.weight") == 0)      LP.ctrl_down[1] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_gain.weight") == 0)      LP.ctrl_gain[1] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_forget.weight") == 0)    LP.ctrl_forget[1] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_down.weight") == 0)      LP.ctrl_down[2] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_gain.weight") == 0)      LP.ctrl_gain[2] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_forget.weight") == 0)    LP.ctrl_forget[2] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_down.weight") == 0)    LP.ctrl_down[3] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_gain.weight") == 0)    LP.ctrl_gain[3] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_forget.weight") == 0)  LP.ctrl_forget[3] = t;
    }
}

static bool discover_inkling2_cgraph(const struct ggml_cgraph * cgraph, w4_discovered_graph & out) {
    if (!cgraph || cgraph->n_nodes < 512) return false;

    const bool   mk_dbg     = agx_flag_mk_debug();
    static int   mk_dbg_fail_prints = 0;
#define W4_MK_FAIL(...) do { \
        if (mk_dbg && mk_dbg_fail_prints < 8) { \
            ++mk_dbg_fail_prints; \
            std::fprintf(stderr, "[ggml-agx MK DISCOVER FAIL] " __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
        return false; \
    } while (0)

    agx_inkling2_fill_default_hparams(&out.hp);

    // 1. Scan leafs & nodes to harvest weights, inputs, 48 FLASH_ATTN_EXT, 48 RS GET_ROWS, and outputs
    for (int i = 0; i < cgraph->n_leafs; ++i) {
        w4_register_weight_tensor(cgraph->leafs[i], out.W);
    }

    const struct ggml_tensor * fa_nodes[48]      = {};
    int                        fa_node_idx[48]   = {};
    int                        n_fa              = 0;
    const struct ggml_tensor * rs_get_rows[48]   = {};
    int                        n_rs_gr           = 0;
    const struct ggml_tensor * l_out_nodes[48]   = {};
    const struct ggml_tensor * inp_tokens        = nullptr;
    const struct ggml_tensor * inp_pos           = nullptr;
    const struct ggml_tensor * rs_s_copy         = nullptr;
    const struct ggml_tensor * inp_out_ids       = nullptr;
    const struct ggml_tensor * tok_norm_out      = nullptr;
    const struct ggml_tensor * out_norm_out      = nullptr;
    const struct ggml_tensor * result_norm_node  = nullptr;
    const struct ggml_tensor * lm_head_node      = nullptr;
    const struct ggml_tensor * result_output     = nullptr;

    const struct ggml_tensor * rtr_div_node = nullptr;
    bool found_situ_params     = false;
    bool found_tau_params      = false;
    bool found_rtr_params      = false;
    bool found_qk_clip         = false;
    bool found_rel_clip        = false;
    bool cgraph_uses_exp_bias  = false;
    bool cgraph_uses_exp_scale = false;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) {
                w4_register_weight_tensor(n->src[s], out.W);
                if (n->src[s]->name[0]) {
                    if (std::strstr(n->src[s]->name, "exp_probs_b") != nullptr) cgraph_uses_exp_bias = true;
                    if (std::strstr(n->src[s]->name, "_exps.scale") != nullptr) cgraph_uses_exp_scale = true;
                }
            }
        }
        if (n->op == GGML_OP_ADD && n->ne[0] == 128 && n->src[0] &&
            n->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(n->src[0]) == GGML_UNARY_OP_SIGMOID) {
            cgraph_uses_exp_bias = true;
        }

        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            if (n_fa >= 48) return false; // not 48-pass Inkling-2-Mini
            fa_nodes[n_fa]    = n;
            fa_node_idx[n_fa] = i;
            ++n_fa;
        } else if (n->op == GGML_OP_GET_ROWS && n->src[0] && n->src[1]) {
            if (std::strcmp(n->src[0]->name, "token_embd.weight") == 0) {
                inp_tokens = n->src[1];
            } else if (std::strncmp(n->src[1]->name, "rs_s_copy", 9) == 0) {
                rs_s_copy = n->src[1];
                if (n_rs_gr < 48) rs_get_rows[n_rs_gr++] = n;
            } else if (std::strncmp(n->src[1]->name, "out_ids", 7) == 0 ||
                       std::strncmp(n->src[1]->name, "inp_out_ids", 11) == 0) {
                inp_out_ids = n->src[1];
            }
        } else if (n->op == GGML_OP_MUL && n->src[0] && n->src[1]) {
            if (std::strcmp(n->src[1]->name, "token_embd_norm.weight") == 0 ||
                std::strcmp(n->src[1]->name, "blk.0.token_embd_norm.weight") == 0) {
                tok_norm_out = n;
                if (n->src[0]->op == GGML_OP_RMS_NORM) {
                    std::memcpy(&out.hp.f_norm_rms_eps, n->src[0]->op_params, sizeof(float));
                }
            } else if (std::strcmp(n->src[1]->name, "output_norm.weight") == 0) {
                out_norm_out = n;
            }
        } else if (n->op == GGML_OP_MUL_MAT && n->src[0] && std::strcmp(n->src[0]->name, "output.weight") == 0) {
            lm_head_node = n;
        }

        if (n->name[0]) {
            if (std::strcmp(n->name, "result_output") == 0) {
                result_output = n;
            } else if (std::strcmp(n->name, "result_norm") == 0) {
                result_norm_node = n;
                if (!inp_out_ids && n->op == GGML_OP_GET_ROWS && n->src[1]) {
                    inp_out_ids = n->src[1];
                }
            } else if (std::strncmp(n->name, "l_out-", 6) == 0) {
                int il = std::atoi(n->name + 6);
                // Prefer the primary residual ADD node so backend_sched split-copies never clobber l_out_nodes[il]
                if (il >= 0 && il < 48 && (!l_out_nodes[il] || n->op == GGML_OP_ADD)) {
                    l_out_nodes[il] = n;
                }
            }
        }

        // Structural (+ name-independent) SiTU extraction:
        //   situ(gate, up) = MUL(MUL(SCALE(TANH(SCALE(gate, 1/beta)), beta), SIGMOID(gate)), [SCALE(TANH(SCALE(up, 1/lb)), lb)])
        if (!found_situ_params && n->op == GGML_OP_MUL && n->src[0] && n->src[1]) {
            const struct ggml_tensor * act_mul = n->src[0];
            const struct ggml_tensor * up_node = n->src[1];
            if (act_mul->op == GGML_OP_MUL && act_mul->src[0] && act_mul->src[1] &&
                act_mul->src[0]->op == GGML_OP_SCALE &&
                act_mul->src[0]->src[0] && act_mul->src[0]->src[0]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(act_mul->src[0]->src[0]) == GGML_UNARY_OP_TANH &&
                act_mul->src[1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(act_mul->src[1]) == GGML_UNARY_OP_SIGMOID) {
                float sb = 1.0f, bb = 0.0f;
                w4_read_scale_params(act_mul->src[0], &sb, &bb);
                out.hp.situ_beta = sb;
                if (up_node->op == GGML_OP_SCALE && up_node->src[0] && up_node->src[0]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(up_node->src[0]) == GGML_UNARY_OP_TANH) {
                    float slb = 1.0f, blb = 0.0f;
                    w4_read_scale_params(up_node, &slb, &blb);
                    out.hp.situ_linear_beta = slb;
                } else {
                    out.hp.situ_linear_beta = 0.0f;
                }
                found_situ_params = true;
            }
        }

        // Direct tau subgraph extraction from outer SCALE_BIAS(LOG(CLAMP(SCALE(SCALE(CPY(inp_pos))))))
        if (!found_tau_params && n->op == GGML_OP_SCALE && n->src[0] && n->src[0]->op == GGML_OP_LOG) {
            const struct ggml_tensor * lg = n->src[0];
            if (lg->src[0] && lg->src[0]->op == GGML_OP_CLAMP &&
                lg->src[0]->src[0] && lg->src[0]->src[0]->op == GGML_OP_SCALE &&
                lg->src[0]->src[0]->src[0] && lg->src[0]->src[0]->src[0]->op == GGML_OP_SCALE &&
                lg->src[0]->src[0]->src[0]->src[0] && lg->src[0]->src[0]->src[0]->src[0]->op == GGML_OP_CPY) {
                const struct ggml_tensor * pos_t = lg->src[0]->src[0]->src[0]->src[0]->src[0];
                if (pos_t && pos_t->type == GGML_TYPE_I32) {
                    inp_pos = pos_t;
                    float inv_floor = 0.0f, b0 = 0.0f;
                    w4_read_scale_params(lg->src[0]->src[0], &inv_floor, &b0);
                    if (inv_floor > 0.0f) {
                        out.hp.n_log_scale_floor = (uint32_t) std::llround(1.0 / (double) inv_floor);
                    }
                    float alpha = 0.0f, one = 0.0f;
                    w4_read_scale_params(n, &alpha, &one);
                    out.hp.f_log_scale_alpha = alpha;
                    found_tau_params = true;
                }
            }
        }

        // Capture Q/R clip thresholds from first Qcur / Rcur L2_NORM
        if (!found_qk_clip && n->op == GGML_OP_L2_NORM &&
            ((n->ne[0] == 128 && n->ne[1] == 24) ||
             (n->src[0] && n->src[0]->op == GGML_OP_MUL && n->src[0]->src[1] &&
              std::strstr(n->src[0]->src[1]->name, "attn_q_clip") != nullptr))) {
            std::memcpy(&out.hp.f_qk_clip, n->op_params, sizeof(float));
            found_qk_clip = true;
        }
        if (!found_rel_clip && n->op == GGML_OP_L2_NORM &&
            ((n->ne[0] <= 64 && n->ne[1] == 24) ||
             (n->src[0] && n->src[0]->op == GGML_OP_MUL && n->src[0]->src[1] &&
              std::strstr(n->src[0]->src[1]->name, "attn_rel_clip") != nullptr))) {
            std::memcpy(&out.hp.f_relative_clip, n->op_params, sizeof(float));
            found_rel_clip = true;
        }

        // Capture router norm_eps (from DIV) & weights_scale (from downstream SCALE through ggml_reshape_3d!)
        if (!found_rtr_params && n->op == GGML_OP_DIV && n->src[1] && n->src[1]->op == GGML_OP_SCALE &&
            n->src[1]->src[0] && n->src[1]->src[0]->op == GGML_OP_SUM_ROWS && n->ne[0] == 8) {
            float s1 = 1.0f, b1 = 0.0f;
            w4_read_scale_params(n->src[1], &s1, &b1);
            out.hp.expert_weights_norm_eps = b1;
            out.hp.expert_weights_scale    = 1.0f;
            rtr_div_node                   = n;
            found_rtr_params               = true;
        } else if (rtr_div_node && n->op == GGML_OP_SCALE && n->src[0] &&
                   w4_strip_views(n->src[0]) == rtr_div_node) {
            float ws = 1.0f, wb = 0.0f;
            w4_read_scale_params(n, &ws, &wb);
            if (wb == 0.0f && ws > 0.0f) {
                out.hp.expert_weights_scale = ws;
            }
            rtr_div_node = nullptr; // captured first layer's exact expert_weights_scale
        }
    }

    // Must be 48-pass Inkling-2-Mini decode with 1 <= M <= 8 and all hparams verified
    if (n_fa != 48) {
        return false; // not a 48-pass Inkling-2-Mini graph (e.g., DSpark, prefill split, other model)
    }
    if (n_rs_gr != 48 || !inp_tokens || !inp_pos || !rs_s_copy ||
        !tok_norm_out || !out_norm_out || !lm_head_node || !result_output ||
        !found_situ_params || !found_tau_params || !found_rtr_params || !found_qk_clip || !found_rel_clip) {
        W4_MK_FAIL("basic: n_fa=%d n_rs=%d tok=%d pos=%d scopy=%d tn=%d on=%d lm=%d ro=%d "
                       "situ=%d tau=%d rtr=%d qk=%d rel=%d",
                       n_fa, n_rs_gr, !!inp_tokens, !!inp_pos, !!rs_s_copy, !!tok_norm_out,
                       !!out_norm_out, !!lm_head_node, !!result_output,
                       (int) found_situ_params, (int) found_tau_params, (int) found_rtr_params,
                       (int) found_qk_clip, (int) found_rel_clip);
    }
    if (inp_tokens->type != GGML_TYPE_I32 || inp_tokens->ne[1] != 1 ||
        inp_tokens->ne[0] < 1 || inp_tokens->ne[0] > (int64_t) AGX_SLC_ARENA_MAX_M) {
        W4_MK_FAIL("M=%lld ne1=%lld type=%d (max_M=%u)",
                       (long long) inp_tokens->ne[0], (long long) inp_tokens->ne[1],
                       (int) inp_tokens->type, (unsigned) AGX_SLC_ARENA_MAX_M);
    }
    if (rs_s_copy->ne[0] < 1 || rs_s_copy->ne[0] > (int64_t) AGX_SLC_ARENA_MAX_M) {
        W4_MK_FAIL("rs_s_copy->ne[0]=%lld out of [1..%u]",
                       (long long) rs_s_copy->ne[0], (unsigned) AGX_SLC_ARENA_MAX_M);
    }

    // Harvest attn_rel_bias from fa_nodes[v]->src[6] (banded) or src[3] (legacy) BEFORE weight check:
    // Because BF16 GGML_OP_PAD may run on CPU in split 0, the GPU split often sees the
    // already-padded [n_rel, n_extent+1] GPU split-copy as table->src[0] without the original weight name!
    for (uint32_t v = 0; v < 48; ++v) {
        uint32_t ip = (v < 18u) ? v : ((v < 30u) ? (6u + (v - 18u)) : ((v < 42u) ? (6u + (v - 30u)) : (18u + (v - 42u))));
        if (out.W.layers[ip].attn_rel_bias) continue;
        if (ggml_flash_attn_ext_has_banded_rel_bias(fa_nodes[v])) {
            const struct ggml_tensor * tbl = fa_nodes[v]->src[6];
            if (tbl) {
                if (tbl->op == GGML_OP_CONT) tbl = tbl->src[0];
                tbl = w4_strip_views(tbl);
                if (tbl && tbl->op == GGML_OP_MUL_MAT && tbl->src[0]) {
                    const struct ggml_tensor * rb = w4_strip_views(tbl->src[0]);
                    if (rb && agx_tensor_gpu_va(rb) != 0) {
                        out.W.layers[ip].attn_rel_bias = rb;
                        out.rel_bias_padded[ip]        = false;
                    }
                }
            }
            continue;
        }
        const struct ggml_tensor * m_in  = fa_nodes[v]->src[3];
        const struct ggml_tensor * add_m = (m_in && m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
        if (!add_m || add_m->op != GGML_OP_ADD || !add_m->src[0]) continue;
        const struct ggml_tensor * gr = add_m->src[0];
        if (gr->op == GGML_OP_CONT) gr = gr->src[0];
        gr = w4_strip_views(gr);
        if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0]) continue;
        const struct ggml_tensor * tbl = gr->src[0];
        if (tbl->op == GGML_OP_CONT) tbl = tbl->src[0];
        tbl = w4_strip_views(tbl);
        if (tbl && tbl->op == GGML_OP_SUB) tbl = tbl->src[0];
        if (tbl && tbl->op == GGML_OP_MUL_MAT && tbl->src[0]) {
            const struct ggml_tensor * rb = tbl->src[0];
            if (rb->op == GGML_OP_PAD && rb->src[0] && agx_tensor_gpu_va(rb->src[0]) != 0) {
                out.W.layers[ip].attn_rel_bias = rb->src[0];
                out.rel_bias_padded[ip]        = false;
            } else if (agx_tensor_gpu_va(rb) != 0) {
                out.W.layers[ip].attn_rel_bias = rb;
                out.rel_bias_padded[ip]        = true;
            }
        }
    }

    // Verify all 24 physical layers + 12 loop layers + core weights are present with supported dtypes
    auto is_wtype_supported = [](const struct ggml_tensor * t) -> bool {
        if (!t) return false;
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
               t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0;
    };
    const auto & W = out.W;
    if (!W.tok_embd || !W.tok_norm || !W.output || !W.output_norm || !W.output_res_query) {
        W4_MK_FAIL("core weights missing: emb=%d tn=%d out=%d on=%d orq=%d",
                       !!W.tok_embd, !!W.tok_norm, !!W.output, !!W.output_norm, !!W.output_res_query);
    }
    if (W.tok_embd->ne[0] != 2304 || W.output->ne[0] != 2304) {
        W4_MK_FAIL("n_embd mismatch: emb=%lld out=%lld",
                       (long long) W.tok_embd->ne[0], (long long) W.output->ne[0]);
    }
    if (!is_wtype_supported(W.tok_embd) || W.tok_norm->type != GGML_TYPE_F32 ||
        W.output_norm->type != GGML_TYPE_F32 || W.output_res_query->type != GGML_TYPE_F32) {
        W4_MK_FAIL("core weight dtype unsupported");
    }

    out.n_tokens         = (uint32_t) inp_tokens->ne[0];
    out.n_out            = (uint32_t) result_output->ne[1];
    out.inp_tokens_va    = agx_tensor_gpu_va(inp_tokens);
    out.inp_pos_va       = agx_tensor_gpu_va(inp_pos);
    out.s_copy_va        = agx_tensor_gpu_va(rs_s_copy);
    out.inp_out_ids_va   = inp_out_ids ? agx_tensor_gpu_va(inp_out_ids) : 0ull;
    out.lm_head_pad_va   = agx_tensor_gpu_va(lm_head_node);
    out.result_output_va = agx_tensor_gpu_va(result_output);
    out.hp.n_vocab_padded   = (uint32_t) W.output->ne[1];
    out.hp.n_vocab_unpadded = (uint32_t) result_output->ne[0];
    if (!out.inp_tokens_va || !out.inp_pos_va || !out.s_copy_va || !out.lm_head_pad_va || !out.result_output_va) {
        W4_MK_FAIL("missing core GPU VA: tok=%llu pos=%llu sc=%llu lm=%llu ro=%llu",
                       (unsigned long long) out.inp_tokens_va, (unsigned long long) out.inp_pos_va,
                       (unsigned long long) out.s_copy_va, (unsigned long long) out.lm_head_pad_va,
                       (unsigned long long) out.result_output_va);
    }

    // Check final logit softcapping between lm_head_node and result_output
    out.hp.f_final_logit_softcapping = 0.0f;
    {
        const struct ggml_tensor * ro_src = result_output->src[0];
        if (ro_src && ro_src->op == GGML_OP_VIEW) ro_src = ro_src->src[0];
        if (ro_src && ro_src->op == GGML_OP_SCALE && ro_src->src[0] && ro_src->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(ro_src->src[0]) == GGML_UNARY_OP_TANH) {
            float cap = 0.0f, b = 0.0f;
            w4_read_scale_params(ro_src, &cap, &b);
            if (cap > 0.0f && b == 0.0f) out.hp.f_final_logit_softcapping = cap;
        }
    }

    for (uint32_t ip = 0; ip < 24; ++ip) {
        const auto & L = W.layers[ip];
        const bool is_swa = (ip % 6u != 5u);
        if (!L.wq || !L.wk || !L.wv || !L.wo || !L.wqkv_gate ||
            !L.attn_q_clip || !L.attn_sink_proj || !L.attn_rel || !L.attn_rel_bias || !L.attn_rel_clip ||
            !L.attn_k_conv || !L.attn_v_conv || !L.attn_post_conv || !L.ffn_post_conv ||
            !L.ffn_res_query || !L.ffn_norm || !L.ffn_gate_inp || !L.ffn_gate_up_exps || !L.ffn_down_exps) {
            W4_MK_FAIL("layer %u missing weight (rb=%d wq=%d exp=%d)",
                           ip, !!L.attn_rel_bias, !!L.wq, !!L.ffn_gate_up_exps);
        }
        if (ip > 0 && !L.attn_res_query) W4_MK_FAIL("layer %u missing attn_res_query", ip);
        if (is_swa && !L.attn_norm) W4_MK_FAIL("layer %u missing attn_norm", ip);
        if (!is_swa && (!L.attn_q_inp_norm || !L.attn_k_inp_norm || !L.attn_v_inp_norm ||
                        !L.attn_k_conv_proj || !L.attn_v_conv_proj)) {
            W4_MK_FAIL("layer %u missing full-attn norm/conv_proj", ip);
        }
        if (L.attn_k_conv->ne[0] != 4 || L.attn_v_conv->ne[0] != 4 ||
            L.attn_post_conv->ne[0] != 4 || L.ffn_post_conv->ne[0] != 4) {
            W4_MK_FAIL("layer %u conv kernel != 4", ip);
        }
        if (!is_wtype_supported(L.attn_rel_bias) ||
            L.attn_k_conv->type != GGML_TYPE_F32 || L.attn_v_conv->type != GGML_TYPE_F32 ||
            L.attn_post_conv->type != GGML_TYPE_F32 || L.ffn_post_conv->type != GGML_TYPE_F32 ||
            L.attn_q_clip->type != GGML_TYPE_F32 || L.attn_rel_clip->type != GGML_TYPE_F32 ||
            L.ffn_res_query->type != GGML_TYPE_F32 || L.ffn_norm->type != GGML_TYPE_F32 ||
            (L.attn_res_query && L.attn_res_query->type != GGML_TYPE_F32) ||
            (L.attn_norm && L.attn_norm->type != GGML_TYPE_F32) ||
            (L.attn_q_inp_norm && L.attn_q_inp_norm->type != GGML_TYPE_F32) ||
            (L.attn_k_inp_norm && L.attn_k_inp_norm->type != GGML_TYPE_F32) ||
            (L.attn_v_inp_norm && L.attn_v_inp_norm->type != GGML_TYPE_F32)) {
            W4_MK_FAIL("layer %u unsupported dtype (rb=%d)", ip, (int) L.attn_rel_bias->type);
        }
        const uint32_t eff_ext = (uint32_t) (L.attn_rel_bias->ne[1] - (out.rel_bias_padded[ip] ? 1 : 0));
        if (ip == 0) {
            out.hp.n_relative = (uint32_t) L.attn_rel_bias->ne[0];
            out.hp.n_swa      = eff_ext;
            out.hp.n_expert   = (uint32_t) L.ffn_gate_inp->ne[1];
            out.hp.n_ff_exp   = (uint32_t) L.ffn_down_exps->ne[0];
        } else if (ip == 5) {
            out.hp.n_relative_extent = eff_ext;
        }
        // Wave 5 Fail-Loud Guardrails (#120 & #130 regression-proof):
        // Hard-fail loudly if router bias (exp_probs_b) or NVFP4 2nd-level scale (scale2) is missing!
        if (cgraph_uses_exp_bias && !L.ffn_exp_probs_b) {
            AGX_LOG_ERROR("FAIL-LOUD: discover_inkling2_cgraph layer %u missing required exp_probs_b.bias tensor!", ip);
            return false;
        }
        // Standard llama-quantize NVFP4 layers have unit 2nd-level scale (no .scale tensor -> w_scale_va = 0 -> 1.0f).
        // Only fail if a layer has one of {gate_up, down} .scale tensors without the other.
        (void) cgraph_uses_exp_scale;
        if (L.ffn_gate_up_exps->type == GGML_TYPE_NVFP4 && L.ffn_down_exps->type == GGML_TYPE_NVFP4 &&
            (L.ffn_gate_up_exps_s != nullptr) != (L.ffn_down_exps_s != nullptr)) {
            AGX_LOG_ERROR("FAIL-LOUD: discover_inkling2_cgraph layer %u asymmetric NVFP4 .scale tensors!", ip);
            return false;
        }
    }
    // Wave 5 Fail-Loud AGX0_Repack Audit: verify repackable Inkling-2 weights are active when GGML_AGX_NO_REPACK is unset
    if (!agx_flag_no_repack()) {
        uint32_t n_eligible = 0u, n_repacked = 0u;
        auto check_rep = [&](const struct ggml_tensor * t) {
            if (t && agx_repack_supports_tensor(t)) {
                ++n_eligible;
                if (agx_tensor_is_repacked(t)) ++n_repacked;
            }
        };
        check_rep(W.output);
        for (uint32_t ip = 0; ip < 24u; ++ip) {
            const auto & L = W.layers[ip];
            check_rep(L.wq); check_rep(L.wk); check_rep(L.wv); check_rep(L.wo);
            check_rep(L.wqkv_gate); check_rep(L.attn_rel);
            check_rep(L.ffn_gate_up_exps); check_rep(L.ffn_down_exps);
        }
        static bool logged_mk_repack = false;
        if (!logged_mk_repack) {
            logged_mk_repack = true;
            AGX_LOG_INFO("Inkling-2 AGX0_Repack audit: %u/%u repack-eligible weight tensors active",
                         n_repacked, n_eligible);
        }
        if (n_eligible > 0u && n_repacked == 0u) {
            AGX_LOG_ERROR("FAIL-LOUD: 0/%u Inkling-2 weight tensors repacked in AGX0_Repack (GGML_AGX_NO_REPACK unset)!",
                          n_eligible);
            return false;
        }
    }
    for (uint32_t l = 0; l < 12; ++l) {
        const auto & LP = W.loop_layers[l];
        if (!LP.msg_query) W4_MK_FAIL("loop %u missing msg_query", l);
        for (int c = 0; c < 4; ++c) {
            if (!LP.ctrl_down[c] || !LP.ctrl_gain[c] || !LP.ctrl_forget[c]) {
                W4_MK_FAIL("loop %u ctrl %d missing", l, c);
            }
        }
        if (l == 0) out.hp.gate_rank = (uint32_t) LP.ctrl_down[0]->ne[1];
    }

    // 2. Discover per-pass (visit 0..47) KV cache, mask, rel_pos, and recurrent conv state VAs
    uint32_t expected_n_stream = 0u;
    uint32_t expected_n_seqs   = 0u;
    for (uint32_t v = 0; v < 48; ++v) {
        uint32_t il = 0, ip = 0;
        bool has_loop = false;
        if (v < 6u) {
            il = v; ip = v;
        } else if (v < 18u) {
            il = v; ip = v;
        } else if (v < 30u) {
            il = 24u + (v - 18u); ip = 6u + (v - 18u); has_loop = true;
        } else if (v < 42u) {
            il = 36u + (v - 30u); ip = 6u + (v - 30u); has_loop = true;
        } else {
            il = 18u + (v - 42u); ip = 18u + (v - 42u);
        }

        auto & P = out.passes[v];
        P.il       = il;
        P.ip       = ip;
        P.is_swa   = (ip % 6u != 5u);
        P.has_loop = has_loop;

        const struct ggml_tensor * fa   = fa_nodes[v];
        const struct ggml_tensor * q_in = fa->src[0];
        const struct ggml_tensor * k_l  = fa->src[1];
        const struct ggml_tensor * v_l  = fa->src[2];
        const struct ggml_tensor * m_in = fa->src[3];
        if (!q_in || !k_l || !v_l || !m_in) W4_MK_FAIL("v=%u missing fa src", v);
        const bool is_unified_kv = (q_in->ne[1] == (int64_t) out.n_tokens && q_in->ne[3] == 1 &&
                                    k_l->ne[3] == 1 && v_l->ne[3] == 1);
        const bool is_split_kv   = (out.n_tokens > 1u && q_in->ne[1] == 1 &&
                                    q_in->ne[3] == (int64_t) out.n_tokens &&
                                    k_l->ne[3] == (int64_t) out.n_tokens &&
                                    v_l->ne[3] == (int64_t) out.n_tokens);
        if (q_in->ne[0] != 128 || q_in->ne[2] != 24 || k_l->ne[2] != 8 || v_l->ne[2] != 8 ||
            (!is_unified_kv && !is_split_kv)) {
            W4_MK_FAIL("v=%u fa dims q=[%lld,%lld,%lld,%lld] k=[%lld,%lld] v=[%lld,%lld]", v,
                           (long long) q_in->ne[0], (long long) q_in->ne[1],
                           (long long) q_in->ne[2], (long long) q_in->ne[3],
                           (long long) k_l->ne[2], (long long) k_l->ne[3],
                           (long long) v_l->ne[2], (long long) v_l->ne[3]);
        }
        const uint32_t cur_n_stream = is_split_kv ? out.n_tokens : 1u;
        if (expected_n_stream == 0u) {
            expected_n_stream = cur_n_stream;
        } else if (expected_n_stream != cur_n_stream) {
            W4_MK_FAIL("v=%u mixed n_stream=%u vs %u", v, cur_n_stream, expected_n_stream);
        }
        if ((k_l->type != GGML_TYPE_F16 && k_l->type != GGML_TYPE_Q8_0) || k_l->type != v_l->type) {
            W4_MK_FAIL("v=%u kv type k=%d v=%d", v, (int) k_l->type, (int) v_l->type);
        }
        P.kv_is_q8 = (k_l->type == GGML_TYPE_Q8_0);
        P.k_va     = agx_tensor_gpu_va(k_l);
        P.v_va     = agx_tensor_gpu_va(v_l);
        P.k_nb1    = (uint32_t) k_l->nb[1];
        P.k_nb2    = (uint32_t) k_l->nb[2];
        P.k_nb3    = (uint32_t) k_l->nb[3];
        P.v_nb1    = (uint32_t) v_l->nb[1];
        P.v_nb2    = (uint32_t) v_l->nb[2];
        P.v_nb3    = (uint32_t) v_l->nb[3];
        P.n_kv     = (uint32_t) k_l->ne[1];
        P.graph_mask_va  = agx_tensor_gpu_va(m_in);
        P.graph_mask_nb1 = (uint32_t) m_in->nb[1];
        if (!P.k_va || !P.v_va || !P.graph_mask_va) W4_MK_FAIL("v=%u missing kv/mask VA", v);

        // Detect k_rot Hadamard on Q/K (exact block size: 64 or 128!)
        const struct ggml_tensor * q_root = w4_strip_views(q_in);
        if (q_root && q_root->op == GGML_OP_MUL_MAT &&
            ggml_get_op_params_i32(q_root, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            const uint32_t rd = (q_root->src[0]) ? (uint32_t) q_root->src[0]->ne[0] : 128u;
            if (rd != 64u && rd != 128u) W4_MK_FAIL("v=%u unsupported k_rot_dim=%u", v, rd);
            P.has_k_rot = true;
            P.k_rot_dim = rd;
        }
        // Detect v_rot Hadamard on kqv_out right after fa_nodes[v] (exact block size: 64 or 128!)
        const int next_idx = fa_node_idx[v] + 1;
        for (int j = next_idx; j < std::min(cgraph->n_nodes, next_idx + 8); ++j) {
            const struct ggml_tensor * cand = cgraph->nodes[j];
            if (cand && cand->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(cand, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                const struct ggml_tensor * s1 = w4_strip_views(cand->src[1]);
                if (s1 == fa || (s1 && s1->op == GGML_OP_CONT && w4_strip_views(s1->src[0]) == fa)) {
                    const uint32_t rd = (cand->src[0]) ? (uint32_t) cand->src[0]->ne[0] : 128u;
                    if (rd != 64u && rd != 128u) W4_MK_FAIL("v=%u unsupported v_rot_dim=%u", v, rd);
                    P.has_v_rot = true;
                    P.v_rot_dim = rd;
                    break;
                }
            }
        }

        if (ggml_flash_attn_ext_has_banded_rel_bias(fa)) {
            // Wave 10: O(n_kv) banded rel-bias FA (src[3]=1-head base_mask, src[6]=rel_table, src[7]=rel_pos_pack, 2D sinks)
            const struct ggml_tensor * raw_m = (m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
            const struct ggml_tensor * rtab  = fa->src[6];
            const struct ggml_tensor * rpos  = fa->src[7];
            if (!raw_m || (raw_m->type != GGML_TYPE_F16 && raw_m->type != GGML_TYPE_F32) ||
                raw_m->ne[2] != 1 || !rtab || rtab->type != GGML_TYPE_F32 ||
                !rpos || rpos->type != GGML_TYPE_I32) {
                W4_MK_FAIL("v=%u banded fa invalid raw_m/rtab/rpos", v);
            }
            if (is_split_kv && (raw_m->ne[1] != 1 || raw_m->ne[3] != (int64_t) out.n_tokens)) {
                W4_MK_FAIL("v=%u split-kv raw_m dims=[%lld,%lld,%lld,%lld]", v,
                               (long long) raw_m->ne[0], (long long) raw_m->ne[1],
                               (long long) raw_m->ne[2], (long long) raw_m->ne[3]);
            }
            if (out.W.layers[ip].attn_rel_bias->ne[0] > 32) {
                W4_MK_FAIL("v=%u banded n_rel=%lld > 32", v, (long long) out.W.layers[ip].attn_rel_bias->ne[0]);
            }
            P.has_banded_rel  = true;
            P.base_mask_va    = agx_tensor_gpu_va(raw_m);
            P.bmask_nb1       = is_split_kv ? (uint32_t) raw_m->nb[3] : (uint32_t) raw_m->nb[1];
            P.bmask_is_f16    = (raw_m->type == GGML_TYPE_F16);
            P.rel_table_va    = agx_tensor_gpu_va(rtab);
            P.rel_pos_pack_va = agx_tensor_gpu_va(rpos);
            P.rel_table_len   = (uint32_t) rtab->ne[0];
            P.rel_extent      = (uint32_t) fa->op_params[6];
            P.rel_pos_va      = P.rel_pos_pack_va; // for B=1 SWA HYBRID_MODE=0 banded pack mode!
            P.rpos_nb1        = 0u;
            if (!P.base_mask_va || !P.rel_table_va || !P.rel_pos_pack_va || P.rel_table_len == 0u) {
                W4_MK_FAIL("v=%u banded missing VA/len", v);
            }
        } else {
            // Unwrap kq_mask_rel_pos -> ADD(kq_b, raw_mask) -> rel_pos + base_mask
            const struct ggml_tensor * add_m = (m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
            if (!add_m || add_m->op != GGML_OP_ADD || !add_m->src[0] || !add_m->src[1]) {
                W4_MK_FAIL("v=%u m_in unwrap failed (op=%d)", v, add_m ? (int) add_m->op : -1);
            }
            const struct ggml_tensor * kq_b_t = add_m->src[0];
            const struct ggml_tensor * raw_m  = add_m->src[1];
            if (raw_m->op == GGML_OP_CPY) raw_m = raw_m->src[0];
            if (!raw_m || (raw_m->type != GGML_TYPE_F16 && raw_m->type != GGML_TYPE_F32)) {
                W4_MK_FAIL("v=%u raw_m bad type=%d", v, raw_m ? (int) raw_m->type : -1);
            }
            P.base_mask_va = agx_tensor_gpu_va(raw_m);
            P.bmask_nb1    = is_split_kv ? (uint32_t) raw_m->nb[3] : (uint32_t) raw_m->nb[1];
            P.bmask_is_f16 = (raw_m->type == GGML_TYPE_F16);

            // kq_b_t = CONT(PERMUTE(RESHAPE(GET_ROWS(table, rel_pos))))
            const struct ggml_tensor * gr = kq_b_t;
            if (gr->op == GGML_OP_CONT) gr = gr->src[0];
            gr = w4_strip_views(gr);
            if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[1] || gr->src[1]->type != GGML_TYPE_I32) {
                W4_MK_FAIL("v=%u kq_b gr unwrap failed (op=%d)", v, gr ? (int) gr->op : -1);
            }
            P.rel_pos_va = agx_tensor_gpu_va(gr->src[1]);
            P.rpos_nb1   = (uint32_t) gr->src[1]->nb[1];
            if (!P.base_mask_va || !P.rel_pos_va) W4_MK_FAIL("v=%u missing bmask/rpos VA", v);
        }

        // Recurrent state base r_l[il] from rs_get_rows[v]
        const struct ggml_tensor * r_src = rs_get_rows[v]->src[0];
        const struct ggml_tensor * r_raw = (r_src && r_src->op == GGML_OP_RESHAPE) ? r_src->src[0] : r_src;
        if (!r_raw || r_raw->type != GGML_TYPE_F32) W4_MK_FAIL("v=%u r_raw invalid", v);
        P.r_l_va    = agx_tensor_gpu_va(r_raw);
        P.r_nb1_f32 = (uint32_t) (r_raw->nb[1] / sizeof(float));
        if (!P.r_l_va || P.r_nb1_f32 < 6656u * 3u) {
            W4_MK_FAIL("v=%u r_l_va=%llu r_nb1_f32=%u", v, (unsigned long long) P.r_l_va, P.r_nb1_f32);
        }

        const uint64_t r_size_B = (uint64_t) ggml_nbytes(r_raw);
        const struct ggml_tensor * k_base = w4_root_base(k_l);
        const struct ggml_tensor * v_base = w4_root_base(v_l);
        const uint64_t k_base_va = (k_base && agx_tensor_gpu_va(k_base) != 0ull) ? agx_tensor_gpu_va(k_base) : P.k_va;
        const uint64_t v_base_va = (v_base && agx_tensor_gpu_va(v_base) != 0ull) ? agx_tensor_gpu_va(v_base) : P.v_va;
        const uint64_t k_size_B  = k_base ? (uint64_t) ggml_nbytes(k_base) : (uint64_t) ggml_nbytes(k_l);
        const uint64_t v_size_B  = v_base ? (uint64_t) ggml_nbytes(v_base) : (uint64_t) ggml_nbytes(v_l);

        // Scan pass window [win_beg, win_end) to find k/v SET_ROWS, rs_zero FILL, and 4 conv state stores
        const int win_beg = (v == 0u) ? 0 : fa_node_idx[v - 1];
        const int win_end = (v + 1u < 48u) ? fa_node_idx[v + 1] : cgraph->n_nodes;

        int n_conv_stores = 0;
        for (int j = win_beg; j < win_end; ++j) {
            const struct ggml_tensor * nd = cgraph->nodes[j];
            if (!nd) continue;
            if (j < fa_node_idx[v] && nd->op == GGML_OP_SET_ROWS && nd->src[0] && nd->src[1]) {
                if (!P.k_store_va && w4_tensor_in_va_range(nd, k_base_va, k_size_B) && nd->ne[0] == 1024) {
                    P.k_store_va   = agx_tensor_gpu_va(nd);
                    P.k_store_nb1  = (uint32_t) nd->nb[1];
                    P.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    P.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    P.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                } else if (!P.v_store_va && w4_tensor_in_va_range(nd, v_base_va, v_size_B) && nd->ne[0] == 1024) {
                    P.v_store_va   = agx_tensor_gpu_va(nd);
                    P.v_store_nb1  = (uint32_t) nd->nb[1];
                    P.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    P.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    P.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                }
            }
            if (j < fa_node_idx[v] && nd->op == GGML_OP_FILL && ggml_nelements(nd) > 0 &&
                w4_tensor_in_va_range(nd, P.r_l_va, r_size_B)) {
                P.rs_zero_va    = agx_tensor_gpu_va(nd);
                P.rs_zero_elems = (uint32_t) ggml_nelements(nd);
            }
            if ((nd->op == GGML_OP_CPY || nd->op == GGML_OP_SET_ROWS) &&
                w4_tensor_in_va_range(nd, P.r_l_va, r_size_B)) {
                // Skip zero-size extra-state copy (`states_extra` when n_rs == n_seqs)
                if (ggml_nelements(nd) == 0) continue;
                // Non-empty `states_extra` (ne[0] == 6656*3, n_rs > n_seqs): fall back cleanly for WAR safety!
                if (nd->op == GGML_OP_CPY && nd->ne[0] == 6656 * 3) {
                    W4_MK_FAIL("v=%u states_extra non-empty ne1=%lld (n_rs > n_seqs)", v, (long long) nd->ne[1]);
                }
                if (n_conv_stores >= 4) continue;
                const uint64_t cva = agx_tensor_gpu_va(nd);
                uint32_t store_n_seqs = 0u;
                if (nd->op == GGML_OP_CPY) {
                    store_n_seqs               = (uint32_t) nd->ne[1];
                    P.cell_va[n_conv_stores++] = cva;
                    P.rollback_slots           = 1u;
                    P.rollback_stride_f32      = 0u;
                } else if (nd->op == GGML_OP_SET_ROWS && nd->src[0]) {
                    store_n_seqs               = (uint32_t) nd->ne[3];
                    P.cell_va[n_conv_stores++] = cva;
                    P.rollback_slots           = (uint32_t) nd->src[0]->ne[1];
                    P.rollback_stride_f32      = (uint32_t) (nd->nb[1] / sizeof(float));
                }
                if (store_n_seqs != 1u && store_n_seqs != out.n_tokens) {
                    W4_MK_FAIL("v=%u unsupported store_n_seqs=%u (M=%u)", v, store_n_seqs, out.n_tokens);
                }
                if (expected_n_seqs == 0u) {
                    expected_n_seqs = store_n_seqs;
                } else if (expected_n_seqs != store_n_seqs) {
                    W4_MK_FAIL("v=%u mixed store_n_seqs=%u vs %u", v, store_n_seqs, expected_n_seqs);
                }
            }
        }
        if (!P.k_store_va || !P.v_store_va || !P.k_idxs_va || !P.v_idxs_va || n_conv_stores != 4) {
            W4_MK_FAIL("v=%u stores ks=%d vs=%d ki=%d vi=%d conv=%d",
                           v, !!P.k_store_va, !!P.v_store_va, !!P.k_idxs_va, !!P.v_idxs_va, n_conv_stores);
        }
        // Sanity check the 4 channel offsets in r_l[il]: 0, 1024*12, 2048*12, 4352*12
        if (P.cell_va[1] - P.cell_va[0] != 1024ULL * 3ULL * 4ULL ||
            P.cell_va[2] - P.cell_va[0] != 2048ULL * 3ULL * 4ULL ||
            P.cell_va[3] - P.cell_va[0] != 4352ULL * 3ULL * 4ULL) {
            W4_MK_FAIL("v=%u cell_va deltas=(%lld,%lld,%lld)", v,
                           (long long) (P.cell_va[1] - P.cell_va[0]),
                           (long long) (P.cell_va[2] - P.cell_va[0]),
                           (long long) (P.cell_va[3] - P.cell_va[0]));
        }
        if (expected_n_seqs > 1u && P.rollback_slots != 1u) {
            W4_MK_FAIL("v=%u multi_seq requires rollback_slots==1 (got %u)", v, P.rollback_slots);
        }
    }
    if ((int64_t) expected_n_seqs != rs_s_copy->ne[0]) {
        W4_MK_FAIL("n_rs=%lld != n_seqs=%u", (long long) rs_s_copy->ne[0], expected_n_seqs);
    }
    out.n_seqs       = expected_n_seqs ? expected_n_seqs : 1u;
    out.is_multi_seq = (out.n_seqs == out.n_tokens && out.n_tokens > 1u);
    out.n_stream     = expected_n_stream ? expected_n_stream : 1u;

    // 3. Audit EVERY GGML_TENSOR_FLAG_OUTPUT node in cgraph (handles DSpark t_layer_inp[0..48] & -bs greedy outputs!)
    auto trace_ro_row = [&](const struct ggml_tensor * t, uint32_t * out_row) -> bool {
        if (!t) return false;
        const struct ggml_tensor * base = t->view_src ? t->view_src : t;
        size_t offs = t->view_src ? t->view_offs : 0u;
        while (base && base->view_src) {
            offs += base->view_offs;
            base = base->view_src;
        }
        if (base && base->op == GGML_OP_PAD && base->src[0]) {
            const struct ggml_tensor * ps0 = w4_strip_views(base->src[0]);
            if (ps0 != result_output && ps0 && (ps0->op == GGML_OP_CPY || ps0->op == GGML_OP_CONT)) {
                ps0 = w4_strip_views(ps0->src[0]);
            }
            if (ps0 == result_output) {
                base = result_output;
            }
        }
        if (base != result_output) return false;
        const size_t row_B = (size_t) out.hp.n_vocab_unpadded * sizeof(float);
        if (row_B == 0u || (offs % row_B) != 0u) return false;
        const uint32_t row = (uint32_t) (offs / row_B);
        if (row >= out.n_out) return false;
        *out_row = row;
        return true;
    };

    // Recursively unwrap greedy-invariant logit transforms before temp<=0 / greedy:
    //   - direct logits_seq = VIEW(PAD(result_output), row)
    //   - logit_bias (--ignore-eos / suppress_tokens): ADD(logits, RESHAPE(SET_ROWS(FILL(0), bias_vals, bias_idxs)))
    //   - min_p (default 0.05): ADD(logits, LOG(STEP(SUB(logits, SCALE_BIAS(GET_ROWS(logits, ARGMAX(logits)), 1.0, log(p)<=0)))))
    //     (exact mathematical identity for both argmax and max_logit since log(p) <= 0!)
    struct w15_traced_logits {
        uint32_t            row = 0u;
        w15_greedy_row_bias bias{};
    };
    auto trace_greedy_logits = [&](const struct ggml_tensor * t, w15_traced_logits * res) -> bool {
        res->row  = 0u;
        res->bias = w15_greedy_row_bias{};
        const struct ggml_tensor * cur = t;
        for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
            if (trace_ro_row(cur, &res->row)) {
                return true;
            }
            // Strip zero-offset RESHAPE/VIEW wrappers sitting on top of ADD
            while (cur && (cur->op == GGML_OP_RESHAPE || (cur->op == GGML_OP_VIEW && cur->view_offs == 0u)) && cur->src[0]) {
                cur = cur->src[0];
                if (trace_ro_row(cur, &res->row)) {
                    return true;
                }
            }
            if (!cur || cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) {
                return false;
            }
            bool unwrapped = false;
            for (int side = 0; side < 2 && !unwrapped; ++side) {
                const struct ggml_tensor * a = cur->src[side];
                const struct ggml_tensor * b = cur->src[1 - side];
                const struct ggml_tensor * bs = w4_strip_views(b);

                // Pattern A: logit_bias = SET_ROWS(FILL(0.0f), inp_logit_bias [1, n], inp_logit_idxs [n])
                if (bs && bs->op == GGML_OP_SET_ROWS && bs->src[0] && bs->src[1] && bs->src[2] &&
                    bs->src[0]->type == GGML_TYPE_F32 && bs->src[0]->ne[0] == 1 &&
                    bs->src[1]->type == GGML_TYPE_I32 && bs->src[1]->ne[0] == bs->src[0]->ne[1] &&
                    bs->src[1]->ne[0] >= 1 && bs->src[1]->ne[0] <= 64 && res->bias.n_bias == 0u) {
                    const struct ggml_tensor * fill = w4_strip_views(bs->src[2]);
                    float fill_val = 1.0f;
                    if (fill && fill->op == GGML_OP_FILL) {
                        std::memcpy(&fill_val, fill->op_params, sizeof(float));
                    }
                    const uint64_t bva = agx_tensor_gpu_va(bs->src[0]);
                    const uint64_t iva = agx_tensor_gpu_va(bs->src[1]);
                    if (fill && fill->op == GGML_OP_FILL && fill_val == 0.0f && bva != 0ull && iva != 0ull) {
                        res->bias.vals_va = bva;
                        res->bias.idxs_va = iva;
                        res->bias.n_bias  = (uint32_t) bs->src[1]->ne[0];
                        cur               = a;
                        unwrapped         = true;
                        continue;
                    }
                }

                // Pattern B: min_p = LOG(STEP(SUB(a, SCALE_BIAS(GET_ROWS(a, ARGMAX(a)), 1.0f, log(p)<=0.0f))))
                if (bs && bs->op == GGML_OP_LOG && bs->src[0] &&
                    bs->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(bs->src[0]) == GGML_UNARY_OP_STEP &&
                    bs->src[0]->src[0] && bs->src[0]->src[0]->op == GGML_OP_SUB &&
                    bs->src[0]->src[0]->src[0] && bs->src[0]->src[0]->src[1]) {
                    const struct ggml_tensor * sub = bs->src[0]->src[0];
                    const struct ggml_tensor * th  = sub->src[1];
                    if (w4_strip_views(sub->src[0]) == w4_strip_views(a) &&
                        th->op == GGML_OP_SCALE && th->src[0] &&
                        th->src[0]->op == GGML_OP_GET_ROWS && th->src[0]->src[0] && th->src[0]->src[1]) {
                        float sc = 0.0f, bi = 1.0f;
                        w4_read_scale_params(th, &sc, &bi);
                        const struct ggml_tensor * gr_a = th->src[0];
                        const struct ggml_tensor * am   = w4_strip_views(gr_a->src[1]);
                        if (sc == 1.0f && bi <= 0.0f &&
                            w4_strip_views(gr_a->src[0]) == w4_strip_views(a) &&
                            am && am->op == GGML_OP_ARGMAX && am->src[0] &&
                            w4_strip_views(am->src[0]) == w4_strip_views(a)) {
                            cur       = a;
                            unwrapped = true;
                            continue;
                        }
                    }
                }
            }
            if (!unwrapped) return false;
        }
        return false;
    };

    auto register_row_bias = [&](uint32_t row, const w15_greedy_row_bias & b) -> bool {
        if (row >= AGX_SLC_ARENA_MAX_M) return false;
        if (b.n_bias == 0u) return true;
        auto & dst = out.greedy_row_bias[row];
        if (dst.n_bias == 0u) {
            dst = b;
            out.has_greedy_row_bias = true;
            return true;
        }
        return dst.vals_va == b.vals_va && dst.idxs_va == b.idxs_va && dst.n_bias == b.n_bias;
    };

    std::vector<std::pair<const struct ggml_tensor *, w15_traced_logits>> argmax_rows;
    auto find_argmax_row = [&](const struct ggml_tensor * t, w15_traced_logits * out_tr) -> bool {
        const struct ggml_tensor * st = w4_strip_views(t);
        for (const auto & kv : argmax_rows) {
            if (kv.first == st) {
                *out_tr = kv.second;
                return true;
            }
        }
        return false;
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n || n->op != GGML_OP_ARGMAX || n->type != GGML_TYPE_I32 ||
            ggml_nelements(n) != 1 || !n->src[0]) continue;
        w15_traced_logits tr{};
        if (ggml_nelements(n->src[0]) == (int64_t) out.hp.n_vocab_unpadded &&
            trace_greedy_logits(n->src[0], &tr)) {
            argmax_rows.emplace_back(n, tr);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n || (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
        if (n == result_output) continue;
        if (n == result_norm_node) {
            out.result_norm_va = agx_tensor_gpu_va(n);
            continue;
        }
        if (n == tok_norm_out) {
            out.export_tok_norm = agx_tensor_gpu_va(n);
            continue;
        }
        if (n == out_norm_out) {
            out.export_out_norm = agx_tensor_gpu_va(n);
            continue;
        }
        bool matched_lout = false;
        for (uint32_t v = 0; v < 48; ++v) {
            if (l_out_nodes[out.passes[v].il] == n) {
                out.passes[v].export_l_out_va = agx_tensor_gpu_va(n);
                matched_lout = true;
                break;
            }
        }
        if (matched_lout) continue;
        // Skip unselected ggml_build_forward_select sampler branches (marked OUTPUT for host lifetime, COMPUTE == 0!)
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;

        // Wave 15: Match -bs backend greedy sampling outputs (temp<=0 + greedy, optional logit_bias/min_p)
        w15_traced_logits tr{};
        if (find_argmax_row(n, &tr)) {
            // temp_max_idx OR standalone greedy_argmax on result_output[row]
            const uint64_t va = agx_tensor_gpu_va(n);
            if (!va || !register_row_bias(tr.row, tr.bias)) {
                W4_MK_FAIL("greedy argmax OUTPUT '%s' bad VA or conflicting row bias", n->name);
            }
            out.greedy_writes.push_back({ va, tr.row, 0u });
            continue;
        }
        if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_F32 &&
            ggml_nelements(n) == 1 && n->src[0] && n->src[1]) {
            // max_logit = GET_ROWS(reshape(logits_seq/[biased]/[min_p]), temp_max_idx)
            w15_traced_logits tr0{}, tr1{};
            if (ggml_nelements(n->src[0]) == (int64_t) out.hp.n_vocab_unpadded &&
                trace_greedy_logits(n->src[0], &tr0) && find_argmax_row(n->src[1], &tr1) &&
                tr0.row == tr1.row && tr0.bias.n_bias == tr1.bias.n_bias &&
                tr0.bias.vals_va == tr1.bias.vals_va && tr0.bias.idxs_va == tr1.bias.idxs_va) {
                const uint64_t va = agx_tensor_gpu_va(n);
                if (!va || !register_row_bias(tr0.row, tr0.bias)) {
                    W4_MK_FAIL("greedy max_logit OUTPUT '%s' bad VA or conflicting row bias", n->name);
                }
                out.greedy_writes.push_back({ va, tr0.row, 1u });
                continue;
            }
        }
        if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_I32 &&
            ggml_nelements(n) == 1 && n->src[0] && n->src[1]) {
            // greedy_sampled_token = GET_ROWS(temp_max_idx, greedy_argmax(1-elem max_logit))
            w15_traced_logits tr0{};
            const struct ggml_tensor * idx_node = w4_strip_views(n->src[1]);
            if (find_argmax_row(n->src[0], &tr0) && idx_node && idx_node->op == GGML_OP_ARGMAX &&
                idx_node->src[0] && ggml_nelements(idx_node->src[0]) == 1) {
                const uint64_t va = agx_tensor_gpu_va(n);
                if (!va || !register_row_bias(tr0.row, tr0.bias)) {
                    W4_MK_FAIL("greedy_sampled_token OUTPUT '%s' bad VA or conflicting row bias", n->name);
                }
                out.greedy_writes.push_back({ va, tr0.row, 0u });
                continue;
            }
        }
        uint32_t row = 0u;
        if (n->op == GGML_OP_VIEW && n->type == GGML_TYPE_F32 &&
            ggml_nelements(n) == (int64_t) out.hp.n_vocab_unpadded && trace_ro_row(n, &row)) {
            // Standalone greedy logits_seq OUTPUT (view of PAD(result_output))
            const uint64_t va = agx_tensor_gpu_va(n);
            if (!va) W4_MK_FAIL("greedy logits_seq OUTPUT '%s' missing GPU VA", n->name);
            if (va != out.result_output_va + (uint64_t) row * out.hp.n_vocab_unpadded * sizeof(float)) {
                out.logits_copies.push_back({ va, row });
            }
            continue;
        }

        // Unknown output tensor requested by caller -> fall back cleanly to Wave 3 generic graph
        const struct ggml_tensor * s0 = n->src[0];
        const struct ggml_tensor * s0_base = s0 ? w4_strip_views(s0) : nullptr;
        W4_MK_FAIL("unknown OUTPUT tensor '%s' op=%d src0='%s'(op=%d,ne0=%lld) base='%s'(op=%d)",
                       n->name, (int) n->op,
                       s0 ? s0->name : "null", s0 ? (int) s0->op : -1, s0 ? (long long) s0->ne[0] : -1LL,
                       s0_base ? s0_base->name : "null", s0_base ? (int) s0_base->op : -1);
    }

    // 4. Discover DSpark GPU layer_inp_dev SET_ROWS side-effect writes (ne[0]==2304, F32, src0 in t_layer_inp[0..48])
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd || nd->op != GGML_OP_SET_ROWS || nd->ne[0] != 2304 || !nd->src[0] || !nd->src[1]) continue;
        if (nd->type != GGML_TYPE_F32 ||
            (nd->src[1]->type != GGML_TYPE_I64 && nd->src[1]->type != GGML_TYPE_I32)) {
            W4_MK_FAIL("unsupported 2304-wide SET_ROWS type=%d idx_type=%d", (int) nd->type, (int) nd->src[1]->type);
        }
        w4_layer_inp_store st{};
        st.dst_va     = agx_tensor_gpu_va(nd);
        st.ids_va     = agx_tensor_gpu_va(nd->src[1]);
        st.dst_nb1_B  = (uint32_t) nd->nb[1];
        st.ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
        if (!st.dst_va || !st.ids_va) {
            W4_MK_FAIL("2304-wide SET_ROWS missing GPU VA");
        }
        const struct ggml_tensor * s0 = w4_strip_views(nd->src[0]);
        while (s0 && (s0->op == GGML_OP_CONT || s0->op == GGML_OP_CPY || s0->op == GGML_OP_DUP)) {
            s0 = w4_strip_views(s0->src[0]);
        }
        if (s0 == tok_norm_out) {
            out.tok_norm_stores.push_back(st);
            continue;
        }
        if (s0 == out_norm_out) {
            out.out_norm_stores.push_back(st);
            continue;
        }
        bool matched = false;
        const int s0_lout_il = (s0 && s0->name[0] && std::strncmp(s0->name, "l_out-", 6) == 0)
            ? std::atoi(s0->name + 6) : -1;
        for (uint32_t v = 0; v < 48u; ++v) {
            if (l_out_nodes[out.passes[v].il] == s0 ||
                (s0_lout_il >= 0 && s0_lout_il == (int) out.passes[v].il)) {
                out.passes[v].layer_inp_stores.push_back(st);
                matched = true;
                break;
            }
        }
        if (!matched) {
            W4_MK_FAIL("unknown 2304-wide SET_ROWS src '%s' op=%d", s0 ? s0->name : "null", s0 ? (int) s0->op : -1);
        }
    }

#undef W4_MK_FAIL
    return true;
}

static inline uint16_t agx_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static bool ensure_w4_bound_model(agx_inkling2_engine * eng, const agx_inkling2_model_tensors & W) {
    const uint64_t tok_va = agx_tensor_gpu_va(W.tok_embd);
    const uint64_t out_va = agx_tensor_gpu_va(W.output);
    if (eng->w4_model.bound && eng->w4_model.tok_embd_va == tok_va && eng->w4_model.output_va == out_va) {
        return true;
    }

    // Free any previously bound model's coalesced W_attn_in BOs and BF16 loop controllers
    for (uint32_t ip = 0; ip < AGX_INKLING2_MAX_PHYS_LAYERS; ++ip) {
        if (eng->w4_model.layers[ip].valid) {
            agx_repack_coalesced_free(eng->ctx->drm, &eng->w4_model.layers[ip].w_attn_in);
            eng->w4_model.layers[ip] = agx_w4_layer_coalesced{};
        }
    }
    if (eng->w4_model.ctrl_bf16_bo) {
        agx_bo_free(eng->ctx->drm, eng->w4_model.ctrl_bf16_bo);
        eng->w4_model.ctrl_bf16_bo = nullptr;
    }
    eng->w4_model.ctrl_bf16_valid = false;
    std::memset(eng->w4_model.ctrl_down_bf16_va,   0, sizeof(eng->w4_model.ctrl_down_bf16_va));
    std::memset(eng->w4_model.ctrl_gain_bf16_va,   0, sizeof(eng->w4_model.ctrl_gain_bf16_va));
    std::memset(eng->w4_model.ctrl_forget_bf16_va, 0, sizeof(eng->w4_model.ctrl_forget_bf16_va));
    eng->w4_model.bound = false;

    for (uint32_t ip = 0; ip < 24u; ++ip) {
        const auto & L = W.layers[ip];
        // Exact order: [0]=wq, [1]=wqkv_gate, [2]=attn_rel, [3]=attn_sink_proj, [4]=wk, [5]=wv
        const struct ggml_tensor * mats_all[6] = {
            L.wq, L.wqkv_gate, L.attn_rel, L.attn_sink_proj, L.wk, L.wv
        };
        const struct ggml_tensor * q8_mats[6] = {};
        uint32_t q8_src_idx[6] = {};
        uint32_t n_q8 = 0;
        uint32_t q_prefix_cnt = 0;

        for (uint32_t m = 0; m < 6u; ++m) {
            if (mats_all[m] && mats_all[m]->type == GGML_TYPE_Q8_0 && mats_all[m]->ne[0] == 2304) {
                q8_mats[n_q8]    = mats_all[m];
                q8_src_idx[n_q8] = m;
                if (m < 4u) q_prefix_cnt++;
                n_q8++;
            }
        }

        auto & C = eng->w4_model.layers[ip];
        if (n_q8 >= 2u) {
            if (!agx_repack_coalesce_q8_0_matrices(eng->ctx->drm, q8_mats, n_q8, &C.w_attn_in)) {
                AGX_LOG_WARN("agx-inkling2: W_attn_in[%u] coalesce failed; falling back to per-mat GEMM", ip);
                C.valid = false;
            } else {
                C.valid           = true;
                C.total_coal_rows = C.w_attn_in.total_rows;
                C.q_prefix_rows   = 0u;
                for (uint32_t k = 0; k < n_q8; ++k) {
                    const uint32_t m = q8_src_idx[k];
                    C.in_coal[m]  = true;
                    C.coal_idx[m] = k;
                    C.row_off[m]  = C.w_attn_in.row_offsets[k];
                    C.row_cnt[m]  = C.w_attn_in.row_counts[k];
                    C.byte_off[m] = C.w_attn_in.byte_offsets[k];
                    if (k < q_prefix_cnt) {
                        C.q_prefix_rows += C.row_cnt[m];
                    }
                }
            }
        }
    }

    // Wave 37A: Load-time F32 -> BF16 (RNE) conversion of all 12 * 4 loop controllers (54.0 MiB SLC-stream RO BO)
    {
        bool all_ctrl_f32 = true;
        for (uint32_t l = 0; l < 12u && all_ctrl_f32; ++l) {
            const auto & LP = W.loop_layers[l];
            for (uint32_t c = 0; c < 4u; ++c) {
                const ggml_tensor * td = LP.ctrl_down[c];
                const ggml_tensor * tg = LP.ctrl_gain[c];
                const ggml_tensor * tf = LP.ctrl_forget[c];
                if (!td || !tg || !tf ||
                    td->type != GGML_TYPE_F32 || tg->type != GGML_TYPE_F32 || tf->type != GGML_TYPE_F32 ||
                    !td->data || !tg->data || !tf->data ||
                    !ggml_is_contiguous(td) || !ggml_is_contiguous(tg) || !ggml_is_contiguous(tf) ||
                    td->ne[0] != 4608 || td->ne[1] != 64 ||
                    tg->ne[0] != 64   || tg->ne[1] != 2304 ||
                    tf->ne[0] != 64   || tf->ne[1] != 2304) {
                    all_ctrl_f32 = false;
                    break;
                }
            }
        }
        if (all_ctrl_f32) {
            constexpr size_t k_down_elems = 4608u * 64u;
            constexpr size_t k_up_elems   = 64u * 2304u;
            constexpr size_t k_down_bytes = k_down_elems * sizeof(uint16_t); // 589,824 B
            constexpr size_t k_up_bytes   = k_up_elems   * sizeof(uint16_t); // 294,912 B
            constexpr size_t k_total_bytes = 12u * 4u * (k_down_bytes + 2u * k_up_bytes); // 56,623,104 B (54.0 MiB)
            static_assert(k_total_bytes == 56623104u, "w37_ctrl_bf16 size mismatch");

            agx_bo * bo = agx_bo_alloc(eng->ctx->drm, k_total_bytes,
                                       AGX_BO_SLC_STREAM | AGX_BO_READONLY, "w37_ctrl_bf16");
            if (bo && bo->cpu_ptr && bo->gpu_va != 0ull) {
                auto * dst_u8  = static_cast<uint8_t *>(bo->cpu_ptr);
                size_t cur_off = 0u;
                auto convert_tensor = [&](const ggml_tensor * t, size_t n_elems, uint64_t * out_va) {
                    const auto * src = static_cast<const float *>(t->data);
                    auto *       dst = reinterpret_cast<uint16_t *>(dst_u8 + cur_off);
                    for (size_t i = 0; i < n_elems; ++i) {
                        dst[i] = agx_f32_to_bf16_rne(src[i]);
                    }
                    *out_va = bo->gpu_va + static_cast<uint64_t>(cur_off);
                    cur_off += n_elems * sizeof(uint16_t);
                };
                for (uint32_t l = 0; l < 12u; ++l) {
                    const auto & LP = W.loop_layers[l];
                    for (uint32_t c = 0; c < 4u; ++c) {
                        convert_tensor(LP.ctrl_down[c],   k_down_elems, &eng->w4_model.ctrl_down_bf16_va[l][c]);
                        convert_tensor(LP.ctrl_gain[c],   k_up_elems,   &eng->w4_model.ctrl_gain_bf16_va[l][c]);
                        convert_tensor(LP.ctrl_forget[c], k_up_elems,   &eng->w4_model.ctrl_forget_bf16_va[l][c]);
                    }
                }
                eng->w4_model.ctrl_bf16_bo    = bo;
                eng->w4_model.ctrl_bf16_valid = true;
            } else {
                if (bo) agx_bo_free(eng->ctx->drm, bo);
                AGX_LOG_WARN("agx-inkling2: w37_ctrl_bf16 BO alloc failed; falling back to F32 loop controllers");
            }
        }
    }

    eng->w4_model.bound       = true;
    eng->w4_model.tok_embd_va = tok_va;
    eng->w4_model.output_va   = out_va;
    return true;
}

// ============================================================================
// Wave 7: Fused DSpark Draft Megakernel (3-Layer Q8_0 Body + LM Head + 4-Step Markov Head)
// Collapses ~230 generic dispatches (4.76 ms) -> ~42 fused wire-speed dispatches (~2.2 ms)!
// ============================================================================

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

static bool discover_dspark_draft_cgraph(const struct ggml_cgraph * cgraph, w7_dspark_draft_graph & out) {
    if (!cgraph || cgraph->n_nodes < 64) return false;

    const bool   mk_dbg  = agx_flag_mk_debug();
    static int   dsp_fail_prints = 0;
#define W7_DSP_FAIL(...) do { \
        if (mk_dbg && dsp_fail_prints < 8) { \
            ++dsp_fail_prints; \
            std::fprintf(stderr, "[ggml-agx DSPARK MK DISCOVER FAIL] " __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
        return false; \
    } while (0)

    // Quick presence check: must have markov_w1.weight, markov_w2.weight, joint_proj.weight
    const struct ggml_tensor * fa_nodes[AGX_W7_DSPARK_MAX_LAYERS] = {};
    int                        fa_idx[AGX_W7_DSPARK_MAX_LAYERS]   = {};
    uint32_t                   n_fa = 0u;

    const struct ggml_tensor * inp_tokens       = nullptr;
    const struct ggml_tensor * inp_pos          = nullptr;
    const struct ggml_tensor * base_t           = nullptr;
    const struct ggml_tensor * hid_t            = nullptr;
    const struct ggml_tensor * lm_head_node     = nullptr;
    const struct ggml_tensor * rnn_state        = nullptr;
    const struct ggml_tensor * final_out        = nullptr;
    const struct ggml_tensor * final_h_nextn    = nullptr;
    int                        base_idx         = -1;
    int                        first_w1_idx     = -1;

    auto reg_tensor = [&](const struct ggml_tensor * t) -> bool {
        if (!t || !t->name[0]) return true;
        const char * nm = t->name;
        if      (std::strcmp(nm, "markov_w1.weight")  == 0) out.markov.markov_w1   = t;
        else if (std::strcmp(nm, "markov_w2.weight")  == 0) out.markov.markov_w2   = t;
        else if (std::strcmp(nm, "markov_w2.scale")   == 0) out.markov.markov_w2_s = t;
        else if (std::strcmp(nm, "markov_w2.bias")    == 0) out.markov.markov_w2_b = t;
        else if (std::strcmp(nm, "joint_proj.weight") == 0) out.markov.joint_proj  = t;
        else if (std::strcmp(nm, "joint_proj.bias")   == 0) out.markov.joint_proj_b = t;
        else if (std::strcmp(nm, "token_embd.weight") == 0) out.tok_embd    = t;
        else if (std::strcmp(nm, "token_embd_norm.weight") == 0 ||
                 std::strcmp(nm, "blk.0.token_embd_norm.weight") == 0) out.tok_norm = t;
        else if (std::strcmp(nm, "mask_embd.weight")  == 0) out.mask_embd   = t;
        else if (std::strcmp(nm, "output_norm.weight")== 0) out.output_norm = t;
        else if (std::strcmp(nm, "output.weight")     == 0) out.output      = t;
        else if (std::strcmp(nm, "d2t") == 0 ||
                 std::strcmp(nm, "conf_proj.weight") == 0 ||
                 std::strstr(nm, "hc_attn_fn") != nullptr ||
                 std::strstr(nm, "attn_kv_a_mqa") != nullptr ||
                 std::strstr(nm, "attn_conv_proj") != nullptr ||
                 std::strstr(nm, "ffn_conv_proj") != nullptr) {
            return false; // unsupported DSpark variant -> clean fallback
        } else {
            int blk = -1;
            const char * sfx = nullptr;
            if (w4_parse_blk_name(nm, &blk, &sfx) && blk >= 0 && blk < (int) AGX_W7_DSPARK_MAX_LAYERS) {
                auto & L = out.layers[blk];
                if      (std::strcmp(sfx, "attn_norm.weight")           == 0) L.attn_norm      = t;
                else if (std::strcmp(sfx, "attn_q.weight")              == 0) L.wq             = t;
                else if (std::strcmp(sfx, "attn_k.weight")              == 0) L.wk             = t;
                else if (std::strcmp(sfx, "attn_v.weight")              == 0) L.wv             = t;
                else if (std::strcmp(sfx, "attn_output.weight")         == 0) L.wo             = t;
                else if (std::strcmp(sfx, "attn_q_norm.weight")         == 0) L.attn_q_norm    = t;
                else if (std::strcmp(sfx, "attn_k_norm.weight")         == 0) L.attn_k_norm    = t;
                else if (std::strcmp(sfx, "post_attention_norm.weight") == 0) L.attn_post_norm = t;
                else if (std::strcmp(sfx, "post_ffw_norm.weight")       == 0) L.ffn_post_norm  = t;
                else if (std::strcmp(sfx, "layer_output_scale.weight")  == 0) L.out_scale      = t;
                else if (std::strcmp(sfx, "attn_sinks.weight")          == 0) L.attn_sinks     = t;
                else if (std::strcmp(sfx, "ffn_norm.weight")            == 0) L.ffn_norm       = t;
                else if (std::strcmp(sfx, "ffn_gate.weight")            == 0) L.ffn_gate       = t;
                else if (std::strcmp(sfx, "ffn_up.weight")              == 0) L.ffn_up         = t;
                else if (std::strcmp(sfx, "ffn_down.weight")            == 0) L.ffn_down       = t;
            }
        }
        return true;
    };

    for (int i = 0; i < cgraph->n_leafs; ++i) {
        if (!reg_tensor(cgraph->leafs[i])) return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) {
                if (!reg_tensor(n->src[s])) return false;
                if (first_w1_idx < 0 && n->src[s]->name[0] &&
                    std::strcmp(n->src[s]->name, "markov_w1.weight") == 0) {
                    first_w1_idx = i;
                }
            }
        }
        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            if (n_fa >= AGX_W7_DSPARK_MAX_LAYERS) return false;
            fa_nodes[n_fa] = n;
            fa_idx[n_fa]   = i;
            ++n_fa;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && std::strcmp(n->src[0]->name, "output.weight") == 0) {
            lm_head_node = n;
        }
        if (n->name[0]) {
            if (std::strcmp(n->name, "result_output") == 0) { base_t = n; base_idx = i; }
            else if (std::strcmp(n->name, "result_norm") == 0) hid_t = n;
            else if (std::strcmp(n->name, "attn_out_scaled") == 0) return false; // attn_value_scale not supported
        }
        if (n->op == GGML_OP_RMS_NORM && out.rms_eps == 1e-6f) {
            float eps = 0.0f;
            std::memcpy(&eps, n->op_params, sizeof(float));
            if (eps > 0.0f) out.rms_eps = eps;
        }
    }

    if (!out.markov.markov_w1 || !out.markov.markov_w2 || !out.markov.joint_proj ||
        n_fa == 0u || !base_t || !hid_t || !lm_head_node || !out.tok_embd || !out.output || !out.output_norm ||
        base_idx < 0 || first_w1_idx <= base_idx) {
        return false;
    }

    // Extract n_blocks, block_drafts, inp_tokens, rnn_state across the ENTIRE Markov tail [base_idx+1 .. n_nodes-1]
    // (Note: ggml_build_forward_expand visits w1_prev BEFORE f_rnn, so f_rnn / rnn_state has node index > first_w1_idx!)
    const struct ggml_tensor * prev_cont = nullptr;
    for (int i = base_idx + 1; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (!prev_cont && i < first_w1_idx && nd->op == GGML_OP_CONT && nd->type == GGML_TYPE_I32 &&
            nd->src[0] && nd->src[0]->op == GGML_OP_VIEW && nd->src[0]->view_src &&
            nd->src[0]->view_src->type == GGML_TYPE_I32) {
            prev_cont  = nd;
            inp_tokens = nd->src[0]->view_src;
        }
        if (!rnn_state && nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
            nd->src[0]->view_src && nd->src[0]->view_src->type == GGML_TYPE_F32 &&
            nd->src[0]->view_src->ne[0] == hid_t->ne[0] &&
            nd->src[0]->view_src->ne[1] == base_t->ne[1] &&
            nd->src[0]->view_src != hid_t) {
            rnn_state = nd->src[0]->view_src;
        }
    }
    if (!inp_tokens || !prev_cont || prev_cont->ne[0] < 1 || prev_cont->ne[0] > 4) {
        W7_DSP_FAIL("inp_tokens/prev_cont missing or n_blocks=%lld", prev_cont ? (long long) prev_cont->ne[0] : -1LL);
    }

    out.n_layers       = n_fa;
    out.n_tokens       = (uint32_t) base_t->ne[1];
    out.n_blocks       = (uint32_t) prev_cont->ne[0];
    if (out.n_tokens == 0u || out.n_tokens > 16u || (out.n_tokens % out.n_blocks) != 0u ||
        base_t->ne[1] != hid_t->ne[1] || base_t->ne[1] != inp_tokens->ne[0]) {
        W7_DSP_FAIL("token/block shape mismatch M=%u blk=%u", out.n_tokens, out.n_blocks);
    }
    out.block_drafts   = out.n_tokens / out.n_blocks;
    out.n_embd         = (uint32_t) hid_t->ne[0];
    out.n_vocab        = (uint32_t) base_t->ne[0];
    out.n_vocab_padded = (uint32_t) lm_head_node->ne[0];
    if (out.block_drafts < 2u || out.n_embd > 3072u || (out.n_embd % 4u) != 0u) {
        W7_DSP_FAIL("unsupported dims drafts=%u D=%u", out.block_drafts, out.n_embd);
    }

    // Check optional embedding scale on inp_noise_embd
    for (int i = 0; i < fa_idx[0]; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (nd && nd->name[0] && std::strcmp(nd->name, "inp_noise_embd") == 0 && nd->op == GGML_OP_SCALE) {
            float s = 0.0f, b = 0.0f;
            w4_read_scale_params(nd, &s, &b);
            if (b != 0.0f) W7_DSP_FAIL("inp_noise_embd bias != 0");
            out.embd_scale = s;
        }
    }

    // Detect sample_from_anchor, final_out, final_h_nextn, and softcap in [base_idx+1 .. n_nodes-1]
    // NOTE: ggml_build_forward_expand expands res->t_h_nextn BEFORE res->t_logits, so scan ALL
    //       tail nodes for CONT(PERMUTE(...)) rather than assuming n_exec - 2!
    bool sample_from_anchor = true;
    float softcap = 0.0f;
    for (int i = base_idx + 1; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
            nd->src[0]->view_src == base_t && nd->src[0]->view_offs == 0) {
            sample_from_anchor = false;
        }
        if (nd->op == GGML_OP_CONT && nd->type == GGML_TYPE_F32 &&
            nd->src[0] && nd->src[0]->op == GGML_OP_PERMUTE) {
            if (ggml_nelements(nd) == (int64_t) out.n_vocab * out.n_tokens) {
                final_out = nd;
            } else if (rnn_state && ggml_nelements(nd) == (int64_t) out.n_embd * out.n_tokens) {
                final_h_nextn = nd;
            }
        }
        if (softcap == 0.0f && i >= first_w1_idx && i + 2 < cgraph->n_nodes) {
            const struct ggml_tensor * s0 = cgraph->nodes[i];
            const struct ggml_tensor * u1 = cgraph->nodes[i + 1];
            const struct ggml_tensor * s2 = cgraph->nodes[i + 2];
            if (s0 && u1 && s2 &&
                s0->op == GGML_OP_SCALE && s0->ne[0] == (int64_t) out.n_vocab &&
                u1->op == GGML_OP_UNARY && ggml_get_unary_op(u1) == GGML_UNARY_OP_TANH &&
                s2->op == GGML_OP_SCALE && u1->src[0] == s0 && s2->src[0] == u1) {
                float cap = 0.0f, b = 0.0f;
                w4_read_scale_params(s2, &cap, &b);
                if (cap > 0.0f && b == 0.0f) softcap = cap;
            }
        }
    }
    if (!final_out || (rnn_state && !final_h_nextn)) {
        W7_DSP_FAIL("missing final_out=%d final_h_nextn=%d (rnn=%d)", !!final_out, !!final_h_nextn, !!rnn_state);
    }

    // Per-layer discovery: weights, RoPE, K/V SET_ROWS, FLASH_ATTN_EXT, GLU
    for (uint32_t il = 0u; il < n_fa; ++il) {
        auto & L = out.layers[il];
        if (!L.attn_norm || !L.wq || !L.wk || !L.wo || !L.attn_q_norm || !L.attn_k_norm ||
            !L.ffn_norm || !L.ffn_gate || !L.ffn_up || !L.ffn_down) {
            W7_DSP_FAIL("layer %u missing required weight", il);
        }
        if (L.attn_norm->type != GGML_TYPE_F32 || L.attn_q_norm->type != GGML_TYPE_F32 ||
            L.attn_k_norm->type != GGML_TYPE_F32 || L.ffn_norm->type != GGML_TYPE_F32 ||
            (L.attn_post_norm && L.attn_post_norm->type != GGML_TYPE_F32) ||
            (L.ffn_post_norm  && L.ffn_post_norm->type  != GGML_TYPE_F32) ||
            (L.out_scale      && L.out_scale->type      != GGML_TYPE_F32)) {
            W7_DSP_FAIL("layer %u non-F32 norm/scale", il);
        }

        const struct ggml_tensor * fa   = fa_nodes[il];
        const struct ggml_tensor * q_in = fa->src[0];
        const struct ggml_tensor * k_l  = fa->src[1];
        const struct ggml_tensor * v_l  = fa->src[2];
        const struct ggml_tensor * m_in = fa->src[3];
        const struct ggml_tensor * s_in = fa->src[4];
        if (!q_in || !k_l || !v_l) W7_DSP_FAIL("layer %u fa missing src", il);
        if ((k_l->type != GGML_TYPE_F16 && k_l->type != GGML_TYPE_Q8_0) || k_l->type != v_l->type) {
            W7_DSP_FAIL("layer %u kv type k=%d v=%d", il, (int) k_l->type, (int) v_l->type);
        }
        if (il == 0u) {
            out.head_dim  = (uint32_t) q_in->ne[0];
            out.n_head_q  = (uint32_t) q_in->ne[2];
            out.n_head_kv = (uint32_t) k_l->ne[2];
            out.n_ff      = (uint32_t) L.ffn_gate->ne[1];
            if (out.head_dim > 256u || (out.head_dim % 32u) != 0u || out.n_head_kv == 0u ||
                (out.n_head_q % out.n_head_kv) != 0u) {
                W7_DSP_FAIL("unsupported head dims hd=%u Hq=%u Hkv=%u", out.head_dim, out.n_head_q, out.n_head_kv);
            }
        } else if ((uint32_t) q_in->ne[0] != out.head_dim || (uint32_t) q_in->ne[2] != out.n_head_q ||
                   (uint32_t) k_l->ne[2] != out.n_head_kv || (uint32_t) L.ffn_gate->ne[1] != out.n_ff) {
            W7_DSP_FAIL("layer %u heterogeneous dims", il);
        }

        L.kv_is_q8 = (k_l->type == GGML_TYPE_Q8_0);
        L.k_va     = agx_tensor_gpu_va(k_l);
        L.v_va     = agx_tensor_gpu_va(v_l);
        L.k_nb1    = (uint32_t) k_l->nb[1];
        L.k_nb2    = (uint32_t) k_l->nb[2];
        L.v_nb1    = (uint32_t) v_l->nb[1];
        L.v_nb2    = (uint32_t) v_l->nb[2];
        L.n_kv     = (uint32_t) k_l->ne[1];
        if (!L.k_va || !L.v_va) W7_DSP_FAIL("layer %u missing kv VA", il);
        if (m_in) {
            if (m_in->type != GGML_TYPE_F16 && m_in->type != GGML_TYPE_F32) {
                W7_DSP_FAIL("layer %u unsupported mask type=%d", il, (int) m_in->type);
            }
            L.kq_mask_va  = agx_tensor_gpu_va(m_in);
            L.kq_mask_nb1 = (uint32_t) m_in->nb[1];
            L.kq_mask_nb2 = (m_in->ne[2] > 1) ? (uint32_t) m_in->nb[2] : 0u;
            L.kq_mask_ne2 = (uint32_t) std::max<int64_t>(1, m_in->ne[2]);
            L.kq_mask_f16 = (m_in->type == GGML_TYPE_F16);
            if (!L.kq_mask_va) W7_DSP_FAIL("layer %u missing mask VA", il);
        }
        if (s_in) {
            L.sinks_va = agx_tensor_gpu_va(s_in);
            if (!L.sinks_va) W7_DSP_FAIL("layer %u missing sinks VA", il);
        }
        std::memcpy(&L.kq_scale,      (const char *) fa->op_params + 0, sizeof(float));
        std::memcpy(&L.max_bias,      (const char *) fa->op_params + 4, sizeof(float));
        std::memcpy(&L.logit_softcap, (const char *) fa->op_params + 8, sizeof(float));

        // Hadamard rotation checks (exact block size: 64 or 128!)
        const struct ggml_tensor * q_root = w4_strip_views(q_in);
        if (q_root && q_root->op == GGML_OP_MUL_MAT &&
            ggml_get_op_params_i32(q_root, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            const uint32_t rd = (q_root->src[0]) ? (uint32_t) q_root->src[0]->ne[0] : 128u;
            if ((rd != 64u && rd != 128u) || out.head_dim != 128u) {
                W7_DSP_FAIL("layer %u unsupported k_rot_dim=%u (hd=%u)", il, rd, out.head_dim);
            }
            L.has_k_rot = true;
            L.k_rot_dim = rd;
        }
        for (int j = fa_idx[il] + 1; j < std::min(cgraph->n_nodes, fa_idx[il] + 8); ++j) {
            const struct ggml_tensor * cand = cgraph->nodes[j];
            if (cand && cand->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(cand, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                const struct ggml_tensor * s1 = w4_strip_views(cand->src[1]);
                if (s1 == fa || (s1 && s1->op == GGML_OP_CONT && w4_strip_views(s1->src[0]) == fa)) {
                    const uint32_t rd = (cand->src[0]) ? (uint32_t) cand->src[0]->ne[0] : 128u;
                    L.has_v_rot = true;
                    L.v_rot_dim = rd;
                    break;
                }
            }
        }
        if (L.has_v_rot && (L.v_rot_dim != 64u || out.head_dim != 128u)) {
            W7_DSP_FAIL("layer %u v_rot_dim=%u on draft unsupported (only 64 supported)", il, L.v_rot_dim);
        }

        // Scan window [win_beg, win_end) for RoPE, K/V SET_ROWS, and GLU
        const int win_beg = (il == 0u) ? 0 : fa_idx[il - 1u];
        const int win_end = (il + 1u < n_fa) ? fa_idx[il + 1u] : base_idx;
        const uint64_t k_size_B = (uint64_t) ggml_nbytes(k_l);
        const uint64_t v_size_B = (uint64_t) ggml_nbytes(v_l);
        const int64_t  kv_dim   = (int64_t) out.n_head_kv * out.head_dim;

        bool found_glu = false;
        for (int j = win_beg; j < win_end; ++j) {
            const struct ggml_tensor * nd = cgraph->nodes[j];
            if (!nd) continue;
            if (j < fa_idx[il] && nd->op == GGML_OP_ROPE && !L.has_rope) {
                const uint32_t mode = (uint32_t) ggml_get_op_params_i32(nd, 2);
                if (mode & 8u) W7_DSP_FAIL("layer %u M-RoPE unsupported", il);
                L.has_rope    = true;
                L.rope_n_dims = (uint32_t) ggml_get_op_params_i32(nd, 1);
                L.rope_mode   = mode;
                float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                std::memcpy(&freq_base,   (const char *) nd->op_params + 20, sizeof(float));
                std::memcpy(&freq_scale,  (const char *) nd->op_params + 24, sizeof(float));
                std::memcpy(&attn_factor, (const char *) nd->op_params + 32, sizeof(float));
                L.theta_scale  = std::pow(freq_base, -2.0f / (float) L.rope_n_dims);
                L.freq_scale   = freq_scale;
                L.attn_factor  = attn_factor;
                L.rope_freq_va = nd->src[2] ? agx_tensor_gpu_va(nd->src[2]) : 0ull;
                if (nd->src[1]) inp_pos = nd->src[1];
            }
            if (j < fa_idx[il] && nd->op == GGML_OP_SET_ROWS && nd->src[0] && nd->src[1]) {
                if (!L.k_store_va && w4_tensor_in_va_range(nd, L.k_va, k_size_B) && nd->ne[0] == kv_dim) {
                    L.k_store_va   = agx_tensor_gpu_va(nd);
                    L.k_store_nb1  = (uint32_t) nd->nb[1];
                    L.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    L.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    L.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                } else if (!L.v_store_va && w4_tensor_in_va_range(nd, L.v_va, v_size_B) && nd->ne[0] == kv_dim) {
                    L.v_store_va   = agx_tensor_gpu_va(nd);
                    L.v_store_nb1  = (uint32_t) nd->nb[1];
                    L.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    L.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    L.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                }
            }
            if (j > fa_idx[il] && !found_glu) {
                if (nd->op == GGML_OP_GLU && nd->ne[0] == (int64_t) out.n_ff) {
                    L.glu_op = (uint32_t) ggml_get_glu_op(nd);
                    if (ggml_get_op_params_i32(nd, 1) != 0) W7_DSP_FAIL("layer %u swapped GLU", il);
                    std::memcpy(&L.glu_alpha, (const char *) nd->op_params + 8,  sizeof(float));
                    std::memcpy(&L.glu_limit, (const char *) nd->op_params + 12, sizeof(float));
                    found_glu = true;
                } else if (nd->op == GGML_OP_MUL && nd->ne[0] == (int64_t) out.n_ff &&
                           nd->src[0] && nd->src[0]->op == GGML_OP_UNARY) {
                    const enum ggml_unary_op uop = ggml_get_unary_op(nd->src[0]);
                    if      (uop == GGML_UNARY_OP_SILU)       { L.glu_op = 2u; found_glu = true; }
                    else if (uop == GGML_UNARY_OP_GELU)       { L.glu_op = 1u; found_glu = true; }
                    else if (uop == GGML_UNARY_OP_GELU_QUICK) { L.glu_op = 5u; found_glu = true; }
                }
            }
        }
        if (!L.k_store_va || !L.v_store_va || !L.k_idxs_va || !L.v_idxs_va || !found_glu) {
            W7_DSP_FAIL("layer %u missing kv store or glu (ks=%d vs=%d glu=%d)",
                        il, !!L.k_store_va, !!L.v_store_va, (int) found_glu);
        }
    }

    // Verify no unexpected SET_ROWS or OUTPUT tensors exist in the graph.
    // Accept backend-sampling TOP_K + GET_ROWS (top_k_rows) OUTPUT pairs on rows of final_out (or PAD(final_out))!
    auto trace_final_out_row = [&](const struct ggml_tensor * t, uint32_t * out_row) -> bool {
        uint64_t total_offs = 0;
        const struct ggml_tensor * cur = t;
        while (cur && (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_VIEW ||
                       cur->op == GGML_OP_PERMUTE || cur->op == GGML_OP_TRANSPOSE)) {
            if (cur->op == GGML_OP_VIEW) total_offs += (uint64_t) cur->view_offs;
            cur = cur->src[0];
        }
        if (!cur) return false;
        const bool is_final = (cur == final_out) ||
                              (cur->op == GGML_OP_PAD && w4_strip_views(cur->src[0]) == final_out);
        if (!is_final) return false;
        const uint64_t row_bytes = (uint64_t) out.n_vocab * sizeof(float);
        if (row_bytes == 0 || (total_offs % row_bytes) != 0) return false;
        const uint64_t r = total_offs / row_bytes;
        if (r >= (uint64_t) out.n_tokens) return false;
        *out_row = (uint32_t) r;
        return true;
    };

    out.topk_rows.assign(out.n_tokens, agx_w7_dspark_topk_entry{ 0ull, 0ull, 0ull });
    out.has_any_topk = false;
    std::vector<const struct ggml_tensor *> topk_nodes(out.n_tokens, nullptr);

    uint32_t total_set_rows = 0u;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_SET_ROWS) ++total_set_rows;
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            const struct ggml_tensor * root = w4_strip_views(nd);
            if (root == final_out || root == final_h_nextn || root == hid_t || root == base_t) {
                continue;
            }
            if (nd->op == GGML_OP_TOP_K && nd->type == GGML_TYPE_I32 &&
                nd->ne[0] >= 1 && nd->ne[0] <= 64 && ggml_nelements(nd) == nd->ne[0]) {
                uint32_t r = 0u;
                const uint64_t va = agx_tensor_gpu_va(nd);
                if (va != 0ull && trace_final_out_row(nd->src[0], &r) && topk_nodes[r] == nullptr) {
                    topk_nodes[r]         = nd;
                    out.topk_rows[r].ids_va = va;
                    out.topk_rows[r].k_u64  = (uint64_t) nd->ne[0];
                    out.has_any_topk      = true;
                    continue;
                }
            }
            if (nd->op == GGML_OP_GET_ROWS && nd->type == GGML_TYPE_F32 && nd->src[1]) {
                uint32_t r = 0u;
                const uint64_t va = agx_tensor_gpu_va(nd);
                if (va != 0ull && trace_final_out_row(nd->src[0], &r) &&
                    topk_nodes[r] != nullptr && w4_strip_views(nd->src[1]) == topk_nodes[r] &&
                    ggml_nelements(nd) == (int64_t) out.topk_rows[r].k_u64 &&
                    out.topk_rows[r].vals_va == 0ull) {
                    out.topk_rows[r].vals_va = va;
                    continue;
                }
            }
            W7_DSP_FAIL("unexpected OUTPUT '%s' op=%d", nd->name, (int) nd->op);
        }
    }
    if (total_set_rows != 2u * n_fa) {
        W7_DSP_FAIL("unexpected SET_ROWS count=%u != %u", total_set_rows, 2u * n_fa);
    }

    out.inp_tokens_va    = agx_tensor_gpu_va(inp_tokens);
    out.inp_pos_va       = inp_pos ? agx_tensor_gpu_va(inp_pos) : 0ull;
    out.rnn_state_va     = rnn_state ? agx_tensor_gpu_va(rnn_state) : 0ull;
    out.result_norm_va   = agx_tensor_gpu_va(hid_t);
    out.lm_head_pad_va   = agx_tensor_gpu_va(lm_head_node);
    out.final_out_va     = agx_tensor_gpu_va(final_out);
    out.final_h_nextn_va = final_h_nextn ? agx_tensor_gpu_va(final_h_nextn) : 0ull;
    if (!out.inp_tokens_va || !out.final_out_va || !out.lm_head_pad_va ||
        (rnn_state && (!out.rnn_state_va || !out.final_h_nextn_va))) {
        W7_DSP_FAIL("missing core GPU VA");
    }

    // Check if lm_head_pad_va overlaps final_out_va (gallocr reuse)
    const uint64_t lm_sz = (uint64_t) ggml_nbytes(lm_head_node);
    const uint64_t fo_sz = (uint64_t) ggml_nbytes(final_out);
    out.lm_pad_aliases_out =
        !(out.lm_head_pad_va + lm_sz <= out.final_out_va || out.final_out_va + fo_sz <= out.lm_head_pad_va) ||
        ((base_t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
    out.lm_head_prec_f32 = (ggml_prec_get_acc(lm_head_node) == GGML_PREC_F32 ||
                            ggml_prec_get_src(lm_head_node, 0) == GGML_PREC_F32 ||
                            ggml_prec_get_src(lm_head_node, 1) == GGML_PREC_F32);

    // Populate Markov head descriptor
    out.markov.n_embd             = out.n_embd;
    out.markov.rank               = (uint32_t) out.markov.markov_w1->ne[0];
    out.markov.n_vocab            = out.n_vocab;
    out.markov.block_size         = out.block_drafts;
    out.markov.sample_from_anchor = sample_from_anchor;
    out.markov.has_f_rnn          = (rnn_state != nullptr);
    out.markov.softcap            = softcap;
    out.markov.rms_eps            = out.rms_eps;
    if (out.markov.rank == 0u || out.markov.rank > 512u) {
        W7_DSP_FAIL("unsupported markov rank=%u", out.markov.rank);
    }

#undef W7_DSP_FAIL
    return true;
}

static void ensure_w51_dspark_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler || eng->w51_dspark_compiled) return;
    eng->w51_dspark_compiled = true;
    const uint32_t mask = agx_w51_dspark_mask();
    if (mask == 0u) return;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_glsl = [&](const char * name, const char * src, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_glsl(comp, name, src, opts);
    };

    if (mask & 0x01u) {
        eng->k_w51_dspark_lm_nvfp4_m4 = compile_glsl("agx_w51_dspark_lm_nvfp4_m4", k_glsl_w51_dspark_lm_nvfp4_m4, nullptr);
    }
    if (mask & 0x02u) {
        eng->k_w51_dspark_w2_q4 = compile_glsl("agx_w51_dspark_w2_q4", k_glsl_w51_dspark_w2_q4, "PLANAR_W2=0");
    }
}

static void ensure_w53_dspark_kernels(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->compiler || eng->w53_dspark_compiled) return;
    eng->w53_dspark_compiled = true;
    const uint32_t mask = agx_w53_dspark_mask();
    if (mask == 0u) return;

    agx_compiler * comp = eng->ctx->compiler;
    auto compile_glsl = [&](const char * name, const char * src, const char * def) -> const agx_kernel * {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        if (def && def[0]) opts.defines.emplace_back(def);
        return agx_compiler_compile_glsl(comp, name, src, opts);
    };

    if (mask & 0x01u) {
        eng->k_w53_dspark_w2_q4 = compile_glsl("agx_w53_dspark_w2_q4", k_glsl_w53_dspark_w2_q4, nullptr);
    }
    if (mask & 0x02u) {
        eng->k_w53_dspark_gate_up_m4 = compile_glsl("agx_w53_dspark_gate_up_m4", k_glsl_w53_dspark_gate_up, "BATCH_CAP=4");
        eng->k_w53_dspark_gate_up_m8 = compile_glsl("agx_w53_dspark_gate_up_m8", k_glsl_w53_dspark_gate_up, "BATCH_CAP=8");
    }
    if (mask & 0x04u) {
        eng->k_w53_dspark_gemv_res_norm_m4 = compile_glsl("agx_w53_dspark_gemv_res_norm_m4", k_glsl_w53_dspark_gemv_res_norm, "BATCH_CAP=4");
        eng->k_w53_dspark_gemv_res_norm_m8 = compile_glsl("agx_w53_dspark_gemv_res_norm_m8", k_glsl_w53_dspark_gemv_res_norm, "BATCH_CAP=8");
    }
    if (mask & 0x08u) {
        eng->k_w53_dspark_qkv_rope_m4 = compile_glsl("agx_w53_dspark_qkv_rope_m4", k_glsl_w53_dspark_qkv_rope_fused, "BATCH_CAP=4");
    }
}

static void ensure_w8_dspark_draft_bound(agx_backend_context *         ctx,
                                         agx_inkling2_engine *         eng,
                                         const w7_dspark_draft_graph & G) {
    if (!ctx || !eng || !eng->k_w8_dspark_prep || G.n_layers == 0u) return;
    auto & B = eng->dspark_bound;
    const uint64_t cur_w2_va = G.markov.markov_w2 ? agx_tensor_gpu_va(G.markov.markov_w2) : 0ull;
    const uint64_t cur_wq0   = G.layers[0].wq ? agx_tensor_gpu_va(G.layers[0].wq) : 0ull;
    if (B.draft_bound && B.w2_src_va == cur_w2_va && B.w2_n_vocab == G.n_vocab && B.wq_src_va[0] == cur_wq0) {
        return;
    }

    if (B.w2_q4_bo) {
        agx_bo_free(ctx->drm, B.w2_q4_bo);
        B.w2_q4_bo = nullptr;
    }
    for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
        if (B.w_qkv_bo[i]) {
            agx_bo_free(ctx->drm, B.w_qkv_bo[i]);
            B.w_qkv_bo[i] = nullptr;
        }
        B.wq_src_va[i]  = 0ull;
        B.w_qkv_rows[i] = 0u;
    }
    B.w2_src_va   = cur_w2_va;
    B.w2_n_vocab  = G.n_vocab;
    B.draft_bound = true;

    struct prep_job {
        agx_w8_dspark_prep_push pc;
        uint32_t                grid_x;
    };
    std::vector<prep_job> jobs;

    // 1. SLC-Pinned Q4_32 markov_w2 (28.81 MB < 48 MiB SLC -> 1.64 TB/s across Markov steps!)
    uint32_t w2_rb = 0;
    const uint32_t w2_wt = agx_inkling2_tensor_wtype(G.markov.markov_w2, &w2_rb);
    if (G.markov.markov_w2 && G.markov.rank == 256u && w2_wt <= 2u && G.n_vocab > 0u && G.n_vocab <= 204800u) {
        const size_t w2_bytes = agx_align_up((size_t) G.n_vocab * AGX_W8_Q4_32_R256_ROW_BYTES, AGX_CACHE_LINE_BYTES);
        B.w2_q4_bo = agx_bo_alloc(ctx->drm, w2_bytes, AGX_BO_SLC_PIN, "dspark-w2-q4-slc");
        if (B.w2_q4_bo) {
            prep_job jb{};
            jb.pc.src0_va = cur_w2_va;
            jb.pc.dst_va  = B.w2_q4_bo->gpu_va;
            jb.pc.op      = 0u;
            jb.pc.n0      = G.n_vocab;
            jb.pc.n1      = w2_wt;
            jb.pc.n2      = w2_rb;
            jb.grid_x     = (G.n_vocab + 31u) / 32u;
            jobs.push_back(jb);
        }
    }

    // 2. Coalesced [wq; wk; wv] (or [wq; wk]) Q8_0_8BLK per draft layer (AGX_BO_SLC_STREAM -> never evicts w2!)
    if ((G.n_embd % 256u) == 0u) {
        const uint32_t row_bytes  = (G.n_embd / 256u) * AGX_Q8_0_CHUNK_BYTES;
        const uint32_t row_uvec4s = row_bytes / 16u;
        for (uint32_t il = 0u; il < G.n_layers && il < AGX_W7_DSPARK_MAX_LAYERS; ++il) {
            const auto & L = G.layers[il];
            B.wq_src_va[il] = L.wq ? agx_tensor_gpu_va(L.wq) : 0ull;
            const bool ok_qk = L.wq && L.wk &&
                               L.wq->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wq) &&
                               L.wk->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wk) &&
                               L.wq->ne[0] == (int64_t) G.n_embd && L.wk->ne[0] == (int64_t) G.n_embd;
            const bool ok_v  = (!L.wv) || (L.wv->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wv) &&
                                           L.wv->ne[0] == (int64_t) G.n_embd);
            if (!ok_qk || !ok_v) continue;
            const uint32_t n0  = (uint32_t) L.wq->ne[1];
            const uint32_t n1  = (uint32_t) L.wk->ne[1];
            const uint32_t n2  = L.wv ? (uint32_t) L.wv->ne[1] : 0u;
            const uint32_t tot = n0 + n1 + n2;
            const size_t   sz  = agx_align_up((size_t) tot * row_bytes, AGX_CACHE_LINE_BYTES);
            B.w_qkv_bo[il] = agx_bo_alloc(ctx->drm, sz, AGX_BO_SLC_STREAM, "dspark-wqkv-coal");
            if (B.w_qkv_bo[il]) {
                B.w_qkv_rows[il] = tot;
                prep_job jb{};
                jb.pc.src0_va    = agx_tensor_gpu_va(L.wq);
                jb.pc.src1_va    = agx_tensor_gpu_va(L.wk);
                jb.pc.src2_va    = L.wv ? agx_tensor_gpu_va(L.wv) : 0ull;
                jb.pc.dst_va     = B.w_qkv_bo[il]->gpu_va;
                jb.pc.op         = 1u;
                jb.pc.n0         = n0;
                jb.pc.n1         = n1;
                jb.pc.n2         = n2;
                jb.pc.row_uvec4s = row_uvec4s;
                jb.grid_x        = (tot * row_uvec4s + 255u) / 256u;
                jobs.push_back(jb);
            }
        }
    }

    if (!jobs.empty()) {
        agx_cdm_stream_reset(ctx->stream);
        bool ok = true;
        for (size_t j = 0; j < jobs.size(); ++j) {
            const agx_barrier_mode bar = (j + 1u == jobs.size()) ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE;
            if (!agx_cdm_dispatch(ctx->stream, eng->k_w8_dspark_prep, jobs[j].grid_x, 1u, 1u,
                                  &jobs[j].pc, sizeof(jobs[j].pc), bar)) {
                ok = false;
                break;
            }
        }
        if (!ok || agx_cdm_submit(ctx->stream, true, nullptr) != 0) {
            AGX_LOG_WARN("ensure_w8_dspark_draft_bound: GPU prep submit failed; falling back to uncoalesced/BF16");
            if (B.w2_q4_bo) {
                agx_bo_free(ctx->drm, B.w2_q4_bo);
                B.w2_q4_bo = nullptr;
            }
            for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
                if (B.w_qkv_bo[i]) {
                    agx_bo_free(ctx->drm, B.w_qkv_bo[i]);
                    B.w_qkv_bo[i] = nullptr;
                }
                B.w_qkv_rows[i] = 0u;
            }
        }
    }
}

// ============================================================================
// Wave 8: Fused 3-Stage DSpark Inject Graph (`build_inject_ctx_mix` -> 5 disp!)
// Kills the 28-dispatch 0.75 ms mystery submit between Target Verify & Draft!
// ============================================================================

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

static bool discover_dspark_inject_cgraph(const struct ggml_cgraph * cgraph, w8_dspark_inject_graph & out) {
    if (!cgraph || cgraph->n_nodes < 8 || cgraph->n_nodes > 128) return false;

    const bool   inj_dbg = agx_flag_mk_debug();
    static uint32_t inj_fail_logs = 0u;
    auto inj_fail = [&](const char * reason) -> bool {
        if (inj_dbg && inj_fail_logs < 8u) {
            ++inj_fail_logs;
            std::fprintf(stderr, "[ggml-agx DSPARK INJECT SKIP] n_nodes=%d M=%u reason=%s\n",
                         cgraph->n_nodes, out.n_tokens, reason);
        }
        return false;
    };

    constexpr uint32_t max_inject_m = 65535u;

    int max_blk = -1;
    const struct ggml_tensor * feats_node = nullptr;
    const struct ggml_tensor * f_rnn_node = nullptr;

    auto reg_t = [&](const struct ggml_tensor * t) -> bool {
        if (!t || !t->name[0]) return true;
        const char * nm = t->name;
        if      (std::strcmp(nm, "markov_ctx_mix.weight")  == 0) out.markov_ctx_mix  = t;
        else if (std::strcmp(nm, "markov_ctx_norm.weight") == 0) out.markov_ctx_norm = t;
        else {
            int blk = -1;
            const char * sfx = nullptr;
            if (w4_parse_blk_name(nm, &blk, &sfx)) {
                if (blk < 0 || blk >= (int) AGX_W7_DSPARK_MAX_LAYERS) {
                    if (std::strstr(sfx, "ctx_") != nullptr) return false;
                    return true;
                }
                auto & L = out.layers[blk];
                bool hit = true;
                if      (std::strcmp(sfx, "ctx_mix.weight")         == 0) L.ctx_mix    = t;
                else if (std::strcmp(sfx, "ctx_norm.weight")        == 0) L.ctx_norm   = t;
                else if (std::strcmp(sfx, "attn_k_ctx.weight")      == 0) L.wk_ctx     = t;
                else if (std::strcmp(sfx, "attn_v_ctx.weight")      == 0) L.wv_ctx     = t;
                else if (std::strcmp(sfx, "attn_k_ctx_norm.weight") == 0) L.k_ctx_norm = t;
                else hit = false;
                if (hit && blk > max_blk) max_blk = blk;
            }
        }
        return true;
    };

    for (int i = 0; i < cgraph->n_leafs; ++i) {
        if (!reg_t(cgraph->leafs[i])) return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_FLASH_ATTN_EXT) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] && !reg_t(nd->src[s])) return false;
        }
        if (nd->name[0]) {
            if (std::strcmp(nd->name, "inp_target_features") == 0) feats_node = nd;
            else if (std::strcmp(nd->name, "f_rnn") == 0)          f_rnn_node = nd;
        }
        if (nd->op == GGML_OP_RMS_NORM && out.rms_eps == 1e-6f) {
            float eps = 0.0f;
            std::memcpy(&eps, nd->op_params, sizeof(float));
            if (eps > 0.0f) out.rms_eps = eps;
        }
    }

    if (max_blk < 0 || !out.layers[0].ctx_mix || !out.layers[0].wk_ctx || !feats_node) {
        return false;
    }
    out.n_layers = (uint32_t) (max_blk + 1);
    if (out.n_layers > 3u) return inj_fail("n_layers > 3");

    if (!f_rnn_node && out.markov_ctx_norm) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (nd && nd->op == GGML_OP_MUL &&
                (nd->src[0] == out.markov_ctx_norm || nd->src[1] == out.markov_ctx_norm)) {
                f_rnn_node = nd;
                break;
            }
        }
    }

    // Unwrap inp_target_features: CONT(PERMUTE(RESHAPE_3D(feats_raw, n_embd, n_target, n_tokens), 1, 0, 2, 3))
    if (feats_node->op != GGML_OP_CONT || !feats_node->src[0] || feats_node->src[0]->op != GGML_OP_PERMUTE) {
        return inj_fail("feats_node not CONT(PERMUTE)");
    }
    const struct ggml_tensor * perm = feats_node->src[0];
    if (ggml_get_op_params_i32(perm, 0) != 1 || ggml_get_op_params_i32(perm, 1) != 0 ||
        ggml_get_op_params_i32(perm, 2) != 2 || ggml_get_op_params_i32(perm, 3) != 3) {
        return inj_fail("perm axes mismatch");
    }
    out.n_target = (uint32_t) feats_node->ne[0];
    out.n_embd   = (uint32_t) feats_node->ne[1];
    out.n_tokens = (uint32_t) feats_node->ne[2];
    if (out.n_tokens == 0u || out.n_tokens > max_inject_m ||
        out.n_target == 0u || out.n_target > 16u ||
        out.n_embd == 0u || out.n_embd > 3072u || (out.n_embd % 4u) != 0u) {
        return inj_fail("dims out of range");
    }

    const struct ggml_tensor * feats_raw = w4_strip_views(perm->src[0]);
    if (!feats_raw || feats_raw->type != GGML_TYPE_F32) return inj_fail("feats_raw not F32");
    if (feats_raw->op == GGML_OP_GET_ROWS) {
        const struct ggml_tensor * src_tbl = feats_raw->src[0];
        const struct ggml_tensor * rows_id = feats_raw->src[1];
        if (!src_tbl || !rows_id || src_tbl->type != GGML_TYPE_F32 || rows_id->type != GGML_TYPE_I32 ||
            rows_id->nb[0] != sizeof(int32_t) ||
            src_tbl->nb[0] != sizeof(float) || (src_tbl->nb[1] % 16u) != 0u ||
            src_tbl->ne[0] != (int64_t) out.n_embd * out.n_target || rows_id->ne[0] != (int64_t) out.n_tokens) {
            return inj_fail("feats GET_ROWS shape/stride");
        }
        out.feat_src_va  = agx_tensor_gpu_va(src_tbl);
        out.embd_rows_va = agx_tensor_gpu_va(rows_id);
        out.feat_row_f32 = (uint32_t) (src_tbl->nb[1] / sizeof(float));
        if (!out.feat_src_va || !out.embd_rows_va) return inj_fail("feats GET_ROWS null va");
    } else if (feats_raw->op == GGML_OP_NONE) {
        if (feats_raw->nb[0] != sizeof(float) || (feats_raw->nb[1] % 16u) != 0u ||
            feats_raw->ne[0] != (int64_t) out.n_embd * out.n_target || feats_raw->ne[1] != (int64_t) out.n_tokens) {
            return inj_fail("feats NONE shape/stride");
        }
        out.feat_src_va  = agx_tensor_gpu_va(feats_raw);
        out.embd_rows_va = 0ull;
        out.feat_row_f32 = (uint32_t) (feats_raw->nb[1] / sizeof(float));
        if (!out.feat_src_va) return inj_fail("feats NONE null va");
    } else {
        return inj_fail("feats_raw unexpected op");
    }

    if (out.markov_ctx_mix || out.markov_ctx_norm || f_rnn_node) {
        if (!out.markov_ctx_mix || !out.markov_ctx_norm || !f_rnn_node ||
            out.markov_ctx_norm->type != GGML_TYPE_F32 ||
            f_rnn_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(f_rnn_node) ||
            ggml_nelements(f_rnn_node) != (int64_t) out.n_embd * (int64_t) out.n_tokens) {
            return inj_fail("f_rnn shape/type");
        }
        uint32_t rb_tmp = 0;
        if (agx_inkling2_tensor_wtype(out.markov_ctx_mix, &rb_tmp) > 2u) return inj_fail("markov_ctx_mix wtype");
        out.has_f_rnn = true;
        out.f_rnn_va  = agx_tensor_gpu_va(f_rnn_node);
        if (!out.f_rnn_va) return inj_fail("f_rnn null va");
    }

    for (uint32_t il = 0u; il < out.n_layers; ++il) {
        const auto & L = out.layers[il];
        if (!L.ctx_mix || !L.ctx_norm || !L.wk_ctx || !L.k_ctx_norm) return inj_fail("layer weights missing");
        if (L.ctx_norm->type != GGML_TYPE_F32 || L.k_ctx_norm->type != GGML_TYPE_F32) return inj_fail("layer norm not F32");
        uint32_t rb_tmp = 0;
        if (agx_inkling2_tensor_wtype(L.ctx_mix, &rb_tmp) > 2u) return inj_fail("ctx_mix wtype");
        const uint32_t hd = (uint32_t) L.k_ctx_norm->ne[0];
        if (hd == 0u || hd > 256u || (hd % 32u) != 0u || (L.wk_ctx->ne[1] % hd) != 0) return inj_fail("head_dim invalid");
        const uint32_t hkv = (uint32_t) (L.wk_ctx->ne[1] / hd);
        if (L.wv_ctx && L.wv_ctx->ne[1] != L.wk_ctx->ne[1]) return inj_fail("wv_ctx rows mismatch");
        if (il == 0u) {
            out.head_dim  = hd;
            out.n_head_kv = hkv;
        } else if (hd != out.head_dim || hkv != out.n_head_kv) {
            return inj_fail("layer head mismatch");
        }
    }

    // Trace all SET_ROWS nodes back to their originating blk.<il>.attn_{k,v}_ctx.weight!
    const int64_t kv_dim = (int64_t) out.n_head_kv * out.head_dim;
    bool have_global_rope = false;
    uint32_t total_set_rows = 0u;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            if (nd->op != GGML_OP_SET_ROWS && w4_strip_views(nd) != f_rnn_node) {
                return inj_fail("unexpected OUTPUT node");
            }
        }
        if (nd->op != GGML_OP_SET_ROWS) continue;
        ++total_set_rows;
        if (!nd->src[0] || !nd->src[1] || nd->ne[0] != kv_dim) return inj_fail("SET_ROWS ne0 mismatch");
        if (nd->type != GGML_TYPE_F16 && nd->type != GGML_TYPE_Q8_0) return inj_fail("SET_ROWS dst type");
        if (nd->src[1]->type != GGML_TYPE_I64 && nd->src[1]->type != GGML_TYPE_I32) return inj_fail("SET_ROWS idxs type");

        bool has_rot = false;
        uint32_t rot_dim = 0u;
        const struct ggml_tensor * rope_nd = nullptr;
        const struct ggml_tensor * t = w4_strip_views(nd->src[0]);
        if (t && t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            if (out.head_dim != 128u) return inj_fail("FWHT head_dim != 128");
            rot_dim = (t->src[0]) ? (uint32_t) t->src[0]->ne[0] : 128u;
            if (rot_dim != 64u && rot_dim != 128u) return inj_fail("FWHT rot_dim");
            has_rot = true;
            t = w4_strip_views(t->src[1]);
        }
        if (t && t->op == GGML_OP_ROPE) {
            rope_nd = t;
            t = w4_strip_views(t->src[0]);
        }
        if (t && t->op == GGML_OP_MUL) {
            const struct ggml_tensor * r0 = w4_strip_views(t->src[0]);
            const struct ggml_tensor * r1 = w4_strip_views(t->src[1]);
            if (r0 && r0->op == GGML_OP_RMS_NORM)      t = w4_strip_views(r0->src[0]);
            else if (r1 && r1->op == GGML_OP_RMS_NORM) t = w4_strip_views(r1->src[0]);
        } else if (t && t->op == GGML_OP_RMS_NORM) {
            t = w4_strip_views(t->src[0]);
        }
        if (!t || t->op != GGML_OP_MUL_MAT || !t->src[0]) return inj_fail("SET_ROWS trace not MUL_MAT");

        int matched_il = -1;
        bool is_k = false;
        for (uint32_t il = 0u; il < out.n_layers; ++il) {
            if (t->src[0] == out.layers[il].wk_ctx && !out.layers[il].k_store_va) {
                matched_il = (int) il;
                is_k = true;
                break;
            }
            if (out.layers[il].wv_ctx && t->src[0] == out.layers[il].wv_ctx && !out.layers[il].v_store_va) {
                matched_il = (int) il;
                is_k = false;
                break;
            }
            if (!out.layers[il].wv_ctx && t->src[0] == out.layers[il].wk_ctx && !out.layers[il].v_store_va) {
                matched_il = (int) il;
                is_k = false;
                break;
            }
        }
        if (matched_il < 0) return inj_fail("SET_ROWS unmatched layer");

        auto & L = out.layers[matched_il];
        const bool is_q8 = (nd->type == GGML_TYPE_Q8_0);
        if (is_k) {
            L.k_store_va   = agx_tensor_gpu_va(nd);
            L.k_store_nb1  = (uint32_t) nd->nb[1];
            L.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
            L.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
            L.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
            L.kv_is_q8     = is_q8;
            L.has_k_rot    = has_rot;
            L.k_rot_dim    = rot_dim;
            if (rope_nd) {
                const uint32_t mode = (uint32_t) ggml_get_op_params_i32(rope_nd, 2);
                if (mode & 8u) return inj_fail("rope mode & 8");
                const uint32_t rdims = (uint32_t) ggml_get_op_params_i32(rope_nd, 1);
                float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                std::memcpy(&freq_base,   (const char *) rope_nd->op_params + 20, sizeof(float));
                std::memcpy(&freq_scale,  (const char *) rope_nd->op_params + 24, sizeof(float));
                std::memcpy(&attn_factor, (const char *) rope_nd->op_params + 32, sizeof(float));
                const float    t_sc   = std::pow(freq_base, -2.0f / (float) rdims);
                const uint64_t rf_va  = rope_nd->src[2] ? agx_tensor_gpu_va(rope_nd->src[2]) : 0ull;
                const uint64_t pos_va = (rope_nd->src[1] && rope_nd->src[1]->nb[0] == sizeof(int32_t))
                    ? agx_tensor_gpu_va(rope_nd->src[1]) : 0ull;
                if (!pos_va) return inj_fail("rope pos_va invalid");
                L.has_rope = true;
                if (!have_global_rope) {
                    have_global_rope = true;
                    out.rope_n_dims  = rdims;
                    out.rope_mode    = mode;
                    out.theta_scale  = t_sc;
                    out.freq_scale   = freq_scale;
                    out.attn_factor  = attn_factor;
                    out.rope_freq_va = rf_va;
                    out.inp_pos_va   = pos_va;
                } else if (out.rope_n_dims != rdims || out.rope_mode != mode ||
                           out.rope_freq_va != rf_va || out.inp_pos_va != pos_va) {
                    return inj_fail("rope global mismatch");
                }
            }
        } else {
            L.v_store_va   = agx_tensor_gpu_va(nd);
            L.v_store_nb1  = (uint32_t) nd->nb[1];
            L.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
            L.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
            L.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
            L.has_v_rot    = has_rot;
            L.v_rot_dim    = rot_dim;
            if (L.k_store_va && L.kv_is_q8 != is_q8) return inj_fail("K/V dtype mismatch");
            L.kv_is_q8     = is_q8;
        }
    }

    if (total_set_rows != 2u * out.n_layers) return inj_fail("total_set_rows != 2*n_layers");
    for (uint32_t il = 0u; il < out.n_layers; ++il) {
        const auto & L = out.layers[il];
        if (!L.k_store_va || !L.v_store_va || !L.k_idxs_va || !L.v_idxs_va) return inj_fail("layer store/idxs missing");
        if (il > 0u && (L.k_ids_nb0 != out.layers[0].k_ids_nb0 || L.v_ids_nb0 != out.layers[0].v_ids_nb0)) {
            return inj_fail("layer ids_nb0 mismatch");
        }
    }
    return true;
}

static void ensure_w8_dspark_inject_bound(agx_backend_context *          ctx,
                                          agx_inkling2_engine *          eng,
                                          const w8_dspark_inject_graph & G) {
    if (!ctx || !eng || !eng->k_w8_dspark_prep || G.n_layers == 0u) return;
    auto & B = eng->dspark_bound;
    const uint64_t cur_wk0 = G.layers[0].wk_ctx ? agx_tensor_gpu_va(G.layers[0].wk_ctx) : 0ull;
    if (B.inject_bound && B.wk_ctx_va[0] == cur_wk0) {
        return;
    }

    for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
        if (B.w_kv_ctx_bo[i]) {
            agx_bo_free(ctx->drm, B.w_kv_ctx_bo[i]);
            B.w_kv_ctx_bo[i] = nullptr;
        }
        B.wk_ctx_va[i]     = 0ull;
        B.w_kv_ctx_rows[i] = 0u;
    }
    B.inject_bound = true;

    const uint32_t D = G.n_embd;
    if ((D % 256u) != 0u) return;
    const uint32_t row_bytes  = (D / 256u) * AGX_Q8_0_CHUNK_BYTES;
    const uint32_t row_uvec4s = row_bytes / 16u;

    struct prep_job {
        agx_w8_dspark_prep_push pc;
        uint32_t                grid_x;
    };
    std::vector<prep_job> jobs;

    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        const auto & L = G.layers[il];
        B.wk_ctx_va[il] = L.wk_ctx ? agx_tensor_gpu_va(L.wk_ctx) : 0ull;
        const bool ok = L.wk_ctx && L.wv_ctx &&
                        L.wk_ctx->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wk_ctx) &&
                        L.wv_ctx->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.wv_ctx);
        if (!ok) continue;
        const uint32_t n0  = (uint32_t) L.wk_ctx->ne[1];
        const uint32_t n1  = (uint32_t) L.wv_ctx->ne[1];
        const uint32_t tot = n0 + n1;
        const size_t   sz  = agx_align_up((size_t) tot * row_bytes, AGX_CACHE_LINE_BYTES);
        // Read only 1x/round -> AGX_BO_SLC_STREAM so it NEVER evicts w2_q4_bo from 48 MiB SLC!
        B.w_kv_ctx_bo[il] = agx_bo_alloc(ctx->drm, sz, AGX_BO_SLC_STREAM, "dspark-wkv-ctx-coal");
        if (B.w_kv_ctx_bo[il]) {
            B.w_kv_ctx_rows[il] = tot;
            prep_job jb{};
            jb.pc.src0_va    = agx_tensor_gpu_va(L.wk_ctx);
            jb.pc.src1_va    = agx_tensor_gpu_va(L.wv_ctx);
            jb.pc.dst_va     = B.w_kv_ctx_bo[il]->gpu_va;
            jb.pc.op         = 1u;
            jb.pc.n0         = n0;
            jb.pc.n1         = n1;
            jb.pc.row_uvec4s = row_uvec4s;
            jb.grid_x        = (tot * row_uvec4s + 255u) / 256u;
            jobs.push_back(jb);
        }
    }

    if (!jobs.empty()) {
        agx_cdm_stream_reset(ctx->stream);
        bool ok = true;
        for (size_t j = 0; j < jobs.size(); ++j) {
            const agx_barrier_mode bar = (j + 1u == jobs.size()) ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE;
            if (!agx_cdm_dispatch(ctx->stream, eng->k_w8_dspark_prep, jobs[j].grid_x, 1u, 1u,
                                  &jobs[j].pc, sizeof(jobs[j].pc), bar)) {
                ok = false;
                break;
            }
        }
        if (!ok || agx_cdm_submit(ctx->stream, true, nullptr) != 0) {
            for (uint32_t i = 0; i < AGX_W7_DSPARK_MAX_LAYERS; ++i) {
                if (B.w_kv_ctx_bo[i]) {
                    agx_bo_free(ctx->drm, B.w_kv_ctx_bo[i]);
                    B.w_kv_ctx_bo[i] = nullptr;
                }
                B.w_kv_ctx_rows[i] = 0u;
            }
        }
    }
}

static bool execute_dspark_inject_cgraph(agx_backend_context *          ctx,
                                         const w8_dspark_inject_graph & G) {
    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng) || !agx_gemm_init(ctx)) return false;

    const uint32_t M    = G.n_tokens;
    const uint32_t D    = G.n_embd;
    const uint32_t Hkv  = G.n_head_kv;
    const uint32_t hd   = G.head_dim;
    const uint32_t kv_d = Hkv * hd;

    // Keep M <= 64 decode/verify single-chunk; for large-M prefill (M > 64),
    // chunk into 512-token SLC-resident slices (~25.5 MiB SLC_PIN scratch) inside ONE CDM stream.
    const uint32_t M_chunk = (M > 64u) ? std::min<uint32_t>(M, 512u) : M;
    const uint32_t M_cap   = std::max<uint32_t>(M_chunk, 8u);

    const size_t sz_cur_l     = agx_align_up((size_t) M_cap * D * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_cur_f16_l = agx_align_up((size_t) M_cap * D * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv_one    = agx_align_up((size_t) M_cap * kv_d * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv_l      = 2u * sz_kv_one;
    const size_t need_sz      = std::max<size_t>(G.n_layers * (sz_cur_l + sz_kv_l + sz_cur_f16_l), 8u * 1024u * 1024u);

    if (!eng->dspark_scratch_bo || eng->dspark_scratch_bo->size < need_sz) {
        if (eng->dspark_scratch_bo) {
            agx_cdm_wait(ctx->stream, nullptr);
            agx_bo_free(ctx->drm, eng->dspark_scratch_bo);
            eng->dspark_scratch_bo = nullptr;
        }
        const uint32_t bo_flags = (need_sz <= 32u * 1024u * 1024u)
            ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
            : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
        eng->dspark_scratch_bo = agx_bo_alloc(ctx->drm, need_sz, bo_flags, "dspark-draft-scratch");
        if (!eng->dspark_scratch_bo) return false;
    }

    ensure_w8_dspark_inject_bound(ctx, eng, G);

    bool use_coal_kv = ((D % 256u) == 0u);
    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        if (!eng->dspark_bound.w_kv_ctx_bo[il]) use_coal_kv = false;
    }

    const uint64_t sb            = eng->dspark_scratch_bo->gpu_va;
    const uint64_t va_cur_l0     = sb;
    const uint64_t va_kv_l0      = sb + (uint64_t) G.n_layers * sz_cur_l;
    const uint64_t va_cur_f16_l0 = va_kv_l0 + (uint64_t) G.n_layers * sz_kv_l;

    agx_cdm_stream * stream = ctx->stream;
    agx_cdm_stream_reset(stream);

    agx_cdm_stats cdm_before{};
    const bool   emit_stats = (M > 64u && agx_flag_stats());
    if (emit_stats) {
        agx_cdm_get_stats(stream, &cdm_before);
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += M_chunk) {
        const uint32_t mc      = std::min<uint32_t>(M_chunk, M - m0);
        const bool     is_last = (m0 + mc >= M);
        const agx_kernel * k_inj_q8 = (mc <= 4u) ? eng->k_w9_q8_gemv_m4_f16
                                    : ((mc == 5u && eng->k_w9_q8_gemv_m5_f16) ? eng->k_w9_q8_gemv_m5_f16
                                    : ((mc == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
                                    : ((mc == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                                              : eng->k_w9_q8_gemv_m8_f16)));
        const bool use_w12_inj_f16 = (use_coal_kv && mc >= 1u && mc <= 8u && k_inj_q8 != nullptr);

        // Stage 1 (1 dispatch): Gather target features + all [f_rnn, cur_0..L-1] ctx_mix + RMSNorm*w (+ FP16 mirror for M<=8!)
        {
            agx_w8_dspark_inject_mix_push mpc{};
            if (G.embd_rows_va != 0ull) {
                mpc.feat_src_va  = G.feat_src_va;
                mpc.embd_rows_va = G.embd_rows_va + (uint64_t) m0 * sizeof(int32_t);
            } else {
                mpc.feat_src_va  = G.feat_src_va + (uint64_t) m0 * (uint64_t) G.feat_row_f32 * sizeof(float);
                mpc.embd_rows_va = 0ull;
            }
            mpc.n_embd       = D;
            mpc.n_target     = G.n_target;
            mpc.n_tokens     = mc;
            mpc.feat_row_f32 = G.feat_row_f32;
            mpc.rms_eps      = G.rms_eps;

            uint32_t slot   = 0u;
            uint32_t wtypes = 0u;
            uint32_t rb_tmp = 0u;
            if (G.has_f_rnn) {
                mpc.mix_w_va[slot]  = agx_tensor_gpu_va(G.markov_ctx_mix);
                mpc.norm_w_va[slot] = agx_tensor_gpu_va(G.markov_ctx_norm);
                mpc.out_va[slot]    = G.f_rnn_va + (uint64_t) m0 * (uint64_t) D * sizeof(float);
                wtypes |= (agx_inkling2_tensor_wtype(G.markov_ctx_mix, &rb_tmp) & 3u) << (slot * 2u);
                ++slot;
            }
            for (uint32_t il = 0u; il < G.n_layers; ++il) {
                mpc.mix_w_va[slot]   = agx_tensor_gpu_va(G.layers[il].ctx_mix);
                mpc.norm_w_va[slot]  = agx_tensor_gpu_va(G.layers[il].ctx_norm);
                mpc.out_va[slot]     = va_cur_l0 + (uint64_t) il * sz_cur_l;
                mpc.out_f16_va[slot] = use_w12_inj_f16 ? (va_cur_f16_l0 + (uint64_t) il * sz_cur_f16_l) : 0ull;
                wtypes |= (agx_inkling2_tensor_wtype(G.layers[il].ctx_mix, &rb_tmp) & 3u) << (slot * 2u);
                ++slot;
            }
            mpc.n_slots    = slot;
            mpc.mix_wtypes = wtypes;

            const bool use_mix14 = (mc > 32u && D <= 3072u && slot <= 4u &&
                                    eng->k_w11_dspark_inject_mix_fused != nullptr);
            if (use_mix14) {
                if (!agx_cdm_dispatch(stream, eng->k_w11_dspark_inject_mix_fused, mc, 1u, 1u,
                                      &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                if (!agx_cdm_dispatch(stream, eng->k_w8_dspark_inject_mix, slot, mc, 1u,
                                      &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
        }

        // Stage 2 (3 concurrent 0-barrier dispatches): [wk_ctx; wv_ctx] @ cur_il!
        for (uint32_t il = 0u; il < G.n_layers; ++il) {
            const auto & L          = G.layers[il];
            const uint64_t cur_va   = va_cur_l0 + (uint64_t) il * sz_cur_l;
            const uint64_t kv_il_va = va_kv_l0  + (uint64_t) il * sz_kv_l;
            const agx_barrier_mode last_bar = (il + 1u == G.n_layers) ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_NONE;
            if (use_w12_inj_f16) {
                const uint32_t tot_rows = eng->dspark_bound.w_kv_ctx_rows[il];
                agx_w9_q8_gemv_m_push ipc{};
                ipc.w_va     = eng->dspark_bound.w_kv_ctx_bo[il]->gpu_va;
                ipc.x_va     = va_cur_f16_l0 + (uint64_t) il * sz_cur_f16_l;
                ipc.y_va     = kv_il_va;
                ipc.M        = mc;
                ipc.N        = tot_rows;
                ipc.K        = D;
                ipc.x_stride = D;
                ipc.y_stride = tot_rows;
                if (!agx_cdm_dispatch(stream, k_inj_q8, (tot_rows + 7u) / 8u, 1u, 1u,
                                      &ipc, sizeof(ipc), last_bar)) {
                    return false;
                }
            } else if (use_coal_kv) {
                const uint32_t tot_rows = eng->dspark_bound.w_kv_ctx_rows[il];
                if (!agx_gemm_dispatch_raw_q8_0(ctx, stream, eng->dspark_bound.w_kv_ctx_bo[il]->gpu_va,
                                                cur_va, kv_il_va, mc, tot_rows, D, last_bar, D, tot_rows)) {
                    return false;
                }
            } else {
                if (!dispatch_dense_mm(ctx, stream, L.wk_ctx, cur_va, kv_il_va, mc,
                                       L.wv_ctx ? AGX_BARRIER_NONE : last_bar)) {
                    return false;
                }
                if (L.wv_ctx) {
                    if (!dispatch_dense_mm(ctx, stream, L.wv_ctx, cur_va, kv_il_va + sz_kv_one, mc, last_bar)) {
                        return false;
                    }
                }
            }
        }

        // Stage 3 (1 dispatch across all layers!): k_ctx_norm + RoPE + [FWHT128] + K/V SET_ROWS!
        {
            agx_w8_dspark_inject_kv_push kpc{};
            kpc.k_raw_base_va        = va_kv_l0;
            kpc.v_raw_base_va        = use_coal_kv
                ? (va_kv_l0 + (uint64_t) kv_d * sizeof(float))
                : (va_kv_l0 + (G.layers[0].wv_ctx ? sz_kv_one : 0u));
            kpc.inp_pos_va           = G.inp_pos_va ? (G.inp_pos_va + (uint64_t) m0 * sizeof(int32_t)) : 0ull;
            kpc.rope_freq_va         = G.rope_freq_va;
            kpc.n_layers             = G.n_layers;
            kpc.n_head_kv            = Hkv;
            kpc.head_dim             = hd;
            kpc.n_tokens             = mc;
            kpc.layer_raw_stride_f32 = (uint32_t) (sz_kv_l / sizeof(float));
            kpc.k_raw_stride_f32     = use_coal_kv ? (2u * kv_d) : kv_d;
            kpc.v_raw_stride_f32     = use_coal_kv ? (2u * kv_d) : kv_d;
            kpc.k_ids_nb0_B          = G.layers[0].k_ids_nb0;
            kpc.v_ids_nb0_B          = G.layers[0].v_ids_nb0;
            kpc.rope_n_dims          = G.rope_n_dims;
            kpc.rms_eps              = G.rms_eps;
            kpc.theta_scale          = G.theta_scale;
            kpc.freq_scale           = G.freq_scale;
            kpc.attn_factor          = G.attn_factor;
            for (uint32_t il = 0u; il < G.n_layers; ++il) {
                const auto & L        = G.layers[il];
                kpc.k_norm_va[il]     = agx_tensor_gpu_va(L.k_ctx_norm);
                kpc.k_store_va[il]    = L.k_store_va;
                kpc.v_store_va[il]    = L.v_store_va;
                kpc.k_idxs_va[il]     = L.k_idxs_va + (uint64_t) m0 * (uint64_t) L.k_ids_nb0;
                kpc.v_idxs_va[il]     = L.v_idxs_va + (uint64_t) m0 * (uint64_t) L.v_ids_nb0;
                kpc.k_store_nb1_B[il] = L.k_store_nb1;
                kpc.v_store_nb1_B[il] = L.v_store_nb1;
                kpc.layer_flags[il]   = (!L.wv_ctx ? AGX_W7_DSPARK_QKV_SHARED_KV : 0u) |
                                        (L.has_rope ? AGX_W7_DSPARK_QKV_HAS_ROPE : 0u) |
                                        ((G.rope_mode & 2u) ? AGX_W7_DSPARK_QKV_ROPE_NEOX : 0u) |
                                        (L.k_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_K : 0u) |
                                        (L.k_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_K : 0u) |
                                        (L.v_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_V : 0u) |
                                        (L.v_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_V : 0u) |
                                        (L.kv_is_q8 ? AGX_W7_DSPARK_QKV_KV_Q8_0 : 0u) |
                                        (L.k_ids_is_i64 ? AGX_W7_DSPARK_QKV_K_IDS_I64 : 0u) |
                                        (L.v_ids_is_i64 ? AGX_W7_DSPARK_QKV_V_IDS_I64 : 0u);
            }
            const agx_barrier_mode s3_bar = is_last ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_STRONG_USC;
            if (!agx_cdm_dispatch(stream, eng->k_w8_dspark_inject_kv, 2u * Hkv, mc, G.n_layers,
                                  &kpc, sizeof(kpc), s3_bar)) {
                return false;
            }
        }
    }

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    // Async inject when G.has_f_rnn && G.embd_rows_va != 0 && !emit_stats (overlaps with next draft on lazy double-ring!)
    const bool async_inject = (G.has_f_rnn && G.embd_rows_va != 0ull && !emit_stats);
    uint64_t gpu_ns = 0;
    if (agx_cdm_submit(stream, !async_inject, (!async_inject && emit_stats) ? &gpu_ns : nullptr) != 0) {
        AGX_LOG_ERROR("execute_dspark_inject_cgraph: CDM submit failed");
        return false;
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx DSPARK INJECT STATS] M=%u chunk=%u layers=%u coal=%d mix14=%d "
                     "dispatches=%llu usc_bar=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     M, M_chunk, G.n_layers, use_coal_kv ? 1 : 0, (M_chunk > 32u && D <= 3072u) ? 1 : 0,
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }
    return true;
}

static bool execute_dspark_draft_cgraph(agx_backend_context *         ctx,
                                        const w7_dspark_draft_graph & G) {
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng)) return false;
    agx_slc_arena * slc = agx_backend_get_slc_arena(ctx);
    if (!slc || !agx_gemm_init(ctx)) return false;
    if (!ctx->kv_hybrid_state) {
        agx_kv_hybrid_config kcfg;
        kcfg.n_slots = 48;
        kcfg.max_full_tokens = 4096;
        ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
        if (!ctx->kv_hybrid_state) return false;
    }

    const uint32_t M     = G.n_tokens;
    const uint32_t M_cap = std::max<uint32_t>(M, 8u);
    const uint32_t D     = G.n_embd;
    const uint32_t Hq    = G.n_head_q;
    const uint32_t Hkv   = G.n_head_kv;
    const uint32_t hd    = G.head_dim;
    const uint32_t F     = G.n_ff;

    // Partition dedicated scratch BO for DSpark draft activations (sized to >= 8 MiB so bo_epoch never bumps!)
    const size_t sz_embd     = agx_align_up((size_t) M_cap * D * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_embd_f16 = agx_align_up((size_t) M_cap * D * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_q        = agx_align_up((size_t) M_cap * Hq * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_kv       = agx_align_up((size_t) M_cap * Hkv * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_qkv      = agx_align_up((size_t) M_cap * (Hq + 2u * Hkv) * hd * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_gu       = agx_align_up((size_t) M_cap * 2u * F * sizeof(float), AGX_CACHE_LINE_BYTES);
    const uint32_t w51_mask  = agx_w51_dspark_mask();
    if (w51_mask != 0u) {
        ensure_w51_dspark_kernels(eng);
    }
    const uint32_t w53_mask  = agx_w53_dspark_mask();
    if (w53_mask != 0u) {
        ensure_w53_dspark_kernels(eng);
    }

    const size_t sz_inter    = agx_align_up((size_t) M_cap * F * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_inter_f16= agx_align_up((size_t) M_cap * F * sizeof(uint16_t), AGX_CACHE_LINE_BYTES);
    const size_t sz_ss       = agx_align_up((size_t) ((D + 7u) / 8u) * 32u * sizeof(float), AGX_CACHE_LINE_BYTES);
    const size_t sz_counters = 69u * AGX_CACHE_LINE_BYTES; // [0]=Mode15 done_cnt, [1..64]=Mode16 done_heads, [65..68]=Mode13 fused merge done_cnt[0..3]
    const size_t sz_lm_pad   = G.lm_pad_aliases_out
        ? agx_align_up((size_t) M * G.n_vocab_padded * sizeof(float), AGX_CACHE_LINE_BYTES) : 0u;
    static const bool dspark_profile = agx_env_nonzero("GGML_AGX_DSPARK_PROFILE");
    const size_t sz_prof_topk = (dspark_profile && G.has_any_topk && !G.topk_rows.empty())
        ? agx_align_up(G.topk_rows.size() * sizeof(agx_w7_dspark_topk_entry), AGX_CACHE_LINE_BYTES) : 0u;

    size_t cur_off = 0;
    auto take_off = [&](size_t sz) -> size_t {
        size_t o = cur_off;
        cur_off += agx_align_up(sz, AGX_CACHE_LINE_BYTES);
        return o;
    };
    const size_t o_cur_a     = take_off(sz_embd);
    const size_t o_cur_b     = take_off(sz_embd);
    const size_t o_norm      = take_off(sz_embd);
    const size_t o_norm_f16  = take_off(sz_embd_f16);
    const size_t o_wo_out    = take_off(sz_embd);
    const size_t o_qkv_raw   = take_off(sz_qkv);
    const size_t o_k_raw_fb  = take_off(sz_kv);
    const size_t o_v_raw_fb  = take_off(sz_kv);
    const size_t o_q_out     = take_off(sz_q);
    const size_t o_attn_out  = take_off(sz_q);
    const size_t o_gu_out    = take_off(sz_gu);
    const size_t o_inter     = take_off(sz_inter);
    const size_t o_inter_f16 = take_off(sz_inter_f16);
    const size_t o_ss        = take_off(sz_ss);
    const size_t o_counters  = take_off(sz_counters);
    const size_t o_lm_pad    = sz_lm_pad ? take_off(sz_lm_pad) : 0u;
    const size_t o_prof_topk = sz_prof_topk ? take_off(sz_prof_topk) : 0u;
    const size_t alloc_sz    = std::max<size_t>(cur_off, 8u * 1024u * 1024u);

    if (!eng->dspark_scratch_bo || eng->dspark_scratch_bo->size < alloc_sz) {
        if (eng->dspark_scratch_bo) {
            agx_cdm_wait(ctx->stream, nullptr);
            agx_bo_free(ctx->drm, eng->dspark_scratch_bo);
            eng->dspark_scratch_bo = nullptr;
        }
        eng->dspark_scratch_bo = agx_bo_alloc(ctx->drm, alloc_sz,
                                              AGX_BO_SLC_PIN | AGX_BO_WRITEBACK,
                                              "dspark-draft-scratch");
        if (!eng->dspark_scratch_bo) return false;
    }

    // Bind SLC-resident Q4_32 markov_w2 (28.81 MB < 48 MiB SLC) + coalesced [wq; wk; wv] once on round 1!
    ensure_w8_dspark_draft_bound(ctx, eng, G);

    const uint64_t sb            = eng->dspark_scratch_bo->gpu_va;
    const uint64_t va_cur_a      = sb + o_cur_a;
    const uint64_t va_cur_b      = sb + o_cur_b;
    const uint64_t va_norm       = sb + o_norm;
    const uint64_t va_norm_f16   = sb + o_norm_f16;
    const uint64_t va_wo_out     = sb + o_wo_out;
    const uint64_t va_qkv_raw    = sb + o_qkv_raw;
    const uint64_t va_k_raw_fb   = sb + o_k_raw_fb;
    const uint64_t va_v_raw_fb   = sb + o_v_raw_fb;
    const uint64_t va_q_out      = sb + o_q_out;
    const uint64_t va_attn_out   = sb + o_attn_out;
    const uint64_t va_gu_out     = sb + o_gu_out;
    const uint64_t va_inter      = sb + o_inter;
    const uint64_t va_inter_f16  = sb + o_inter_f16;
    const uint64_t va_ss         = sb + o_ss;
    const uint64_t va_done_cnt    = sb + o_counters;
    const uint64_t va_done_heads  = sb + o_counters + AGX_CACHE_LINE_BYTES;
    const uint64_t va_w2_done_cnt = sb + o_counters + 65u * AGX_CACHE_LINE_BYTES;
    const uint64_t va_lm_pad      = G.lm_pad_aliases_out ? (sb + o_lm_pad) : G.lm_head_pad_va;

    auto * kv_pool = static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state);
    agx_cdm_stream * stream = ctx->stream;

    auto try_w9_q8_gemv = [&](uint64_t w_va, uint64_t x_f16_va,
                              uint64_t y_va, uint32_t N, uint32_t K, uint32_t y_str,
                              bool allow_m8, agx_barrier_mode bar,
                              uint64_t slot0_y_va = 0ull, uint32_t slot0_y_str = 0u,
                              uint32_t slot0_blk_drafts = 0u) -> bool {
        if (x_f16_va == 0ull || (K % 256u) != 0u || M == 0u || M > 8u) return false;
        if (M > 5u && !allow_m8) return false;
        const agx_kernel * k = (M <= 4u)
            ? eng->k_w9_q8_gemv_m4_f16
            : ((M == 5u && eng->k_w9_q8_gemv_m5_f16) ? eng->k_w9_q8_gemv_m5_f16
            : ((M == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
            : ((M == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                     : eng->k_w9_q8_gemv_m8_f16)));
        if (!k) return false;
        agx_w9_q8_gemv_m_push pc{};
        pc.w_va             = w_va;
        pc.x_va             = x_f16_va;
        pc.y_va             = y_va;
        pc.M                = M;
        pc.N                = N;
        pc.K                = K;
        pc.x_stride         = K;
        pc.y_stride         = y_str;
        pc.slot0_y_va       = slot0_y_va;
        pc.slot0_y_stride   = slot0_y_str;
        pc.slot0_blk_drafts = slot0_blk_drafts;
        return agx_cdm_dispatch(stream, k, (N + 7u) / 8u, 1u, 1u, &pc, sizeof(pc), bar);
    };

    const bool w53_use_rn  = ((w53_mask & 0x04u) != 0u);
    const bool w53_use_qkv = ((w53_mask & 0x08u) != 0u);
    const bool w53_use_gu  = ((w53_mask & 0x02u) != 0u);

    const agx_kernel * k_gemv_rn = (M <= 4u)
        ? ((w53_use_rn && eng->k_w53_dspark_gemv_res_norm_m4) ? eng->k_w53_dspark_gemv_res_norm_m4 : eng->k_w14_dspark_gemv_res_norm_m4)
        : ((M <= 8u && w53_use_rn && eng->k_w53_dspark_gemv_res_norm_m8) ? eng->k_w53_dspark_gemv_res_norm_m8
        : ((M == 5u) ? eng->k_w14_dspark_gemv_res_norm_m5
        : ((M <= 8u) ? eng->k_w14_dspark_gemv_res_norm_m8 : nullptr)));
    const uint32_t gemv_rn_gx = D / 8u;
    const agx_kernel * k_qkv_rf  = (M <= 4u)
        ? ((w53_use_qkv && eng->k_w53_dspark_qkv_rope_m4) ? eng->k_w53_dspark_qkv_rope_m4 : eng->k_w14_dspark_qkv_rope_fused_m4)
        : ((M == 5u) ? eng->k_w14_dspark_qkv_rope_fused_m5
        : ((M <= 8u) ? eng->k_w14_dspark_qkv_rope_fused_m8 : nullptr));
    uint32_t n_q16_hits = 0u, n_w15_hits = 0u, n_d15_hits = 0u;

    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_cdm_stream_reset(stream);
    agx_cdm_stats cdm_before{};
    agx_cdm_get_stats(stream, &cdm_before);

    agx_dspark_mk_prof_ns dprof{};
    if (dspark_profile && sz_prof_topk > 0u && eng->dspark_scratch_bo->cpu_ptr) {
        std::memcpy(static_cast<uint8_t *>(eng->dspark_scratch_bo->cpu_ptr) + o_prof_topk,
                    G.topk_rows.data(), G.topk_rows.size() * sizeof(agx_w7_dspark_topk_entry));
        dprof.topk_tbl_va = sb + o_prof_topk;
    }
    auto dprof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!dspark_profile) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };

    // Step 0: Fused Input Block (anchor embd + tok_norm + mask_embd + scale + blk.0.attn_norm + counter zero!)
    {
        uint32_t emb_rb = 0, msk_rb = 0;
        agx_w7_dspark_inp_block_push ipc{};
        ipc.tok_embd_va      = agx_tensor_gpu_va(G.tok_embd);
        ipc.tok_ids_va       = G.inp_tokens_va;
        ipc.tok_norm_va      = G.tok_norm ? agx_tensor_gpu_va(G.tok_norm) : 0ull;
        ipc.mask_embd_va     = G.mask_embd ? agx_tensor_gpu_va(G.mask_embd) : 0ull;
        ipc.attn_norm0_va    = agx_tensor_gpu_va(G.layers[0].attn_norm);
        ipc.out_cur_va       = va_cur_a;
        ipc.out_norm_va      = va_norm;
        ipc.out_norm_f16_va  = va_norm_f16;
        ipc.zero_counters_va = va_done_cnt;
        ipc.zero_counters_n  = 69u;
        ipc.n_embd           = D;
        ipc.n_tokens         = M;
        ipc.block_drafts     = G.block_drafts;
        ipc.embd_wtype       = agx_inkling2_tensor_wtype(G.tok_embd, &emb_rb);
        ipc.embd_row_bytes   = emb_rb;
        ipc.mask_wtype       = G.mask_embd ? agx_inkling2_tensor_wtype(G.mask_embd, &msk_rb) : 0u;
        ipc.mask_row_bytes   = msk_rb;
        ipc.embd_scale       = G.embd_scale;
        ipc.rms_eps          = G.rms_eps;
        if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_inp_block, M, 1u, 1u,
                              &ipc, sizeof(ipc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        if (!dprof_flush(dprof.inp_ns)) return false;
    }

    uint64_t inp_l_va = va_cur_a;
    uint64_t alt_l_va = va_cur_b;

    // Step 1: 3-Layer Fused DSpark Draft Body (Wave 14: 5 STRONG_USC/layer = exact TLA+ lower bound!)
    for (uint32_t il = 0u; il < G.n_layers; ++il) {
        const auto & L = G.layers[il];

        // 1a+1b. Fused 32-ActSG Coalesced W_qkv + Head-Local Q/K RMSNorm + RoPE + FWHT + KV-Store (Mode 16)
        const bool use_coal_qkv = (D % 256u) == 0u &&
                                  il < AGX_W7_DSPARK_MAX_LAYERS &&
                                  eng->dspark_bound.w_qkv_bo[il] != nullptr &&
                                  eng->dspark_bound.wq_src_va[il] == agx_tensor_gpu_va(L.wq);
        const uint32_t qkv_flags = (!L.wv ? AGX_W7_DSPARK_QKV_SHARED_KV : 0u) |
                                   (L.has_rope ? AGX_W7_DSPARK_QKV_HAS_ROPE : 0u) |
                                   ((L.rope_mode & 2u) ? AGX_W7_DSPARK_QKV_ROPE_NEOX : 0u) |
                                   (L.k_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_K : 0u) |
                                   (L.k_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_K : 0u) |
                                   (L.v_rot_dim == 128u ? AGX_W7_DSPARK_QKV_FWHT_V : 0u) |
                                   (L.v_rot_dim ==  64u ? AGX_W7_DSPARK_QKV_FWHT64_V : 0u) |
                                   (L.kv_is_q8 ? AGX_W7_DSPARK_QKV_KV_Q8_0 : 0u) |
                                   (L.k_ids_is_i64 ? AGX_W7_DSPARK_QKV_K_IDS_I64 : 0u) |
                                   (L.v_ids_is_i64 ? AGX_W7_DSPARK_QKV_V_IDS_I64 : 0u);
        const uint32_t tot_qkv_heads = Hq + (L.wv ? 2u * Hkv : Hkv);
        const bool use_fused_qkv_rope = use_coal_qkv && (hd == 128u) && (M >= 1u && M <= 8u) &&
                                        (k_qkv_rf != nullptr) && (tot_qkv_heads <= 64u) &&
                                        (eng->dspark_bound.w_qkv_rows[il] == tot_qkv_heads * 128u);
        if (use_fused_qkv_rope) {
            agx_w14_dspark_qkv_rope_fused_push fpc{};
            fpc.w_qkv_va      = eng->dspark_bound.w_qkv_bo[il]->gpu_va;
            fpc.x_f16_va      = va_norm_f16;
            fpc.qkv_raw_va    = va_qkv_raw;
            fpc.done_heads_va = va_done_heads;
            fpc.q_norm_va     = agx_tensor_gpu_va(L.attn_q_norm);
            fpc.k_norm_va     = agx_tensor_gpu_va(L.attn_k_norm);
            fpc.inp_pos_va    = G.inp_pos_va;
            fpc.rope_freq_va  = L.rope_freq_va;
            fpc.q_out_va      = va_q_out;
            fpc.k_store_va    = L.k_store_va;
            fpc.v_store_va    = L.v_store_va;
            fpc.k_idxs_va     = L.k_idxs_va;
            fpc.v_idxs_va     = L.v_idxs_va;
            fpc.M             = M;
            fpc.K             = D;
            fpc.tot_rows      = eng->dspark_bound.w_qkv_rows[il];
            fpc.n_head_q      = Hq;
            fpc.n_head_kv     = Hkv;
            fpc.rope_n_dims   = L.rope_n_dims;
            fpc.k_store_nb1_B = L.k_store_nb1;
            fpc.v_store_nb1_B = L.v_store_nb1;
            fpc.k_ids_nb0_B   = L.k_ids_nb0;
            fpc.v_ids_nb0_B   = L.v_ids_nb0;
            fpc.flags         = qkv_flags;
            fpc.rms_eps       = G.rms_eps;
            fpc.theta_scale   = L.theta_scale;
            fpc.freq_scale    = L.freq_scale;
            fpc.attn_factor   = L.attn_factor;
            if (!agx_cdm_dispatch(stream, k_qkv_rf, tot_qkv_heads * 16u, 1u, 1u,
                                  &fpc, sizeof(fpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_q16_hits;
        } else {
            uint64_t q_raw_va = va_qkv_raw;
            uint64_t k_raw_va = va_k_raw_fb;
            uint64_t v_raw_va = L.wv ? va_v_raw_fb : k_raw_va;
            uint32_t q_str = Hq * hd, k_str = Hkv * hd, v_str = Hkv * hd;
            if (use_coal_qkv) {
                const uint32_t tot_rows = eng->dspark_bound.w_qkv_rows[il];
                q_raw_va = va_qkv_raw;
                k_raw_va = va_qkv_raw + (uint64_t) (Hq * hd) * sizeof(float);
                v_raw_va = L.wv ? (k_raw_va + (uint64_t) (Hkv * hd) * sizeof(float)) : k_raw_va;
                q_str = k_str = v_str = tot_rows;
                if (!try_w9_q8_gemv(eng->dspark_bound.w_qkv_bo[il]->gpu_va, va_norm_f16,
                                    va_qkv_raw, tot_rows, D, tot_rows, false, AGX_BARRIER_STRONG_USC)) {
                    if (!agx_gemm_dispatch_raw_q8_0(ctx, stream, eng->dspark_bound.w_qkv_bo[il]->gpu_va,
                                                    va_norm, va_qkv_raw, M, tot_rows, D,
                                                    AGX_BARRIER_STRONG_USC, D, tot_rows)) {
                        return false;
                    }
                }
            } else {
                if (!dispatch_dense_mm(ctx, stream, L.wq, va_norm, q_raw_va, M, AGX_BARRIER_NONE)) return false;
                if (!dispatch_dense_mm(ctx, stream, L.wk, va_norm, k_raw_va, M, L.wv ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC)) return false;
                if (L.wv) {
                    if (!dispatch_dense_mm(ctx, stream, L.wv, va_norm, v_raw_va, M, AGX_BARRIER_STRONG_USC)) return false;
                }
            }

            agx_w7_dspark_qkv_rope_push qpc{};
            qpc.q_raw_va         = q_raw_va;
            qpc.k_raw_va         = k_raw_va;
            qpc.v_raw_va         = v_raw_va;
            qpc.q_norm_va        = agx_tensor_gpu_va(L.attn_q_norm);
            qpc.k_norm_va        = agx_tensor_gpu_va(L.attn_k_norm);
            qpc.inp_pos_va       = G.inp_pos_va;
            qpc.rope_freq_va     = L.rope_freq_va;
            qpc.q_out_va         = va_q_out;
            qpc.k_store_va       = L.k_store_va;
            qpc.v_store_va       = L.v_store_va;
            qpc.k_idxs_va        = L.k_idxs_va;
            qpc.v_idxs_va        = L.v_idxs_va;
            qpc.q_raw_stride_f32 = q_str;
            qpc.k_raw_stride_f32 = k_str;
            qpc.v_raw_stride_f32 = v_str;
            qpc.n_head_q         = Hq;
            qpc.n_head_kv        = Hkv;
            qpc.head_dim         = hd;
            qpc.n_tokens         = M;
            qpc.rope_n_dims      = L.rope_n_dims;
            qpc.k_store_nb1_B    = L.k_store_nb1;
            qpc.v_store_nb1_B    = L.v_store_nb1;
            qpc.k_ids_nb0_B      = L.k_ids_nb0;
            qpc.v_ids_nb0_B      = L.v_ids_nb0;
            qpc.flags            = qkv_flags;
            qpc.rms_eps          = G.rms_eps;
            qpc.theta_scale      = L.theta_scale;
            qpc.freq_scale       = L.freq_scale;
            qpc.attn_factor      = L.attn_factor;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_qkv_rope, Hq + 2u * Hkv, M, 1u,
                                  &qpc, sizeof(qpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.qkv_ns)) return false;

        // 1c. FlashAttention (+ AGX_ATTN_FLAG_OUT_F16 feeding direct-L1 FP16 Wo Q8 GEMV!)
        const bool use_dspark_wo_f16 = (M >= 1u && M <= 8u) &&
                                       (L.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(L.wo) &&
                                       (((uint32_t) L.wo->ne[0] % 256u) == 0u) &&
                                       ((M <= 4u ? eng->k_w9_q8_gemv_m4_f16
                                       : (M == 5u ? eng->k_w9_q8_gemv_m5_f16 : eng->k_w9_q8_gemv_m8_f16)) != nullptr);
        {
            agx_attn_stage_args attn{};
            attn.n_tokens      = M;
            attn.n_kv          = L.n_kv;
            attn.n_head_q      = Hq;
            attn.n_head_kv     = Hkv;
            attn.head_dim      = hd;
            attn.kq_scale      = L.kq_scale;
            attn.max_bias      = L.max_bias;
            attn.logit_softcap = L.logit_softcap;
            attn.flags         = (L.kq_mask_va ? (L.kq_mask_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32) : 0u) |
                                 (L.sinks_va ? AGX_ATTN_FLAG_SINK_PER_HEAD : 0u) |
                                 (L.v_rot_dim == 64u ? AGX_ATTN_FLAG_FWHT64 : 0u) |
                                 (L.max_bias > 0.0f ? AGX_ATTN_FLAG_ALIBI : 0u) |
                                 (L.logit_softcap > 0.0f ? AGX_ATTN_FLAG_SOFTCAP : 0u) |
                                 (use_dspark_wo_f16 ? AGX_ATTN_FLAG_OUT_F16 : 0u);
            attn.q_va          = va_q_out;
            attn.q_nb1         = Hq * hd * sizeof(float);
            attn.q_nb2         = hd * sizeof(float);
            attn.out_va        = va_attn_out;
            attn.sinks_va      = L.sinks_va;
            attn.kq_mask_va    = L.kq_mask_va;
            attn.ext_mask_nb1  = L.kq_mask_nb1;
            attn.ext_mask_nb2  = L.kq_mask_nb2;
            attn.ext_mask_ne2  = L.kq_mask_ne2;
            attn.ext_k_dtype   = L.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
            attn.ext_v_dtype   = L.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
            attn.ext_k_va      = L.k_va;
            attn.ext_v_va      = L.v_va;
            attn.ext_k_nb1     = L.k_nb1;
            attn.ext_k_nb2     = L.k_nb2;
            attn.ext_v_nb1     = L.v_nb1;
            attn.ext_v_nb2     = L.v_nb2;
            if (!agx_kv_hybrid_dispatch_full_attn(kv_pool, stream, attn, AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.fa_ns)) return false;

        // 1d+1e. Wave 15 / Wave 53 Fused 32-ActSG W_o + [post_attn_norm] + ResAdd + FFN RMSNorm + FP16-Mirror
        const agx_kernel * k_gu = (M <= 4u)
            ? ((w53_use_gu && eng->k_w53_dspark_gate_up_m4) ? eng->k_w53_dspark_gate_up_m4 : eng->k_w12_dspark_gate_up_f16)
            : ((M <= 8u && w53_use_gu && eng->k_w53_dspark_gate_up_m8) ? eng->k_w53_dspark_gate_up_m8
            : ((M == 5u && eng->k_w14_dspark_gate_up_m5_f16)
                ? eng->k_w14_dspark_gate_up_m5_f16
                : eng->k_w12_dspark_gate_up_m8_f16));
        const bool use_w12_gu_f16 = (M <= 8u) && ((D % 256u) == 0u) && (k_gu != nullptr) &&
                                    L.ffn_gate->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_gate) &&
                                    L.ffn_up->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_up);
        const bool is_last_layer = (il + 1u == G.n_layers);
        const bool use_fused_dn_rn = use_w12_gu_f16 && (M >= 1u && M <= 8u) && (k_gemv_rn != nullptr) &&
                                     (L.ffn_down->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(L.ffn_down) &&
                                     (((uint32_t) L.ffn_down->ne[0] % 256u) == 0u) &&
                                     ((uint32_t) L.ffn_down->ne[1] == D) &&
                                     (!L.ffn_post_norm || L.ffn_post_norm->type == GGML_TYPE_F32) &&
                                     ((D % 8u) == 0u);

        const bool use_fused_wo_rn = use_dspark_wo_f16 && (k_gemv_rn != nullptr) &&
                                     (!L.attn_post_norm || L.attn_post_norm->type == GGML_TYPE_F32) &&
                                     ((D % 8u) == 0u) && ((uint32_t) L.wo->ne[1] == D);
        if (use_fused_wo_rn) {
            const bool skip_wo_norm_f32 = w53_use_rn && use_w12_gu_f16;
            agx_w14_dspark_gemv_res_norm_push wpc{};
            wpc.w_va            = agx_tensor_gpu_va(L.wo);
            wpc.x_f16_va        = va_attn_out;
            wpc.res_va          = inp_l_va;
            wpc.out_sc_va       = 0ull;
            wpc.next_nw_va      = agx_tensor_gpu_va(L.ffn_norm);
            wpc.out_cur_va      = alt_l_va; // ffn_inp
            wpc.out_norm_va     = skip_wo_norm_f32 ? 0ull : va_norm;  // ffn_norm_out (skip dead F32 if gu reads F16!)
            wpc.export_norm_va  = 0ull;
            wpc.out_norm_f16_va = va_norm_f16;
            wpc.ss_va           = va_ss;
            wpc.done_cnt_va     = va_done_cnt;
            wpc.M               = M;
            wpc.N               = D;
            wpc.K               = (uint32_t) L.wo->ne[0];
            wpc.rms_eps         = G.rms_eps;
            wpc.post_nw_va      = L.attn_post_norm ? agx_tensor_gpu_va(L.attn_post_norm) : 0ull;
            if (!agx_cdm_dispatch(stream, k_gemv_rn, gemv_rn_gx, 1u, 1u,
                                  &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_w15_hits;
        } else {
            if (!(use_dspark_wo_f16 &&
                  try_w9_q8_gemv(agx_tensor_gpu_va(L.wo), va_attn_out, va_wo_out,
                                 (uint32_t) L.wo->ne[1], (uint32_t) L.wo->ne[0],
                                 (uint32_t) L.wo->ne[1], false, AGX_BARRIER_STRONG_USC))) {
                if (!dispatch_dense_mm(ctx, stream, L.wo, va_attn_out, va_wo_out, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            agx_w7_dspark_post_op_push rpc{};
            rpc.va0 = va_wo_out;
            rpc.va1 = inp_l_va;
            rpc.va2 = L.attn_post_norm ? agx_tensor_gpu_va(L.attn_post_norm) : 0ull;
            rpc.va4 = agx_tensor_gpu_va(L.ffn_norm);
            rpc.va5 = alt_l_va; // ffn_inp
            rpc.va6 = va_norm;  // ffn_norm_out
            rpc.va8 = va_norm_f16;
            rpc.op  = 0u; // RES_NORM
            rpc.p0  = D;
            rpc.p1  = M;
            rpc.f0  = G.rms_eps;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, M, 1u, 1u,
                                  &rpc, sizeof(rpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.wo_ns)) return false;

        // 1f+1g. Zero-SRAM Zero-Barrier Direct-L1 FP16 Gate+Up+GLU (or generic fallback for non-Q8_0)
        if (use_w12_gu_f16) {
            const bool skip_gu_y_f32 = w53_use_gu && use_fused_dn_rn;
            agx_w7_dspark_gate_up_glu_push gupc{};
            gupc.wg_va     = agx_tensor_gpu_va(L.ffn_gate);
            gupc.wu_va     = agx_tensor_gpu_va(L.ffn_up);
            gupc.x_va      = va_norm_f16;
            gupc.y_va      = skip_gu_y_f32 ? 0ull : va_inter;
            gupc.y_f16_va  = va_inter_f16;
            gupc.M         = M;
            gupc.N         = F;
            gupc.K         = D;
            gupc.glu_op    = L.glu_op;
            gupc.glu_alpha = L.glu_alpha;
            gupc.glu_limit = L.glu_limit;
            if (!agx_cdm_dispatch(stream, k_gu, (F + 7u) / 8u, 1u, 1u,
                                  &gupc, sizeof(gupc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        } else {
            const uint64_t g_va = va_gu_out;
            const uint64_t u_va = va_gu_out + (uint64_t) M * F * sizeof(float);
            const uint32_t g_str = F, u_str = F;
            if (!dispatch_dense_mm(ctx, stream, L.ffn_gate, va_norm, g_va, M, AGX_BARRIER_NONE)) return false;
            if (!dispatch_dense_mm(ctx, stream, L.ffn_up,   va_norm, u_va, M, AGX_BARRIER_STRONG_USC)) return false;

            agx_w7_dspark_post_op_push gpc{};
            gpc.va0 = g_va;
            gpc.va1 = u_va;
            gpc.va2 = va_inter;
            gpc.op  = 1u; // GLU
            gpc.p0  = F;
            gpc.p1  = M;
            gpc.p2  = g_str;
            gpc.p3  = u_str;
            gpc.p4  = L.glu_op;
            gpc.f0  = L.glu_alpha;
            gpc.f1  = L.glu_limit;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, (F + 255u) / 256u, M, 1u,
                                  &gpc, sizeof(gpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.gu_ns)) return false;

        // 1h+1i. Wave 15 / Wave 53 Fused 32-ActSG FFN Down + [post_ffw_norm] + ResAdd + [out_scale] + Next Attn/Output RMSNorm + FP16
        if (use_fused_dn_rn) {
            const bool next_uses_qkv_f16 = !is_last_layer &&
                                           (D % 256u) == 0u && (hd == 128u) && (M >= 1u && M <= 8u) &&
                                           (k_qkv_rf != nullptr) && ((il + 1u) < AGX_W7_DSPARK_MAX_LAYERS) &&
                                           (eng->dspark_bound.w_qkv_bo[il + 1u] != nullptr) &&
                                           (eng->dspark_bound.wq_src_va[il + 1u] == agx_tensor_gpu_va(G.layers[il + 1u].wq)) &&
                                           ((Hq + (G.layers[il + 1u].wv ? 2u * Hkv : Hkv)) <= 64u) &&
                                           (eng->dspark_bound.w_qkv_rows[il + 1u] == (Hq + (G.layers[il + 1u].wv ? 2u * Hkv : Hkv)) * 128u);
            const bool skip_dn_norm_f32 = w53_use_rn && next_uses_qkv_f16;
            agx_w14_dspark_gemv_res_norm_push dpc{};
            dpc.w_va            = agx_tensor_gpu_va(L.ffn_down);
            dpc.x_f16_va        = va_inter_f16;
            dpc.res_va          = alt_l_va; // ffn_inp
            dpc.out_sc_va       = L.out_scale ? agx_tensor_gpu_va(L.out_scale) : 0ull;
            dpc.next_nw_va      = is_last_layer ? agx_tensor_gpu_va(G.output_norm)
                                                : agx_tensor_gpu_va(G.layers[il + 1u].attn_norm);
            dpc.out_cur_va      = inp_l_va; // l_out -> next layer's inpL
            dpc.out_norm_va     = skip_dn_norm_f32 ? 0ull : va_norm;  // next layer's attn_norm OR result_norm
            dpc.export_norm_va  = is_last_layer ? G.result_norm_va : 0ull;
            dpc.out_norm_f16_va = va_norm_f16;
            dpc.ss_va           = va_ss;
            dpc.done_cnt_va     = va_done_cnt;
            dpc.M               = M;
            dpc.N               = D;
            dpc.K               = (uint32_t) L.ffn_down->ne[0];
            dpc.rms_eps         = G.rms_eps;
            dpc.post_nw_va      = L.ffn_post_norm ? agx_tensor_gpu_va(L.ffn_post_norm) : 0ull;
            if (!agx_cdm_dispatch(stream, k_gemv_rn, gemv_rn_gx, 1u, 1u,
                                  &dpc, sizeof(dpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            ++n_d15_hits;
        } else {
            if (!(use_w12_gu_f16 && L.ffn_down->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(L.ffn_down) &&
                  try_w9_q8_gemv(agx_tensor_gpu_va(L.ffn_down), va_inter_f16,
                                 va_wo_out, (uint32_t) L.ffn_down->ne[1], (uint32_t) L.ffn_down->ne[0],
                                 (uint32_t) L.ffn_down->ne[1], false, AGX_BARRIER_STRONG_USC))) {
                if (!dispatch_dense_mm(ctx, stream, L.ffn_down, va_inter, va_wo_out, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            agx_w7_dspark_post_op_push rpc{};
            rpc.va0 = va_wo_out;
            rpc.va1 = alt_l_va; // ffn_inp
            rpc.va2 = L.ffn_post_norm ? agx_tensor_gpu_va(L.ffn_post_norm) : 0ull;
            rpc.va3 = L.out_scale     ? agx_tensor_gpu_va(L.out_scale)     : 0ull;
            rpc.va4 = is_last_layer ? agx_tensor_gpu_va(G.output_norm)
                                    : agx_tensor_gpu_va(G.layers[il + 1u].attn_norm);
            rpc.va5 = inp_l_va; // l_out -> next layer's inpL
            rpc.va6 = va_norm;  // next layer's attn_norm OR result_norm
            rpc.va7 = is_last_layer ? G.result_norm_va : 0ull;
            rpc.va8 = va_norm_f16;
            rpc.op  = 0u; // RES_NORM
            rpc.p0  = D;
            rpc.p1  = M;
            rpc.f0  = G.rms_eps;
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_post_op, M, 1u, 1u,
                                  &rpc, sizeof(rpc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.dn_ns)) return false;
    }

    // Step 2 + Step 3 Wave 15 Overlap:
    //   1) Pre-dispatch step-1 joint_gru_direct (AGX_BARRIER_NONE!) to run CONCURRENTLY behind LM Head
    //      (also initializes L.dspark_prev + zeros h_nextn[0], completely eliminating MARKOV_INIT!).
    //   2) LM Head writes slot 0 directly into G.final_out_va (eliminating 1.6 MB slot-0 DRAM copy!).
    bool pre_ran_step1_gru = false;
    bool slot0_written     = false;
    {
        agx_slc_arena * slc_mk = agx_backend_get_slc_arena(ctx);
        const auto & mw = G.markov;
        const bool can_pre_gru = (slc_mk != nullptr) &&
                                 (mw.joint_proj != nullptr) && (mw.markov_w1 != nullptr) &&
                                 !mw.sample_from_anchor && (G.block_drafts >= 2u) &&
                                 (mw.rank > 0u && mw.rank <= 256u) &&
                                 (eng->k_w7_dspark_joint_gru != nullptr) &&
                                 (mw.joint_proj->type == GGML_TYPE_F32 || mw.joint_proj->type == GGML_TYPE_F16 ||
                                  mw.joint_proj->type == GGML_TYPE_BF16 || mw.joint_proj->type == GGML_TYPE_Q8_0) &&
                                 (mw.joint_proj->ne[0] % 8 == 0);
        if (can_pre_gru) {
            const agx_w4_slc_layout Lmk = agx_w4_partition_slc(slc_mk);
            const bool has_frnn = (mw.has_f_rnn && G.rnn_state_va != 0ull);
            uint32_t jp_rb = 0u, w1_rb = 0u;
            const uint32_t jp_wt = agx_inkling2_tensor_wtype(mw.joint_proj, &jp_rb);
            const uint32_t w1_wt = agx_inkling2_tensor_wtype(mw.markov_w1,  &w1_rb);
            agx_w7_dspark_joint_gru_push jpc{};
            jpc.joint_in_va         = Lmk.dspark_in;
            jpc.joint_w_va          = agx_tensor_gpu_va(mw.joint_proj);
            jpc.joint_b_va          = mw.joint_proj_b ? agx_tensor_gpu_va(mw.joint_proj_b) : 0ull;
            jpc.state_va            = Lmk.dspark_state + 4096ull;
            jpc.markov_out_va       = Lmk.dspark_markov;
            jpc.n_joint             = 2u * mw.rank + (has_frnn ? 2u * mw.n_embd : mw.n_embd);
            jpc.rank                = mw.rank;
            jpc.n_blocks            = G.n_blocks;
            jpc.w_wtype             = jp_wt;
            jpc.w_row_bytes         = jp_rb;
            jpc.zero_state          = 1u;
            jpc.state_in_va         = Lmk.dspark_state;
            jpc.direct_w1_va        = agx_tensor_gpu_va(mw.markov_w1);
            jpc.direct_prev_tok_va  = G.inp_tokens_va;
            jpc.direct_hidden_va    = va_norm;
            jpc.direct_f_rnn_va     = has_frnn ? G.rnn_state_va : 0ull;
            jpc.init_prev_out_va    = Lmk.dspark_prev;
            jpc.init_zero_hnextn_va = (G.rnn_state_va != 0ull) ? G.final_h_nextn_va : 0ull;
            jpc.n_embd              = mw.n_embd;
            jpc.block_drafts        = G.block_drafts;
            jpc.draft_pos           = 1u;
            jpc.w1_wtype            = w1_wt;
            jpc.w1_row_bytes        = w1_rb;
            jpc.direct_flags        = 1u | (has_frnn ? 2u : 0u); // bit0=strided anchor_toks[blk*block_drafts]
            if (!agx_cdm_dispatch(stream, eng->k_w7_dspark_joint_gru, mw.rank, G.n_blocks, 1u,
                                  &jpc, sizeof(jpc), AGX_BARRIER_NONE)) {
                return false;
            }
            pre_ran_step1_gru = true;
            if (!dprof_flush(dprof.pre_gru_ns)) return false;
        }

        agx_weight_layout lm_layout = AGX_WEIGHT_F32;
        if (!agx_gemm_infer_weight_layout(G.output, &lm_layout)) return false;
        const bool lm_allow_m8 = true;
        const bool route_slot0 = (!mw.sample_from_anchor && G.final_out_va != 0ull && G.block_drafts >= 1u);
        const bool use_w56_dspark_lm = ((agx_w56_fuse_mask() & 0x01u) != 0u &&
                                        lm_layout == AGX_WEIGHT_NVFP4_REPACKED &&
                                        (D % 64u) == 0u && M >= 5u && M <= 8u &&
                                        eng->k_w56_dspark_lm_nvfp4_m58_mma_f16 != nullptr);
        const agx_kernel * k_lm_nvfp4 = use_w56_dspark_lm
            ? eng->k_w56_dspark_lm_nvfp4_m58_mma_f16
            : (((w51_mask & 0x01u) != 0u &&
                lm_layout == AGX_WEIGHT_NVFP4_REPACKED &&
                (D % 64u) == 0u && M >= 1u && M <= 4u)
               ? eng->k_w51_dspark_lm_nvfp4_m4
               : nullptr);
        const bool use_w58_dspark_lm_q8 = ((agx_w58_q8_mask() & 0x04u) != 0u &&
                                           lm_layout == AGX_WEIGHT_Q8_0_REPACKED &&
                                           (D % 256u) == 0u && M >= 2u && M <= 8u &&
                                           eng->k_w58_dspark_lm_q8_m28_mma_f16 != nullptr);
        if (k_lm_nvfp4 != nullptr) {
            agx_w9_q8_gemv_m_push pc{};
            pc.w_va             = agx_tensor_gpu_va(G.output);
            pc.x_va             = va_norm_f16;
            pc.y_va             = va_lm_pad;
            pc.M                = M;
            pc.N                = G.n_vocab;
            pc.K                = D;
            pc.x_stride         = D;
            pc.y_stride         = G.n_vocab_padded;
            pc.slot0_y_va       = route_slot0 ? G.final_out_va : 0ull;
            pc.slot0_y_stride   = route_slot0 ? (G.block_drafts * G.n_vocab) : 0u;
            pc.slot0_blk_drafts = route_slot0 ? G.block_drafts : 0u;
            const uint32_t lm_gx = use_w56_dspark_lm ? ((G.n_vocab + 63u) / 64u) : ((G.n_vocab + 31u) / 32u);
            if (!agx_cdm_dispatch(stream, k_lm_nvfp4, lm_gx, 1u, 1u,
                                  &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            slot0_written = route_slot0;
            dprof.lm_w9   = true;
        } else if (use_w58_dspark_lm_q8) {
            agx_w9_q8_gemv_m_push pc{};
            pc.w_va             = agx_tensor_gpu_va(G.output);
            pc.x_va             = va_norm_f16;
            pc.y_va             = va_lm_pad;
            pc.M                = M;
            pc.N                = G.n_vocab;
            pc.K                = D;
            pc.x_stride         = D;
            pc.y_stride         = G.n_vocab_padded;
            pc.slot0_y_va       = route_slot0 ? G.final_out_va : 0ull;
            pc.slot0_y_stride   = route_slot0 ? (G.block_drafts * G.n_vocab) : 0u;
            pc.slot0_blk_drafts = route_slot0 ? G.block_drafts : 0u;
            if (!agx_cdm_dispatch(stream, eng->k_w58_dspark_lm_q8_m28_mma_f16, (G.n_vocab + 15u) / 16u, 1u, 1u,
                                  &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
            slot0_written = route_slot0;
            dprof.lm_w9   = true;
        } else if (lm_layout == AGX_WEIGHT_Q8_0_REPACKED &&
            try_w9_q8_gemv(agx_tensor_gpu_va(G.output), va_norm_f16,
                           va_lm_pad, G.n_vocab, D, G.n_vocab_padded,
                           lm_allow_m8, AGX_BARRIER_STRONG_USC,
                           route_slot0 ? G.final_out_va : 0ull,
                           route_slot0 ? (G.block_drafts * G.n_vocab) : 0u,
                           route_slot0 ? G.block_drafts : 0u)) {
            slot0_written = route_slot0;
            dprof.lm_w9 = true;
        } else {
            agx_gemm_desc d{};
            d.w_va         = agx_tensor_gpu_va(G.output);
            d.x_va         = va_norm;
            d.y_va         = va_lm_pad;
            d.M            = M;
            d.N            = G.n_vocab_padded;
            d.K            = D;
            d.layout       = lm_layout;
            d.prec_f32     = (lm_layout != AGX_WEIGHT_NVFP4_REPACKED) && G.lm_head_prec_f32;
            d.post_barrier = AGX_BARRIER_STRONG_USC;
            if (!agx_gemm_dispatch(ctx, stream, d)) {
                return false;
            }
        }
        if (!dprof_flush(dprof.lm_ns)) return false;
    }

    // Step 3: Fused 4-Step DSpark Markov Head (+ fused last-WG merge + inline backend top_k/top_k_rows!)
    if (!agx_dspark_dispatch_markov_head_w7(eng, stream, G.markov,
                                            G.inp_tokens_va, va_lm_pad, G.n_vocab_padded,
                                            va_norm, G.rnn_state_va, G.rnn_state_va,
                                            G.final_out_va, G.final_h_nextn_va,
                                            G.n_blocks, G.block_drafts,
                                            AGX_BARRIER_MEMORY_HOST,
                                            G.has_any_topk ? G.topk_rows.data() : nullptr,
                                            G.has_any_topk ? (uint32_t) G.topk_rows.size() : 0u,
                                            pre_ran_step1_gru, slot0_written, va_w2_done_cnt,
                                            dspark_profile ? &dprof : nullptr)) {
        return false;
    }

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    const bool   emit_stats = agx_flag_stats();
    uint64_t gpu_ns = 0;
    if (!dspark_profile) {
        if (agx_cdm_submit(stream, true, emit_stats ? &gpu_ns : nullptr) != 0) {
            AGX_LOG_ERROR("execute_dspark_draft_cgraph: CDM submit failed");
            return false;
        }
    }

    if (dspark_profile) {
        const uint64_t body_ns   = dprof.inp_ns + dprof.qkv_ns + dprof.fa_ns + dprof.wo_ns + dprof.gu_ns + dprof.dn_ns;
        const uint64_t markov_ns = dprof.pre_gru_ns + dprof.mk_init_ns + dprof.mk_slot0_w2_ns +
                                   dprof.mk_slot0_mrg_ns + dprof.mk_gru_ns + dprof.mk_w2_ns + dprof.mk_mrg_ns;
        const uint64_t sum_ns    = body_ns + dprof.lm_ns + markov_ns;
        std::fprintf(stderr,
                     "[ggml-agx DSPARK_PROFILE] M=%u blk=%u drafts=%u eff=%u layers=%u n_kv=%u kv=%s "
                     "q16=%u w15=%u d15=%u lm_w9=%u q4=%u fmrg=%u | "
                     "inp=%.3f qkv=%.3f fa=%.3f wo=%.3f gu=%.3f dn=%.3f | "
                     "pre_gru=%.3f lm=%.3f | "
                     "mk_init=%.3f s0_w2=%.3f s0_mrg=%.3f gru=%.3f(%u) w2=%.3f(%u) mrg=%.3f(%u) | "
                     "body=%.3f markov=%.3f sum=%.3fms\n",
                     M, G.n_blocks, G.block_drafts, dprof.eff_drafts, G.n_layers,
                     G.n_layers > 0 ? G.layers[0].n_kv : 0u,
                     G.n_layers > 0 && G.layers[0].kv_is_q8 ? "Q8_0" : "F16",
                     n_q16_hits, n_w15_hits, n_d15_hits, (unsigned) dprof.lm_w9,
                     (unsigned) dprof.use_q4_mk, (unsigned) dprof.fuse_merge,
                     (double) dprof.inp_ns * 1e-6, (double) dprof.qkv_ns * 1e-6,
                     (double) dprof.fa_ns * 1e-6, (double) dprof.wo_ns * 1e-6,
                     (double) dprof.gu_ns * 1e-6, (double) dprof.dn_ns * 1e-6,
                     (double) dprof.pre_gru_ns * 1e-6, (double) dprof.lm_ns * 1e-6,
                     (double) dprof.mk_init_ns * 1e-6, (double) dprof.mk_slot0_w2_ns * 1e-6,
                     (double) dprof.mk_slot0_mrg_ns * 1e-6,
                     (double) dprof.mk_gru_ns * 1e-6, dprof.n_gru,
                     (double) dprof.mk_w2_ns * 1e-6, dprof.n_w2,
                     (double) dprof.mk_mrg_ns * 1e-6, dprof.n_mrg,
                     (double) body_ns * 1e-6, (double) markov_ns * 1e-6, (double) sum_ns * 1e-6);
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx DSPARK MK STATS] layers=%u M=%u blk=%u drafts=%u kv=%s q16=%u w15=%u d15=%u "
                     "dispatches=%llu submits=%llu usc_bar=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     G.n_layers, M, G.n_blocks, G.block_drafts, G.layers[0].kv_is_q8 ? "Q8_0" : "F16",
                     n_q16_hits, n_w15_hits, n_d15_hits,
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.submits             - cdm_before.submits),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }
    return true;
}

} // namespace

static std::atomic<uint32_t> g_dspark_active_drafts{0u};

extern "C" void agx_inkling2_set_dspark_active_drafts(uint32_t n) {
    g_dspark_active_drafts.store(n, std::memory_order_relaxed);
}

extern "C" uint32_t agx_inkling2_consume_dspark_active_drafts(void) {
    return g_dspark_active_drafts.exchange(0u, std::memory_order_relaxed);
}

struct agx_moe_mk_prof_ns {
    uint64_t     grp_ns    = 0;
    uint64_t     s5_ns     = 0;
    uint64_t     s6_ns     = 0;
    uint64_t     reduce_ns = 0;
    const char * mode      = "other";
};
void agx_moe_set_mk_profile(agx_moe_runner * r, agx_moe_mk_prof_ns * prof);

extern "C" bool agx_inkling2_try_execute(agx_backend_context * ctx, struct ggml_cgraph * cgraph) {
    if (!ctx || !ctx->drm || !ctx->stream || !ctx->compiler || !cgraph) {
        return false;
    }
    if (agx_flag_no_megakernel()) {
        return false;
    }

    // 1. Discover Inkling-2-Mini 48-pass decode graph (M=1..8) OR DSpark Inject / Draft graph
    w4_discovered_graph G;
    if (!discover_inkling2_cgraph(cgraph, G)) {
        w8_dspark_inject_graph IG;
        if (discover_dspark_inject_cgraph(cgraph, IG)) {
            return execute_dspark_inject_cgraph(ctx, IG);
        }
        w7_dspark_draft_graph DG;
        if (discover_dspark_draft_cgraph(cgraph, DG)) {
            return execute_dspark_draft_cgraph(ctx, DG);
        }
        return false;
    }

    const uint32_t M  = G.n_tokens;
    const uint32_t D  = 2304u;
    const auto &   hp = G.hp;
    const auto &   W  = G.W;
    if (M == 0u || M > 8u) {
        return false;
    }

    // 2. Ensure engine, kernels, SLC arena, GEMM, KV-hybrid & MoE runners are ready
    const bool   mk_dbg  = agx_flag_mk_debug();
    agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
    if (!eng || !agx_inkling2_precompile_w4(eng)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] eng=%d precompile_w4 failed\n", !!eng);
        return false;
    }
    agx_slc_arena * slc = agx_backend_get_slc_arena(ctx);
    if (!slc || !agx_gemm_init(ctx)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] slc=%d gemm_init failed\n", !!slc);
        return false;
    }
    if (!ctx->kv_hybrid_state) {
        agx_kv_hybrid_config kcfg;
        kcfg.n_slots = 48;
        kcfg.max_full_tokens = 4096;
        ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
        if (!ctx->kv_hybrid_state) {
            if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] kv_hybrid_create failed\n");
            return false;
        }
    }
    if (!ctx->moe_state) {
        ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
        if (!ctx->moe_state) {
            if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] moe_create failed\n");
            return false;
        }
    }
    if (!ensure_w4_bound_model(eng, W)) {
        if (mk_dbg) std::fprintf(stderr, "[ggml-agx MK FAIL] ensure_w4_bound_model failed\n");
        return false;
    }

    auto * kv_pool    = static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state);
    auto * moe_runner = static_cast<agx_moe_runner *>(ctx->moe_state);
    agx_cdm_stream * stream = ctx->stream;
    const agx_w4_slc_layout L = agx_w4_partition_slc(slc);

    const auto t_enc_beg = std::chrono::steady_clock::now();
    agx_cdm_stream_reset(stream);
    agx_cdm_stats cdm_before{};
    agx_cdm_get_stats(stream, &cdm_before);

    static bool printed_dbg = false;
    if (mk_dbg && !printed_dbg) {
        printed_dbg = true;
        std::fprintf(stderr,
                     "[ggml-agx MK DEBUG] M=%u n_out=%u kv=%s n_kv0=%u n_kv5=%u "
                     "eps=%.1e qk_clip=%.3f rel_clip=%.3f situ=(%.3f,%.3f) rtr_scale=%.4f rtr_eps=%.1e "
                     "tau=(floor=%u,alpha=%.4f) softcap=%.2f k_rot=%d v_rot=%d "
                     "dtypes: emb=%s wq=%s(r%d) rel_b=%s ctrl_d=%s exp0=%s(r%d,gs%d,ds%d,epb%d) exp20=%s(r%d) out=%s(r%d) coal0=%d\n",
                     M, G.n_out, G.passes[0].kv_is_q8 ? "Q8_0" : "F16", G.passes[0].n_kv, G.passes[5].n_kv,
                     hp.f_norm_rms_eps, hp.f_qk_clip, hp.f_relative_clip, hp.situ_beta, hp.situ_linear_beta,
                     hp.expert_weights_scale, hp.expert_weights_norm_eps,
                     hp.n_log_scale_floor, hp.f_log_scale_alpha, hp.f_final_logit_softcapping,
                     (int) G.passes[0].has_k_rot, (int) G.passes[0].has_v_rot,
                     ggml_type_name(W.tok_embd->type),
                     ggml_type_name(W.layers[0].wq->type), (int) agx_tensor_is_repacked(W.layers[0].wq),
                     ggml_type_name(W.layers[0].attn_rel_bias->type),
                     ggml_type_name(W.loop_layers[0].ctrl_down[0]->type),
                     ggml_type_name(W.layers[0].ffn_gate_up_exps->type),
                     (int) agx_tensor_is_repacked(W.layers[0].ffn_gate_up_exps),
                     !!W.layers[0].ffn_gate_up_exps_s, !!W.layers[0].ffn_down_exps_s, !!W.layers[0].ffn_exp_probs_b,
                     ggml_type_name(W.layers[20].ffn_gate_up_exps->type),
                     (int) agx_tensor_is_repacked(W.layers[20].ffn_gate_up_exps),
                     ggml_type_name(W.output->type), (int) agx_tensor_is_repacked(W.output),
                     (int) eng->w4_model.layers[0].valid);
    }

    // Static zero-copy slot mapping inside slc->res_blocks[0..7]:
    //   [0]=h_0, [1]=prelude, [2]=h_12_p0/p2, [3]=h_12_p1, [4]=bank_out, [5]=cur_p2, [6]=h_alt, [7]=ffn_inp
    const uint64_t va_h_0      = slc->res_blocks[0];
    const uint64_t va_prelude  = slc->res_blocks[1];
    const uint64_t va_h12_even = slc->res_blocks[2];
    const uint64_t va_h12_odd  = slc->res_blocks[3];
    const uint64_t va_bank_out = slc->res_blocks[4];
    const uint64_t va_cur_p2   = slc->res_blocks[5];
    const uint64_t va_h_alt    = slc->res_blocks[6];
    const uint64_t va_ffn_inp  = slc->res_blocks[7];

    // Wave 49: Opt-in per-stage GPU profiler (GGML_AGX_MK_PROFILE=1). Zero overhead when unset/0!
    static const bool mk_profile = agx_env_nonzero("GGML_AGX_MK_PROFILE");
    constexpr size_t PROF_ARGS_TOTAL_B = 131072u;
    constexpr size_t PROF_ARGS_QD_OFF  = 122880u; // Fixed 8KB tail slot for per-layer qd
    size_t prof_args_off = 0u;
    if (mk_profile && !eng->prof_args_bo) {
        eng->prof_args_bo = agx_bo_alloc(ctx->drm, PROF_ARGS_TOTAL_B,
                                         AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO,
                                         "inkling2-mk-prof-args");
        if (!eng->prof_args_bo) {
            AGX_LOG_ERROR("agx_inkling2_try_execute: failed to allocate prof_args_bo");
            return false;
        }
    }
    auto alloc_prof_args = [&](size_t bytes, size_t align, void ** out_cpu) -> uint64_t {
        if (!mk_profile) {
            return agx_cdm_alloc_args(stream, bytes, align, out_cpu);
        }
        const size_t aligned = agx_align_up(prof_args_off, align);
        if (aligned + bytes > PROF_ARGS_QD_OFF || !eng->prof_args_bo || !eng->prof_args_bo->cpu_ptr) {
            return 0ull;
        }
        prof_args_off = aligned + bytes;
        if (out_cpu) {
            *out_cpu = static_cast<uint8_t *>(eng->prof_args_bo->cpu_ptr) + aligned;
        }
        return eng->prof_args_bo->gpu_va + aligned;
    };
    uint64_t prof_step0_ns     = 0;
    uint64_t prof_attn_in_ns   = 0;
    uint64_t prof_qkv_ns       = 0;
    uint64_t prof_rel_ns       = 0;
    uint64_t prof_fa_swa_ns    = 0;
    uint64_t prof_fa_full_ns   = 0;
    uint64_t prof_wo_ns        = 0;
    uint64_t prof_moe_other_ns = 0;
    uint64_t prof_lm_ns        = 0;
    uint64_t prof_greedy_ns    = 0;
    agx_w17_hm3_prof   prof_hm3{};
    agx_w17_hm4_prof   prof_hm4{};
    agx_moe_mk_prof_ns prof_moe{};
    uint32_t prof_uniq_sum = 0u;
    uint32_t prof_uniq_min = 0xFFFFFFFFu;
    uint32_t prof_uniq_max = 0u;
    auto prof_flush = [&](uint64_t & accum_ns) -> bool {
        if (!mk_profile) return true;
        uint64_t ns = 0;
        if (agx_cdm_submit(stream, true, &ns) != 0) return false;
        agx_cdm_stream_reset(stream);
        accum_ns += ns;
        return true;
    };
    struct mk_moe_prof_guard {
        agx_moe_runner * r;
        ~mk_moe_prof_guard() { if (r) agx_moe_set_mk_profile(r, nullptr); }
    } moe_prof_guard{ mk_profile ? moe_runner : nullptr };
    if (mk_profile) {
        agx_moe_set_mk_profile(moe_runner, &prof_moe);
    }

    auto alloc_block_ptrs = [&](const std::vector<uint64_t> & blk_vec) -> uint64_t {
        if (blk_vec.empty()) return 0ull;
        void * cpu_p = nullptr;
        uint64_t va = alloc_prof_args(blk_vec.size() * sizeof(uint64_t), 16, &cpu_p);
        if (!va || !cpu_p) return 0ull;
        // Order: [b_{k-1}, ..., b_0] matching llama_model_inkling2::graph::mix_stack
        auto * dst = static_cast<uint64_t *>(cpu_p);
        for (size_t k = 0; k < blk_vec.size(); ++k) {
            dst[k] = blk_vec[blk_vec.size() - 1u - k];
        }
        return va;
    };

    auto target_l_out_va = [&](uint32_t v, uint64_t cur_va) -> uint64_t {
        if (v == 5u)  return va_prelude;
        if (v == 11u) return va_h12_even;
        if (v == 17u) return va_bank_out;
        if (v == 23u) return va_h12_odd;
        if (v == 29u) return va_bank_out;
        if (v == 35u) return va_h12_even;
        if (v == 41u) return va_cur_p2;
        return (cur_va == slc->h_cur) ? va_h_alt : slc->h_cur;
    };

    auto emit_layer_inp_stores = [&](const std::vector<w4_layer_inp_store> & stores, uint64_t src_va) -> bool {
        for (const auto & st : stores) {
            const bool vec4_ok = ((D & 3u) == 0u) && ((st.dst_nb1_B & 15u) == 0u);
            w4_scatter_rows_f32_push sp{
                src_va, st.ids_va, st.dst_va, D, M, st.dst_nb1_B,
                (st.ids_is_i64 ? 1u : 0u) | (vec4_ok ? 2u : 0u)
            };
            const uint32_t gx = vec4_ok ? (((D >> 2u) + 255u) / 256u) : ((D + 255u) / 256u);
            if (!agx_cdm_dispatch(stream, eng->k_w4_scatter_rows_f32, gx, M, 1u,
                                  &sp, sizeof(sp), AGX_BARRIER_NONE)) {
                return false;
            }
        }
        return true;
    };

    auto emit_step0 = [&]() -> bool {
        uint32_t emb_rb = 0;
        embd_rmsnorm_push ep{};
        ep.embd_va    = agx_tensor_gpu_va(W.tok_embd);
        ep.tok_ids_va = G.inp_tokens_va;
        ep.norm_w_va  = agx_tensor_gpu_va(W.tok_norm);
        ep.dst_va     = va_h_0;
        ep.n_embd     = D;
        ep.n_tokens   = M;
        ep.wtype      = agx_inkling2_tensor_wtype(W.tok_embd, &emb_rb);
        ep.row_bytes  = emb_rb;
        ep.eps        = hp.f_norm_rms_eps;
        if (!agx_cdm_dispatch(stream, eng->k_embd_rmsnorm, M, 1u, 1u, &ep, sizeof(ep), AGX_BARRIER_NONE)) {
            return false;
        }
        for (uint32_t v = 0; v < 48u; ++v) {
            if (G.passes[v].rs_zero_va && G.passes[v].rs_zero_elems > 0u) {
                w4_fill_f32_push fp{ G.passes[v].rs_zero_va, G.passes[v].rs_zero_elems, 0.0f };
                if (!agx_cdm_dispatch(stream, eng->k_w4_fill_f32, (fp.n_elems + 255u) / 256u, 1u, 1u,
                                      &fp, sizeof(fp), AGX_BARRIER_NONE)) {
                    return false;
                }
            }
        }
        if (G.export_tok_norm != 0ull) {
            copy_f32_push cp{ va_h_0, G.export_tok_norm, M * D, 0u };
            agx_cdm_barrier_usc(stream);
            if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (M * D + 255u) / 256u, 1u, 1u,
                                  &cp, sizeof(cp), AGX_BARRIER_NONE)) {
                return false;
            }
        }
        agx_cdm_barrier_usc(stream);

        if (!emit_layer_inp_stores(G.tok_norm_stores, va_h_0)) {
            return false;
        }

        // Layer 0 has no attn_res_query -> single RMSNorm(va_h_0, blk.0.attn_norm) -> L.x_q + L.x_q_f16
        rmsnorm_f32_push np{
            va_h_0, agx_tensor_gpu_va(W.layers[0].attn_norm), L.x_q,
            D, M, hp.f_norm_rms_eps, 0u, L.x_q_f16
        };
        return agx_cdm_dispatch(stream, eng->k_rmsnorm_f32, M, 1u, 1u, &np, sizeof(np), AGX_BARRIER_STRONG_USC);
    };

    const bool use_legacy_b1 = (M == 1u) && agx_env_nonzero("GGML_AGX_LEGACY_B1");
    if (use_legacy_b1) {
        // --------------------------------------------------------------------
        // B=1 40-WG x 512T SENSE_BARRIER Hybrid Megakernel Path
        // --------------------------------------------------------------------
        const uint32_t kv_q8_0 = G.passes[0].kv_is_q8 ? 1u : 0u;
        bool pass_use_b1_hybrid_fa[48] = {};
        uint32_t pass_moe_idx[48]      = {};
        agx_w5_pass_desc descs[48]{};

        std::vector<uint64_t> p_blocks;
        p_blocks.reserve(6);
        std::vector<uint64_t> p_bank;
        p_bank.reserve(2);
        uint64_t p_cur_va     = va_h_0;
        bool     p_attn_ready = true;

        for (uint32_t v = 0; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const agx_inkling2_loop_tensors * loop = P.has_loop ? &W.loop_layers[P.ip - 6u] : nullptr;

            if ((P.kv_is_q8 ? 1u : 0u) != kv_q8_0) {
                if (mk_dbg) std::fprintf(stderr, "[ggml-agx B1 HYBRID FALLBACK] v=%u mixed kv_q8\n", v);
                return false;
            }
            if (!C.valid || !C.in_coal[0] || !C.in_coal[1] || !C.in_coal[2] ||
                !C.in_coal[4] || !C.in_coal[5]) {
                if (mk_dbg) std::fprintf(stderr, "[ggml-agx B1 HYBRID FALLBACK] v=%u coal invalid\n", v);
                return false;
            }
            agx_weight_layout wo_lay = AGX_WEIGHT_F32, gu_lay = AGX_WEIGHT_F32, dn_lay = AGX_WEIGHT_F32;
            if (!agx_gemm_infer_weight_layout(layer.wo,               &wo_lay) ||
                !agx_gemm_infer_weight_layout(layer.ffn_gate_up_exps, &gu_lay) ||
                !agx_gemm_infer_weight_layout(layer.ffn_down_exps,    &dn_lay) ||
                wo_lay != AGX_WEIGHT_Q8_0_REPACKED || gu_lay != dn_lay ||
                (gu_lay != AGX_WEIGHT_NVFP4_REPACKED && gu_lay != AGX_WEIGHT_Q8_0_REPACKED) ||
                (gu_lay == AGX_WEIGHT_Q8_0_REPACKED && P.has_loop)) {
                if (mk_dbg) std::fprintf(stderr, "[ggml-agx B1 HYBRID FALLBACK] v=%u layouts wo=%u gu=%u dn=%u\n",
                                         v, (unsigned) wo_lay, (unsigned) gu_lay, (unsigned) dn_lay);
                return false;
            }
            pass_moe_idx[v] = (gu_lay == AGX_WEIGHT_Q8_0_REPACKED) ? 1u : 0u;

            const uint32_t mask_row_stride = (P.n_kv + 7u) & ~7u;
            const size_t   mask_need_B     = (size_t) 24u * mask_row_stride * sizeof(uint16_t);
            const bool     b1_hybrid_fa_ok = (mask_need_B <= L.kq_mask_f16_bytes) &&
                                             (P.is_swa ? (P.n_kv <= 4096u) : (P.n_kv <= 1024u));
            pass_use_b1_hybrid_fa[v] = b1_hybrid_fa_ok;
            if (!b1_hybrid_fa_ok && P.v_rot_dim == 128u) {
                return false;
            }
            if (P.has_loop) {
                if (hp.gate_rank != 64u) return false;
                for (int c = 0; c < 4; ++c) {
                    if (loop->ctrl_down[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_gain[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_forget[c]->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
            }

            if (v == 18u || v == 30u) {
                p_bank.clear();
                p_bank.push_back((v == 18u) ? va_h12_even : va_h12_odd);
                p_blocks.clear();
                p_blocks.push_back(va_h_0);
                p_cur_va = va_prelude;
                p_attn_ready = false;
            }
            const bool need_qkv_mix = (P.has_loop && !p_attn_ready);
            if (need_qkv_mix && !P.is_swa) return false;

            auto & d = descs[v];
            const bool same_qkv_inp = (P.is_swa && !P.has_loop);

            // 1. SLC Arena / Activation VAs
            d.x_q_va            = L.x_q;
            d.x_k_va            = same_qkv_inp ? L.x_q : L.x_k;
            d.x_v_va            = same_qkv_inp ? L.x_q : L.x_v;
            d.qkv_in_va[0]      = L.qkv_in_0;
            d.qkv_in_va[1]      = L.qkv_in_1;
            d.qkv_in_va[2]      = L.qkv_in_2;
            d.qkv_buf_va        = slc->qkv_buf;
            if (same_qkv_inp) {
                d.k_raw_va      = slc->qkv_buf + (uint64_t) C.row_off[4] * sizeof(float);
                d.v_raw_va      = slc->qkv_buf + (uint64_t) C.row_off[5] * sizeof(float);
            } else {
                const uint64_t k_off = agx_align_up((size_t) C.q_prefix_rows * sizeof(float), AGX_CACHE_LINE_BYTES);
                const uint64_t v_off = k_off + agx_align_up((size_t) C.row_cnt[4] * sizeof(float), AGX_CACHE_LINE_BYTES);
                d.k_raw_va      = slc->qkv_buf + k_off;
                d.v_raw_va      = slc->qkv_buf + v_off;
            }
            d.q_out_va          = L.q_out;
            d.attn_out_va       = slc->attn_out;
            d.wo_out_va         = L.x_k;
            d.ffn_inp_va        = va_ffn_inp;
            d.k_dyn_va          = P.is_swa ? 0ull : L.k_dyn;
            d.v_dyn_va          = P.is_swa ? 0ull : L.v_dyn;
            d.router_logits_va  = L.router_logits;
            d.router_topk_va    = slc->router_topk;
            d.router_topk_w_va  = slc->router_topk_w;
            d.moe_inter_va      = slc->moe_inter;
            d.moe_out_va        = L.moe_out;
            d.h_msg_va          = slc->h_msg;
            for (int j = 0; j < 3; ++j) {
                d.ctrl_cat_va[j]  = L.ctrl_cat[j];
                d.ctrl_gate_va[j] = L.ctrl_gate[j];
                d.ctrl_gain_va[j] = L.ctrl_gain[j];
            }

            // 2. Loop Controller Weights & Mix Inputs
            if (P.has_loop) {
                d.msg_state_va[0] = p_bank[0];
                d.msg_state_va[1] = va_bank_out;
                d.msg_query_va    = agx_tensor_gpu_va(loop->msg_query);
                if (need_qkv_mix) {
                    d.qkv_mix_cur_va   = p_cur_va;
                    d.qkv_mix_bptrs_va = alloc_block_ptrs(p_blocks);
                    d.qkv_mix_query_va = agx_tensor_gpu_va(layer.attn_res_query);
                    d.qkv_mix_n_blocks = (uint32_t) p_blocks.size();
                    if (!d.qkv_mix_bptrs_va) return false;
                }
                for (int c = 0; c < 4; ++c) {
                    d.ctrl_down_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_down[c]);
                    d.ctrl_gain_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_gain[c]);
                    d.ctrl_forget_w_va[c] = agx_tensor_gpu_va(loop->ctrl_forget[c]);
                }
                d.attn_norm_w_va[0] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_q_inp_norm);
                d.attn_norm_w_va[1] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_k_inp_norm);
                d.attn_norm_w_va[2] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_v_inp_norm);
            }
            d.ffn_norm_w_va = agx_tensor_gpu_va(layer.ffn_norm);

            // 3. Attention Weights, KV Cache & Mask
            d.w_attn_in_va = C.w_attn_in.gpu_va;
            d.wk_byte_off  = C.byte_off[4];
            d.wv_byte_off  = C.byte_off[5];
            if (C.in_coal[3]) {
                d.sink_proj_va    = 0ull;
                d.sinks_va        = slc->qkv_buf + (uint64_t) C.row_off[3] * sizeof(float);
                d.sink_proj_wtype = 0u;
                d.sink_proj_row_B = 0u;
            } else {
                d.sink_proj_va    = agx_tensor_gpu_va(layer.attn_sink_proj);
                d.sinks_va        = L.fallback_qkv;
                d.sink_proj_wtype = agx_inkling2_tensor_wtype(layer.attn_sink_proj, &d.sink_proj_row_B);
            }
            if (!P.is_swa) {
                d.k_conv_proj_va = agx_tensor_gpu_va(layer.attn_k_conv_proj);
                d.v_conv_proj_va = agx_tensor_gpu_va(layer.attn_v_conv_proj);
                d.k_proj_wtype   = agx_inkling2_tensor_wtype(layer.attn_k_conv_proj, &d.k_proj_row_B);
                d.v_proj_wtype   = agx_inkling2_tensor_wtype(layer.attn_v_conv_proj, &d.v_proj_row_B);
            }
            d.q_clip_va    = agx_tensor_gpu_va(layer.attn_q_clip);
            d.r_clip_va    = agx_tensor_gpu_va(layer.attn_rel_clip);
            d.k_conv_w_va  = agx_tensor_gpu_va(layer.attn_k_conv);
            d.v_conv_w_va  = agx_tensor_gpu_va(layer.attn_v_conv);
            d.rel_bias_va  = agx_tensor_gpu_va(layer.attn_rel_bias);
            d.inp_pos_va   = G.inp_pos_va;
            d.r_l_va       = P.r_l_va;
            d.s_copy_va    = G.s_copy_va;
            for (int c = 0; c < 4; ++c) d.cell_va[c] = P.cell_va[c];
            d.k_va         = P.k_va;
            d.v_va         = P.v_va;
            d.k_store_va   = P.k_store_va;
            d.v_store_va   = P.v_store_va;
            d.k_idxs_va    = P.k_idxs_va;
            d.v_idxs_va    = P.v_idxs_va;
            d.rel_pos_va   = P.rel_pos_va;
            d.base_mask_va = P.base_mask_va;
            d.kq_mask_va   = L.kq_mask_f16;
            d.wo_va        = agx_tensor_gpu_va(layer.wo);

            // 4. Post-Attn Stage Prep
            const bool new_block = (P.ip % hp.attn_res_block_size == 0u);
            if (new_block) p_blocks.push_back(p_cur_va);
            d.attn_post_conv_w_va  = agx_tensor_gpu_va(layer.attn_post_conv);
            d.attn_res_va          = new_block ? 0ull : p_cur_va;
            d.attn_bptrs_va        = alloc_block_ptrs(p_blocks);
            d.ffn_res_query_va     = agx_tensor_gpu_va(layer.ffn_res_query);
            d.post_attn_mix_out_va = !P.has_loop ? L.x_q : L.qkv_in_0;
            d.post_attn_n_blocks   = (uint32_t) p_blocks.size();
            if (!d.attn_bptrs_va) return false;

            // 5. Router & MoE Weights
            d.router_w_va    = agx_tensor_gpu_va(layer.ffn_gate_inp);
            d.router_wtype   = agx_inkling2_tensor_wtype(layer.ffn_gate_inp, &d.router_row_B);
            if (d.router_wtype > 2u) return false;
            d.exp_probs_b_va = layer.ffn_exp_probs_b ? agx_tensor_gpu_va(layer.ffn_exp_probs_b) : 0ull;
            d.gu_exps_va     = agx_tensor_gpu_va(layer.ffn_gate_up_exps);
            d.dn_exps_va     = agx_tensor_gpu_va(layer.ffn_down_exps);
            d.gu_slice_B     = agx_repack_slice_stride(layer.ffn_gate_up_exps->type,
                                                       layer.ffn_gate_up_exps->ne[0], layer.ffn_gate_up_exps->ne[1]);
            d.dn_slice_B     = agx_repack_slice_stride(layer.ffn_down_exps->type,
                                                       layer.ffn_down_exps->ne[0], layer.ffn_down_exps->ne[1]);
            d.gu_scale_va    = layer.ffn_gate_up_exps_s ? agx_tensor_gpu_va(layer.ffn_gate_up_exps_s) : 0ull;
            d.dn_scale_va    = layer.ffn_down_exps_s    ? agx_tensor_gpu_va(layer.ffn_down_exps_s)    : 0ull;

            // 6. Post-FFN Stage Prep
            const uint64_t next_cur_va = target_l_out_va(v, p_cur_va);
            const bool is_pass_reset   = (v == 17u || v == 29u);
            const bool is_final_pass   = (v == 47u);
            d.ffn_post_conv_w_va       = agx_tensor_gpu_va(layer.ffn_post_conv);
            d.next_cur_va              = next_cur_va;
            d.export_l_out_va          = P.export_l_out_va;

            bool post_ffn_do_mix  = false;
            bool post_ffn_do_norm = false;
            if (is_final_pass) {
                d.ffn_bptrs_va       = alloc_block_ptrs(p_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(W.output_res_query);
                d.next_norm_w_va[0]  = agx_tensor_gpu_va(W.output_norm);
                d.next_mix_out_va[0] = L.x_q;
                d.next_mix_export_va = G.export_out_norm;
                d.post_ffn_n_blocks  = (uint32_t) p_blocks.size();
                d.post_ffn_n_queries = 1u;
                post_ffn_do_mix      = true;
                post_ffn_do_norm     = true;
                if (!d.ffn_bptrs_va) return false;
            } else if (!is_pass_reset) {
                const auto & Pn      = G.passes[v + 1u];
                const auto & Ln      = W.layers[Pn.ip];
                d.ffn_bptrs_va       = alloc_block_ptrs(p_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(Ln.attn_res_query);
                d.post_ffn_n_blocks  = (uint32_t) p_blocks.size();
                d.post_ffn_n_queries = Pn.is_swa ? 1u : 3u;
                post_ffn_do_mix      = true;
                if (!Pn.has_loop) {
                    post_ffn_do_norm     = true;
                    d.next_norm_w_va[0]  = agx_tensor_gpu_va(Pn.is_swa ? Ln.attn_norm : Ln.attn_q_inp_norm);
                    d.next_norm_w_va[1]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_k_inp_norm) : 0ull;
                    d.next_norm_w_va[2]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_v_inp_norm) : 0ull;
                    d.next_mix_out_va[0] = L.x_q;
                    d.next_mix_out_va[1] = L.x_k;
                    d.next_mix_out_va[2] = L.x_v;
                } else {
                    d.next_mix_out_va[0] = L.qkv_in_0;
                    d.next_mix_out_va[1] = L.qkv_in_1;
                    d.next_mix_out_va[2] = L.qkv_in_2;
                }
                p_attn_ready = true;
                if (!d.ffn_bptrs_va) return false;
            }

            // 7. Scalars & Flags
            d.flags = (P.is_swa           ? AGX_W5_PFLAG_IS_SWA            : 0u) |
                      (same_qkv_inp       ? AGX_W5_PFLAG_SAME_QKV_INP      : 0u) |
                      (need_qkv_mix       ? AGX_W5_PFLAG_NEED_QKV_MIX      : 0u) |
                      (P.has_k_rot        ? AGX_W5_PFLAG_HAS_K_ROT         : 0u) |
                      (P.has_v_rot        ? AGX_W5_PFLAG_HAS_V_ROT         : 0u) |
                      (P.k_rot_dim == 64u ? AGX_W5_PFLAG_K_ROT_64          : 0u) |
                      (P.v_rot_dim == 64u ? AGX_W5_PFLAG_V_ROT_64          : 0u) |
                      (P.has_banded_rel   ? AGX_W5_PFLAG_BANDED_REL_PACK   : 0u) |
                      (P.k_ids_is_i64     ? AGX_W5_PFLAG_K_IDS_I64         : 0u) |
                      (P.v_ids_is_i64     ? AGX_W5_PFLAG_V_IDS_I64         : 0u) |
                      (P.bmask_is_f16     ? AGX_W5_PFLAG_BMASK_F16         : 0u) |
                      (!new_block         ? AGX_W5_PFLAG_POST_ATTN_ADD_RES : 0u) |
                      (!P.has_loop        ? AGX_W5_PFLAG_POST_ATTN_DO_NORM : 0u) |
                      (post_ffn_do_mix    ? AGX_W5_PFLAG_POST_FFN_DO_MIX   : 0u) |
                      (post_ffn_do_norm   ? AGX_W5_PFLAG_POST_FFN_DO_NORM  : 0u);
            d.rel_qp_off          = P.has_banded_rel ? P.n_kv : 0u;
            d.total_coal_rows     = C.total_coal_rows;
            d.q_prefix_rows       = C.q_prefix_rows;
            d.wk_rows             = C.row_cnt[4];
            d.wv_rows             = C.row_cnt[5];
            d.q_row_off           = C.row_off[0];
            d.qgate_row_off       = C.row_off[1];
            d.r_row_off           = C.row_off[2];
            d.r_nb1_f32           = P.r_nb1_f32;
            d.k_nb1               = P.k_nb1;
            d.k_nb2               = P.k_nb2;
            d.v_nb1               = P.v_nb1;
            d.v_nb2               = P.v_nb2;
            d.k_store_nb1         = P.k_store_nb1;
            d.v_store_nb1         = P.v_store_nb1;
            d.k_ids_nb0           = P.k_ids_nb0;
            d.v_ids_nb0           = P.v_ids_nb0;
            d.n_rel               = (uint32_t) layer.attn_rel_bias->ne[0];
            d.n_extent            = (uint32_t) (layer.attn_rel_bias->ne[1] - (G.rel_bias_padded[P.ip] ? 1 : 0));
            d.n_kv                = P.n_kv;
            d.kq_mask_stride      = mask_row_stride;
            d.bias_wtype          = agx_inkling2_tensor_wtype(layer.attn_rel_bias, &d.bias_nb1_B);
            d.n_expert            = hp.n_expert;
            d.n_ff_exp            = hp.n_ff_exp;
            d.kv_conv_res_scale   = 1.0f / std::sqrt((float) ((P.is_swa ? 1u : 2u) * 4u + 1u));
            d.post_conv_res_scale = 1.0f / std::sqrt(5.0f);
            d.qk_clip             = hp.f_qk_clip;
            d.rel_clip            = hp.f_relative_clip;
            d.rms_eps             = hp.f_norm_rms_eps;
            d.log_scale_alpha     = hp.f_log_scale_alpha;
            d.inv_log_floor       = 1.0f / (float) hp.n_log_scale_floor;
            d.router_norm_eps     = hp.expert_weights_norm_eps;
            d.router_w_scale      = (hp.expert_weights_scale != 0.0f) ? hp.expert_weights_scale : 1.0f;
            d.situ_beta           = hp.situ_beta;
            d.situ_linear_beta    = hp.situ_linear_beta;

            p_cur_va = next_cur_va;
        }

        if (!ensure_w5_hybrid_kernels(eng, kv_q8_0)) {
            return false;
        }

        void * descs_cpu = nullptr;
        const uint64_t descs_gpu_va = agx_cdm_alloc_args(stream, sizeof(descs), AGX_CACHE_LINE_BYTES, &descs_cpu);
        if (!descs_gpu_va || !descs_cpu) return false;
        std::memcpy(descs_cpu, descs, sizeof(descs));

        if (!emit_step0()) return false;
        agx_slc_arena_reset_sense_barrier(slc, 40u);

        for (uint32_t v = 0u; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const auto & d     = descs[v];
            const uint32_t lp_i = P.has_loop ? 1u : 0u;

            // Op 1: Dedicated 517 GB/s 0B-SRAM agx_w5_attn_in_b1
            {
                const bool can_fuse_sink   = (!C.in_coal[3] && d.sink_proj_wtype <= 2u);
                const bool can_fuse_dyn    = (!P.is_swa && d.k_proj_wtype <= 2u && d.v_proj_wtype <= 2u);
                const bool need_extra_sink = (!C.in_coal[3] && !can_fuse_sink);
                const bool need_extra_dyn  = (!P.is_swa && !can_fuse_dyn);
                const uint32_t tail_rows   = (can_fuse_sink ? 24u : 0u) + (can_fuse_dyn ? 64u : 0u);
                const uint32_t tot_rows    = C.total_coal_rows + tail_rows;
                agx_w5_attn_in_push apc{};
                apc.w_attn_in_va    = C.w_attn_in.gpu_va;
                apc.x_q_va          = d.x_q_va;
                apc.x_k_va          = d.x_k_va;
                apc.x_v_va          = d.x_v_va;
                apc.qkv_buf_va      = slc->qkv_buf;
                apc.k_raw_va        = d.k_raw_va;
                apc.v_raw_va        = d.v_raw_va;
                apc.sink_proj_va    = can_fuse_sink ? d.sink_proj_va : 0ull;
                apc.sinks_va        = d.sinks_va;
                apc.k_conv_proj_va  = can_fuse_dyn ? d.k_conv_proj_va : 0ull;
                apc.v_conv_proj_va  = can_fuse_dyn ? d.v_conv_proj_va : 0ull;
                apc.k_dyn_va        = L.k_dyn;
                apc.v_dyn_va        = L.v_dyn;
                apc.q_prefix_rows   = C.q_prefix_rows;
                apc.wk_rows         = C.row_cnt[4];
                apc.wv_rows         = C.row_cnt[5];
                apc.total_coal_rows = C.total_coal_rows;
                apc.sink_wtype      = d.sink_proj_wtype;
                apc.sink_row_B      = d.sink_proj_row_B;
                apc.dyn_k_wtype     = d.k_proj_wtype;
                apc.dyn_k_row_B     = d.k_proj_row_B;
                apc.dyn_v_wtype     = d.v_proj_wtype;
                apc.dyn_v_row_B     = d.v_proj_row_B;
                const agx_barrier_mode b_kind = (!need_extra_sink && !need_extra_dyn)
                    ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_NONE;
                if (!agx_cdm_dispatch(stream, eng->k_w5_attn_in_b1,
                                      (tot_rows + 7u) / 8u, 1u, 1u,
                                      &apc, sizeof(apc), b_kind)) {
                    return false;
                }
                if (need_extra_sink) {
                    if (!dispatch_dense_mm(ctx, stream, layer.attn_sink_proj, d.x_q_va, d.sinks_va, 1u, AGX_BARRIER_NONE)) {
                        return false;
                    }
                }
                if (need_extra_dyn) {
                    if (!dispatch_dense_mm(ctx, stream, layer.attn_k_conv_proj, d.x_k_va, L.k_dyn, 1u, AGX_BARRIER_NONE)) return false;
                    if (!dispatch_dense_mm(ctx, stream, layer.attn_v_conv_proj, d.x_v_va, L.v_dyn, 1u, AGX_BARRIER_NONE)) return false;
                }
                if (need_extra_sink || need_extra_dyn) {
                    agx_cdm_barrier_usc(stream);
                }
            }

            // Op 2: 40-WG x 512T Fused qkv_prep_store + FlashAttn + Qgate (SWA <= 4096 & Full <= 1024)
            // OR O(n_kv) Banded Split-K Flash-Decode for Full-Attn passes at n_kv = 2k..250K+!
            agx_w5_persist_push ppc{};
            ppc.descs_va   = descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc);
            ppc.barrier_va = slc->sense_barrier_va;
            ppc.n_passes   = 1u;
            ppc.n_wg       = 40u;
            if (pass_use_b1_hybrid_fa[v]) {
                if (!agx_cdm_dispatch(stream, eng->k_w5_hybrid_qkv_flash[kv_q8_0],
                                      40u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                const uint64_t q_raw_b1     = slc->qkv_buf + (uint64_t) C.row_off[0] * sizeof(float);
                const uint64_t qgate_raw_b1 = slc->qkv_buf + (uint64_t) C.row_off[1] * sizeof(float);
                const uint64_t r_raw_b1     = slc->qkv_buf + (uint64_t) C.row_off[2] * sizeof(float);

                agx_w4_qkv_prep_desc qd{};
                qd.q_raw_va            = q_raw_b1;
                qd.k_raw_va            = d.k_raw_va;
                qd.v_raw_va            = d.v_raw_va;
                qd.r_raw_va            = r_raw_b1;
                qd.sinks_va            = d.sinks_va;
                qd.qgate_raw_va        = qgate_raw_b1;
                qd.k_dyn_va            = d.k_dyn_va;
                qd.v_dyn_va            = d.v_dyn_va;
                qd.q_clip_va           = d.q_clip_va;
                qd.r_clip_va           = d.r_clip_va;
                qd.k_conv_w_va         = d.k_conv_w_va;
                qd.v_conv_w_va         = d.v_conv_w_va;
                qd.rel_bias_va         = d.rel_bias_va;
                qd.inp_pos_va          = G.inp_pos_va;
                qd.r_l_va              = P.r_l_va;
                qd.s_copy_va           = G.s_copy_va;
                qd.k_cell_va           = P.cell_va[0];
                qd.v_cell_va           = P.cell_va[1];
                qd.k_store_va          = P.k_store_va;
                qd.v_store_va          = P.v_store_va;
                qd.k_idxs_va           = P.k_idxs_va;
                qd.v_idxs_va           = P.v_idxs_va;
                qd.q_out_va            = L.q_out;
                qd.r_out_va            = L.r_out;
                qd.rel_pos_va          = P.rel_pos_va;
                qd.base_mask_va        = P.base_mask_va;
                qd.kq_mask_out_va      = P.graph_mask_va;
                qd.q_raw_stride_f32    = C.q_prefix_rows;
                qd.k_raw_stride_f32    = C.row_cnt[4];
                qd.v_raw_stride_f32    = C.row_cnt[5];
                qd.r_raw_stride_f32    = C.q_prefix_rows;
                qd.sinks_stride_f32    = 24u;
                qd.r_nb1_f32           = P.r_nb1_f32;
                qd.rollback_slots      = P.rollback_slots;
                qd.rollback_stride_f32 = P.rollback_stride_f32;
                qd.k_store_nb1_B       = P.k_store_nb1;
                qd.v_store_nb1_B       = P.v_store_nb1;
                qd.k_ids_nb0_B         = P.k_ids_nb0;
                qd.v_ids_nb0_B         = P.v_ids_nb0;
                qd.n_tokens            = 1u;
                qd.n_conv              = 4u;
                qd.n_rel               = d.n_rel;
                qd.n_extent            = d.n_extent;
                qd.n_kv                = P.n_kv;
                qd.n_kv_mask_stride    = P.graph_mask_nb1 / 2u;
                qd.rpos_nb1_B          = P.rpos_nb1;
                qd.bmask_nb1_B         = P.bmask_nb1;
                qd.bias_wtype          = d.bias_wtype;
                qd.bias_nb1_B          = d.bias_nb1_B;
                qd.flags               = (!P.is_swa ? AGX_W4_QKV_FLAG_IS_FULL_ATTN : 0u) |
                                         (P.k_rot_dim == 128u ? AGX_W4_QKV_FLAG_FWHT_K : 0u) |
                                         (P.k_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_K : 0u) |
                                         (P.v_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_V : 0u) |
                                         (P.kv_is_q8 ? AGX_W4_QKV_FLAG_KV_Q8_0 : 0u) |
                                         (P.k_ids_is_i64 ? AGX_W4_QKV_FLAG_K_IDS_I64 : 0u) |
                                         (P.v_ids_is_i64 ? AGX_W4_QKV_FLAG_V_IDS_I64 : 0u) |
                                         (P.bmask_is_f16 ? AGX_W4_QKV_FLAG_BASE_MASK_F16 : 0u);
                qd.r_splits            = 1u;
                qd.conv_res_scale      = d.kv_conv_res_scale;
                qd.qk_clip             = d.qk_clip;
                qd.rel_clip            = d.rel_clip;
                qd.rms_eps             = d.rms_eps;
                qd.log_scale_alpha     = d.log_scale_alpha;
                qd.inv_log_floor       = d.inv_log_floor;
                void * qd_cpu = nullptr;
                uint64_t qd_va = agx_cdm_alloc_args(stream, sizeof(qd), 16, &qd_cpu);
                if (!qd_va || !qd_cpu) return false;
                std::memcpy(qd_cpu, &qd, sizeof(qd));
                agx_w4_desc_va_push qpc{ qd_va };
                if (!agx_cdm_dispatch(stream, eng->k_w12_qkv_prep, 40u, 1u, 1u,
                                      &qpc, sizeof(qpc), AGX_BARRIER_NONE)) {
                    return false;
                }
                if (P.has_banded_rel) {
                    w12_rel_table_m_push rtpc{};
                    rtpc.desc_va      = qd_va;
                    rtpc.dst_va       = P.rel_table_va;
                    rtpc.sinks_dst_va = 0ull;
                    rtpc.eff_rows     = P.rel_table_len;
                    if (!agx_cdm_dispatch(stream, eng->k_w12_rel_bias_table_m,
                                          (P.rel_table_len + 127u) / 128u, 1u, 1u,
                                          &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    if (!agx_cdm_dispatch(stream, eng->k_w12_swa_rel_mask,
                                          (P.n_kv + 127u) / 128u, 1u, 1u,
                                          &qpc, sizeof(qpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }

                agx_attn_stage_args attn{};
                attn.n_tokens      = 1u;
                attn.n_kv          = P.n_kv;
                attn.n_head_q      = 24u;
                attn.n_head_kv     = 8u;
                attn.head_dim      = 128u;
                attn.kq_scale      = 1.0f / std::sqrt(128.0f);
                attn.flags         = (P.v_rot_dim == 64u ? AGX_ATTN_FLAG_FWHT64 : 0u) |
                                     AGX_ATTN_FLAG_QGATE_F32;
                attn.q_va          = L.q_out;
                attn.q_nb1         = 24u * 128u * sizeof(float);
                attn.q_nb2         = 128u * sizeof(float);
                attn.out_va        = slc->attn_out;
                attn.q_gate_va     = qgate_raw_b1;
                attn.ext_k_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                attn.ext_v_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                attn.ext_k_va      = P.k_va;
                attn.ext_v_va      = P.v_va;
                attn.ext_k_nb1     = P.k_nb1;
                attn.ext_k_nb2     = P.k_nb2;
                attn.ext_v_nb1     = P.v_nb1;
                attn.ext_v_nb2     = P.v_nb2;
                if (P.has_banded_rel) {
                    attn.flags          |= AGX_ATTN_FLAG_BANDED_REL_BIAS |
                                           AGX_ATTN_FLAG_SINK_PER_TOK_HEAD |
                                           (P.bmask_is_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32);
                    attn.n_rel_extent    = P.rel_extent;
                    attn.rel_table_len   = P.rel_table_len;
                    attn.rel_table_va    = P.rel_table_va;
                    attn.rel_pos_pack_va = P.rel_pos_pack_va;
                    attn.rel_cp_off      = 0u;
                    attn.rel_qp_off      = P.n_kv;
                    attn.rel_tm_off      = P.n_kv + 1u;
                    attn.sinks_va        = d.sinks_va;
                    attn.kq_mask_va      = P.base_mask_va;
                    attn.ext_mask_nb1    = P.bmask_nb1;
                    attn.ext_mask_nb2    = 0u;
                    attn.ext_mask_ne2    = 1u;
                } else {
                    attn.flags          |= AGX_ATTN_FLAG_HAS_MASK_F16 | AGX_ATTN_FLAG_REL_TABLE_SINK;
                    attn.kq_mask_va      = P.graph_mask_va;
                    attn.ext_mask_nb1    = P.graph_mask_nb1;
                    attn.ext_mask_nb2    = P.graph_mask_nb1;
                    attn.ext_mask_ne2    = 24u;
                }
                if (!agx_kv_hybrid_dispatch_full_attn(kv_pool, stream, attn, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            // Op 3: Full-wire-speed 515 GB/s W_o
            if (!dispatch_dense_mm(ctx, stream, layer.wo, slc->attn_out, L.x_k, 1u, AGX_BARRIER_STRONG_USC)) {
                return false;
            }

            // Op 4: 40-WG x 512T Fused stage_post_attn + [FFN loop ctrl] + uvec4 router + Top-8
            if (!agx_cdm_dispatch(stream, eng->k_w5_hybrid_post_attn_rtr[lp_i],
                                  40u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                return false;
            }

            // Op 5 & 6: Full-wire-speed 475 GB/s Fused 2-Stage MoE
            {
                agx_weight_layout gu_l = (pass_moe_idx[v] == 1u) ? AGX_WEIGHT_Q8_0_REPACKED : AGX_WEIGHT_NVFP4_REPACKED;
                agx_moe_stage_args margs{};
                margs.n_tokens         = 1u;
                margs.n_embd           = D;
                margs.n_ff             = hp.n_ff_exp;
                margs.n_expert         = hp.n_expert;
                margs.top_k            = hp.n_expert_used;
                margs.act_op           = AGX_MOE_ACT_SITU;
                margs.situ_beta        = hp.situ_beta;
                margs.situ_linear_beta = hp.situ_linear_beta;
                margs.exp_scale0       = 1.0f;
                margs.ffn_x_va         = L.x_q;
                margs.topk_ids_va      = slc->router_topk;
                margs.ids_row_stride   = hp.n_expert_used;
                margs.topk_w_va        = slc->router_topk_w;
                margs.moe_out_va       = L.moe_out;
                margs.gate_up_va       = d.gu_exps_va;
                margs.down_va          = d.dn_exps_va;
                margs.gate_up_slice_B  = d.gu_slice_B;
                margs.down_slice_B     = d.dn_slice_B;
                margs.gate_up_layout   = gu_l;
                margs.down_layout      = gu_l;
                margs.gate_up_scale_va = d.gu_scale_va;
                margs.down_scale_va    = d.dn_scale_va;
                margs.x_is_f16         = false;
                margs.accumulate_out   = false;
                margs.moe_inter_va     = slc->moe_inter;
                margs.res_va           = 0ull;
                if (!agx_moe_dispatch_fused_situ_down(moe_runner, stream, margs, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            // Op 7: Fused stage_post_ffn[v] + pass[v+1] QKV loop ctrl (v=17..40) OR lean stage_post_ffn
            if (v < 47u && G.passes[v + 1u].has_loop) {
                if (!agx_cdm_dispatch(stream, eng->k_w5_hybrid_post_ffn_ctrl,
                                      40u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else {
                agx_w4_stage_prep_desc sd{};
                sd.conv_src_va         = L.moe_out;
                sd.res_va              = va_ffn_inp;
                sd.conv_w_va           = d.ffn_post_conv_w_va;
                sd.r_l_va              = P.r_l_va;
                sd.s_copy_va           = G.s_copy_va;
                sd.cell_va             = P.cell_va[3];
                sd.cur_out_va          = d.next_cur_va;
                sd.export_va           = d.export_l_out_va;
                sd.block_ptrs_va       = d.ffn_bptrs_va;
                sd.query_va            = d.next_attn_query_va;
                for (int q = 0; q < 3; ++q) {
                    sd.norm_w_va[q]  = d.next_norm_w_va[q];
                    sd.mix_out_va[q] = d.next_mix_out_va[q];
                }
                sd.mix_out_export_va   = d.next_mix_export_va;
                sd.n_embd              = D;
                sd.n_tokens            = 1u;
                sd.n_conv              = 4u;
                sd.conv_ch_offset      = 4352u;
                sd.r_nb1_f32           = P.r_nb1_f32;
                sd.rollback_slots      = P.rollback_slots;
                sd.rollback_stride_f32 = P.rollback_stride_f32;
                sd.n_blocks            = d.post_ffn_n_blocks;
                sd.n_queries           = d.post_ffn_n_queries;
                sd.flags               = AGX_W4_SPREP_FLAG_DO_CONV | AGX_W4_SPREP_FLAG_ADD_RESIDUAL |
                                         ((d.flags & AGX_W5_PFLAG_POST_FFN_DO_MIX)  ? AGX_W4_SPREP_FLAG_DO_DEPTH_MIX : 0u) |
                                         ((d.flags & AGX_W5_PFLAG_POST_FFN_DO_NORM) ? AGX_W4_SPREP_FLAG_DO_NORM      : 0u);
                sd.conv_res_scale      = d.post_conv_res_scale;
                sd.inv_sqrt_d          = 1.0f / std::sqrt((float) D);
                sd.eps_mix             = 1e-6f;
                sd.eps_norm            = hp.f_norm_rms_eps;
                void * sd_cpu = nullptr;
                uint64_t sd_va = agx_cdm_alloc_args(stream, sizeof(sd), 16, &sd_cpu);
                if (!sd_va || !sd_cpu) return false;
                std::memcpy(sd_cpu, &sd, sizeof(sd));
                agx_w4_desc_va_push spc{ sd_va };
                if (!agx_cdm_dispatch(stream, eng->k_w4_stage_post_ffn, 1u, 1u, 1u,
                                      &spc, sizeof(spc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }

            if (!P.layer_inp_stores.empty()) {
                if (!emit_layer_inp_stores(P.layer_inp_stores, d.next_cur_va)) return false;
            }
        }
        if (!G.out_norm_stores.empty()) {
            if (!emit_layer_inp_stores(G.out_norm_stores, L.x_q)) return false;
        }
    } else {
        // --------------------------------------------------------------------
        // M = 2..8 (DSpark Verify) 40-WG x 256T SENSE_BARRIER Hybrid Path
        // --------------------------------------------------------------------
        if (hp.gate_rank != 64u || hp.n_expert > 256u || hp.n_expert_used != 8u ||
            !ensure_w5_hybrid_m_kernels(eng)) {
            return false;
        }

        const bool use_ctrl_bf16 = eng->w4_model.ctrl_bf16_valid && eng->w17_hm3.ok && eng->w17_hm4.compiled;
        bool s6_post_conv_v[48]{};
        if (M == 1u && use_ctrl_bf16 && hp.n_expert_used <= 8u &&
            ((hp.n_expert_used & (hp.n_expert_used - 1u)) == 0u) &&
            ((D & 15u) == 0u) && ((hp.n_ff_exp & 15u) == 0u)) {
            for (uint32_t v = 0u; v < 48u; ++v) {
                const auto & lay = W.layers[G.passes[v].ip];
                agx_weight_layout gl = AGX_WEIGHT_F32, dl = AGX_WEIGHT_F32;
                if (agx_gemm_infer_weight_layout(lay.ffn_gate_up_exps, &gl) &&
                    agx_gemm_infer_weight_layout(lay.ffn_down_exps,    &dl) &&
                    (gl == AGX_WEIGHT_NVFP4_REPACKED || gl == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (dl == AGX_WEIGHT_NVFP4_REPACKED || dl == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (gl != AGX_WEIGHT_NVFP4_REPACKED || (D >= 64u && (D & 63u) == 0u)) &&
                    (dl != AGX_WEIGHT_NVFP4_REPACKED || (hp.n_ff_exp >= 64u && (hp.n_ff_exp & 63u) == 0u))) {
                    s6_post_conv_v[v] = true;
                }
            }
        }

        agx_w5_pass_desc mdescs[48]{};
        std::vector<uint64_t> m_blocks;
        m_blocks.reserve(6);
        std::vector<uint64_t> m_bank;
        m_bank.reserve(2);
        uint64_t m_cur_va     = va_h_0;
        bool     m_attn_ready = true;

        for (uint32_t v = 0u; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const agx_inkling2_loop_tensors * loop = P.has_loop ? &W.loop_layers[P.ip - 6u] : nullptr;

            if (!C.valid || !C.in_coal[0] || !C.in_coal[1] || !C.in_coal[2] ||
                !C.in_coal[4] || !C.in_coal[5] || P.v_rot_dim == 128u) {
                return false;
            }
            const size_t k_off = agx_align_up((size_t) M * C.q_prefix_rows * sizeof(float), AGX_CACHE_LINE_BYTES);
            const size_t v_off = k_off + agx_align_up((size_t) M * C.row_cnt[4] * sizeof(float), AGX_CACHE_LINE_BYTES);
            const size_t tot_B = v_off + agx_align_up((size_t) M * C.row_cnt[5] * sizeof(float), AGX_CACHE_LINE_BYTES);
            if (tot_B > AGX_SLC_ARENA_QKV_BUF_BYTES) return false;
            uint32_t rb_tmp = 0u;
            if (!C.in_coal[3] && (!layer.attn_sink_proj || agx_inkling2_tensor_wtype(layer.attn_sink_proj, &rb_tmp) > 2u)) {
                return false;
            }
            if (!P.is_swa && (!layer.attn_k_conv_proj || !layer.attn_v_conv_proj ||
                              agx_inkling2_tensor_wtype(layer.attn_k_conv_proj, &rb_tmp) > 2u ||
                              agx_inkling2_tensor_wtype(layer.attn_v_conv_proj, &rb_tmp) > 2u)) {
                return false;
            }
            if (P.has_loop) {
                for (int c = 0; c < 4; ++c) {
                    if (loop->ctrl_down[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_gain[c]->type   != GGML_TYPE_F32 ||
                        loop->ctrl_forget[c]->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
            }
            if (v == 18u || v == 30u) {
                m_bank.clear();
                m_bank.push_back((v == 18u) ? va_h12_even : va_h12_odd);
                m_blocks.clear();
                m_blocks.push_back(va_h_0);
                m_cur_va = va_prelude;
                m_attn_ready = false;
            }
            const bool need_qkv_mix = (P.has_loop && !m_attn_ready);
            if (need_qkv_mix && !P.is_swa) return false;

            auto & d = mdescs[v];
            d.x_q_va           = L.x_q;
            d.x_k_va           = (P.is_swa && !P.has_loop) ? L.x_q : L.x_k;
            d.x_v_va           = (P.is_swa && !P.has_loop) ? L.x_q : L.x_v;
            d.qkv_in_va[0]     = L.qkv_in_0;
            d.qkv_in_va[1]     = L.qkv_in_1;
            d.qkv_in_va[2]     = L.qkv_in_2;
            d.attn_out_va      = slc->attn_out;
            d.wo_va            = agx_tensor_gpu_va(layer.wo);
            d.wo_out_va        = L.x_k;
            d.ffn_inp_va       = va_ffn_inp;
            d.router_logits_va = L.router_logits;
            d.router_topk_va   = slc->router_topk;
            d.router_topk_w_va = slc->router_topk_w;
            d.moe_out_va       = L.moe_out;
            d.h_msg_va         = slc->h_msg;
            for (int j = 0; j < 3; ++j) {
                d.ctrl_cat_va[j]  = L.ctrl_cat[j];
                d.ctrl_gate_va[j] = L.ctrl_gate[j];
                d.ctrl_gain_va[j] = L.ctrl_gain[j];
            }
            if (P.has_loop) {
                d.msg_state_va[0] = m_bank[0];
                d.msg_state_va[1] = va_bank_out;
                d.msg_query_va    = agx_tensor_gpu_va(loop->msg_query);
                if (need_qkv_mix) {
                    d.qkv_mix_cur_va   = m_cur_va;
                    d.qkv_mix_bptrs_va = alloc_block_ptrs(m_blocks);
                    d.qkv_mix_query_va = agx_tensor_gpu_va(layer.attn_res_query);
                    d.qkv_mix_n_blocks = (uint32_t) m_blocks.size();
                    if (!d.qkv_mix_bptrs_va) return false;
                }
                if (use_ctrl_bf16) {
                    const uint32_t li = P.ip - 6u;
                    for (int c = 0; c < 4; ++c) {
                        d.ctrl_down_w_va[c]   = eng->w4_model.ctrl_down_bf16_va[li][c];
                        d.ctrl_gain_w_va[c]   = eng->w4_model.ctrl_gain_bf16_va[li][c];
                        d.ctrl_forget_w_va[c] = eng->w4_model.ctrl_forget_bf16_va[li][c];
                    }
                } else {
                    for (int c = 0; c < 4; ++c) {
                        d.ctrl_down_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_down[c]);
                        d.ctrl_gain_w_va[c]   = agx_tensor_gpu_va(loop->ctrl_gain[c]);
                        d.ctrl_forget_w_va[c] = agx_tensor_gpu_va(loop->ctrl_forget[c]);
                    }
                }
                d.attn_norm_w_va[0] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_q_inp_norm);
                d.attn_norm_w_va[1] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_k_inp_norm);
                d.attn_norm_w_va[2] = agx_tensor_gpu_va(P.is_swa ? layer.attn_norm : layer.attn_v_inp_norm);
            }
            d.ffn_norm_w_va = agx_tensor_gpu_va(layer.ffn_norm);
            d.r_l_va        = P.r_l_va;
            d.s_copy_va     = G.s_copy_va;
            for (int c = 0; c < 4; ++c) d.cell_va[c] = P.cell_va[c];

            const bool new_block = (P.ip % hp.attn_res_block_size == 0u);
            if (new_block) m_blocks.push_back(m_cur_va);
            d.attn_post_conv_w_va  = agx_tensor_gpu_va(layer.attn_post_conv);
            d.attn_res_va          = new_block ? 0ull : m_cur_va;
            d.attn_bptrs_va        = alloc_block_ptrs(m_blocks);
            d.ffn_res_query_va     = agx_tensor_gpu_va(layer.ffn_res_query);
            d.post_attn_mix_out_va = !P.has_loop ? L.x_q : L.qkv_in_0;
            d.post_attn_n_blocks   = (uint32_t) m_blocks.size();
            if (!d.attn_bptrs_va) return false;

            d.router_w_va    = agx_tensor_gpu_va(layer.ffn_gate_inp);
            d.router_wtype   = agx_inkling2_tensor_wtype(layer.ffn_gate_inp, &d.router_row_B);
            d.exp_probs_b_va = layer.ffn_exp_probs_b ? agx_tensor_gpu_va(layer.ffn_exp_probs_b) : 0ull;
            if (d.router_wtype > 2u) return false;

            const uint64_t next_cur_va = target_l_out_va(v, m_cur_va);
            const bool is_pass_reset   = (v == 17u || v == 29u);
            const bool is_final_pass   = (v == 47u);
            d.ffn_post_conv_w_va       = agx_tensor_gpu_va(layer.ffn_post_conv);
            d.next_cur_va              = next_cur_va;
            d.export_l_out_va          = P.export_l_out_va;

            bool post_ffn_do_mix  = false;
            bool post_ffn_do_norm = false;
            bool emit_x_f16       = P.has_loop;
            d.next_mix_f16_va[0]  = L.x_q_f16; // Wave 14: always provide x_q_f16 for HYBRID_MODE=3 M>=5 MoE s2_m8
            if (P.has_loop) {
                d.next_mix_f16_va[1] = L.x_k_f16;
                d.next_mix_f16_va[2] = L.x_v_f16;
            }
            if (is_final_pass) {
                d.ffn_bptrs_va       = alloc_block_ptrs(m_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(W.output_res_query);
                d.next_norm_w_va[0]  = agx_tensor_gpu_va(W.output_norm);
                d.next_mix_out_va[0] = L.x_q;
                d.next_mix_f16_va[0] = L.x_q_f16;
                d.next_mix_export_va = G.export_out_norm;
                d.post_ffn_n_blocks  = (uint32_t) m_blocks.size();
                d.post_ffn_n_queries = 1u;
                post_ffn_do_mix      = true;
                post_ffn_do_norm     = true;
                emit_x_f16           = true;
                if (!d.ffn_bptrs_va) return false;
            } else if (!is_pass_reset) {
                const auto & Pn      = G.passes[v + 1u];
                const auto & Ln      = W.layers[Pn.ip];
                d.ffn_bptrs_va       = alloc_block_ptrs(m_blocks);
                d.next_attn_query_va = agx_tensor_gpu_va(Ln.attn_res_query);
                d.post_ffn_n_blocks  = (uint32_t) m_blocks.size();
                d.post_ffn_n_queries = Pn.is_swa ? 1u : 3u;
                post_ffn_do_mix      = true;
                if (Pn.has_loop) {
                    d.next_mix_out_va[0] = L.qkv_in_0;
                    d.next_mix_out_va[1] = L.qkv_in_1;
                    d.next_mix_out_va[2] = L.qkv_in_2;
                } else {
                    d.next_norm_w_va[0]  = agx_tensor_gpu_va(Pn.is_swa ? Ln.attn_norm : Ln.attn_q_inp_norm);
                    d.next_norm_w_va[1]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_k_inp_norm) : 0ull;
                    d.next_norm_w_va[2]  = !Pn.is_swa ? agx_tensor_gpu_va(Ln.attn_v_inp_norm) : 0ull;
                    d.next_mix_out_va[0] = L.x_q;
                    d.next_mix_out_va[1] = L.x_k;
                    d.next_mix_out_va[2] = L.x_v;
                    d.next_mix_f16_va[0] = L.x_q_f16;
                    d.next_mix_f16_va[1] = L.x_k_f16;
                    d.next_mix_f16_va[2] = L.x_v_f16;
                    post_ffn_do_norm     = true;
                    emit_x_f16           = true;
                }
                m_attn_ready = true;
                if (!d.ffn_bptrs_va) return false;
            }

            const bool fuse_wo = !use_ctrl_bf16 && (layer.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(layer.wo) &&
                                 (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D);
            d.flags = (P.is_swa         ? AGX_W5_PFLAG_IS_SWA            : 0u) |
                      (need_qkv_mix     ? AGX_W5_PFLAG_NEED_QKV_MIX      : 0u) |
                      (!new_block       ? AGX_W5_PFLAG_POST_ATTN_ADD_RES : 0u) |
                      (!P.has_loop      ? AGX_W5_PFLAG_POST_ATTN_DO_NORM : 0u) |
                      (post_ffn_do_mix  ? AGX_W5_PFLAG_POST_FFN_DO_MIX   : 0u) |
                      (post_ffn_do_norm ? AGX_W5_PFLAG_POST_FFN_DO_NORM  : 0u) |
                      (fuse_wo          ? AGX_W5_PFLAG_FUSE_WO           : 0u) |
                      (emit_x_f16       ? AGX_W5_PFLAG_EMIT_X_F16        : 0u) |
                      (G.is_multi_seq   ? AGX_W15_PFLAG_MULTI_SEQ        : 0u) |
                      (s6_post_conv_v[v] ? AGX_W38_PFLAG_S6_POST_CONV    : 0u);
            d.r_nb1_f32           = P.r_nb1_f32;
            d.n_expert            = hp.n_expert;
            d.n_ff_exp            = hp.n_ff_exp;
            d.post_conv_res_scale = 1.0f / std::sqrt(5.0f);
            d.rms_eps             = hp.f_norm_rms_eps;
            d.router_norm_eps     = hp.expert_weights_norm_eps;
            d.router_w_scale      = (hp.expert_weights_scale != 0.0f) ? hp.expert_weights_scale : 1.0f;
            d.n_tokens            = M;
            d.rollback_slots      = P.rollback_slots;
            d.rollback_stride_f32 = P.rollback_stride_f32;

            m_cur_va = next_cur_va;
        }

        void * md_cpu = nullptr;
        const uint64_t w5m_descs_gpu_va = alloc_prof_args(sizeof(mdescs), AGX_CACHE_LINE_BYTES, &md_cpu);
        if (!w5m_descs_gpu_va || !md_cpu) return false;
        std::memcpy(md_cpu, mdescs, sizeof(mdescs));

        if (!emit_step0()) return false;
        if (!prof_flush(prof_step0_ns)) return false;
        agx_slc_arena_reset_sense_barrier(slc, 40u);

        static const uint32_t w45_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W45_M1");
            if (!e || !*e) return 0x12u;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        static const uint32_t w46_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W46_M1");
            if (!e || !*e) return 0x5Fu;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        static const uint32_t w48_m1_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W48_M1");
            if (!e || !*e) return 0x04u;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        const uint32_t w52_nonmoe     = agx_w52_nonmoe_mask();
        const uint32_t w55_mma_mask   = agx_w55_mma_mask();
        const agx_kernel * k_w52_attn = (M <= 4u) ? eng->k_w52_attn_in_m4_f16 : eng->k_w52_attn_in_m8_f16;
        const bool use_w52_attn_m48   = (M >= 2u && M <= 8u && ((w52_nonmoe & 0x01u) != 0u) && k_w52_attn != nullptr);
        const bool use_w48_attn_1024t = (M == 1u && ((w48_m1_mask & 0x04u) != 0u) && eng->k_w48_attn_in_m1_1024t != nullptr);
        const bool use_w46_attn_512t  = !use_w48_attn_1024t && (M == 1u && ((w46_m1_mask & 0x10u) != 0u) && eng->k_w46_attn_in_m1_512t != nullptr);
        const bool use_w46_attn_256t  = !use_w48_attn_1024t && !use_w46_attn_512t && (M == 1u && ((w46_m1_mask & 4u) != 0u) && eng->k_w46_attn_in_m1_f16 != nullptr);
        const agx_kernel * k_attn_m = use_w52_attn_m48
                                    ? k_w52_attn
                                    : (use_w48_attn_1024t
                                    ? eng->k_w48_attn_in_m1_1024t
                                    : (use_w46_attn_512t
                                    ? eng->k_w46_attn_in_m1_512t
                                    : (use_w46_attn_256t
                                    ? eng->k_w46_attn_in_m1_f16
                                    : ((M == 1u && eng->k_w9_attn_in_m1_f16) ? eng->k_w9_attn_in_m1_f16
                                    : ((M <= 3u && eng->k_w9_attn_in_m3_f16) ? eng->k_w9_attn_in_m3_f16
                                    : ((M <= 4u) ? eng->k_w9_attn_in_m4_f16
                                    : ((M == 5u) ? eng->k_w9_attn_in_m5_f16
                                    : ((M == 6u && eng->k_w9_attn_in_m6_f16) ? eng->k_w9_attn_in_m6_f16
                                    : ((M == 7u && eng->k_w9_attn_in_m7_f16) ? eng->k_w9_attn_in_m7_f16
                                                                             : eng->k_w9_attn_in_m8_f16)))))))));
        const uint32_t     m_bkt    = (M <= 4u) ? 0u : ((M == 5u) ? 1u : 2u);

        for (uint32_t v = 0u; v < 48u; ++v) {
            const auto & P     = G.passes[v];
            const auto & layer = W.layers[P.ip];
            const auto & C     = eng->w4_model.layers[P.ip];
            const bool same_qkv_inp = (P.is_swa && !P.has_loop);

            // Stage 0b: 1-Dispatch Direct-L1 FP16 Coalesced W_attn_in (+ sinks + dyn_conv)
            uint64_t raw_va[6]     = {};
            uint32_t raw_stride[6] = {};
            {
                const size_t k_off = agx_align_up((size_t) M * C.q_prefix_rows * sizeof(float), AGX_CACHE_LINE_BYTES);
                const size_t v_off = k_off + agx_align_up((size_t) M * C.row_cnt[4] * sizeof(float), AGX_CACHE_LINE_BYTES);
                const uint64_t k_va_out = slc->qkv_buf + k_off;
                const uint64_t v_va_out = slc->qkv_buf + v_off;
                for (uint32_t m = 0; m < 4u; ++m) {
                    if (C.in_coal[m]) {
                        raw_va[m]     = slc->qkv_buf + (uint64_t) C.row_off[m] * sizeof(float);
                        raw_stride[m] = C.q_prefix_rows;
                    }
                }
                if (!C.in_coal[3]) {
                    raw_va[3]     = L.fallback_qkv;
                    raw_stride[3] = 24u;
                }
                raw_va[4]     = k_va_out;
                raw_stride[4] = C.row_cnt[4];
                raw_va[5]     = v_va_out;
                raw_stride[5] = C.row_cnt[5];

                uint32_t sink_rb = 0u, dk_rb = 0u, dv_rb = 0u;
                const uint32_t sink_wt = !C.in_coal[3] ? agx_inkling2_tensor_wtype(layer.attn_sink_proj, &sink_rb) : 0u;
                const uint32_t dk_wt   = !P.is_swa     ? agx_inkling2_tensor_wtype(layer.attn_k_conv_proj, &dk_rb) : 0u;
                const uint32_t dv_wt   = !P.is_swa     ? agx_inkling2_tensor_wtype(layer.attn_v_conv_proj, &dv_rb) : 0u;

                agx_w5_attn_in_push apc{};
                apc.w_attn_in_va    = C.w_attn_in.gpu_va;
                apc.x_q_va          = L.x_q;
                apc.x_k_va          = same_qkv_inp ? L.x_q : L.x_k;
                apc.x_v_va          = same_qkv_inp ? L.x_q : L.x_v;
                apc.qkv_buf_va      = slc->qkv_buf;
                apc.k_raw_va        = k_va_out;
                apc.v_raw_va        = v_va_out;
                apc.sink_proj_va    = !C.in_coal[3] ? agx_tensor_gpu_va(layer.attn_sink_proj) : 0ull;
                apc.sinks_va        = !C.in_coal[3] ? raw_va[3] : 0ull;
                apc.k_conv_proj_va  = !P.is_swa ? agx_tensor_gpu_va(layer.attn_k_conv_proj) : 0ull;
                apc.v_conv_proj_va  = !P.is_swa ? agx_tensor_gpu_va(layer.attn_v_conv_proj) : 0ull;
                apc.k_dyn_va        = !P.is_swa ? L.k_dyn : 0ull;
                apc.v_dyn_va        = !P.is_swa ? L.v_dyn : 0ull;
                apc.q_prefix_rows   = C.q_prefix_rows;
                apc.wk_rows         = C.row_cnt[4];
                apc.wv_rows         = C.row_cnt[5];
                apc.total_coal_rows = C.total_coal_rows;
                apc.sink_wtype      = sink_wt;
                apc.sink_row_B      = sink_rb;
                apc.dyn_k_wtype     = dk_wt;
                apc.dyn_k_row_B     = dk_rb;
                apc.dyn_v_wtype     = dv_wt;
                apc.dyn_v_row_B     = dv_rb;
                apc.n_tokens        = M;
                apc.x_is_f16        = 1u;
                apc.x_q_f16_va      = L.x_q_f16;
                apc.x_k_f16_va      = same_qkv_inp ? L.x_q_f16 : L.x_k_f16;
                apc.x_v_f16_va      = same_qkv_inp ? L.x_q_f16 : L.x_v_f16;
                const uint32_t tot_rows = C.total_coal_rows + (!C.in_coal[3] ? 24u : 0u) + (!P.is_swa ? 64u : 0u);
                const uint32_t attn_gx  = use_w48_attn_1024t ? ((tot_rows + 63u) / 64u)
                                        : ((use_w46_attn_512t || use_w52_attn_m48) ? ((tot_rows + 31u) / 32u)
                                        : (use_w46_attn_256t ? ((tot_rows + 15u) / 16u) : ((tot_rows + 7u) / 8u)));
                if (!agx_cdm_dispatch(stream, k_attn_m, attn_gx, 1u, 1u,
                                      &apc, sizeof(apc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                if (!prof_flush(prof_attn_in_ns)) return false;
            }

            // Stage 1a: Concurrent 40-WG QKV-Prep (AGX_BARRIER_NONE) + 24-head/2-tok uvec4 RelBias
            // Wave 41: For M=1 single-stream SWA with M1_TK4, compute SWA rel_bias + sink INLINE
            // inside M1_TK4 -> eliminates 40x k_w12_swa_rel_mask dispatches & 3.84 MB/tok F16 mask DRAM!
            const uint32_t mask_row_stride       = (P.n_kv + 7u) & ~7u;
            const size_t   mask_need_B           = (size_t) 24u * M * mask_row_stride * sizeof(uint16_t);
            static const bool w41_inline_rb_en = []() {
                const char * e = std::getenv("GGML_AGX_W41_INLINE_RB");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool     use_inline_swa_m1     = w41_inline_rb_en && (M == 1u) && (G.n_stream == 1u) && P.is_swa &&
                                                   P.has_banded_rel && (P.n_kv >= 128u) &&
                                                   (layer.attn_rel_bias->ne[0] > 0) && (layer.attn_rel_bias->ne[0] <= 32) &&
                                                   agx_kv_hybrid_m1_tk4_enabled();
            const bool     use_banded_swa_inline = !use_inline_swa_m1 && P.has_banded_rel && P.is_swa && (P.n_kv <= 4096u) &&
                                                   (mask_need_B <= L.kq_mask_f16_bytes);
            const bool     use_banded_table      = !use_inline_swa_m1 && P.has_banded_rel && !use_banded_swa_inline;
            const bool     use_slc_mask          = (!use_inline_swa_m1) && (!use_banded_table) && (mask_need_B <= L.kq_mask_f16_bytes);
            if (!use_slc_mask && !use_banded_table && G.n_stream > 1u) {
                return false;
            }
            const uint64_t kq_mask_va            = use_slc_mask ? L.kq_mask_f16 : P.graph_mask_va;
            const uint32_t kq_mask_stride        = use_slc_mask ? mask_row_stride : (P.graph_mask_nb1 / 2u);
            const bool     need_pack_qgate       = (raw_stride[1] != 3072u);
            const bool     need_pack_sinks       = use_banded_table && (raw_stride[3] != 24u);
            {
                agx_w4_qkv_prep_desc qd{};
                qd.q_raw_va            = raw_va[0];
                qd.k_raw_va            = raw_va[4];
                qd.v_raw_va            = raw_va[5];
                qd.r_raw_va            = raw_va[2];
                qd.sinks_va            = raw_va[3];
                qd.qgate_raw_va        = raw_va[1];
                qd.qgate_compact_va    = need_pack_qgate ? L.qgate_compact : 0ull;
                qd.k_dyn_va            = P.is_swa ? 0ull : L.k_dyn;
                qd.v_dyn_va            = P.is_swa ? 0ull : L.v_dyn;
                qd.q_clip_va           = agx_tensor_gpu_va(layer.attn_q_clip);
                qd.r_clip_va           = agx_tensor_gpu_va(layer.attn_rel_clip);
                qd.k_conv_w_va         = agx_tensor_gpu_va(layer.attn_k_conv);
                qd.v_conv_w_va         = agx_tensor_gpu_va(layer.attn_v_conv);
                qd.rel_bias_va         = agx_tensor_gpu_va(layer.attn_rel_bias);
                qd.inp_pos_va          = G.inp_pos_va;
                qd.r_l_va              = P.r_l_va;
                qd.s_copy_va           = G.s_copy_va;
                qd.k_cell_va           = P.cell_va[0];
                qd.v_cell_va           = P.cell_va[1];
                qd.k_store_va          = P.k_store_va;
                qd.v_store_va          = P.v_store_va;
                qd.k_idxs_va           = P.k_idxs_va;
                qd.v_idxs_va           = P.v_idxs_va;
                qd.q_out_va            = L.q_out;
                qd.r_out_va            = L.r_out;
                qd.rel_pos_va          = use_banded_swa_inline ? P.rel_pos_pack_va : P.rel_pos_va;
                qd.base_mask_va        = P.base_mask_va;
                qd.kq_mask_out_va      = kq_mask_va;
                qd.q_raw_stride_f32    = raw_stride[0];
                qd.k_raw_stride_f32    = raw_stride[4];
                qd.v_raw_stride_f32    = raw_stride[5];
                qd.r_raw_stride_f32    = raw_stride[2];
                qd.sinks_stride_f32    = raw_stride[3];
                qd.r_nb1_f32           = P.r_nb1_f32;
                qd.rollback_slots      = P.rollback_slots;
                qd.rollback_stride_f32 = P.rollback_stride_f32;
                qd.k_store_nb1_B       = P.k_store_nb1;
                qd.v_store_nb1_B       = P.v_store_nb1;
                qd.k_ids_nb0_B         = P.k_ids_nb0;
                qd.v_ids_nb0_B         = P.v_ids_nb0;
                qd.n_tokens            = M;
                qd.n_conv              = 4u;
                qd.n_rel               = (uint32_t) layer.attn_rel_bias->ne[0];
                qd.n_extent            = (uint32_t) (layer.attn_rel_bias->ne[1] - (G.rel_bias_padded[P.ip] ? 1 : 0));
                qd.n_kv                = P.n_kv;
                qd.n_kv_mask_stride    = kq_mask_stride;
                qd.rpos_nb1_B          = use_banded_swa_inline ? P.n_kv : P.rpos_nb1;
                qd.bmask_nb1_B         = P.bmask_nb1;
                uint32_t rb_tmp = 0u;
                qd.bias_wtype          = agx_inkling2_tensor_wtype(layer.attn_rel_bias, &rb_tmp);
                qd.bias_nb1_B          = rb_tmp;
                qd.flags               = (!P.is_swa ? AGX_W4_QKV_FLAG_IS_FULL_ATTN : 0u) |
                                         (P.k_rot_dim == 128u ? AGX_W4_QKV_FLAG_FWHT_K : 0u) |
                                         (P.k_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_K : 0u) |
                                         (P.v_rot_dim ==  64u ? AGX_W10_QKV_FLAG_FWHT64_V : 0u) |
                                         (use_banded_swa_inline ? AGX_W10_QKV_FLAG_BANDED_REL_PACK : 0u) |
                                         (P.kv_is_q8 ? AGX_W4_QKV_FLAG_KV_Q8_0 : 0u) |
                                         (P.k_ids_is_i64 ? AGX_W4_QKV_FLAG_K_IDS_I64 : 0u) |
                                         (P.v_ids_is_i64 ? AGX_W4_QKV_FLAG_V_IDS_I64 : 0u) |
                                         (P.bmask_is_f16 ? AGX_W4_QKV_FLAG_BASE_MASK_F16 : 0u) |
                                         (need_pack_qgate ? AGX_W4_QKV_FLAG_PACK_QGATE : 0u) |
                                         (G.is_multi_seq ? AGX_W15_QKV_FLAG_MULTI_SEQ : 0u) |
                                         (G.n_stream > 1u ? AGX_W15_QKV_FLAG_SPLIT_STREAM : 0u);
                qd.r_splits            = 1u;
                qd.conv_res_scale      = 1.0f / std::sqrt((float) ((P.is_swa ? 1u : 2u) * 4u + 1u));
                qd.qk_clip             = hp.f_qk_clip;
                qd.rel_clip            = hp.f_relative_clip;
                qd.rms_eps             = hp.f_norm_rms_eps;
                qd.log_scale_alpha     = hp.f_log_scale_alpha;
                qd.inv_log_floor       = 1.0f / (float) hp.n_log_scale_floor;

                void * d_cpu = nullptr;
                uint64_t d_va = 0ull;
                if (mk_profile) {
                    static_assert(sizeof(qd) <= (PROF_ARGS_TOTAL_B - PROF_ARGS_QD_OFF), "qd fits in tail slot");
                    d_cpu = static_cast<uint8_t *>(eng->prof_args_bo->cpu_ptr) + PROF_ARGS_QD_OFF;
                    d_va  = eng->prof_args_bo->gpu_va + PROF_ARGS_QD_OFF;
                } else {
                    d_va = agx_cdm_alloc_args(stream, sizeof(qd), 16, &d_cpu);
                }
                if (!d_va || !d_cpu) return false;
                std::memcpy(d_cpu, &qd, sizeof(qd));
                agx_w4_desc_va_push pc{ d_va };

                static const uint32_t w43_m1_ctrl_mask = []() -> uint32_t {
                    const char * e = std::getenv("GGML_AGX_W43_M1_CTRL");
                    if (!e || !*e) return 0x1Du;
                    return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
                }();
                const agx_kernel * k_qkv_prep = (M == 1u && ((w43_m1_ctrl_mask & 4u) != 0u) && eng->k_w43_qkv_prep_m1)
                                              ? eng->k_w43_qkv_prep_m1
                                              : ((M >= 5u && M <= 8u && ((w52_nonmoe & 0x08u) != 0u) && eng->k_w52_qkv_prep_m8)
                                              ? eng->k_w52_qkv_prep_m8
                                              : eng->k_w12_qkv_prep);
                if (!agx_cdm_dispatch(stream, k_qkv_prep, 40u, 1u, 1u,
                                      &pc, sizeof(pc),
                                      use_inline_swa_m1 ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_NONE)) {
                    return false;
                }
                if (!prof_flush(prof_qkv_ns)) return false;
                if (use_inline_swa_m1) {
                    // Wave 41: SWA rel_bias + sink computed inline inside M1_TK4 (0 swa_rel_mask dispatches!)
                } else if (use_banded_table) {
                    w12_rel_table_m_push rtpc{};
                    rtpc.desc_va      = d_va;
                    rtpc.dst_va       = P.rel_table_va;
                    rtpc.sinks_dst_va = need_pack_sinks ? L.sinks_compact : 0ull;
                    rtpc.eff_rows     = P.rel_table_len;
                    if (M == 1u && ((w45_m1_mask & 16u) != 0u) && eng->k_w45_rel_bias_table_m1) {
                        if (!agx_cdm_dispatch(stream, eng->k_w45_rel_bias_table_m1,
                                              (P.rel_table_len + 127u) / 128u, 1u, 24u,
                                              &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                            return false;
                        }
                    } else if (M >= 2u && M <= 8u && ((agx_w50_m48_mask() & 0x02u) != 0u) && eng->k_w50_rel_bias_table_m28) {
                        if (!agx_cdm_dispatch(stream, eng->k_w50_rel_bias_table_m28,
                                              (P.rel_table_len + 127u) / 128u, (M + 1u) / 2u, 24u,
                                              &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                            return false;
                        }
                    } else if (!agx_cdm_dispatch(stream, eng->k_w12_rel_bias_table_m,
                                                 (P.rel_table_len + 127u) / 128u, (M + 1u) / 2u, 1u,
                                                 &rtpc, sizeof(rtpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else if (M == 1u && ((w43_m1_ctrl_mask & 16u) != 0u) && eng->k_w43_swa_rel_mask_m1) {
                    if (!agx_cdm_dispatch(stream, eng->k_w43_swa_rel_mask_m1,
                                          (P.n_kv + 127u) / 128u, 1u, 24u,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else if (M >= 2u && M <= 8u && ((agx_w50_m48_mask() & 0x02u) != 0u) && eng->k_w50_swa_rel_mask_m28) {
                    if (!agx_cdm_dispatch(stream, eng->k_w50_swa_rel_mask_m28,
                                          (P.n_kv + 127u) / 128u, M, 24u,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    if (!agx_cdm_dispatch(stream, eng->k_w12_swa_rel_mask,
                                          (P.n_kv + 127u) / 128u, M, 1u,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
                if (!prof_flush(prof_rel_ns)) return false;
            }

            // Stage 1b: FlashAttention (+ fused FWHT64 + sigmoid(qgate) + OUT_F16!) -> slc->attn_out
            const uint64_t     qgate_cont_va  = need_pack_qgate ? L.qgate_compact : raw_va[1];
            const agx_kernel * k_w31_wo_f16   = (M == 1u && eng->k_w9_q8_gemv_m1_f16) ? eng->k_w9_q8_gemv_m1_f16
                                              : ((M <= 3u && eng->k_w9_q8_gemv_m3_f16) ? eng->k_w9_q8_gemv_m3_f16
                                              : ((M <= 4u) ? eng->k_w9_q8_gemv_m4_f16
                                              : ((M == 5u) ? eng->k_w9_q8_gemv_m5_f16
                                              : ((M == 6u && eng->k_w9_q8_gemv_m6_f16) ? eng->k_w9_q8_gemv_m6_f16
                                              : ((M == 7u && eng->k_w9_q8_gemv_m7_f16) ? eng->k_w9_q8_gemv_m7_f16
                                                                                       : eng->k_w9_q8_gemv_m8_f16)))));
            const bool         wo_q8_3072     = (layer.wo->type == GGML_TYPE_Q8_0) && agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D);
            const bool         wo_nvfp4_3072  = (M == 1u) && (layer.wo->type == GGML_TYPE_NVFP4) &&
                                                agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D) &&
                                                (eng->k_w39_nvfp4_wo_m1_f16 != nullptr);
            const bool         use_w55_wo_mma = (M >= 2u && M <= 8u) && ((w55_mma_mask & 0x01u) != 0u) &&
                                                (eng->k_w55_nvfp4_wo_m28_mma_f16 != nullptr);
            const agx_kernel * k_w52_wo_fp4   = use_w55_wo_mma
                                              ? eng->k_w55_nvfp4_wo_m28_mma_f16
                                              : ((M <= 4u) ? eng->k_w52_nvfp4_wo_m4_f16 : eng->k_w52_nvfp4_wo_m8_f16);
            const bool         wo_nvfp4_w52   = (M >= 2u && M <= 8u) &&
                                                (use_w55_wo_mma || ((w52_nonmoe & 0x02u) != 0u)) &&
                                                (layer.wo->type == GGML_TYPE_NVFP4) &&
                                                agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D) &&
                                                (k_w52_wo_fp4 != nullptr);
            const bool         wo_nvfp4_m58   = !wo_nvfp4_w52 && (M >= 5u && M <= 8u) && ((agx_w50_m48_mask() & 0x01u) != 0u) &&
                                                (layer.wo->type == GGML_TYPE_NVFP4) &&
                                                agx_tensor_is_repacked(layer.wo) &&
                                                (layer.wo->ne[0] == 3072) && (layer.wo->ne[1] == (int64_t) D) &&
                                                (eng->k_w50_nvfp4_wo_m58_mma_f16 != nullptr);
            const bool         use_w10_wo_f16 = !use_ctrl_bf16 && wo_q8_3072;
            const bool         use_w31_wo_f16 =  use_ctrl_bf16 && wo_q8_3072 && (k_w31_wo_f16 != nullptr);
            const bool         use_w39_wo_fp4 =  use_ctrl_bf16 && wo_nvfp4_3072;
            const bool         use_w52_wo_fp4 =  use_ctrl_bf16 && wo_nvfp4_w52;
            const bool         use_w50_wo_fp4 =  use_ctrl_bf16 && wo_nvfp4_m58;
            const bool         use_wo_out_f16 = use_w10_wo_f16 || use_w31_wo_f16 || use_w39_wo_fp4 || use_w52_wo_fp4 || use_w50_wo_fp4;
            {
                const uint32_t n_str = G.n_stream;
                const uint64_t sinks_base_va = need_pack_sinks ? L.sinks_compact : raw_va[3];
                if (n_str > 1u) {
                    // Wave 15d: 1-Dispatch, 1-STRONG_USC-Barrier Lock-Free Split-K GQA=3 Multi-Stream FA!
                    // Replaces M*2 serial dispatches/barriers with 1 dispatch + 1 STRONG_USC barrier
                    // (Batch 4x: -336 FA disp/-432 bar; Batch 8x: -720 FA disp/-912 bar) + 3.0x KV reuse
                    // + back-to-back K+V+mask DRAM overlap + 160-WG Batch 2x saturation!
                    const uint32_t kv_q8 = P.kv_is_q8 ? 1u : 0u;
                    if (!ensure_w15d_batch_fa(eng, kv_q8)) {
                        return false;
                    }
                    const uint32_t n_splits = choose_w15d_batch_fa_splits(P.n_kv, n_str);
                    agx_w15_batch_fa_push bfa{};
                    bfa.q_va            = L.q_out;
                    bfa.k_va            = P.k_va;
                    bfa.v_va            = P.v_va;
                    bfa.q_gate_va       = qgate_cont_va;
                    bfa.out_va          = slc->attn_out;
                    bfa.partial_va      = eng->va_batch_fa_part;
                    bfa.done_cnt_va     = eng->va_batch_fa_cnt;
                    bfa.n_streams       = n_str;
                    bfa.n_kv            = P.n_kv;
                    bfa.n_splits        = n_splits;
                    bfa.flags           = (P.v_rot_dim == 64u ? AGX_W15_BFA_FLAG_FWHT64 : 0u) |
                                          (use_wo_out_f16 ? AGX_W15_BFA_FLAG_OUT_F16 : 0u);
                    bfa.k_nb1           = P.k_nb1;
                    bfa.k_nb2           = P.k_nb2;
                    bfa.k_nb3           = P.k_nb3;
                    bfa.v_nb1           = P.v_nb1;
                    bfa.v_nb2           = P.v_nb2;
                    bfa.v_nb3           = P.v_nb3;
                    bfa.kq_scale        = 1.0f / std::sqrt(128.0f);
                    if (use_banded_table) {
                        bfa.flags          |= AGX_W15_BFA_FLAG_BANDED_REL |
                                              (P.bmask_is_f16 ? AGX_W15_BFA_FLAG_BMASK_F16 : 0u);
                        bfa.mask_va         = P.base_mask_va;
                        bfa.mask_nb3_B      = P.bmask_nb1;
                        bfa.rel_table_va    = P.rel_table_va;
                        bfa.rel_pos_pack_va = P.rel_pos_pack_va;
                        bfa.sinks_va        = sinks_base_va;
                        bfa.rel_extent      = P.rel_extent;
                        bfa.rel_table_len   = P.rel_table_len;
                    } else {
                        bfa.flags          |= AGX_W15_BFA_FLAG_REL_TABLE_SINK;
                        bfa.mask_va         = kq_mask_va;
                        bfa.mask_nb3_B      = kq_mask_stride * sizeof(uint16_t);
                        bfa.mask_head_nb_B  = M * kq_mask_stride * sizeof(uint16_t);
                    }
                    if (!agx_cdm_dispatch(stream, eng->k_w15d_batch_fa[kv_q8], 8u, n_str, n_splits,
                                          &bfa, sizeof(bfa), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    agx_attn_stage_args attn{};
                    attn.n_tokens      = M;
                    attn.n_kv          = P.n_kv;
                    attn.n_head_q      = 24u;
                    attn.n_head_kv     = 8u;
                    attn.head_dim      = 128u;
                    attn.kq_scale      = 1.0f / std::sqrt(128.0f);
                    attn.flags         = (P.v_rot_dim == 64u ? AGX_ATTN_FLAG_FWHT64 : 0u) |
                                         AGX_ATTN_FLAG_QGATE_F32 |
                                         (use_wo_out_f16 ? AGX_ATTN_FLAG_OUT_F16 : 0u);
                    attn.q_va          = L.q_out;
                    attn.q_nb1         = 24u * 128u * sizeof(float);
                    attn.q_nb2         = 128u * sizeof(float);
                    attn.out_va        = slc->attn_out;
                    attn.q_gate_va     = qgate_cont_va;
                    attn.ext_k_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                    attn.ext_v_dtype   = P.kv_is_q8 ? AGX_KV_Q8_0_GGML : AGX_KV_F16;
                    attn.ext_k_va      = P.k_va;
                    attn.ext_v_va      = P.v_va;
                    attn.ext_k_nb1     = P.k_nb1;
                    attn.ext_k_nb2     = P.k_nb2;
                    attn.ext_v_nb1     = P.v_nb1;
                    attn.ext_v_nb2     = P.v_nb2;
                    if (use_inline_swa_m1) {
                        uint32_t rb_nb1_B = 0u;
                        const uint32_t rb_wtype = agx_inkling2_tensor_wtype(layer.attn_rel_bias, &rb_nb1_B);
                        attn.flags             |= AGX_ATTN_FLAG_INLINE_REL_BIAS |
                                                  AGX_ATTN_FLAG_SINK_PER_TOK_HEAD |
                                                  (P.bmask_is_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32);
                        attn.n_rel_extent       = (uint32_t) (layer.attn_rel_bias->ne[1] - (G.rel_bias_padded[P.ip] ? 1 : 0));
                        attn.rel_pos_pack_va    = P.rel_pos_pack_va;
                        attn.rel_cp_off         = 0u;
                        attn.rel_qp_off         = P.n_kv;
                        attn.rel_tm_off         = P.n_kv + M;
                        attn.sinks_va           = raw_va[3];
                        attn.kq_mask_va         = P.base_mask_va;
                        attn.ext_mask_nb1       = P.bmask_nb1;
                        attn.ext_mask_nb2       = 0u;
                        attn.ext_mask_ne2       = 1u;
                        attn.inline_rel_bias_va = agx_tensor_gpu_va(layer.attn_rel_bias);
                        attn.inline_rcur_va     = raw_va[2];
                        attn.inline_rclip_va    = agx_tensor_gpu_va(layer.attn_rel_clip);
                        attn.inline_n_rel       = (uint32_t) layer.attn_rel_bias->ne[0];
                        attn.inline_bias_wtype  = rb_wtype;
                        attn.inline_bias_nb1    = rb_nb1_B;
                        attn.inline_rel_clip    = hp.f_relative_clip;
                    } else if (use_banded_table) {
                        attn.flags          |= AGX_ATTN_FLAG_BANDED_REL_BIAS |
                                               AGX_ATTN_FLAG_SINK_PER_TOK_HEAD |
                                               (P.bmask_is_f16 ? AGX_ATTN_FLAG_HAS_MASK_F16 : AGX_ATTN_FLAG_HAS_MASK_F32);
                        attn.n_rel_extent    = P.rel_extent;
                        attn.rel_table_len   = P.rel_table_len;
                        attn.rel_table_va    = P.rel_table_va;
                        attn.rel_pos_pack_va = P.rel_pos_pack_va;
                        attn.rel_cp_off      = 0u;
                        attn.rel_qp_off      = P.n_kv;
                        attn.rel_tm_off      = P.n_kv + M;
                        attn.sinks_va        = sinks_base_va;
                        attn.kq_mask_va      = P.base_mask_va;
                        attn.ext_mask_nb1    = P.bmask_nb1;
                        attn.ext_mask_nb2    = 0u;
                        attn.ext_mask_ne2    = 1u;
                    } else {
                        attn.flags          |= AGX_ATTN_FLAG_HAS_MASK_F16 | AGX_ATTN_FLAG_REL_TABLE_SINK;
                        attn.kq_mask_va      = kq_mask_va;
                        attn.ext_mask_nb1    = kq_mask_stride * sizeof(uint16_t);
                        attn.ext_mask_nb2    = M * kq_mask_stride * sizeof(uint16_t);
                        attn.ext_mask_ne2    = 24u;
                    }
                    if (!agx_kv_hybrid_dispatch_full_attn(kv_pool, stream, attn, AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
                if (!prof_flush(P.is_swa ? prof_fa_swa_ns : prof_fa_full_ns)) return false;
            }

            // Stage 1c: W_o GEMM (Wave 58 Q8_0 M=1 & Direct-Reg MMA M=2..8 / Wave 31 Q8_0 / Wave 55 NVFP4)
            if (use_w31_wo_f16) {
                const uint32_t w58_q8 = agx_w58_q8_mask();
                if (M == 1u && ((w58_q8 & 0x01u) != 0u) && eng->k_w58_q8_wo_m1_f16 != nullptr) {
                    agx_w39_nvfp4_gemv_push wpc{};
                    wpc.w_va = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va = slc->attn_out;
                    wpc.y_va = L.x_k;
                    wpc.N    = D;
                    wpc.K    = 3072u;
                    if (!agx_cdm_dispatch(stream, eng->k_w58_q8_wo_m1_f16, (D + 15u) / 16u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else if (M >= 2u && M <= 8u && ((w58_q8 & 0x02u) != 0u) && eng->k_w58_q8_wo_m28_mma_f16 != nullptr) {
                    agx_w50_nvfp4_mma_push wpc{};
                    wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va     = slc->attn_out;
                    wpc.y_va     = L.x_k;
                    wpc.M        = M;
                    wpc.N        = D;
                    wpc.K        = 3072u;
                    wpc.x_stride = 3072u;
                    wpc.y_stride = D;
                    if (!agx_cdm_dispatch(stream, eng->k_w58_q8_wo_m28_mma_f16, (D + 15u) / 16u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                } else {
                    agx_w9_q8_gemv_m_push wpc{};
                    wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                    wpc.x_va     = slc->attn_out;
                    wpc.y_va     = L.x_k;
                    wpc.M        = M;
                    wpc.N        = D;
                    wpc.K        = 3072u;
                    wpc.x_stride = 3072u;
                    wpc.y_stride = D;
                    if (!agx_cdm_dispatch(stream, k_w31_wo_f16, D / 8u, 1u, 1u,
                                          &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                        return false;
                    }
                }
            } else if (use_w39_wo_fp4) {
                static const uint32_t w44_wo_mode = []() -> uint32_t {
                    const char * e = std::getenv("GGML_AGX_W44_M1_85");
                    if (!e || !*e) return 0u;
                    return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
                }();
                const agx_kernel * k_wo_fp4 = eng->k_w39_nvfp4_wo_m1_f16;
                uint32_t           wo_gx    = (D + 15u) / 16u;
                if (w44_wo_mode == 1u && eng->k_w44_nvfp4_wo_288x64_m1_f16) {
                    k_wo_fp4 = eng->k_w44_nvfp4_wo_288x64_m1_f16;
                    wo_gx    = (D + 7u) / 8u;
                } else if (w44_wo_mode == 2u && eng->k_w44_nvfp4_wo_288x128_m1_f16) {
                    k_wo_fp4 = eng->k_w44_nvfp4_wo_288x128_m1_f16;
                    wo_gx    = (D + 7u) / 8u;
                } else if (w44_wo_mode == 3u && eng->k_w44_nvfp4_wo_144x256_m1_f16) {
                    k_wo_fp4 = eng->k_w44_nvfp4_wo_144x256_m1_f16;
                    wo_gx    = (D + 15u) / 16u;
                }
                agx_w39_nvfp4_gemv_push wpc{};
                wpc.w_va = agx_tensor_gpu_va(layer.wo);
                wpc.x_va = slc->attn_out;
                wpc.y_va = L.x_k;
                wpc.N    = D;
                wpc.K    = 3072u;
                if (!agx_cdm_dispatch(stream, k_wo_fp4, wo_gx, 1u, 1u,
                                      &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else if (use_w52_wo_fp4) {
                agx_w50_nvfp4_mma_push wpc{};
                wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                wpc.x_va     = slc->attn_out;
                wpc.y_va     = L.x_k;
                wpc.M        = M;
                wpc.N        = D;
                wpc.K        = 3072u;
                wpc.x_stride = 3072u;
                wpc.y_stride = D;
                if (!agx_cdm_dispatch(stream, k_w52_wo_fp4, (D + 15u) / 16u, 1u, 1u,
                                      &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else if (use_w50_wo_fp4) {
                agx_w50_nvfp4_mma_push wpc{};
                wpc.w_va     = agx_tensor_gpu_va(layer.wo);
                wpc.x_va     = slc->attn_out;
                wpc.y_va     = L.x_k;
                wpc.M        = M;
                wpc.N        = D;
                wpc.K        = 3072u;
                wpc.x_stride = 3072u;
                wpc.y_stride = D;
                if (!agx_cdm_dispatch(stream, eng->k_w50_nvfp4_wo_m58_mma_f16, (D + 31u) / 32u, 1u, 1u,
                                      &wpc, sizeof(wpc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            } else if (!use_w10_wo_f16) {
                if (!dispatch_dense_mm(ctx, stream, layer.wo, slc->attn_out, L.x_k, M, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
            }
            if (!prof_flush(prof_wo_ns)) return false;

            // Stage 1c (Fused W_o) + Stage 2a + FFN Loop Ctrl + Stage 2b (Router):
            // Wave 17: Zero-SENSE_BARRIER, 32-ActSG hardware-scheduled pipeline (replaces 256T HM=3)
            if (use_ctrl_bf16) {
                const uint32_t w56_fuse = agx_w56_fuse_mask();
                const uint64_t hm3_sync_va = ((M == 1u && hp.n_expert <= 128u) ||
                                              (M >= 2u && M <= 8u && (((w52_nonmoe & 0x04u) != 0u) || ((w56_fuse & 0x02u) != 0u))))
                                           ? eng->va_hm_sync : 0ull;
                if (!agx_w17_hm3_dispatch(stream, &eng->w17_hm3, w5m_descs_gpu_va, v, M, P.has_loop,
                                          AGX_BARRIER_STRONG_USC, hm3_sync_va,
                                          mk_profile ? &prof_hm3 : nullptr, hp.n_expert)) {
                    return false;
                }
            } else {
                agx_w5_persist_push ppc{};
                ppc.descs_va   = w5m_descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc);
                ppc.barrier_va = slc->sense_barrier_va;
                ppc.n_passes   = 1u;
                ppc.n_wg       = 40u;
                if (!agx_cdm_dispatch(stream, eng->k_w5_hybrid_post_attn_rtr_m[P.has_loop ? 1u : 0u][m_bkt],
                                      40u, 1u, 1u, &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                if (!prof_flush(prof_hm3.router_ns)) return false;
            }
            if (mk_profile && slc->cpu_base) {
                const int32_t * topk_cpu = reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(slc->cpu_base) + (slc->router_topk - slc->base_va));
                uint64_t seen[4] = { 0ull, 0ull, 0ull, 0ull };
                uint32_t uniq = 0u;
                const uint32_t total_a = M * hp.n_expert_used;
                for (uint32_t a = 0u; a < total_a; ++a) {
                    const int32_t eid = topk_cpu[a];
                    if (eid >= 0 && (uint32_t) eid < hp.n_expert && (uint32_t) eid < 256u) {
                        const uint32_t w = (uint32_t) eid >> 6u;
                        const uint64_t b = 1ull << ((uint32_t) eid & 63u);
                        if ((seen[w] & b) == 0ull) {
                            seen[w] |= b;
                            uniq++;
                        }
                    }
                }
                prof_uniq_sum += uniq;
                if (uniq < prof_uniq_min) prof_uniq_min = uniq;
                if (uniq > prof_uniq_max) prof_uniq_max = uniq;
            }

            // Stage 2c + Stage 3a: Fused 2-Stage MoE (gate_up+SiTU -> slc->moe_inter -> down+wsum -> L.moe_out)
            {
                agx_weight_layout gu_layout = AGX_WEIGHT_F32, dn_layout = AGX_WEIGHT_F32;
                if (!agx_gemm_infer_weight_layout(layer.ffn_gate_up_exps, &gu_layout) ||
                    !agx_gemm_infer_weight_layout(layer.ffn_down_exps,    &dn_layout)) {
                    return false;
                }
                const uint64_t gu_slice = agx_tensor_is_repacked(layer.ffn_gate_up_exps)
                    ? agx_repack_slice_stride(layer.ffn_gate_up_exps->type, layer.ffn_gate_up_exps->ne[0], layer.ffn_gate_up_exps->ne[1])
                    : (uint64_t) layer.ffn_gate_up_exps->nb[2];
                const uint64_t dn_slice = agx_tensor_is_repacked(layer.ffn_down_exps)
                    ? agx_repack_slice_stride(layer.ffn_down_exps->type, layer.ffn_down_exps->ne[0], layer.ffn_down_exps->ne[1])
                    : (uint64_t) layer.ffn_down_exps->nb[2];

                const bool use_moe_x_f16 = (M >= 1u) &&
                    (gu_layout == AGX_WEIGHT_NVFP4_REPACKED || gu_layout == AGX_WEIGHT_Q8_0_REPACKED) &&
                    (dn_layout == AGX_WEIGHT_NVFP4_REPACKED || dn_layout == AGX_WEIGHT_Q8_0_REPACKED);
                agx_moe_stage_args margs{};
                margs.n_tokens         = M;
                margs.n_embd           = D;
                margs.n_ff             = hp.n_ff_exp;
                margs.n_expert         = hp.n_expert;
                margs.top_k            = hp.n_expert_used;
                margs.act_op           = AGX_MOE_ACT_SITU;
                margs.situ_beta        = hp.situ_beta;
                margs.situ_linear_beta = hp.situ_linear_beta;
                margs.exp_scale0       = 1.0f;
                margs.ffn_x_va         = use_moe_x_f16 ? L.x_q_f16 : L.x_q;
                margs.topk_ids_va      = slc->router_topk;
                margs.ids_row_stride   = hp.n_expert_used;
                margs.topk_w_va        = slc->router_topk_w;
                margs.moe_out_va       = L.moe_out;
                margs.gate_up_va       = agx_tensor_gpu_va(layer.ffn_gate_up_exps);
                margs.down_va          = agx_tensor_gpu_va(layer.ffn_down_exps);
                margs.gate_up_slice_B  = gu_slice;
                margs.down_slice_B     = dn_slice;
                margs.gate_up_layout   = gu_layout;
                margs.down_layout      = dn_layout;
                margs.gate_up_scale_va = layer.ffn_gate_up_exps_s ? agx_tensor_gpu_va(layer.ffn_gate_up_exps_s) : 0ull;
                margs.down_scale_va    = layer.ffn_down_exps_s    ? agx_tensor_gpu_va(layer.ffn_down_exps_s)    : 0ull;
                margs.x_is_f16         = use_moe_x_f16;
                margs.accumulate_out   = false;
                margs.moe_inter_va      = slc->moe_inter;
                margs.res_va            = 0ull;
                margs.post_conv_desc_va = s6_post_conv_v[v]
                    ? (w5m_descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc))
                    : 0ull;
                if (!agx_moe_dispatch_fused_situ_down(moe_runner, stream, margs, AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                if (!prof_flush(prof_moe_other_ns)) return false;
            }

            // Stage 3b -> NEXT PASS Stage 0a FUSED:
            // Wave 17: Zero-SENSE_BARRIER, 32-ActSG hardware-scheduled pipeline (replaces 256T HM=4)
            const bool next_has_loop = (v < 47u && G.passes[v + 1u].has_loop);
            if (use_ctrl_bf16) {
                const uint64_t hm4_sync_va = ((M == 1u) ||
                                              (M >= 2u && M <= 8u && ((w52_nonmoe & 0x04u) != 0u)))
                                           ? eng->va_hm_sync : 0ull;
                if (!agx_w17_hm4_dispatch(stream, &eng->w17_hm4, w5m_descs_gpu_va, v, M, next_has_loop,
                                          hm4_sync_va, s6_post_conv_v[v],
                                          mk_profile ? &prof_hm4 : nullptr)) {
                    return false;
                }
            } else {
                agx_w5_persist_push ppc{};
                ppc.descs_va   = w5m_descs_gpu_va + (uint64_t) v * sizeof(agx_w5_pass_desc);
                ppc.barrier_va = slc->sense_barrier_va;
                ppc.n_passes   = 1u;
                ppc.n_wg       = next_has_loop ? 40u : (M + 1u);
                const agx_kernel * k_pffn = next_has_loop ? eng->k_w5_hybrid_post_ffn_ctrl_m[M == 5u ? 1u : 0u]
                                                          : eng->k_w5_hybrid_post_ffn_nl_m;
                if (!agx_cdm_dispatch(stream, k_pffn, ppc.n_wg, 1u, 1u,
                                      &ppc, sizeof(ppc), AGX_BARRIER_STRONG_USC)) {
                    return false;
                }
                if (!prof_flush(prof_hm4.s0_ns)) return false;
            }
            if (!emit_layer_inp_stores(P.layer_inp_stores, mdescs[v].next_cur_va)) {
                return false;
            }
            if (v == 47u && !emit_layer_inp_stores(G.out_norm_stores, L.x_q)) {
                return false;
            }
            if (!prof_flush(prof_hm4.s0_ns)) return false;
        }
    }

    // ------------------------------------------------------------------------
    // Final: Optional inp_out_ids Gather + Q8_0 LM Head + Softcap/Trunc -> result_output
    // ------------------------------------------------------------------------
    uint64_t lm_in_va     = L.x_q;
    uint64_t lm_in_f16_va = L.x_q_f16;
    bool     lm_f16_ready = !use_legacy_b1;
    if (G.inp_out_ids_va != 0ull) {
        const bool emit_lm_f16 = (G.n_out >= 1u && G.n_out <= 8u);
        w4_gather_f32_push gp{};
        gp.src_va     = L.x_q;
        gp.ids_va     = G.inp_out_ids_va;
        gp.dst_va     = L.x_k;
        gp.dst2_va    = G.result_norm_va;
        gp.n_embd     = D;
        gp.n_out      = G.n_out;
        gp.dst_f16_va = emit_lm_f16 ? L.x_k_f16 : 0ull;
        if (!agx_cdm_dispatch(stream, eng->k_w4_gather_f32, (D + 255u) / 256u, G.n_out, 1u,
                              &gp, sizeof(gp), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
        lm_in_va     = L.x_k;
        lm_in_f16_va = L.x_k_f16;
        lm_f16_ready = emit_lm_f16;
    } else if (G.result_norm_va != 0ull) {
        copy_f32_push cp{ L.x_q, G.result_norm_va, G.n_out * D, 0u };
        if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (G.n_out * D + 255u) / 256u, 1u, 1u,
                              &cp, sizeof(cp), AGX_BARRIER_NONE)) {
            return false;
        }
    }

    const bool has_greedy_epilogue = !G.greedy_writes.empty() || !G.logits_copies.empty();
    const agx_barrier_mode lm_final_bar = has_greedy_epilogue ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_MEMORY_HOST;

    bool ran_fused_lm_softcap = false;
    {
        static const uint32_t w46_lm_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W46_M1");
            if (!e || !*e) return 0x5Fu;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        agx_weight_layout lm_layout = AGX_WEIGHT_F32;
        if (!agx_gemm_infer_weight_layout(W.output, &lm_layout)) return false;
        const agx_kernel * k_lm_sc = (G.n_out == 1u && eng->k_w12_q8_lm_softcap_m1_f16)
                                   ? eng->k_w12_q8_lm_softcap_m1_f16
                                   : ((G.n_out <= 3u && eng->k_w12_q8_lm_softcap_m3_f16)
                                       ? eng->k_w12_q8_lm_softcap_m3_f16
                                       : ((G.n_out <= 4u) ? eng->k_w12_q8_lm_softcap_m4_f16
                                       : ((G.n_out == 5u && eng->k_w12_q8_lm_softcap_m5_f16)
                                           ? eng->k_w12_q8_lm_softcap_m5_f16
                                           : eng->k_w12_q8_lm_softcap_m8_f16)));
        if (G.n_out == 1u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && ((w46_lm_mask & 8u) != 0u) &&
            eng->k_w46_q8_lm_softcap_m1_f16 != nullptr && G.result_output_va != 0ull) {
            // Wave 46 (Bit 3b): lane8 full-block Q8_0_8BLK LM Head + Softcap (16 rows/WG, ping-pong prefetch!)
            agx_w39_nvfp4_gemv_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w46_q8_lm_softcap_m1_f16, (hp.n_vocab_unpadded + 15u) / 16u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 2u && G.n_out <= 8u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && ((agx_w58_q8_mask() & 0x04u) != 0u) &&
            eng->k_w58_q8_lm_softcap_m28_mma_f16 != nullptr && G.result_output_va != 0ull) {
            // Wave 58 Bit 2: Direct-Reg ZERO-SRAM f32matmad8x8 Q8_0_8BLK LM Head + Softcap + Vocab Truncation
            agx_w50_nvfp4_mma_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w58_q8_lm_softcap_m28_mma_f16, (hp.n_vocab_unpadded + 15u) / 16u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 1u && G.n_out <= 8u &&
            lm_layout == AGX_WEIGHT_Q8_0_REPACKED && lm_f16_ready &&
            (D % 256u) == 0u && k_lm_sc != nullptr && G.result_output_va != 0ull) {
            // Fused LM Head + Softcap + Vocab Truncation (-1 dispatch, -1 STRONG_USC, -6.44 MB DRAM)
            agx_w9_q8_gemv_m_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, k_lm_sc, (hp.n_vocab_unpadded + 7u) / 8u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out == 1u &&
                   lm_layout == AGX_WEIGHT_NVFP4_REPACKED && lm_f16_ready &&
                   (D % 64u) == 0u && eng->k_w39_nvfp4_lm_softcap_m1_f16 != nullptr &&
                   G.result_output_va != 0ull) {
            // Wave 39 / Wave 46 (Bit 3a): Fused NVFP4 LM Head + Softcap + Vocab Truncation
            const agx_kernel * k_lm_fp4 = (((w46_lm_mask & 8u) != 0u) && eng->k_w46_nvfp4_lm_softcap_m1_f16)
                                        ? eng->k_w46_nvfp4_lm_softcap_m1_f16
                                        : eng->k_w39_nvfp4_lm_softcap_m1_f16;
            agx_w39_nvfp4_gemv_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, k_lm_fp4, (hp.n_vocab_unpadded + 63u) / 64u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 2u && G.n_out <= 8u &&
                   lm_layout == AGX_WEIGHT_NVFP4_REPACKED && lm_f16_ready &&
                   (D % 64u) == 0u && ((agx_w56_fuse_mask() & 0x01u) != 0u) &&
                   eng->k_w56_nvfp4_lm_softcap_m28_mma_f16 != nullptr &&
                   G.result_output_va != 0ull) {
            // Wave 56 Bit 0: Direct-Reg ZERO-SRAM-K-Loop f32matmad8x8 NVFP4 LM Head + Softcap + Vocab Truncation
            agx_w50_nvfp4_mma_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w56_nvfp4_lm_softcap_m28_mma_f16, (hp.n_vocab_unpadded + 63u) / 64u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else if (G.n_out >= 2u && G.n_out <= 8u &&
                   lm_layout == AGX_WEIGHT_NVFP4_REPACKED && lm_f16_ready &&
                   (D % 128u) == 0u && ((agx_w50_m48_mask() & 0x01u) != 0u) &&
                   eng->k_w50_nvfp4_lm_softcap_m28_mma_f16 != nullptr &&
                   G.result_output_va != 0ull) {
            // Wave 50 (Bit 0): Fused Direct-FP16 64N x 8M NVFP4 MMA LM Head + Softcap + Vocab Truncation
            agx_w50_nvfp4_mma_push lpc{};
            lpc.w_va        = agx_tensor_gpu_va(W.output);
            lpc.x_va        = lm_in_f16_va;
            lpc.y_va        = G.result_output_va;
            lpc.M           = G.n_out;
            lpc.N           = hp.n_vocab_unpadded;
            lpc.K           = D;
            lpc.x_stride    = D;
            lpc.y_stride    = hp.n_vocab_unpadded;
            lpc.softcap     = hp.f_final_logit_softcapping;
            lpc.inv_softcap = (hp.f_final_logit_softcapping > 0.0f) ? (1.0f / hp.f_final_logit_softcapping) : 0.0f;
            if (!agx_cdm_dispatch(stream, eng->k_w50_nvfp4_lm_softcap_m28_mma_f16, (hp.n_vocab_unpadded + 63u) / 64u, 1u, 1u,
                                  &lpc, sizeof(lpc), lm_final_bar)) {
                return false;
            }
            ran_fused_lm_softcap = true;
        } else {
            agx_gemm_desc d{};
            d.w_va         = agx_tensor_gpu_va(W.output);
            d.x_va         = lm_in_va;
            d.y_va         = G.lm_head_pad_va;
            d.M            = G.n_out;
            d.N            = hp.n_vocab_padded;
            d.K            = D;
            d.layout       = lm_layout;
            d.prec_f32     = (lm_layout != AGX_WEIGHT_NVFP4_REPACKED);
            d.post_barrier = AGX_BARRIER_STRONG_USC;
            if (!agx_gemm_dispatch(ctx, stream, d)) {
                return false;
            }
        }
    }

    if (!ran_fused_lm_softcap && !agx_inkling2_dispatch_softcap_argmax(eng, stream,
            G.lm_head_pad_va, G.result_output_va, 0ull,
            hp.n_vocab_unpadded, hp.n_vocab_padded, G.n_out,
            hp.f_final_logit_softcapping, false, lm_final_bar)) {
        return false;
    }
    if (!prof_flush(prof_lm_ns)) return false;

    // Wave 15: Optional -bs backend greedy sampling epilogue (0 extra submits, 1 lock-free SLC-hot dispatch!)
    if (!G.logits_copies.empty()) {
        for (size_t i = 0; i < G.logits_copies.size(); ++i) {
            const auto & lc = G.logits_copies[i];
            const bool is_last_ep = (i + 1u == G.logits_copies.size()) && G.greedy_writes.empty();
            copy_f32_push cp{
                G.result_output_va + (uint64_t) lc.row * hp.n_vocab_unpadded * sizeof(float),
                lc.dst_va, hp.n_vocab_unpadded, 0u
            };
            if (!agx_cdm_dispatch(stream, eng->k_copy_f32, (hp.n_vocab_unpadded + 255u) / 256u, 1u, 1u,
                                  &cp, sizeof(cp), is_last_ep ? AGX_BARRIER_MEMORY_HOST : AGX_BARRIER_NONE)) {
                return false;
            }
        }
    }
    if (!G.greedy_writes.empty()) {
        if (!eng->k_w15_greedy_argmax || G.n_out == 0u || G.n_out > AGX_SLC_ARENA_MAX_M) {
            return false;
        }
        void * wl_cpu = nullptr;
        const size_t wl_B = G.greedy_writes.size() * sizeof(w15_greedy_write_entry);
        const uint64_t wl_va = agx_cdm_alloc_args(stream, wl_B, 16u, &wl_cpu);
        if (!wl_va || !wl_cpu) return false;
        std::memcpy(wl_cpu, G.greedy_writes.data(), wl_B);

        uint64_t rb_va = 0ull;
        if (G.has_greedy_row_bias) {
            void * rb_cpu = nullptr;
            const size_t rb_B = (size_t) G.n_out * sizeof(w15_greedy_row_bias);
            rb_va = agx_cdm_alloc_args(stream, rb_B, 16u, &rb_cpu);
            if (!rb_va || !rb_cpu) return false;
            std::memcpy(rb_cpu, G.greedy_row_bias, rb_B);
        }

        w15_greedy_argmax_push gpc{};
        gpc.logits_va   = G.result_output_va;
        gpc.part_val_va = eng->va_part_val;
        gpc.part_idx_va = eng->va_part_idx;
        gpc.done_cnt_va = eng->va_argmax_cnt;
        gpc.writes_va   = wl_va;
        gpc.row_bias_va = rb_va;
        gpc.n_vocab     = hp.n_vocab_unpadded;
        gpc.n_out       = G.n_out;
        gpc.n_splits    = 40u;
        gpc.n_writes    = (uint32_t) G.greedy_writes.size();
        if (!agx_cdm_dispatch(stream, eng->k_w15_greedy_argmax, 40u, G.n_out, 1u,
                              &gpc, sizeof(gpc), AGX_BARRIER_MEMORY_HOST)) {
            return false;
        }
    }
    if (!prof_flush(prof_greedy_ns)) return false;

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_enc_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();

    const bool   emit_stats = agx_flag_stats();
    uint64_t gpu_ns = 0;
    if (!mk_profile) {
        if (agx_cdm_submit(stream, true, emit_stats ? &gpu_ns : nullptr) != 0) {
            AGX_LOG_ERROR("agx_inkling2_try_execute: CDM submit failed");
            return false;
        }
    }

    if (mk_profile) {
        const uint64_t fa_ns   = prof_fa_swa_ns + prof_fa_full_ns;
        const uint64_t hm3_ns  = prof_hm3.s0_ns + prof_hm3.ctrl_ns + prof_hm3.router_ns;
        const uint64_t moe_ns  = prof_moe.grp_ns + prof_moe.s5_ns + prof_moe.s6_ns + prof_moe.reduce_ns + prof_moe_other_ns;
        const uint64_t hm4_ns  = prof_hm4.s0_ns + prof_hm4.ctrl_ns;
        const uint64_t sum_ns  = prof_step0_ns + prof_attn_in_ns + prof_qkv_ns + prof_rel_ns +
                                 fa_ns + prof_wo_ns + hm3_ns + moe_ns + hm4_ns + prof_lm_ns + prof_greedy_ns;
        const double   avg_u   = (double) prof_uniq_sum / 48.0;
        const uint32_t min_u   = (prof_uniq_min == 0xFFFFFFFFu) ? 0u : prof_uniq_min;
        std::fprintf(stderr,
                     "[ggml-agx MK_PROFILE] M=%u n_out=%u kv=%s n_kv=%u/%u moe=%s | "
                     "step0=%.3f attn_in=%.3f qkv=%.3f rel=%.3f fa=%.3f(swa=%.3f,full=%.3f) wo=%.3f "
                     "hm3=%.3f(s0=%.3f,ctrl=%.3f,rtr=%.3f) "
                     "moe=%.3f(grp=%.3f,s5=%.3f,s6=%.3f,red=%.3f) "
                     "hm4=%.3f(s0=%.3f,ctrl=%.3f) lm=%.3f greedy=%.3f | "
                     "sum=%.3fms | uniq_exp=%.2f(min=%u,max=%u)\n",
                     M, G.n_out, G.passes[0].kv_is_q8 ? "Q8_0" : "F16",
                     G.passes[0].n_kv, G.passes[5].n_kv, prof_moe.mode,
                     (double) prof_step0_ns     * 1e-6,
                     (double) prof_attn_in_ns   * 1e-6,
                     (double) prof_qkv_ns       * 1e-6,
                     (double) prof_rel_ns       * 1e-6,
                     (double) fa_ns             * 1e-6,
                     (double) prof_fa_swa_ns    * 1e-6,
                     (double) prof_fa_full_ns   * 1e-6,
                     (double) prof_wo_ns        * 1e-6,
                     (double) hm3_ns            * 1e-6,
                     (double) prof_hm3.s0_ns    * 1e-6,
                     (double) prof_hm3.ctrl_ns  * 1e-6,
                     (double) prof_hm3.router_ns * 1e-6,
                     (double) moe_ns            * 1e-6,
                     (double) prof_moe.grp_ns   * 1e-6,
                     (double) prof_moe.s5_ns    * 1e-6,
                     (double) prof_moe.s6_ns    * 1e-6,
                     (double) prof_moe.reduce_ns * 1e-6,
                     (double) hm4_ns            * 1e-6,
                     (double) prof_hm4.s0_ns    * 1e-6,
                     (double) prof_hm4.ctrl_ns  * 1e-6,
                     (double) prof_lm_ns        * 1e-6,
                     (double) prof_greedy_ns    * 1e-6,
                     (double) sum_ns            * 1e-6,
                     avg_u, min_u, prof_uniq_max);
    }

    if (emit_stats) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        std::fprintf(stderr,
                     "[ggml-agx MEGAKERNEL STATS] M=%u n_out=%u n_seqs=%u n_str=%u greedy=%u kv=%s "
                     "dispatches=%llu submits=%llu usc_bar=%llu elided=%llu cpu_enc=%.2fms gpu=%.2fms\n",
                     M, G.n_out, G.n_seqs, G.n_stream, (unsigned) G.greedy_writes.size(),
                     G.passes[0].kv_is_q8 ? "Q8_0" : "F16",
                     (unsigned long long) (cdm_after.dispatches          - cdm_before.dispatches),
                     (unsigned long long) (cdm_after.submits             - cdm_before.submits),
                     (unsigned long long) (cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers),
                     (unsigned long long) (cdm_after.elided_barriers     - cdm_before.elided_barriers),
                     (double) cpu_enc_ns * 1e-6, (double) gpu_ns * 1e-6);
    }

    return true;
}
