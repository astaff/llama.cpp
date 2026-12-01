#pragma once

#include "agx-common.h"

#include <cstdint>

// ============================================================================
// Pillar 3: Generic & Fused GLSL 450 Compute Shaders + Push-Constant Layouts
// ============================================================================
// Extracted from `agx-graph-exec.cpp` for modularity with zero runtime path
// dependency and byte-identical pre-fork `.agxbin` caching.

// ----------------------------------------------------------------------------
// 1. Generic 4D Strided Binary Elementwise Kernel (ADD, SUB, MUL, DIV)
// ----------------------------------------------------------------------------
static const char * k_glsl_bin_op = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t d_va;
    uint     ne0, ne1, ne2, ne3;
    uint     ne00, ne01, ne02, ne03;
    uint     ne10, ne11, ne12, ne13;
    uint     nb00, nb01, nb02, nb03; // in floats (bytes / 4)
    uint     nb10, nb11, nb12, nb13; // in floats
    uint     nb0,  nb1,  nb2,  nb3;  // in floats
    uint     op_kind; // low 8 bits: 0=ADD,1=SUB,2=MUL,3=DIV,4=(a+b)*p0+p1,5=a*sigmoid(b); 0x100=flat vec4; 0x200=3D bcast vec4
    uint     total;
    float    p0;
    float    p1;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if ((pc.op_kind & 0x300u) != 0u) {
        vec4 a, b;
        uint out_off4;
        if ((pc.op_kind & 0x100u) != 0u) {
            if (idx >= (pc.total >> 2u)) return;
            a = ConstBufVec4(pc.a_va).v[idx];
            b = ConstBufVec4(pc.b_va).v[idx];
            out_off4 = idx;
        } else {
            const uint ne0_4 = pc.ne0 >> 2u;
            const uint i1    = gl_WorkGroupID.y;
            const uint i2    = gl_WorkGroupID.z;
            if (idx >= ne0_4 || i1 >= pc.ne1 || i2 >= pc.ne2) return;
            out_off4 = (i2 * pc.ne1 + i1) * ne0_4 + idx;
            a = ConstBufVec4(pc.a_va).v[out_off4];
            const uint bi1 = (pc.ne11 > 1u) ? i1 : 0u;
            const uint bi2 = (pc.ne12 > 1u) ? i2 : 0u;
            if (pc.ne10 > 1u) {
                b = ConstBufVec4(pc.b_va).v[(bi2 * pc.ne11 + bi1) * ne0_4 + idx];
            } else {
                b = vec4(ConstBufF32(pc.b_va).v[bi2 * pc.ne11 + bi1]);
            }
        }
        uint op = pc.op_kind & 0xFFu;
        vec4 r;
        if      (op == 0u) r = a + b;
        else if (op == 1u) r = a - b;
        else if (op == 2u) r = a * b;
        else if (op == 3u) r = a / b;
        else if (op == 4u) r = (a + b) * pc.p0 + pc.p1;
        else               r = a / (vec4(1.0) + exp(-b));
        BufVec4(pc.d_va).v[out_off4] = r;
        return;
    }
    if (idx >= pc.total) return;

    uint i0 = idx % pc.ne0;
    uint t1 = idx / pc.ne0;
    uint i1 = t1 % pc.ne1;
    uint t2 = t1 / pc.ne1;
    uint i2 = t2 % pc.ne2;
    uint i3 = t2 / pc.ne2;

    uint a_idx = (i0 % pc.ne00) * pc.nb00 + (i1 % pc.ne01) * pc.nb01 +
                 (i2 % pc.ne02) * pc.nb02 + (i3 % pc.ne03) * pc.nb03;
    uint b_idx = (i0 % pc.ne10) * pc.nb10 + (i1 % pc.ne11) * pc.nb11 +
                 (i2 % pc.ne12) * pc.nb12 + (i3 % pc.ne13) * pc.nb13;
    uint d_idx = i0 * pc.nb0 + i1 * pc.nb1 + i2 * pc.nb2 + i3 * pc.nb3;

    float a = ConstBufF32(pc.a_va).v[a_idx];
    float b = ConstBufF32(pc.b_va).v[b_idx];
    float r;
    if      (pc.op_kind == 0u) r = a + b;
    else if (pc.op_kind == 1u) r = a - b;
    else if (pc.op_kind == 2u) r = a * b;
    else if (pc.op_kind == 3u) r = a / b;
    else if (pc.op_kind == 4u) r = (a + b) * pc.p0 + pc.p1;
    else                       r = a / (1.0 + exp(-b));
    BufF32(pc.d_va).v[d_idx] = r;
}
)GLSL";

struct bin_op_push {
    uint64_t a_va, b_va, d_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t ne00, ne01, ne02, ne03;
    uint32_t ne10, ne11, ne12, ne13;
    uint32_t nb00, nb01, nb02, nb03;
    uint32_t nb10, nb11, nb12, nb13;
    uint32_t nb0, nb1, nb2, nb3;
    uint32_t op_kind, total;
    float    p0, p1;
};
static_assert(sizeof(bin_op_push) <= AGX_MAX_PUSH_BYTES, "bin_op_push > 256B");

// ----------------------------------------------------------------------------
// 2. Generic 4D Strided Unary / Scale / Clamp / Fill Kernel
// ----------------------------------------------------------------------------
static const char * k_glsl_unary_op = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t d_va;
    uint     ne0, ne1, ne2, ne3;
    uint     nb00, nb01, nb02, nb03;
    uint     nb0,  nb1,  nb2,  nb3;
    uint     op_kind;
    uint     total;
    float    p0;
    float    p1;
} pc;

// op_kind codes:
// 0=SCALE(x*p0+p1), 1=CLAMP(p0,p1), 2=SQR, 3=SQRT, 4=LOG, 5=SIN, 6=COS, 7=FILL(p0),
// 10=ABS, 11=SGN, 12=NEG, 13=STEP, 14=TANH, 15=ELU, 16=RELU, 17=SIGMOID,
// 18=GELU, 19=GELU_QUICK, 20=SILU, 21=EXP, 22=EXPM1, 23=SOFTPLUS, 24=GELU_ERF,
// 25=FLOOR, 26=CEIL, 27=ROUND, 28=TRUNC, 29=HARDSWISH, 30=HARDSIGMOID
float erf_approx(float x) {
    float s = (x < 0.0) ? -1.0 : 1.0;
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.total) return;

    uint i0 = idx % pc.ne0;
    uint t1 = idx / pc.ne0;
    uint i1 = t1 % pc.ne1;
    uint t2 = t1 / pc.ne1;
    uint i2 = t2 % pc.ne2;
    uint i3 = t2 / pc.ne2;

    uint d_idx = i0 * pc.nb0 + i1 * pc.nb1 + i2 * pc.nb2 + i3 * pc.nb3;
    if (pc.op_kind == 7u) {
        BufF32(pc.d_va).v[d_idx] = pc.p0;
        return;
    }
    if (pc.op_kind == 8u) {
        BufF32(pc.d_va).v[d_idx] = pc.p0 + float(idx) * pc.p1;
        return;
    }

    uint a_idx = i0 * pc.nb00 + i1 * pc.nb01 + i2 * pc.nb02 + i3 * pc.nb03;
    float x = ConstBufF32(pc.a_va).v[a_idx];
    float r = x;

    switch (pc.op_kind) {
        case 0u:  r = x * pc.p0 + pc.p1; break;
        case 1u:  r = clamp(x, pc.p0, pc.p1); break;
        case 2u:  r = x * x; break;
        case 3u:  r = sqrt(x); break;
        case 4u:  r = log(x); break;
        case 5u:  r = sin(x); break;
        case 6u:  r = cos(x); break;
        case 10u: r = abs(x); break;
        case 11u: r = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); break;
        case 12u: r = -x; break;
        case 13u: r = (x > 0.0) ? 1.0 : 0.0; break;
        case 14u: r = tanh(x); break;
        case 15u: r = (x > 0.0) ? x : exp(x) - 1.0; break;
        case 16u: r = max(x, 0.0); break;
        case 17u: r = 1.0 / (1.0 + exp(-x)); break;
        case 18u: r = 0.5 * x * (1.0 + tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x))); break;
        case 19u: r = x / (1.0 + exp(-1.702 * x)); break;
        case 20u: r = x / (1.0 + exp(-x)); break;
        case 21u: r = exp(x); break;
        case 22u: r = exp(x) - 1.0; break;
        case 23u: {
            // Exact softplus = max(x, 0) + log1p(exp(-|x|)) without 1+t cancellation
            // (immune to fast-math folding (1+t)-1 -> t for x in [-16.6, -16.0]).
            float t = exp(-abs(x));
            float lp = (t < 0.05)
                ? (t * (1.0 + t * (-0.5 + t * (0.3333333333 + t * (-0.25 + t * 0.2)))))
                : log(1.0 + t);
            r = max(x, 0.0) + lp;
        } break;
        case 24u: r = 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475)); break;
        case 25u: r = floor(x); break;
        case 26u: r = ceil(x); break;
        case 27u: r = roundEven(x); break;
        case 28u: r = trunc(x); break;
        case 29u: r = x * clamp(x + 3.0, 0.0, 6.0) / 6.0; break;
        case 30u: r = clamp(x + 3.0, 0.0, 6.0) / 6.0; break;
        default:  r = x; break;
    }
    BufF32(pc.d_va).v[d_idx] = r;
}
)GLSL";

struct unary_op_push {
    uint64_t a_va, d_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t nb00, nb01, nb02, nb03;
    uint32_t nb0, nb1, nb2, nb3;
    uint32_t op_kind, total;
    float    p0, p1;
};
static_assert(sizeof(unary_op_push) <= AGX_MAX_PUSH_BYTES, "unary_op_push > 256B");

// ----------------------------------------------------------------------------
// 3. Generic Strided Copy / Cast / Contiguous Kernel (F32/F16/BF16/I32)
// ----------------------------------------------------------------------------
static const char * k_glsl_cpy_cast = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer BufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufUvec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3;         // src logical shape
    uint     d_ne0, d_ne1, d_ne2, d_ne3; // dst logical shape
    uint     s_nb0, s_nb1, s_nb2, s_nb3; // byte strides
    uint     d_nb0, d_nb1, d_nb2, d_nb3; // byte strides
    uint     src_type; // 0=F32, 1=F16, 2=BF16, 3=I32
    uint     dst_type; // 0=F32, 1=F16, 2=BF16, 3=I32
    uint     total;
    uint     d_is_linear; // 1=linear; 2=flat uvec4 copy; 3=flat F16->F32 vec4; 4=flat F32->F16 vec4
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (pc.d_is_linear >= 2u) {
        if (idx >= (pc.total >> 2u)) return;
        if (pc.d_is_linear == 2u) {
            BufUvec4(pc.dst_va).v[idx] = ConstBufUvec4(pc.src_va).v[idx];
        } else if (pc.d_is_linear == 3u) {
            uvec2 p = ConstBufUvec2(pc.src_va).v[idx];
            BufVec4(pc.dst_va).v[idx] = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
        } else {
            vec4 v = ConstBufVec4(pc.src_va).v[idx];
            BufUvec2(pc.dst_va).v[idx] = uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
        }
        return;
    }
    if (idx >= pc.total) return;

    uint i0 = idx % pc.ne0;
    uint t1 = idx / pc.ne0;
    uint i1 = t1 % pc.ne1;
    uint t2 = t1 / pc.ne1;
    uint i2 = t2 % pc.ne2;
    uint i3 = t2 / pc.ne2;

    uint64_t s_off = uint64_t(i0) * pc.s_nb0 + uint64_t(i1) * pc.s_nb1 +
                     uint64_t(i2) * pc.s_nb2 + uint64_t(i3) * pc.s_nb3;
    uint64_t d_off;
    if (pc.d_is_linear != 0u) {
        d_off = uint64_t(idx) * uint64_t(pc.d_nb0);
    } else {
        uint d0 = idx % pc.d_ne0;
        uint u1 = idx / pc.d_ne0;
        uint d1 = u1 % pc.d_ne1;
        uint u2 = u1 / pc.d_ne1;
        uint d2 = u2 % pc.d_ne2;
        uint d3 = u2 / pc.d_ne2;
        d_off = uint64_t(d0) * pc.d_nb0 + uint64_t(d1) * pc.d_nb1 +
                uint64_t(d2) * pc.d_nb2 + uint64_t(d3) * pc.d_nb3;
    }

    // Exact bit-preserving copy when types match (I32/F16/BF16)
    if (pc.src_type == 3u && pc.dst_type == 3u) {
        BufI32(pc.dst_va + d_off).v[0] = ConstBufI32(pc.src_va + s_off).v[0];
        return;
    }
    if ((pc.src_type == 1u && pc.dst_type == 1u) || (pc.src_type == 2u && pc.dst_type == 2u)) {
        BufU16(pc.dst_va + d_off).v[0] = ConstBufU16(pc.src_va + s_off).v[0];
        return;
    }

    float val = 0.0;
    if      (pc.src_type == 0u) val = ConstBufF32(pc.src_va + s_off).v[0];
    else if (pc.src_type == 1u) val = float(ConstBufF16(pc.src_va + s_off).v[0]);
    else if (pc.src_type == 2u) val = uintBitsToFloat(uint(ConstBufU16(pc.src_va + s_off).v[0]) << 16u);
    else                        val = float(ConstBufI32(pc.src_va + s_off).v[0]);

    if      (pc.dst_type == 0u) BufF32(pc.dst_va + d_off).v[0] = val;
    else if (pc.dst_type == 1u) BufF16(pc.dst_va + d_off).v[0] = float16_t(val);
    else if (pc.dst_type == 2u) {
        uint bits = floatBitsToUint(val);
        uint rbit = 0x7FFFu + ((bits >> 16u) & 1u);
        BufU16(pc.dst_va + d_off).v[0] = uint16_t((bits + rbit) >> 16u);
    } else {
        BufI32(pc.dst_va + d_off).v[0] = int(val);
    }
}
)GLSL";

struct cpy_cast_push {
    uint64_t src_va, dst_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t d_ne0, d_ne1, d_ne2, d_ne3;
    uint32_t s_nb0, s_nb1, s_nb2, s_nb3;
    uint32_t d_nb0, d_nb1, d_nb2, d_nb3;
    uint32_t src_type, dst_type, total, d_is_linear;
};
static_assert(sizeof(cpy_cast_push) <= AGX_MAX_PUSH_BYTES, "cpy_cast_push > 256B");

// ----------------------------------------------------------------------------
// 4. Generic Row-wise Norms & Reductions (RMS_NORM, NORM, L2_NORM, SUM_ROWS, MEAN, CUMSUM, ARGMAX)
// ----------------------------------------------------------------------------
static const char * k_glsl_row_reduce = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t d_va;
    uint64_t w_va; // optional 1D [ne0] weight for fused RMS_NORM * w
    uint     ne0, ne1, ne2, ne3;
    uint     nb01, nb02, nb03; // floats
    uint     nb1,  nb2,  nb3;  // floats
    uint     op_kind; // 0=RMS_NORM, 1=LAYER_NORM, 2=L2_NORM(exact 1/max(||x||,eps)), 3=SUM_ROWS, 4=MEAN, 5=CUMSUM, 6=ARGMAX, 7=ROW_SUM_NORM(x/(sum+eps)*scale)
    float    eps;
    float    scale;
    uint     nb00;    // element stride along dim 0 in floats (0 or 1 = contiguous)
} pc;

shared float s_red[8];
shared int   s_idx[8];

float wg_sum(float val, uint sg_id, uint lane_id) {
    float s = subgroupAdd(val);
    if (lane_id == 0u) s_red[sg_id] = s;
    barrier();
    if (sg_id == 0u) {
        float v = (lane_id < 8u) ? s_red[lane_id] : 0.0;
        float t = subgroupAdd(v);
        if (lane_id == 0u) s_red[0] = t;
    }
    barrier();
    float res = s_red[0];
    barrier();
    return res;
}

void main() {
    const uint row = gl_WorkGroupID.x;
    const uint n_rows = pc.ne1 * pc.ne2 * pc.ne3;
    if (row >= n_rows) return;

    const uint i1 = row % pc.ne1;
    const uint t2 = row / pc.ne1;
    const uint i2 = t2 % pc.ne2;
    const uint i3 = t2 / pc.ne2;

    const uint a_base = i1 * pc.nb01 + i2 * pc.nb02 + i3 * pc.nb03;
    const uint d_base = i1 * pc.nb1  + i2 * pc.nb2  + i3 * pc.nb3;

    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;
    const uint D       = pc.ne0;

    if (pc.op_kind == 0u) {
        // RMS_NORM (with optional fused 1D weight multiply & optional dim-0 stride for CONT(VIEW_3D) absorption)
        const uint s0 = (pc.nb00 > 1u) ? pc.nb00 : 1u;
        const bool v4_ok = (s0 == 1u) && ((D & 3u) == 0u) && (((a_base | d_base) & 3u) == 0u) &&
                           (((pc.a_va | pc.d_va | pc.w_va) & 15ul) == 0ul);
        if (v4_ok) {
            const uint D4 = D >> 2u;
            const uint a4 = a_base >> 2u;
            const uint d4 = d_base >> 2u;
            ConstBufVec4 ab = ConstBufVec4(pc.a_va);
            BufVec4      db = BufVec4(pc.d_va);
            if (D4 <= 1024u) {
                vec4 rx[4];
                float ss = 0.0;
                [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                    uint i = tid + k * 256u;
                    vec4 x = (i < D4) ? ab.v[a4 + i] : vec4(0.0);
                    rx[k] = x;
                    ss += dot(x, x);
                }
                float sc = inversesqrt(wg_sum(ss, sg_id, lane_id) / float(D) + pc.eps);
                if (pc.w_va != 0ul) {
                    ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint i = tid + k * 256u;
                        if (i < D4) db.v[d4 + i] = (rx[k] * sc) * wb.v[i];
                    }
                } else {
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint i = tid + k * 256u;
                        if (i < D4) db.v[d4 + i] = rx[k] * sc;
                    }
                }
                return;
            }
            float ss = 0.0;
            for (uint i = tid; i < D4; i += 256u) {
                vec4 x = ab.v[a4 + i];
                ss += dot(x, x);
            }
            float sc = inversesqrt(wg_sum(ss, sg_id, lane_id) / float(D) + pc.eps);
            if (pc.w_va != 0ul) {
                ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                for (uint i = tid; i < D4; i += 256u) {
                    db.v[d4 + i] = (ab.v[a4 + i] * sc) * wb.v[i];
                }
            } else {
                for (uint i = tid; i < D4; i += 256u) {
                    db.v[d4 + i] = ab.v[a4 + i] * sc;
                }
            }
            return;
        }
        float ss = 0.0;
        if (s0 == 1u) {
            for (uint i = tid; i < D; i += 256u) {
                float x = ConstBufF32(pc.a_va).v[a_base + i];
                ss += x * x;
            }
        } else {
            for (uint i = tid; i < D; i += 256u) {
                float x = ConstBufF32(pc.a_va).v[a_base + i * s0];
                ss += x * x;
            }
        }
        float sc = inversesqrt(wg_sum(ss, sg_id, lane_id) / float(D) + pc.eps);
        if (pc.w_va != 0ul) {
            if (s0 == 1u) {
                for (uint i = tid; i < D; i += 256u) {
                    BufF32(pc.d_va).v[d_base + i] = (ConstBufF32(pc.a_va).v[a_base + i] * sc) * ConstBufF32(pc.w_va).v[i];
                }
            } else {
                for (uint i = tid; i < D; i += 256u) {
                    BufF32(pc.d_va).v[d_base + i] = (ConstBufF32(pc.a_va).v[a_base + i * s0] * sc) * ConstBufF32(pc.w_va).v[i];
                }
            }
        } else {
            if (s0 == 1u) {
                for (uint i = tid; i < D; i += 256u) {
                    BufF32(pc.d_va).v[d_base + i] = ConstBufF32(pc.a_va).v[a_base + i] * sc;
                }
            } else {
                for (uint i = tid; i < D; i += 256u) {
                    BufF32(pc.d_va).v[d_base + i] = ConstBufF32(pc.a_va).v[a_base + i * s0] * sc;
                }
            }
        }
    } else if (pc.op_kind == 1u) {
        // LAYER_NORM
        float s = 0.0;
        for (uint i = tid; i < D; i += 256u) s += ConstBufF32(pc.a_va).v[a_base + i];
        float mean = wg_sum(s, sg_id, lane_id) / float(D);
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float d = ConstBufF32(pc.a_va).v[a_base + i] - mean;
            ss += d * d;
        }
        float sc = inversesqrt(wg_sum(ss, sg_id, lane_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) {
            BufF32(pc.d_va).v[d_base + i] = (ConstBufF32(pc.a_va).v[a_base + i] - mean) * sc;
        }
    } else if (pc.op_kind == 2u) {
        // Exact L2_NORM: x / max(||x||, eps) (no +eps bias when ||x|| == eps!)
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float x = ConstBufF32(pc.a_va).v[a_base + i];
            ss += x * x;
        }
        float sc = 1.0 / max(sqrt(wg_sum(ss, sg_id, lane_id)), pc.eps);
        for (uint i = tid; i < D; i += 256u) {
            BufF32(pc.d_va).v[d_base + i] = ConstBufF32(pc.a_va).v[a_base + i] * sc;
        }
    } else if (pc.op_kind == 3u || pc.op_kind == 4u) {
        // SUM_ROWS / MEAN
        float s = 0.0;
        for (uint i = tid; i < D; i += 256u) s += ConstBufF32(pc.a_va).v[a_base + i];
        float tot = wg_sum(s, sg_id, lane_id);
        if (tid == 0u) {
            BufF32(pc.d_va).v[d_base] = (pc.op_kind == 4u) ? (tot / float(D)) : tot;
        }
    } else if (pc.op_kind == 5u) {
        // CUMSUM (exact sequential in FP32 on thread 0 — D is small, e.g. 64 in DSpark)
        if (tid == 0u) {
            float acc = 0.0;
            for (uint i = 0u; i < D; ++i) {
                acc += ConstBufF32(pc.a_va).v[a_base + i];
                BufF32(pc.d_va).v[d_base + i] = acc;
            }
        }
    } else if (pc.op_kind == 6u) {
        // ARGMAX (lower index wins ties)
        float bv = uintBitsToFloat(0xFF800000u);
        int   bi = 0x7FFFFFFF;
        for (uint i = tid; i < D; i += 256u) {
            float v = ConstBufF32(pc.a_va).v[a_base + i];
            int  ii = int(i);
            if (v > bv || (v == bv && ii < bi)) { bv = v; bi = ii; }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = subgroupShuffleXor(bv, off);
            int   oi = subgroupShuffleXor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane_id == 0u) { s_red[sg_id] = bv; s_idx[sg_id] = bi; }
        barrier();
        if (sg_id == 0u) {
            float v = (lane_id < 8u) ? s_red[lane_id] : uintBitsToFloat(0xFF800000u);
            int   i = (lane_id < 8u) ? s_idx[lane_id] : 0x7FFFFFFF;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = subgroupShuffleXor(v, off);
                int   oi = subgroupShuffleXor(i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane_id == 0u) BufI32(pc.d_va).v[d_base] = i;
        }
    } else if (pc.op_kind == 7u) {
        // ROW_SUM_NORM: out[i] = a[i] * (scale / (sum(a) + eps))
        float s = 0.0;
        for (uint i = tid; i < D; i += 256u) s += ConstBufF32(pc.a_va).v[a_base + i];
        float inv = pc.scale / (wg_sum(s, sg_id, lane_id) + pc.eps);
        for (uint i = tid; i < D; i += 256u) {
            BufF32(pc.d_va).v[d_base + i] = ConstBufF32(pc.a_va).v[a_base + i] * inv;
        }
    }
}
)GLSL";

struct row_reduce_push {
    uint64_t a_va, d_va, w_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t nb01, nb02, nb03;
    uint32_t nb1, nb2, nb3;
    uint32_t op_kind;
    float    eps;
    float    scale;
    uint32_t nb00;
};
static_assert(sizeof(row_reduce_push) <= AGX_MAX_PUSH_BYTES, "row_reduce_push > 256B");

// ----------------------------------------------------------------------------
// 5. Generic Softmax (with optional F16/F32 mask, scale, ALiBi max_bias, sinks)
// ----------------------------------------------------------------------------
static const char * k_glsl_softmax = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t mask_va;
    uint64_t sinks_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3;
    uint     m_ne1, m_ne2, m_ne3;
    uint     mask_is_f16;
    float    scale;
    float    max_bias;
    float    m0, m1;
    uint     n_head_log2;
    uint     pad0;
} pc;

shared float s_red[8];

float wg_max(float val, uint sg, uint ln) {
    float m = subgroupMax(val);
    if (ln == 0u) s_red[sg] = m;
    barrier();
    if (sg == 0u) {
        float v = (ln < 8u) ? s_red[ln] : uintBitsToFloat(0xFF800000u);
        float t = subgroupMax(v);
        if (ln == 0u) s_red[0] = t;
    }
    barrier();
    float res = s_red[0];
    barrier();
    return res;
}

float wg_sum(float val, uint sg, uint ln) {
    float s = subgroupAdd(val);
    if (ln == 0u) s_red[sg] = s;
    barrier();
    if (sg == 0u) {
        float v = (ln < 8u) ? s_red[ln] : 0.0;
        float t = subgroupAdd(v);
        if (ln == 0u) s_red[0] = t;
    }
    barrier();
    float res = s_red[0];
    barrier();
    return res;
}

float load_mask(uint m_base, uint i) {
    if (pc.mask_va == 0ul) return 0.0;
    if (pc.mask_is_f16 != 0u) {
        return unpackHalf2x16(uint(ConstBufU16(pc.mask_va).v[m_base + i])).x;
    }
    return ConstBufF32(pc.mask_va).v[m_base + i];
}

void main() {
    const uint row = gl_WorkGroupID.x;
    const uint n_rows = pc.ne1 * pc.ne2 * pc.ne3;
    if (row >= n_rows) return;

    const uint i1 = row % pc.ne1;
    const uint t2 = row / pc.ne1;
    const uint i2 = t2 % pc.ne2;
    const uint i3 = t2 / pc.ne2;

    const uint base = row * pc.ne0;
    const uint m_base = ((i3 % pc.m_ne3) * pc.m_ne2 + (i2 % pc.m_ne2)) * pc.m_ne1 * pc.ne0 + (i1 % pc.m_ne1) * pc.ne0;

    float slope = 1.0;
    if (pc.max_bias > 0.0) {
        uint h = i2;
        float b = (h < pc.n_head_log2) ? pc.m0 : pc.m1;
        uint  e = (h < pc.n_head_log2) ? (h + 1u) : (2u * (h - pc.n_head_log2) + 1u);
        slope = pow(b, float(e));
    }

    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;

    float maxv = uintBitsToFloat(0xFF800000u);
    if (pc.sinks_va != 0ul) {
        maxv = ConstBufF32(pc.sinks_va).v[i2];
    }
    for (uint i = tid; i < pc.ne0; i += 256u) {
        float x = ConstBufF32(pc.src_va).v[base + i] * pc.scale + slope * load_mask(m_base, i);
        maxv = max(maxv, x);
    }
    maxv = wg_max(maxv, sg, ln);

    float sum_e = 0.0;
    for (uint i = tid; i < pc.ne0; i += 256u) {
        float x = ConstBufF32(pc.src_va).v[base + i] * pc.scale + slope * load_mask(m_base, i);
        float e = (x <= -1e30 || maxv <= -1e30) ? 0.0 : exp(x - maxv);
        BufF32(pc.dst_va).v[base + i] = e;
        sum_e += e;
    }
    sum_e = wg_sum(sum_e, sg, ln);
    if (pc.sinks_va != 0ul) {
        float sv = ConstBufF32(pc.sinks_va).v[i2];
        if (sv > -1e30 && maxv > -1e30) {
            sum_e += exp(sv - maxv);
        }
    }
    float inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
    for (uint i = tid; i < pc.ne0; i += 256u) {
        BufF32(pc.dst_va).v[base + i] *= inv_s;
    }
}
)GLSL";

struct softmax_push {
    uint64_t src_va, mask_va, sinks_va, dst_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t m_ne1, m_ne2, m_ne3, mask_is_f16;
    float    scale, max_bias, m0, m1;
    uint32_t n_head_log2, pad0;
};
static_assert(sizeof(softmax_push) <= AGX_MAX_PUSH_BYTES, "softmax_push > 256B");

// ----------------------------------------------------------------------------
// 6. Generic GET_ROWS / SET_ROWS / ADD_ID / CONCAT / PAD / REPEAT / SSM_CONV / ROPE / ARGSORT / TOP_K / GLU
// ----------------------------------------------------------------------------
static const char * k_glsl_get_rows = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ConstBufI8 { int8_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3;       // dst shape
    uint     s_nb1, s_nb2, s_nb3;      // bytes
    uint     i_nb0, i_nb1, i_nb2;      // bytes
    uint     d_nb1, d_nb2, d_nb3;      // bytes
    uint     wtype;                    // 0=F32, 1=F16, 2=BF16, 3=Q8_0_RAW, 4=Q8_0_8BLK, 5=I32
    uint     pad0;
} pc;

void main() {
    uint col = gl_GlobalInvocationID.x;
    uint r1  = gl_WorkGroupID.y;
    uint r23 = gl_WorkGroupID.z;
    if (col >= pc.ne0 || r1 >= pc.ne1 || r23 >= pc.ne2 * pc.ne3) return;

    uint i2 = r23 % pc.ne2;
    uint i3 = r23 / pc.ne2;

    uint64_t id_off = uint64_t(r1) * pc.i_nb0 + uint64_t(i2) * pc.i_nb1 + uint64_t(i3) * pc.i_nb2;
    int row_id = ConstBufI32(pc.ids_va + id_off).v[0];
    uint64_t s_row = pc.src_va + uint64_t(max(row_id, 0)) * pc.s_nb1 + uint64_t(i2) * pc.s_nb2 + uint64_t(i3) * pc.s_nb3;
    uint64_t d_row = pc.dst_va + uint64_t(r1) * pc.d_nb1 + uint64_t(i2) * pc.d_nb2 + uint64_t(i3) * pc.d_nb3;

    float v = 0.0;
    if      (pc.wtype == 0u) v = ConstBufF32(s_row).v[col];
    else if (pc.wtype == 1u) v = unpackHalf2x16(uint(ConstBufU16(s_row).v[col])).x;
    else if (pc.wtype == 2u) v = uintBitsToFloat(uint(ConstBufU16(s_row).v[col]) << 16u);
    else if (pc.wtype == 3u) {
        uint blk = col >> 5u, off = col & 31u;
        uint64_t bva = s_row + uint64_t(blk) * 34ul;
        v = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x * float(ConstBufI8(bva + 2ul).v[off]);
    } else if (pc.wtype == 4u) {
        uint ch = col >> 8u, rem = col & 255u, blk = rem >> 5u;
        uint64_t cva = s_row + uint64_t(ch) * 272ul;
        v = unpackHalf2x16(uint(ConstBufU16(cva).v[blk])).x * float(ConstBufI8(cva + 16ul).v[rem]);
    } else {
        BufF32(d_row).v[col] = intBitsToFloat(ConstBufI32(s_row).v[col]);
        return;
    }
    BufF32(d_row).v[col] = v;
}
)GLSL";

struct get_rows_push {
    uint64_t src_va, ids_va, dst_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t s_nb1, s_nb2, s_nb3;
    uint32_t i_nb0, i_nb1, i_nb2;
    uint32_t d_nb1, d_nb2, d_nb3;
    uint32_t wtype, pad0;
};
static_assert(sizeof(get_rows_push) <= AGX_MAX_PUSH_BYTES, "get_rows_push > 256B");

static const char * k_glsl_set_rows = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3; // src shape
    uint     s_nb1, s_nb2, s_nb3;
    uint     i_nb0, i_nb1, i_nb2;
    uint     i_ne1, i_ne2;
    uint     d_nb1, d_nb2, d_nb3;
    uint     dst_type;   // 0=F32, 1=F16, 2=Q8_0, 4=F32 vec4, 5=Batched 1..4-col F32 vec4
    uint     ids_is_i64; // 1=I64, 0=I32
    uint     n_batch_srcs;
    uint64_t src1_va;
    uint64_t src2_va;
    uint64_t src3_va;
    uint64_t dst1_va;
    uint64_t dst2_va;
    uint64_t dst3_va;
    uint     s1_nb1;
    uint     s2_nb1;
    uint     s3_nb1;
    uint     pad0;
} pc;

void main() {
    if (pc.dst_type == 5u) {
        uint col4  = gl_GlobalInvocationID.x;
        uint r1    = gl_WorkGroupID.y;
        uint ne0_4 = pc.ne0 >> 2u;
        if (col4 >= ne0_4 || r1 >= pc.ne1) return;
        uint64_t id_off = uint64_t(r1) * uint64_t(pc.i_nb0);
        int64_t dst_row = (pc.ids_is_i64 != 0u)
            ? ConstBufI64(pc.ids_va + id_off).v[0]
            : int64_t(ConstBufI32(pc.ids_va + id_off).v[0]);
        if (dst_row < 0l) return;
        uint64_t d_off = uint64_t(dst_row) * uint64_t(pc.d_nb1);
        BufVec4(pc.dst_va + d_off).v[col4] =
            ConstBufVec4(pc.src_va + uint64_t(r1) * uint64_t(pc.s_nb1)).v[col4];
        if (pc.n_batch_srcs > 1u) {
            BufVec4(pc.dst1_va + d_off).v[col4] =
                ConstBufVec4(pc.src1_va + uint64_t(r1) * uint64_t(pc.s1_nb1)).v[col4];
        }
        if (pc.n_batch_srcs > 2u) {
            BufVec4(pc.dst2_va + d_off).v[col4] =
                ConstBufVec4(pc.src2_va + uint64_t(r1) * uint64_t(pc.s2_nb1)).v[col4];
        }
        if (pc.n_batch_srcs > 3u) {
            BufVec4(pc.dst3_va + d_off).v[col4] =
                ConstBufVec4(pc.src3_va + uint64_t(r1) * uint64_t(pc.s3_nb1)).v[col4];
        }
        return;
    }

    if (pc.dst_type == 4u) {
        uint col4  = gl_GlobalInvocationID.x;
        uint r1    = gl_WorkGroupID.y;
        uint r23   = gl_WorkGroupID.z;
        uint ne0_4 = pc.ne0 >> 2u;
        if (col4 >= ne0_4 || r1 >= pc.ne1 || r23 >= pc.ne2 * pc.ne3) return;
        uint i2 = r23 % pc.ne2;
        uint i3 = r23 / pc.ne2;
        uint64_t id_off = uint64_t(r1) * pc.i_nb0 + uint64_t(i2 % pc.i_ne1) * pc.i_nb1 + uint64_t(i3 % pc.i_ne2) * pc.i_nb2;
        int64_t dst_row = (pc.ids_is_i64 != 0u)
            ? ConstBufI64(pc.ids_va + id_off).v[0]
            : int64_t(ConstBufI32(pc.ids_va + id_off).v[0]);
        if (dst_row < 0l) return;
        uint64_t s_row = pc.src_va + uint64_t(r1) * pc.s_nb1 + uint64_t(i2) * pc.s_nb2 + uint64_t(i3) * pc.s_nb3;
        uint64_t d_row = pc.dst_va + uint64_t(dst_row) * pc.d_nb1 + uint64_t(i2) * pc.d_nb2 + uint64_t(i3) * pc.d_nb3;
        BufVec4(d_row).v[col4] = ConstBufVec4(s_row).v[col4];
        return;
    }

    uint col = gl_GlobalInvocationID.x;
    uint r1  = gl_WorkGroupID.y;
    uint r23 = gl_WorkGroupID.z;
    if (col >= pc.ne0 || r1 >= pc.ne1 || r23 >= pc.ne2 * pc.ne3) return;

    uint i2 = r23 % pc.ne2;
    uint i3 = r23 / pc.ne2;
    uint64_t id_off = uint64_t(r1) * pc.i_nb0 + uint64_t(i2 % pc.i_ne1) * pc.i_nb1 + uint64_t(i3 % pc.i_ne2) * pc.i_nb2;
    int64_t dst_row = (pc.ids_is_i64 != 0u)
        ? ConstBufI64(pc.ids_va + id_off).v[0]
        : int64_t(ConstBufI32(pc.ids_va + id_off).v[0]);
    if (dst_row < 0l) return;

    uint64_t s_row = pc.src_va + uint64_t(r1) * pc.s_nb1 + uint64_t(i2) * pc.s_nb2 + uint64_t(i3) * pc.s_nb3;
    uint64_t d_row = pc.dst_va + uint64_t(dst_row) * pc.d_nb1 + uint64_t(i2) * pc.d_nb2 + uint64_t(i3) * pc.d_nb3;
    float val = ConstBufF32(s_row).v[col];
    if (pc.dst_type == 0u) {
        BufF32(d_row).v[col] = val;
    } else if (pc.dst_type == 1u) {
        BufF16(d_row).v[col] = float16_t(val);
    } else {
        // GGML_TYPE_Q8_0: 32-lane subgroup block quantization (ne0 % 32 == 0 => uniform per simdgroup)
        float amax = subgroupMax(abs(val));
        float d    = amax * (1.0 / 127.0);
        float id   = (d != 0.0) ? (1.0 / d) : 0.0;
        int   q    = clamp(int(round(val * id)), -127, 127);
        uint  blk  = col >> 5u;
        uint  lane = col & 31u;
        uint64_t bva = d_row + uint64_t(blk) * 34ul;
        if (lane == 0u) {
            BufF16(bva).v[0] = float16_t(d);
        }
        int q_hi = subgroupShuffleXor(q, 1u);
        if ((lane & 1u) == 0u) {
            BufU16(bva + 2ul).v[lane >> 1u] =
                uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
        }
    }
}
)GLSL";

struct set_rows_push {
    uint64_t src_va, ids_va, dst_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t s_nb1, s_nb2, s_nb3;
    uint32_t i_nb0, i_nb1, i_nb2;
    uint32_t i_ne1, i_ne2;
    uint32_t d_nb1, d_nb2, d_nb3;
    uint32_t dst_type, ids_is_i64, n_batch_srcs;
    uint64_t src1_va, src2_va, src3_va;
    uint64_t dst1_va, dst2_va, dst3_va;
    uint32_t s1_nb1, s2_nb1, s3_nb1, pad0;
};
static_assert(sizeof(set_rows_push) == 160u, "set_rows_push must match 160B GLSL layout");
static_assert(sizeof(set_rows_push) <= AGX_MAX_PUSH_BYTES, "set_rows_push > 256B");

static const char * k_glsl_concat_pad = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufUvec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t d_va;
    uint     ne0, ne1, ne2, ne3; // dst shape
    uint     a_ne0, a_ne1, a_ne2, a_ne3;
    uint     a_nb0, a_nb1, a_nb2, a_nb3; // in 32-bit words
    uint     b_nb0, b_nb1, b_nb2, b_nb3; // in 32-bit words
    uint     mode; // 0=CONCAT(dim=p0), 1=PAD, 2=REPEAT, 3=fast 3D uvec4 CONCAT dim=1 (0 divides!)
    uint     p0, p1, p2, p3;
    uint     total;
} pc;

void main() {
    if (pc.mode == 3u) {
        const uint i0_4  = gl_GlobalInvocationID.x;
        const uint ne0_4 = pc.ne0 >> 2u;
        const uint i1    = gl_WorkGroupID.y;
        const uint i2    = gl_WorkGroupID.z;
        if (i0_4 >= ne0_4 || i1 >= pc.ne1 || i2 >= pc.ne2) return;
        const uint d_off4 = (i2 * pc.ne1 + i1) * ne0_4 + i0_4;
        if (i1 < pc.a_ne1) {
            BufUvec4(pc.d_va).v[d_off4] = ConstBufUvec4(pc.a_va).v[(i2 * pc.a_ne1 + i1) * ne0_4 + i0_4];
        } else {
            const uint b_ne1 = pc.ne1 - pc.a_ne1;
            BufUvec4(pc.d_va).v[d_off4] = ConstBufUvec4(pc.b_va).v[(i2 * b_ne1 + (i1 - pc.a_ne1)) * ne0_4 + i0_4];
        }
        return;
    }

    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.total) return;

    uint i0 = idx % pc.ne0;
    uint t1 = idx / pc.ne0;
    uint i1 = t1 % pc.ne1;
    uint t2 = t1 / pc.ne1;
    uint i2 = t2 % pc.ne2;
    uint i3 = t2 / pc.ne2;

    if (pc.mode == 0u) {
        // CONCAT along dim pc.p0
        uint c[4] = uint[4](i0, i1, i2, i3);
        uint an[4] = uint[4](pc.a_ne0, pc.a_ne1, pc.a_ne2, pc.a_ne3);
        if (c[pc.p0] < an[pc.p0]) {
            uint off = c[0] * pc.a_nb0 + c[1] * pc.a_nb1 + c[2] * pc.a_nb2 + c[3] * pc.a_nb3;
            BufU32(pc.d_va).v[idx] = ConstBufU32(pc.a_va).v[off];
        } else {
            c[pc.p0] -= an[pc.p0];
            uint off = c[0] * pc.b_nb0 + c[1] * pc.b_nb1 + c[2] * pc.b_nb2 + c[3] * pc.b_nb3;
            BufU32(pc.d_va).v[idx] = ConstBufU32(pc.b_va).v[off];
        }
    } else if (pc.mode == 1u) {
        // PAD with left-pad (p0,p1,p2,p3)
        if (i0 >= pc.p0 && i0 < pc.p0 + pc.a_ne0 &&
            i1 >= pc.p1 && i1 < pc.p1 + pc.a_ne1 &&
            i2 >= pc.p2 && i2 < pc.p2 + pc.a_ne2 &&
            i3 >= pc.p3 && i3 < pc.p3 + pc.a_ne3) {
            uint off = (i0 - pc.p0) * pc.a_nb0 + (i1 - pc.p1) * pc.a_nb1 +
                       (i2 - pc.p2) * pc.a_nb2 + (i3 - pc.p3) * pc.a_nb3;
            BufU32(pc.d_va).v[idx] = ConstBufU32(pc.a_va).v[off];
        } else {
            BufU32(pc.d_va).v[idx] = 0u;
        }
    } else {
        // REPEAT
        uint off = (i0 % pc.a_ne0) * pc.a_nb0 + (i1 % pc.a_ne1) * pc.a_nb1 +
                   (i2 % pc.a_ne2) * pc.a_nb2 + (i3 % pc.a_ne3) * pc.a_nb3;
        BufU32(pc.d_va).v[idx] = ConstBufU32(pc.a_va).v[off];
    }
}
)GLSL";

struct concat_pad_push {
    uint64_t a_va, b_va, d_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t a_ne0, a_ne1, a_ne2, a_ne3;
    uint32_t a_nb0, a_nb1, a_nb2, a_nb3;
    uint32_t b_nb0, b_nb1, b_nb2, b_nb3;
    uint32_t mode, p0, p1, p2, p3, total;
};
static_assert(sizeof(concat_pad_push) <= AGX_MAX_PUSH_BYTES, "concat_pad_push > 256B");

static const char * k_glsl_ssm_conv = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src0_va;
    uint64_t src1_va;
    uint64_t dst_va;
    uint64_t res_va;     // optional residual tensor for fused (res + conv) * res_scale + res_bias
    uint     nb01, nb02; // floats
    uint     nb11;       // floats
    uint     d_nb1, d_nb2; // floats
    uint     nc, nr, n_t, n_s;
    float    res_scale;
    float    res_bias;
} pc;

void main() {
    uint i1 = gl_GlobalInvocationID.x;
    uint i2 = gl_GlobalInvocationID.y;
    uint i3 = gl_WorkGroupID.z;
    if (i1 >= pc.nr || i2 >= pc.n_t || i3 >= pc.n_s) return;

    uint s0 = i3 * pc.nb02 + i1 * pc.nb01 + i2;
    uint s1 = i1 * pc.nb11;
    float sum = 0.0;
    for (uint i0 = 0u; i0 < pc.nc; ++i0) {
        sum += ConstBufF32(pc.src0_va).v[s0 + i0] * ConstBufF32(pc.src1_va).v[s1 + i0];
    }
    uint d_idx = i3 * pc.d_nb2 + i2 * pc.d_nb1 + i1;
    if (pc.res_va != 0ul) {
        sum = (ConstBufF32(pc.res_va).v[d_idx] + sum) * pc.res_scale + pc.res_bias;
    }
    BufF32(pc.dst_va).v[d_idx] = sum;
}
)GLSL";

struct ssm_conv_push {
    uint64_t src0_va, src1_va, dst_va, res_va;
    uint32_t nb01, nb02, nb11, d_nb1, d_nb2;
    uint32_t nc, nr, n_t, n_s;
    float    res_scale, res_bias;
};
static_assert(sizeof(ssm_conv_push) <= AGX_MAX_PUSH_BYTES, "ssm_conv_push > 256B");

static const char * k_glsl_rope = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t pos_va;
    uint64_t freq_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3;
    uint     s_nb1, s_nb2, s_nb3; // floats
    uint     d_nb1, d_nb2, d_nb3; // floats
    uint     n_dims;
    uint     mode; // bit 1 = NEOX
    float    theta_scale;
    float    freq_scale;
    float    attn_factor;
    uint     pad0;
} pc;

void main() {
    uint pair = gl_GlobalInvocationID.x;
    uint h    = gl_WorkGroupID.y;
    uint t3   = gl_WorkGroupID.z;
    uint half_d = pc.ne0 >> 1u;
    if (pair >= half_d || h >= pc.ne1 || t3 >= pc.ne2 * pc.ne3) return;

    uint i2 = t3 % pc.ne2;
    uint i3 = t3 / pc.ne2;
    uint s_base = h * pc.s_nb1 + i2 * pc.s_nb2 + i3 * pc.s_nb3;
    uint d_base = h * pc.d_nb1 + i2 * pc.d_nb2 + i3 * pc.d_nb3;

    bool is_neox = (pc.mode & 2u) != 0u;
    uint i0 = is_neox ? pair : (2u * pair);
    uint i1 = is_neox ? (pair + (pc.n_dims >> 1u)) : (2u * pair + 1u);

    if (pair * 2u >= pc.n_dims) {
        if (is_neox) {
            uint k0 = pair * 2u;
            BufF32(pc.dst_va).v[d_base + k0]      = ConstBufF32(pc.src_va).v[s_base + k0];
            BufF32(pc.dst_va).v[d_base + k0 + 1u] = ConstBufF32(pc.src_va).v[s_base + k0 + 1u];
        } else {
            BufF32(pc.dst_va).v[d_base + i0] = ConstBufF32(pc.src_va).v[s_base + i0];
            BufF32(pc.dst_va).v[d_base + i1] = ConstBufF32(pc.src_va).v[s_base + i1];
        }
        return;
    }

    float pos   = float(ConstBufI32(pc.pos_va).v[i2]);
    float freq  = pow(pc.theta_scale, float(pair)) * pc.freq_scale;
    if (pc.freq_va != 0ul) {
        freq /= ConstBufF32(pc.freq_va).v[pair];
    }
    float theta = pos * freq;
    float ct    = cos(theta) * pc.attn_factor;
    float st    = sin(theta) * pc.attn_factor;

    float x0 = ConstBufF32(pc.src_va).v[s_base + i0];
    float x1 = ConstBufF32(pc.src_va).v[s_base + i1];
    BufF32(pc.dst_va).v[d_base + i0] = x0 * ct - x1 * st;
    BufF32(pc.dst_va).v[d_base + i1] = x0 * st + x1 * ct;
}
)GLSL";

struct rope_push {
    uint64_t src_va, pos_va, freq_va, dst_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t s_nb1, s_nb2, s_nb3;
    uint32_t d_nb1, d_nb2, d_nb3;
    uint32_t n_dims, mode;
    float    theta_scale, freq_scale, attn_factor;
    uint32_t pad0;
};
static_assert(sizeof(rope_push) <= AGX_MAX_PUSH_BYTES, "rope_push > 256B");

static const char * k_glsl_topk_argsort = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     ne0;      // row length
    uint     k_out;    // top-k count (<= 256)
    uint     n_rows;
    uint     desc;     // 1 = descending, 0 = ascending
} pc;

shared float s_val[512];
shared int   s_idx[512];
shared float s_red_v[8];
shared int   s_red_i[8];
shared uint  s_cnt;

bool comes_before(float va, int ia, float vb, int ib, bool is_desc) {
    return is_desc ? (va > vb || (va == vb && ia < ib))
                   : (va < vb || (va == vb && ia < ib));
}

// Parallel in-SRAM bitonic sort of s_val[0..n-1] / s_idx[0..n-1] (n = power-of-2 <= 512).
void bitonic_sort_sram(uint n, uint tid, bool is_desc) {
    const uint half_n = n >> 1u;
    for (uint k = 2u; k <= n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < half_n) {
                uint low_mask = j - 1u;
                uint lo = ((tid & ~low_mask) << 1u) | (tid & low_mask);
                uint hi = lo | j;
                bool asc_dir = ((lo & k) == 0u);
                float va = s_val[lo];
                int   ia = s_idx[lo];
                float vb = s_val[hi];
                int   ib = s_idx[hi];
                bool a_before_b = comes_before(va, ia, vb, ib, is_desc);
                bool need_swap  = asc_dir ? (!a_before_b) : a_before_b;
                if (need_swap) {
                    s_val[lo] = vb; s_idx[lo] = ib;
                    s_val[hi] = va; s_idx[hi] = ia;
                }
            }
            barrier();
        }
    }
}

void main() {
    const uint row = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    if (row >= pc.n_rows || pc.k_out == 0u || pc.ne0 == 0u) return;

    const uint s_base   = row * pc.ne0;
    const uint d_base   = row * pc.k_out;
    const uint K        = pc.k_out;
    const bool is_desc  = (pc.desc != 0u);
    const float sentinel = is_desc ? uintBitsToFloat(0xFF800000u) : uintBitsToFloat(0x7F800000u);

    // Fast Path A: ne0 <= 512 (covers Inkling 2 Mini 128-expert router & ARGSORT)
    // 1 global read pass + 7-stage parallel bitonic sort in SRAM (~1.5 us vs 2,700 us!)
    if (pc.ne0 <= 512u) {
        uint n_pad = 1u;
        while (n_pad < pc.ne0) n_pad <<= 1u;
        if (tid < n_pad) {
            s_val[tid] = (tid < pc.ne0) ? ConstBufF32(pc.src_va).v[s_base + tid] : sentinel;
            s_idx[tid] = (tid < pc.ne0) ? int(tid) : 0x7FFFFFFF;
        }
        if (tid + 256u < n_pad) {
            uint i2 = tid + 256u;
            s_val[i2] = (i2 < pc.ne0) ? ConstBufF32(pc.src_va).v[s_base + i2] : sentinel;
            s_idx[i2] = (i2 < pc.ne0) ? int(i2) : 0x7FFFFFFF;
        }
        barrier();

        bitonic_sort_sram(n_pad, tid, is_desc);

        if (tid < K) {
            BufI32(pc.dst_va).v[d_base + tid] = s_idx[tid];
        }
        if (tid + 256u < K) {
            BufI32(pc.dst_va).v[d_base + tid + 256u] = s_idx[tid + 256u];
        }
        return;
    }

    // Fast Path B: ne0 > 512, k_out <= 256 (e.g. DSpark TOP_K on 200,058 logits)
    // Pass 1: per-thread local best -> sort 256 distinct winners -> guaranteed threshold `thresh`.
    float local_best = sentinel;
    int   local_bi   = 0x7FFFFFFF;
    for (uint i = tid; i < pc.ne0; i += 256u) {
        float v = ConstBufF32(pc.src_va).v[s_base + i];
        if (comes_before(v, int(i), local_best, local_bi, is_desc)) {
            local_best = v;
            local_bi   = int(i);
        }
    }
    s_val[tid] = local_best;
    s_idx[tid] = local_bi;
    if (tid == 0u) s_cnt = 0u;
    barrier();

    bitonic_sort_sram(256u, tid, is_desc);
    float thresh = s_val[min(K - 1u, 255u)];
    barrier();

    // Pass 2: collect all elements passing `thresh` into s_val[0..511]
    for (uint i = tid; i < pc.ne0; i += 256u) {
        float v = ConstBufF32(pc.src_va).v[s_base + i];
        bool pass = is_desc ? (v >= thresh) : (v <= thresh);
        if (pass) {
            uint slot = atomicAdd(s_cnt, 1u);
            if (slot < 512u) {
                s_val[slot] = v;
                s_idx[slot] = int(i);
            }
        }
    }
    barrier();

    uint total_cands = s_cnt;
    if (total_cands <= 512u) {
        if (tid >= total_cands) {
            s_val[tid] = sentinel;
            s_idx[tid] = 0x7FFFFFFF;
        }
        if (tid + 256u >= total_cands) {
            s_val[tid + 256u] = sentinel;
            s_idx[tid + 256u] = 0x7FFFFFFF;
        }
        barrier();

        bitonic_sort_sram(512u, tid, is_desc);
        if (tid < K) {
            BufI32(pc.dst_va).v[d_base + tid] = s_idx[tid];
        }
        return;
    }

    // Extreme-tie fallback (>512 elements tied at `thresh`):
    // Exact O(K * N / 256) monotonic (last_v, last_i) selection with zero s_picked[] scan.
    const uint sg = tid >> 5u;
    const uint ln = tid & 31u;
    float last_v  = is_desc ? uintBitsToFloat(0x7F800000u) : uintBitsToFloat(0xFF800000u);
    int   last_i  = -1;

    for (uint k = 0u; k < K; ++k) {
        float bv = sentinel;
        int   bi = 0x7FFFFFFF;
        for (uint i = tid; i < pc.ne0; i += 256u) {
            int   ii = int(i);
            float v  = ConstBufF32(pc.src_va).v[s_base + i];
            if (k > 0u) {
                bool already = is_desc ? (v > last_v || (v == last_v && ii <= last_i))
                                       : (v < last_v || (v == last_v && ii <= last_i));
                if (already) continue;
            }
            if (comes_before(v, ii, bv, bi, is_desc)) {
                bv = v;
                bi = ii;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = subgroupShuffleXor(bv, off);
            int   oi = subgroupShuffleXor(bi, off);
            if (comes_before(ov, oi, bv, bi, is_desc)) { bv = ov; bi = oi; }
        }
        if (ln == 0u) { s_red_v[sg] = bv; s_red_i[sg] = bi; }
        barrier();
        if (sg == 0u) {
            float v = (ln < 8u) ? s_red_v[ln] : sentinel;
            int   i = (ln < 8u) ? s_red_i[ln] : 0x7FFFFFFF;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = subgroupShuffleXor(v, off);
                int   oi = subgroupShuffleXor(i, off);
                if (comes_before(ov, oi, v, i, is_desc)) { v = ov; i = oi; }
            }
            if (ln == 0u) {
                s_red_v[0] = v;
                s_red_i[0] = i;
                BufI32(pc.dst_va).v[d_base + k] = i;
            }
        }
        barrier();
        last_v = s_red_v[0];
        last_i = s_red_i[0];
        barrier();
    }
}
)GLSL";

struct topk_argsort_push {
    uint64_t src_va, dst_va;
    uint32_t ne0, k_out, n_rows, desc;
};
static_assert(sizeof(topk_argsort_push) <= AGX_MAX_PUSH_BYTES, "topk_argsort_push > 256B");

static const char * k_glsl_glu = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t g_va;
    uint64_t u_va;
    uint64_t d_va;
    uint     ne0, n_rows;
    uint     g_nb1, u_nb1, d_nb1; // floats
    uint     glu_op; // 0=REGLU, 1=GEGLU, 2=SWIGLU, 3=SWIGLU_OAI, 6=SWIGLU_CLAMP
    uint     swapped;
    float    alpha, limit;
} pc;

void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    if (col >= pc.ne0 || row >= pc.n_rows) return;

    float g = ConstBufF32(pc.g_va).v[row * pc.g_nb1 + col];
    float u = ConstBufF32(pc.u_va).v[row * pc.u_nb1 + col];
    if (pc.swapped != 0u) { float tmp = g; g = u; u = tmp; }

    float r = 0.0;
    if (pc.glu_op == 0u) {
        r = max(g, 0.0) * u;
    } else if (pc.glu_op == 1u) {
        float act = 0.5 * g * (1.0 + tanh(0.7978845608028654 * g * (1.0 + 0.044715 * g * g)));
        r = act * u;
    } else if (pc.glu_op == 2u) {
        r = (g / (1.0 + exp(-g))) * u;
    } else if (pc.glu_op == 3u) {
        float cg = min(g, pc.limit);
        float cu = clamp(u, -pc.limit, pc.limit);
        r = (cg / (1.0 + exp(-pc.alpha * cg))) * (cu + 1.0);
    } else if (pc.glu_op == 99u) {
        // Inkling 2 SiTU: beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u)
        float act = (pc.alpha * tanh(g / pc.alpha)) * (1.0 / (1.0 + exp(-g)));
        float lin = (pc.limit > 0.0) ? (pc.limit * tanh(u / pc.limit)) : u;
        r = act * lin;
    } else {
        float cg = min(g, pc.limit);
        float cu = clamp(u, -pc.limit, pc.limit);
        r = (cg / (1.0 + exp(-cg))) * cu;
    }
    BufF32(pc.d_va).v[row * pc.d_nb1 + col] = r;
}
)GLSL";

struct glu_push {
    uint64_t g_va, u_va, d_va;
    uint32_t ne0, n_rows, g_nb1, u_nb1, d_nb1;
    uint32_t glu_op, swapped;
    float    alpha, limit;
};
static_assert(sizeof(glu_push) <= AGX_MAX_PUSH_BYTES, "glu_push > 256B");

static const char * k_glsl_add_id = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t ids_va;
    uint64_t d_va;
    uint     ne0, ne1, ne2;
    uint     a_nb1, a_nb2; // floats
    uint     b_nb1;        // floats
    uint     i_nb1;        // ints
    uint     d_nb1, d_nb2; // floats
} pc;

void main() {
    uint i0 = gl_GlobalInvocationID.x;
    uint i1 = gl_WorkGroupID.y;
    uint i2 = gl_WorkGroupID.z;
    if (i0 >= pc.ne0 || i1 >= pc.ne1 || i2 >= pc.ne2) return;

    int eid = ConstBufI32(pc.ids_va).v[i2 * pc.i_nb1 + i1];
    float a = ConstBufF32(pc.a_va).v[i2 * pc.a_nb2 + i1 * pc.a_nb1 + i0];
    float b = (eid < 0) ? 0.0 : ConstBufF32(pc.b_va).v[uint(eid) * pc.b_nb1 + i0];
    BufF32(pc.d_va).v[i2 * pc.d_nb2 + i1 * pc.d_nb1 + i0] = a + b;
}
)GLSL";

struct add_id_push {
    uint64_t a_va, b_va, ids_va, d_va;
    uint32_t ne0, ne1, ne2;
    uint32_t a_nb1, a_nb2, b_nb1, i_nb1, d_nb1, d_nb2;
};
static_assert(sizeof(add_id_push) <= AGX_MAX_PUSH_BYTES, "add_id_push > 256B");

// Fused Inkling 2 controller residual mix + optional trailing weighted RMSNorm (B < 16 fastpath):
//   y[i] = (cur[i] - tanh(forget[i]) * cur[i]) + tanh(gain[i]) * msg[i]
//   if norm_w_va != 0: out[i] = (y[i] * rsqrt(mean(y^2) + eps)) * norm_w[i]
static const char * k_glsl_ctrl_mix = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifndef CTRL_MIX_MODE
#define CTRL_MIX_MODE 0
#endif

#if CTRL_MIX_MODE == 0
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
#else
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
#endif

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t cur_va;
    uint64_t msg_va;
    uint64_t forget_va;
    uint64_t gain_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint     n_embd;
    uint     n_tokens;
    float    eps_norm;
    uint     mode;    // 0=full(cur-tanh(f)*cur+tanh(g)*msg), 1=forget_only(cur-tanh(f)*cur), 2=gain_only(cur+tanh(g)*msg)
    uint     cur_nb0; // floats (1 = contiguous, Q = strided CONT(VIEW_3D) absorption)
    uint     cur_nb1; // floats (n_embd = contiguous, Q*n_embd = strided)
    uint     msg_nb0; // floats
    uint     msg_nb1; // floats
} pc;

#if CTRL_MIX_MODE == 0
shared float s_red[16];

float wg_sum(float val, uint sg, uint ln) {
    float s = subgroupAdd(val);
    if (ln == 0u) s_red[sg] = s;
    barrier();
    if (sg == 0u) {
        float v = (ln < 16u) ? s_red[ln] : 0.0;
        float t = subgroupAdd(v);
        if (ln == 0u) s_red[0] = t;
    }
    barrier();
    return s_red[0];
}

void main() {
    const uint tok = gl_WorkGroupID.x;
    if (tok >= pc.n_tokens) return;

    const uint tid    = gl_LocalInvocationID.x;
    const uint sg     = tid >> 5u;
    const uint ln     = tid & 31u;
    const uint D      = pc.n_embd;
    const uint D4     = D >> 2u;
    const uint b4     = (tok * D) >> 2u;
    const uint c_nb1  = (pc.cur_nb1 > 0u) ? pc.cur_nb1 : D;
    const uint m_nb1  = (pc.msg_nb1 > 0u) ? pc.msg_nb1 : D;
    const uint c4     = (tok * c_nb1) >> 2u;
    const uint m4     = (tok * m_nb1) >> 2u;

    ConstBufVec4 cb  = ConstBufVec4(pc.cur_va);
    ConstBufVec4 mb  = ConstBufVec4(pc.msg_va);
    ConstBufVec4 gb  = ConstBufVec4(pc.gain_va);
    ConstBufVec4 fb  = ConstBufVec4(pc.forget_va);
    ConstBufVec4 nwb = ConstBufVec4(pc.norm_w_va);
    BufVec4      ob  = BufVec4(pc.out_va);

    if (D4 <= 1024u) {
        vec4 ry[2];
        float ss = 0.0;
        [[unroll]] for (uint k = 0u; k < 2u; ++k) {
            uint i = tid + k * 512u;
            vec4 y = vec4(0.0);
            if (i < D4) {
                vec4 c = cb.v[c4 + i];
                vec4 m = mb.v[m4 + i];
                vec4 g = tanh(gb.v[b4 + i]);
                y = (pc.mode == 2u) ? (c + g * m) : ((c - tanh(fb.v[b4 + i]) * c) + g * m);
            }
            ry[k] = y;
            ss += dot(y, y);
        }
        float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps_norm);
        [[unroll]] for (uint k = 0u; k < 2u; ++k) {
            uint i = tid + k * 512u;
            if (i < D4) ob.v[b4 + i] = (ry[k] * sc) * nwb.v[i];
        }
        return;
    }

    float ss = 0.0;
    for (uint i = tid; i < D4; i += 512u) {
        vec4 c = cb.v[c4 + i];
        vec4 m = mb.v[m4 + i];
        vec4 g = tanh(gb.v[b4 + i]);
        vec4 y = (pc.mode == 2u) ? (c + g * m) : ((c - tanh(fb.v[b4 + i]) * c) + g * m);
        ob.v[b4 + i] = y;
        ss += dot(y, y);
    }
    float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps_norm);
    for (uint i = tid; i < D4; i += 512u) {
        ob.v[b4 + i] = (ob.v[b4 + i] * sc) * nwb.v[i];
    }
}
#else
shared float s_red[8];

float wg_sum(float val, uint sg, uint ln) {
    float s = subgroupAdd(val);
    if (ln == 0u) s_red[sg] = s;
    barrier();
    if (sg == 0u) {
        float v = (ln < 8u) ? s_red[ln] : 0.0;
        float t = subgroupAdd(v);
        if (ln == 0u) s_red[0] = t;
    }
    barrier();
    return s_red[0];
}

void main() {
    const uint tok = gl_WorkGroupID.x;
    if (tok >= pc.n_tokens) return;

    const uint tid  = gl_LocalInvocationID.x;
    const uint sg   = tid >> 5u;
    const uint ln   = tid & 31u;
    const uint D    = pc.n_embd;
    const uint base = tok * D;
    const uint c_nb0 = (pc.cur_nb0 > 0u) ? pc.cur_nb0 : 1u;
    const uint c_nb1 = (pc.cur_nb1 > 0u) ? pc.cur_nb1 : D;
    const uint m_nb0 = (pc.msg_nb0 > 0u) ? pc.msg_nb0 : 1u;
    const uint m_nb1 = (pc.msg_nb1 > 0u) ? pc.msg_nb1 : D;
    const uint c_base = tok * c_nb1;
    const uint m_base = tok * m_nb1;

    const bool v4_c = (c_nb0 == 1u) && ((c_base & 3u) == 0u) && ((pc.cur_va & 15ul) == 0ul);
    const bool v4_m = (m_nb0 == 1u) && ((m_base & 3u) == 0u) && ((pc.msg_va & 15ul) == 0ul);
    const bool v4_base = ((D & 3u) == 0u) && ((base & 3u) == 0u) &&
                         (((pc.out_va | pc.forget_va | pc.gain_va | pc.norm_w_va) & 15ul) == 0ul);

    if (pc.mode == 1u) {
        if (v4_base && v4_c) {
            const uint D4 = D >> 2u;
            const uint b4 = base >> 2u;
            const uint c4 = c_base >> 2u;
            ConstBufVec4 cb = ConstBufVec4(pc.cur_va);
            ConstBufVec4 fb = ConstBufVec4(pc.forget_va);
            BufVec4      ob = BufVec4(pc.out_va);
            for (uint i = tid; i < D4; i += 256u) {
                vec4 c = cb.v[c4 + i];
                vec4 f = tanh(fb.v[b4 + i]);
                ob.v[b4 + i] = c - f * c;
            }
            return;
        }
        for (uint i = tid; i < D; i += 256u) {
            float c = ConstBufF32(pc.cur_va).v[c_base + i * c_nb0];
            float f = tanh(ConstBufF32(pc.forget_va).v[base + i]);
            BufF32(pc.out_va).v[base + i] = c - f * c;
        }
        return;
    }

    if (pc.norm_w_va == 0ul) {
        if (v4_base && v4_c && v4_m) {
            const uint D4 = D >> 2u;
            const uint b4 = base >> 2u;
            const uint c4 = c_base >> 2u;
            const uint m4 = m_base >> 2u;
            ConstBufVec4 cb = ConstBufVec4(pc.cur_va);
            ConstBufVec4 mb = ConstBufVec4(pc.msg_va);
            ConstBufVec4 gb = ConstBufVec4(pc.gain_va);
            ConstBufVec4 fb = ConstBufVec4(pc.forget_va);
            BufVec4      ob = BufVec4(pc.out_va);
            for (uint i = tid; i < D4; i += 256u) {
                vec4 c = cb.v[c4 + i];
                vec4 m = mb.v[m4 + i];
                vec4 g = tanh(gb.v[b4 + i]);
                vec4 y = (pc.mode == 2u) ? (c + g * m) : ((c - tanh(fb.v[b4 + i]) * c) + g * m);
                ob.v[b4 + i] = y;
            }
            return;
        }
        for (uint i = tid; i < D; i += 256u) {
            float c = ConstBufF32(pc.cur_va).v[c_base + i * c_nb0];
            float m = ConstBufF32(pc.msg_va).v[m_base + i * m_nb0];
            float g = tanh(ConstBufF32(pc.gain_va).v[base + i]);
            float y = (pc.mode == 2u)
                ? (c + g * m)
                : ((c - tanh(ConstBufF32(pc.forget_va).v[base + i]) * c) + g * m);
            BufF32(pc.out_va).v[base + i] = y;
        }
        return;
    }

    ConstBufF32 cbf  = ConstBufF32(pc.cur_va);
    ConstBufF32 mbf  = ConstBufF32(pc.msg_va);
    ConstBufF32 gbf  = ConstBufF32(pc.gain_va);
    ConstBufF32 fbf  = ConstBufF32(pc.forget_va);
    ConstBufF32 nwbf = ConstBufF32(pc.norm_w_va);
    BufF32      obf  = BufF32(pc.out_va);
    float ss = 0.0;
    for (uint i = tid; i < D; i += 256u) {
        float c = cbf.v[c_base + i * c_nb0];
        float m = mbf.v[m_base + i * m_nb0];
        float g = tanh(gbf.v[base + i]);
        float y = (pc.mode == 2u) ? (c + g * m) : ((c - tanh(fbf.v[base + i]) * c) + g * m);
        obf.v[base + i] = y;
        ss += y * y;
    }
    float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps_norm);
    for (uint i = tid; i < D; i += 256u) {
        obf.v[base + i] = (obf.v[base + i] * sc) * nwbf.v[i];
    }
}
#endif
)GLSL";

struct ctrl_mix_push {
    uint64_t cur_va, msg_va, forget_va, gain_va, norm_w_va, out_va;
    uint32_t n_embd, n_tokens;
    float    eps_norm;
    uint32_t mode;
    uint32_t cur_nb0, cur_nb1, msg_nb0, msg_nb1;
};
static_assert(sizeof(ctrl_mix_push) <= AGX_MAX_PUSH_BYTES, "ctrl_mix_push > 256B");

// Fused CONCAT(cur, msg, dim=1) + per-row RMS_NORM(eps) for control() MMA pipeline.
// Supports strided CONT(VIEW_3D) absorption on cur and msg + vec4 contiguous fastpath.
// Grid: (2, n_tokens, 1), Local: (256, 1, 1).
static const char * k_glsl_ctrl_norm_cat = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t cur_va;
    uint64_t msg_va;
    uint64_t dst_va;
    uint     n_embd;
    uint     n_tokens;
    float    eps;
    uint     cur_nb0;
    uint     cur_nb1;
    uint     msg_nb0;
    uint     msg_nb1;
} pc;

shared float s_red[8];

float wg_sum(float val, uint sg, uint ln) {
    float s = subgroupAdd(val);
    if (ln == 0u) s_red[sg] = s;
    barrier();
    if (sg == 0u) {
        float v = (ln < 8u) ? s_red[ln] : 0.0;
        float t = subgroupAdd(v);
        if (ln == 0u) s_red[0] = t;
    }
    barrier();
    float res = s_red[0];
    barrier();
    return res;
}

void main() {
    const uint row_id = gl_WorkGroupID.x; // 0 = cur, 1 = msg
    const uint tok    = gl_WorkGroupID.y;
    if (row_id >= 2u || tok >= pc.n_tokens) return;

    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint D   = pc.n_embd;
    const uint64_t src_va = (row_id == 0u) ? pc.cur_va : pc.msg_va;
    const uint raw_nb0 = (row_id == 0u) ? pc.cur_nb0 : pc.msg_nb0;
    const uint raw_nb1 = (row_id == 0u) ? pc.cur_nb1 : pc.msg_nb1;
    const uint s_nb0   = (raw_nb0 > 0u) ? raw_nb0 : 1u;
    const uint s_nb1   = (raw_nb1 > 0u) ? raw_nb1 : D;
    const uint s_base  = tok * s_nb1;
    const uint d_base  = (tok * 2u + row_id) * D;

    if (s_nb0 == 1u && ((D & 3u) == 0u) && (((s_base | d_base) & 3u) == 0u) &&
        (((src_va | pc.dst_va) & 15ul) == 0ul)) {
        const uint D4 = D >> 2u;
        const uint s4 = s_base >> 2u;
        const uint d4 = d_base >> 2u;
        ConstBufVec4 sb = ConstBufVec4(src_va);
        BufVec4      db = BufVec4(pc.dst_va);
        if (D4 <= 1024u) {
            vec4 rx[4];
            float ss = 0.0;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint i = tid + k * 256u;
                vec4 x = (i < D4) ? sb.v[s4 + i] : vec4(0.0);
                rx[k] = x;
                ss += dot(x, x);
            }
            float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint i = tid + k * 256u;
                if (i < D4) db.v[d4 + i] = rx[k] * sc;
            }
            return;
        }
        float ss = 0.0;
        for (uint i = tid; i < D4; i += 256u) {
            vec4 x = sb.v[s4 + i];
            ss += dot(x, x);
        }
        float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps);
        for (uint i = tid; i < D4; i += 256u) {
            db.v[d4 + i] = sb.v[s4 + i] * sc;
        }
        return;
    }

    ConstBufF32 sbf = ConstBufF32(src_va);
    BufF32      dbf = BufF32(pc.dst_va);
    if (D <= 2560u) {
        // Single-pass register-cached path: halves DRAM traffic on strided 72 MiB messages!
        float rx[10];
        float ss = 0.0;
        [[unroll]] for (uint k = 0u; k < 10u; ++k) {
            uint i = tid + k * 256u;
            float x = (i < D) ? sbf.v[s_base + i * s_nb0] : 0.0;
            rx[k] = x;
            ss += x * x;
        }
        float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps);
        [[unroll]] for (uint k = 0u; k < 10u; ++k) {
            uint i = tid + k * 256u;
            if (i < D) dbf.v[d_base + i] = rx[k] * sc;
        }
        return;
    }

    float ss = 0.0;
    for (uint i = tid; i < D; i += 256u) {
        float x = sbf.v[s_base + i * s_nb0];
        ss += x * x;
    }
    float sc = inversesqrt(wg_sum(ss, sg, ln) / float(D) + pc.eps);
    for (uint i = tid; i < D; i += 256u) {
        dbf.v[d_base + i] = sbf.v[s_base + i * s_nb0] * sc;
    }
}
)GLSL";

struct ctrl_norm_cat_push {
    uint64_t cur_va, msg_va, dst_va;
    uint32_t n_embd, n_tokens;
    float    eps;
    uint32_t cur_nb0, cur_nb1, msg_nb0, msg_nb1;
};
static_assert(sizeof(ctrl_norm_cat_push) <= AGX_MAX_PUSH_BYTES, "ctrl_norm_cat_push > 256B");

// Wave 43 Fused 2-Wave Native-FP32 8x8 Coopmat `control()` Kernels (256T, WG_M=32):
//   Wave 1 (`k_glsl_ctrl_norm_down`): 256T (8 SGs = 64R), WG_M=32, double-buffered sh_x (HALF barriers, HALF W traffic, 2x occupancy!)
//   Wave 2 (`k_glsl_ctrl_up_mix`):    256T (8 SGs = 64D), WG_M=32, ZERO sh_f/sh_g, 1-4 barriers total (vs 145!), HALF W traffic!
// Grid: (ceil(n_tokens / 32), 1, 1), Local: (256, 1, 1).
static const char * k_glsl_ctrl_norm_down = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer ConstBufF32  { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly  buffer ConstBufVec2 { vec2  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W      { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t cur_va;
    uint64_t msg_va;
    uint64_t w_down_va;
    uint64_t gate_va;
    uint     n_embd;
    uint     rank;
    uint     n_tokens;
    float    eps;
    uint     cur_nb0;
    uint     cur_nb1;
    uint     msg_nb0;
    uint     msg_nb1;
} pc;

shared float sh_inv[64];
shared float sh_x[2][32 * 33];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint t0  = gl_WorkGroupID.x * 32u;
    if (t0 >= pc.n_tokens) return;

    const uint D     = pc.n_embd;
    const uint R     = pc.rank;
    const uint D4    = D >> 2u;
    const uint c_nb0 = (pc.cur_nb0 > 0u) ? pc.cur_nb0 : 1u;
    const uint c_nb1 = (pc.cur_nb1 > 0u) ? pc.cur_nb1 : D;
    const uint m_nb0 = (pc.msg_nb0 > 0u) ? pc.msg_nb0 : 1u;
    const uint m_nb1 = (pc.msg_nb1 > 0u) ? pc.msg_nb1 : D;

    const bool cur_v4 = (c_nb0 == 1u) && ((c_nb1 & 3u) == 0u) && ((pc.cur_va & 15ul) == 0ul);
    const bool msg_v4 = (m_nb0 == 1u) && ((m_nb1 & 3u) == 0u) && ((pc.msg_va & 15ul) == 0ul);

    [[dont_unroll]] for (uint ti = 0u; ti < 4u; ++ti) {
        const uint mt  = sg * 4u + ti;
        const uint tok = t0 + mt;
        float ss_c = 0.0;
        float ss_m = 0.0;
        if (tok < pc.n_tokens) {
            if (cur_v4) {
                ConstBufVec4 cb = ConstBufVec4(pc.cur_va + uint64_t(tok * c_nb1) * 4ul);
                for (uint i4 = ln; i4 < D4; i4 += 32u) {
                    vec4 x = cb.v[i4];
                    ss_c += dot(x, x);
                }
            } else {
                ConstBufF32 cb = ConstBufF32(pc.cur_va + uint64_t(tok * c_nb1) * 4ul);
                for (uint d = ln; d < D; d += 32u) {
                    float x = cb.v[d * c_nb0];
                    ss_c += x * x;
                }
            }
            if (msg_v4) {
                ConstBufVec4 mb = ConstBufVec4(pc.msg_va + uint64_t(tok * m_nb1) * 4ul);
                for (uint i4 = ln; i4 < D4; i4 += 32u) {
                    vec4 x = mb.v[i4];
                    ss_m += dot(x, x);
                }
            } else {
                ConstBufF32 mb = ConstBufF32(pc.msg_va + uint64_t(tok * m_nb1) * 4ul);
                for (uint d = ln; d < D; d += 32u) {
                    float x = mb.v[d * m_nb0];
                    ss_m += x * x;
                }
            }
        }
        ss_c = subgroupAdd(ss_c);
        ss_m = subgroupAdd(ss_m);
        if (ln == 0u) {
            sh_inv[mt]       = (tok < pc.n_tokens) ? inversesqrt(ss_c / float(D) + pc.eps) : 0.0;
            sh_inv[32u + mt] = (tok < pc.n_tokens) ? inversesqrt(ss_m / float(D) + pc.eps) : 0.0;
        }
    }
    barrier();

    const uint lr        = ((ln >> 1u) & 3u) | ((ln >> 2u) & 4u);
    const uint lc0       = ((ln & 1u) << 1u) | ((ln >> 1u) & 4u);
    const uint mt_ld     = tid >> 3u; // 0..31 (1 token per 8 threads)
    const uint dk4       = tid & 7u;  // 0..7  (vec4 along K=32)
    const uint tok_ld    = t0 + mt_ld;
    const bool tok_ld_ok = (tok_ld < pc.n_tokens);

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C0 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C1 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C2 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C3 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    const uint r0       = sg * 8u + lr;
    const bool r0_ok    = (r0 < R);
    const uint w_row_v2 = D;
    ConstBufVec2 wb     = ConstBufVec2(pc.w_down_va);

    uint buf = 0u;
    [[dont_unroll]] for (uint half_i = 0u; half_i < 2u; ++half_i) {
        const uint64_t src_va = (half_i == 0u) ? pc.cur_va : pc.msg_va;
        const uint     s_nb0  = (half_i == 0u) ? c_nb0 : m_nb0;
        const uint     s_nb1  = (half_i == 0u) ? c_nb1 : m_nb1;
        const bool     is_v4  = (half_i == 0u) ? cur_v4 : msg_v4;
        const float    inv_s  = sh_inv[half_i * 32u + mt_ld];
        const uint     w_half = half_i * (D >> 1u);
        const uint64_t row_va = src_va + uint64_t(tok_ld * s_nb1) * 4ul;

        [[dont_unroll]] for (uint d0 = 0u; d0 < D; d0 += 32u) {
            const uint dc = d0 + (dk4 << 2u);
            vec4 xv = vec4(0.0);
            if (tok_ld_ok && dc < D) {
                if (is_v4) {
                    xv = ConstBufVec4(row_va).v[dc >> 2u] * inv_s;
                } else {
                    ConstBufF32 sf = ConstBufF32(row_va);
                    xv = vec4(sf.v[(dc + 0u) * s_nb0], sf.v[(dc + 1u) * s_nb0],
                              sf.v[(dc + 2u) * s_nb0], sf.v[(dc + 3u) * s_nb0]) * inv_s;
                }
            }
            const uint sh_k = dk4 << 2u;
            sh_x[buf][(sh_k + 0u) * 33u + mt_ld] = xv.x;
            sh_x[buf][(sh_k + 1u) * 33u + mt_ld] = xv.y;
            sh_x[buf][(sh_k + 2u) * 33u + mt_ld] = xv.z;
            sh_x[buf][(sh_k + 3u) * 33u + mt_ld] = xv.w;
            barrier();

            const uint k_lim = min(32u, D - d0);
            [[dont_unroll]] for (uint kk = 0u; kk < k_lim; kk += 8u) {
                coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> B0, B1, B2, B3;
                coopMatLoad(B0, sh_x[buf], kk * 33u +  0u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B1, sh_x[buf], kk * 33u +  8u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B2, sh_x[buf], kk * 33u + 16u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B3, sh_x[buf], kk * 33u + 24u, 33u, gl_CooperativeMatrixLayoutRowMajor);

                if (r0_ok) {
                    const uint col_v2 = w_half + ((d0 + kk + lc0) >> 1u);
                    vec2 wp = wb.v[r0 * w_row_v2 + col_v2];
                    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> A0;
                    A0[0] = wp.x; A0[1] = wp.y;
                    C0 = coopMatMulAdd(A0, B0, C0);
                    C1 = coopMatMulAdd(A0, B1, C1);
                    C2 = coopMatMulAdd(A0, B2, C2);
                    C3 = coopMatMulAdd(A0, B3, C3);
                }
            }
            buf ^= 1u;
        }
    }

    if (r0_ok) {
        BufF32W gb = BufF32W(pc.gate_va);
        const uint m0 = t0 + lc0;
        const uint m1 = m0 + 1u;
        const uint m2 = t0 + 8u + lc0;
        const uint m3 = m2 + 1u;
        const uint m4 = t0 + 16u + lc0;
        const uint m5 = m4 + 1u;
        const uint m6 = t0 + 24u + lc0;
        const uint m7 = m6 + 1u;
        if (m0 < pc.n_tokens) gb.v[m0 * R + r0] = C0[0];
        if (m1 < pc.n_tokens) gb.v[m1 * R + r0] = C0[1];
        if (m2 < pc.n_tokens) gb.v[m2 * R + r0] = C1[0];
        if (m3 < pc.n_tokens) gb.v[m3 * R + r0] = C1[1];
        if (m4 < pc.n_tokens) gb.v[m4 * R + r0] = C2[0];
        if (m5 < pc.n_tokens) gb.v[m5 * R + r0] = C2[1];
        if (m6 < pc.n_tokens) gb.v[m6 * R + r0] = C3[0];
        if (m7 < pc.n_tokens) gb.v[m7 * R + r0] = C3[1];
    }
}
)GLSL";

struct ctrl_norm_down_push {
    uint64_t cur_va, msg_va, w_down_va, gate_va;
    uint32_t n_embd, rank, n_tokens;
    float    eps;
    uint32_t cur_nb0, cur_nb1, msg_nb0, msg_nb1;
};
static_assert(sizeof(ctrl_norm_down_push) <= AGX_MAX_PUSH_BYTES, "ctrl_norm_down_push > 256B");

// Wave 45 `k_glsl_ctrl_norm_down_w45` (WG_M=32, 1-Pass Linear RMSNorm):
//   Preserves Wave 43's exact WG_M=32 (1x W_down traffic, 8.4 KB double-buffered sh_x)
//   while eliminating Pass 1 via linearity: (x * inv_rms) @ W_down == (x @ W_down) * inv_rms!
//   Cuts cur+msg DRAM reads in HALF (75.5 MB -> 37.75 MB per call) with 0 extra barriers!
static const char * k_glsl_ctrl_norm_down_w45 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer ConstBufF32  { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly  buffer ConstBufVec2 { vec2  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W      { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t cur_va;
    uint64_t msg_va;
    uint64_t w_down_va;
    uint64_t gate_va;
    uint     n_embd;
    uint     rank;
    uint     n_tokens;
    float    eps;
    uint     cur_nb0;
    uint     cur_nb1;
    uint     msg_nb0;
    uint     msg_nb1;
} pc;

shared float sh_inv[32];
shared float sh_x[2][32 * 33];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint t0  = gl_WorkGroupID.x * 32u;
    if (t0 >= pc.n_tokens) return;

    const uint D     = pc.n_embd;
    const uint R     = pc.rank;
    const uint c_nb0 = (pc.cur_nb0 > 0u) ? pc.cur_nb0 : 1u;
    const uint c_nb1 = (pc.cur_nb1 > 0u) ? pc.cur_nb1 : D;
    const uint m_nb0 = (pc.msg_nb0 > 0u) ? pc.msg_nb0 : 1u;
    const uint m_nb1 = (pc.msg_nb1 > 0u) ? pc.msg_nb1 : D;

    const bool cur_v4 = (c_nb0 == 1u) && ((c_nb1 & 3u) == 0u) && ((D & 3u) == 0u) && ((pc.cur_va & 15ul) == 0ul);
    const bool msg_v4 = (m_nb0 == 1u) && ((m_nb1 & 3u) == 0u) && ((D & 3u) == 0u) && ((pc.msg_va & 15ul) == 0ul);

    const uint lr        = ((ln >> 1u) & 3u) | ((ln >> 2u) & 4u);
    const uint lc0       = ((ln & 1u) << 1u) | ((ln >> 1u) & 4u);
    const uint mt_ld     = tid >> 3u; // 0..31 (8 contiguous lanes per token in same SG)
    const uint dk4       = tid & 7u;  // 0..7  (vec4 along K=32)
    const uint tok_ld    = t0 + mt_ld;
    const bool tok_ld_ok = (tok_ld < pc.n_tokens);

    const uint r0       = sg * 8u + lr;
    const bool r0_ok    = (r0 < R);
    const uint w_row_v2 = D;
    ConstBufVec2 wb     = ConstBufVec2(pc.w_down_va);

    // Half 0: cur @ W_down_cur + on-the-fly RMSNorm sum-of-squares (1 DRAM pass!)
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C0 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C1 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C2 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> C3 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    float ss_c = 0.0;
    uint buf = 0u;
    {
        const uint64_t row_va = pc.cur_va + uint64_t(tok_ld * c_nb1) * 4ul;
        [[dont_unroll]] for (uint d0 = 0u; d0 < D; d0 += 32u) {
            const uint dc = d0 + (dk4 << 2u);
            vec4 xv = vec4(0.0);
            if (tok_ld_ok && dc < D) {
                if (cur_v4) {
                    xv = ConstBufVec4(row_va).v[dc >> 2u];
                } else {
                    ConstBufF32 sf = ConstBufF32(row_va);
                    xv = vec4(
                        sf.v[(dc + 0u) * c_nb0],
                        (dc + 1u < D) ? sf.v[(dc + 1u) * c_nb0] : 0.0,
                        (dc + 2u < D) ? sf.v[(dc + 2u) * c_nb0] : 0.0,
                        (dc + 3u < D) ? sf.v[(dc + 3u) * c_nb0] : 0.0);
                }
                ss_c += dot(xv, xv);
            }
            const uint sh_k = dk4 << 2u;
            sh_x[buf][(sh_k + 0u) * 33u + mt_ld] = xv.x;
            sh_x[buf][(sh_k + 1u) * 33u + mt_ld] = xv.y;
            sh_x[buf][(sh_k + 2u) * 33u + mt_ld] = xv.z;
            sh_x[buf][(sh_k + 3u) * 33u + mt_ld] = xv.w;
            barrier();

            const uint k_lim = min(32u, D - d0);
            [[dont_unroll]] for (uint kk = 0u; kk < k_lim; kk += 8u) {
                coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> B0, B1, B2, B3;
                coopMatLoad(B0, sh_x[buf], kk * 33u +  0u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B1, sh_x[buf], kk * 33u +  8u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B2, sh_x[buf], kk * 33u + 16u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B3, sh_x[buf], kk * 33u + 24u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                if (r0_ok) {
                    const uint col_v2 = (d0 + kk + lc0) >> 1u;
                    vec2 wp = wb.v[r0 * w_row_v2 + col_v2];
                    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> A0;
                    A0[0] = wp.x; A0[1] = wp.y;
                    C0 = coopMatMulAdd(A0, B0, C0);
                    C1 = coopMatMulAdd(A0, B1, C1);
                    C2 = coopMatMulAdd(A0, B2, C2);
                    C3 = coopMatMulAdd(A0, B3, C3);
                }
            }
            buf ^= 1u;
        }
    }
    ss_c += subgroupShuffleXor(ss_c, 1u);
    ss_c += subgroupShuffleXor(ss_c, 2u);
    ss_c += subgroupShuffleXor(ss_c, 4u);
    if (dk4 == 0u) {
        sh_inv[mt_ld] = tok_ld_ok ? inversesqrt(ss_c / float(D) + pc.eps) : 0.0;
    }
    barrier();

    const float res0 = C0[0] * sh_inv[lc0];
    const float res1 = C0[1] * sh_inv[lc0 + 1u];
    const float res2 = C1[0] * sh_inv[8u + lc0];
    const float res3 = C1[1] * sh_inv[9u + lc0];
    const float res4 = C2[0] * sh_inv[16u + lc0];
    const float res5 = C2[1] * sh_inv[17u + lc0];
    const float res6 = C3[0] * sh_inv[24u + lc0];
    const float res7 = C3[1] * sh_inv[25u + lc0];

    // Half 1: msg @ W_down_msg + on-the-fly RMSNorm sum-of-squares (1 DRAM pass!)
    C0 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    C1 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    C2 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    C3 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    float ss_m = 0.0;
    {
        const uint     w_half = D >> 1u;
        const uint64_t row_va = pc.msg_va + uint64_t(tok_ld * m_nb1) * 4ul;
        [[dont_unroll]] for (uint d0 = 0u; d0 < D; d0 += 32u) {
            const uint dc = d0 + (dk4 << 2u);
            vec4 xv = vec4(0.0);
            if (tok_ld_ok && dc < D) {
                if (msg_v4) {
                    xv = ConstBufVec4(row_va).v[dc >> 2u];
                } else {
                    ConstBufF32 sf = ConstBufF32(row_va);
                    xv = vec4(
                        sf.v[(dc + 0u) * m_nb0],
                        (dc + 1u < D) ? sf.v[(dc + 1u) * m_nb0] : 0.0,
                        (dc + 2u < D) ? sf.v[(dc + 2u) * m_nb0] : 0.0,
                        (dc + 3u < D) ? sf.v[(dc + 3u) * m_nb0] : 0.0);
                }
                ss_m += dot(xv, xv);
            }
            const uint sh_k = dk4 << 2u;
            sh_x[buf][(sh_k + 0u) * 33u + mt_ld] = xv.x;
            sh_x[buf][(sh_k + 1u) * 33u + mt_ld] = xv.y;
            sh_x[buf][(sh_k + 2u) * 33u + mt_ld] = xv.z;
            sh_x[buf][(sh_k + 3u) * 33u + mt_ld] = xv.w;
            barrier();

            const uint k_lim = min(32u, D - d0);
            [[dont_unroll]] for (uint kk = 0u; kk < k_lim; kk += 8u) {
                coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> B0, B1, B2, B3;
                coopMatLoad(B0, sh_x[buf], kk * 33u +  0u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B1, sh_x[buf], kk * 33u +  8u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B2, sh_x[buf], kk * 33u + 16u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(B3, sh_x[buf], kk * 33u + 24u, 33u, gl_CooperativeMatrixLayoutRowMajor);
                if (r0_ok) {
                    const uint col_v2 = w_half + ((d0 + kk + lc0) >> 1u);
                    vec2 wp = wb.v[r0 * w_row_v2 + col_v2];
                    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> A0;
                    A0[0] = wp.x; A0[1] = wp.y;
                    C0 = coopMatMulAdd(A0, B0, C0);
                    C1 = coopMatMulAdd(A0, B1, C1);
                    C2 = coopMatMulAdd(A0, B2, C2);
                    C3 = coopMatMulAdd(A0, B3, C3);
                }
            }
            buf ^= 1u;
        }
    }
    ss_m += subgroupShuffleXor(ss_m, 1u);
    ss_m += subgroupShuffleXor(ss_m, 2u);
    ss_m += subgroupShuffleXor(ss_m, 4u);
    if (dk4 == 0u) {
        sh_inv[mt_ld] = tok_ld_ok ? inversesqrt(ss_m / float(D) + pc.eps) : 0.0;
    }
    barrier();

    if (r0_ok) {
        BufF32W gb = BufF32W(pc.gate_va);
        const uint m0 = t0 + lc0;
        const uint m1 = m0 + 1u;
        const uint m2 = t0 + 8u + lc0;
        const uint m3 = m2 + 1u;
        const uint m4 = t0 + 16u + lc0;
        const uint m5 = m4 + 1u;
        const uint m6 = t0 + 24u + lc0;
        const uint m7 = m6 + 1u;
        if (m0 < pc.n_tokens) gb.v[m0 * R + r0] = res0 + C0[0] * sh_inv[lc0];
        if (m1 < pc.n_tokens) gb.v[m1 * R + r0] = res1 + C0[1] * sh_inv[lc0 + 1u];
        if (m2 < pc.n_tokens) gb.v[m2 * R + r0] = res2 + C1[0] * sh_inv[8u + lc0];
        if (m3 < pc.n_tokens) gb.v[m3 * R + r0] = res3 + C1[1] * sh_inv[9u + lc0];
        if (m4 < pc.n_tokens) gb.v[m4 * R + r0] = res4 + C2[0] * sh_inv[16u + lc0];
        if (m5 < pc.n_tokens) gb.v[m5 * R + r0] = res5 + C2[1] * sh_inv[17u + lc0];
        if (m6 < pc.n_tokens) gb.v[m6 * R + r0] = res6 + C3[0] * sh_inv[24u + lc0];
        if (m7 < pc.n_tokens) gb.v[m7 * R + r0] = res7 + C3[1] * sh_inv[25u + lc0];
    }
}
)GLSL";

static const char * k_glsl_ctrl_up_mix = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer ConstBufVec2 { vec2  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)           buffer BufF32RW     { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16)          buffer BufVec4RW    { vec4  v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t cur_va;
    uint64_t msg_va;
    uint64_t gate_va;
    uint64_t w_forget_va;
    uint64_t w_gain_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint     n_embd;
    uint     rank;
    uint     n_tokens;
    float    eps_norm;
    uint     cur_nb0;
    uint     cur_nb1;
    uint     msg_nb0;
    uint     msg_nb1;
} pc;

shared float sh_gate[64 * 33];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint t0  = gl_WorkGroupID.x * 32u;
    if (t0 >= pc.n_tokens) return;

    const uint D     = pc.n_embd;
    const uint D4    = D >> 2u;
    const uint R     = pc.rank;
    const uint R2    = R >> 1u;
    const uint c_nb0 = (pc.cur_nb0 > 0u) ? pc.cur_nb0 : 1u;
    const uint c_nb1 = (pc.cur_nb1 > 0u) ? pc.cur_nb1 : D;
    const uint m_nb0 = (pc.msg_nb0 > 0u) ? pc.msg_nb0 : 1u;
    const uint m_nb1 = (pc.msg_nb1 > 0u) ? pc.msg_nb1 : D;

    ConstBufF32 gb = ConstBufF32(pc.gate_va);
    [[dont_unroll]] for (uint mt = sg; mt < 32u; mt += 8u) {
        const uint tok    = t0 + mt;
        const bool tok_ok = (tok < pc.n_tokens);
        const uint row_b  = tok * R;
        for (uint r = ln; r < R; r += 32u) {
            sh_gate[r * 33u + mt] = tok_ok ? gb.v[row_b + r] : 0.0;
        }
    }
    barrier();

    const uint lr    = ((ln >> 1u) & 3u) | ((ln >> 2u) & 4u);
    const uint lc0   = ((ln & 1u) << 1u) | ((ln >> 1u) & 4u);
    const uint d_loc = sg * 8u + lr;

    ConstBufVec2 wf = ConstBufVec2(pc.w_forget_va);
    ConstBufVec2 wg = ConstBufVec2(pc.w_gain_va);
    ConstBufF32  cb = ConstBufF32(pc.cur_va);
    ConstBufF32  mb = ConstBufF32(pc.msg_va);
    BufF32RW     ob = BufF32RW(pc.out_va);

    const uint m0 = t0 + lc0;
    const uint m1 = m0 + 1u;
    const uint m2 = t0 + 8u + lc0;
    const uint m3 = m2 + 1u;
    const uint m4 = t0 + 16u + lc0;
    const uint m5 = m4 + 1u;
    const uint m6 = t0 + 24u + lc0;
    const uint m7 = m6 + 1u;

    const bool ok0 = (m0 < pc.n_tokens);
    const bool ok1 = (m1 < pc.n_tokens);
    const bool ok2 = (m2 < pc.n_tokens);
    const bool ok3 = (m3 < pc.n_tokens);
    const bool ok4 = (m4 < pc.n_tokens);
    const bool ok5 = (m5 < pc.n_tokens);
    const bool ok6 = (m6 < pc.n_tokens);
    const bool ok7 = (m7 < pc.n_tokens);

    float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0, ss3 = 0.0;
    float ss4 = 0.0, ss5 = 0.0, ss6 = 0.0, ss7 = 0.0;

    [[dont_unroll]] for (uint d0 = 0u; d0 < D; d0 += 64u) {
        const uint d    = d0 + d_loc;
        const bool d_ok = (d < D);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> F0 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> F1 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> F2 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> F3 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> G0 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> G1 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> G2 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> G3 = coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

        const uint w_row = d * R2;
        [[dont_unroll]] for (uint r8 = 0u; r8 < R; r8 += 8u) {
            coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> B0, B1, B2, B3;
            coopMatLoad(B0, sh_gate, r8 * 33u +  0u, 33u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(B1, sh_gate, r8 * 33u +  8u, 33u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(B2, sh_gate, r8 * 33u + 16u, 33u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(B3, sh_gate, r8 * 33u + 24u, 33u, gl_CooperativeMatrixLayoutRowMajor);

            const uint w_idx = w_row + ((r8 + lc0) >> 1u);
            vec2 fp = d_ok ? wf.v[w_idx] : vec2(0.0);
            vec2 gp = d_ok ? wg.v[w_idx] : vec2(0.0);
            coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> Af, Ag;
            Af[0] = fp.x; Af[1] = fp.y;
            Ag[0] = gp.x; Ag[1] = gp.y;

            F0 = coopMatMulAdd(Af, B0, F0);
            F1 = coopMatMulAdd(Af, B1, F1);
            F2 = coopMatMulAdd(Af, B2, F2);
            F3 = coopMatMulAdd(Af, B3, F3);
            G0 = coopMatMulAdd(Ag, B0, G0);
            G1 = coopMatMulAdd(Ag, B1, G1);
            G2 = coopMatMulAdd(Ag, B2, G2);
            G3 = coopMatMulAdd(Ag, B3, G3);
        }

        if (d_ok) {
            const uint dc = d * c_nb0;
            const uint dm = d * m_nb0;
            if (ok0) {
                float c = cb.v[m0 * c_nb1 + dc]; float m = mb.v[m0 * m_nb1 + dm];
                float y = (c - tanh(F0[0]) * c) + tanh(G0[0]) * m;
                ob.v[m0 * D + d] = y; ss0 += y * y;
            }
            if (ok1) {
                float c = cb.v[m1 * c_nb1 + dc]; float m = mb.v[m1 * m_nb1 + dm];
                float y = (c - tanh(F0[1]) * c) + tanh(G0[1]) * m;
                ob.v[m1 * D + d] = y; ss1 += y * y;
            }
            if (ok2) {
                float c = cb.v[m2 * c_nb1 + dc]; float m = mb.v[m2 * m_nb1 + dm];
                float y = (c - tanh(F1[0]) * c) + tanh(G1[0]) * m;
                ob.v[m2 * D + d] = y; ss2 += y * y;
            }
            if (ok3) {
                float c = cb.v[m3 * c_nb1 + dc]; float m = mb.v[m3 * m_nb1 + dm];
                float y = (c - tanh(F1[1]) * c) + tanh(G1[1]) * m;
                ob.v[m3 * D + d] = y; ss3 += y * y;
            }
            if (ok4) {
                float c = cb.v[m4 * c_nb1 + dc]; float m = mb.v[m4 * m_nb1 + dm];
                float y = (c - tanh(F2[0]) * c) + tanh(G2[0]) * m;
                ob.v[m4 * D + d] = y; ss4 += y * y;
            }
            if (ok5) {
                float c = cb.v[m5 * c_nb1 + dc]; float m = mb.v[m5 * m_nb1 + dm];
                float y = (c - tanh(F2[1]) * c) + tanh(G2[1]) * m;
                ob.v[m5 * D + d] = y; ss5 += y * y;
            }
            if (ok6) {
                float c = cb.v[m6 * c_nb1 + dc]; float m = mb.v[m6 * m_nb1 + dm];
                float y = (c - tanh(F3[0]) * c) + tanh(G3[0]) * m;
                ob.v[m6 * D + d] = y; ss6 += y * y;
            }
            if (ok7) {
                float c = cb.v[m7 * c_nb1 + dc]; float m = mb.v[m7 * m_nb1 + dm];
                float y = (c - tanh(F3[1]) * c) + tanh(G3[1]) * m;
                ob.v[m7 * D + d] = y; ss7 += y * y;
            }
        }
    }

    if (pc.norm_w_va != 0ul) {
        ss0 += subgroupShuffleXor(ss0, 2u); ss0 += subgroupShuffleXor(ss0, 4u); ss0 += subgroupShuffleXor(ss0, 16u);
        ss1 += subgroupShuffleXor(ss1, 2u); ss1 += subgroupShuffleXor(ss1, 4u); ss1 += subgroupShuffleXor(ss1, 16u);
        ss2 += subgroupShuffleXor(ss2, 2u); ss2 += subgroupShuffleXor(ss2, 4u); ss2 += subgroupShuffleXor(ss2, 16u);
        ss3 += subgroupShuffleXor(ss3, 2u); ss3 += subgroupShuffleXor(ss3, 4u); ss3 += subgroupShuffleXor(ss3, 16u);
        ss4 += subgroupShuffleXor(ss4, 2u); ss4 += subgroupShuffleXor(ss4, 4u); ss4 += subgroupShuffleXor(ss4, 16u);
        ss5 += subgroupShuffleXor(ss5, 2u); ss5 += subgroupShuffleXor(ss5, 4u); ss5 += subgroupShuffleXor(ss5, 16u);
        ss6 += subgroupShuffleXor(ss6, 2u); ss6 += subgroupShuffleXor(ss6, 4u); ss6 += subgroupShuffleXor(ss6, 16u);
        ss7 += subgroupShuffleXor(ss7, 2u); ss7 += subgroupShuffleXor(ss7, 4u); ss7 += subgroupShuffleXor(ss7, 16u);
        barrier();
        if (lr == 0u) {
            const uint sb = sg * 32u;
            sh_gate[sb + lc0]        = ss0;
            sh_gate[sb + lc0 + 1u]   = ss1;
            sh_gate[sb + 8u + lc0]   = ss2;
            sh_gate[sb + 9u + lc0]   = ss3;
            sh_gate[sb + 16u + lc0]  = ss4;
            sh_gate[sb + 17u + lc0]  = ss5;
            sh_gate[sb + 24u + lc0]  = ss6;
            sh_gate[sb + 25u + lc0]  = ss7;
        }
        barrier();
        if (tid < 32u) {
            float tot = 0.0;
            [[unroll]] for (uint s = 0u; s < 8u; ++s) {
                tot += sh_gate[s * 32u + tid];
            }
            sh_gate[256u + tid] = inversesqrt(tot / float(D) + pc.eps_norm);
        }
        barrier();

        const uint mt_c  = tid >> 3u; // 0..31
        const uint d4_c  = tid & 7u;  // 0..7
        const uint tok_c = t0 + mt_c;
        if (tok_c < pc.n_tokens) {
            const float sc    = sh_gate[256u + mt_c];
            const bool out_v4 = ((D & 3u) == 0u) && ((pc.out_va & 15ul) == 0ul);
            const bool nw_v4  = out_v4 && ((pc.norm_w_va & 15ul) == 0ul);
            if (nw_v4) {
                BufVec4RW    ob4  = BufVec4RW(pc.out_va + uint64_t(tok_c * D) * 4ul);
                ConstBufVec4 nwb4 = ConstBufVec4(pc.norm_w_va);
                for (uint d4 = d4_c; d4 < D4; d4 += 8u) {
                    ob4.v[d4] = (ob4.v[d4] * sc) * nwb4.v[d4];
                }
            } else {
                ConstBufF32 nwb = ConstBufF32(pc.norm_w_va);
                const uint o_b  = tok_c * D;
                for (uint d = d4_c; d < D; d += 8u) {
                    ob.v[o_b + d] = (ob.v[o_b + d] * sc) * nwb.v[d];
                }
            }
        }
    }
}
)GLSL";

struct ctrl_up_mix_push {
    uint64_t cur_va, msg_va, gate_va, w_forget_va, w_gain_va, norm_w_va, out_va;
    uint32_t n_embd, rank, n_tokens;
    float    eps_norm;
    uint32_t cur_nb0, cur_nb1, msg_nb0, msg_nb1;
};
static_assert(sizeof(ctrl_up_mix_push) <= AGX_MAX_PUSH_BYTES, "ctrl_up_mix_push > 256B");

// Fused Inkling 2 `mix()` depth-mix attention (+ optional CONCAT & inline RMS_NORM on extra state):
//   if extra_va != 0: state S-1 comes from extra_va (optionally RMS-normalized inline with extra_eps),
//                     while states 0..S-2 come from states_va (eliminating CONCAT + RMS_NORM!).
//   scores = softmax((states @ queries) * scale)
//   out[q, d, tok] = sum_s scores[s, q, tok] * states[d, s, tok]
// Grid: (n_queries, n_tokens, 1), Local: (256, 1, 1), n_states <= 32.
static const char * k_glsl_mix_attn = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// MIX_MODE:
//   0 = fused_q4, Q==1, trailing RMS_NORM (256T, ro[4])
//   1 = fused_q4, Q==2, trailing RMS_NORM (256T, ro0[3], ro1[3])
//   2 = fused_q4, Q==3, trailing RMS_NORM (512T, ro0[2], ro1[2], ro2[2] -> 24 regs, ActSG=32!)
//   3 = fused_q4, plain (no trailing RMS_NORM; handles separate or interleaved outs)
//   4 = scalar fallback (!fused_q4)
#ifndef MIX_MODE
#define MIX_MODE 0
#endif

#if MIX_MODE == 2
#define MIX_WG_SIZE 512u
#define MIX_N_SGS   16u
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
#else
#define MIX_WG_SIZE 256u
#define MIX_N_SGS   8u
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
#endif

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t states_va;
    uint64_t extra_va;     // optional last state (eliminates CONCAT(blocks, norm_cur, dim=1))
    uint64_t queries_va;
    uint64_t out_va;
    uint64_t out1_va;      // optional Q>=2 separate contiguous [D, M] output
    uint64_t out2_va;      // optional Q>=3 separate contiguous [D, M] output
    uint64_t norm_w0_va;   // optional trailing RMS_NORM weight for query 0
    uint64_t norm_w1_va;   // optional trailing RMS_NORM weight for query 1
    uint64_t norm_w2_va;   // optional trailing RMS_NORM weight for query 2
    uint     n_embd;
    uint     n_states;     // total states (including extra if extra_va != 0)
    uint     n_queries;
    uint     n_tokens;
    uint     q_ne2;
    uint     extra_do_rms; // 1 = RMS_NORM(extra_va, extra_eps) inline
    float    scale;
    float    extra_eps;
    float    norm_eps;
    uint     norm_flags;   // bit0: separate [D, M] outs, bit1: trailing RMS_NORM * norm_w
} pc;

shared float s_w[4][32];
shared float s_red[MIX_N_SGS];
shared float s_extra_inv_rms;

void main() {
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tokens) return;

    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint D   = pc.n_embd;
    const uint S   = pc.n_states;
    const uint Q   = pc.n_queries;
    const bool has_extra = (pc.extra_va != 0ul);
    const uint S_base = has_extra ? (S - 1u) : S;

    const uint q_tok  = tok % pc.q_ne2;
    const uint s_tok  = tok * S_base * D;
    const uint e_tok  = tok * D;

#if MIX_MODE != 4
    const uint D4 = D >> 2u;
    if (has_extra) {
        if (pc.extra_do_rms != 0u) {
            ConstBufVec4 eb = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul);
            float ss = 0.0;
            for (uint i4 = tid; i4 < D4; i4 += MIX_WG_SIZE) {
                vec4 x = eb.v[i4];
                ss += dot(x, x);
            }
            float sg_s = subgroupAdd(ss);
            if (ln == 0u) s_red[sg] = sg_s;
            barrier();
            if (sg == 0u) {
                float tot = subgroupAdd((ln < MIX_N_SGS) ? s_red[ln] : 0.0);
                if (ln == 0u) s_extra_inv_rms = inversesqrt(tot / float(D) + pc.extra_eps);
            }
            barrier();
        } else {
            if (tid == 0u) s_extra_inv_rms = 1.0;
            barrier();
        }
    }

    const uint64_t q_tok_va = pc.queries_va + uint64_t(q_tok * Q * D) * 4ul;
    ConstBufVec4 qb = ConstBufVec4(q_tok_va);
    for (uint s = sg; s < S; s += MIX_N_SGS) {
        const bool is_ex = has_extra && (s == S_base);
        ConstBufVec4 xb = is_ex
            ? ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul)
            : ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul);
        vec4 acc = vec4(0.0);
        for (uint i4 = ln; i4 < D4; i4 += 32u) {
            vec4 xv = xb.v[i4];
            acc.x += dot(xv, qb.v[i4]);
  #if MIX_MODE == 1 || MIX_MODE == 2
            acc.y += dot(xv, qb.v[D4 + i4]);
  #elif MIX_MODE == 3
            if (Q >= 2u) acc.y += dot(xv, qb.v[D4 + i4]);
  #endif
  #if MIX_MODE == 2
            acc.z += dot(xv, qb.v[2u * D4 + i4]);
  #elif MIX_MODE == 3
            if (Q >= 3u) acc.z += dot(xv, qb.v[2u * D4 + i4]);
            if (Q >= 4u) acc.w += dot(xv, qb.v[3u * D4 + i4]);
  #endif
        }
        float sc = pc.scale * (is_ex ? s_extra_inv_rms : 1.0);
        float d0 = subgroupAdd(acc.x);
  #if MIX_MODE == 1 || MIX_MODE == 2
        float d1 = subgroupAdd(acc.y);
  #elif MIX_MODE == 3
        float d1 = (Q >= 2u) ? subgroupAdd(acc.y) : 0.0;
  #endif
  #if MIX_MODE == 2
        float d2 = subgroupAdd(acc.z);
  #elif MIX_MODE == 3
        float d2 = (Q >= 3u) ? subgroupAdd(acc.z) : 0.0;
        float d3 = (Q >= 4u) ? subgroupAdd(acc.w) : 0.0;
  #endif
        if (ln == 0u) {
            s_w[0][s] = d0 * sc;
  #if MIX_MODE == 1 || MIX_MODE == 2
            s_w[1][s] = d1 * sc;
  #elif MIX_MODE == 3
            if (Q >= 2u) s_w[1][s] = d1 * sc;
  #endif
  #if MIX_MODE == 2
            s_w[2][s] = d2 * sc;
  #elif MIX_MODE == 3
            if (Q >= 3u) s_w[2][s] = d2 * sc;
            if (Q >= 4u) s_w[3][s] = d3 * sc;
  #endif
        }
    }
    barrier();

    if (sg < Q) {
        float v  = (ln < S) ? s_w[sg][ln] : uintBitsToFloat(0xFF800000u);
        float mx = subgroupMax(v);
        float e  = (ln < S) ? exp(v - mx) : 0.0;
        float sm = subgroupAdd(e);
        if (ln < S) {
            float p = (sm > 0.0) ? (e / sm) : 0.0;
            if (has_extra && ln == S_base) p *= s_extra_inv_rms;
            s_w[sg][ln] = p;
        }
    }
    barrier();

  #if MIX_MODE == 0
    ConstBufVec4 nw0 = ConstBufVec4(pc.norm_w0_va);
    BufVec4      ob0 = BufVec4(pc.out_va + uint64_t(e_tok) * 4ul);
    if (D4 <= 1024u) {
        vec4 ro[4];
        float ss = 0.0;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint i4 = tid + k * 256u;
            vec4 o0 = vec4(0.0);
            if (i4 < D4) {
                for (uint s = 0u; s < S_base; ++s) {
                    o0 += s_w[0][s] * ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
                }
                if (has_extra) {
                    o0 += s_w[0][S_base] * ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
                }
            }
            ro[k] = o0;
            ss += dot(o0, o0);
        }
        float sg_s = subgroupAdd(ss);
        if (ln == 0u) s_red[sg] = sg_s;
        barrier();
        if (sg == 0u) {
            float tot = subgroupAdd((ln < 8u) ? s_red[ln] : 0.0);
            if (ln == 0u) s_red[0] = inversesqrt(tot / float(D) + pc.norm_eps);
        }
        barrier();
        float inv_rms = s_red[0];
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint i4 = tid + k * 256u;
            if (i4 < D4) {
                ob0.v[i4] = (ro[k] * inv_rms) * nw0.v[i4];
            }
        }
        return;
    }
    float ss = 0.0;
    for (uint i4 = tid; i4 < D4; i4 += 256u) {
        vec4 o0 = vec4(0.0);
        for (uint s = 0u; s < S_base; ++s) {
            o0 += s_w[0][s] * ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
        }
        if (has_extra) {
            o0 += s_w[0][S_base] * ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
        }
        ob0.v[i4] = o0;
        ss += dot(o0, o0);
    }
    float sg_s = subgroupAdd(ss);
    if (ln == 0u) s_red[sg] = sg_s;
    barrier();
    if (sg == 0u) {
        float tot = subgroupAdd((ln < 8u) ? s_red[ln] : 0.0);
        if (ln == 0u) s_red[0] = inversesqrt(tot / float(D) + pc.norm_eps);
    }
    barrier();
    float inv_rms = s_red[0];
    for (uint i4 = tid; i4 < D4; i4 += 256u) {
        ob0.v[i4] = (ob0.v[i4] * inv_rms) * nw0.v[i4];
    }

  #elif MIX_MODE == 1
    BufVec4 ob0 = BufVec4(pc.out_va  + uint64_t(e_tok) * 4ul);
    BufVec4 ob1 = BufVec4(pc.out1_va + uint64_t(e_tok) * 4ul);
    ConstBufVec4 nw0 = ConstBufVec4(pc.norm_w0_va);
    ConstBufVec4 nw1 = ConstBufVec4(pc.norm_w1_va);
    if (D4 <= 768u) {
        vec4 ro0[3], ro1[3];
        float ss0 = 0.0, ss1 = 0.0;
        [[unroll]] for (uint k = 0u; k < 3u; ++k) {
            const uint i4 = tid + k * 256u;
            vec4 o0 = vec4(0.0), o1 = vec4(0.0);
            if (i4 < D4) {
                for (uint s = 0u; s < S_base; ++s) {
                    vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
                    o0 += s_w[0][s] * xv;
                    o1 += s_w[1][s] * xv;
                }
                if (has_extra) {
                    vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
                    o0 += s_w[0][S_base] * xv;
                    o1 += s_w[1][S_base] * xv;
                }
            }
            ro0[k] = o0; ro1[k] = o1;
            ss0 += dot(o0, o0);
            ss1 += dot(o1, o1);
        }
        float r0 = subgroupAdd(ss0);
        float r1 = subgroupAdd(ss1);
        barrier();
        if (ln == 0u) {
            s_w[0][sg] = r0;
            s_w[1][sg] = r1;
        }
        barrier();
        if (sg < 2u) {
            float tot = subgroupAdd((ln < 8u) ? s_w[sg][ln] : 0.0);
            if (ln == 0u) s_red[sg] = inversesqrt(tot / float(D) + pc.norm_eps);
        }
        barrier();
        float inv0 = s_red[0];
        float inv1 = s_red[1];
        [[unroll]] for (uint k = 0u; k < 3u; ++k) {
            const uint i4 = tid + k * 256u;
            if (i4 < D4) {
                ob0.v[i4] = (ro0[k] * inv0) * nw0.v[i4];
                ob1.v[i4] = (ro1[k] * inv1) * nw1.v[i4];
            }
        }
        return;
    }
    float ss0 = 0.0, ss1 = 0.0;
    for (uint i4 = tid; i4 < D4; i4 += 256u) {
        vec4 o0 = vec4(0.0), o1 = vec4(0.0);
        for (uint s = 0u; s < S_base; ++s) {
            vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
            o0 += s_w[0][s] * xv;
            o1 += s_w[1][s] * xv;
        }
        if (has_extra) {
            vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
            o0 += s_w[0][S_base] * xv;
            o1 += s_w[1][S_base] * xv;
        }
        ob0.v[i4] = o0;
        ob1.v[i4] = o1;
        ss0 += dot(o0, o0);
        ss1 += dot(o1, o1);
    }
    float r0 = subgroupAdd(ss0);
    float r1 = subgroupAdd(ss1);
    barrier();
    if (ln == 0u) {
        s_w[0][sg] = r0;
        s_w[1][sg] = r1;
    }
    barrier();
    if (sg < 2u) {
        float tot = subgroupAdd((ln < 8u) ? s_w[sg][ln] : 0.0);
        if (ln == 0u) s_red[sg] = inversesqrt(tot / float(D) + pc.norm_eps);
    }
    barrier();
    float inv0 = s_red[0];
    float inv1 = s_red[1];
    for (uint i4 = tid; i4 < D4; i4 += 256u) {
        ob0.v[i4] = (ob0.v[i4] * inv0) * nw0.v[i4];
        ob1.v[i4] = (ob1.v[i4] * inv1) * nw1.v[i4];
    }

  #elif MIX_MODE == 2
    BufVec4 ob0 = BufVec4(pc.out_va  + uint64_t(e_tok) * 4ul);
    BufVec4 ob1 = BufVec4(pc.out1_va + uint64_t(e_tok) * 4ul);
    BufVec4 ob2 = BufVec4(pc.out2_va + uint64_t(e_tok) * 4ul);
    ConstBufVec4 nw0 = ConstBufVec4(pc.norm_w0_va);
    ConstBufVec4 nw1 = ConstBufVec4(pc.norm_w1_va);
    ConstBufVec4 nw2 = ConstBufVec4(pc.norm_w2_va);
    if (D4 <= 1024u) {
        // Wave 43 512T Q=3: only k=0..1 -> ro0[2], ro1[2], ro2[2] = 24 regs (vs 36 @ 256T) -> ActSG=32!
        vec4 ro0[2], ro1[2], ro2[2];
        float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0;
        [[unroll]] for (uint k = 0u; k < 2u; ++k) {
            const uint i4 = tid + k * 512u;
            vec4 o0 = vec4(0.0), o1 = vec4(0.0), o2 = vec4(0.0);
            if (i4 < D4) {
                for (uint s = 0u; s < S_base; ++s) {
                    vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
                    o0 += s_w[0][s] * xv;
                    o1 += s_w[1][s] * xv;
                    o2 += s_w[2][s] * xv;
                }
                if (has_extra) {
                    vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
                    o0 += s_w[0][S_base] * xv;
                    o1 += s_w[1][S_base] * xv;
                    o2 += s_w[2][S_base] * xv;
                }
            }
            ro0[k] = o0; ro1[k] = o1; ro2[k] = o2;
            ss0 += dot(o0, o0);
            ss1 += dot(o1, o1);
            ss2 += dot(o2, o2);
        }
        float r0 = subgroupAdd(ss0);
        float r1 = subgroupAdd(ss1);
        float r2 = subgroupAdd(ss2);
        barrier();
        if (ln == 0u) {
            s_w[0][sg] = r0;
            s_w[1][sg] = r1;
            s_w[2][sg] = r2;
        }
        barrier();
        if (sg < 3u) {
            float tot = subgroupAdd((ln < 16u) ? s_w[sg][ln] : 0.0);
            if (ln == 0u) s_red[sg] = inversesqrt(tot / float(D) + pc.norm_eps);
        }
        barrier();
        float inv0 = s_red[0];
        float inv1 = s_red[1];
        float inv2 = s_red[2];
        [[unroll]] for (uint k = 0u; k < 2u; ++k) {
            const uint i4 = tid + k * 512u;
            if (i4 < D4) {
                ob0.v[i4] = (ro0[k] * inv0) * nw0.v[i4];
                ob1.v[i4] = (ro1[k] * inv1) * nw1.v[i4];
                ob2.v[i4] = (ro2[k] * inv2) * nw2.v[i4];
            }
        }
        return;
    }
    float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0;
    for (uint i4 = tid; i4 < D4; i4 += 512u) {
        vec4 o0 = vec4(0.0), o1 = vec4(0.0), o2 = vec4(0.0);
        for (uint s = 0u; s < S_base; ++s) {
            vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
            o0 += s_w[0][s] * xv;
            o1 += s_w[1][s] * xv;
            o2 += s_w[2][s] * xv;
        }
        if (has_extra) {
            vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
            o0 += s_w[0][S_base] * xv;
            o1 += s_w[1][S_base] * xv;
            o2 += s_w[2][S_base] * xv;
        }
        ob0.v[i4] = o0;
        ob1.v[i4] = o1;
        ob2.v[i4] = o2;
        ss0 += dot(o0, o0);
        ss1 += dot(o1, o1);
        ss2 += dot(o2, o2);
    }
    float r0 = subgroupAdd(ss0);
    float r1 = subgroupAdd(ss1);
    float r2 = subgroupAdd(ss2);
    barrier();
    if (ln == 0u) {
        s_w[0][sg] = r0;
        s_w[1][sg] = r1;
        s_w[2][sg] = r2;
    }
    barrier();
    if (sg < 3u) {
        float tot = subgroupAdd((ln < 16u) ? s_w[sg][ln] : 0.0);
        if (ln == 0u) s_red[sg] = inversesqrt(tot / float(D) + pc.norm_eps);
    }
    barrier();
    float inv0 = s_red[0];
    float inv1 = s_red[1];
    float inv2 = s_red[2];
    for (uint i4 = tid; i4 < D4; i4 += 512u) {
        ob0.v[i4] = (ob0.v[i4] * inv0) * nw0.v[i4];
        ob1.v[i4] = (ob1.v[i4] * inv1) * nw1.v[i4];
        ob2.v[i4] = (ob2.v[i4] * inv2) * nw2.v[i4];
    }

  #else // MIX_MODE == 3 (fused_q4 plain, no trailing RMS_NORM)
    if (Q >= 2u && Q <= 3u && (pc.norm_flags & 1u) != 0u) {
        BufVec4 ob0 = BufVec4(pc.out_va  + uint64_t(e_tok) * 4ul);
        BufVec4 ob1 = BufVec4(pc.out1_va + uint64_t(e_tok) * 4ul);
        BufVec4 ob2 = BufVec4(((Q >= 3u) ? pc.out2_va : pc.out_va) + uint64_t(e_tok) * 4ul);
        for (uint i4 = tid; i4 < D4; i4 += 256u) {
            vec4 o0 = vec4(0.0), o1 = vec4(0.0), o2 = vec4(0.0);
            for (uint s = 0u; s < S_base; ++s) {
                vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
                o0 += s_w[0][s] * xv;
                o1 += s_w[1][s] * xv;
                if (Q >= 3u) o2 += s_w[2][s] * xv;
            }
            if (has_extra) {
                vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
                o0 += s_w[0][S_base] * xv;
                o1 += s_w[1][S_base] * xv;
                if (Q >= 3u) o2 += s_w[2][S_base] * xv;
            }
            ob0.v[i4] = o0;
            ob1.v[i4] = o1;
            if (Q >= 3u) ob2.v[i4] = o2;
        }
        return;
    }

    const uint out_tok = tok * D * Q;
    BufF32 ob = BufF32(pc.out_va);
    for (uint i4 = tid; i4 < D4; i4 += 256u) {
        vec4 o0 = vec4(0.0), o1 = vec4(0.0), o2 = vec4(0.0), o3 = vec4(0.0);
        for (uint s = 0u; s < S_base; ++s) {
            vec4 xv = ConstBufVec4(pc.states_va + uint64_t(s_tok + s * D) * 4ul).v[i4];
            o0 += s_w[0][s] * xv;
            if (Q >= 2u) o1 += s_w[1][s] * xv;
            if (Q >= 3u) o2 += s_w[2][s] * xv;
            if (Q >= 4u) o3 += s_w[3][s] * xv;
        }
        if (has_extra) {
            vec4 xv = ConstBufVec4(pc.extra_va + uint64_t(e_tok) * 4ul).v[i4];
            o0 += s_w[0][S_base] * xv;
            if (Q >= 2u) o1 += s_w[1][S_base] * xv;
            if (Q >= 3u) o2 += s_w[2][S_base] * xv;
            if (Q >= 4u) o3 += s_w[3][S_base] * xv;
        }
        if (Q == 1u && ((pc.out_va & 15ul) == 0ul)) {
            BufVec4(pc.out_va + uint64_t(out_tok) * 4ul).v[i4] = o0;
        } else if (Q == 4u && ((pc.out_va & 15ul) == 0ul)) {
            BufVec4 ob4 = BufVec4(pc.out_va + uint64_t(out_tok) * 4ul);
            const uint d0 = i4 << 2u;
            ob4.v[d0 + 0u] = vec4(o0.x, o1.x, o2.x, o3.x);
            ob4.v[d0 + 1u] = vec4(o0.y, o1.y, o2.y, o3.y);
            ob4.v[d0 + 2u] = vec4(o0.z, o1.z, o2.z, o3.z);
            ob4.v[d0 + 3u] = vec4(o0.w, o1.w, o2.w, o3.w);
        } else {
            const uint d0 = i4 << 2u;
            ob.v[out_tok + (d0 + 0u) * Q + 0u] = o0.x;
            ob.v[out_tok + (d0 + 1u) * Q + 0u] = o0.y;
            ob.v[out_tok + (d0 + 2u) * Q + 0u] = o0.z;
            ob.v[out_tok + (d0 + 3u) * Q + 0u] = o0.w;
            if (Q >= 2u) {
                ob.v[out_tok + (d0 + 0u) * Q + 1u] = o1.x;
                ob.v[out_tok + (d0 + 1u) * Q + 1u] = o1.y;
                ob.v[out_tok + (d0 + 2u) * Q + 1u] = o1.z;
                ob.v[out_tok + (d0 + 3u) * Q + 1u] = o1.w;
            }
            if (Q >= 3u) {
                ob.v[out_tok + (d0 + 0u) * Q + 2u] = o2.x;
                ob.v[out_tok + (d0 + 1u) * Q + 2u] = o2.y;
                ob.v[out_tok + (d0 + 2u) * Q + 2u] = o2.z;
                ob.v[out_tok + (d0 + 3u) * Q + 2u] = o2.w;
            }
            if (Q >= 4u) {
                ob.v[out_tok + (d0 + 0u) * Q + 3u] = o3.x;
                ob.v[out_tok + (d0 + 1u) * Q + 3u] = o3.y;
                ob.v[out_tok + (d0 + 2u) * Q + 3u] = o3.z;
                ob.v[out_tok + (d0 + 3u) * Q + 3u] = o3.w;
            }
        }
    }
  #endif

#else // MIX_MODE == 4 (scalar fallback)
    const uint q = gl_WorkGroupID.x;
    if (q >= Q) return;
    const uint q_base = (q_tok * Q + q) * D;

    if (has_extra) {
        if (pc.extra_do_rms != 0u) {
            float ss = 0.0;
            for (uint d = tid; d < D; d += 256u) {
                float x = ConstBufF32(pc.extra_va).v[e_tok + d];
                ss += x * x;
            }
            float sg_s = subgroupAdd(ss);
            if (ln == 0u) s_red[sg] = sg_s;
            barrier();
            if (sg == 0u) {
                float v = (ln < 8u) ? s_red[ln] : 0.0;
                float tot = subgroupAdd(v);
                if (ln == 0u) s_extra_inv_rms = inversesqrt(tot / float(D) + pc.extra_eps);
            }
            barrier();
        } else {
            if (tid == 0u) s_extra_inv_rms = 1.0;
            barrier();
        }
    }

    for (uint s = sg; s < S; s += 8u) {
        float acc = 0.0;
        if (has_extra && s == S_base) {
            for (uint d = ln; d < D; d += 32u) {
                acc += ConstBufF32(pc.extra_va).v[e_tok + d] * ConstBufF32(pc.queries_va).v[q_base + d];
            }
            float dot_val = subgroupAdd(acc) * s_extra_inv_rms;
            if (ln == 0u) s_w[0][s] = dot_val * pc.scale;
        } else {
            const uint sb = s_tok + s * D;
            for (uint d = ln; d < D; d += 32u) {
                acc += ConstBufF32(pc.states_va).v[sb + d] * ConstBufF32(pc.queries_va).v[q_base + d];
            }
            float dot_val = subgroupAdd(acc);
            if (ln == 0u) s_w[0][s] = dot_val * pc.scale;
        }
    }
    barrier();

    if (sg == 0u) {
        float v  = (ln < S) ? s_w[0][ln] : uintBitsToFloat(0xFF800000u);
        float mx = subgroupMax(v);
        float e  = (ln < S) ? exp(v - mx) : 0.0;
        float sm = subgroupAdd(e);
        if (ln < S) {
            float p = (sm > 0.0) ? (e / sm) : 0.0;
            if (has_extra && ln == S_base) {
                p *= s_extra_inv_rms;
            }
            s_w[0][ln] = p;
        }
    }
    barrier();

    const uint out_tok = tok * D * Q;
    for (uint d = tid; d < D; d += 256u) {
        float acc = 0.0;
        for (uint s = 0u; s < S_base; ++s) {
            acc += s_w[0][s] * ConstBufF32(pc.states_va).v[s_tok + s * D + d];
        }
        if (has_extra) {
            acc += s_w[0][S_base] * ConstBufF32(pc.extra_va).v[e_tok + d];
        }
        BufF32(pc.out_va).v[out_tok + d * Q + q] = acc;
    }
#endif
}
)GLSL";

struct mix_attn_push {
    uint64_t states_va, extra_va, queries_va, out_va;
    uint64_t out1_va, out2_va;
    uint64_t norm_w0_va, norm_w1_va, norm_w2_va;
    uint32_t n_embd, n_states, n_queries, n_tokens, q_ne2, extra_do_rms;
    float    scale, extra_eps;
    float    norm_eps;
    uint32_t norm_flags;
};
static_assert(sizeof(mix_attn_push) <= AGX_MAX_PUSH_BYTES, "mix_attn_push > 256B");

// Fused MoE expert weighted sum: out[tok, d] = sum_{k=0..n_exp-1} experts[tok, k, d] * weights[tok, k]
// Replaces MUL(experts, weights) + (n_exp-1) serial ADDs with 1 dispatch.
static const char * k_glsl_moe_wsum = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t exp_va;
    uint64_t w_va;
    uint64_t out_va;
    uint     D;
    uint     n_exp;
    uint     n_tokens;
    uint     pad0;
} pc;

void main() {
    const uint d   = gl_GlobalInvocationID.x;
    const uint tok = gl_WorkGroupID.y;
    if (d >= pc.D || tok >= pc.n_tokens || pc.n_exp == 0u) return;

    const uint e_base = tok * pc.n_exp * pc.D + d;
    const uint w_base = tok * pc.n_exp;
    // Exact sequential MUL + ADD matching unfused ggml_mul + (K-1) ggml_add (no FMA contraction)
    precise float acc = ConstBufF32(pc.exp_va).v[e_base] * ConstBufF32(pc.w_va).v[w_base];
    for (uint k = 1u; k < pc.n_exp; ++k) {
        precise float prod = ConstBufF32(pc.exp_va).v[e_base + k * pc.D] * ConstBufF32(pc.w_va).v[w_base + k];
        acc = acc + prod;
    }
    BufF32(pc.out_va).v[tok * pc.D + d] = acc;
}
)GLSL";

struct moe_wsum_push {
    uint64_t exp_va, w_va, out_va;
    uint32_t D, n_exp, n_tokens, pad0;
};
static_assert(sizeof(moe_wsum_push) <= AGX_MAX_PUSH_BYTES, "moe_wsum_push > 256B");

// ----------------------------------------------------------------------------
// 7. Wave 3 Fused Kernels:
//    - k_glsl_prep_norm_fwht_store: [MUL(scale)] -> (L2_CLIP | RMS_NORM) -> [MUL(tau)] -> [FWHT64/128] -> (F32 | SET_ROWS(F32/F16/Q8_0))
//    - k_glsl_full_shortconv:       CONCAT + CPY(state) + SSM_CONV + [dynamic conv] + ADD + SCALE [+ post ADD]
//    - k_glsl_router_topk_norm:     SIGMOID + [ADD(bias)] + ARGSORT(DESC) + VIEW(K) + GET_ROWS + NORM(1e-20)
//    - k_glsl_rel_bias_gather:      PAD + MUL_MAT(Rcur) + SUB(sinks) + CONT(PERM) + GET_ROWS(rel_pos) + CONT(PERM)
// ----------------------------------------------------------------------------
static const char * k_glsl_prep_norm_fwht_store = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };

// flags: bit0=L2_CLIP, bit1=RMS_NORM, bit2=FWHT_64, bit3=FWHT_128
// store_mode: 0=F32_CONT, 1=SET_ROWS_F32, 2=SET_ROWS_F16, 3=SET_ROWS_Q8_0
layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t scale_va;   // optional [head_dim, n_head] F32
    uint64_t tau_va;     // optional [n_tokens] F32
    uint64_t ids_va;     // optional SET_ROWS indices
    uint64_t dst_va;
    uint     head_dim;   // <= 128
    uint     n_head;
    uint     n_tokens;
    uint     flags;
    uint     store_mode;
    uint     ids_is_i64;
    uint     i_nb0;      // bytes
    uint     d_nb1;      // bytes (SET_ROWS row stride)
    float    param;      // clip_thresh (L2_CLIP) or eps (RMS_NORM)
    uint     s_nb1;      // floats
    uint     s_nb2;      // floats
} pc;

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint head = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    const uint tok  = gl_WorkGroupID.y;
    if (head >= pc.n_head || tok >= pc.n_tokens) return;

    const uint D = pc.head_dim;
    const uint s_base = tok * pc.s_nb2 + head * pc.s_nb1;

    float reg[4];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
        const uint d = k * 32u + lane;
        if (d < D) {
            float v = ConstBufF32(pc.src_va).v[s_base + d];
            if (pc.scale_va != 0ul) {
                v *= ConstBufF32(pc.scale_va).v[head * D + d];
            }
            reg[k] = v;
        } else {
            reg[k] = 0.0;
        }
    }

    if ((pc.flags & 3u) != 0u) {
        // Match k_glsl_row_reduce's exact 32-lane block reduction order (0..31, 32..63, 64..95, 96..127)
        float s0 = subgroupAdd(reg[0] * reg[0]);
        float s1 = (D > 32u) ? subgroupAdd(reg[1] * reg[1]) : 0.0;
        float s2 = (D > 64u) ? subgroupAdd(reg[2] * reg[2]) : 0.0;
        float s3 = (D > 96u) ? subgroupAdd(reg[3] * reg[3]) : 0.0;
        float sum_sq = (s0 + s1) + (s2 + s3);
        if ((pc.flags & 1u) != 0u) {
            // Exact ggml L2_NORM(x, t) followed by SCALE(t): (x * (1 / max(||x||, t))) * t
            float inv_norm = 1.0 / max(sqrt(sum_sq), pc.param);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                precise float t = reg[k] * inv_norm;
                reg[k] = t * pc.param;
            }
        } else {
            float sc = inversesqrt(sum_sq / float(D) + pc.param);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                reg[k] *= sc;
            }
        }
    }

    if (pc.tau_va != 0ul) {
        float tv = ConstBufF32(pc.tau_va).v[tok];
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            reg[k] *= tv;
        }
    }

    if ((pc.flags & 12u) != 0u) {
        const bool is_128 = (pc.flags & 8u) != 0u;
        const float fsc   = is_128 ? 0.08838834764831845 : 0.125;
        const uint el_w   = (D + 31u) >> 5u;

        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            if (k < el_w) reg[k] *= fsc;
        }
        [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                if (k < el_w) {
                    float a = reg[k];
                    float b = subgroupShuffleXor(a, h);
                    reg[k] = ((lane & h) == 0u) ? (a + b) : (b - a);
                }
            }
        }
        // Stage h = 32
        {
            float a0 = reg[0], a1 = reg[1];
            reg[0] = a0 + a1;
            reg[1] = a0 - a1;
        }
        if (el_w >= 4u) {
            float a2 = reg[2], a3 = reg[3];
            reg[2] = a2 + a3;
            reg[3] = a2 - a3;
        }
        // Stage h = 64 (only for FWHT_128)
        if (is_128) {
            float b0 = reg[0], b1 = reg[1], b2 = reg[2], b3 = reg[3];
            reg[0] = b0 + b2;
            reg[1] = b1 + b3;
            reg[2] = b0 - b2;
            reg[3] = b1 - b3;
        }
    }

    if (pc.store_mode == 0u) {
        const uint d_base = (tok * pc.n_head + head) * D;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint d = k * 32u + lane;
            if (d < D) {
                BufF32(pc.dst_va).v[d_base + d] = reg[k];
            }
        }
    } else {
        int64_t dst_row = (pc.ids_is_i64 != 0u)
            ? ConstBufI64(pc.ids_va + uint64_t(tok) * pc.i_nb0).v[0]
            : int64_t(ConstBufI32(pc.ids_va + uint64_t(tok) * pc.i_nb0).v[0]);
        if (dst_row < 0l) return;

        uint64_t d_row = pc.dst_va + uint64_t(dst_row) * pc.d_nb1;
        if (pc.store_mode == 1u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint d = k * 32u + lane;
                if (d < D) BufF32(d_row).v[head * D + d] = reg[k];
            }
        } else if (pc.store_mode == 2u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint d = k * 32u + lane;
                if (d < D) BufF16(d_row).v[head * D + d] = float16_t(reg[k]);
            }
        } else {
            // GGML_TYPE_Q8_0: each k in [0..D/32-1] is one exact 32-lane block
            const uint n_blks_head = D >> 5u;
            const uint blk_base    = head * n_blks_head;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                if (k < n_blks_head) {
                    float v    = reg[k];
                    float amax = subgroupMax(abs(v));
                    float sc   = amax * (1.0 / 127.0);
                    float id   = (sc != 0.0) ? (1.0 / sc) : 0.0;
                    int   q    = clamp(int(round(v * id)), -127, 127);
                    uint64_t bva = d_row + uint64_t(blk_base + k) * 34ul;
                    if (lane == 0u) {
                        BufF16(bva).v[0] = float16_t(sc);
                    }
                    int q_hi = subgroupShuffleXor(q, 1u);
                    if ((lane & 1u) == 0u) {
                        BufU16(bva + 2ul).v[lane >> 1u] =
                            uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
                    }
                }
            }
        }
    }
}
)GLSL";

struct prep_norm_fwht_store_push {
    uint64_t src_va, scale_va, tau_va, ids_va, dst_va;
    uint32_t head_dim, n_head, n_tokens, flags, store_mode, ids_is_i64, i_nb0, d_nb1;
    float    param;
    uint32_t s_nb1, s_nb2;
};
static_assert(sizeof(prep_norm_fwht_store_push) <= AGX_MAX_PUSH_BYTES, "prep_norm_fwht_store_push > 256B");

static const char * k_glsl_full_shortconv = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t past_va;      // history view [n_hist, n_ch, n_s]
    uint64_t cur_va;       // input [n_ch, n_t, n_s] contiguous
    uint64_t w_va;         // static conv weight [n_conv, n_ch]
    uint64_t dyn_va;       // optional dynamic taps [n_conv, n_heads, n_t * n_s]
    uint64_t cell_va;      // optional state store cell [n_hist * n_ch, n_s] or rollback slots
    uint64_t post_add_va;  // optional trailing residual [n_ch, n_t * n_s]
    uint64_t dst_va;       // output [n_ch, n_t * n_s]
    uint     past_nb1;     // floats
    uint     past_nb2;     // floats
    uint     w_nb1;        // floats
    uint     cell_nb1;     // floats (sequence stride)
    uint     n_conv;
    uint     n_ch;
    uint     n_t;
    uint     n_s;
    uint     n_heads;
    uint     head_dim;
    float    res_scale;
    float    res_bias;
    uint     cell_n_slots; // 1 for CPY, Kw for DSpark n_rs_seq > 0 rollback SET_ROWS
    uint     cell_slot_nb1;// floats (rollback slot stride; 0 for CPY)
    uint     tile_t;       // >0: vec4 + time-tiled rolling-register fastpath (n_conv==4, !has_dyn)
    uint     _pad0;
} pc;

vec4 load_cur_or_past_v4(uint seq, int t_s, uint ch4, uint n_ch4, uint c0) {
    if (t_s >= 0) {
        return ConstBufVec4(pc.cur_va).v[(seq * pc.n_t + uint(t_s)) * n_ch4 + ch4];
    }
    const uint p_idx = uint(3 + t_s);
    const uint p_seq = seq * pc.past_nb2;
    ConstBufF32 pf = ConstBufF32(pc.past_va);
    return vec4(
        pf.v[p_seq + (c0 + 0u) * pc.past_nb1 + p_idx],
        pf.v[p_seq + (c0 + 1u) * pc.past_nb1 + p_idx],
        pf.v[p_seq + (c0 + 2u) * pc.past_nb1 + p_idx],
        pf.v[p_seq + (c0 + 3u) * pc.past_nb1 + p_idx]
    );
}

void main() {
    if (pc.tile_t > 0u) {
        // Wave 12 vec4 + time-tiled rolling-register fastpath (n_conv == 4, !has_dyn, 16B aligned):
        // Cuts cur DRAM reads 2.91x, weight loads 8x, and writes DSpark rollback slots from registers!
        const uint ch4   = gl_GlobalInvocationID.x;
        const uint n_ch4 = pc.n_ch >> 2u;
        const uint t_beg = gl_WorkGroupID.y * pc.tile_t;
        const uint seq   = gl_WorkGroupID.z;
        if (ch4 >= n_ch4 || t_beg >= pc.n_t || seq >= pc.n_s) return;

        const uint c0  = ch4 << 2u;
        ConstBufF32 wf = ConstBufF32(pc.w_va);
        const uint w0b = (c0 + 0u) * pc.w_nb1;
        const uint w1b = (c0 + 1u) * pc.w_nb1;
        const uint w2b = (c0 + 2u) * pc.w_nb1;
        const uint w3b = (c0 + 3u) * pc.w_nb1;
        const vec4 wl3 = vec4(wf.v[w0b + 0u], wf.v[w1b + 0u], wf.v[w2b + 0u], wf.v[w3b + 0u]);
        const vec4 wl2 = vec4(wf.v[w0b + 1u], wf.v[w1b + 1u], wf.v[w2b + 1u], wf.v[w3b + 1u]);
        const vec4 wl1 = vec4(wf.v[w0b + 2u], wf.v[w1b + 2u], wf.v[w2b + 2u], wf.v[w3b + 2u]);
        const vec4 wl0 = vec4(wf.v[w0b + 3u], wf.v[w1b + 3u], wf.v[w2b + 3u], wf.v[w3b + 3u]);

        vec4 xm3 = load_cur_or_past_v4(seq, int(t_beg) - 3, ch4, n_ch4, c0);
        vec4 xm2 = load_cur_or_past_v4(seq, int(t_beg) - 2, ch4, n_ch4, c0);
        vec4 xm1 = load_cur_or_past_v4(seq, int(t_beg) - 1, ch4, n_ch4, c0);

        const uint t_end = min(t_beg + pc.tile_t, pc.n_t);
        ConstBufVec4 curb = ConstBufVec4(pc.cur_va);
        BufVec4      dstb = BufVec4(pc.dst_va);
        const bool   has_pa = (pc.post_add_va != 0ul);

        for (uint t = t_beg; t < t_end; ++t) {
            const uint tok = seq * pc.n_t + t;
            const uint idx = tok * n_ch4 + ch4;
            const vec4 x0  = curb.v[idx];
            const vec4 sum = x0 * wl0 + xm1 * wl1 + xm2 * wl2 + xm3 * wl3;
            vec4 out_v = (x0 + sum) * pc.res_scale + vec4(pc.res_bias);
            if (has_pa) {
                out_v += ConstBufVec4(pc.post_add_va).v[idx];
            }
            dstb.v[idx] = out_v;

            const uint rb_k = (pc.n_t - 1u) - t;
            if (pc.cell_va != 0ul && rb_k < pc.cell_n_slots) {
                const uint cb = seq * pc.cell_nb1 + rb_k * pc.cell_slot_nb1 + c0 * 3u;
                BufF32 cb_f = BufF32(pc.cell_va);
                cb_f.v[cb +  0u] = xm2.x; cb_f.v[cb +  1u] = xm1.x; cb_f.v[cb +  2u] = x0.x;
                cb_f.v[cb +  3u] = xm2.y; cb_f.v[cb +  4u] = xm1.y; cb_f.v[cb +  5u] = x0.y;
                cb_f.v[cb +  6u] = xm2.z; cb_f.v[cb +  7u] = xm1.z; cb_f.v[cb +  8u] = x0.z;
                cb_f.v[cb +  9u] = xm2.w; cb_f.v[cb + 10u] = xm1.w; cb_f.v[cb + 11u] = x0.w;
            }
            xm3 = xm2;
            xm2 = xm1;
            xm1 = x0;
        }
        return;
    }

    const uint ch  = gl_GlobalInvocationID.x;
    const uint t   = gl_WorkGroupID.y;
    const uint seq = gl_WorkGroupID.z;
    if (ch >= pc.n_ch || t >= pc.n_t || seq >= pc.n_s) return;

    const uint tok     = seq * pc.n_t + t;
    const uint n_conv  = pc.n_conv;
    const uint n_hist  = n_conv - 1u;
    const uint p_base  = seq * pc.past_nb2 + ch * pc.past_nb1;
    const uint w_base  = ch * pc.w_nb1;
    const bool has_dyn = (pc.dyn_va != 0ul);
    uint d_base = 0u;
    if (has_dyn) {
        const uint head = ((pc.head_dim & (pc.head_dim - 1u)) == 0u)
            ? (ch >> findLSB(pc.head_dim))
            : (ch / pc.head_dim);
        d_base = (tok * pc.n_heads + head) * n_conv;
    }

    float x_cur = ConstBufF32(pc.cur_va).v[tok * pc.n_ch + ch];
    float sum   = 0.0;
    for (uint lag = 0u; lag < n_conv; ++lag) {
        float x_lag = (lag == 0u) ? x_cur : (
            (t >= lag)
                ? ConstBufF32(pc.cur_va).v[(tok - lag) * pc.n_ch + ch]
                : ConstBufF32(pc.past_va).v[p_base + (n_hist - (lag - t))]);
        sum += x_lag * ConstBufF32(pc.w_va).v[w_base + (n_hist - lag)];
        if (has_dyn) {
            sum += x_lag * ConstBufF32(pc.dyn_va).v[d_base + lag];
        }
    }

    // Update recurrent conv state (last n_hist raw inputs, oldest -> newest; supports DSpark rollback slots!)
    const uint rb_k = (pc.n_t - 1u) - t;
    if (pc.cell_va != 0ul && rb_k < pc.cell_n_slots) {
        float new_h[8];
        uint lim = min(n_hist, 8u);
        for (uint s = 0u; s < lim; ++s) {
            uint lag = (n_hist - 1u) - s;
            if (t >= lag) {
                new_h[s] = ConstBufF32(pc.cur_va).v[(tok - lag) * pc.n_ch + ch];
            } else {
                new_h[s] = ConstBufF32(pc.past_va).v[p_base + (n_hist - (lag - t))];
            }
        }
        uint c_base = seq * pc.cell_nb1 + rb_k * pc.cell_slot_nb1 + ch * n_hist;
        for (uint s = 0u; s < lim; ++s) {
            BufF32(pc.cell_va).v[c_base + s] = new_h[s];
        }
    }

    float out_v = (x_cur + sum) * pc.res_scale + pc.res_bias;
    if (pc.post_add_va != 0ul) {
        out_v += ConstBufF32(pc.post_add_va).v[tok * pc.n_ch + ch];
    }
    BufF32(pc.dst_va).v[tok * pc.n_ch + ch] = out_v;
}
)GLSL";

struct full_shortconv_push {
    uint64_t past_va, cur_va, w_va, dyn_va, cell_va, post_add_va, dst_va;
    uint32_t past_nb1, past_nb2, w_nb1, cell_nb1;
    uint32_t n_conv, n_ch, n_t, n_s, n_heads, head_dim;
    float    res_scale, res_bias;
    uint32_t cell_n_slots, cell_slot_nb1, tile_t, _pad0;
};
static_assert(sizeof(full_shortconv_push) <= AGX_MAX_PUSH_BYTES, "full_shortconv_push > 256B");

// Wave 8 Fused [K_conv / V_conv + L2_CLIP / RMS_NORM + [tau] + [FWHT64/128] + [SET_ROWS(F32/F16/Q8_0)]]!
// Eliminates 96 dispatches, 48-96 strong_usc barriers, and 1.61 GB F32 DRAM traffic on pp2048!
static const char * k_glsl_sconv_prep_store = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t past_va;
    uint64_t cur_va;
    uint64_t w_va;
    uint64_t dyn_va;
    uint64_t cell_va;
    uint64_t scale_va;
    uint64_t tau_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint     past_nb1;
    uint     past_nb2;
    uint     w_nb1;
    uint     cell_nb1;
    uint     n_conv;
    uint     head_dim;
    uint     n_head;
    uint     n_t;
    uint     n_s;
    uint     dyn_heads;
    uint     flags;      // bit0=L2_CLIP, bit1=RMS_NORM, bit2=FWHT_64, bit3=FWHT_128
    uint     store_mode; // 0=F32_CONT, 1=SET_ROWS_F32, 2=SET_ROWS_F16, 3=SET_ROWS_Q8_0
    uint     ids_is_i64;
    uint     i_nb0;
    uint     d_nb1;
    float    res_scale;
    float    res_bias;
    float    param;
    uint     cell_n_slots;  // 1 for CPY, Kw for DSpark n_rs_seq > 0 rollback SET_ROWS
    uint     cell_slot_nb1; // floats (rollback slot stride; 0 for CPY)
} pc;

void main() {
    const uint lane     = gl_LocalInvocationID.x;
    const uint head     = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    const uint tok      = gl_WorkGroupID.y;
    const uint n_tokens = pc.n_t * pc.n_s;
    if (head >= pc.n_head || tok >= n_tokens) return;

    const uint D       = pc.head_dim;
    const uint n_ch    = pc.n_head * D;
    const uint seq     = (pc.n_s <= 1u) ? 0u  : (tok / pc.n_t);
    const uint t       = (pc.n_s <= 1u) ? tok : (tok % pc.n_t);
    const uint n_conv  = pc.n_conv;
    const uint n_hist  = n_conv - 1u;
    const bool has_dyn = (pc.dyn_va != 0ul);
    const uint dyn_dim = has_dyn ? (n_ch / pc.dyn_heads) : n_ch;
    const bool dyn_hoist = has_dyn && (pc.dyn_heads == pc.n_head) && (n_conv <= 8u);
    float dyn_w[8];
    if (dyn_hoist) {
        const uint d_base_h = (tok * pc.dyn_heads + head) * n_conv;
        for (uint lag = 0u; lag < n_conv; ++lag) {
            dyn_w[lag] = ConstBufF32(pc.dyn_va).v[d_base_h + lag];
        }
    }
    const uint rb_k = (pc.n_t - 1u) - t;
    const bool do_cell_store = (pc.cell_va != 0ul) && (rb_k < pc.cell_n_slots);

    float reg[4];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
        const uint d = k * 32u + lane;
        if (d < D) {
            const uint ch     = head * D + d;
            const uint p_base = seq * pc.past_nb2 + ch * pc.past_nb1;
            const uint w_base = ch * pc.w_nb1;
            const uint d_head = (pc.dyn_heads == pc.n_head) ? head : (ch / dyn_dim);
            const uint d_base = (has_dyn && !dyn_hoist) ? ((tok * pc.dyn_heads + d_head) * n_conv) : 0u;

            float x_cur = ConstBufF32(pc.cur_va).v[tok * n_ch + ch];
            float sum   = 0.0;
            for (uint lag = 0u; lag < n_conv; ++lag) {
                float x_lag = (lag == 0u) ? x_cur : (
                    (t >= lag)
                        ? ConstBufF32(pc.cur_va).v[(tok - lag) * n_ch + ch]
                        : ConstBufF32(pc.past_va).v[p_base + (n_hist - (lag - t))]);
                float wt = ConstBufF32(pc.w_va).v[w_base + (n_hist - lag)];
                if (dyn_hoist) {
                    wt += dyn_w[lag];
                } else if (has_dyn) {
                    wt += ConstBufF32(pc.dyn_va).v[d_base + lag];
                }
                sum += x_lag * wt;
            }

            if (do_cell_store) {
                uint lim    = min(n_hist, 8u);
                uint c_base = seq * pc.cell_nb1 + rb_k * pc.cell_slot_nb1 + ch * n_hist;
                for (uint s = 0u; s < lim; ++s) {
                    uint lag = (n_hist - 1u) - s;
                    float hv = (t >= lag)
                        ? ConstBufF32(pc.cur_va).v[(tok - lag) * n_ch + ch]
                        : ConstBufF32(pc.past_va).v[p_base + (n_hist - (lag - t))];
                    BufF32(pc.cell_va).v[c_base + s] = hv;
                }
            }

            float v = (x_cur + sum) * pc.res_scale + pc.res_bias;
            if (pc.scale_va != 0ul) {
                v *= ConstBufF32(pc.scale_va).v[ch];
            }
            reg[k] = v;
        } else {
            reg[k] = 0.0;
        }
    }

    if ((pc.flags & 3u) != 0u) {
        float s0 = subgroupAdd(reg[0] * reg[0]);
        float s1 = (D > 32u) ? subgroupAdd(reg[1] * reg[1]) : 0.0;
        float s2 = (D > 64u) ? subgroupAdd(reg[2] * reg[2]) : 0.0;
        float s3 = (D > 96u) ? subgroupAdd(reg[3] * reg[3]) : 0.0;
        float sum_sq = (s0 + s1) + (s2 + s3);
        if ((pc.flags & 1u) != 0u) {
            float inv_norm = 1.0 / max(sqrt(sum_sq), pc.param);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                precise float tv = reg[k] * inv_norm;
                reg[k] = tv * pc.param;
            }
        } else {
            float sc = inversesqrt(sum_sq / float(D) + pc.param);
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                reg[k] *= sc;
            }
        }
    }

    if (pc.tau_va != 0ul) {
        float tv = ConstBufF32(pc.tau_va).v[tok];
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            reg[k] *= tv;
        }
    }

    if ((pc.flags & 12u) != 0u) {
        const bool is_128 = (pc.flags & 8u) != 0u;
        const float fsc   = is_128 ? 0.08838834764831845 : 0.125;
        const uint el_w   = (D + 31u) >> 5u;

        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            if (k < el_w) reg[k] *= fsc;
        }
        [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                if (k < el_w) {
                    float a = reg[k];
                    float b = subgroupShuffleXor(a, h);
                    reg[k] = ((lane & h) == 0u) ? (a + b) : (b - a);
                }
            }
        }
        {
            float a0 = reg[0], a1 = reg[1];
            reg[0] = a0 + a1;
            reg[1] = a0 - a1;
        }
        if (el_w >= 4u) {
            float a2 = reg[2], a3 = reg[3];
            reg[2] = a2 + a3;
            reg[3] = a2 - a3;
        }
        if (is_128) {
            float b0 = reg[0], b1 = reg[1], b2 = reg[2], b3 = reg[3];
            reg[0] = b0 + b2;
            reg[1] = b1 + b3;
            reg[2] = b0 - b2;
            reg[3] = b1 - b3;
        }
    }

    if (pc.store_mode == 0u) {
        const uint d_base = (tok * pc.n_head + head) * D;
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint d = k * 32u + lane;
            if (d < D) {
                BufF32(pc.dst_va).v[d_base + d] = reg[k];
            }
        }
    } else {
        int64_t dst_row = (pc.ids_is_i64 != 0u)
            ? ConstBufI64(pc.ids_va + uint64_t(tok) * pc.i_nb0).v[0]
            : int64_t(ConstBufI32(pc.ids_va + uint64_t(tok) * pc.i_nb0).v[0]);
        if (dst_row < 0l) return;

        uint64_t d_row = pc.dst_va + uint64_t(dst_row) * pc.d_nb1;
        if (pc.store_mode == 1u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint d = k * 32u + lane;
                if (d < D) BufF32(d_row).v[head * D + d] = reg[k];
            }
        } else if (pc.store_mode == 2u) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                const uint d = k * 32u + lane;
                if (d < D) BufF16(d_row).v[head * D + d] = float16_t(reg[k]);
            }
        } else {
            const uint n_blks_head = D >> 5u;
            const uint blk_base    = head * n_blks_head;
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                if (k < n_blks_head) {
                    float v    = reg[k];
                    float amax = subgroupMax(abs(v));
                    float sc   = amax * (1.0 / 127.0);
                    float id   = (sc != 0.0) ? (1.0 / sc) : 0.0;
                    int   q    = clamp(int(round(v * id)), -127, 127);
                    uint64_t bva = d_row + uint64_t(blk_base + k) * 34ul;
                    if (lane == 0u) {
                        BufF16(bva).v[0] = float16_t(sc);
                    }
                    int q_hi = subgroupShuffleXor(q, 1u);
                    if ((lane & 1u) == 0u) {
                        BufU16(bva + 2ul).v[lane >> 1u] =
                            uint16_t((uint(q) & 0xFFu) | ((uint(q_hi) & 0xFFu) << 8u));
                    }
                }
            }
        }
    }
}
)GLSL";

struct sconv_prep_store_push {
    uint64_t past_va, cur_va, w_va, dyn_va, cell_va, scale_va, tau_va, ids_va, dst_va;
    uint32_t past_nb1, past_nb2, w_nb1, cell_nb1;
    uint32_t n_conv, head_dim, n_head, n_t, n_s, dyn_heads;
    uint32_t flags, store_mode, ids_is_i64, i_nb0, d_nb1;
    float    res_scale, res_bias, param;
    uint32_t cell_n_slots, cell_slot_nb1;
};
static_assert(sizeof(sconv_prep_store_push) <= AGX_MAX_PUSH_BYTES, "sconv_prep_store_push > 256B");

// Wave 10/12 Pre-Scan of Exact Active [kv_beg, kv_end) & All-Zero Interior [z_beg, z_end) Mask Tile Bounds
// Runs ONCE per unique 1-head mask in Wave 0 (2 dispatches total = 0.03 ms for all 48 Inkling 2 layers),
// with 128-bit uvec4 loads (64 KV/iter) + unlimited-n_kv span_no_holes + all-zero mask skip!
static const char * k_glsl_fa_mask_bounds = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 2) readonly  buffer ConstBufF16   { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly  buffer ConstBufF32   { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4  { vec4      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer BufUvec4W    { uvec4     v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t mask_va;
    uint64_t bounds_va;
    uint     n_kv;
    uint     n_tokens;
    uint     mask_nb1;
    uint     is_f16;
    uint     q_br;
    uint     _pad0;
} pc;

shared uint s_min[4];
shared uint s_max[4];
shared uint s_bits[4];
shared uint s_nz[4];

void main() {
    const uint q_br   = (pc.q_br > 16u) ? 32u : 16u;
    const uint q_tile = gl_WorkGroupID.x;
    const uint q0     = q_tile * q_br;
    const uint tid    = gl_LocalInvocationID.x;
    const uint sg     = tid >> 5u;
    const uint ql0    = tid >> 3u;       // 0..15
    const uint kl8    = (tid & 7u) * 8u; // 0, 8, 16, 24, 32, 40, 48, 56 (64 KV/iter!)

    uint my_min          = 0xFFFFFFFFu;
    uint my_max          = 0u;
    uint total_valid_t64 = 0u;
    uint z_min           = 0xFFFFFFFFu;
    uint z_max           = 0u;
    uint total_zero_t64  = 0u;

    const bool vec_f16  = (pc.is_f16 != 0u) && ((pc.mask_va & 15ul) == 0ul) && ((pc.mask_nb1 & 15u) == 0u);
    const bool vec_f32  = (pc.is_f16 == 0u) && ((pc.mask_va & 15ul) == 0ul) && ((pc.mask_nb1 & 15u) == 0u);
    const uint r_passes = (q_br > 16u) ? 2u : 1u;

    // 2048-KV chunks (32 x 64-KV tiles per chunk -> 1 uint32 bitmask, exact up to 1M+ ctx!)
    for (uint chunk0 = 0u; chunk0 < pc.n_kv; chunk0 += 2048u) {
        const uint chunk_end = min(chunk0 + 2048u, pc.n_kv);
        uint my_bits = 0u;
        uint my_nz   = 0u;
        for (uint rp = 0u; rp < r_passes; ++rp) {
            const uint q_row = q0 + ql0 + rp * 16u;
            if (q_row < pc.n_tokens) {
                const uint64_t rva = pc.mask_va + uint64_t(q_row) * uint64_t(pc.mask_nb1);
                for (uint kv0 = chunk0; kv0 < chunk_end; kv0 += 64u) {
                    const uint rem = pc.n_kv - kv0;
                    const uint tbit = 1u << ((kv0 - chunk0) >> 6u);
                    bool ok = false;
                    bool any_nz = false;
                    if (rem >= 64u && vec_f16) {
                        uvec4 p = ConstBufUvec4(rva + uint64_t(kv0 + kl8) * 2ul).v[0];
                        any_nz = (((p.x | p.y | p.z | p.w) & 0x7FFF7FFFu) != 0u);
                        if (!any_nz) {
                            ok = true; // all 8 elements are exact +/-0.0 -> guaranteed > -1e30!
                        } else {
                            vec4 m0 = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
                            vec4 m1 = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
                            ok = (m0.x > -1.0e30) || (m0.y > -1.0e30) || (m0.z > -1.0e30) || (m0.w > -1.0e30) ||
                                 (m1.x > -1.0e30) || (m1.y > -1.0e30) || (m1.z > -1.0e30) || (m1.w > -1.0e30);
                        }
                    } else if (rem >= 64u && vec_f32) {
                        const uint64_t cva = rva + uint64_t(kv0 + kl8) * 4ul;
                        vec4 m0 = ConstBufVec4(cva).v[0];
                        vec4 m1 = ConstBufVec4(cva).v[1];
                        ok = (m0.x > -1.0e30) || (m0.y > -1.0e30) || (m0.z > -1.0e30) || (m0.w > -1.0e30) ||
                             (m1.x > -1.0e30) || (m1.y > -1.0e30) || (m1.z > -1.0e30) || (m1.w > -1.0e30);
                        any_nz = any(notEqual(m0, vec4(0.0))) || any(notEqual(m1, vec4(0.0)));
                    } else {
                        if (rem < 64u) any_nz = true;
                        for (uint c = 0u; c < 8u; ++c) {
                            if (kl8 + c < rem) {
                                float v = (pc.is_f16 != 0u) ? float(ConstBufF16(rva).v[kv0 + kl8 + c])
                                                            : ConstBufF32(rva).v[kv0 + kl8 + c];
                                if (v > -1.0e30) ok = true;
                                if (v != 0.0) any_nz = true;
                            }
                        }
                    }
                    if (ok) {
                        my_min = min(my_min, kv0);
                        my_max = max(my_max, min(kv0 + 64u, pc.n_kv));
                        my_bits |= tbit;
                    }
                    if (any_nz) {
                        my_nz |= tbit;
                    }
                }
            }
        }
        uint b_or  = subgroupOr(my_bits);
        uint nz_or = subgroupOr(my_nz);
        if ((tid & 31u) == 0u) {
            s_bits[sg] = b_or;
            s_nz[sg]   = nz_or;
        }
        barrier();
        if (tid == 0u) {
            uint u_valid = s_bits[0] | s_bits[1] | s_bits[2] | s_bits[3];
            uint u_nz    = s_nz[0]   | s_nz[1]   | s_nz[2]   | s_nz[3];
            total_valid_t64 += uint(bitCount(u_valid));
            uint full_tiles = (chunk_end - chunk0) >> 6u;
            uint full_mask  = (full_tiles >= 32u) ? 0xFFFFFFFFu : ((1u << full_tiles) - 1u);
            uint u_zero     = (~u_nz) & full_mask;
            if (u_zero != 0u) {
                uint zf = chunk0 + uint(findLSB(u_zero)) * 64u;
                uint zl = chunk0 + (uint(findMSB(u_zero)) + 1u) * 64u;
                z_min = min(z_min, zf);
                z_max = max(z_max, zl);
                total_zero_t64 += uint(bitCount(u_zero));
            }
        }
        if (chunk_end < pc.n_kv) {
            barrier();
        }
    }

    uint sg_min = subgroupMin(my_min);
    uint sg_max = subgroupMax(my_max);
    if ((tid & 31u) == 0u) {
        s_min[sg] = sg_min;
        s_max[sg] = sg_max;
    }
    barrier();

    if (tid == 0u) {
        uint gmin  = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
        uint gmax  = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
        uint z_beg = 0u;
        uint z_end = 0u;
        if (gmin >= gmax) {
            gmin = pc.n_kv;
            gmax = 0u;
        } else {
            const uint span_tiles = ((gmax + 63u) >> 6u) - (gmin >> 6u);
            if (total_valid_t64 == span_tiles) {
                gmax |= 0x80000000u; // contiguous active 64-KV span (zero -INF hole tiles!)
            }
            if (z_min < z_max && total_zero_t64 == ((z_max - z_min) >> 6u)) {
                z_beg = z_min;
                z_end = z_max;
            }
        }
        BufUvec4W(pc.bounds_va).v[q_tile] = uvec4(gmin, gmax, z_beg, z_end);
    }
}
)GLSL";

struct fa_mask_bounds_push {
    uint64_t mask_va, bounds_va;
    uint32_t n_kv, n_tokens, mask_nb1, is_f16, q_br, _pad0;
};
static_assert(sizeof(fa_mask_bounds_push) <= AGX_MAX_PUSH_BYTES, "fa_mask_bounds_push > 256B");

static const char * k_glsl_router_topk_norm = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufI32 { int v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t logits_va;
    uint64_t bias_va;
    uint64_t ids_dst_va;
    uint64_t w_dst_va;
    uint     n_exp;
    uint     k_out;
    uint     n_tokens;
    uint     ids_nb1;
    float    norm_eps;
    float    w_scale;
} pc;

shared float s_prob[512];
shared float s_val[512];
shared int   s_idx[512];

void main() {
    const uint tok = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    if (tok >= pc.n_tokens || pc.n_exp == 0u || pc.k_out == 0u) return;

    const float neg_inf = uintBitsToFloat(0xFF800000u);
    uint n_pad = 1u;
    while (n_pad < pc.n_exp) n_pad <<= 1u;

    const uint l_base = tok * pc.n_exp;
    if (tid < n_pad) {
        if (tid < pc.n_exp) {
            float p = 1.0 / (1.0 + exp(-ConstBufF32(pc.logits_va).v[l_base + tid]));
            float s = (pc.bias_va != 0ul) ? (p + ConstBufF32(pc.bias_va).v[tid]) : p;
            s_prob[tid] = p;
            s_val[tid]  = s;
            s_idx[tid]  = int(tid);
        } else {
            s_prob[tid] = 0.0;
            s_val[tid]  = neg_inf;
            s_idx[tid]  = 0x7FFFFFFF;
        }
    }
    if (tid + 256u < n_pad) {
        uint e2 = tid + 256u;
        if (e2 < pc.n_exp) {
            float p = 1.0 / (1.0 + exp(-ConstBufF32(pc.logits_va).v[l_base + e2]));
            float s = (pc.bias_va != 0ul) ? (p + ConstBufF32(pc.bias_va).v[e2]) : p;
            s_prob[e2] = p;
            s_val[e2]  = s;
            s_idx[e2]  = int(e2);
        } else {
            s_prob[e2] = 0.0;
            s_val[e2]  = neg_inf;
            s_idx[e2]  = 0x7FFFFFFF;
        }
    }
    barrier();

    const uint half_n = n_pad >> 1u;
    for (uint k = 2u; k <= n_pad; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < half_n) {
                uint low_mask = j - 1u;
                uint lo = ((tid & ~low_mask) << 1u) | (tid & low_mask);
                uint hi = lo | j;
                bool asc_dir = ((lo & k) == 0u);
                float va = s_val[lo]; int ia = s_idx[lo];
                float vb = s_val[hi]; int ib = s_idx[hi];
                bool a_before_b = (va > vb || (va == vb && ia < ib));
                if (asc_dir ? (!a_before_b) : a_before_b) {
                    s_val[lo] = vb; s_idx[lo] = ib;
                    s_val[hi] = va; s_idx[hi] = ia;
                }
            }
            barrier();
        }
    }

    if (tid < 32u) {
        int   eid = (tid < pc.k_out) ? s_idx[tid] : 0;
        float p   = (tid < pc.k_out) ? s_prob[uint(eid)] : 0.0;
        float sp  = subgroupAdd(p);
        float inv = pc.w_scale / (sp + pc.norm_eps);
        if (tid < pc.k_out) {
            BufI32(pc.ids_dst_va).v[tok * pc.ids_nb1 + tid] = eid;
            BufF32(pc.w_dst_va).v[tok * pc.k_out + tid]     = p * inv;
        }
    }
}
)GLSL";

struct router_topk_norm_push {
    uint64_t logits_va, bias_va, ids_dst_va, w_dst_va;
    uint32_t n_exp, k_out, n_tokens, ids_nb1;
    float    norm_eps, w_scale;
};
static_assert(sizeof(router_topk_norm_push) <= AGX_MAX_PUSH_BYTES, "router_topk_norm_push > 256B");

static const char * k_glsl_rel_bias_gather = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

// Wave 43 specialized rel_bias_gather:
//   BIAS_WTYPE: 0=F32, 1=F16, 2=BF16, 3=Q8_0_RAW
//   VEC4_F16:   1=vec4 F16 fastpath, 0=scalar generic path
#ifndef BIAS_WTYPE
#define BIAS_WTYPE 1
#endif
#ifndef VEC4_F16
#define VEC4_F16 1
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer BufUvec2W { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufIvec4 { ivec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufUvec2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufUvec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t rcur_va;
    uint64_t bias_va;
    uint64_t sinks_va;
    uint64_t rel_pos_va;
    uint64_t mask_va;    // optional [n_kv, n_t, mask_ne2, mask_ne3] F16/F32
    uint64_t dst_va;
    uint64_t bounds_va;  // optional Wave-0 uvec2[n_q_tiles] active [kv_beg, kv_end) bounds!
    uint     n_rel;
    uint     n_extent;
    uint     n_kv;
    uint     n_head;
    uint     n_t;
    uint     n_stream;
    uint     bias_wtype; // 0=F32, 1=F16, 2=BF16, 3=Q8_0_RAW
    uint     bias_nb1;   // bytes
    uint     rpos_nb0;   // bytes
    uint     rpos_nb1;   // bytes
    uint     mask_ne2;   // 1 or n_head
    uint     mask_ne3;   // 1 or n_stream
    uint     flags;      // bit0=mask_is_f16, bit1=dst_is_f16, bit2=vec4_f16_fastpath
    uint     pad0;
} pc;

shared float s_r[64];
shared vec4  s_r4[16];
shared float s_sink;

float eval_rel_dot(int dist) {
    if (dist < 0 || uint(dist) >= pc.n_extent) return 0.0;
    uint64_t row_va = pc.bias_va + uint64_t(dist) * uint64_t(pc.bias_nb1);
    float acc = 0.0;
#if BIAS_WTYPE == 0
    if (((pc.n_rel & 3u) == 0u) && ((row_va & 15ul) == 0ul)) {
        const uint n4 = pc.n_rel >> 2u;
        ConstBufVec4 rb = ConstBufVec4(row_va);
        for (uint g = 0u; g < n4; ++g) {
            acc += dot(rb.v[g], s_r4[g]);
        }
    } else {
        for (uint k = 0u; k < pc.n_rel; ++k) {
            acc += ConstBufF32(row_va).v[k] * s_r[k];
        }
    }
#elif BIAS_WTYPE == 1
    if (((pc.n_rel & 3u) == 0u) && ((row_va & 7ul) == 0ul)) {
        const uint n4 = pc.n_rel >> 2u;
        ConstBufUvec2 rb = ConstBufUvec2(row_va);
        for (uint g = 0u; g < n4; ++g) {
            uvec2 p = rb.v[g];
            acc += dot(vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y)), s_r4[g]);
        }
    } else {
        for (uint k = 0u; k < pc.n_rel; ++k) {
            acc += unpackHalf2x16(uint(ConstBufU16(row_va).v[k])).x * s_r[k];
        }
    }
#elif BIAS_WTYPE == 2
    if (((pc.n_rel & 3u) == 0u) && ((row_va & 7ul) == 0ul)) {
        const uint n4 = pc.n_rel >> 2u;
        ConstBufUvec2 rb = ConstBufUvec2(row_va);
        for (uint g = 0u; g < n4; ++g) {
            uvec2 p = rb.v[g];
            vec4 w = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
            acc += dot(w, s_r4[g]);
        }
    } else {
        for (uint k = 0u; k < pc.n_rel; ++k) {
            acc += uintBitsToFloat(uint(ConstBufU16(row_va).v[k]) << 16u) * s_r[k];
        }
    }
#else
    uint n_blks = pc.n_rel >> 5u;
    for (uint b = 0u; b < n_blks; ++b) {
        uint64_t bva = row_va + uint64_t(b) * 34ul;
        float d = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x;
        float p = 0.0;
        uint bk = b << 5u;
        ConstBufU16 qb = ConstBufU16(bva + 2ul);
        [[dont_unroll]] for (uint j = 0u; j < 16u; ++j) {
            int pair = int(qb.v[j]);
            p += float(bitfieldExtract(pair, 0, 8)) * s_r[bk + (j << 1u)];
            p += float(bitfieldExtract(pair, 8, 8)) * s_r[bk + (j << 1u) + 1u];
        }
        acc += d * p;
    }
#endif
    return acc;
}

void main() {
    const uint tid   = gl_LocalInvocationID.x;
    const uint kv    = gl_GlobalInvocationID.x;
    const uint h     = gl_WorkGroupID.y;
    const uint tok   = gl_WorkGroupID.z;
    const uint n_tok = pc.n_t * pc.n_stream;
    if (h >= pc.n_head || tok >= n_tok) return;

    uint bnd_beg = 0u;
    uint bnd_end = pc.n_kv;
    if (pc.bounds_va != 0ul) {
        uvec4 bnd = ConstBufUvec4(pc.bounds_va).v[tok >> 4u];
        bnd_beg = bnd.x;
        bnd_end = bnd.y & 0x7FFFFFFFu;
#if VEC4_F16 == 1
        const uint wg_span = 512u;
#else
        const uint wg_span = 128u;
#endif
        const uint wg_kv0  = gl_WorkGroupID.x * wg_span;
        if (bnd_beg >= bnd_end || wg_kv0 + wg_span <= bnd_beg || wg_kv0 >= bnd_end) {
            return;
        }
    }

    const uint r_base = (tok * pc.n_head + h) * pc.n_rel;
    if (tid < pc.n_rel) {
        s_r[tid] = ConstBufF32(pc.rcur_va).v[r_base + tid];
    }
#if BIAS_WTYPE != 3
    if (tid < (pc.n_rel >> 2u)) {
        const uint rb = r_base + (tid << 2u);
        ConstBufF32 rcf = ConstBufF32(pc.rcur_va);
        s_r4[tid] = vec4(rcf.v[rb], rcf.v[rb + 1u], rcf.v[rb + 2u], rcf.v[rb + 3u]);
    }
#endif
    if (tid == 0u) {
        s_sink = ConstBufF32(pc.sinks_va).v[tok * pc.n_head + h];
    }
    barrier();

    const uint m = (pc.n_stream == 1u) ? tok : (tok % pc.n_t);
    const uint s = (pc.n_stream == 1u) ? 0u  : (tok / pc.n_t);

#if VEC4_F16 == 1
    const uint n_kv4 = pc.n_kv >> 2u;
    if (kv >= n_kv4 || (kv << 2u) + 4u <= bnd_beg || (kv << 2u) >= bnd_end) return;
    const uint out4 = (((s * pc.n_head + h) * pc.n_t + m) * n_kv4) + kv;
    const uint hm = (pc.mask_ne2 > 1u) ? h : 0u;
    const uint sm = (pc.mask_ne3 > 1u) ? s : 0u;
    const uint m4 = (((sm * pc.mask_ne2 + hm) * pc.n_t + m) * n_kv4) + kv;
    vec4 mv;
    if ((pc.flags & 1u) != 0u) {
        uvec2 mp = ConstBufUvec2(pc.mask_va).v[m4];
        mv = vec4(unpackHalf2x16(mp.x), unpackHalf2x16(mp.y));
    } else {
        mv = ConstBufVec4(pc.mask_va).v[m4];
    }
    if (mv.x < -1.0e30 && mv.y < -1.0e30 && mv.z < -1.0e30 && mv.w < -1.0e30) {
        BufUvec2W(pc.dst_va).v[out4] = uvec2(0xFC00FC00u, 0xFC00FC00u);
        return;
    }
    ivec4 d4 = ConstBufIvec4(pc.rel_pos_va + uint64_t(tok) * pc.rpos_nb1).v[kv];
    vec4 ov = mv;
    [[dont_unroll]] for (uint j = 0u; j < 4u; ++j) {
        float m_j = mv[j];
        if (m_j >= -1.0e30) {
            ov[j] = (eval_rel_dot(d4[j]) - s_sink) + m_j;
        }
    }
    BufUvec2W(pc.dst_va).v[out4] = uvec2(packHalf2x16(ov.xy), packHalf2x16(ov.zw));
#else
    if (kv >= pc.n_kv || kv < bnd_beg || kv >= bnd_end) return;

    const uint out_idx = ((s * pc.n_head + h) * pc.n_t + m) * pc.n_kv + kv;
    const bool dst_f16 = (pc.flags & 2u) != 0u;

    float mask_v = 0.0;
    if (pc.mask_va != 0ul) {
        const uint hm = (pc.mask_ne2 > 1u) ? h : 0u;
        const uint sm = (pc.mask_ne3 > 1u) ? s : 0u;
        const uint m_idx = ((sm * pc.mask_ne2 + hm) * pc.n_t + m) * pc.n_kv + kv;
        mask_v = ((pc.flags & 1u) != 0u)
            ? float(ConstBufF16(pc.mask_va).v[m_idx])
            : ConstBufF32(pc.mask_va).v[m_idx];
        if (mask_v < -1.0e30) {
            if (dst_f16) BufF16(pc.dst_va).v[out_idx] = float16_t(mask_v);
            else         BufF32(pc.dst_va).v[out_idx] = mask_v;
            return;
        }
    }

    int dist = (pc.rpos_nb0 == 4u)
        ? ConstBufI32(pc.rel_pos_va + uint64_t(tok) * pc.rpos_nb1).v[kv]
        : ConstBufI32(pc.rel_pos_va + uint64_t(tok) * pc.rpos_nb1 + uint64_t(kv) * pc.rpos_nb0).v[0];
    float acc = eval_rel_dot(dist);

    float out_v = (acc - s_sink) + mask_v;
    if (dst_f16) BufF16(pc.dst_va).v[out_idx] = float16_t(out_v);
    else         BufF32(pc.dst_va).v[out_idx] = out_v;
#endif
}
)GLSL";

struct rel_bias_gather_push {
    uint64_t rcur_va, bias_va, sinks_va, rel_pos_va, mask_va, dst_va, bounds_va;
    uint32_t n_rel, n_extent, n_kv, n_head, n_t, n_stream, bias_wtype, bias_nb1, rpos_nb0, rpos_nb1;
    uint32_t mask_ne2, mask_ne3, flags, pad0;
};
static_assert(sizeof(rel_bias_gather_push) <= AGX_MAX_PUSH_BYTES, "rel_bias_gather_push > 256B");

