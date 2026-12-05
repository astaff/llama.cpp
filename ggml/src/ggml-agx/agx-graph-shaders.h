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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer BufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t d_va;
    uint64_t c_va; // optional 3rd operand for op_kind==6: c + a * sigmoid(b)
    uint     ne0, ne1, ne2, ne3;
    uint     ne00, ne01, ne02, ne03;
    uint     ne10, ne11, ne12, ne13;
    uint     nb00, nb01, nb02, nb03; // in floats (bytes / 4)
    uint     nb10, nb11, nb12, nb13; // in floats
    uint     nb0,  nb1,  nb2,  nb3;  // in floats
    uint     op_kind; // low 8 bits: 0=ADD,1=SUB,2=MUL,3=DIV,4=(a+b)*p0+p1,5=a*sigmoid(b),6=c+a*sigmoid(b); 0x100=flat vec4; 0x200=3D bcast vec4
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
        else if (op == 5u) r = a / (vec4(1.0) + exp(-b));
        else               r = ConstBufVec4(pc.c_va).v[out_off4] + a / (vec4(1.0) + exp(-b));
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
    else if (pc.op_kind == 5u) r = a / (1.0 + exp(-b));
    else                       r = ConstBufF32(pc.c_va).v[d_idx] + a / (1.0 + exp(-b));
    BufF32(pc.d_va).v[d_idx] = r;
}
)GLSL";

struct bin_op_push {
    uint64_t a_va, b_va, d_va, c_va;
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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t a_va;
    uint64_t d_va;
    uint64_t d2_va; // optional full scaled output for op_kind==32 (SCALE + split SILU)
    uint     ne0, ne1, ne2, ne3;
    uint     nb00, nb01, nb02, nb03;
    uint     nb0,  nb1,  nb2,  nb3;
    uint     op_kind;
    uint     total;
    float    p0;
    float    p1;
    uint     split_n;
    uint     d2_nb1;
} pc;

// op_kind codes:
// 0=SCALE(x*p0+p1), 1=CLAMP(p0,p1), 2=SQR, 3=SQRT, 4=LOG, 5=SIN, 6=COS, 7=FILL(p0),
// 10=ABS, 11=SGN, 12=NEG, 13=STEP, 14=TANH, 15=ELU, 16=RELU, 17=SIGMOID,
// 18=GELU, 19=GELU_QUICK, 20=SILU, 21=EXP, 22=EXPM1, 23=SOFTPLUS, 24=GELU_ERF,
// 25=FLOOR, 26=CEIL, 27=ROUND, 28=TRUNC, 29=HARDSWISH, 30=HARDSIGMOID,
// 31=SILU(x*p0+p1), 32=2D SCALE(x*p0+p1)->d2_va + SILU(first split_n)->d_va
float erf_approx(float x) {
    float s = (x < 0.0) ? -1.0 : 1.0;
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

void main() {
    if (pc.op_kind == 32u) {
        const uint i1 = gl_WorkGroupID.y;
        if (i1 >= pc.ne1) return;
        const uint a_row  = i1 * pc.nb01;
        const uint d_row  = i1 * pc.nb1;
        const uint d2_row = i1 * pc.d2_nb1;
        if (pc.ne0 <= 1024u) {
            for (uint i0 = gl_LocalInvocationID.x; i0 < pc.ne0; i0 += 256u) {
                float y = ConstBufF32(pc.a_va).v[a_row + i0] * pc.p0 + pc.p1;
                if (pc.d2_va != 0ul) {
                    BufF32(pc.d2_va).v[d2_row + i0] = y;
                }
                if (i0 < pc.split_n) {
                    BufF32(pc.d_va).v[d_row + i0] = y / (1.0 + exp(-y));
                }
            }
        } else {
            const uint i0 = gl_GlobalInvocationID.x;
            if (i0 < pc.ne0) {
                float y = ConstBufF32(pc.a_va).v[a_row + i0] * pc.p0 + pc.p1;
                if (pc.d2_va != 0ul) {
                    BufF32(pc.d2_va).v[d2_row + i0] = y;
                }
                if (i0 < pc.split_n) {
                    BufF32(pc.d_va).v[d_row + i0] = y / (1.0 + exp(-y));
                }
            }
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

    uint d_idx = i0 * pc.nb0 + i1 * pc.nb1 + i2 * pc.nb2 + i3 * pc.nb3;
    if (pc.op_kind == 7u) {
        BufF32(pc.d_va).v[d_idx] = pc.p0;
        return;
    }
    if (pc.op_kind == 8u) {
        BufF32(pc.d_va).v[d_idx] = pc.p0 + float(idx) * pc.p1;
        return;
    }
    if (pc.op_kind == 9u) {
        BufU16(pc.d_va).v[d_idx] = uint16_t(packHalf2x16(vec2(pc.p0, 0.0)) & 0xFFFFu);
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
        case 31u: { float y = x * pc.p0 + pc.p1; r = y / (1.0 + exp(-y)); } break;
        default:  r = x; break;
    }
    BufF32(pc.d_va).v[d_idx] = r;
}
)GLSL";

struct unary_op_push {
    uint64_t a_va, d_va, d2_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t nb00, nb01, nb02, nb03;
    uint32_t nb0, nb1, nb2, nb3;
    uint32_t op_kind, total;
    float    p0, p1;
    uint32_t split_n, d2_nb1;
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
    uint64_t w_va; // optional 1D [ne0] or 2D [ne0, ne1] weight for fused RMS_NORM * w
    uint64_t z_va; // optional sigmoid gate tensor for fused RMS_NORM * w * sigmoid(z)
    uint     ne0, ne1, ne2, ne3;
    uint     nb01, nb02, nb03; // floats
    uint     nb1,  nb2,  nb3;  // floats
    uint     op_kind; // 0=RMS_NORM, 1=LAYER_NORM, 2=L2_NORM(exact 1/max(||x||,eps)), 3=SUM_ROWS, 4=MEAN, 5=CUMSUM, 6=ARGMAX, 7=ROW_SUM_NORM(x/(sum+eps)*scale)
    float    eps;
    float    scale;   // for op_kind==0: optional extra multiplier when != 0.0
    uint     nb00;    // element stride along dim 0 in floats (0 or 1 = contiguous)
    uint     w_nb1;   // weight dim-1 stride in floats (0 for 1D weight, w->nb[1]/4 for 2D [ne0, ne1])
    uint     nbz1, nbz2, nbz3; // gate z strides in floats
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
        // RMS_NORM (with optional 1D/2D weight multiply, optional scale, optional sigmoid(z) gate, & dim-0 stride)
        const uint s0     = (pc.nb00 > 1u) ? pc.nb00 : 1u;
        const uint w_base = i1 * pc.w_nb1;
        const uint z_base = i1 * pc.nbz1 + i2 * pc.nbz2 + i3 * pc.nbz3;
        const bool v4_ok  = (s0 == 1u) && ((D & 3u) == 0u) && (((a_base | d_base) & 3u) == 0u) &&
                            (((pc.a_va | pc.d_va | pc.w_va | pc.z_va) & 15ul) == 0ul) &&
                            (pc.w_va == 0ul || (w_base & 3u) == 0u) &&
                            (pc.z_va == 0ul || (z_base & 3u) == 0u);
        if (v4_ok) {
            const uint D4 = D >> 2u;
            const uint a4 = a_base >> 2u;
            const uint d4 = d_base >> 2u;
            const uint w4 = w_base >> 2u;
            const uint z4 = z_base >> 2u;
            ConstBufVec4 ab = ConstBufVec4(pc.a_va);
            BufVec4      db = BufVec4(pc.d_va);
            if (D4 <= 32u) {
                // Single-subgroup zero-barrier fastpath for head norms (D <= 128)!
                if (tid < 32u) {
                    vec4 x = (tid < D4) ? ab.v[a4 + tid] : vec4(0.0);
                    float ss = subgroupAdd(dot(x, x));
                    float sc = inversesqrt(ss / float(D) + pc.eps);
                    if (pc.scale != 0.0) sc *= pc.scale;
                    if (tid < D4) {
                        vec4 out_v = x * sc;
                        if (pc.w_va != 0ul) out_v *= ConstBufVec4(pc.w_va).v[w4 + tid];
                        if (pc.z_va != 0ul) {
                            vec4 zv = ConstBufVec4(pc.z_va).v[z4 + tid];
                            out_v *= (vec4(1.0) / (vec4(1.0) + exp(-zv)));
                        }
                        db.v[d4 + tid] = out_v;
                    }
                }
                return;
            }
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
                if (pc.scale != 0.0) sc *= pc.scale;
                if (pc.w_va != 0ul && pc.z_va != 0ul) {
                    ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                    ConstBufVec4 zb = ConstBufVec4(pc.z_va);
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint i = tid + k * 256u;
                        if (i < D4) {
                            vec4 zv = zb.v[z4 + i];
                            db.v[d4 + i] = ((rx[k] * sc) * wb.v[w4 + i]) / (vec4(1.0) + exp(-zv));
                        }
                    }
                } else if (pc.w_va != 0ul) {
                    ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint i = tid + k * 256u;
                        if (i < D4) db.v[d4 + i] = (rx[k] * sc) * wb.v[w4 + i];
                    }
                } else if (pc.z_va != 0ul) {
                    ConstBufVec4 zb = ConstBufVec4(pc.z_va);
                    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint i = tid + k * 256u;
                        if (i < D4) db.v[d4 + i] = (rx[k] * sc) / (vec4(1.0) + exp(-zb.v[z4 + i]));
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
            if (pc.scale != 0.0) sc *= pc.scale;
            if (pc.w_va != 0ul && pc.z_va != 0ul) {
                ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                ConstBufVec4 zb = ConstBufVec4(pc.z_va);
                for (uint i = tid; i < D4; i += 256u) {
                    db.v[d4 + i] = ((ab.v[a4 + i] * sc) * wb.v[w4 + i]) / (vec4(1.0) + exp(-zb.v[z4 + i]));
                }
            } else if (pc.w_va != 0ul) {
                ConstBufVec4 wb = ConstBufVec4(pc.w_va);
                for (uint i = tid; i < D4; i += 256u) {
                    db.v[d4 + i] = (ab.v[a4 + i] * sc) * wb.v[w4 + i];
                }
            } else if (pc.z_va != 0ul) {
                ConstBufVec4 zb = ConstBufVec4(pc.z_va);
                for (uint i = tid; i < D4; i += 256u) {
                    db.v[d4 + i] = (ab.v[a4 + i] * sc) / (vec4(1.0) + exp(-zb.v[z4 + i]));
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
        if (pc.scale != 0.0) sc *= pc.scale;
        for (uint i = tid; i < D; i += 256u) {
            float xv = (s0 == 1u) ? ConstBufF32(pc.a_va).v[a_base + i]
                                  : ConstBufF32(pc.a_va).v[a_base + i * s0];
            float out_v = xv * sc;
            if (pc.w_va != 0ul) out_v *= ConstBufF32(pc.w_va).v[w_base + i];
            if (pc.z_va != 0ul) out_v /= (1.0 + exp(-ConstBufF32(pc.z_va).v[z_base + i]));
            BufF32(pc.d_va).v[d_base + i] = out_v;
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
    } else if (pc.op_kind == 8u) {
        // QSA K-pool mean (ne2 slices per row) + weighted RMSNorm:
        //   row = gl_WorkGroupID.x in [0, ne1); slices k in [0, ne2) at a_va[(row*ne2 + k)*D + i]
        const uint kpool = pc.ne2;
        const bool v4_ok = ((D & 3u) == 0u) && (((pc.a_va | pc.d_va | pc.w_va) & 15ul) == 0ul);
        if (v4_ok && (D >> 2u) <= 32u) {
            const uint D4 = D >> 2u;
            if (tid < 32u) {
                vec4 acc = vec4(0.0);
                if (tid < D4) {
                    ConstBufVec4 ab = ConstBufVec4(pc.a_va);
                    for (uint k = 0u; k < kpool; ++k) {
                        acc += ab.v[(row * kpool + k) * D4 + tid];
                    }
                    acc *= pc.scale;
                }
                float ss = subgroupAdd(dot(acc, acc));
                float sc = inversesqrt(ss / float(D) + pc.eps);
                if (tid < D4) {
                    vec4 out_v = acc * sc;
                    if (pc.w_va != 0ul) out_v *= ConstBufVec4(pc.w_va).v[tid];
                    BufVec4(pc.d_va).v[row * D4 + tid] = out_v;
                }
            }
            return;
        }
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float acc = 0.0;
            for (uint k = 0u; k < kpool; ++k) {
                acc += ConstBufF32(pc.a_va).v[(row * kpool + k) * D + i];
            }
            float x = acc * pc.scale;
            ss += x * x;
        }
        float sc = inversesqrt(wg_sum(ss, sg_id, lane_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) {
            float acc = 0.0;
            for (uint k = 0u; k < kpool; ++k) {
                acc += ConstBufF32(pc.a_va).v[(row * kpool + k) * D + i];
            }
            float out_v = (acc * pc.scale) * sc;
            if (pc.w_va != 0ul) out_v *= ConstBufF32(pc.w_va).v[i];
            BufF32(pc.d_va).v[row * D + i] = out_v;
        }
    }
}
)GLSL";

struct row_reduce_push {
    uint64_t a_va, d_va, w_va, z_va;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t nb01, nb02, nb03;
    uint32_t nb1, nb2, nb3;
    uint32_t op_kind;
    float    eps;
    float    scale;
    uint32_t nb00;
    uint32_t w_nb1;
    uint32_t nbz1, nbz2, nbz3;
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
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ConstBufU8 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufU32 { uint v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t ids_va;
    uint64_t dst_va;
    uint     ne0, ne1, ne2, ne3;       // dst shape
    uint     s_nb1, s_nb2, s_nb3;      // bytes
    uint     i_nb0, i_nb1, i_nb2;      // bytes
    uint     d_nb1, d_nb2, d_nb3;      // bytes
    uint     wtype;                    // 0=F32, 1=F16, 2=BF16, 3=Q8_0_RAW, 4=Q8_0_8BLK, 5=I32, 6=Q4_0, 7=Q4_K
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
    } else if (pc.wtype == 6u) {
        uint blk = col >> 5u, off = col & 31u;
        uint64_t bva = s_row + uint64_t(blk) * 18ul;
        float d = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x;
        uint qb = uint(ConstBufU8(bva + 2ul).v[off & 15u]);
        int q = (off < 16u) ? (int(qb & 0xFu) - 8) : (int(qb >> 4u) - 8);
        v = d * float(q);
    } else if (pc.wtype == 7u) {
        uint blk = col >> 8u, k256 = col & 255u;
        uint64_t bva = s_row + uint64_t(blk) * 144ul;
        vec2 dd = unpackHalf2x16(ConstBufU32(bva).v[0]);
        uint sc0 = ConstBufU32(bva + 4ul).v[0];
        uint sc1 = ConstBufU32(bva + 4ul).v[1];
        uint sc2 = ConstBufU32(bva + 4ul).v[2];
        uint chunk = k256 >> 6u, sh = (k256 >> 5u) & 1u, pos = k256 & 31u;
        uint j = chunk * 2u + sh;
        uint qsc, qmn;
        if (j < 4u) {
            qsc = (sc0 >> (j * 8u)) & 0x3Fu;
            qmn = (sc1 >> (j * 8u)) & 0x3Fu;
        } else {
            uint kk = j - 4u;
            uint bhi = (sc2 >> (kk * 8u)) & 0xFFu;
            uint bs0 = (sc0 >> (kk * 8u)) & 0xFFu;
            uint bs1 = (sc1 >> (kk * 8u)) & 0xFFu;
            qsc = (bhi & 0x0Fu) | ((bs0 >> 6u) << 4u);
            qmn = (bhi >> 4u)   | ((bs1 >> 6u) << 4u);
        }
        uint qb = uint(ConstBufU8(bva + 16ul).v[chunk * 32u + pos]);
        float q = float(sh == 0u ? (qb & 0xFu) : (qb >> 4u));
        v = fma(dd.x * float(qsc), q, -dd.y * float(qmn));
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
    uint     d_ne1;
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
        if (dst_row < 0l || (pc.d_ne1 != 0u && uint64_t(dst_row) >= uint64_t(pc.d_ne1))) return;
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
        if (dst_row < 0l || (pc.d_ne1 != 0u && uint64_t(dst_row) >= uint64_t(pc.d_ne1))) return;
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
    if (dst_row < 0l || (pc.d_ne1 != 0u && uint64_t(dst_row) >= uint64_t(pc.d_ne1))) return;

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
    uint32_t s1_nb1, s2_nb1, s3_nb1, d_ne1;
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
    uint     mode; // bit 1 = NEOX, bit 3 = MROPE, bit 5 = IMROPE
    float    theta_scale;
    float    freq_scale;
    float    attn_factor;
    uint     n_offs;
    uint     sec0, sec1, sec2, sec3;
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

    uint k0 = pair * 2u;
    bool is_vision = (pc.mode == 24u);
    if (!is_vision && (k0 < pc.n_offs || k0 >= pc.n_offs + pc.n_dims)) {
        BufF32(pc.dst_va).v[d_base + k0]      = ConstBufF32(pc.src_va).v[s_base + k0];
        BufF32(pc.dst_va).v[d_base + k0 + 1u] = ConstBufF32(pc.src_va).v[s_base + k0 + 1u];
        return;
    }

    uint iw = is_vision ? k0 : (k0 - pc.n_offs);
    uint p_idx = iw >> 1u;
    bool is_mrope  = (pc.mode & 8u)  != 0u;
    bool is_imrope = (pc.mode & 32u) != 0u;
    bool is_neox   = ((pc.mode & 2u) != 0u) || is_mrope;

    uint i0 = is_vision ? p_idx : (is_neox ? (pc.n_offs + p_idx) : k0);
    uint i1 = is_vision ? (p_idx + pc.n_dims) : (is_neox ? (pc.n_offs + p_idx + (pc.n_dims >> 1u)) : (k0 + 1u));

    uint pos_idx  = i2;
    uint freq_exp = p_idx;
    if (is_mrope) {
        uint sect_dims = pc.sec0 + pc.sec1 + pc.sec2 + pc.sec3;
        uint sector = (sect_dims > 0u) ? (p_idx % sect_dims) : 0u;
        if (is_imrope) {
            if      (sector % 3u == 1u && sector < 3u * pc.sec1) pos_idx = i2 + pc.ne2 * 1u;
            else if (sector % 3u == 2u && sector < 3u * pc.sec2) pos_idx = i2 + pc.ne2 * 2u;
            else if (sector % 3u == 0u && sector < 3u * pc.sec0) pos_idx = i2;
            else                                                 pos_idx = i2 + pc.ne2 * 3u;
        } else {
            if (sector < pc.sec0) {
                pos_idx = i2;
                if (is_vision) freq_exp = sector;
            } else if (sector < pc.sec0 + pc.sec1) {
                pos_idx = i2 + pc.ne2 * 1u;
                if (is_vision) freq_exp = sector - pc.sec0;
            } else if (sector < pc.sec0 + pc.sec1 + pc.sec2) {
                pos_idx = i2 + pc.ne2 * 2u;
                if (is_vision) freq_exp = sector - (pc.sec0 + pc.sec1);
            } else {
                pos_idx = i2 + pc.ne2 * 3u;
                if (is_vision) freq_exp = sector - (pc.sec0 + pc.sec1 + pc.sec2);
            }
        }
    }

    float pos   = float(ConstBufI32(pc.pos_va).v[pos_idx]);
    float freq  = pow(pc.theta_scale, float(freq_exp)) * pc.freq_scale;
    if (pc.freq_va != 0ul) {
        freq /= ConstBufF32(pc.freq_va).v[p_idx];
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
    uint32_t n_offs;
    uint32_t sec0, sec1, sec2, sec3;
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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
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
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer BufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer BufU16 { uint16_t v[]; };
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
    uint     flags; // bit 0: use_softmax (else sigmoid); bit 1: clamp max(sum, norm_eps) (else sum + norm_eps)
    uint     pad0;
} pc;

shared float s_prob[512];
shared float s_val[512];
shared int   s_idx[512];
shared float s_red[8];

void main() {
    const uint tok = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    if (tok >= pc.n_tokens || pc.n_exp == 0u || pc.k_out == 0u) return;

    const float neg_inf = uintBitsToFloat(0xFF800000u);
    uint n_pad = 1u;
    while (n_pad < pc.n_exp) n_pad <<= 1u;

    const uint l_base = tok * pc.n_exp;
    if ((pc.flags & 1u) != 0u) {
        // Exact SOFTMAX over [0, n_exp)
        const uint sg = tid >> 5u;
        const uint ln = tid & 31u;
        float x0 = (tid < pc.n_exp) ? ConstBufF32(pc.logits_va).v[l_base + tid] : neg_inf;
        float x1 = (tid + 256u < pc.n_exp) ? ConstBufF32(pc.logits_va).v[l_base + tid + 256u] : neg_inf;
        float lm = subgroupMax(max(x0, x1));
        if (ln == 0u) s_red[sg] = lm;
        barrier();
        if (sg == 0u) {
            float v = (ln < 8u) ? s_red[ln] : neg_inf;
            float t = subgroupMax(v);
            if (ln == 0u) s_red[0] = t;
        }
        barrier();
        const float max_l = s_red[0];
        barrier();

        float e0 = (tid < pc.n_exp) ? exp(x0 - max_l) : 0.0;
        float e1 = (tid + 256u < pc.n_exp) ? exp(x1 - max_l) : 0.0;
        float ls = subgroupAdd(e0 + e1);
        if (ln == 0u) s_red[sg] = ls;
        barrier();
        if (sg == 0u) {
            float v = (ln < 8u) ? s_red[ln] : 0.0;
            float t = subgroupAdd(v);
            if (ln == 0u) s_red[0] = t;
        }
        barrier();
        const float inv_sum = (s_red[0] > 0.0) ? (1.0 / s_red[0]) : 0.0;

        if (tid < n_pad) {
            if (tid < pc.n_exp) {
                float p = e0 * inv_sum;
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
                float p = e1 * inv_sum;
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
    } else {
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
        int   eid   = (tid < pc.k_out) ? s_idx[tid] : 0;
        float p     = (tid < pc.k_out) ? s_prob[uint(eid)] : 0.0;
        float sp    = subgroupAdd(p);
        float denom = ((pc.flags & 2u) != 0u) ? max(sp, pc.norm_eps) : (sp + pc.norm_eps);
        float inv   = pc.w_scale / denom;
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
    uint32_t flags, pad0;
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

// ----------------------------------------------------------------------------
// 26. Qwen4 / DeepSeek-V4 Hyper-Connections Pre (Gated & Ungated, hc = 4)
// ----------------------------------------------------------------------------
static const char * k_glsl_dsv4_hc_pre = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)          buffer BufVec4      { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t d_va;
    uint     n_embd;
    uint     n_tokens;
    uint     nbx0, nbx1, nbx2;
    uint     nbw0, nbw1, nbw2;
    uint     nbd0, nbd1;
    uint     gated; // bit 0: gated sigmoid(w); bit 1: vec4 contiguous fastpath
    float    scale;
} pc;

shared float sh_w[4];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint it  = gl_WorkGroupID.y;
    if (it >= pc.n_tokens) return;

    const bool is_gated = (pc.gated & 1u) != 0u;
    if (!is_gated) {
        if (tid < 4u) {
            sh_w[tid] = ConstBufF32(pc.w_va).v[tid * pc.nbw0 + it * pc.nbw1];
        }
        barrier();
    }

    if ((pc.gated & 2u) != 0u) {
        const uint i4 = gl_WorkGroupID.x * 256u + tid;
        const uint n4 = pc.n_embd >> 2u;
        if (i4 >= n4) return;
        const uint xb4  = (it * pc.nbx2) >> 2u;
        const uint xs14 = pc.nbx1 >> 2u;
        const uint wb4  = (it * pc.nbw2) >> 2u;
        const uint ws14 = pc.nbw1 >> 2u;
        const uint db4  = (it * pc.nbd1) >> 2u;
        ConstBufVec4 xb_buf = ConstBufVec4(pc.x_va);
        ConstBufVec4 wb_buf = ConstBufVec4(pc.w_va);
        vec4 res = vec4(0.0);
        for (uint ih = 0u; ih < 4u; ++ih) {
            vec4 xv = xb_buf.v[xb4 + ih * xs14 + i4];
            vec4 wv = is_gated
                ? (vec4(1.0) / (vec4(1.0) + exp(-wb_buf.v[wb4 + ih * ws14 + i4])))
                : vec4(sh_w[ih]);
            res = fma(xv, wv, res);
        }
        BufVec4(pc.d_va).v[db4 + i4] = pc.scale * res;
        return;
    }

    const uint i0 = gl_WorkGroupID.x * 256u + tid;
    if (i0 >= pc.n_embd) return;

    const uint xb = i0 * pc.nbx0 + it * pc.nbx2;
    const uint wb = i0 * pc.nbw0 + it * pc.nbw2;

    float result = 0.0;
    for (uint ih = 0u; ih < 4u; ++ih) {
        float wv = is_gated
            ? (1.0 / (1.0 + exp(-ConstBufF32(pc.w_va).v[wb + ih * pc.nbw1])))
            : sh_w[ih];
        result = fma(ConstBufF32(pc.x_va).v[xb + ih * pc.nbx1], wv, result);
    }
    BufF32(pc.d_va).v[i0 * pc.nbd0 + it * pc.nbd1] = pc.scale * result;
}
)GLSL";

struct dsv4_hc_pre_push {
    uint64_t x_va, w_va, d_va;
    uint32_t n_embd, n_tokens;
    uint32_t nbx0, nbx1, nbx2;
    uint32_t nbw0, nbw1, nbw2;
    uint32_t nbd0, nbd1;
    uint32_t gated;
    float    scale;
};
static_assert(sizeof(dsv4_hc_pre_push) <= AGX_MAX_PUSH_BYTES, "dsv4_hc_pre_push > 256B");

// ----------------------------------------------------------------------------
// 27. Qwen4 / DeepSeek-V4 Hyper-Connections Post (hc = 4, optional comb + fused sigmoid/scale)
// ----------------------------------------------------------------------------
static const char * k_glsl_dsv4_hc_post = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)          buffer BufVec4      { vec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t x_va;
    uint64_t r_va;
    uint64_t p_va;
    uint64_t c_va;
    uint64_t d_va;
    uint     n_embd;
    uint     n_tokens;
    uint     nbx0, nbx1;
    uint     nbr0, nbr1, nbr2;
    uint     nbp0, nbp1;
    uint     nbc0, nbc1, nbc2;
    uint     nbd0, nbd1, nbd2;
    uint     flags;   // bit 0: apply p_scale * sigmoid(p) + p_bias; bit 1: vec4 contiguous fastpath
    float    p_scale;
    float    p_bias;
    uint     pad0;
} pc;

shared float post_s[4];
shared float comb_s[16];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint it  = gl_WorkGroupID.y;
    if (it >= pc.n_tokens) return;

    if (tid < 4u) {
        float pv = ConstBufF32(pc.p_va).v[tid * pc.nbp0 + it * pc.nbp1];
        if ((pc.flags & 1u) != 0u) {
            pv = (1.0 / (1.0 + exp(-pv))) * pc.p_scale + pc.p_bias;
        }
        post_s[tid] = pv;
    }
    if (pc.c_va != 0ul && tid < 16u) {
        const uint idst = tid & 3u;
        const uint isrc = tid >> 2u;
        comb_s[tid] = ConstBufF32(pc.c_va).v[idst * pc.nbc0 + isrc * pc.nbc1 + it * pc.nbc2];
    }
    barrier();

    if ((pc.flags & 2u) != 0u) {
        const uint i4 = gl_WorkGroupID.x * 256u + tid;
        const uint n4 = pc.n_embd >> 2u;
        if (i4 >= n4) return;

        const vec4 xv   = ConstBufVec4(pc.x_va).v[((it * pc.nbx1) >> 2u) + i4];
        const uint rb4  = (it * pc.nbr2) >> 2u;
        const uint rs14 = pc.nbr1 >> 2u;
        const uint db4  = (it * pc.nbd2) >> 2u;
        const uint ds14 = pc.nbd1 >> 2u;
        ConstBufVec4 rb_buf = ConstBufVec4(pc.r_va);
        BufVec4      db_buf = BufVec4(pc.d_va);

        if (pc.c_va != 0ul) {
            vec4 r[4];
            for (uint isrc = 0u; isrc < 4u; ++isrc) {
                r[isrc] = rb_buf.v[rb4 + isrc * rs14 + i4];
            }
            for (uint idst = 0u; idst < 4u; ++idst) {
                vec4 res = xv * post_s[idst];
                for (uint isrc = 0u; isrc < 4u; ++isrc) {
                    res = fma(r[isrc], vec4(comb_s[idst + 4u * isrc]), res);
                }
                db_buf.v[db4 + idst * ds14 + i4] = res;
            }
        } else {
            for (uint idst = 0u; idst < 4u; ++idst) {
                vec4 rv = rb_buf.v[rb4 + idst * rs14 + i4];
                db_buf.v[db4 + idst * ds14 + i4] = fma(xv, vec4(post_s[idst]), rv);
            }
        }
        return;
    }

    const uint i0 = gl_WorkGroupID.x * 256u + tid;
    if (i0 >= pc.n_embd) return;

    const float xv = ConstBufF32(pc.x_va).v[i0 * pc.nbx0 + it * pc.nbx1];
    const uint  rb = i0 * pc.nbr0 + it * pc.nbr2;
    float r[4];
    for (uint isrc = 0u; isrc < 4u; ++isrc) {
        r[isrc] = ConstBufF32(pc.r_va).v[rb + isrc * pc.nbr1];
    }

    const uint db = i0 * pc.nbd0 + it * pc.nbd2;
    for (uint idst = 0u; idst < 4u; ++idst) {
        float result = xv * post_s[idst];
        if (pc.c_va != 0ul) {
            for (uint isrc = 0u; isrc < 4u; ++isrc) {
                result = fma(r[isrc], comb_s[idst + 4u * isrc], result);
            }
        } else {
            result += r[idst];
        }
        BufF32(pc.d_va).v[db + idst * pc.nbd1] = result;
    }
}
)GLSL";

struct dsv4_hc_post_push {
    uint64_t x_va, r_va, p_va, c_va, d_va;
    uint32_t n_embd, n_tokens;
    uint32_t nbx0, nbx1;
    uint32_t nbr0, nbr1, nbr2;
    uint32_t nbp0, nbp1;
    uint32_t nbc0, nbc1, nbc2;
    uint32_t nbd0, nbd1, nbd2;
    uint32_t flags;
    float    p_scale, p_bias;
    uint32_t pad0;
};
static_assert(sizeof(dsv4_hc_post_push) <= AGX_MAX_PUSH_BYTES, "dsv4_hc_post_push > 256B");

// ----------------------------------------------------------------------------
// 28. Gated Delta Net (Qwen4 linear attention + MTP replay + fused beta/gate + in-place state)
// ----------------------------------------------------------------------------
static const char * k_glsl_gated_delta_net = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t q_va, k_va, v_va, g_va, beta_va, state_va, dst_va;
    uint64_t dst_state_va, dt_va, a_va, scopy_va, dst_pgb_va;
    uint64_t pk_va, pv_va, pgb_va, nrep_va;
    uint     S_v, H, n_tokens, n_seqs, s_off;
    uint     sq1, sq2, sq3;
    uint     sk1, sk2, sk3;
    uint     sv1, sv2, sv3;
    uint     sb1, sb2, sb3;
    uint     neq1, rq3;
    float    scale;
    uint     flags_pack; // 0..7: K; 8..15: n_pend; 16: keep; 17: kda; 18: replay; 19: fuse_gb; 20: read_scopy; 21: write_dstate; 22: store_pgb
    uint     spk1, spk2, spk3;
    uint     spv1, spv2, spv3;
    uint     spg1, spg2, spg3;
    uint     state_nb1, dst_state_nb1;
} pc;

void main() {
    const uint head_id = gl_WorkGroupID.x;
    const uint seq_id  = gl_WorkGroupID.y;
    const uint col0    = gl_WorkGroupID.z * 4u;
    const uint lane    = gl_SubgroupInvocationID;
    const uint S_v     = pc.S_v;
    const uint rpl     = S_v >> 5u; // 1..4 (S_v = 32, 64, 128)

    const uint K_val          =  pc.flags_pack         & 0xFFu;
    const uint n_pend         = (pc.flags_pack >> 8u)  & 0xFFu;
    const bool keep_f         = (pc.flags_pack & (1u << 16u)) != 0u;
    const bool kda_f          = (pc.flags_pack & (1u << 17u)) != 0u;
    const bool replay_f       = (pc.flags_pack & (1u << 18u)) != 0u;
    const bool fuse_gb_f      = (pc.flags_pack & (1u << 19u)) != 0u;
    const bool read_scopy_f   = (pc.flags_pack & (1u << 20u)) != 0u;
    const bool write_dstate_f = (pc.flags_pack & (1u << 21u)) != 0u;
    const bool store_pgb_f    = (pc.flags_pack & (1u << 22u)) != 0u;

    const uint iq1 = head_id % pc.neq1;
    const uint iq3 = seq_id  / pc.rq3;

    const uint state_size          = S_v * S_v;
    const uint state_base          = (seq_id * pc.H + head_id) * state_size;
    const uint state_size_per_snap = state_size * pc.H * pc.n_seqs;

    const uint src_seq_row = read_scopy_f ? uint(max(ConstBufI32(pc.scopy_va).v[seq_id], 0)) : seq_id;
    const uint64_t in_state_ptr = read_scopy_f
        ? (pc.state_va + (uint64_t(src_seq_row) * uint64_t(pc.state_nb1) + uint64_t(head_id * state_size)) * 4ul)
        : (pc.state_va + uint64_t(state_base) * 4ul);
    const uint64_t out_state_ptr = write_dstate_f
        ? (pc.dst_state_va + (uint64_t(seq_id) * uint64_t(pc.dst_state_nb1) + uint64_t(head_id * state_size)) * 4ul)
        : (pc.dst_va + uint64_t(pc.s_off + state_base) * 4ul);

    float s0[4], s1[4], s2[4], s3[4];
    for (uint r = 0u; r < rpl; ++r) {
        const uint r_off = r * 32u + lane;
        s0[r] = ConstBufF32(in_state_ptr).v[(col0 + 0u) * S_v + r_off];
        s1[r] = ConstBufF32(in_state_ptr).v[(col0 + 1u) * S_v + r_off];
        s2[r] = ConstBufF32(in_state_ptr).v[(col0 + 2u) * S_v + r_off];
        s3[r] = ConstBufF32(in_state_ptr).v[(col0 + 3u) * S_v + r_off];
    }

    if (replay_f) {
        const uint n_r = uint(clamp(ConstBufI32(pc.nrep_va).v[seq_id], 0, int(n_pend)));
        for (uint t = 0u; t < n_r; ++t) {
            const uint k_off = seq_id * pc.spk3 + t * pc.spk2 + iq1 * pc.spk1;
            const uint v_off = seq_id * pc.spv3 + t * pc.spv2 + head_id * pc.spv1;
            const uint g_off = seq_id * pc.spg3 + t * pc.spg2 + head_id * pc.spg1;
            const float beta_val = ConstBufF32(pc.pgb_va).v[g_off + n_pend * pc.spg2];

            float k_reg[4];
            float g_exp[4];
            if (!kda_f) {
                const float g_val = exp(ConstBufF32(pc.pgb_va).v[g_off]);
                for (uint r = 0u; r < rpl; ++r) {
                    k_reg[r] = ConstBufF32(pc.pk_va).v[k_off + r * 32u + lane];
                    g_exp[r] = g_val;
                }
            } else {
                for (uint r = 0u; r < rpl; ++r) {
                    const uint row = r * 32u + lane;
                    k_reg[r] = ConstBufF32(pc.pk_va).v[k_off + row];
                    g_exp[r] = exp(ConstBufF32(pc.pgb_va).v[g_off + row]);
                }
            }

            const float v0 = ConstBufF32(pc.pv_va).v[v_off + col0 + 0u];
            const float v1 = ConstBufF32(pc.pv_va).v[v_off + col0 + 1u];
            const float v2 = ConstBufF32(pc.pv_va).v[v_off + col0 + 2u];
            const float v3 = ConstBufF32(pc.pv_va).v[v_off + col0 + 3u];
            float kv0 = 0.0, kv1 = 0.0, kv2 = 0.0, kv3 = 0.0;
            for (uint r = 0u; r < rpl; ++r) {
                const float gk = g_exp[r] * k_reg[r];
                kv0 = fma(s0[r], gk, kv0);
                kv1 = fma(s1[r], gk, kv1);
                kv2 = fma(s2[r], gk, kv2);
                kv3 = fma(s3[r], gk, kv3);
            }
            const float d0 = (v0 - subgroupAdd(kv0)) * beta_val;
            const float d1 = (v1 - subgroupAdd(kv1)) * beta_val;
            const float d2 = (v2 - subgroupAdd(kv2)) * beta_val;
            const float d3 = (v3 - subgroupAdd(kv3)) * beta_val;
            for (uint r = 0u; r < rpl; ++r) {
                const float kr = k_reg[r];
                const float gr = g_exp[r];
                s0[r] = fma(kr, d0, gr * s0[r]);
                s1[r] = fma(kr, d1, gr * s1[r]);
                s2[r] = fma(kr, d2, gr * s2[r]);
                s3[r] = fma(kr, d3, gr * s3[r]);
            }
        }
        if (keep_f) {
            for (uint r = 0u; r < rpl; ++r) {
                const uint r_off = r * 32u + lane;
                BufF32(out_state_ptr).v[(col0 + 0u) * S_v + r_off] = s0[r];
                BufF32(out_state_ptr).v[(col0 + 1u) * S_v + r_off] = s1[r];
                BufF32(out_state_ptr).v[(col0 + 2u) * S_v + r_off] = s2[r];
                BufF32(out_state_ptr).v[(col0 + 3u) * S_v + r_off] = s3[r];
            }
        }
    }

    const float dt_h = fuse_gb_f ? ConstBufF32(pc.dt_va).v[head_id] : 0.0;
    const float a_h  = fuse_gb_f ? ConstBufF32(pc.a_va).v[head_id]  : 1.0;

    uint attn_off = (seq_id * pc.n_tokens * pc.H + head_id) * S_v;
    for (uint t = 0u; t < pc.n_tokens; ++t) {
        const uint q_off  = iq3    * pc.sq3 + t * pc.sq2 + iq1     * pc.sq1;
        const uint k_off  = iq3    * pc.sk3 + t * pc.sk2 + iq1     * pc.sk1;
        const uint v_off  = seq_id * pc.sv3 + t * pc.sv2 + head_id * pc.sv1;
        const uint gb_off = seq_id * pc.sb3 + t * pc.sb2 + head_id * pc.sb1;
        float beta_val = ConstBufF32(pc.beta_va).v[gb_off];
        if (fuse_gb_f) {
            beta_val = 1.0 / (1.0 + exp(-beta_val));
        }

        float k_reg[4];
        float q_reg[4];
        float g_exp[4];
        if (!kda_f) {
            float g_raw = ConstBufF32(pc.g_va).v[gb_off];
            if (fuse_gb_f) {
                float ax = g_raw + dt_h;
                float t_sp = exp(-abs(ax));
                float lp = (t_sp < 0.05)
                    ? (t_sp * (1.0 + t_sp * (-0.5 + t_sp * (0.3333333333 + t_sp * (-0.25 + t_sp * 0.2)))))
                    : log(1.0 + t_sp);
                g_raw = (max(ax, 0.0) + lp) * a_h;
            }
            if (store_pgb_f && col0 == 0u && lane == 0u && t < n_pend) {
                const uint pgb_base = (seq_id * (2u * n_pend) + t) * pc.H + head_id;
                BufF32(pc.dst_pgb_va).v[pgb_base] = g_raw;
                BufF32(pc.dst_pgb_va).v[pgb_base + n_pend * pc.H] = beta_val;
            }
            const float g_val = exp(g_raw);
            for (uint r = 0u; r < rpl; ++r) {
                const uint row = r * 32u + lane;
                k_reg[r] = ConstBufF32(pc.k_va).v[k_off + row];
                q_reg[r] = ConstBufF32(pc.q_va).v[q_off + row];
                g_exp[r] = g_val;
            }
        } else {
            const uint g_base = gb_off * S_v;
            for (uint r = 0u; r < rpl; ++r) {
                const uint row = r * 32u + lane;
                k_reg[r] = ConstBufF32(pc.k_va).v[k_off + row];
                q_reg[r] = ConstBufF32(pc.q_va).v[q_off + row];
                g_exp[r] = exp(ConstBufF32(pc.g_va).v[g_base + row]);
            }
        }

        const float v0 = ConstBufF32(pc.v_va).v[v_off + col0 + 0u];
        const float v1 = ConstBufF32(pc.v_va).v[v_off + col0 + 1u];
        const float v2 = ConstBufF32(pc.v_va).v[v_off + col0 + 2u];
        const float v3 = ConstBufF32(pc.v_va).v[v_off + col0 + 3u];
        float kv0 = 0.0, kv1 = 0.0, kv2 = 0.0, kv3 = 0.0;
        for (uint r = 0u; r < rpl; ++r) {
            const float gk = g_exp[r] * k_reg[r];
            kv0 = fma(s0[r], gk, kv0);
            kv1 = fma(s1[r], gk, kv1);
            kv2 = fma(s2[r], gk, kv2);
            kv3 = fma(s3[r], gk, kv3);
        }
        const float d0 = (v0 - subgroupAdd(kv0)) * beta_val;
        const float d1 = (v1 - subgroupAdd(kv1)) * beta_val;
        const float d2 = (v2 - subgroupAdd(kv2)) * beta_val;
        const float d3 = (v3 - subgroupAdd(kv3)) * beta_val;

        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (uint r = 0u; r < rpl; ++r) {
            const float kr = k_reg[r];
            const float gr = g_exp[r];
            const float qr = q_reg[r];
            s0[r] = fma(kr, d0, gr * s0[r]);
            s1[r] = fma(kr, d1, gr * s1[r]);
            s2[r] = fma(kr, d2, gr * s2[r]);
            s3[r] = fma(kr, d3, gr * s3[r]);
            a0 = fma(s0[r], qr, a0);
            a1 = fma(s1[r], qr, a1);
            a2 = fma(s2[r], qr, a2);
            a3 = fma(s3[r], qr, a3);
        }
        const float o0 = subgroupAdd(a0) * pc.scale;
        const float o1 = subgroupAdd(a1) * pc.scale;
        const float o2 = subgroupAdd(a2) * pc.scale;
        const float o3 = subgroupAdd(a3) * pc.scale;

        if (lane == 0u) {
            BufF32(pc.dst_va).v[attn_off + col0 + 0u] = o0;
            BufF32(pc.dst_va).v[attn_off + col0 + 1u] = o1;
            BufF32(pc.dst_va).v[attn_off + col0 + 2u] = o2;
            BufF32(pc.dst_va).v[attn_off + col0 + 3u] = o3;
        }
        attn_off += S_v * pc.H;

        if (K_val > 1u) {
            const int target_slot = int(pc.n_tokens) - 1 - int(t);
            if (target_slot >= 0 && target_slot < int(K_val)) {
                const uint slot_base = pc.s_off + uint(target_slot) * state_size_per_snap + state_base;
                for (uint r = 0u; r < rpl; ++r) {
                    const uint r_off = r * 32u + lane;
                    BufF32(pc.dst_va).v[slot_base + (col0 + 0u) * S_v + r_off] = s0[r];
                    BufF32(pc.dst_va).v[slot_base + (col0 + 1u) * S_v + r_off] = s1[r];
                    BufF32(pc.dst_va).v[slot_base + (col0 + 2u) * S_v + r_off] = s2[r];
                    BufF32(pc.dst_va).v[slot_base + (col0 + 3u) * S_v + r_off] = s3[r];
                }
            }
        }
    }

    if (K_val == 1u && !(replay_f && keep_f)) {
        for (uint r = 0u; r < rpl; ++r) {
            const uint r_off = r * 32u + lane;
            BufF32(out_state_ptr).v[(col0 + 0u) * S_v + r_off] = s0[r];
            BufF32(out_state_ptr).v[(col0 + 1u) * S_v + r_off] = s1[r];
            BufF32(out_state_ptr).v[(col0 + 2u) * S_v + r_off] = s2[r];
            BufF32(out_state_ptr).v[(col0 + 3u) * S_v + r_off] = s3[r];
        }
    }
}
)GLSL";

struct gated_delta_net_push {
    uint64_t q_va, k_va, v_va, g_va, beta_va, state_va, dst_va;
    uint64_t dst_state_va, dt_va, a_va, scopy_va, dst_pgb_va;
    uint64_t pk_va, pv_va, pgb_va, nrep_va;
    uint32_t S_v, H, n_tokens, n_seqs, s_off;
    uint32_t sq1, sq2, sq3;
    uint32_t sk1, sk2, sk3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t neq1, rq3;
    float    scale;
    uint32_t flags_pack;
    uint32_t spk1, spk2, spk3;
    uint32_t spv1, spv2, spv3;
    uint32_t spg1, spg2, spg3;
    uint32_t state_nb1, dst_state_nb1;
};
static_assert(sizeof(gated_delta_net_push) <= AGX_MAX_PUSH_BYTES, "gated_delta_net_push > 256B");

// ----------------------------------------------------------------------------
// 28b. GDN Fused Conv Prep (State Gather/Store + Depthwise Conv4 + SiLU + Q/K L2 Norm)
// ----------------------------------------------------------------------------
static const char * k_glsl_gdn_conv_prep = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t past_va;
    uint64_t cur_va;
    uint64_t w_va;
    uint64_t cell_va;
    uint64_t q_dst_va;
    uint64_t k_dst_va;
    uint64_t v_dst_va;
    uint64_t scopy_va;
    uint64_t win_cols_va;
    uint     head_dim;
    uint     n_kh;
    uint     n_vh;
    uint     n_t;
    uint     n_s;
    uint     tile_t;
    uint     flags; // bit 0: replay_mode; bit 1: use_scopy; bit 2: replay_keep (n_dst = 3 + n_t)
    uint     w_nb1;
    uint     past_nb1;
    uint     past_nb2;
    uint     cur_nb1;
    uint     cur_nb2;
    uint     cell_nb1;
    uint     cell_nb2;
    uint     win_nb1;
    uint     qd_nb1, qd_nb2, qd_nb3;
    uint     kd_nb1, kd_nb2, kd_nb3;
    uint     vd_nb1, vd_nb2, vd_nb3;
    float    eps_n;
    float    l2_scale;
    uint     pad0;
} pc;

shared float sh_ss[4];

float wg128_sum(float val, uint sg_id, uint lane_id) {
    float s = subgroupAdd(val);
    if (lane_id == 0u) sh_ss[sg_id] = s;
    barrier();
    float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
    barrier();
    return tot;
}

float load_x_at(uint seq_id, uint p_seq, int t_s, uint ch, bool replay_m) {
    if (t_s >= 0) {
        return ConstBufF32(pc.cur_va).v[seq_id * pc.cur_nb2 + uint(t_s) * pc.cur_nb1 + ch];
    }
    const uint p_idx = uint(3 + t_s);
    if (!replay_m) {
        const uint64_t p_ptr = pc.past_va + (uint64_t(p_seq) * uint64_t(pc.past_nb2) + uint64_t(ch * pc.past_nb1 + p_idx)) * 4ul;
        return ConstBufF32(p_ptr).v[0];
    }
    const uint col_i = uint(max(ConstBufI32(pc.win_cols_va).v[seq_id * pc.win_nb1 + p_idx], 0));
    const uint64_t p_ptr = pc.past_va + (uint64_t(p_seq) * uint64_t(pc.past_nb2) + uint64_t(col_i * pc.past_nb1 + ch)) * 4ul;
    return ConstBufF32(p_ptr).v[0];
}

void main() {
    const uint head_id = gl_WorkGroupID.x;
    const uint seq_id  = gl_WorkGroupID.y;
    const uint t_beg   = gl_WorkGroupID.z * pc.tile_t;
    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;

    const uint total_heads = 2u * pc.n_kh + pc.n_vh;
    if (head_id >= total_heads || seq_id >= pc.n_s || t_beg >= pc.n_t) return;

    const bool active_t = (tid < pc.head_dim);
    const uint ch       = head_id * pc.head_dim + tid;
    const bool replay_m = (pc.flags & 1u) != 0u;
    const bool use_sc   = (pc.flags & 2u) != 0u;
    const bool keep_m   = (pc.flags & 4u) != 0u;

    const uint p_seq = use_sc ? uint(max(ConstBufI32(pc.scopy_va).v[seq_id], 0)) : seq_id;
    const uint t_end = min(t_beg + pc.tile_t, pc.n_t);

    float w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
    float xm3 = 0.0, xm2 = 0.0, xm1 = 0.0;
    if (active_t) {
        const uint wb = ch * pc.w_nb1;
        ConstBufF32 wf = ConstBufF32(pc.w_va);
        w0 = wf.v[wb + 0u];
        w1 = wf.v[wb + 1u];
        w2 = wf.v[wb + 2u];
        w3 = wf.v[wb + 3u];
        xm3 = load_x_at(seq_id, p_seq, int(t_beg) - 3, ch, replay_m);
        xm2 = load_x_at(seq_id, p_seq, int(t_beg) - 2, ch, replay_m);
        xm1 = load_x_at(seq_id, p_seq, int(t_beg) - 1, ch, replay_m);
    }

    const uint64_t cell_seq_ptr = (pc.cell_va != 0ul)
        ? (replay_m
            ? (pc.cell_va + uint64_t(seq_id) * uint64_t(pc.cell_nb2) * 4ul)
            : (pc.cell_va + uint64_t(seq_id) * uint64_t(pc.cell_nb1) * 4ul))
        : 0ul;

    if (active_t && pc.cell_va != 0ul && replay_m && keep_m && t_beg == 0u) {
        BufF32(cell_seq_ptr).v[0u * pc.cell_nb1 + ch] = xm3;
        BufF32(cell_seq_ptr).v[1u * pc.cell_nb1 + ch] = xm2;
        BufF32(cell_seq_ptr).v[2u * pc.cell_nb1 + ch] = xm1;
    }

    const bool is_q = (head_id < pc.n_kh);
    const bool is_k = (!is_q && head_id < 2u * pc.n_kh);

    for (uint t = t_beg; t < t_end; ++t) {
        float x0 = 0.0;
        float s  = 0.0;
        if (active_t) {
            x0 = ConstBufF32(pc.cur_va).v[seq_id * pc.cur_nb2 + t * pc.cur_nb1 + ch];
            float y = ((xm3 * w0 + xm2 * w1) + xm1 * w2) + x0 * w3;
            s = y / (1.0 + exp(-y));
            if (pc.cell_va != 0ul && replay_m && keep_m) {
                BufF32(cell_seq_ptr).v[(3u + t) * pc.cell_nb1 + ch] = x0;
            }
            xm3 = xm2;
            xm2 = xm1;
            xm1 = x0;
        }

        if (is_q) {
            float ss = wg128_sum(active_t ? (s * s) : 0.0, sg_id, lane_id);
            if (active_t) {
                float sc = inversesqrt(ss / float(pc.head_dim) + pc.eps_n) * pc.l2_scale;
                BufF32(pc.q_dst_va).v[seq_id * pc.qd_nb3 + t * pc.qd_nb2 + head_id * pc.qd_nb1 + tid] = s * sc;
            }
        } else if (is_k) {
            float ss = wg128_sum(active_t ? (s * s) : 0.0, sg_id, lane_id);
            if (active_t) {
                float sc = inversesqrt(ss / float(pc.head_dim) + pc.eps_n) * pc.l2_scale;
                const uint kh = head_id - pc.n_kh;
                BufF32(pc.k_dst_va).v[seq_id * pc.kd_nb3 + t * pc.kd_nb2 + kh * pc.kd_nb1 + tid] = s * sc;
            }
        } else {
            if (active_t) {
                const uint vh = head_id - 2u * pc.n_kh;
                BufF32(pc.v_dst_va).v[seq_id * pc.vd_nb3 + t * pc.vd_nb2 + vh * pc.vd_nb1 + tid] = s;
            }
        }
    }

    if (active_t && pc.cell_va != 0ul && t_end == pc.n_t && !(replay_m && keep_m)) {
        if (!replay_m) {
            const uint cb = ch * 3u;
            BufF32(cell_seq_ptr).v[cb + 0u] = xm3;
            BufF32(cell_seq_ptr).v[cb + 1u] = xm2;
            BufF32(cell_seq_ptr).v[cb + 2u] = xm1;
        } else {
            BufF32(cell_seq_ptr).v[0u * pc.cell_nb1 + ch] = xm3;
            BufF32(cell_seq_ptr).v[1u * pc.cell_nb1 + ch] = xm2;
            BufF32(cell_seq_ptr).v[2u * pc.cell_nb1 + ch] = xm1;
        }
    }
}
)GLSL";

struct gdn_conv_prep_push {
    uint64_t past_va, cur_va, w_va, cell_va;
    uint64_t q_dst_va, k_dst_va, v_dst_va;
    uint64_t scopy_va, win_cols_va;
    uint32_t head_dim, n_kh, n_vh, n_t, n_s, tile_t, flags;
    uint32_t w_nb1, past_nb1, past_nb2, cur_nb1, cur_nb2;
    uint32_t cell_nb1, cell_nb2, win_nb1;
    uint32_t qd_nb1, qd_nb2, qd_nb3;
    uint32_t kd_nb1, kd_nb2, kd_nb3;
    uint32_t vd_nb1, vd_nb2, vd_nb3;
    float    eps_n, l2_scale;
    uint32_t pad0;
};
static_assert(sizeof(gdn_conv_prep_push) <= AGX_MAX_PUSH_BYTES, "gdn_conv_prep_push > 256B");

// ----------------------------------------------------------------------------
// 28c. High-Throughput S_v=128 Fused GDN + NormGated (16-SG vec4, 4-token shared tile)
// ----------------------------------------------------------------------------
static const char * k_glsl_gdn_s128_norm_gated = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 32, local_size_y = 16, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufI32  { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufF32       { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)          buffer BufVec4      { vec4  v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t q_va, k_va, v_va, g_va, beta_va, state_va, dst_va;
    uint64_t dst_state_va, dt_va, a_va, scopy_va, dst_pgb_va;
    uint64_t norm_w_va, z_va;
    uint64_t pk_va, pv_va, pgb_va, nrep_va;
    uint64_t dst_pv_va;
    uint     H_nseqs, n_tokens, s_off;
    uint     sq1, sq2, sq3; // vec4s (nb/16)
    uint     sk1, sk2, sk3; // vec4s
    uint     sv1, sv2, sv3; // vec4s
    uint     sb1, sb2, sb3; // floats (nb/4)
    uint     sz1, sz2, sz3; // vec4s
    uint     neq1_rq3;
    float    scale;
    float    norm_eps;
    uint     flags_pack; // 8..15: n_pend; 16: keep; 18: replay; 19: fuse_gb; 20: read_scopy; 21: write_dstate; 22: store_pgb; 23: norm_gated; 24: read_p_scopy; 25: store_pv
    uint     state_nb1, dst_state_nb1; // vec4s
} pc;

#ifndef GDN_MODE
#define GDN_MODE 2
#endif

#if GDN_MODE == 0
shared vec4  sh_q1[32];
shared vec4  sh_k1[32];
shared vec4  sh_o1[32];
shared float sh_bg1[2];
shared vec4  sh_w[32];
#else
shared vec4  sh_q[4][32];
shared vec4  sh_k[4][32];
shared vec4  sh_o[4][32];
shared float sh_bg[4][2]; // [u][0] = g_exp, [u][1] = beta
shared vec4  sh_w[32];
#endif

void main() {
    const uint head_id = gl_WorkGroupID.x;
    const uint seq_id  = gl_WorkGroupID.y;
    const uint lane    = gl_LocalInvocationID.x; // 0..31 -> 4 contiguous rows lane*4..lane*4+3
    const uint sg_id   = gl_LocalInvocationID.y; // 0..15 -> 8 columns sg_id*8..sg_id*8+7
    const uint col0    = sg_id * 8u;

    const uint H    = pc.H_nseqs & 0xFFFFu;
    const uint neq1 = pc.neq1_rq3 & 0xFFFFu;
    const uint iq1  = head_id % neq1;

    // 128x128 state = 4096 vec4s per head; each column is 32 vec4s
    const uint head_vec4 = 4096u;
    const uint src_seq_row = ((pc.flags_pack & (1u << 20u)) != 0u)
        ? uint(max(ConstBufI32(pc.scopy_va).v[seq_id], 0))
        : seq_id;
    const uint64_t in_state_ptr = ((pc.flags_pack & (1u << 20u)) != 0u)
        ? (pc.state_va + (uint64_t(src_seq_row) * uint64_t(pc.state_nb1) + uint64_t(head_id * head_vec4)) * 16ul)
        : (pc.state_va + uint64_t((seq_id * H + head_id) * head_vec4) * 16ul);
    ConstBufVec4 s_in = ConstBufVec4(in_state_ptr);
    vec4 s0 = s_in.v[(col0 + 0u) * 32u + lane];
    vec4 s1 = s_in.v[(col0 + 1u) * 32u + lane];
    vec4 s2 = s_in.v[(col0 + 2u) * 32u + lane];
    vec4 s3 = s_in.v[(col0 + 3u) * 32u + lane];
    vec4 s4 = s_in.v[(col0 + 4u) * 32u + lane];
    vec4 s5 = s_in.v[(col0 + 5u) * 32u + lane];
    vec4 s6 = s_in.v[(col0 + 6u) * 32u + lane];
    vec4 s7 = s_in.v[(col0 + 7u) * 32u + lane];

    if (((pc.flags_pack & (1u << 23u)) != 0u) && sg_id == 0u) {
        sh_w[lane] = ConstBufVec4(pc.norm_w_va).v[lane];
    }

#if GDN_MODE == 0
    // Mode 0: Ultra-lean M=1 no-replay decode path (2,056 B SRAM, ~550 inst, <= 64 GPR32!)
    if (sg_id == 0u) {
        const uint iq3    = seq_id / (pc.neq1_rq3 >> 16u);
        const uint q_off4 = iq3 * pc.sq3 + iq1 * pc.sq1;
        const uint k_off4 = iq3 * pc.sk3 + iq1 * pc.sk1;
        sh_q1[lane] = ConstBufVec4(pc.q_va).v[q_off4 + lane];
        sh_k1[lane] = ConstBufVec4(pc.k_va).v[k_off4 + lane];
        if (lane == 0u) {
            const uint gb_off = seq_id * pc.sb3 + head_id * pc.sb1;
            float beta_v = ConstBufF32(pc.beta_va).v[gb_off];
            float g_raw  = ConstBufF32(pc.g_va).v[gb_off];
            if ((pc.flags_pack & (1u << 19u)) != 0u) {
                const float dt_h = ConstBufF32(pc.dt_va).v[head_id];
                const float a_h  = ConstBufF32(pc.a_va).v[head_id];
                beta_v = 1.0 / (1.0 + exp(-beta_v));
                float ax = g_raw + dt_h;
                float t_sp = exp(-abs(ax));
                float lp = (t_sp < 0.05)
                    ? (t_sp * (1.0 + t_sp * (-0.5 + t_sp * (0.3333333333 + t_sp * (-0.25 + t_sp * 0.2)))))
                    : log(1.0 + t_sp);
                g_raw = (max(ax, 0.0) + lp) * a_h;
            }
            const uint n_pend = (pc.flags_pack >> 8u) & 0xFFu;
            if (((pc.flags_pack & (1u << 22u)) != 0u) && 0u < n_pend) {
                const uint pgb_base = (seq_id * (2u * n_pend)) * H + head_id;
                BufF32(pc.dst_pgb_va).v[pgb_base] = g_raw;
                BufF32(pc.dst_pgb_va).v[pgb_base + n_pend * H] = beta_v;
            }
            sh_bg1[0] = exp(g_raw);
            sh_bg1[1] = beta_v;
        }
    }
    barrier();

    {
        const vec4  k_v    = sh_k1[lane];
        const float g_v    = sh_bg1[0];
        const float b_v    = sh_bg1[1];
        const uint  v_off4 = seq_id * pc.sv3 + head_id * pc.sv1 + sg_id * 2u;
        const uint  n_pend = (pc.flags_pack >> 8u) & 0xFFu;
        const bool  do_spv = ((pc.flags_pack & (1u << 25u)) != 0u) && (0u < n_pend) && (lane == 0u);
        const uint  pv_dst4 = (seq_id * n_pend * H + head_id) * 32u + sg_id * 2u;
        {
            const vec4 v0123 = ConstBufVec4(pc.v_va).v[v_off4 + 0u];
            if (do_spv) BufVec4(pc.dst_pv_va).v[pv_dst4 + 0u] = v0123;
            s0 = fma(k_v, vec4((v0123.x - g_v * subgroupAdd(dot(s0, k_v))) * b_v), g_v * s0);
            s1 = fma(k_v, vec4((v0123.y - g_v * subgroupAdd(dot(s1, k_v))) * b_v), g_v * s1);
            s2 = fma(k_v, vec4((v0123.z - g_v * subgroupAdd(dot(s2, k_v))) * b_v), g_v * s2);
            s3 = fma(k_v, vec4((v0123.w - g_v * subgroupAdd(dot(s3, k_v))) * b_v), g_v * s3);
        }
        {
            const vec4 v4567 = ConstBufVec4(pc.v_va).v[v_off4 + 1u];
            if (do_spv) BufVec4(pc.dst_pv_va).v[pv_dst4 + 1u] = v4567;
            s4 = fma(k_v, vec4((v4567.x - g_v * subgroupAdd(dot(s4, k_v))) * b_v), g_v * s4);
            s5 = fma(k_v, vec4((v4567.y - g_v * subgroupAdd(dot(s5, k_v))) * b_v), g_v * s5);
            s6 = fma(k_v, vec4((v4567.z - g_v * subgroupAdd(dot(s6, k_v))) * b_v), g_v * s6);
            s7 = fma(k_v, vec4((v4567.w - g_v * subgroupAdd(dot(s7, k_v))) * b_v), g_v * s7);
        }

        const vec4 q_v = sh_q1[lane];
        const uint dst_off4 = (seq_id * H + head_id) * 32u + sg_id * 2u;
        {
            const vec4 ov0 = vec4(
                subgroupAdd(dot(s0, q_v)),
                subgroupAdd(dot(s1, q_v)),
                subgroupAdd(dot(s2, q_v)),
                subgroupAdd(dot(s3, q_v))) * pc.scale;
            if (lane == 0u) {
                if ((pc.flags_pack & (1u << 23u)) != 0u) sh_o1[sg_id * 2u + 0u] = ov0;
                else                                     BufVec4(pc.dst_va).v[dst_off4 + 0u] = ov0;
            }
        }
        {
            const vec4 ov1 = vec4(
                subgroupAdd(dot(s4, q_v)),
                subgroupAdd(dot(s5, q_v)),
                subgroupAdd(dot(s6, q_v)),
                subgroupAdd(dot(s7, q_v))) * pc.scale;
            if (lane == 0u) {
                if ((pc.flags_pack & (1u << 23u)) != 0u) sh_o1[sg_id * 2u + 1u] = ov1;
                else                                     BufVec4(pc.dst_va).v[dst_off4 + 1u] = ov1;
            }
        }
    }

    if ((pc.flags_pack & (1u << 23u)) != 0u) {
        barrier();
        if (sg_id == 0u) {
            const vec4 ov = sh_o1[lane];
            const float ss = subgroupAdd(dot(ov, ov));
            const float sc = inversesqrt(ss / 128.0 + pc.norm_eps);
            const uint z_off4 = seq_id * pc.sz3 + head_id * pc.sz1 + lane;
            const vec4 zv = ConstBufVec4(pc.z_va).v[z_off4];
            const uint d_off4 = (seq_id * H + head_id) * 32u + lane;
            BufVec4(pc.dst_va).v[d_off4] = ((ov * sc) * sh_w[lane]) / (vec4(1.0) + exp(-zv));
        }
    }

    {
        const uint64_t out_state_ptr = ((pc.flags_pack & (1u << 21u)) != 0u)
            ? (pc.dst_state_va + (uint64_t(seq_id) * uint64_t(pc.dst_state_nb1) + uint64_t(head_id * head_vec4)) * 16ul)
            : (pc.dst_va + uint64_t(pc.s_off) * 4ul + uint64_t((seq_id * H + head_id) * head_vec4) * 16ul);
        BufVec4 s_out = BufVec4(out_state_ptr);
        s_out.v[(col0 + 0u) * 32u + lane] = s0;
        s_out.v[(col0 + 1u) * 32u + lane] = s1;
        s_out.v[(col0 + 2u) * 32u + lane] = s2;
        s_out.v[(col0 + 3u) * 32u + lane] = s3;
        s_out.v[(col0 + 4u) * 32u + lane] = s4;
        s_out.v[(col0 + 5u) * 32u + lane] = s5;
        s_out.v[(col0 + 6u) * 32u + lane] = s6;
        s_out.v[(col0 + 7u) * 32u + lane] = s7;
    }
#else
    // Mode 1: Exact Wave 63c v3 fast multi-token / replay body (2.21 ms @ M=2, 2.43 ms @ M=3, 0:0 spills)
    const uint rq3            = pc.neq1_rq3 >> 16u;
    const uint n_pend         = (pc.flags_pack >> 8u) & 0xFFu;
    const bool keep_f         = (pc.flags_pack & (1u << 16u)) != 0u;
    const bool replay_f       = (pc.flags_pack & (1u << 18u)) != 0u;
    const bool fuse_gb_f      = (pc.flags_pack & (1u << 19u)) != 0u;
    const bool write_dstate_f = (pc.flags_pack & (1u << 21u)) != 0u;
    const bool store_pgb_f    = (pc.flags_pack & (1u << 22u)) != 0u;
    const bool norm_gated_f   = (pc.flags_pack & (1u << 23u)) != 0u;
    const bool read_p_scopy_f = (pc.flags_pack & (1u << 24u)) != 0u;
    const bool store_pv_f     = (pc.flags_pack & (1u << 25u)) != 0u;
    const uint iq3            = seq_id / rq3;

    if (replay_f) {
        const uint p_seq = read_p_scopy_f ? src_seq_row : seq_id;
        const uint n_r   = uint(clamp(ConstBufI32(pc.nrep_va).v[seq_id], 0, int(n_pend)));
        for (uint t = 0u; t < n_r; ++t) {
            const uint k_off4 = ((p_seq * n_pend + t) * neq1 + iq1) * 32u;
            const uint v_off4 = ((p_seq * n_pend + t) * H    + head_id) * 32u;
            const uint g_off  = (p_seq * (2u * n_pend) + t) * H + head_id;
            if (sg_id == 0u) {
                sh_k[0][lane] = ConstBufVec4(pc.pk_va).v[k_off4 + lane];
                if (lane == 0u) {
                    sh_bg[0][0] = exp(ConstBufF32(pc.pgb_va).v[g_off]);
                    sh_bg[0][1] = ConstBufF32(pc.pgb_va).v[g_off + n_pend * H];
                }
            }
            barrier();

            const vec4  k_v  = sh_k[0][lane];
            const float g_v  = sh_bg[0][0];
            const float b_v  = sh_bg[0][1];
            const vec4  gk   = k_v * g_v;
            {
                const vec4 v0123 = ConstBufVec4(pc.pv_va).v[v_off4 + sg_id * 2u + 0u];
                s0 = fma(k_v, vec4((v0123.x - subgroupAdd(dot(s0, gk))) * b_v), g_v * s0);
                s1 = fma(k_v, vec4((v0123.y - subgroupAdd(dot(s1, gk))) * b_v), g_v * s1);
                s2 = fma(k_v, vec4((v0123.z - subgroupAdd(dot(s2, gk))) * b_v), g_v * s2);
                s3 = fma(k_v, vec4((v0123.w - subgroupAdd(dot(s3, gk))) * b_v), g_v * s3);
            }
            {
                const vec4 v4567 = ConstBufVec4(pc.pv_va).v[v_off4 + sg_id * 2u + 1u];
                s4 = fma(k_v, vec4((v4567.x - subgroupAdd(dot(s4, gk))) * b_v), g_v * s4);
                s5 = fma(k_v, vec4((v4567.y - subgroupAdd(dot(s5, gk))) * b_v), g_v * s5);
                s6 = fma(k_v, vec4((v4567.z - subgroupAdd(dot(s6, gk))) * b_v), g_v * s6);
                s7 = fma(k_v, vec4((v4567.w - subgroupAdd(dot(s7, gk))) * b_v), g_v * s7);
            }
            barrier();
        }
        if (keep_f) {
            const uint64_t out_state_ptr = write_dstate_f
                ? (pc.dst_state_va + (uint64_t(seq_id) * uint64_t(pc.dst_state_nb1) + uint64_t(head_id * head_vec4)) * 16ul)
                : (pc.dst_va + uint64_t(pc.s_off) * 4ul + uint64_t((seq_id * H + head_id) * head_vec4) * 16ul);
            BufVec4 s_out = BufVec4(out_state_ptr);
            s_out.v[(col0 + 0u) * 32u + lane] = s0;
            s_out.v[(col0 + 1u) * 32u + lane] = s1;
            s_out.v[(col0 + 2u) * 32u + lane] = s2;
            s_out.v[(col0 + 3u) * 32u + lane] = s3;
            s_out.v[(col0 + 4u) * 32u + lane] = s4;
            s_out.v[(col0 + 5u) * 32u + lane] = s5;
            s_out.v[(col0 + 6u) * 32u + lane] = s6;
            s_out.v[(col0 + 7u) * 32u + lane] = s7;
        }
    }

    for (uint t0 = 0u; t0 < pc.n_tokens; t0 += 4u) {
        const uint n_u = min(4u, pc.n_tokens - t0);
        if (sg_id < n_u) {
            const uint t      = t0 + sg_id;
            const uint q_off4 = iq3 * pc.sq3 + t * pc.sq2 + iq1 * pc.sq1;
            const uint k_off4 = iq3 * pc.sk3 + t * pc.sk2 + iq1 * pc.sk1;
            sh_q[sg_id][lane] = ConstBufVec4(pc.q_va).v[q_off4 + lane];
            sh_k[sg_id][lane] = ConstBufVec4(pc.k_va).v[k_off4 + lane];
            if (lane == 0u) {
                const uint gb_off = seq_id * pc.sb3 + t * pc.sb2 + head_id * pc.sb1;
                float beta_v = ConstBufF32(pc.beta_va).v[gb_off];
                float g_raw  = ConstBufF32(pc.g_va).v[gb_off];
                if (fuse_gb_f) {
                    const float dt_h = ConstBufF32(pc.dt_va).v[head_id];
                    const float a_h  = ConstBufF32(pc.a_va).v[head_id];
                    beta_v = 1.0 / (1.0 + exp(-beta_v));
                    float ax = g_raw + dt_h;
                    float t_sp = exp(-abs(ax));
                    float lp = (t_sp < 0.05)
                        ? (t_sp * (1.0 + t_sp * (-0.5 + t_sp * (0.3333333333 + t_sp * (-0.25 + t_sp * 0.2)))))
                        : log(1.0 + t_sp);
                    g_raw = (max(ax, 0.0) + lp) * a_h;
                }
                if (store_pgb_f && t < n_pend) {
                    const uint pgb_base = (seq_id * (2u * n_pend) + t) * H + head_id;
                    BufF32(pc.dst_pgb_va).v[pgb_base] = g_raw;
                    BufF32(pc.dst_pgb_va).v[pgb_base + n_pend * H] = beta_v;
                }
                sh_bg[sg_id][0] = exp(g_raw);
                sh_bg[sg_id][1] = beta_v;
            }
        }
        barrier();

        for (uint u = 0u; u < n_u; ++u) {
            const uint  t       = t0 + u;
            const vec4  k_v     = sh_k[u][lane];
            const float g_v     = sh_bg[u][0];
            const float b_v     = sh_bg[u][1];
            const vec4  gk      = k_v * g_v;
            const uint  v_off4  = seq_id * pc.sv3 + t * pc.sv2 + head_id * pc.sv1 + sg_id * 2u;
            const bool  do_spv  = store_pv_f && (t < n_pend) && (lane == 0u);
            const uint  pv_dst4 = ((seq_id * n_pend + t) * H + head_id) * 32u + sg_id * 2u;
            {
                const vec4 v0123 = ConstBufVec4(pc.v_va).v[v_off4 + 0u];
                if (do_spv) BufVec4(pc.dst_pv_va).v[pv_dst4 + 0u] = v0123;
                s0 = fma(k_v, vec4((v0123.x - subgroupAdd(dot(s0, gk))) * b_v), g_v * s0);
                s1 = fma(k_v, vec4((v0123.y - subgroupAdd(dot(s1, gk))) * b_v), g_v * s1);
                s2 = fma(k_v, vec4((v0123.z - subgroupAdd(dot(s2, gk))) * b_v), g_v * s2);
                s3 = fma(k_v, vec4((v0123.w - subgroupAdd(dot(s3, gk))) * b_v), g_v * s3);
            }
            {
                const vec4 v4567 = ConstBufVec4(pc.v_va).v[v_off4 + 1u];
                if (do_spv) BufVec4(pc.dst_pv_va).v[pv_dst4 + 1u] = v4567;
                s4 = fma(k_v, vec4((v4567.x - subgroupAdd(dot(s4, gk))) * b_v), g_v * s4);
                s5 = fma(k_v, vec4((v4567.y - subgroupAdd(dot(s5, gk))) * b_v), g_v * s5);
                s6 = fma(k_v, vec4((v4567.z - subgroupAdd(dot(s6, gk))) * b_v), g_v * s6);
                s7 = fma(k_v, vec4((v4567.w - subgroupAdd(dot(s7, gk))) * b_v), g_v * s7);
            }

            const vec4 q_v = sh_q[u][lane];
            const uint dst_off4 = ((seq_id * pc.n_tokens + t) * H + head_id) * 32u + sg_id * 2u;
            {
                const vec4 ov0 = vec4(
                    subgroupAdd(dot(s0, q_v)),
                    subgroupAdd(dot(s1, q_v)),
                    subgroupAdd(dot(s2, q_v)),
                    subgroupAdd(dot(s3, q_v))) * pc.scale;
                if (lane == 0u) {
                    if (norm_gated_f) sh_o[u][sg_id * 2u + 0u] = ov0;
                    else              BufVec4(pc.dst_va).v[dst_off4 + 0u] = ov0;
                }
            }
            {
                const vec4 ov1 = vec4(
                    subgroupAdd(dot(s4, q_v)),
                    subgroupAdd(dot(s5, q_v)),
                    subgroupAdd(dot(s6, q_v)),
                    subgroupAdd(dot(s7, q_v))) * pc.scale;
                if (lane == 0u) {
                    if (norm_gated_f) sh_o[u][sg_id * 2u + 1u] = ov1;
                    else              BufVec4(pc.dst_va).v[dst_off4 + 1u] = ov1;
                }
            }
        }

        if (norm_gated_f) {
            barrier();
            if (sg_id < n_u) {
                const uint t = t0 + sg_id;
                const vec4 ov = sh_o[sg_id][lane];
                const float ss = subgroupAdd(dot(ov, ov));
                const float sc = inversesqrt(ss / 128.0 + pc.norm_eps);
                const uint z_off4 = seq_id * pc.sz3 + t * pc.sz2 + head_id * pc.sz1 + lane;
                const vec4 zv = ConstBufVec4(pc.z_va).v[z_off4];
                const uint d_off4 = ((seq_id * pc.n_tokens + t) * H + head_id) * 32u + lane;
                BufVec4(pc.dst_va).v[d_off4] = ((ov * sc) * sh_w[lane]) / (vec4(1.0) + exp(-zv));
            }
        }

        if (t0 + 4u < pc.n_tokens) {
            barrier();
        }
    }

    if (!(replay_f && keep_f)) {
        const uint64_t out_state_ptr = write_dstate_f
            ? (pc.dst_state_va + (uint64_t(seq_id) * uint64_t(pc.dst_state_nb1) + uint64_t(head_id * head_vec4)) * 16ul)
            : (pc.dst_va + uint64_t(pc.s_off) * 4ul + uint64_t((seq_id * H + head_id) * head_vec4) * 16ul);
        BufVec4 s_out = BufVec4(out_state_ptr);
        s_out.v[(col0 + 0u) * 32u + lane] = s0;
        s_out.v[(col0 + 1u) * 32u + lane] = s1;
        s_out.v[(col0 + 2u) * 32u + lane] = s2;
        s_out.v[(col0 + 3u) * 32u + lane] = s3;
        s_out.v[(col0 + 4u) * 32u + lane] = s4;
        s_out.v[(col0 + 5u) * 32u + lane] = s5;
        s_out.v[(col0 + 6u) * 32u + lane] = s6;
        s_out.v[(col0 + 7u) * 32u + lane] = s7;
    }
#endif
}
)GLSL";

struct gdn_s128_push {
    uint64_t q_va, k_va, v_va, g_va, beta_va, state_va, dst_va;
    uint64_t dst_state_va, dt_va, a_va, scopy_va, dst_pgb_va;
    uint64_t norm_w_va, z_va;
    uint64_t pk_va, pv_va, pgb_va, nrep_va;
    uint64_t dst_pv_va;
    uint32_t H_nseqs, n_tokens, s_off;
    uint32_t sq1, sq2, sq3;
    uint32_t sk1, sk2, sk3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t sz1, sz2, sz3;
    uint32_t neq1_rq3;
    float    scale, norm_eps;
    uint32_t flags_pack;
    uint32_t state_nb1, dst_state_nb1;
};
static_assert(sizeof(gdn_s128_push) <= AGX_MAX_PUSH_BYTES, "gdn_s128_push > 256B");

// ----------------------------------------------------------------------------
// 29. Lightning Indexer (Qwen4 QSA pool scorer, HEAD_SIZE=128, F32/F16/BF16/Q8_0 K)
// ----------------------------------------------------------------------------
static const char * k_glsl_lightning_indexer = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ConstBufI8  { int8_t   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float    v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t q_va, k_va, w_va, m_va, d_va;
    uint     n_kv, n_heads, n_tokens, n_masks;
    uint     q_nb1, q_nb2, q_nb3; // floats
    uint     k_nb2, k_nb3;        // bytes
    uint     w_nb1, w_nb3;        // floats
    uint     m_nb1, m_nb3;        // f16 elems
    uint     d_nb1, d_nb3;        // floats
    uint     k_type;              // 0=F32, 1=F16, 2=BF16, 3=Q8_0
    float    w_const;             // constant weight when w_va == 0
} pc;

shared f16vec4 k_tile[64][33];
shared f16vec4 q_tile[8][32];
shared float   w_tile[8];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint ik0 = gl_WorkGroupID.x * 64u;
    const uint t0  = gl_WorkGroupID.y * 8u;
    const uint s   = gl_WorkGroupID.z;

    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint r  = i >> 5u;
        const uint c4 = i & 31u;
        vec4 v = vec4(0.0);
        if (ik0 + r < pc.n_kv) {
            const uint64_t row_va = pc.k_va + uint64_t(ik0 + r) * uint64_t(pc.k_nb2) + uint64_t(s) * uint64_t(pc.k_nb3);
            if (pc.k_type == 0u) {
                ConstBufF32 b = ConstBufF32(row_va);
                const uint e = c4 * 4u;
                v = vec4(b.v[e], b.v[e+1u], b.v[e+2u], b.v[e+3u]);
            } else if (pc.k_type == 1u) {
                ConstBufU16 b = ConstBufU16(row_va);
                const uint e = c4 * 4u;
                v = vec4(unpackHalf2x16(uint(b.v[e])).x,   unpackHalf2x16(uint(b.v[e+1u])).x,
                         unpackHalf2x16(uint(b.v[e+2u])).x, unpackHalf2x16(uint(b.v[e+3u])).x);
            } else if (pc.k_type == 2u) {
                ConstBufU16 b = ConstBufU16(row_va);
                const uint e = c4 * 4u;
                v = vec4(uintBitsToFloat(uint(b.v[e])    << 16u), uintBitsToFloat(uint(b.v[e+1u]) << 16u),
                         uintBitsToFloat(uint(b.v[e+2u]) << 16u), uintBitsToFloat(uint(b.v[e+3u]) << 16u));
            } else {
                const uint blk = c4 >> 3u;
                const uint off = (c4 & 7u) * 4u;
                const uint64_t bva = row_va + uint64_t(blk) * 34ul;
                const float sc = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x;
                ConstBufI8 qs = ConstBufI8(bva + 2ul);
                v = vec4(float(qs.v[off]), float(qs.v[off+1u]), float(qs.v[off+2u]), float(qs.v[off+3u])) * sc;
            }
        }
        k_tile[r][c4] = f16vec4(v);
    }

    const uint kl = tid & 63u;
    const uint tl = tid >> 6u; // 0..3
    float score0 = 0.0;
    float score1 = 0.0;

    for (uint h = 0u; h < pc.n_heads; ++h) {
        barrier();
        const uint r  = tid >> 5u; // 0..7
        const uint c4 = tid & 31u;
        const uint t  = t0 + r;
        vec4 qv = vec4(0.0);
        if (t < pc.n_tokens) {
            const uint qb = h * pc.q_nb1 + t * pc.q_nb2 + s * pc.q_nb3 + c4 * 4u;
            ConstBufF32 qbuf = ConstBufF32(pc.q_va);
            qv = vec4(qbuf.v[qb], qbuf.v[qb+1u], qbuf.v[qb+2u], qbuf.v[qb+3u]);
        }
        q_tile[r][c4] = f16vec4(qv);
        if (tid < 8u) {
            const uint tw = t0 + tid;
            w_tile[tid] = (tw < pc.n_tokens)
                ? ((pc.w_va != 0ul) ? ConstBufF32(pc.w_va).v[h + tw * pc.w_nb1 + s * pc.w_nb3] : pc.w_const)
                : 0.0;
        }
        barrier();

        float qk0 = 0.0;
        float qk1 = 0.0;
        for (uint c = 0u; c < 32u; ++c) {
            const f16vec4 kv = k_tile[kl][c];
            qk0 += float(dot(kv, q_tile[tl][c]));
            qk1 += float(dot(kv, q_tile[tl + 4u][c]));
        }
        score0 += max(qk0, 0.0) * w_tile[tl];
        score1 += max(qk1, 0.0) * w_tile[tl + 4u];
    }

    const uint ik = ik0 + kl;
    if (ik >= pc.n_kv) return;

    const uint sm = s % pc.n_masks;
    const uint t_a = t0 + tl;
    if (t_a < pc.n_tokens) {
        const float mv = unpackHalf2x16(uint(ConstBufU16(pc.m_va).v[ik + t_a * pc.m_nb1 + sm * pc.m_nb3])).x;
        BufF32(pc.d_va).v[ik + t_a * pc.d_nb1 + s * pc.d_nb3] = score0 + mv;
    }
    const uint t_b = t0 + tl + 4u;
    if (t_b < pc.n_tokens) {
        const float mv = unpackHalf2x16(uint(ConstBufU16(pc.m_va).v[ik + t_b * pc.m_nb1 + sm * pc.m_nb3])).x;
        BufF32(pc.d_va).v[ik + t_b * pc.d_nb1 + s * pc.d_nb3] = score1 + mv;
    }
}
)GLSL";

struct lightning_indexer_push {
    uint64_t q_va, k_va, w_va, m_va, d_va;
    uint32_t n_kv, n_heads, n_tokens, n_masks;
    uint32_t q_nb1, q_nb2, q_nb3;
    uint32_t k_nb2, k_nb3;
    uint32_t w_nb1, w_nb3;
    uint32_t m_nb1, m_nb3;
    uint32_t d_nb1, d_nb3;
    uint32_t k_type;
    float    w_const;
};
static_assert(sizeof(lightning_indexer_push) <= AGX_MAX_PUSH_BYTES, "lightning_indexer_push > 256B");

// ----------------------------------------------------------------------------
// 30. Top-K Sparse Attention Mask (F16 & F32, optional score/blocks/extra)
// ----------------------------------------------------------------------------
static const char * k_glsl_top_k_mask = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufU32 { uint     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) coherent buffer BufU16      { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer BufU32      { uint     v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t m_va, k_va, s_va, b_va, e_va, d_va;
    uint     n_kv, n_top, n_pick, n_blk, n_extra;
    uint     has_score, dst_f16;
    uint     ne1, ne2;
    uint     m1, m2, m3;
    uint     nbm1, nbm2, nbm3;
    uint     nbd1, nbd2, nbd3;
} pc;

void keep_cell(const int c, const uint m_row, const uint d_row) {
    if (c >= 0 && uint(c) < pc.n_kv) {
        if (pc.dst_f16 != 0u) {
            BufU16(pc.d_va).v[d_row + uint(c)] = (pc.m_va != 0ul) ? ConstBufU16(pc.m_va).v[m_row + uint(c)] : uint16_t(0u);
        } else {
            BufU32(pc.d_va).v[d_row + uint(c)] = (pc.m_va != 0ul) ? ConstBufU32(pc.m_va).v[m_row + uint(c)] : 0u;
        }
    }
}

bool is_live_score(const uint s) {
    return s != 0xFF800000u && (s & 0x7FFFFFFFu) <= 0x7F800000u;
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint i1  = gl_WorkGroupID.x;
    const uint i2  = gl_WorkGroupID.y;
    const uint i3  = gl_WorkGroupID.z;

    const uint row   = i1 + pc.ne1 * (i2 + pc.ne2 * i3);
    const uint m_row = (i1 % pc.m1) * pc.nbm1 + (i2 % pc.m2) * pc.nbm2 + (i3 % pc.m3) * pc.nbm3;
    const uint d_row = i1 * pc.nbd1 + i2 * pc.nbd2 + i3 * pc.nbd3;

    if (pc.dst_f16 != 0u) {
        for (uint i = tid; i < pc.n_kv; i += 256u) {
            BufU16(pc.d_va).v[d_row + i] = uint16_t(0xFC00u);
        }
    } else {
        for (uint i = tid; i < pc.n_kv; i += 256u) {
            BufU32(pc.d_va).v[d_row + i] = 0xFF800000u;
        }
    }

    memoryBarrierBuffer();
    barrier();

    for (uint i = tid; i < pc.n_top + pc.n_extra; i += 256u) {
        if (i >= pc.n_top) {
            keep_cell(ConstBufI32(pc.e_va).v[row * pc.n_extra + (i - pc.n_top)], m_row, d_row);
            continue;
        }
        const int p = ConstBufI32(pc.k_va).v[row * pc.n_top + i];
        if (p < 0 || uint(p) >= pc.n_pick) {
            continue;
        }
        if (pc.has_score != 0u && !is_live_score(ConstBufU32(pc.s_va).v[row * pc.n_pick + uint(p)])) {
            continue;
        }
        if (pc.n_blk == 0u) {
            keep_cell(p, m_row, d_row);
            continue;
        }
        for (uint k = 0u; k < pc.n_blk; ++k) {
            keep_cell(ConstBufI32(pc.b_va).v[uint(p) * pc.n_blk + k], m_row, d_row);
        }
    }
}
)GLSL";

struct top_k_mask_push {
    uint64_t m_va, k_va, s_va, b_va, e_va, d_va;
    uint32_t n_kv, n_top, n_pick, n_blk, n_extra;
    uint32_t has_score, dst_f16;
    uint32_t ne1, ne2;
    uint32_t m1, m2, m3;
    uint32_t nbm1, nbm2, nbm3;
    uint32_t nbd1, nbd2, nbd3;
};
static_assert(sizeof(top_k_mask_push) <= AGX_MAX_PUSH_BYTES, "top_k_mask_push > 256B");

// ----------------------------------------------------------------------------
// 31. Large-K Top-K Radix Select (unordered top-K for K up to 4096, e.g. QSA K=512)
// ----------------------------------------------------------------------------
static const char * k_glsl_topk_radix = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufI32      { int   v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     ncols;
    uint     k;
    uint     nrows;
    uint     pad0;
} pc;

shared uint histo[256];
shared uint sg_scan[8];
shared uint sh_bucket;
shared uint sh_above;
shared uint sh_tied;
shared uint out_count;

uint f2ui(float x) {
    uint y = floatBitsToUint(x);
    return ((y & 0x80000000u) != 0u) ? (y ^ 0xFFFFFFFFu) : (y | 0x80000000u);
}

void main() {
    const uint row = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    if (row >= pc.nrows || pc.k == 0u || pc.ncols == 0u) return;

    const uint s_base = row * pc.ncols;
    const uint d_base = row * pc.k;

    if (pc.k >= pc.ncols) {
        for (uint i = tid; i < pc.ncols; i += 256u) {
            BufI32(pc.dst_va).v[d_base + i] = int(i);
        }
        return;
    }

    uint prefix  = 0u;
    uint desired = pc.k;

    for (int shift = 24; shift >= 0; shift -= 8) {
        histo[tid] = 0u;
        barrier();

        const uint hi_mask   = (shift >= 24) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        const uint prefix_hi = prefix & hi_mask;
        uint run_b = 256u;
        uint run_n = 0u;
        for (uint i = tid; i < pc.ncols; i += 256u) {
            const uint key = f2ui(ConstBufF32(pc.src_va).v[s_base + i]);
            if ((key & hi_mask) == prefix_hi) {
                const uint b = (key >> uint(shift)) & 255u;
                if (b != run_b) {
                    if (run_n != 0u) atomicAdd(histo[run_b], run_n);
                    run_b = b;
                    run_n = 0u;
                }
                run_n++;
            }
        }
        if (run_n != 0u) atomicAdd(histo[run_b], run_n);
        barrier();

        const uint c    = histo[255u - tid];
        uint       incl = subgroupInclusiveAdd(c);
        if (gl_SubgroupInvocationID == 31u) {
            sg_scan[gl_SubgroupID] = incl;
        }
        barrier();

        for (uint s = 0u; s < gl_SubgroupID; ++s) {
            incl += sg_scan[s];
        }
        if (incl - c < desired && incl >= desired) {
            sh_bucket = 255u - tid;
            sh_above  = incl - c;
            sh_tied   = c;
        }
        barrier();

        prefix  |= sh_bucket << uint(shift);
        desired -= sh_above;
        barrier();
    }

    const uint threshold = prefix;
    const bool all_ties  = (sh_tied == desired);
    if (tid == 0u) out_count = 0u;
    barrier();

    if (all_ties) {
        for (uint i = tid; i < pc.ncols; i += 256u) {
            if (f2ui(ConstBufF32(pc.src_va).v[s_base + i]) >= threshold) {
                BufI32(pc.dst_va).v[d_base + atomicAdd(out_count, 1u)] = int(i);
            }
        }
        return;
    }

    uint ct = 0u;
    for (uint i = tid; i < pc.ncols; i += 256u) {
        const uint key = f2ui(ConstBufF32(pc.src_va).v[s_base + i]);
        if (key > threshold) {
            BufI32(pc.dst_va).v[d_base + atomicAdd(out_count, 1u)] = int(i);
        }
        ct += (key == threshold) ? 1u : 0u;
    }
    const uint sg = gl_SubgroupID;
    const uint st = subgroupAdd(ct);
    if (subgroupElect()) {
        sg_scan[sg] = st;
    }
    barrier();

    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_off += sg_scan[s];
    }
    uint pos = (pc.k - desired) + sg_off + subgroupExclusiveAdd(ct);
    const uint pos_end = min(pc.k, pos + ct);
    for (uint i = tid; i < pc.ncols && pos < pos_end; i += 256u) {
        if (f2ui(ConstBufF32(pc.src_va).v[s_base + i]) == threshold) {
            BufI32(pc.dst_va).v[d_base + pos++] = int(i);
        }
    }
}
)GLSL";

struct topk_radix_push {
    uint64_t src_va, dst_va;
    uint32_t ncols, k, nrows, pad0;
};
static_assert(sizeof(topk_radix_push) <= AGX_MAX_PUSH_BYTES, "topk_radix_push > 256B");

// Multi-WG lock-free parallel ARGMAX (k==1, n_chunks=32) & small TOP_K (2<=k<=32, n_chunks=16)
// for large vocab rows (ne0 >= 4096, n_rows <= 16): 16-32x parallelism + vec4 loads!
static const char * k_glsl_topk_argmax_par = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufI32       { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufF32    { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufI32    { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer CohBufU32    { uint  v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint64_t tmp_val_va;  // [n_rows * n_chunks * k_out] floats
    uint64_t tmp_idx_va;  // [n_rows * n_chunks * k_out] ints
    uint64_t cnt_va;      // [n_rows * 32] uints (128B stride per row, self-resetting)
    uint     ne0;
    uint     k_out;       // 1..32
    uint     n_rows;      // 1..16
    uint     n_chunks;    // 32 for k==1, 16 for 2<=k<=32
} pc;

shared float s_val[512];
shared int   s_idx[512];
shared float s_red_v[8];
shared int   s_red_i[8];
shared uint  s_cnt;
shared uint  s_is_last;

bool better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

void bitonic_sort_desc(uint n, uint tid) {
    const uint half_n = n >> 1u;
    for (uint k = 2u; k <= n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < half_n) {
                uint low_mask = j - 1u;
                uint lo = ((tid & ~low_mask) << 1u) | (tid & low_mask);
                uint hi = lo | j;
                bool asc_dir = ((lo & k) == 0u);
                float va = s_val[lo]; int ia = s_idx[lo];
                float vb = s_val[hi]; int ib = s_idx[hi];
                bool a_before_b = better(va, ia, vb, ib);
                if (asc_dir ? (!a_before_b) : a_before_b) {
                    s_val[lo] = vb; s_idx[lo] = ib;
                    s_val[hi] = va; s_idx[hi] = ia;
                }
            }
            barrier();
        }
    }
}

void main() {
    const uint chunk = gl_WorkGroupID.x;
    const uint row   = gl_WorkGroupID.y;
    const uint tid   = gl_LocalInvocationID.x;
    const uint sg    = tid >> 5u;
    const uint ln    = tid & 31u;
    if (chunk >= pc.n_chunks || row >= pc.n_rows || pc.ne0 == 0u || pc.k_out == 0u) return;

    const float neg_inf = uintBitsToFloat(0xFF800000u);
    const uint64_t row_va = pc.src_va + uint64_t(row) * uint64_t(pc.ne0) * 4ul;
    const bool v4_ok = ((row_va & 15ul) == 0ul);
    uint chunk_sz = (pc.ne0 + pc.n_chunks - 1u) / pc.n_chunks;
    chunk_sz = (chunk_sz + 3u) & ~3u;
    const uint beg = min(chunk * chunk_sz, pc.ne0);
    const uint end = min(beg + chunk_sz, pc.ne0);

    // Fast path 1: ARGMAX (k_out == 1) — 32 WGs/row, 1 pass vec4, zero bitonic sort!
    if (pc.k_out == 1u) {
        float bv = neg_inf;
        int   bi = 0x7FFFFFFF;
        if (v4_ok) {
            const uint beg4 = beg >> 2u;
            const uint end4 = end >> 2u;
            ConstBufVec4 sb4 = ConstBufVec4(row_va);
            for (uint i4 = beg4 + tid; i4 < end4; i4 += 256u) {
                const vec4 vv = sb4.v[i4];
                const int b0 = int(i4 << 2u);
                if (better(vv.x, b0 + 0, bv, bi)) { bv = vv.x; bi = b0 + 0; }
                if (better(vv.y, b0 + 1, bv, bi)) { bv = vv.y; bi = b0 + 1; }
                if (better(vv.z, b0 + 2, bv, bi)) { bv = vv.z; bi = b0 + 2; }
                if (better(vv.w, b0 + 3, bv, bi)) { bv = vv.w; bi = b0 + 3; }
            }
            const uint tail = end4 << 2u;
            if (tail + tid < end) {
                const uint idx = tail + tid;
                const float v = ConstBufF32(row_va).v[idx];
                if (better(v, int(idx), bv, bi)) { bv = v; bi = int(idx); }
            }
        } else {
            ConstBufF32 sb = ConstBufF32(row_va);
            for (uint i = beg + tid; i < end; i += 256u) {
                const float v = sb.v[i];
                if (better(v, int(i), bv, bi)) { bv = v; bi = int(i); }
            }
        }

        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = subgroupShuffleXor(bv, off);
            const int   oi = subgroupShuffleXor(bi, off);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0u) { s_red_v[sg] = bv; s_red_i[sg] = bi; }
        barrier();

        if (sg == 0u) {
            float v = (ln < 8u) ? s_red_v[ln] : neg_inf;
            int   i = (ln < 8u) ? s_red_i[ln] : 0x7FFFFFFF;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = subgroupShuffleXor(v, off);
                const int   oi = subgroupShuffleXor(i, off);
                if (better(ov, oi, v, i)) { v = ov; i = oi; }
            }
            if (ln == 0u) {
                const uint slot = row * pc.n_chunks + chunk;
                CohBufF32(pc.tmp_val_va).v[slot] = v;
                CohBufI32(pc.tmp_idx_va).v[slot] = i;
            }
        }
        memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                      gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        barrier();

        if (tid == 0u) {
            const uint cidx = row * 32u;
            const uint prev = atomicAdd(CohBufU32(pc.cnt_va).v[cidx], 1u,
                                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                        gl_SemanticsAcquireRelease);
            const uint is_last = (prev + 1u == pc.n_chunks) ? 1u : 0u;
            if (is_last != 0u) {
                atomicStore(CohBufU32(pc.cnt_va).v[cidx], 0u,
                            gl_ScopeDevice, gl_StorageSemanticsBuffer,
                            gl_SemanticsRelease | gl_SemanticsMakeAvailable);
            }
            s_is_last = is_last;
        }
        barrier();
        if (s_is_last == 0u) return;

        memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                      gl_SemanticsAcquire | gl_SemanticsMakeVisible);
        if (sg == 0u) {
            const uint slot = row * pc.n_chunks + ln;
            float v = (ln < pc.n_chunks) ? CohBufF32(pc.tmp_val_va).v[slot] : neg_inf;
            int   i = (ln < pc.n_chunks) ? CohBufI32(pc.tmp_idx_va).v[slot] : 0x7FFFFFFF;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = subgroupShuffleXor(v, off);
                const int   oi = subgroupShuffleXor(i, off);
                if (better(ov, oi, v, i)) { v = ov; i = oi; }
            }
            if (ln == 0u) {
                BufI32(pc.dst_va).v[row] = i;
            }
        }
        return;
    }

    // Fast path 2: TOP_K (2 <= k_out <= 32, n_chunks <= 16 -> n_chunks * k_out <= 512)
    const uint K = pc.k_out;
    float local_best = neg_inf;
    int   local_bi   = 0x7FFFFFFF;
    if (v4_ok) {
        const uint beg4 = beg >> 2u;
        const uint end4 = end >> 2u;
        ConstBufVec4 sb4 = ConstBufVec4(row_va);
        for (uint i4 = beg4 + tid; i4 < end4; i4 += 256u) {
            const vec4 vv = sb4.v[i4];
            const int b0 = int(i4 << 2u);
            if (better(vv.x, b0 + 0, local_best, local_bi)) { local_best = vv.x; local_bi = b0 + 0; }
            if (better(vv.y, b0 + 1, local_best, local_bi)) { local_best = vv.y; local_bi = b0 + 1; }
            if (better(vv.z, b0 + 2, local_best, local_bi)) { local_best = vv.z; local_bi = b0 + 2; }
            if (better(vv.w, b0 + 3, local_best, local_bi)) { local_best = vv.w; local_bi = b0 + 3; }
        }
        const uint tail = end4 << 2u;
        if (tail + tid < end) {
            const uint idx = tail + tid;
            const float v = ConstBufF32(row_va).v[idx];
            if (better(v, int(idx), local_best, local_bi)) { local_best = v; local_bi = int(idx); }
        }
    } else {
        ConstBufF32 sb = ConstBufF32(row_va);
        for (uint i = beg + tid; i < end; i += 256u) {
            const float v = sb.v[i];
            if (better(v, int(i), local_best, local_bi)) { local_best = v; local_bi = int(i); }
        }
    }
    s_val[tid] = local_best;
    s_idx[tid] = local_bi;
    if (tid == 0u) s_cnt = 0u;
    barrier();

    bitonic_sort_desc(256u, tid);
    const float thresh = s_val[min(K - 1u, 255u)];
    barrier();

    if (v4_ok) {
        const uint beg4 = beg >> 2u;
        const uint end4 = end >> 2u;
        ConstBufVec4 sb4 = ConstBufVec4(row_va);
        for (uint i4 = beg4 + tid; i4 < end4; i4 += 256u) {
            const vec4 vv = sb4.v[i4];
            const int b0 = int(i4 << 2u);
            if (vv.x >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = vv.x; s_idx[sl] = b0 + 0; } }
            if (vv.y >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = vv.y; s_idx[sl] = b0 + 1; } }
            if (vv.z >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = vv.z; s_idx[sl] = b0 + 2; } }
            if (vv.w >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = vv.w; s_idx[sl] = b0 + 3; } }
        }
        const uint tail = end4 << 2u;
        if (tail + tid < end) {
            const uint idx = tail + tid;
            const float v = ConstBufF32(row_va).v[idx];
            if (v >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = v; s_idx[sl] = int(idx); } }
        }
    } else {
        ConstBufF32 sb = ConstBufF32(row_va);
        for (uint i = beg + tid; i < end; i += 256u) {
            const float v = sb.v[i];
            if (v >= thresh) { uint sl = atomicAdd(s_cnt, 1u); if (sl < 512u) { s_val[sl] = v; s_idx[sl] = int(i); } }
        }
    }
    barrier();

    const uint total_cands = s_cnt;
    const uint out_base = (row * pc.n_chunks + chunk) * K;
    if (total_cands <= 512u) {
        if (tid >= total_cands) { s_val[tid] = neg_inf; s_idx[tid] = 0x7FFFFFFF; }
        if (tid + 256u >= total_cands) { s_val[tid + 256u] = neg_inf; s_idx[tid + 256u] = 0x7FFFFFFF; }
        barrier();
        bitonic_sort_desc(512u, tid);
        if (tid < K) {
            CohBufF32(pc.tmp_val_va).v[out_base + tid] = s_val[tid];
            CohBufI32(pc.tmp_idx_va).v[out_base + tid] = s_idx[tid];
        }
    } else {
        // Extreme-tie fallback (>512 ties in chunk)
        float last_v = uintBitsToFloat(0x7F800000u);
        int   last_i = -1;
        ConstBufF32 sb = ConstBufF32(row_va);
        for (uint k = 0u; k < K; ++k) {
            float bv = neg_inf;
            int   bi = 0x7FFFFFFF;
            for (uint i = beg + tid; i < end; i += 256u) {
                const int ii = int(i);
                const float v = sb.v[i];
                if (k > 0u && (v > last_v || (v == last_v && ii <= last_i))) continue;
                if (better(v, ii, bv, bi)) { bv = v; bi = ii; }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = subgroupShuffleXor(bv, off);
                const int   oi = subgroupShuffleXor(bi, off);
                if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0u) { s_red_v[sg] = bv; s_red_i[sg] = bi; }
            barrier();
            if (sg == 0u) {
                float v = (ln < 8u) ? s_red_v[ln] : neg_inf;
                int   i = (ln < 8u) ? s_red_i[ln] : 0x7FFFFFFF;
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = subgroupShuffleXor(v, off);
                    const int   oi = subgroupShuffleXor(i, off);
                    if (better(ov, oi, v, i)) { v = ov; i = oi; }
                }
                if (ln == 0u) {
                    s_red_v[0] = v;
                    s_red_i[0] = i;
                    CohBufF32(pc.tmp_val_va).v[out_base + k] = v;
                    CohBufI32(pc.tmp_idx_va).v[out_base + k] = i;
                }
            }
            barrier();
            last_v = s_red_v[0];
            last_i = s_red_i[0];
            barrier();
        }
    }

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();

    if (tid == 0u) {
        const uint cidx = row * 32u;
        const uint prev = atomicAdd(CohBufU32(pc.cnt_va).v[cidx], 1u,
                                    gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                    gl_SemanticsAcquireRelease);
        const uint is_last = (prev + 1u == pc.n_chunks) ? 1u : 0u;
        if (is_last != 0u) {
            atomicStore(CohBufU32(pc.cnt_va).v[cidx], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        s_is_last = is_last;
    }
    barrier();
    if (s_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    const uint total_m = pc.n_chunks * K; // <= 512
    const uint m_base  = row * total_m;
    uint n_pad = 1u;
    while (n_pad < total_m) n_pad <<= 1u;
    if (tid < n_pad) {
        s_val[tid] = (tid < total_m) ? CohBufF32(pc.tmp_val_va).v[m_base + tid] : neg_inf;
        s_idx[tid] = (tid < total_m) ? CohBufI32(pc.tmp_idx_va).v[m_base + tid] : 0x7FFFFFFF;
    }
    if (tid + 256u < n_pad) {
        const uint i2 = tid + 256u;
        s_val[i2] = (i2 < total_m) ? CohBufF32(pc.tmp_val_va).v[m_base + i2] : neg_inf;
        s_idx[i2] = (i2 < total_m) ? CohBufI32(pc.tmp_idx_va).v[m_base + i2] : 0x7FFFFFFF;
    }
    barrier();

    bitonic_sort_desc(n_pad, tid);
    if (tid < K) {
        BufI32(pc.dst_va).v[row * K + tid] = s_idx[tid];
    }
}
)GLSL";

struct topk_argmax_par_push {
    uint64_t src_va, dst_va, tmp_val_va, tmp_idx_va, cnt_va;
    uint32_t ne0, k_out, n_rows, n_chunks;
};
static_assert(sizeof(topk_argmax_par_push) <= AGX_MAX_PUSH_BYTES, "topk_argmax_par_push > 256B");

// ============================================================================
// Wave 1: Zero-Sync GPU D2D Copy & 1-Submit Batched GPU Sampler Shaders
// Note: NEVER read gl_NumWorkGroups (zeroed on AGX HAL200); pass grid dims via pc.
// ============================================================================

[[maybe_unused]] static const char * k_glsl_agx_copy_u32 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufU32  { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufU32       { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufU32x4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)          buffer BufU32x4      { uvec4 v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     n_u32;
    uint     use_vec4; // 1 if src_va, dst_va 16B aligned and n_u32 % 4 == 0
    uint     total_threads;
    uint     pad0;
} pc;

void main() {
    const uint gid = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;
    if (pc.use_vec4 != 0u) {
        const uint n4 = pc.n_u32 >> 2u;
        ConstBufU32x4 s4 = ConstBufU32x4(pc.src_va);
        BufU32x4      d4 = BufU32x4(pc.dst_va);
        for (uint i = gid; i < n4; i += pc.total_threads) {
            d4.v[i] = s4.v[i];
        }
    } else {
        ConstBufU32 s1 = ConstBufU32(pc.src_va);
        BufU32      d1 = BufU32(pc.dst_va);
        for (uint i = gid; i < pc.n_u32; i += pc.total_threads) {
            d1.v[i] = s1.v[i];
        }
    }
}
)GLSL";

struct agx_copy_u32_push {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_u32;
    uint32_t use_vec4;
    uint32_t total_threads;
    uint32_t pad0;
};
static_assert(sizeof(agx_copy_u32_push) <= AGX_MAX_PUSH_BYTES, "agx_copy_u32_push > 256B");

struct alignas(16) agx_gpu_sample_slot {
    uint64_t logits_va;       //  0..  7
    uint64_t pen_va;          //  8.. 15  (ivec2: token_id, count)
    uint64_t bias_va;         // 16.. 23  (uvec2: token_id, floatBitsToUint(bias))
    uint64_t save_pen_va;     // 24.. 31
    uint64_t save_bias_va;    // 32.. 39
    uint32_t n_vocab;         // 40.. 43
    uint32_t n_penalties;     // 44.. 47
    uint32_t n_biases;        // 48.. 51
    uint32_t flags;           // 52.. 55  (bit 0: is_greedy, bit 1: preserve_logits)
    float    penalty_repeat;  // 56.. 59
    float    penalty_freq;    // 60.. 63
    float    penalty_present; // 64.. 67
    float    temp;            // 68.. 71
    int32_t  top_k;           // 72.. 75
    float    top_p;           // 76.. 79
    float    min_p;           // 80.. 83
    uint32_t min_keep;        // 84.. 87
    float    rng_u;           // 88.. 91
    uint32_t rng_lo;          // 92.. 95
    uint32_t rng_hi;          // 96.. 99
    uint32_t pad0;            // 100..103
    uint64_t cand_va;         // 104..111 (2048 * uvec2: floatBits, token_id)
    uint64_t pad1;            // 112..119
    uint64_t pad2;            // 120..127
};
static_assert(sizeof(agx_gpu_sample_slot) == 128, "agx_gpu_sample_slot must be 128B");

// Dispatch 1 (and optional restore): apply (mode=0) or restore (mode=1) sparse biases & penalties
[[maybe_unused]] static const char * k_glsl_agx_sample_scatter = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct SampleSlot {
    uint64_t logits_va;
    uint64_t pen_va;
    uint64_t bias_va;
    uint64_t save_pen_va;
    uint64_t save_bias_va;
    uint     n_vocab;
    uint     n_penalties;
    uint     n_biases;
    uint     flags;
    float    penalty_repeat;
    float    penalty_freq;
    float    penalty_present;
    float    temp;
    int      top_k;
    float    top_p;
    float    min_p;
    uint     min_keep;
    float    rng_u;
    uint     rng_lo;
    uint     rng_hi;
    uint     pad0;
    uint64_t cand_va;
    uint64_t pad1;
    uint64_t pad2;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer SlotBuf   { SampleSlot v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer PenBuf    { ivec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer BiasBuf   { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufF32    { float v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t slots_va;
    uint     n_slots;
    uint     mode; // 0 = apply (and save if preserve), 1 = restore saved logits
} pc;

void main() {
    const uint s = gl_WorkGroupID.x;
    if (s >= pc.n_slots) return;
    const uint tid = gl_LocalInvocationID.x;
    const SampleSlot sd = SlotBuf(pc.slots_va).v[s];
    const bool preserve = (sd.flags & 2u) != 0u;
    BufF32 logits = BufF32(sd.logits_va);

    if (pc.mode == 0u) {
        // 1. Apply sparse logit biases (unique token_ids ensured by host staging)
        if (sd.n_biases > 0u && sd.bias_va != 0ul) {
            BiasBuf biases = BiasBuf(sd.bias_va);
            for (uint i = tid; i < sd.n_biases; i += 256u) {
                uvec2 e = biases.v[i];
                uint tok = e.x;
                if (tok < sd.n_vocab) {
                    float orig = logits.v[tok];
                    if (preserve && sd.save_bias_va != 0ul) {
                        BufF32(sd.save_bias_va).v[i] = orig;
                    }
                    logits.v[tok] = orig + uintBitsToFloat(e.y);
                }
            }
            memoryBarrierBuffer();
            barrier();
        }
        // 2. Apply sparse penalties (exact llama_sampler_penalties_apply formula)
        if (sd.n_penalties > 0u && sd.pen_va != 0ul) {
            PenBuf pens = PenBuf(sd.pen_va);
            for (uint i = tid; i < sd.n_penalties; i += 256u) {
                ivec2 e = pens.v[i];
                int tok_i = e.x;
                int cnt   = e.y;
                if (tok_i >= 0 && uint(tok_i) < sd.n_vocab && cnt > 0) {
                    uint tok = uint(tok_i);
                    float orig = logits.v[tok];
                    if (preserve && sd.save_pen_va != 0ul) {
                        BufF32(sd.save_pen_va).v[i] = orig;
                    }
                    float l = (orig <= 0.0) ? (orig * sd.penalty_repeat) : (orig / sd.penalty_repeat);
                    l -= float(cnt) * sd.penalty_freq + sd.penalty_present;
                    logits.v[tok] = l;
                }
            }
        }
    } else if (preserve) {
        // Restore in exact reverse order: penalties first, then biases
        if (sd.n_penalties > 0u && sd.pen_va != 0ul && sd.save_pen_va != 0ul) {
            PenBuf pens = PenBuf(sd.pen_va);
            for (uint i = tid; i < sd.n_penalties; i += 256u) {
                int tok_i = pens.v[i].x;
                int cnt   = pens.v[i].y;
                if (tok_i >= 0 && uint(tok_i) < sd.n_vocab && cnt > 0) {
                    logits.v[uint(tok_i)] = BufF32(sd.save_pen_va).v[i];
                }
            }
            memoryBarrierBuffer();
            barrier();
        }
        if (sd.n_biases > 0u && sd.bias_va != 0ul && sd.save_bias_va != 0ul) {
            BiasBuf biases = BiasBuf(sd.bias_va);
            for (uint i = tid; i < sd.n_biases; i += 256u) {
                uint tok = biases.v[i].x;
                if (tok < sd.n_vocab) {
                    logits.v[tok] = BufF32(sd.save_bias_va).v[i];
                }
            }
        }
    }
}
)GLSL";

struct agx_sample_scatter_push {
    uint64_t slots_va;
    uint32_t n_slots;
    uint32_t mode;
};
static_assert(sizeof(agx_sample_scatter_push) <= AGX_MAX_PUSH_BYTES, "agx_sample_scatter_push > 256B");

// Dispatch 2: Multi-WG parallel argmax + global max with lock-free last-WG finalize (0 sense-barriers)
[[maybe_unused]] static const char * k_glsl_agx_sample_argmax_stats = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct SampleSlot {
    uint64_t logits_va;
    uint64_t pen_va;
    uint64_t bias_va;
    uint64_t save_pen_va;
    uint64_t save_bias_va;
    uint     n_vocab;
    uint     n_penalties;
    uint     n_biases;
    uint     flags;
    float    penalty_repeat;
    float    penalty_freq;
    float    penalty_present;
    float    temp;
    int      top_k;
    float    top_p;
    float    min_p;
    uint     min_keep;
    float    rng_u;
    uint     rng_lo;
    uint     rng_hi;
    uint     pad0;
    uint64_t cand_va;
    uint64_t pad1;
    uint64_t pad2;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer SlotBuf      { SampleSlot v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufF32       { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufI32       { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufU32Coh    { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufF32Coh    { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufI32Coh    { int   v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t slots_va;
    uint64_t part_val_va;  // [n_slots * n_chunks] float
    uint64_t part_id_va;   // [n_slots * n_chunks] int
    uint64_t done_cnt_va;  // [n_slots] uint (zeroed by host)
    uint64_t gmax_val_va;  // [n_slots] float
    uint64_t gmax_id_va;   // [n_slots] int
    uint64_t out_tok_va;   // [n_slots] int
    uint64_t out_prob_va;  // [n_slots] float
    uint     n_slots;
    uint     n_chunks;     // <= 32
} pc;

shared float sh_val[8];
shared int   sh_id[8];
shared uint  sh_last;

void main() {
    const uint chunk = gl_WorkGroupID.x;
    const uint s     = gl_WorkGroupID.y;
    if (s >= pc.n_slots || chunk >= pc.n_chunks) return;

    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;

    const SampleSlot sd = SlotBuf(pc.slots_va).v[s];
    const uint nv = sd.n_vocab;
    const float neg_inf = -uintBitsToFloat(0x7F800000u);

    const uint per_chunk = (nv + pc.n_chunks - 1u) / pc.n_chunks;
    const uint c_beg     = min(chunk * per_chunk, nv);
    const uint c_end     = min(c_beg + per_chunk, nv);

    float best_v = neg_inf;
    int   best_i = 0x7FFFFFFF;

    ConstBufF32 lbuf = ConstBufF32(sd.logits_va);
    const bool aligned16 = ((sd.logits_va & 15ul) == 0ul);
    uint i = c_beg + tid;

    if (aligned16) {
        // Align start to multiple of 4 for vec4 inner loop
        uint v_beg = (c_beg + 3u) & ~3u;
        uint v_end = c_end & ~3u;
        // Head scalar elements [c_beg, min(v_beg, c_end))
        if (c_beg + tid < min(v_beg, c_end)) {
            uint idx = c_beg + tid;
            float v = lbuf.v[idx];
            if (v > best_v || (v == best_v && int(idx) < best_i)) {
                best_v = v;
                best_i = int(idx);
            }
        }
        // Main vec4 loop
        ConstBufVec4 lbuf4 = ConstBufVec4(sd.logits_va);
        uint i4_beg = v_beg >> 2u;
        uint i4_end = v_end >> 2u;
        for (uint j4 = i4_beg + tid; j4 < i4_end; j4 += 256u) {
            vec4 vv = lbuf4.v[j4];
            int b_id = int(j4 << 2u);
            if (vv.x > best_v || (vv.x == best_v && b_id + 0 < best_i)) { best_v = vv.x; best_i = b_id + 0; }
            if (vv.y > best_v || (vv.y == best_v && b_id + 1 < best_i)) { best_v = vv.y; best_i = b_id + 1; }
            if (vv.z > best_v || (vv.z == best_v && b_id + 2 < best_i)) { best_v = vv.z; best_i = b_id + 2; }
            if (vv.w > best_v || (vv.w == best_v && b_id + 3 < best_i)) { best_v = vv.w; best_i = b_id + 3; }
        }
        // Tail scalar elements [max(v_end, v_beg), c_end)
        uint t_beg = max(v_end, v_beg);
        if (t_beg + tid < c_end) {
            uint idx = t_beg + tid;
            float v = lbuf.v[idx];
            if (v > best_v || (v == best_v && int(idx) < best_i)) {
                best_v = v;
                best_i = int(idx);
            }
        }
    } else {
        for (; i < c_end; i += 256u) {
            float v = lbuf.v[i];
            if (v > best_v || (v == best_v && int(i) < best_i)) {
                best_v = v;
                best_i = int(i);
            }
        }
    }

    // Subgroup reduction (exact smallest-id tie-break)
    float sg_max = subgroupMax(best_v);
    int   cand_i = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
    int   sg_id_min = subgroupMin(cand_i);
    if (lane_id == 0u) {
        sh_val[sg_id] = sg_max;
        sh_id[sg_id]  = sg_id_min;
    }
    barrier();

    if (tid == 0u) {
        float wg_v = neg_inf;
        int   wg_i = 0x7FFFFFFF;
        for (uint g = 0u; g < 8u; ++g) {
            float gv = sh_val[g];
            int   gi = sh_id[g];
            if (gv > wg_v || (gv == wg_v && gi < wg_i)) {
                wg_v = gv;
                wg_i = gi;
            }
        }
        const uint p_idx = s * pc.n_chunks + chunk;
        BufF32Coh(pc.part_val_va).v[p_idx] = wg_v;
        BufI32Coh(pc.part_id_va).v[p_idx]  = wg_i;
        memoryBarrierBuffer();
        uint done = atomicAdd(BufU32Coh(pc.done_cnt_va).v[s], 1u) + 1u;
        sh_last = (done == pc.n_chunks) ? 1u : 0u;
    }
    barrier();

    if (sh_last != 0u && sg_id == 0u) {
        float cv = neg_inf;
        int   ci = 0x7FFFFFFF;
        if (lane_id < pc.n_chunks) {
            const uint p_idx = s * pc.n_chunks + lane_id;
            cv = BufF32Coh(pc.part_val_va).v[p_idx];
            ci = BufI32Coh(pc.part_id_va).v[p_idx];
        }
        float gm = subgroupMax(cv);
        int   gi = subgroupMin((cv == gm) ? ci : 0x7FFFFFFF);
        if (lane_id == 0u) {
            if (gi == 0x7FFFFFFF) gi = 0;
            BufF32Coh(pc.gmax_val_va).v[s] = gm;
            BufI32Coh(pc.gmax_id_va).v[s]  = gi;
            if ((sd.flags & 1u) != 0u) {
                BufI32(pc.out_tok_va).v[s]  = gi;
                BufF32(pc.out_prob_va).v[s] = 1.0;
            }
        }
    }
}
)GLSL";

struct agx_sample_argmax_push {
    uint64_t slots_va;
    uint64_t part_val_va;
    uint64_t part_id_va;
    uint64_t done_cnt_va;
    uint64_t gmax_val_va;
    uint64_t gmax_id_va;
    uint64_t out_tok_va;
    uint64_t out_prob_va;
    uint32_t n_slots;
    uint32_t n_chunks;
};
static_assert(sizeof(agx_sample_argmax_push) <= AGX_MAX_PUSH_BYTES, "agx_sample_argmax_push > 256B");

// Dispatch 3 (stochastic slots only): collect candidates >= thresh + parallel bitonic sort + top_k/top_p/min_p/temp draw
[[maybe_unused]] static const char * k_glsl_agx_sample_stoch = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct SampleSlot {
    uint64_t logits_va;
    uint64_t pen_va;
    uint64_t bias_va;
    uint64_t save_pen_va;
    uint64_t save_bias_va;
    uint     n_vocab;
    uint     n_penalties;
    uint     n_biases;
    uint     flags;
    float    penalty_repeat;
    float    penalty_freq;
    float    penalty_present;
    float    temp;
    int      top_k;
    float    top_p;
    float    min_p;
    uint     min_keep;
    float    rng_u;
    uint     rng_lo;
    uint     rng_hi;
    uint     pad0;
    uint64_t cand_va;
    uint64_t pad1;
    uint64_t pad2;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer SlotBuf      { SampleSlot v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufF32       { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)           buffer BufI32       { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  coherent buffer CandBufCoh   { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufU32Coh    { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufF32Coh    { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent buffer BufI32Coh    { int   v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t slots_va;
    uint64_t gmax_val_va;    // [n_slots] float
    uint64_t gmax_id_va;     // [n_slots] int
    uint64_t cand_cnt_va;    // [n_slots] uint (zeroed by host)
    uint64_t done_cnt_va;    // [n_slots] uint (zeroed by host)
    uint64_t gumbel_val_va;  // [n_slots * n_chunks] float
    uint64_t gumbel_id_va;   // [n_slots * n_chunks] int
    uint64_t out_tok_va;     // [n_slots] int
    uint64_t out_prob_va;    // [n_slots] float
    uint     n_slots;
    uint     n_chunks;       // <= 32
    uint     cand_cap;       // 2048
    uint     pad0;
} pc;

shared float sh_val[2048];
shared int   sh_id[2048];
shared float sh_gv[8];
shared int   sh_gi[8];
shared uint  sh_last;

float hash_u01(uint k, uint s0, uint s1) {
    uint x = k ^ s0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= s1;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    // Map to (0, 1) strictly avoiding 0.0 and 1.0 for -log(-log(u))
    return (float(x >> 8u) + 0.5) * (1.0 / 16777216.0);
}

void main() {
    const uint chunk = gl_WorkGroupID.x;
    const uint s     = gl_WorkGroupID.y;
    if (s >= pc.n_slots || chunk >= pc.n_chunks) return;

    const SampleSlot sd = SlotBuf(pc.slots_va).v[s];
    if ((sd.flags & 1u) != 0u) return; // greedy slot already finalized in Dispatch 2

    const uint tid     = gl_LocalInvocationID.x;
    const uint sg_id   = tid >> 5u;
    const uint lane_id = tid & 31u;
    const float neg_inf = -uintBitsToFloat(0x7F800000u);

    const uint  nv     = sd.n_vocab;
    const float gmax   = BufF32Coh(pc.gmax_val_va).v[s];
    const float eff_t  = max(sd.temp, 1e-6);
    const float inv_t  = 1.0 / eff_t;
    const bool  unfiltered = (sd.top_k <= 0) && (sd.top_p <= 0.0 || sd.top_p >= 1.0) && (sd.min_p <= 0.0);

    float thresh = gmax - 18.0 * max(eff_t, 1.0);
    if (sd.min_p > 0.0 && sd.min_keep <= 1u) {
        thresh = max(thresh, gmax + log(sd.min_p) - 1e-4);
    }

    const uint per_chunk = (nv + pc.n_chunks - 1u) / pc.n_chunks;
    const uint c_beg     = min(chunk * per_chunk, nv);
    const uint c_end     = min(c_beg + per_chunk, nv);

    ConstBufF32 lbuf = ConstBufF32(sd.logits_va);
    CandBufCoh  cbuf = CandBufCoh(sd.cand_va);

    float gbest_v = neg_inf;
    int   gbest_i = 0x7FFFFFFF;

    for (uint i = c_beg + tid; i < c_end; i += 256u) {
        float v = lbuf.v[i];
        if (v >= thresh) {
            uint pos = atomicAdd(BufU32Coh(pc.cand_cnt_va).v[s], 1u);
            if (pos < pc.cand_cap) {
                cbuf.v[pos] = uvec2(floatBitsToUint(v), i);
            }
        }
        if (unfiltered && !(v != v) && v > neg_inf) {
            float u  = hash_u01(i, sd.rng_lo, sd.rng_hi);
            float gv = (v - gmax) * inv_t - log(-log(u));
            if (gv > gbest_v || (gv == gbest_v && int(i) < gbest_i)) {
                gbest_v = gv;
                gbest_i = int(i);
            }
        }
    }

    if (unfiltered) {
        float sgm = subgroupMax(gbest_v);
        int   sgi = subgroupMin((gbest_v == sgm) ? gbest_i : 0x7FFFFFFF);
        if (lane_id == 0u) {
            sh_gv[sg_id] = sgm;
            sh_gi[sg_id] = sgi;
        }
        barrier();
        if (tid == 0u) {
            float wv = neg_inf;
            int   wi = 0x7FFFFFFF;
            for (uint g = 0u; g < 8u; ++g) {
                if (sh_gv[g] > wv || (sh_gv[g] == wv && sh_gi[g] < wi)) {
                    wv = sh_gv[g];
                    wi = sh_gi[g];
                }
            }
            const uint p_idx = s * pc.n_chunks + chunk;
            BufF32Coh(pc.gumbel_val_va).v[p_idx] = wv;
            BufI32Coh(pc.gumbel_id_va).v[p_idx]  = wi;
        }
    }

    if (tid == 0u) {
        memoryBarrierBuffer();
        uint done = atomicAdd(BufU32Coh(pc.done_cnt_va).v[s], 1u) + 1u;
        sh_last = (done == pc.n_chunks) ? 1u : 0u;
    }
    barrier();
    if (sh_last == 0u) return;

    const uint total_cand = BufU32Coh(pc.cand_cnt_va).v[s];
    if (unfiltered && total_cand > pc.cand_cap) {
        // Exact full-vocab Gumbel-Max fallback for flat high-temp distributions
        if (sg_id == 0u) {
            float cv = neg_inf;
            int   ci = 0x7FFFFFFF;
            if (lane_id < pc.n_chunks) {
                const uint p_idx = s * pc.n_chunks + lane_id;
                cv = BufF32Coh(pc.gumbel_val_va).v[p_idx];
                ci = BufI32Coh(pc.gumbel_id_va).v[p_idx];
            }
            float gm = subgroupMax(cv);
            int   gi = subgroupMin((cv == gm) ? ci : 0x7FFFFFFF);
            if (lane_id == 0u) {
                if (gi == 0x7FFFFFFF) gi = BufI32Coh(pc.gmax_id_va).v[s];
                BufI32(pc.out_tok_va).v[s]  = gi;
                BufF32(pc.out_prob_va).v[s] = 0.0;
            }
        }
        return;
    }

    const uint n_cand = min(total_cand, pc.cand_cap);
    if (n_cand == 0u) {
        if (tid == 0u) {
            BufI32(pc.out_tok_va).v[s]  = BufI32Coh(pc.gmax_id_va).v[s];
            BufF32(pc.out_prob_va).v[s] = 1.0;
        }
        return;
    }

    // Round up P to next power of 2 in [2, 2048]
    uint P = 2u;
    while (P < n_cand && P < 2048u) P <<= 1u;

    for (uint i = tid; i < P; i += 256u) {
        if (i < n_cand) {
            uvec2 e = cbuf.v[i];
            sh_val[i] = uintBitsToFloat(e.x);
            sh_id[i]  = int(e.y);
        } else {
            sh_val[i] = neg_inf;
            sh_id[i]  = 0x7FFFFFFF;
        }
    }
    barrier();

    // Parallel bitonic sort: descending val, ascending id tie-break
    for (uint k = 2u; k <= P; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint low_mask = j - 1u;
            for (uint p = tid; p < (P >> 1u); p += 256u) {
                const uint ix  = ((p & ~low_mask) << 1u) | (p & low_mask);
                const uint ixj = ix | j;
                const bool asc_dir = ((ix & k) != 0u);
                const float va = sh_val[ix];
                const int   ia = sh_id[ix];
                const float vb = sh_val[ixj];
                const int   ib = sh_id[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc_dir ? a_better : !a_better) {
                    sh_val[ix]  = vb; sh_id[ix]  = ib;
                    sh_val[ixj] = va; sh_id[ixj] = ia;
                }
            }
            barrier();
        }
    }

    // Exact llama.cpp filter chain on sorted sh_val[0..n_cand-1]
    if (tid == 0u) {
        uint n_keep   = n_cand;
        uint min_keep = max(sd.min_keep, 1u);
        if (min_keep > n_cand) min_keep = n_cand;

        if (sd.top_k > 0 && uint(sd.top_k) < n_keep) {
            n_keep = max(uint(sd.top_k), min_keep);
        }

        if (sd.top_p > 0.0 && sd.top_p < 1.0 && n_keep > min_keep) {
            float ml = sh_val[0];
            float se = 0.0;
            for (uint i = 0u; i < n_keep; ++i) se += exp(sh_val[i] - ml);
            float inv_se = (se > 0.0) ? (1.0 / se) : 0.0;
            float cum = 0.0;
            uint nk = n_keep;
            for (uint i = 0u; i < n_keep; ++i) {
                cum += exp(sh_val[i] - ml) * inv_se;
                if (cum >= sd.top_p && (i + 1u) >= min_keep) {
                    nk = i + 1u;
                    break;
                }
            }
            n_keep = nk;
        }

        if (sd.min_p > 0.0 && n_keep > min_keep) {
            float min_l = sh_val[0] + log(sd.min_p);
            uint nk = min_keep;
            for (uint i = min_keep; i < n_keep; ++i) {
                if (sh_val[i] >= min_l) {
                    nk = i + 1u;
                } else {
                    break;
                }
            }
            n_keep = nk;
        }

        float ml = sh_val[0];
        float se = 0.0;
        for (uint i = 0u; i < n_keep; ++i) {
            se += exp((sh_val[i] - ml) * inv_t);
        }
        float target = sd.rng_u * se;
        float acc    = 0.0;
        uint  pick   = n_keep - 1u;
        float pick_e = 0.0;
        for (uint i = 0u; i < n_keep; ++i) {
            float ev = exp((sh_val[i] - ml) * inv_t);
            acc += ev;
            if (acc >= target) {
                pick = i;
                pick_e = ev;
                break;
            }
            pick_e = ev;
        }
        BufI32(pc.out_tok_va).v[s]  = sh_id[pick];
        BufF32(pc.out_prob_va).v[s] = (se > 0.0) ? (pick_e / se) : 1.0;
    }
}
)GLSL";

struct agx_sample_stoch_push {
    uint64_t slots_va;
    uint64_t gmax_val_va;
    uint64_t gmax_id_va;
    uint64_t cand_cnt_va;
    uint64_t done_cnt_va;
    uint64_t gumbel_val_va;
    uint64_t gumbel_id_va;
    uint64_t out_tok_va;
    uint64_t out_prob_va;
    uint32_t n_slots;
    uint32_t n_chunks;
    uint32_t cand_cap;
    uint32_t pad0;
};
static_assert(sizeof(agx_sample_stoch_push) <= AGX_MAX_PUSH_BYTES, "agx_sample_stoch_push > 256B");

// ============================================================================
// Wave 4 Pillar 2: General 32-ActSG Graph Fusion Shaders (0 sense-barriers!)
//   1. k_glsl_hc_post_norm          (80x): DSV4_HC_POST + grouped 4-stream hc_norm
//   2. k_glsl_router_gemm_top8_grp  (40x): Lock-free last-WG Router GEMM + Top-8 + AgxMoeM8Group
//   3. k_glsl_shexp_gu_silu         (40x): Dual-weight shared expert gate+up+SwiGLU + gate_inp+sigmoid
//   4. k_glsl_shexp_down_gated      (40x): Shared expert down * sigmoid(gate)
//   5. k_glsl_qsa_prep              (11x): Fused Q/K RMSNorm + IMRoPE/NEOX RoPE + K/V cache scatter
// ============================================================================

// 1. k_glsl_hc_post_norm: 4 WGs/token (1 WG per HC stream idst=0..3), 256T, 32 ActSGs/core
static const char * k_glsl_hc_post_norm = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer ConstBufF32  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ConstBufVec4 { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16)          buffer BufVec4      { vec4  v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t x_va;
    uint64_t r_va;
    uint64_t p_va;
    uint64_t c_va;
    uint64_t d_va;   // res_hc [n_embd, 4, n_tokens]
    uint64_t w_va;   // hc_norm gamma [n_embd, 4]
    uint64_t xn_va;  // normalized output [n_embd, 4, n_tokens]
    uint     n_embd;
    uint     n_tokens;
    uint     nbx1;   // floats
    uint     nbr1, nbr2;
    uint     nbp0, nbp1;
    uint     nbc0, nbc1, nbc2;
    uint     nbd1, nbd2;
    uint     nbw1;
    uint     nbxn1, nbxn2;
    uint     flags;  // bit 0: apply p_scale*sigmoid(p)+p_bias; bit 1: w_va is 1D [n_embd] broadcast; bit 2: 1-WG/token; bit 3: 1-WG 2-pass all-token (M<=16)
    float    p_scale;
    float    p_bias;
    float    norm_eps;
    uint     pad0;
} pc;

#ifndef HC_MODE
#define HC_MODE 0
#endif

#if HC_MODE == 0
shared float sh_p;
shared float sh_comb[4];
shared float sh_ss[8];
#elif HC_MODE == 1
shared float sh_p4[4];
shared float sh_c4[4][4];
shared float sh_ss4[4][8];
#else
shared float sh_p_all[16][4];
shared float sh_c_all[16][4][4];
shared float sh_ss_all[16][4][8];
shared float sh_inv_rms_all[16][4];
#endif

void main() {
    const uint idst = gl_WorkGroupID.x; // 0..3 (or 0 in 1-WG mode)
    const uint it   = gl_WorkGroupID.y;
    const uint tid  = gl_LocalInvocationID.x;
    const uint sg   = tid >> 5u;
    const uint ln   = tid & 31u;
    if (it >= pc.n_tokens) return;

    const uint n4     = pc.n_embd >> 2u;
    const uint rs14   = pc.nbr1 >> 2u;
    const uint ds14   = pc.nbd1 >> 2u;
    const uint xns14  = pc.nbxn1 >> 2u;
    const uint ws14   = ((pc.flags & 2u) != 0u) ? 0u : (pc.nbw1 >> 2u);

    ConstBufVec4 xb  = ConstBufVec4(pc.x_va);
    ConstBufVec4 rb  = ConstBufVec4(pc.r_va);
    BufVec4      db  = BufVec4(pc.d_va);

#if HC_MODE == 2
    // Mode 2 (flags & 8u): 1-WG 2-pass all-token alias-safe mode (M <= 16, <= 48 GPR32, 0 spills):
    //   Preloads ALL tokens of (p, c) into shared memory BEFORE Pass 1 writes d_va ->
    //   d_va may overlap p, c, and equal-stride r; xn_va may arbitrarily overlap x, r, p, c!
    //   Writes db one stream at a time (1 vec4 d live) and defers wb/xnb until Pass 2.
    {
        const uint nt = pc.n_tokens;
        if (tid < nt * 4u) {
            const uint t  = tid >> 2u;
            const uint s  = tid & 3u;
            float pv = ConstBufF32(pc.p_va).v[s * pc.nbp0 + t * pc.nbp1];
            if ((pc.flags & 1u) != 0u) {
                pv = (1.0 / (1.0 + exp(-pv))) * pc.p_scale + pc.p_bias;
            }
            sh_p_all[t][s] = pv;
        }
        if (pc.c_va != 0ul && tid < nt * 16u) {
            const uint t   = tid >> 4u;
            const uint rem = tid & 15u;
            const uint s_d = rem >> 2u;
            const uint s_s = rem & 3u;
            sh_c_all[t][s_d][s_s] = ConstBufF32(pc.c_va).v[s_d * pc.nbc0 + s_s * pc.nbc1 + t * pc.nbc2];
        }
        barrier();

        for (uint t = 0u; t < nt; ++t) {
            const uint t_xb4 = (t * pc.nbx1) >> 2u;
            const uint t_rb4 = (t * pc.nbr2) >> 2u;
            const uint t_db4 = (t * pc.nbd2) >> 2u;
            const float p0 = sh_p_all[t][0], p1 = sh_p_all[t][1], p2 = sh_p_all[t][2], p3 = sh_p_all[t][3];
            float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0, ss3 = 0.0;
            if (pc.c_va != 0ul) {
                for (uint i4 = tid; i4 < n4; i4 += 256u) {
                    const vec4 xv  = xb.v[t_xb4 + i4];
                    const vec4 rv0 = rb.v[t_rb4 + 0u * rs14 + i4];
                    const vec4 rv1 = rb.v[t_rb4 + 1u * rs14 + i4];
                    const vec4 rv2 = rb.v[t_rb4 + 2u * rs14 + i4];
                    const vec4 rv3 = rb.v[t_rb4 + 3u * rs14 + i4];
                    {
                        vec4 d = fma(rv3, vec4(sh_c_all[t][0][3]), fma(rv2, vec4(sh_c_all[t][0][2]), fma(rv1, vec4(sh_c_all[t][0][1]), fma(rv0, vec4(sh_c_all[t][0][0]), xv * p0))));
                        db.v[t_db4 + 0u * ds14 + i4] = d; ss0 += dot(d, d);
                    }
                    {
                        vec4 d = fma(rv3, vec4(sh_c_all[t][1][3]), fma(rv2, vec4(sh_c_all[t][1][2]), fma(rv1, vec4(sh_c_all[t][1][1]), fma(rv0, vec4(sh_c_all[t][1][0]), xv * p1))));
                        db.v[t_db4 + 1u * ds14 + i4] = d; ss1 += dot(d, d);
                    }
                    {
                        vec4 d = fma(rv3, vec4(sh_c_all[t][2][3]), fma(rv2, vec4(sh_c_all[t][2][2]), fma(rv1, vec4(sh_c_all[t][2][1]), fma(rv0, vec4(sh_c_all[t][2][0]), xv * p2))));
                        db.v[t_db4 + 2u * ds14 + i4] = d; ss2 += dot(d, d);
                    }
                    {
                        vec4 d = fma(rv3, vec4(sh_c_all[t][3][3]), fma(rv2, vec4(sh_c_all[t][3][2]), fma(rv1, vec4(sh_c_all[t][3][1]), fma(rv0, vec4(sh_c_all[t][3][0]), xv * p3))));
                        db.v[t_db4 + 3u * ds14 + i4] = d; ss3 += dot(d, d);
                    }
                }
            } else {
                for (uint i4 = tid; i4 < n4; i4 += 256u) {
                    const vec4 xv = xb.v[t_xb4 + i4];
                    { vec4 d = fma(xv, vec4(p0), rb.v[t_rb4 + 0u * rs14 + i4]); db.v[t_db4 + 0u * ds14 + i4] = d; ss0 += dot(d, d); }
                    { vec4 d = fma(xv, vec4(p1), rb.v[t_rb4 + 1u * rs14 + i4]); db.v[t_db4 + 1u * ds14 + i4] = d; ss1 += dot(d, d); }
                    { vec4 d = fma(xv, vec4(p2), rb.v[t_rb4 + 2u * rs14 + i4]); db.v[t_db4 + 2u * ds14 + i4] = d; ss2 += dot(d, d); }
                    { vec4 d = fma(xv, vec4(p3), rb.v[t_rb4 + 3u * rs14 + i4]); db.v[t_db4 + 3u * ds14 + i4] = d; ss3 += dot(d, d); }
                }
            }
            const float g0 = subgroupAdd(ss0); if (ln == 0u) sh_ss_all[t][0][sg] = g0;
            const float g1 = subgroupAdd(ss1); if (ln == 0u) sh_ss_all[t][1][sg] = g1;
            const float g2 = subgroupAdd(ss2); if (ln == 0u) sh_ss_all[t][2][sg] = g2;
            const float g3 = subgroupAdd(ss3); if (ln == 0u) sh_ss_all[t][3][sg] = g3;
        }
        barrier();
        if (tid < nt * 4u) {
            const uint t = tid >> 2u;
            const uint s = tid & 3u;
            float tot_ss = ((sh_ss_all[t][s][0] + sh_ss_all[t][s][1]) + (sh_ss_all[t][s][2] + sh_ss_all[t][s][3]))
                         + ((sh_ss_all[t][s][4] + sh_ss_all[t][s][5]) + (sh_ss_all[t][s][6] + sh_ss_all[t][s][7]));
            sh_inv_rms_all[t][s] = inversesqrt(tot_ss / float(pc.n_embd) + pc.norm_eps);
        }
        barrier();
        ConstBufVec4 wb  = ConstBufVec4(pc.w_va);
        BufVec4      xnb = BufVec4(pc.xn_va);
        for (uint t = 0u; t < nt; ++t) {
            const uint t_db4  = (t * pc.nbd2) >> 2u;
            const uint t_xnb4 = (t * pc.nbxn2) >> 2u;
            const float ir0 = sh_inv_rms_all[t][0];
            const float ir1 = sh_inv_rms_all[t][1];
            const float ir2 = sh_inv_rms_all[t][2];
            const float ir3 = sh_inv_rms_all[t][3];
            for (uint i4 = tid; i4 < n4; i4 += 256u) {
                xnb.v[t_xnb4 + 0u * xns14 + i4] = (db.v[t_db4 + 0u * ds14 + i4] * ir0) * wb.v[0u * ws14 + i4];
                xnb.v[t_xnb4 + 1u * xns14 + i4] = (db.v[t_db4 + 1u * ds14 + i4] * ir1) * wb.v[1u * ws14 + i4];
                xnb.v[t_xnb4 + 2u * xns14 + i4] = (db.v[t_db4 + 2u * ds14 + i4] * ir2) * wb.v[2u * ws14 + i4];
                xnb.v[t_xnb4 + 3u * xns14 + i4] = (db.v[t_db4 + 3u * ds14 + i4] * ir3) * wb.v[3u * ws14 + i4];
            }
        }
        return;
    }
#elif HC_MODE == 1
    // Mode 1 (flags & 4u): Single-WG-per-token alias-safe mode (n_embd <= 2048 -> n4 <= 512, 224 B SRAM).
    //   Computes half 0 (tid) first so xv0/r0 die before loading half 1 (tid+256), cutting ~20 live GPR32s!
    {
        const uint xb4  = (it * pc.nbx1) >> 2u;
        const uint rb4  = (it * pc.nbr2) >> 2u;
        const uint db4  = (it * pc.nbd2) >> 2u;
        const uint xnb4 = (it * pc.nbxn2) >> 2u;

        if (tid < 4u) {
            float pv = ConstBufF32(pc.p_va).v[tid * pc.nbp0 + it * pc.nbp1];
            if ((pc.flags & 1u) != 0u) {
                pv = (1.0 / (1.0 + exp(-pv))) * pc.p_scale + pc.p_bias;
            }
            sh_p4[tid] = pv;
        }
        if (pc.c_va != 0ul && tid < 16u) {
            const uint s_d = tid >> 2u;
            const uint s_s = tid & 3u;
            sh_c4[s_d][s_s] = ConstBufF32(pc.c_va).v[s_d * pc.nbc0 + s_s * pc.nbc1 + it * pc.nbc2];
        }
        barrier();

        const bool ok0 = (tid < n4);
        const bool ok1 = (tid + 256u < n4);
        vec4 res0_0, res0_1, res0_2, res0_3;
        float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0, ss3 = 0.0;
        {
            const vec4 xv0 = ok0 ? xb.v[xb4 + tid] : vec4(0.0);
            const vec4 r0_0 = ok0 ? rb.v[rb4 + 0u * rs14 + tid] : vec4(0.0);
            const vec4 r0_1 = ok0 ? rb.v[rb4 + 1u * rs14 + tid] : vec4(0.0);
            const vec4 r0_2 = ok0 ? rb.v[rb4 + 2u * rs14 + tid] : vec4(0.0);
            const vec4 r0_3 = ok0 ? rb.v[rb4 + 3u * rs14 + tid] : vec4(0.0);
            if (pc.c_va != 0ul) {
                res0_0 = fma(r0_3, vec4(sh_c4[0][3]), fma(r0_2, vec4(sh_c4[0][2]), fma(r0_1, vec4(sh_c4[0][1]), fma(r0_0, vec4(sh_c4[0][0]), xv0 * sh_p4[0]))));
                res0_1 = fma(r0_3, vec4(sh_c4[1][3]), fma(r0_2, vec4(sh_c4[1][2]), fma(r0_1, vec4(sh_c4[1][1]), fma(r0_0, vec4(sh_c4[1][0]), xv0 * sh_p4[1]))));
                res0_2 = fma(r0_3, vec4(sh_c4[2][3]), fma(r0_2, vec4(sh_c4[2][2]), fma(r0_1, vec4(sh_c4[2][1]), fma(r0_0, vec4(sh_c4[2][0]), xv0 * sh_p4[2]))));
                res0_3 = fma(r0_3, vec4(sh_c4[3][3]), fma(r0_2, vec4(sh_c4[3][2]), fma(r0_1, vec4(sh_c4[3][1]), fma(r0_0, vec4(sh_c4[3][0]), xv0 * sh_p4[3]))));
            } else {
                res0_0 = fma(xv0, vec4(sh_p4[0]), r0_0);
                res0_1 = fma(xv0, vec4(sh_p4[1]), r0_1);
                res0_2 = fma(xv0, vec4(sh_p4[2]), r0_2);
                res0_3 = fma(xv0, vec4(sh_p4[3]), r0_3);
            }
            if (ok0) {
                ss0 += dot(res0_0, res0_0);
                ss1 += dot(res0_1, res0_1);
                ss2 += dot(res0_2, res0_2);
                ss3 += dot(res0_3, res0_3);
            }
        }
        vec4 res1_0, res1_1, res1_2, res1_3;
        {
            const vec4 xv1 = ok1 ? xb.v[xb4 + tid + 256u] : vec4(0.0);
            const vec4 r1_0 = ok1 ? rb.v[rb4 + 0u * rs14 + tid + 256u] : vec4(0.0);
            const vec4 r1_1 = ok1 ? rb.v[rb4 + 1u * rs14 + tid + 256u] : vec4(0.0);
            const vec4 r1_2 = ok1 ? rb.v[rb4 + 2u * rs14 + tid + 256u] : vec4(0.0);
            const vec4 r1_3 = ok1 ? rb.v[rb4 + 3u * rs14 + tid + 256u] : vec4(0.0);
            if (pc.c_va != 0ul) {
                res1_0 = fma(r1_3, vec4(sh_c4[0][3]), fma(r1_2, vec4(sh_c4[0][2]), fma(r1_1, vec4(sh_c4[0][1]), fma(r1_0, vec4(sh_c4[0][0]), xv1 * sh_p4[0]))));
                res1_1 = fma(r1_3, vec4(sh_c4[1][3]), fma(r1_2, vec4(sh_c4[1][2]), fma(r1_1, vec4(sh_c4[1][1]), fma(r1_0, vec4(sh_c4[1][0]), xv1 * sh_p4[1]))));
                res1_2 = fma(r1_3, vec4(sh_c4[2][3]), fma(r1_2, vec4(sh_c4[2][2]), fma(r1_1, vec4(sh_c4[2][1]), fma(r1_0, vec4(sh_c4[2][0]), xv1 * sh_p4[2]))));
                res1_3 = fma(r1_3, vec4(sh_c4[3][3]), fma(r1_2, vec4(sh_c4[3][2]), fma(r1_1, vec4(sh_c4[3][1]), fma(r1_0, vec4(sh_c4[3][0]), xv1 * sh_p4[3]))));
            } else {
                res1_0 = fma(xv1, vec4(sh_p4[0]), r1_0);
                res1_1 = fma(xv1, vec4(sh_p4[1]), r1_1);
                res1_2 = fma(xv1, vec4(sh_p4[2]), r1_2);
                res1_3 = fma(xv1, vec4(sh_p4[3]), r1_3);
            }
            if (ok1) {
                ss0 += dot(res1_0, res1_0);
                ss1 += dot(res1_1, res1_1);
                ss2 += dot(res1_2, res1_2);
                ss3 += dot(res1_3, res1_3);
            }
        }
        { const float g = subgroupAdd(ss0); if (ln == 0u) sh_ss4[0][sg] = g; }
        { const float g = subgroupAdd(ss1); if (ln == 0u) sh_ss4[1][sg] = g; }
        { const float g = subgroupAdd(ss2); if (ln == 0u) sh_ss4[2][sg] = g; }
        { const float g = subgroupAdd(ss3); if (ln == 0u) sh_ss4[3][sg] = g; }
        barrier();

        ConstBufVec4 wb  = ConstBufVec4(pc.w_va);
        BufVec4      xnb = BufVec4(pc.xn_va);
        {
            float ir = inversesqrt((((sh_ss4[0][0] + sh_ss4[0][1]) + (sh_ss4[0][2] + sh_ss4[0][3]))
                                  + ((sh_ss4[0][4] + sh_ss4[0][5]) + (sh_ss4[0][6] + sh_ss4[0][7]))) / float(pc.n_embd) + pc.norm_eps);
            if (ok0) { db.v[db4 + 0u * ds14 + tid]        = res0_0; xnb.v[xnb4 + 0u * xns14 + tid]        = (res0_0 * ir) * wb.v[0u * ws14 + tid]; }
            if (ok1) { db.v[db4 + 0u * ds14 + tid + 256u] = res1_0; xnb.v[xnb4 + 0u * xns14 + tid + 256u] = (res1_0 * ir) * wb.v[0u * ws14 + tid + 256u]; }
        }
        {
            float ir = inversesqrt((((sh_ss4[1][0] + sh_ss4[1][1]) + (sh_ss4[1][2] + sh_ss4[1][3]))
                                  + ((sh_ss4[1][4] + sh_ss4[1][5]) + (sh_ss4[1][6] + sh_ss4[1][7]))) / float(pc.n_embd) + pc.norm_eps);
            if (ok0) { db.v[db4 + 1u * ds14 + tid]        = res0_1; xnb.v[xnb4 + 1u * xns14 + tid]        = (res0_1 * ir) * wb.v[1u * ws14 + tid]; }
            if (ok1) { db.v[db4 + 1u * ds14 + tid + 256u] = res1_1; xnb.v[xnb4 + 1u * xns14 + tid + 256u] = (res1_1 * ir) * wb.v[1u * ws14 + tid + 256u]; }
        }
        {
            float ir = inversesqrt((((sh_ss4[2][0] + sh_ss4[2][1]) + (sh_ss4[2][2] + sh_ss4[2][3]))
                                  + ((sh_ss4[2][4] + sh_ss4[2][5]) + (sh_ss4[2][6] + sh_ss4[2][7]))) / float(pc.n_embd) + pc.norm_eps);
            if (ok0) { db.v[db4 + 2u * ds14 + tid]        = res0_2; xnb.v[xnb4 + 2u * xns14 + tid]        = (res0_2 * ir) * wb.v[2u * ws14 + tid]; }
            if (ok1) { db.v[db4 + 2u * ds14 + tid + 256u] = res1_2; xnb.v[xnb4 + 2u * xns14 + tid + 256u] = (res1_2 * ir) * wb.v[2u * ws14 + tid + 256u]; }
        }
        {
            float ir = inversesqrt((((sh_ss4[3][0] + sh_ss4[3][1]) + (sh_ss4[3][2] + sh_ss4[3][3]))
                                  + ((sh_ss4[3][4] + sh_ss4[3][5]) + (sh_ss4[3][6] + sh_ss4[3][7]))) / float(pc.n_embd) + pc.norm_eps);
            if (ok0) { db.v[db4 + 3u * ds14 + tid]        = res0_3; xnb.v[xnb4 + 3u * xns14 + tid]        = (res0_3 * ir) * wb.v[3u * ws14 + tid]; }
            if (ok1) { db.v[db4 + 3u * ds14 + tid + 256u] = res1_3; xnb.v[xnb4 + 3u * xns14 + tid + 256u] = (res1_3 * ir) * wb.v[3u * ws14 + tid + 256u]; }
        }
        return;
    }
#else
    // Mode 0: Ultra-lean 4-WG/token fastpath (52 B SRAM, <= 36 GPR32, FULL 32 ActSGs/core!)
    {
        if (idst >= 4u) return;
        const uint xb4  = (it * pc.nbx1) >> 2u;
        const uint rb4  = (it * pc.nbr2) >> 2u;
        const uint db4  = (it * pc.nbd2) >> 2u;
        const uint xnb4 = (it * pc.nbxn2) >> 2u;

        if (tid == 0u) {
            float pv = ConstBufF32(pc.p_va).v[idst * pc.nbp0 + it * pc.nbp1];
            if ((pc.flags & 1u) != 0u) {
                pv = (1.0 / (1.0 + exp(-pv))) * pc.p_scale + pc.p_bias;
            }
            sh_p = pv;
        }
        if (pc.c_va != 0ul && tid < 4u) {
            sh_comb[tid] = ConstBufF32(pc.c_va).v[idst * pc.nbc0 + tid * pc.nbc1 + it * pc.nbc2];
        }
        barrier();

        const float p_val = sh_p;

        float ss = 0.0;
        if (n4 <= 512u) {
            const bool ok0 = (tid < n4);
            const bool ok1 = (tid + 256u < n4);
            vec4 reg0 = vec4(0.0);
            vec4 reg1 = vec4(0.0);
            if (ok0) {
                vec4 res = xb.v[xb4 + tid] * p_val;
                if (pc.c_va != 0ul) {
                    res = fma(rb.v[rb4 + 0u * rs14 + tid], vec4(sh_comb[0]), res);
                    res = fma(rb.v[rb4 + 1u * rs14 + tid], vec4(sh_comb[1]), res);
                    res = fma(rb.v[rb4 + 2u * rs14 + tid], vec4(sh_comb[2]), res);
                    res = fma(rb.v[rb4 + 3u * rs14 + tid], vec4(sh_comb[3]), res);
                } else {
                    res += rb.v[rb4 + idst * rs14 + tid];
                }
                db.v[db4 + idst * ds14 + tid] = res;
                reg0 = res;
                ss += dot(res, res);
            }
            if (ok1) {
                const uint i4 = tid + 256u;
                vec4 res = xb.v[xb4 + i4] * p_val;
                if (pc.c_va != 0ul) {
                    res = fma(rb.v[rb4 + 0u * rs14 + i4], vec4(sh_comb[0]), res);
                    res = fma(rb.v[rb4 + 1u * rs14 + i4], vec4(sh_comb[1]), res);
                    res = fma(rb.v[rb4 + 2u * rs14 + i4], vec4(sh_comb[2]), res);
                    res = fma(rb.v[rb4 + 3u * rs14 + i4], vec4(sh_comb[3]), res);
                } else {
                    res += rb.v[rb4 + idst * rs14 + i4];
                }
                db.v[db4 + idst * ds14 + i4] = res;
                reg1 = res;
                ss += dot(res, res);
            }
            float sg_s = subgroupAdd(ss);
            if (ln == 0u) sh_ss[sg] = sg_s;
            barrier();
            float tot_ss = ((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]))
                         + ((sh_ss[4] + sh_ss[5]) + (sh_ss[6] + sh_ss[7]));
            float inv_rms = inversesqrt(tot_ss / float(pc.n_embd) + pc.norm_eps);
            ConstBufVec4 wb  = ConstBufVec4(pc.w_va);
            BufVec4      xnb = BufVec4(pc.xn_va);
            if (ok0) {
                xnb.v[xnb4 + idst * xns14 + tid]        = (reg0 * inv_rms) * wb.v[idst * ws14 + tid];
            }
            if (ok1) {
                xnb.v[xnb4 + idst * xns14 + tid + 256u] = (reg1 * inv_rms) * wb.v[idst * ws14 + tid + 256u];
            }
        } else {
            for (uint i4 = tid; i4 < n4; i4 += 256u) {
                vec4 res = xb.v[xb4 + i4] * p_val;
                if (pc.c_va != 0ul) {
                    res = fma(rb.v[rb4 + 0u * rs14 + i4], vec4(sh_comb[0]), res);
                    res = fma(rb.v[rb4 + 1u * rs14 + i4], vec4(sh_comb[1]), res);
                    res = fma(rb.v[rb4 + 2u * rs14 + i4], vec4(sh_comb[2]), res);
                    res = fma(rb.v[rb4 + 3u * rs14 + i4], vec4(sh_comb[3]), res);
                } else {
                    res += rb.v[rb4 + idst * rs14 + i4];
                }
                db.v[db4 + idst * ds14 + i4] = res;
                ss += dot(res, res);
            }
            float sg_s = subgroupAdd(ss);
            if (ln == 0u) sh_ss[sg] = sg_s;
            barrier();
            float tot_ss = ((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]))
                         + ((sh_ss[4] + sh_ss[5]) + (sh_ss[6] + sh_ss[7]));
            float inv_rms = inversesqrt(tot_ss / float(pc.n_embd) + pc.norm_eps);
            ConstBufVec4 wb  = ConstBufVec4(pc.w_va);
            BufVec4      xnb = BufVec4(pc.xn_va);
            for (uint i4 = tid; i4 < n4; i4 += 256u) {
                xnb.v[xnb4 + idst * xns14 + i4] = (db.v[db4 + idst * ds14 + i4] * inv_rms) * wb.v[idst * ws14 + i4];
            }
        }
    }
#endif
}
)GLSL";

struct hc_post_norm_push {
    uint64_t x_va, r_va, p_va, c_va, d_va, w_va, xn_va;
    uint32_t n_embd, n_tokens;
    uint32_t nbx1, nbr1, nbr2;
    uint32_t nbp0, nbp1;
    uint32_t nbc0, nbc1, nbc2;
    uint32_t nbd1, nbd2;
    uint32_t nbw1;
    uint32_t nbxn1, nbxn2;
    uint32_t flags;
    float    p_scale, p_bias, norm_eps;
    uint32_t pad0;
};
static_assert(sizeof(hc_post_norm_push) <= AGX_MAX_PUSH_BYTES, "hc_post_norm_push > 256B");

// 2. k_glsl_router_gemm_top8_grp: Lock-free last-WG Router GEMM + Softmax/Sigmoid + Top-8 + AgxMoeM8Group
static const char * k_glsl_router_gemm_top8_grp = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require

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
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufF32     { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  coherent  buffer CohBufU32     { uint  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W       { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufI32W       { int   v[]; };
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

layout(push_constant) uniform PushArgs {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t logits_va;
    uint64_t bias_va;
    uint64_t ids_dst_va;
    uint64_t w_dst_va;
    uint64_t cnt_va;             // 128B-aligned zeroed atomic counter (self-resetting)
    uint64_t moe_grp_header_va;  // 0 = disabled; non-zero = emit AgxMoeM8Group + indirect grids
    uint64_t moe_grp_groups_va;
    uint     K;                  // multiple of 4
    uint     n_exp;              // <= 256
    uint     n_tokens;           // 1..8
    uint     n_wgs;              // ceil(n_exp / 4)
    uint     w_row_B;            // byte stride per router row
    uint     x_nb1_v4;           // x row stride in vec4s
    uint     ids_nb1;            // ints
    uint     rw_wt;              // 0=F32, 1=F16, 2=BF16
    uint     flags;              // bit 0: softmax (vs sigmoid); bit 1: clamp(sum, eps) (vs sum+eps)
    float    norm_eps;
    float    w_scale;
    uint     moe_gu_grid_z;
    uint     moe_dn_grid_z;
    uint     moe_s5_lx;
    uint     moe_s6_lx;
} pc;

vec4 decode_bf16_u2(uvec2 p) {
    return vec4(
        uintBitsToFloat((p.x & 0xFFFFu) << 16u),
        uintBitsToFloat(p.x & 0xFFFF0000u),
        uintBitsToFloat((p.y & 0xFFFFu) << 16u),
        uintBitsToFloat(p.y & 0xFFFF0000u));
}

#ifndef RTR_MAX_M
#define RTR_MAX_M 8
#endif

shared float sh_red[4][RTR_MAX_M][2];
shared uint  sh_is_last;
#if RTR_MAX_M > 1
shared int   sh_e[64];
shared uint  sh_n0;
#endif

void main() {
    const uint wg   = gl_WorkGroupID.x;
    const uint tid  = gl_LocalInvocationID.x;
    const uint sg   = tid >> 5u;
    const uint ln   = tid & 31u;
    if (wg >= pc.n_wgs) return;

    // 4 rows/WG (2 SGs = 64T per row, 64 WGs for n_exp=256), compile-time specialized
    // for RTR_MAX_M = 1 (36 B SRAM, ~350 inst, <=36 GPR32!), 4 (<=44 GPR32), and 8.
    const uint q_id  = sg >> 1u;  // 0..3 -> 4 rows per WG
    const uint q_sg  = sg & 1u;   // 0..1 -> 2 SGs (64T) per row
    const uint tid64 = (q_sg << 5u) | ln;
    const uint row   = wg * 4u + q_id;
    const uint n_tok = min(pc.n_tokens, uint(RTR_MAX_M));
    const uint K4    = pc.K >> 2u;

    if (row < pc.n_exp) {
        const uint64_t r_va = pc.w_va + uint64_t(row) * uint64_t(pc.w_row_B);
        ConstBufVec4 xb = ConstBufVec4(pc.x_va);
#if RTR_MAX_M == 1
        float a0 = 0.0;
        if (pc.rw_wt == 0u) {
            ConstBufVec4 wb = ConstBufVec4(r_va);
            uint k4 = tid64;
            for (; k4 + 64u < K4; k4 += 128u) {
                const vec4 w0 = wb.v[k4];
                const vec4 w1 = wb.v[k4 + 64u];
                a0 += dot(w0, xb.v[k4]) + dot(w1, xb.v[k4 + 64u]);
            }
            if (k4 < K4) { a0 += dot(wb.v[k4], xb.v[k4]); }
        } else if (pc.rw_wt == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            uint k4 = tid64;
            for (; k4 + 64u < K4; k4 += 128u) {
                const uvec2 p0 = wb.v[k4];
                const uvec2 p1 = wb.v[k4 + 64u];
                a0 += dot(decode_bf16_u2(p0), xb.v[k4]) + dot(decode_bf16_u2(p1), xb.v[k4 + 64u]);
            }
            if (k4 < K4) { a0 += dot(decode_bf16_u2(wb.v[k4]), xb.v[k4]); }
        } else {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            uint k4 = tid64;
            for (; k4 + 64u < K4; k4 += 128u) {
                const uvec2 p0 = wb.v[k4];
                const uvec2 p1 = wb.v[k4 + 64u];
                a0 += dot(vec4(unpackHalf2x16(p0.x), unpackHalf2x16(p0.y)), xb.v[k4])
                    + dot(vec4(unpackHalf2x16(p1.x), unpackHalf2x16(p1.y)), xb.v[k4 + 64u]);
            }
            if (k4 < K4) {
                const uvec2 p = wb.v[k4];
                a0 += dot(vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y)), xb.v[k4]);
            }
        }
        const float s0 = subgroupAdd(a0);
        if (ln == 0u) sh_red[q_id][0][q_sg] = s0;
#elif RTR_MAX_M == 4
        const uint xs = pc.x_nb1_v4;
        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        if (pc.rw_wt == 0u) {
            ConstBufVec4 wb = ConstBufVec4(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 wv = wb.v[k4];
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
            }
        } else if (pc.rw_wt == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 wv = decode_bf16_u2(wb.v[k4]);
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
            }
        } else {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const uvec2 p = wb.v[k4];
                const vec4 wv = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
            }
        }
        const float s0 = subgroupAdd(a0); if (ln == 0u) sh_red[q_id][0][q_sg] = s0;
        if (1u < n_tok) { const float s1 = subgroupAdd(a1); if (ln == 0u) sh_red[q_id][1][q_sg] = s1; }
        if (2u < n_tok) { const float s2 = subgroupAdd(a2); if (ln == 0u) sh_red[q_id][2][q_sg] = s2; }
        if (3u < n_tok) { const float s3 = subgroupAdd(a3); if (ln == 0u) sh_red[q_id][3][q_sg] = s3; }
#else
        const uint xs = pc.x_nb1_v4;
        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
        if (pc.rw_wt == 0u) {
            ConstBufVec4 wb = ConstBufVec4(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 wv = wb.v[k4];
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
                if (4u < n_tok) { xk += xs; a4 += dot(wv, xb.v[xk]); }
                if (5u < n_tok) { xk += xs; a5 += dot(wv, xb.v[xk]); }
                if (6u < n_tok) { xk += xs; a6 += dot(wv, xb.v[xk]); }
                if (7u < n_tok) { xk += xs; a7 += dot(wv, xb.v[xk]); }
            }
        } else if (pc.rw_wt == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 wv = decode_bf16_u2(wb.v[k4]);
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
                if (4u < n_tok) { xk += xs; a4 += dot(wv, xb.v[xk]); }
                if (5u < n_tok) { xk += xs; a5 += dot(wv, xb.v[xk]); }
                if (6u < n_tok) { xk += xs; a6 += dot(wv, xb.v[xk]); }
                if (7u < n_tok) { xk += xs; a7 += dot(wv, xb.v[xk]); }
            }
        } else {
            ConstBufUvec2 wb = ConstBufUvec2(r_va);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const uvec2 p = wb.v[k4];
                const vec4 wv = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
                uint xk = k4;
                a0 += dot(wv, xb.v[xk]);
                if (1u < n_tok) { xk += xs; a1 += dot(wv, xb.v[xk]); }
                if (2u < n_tok) { xk += xs; a2 += dot(wv, xb.v[xk]); }
                if (3u < n_tok) { xk += xs; a3 += dot(wv, xb.v[xk]); }
                if (4u < n_tok) { xk += xs; a4 += dot(wv, xb.v[xk]); }
                if (5u < n_tok) { xk += xs; a5 += dot(wv, xb.v[xk]); }
                if (6u < n_tok) { xk += xs; a6 += dot(wv, xb.v[xk]); }
                if (7u < n_tok) { xk += xs; a7 += dot(wv, xb.v[xk]); }
            }
        }
        const float s0 = subgroupAdd(a0); if (ln == 0u) sh_red[q_id][0][q_sg] = s0;
        if (1u < n_tok) { const float s1 = subgroupAdd(a1); if (ln == 0u) sh_red[q_id][1][q_sg] = s1; }
        if (2u < n_tok) { const float s2 = subgroupAdd(a2); if (ln == 0u) sh_red[q_id][2][q_sg] = s2; }
        if (3u < n_tok) { const float s3 = subgroupAdd(a3); if (ln == 0u) sh_red[q_id][3][q_sg] = s3; }
        if (4u < n_tok) { const float s4 = subgroupAdd(a4); if (ln == 0u) sh_red[q_id][4][q_sg] = s4; }
        if (5u < n_tok) { const float s5 = subgroupAdd(a5); if (ln == 0u) sh_red[q_id][5][q_sg] = s5; }
        if (6u < n_tok) { const float s6 = subgroupAdd(a6); if (ln == 0u) sh_red[q_id][6][q_sg] = s6; }
        if (7u < n_tok) { const float s7 = subgroupAdd(a7); if (ln == 0u) sh_red[q_id][7][q_sg] = s7; }
#endif
    }
    barrier();

    if (row < pc.n_exp && q_sg == 0u && ln < n_tok) {
        CohBufF32(pc.logits_va).v[ln * pc.n_exp + row] = sh_red[q_id][ln][0] + sh_red[q_id][ln][1];
    }
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();

    if (tid == 0u) {
        const uint prev = atomicAdd(CohBufU32(pc.cnt_va).v[0], 1u,
                                    gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                    gl_SemanticsAcquireRelease);
        const uint is_last = (prev + 1u == pc.n_wgs) ? 1u : 0u;
        if (is_last != 0u) {
            atomicStore(CohBufU32(pc.cnt_va).v[0], 0u,
                        gl_ScopeDevice, gl_StorageSemanticsBuffer,
                        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
        }
        sh_is_last = is_last;
    }
    barrier();
    if (sh_is_last == 0u) return;

    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
                  gl_SemanticsAcquire | gl_SemanticsMakeVisible);

    // Last WG: M subgroups run exact Top-8 in parallel over n_exp <= 256!
    // Synchronize all M subgroups with barrier() BEFORE writing ids_dst_va / w_dst_va so
    // ids_dst_va and w_dst_va may safely alias pc.logits_va across all M = 1..8!
    int   out_i = 0;
    float out_w = 0.0;
    if (sg < n_tok) {
        const uint64_t l_va = pc.logits_va + uint64_t(sg * pc.n_exp) * 4ul;
        CohBufF32   lb = CohBufF32(l_va);
        ConstBufF32 bb = ConstBufF32(pc.bias_va);

        const float neg_inf = -uintBitsToFloat(0x7F800000u);
        float raw[8];
        float p[8];
        float sc[8];
        float lmax = neg_inf;
        for (uint j = 0u; j < 8u; ++j) {
            const uint ei = ln + j * 32u;
            if (ei < pc.n_exp) {
                float v = lb.v[ei];
                raw[j] = v;
                lmax = max(lmax, v);
            } else {
                raw[j] = neg_inf;
            }
            p[j]  = 0.0;
            sc[j] = neg_inf;
        }

        const bool is_softmax = (pc.flags & 1u) != 0u;
        if (is_softmax) {
            const float gm = subgroupMax(lmax);
            float lsum = 0.0;
            for (uint j = 0u; j < 8u; ++j) {
                const uint ei = ln + j * 32u;
                if (ei < pc.n_exp) {
                    float ev = exp(raw[j] - gm);
                    p[j] = ev;
                    lsum += ev;
                }
            }
            const float inv_se = 1.0 / subgroupAdd(lsum);
            for (uint j = 0u; j < 8u; ++j) {
                const uint ei = ln + j * 32u;
                if (ei < pc.n_exp) {
                    p[j] *= inv_se;
                    sc[j] = (pc.bias_va != 0ul) ? (p[j] + bb.v[ei]) : p[j];
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                const uint ei = ln + j * 32u;
                if (ei < pc.n_exp) {
                    p[j]  = 1.0 / (1.0 + exp(-raw[j]));
                    sc[j] = (pc.bias_va != 0ul) ? (p[j] + bb.v[ei]) : p[j];
                }
            }
        }

        int   my_out_i = 0;
        float my_out_p = 0.0;
        float sum_p    = 0.0;

        for (uint k = 0u; k < 8u; ++k) {
            float lv = sc[0]; int li = int(ln);
            for (uint j = 1u; j < 8u; ++j) {
                if (sc[j] > lv) { lv = sc[j]; li = int(ln + j * 32u); }
            }
            float wv = lv; int wi = li;
            for (uint mask = 16u; mask > 0u; mask >>= 1u) {
                float ov = subgroupShuffleXor(wv, mask);
                int   oi = subgroupShuffleXor(wi, mask);
                if ((ov > wv) || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            float my_wp = 0.0;
            for (uint j = 0u; j < 8u; ++j) {
                if (wi == int(ln + j * 32u)) {
                    my_wp = p[j];
                    sc[j] = neg_inf;
                }
            }
            float wp = subgroupShuffle(my_wp, uint(wi) & 31u);
            sum_p += wp;
            if (ln == k) {
                my_out_i = wi;
                my_out_p = wp;
            }
        }

        if (ln < 8u) {
            const bool use_clamp = (pc.flags & 2u) != 0u;
            const float denom = use_clamp ? max(sum_p, pc.norm_eps) : (sum_p + pc.norm_eps);
            out_i = my_out_i;
            out_w = (my_out_p / denom) * pc.w_scale;
        }
    }
    barrier();

    if (sg < n_tok && ln < 8u) {
        BufI32W(pc.ids_dst_va + uint64_t(sg * pc.ids_nb1) * 4ul).v[ln] = out_i;
        BufF32W(pc.w_dst_va   + uint64_t(sg * 8u)         * 4ul).v[ln] = out_w;
#if RTR_MAX_M > 1
        sh_e[sg * 8u + ln] = (out_i >= 0 && uint(out_i) < pc.n_exp) ? out_i : -1;
#endif
    }

#if RTR_MAX_M > 1
    // Optional Wave 61 AgxMoeM8Group epilogue (M=2..8, skips separate k_grp + STRONG_USC!)
    if (pc.moe_grp_header_va != 0ul) {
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
                for (uint j = 0u; j < tid; ++j) {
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
                BufGrpW(pc.moe_grp_groups_va).g[my_idx] = AgxMoeM8Group(uint(e), cnt, sl_lo, 0u);
            }
            if (sg == 1u && ln == 0u) {
                const uint n_uniq = n0 + sg_c;
                BufHdrW hdr = BufHdrW(pc.moe_grp_header_va);
                hdr.n_active_experts = n_uniq;
                hdr.n_tokens         = n_tok;
                hdr.top_k            = 8u;
                hdr.n_expert         = pc.n_exp;
                const uint safe_n = max(n_uniq, 1u);
                const uint gz_s5  = (n_uniq > 0u) ? pc.moe_gu_grid_z : 1u;
                const uint gz_s6  = (n_uniq > 0u) ? pc.moe_dn_grid_z : 1u;
                hdr.grid_s5 = AgxIndirectGrid(safe_n * pc.moe_s5_lx, 1u, gz_s5, pc.moe_s5_lx, 1u, 1u);
                hdr.grid_s6 = AgxIndirectGrid(safe_n * pc.moe_s6_lx, 1u, gz_s6, pc.moe_s6_lx, 1u, 1u);
            }
        }
    }
#endif
}
)GLSL";

struct router_gemm_top8_push {
    uint64_t w_va, x_va, logits_va, bias_va, ids_dst_va, w_dst_va, cnt_va;
    uint64_t moe_grp_header_va, moe_grp_groups_va;
    uint32_t K, n_exp, n_tokens, n_wgs;
    uint32_t w_row_B, x_nb1_v4, ids_nb1, rw_wt, flags;
    float    norm_eps, w_scale;
    uint32_t moe_gu_grid_z, moe_dn_grid_z, moe_s5_lx, moe_s6_lx;
};
static_assert(sizeof(router_gemm_top8_push) <= AGX_MAX_PUSH_BYTES, "router_gemm_top8_push > 256B");

// 3. k_glsl_shexp_gu_silu: Dual-weight Q8_0_8BLK/BF16/F32 shared-expert gate+up+SwiGLU + optional gate_inp+sigmoid
//    Grid: (ceil(N/4) + (has_sg ? 1 : 0), 1, 1), local_size_x = 256 (8 SGs: 4 rows/WG, 2 SGs/row -> 25.8 SGs/core!)
//    Compile-time specialized via SHEXP_M = 1, 2, 3, 4, 8 (0 dynamic array indexing, magic i8->f16, back-to-back loads).
static const char * k_glsl_shexp_gu_silu = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4  { vec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufUvec2 { uvec2    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly  buffer ConstBufU16   { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer BufF32W       { float    v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t wg_va;       // ffn_gate_shexp [K, N]
    uint64_t wu_va;       // ffn_up_shexp   [K, N]
    uint64_t x_va;        // cur [K, M] F32
    uint64_t act_va;      // silu(gate)*up [N, M] F32
    uint64_t wsg_va;      // optional ffn_gate_inp_shexp [K, 1] (0 = skip)
    uint64_t sg_dst_va;   // optional sigmoid(wsg . cur) [M] F32
    uint     K;           // multiple of 256 (Q8_0_8BLK) or 4
    uint     N;           // e.g. 512
    uint     M;           // 1..8
    uint     n_gu_wgs;    // ceil(N / 4)
    uint     w_row_B;     // byte stride per row of wg/wu
    uint     x_nb1_v4;    // x row stride in vec4s
    uint     act_nb1;     // floats
    uint     w_mode;      // 0=Q8_0_8BLK, 1=BF16, 2=F32
    uint     wsg_mode;    // 0=F32, 1=F16, 2=BF16, 3=Q8_0_8BLK
    uint     pad0;
} pc;

#ifndef SHEXP_M
#define SHEXP_M 8
#endif

shared float sh_sg_red[SHEXP_M][8];   // [m][sg] for wg == n_gu_wgs
shared float sh_gu[4][2][SHEXP_M][2]; // [r_id][r_sg][m][0=g, 1=u]

vec4 decode_bf16_u2(uvec2 p) {
    return vec4(
        uintBitsToFloat((p.x & 0xFFFFu) << 16u),
        uintBitsToFloat(p.x & 0xFFFF0000u),
        uintBitsToFloat((p.y & 0xFFFFu) << 16u),
        uintBitsToFloat(p.y & 0xFFFF0000u));
}

f16vec4 q8_u32_to_f16v4(uint w) {
    uint u = w ^ 0x80808080u;
    f16vec2 p02 = unpackFloat2x16((u & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    f16vec2 p13 = unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    return f16vec4(p02.x, p13.x, p02.y, p13.y);
}

void main() {
    const uint wg  = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint M   = min(pc.M, uint(SHEXP_M));
    ConstBufVec4 xb = ConstBufVec4(pc.x_va);

    // Extra WG computes sigmoid(ffn_gate_inp_shexp . x) for all M tokens concurrently!
    if (wg == pc.n_gu_wgs) {
        if (pc.wsg_va == 0ul || pc.sg_dst_va == 0ul) return;
        const uint K4 = pc.K >> 2u;
#if SHEXP_M <= 4
        float a0 = 0.0;
  #if SHEXP_M >= 2
        float a1 = 0.0;
  #endif
  #if SHEXP_M >= 3
        float a2 = 0.0;
  #endif
  #if SHEXP_M >= 4
        float a3 = 0.0;
  #endif
        if (pc.wsg_mode == 0u) {
            ConstBufVec4 wb = ConstBufVec4(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const vec4 wv = wb.v[k4];
                a0 += dot(wv, xb.v[k4]);
  #if SHEXP_M >= 2
                a1 += dot(wv, xb.v[pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 3
                a2 += dot(wv, xb.v[2u * pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 4
                a3 += dot(wv, xb.v[3u * pc.x_nb1_v4 + k4]);
  #endif
            }
        } else if (pc.wsg_mode == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const vec4 wv = decode_bf16_u2(wb.v[k4]);
                a0 += dot(wv, xb.v[k4]);
  #if SHEXP_M >= 2
                a1 += dot(wv, xb.v[pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 3
                a2 += dot(wv, xb.v[2u * pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 4
                a3 += dot(wv, xb.v[3u * pc.x_nb1_v4 + k4]);
  #endif
            }
        } else if (pc.wsg_mode == 1u) {
            ConstBufUvec2 wb = ConstBufUvec2(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const uvec2 p = wb.v[k4];
                const vec4 wv = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
                a0 += dot(wv, xb.v[k4]);
  #if SHEXP_M >= 2
                a1 += dot(wv, xb.v[pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 3
                a2 += dot(wv, xb.v[2u * pc.x_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 4
                a3 += dot(wv, xb.v[3u * pc.x_nb1_v4 + k4]);
  #endif
            }
        } else {
            const uint n_chunks = pc.K >> 8u;
            const uint blk = ln >> 2u;
            for (uint c = sg; c < n_chunks; c += 8u) {
                const uint64_t cva = pc.wsg_va + uint64_t(c) * 272ul;
                const uvec2    q   = ConstBufUvec2(cva + 16ul).v[ln];
                const uint16_t d   = ConstBufU16(cva).v[blk];
                const f16vec4  w0  = q8_u32_to_f16v4(q.x);
                const f16vec4  w1  = q8_u32_to_f16v4(q.y);
                const float    sc  = unpackHalf2x16(uint(d)).x;
                const uint xbase   = (c << 6u) + (ln << 1u);
                a0 = fma(dot(vec4(w0), xb.v[xbase]) + dot(vec4(w1), xb.v[xbase + 1u]), sc, a0);
  #if SHEXP_M >= 2
                { const uint xo = pc.x_nb1_v4 + xbase; a1 = fma(dot(vec4(w0), xb.v[xo]) + dot(vec4(w1), xb.v[xo + 1u]), sc, a1); }
  #endif
  #if SHEXP_M >= 3
                { const uint xo = 2u * pc.x_nb1_v4 + xbase; a2 = fma(dot(vec4(w0), xb.v[xo]) + dot(vec4(w1), xb.v[xo + 1u]), sc, a2); }
  #endif
  #if SHEXP_M >= 4
                { const uint xo = 3u * pc.x_nb1_v4 + xbase; a3 = fma(dot(vec4(w0), xb.v[xo]) + dot(vec4(w1), xb.v[xo + 1u]), sc, a3); }
  #endif
            }
        }
        { const float s = subgroupAdd(a0); if (ln == 0u) sh_sg_red[0][sg] = s; }
  #if SHEXP_M >= 2
        { const float s = subgroupAdd(a1); if (ln == 0u) sh_sg_red[1][sg] = s; }
  #endif
  #if SHEXP_M >= 3
        { const float s = subgroupAdd(a2); if (ln == 0u) sh_sg_red[2][sg] = s; }
  #endif
  #if SHEXP_M >= 4
        { const float s = subgroupAdd(a3); if (ln == 0u) sh_sg_red[3][sg] = s; }
  #endif
#else
        float a[8];
        for (uint m = 0u; m < 8u; ++m) a[m] = 0.0;
        if (pc.wsg_mode == 0u) {
            ConstBufVec4 wb = ConstBufVec4(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const vec4 wv = wb.v[k4];
                for (uint m = 0u; m < M; ++m) a[m] += dot(wv, xb.v[m * pc.x_nb1_v4 + k4]);
            }
        } else if (pc.wsg_mode == 2u) {
            ConstBufUvec2 wb = ConstBufUvec2(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const vec4 wv = decode_bf16_u2(wb.v[k4]);
                for (uint m = 0u; m < M; ++m) a[m] += dot(wv, xb.v[m * pc.x_nb1_v4 + k4]);
            }
        } else if (pc.wsg_mode == 1u) {
            ConstBufUvec2 wb = ConstBufUvec2(pc.wsg_va);
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const uvec2 p = wb.v[k4];
                const vec4 wv = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
                for (uint m = 0u; m < M; ++m) a[m] += dot(wv, xb.v[m * pc.x_nb1_v4 + k4]);
            }
        } else {
            const uint n_chunks = pc.K >> 8u;
            const uint blk = ln >> 2u;
            for (uint c = sg; c < n_chunks; c += 8u) {
                const uint64_t cva = pc.wsg_va + uint64_t(c) * 272ul;
                const uvec2    q   = ConstBufUvec2(cva + 16ul).v[ln];
                const uint16_t d   = ConstBufU16(cva).v[blk];
                const f16vec4  w0  = q8_u32_to_f16v4(q.x);
                const f16vec4  w1  = q8_u32_to_f16v4(q.y);
                const float    sc  = unpackHalf2x16(uint(d)).x;
                const uint xbase   = (c << 6u) + (ln << 1u);
                for (uint m = 0u; m < M; ++m) {
                    const uint xo = m * pc.x_nb1_v4 + xbase;
                    a[m] = fma(dot(vec4(w0), xb.v[xo]) + dot(vec4(w1), xb.v[xo + 1u]), sc, a[m]);
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            float s = subgroupAdd(a[m]);
            if (ln == 0u) sh_sg_red[m][sg] = s;
        }
#endif
        barrier();
        if (tid < M) {
            float tot = ((sh_sg_red[tid][0] + sh_sg_red[tid][1]) + (sh_sg_red[tid][2] + sh_sg_red[tid][3]))
                      + ((sh_sg_red[tid][4] + sh_sg_red[tid][5]) + (sh_sg_red[tid][6] + sh_sg_red[tid][7]));
            BufF32W(pc.sg_dst_va).v[tid] = 1.0 / (1.0 + exp(-tot));
        }
        return;
    }

    // 4 rows/WG, 2 SGs/row (64T/row) -> 2x active WGs across all 40 cores!
    const uint r_id  = sg >> 1u;  // 0..3
    const uint r_sg  = sg & 1u;   // 0..1
    const uint tid64 = (r_sg << 5u) | ln;
    const uint row   = wg * 4u + r_id;

    if (row < pc.N) {
        const uint64_t g_rva = pc.wg_va + uint64_t(row) * uint64_t(pc.w_row_B);
        const uint64_t u_rva = pc.wu_va + uint64_t(row) * uint64_t(pc.w_row_B);
#if SHEXP_M <= 4
        float ag0 = 0.0, au0 = 0.0;
  #if SHEXP_M >= 2
        float ag1 = 0.0, au1 = 0.0;
  #endif
  #if SHEXP_M >= 3
        float ag2 = 0.0, au2 = 0.0;
  #endif
  #if SHEXP_M >= 4
        float ag3 = 0.0, au3 = 0.0;
  #endif
        if (pc.w_mode == 0u) {
            // Q8_0_8BLK: back-to-back DRAM loads (544B/SG in flight), magic i8->f16, deferred scale!
            const uint n_chunks = pc.K >> 8u;
            const uint blk = ln >> 2u;
            for (uint c = r_sg; c < n_chunks; c += 2u) {
                const uint64_t gcva = g_rva + uint64_t(c) * 272ul;
                const uint64_t ucva = u_rva + uint64_t(c) * 272ul;
                const uvec2    gq   = ConstBufUvec2(gcva + 16ul).v[ln];
                const uint16_t gd   = ConstBufU16(gcva).v[blk];
                const uvec2    uq   = ConstBufUvec2(ucva + 16ul).v[ln];
                const uint16_t ud   = ConstBufU16(ucva).v[blk];
                const uint xbase    = (c << 6u) + (ln << 1u);
                const float gsc     = unpackHalf2x16(uint(gd)).x;
                const float usc     = unpackHalf2x16(uint(ud)).x;
  #if SHEXP_M == 1
                const vec4 x0 = xb.v[xbase];
                const vec4 x1 = xb.v[xbase + 1u];
                ag0 = fma(dot(vec4(q8_u32_to_f16v4(gq.x)), x0) + dot(vec4(q8_u32_to_f16v4(gq.y)), x1), gsc, ag0);
                au0 = fma(dot(vec4(q8_u32_to_f16v4(uq.x)), x0) + dot(vec4(q8_u32_to_f16v4(uq.y)), x1), usc, au0);
  #else
                const f16vec4 g0 = q8_u32_to_f16v4(gq.x);
                const f16vec4 g1 = q8_u32_to_f16v4(gq.y);
                const f16vec4 u0 = q8_u32_to_f16v4(uq.x);
                const f16vec4 u1 = q8_u32_to_f16v4(uq.y);
                {
                    const vec4 x0 = xb.v[xbase];
                    const vec4 x1 = xb.v[xbase + 1u];
                    ag0 = fma(dot(vec4(g0), x0) + dot(vec4(g1), x1), gsc, ag0);
                    au0 = fma(dot(vec4(u0), x0) + dot(vec4(u1), x1), usc, au0);
                }
                {
                    const uint xo = pc.x_nb1_v4 + xbase;
                    const vec4 x0 = xb.v[xo];
                    const vec4 x1 = xb.v[xo + 1u];
                    ag1 = fma(dot(vec4(g0), x0) + dot(vec4(g1), x1), gsc, ag1);
                    au1 = fma(dot(vec4(u0), x0) + dot(vec4(u1), x1), usc, au1);
                }
    #if SHEXP_M >= 3
                {
                    const uint xo = 2u * pc.x_nb1_v4 + xbase;
                    const vec4 x0 = xb.v[xo];
                    const vec4 x1 = xb.v[xo + 1u];
                    ag2 = fma(dot(vec4(g0), x0) + dot(vec4(g1), x1), gsc, ag2);
                    au2 = fma(dot(vec4(u0), x0) + dot(vec4(u1), x1), usc, au2);
                }
    #endif
    #if SHEXP_M >= 4
                {
                    const uint xo = 3u * pc.x_nb1_v4 + xbase;
                    const vec4 x0 = xb.v[xo];
                    const vec4 x1 = xb.v[xo + 1u];
                    ag3 = fma(dot(vec4(g0), x0) + dot(vec4(g1), x1), gsc, ag3);
                    au3 = fma(dot(vec4(u0), x0) + dot(vec4(u1), x1), usc, au3);
                }
    #endif
  #endif
            }
        } else if (pc.w_mode == 1u) {
            const uint K4 = pc.K >> 2u;
            ConstBufUvec2 gb = ConstBufUvec2(g_rva);
            ConstBufUvec2 ub = ConstBufUvec2(u_rva);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const uvec2 gp = gb.v[k4];
                const uvec2 up = ub.v[k4];
                const vec4 gw = decode_bf16_u2(gp);
                const vec4 uw = decode_bf16_u2(up);
                { const vec4 xv = xb.v[k4]; ag0 += dot(gw, xv); au0 += dot(uw, xv); }
  #if SHEXP_M >= 2
                { const vec4 xv = xb.v[pc.x_nb1_v4 + k4]; ag1 += dot(gw, xv); au1 += dot(uw, xv); }
  #endif
  #if SHEXP_M >= 3
                { const vec4 xv = xb.v[2u * pc.x_nb1_v4 + k4]; ag2 += dot(gw, xv); au2 += dot(uw, xv); }
  #endif
  #if SHEXP_M >= 4
                { const vec4 xv = xb.v[3u * pc.x_nb1_v4 + k4]; ag3 += dot(gw, xv); au3 += dot(uw, xv); }
  #endif
            }
        } else {
            const uint K4 = pc.K >> 2u;
            ConstBufVec4 gb = ConstBufVec4(g_rva);
            ConstBufVec4 ub = ConstBufVec4(u_rva);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 gw = gb.v[k4];
                const vec4 uw = ub.v[k4];
                { const vec4 xv = xb.v[k4]; ag0 += dot(gw, xv); au0 += dot(uw, xv); }
  #if SHEXP_M >= 2
                { const vec4 xv = xb.v[pc.x_nb1_v4 + k4]; ag1 += dot(gw, xv); au1 += dot(uw, xv); }
  #endif
  #if SHEXP_M >= 3
                { const vec4 xv = xb.v[2u * pc.x_nb1_v4 + k4]; ag2 += dot(gw, xv); au2 += dot(uw, xv); }
  #endif
  #if SHEXP_M >= 4
                { const vec4 xv = xb.v[3u * pc.x_nb1_v4 + k4]; ag3 += dot(gw, xv); au3 += dot(uw, xv); }
  #endif
            }
        }
        {
            const float g = subgroupAdd(ag0); const float u = subgroupAdd(au0);
            if (ln == 0u) { sh_gu[r_id][r_sg][0][0] = g; sh_gu[r_id][r_sg][0][1] = u; }
        }
  #if SHEXP_M >= 2
        {
            const float g = subgroupAdd(ag1); const float u = subgroupAdd(au1);
            if (ln == 0u) { sh_gu[r_id][r_sg][1][0] = g; sh_gu[r_id][r_sg][1][1] = u; }
        }
  #endif
  #if SHEXP_M >= 3
        {
            const float g = subgroupAdd(ag2); const float u = subgroupAdd(au2);
            if (ln == 0u) { sh_gu[r_id][r_sg][2][0] = g; sh_gu[r_id][r_sg][2][1] = u; }
        }
  #endif
  #if SHEXP_M >= 4
        {
            const float g = subgroupAdd(ag3); const float u = subgroupAdd(au3);
            if (ln == 0u) { sh_gu[r_id][r_sg][3][0] = g; sh_gu[r_id][r_sg][3][1] = u; }
        }
  #endif
#else
        float ag[8], au[8];
        for (uint m = 0u; m < 8u; ++m) { ag[m] = 0.0; au[m] = 0.0; }
        if (pc.w_mode == 0u) {
            const uint n_chunks = pc.K >> 8u;
            const uint blk = ln >> 2u;
            for (uint c = r_sg; c < n_chunks; c += 2u) {
                const uint64_t gcva = g_rva + uint64_t(c) * 272ul;
                const uint64_t ucva = u_rva + uint64_t(c) * 272ul;
                const uvec2    gq   = ConstBufUvec2(gcva + 16ul).v[ln];
                const uint16_t gd   = ConstBufU16(gcva).v[blk];
                const uvec2    uq   = ConstBufUvec2(ucva + 16ul).v[ln];
                const uint16_t ud   = ConstBufU16(ucva).v[blk];
                const f16vec4  g0   = q8_u32_to_f16v4(gq.x);
                const f16vec4  g1   = q8_u32_to_f16v4(gq.y);
                const f16vec4  u0   = q8_u32_to_f16v4(uq.x);
                const f16vec4  u1   = q8_u32_to_f16v4(uq.y);
                const float    gsc  = unpackHalf2x16(uint(gd)).x;
                const float    usc  = unpackHalf2x16(uint(ud)).x;
                const uint xbase    = (c << 6u) + (ln << 1u);
                for (uint m = 0u; m < M; ++m) {
                    const uint xo = m * pc.x_nb1_v4 + xbase;
                    const vec4 x0 = xb.v[xo];
                    const vec4 x1 = xb.v[xo + 1u];
                    ag[m] = fma(dot(vec4(g0), x0) + dot(vec4(g1), x1), gsc, ag[m]);
                    au[m] = fma(dot(vec4(u0), x0) + dot(vec4(u1), x1), usc, au[m]);
                }
            }
        } else if (pc.w_mode == 1u) {
            const uint K4 = pc.K >> 2u;
            ConstBufUvec2 gb = ConstBufUvec2(g_rva);
            ConstBufUvec2 ub = ConstBufUvec2(u_rva);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 gw = decode_bf16_u2(gb.v[k4]);
                const vec4 uw = decode_bf16_u2(ub.v[k4]);
                for (uint m = 0u; m < M; ++m) {
                    const vec4 xv = xb.v[m * pc.x_nb1_v4 + k4];
                    ag[m] += dot(gw, xv);
                    au[m] += dot(uw, xv);
                }
            }
        } else {
            const uint K4 = pc.K >> 2u;
            ConstBufVec4 gb = ConstBufVec4(g_rva);
            ConstBufVec4 ub = ConstBufVec4(u_rva);
            for (uint k4 = tid64; k4 < K4; k4 += 64u) {
                const vec4 gw = gb.v[k4];
                const vec4 uw = ub.v[k4];
                for (uint m = 0u; m < M; ++m) {
                    const vec4 xv = xb.v[m * pc.x_nb1_v4 + k4];
                    ag[m] += dot(gw, xv);
                    au[m] += dot(uw, xv);
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            const float g = subgroupAdd(ag[m]);
            const float u = subgroupAdd(au[m]);
            if (ln == 0u) { sh_gu[r_id][r_sg][m][0] = g; sh_gu[r_id][r_sg][m][1] = u; }
        }
#endif
    }
    barrier();

    if (row < pc.N && r_sg == 0u && ln < M) {
        const float gv = sh_gu[r_id][0][ln][0] + sh_gu[r_id][1][ln][0];
        const float uv = sh_gu[r_id][0][ln][1] + sh_gu[r_id][1][ln][1];
        const float silu_g = gv / (1.0 + exp(-gv));
        BufF32W(pc.act_va).v[ln * pc.act_nb1 + row] = silu_g * uv;
    }
}
)GLSL";

struct shexp_gu_silu_push {
    uint64_t wg_va, wu_va, x_va, act_va, wsg_va, sg_dst_va;
    uint32_t K, N, M, n_gu_wgs;
    uint32_t w_row_B, x_nb1_v4, act_nb1, w_mode, wsg_mode, pad0;
};
static_assert(sizeof(shexp_gu_silu_push) <= AGX_MAX_PUSH_BYTES, "shexp_gu_silu_push > 256B");

// 4. k_glsl_shexp_down_gated: Q8_0_8BLK/BF16/F32 down_shexp * sigmoid_gate[m] (M=1..8)
//    Grid: (ceil(N_out / 8), 1, 1), local_size_x = 256 (8 SGs, 1 SG per output row)
//    Compile-time specialized via SHEXP_M = 1, 2, 3, 4, 8 (2-chunk unrolled back-to-back DRAM loads + magic i8->f16!).
static const char * k_glsl_shexp_down_gated = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer ConstBufVec4  { vec4     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer ConstBufUvec2 { uvec2    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly  buffer ConstBufU16   { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer ConstBufF32   { float    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer BufF32W       { float    v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t wd_va;
    uint64_t act_va;
    uint64_t sg_va;       // sigmoid(shared_gate)[0..M-1] (0 = scale 1.0)
    uint64_t dst_va;
    uint     K;           // e.g. 512 (multiple of 256 for Q8_0_8BLK)
    uint     N_out;       // e.g. 2048
    uint     M;           // 1..8
    uint     w_row_B;
    uint     act_nb1_v4;
    uint     dst_nb1;
    uint     w_mode;      // 0=Q8_0_8BLK, 1=BF16, 2=F32
    uint     sg_is_raw;   // 1 = apply sigmoid(sg_va[m]) inline; 0 = already sigmoided
} pc;

#ifndef SHEXP_M
#define SHEXP_M 8
#endif

vec4 decode_bf16_u2(uvec2 p) {
    return vec4(
        uintBitsToFloat((p.x & 0xFFFFu) << 16u),
        uintBitsToFloat(p.x & 0xFFFF0000u),
        uintBitsToFloat((p.y & 0xFFFFu) << 16u),
        uintBitsToFloat(p.y & 0xFFFF0000u));
}

f16vec4 q8_u32_to_f16v4(uint w) {
    uint u = w ^ 0x80808080u;
    f16vec2 p02 = unpackFloat2x16((u & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    f16vec2 p13 = unpackFloat2x16(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    return f16vec4(p02.x, p13.x, p02.y, p13.y);
}

void main() {
    const uint wg  = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    const uint sg  = tid >> 5u;
    const uint ln  = tid & 31u;
    const uint row = wg * 8u + sg;
    if (row >= pc.N_out) return;

    const uint M = min(pc.M, uint(SHEXP_M));
    const uint64_t rva = pc.wd_va + uint64_t(row) * uint64_t(pc.w_row_B);
    ConstBufVec4 ab = ConstBufVec4(pc.act_va);

#if SHEXP_M <= 4
    float acc0 = 0.0;
  #if SHEXP_M >= 2
    float acc1 = 0.0;
  #endif
  #if SHEXP_M >= 3
    float acc2 = 0.0;
  #endif
  #if SHEXP_M >= 4
    float acc3 = 0.0;
  #endif
    if (pc.w_mode == 0u) {
        const uint n_chunks = pc.K >> 8u;
        const uint blk = ln >> 2u;
        uint c = 0u;
        for (; c + 1u < n_chunks; c += 2u) {
            // Back-to-back 2-chunk DRAM loads (544B/SG in flight -> 2x MLP, single pass for K=512!)
            const uint64_t cva0 = rva + uint64_t(c) * 272ul;
            const uint64_t cva1 = cva0 + 272ul;
            const uvec2    q0   = ConstBufUvec2(cva0 + 16ul).v[ln];
            const uint16_t d0   = ConstBufU16(cva0).v[blk];
            const uvec2    q1   = ConstBufUvec2(cva1 + 16ul).v[ln];
            const uint16_t d1   = ConstBufU16(cva1).v[blk];
            const uint ab0      = (c << 6u) + (ln << 1u);
            const uint ab1      = ab0 + 64u;
            const float sc0     = unpackHalf2x16(uint(d0)).x;
            const float sc1     = unpackHalf2x16(uint(d1)).x;
  #if SHEXP_M == 1
            acc0 = fma(dot(vec4(q8_u32_to_f16v4(q0.x)), ab.v[ab0]) + dot(vec4(q8_u32_to_f16v4(q0.y)), ab.v[ab0 + 1u]), sc0, acc0);
            acc0 = fma(dot(vec4(q8_u32_to_f16v4(q1.x)), ab.v[ab1]) + dot(vec4(q8_u32_to_f16v4(q1.y)), ab.v[ab1 + 1u]), sc1, acc0);
  #else
            {
                const f16vec4 w0 = q8_u32_to_f16v4(q0.x);
                const f16vec4 w1 = q8_u32_to_f16v4(q0.y);
                acc0 = fma(dot(vec4(w0), ab.v[ab0]) + dot(vec4(w1), ab.v[ab0 + 1u]), sc0, acc0);
                { const uint ao = pc.act_nb1_v4 + ab0; acc1 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc0, acc1); }
    #if SHEXP_M >= 3
                { const uint ao = 2u * pc.act_nb1_v4 + ab0; acc2 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc0, acc2); }
    #endif
    #if SHEXP_M >= 4
                { const uint ao = 3u * pc.act_nb1_v4 + ab0; acc3 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc0, acc3); }
    #endif
            }
            {
                const f16vec4 w0 = q8_u32_to_f16v4(q1.x);
                const f16vec4 w1 = q8_u32_to_f16v4(q1.y);
                acc0 = fma(dot(vec4(w0), ab.v[ab1]) + dot(vec4(w1), ab.v[ab1 + 1u]), sc1, acc0);
                { const uint ao = pc.act_nb1_v4 + ab1; acc1 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc1, acc1); }
    #if SHEXP_M >= 3
                { const uint ao = 2u * pc.act_nb1_v4 + ab1; acc2 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc1, acc2); }
    #endif
    #if SHEXP_M >= 4
                { const uint ao = 3u * pc.act_nb1_v4 + ab1; acc3 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc1, acc3); }
    #endif
            }
  #endif
        }
        if (c < n_chunks) {
            const uint64_t cva = rva + uint64_t(c) * 272ul;
            const uvec2    q   = ConstBufUvec2(cva + 16ul).v[ln];
            const uint16_t d   = ConstBufU16(cva).v[blk];
            const f16vec4  w0  = q8_u32_to_f16v4(q.x);
            const f16vec4  w1  = q8_u32_to_f16v4(q.y);
            const float    sc  = unpackHalf2x16(uint(d)).x;
            const uint abase   = (c << 6u) + (ln << 1u);
            acc0 = fma(dot(vec4(w0), ab.v[abase]) + dot(vec4(w1), ab.v[abase + 1u]), sc, acc0);
  #if SHEXP_M >= 2
            { const uint ao = pc.act_nb1_v4 + abase; acc1 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc, acc1); }
  #endif
  #if SHEXP_M >= 3
            { const uint ao = 2u * pc.act_nb1_v4 + abase; acc2 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc, acc2); }
  #endif
  #if SHEXP_M >= 4
            { const uint ao = 3u * pc.act_nb1_v4 + abase; acc3 = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc, acc3); }
  #endif
        }
    } else if (pc.w_mode == 1u) {
        const uint K4 = pc.K >> 2u;
        ConstBufUvec2 wb = ConstBufUvec2(rva);
        for (uint k4 = ln; k4 < K4; k4 += 32u) {
            const vec4 wv = decode_bf16_u2(wb.v[k4]);
            acc0 += dot(wv, ab.v[k4]);
  #if SHEXP_M >= 2
            acc1 += dot(wv, ab.v[pc.act_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 3
            acc2 += dot(wv, ab.v[2u * pc.act_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 4
            acc3 += dot(wv, ab.v[3u * pc.act_nb1_v4 + k4]);
  #endif
        }
    } else {
        const uint K4 = pc.K >> 2u;
        ConstBufVec4 wb = ConstBufVec4(rva);
        for (uint k4 = ln; k4 < K4; k4 += 32u) {
            const vec4 wv = wb.v[k4];
            acc0 += dot(wv, ab.v[k4]);
  #if SHEXP_M >= 2
            acc1 += dot(wv, ab.v[pc.act_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 3
            acc2 += dot(wv, ab.v[2u * pc.act_nb1_v4 + k4]);
  #endif
  #if SHEXP_M >= 4
            acc3 += dot(wv, ab.v[3u * pc.act_nb1_v4 + k4]);
  #endif
        }
    }

    BufF32W db = BufF32W(pc.dst_va);
    {
        const float yv = subgroupAdd(acc0);
        if (ln == 0u) {
            float g = 1.0;
            if (pc.sg_va != 0ul) { g = ConstBufF32(pc.sg_va).v[0]; if (pc.sg_is_raw != 0u) g = 1.0 / (1.0 + exp(-g)); }
            db.v[row] = yv * g;
        }
    }
  #if SHEXP_M >= 2
    {
        const float yv = subgroupAdd(acc1);
        if (ln == 0u) {
            float g = 1.0;
            if (pc.sg_va != 0ul) { g = ConstBufF32(pc.sg_va).v[1]; if (pc.sg_is_raw != 0u) g = 1.0 / (1.0 + exp(-g)); }
            db.v[pc.dst_nb1 + row] = yv * g;
        }
    }
  #endif
  #if SHEXP_M >= 3
    {
        const float yv = subgroupAdd(acc2);
        if (ln == 0u) {
            float g = 1.0;
            if (pc.sg_va != 0ul) { g = ConstBufF32(pc.sg_va).v[2]; if (pc.sg_is_raw != 0u) g = 1.0 / (1.0 + exp(-g)); }
            db.v[2u * pc.dst_nb1 + row] = yv * g;
        }
    }
  #endif
  #if SHEXP_M >= 4
    {
        const float yv = subgroupAdd(acc3);
        if (ln == 0u) {
            float g = 1.0;
            if (pc.sg_va != 0ul) { g = ConstBufF32(pc.sg_va).v[3]; if (pc.sg_is_raw != 0u) g = 1.0 / (1.0 + exp(-g)); }
            db.v[3u * pc.dst_nb1 + row] = yv * g;
        }
    }
  #endif
#else
    float acc[8];
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0;
    if (pc.w_mode == 0u) {
        const uint n_chunks = pc.K >> 8u;
        const uint blk = ln >> 2u;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint64_t cva = rva + uint64_t(c) * 272ul;
            const uvec2    q   = ConstBufUvec2(cva + 16ul).v[ln];
            const uint16_t d   = ConstBufU16(cva).v[blk];
            const f16vec4  w0  = q8_u32_to_f16v4(q.x);
            const f16vec4  w1  = q8_u32_to_f16v4(q.y);
            const float    sc  = unpackHalf2x16(uint(d)).x;
            const uint abase   = (c << 6u) + (ln << 1u);
            for (uint m = 0u; m < M; ++m) {
                const uint ao = m * pc.act_nb1_v4 + abase;
                acc[m] = fma(dot(vec4(w0), ab.v[ao]) + dot(vec4(w1), ab.v[ao + 1u]), sc, acc[m]);
            }
        }
    } else if (pc.w_mode == 1u) {
        const uint K4 = pc.K >> 2u;
        ConstBufUvec2 wb = ConstBufUvec2(rva);
        for (uint k4 = ln; k4 < K4; k4 += 32u) {
            const vec4 wv = decode_bf16_u2(wb.v[k4]);
            for (uint m = 0u; m < M; ++m) acc[m] += dot(wv, ab.v[m * pc.act_nb1_v4 + k4]);
        }
    } else {
        const uint K4 = pc.K >> 2u;
        ConstBufVec4 wb = ConstBufVec4(rva);
        for (uint k4 = ln; k4 < K4; k4 += 32u) {
            const vec4 wv = wb.v[k4];
            for (uint m = 0u; m < M; ++m) acc[m] += dot(wv, ab.v[m * pc.act_nb1_v4 + k4]);
        }
    }

    BufF32W db = BufF32W(pc.dst_va);
    for (uint m = 0u; m < M; ++m) {
        const float yv = subgroupAdd(acc[m]);
        if (ln == 0u) {
            float g = 1.0;
            if (pc.sg_va != 0ul) {
                g = ConstBufF32(pc.sg_va).v[m];
                if (pc.sg_is_raw != 0u) g = 1.0 / (1.0 + exp(-g));
            }
            db.v[m * pc.dst_nb1 + row] = yv * g;
        }
    }
#endif
}
)GLSL";

struct shexp_down_gated_push {
    uint64_t wd_va, act_va, sg_va, dst_va;
    uint32_t K, N_out, M, w_row_B;
    uint32_t act_nb1_v4, dst_nb1, w_mode, sg_is_raw;
};
static_assert(sizeof(shexp_down_gated_push) <= AGX_MAX_PUSH_BYTES, "shexp_down_gated_push > 256B");

// 5. k_glsl_qsa_prep: Fused Q RMSNorm+RoPE + K RMSNorm+RoPE+K-cache scatter + V-cache scatter
//    Grid: (Hq_active + Hkv + Hkv_v, n_tokens, 1), local_size_x = 256 (D <= 256, 32 ActSGs/core)
static const char * k_glsl_qsa_prep = R"GLSL(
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

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufI32 { int       v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ConstBufI64 { int64_t   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)          buffer BufF16      { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)          buffer BufU16      { uint16_t  v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t q_src_va;      // 0 = skip Q (e.g. MTP KV-only fast path)
    uint64_t q_norm_w_va;
    uint64_t q_dst_va;
    uint64_t k_src_va;
    uint64_t k_norm_w_va;
    uint64_t k_cache_va;
    uint64_t k_idxs_va;
    uint64_t v_src_va;      // 0 = skip V scatter
    uint64_t v_cache_va;
    uint64_t v_idxs_va;
    uint64_t pos_va;
    uint64_t freq_va;
    uint     head_dim;      // <= 256 (Qwen4: 256)
    uint     n_hq;          // 0 if q_src_va == 0
    uint     n_hkv;         // Qwen4: 2
    uint     n_tokens;
    uint     qs_nb1, qs_nb2;    // floats (head, tok)
    uint     qd_nb1, qd_nb2;    // floats (head, tok)
    uint     ks_nb1, ks_nb2;    // floats (head, tok)
    uint     vs_nb1, vs_nb2;    // floats (head, tok)
    uint     kc_nb1, kc_nb2;    // bytes (row_stride, head_stride)
    uint     vc_nb1, vc_nb2;    // bytes (row_stride, head_stride)
    uint     k_ids_nb0, v_ids_nb0; // bytes
    uint     n_dims, rope_mode;
    uint     n_offs;
    uint     sec0, sec1, sec2, sec3;
    float    theta_scale, freq_scale, attn_factor, norm_eps;
    uint     k_dst_type;    // 0=F32, 1=F16, 2=Q8_0
    uint     v_dst_type;    // 0=F32, 1=F16, 2=Q8_0
    uint     ids_flags;     // bit 0: k_ids is I64; bit 1: v_ids is I64
    uint     pad0;
} pc;

shared float sh_ss[8];
shared float sh_x[256];

float apply_rope_elem(uint tid, uint tok) {
    if (tid < pc.n_offs || tid >= pc.n_offs + pc.n_dims) {
        return sh_x[tid];
    }
    const bool is_mrope  = (pc.rope_mode & 8u)  != 0u;
    const bool is_imrope = (pc.rope_mode & 32u) != 0u;
    const bool is_neox   = ((pc.rope_mode & 2u) != 0u) || is_mrope;
    const uint half_nd   = pc.n_dims >> 1u;
    const uint rel       = tid - pc.n_offs;

    uint p_idx, i0, i1;
    bool is_hi;
    if (is_neox) {
        is_hi = (rel >= half_nd);
        p_idx = is_hi ? (rel - half_nd) : rel;
        i0    = pc.n_offs + p_idx;
        i1    = pc.n_offs + p_idx + half_nd;
    } else {
        is_hi = ((rel & 1u) != 0u);
        p_idx = rel >> 1u;
        i0    = pc.n_offs + (p_idx << 1u);
        i1    = i0 + 1u;
    }

    uint pos_idx = tok;
    if (is_mrope) {
        uint sect_dims = pc.sec0 + pc.sec1 + pc.sec2 + pc.sec3;
        uint sector = (sect_dims > 0u) ? (p_idx % sect_dims) : 0u;
        if (is_imrope) {
            if      (sector % 3u == 1u && sector < 3u * pc.sec1) pos_idx = tok + pc.n_tokens * 1u;
            else if (sector % 3u == 2u && sector < 3u * pc.sec2) pos_idx = tok + pc.n_tokens * 2u;
            else if (sector % 3u == 0u && sector < 3u * pc.sec0) pos_idx = tok;
            else                                                 pos_idx = tok + pc.n_tokens * 3u;
        } else {
            if      (sector < pc.sec0)                        pos_idx = tok;
            else if (sector < pc.sec0 + pc.sec1)              pos_idx = tok + pc.n_tokens * 1u;
            else if (sector < pc.sec0 + pc.sec1 + pc.sec2)    pos_idx = tok + pc.n_tokens * 2u;
            else                                              pos_idx = tok + pc.n_tokens * 3u;
        }
    }

    float pos  = float(ConstBufI32(pc.pos_va).v[pos_idx]);
    float freq = pow(pc.theta_scale, float(p_idx)) * pc.freq_scale;
    if (pc.freq_va != 0ul) {
        freq /= ConstBufF32(pc.freq_va).v[p_idx];
    }
    float theta = pos * freq;
    float ct    = cos(theta) * pc.attn_factor;
    float st    = sin(theta) * pc.attn_factor;
    float x0    = sh_x[i0];
    float x1    = sh_x[i1];
    return is_hi ? (x0 * st + x1 * ct) : (x0 * ct - x1 * st);
}

void store_kv_elem(uint64_t row_va, uint col, float val, uint dst_type) {
    if (dst_type == 0u) {
        BufF32(row_va).v[col] = val;
    } else if (dst_type == 1u) {
        BufF16(row_va).v[col] = float16_t(val);
    } else {
        float amax = subgroupMax(abs(val));
        float d    = amax * (1.0 / 127.0);
        float id   = (d != 0.0) ? (1.0 / d) : 0.0;
        int   q    = clamp(int(round(val * id)), -127, 127);
        uint  blk  = col >> 5u;
        uint  lane = col & 31u;
        uint64_t bva = row_va + uint64_t(blk) * 34ul;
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

void main() {
    const uint wg_h = gl_WorkGroupID.x;
    const uint tok  = gl_WorkGroupID.y;
    const uint tid  = gl_LocalInvocationID.x;
    const uint sg   = tid >> 5u;
    const uint ln   = tid & 31u;
    if (tok >= pc.n_tokens) return;
    const bool is_active = (tid < pc.head_dim);

    if (wg_h < pc.n_hq) {
        // Q head: RMSNorm + q_norm_w + RoPE -> q_dst_va
        float x = is_active ? ConstBufF32(pc.q_src_va).v[tok * pc.qs_nb2 + wg_h * pc.qs_nb1 + tid] : 0.0;
        float s = subgroupAdd(x * x);
        if (ln == 0u) sh_ss[sg] = s;
        barrier();
        float tot = ((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]))
                  + ((sh_ss[4] + sh_ss[5]) + (sh_ss[6] + sh_ss[7]));
        if (is_active) {
            float sc = inversesqrt(tot / float(pc.head_dim) + pc.norm_eps);
            sh_x[tid] = (x * sc) * ConstBufF32(pc.q_norm_w_va).v[tid];
        }
        barrier();
        if (is_active) {
            float y = apply_rope_elem(tid, tok);
            BufF32(pc.q_dst_va).v[tok * pc.qd_nb2 + wg_h * pc.qd_nb1 + tid] = y;
        }
    } else if (wg_h < pc.n_hq + pc.n_hkv) {
        // K head: RMSNorm + k_norm_w + RoPE + K-cache scatter
        const uint hkv = wg_h - pc.n_hq;
        const uint64_t id_va = pc.k_idxs_va + uint64_t(tok) * uint64_t(pc.k_ids_nb0);
        const int64_t dst_row = ((pc.ids_flags & 1u) != 0u)
            ? ConstBufI64(id_va).v[0] : int64_t(ConstBufI32(id_va).v[0]);
        if (dst_row < 0l) return;

        float x = is_active ? ConstBufF32(pc.k_src_va).v[tok * pc.ks_nb2 + hkv * pc.ks_nb1 + tid] : 0.0;
        float s = subgroupAdd(x * x);
        if (ln == 0u) sh_ss[sg] = s;
        barrier();
        float tot = ((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]))
                  + ((sh_ss[4] + sh_ss[5]) + (sh_ss[6] + sh_ss[7]));
        if (is_active) {
            float sc = inversesqrt(tot / float(pc.head_dim) + pc.norm_eps);
            sh_x[tid] = (x * sc) * ConstBufF32(pc.k_norm_w_va).v[tid];
        }
        barrier();
        if (is_active) {
            float y = apply_rope_elem(tid, tok);
            const uint64_t k_row_va = pc.k_cache_va
                                    + uint64_t(dst_row) * uint64_t(pc.kc_nb1)
                                    + uint64_t(hkv)     * uint64_t(pc.kc_nb2);
            store_kv_elem(k_row_va, tid, y, pc.k_dst_type);
        }
    } else if (pc.v_src_va != 0ul && wg_h < pc.n_hq + 2u * pc.n_hkv) {
        // V head: direct V-cache scatter
        const uint hkv = wg_h - pc.n_hq - pc.n_hkv;
        const uint64_t id_va = pc.v_idxs_va + uint64_t(tok) * uint64_t(pc.v_ids_nb0);
        const int64_t dst_row = ((pc.ids_flags & 2u) != 0u)
            ? ConstBufI64(id_va).v[0] : int64_t(ConstBufI32(id_va).v[0]);
        if (dst_row < 0l) return;
        if (is_active) {
            float y = ConstBufF32(pc.v_src_va).v[tok * pc.vs_nb2 + hkv * pc.vs_nb1 + tid];
            const uint64_t v_row_va = pc.v_cache_va
                                    + uint64_t(dst_row) * uint64_t(pc.vc_nb1)
                                    + uint64_t(hkv)     * uint64_t(pc.vc_nb2);
            store_kv_elem(v_row_va, tid, y, pc.v_dst_type);
        }
    }
}
)GLSL";

struct qsa_prep_push {
    uint64_t q_src_va, q_norm_w_va, q_dst_va;
    uint64_t k_src_va, k_norm_w_va, k_cache_va, k_idxs_va;
    uint64_t v_src_va, v_cache_va, v_idxs_va;
    uint64_t pos_va, freq_va;
    uint32_t head_dim, n_hq, n_hkv, n_tokens;
    uint32_t qs_nb1, qs_nb2;
    uint32_t qd_nb1, qd_nb2;
    uint32_t ks_nb1, ks_nb2;
    uint32_t vs_nb1, vs_nb2;
    uint32_t kc_nb1, kc_nb2;
    uint32_t vc_nb1, vc_nb2;
    uint32_t k_ids_nb0, v_ids_nb0;
    uint32_t n_dims, rope_mode;
    uint32_t n_offs;
    uint32_t sec0, sec1, sec2, sec3;
    float    theta_scale, freq_scale, attn_factor, norm_eps;
    uint32_t k_dst_type, v_dst_type, ids_flags, pad0;
};
static_assert(sizeof(qsa_prep_push) <= AGX_MAX_PUSH_BYTES, "qsa_prep_push > 256B");

// ============================================================================
// Wave 5 Pillar 3: Compute-Roofline Long-Context Prefill
// ============================================================================

// 1. Track A `kernels/gdn_wy_chunk.comp` push struct (224 B, exact match)
static constexpr uint64_t AGX_GDN_WY_CHUNK_BYTES = 82176ull;

struct gdn_wy_push {
    uint64_t q_va, k_va, v_va, g_va, beta_va;
    uint64_t state_va, dst_va, dst_state_va;
    uint64_t dt_va, a_va, scopy_va, norm_w_va, z_va;
    uint64_t ws_va;
    uint32_t H, n_tokens, n_seqs, s_off;
    uint32_t sq1, sq2, sq3; // float strides (nb / 4)
    uint32_t sk1, sk2, sk3; // float strides (nb / 4)
    uint32_t sv1, sv2, sv3; // float strides (nb / 4)
    uint32_t sb1, sb2, sb3; // float strides (nb / 4)
    uint32_t sz1, sz2, sz3; // float strides (nb / 4)
    uint32_t neq1, rq3;
    float    scale;
    float    norm_eps;
    uint32_t flags_pack;
    uint32_t state_nb1, dst_state_nb1; // float strides (nb / 4)
    uint32_t n_chunks;
};
static_assert(sizeof(gdn_wy_push) == 224, "gdn_wy_push must be 224B");

// 2. Coopmat 8x8 MMA Lightning Indexer (BM=16, BN=32, D=128, 128T, SRAM=15,040B -> 32 ActSGs/core)
//    Uses exact same `lightning_indexer_push` struct as scalar k_glsl_lightning_indexer.
[[maybe_unused]] static const char * k_glsl_lightning_indexer_mma = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ConstBufF32 { float    v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ConstBufU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ConstBufI8  { int8_t   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)          buffer BufF32      { float    v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t q_va, k_va, w_va, m_va, d_va;
    uint     n_kv, n_heads, n_tokens, n_masks;
    uint     q_nb1, q_nb2, q_nb3;
    uint     k_nb2, k_nb3;
    uint     w_nb1, w_nb3;
    uint     m_nb1, m_nb3;
    uint     d_nb1, d_nb3;
    uint     k_type;
    float    w_const;
} pc;

shared float16_t sh_k[32 * 132];
shared float16_t sh_q[16 * 132];
shared float     sh_s[16 * 36];
shared float     sh_w[16];

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint sg   = gl_LocalInvocationID.y;
    const uint tid  = sg * 32u + lane;
    const uint ik0  = gl_WorkGroupID.x * 32u;
    const uint t0   = gl_WorkGroupID.y * 16u;
    const uint s    = gl_WorkGroupID.z;

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint r  = i >> 5u;
        const uint c4 = i & 31u;
        vec4 v = vec4(0.0);
        if (ik0 + r < pc.n_kv) {
            const uint64_t row_va = pc.k_va + uint64_t(ik0 + r) * uint64_t(pc.k_nb2) + uint64_t(s) * uint64_t(pc.k_nb3);
            if (pc.k_type == 0u) {
                ConstBufF32 b = ConstBufF32(row_va);
                const uint e = c4 * 4u;
                v = vec4(b.v[e], b.v[e+1u], b.v[e+2u], b.v[e+3u]);
            } else if (pc.k_type == 1u) {
                ConstBufU16 b = ConstBufU16(row_va);
                const uint e = c4 * 4u;
                v = vec4(unpackHalf2x16(uint(b.v[e])).x,   unpackHalf2x16(uint(b.v[e+1u])).x,
                         unpackHalf2x16(uint(b.v[e+2u])).x, unpackHalf2x16(uint(b.v[e+3u])).x);
            } else if (pc.k_type == 2u) {
                ConstBufU16 b = ConstBufU16(row_va);
                const uint e = c4 * 4u;
                v = vec4(uintBitsToFloat(uint(b.v[e])    << 16u), uintBitsToFloat(uint(b.v[e+1u]) << 16u),
                         uintBitsToFloat(uint(b.v[e+2u]) << 16u), uintBitsToFloat(uint(b.v[e+3u]) << 16u));
            } else {
                const uint blk = c4 >> 3u;
                const uint off = (c4 & 7u) * 4u;
                const uint64_t bva = row_va + uint64_t(blk) * 34ul;
                const float sc = unpackHalf2x16(uint(ConstBufU16(bva).v[0])).x;
                ConstBufI8 qs = ConstBufI8(bva + 2ul);
                v = vec4(float(qs.v[off]), float(qs.v[off+1u]), float(qs.v[off+2u]), float(qs.v[off+3u])) * sc;
            }
        }
        const uint dst = r * 132u + c4 * 4u;
        sh_k[dst + 0u] = float16_t(v.x);
        sh_k[dst + 1u] = float16_t(v.y);
        sh_k[dst + 2u] = float16_t(v.z);
        sh_k[dst + 3u] = float16_t(v.w);
    }

    const uint sg_m = sg >> 1u;
    const uint sg_n = (sg & 1u) * 16u;
    const uint out_r_base = tid >> 5u;
    const uint out_c      = tid & 31u;
    float acc[4] = float[4](0.0, 0.0, 0.0, 0.0);

    for (uint h = 0u; h < pc.n_heads; ++h) {
        barrier();
        for (uint i = tid; i < 16u * 32u; i += 128u) {
            const uint r  = i >> 5u;
            const uint c4 = i & 31u;
            const uint t  = t0 + r;
            vec4 qv = vec4(0.0);
            if (t < pc.n_tokens) {
                const uint qb = h * pc.q_nb1 + t * pc.q_nb2 + s * pc.q_nb3 + c4 * 4u;
                ConstBufF32 qbuf = ConstBufF32(pc.q_va);
                qv = vec4(qbuf.v[qb], qbuf.v[qb+1u], qbuf.v[qb+2u], qbuf.v[qb+3u]);
            }
            const uint dst = r * 132u + c4 * 4u;
            sh_q[dst + 0u] = float16_t(qv.x);
            sh_q[dst + 1u] = float16_t(qv.y);
            sh_q[dst + 2u] = float16_t(qv.z);
            sh_q[dst + 3u] = float16_t(qv.w);
        }
        if (tid < 16u) {
            const uint tw = t0 + tid;
            sh_w[tid] = (tw < pc.n_tokens)
                ? ((pc.w_va != 0ul) ? ConstBufF32(pc.w_va).v[h + tw * pc.w_nb1 + s * pc.w_nb3] : pc.w_const)
                : 0.0;
        }
        barrier();

        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> c0 =
            coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> c1 =
            coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

        for (uint k = 0u; k < 128u; k += 8u) {
            coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA> ma;
            coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> mb0, mb1;
            coopMatLoad(ma,  sh_q, sg_m * 8u * 132u + k,      132u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(mb0, sh_k, (sg_n + 0u) * 132u + k,    132u, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(mb1, sh_k, (sg_n + 8u) * 132u + k,    132u, gl_CooperativeMatrixLayoutColumnMajor);
            c0 = coopMatMulAdd(ma, mb0, c0);
            c1 = coopMatMulAdd(ma, mb1, c1);
        }
        coopMatStore(c0, sh_s, sg_m * 8u * 36u + sg_n + 0u, 36u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(c1, sh_s, sg_m * 8u * 36u + sg_n + 8u, 36u, gl_CooperativeMatrixLayoutRowMajor);
        barrier();

        for (uint j = 0u; j < 4u; ++j) {
            const uint rr = out_r_base + j * 4u;
            acc[j] += max(sh_s[rr * 36u + out_c], 0.0) * sh_w[rr];
        }
    }

    const uint ik = ik0 + out_c;
    if (ik >= pc.n_kv) return;
    const uint sm = s % pc.n_masks;
    for (uint j = 0u; j < 4u; ++j) {
        const uint rr = out_r_base + j * 4u;
        const uint t  = t0 + rr;
        if (t < pc.n_tokens) {
            const float mv = unpackHalf2x16(uint(ConstBufU16(pc.m_va).v[ik + t * pc.m_nb1 + sm * pc.m_nb3])).x;
            BufF32(pc.d_va).v[ik + t * pc.d_nb1 + s * pc.d_nb3] = acc[j] + mv;
        }
    }
}
)GLSL";

// 3. Compact QSA Index Select: replaces O(M * N_kv) dense top_k_mask with compact [k_sel, M] U16/I32 indices
[[maybe_unused]] static const char * k_glsl_qsa_index_select = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly  buffer ConstBufU32 { uint     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly  buffer ConstBufI32 { int      v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) writeonly buffer BufU16W     { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer BufI32W     { int      v[]; };

layout(push_constant) uniform PushArgs {
    uint64_t k_va;
    uint64_t s_va;
    uint64_t b_va;
    uint64_t e_va;
    uint64_t d_va;
    uint     n_kv;
    uint     n_top;
    uint     n_pick;
    uint     n_blk;
    uint     n_extra;
    uint     k_sel;
    uint     n_rows;
    uint     has_score;
    uint     out_u16;
    uint     d_nb1;
    uint     pad0;
} pc;

bool is_live_score(const uint s) {
    return s != 0xFF800000u && (s & 0x7FFFFFFFu) <= 0x7F800000u;
}

void main() {
    const uint row = gl_WorkGroupID.y;
    if (row >= pc.n_rows) return;
    const uint slot = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;
    if (slot >= pc.k_sel) return;

    const uint blk_eff   = max(pc.n_blk, 1u);
    const uint pool_part = pc.n_top * blk_eff;
    int cell = -1;

    if (slot < pool_part) {
        const uint p_i = slot / blk_eff;
        const uint m_i = slot - p_i * blk_eff;
        const int p = ConstBufI32(pc.k_va).v[row * pc.n_top + p_i];
        if (p >= 0 && uint(p) < pc.n_pick) {
            bool live = true;
            if (pc.has_score != 0u) {
                live = is_live_score(ConstBufU32(pc.s_va).v[row * pc.n_pick + uint(p)]);
            }
            if (live) {
                const int c = (pc.n_blk == 0u) ? p : ConstBufI32(pc.b_va).v[uint(p) * pc.n_blk + m_i];
                if (c >= 0 && uint(c) < pc.n_kv) {
                    cell = c;
                }
            }
        }
    } else if (pc.e_va != 0ul) {
        const uint t_i = slot - pool_part;
        if (t_i < pc.n_extra) {
            const int c = ConstBufI32(pc.e_va).v[row * pc.n_extra + t_i];
            if (c >= 0 && uint(c) < pc.n_kv) {
                cell = c;
            }
        }
    }

    const uint dst_idx = row * pc.d_nb1 + slot;
    if (pc.out_u16 != 0u) {
        BufU16W(pc.d_va).v[dst_idx] = (cell >= 0) ? uint16_t(cell) : uint16_t(0xFFFFu);
    } else {
        BufI32W(pc.d_va).v[dst_idx] = cell;
    }
}
)GLSL";

struct qsa_index_select_push {
    uint64_t k_va, s_va, b_va, e_va, d_va;
    uint32_t n_kv, n_top, n_pick, n_blk, n_extra;
    uint32_t k_sel, n_rows, has_score, out_u16, d_nb1, pad0;
};
static_assert(sizeof(qsa_index_select_push) <= AGX_MAX_PUSH_BYTES, "qsa_index_select_push > 256B");

// ============================================================================
// Vision / General Ops: GGML_OP_IM2COL (1D & 2D, F32/F16 -> F32/F16)
// ============================================================================
static const char * k_glsl_im2col = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly  buffer ConstBufF32 { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly  buffer ConstBufF16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer BufF32W     { float     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) writeonly buffer BufF16W     { float16_t v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     IW, IH, IC, N;
    uint     KW, KH, OW, OH;
    int      s0, s1, p0, p1, d0, d1;
    uint     s_nb_h, s_nb_ic, s_nb_n; // element strides in src1
    uint     col_len;                 // IC * KH * KW
    uint     src_is_f16;
    uint     dst_is_f16;
    uint     gy_stride;               // dispatched grid_y (never read gl_NumWorkGroups on AGX)
} pc;

void main() {
    const uint col = gl_GlobalInvocationID.x;
    const uint in_idx = gl_WorkGroupID.z;
    if (col >= pc.col_len || in_idx >= pc.N) return;

    const uint kh_kw = pc.KH * pc.KW;
    const uint iic   = col / kh_kw;
    const uint rem   = col - iic * kh_kw;
    const uint ikh   = rem / pc.KW;
    const uint ikw   = rem - ikh * pc.KW;

    const uint n_pos = pc.OH * pc.OW;
    const uint64_t src_elem_B = (pc.src_is_f16 != 0u) ? 2ul : 4ul;
    const uint64_t dst_elem_B = (pc.dst_is_f16 != 0u) ? 2ul : 4ul;
    const uint64_t src_chan_va = pc.src_va
        + (uint64_t(in_idx) * uint64_t(pc.s_nb_n) + uint64_t(iic) * uint64_t(pc.s_nb_ic)) * src_elem_B;
    const uint64_t dst_batch_va = pc.dst_va
        + uint64_t(in_idx) * uint64_t(n_pos) * uint64_t(pc.col_len) * dst_elem_B;

    for (uint pos = gl_WorkGroupID.y; pos < n_pos; pos += pc.gy_stride) {
        const uint ioh = pos / pc.OW;
        const uint iow = pos - ioh * pc.OW;
        const int  iiw = int(iow) * pc.s0 + int(ikw) * pc.d0 - pc.p0;
        const int  iih = int(ioh) * pc.s1 + int(ikh) * pc.d1 - pc.p1;

        float val = 0.0;
        if (iih >= 0 && iih < int(pc.IH) && iiw >= 0 && iiw < int(pc.IW)) {
            const uint off = uint(iih) * pc.s_nb_h + uint(iiw);
            if (pc.src_is_f16 != 0u) {
                val = float(ConstBufF16(src_chan_va).v[off]);
            } else {
                val = ConstBufF32(src_chan_va).v[off];
            }
        }

        const uint64_t dst_row_va = dst_batch_va + uint64_t(pos) * uint64_t(pc.col_len) * dst_elem_B;
        if (pc.dst_is_f16 != 0u) {
            BufF16W(dst_row_va).v[col] = float16_t(val);
        } else {
            BufF32W(dst_row_va).v[col] = val;
        }
    }
}
)GLSL";

struct im2col_push {
    uint64_t src_va, dst_va;
    uint32_t IW, IH, IC, N;
    uint32_t KW, KH, OW, OH;
    int32_t  s0, s1, p0, p1, d0, d1;
    uint32_t s_nb_h, s_nb_ic, s_nb_n;
    uint32_t col_len;
    uint32_t src_is_f16, dst_is_f16;
    uint32_t gy_stride;
};
static_assert(sizeof(im2col_push) <= AGX_MAX_PUSH_BYTES, "im2col_push > 256B");

// ============================================================================
// Vision / General Ops: GGML_OP_UPSCALE / ggml_interpolate (F32, strided src)
// Supports NEAREST, BILINEAR (+ ALIGN_CORNERS, + ANTIALIAS), and BICUBIC.
// ============================================================================
static const char * k_glsl_upscale = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly  buffer ConstBufF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer BufF32W     { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint     s_ne0, s_ne1, s_ne2, s_ne3;
    uint     d_ne0, d_ne1, d_ne2, d_ne3;
    uint     s_nb0, s_nb1, s_nb2, s_nb3; // float strides
    uint     d_nb0, d_nb1, d_nb2, d_nb3; // float strides
    float    sf0, sf1, sf2, sf3;
    float    pixel_offset;
    uint     mode_flags;                 // low 8 bits = mode (0=NEAREST,1=BILINEAR,2=BICUBIC), bit9=ANTIALIAS
    uint     gx_stride;                  // dispatched grid_x * 256
    uint     gy_stride;                  // dispatched grid_y
} pc;

float read_src(int x, int y, uint z, uint w) {
    const uint cx = uint(clamp(x, 0, int(pc.s_ne0) - 1));
    const uint cy = uint(clamp(y, 0, int(pc.s_ne1) - 1));
    const uint64_t byte_off = (uint64_t(cx) * uint64_t(pc.s_nb0)
                             + uint64_t(cy) * uint64_t(pc.s_nb1)
                             + uint64_t(z)  * uint64_t(pc.s_nb2)
                             + uint64_t(w)  * uint64_t(pc.s_nb3)) * 4ul;
    return ConstBufF32(pc.src_va + byte_off).v[0];
}

float bicubic_w1(float x) {
    const float a = -0.75;
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
}

float bicubic_w2(float x) {
    const float a = -0.75;
    return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
}

float bicubic_eval(float p0, float p1, float p2, float p3, float x) {
    return p0 * bicubic_w2(x + 1.0)
         + p1 * bicubic_w1(x)
         + p2 * bicubic_w1(1.0 - x)
         + p3 * bicubic_w2(2.0 - x);
}

void main() {
    const uint i3 = gl_WorkGroupID.z;
    if (i3 >= pc.d_ne3) return;
    const uint i03 = min(uint(float(i3) / pc.sf3), pc.s_ne3 - 1u);
    const uint mode = pc.mode_flags & 0xFFu;
    const bool antialias = (pc.mode_flags & 0x200u) != 0u;
    const uint plane = pc.d_ne0 * pc.d_ne1;

    for (uint i2 = gl_WorkGroupID.y; i2 < pc.d_ne2; i2 += pc.gy_stride) {
        const uint i02 = min(uint(float(i2) / pc.sf2), pc.s_ne2 - 1u);
        for (uint p = gl_GlobalInvocationID.x; p < plane; p += pc.gx_stride) {
            const uint i1 = p / pc.d_ne0;
            const uint i0 = p - i1 * pc.d_ne0;
            float val = 0.0;

            if (mode == 0u) {
                // NEAREST
                const int i00 = int(float(i0) / pc.sf0);
                const int i01 = int(float(i1) / pc.sf1);
                val = read_src(i00, i01, i02, i03);
            } else if (mode == 1u && antialias) {
                // BILINEAR + ANTIALIAS
                const float support1  = max(1.0, 1.0 / pc.sf1);
                const float invscale1 = 1.0 / support1;
                const float support0  = max(1.0, 1.0 / pc.sf0);
                const float invscale0 = 1.0 / support0;
                const float y = (float(i1) + pc.pixel_offset) / pc.sf1;
                const float x = (float(i0) + pc.pixel_offset) / pc.sf0;
                const int x_min = max(int(x - support0 + pc.pixel_offset), 0);
                const int x_max = min(int(x + support0 + pc.pixel_offset), int(pc.s_ne0));
                const int y_min = max(int(y - support1 + pc.pixel_offset), 0);
                const int y_max = min(int(y + support1 + pc.pixel_offset), int(pc.s_ne1));
                float total_w = 0.0;
                for (int sy = y_min; sy < y_max; ++sy) {
                    const float wy = max(1.0 - abs((float(sy) - y + pc.pixel_offset) * invscale1), 0.0);
                    for (int sx = x_min; sx < x_max; ++sx) {
                        const float wx = max(1.0 - abs((float(sx) - x + pc.pixel_offset) * invscale0), 0.0);
                        const float w = wx * wy;
                        if (w > 0.0) {
                            val += read_src(sx, sy, i02, i03) * w;
                            total_w += w;
                        }
                    }
                }
                if (total_w > 0.0) val /= total_w;
            } else if (mode == 1u) {
                // BILINEAR
                const float y = (float(i1) + pc.pixel_offset) / pc.sf1 - pc.pixel_offset;
                int y0 = int(floor(y));
                int y1 = y0 + 1;
                y0 = clamp(y0, 0, int(pc.s_ne1) - 1);
                y1 = clamp(y1, 0, int(pc.s_ne1) - 1);
                const float dy = clamp(y - float(y0), 0.0, 1.0);

                const float x = (float(i0) + pc.pixel_offset) / pc.sf0 - pc.pixel_offset;
                int x0 = int(floor(x));
                int x1 = x0 + 1;
                x0 = clamp(x0, 0, int(pc.s_ne0) - 1);
                x1 = clamp(x1, 0, int(pc.s_ne0) - 1);
                const float dx = clamp(x - float(x0), 0.0, 1.0);

                const float a = read_src(x0, y0, i02, i03);
                const float b = read_src(x1, y0, i02, i03);
                const float c = read_src(x0, y1, i02, i03);
                const float d = read_src(x1, y1, i02, i03);
                val = a * (1.0 - dx) * (1.0 - dy)
                    + b * dx * (1.0 - dy)
                    + c * (1.0 - dx) * dy
                    + d * dx * dy;
            } else {
                // BICUBIC
                const float y = (float(i1) + pc.pixel_offset) / pc.sf1 - pc.pixel_offset;
                const int y0 = int(floor(y));
                const float dy = y - float(y0);
                const float x = (float(i0) + pc.pixel_offset) / pc.sf0 - pc.pixel_offset;
                const int x0 = int(floor(x));
                const float dx = x - float(x0);

                const float r0 = bicubic_eval(read_src(x0-1, y0-1, i02, i03), read_src(x0, y0-1, i02, i03), read_src(x0+1, y0-1, i02, i03), read_src(x0+2, y0-1, i02, i03), dx);
                const float r1 = bicubic_eval(read_src(x0-1, y0+0, i02, i03), read_src(x0, y0+0, i02, i03), read_src(x0+1, y0+0, i02, i03), read_src(x0+2, y0+0, i02, i03), dx);
                const float r2 = bicubic_eval(read_src(x0-1, y0+1, i02, i03), read_src(x0, y0+1, i02, i03), read_src(x0+1, y0+1, i02, i03), read_src(x0+2, y0+1, i02, i03), dx);
                const float r3 = bicubic_eval(read_src(x0-1, y0+2, i02, i03), read_src(x0, y0+2, i02, i03), read_src(x0+1, y0+2, i02, i03), read_src(x0+2, y0+2, i02, i03), dx);
                val = bicubic_eval(r0, r1, r2, r3, dy);
            }

            const uint64_t dst_byte_off = (uint64_t(i0) * uint64_t(pc.d_nb0)
                                         + uint64_t(i1) * uint64_t(pc.d_nb1)
                                         + uint64_t(i2) * uint64_t(pc.d_nb2)
                                         + uint64_t(i3) * uint64_t(pc.d_nb3)) * 4ul;
            BufF32W(pc.dst_va + dst_byte_off).v[0] = val;
        }
    }
}
)GLSL";

struct upscale_push {
    uint64_t src_va, dst_va;
    uint32_t s_ne0, s_ne1, s_ne2, s_ne3;
    uint32_t d_ne0, d_ne1, d_ne2, d_ne3;
    uint32_t s_nb0, s_nb1, s_nb2, s_nb3;
    uint32_t d_nb0, d_nb1, d_nb2, d_nb3;
    float    sf0, sf1, sf2, sf3;
    float    pixel_offset;
    uint32_t mode_flags;
    uint32_t gx_stride, gy_stride;
};
static_assert(sizeof(upscale_push) <= AGX_MAX_PUSH_BYTES, "upscale_push > 256B");



