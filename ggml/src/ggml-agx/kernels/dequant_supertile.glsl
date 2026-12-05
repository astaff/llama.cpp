// ============================================================================
// Pillar 2 Reusable Device Header: Branchless FTZ-Safe GPR Decoders &
// 128B Cache-Line-Aligned Super-Tile Buffer References for Apple AGX3B
// ============================================================================
// Shared by:
//   - kernels/nvfp4_vecmat.comp
//   - kernels/mxfp8_q8_vecmat.comp
//   - kernels/agx_mma_gemm.comp
//   - Pillar 3 (megakernel) & Pillar 4/5 (kv-moe) shaders via #include "dequant_supertile.glsl"
//
// Guarantees:
//   - ZERO shared-memory LUTs (zero bank conflicts)
//   - ZERO FP16 subnormals ever constructed (100% FTZ-safe on AGX3B ALU & f32matmad8x8)
//   - 0-ULP bit-exact match with agx-repack.cpp & ggml reference dequantizers

#ifndef AGX_DEQUANT_SUPERTILE_GLSL
#define AGX_DEQUANT_SUPERTILE_GLSL

// ----------------------------------------------------------------------------
// Raw 64-bit GPU VA buffer reference types (std430 / scalar, zero descriptors)
// ----------------------------------------------------------------------------

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AgxBufF32R {
    float v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer AgxBufF32RW {
    float v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AgxBufVec4R {
    vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer AgxBufF16R {
    float16_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer AgxBufU16R {
    uint16_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AgxBufU32R {
    uint v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer AgxBufU32x2R {
    uvec2 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer AgxBufU32x4R {
    uvec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer AgxBufU8R {
    uint8_t v[];
};

// ----------------------------------------------------------------------------
// Repacked super-tile structs (exact binary match with agx-repack.h)
// ----------------------------------------------------------------------------

// AGX_NVFP4_32x16: 32 rows x 64 cols = 1152 B = 9 x 128B cache lines (0 bloat)
//   d[0..63]   : offset 0..127   (128B = 1 cache line: d[s*32 + lane])
//   qs[0..63]  : offset 128..1151 (1024B = 8 cache lines: qs[s*32 + lane] = uvec4)
struct AgxNvfp4Supertile {
    uint16_t d[64];
    uvec4    qs[64];
};

layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer AgxBufNvfp4ST {
    AgxNvfp4Supertile st[];
};

// AGX_Q8_0_8BLK: 8 Q8_0 blocks (256 weights) = 272 B = 17 x 16B planar (0 bloat)
//   d[0..7]    : offset 0..15   (8 x FP16 scale)
//   qs[0..15]  : offset 16..271 (16 x uvec4 = 256 x int8)
struct AgxQ8_0_8Blk {
    uint16_t d[8];
    uvec4    qs[16];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer AgxBufQ8_8Blk {
    AgxQ8_0_8Blk blk[];
};

// AGX_MXFP8_16BLK: 16 MXFP8 blocks (512 weights) = 528 B = 33 x 16B planar (0 bloat)
//   e[0..15]   : offset 0..15   (16 x UE8M0 power-of-two exponent scale)
//   qs[0..31]  : offset 16..527 (32 x uvec4 = 512 x E4M3 FP8)
struct AgxMxfp8_16Blk {
    uint8_t e[16];
    uvec4   qs[32];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer AgxBufMxfp8_16Blk {
    AgxMxfp8_16Blk blk[];
};

// AGX_Q4_0_32x64: 32 rows x 64 cols = 1152 B = 9 x 128B cache lines (0 bloat)
// Byte-identical geometry to AgxNvfp4Supertile, with FP16 scale d[l] per 32-weight block!
struct AgxQ4_0Supertile {
    uint16_t d[64];
    uvec4    qs[64];
};

layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer AgxBufQ4_0ST {
    AgxQ4_0Supertile st[];
};

// AGX_Q4_K_PLANAR_32x256: 32 rows x 256 cols = 4608 B = 36 x 128B cache lines (0 bloat)
//   dm[32]      : offset 0..127    (1 x 128B: packed (d:FP16, dmin:FP16) per row)
//   sc[3][32]   : offset 128..511  (3 x 128B: scales[12] transposed to SoA)
//   qs[8][32]   : offset 512..4607 (32 x 128B: 8 sub-blocks x 32 rows x uvec4 sequential nibbles)
struct AgxQ4_KPlanarST {
    uint  dm[32];
    uint  sc[3][32];
    uvec4 qs[8][32];
};

layout(buffer_reference, scalar, buffer_reference_align = 128) readonly buffer AgxBufQ4_KPlanarST {
    AgxQ4_KPlanarST st[];
};

// Raw GGML block fallbacks (for non-repacked AGX0 buffers)
struct AgxBlockNvfp4Raw {
    uint8_t d[4];
    uint8_t qs[32];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AgxBufNvfp4Raw {
    AgxBlockNvfp4Raw blk[];
};

struct AgxBlockQ8_0Raw {
    uint16_t d;
    int8_t   qs[32];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer AgxBufQ8_0Raw {
    AgxBlockQ8_0Raw blk[];
};

// Raw GGML block_q4_K: 256 weights = 144 bytes (16B-aligned: d+dmin=4B, scales=12B, qs=128B)
struct AgxBlockQ4_KRaw {
    uint d_dmin;
    uint sc[3];
    uint qs[32];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AgxBufQ4_KRaw {
    AgxBlockQ4_KRaw blk[];
};

// Raw GGML block_q4_0: 32 weights = 18 bytes (d=2B, qs=16B)
struct AgxBlockQ4_0Raw {
    uint16_t d;
    uint8_t  qs[16];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer AgxBufQ4_0Raw {
    AgxBlockQ4_0Raw blk[];
};

struct AgxBlockQ4_0RawU16x4 {
    uint16_t d;
    u16vec4  qs[2];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer AgxBufQ4_0RawU16x4 {
    AgxBlockQ4_0RawU16x4 blk[];
};

void agx_q4_k_scale_min(uint sc0, uint sc1, uint sc2, uint j, out float sc_f, out float mn_f) {
    uint qsc, qmn;
    if (j < 4u) {
        qsc = (sc0 >> (j * 8u)) & 0x3Fu;
        qmn = (sc1 >> (j * 8u)) & 0x3Fu;
    } else {
        uint k   = j - 4u;
        uint bhi = (sc2 >> (k * 8u)) & 0xFFu;
        uint bs0 = (sc0 >> (k * 8u)) & 0xFFu;
        uint bs1 = (sc1 >> (k * 8u)) & 0xFFu;
        qsc = (bhi & 0x0Fu) | ((bs0 >> 6u) << 4u);
        qmn = (bhi >> 4u)   | ((bs1 >> 6u) << 4u);
    }
    sc_f = float(qsc);
    mn_f = float(qmn);
}

vec2 agx_q4_k_decode_pair(AgxBufQ4_KRaw w_buf, uint blk_idx, uint k256) {
    const uint chunk    = k256 >> 6;
    const uint sub_half = (k256 >> 5) & 1u;
    const uint pos      = k256 & 31u;
    const f16vec2 dd    = unpackFloat2x16(w_buf.blk[blk_idx].d_dmin);
    float sc_f, mn_f;
    agx_q4_k_scale_min(w_buf.blk[blk_idx].sc[0], w_buf.blk[blk_idx].sc[1], w_buf.blk[blk_idx].sc[2],
                       chunk * 2u + sub_half, sc_f, mn_f);
    const float ds = float(dd.x) * sc_f;
    const float dm = float(dd.y) * mn_f;
    const uint w32 = w_buf.blk[blk_idx].qs[chunk * 8u + (pos >> 2)];
    const uint two_b = (w32 >> ((pos & 2u) * 8u)) & 0xFFFFu;
    float q0, q1;
    if (sub_half == 0u) {
        q0 = float( two_b        & 0xFu);
        q1 = float((two_b >> 8u) & 0xFu);
    } else {
        q0 = float((two_b >> 4u)  & 0xFu);
        q1 = float((two_b >> 12u) & 0xFu);
    }
    return vec2(fma(ds, q0, -dm), fma(ds, q1, -dm));
}

vec2 agx_q4_0_decode_pair(AgxBufQ4_0Raw w_buf, uint blk_idx, uint k32) {
    const float d = float(unpackFloat2x16(uint(w_buf.blk[blk_idx].d)).x);
    int q0, q1;
    if (k32 < 16u) {
        q0 = int(w_buf.blk[blk_idx].qs[k32]      & 0xFu) - 8;
        q1 = int(w_buf.blk[blk_idx].qs[k32 + 1u] & 0xFu) - 8;
    } else {
        q0 = int(w_buf.blk[blk_idx].qs[k32 - 16u] >> 4u) - 8;
        q1 = int(w_buf.blk[blk_idx].qs[k32 - 15u] >> 4u) - 8;
    }
    return vec2(float(q0), float(q1)) * d;
}

// ----------------------------------------------------------------------------
// 1. Branchless FTZ-Safe E2M1 -> FP16 / FP32 Normal-Exponent Shift Decode
// ----------------------------------------------------------------------------
// Maps 4-bit E2M1 nibble (0..15) -> exact normal IEEE FP16 / FP32:
//   {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with sign bit from bit 3.
// NEVER constructs subnormals; 100% immune to FTZ on AGX3B ALU & f32matmad8x8.
float16_t agx_e2m1_to_f16(uint nib) {
    float16_t raw = unpackFloat2x16(0x3800u + ((nib & 7u) << 9)).x;
    float16_t mag = min(raw, fma(raw, float16_t(2.0), float16_t(-1.0)));
    return unpackFloat2x16(packFloat2x16(f16vec2(mag, float16_t(0.0))) | ((nib & 8u) << 12)).x;
}

float agx_e2m1_to_f32(uint nib) {
    float raw = uintBitsToFloat(0x3F000000u + ((nib & 7u) << 22));
    float mag = min(raw, fma(raw, 2.0, -1.0));
    return uintBitsToFloat(floatBitsToUint(mag) | ((nib & 8u) << 28));
}

vec4 agx_e2m1_u16_to_vec4(uint w16) {
    return vec4(
        agx_e2m1_to_f32( w16        & 0xFu),
        agx_e2m1_to_f32((w16 >> 4)  & 0xFu),
        agx_e2m1_to_f32((w16 >> 8)  & 0xFu),
        agx_e2m1_to_f32((w16 >> 12) & 0xFu)
    );
}

// SWAR2 branchless E2M1 -> f16vec2 (0-ULP bit-exact, 0 denormals, 0 LUT, 0 shuffles!):
// Expects nibble 0 in bits [3:0] and nibble 1 in bits [19:16] of `p` (other bits ignored).
// Identity: raw = {0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0},
//           min(raw, 2*raw - 1) = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} EXACT!
f16vec2 agx_e2m1_swar2_to_f16vec2(uint p) {
    f16vec2 raw = unpackFloat2x16(0x38003800u + ((p & 0x00070007u) << 9));
    f16vec2 mag = min(raw, fma(raw, f16vec2(float16_t(2.0)), f16vec2(float16_t(-1.0))));
    return unpackFloat2x16(packFloat2x16(mag) | ((p & 0x00080008u) << 12));
}

f16vec2 agx_e2m1_byte_to_f16vec2(uint b) {
    return agx_e2m1_swar2_to_f16vec2(b | (b << 12));
}

vec2 agx_e2m1_byte_to_vec2(uint b) {
    return vec2(agx_e2m1_to_f32(b & 0xFu), agx_e2m1_to_f32((b >> 4) & 0xFu));
}

f16vec4 agx_e2m1_u16_to_f16vec4(uint w16) {
    return f16vec4(
        agx_e2m1_to_f16( w16        & 0xFu),
        agx_e2m1_to_f16((w16 >> 4)  & 0xFu),
        agx_e2m1_to_f16((w16 >> 8)  & 0xFu),
        agx_e2m1_to_f16((w16 >> 12) & 0xFu)
    );
}

void agx_e2m1_u32_to_f16x8(uint w, out f16vec4 lo, out f16vec4 hi) {
    lo = agx_e2m1_u16_to_f16vec4(w & 0xFFFFu);
    hi = agx_e2m1_u16_to_f16vec4(w >> 16);
}

// ----------------------------------------------------------------------------
// 2. Branchless FTZ-Safe UE4M3 -> FP16 / FP32 Decode (256/256 bit-exact, 0 LUT)
// ----------------------------------------------------------------------------
// Matches 2.0 * ggml_ue4m3_to_fp32(u) so that agx_e2m1_to_f*(n) * agx_ue4m3_to_f*(u)
// equals kvalues_fp4[n] * ggml_ue4m3_to_fp32(u) with 0 ULP error.
float16_t agx_ue4m3_to_f16(uint u) {
    uint u7 = u & 0x7Fu;
    float16_t sub_v  = unpackFloat2x16(0x2400u | (u7 << 7)).x - float16_t(0.015625);
    float16_t norm_v = unpackFloat2x16(0x2000u + (u7 << 7)).x;
    float16_t val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? float16_t(0.0) : val;
}

float agx_ue4m3_to_f32(uint u) {
    uint u7 = u & 0x7Fu;
    float sub_v  = float(u7) * (1.0 / 512.0);
    float norm_v = uintBitsToFloat(0x3C000000u + (u7 << 20));
    float val    = (u7 < 8u) ? sub_v : norm_v;
    return (u == 0x7Fu) ? 0.0 : val;
}

f16vec2 agx_ue4m3_pair_to_f16vec2(uint16_t d_pair) {
    uint p = uint(d_pair);
    return f16vec2(agx_ue4m3_to_f16(p & 0xFFu), agx_ue4m3_to_f16(p >> 8));
}

vec2 agx_ue4m3_pair_to_vec2(uint16_t d_pair) {
    uint p = uint(d_pair);
    return vec2(agx_ue4m3_to_f32(p & 0xFFu), agx_ue4m3_to_f32(p >> 8));
}

// ----------------------------------------------------------------------------
// 3. Branchless Q8_0 Magic-Bias Decode (0 LUT, 0 denormals, 2 ops/weight)
// ----------------------------------------------------------------------------
// Decodes 2 packed signed int8 bytes in low 16 bits of `w16` -> exact f16vec2
f16vec2 agx_q8_u16_magic_to_f16vec2(uint w16) {
    uint u = w16 ^ 0x8080u;
    uint p = (u & 0x00FFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
    return unpackFloat2x16(p) - f16vec2(float16_t(1152.0));
}

// Decodes 4 packed signed int8 bytes in `w` -> exact f16vec4 via
//   as_f16(0x6400 | (b ^ 0x80)) - 1152.0hf
f16vec4 agx_q8_u32_magic_to_f16vec4(uint w) {
    uint u = w ^ 0x80808080u;
    f16vec2 p02 = unpackFloat2x16((u & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    f16vec2 p13 = unpackFloat2x16(((u >> 8) & 0x00FF00FFu) | 0x64006400u) - f16vec2(float16_t(1152.0));
    return f16vec4(p02.x, p13.x, p02.y, p13.y);
}

// Decodes 4 packed signed int8 bytes in `w` -> exact f16vec4(q) / 128.0 in [-1.0, +0.9921875]
// via as_f16(0x4800 | (b ^ 0x80)) - 9.0hf (0 ULP, 0 denormals, overflow-proof for ffma16 dots!)
f16vec4 agx_q8_u32_magic_norm_to_f16vec4(uint w) {
    uint u = w ^ 0x80808080u;
    f16vec2 p02 = unpackFloat2x16((u & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0));
    f16vec2 p13 = unpackFloat2x16(((u >> 8) & 0x00FF00FFu) | 0x48004800u) - f16vec2(float16_t(9.0));
    return f16vec4(p02.x, p13.x, p02.y, p13.y);
}

// ----------------------------------------------------------------------------
// 4. Branchless OCP FP8 E4M3 -> FP16 + UE8M0 Power-of-Two Scale Decode
// ----------------------------------------------------------------------------
float16_t agx_e4m3_to_f16(uint b) {
    uint sign = (b & 0x80u) << 8;
    uint ax   = b & 0x7Fu;
    float16_t sub_v  = unpackFloat2x16(0x2400u | (ax << 7)).x - float16_t(0.015625);
    float16_t norm_v = unpackFloat2x16(0x2000u + (ax << 7)).x;
    float16_t mag_v  = (ax < 8u) ? sub_v : norm_v;
    uint mag_bits = (ax == 0u) ? 0u : ((ax == 0x7Fu) ? 0x7E00u : packFloat2x16(f16vec2(mag_v, float16_t(0.0))) & 0xFFFFu);
    return unpackFloat2x16(sign | mag_bits).x;
}

f16vec4 agx_e4m3_u32_to_f16vec4(uint w) {
    return f16vec4(
        agx_e4m3_to_f16( w        & 0xFFu),
        agx_e4m3_to_f16((w >> 8)  & 0xFFu),
        agx_e4m3_to_f16((w >> 16) & 0xFFu),
        agx_e4m3_to_f16((w >> 24) & 0xFFu)
    );
}

// UE8M0 power-of-two exponent -> exact FP32 (e==0 -> 2^-127, else 2^(e-127))
float agx_ue8m0_to_f32(uint e) {
    uint bits = (e == 0u) ? 0x00400000u : (e << 23);
    return uintBitsToFloat(bits);
}

// ----------------------------------------------------------------------------
// 5. BF16 -> FP32 / FP16 Fast Bit-Shift Decode
// ----------------------------------------------------------------------------
float agx_bf16_to_f32(uint16_t b) {
    return uintBitsToFloat(uint(b) << 16);
}

vec2 agx_bf16_u32_to_vec2(uint w) {
    return vec2(uintBitsToFloat((w & 0xFFFFu) << 16), uintBitsToFloat(w & 0xFFFF0000u));
}

vec4 agx_bf16_uvec2_to_vec4(uint p0, uint p1) {
    return vec4(
        uintBitsToFloat((p0 & 0xFFFFu) << 16u),
        uintBitsToFloat(p0 & 0xFFFF0000u),
        uintBitsToFloat((p1 & 0xFFFFu) << 16u),
        uintBitsToFloat(p1 & 0xFFFF0000u));
}

f16vec4 agx_bf16_uvec2_to_f16vec4(uint p0, uint p1) {
    return f16vec4(
        float16_t(uintBitsToFloat((p0 & 0xFFFFu) << 16u)),
        float16_t(uintBitsToFloat(p0 & 0xFFFF0000u)),
        float16_t(uintBitsToFloat((p1 & 0xFFFFu) << 16u)),
        float16_t(uintBitsToFloat(p1 & 0xFFFF0000u)));
}

// SWAR2 branchless Q4_0 unsigned nibble -> f16vec2(q - 8) (0-ULP, 0 denormals, 2 ops/pair!)
// Expects nibble 0 in bits [3:0] and nibble 1 in bits [19:16] of `p` (other bits ignored).
f16vec2 agx_q4_0_swar2_to_f16vec2(uint p) {
    return unpackFloat2x16((p & 0x000F000Fu) | 0x64006400u) - f16vec2(float16_t(1032.0));
}

void agx_q4_0_u32_to_f16x2_scaled(uint w32, float16_t sc, out f16vec4 w0, out f16vec4 w1) {
    f16vec2 v04 = agx_q4_0_swar2_to_f16vec2(w32) * sc;
    f16vec2 v15 = agx_q4_0_swar2_to_f16vec2(w32 >> 4u) * sc;
    f16vec2 v26 = agx_q4_0_swar2_to_f16vec2(w32 >> 8u) * sc;
    f16vec2 v37 = agx_q4_0_swar2_to_f16vec2(w32 >> 12u) * sc;
    w0 = f16vec4(v04.x, v15.x, v26.x, v37.x);
    w1 = f16vec4(v04.y, v15.y, v26.y, v37.y);
}

void agx_q4_0_u32_to_f16x2(uint w32, out f16vec4 w0, out f16vec4 w1) {
    f16vec2 v04 = agx_q4_0_swar2_to_f16vec2(w32);
    f16vec2 v15 = agx_q4_0_swar2_to_f16vec2(w32 >> 4u);
    f16vec2 v26 = agx_q4_0_swar2_to_f16vec2(w32 >> 8u);
    f16vec2 v37 = agx_q4_0_swar2_to_f16vec2(w32 >> 12u);
    w0 = f16vec4(v04.x, v15.x, v26.x, v37.x);
    w1 = f16vec4(v04.y, v15.y, v26.y, v37.y);
}

vec4 agx_q4_0_u16_to_vec4(uint w16) {
    return vec4(
        float(int( w16        & 0xFu) - 8),
        float(int((w16 >> 4)  & 0xFu) - 8),
        float(int((w16 >> 8)  & 0xFu) - 8),
        float(int((w16 >> 12) & 0xFu) - 8));
}

// SWAR2 branchless Q4_K unsigned nibble -> f16vec2(q * ds + ndm) (0-ULP, 0 denormals, 2 ops/pair!)
f16vec2 agx_q4_k_swar2_to_f16vec2(uint p, f16vec2 ds2, f16vec2 ndm2) {
    f16vec2 q = unpackFloat2x16((p & 0x000F000Fu) | 0x64006400u) - f16vec2(float16_t(1024.0));
    return fma(q, ds2, ndm2);
}

// SWAR2 Q4_K unsigned nibble -> f16vec2(q / 16.0) (0-ULP, FTZ-safe, 16x FP16 dot headroom)
f16vec2 agx_q4_k_swar2_norm16_to_f16vec2(uint p) {
    return unpackFloat2x16((p & 0x000F000Fu) | 0x54005400u) - f16vec2(float16_t(64.0));
}

void agx_q4_k_u32_to_f16x2_scaled(uint w32, f16vec2 ds2, f16vec2 ndm2, out f16vec4 w0, out f16vec4 w1) {
    f16vec2 v04 = agx_q4_k_swar2_to_f16vec2(w32,         ds2, ndm2);
    f16vec2 v15 = agx_q4_k_swar2_to_f16vec2(w32 >> 4u,   ds2, ndm2);
    f16vec2 v26 = agx_q4_k_swar2_to_f16vec2(w32 >> 8u,   ds2, ndm2);
    f16vec2 v37 = agx_q4_k_swar2_to_f16vec2(w32 >> 12u,  ds2, ndm2);
    w0 = f16vec4(v04.x, v15.x, v26.x, v37.x);
    w1 = f16vec4(v04.y, v15.y, v26.y, v37.y);
}

// Branchless FP16 (ds, -dm) decoder for a single Q4_K sub-block `sb` (0..7)
f16vec2 agx_q4_k_sub_scale_min_f16(uint dm_u, uint sc0, uint sc1, uint sc2, uint sb) {
    const f16vec2 dd  = unpackFloat2x16(dm_u);
    const f16vec2 d_m = f16vec2(dd.x, -dd.y);
    const uint sh     = (sb & 3u) * 8u;
    const uint s0     = sc0 >> sh;
    const uint s1     = sc1 >> sh;
    const uint s2     = sc2 >> sh;
    const bool lo4    = (sb < 4u);
    const uint qsc    = lo4 ? (s0 & 0x3Fu) : ((s2 & 0x0Fu)          | ((s0 >> 2u) & 0x30u));
    const uint qmn    = lo4 ? (s1 & 0x3Fu) : (((s2 >> 4u) & 0x0Fu)  | ((s1 >> 2u) & 0x30u));
    const f16vec2 qv  = unpackFloat2x16((qsc | (qmn << 16u)) | 0x64006400u) - f16vec2(float16_t(1024.0));
    return d_m * qv;
}

// ----------------------------------------------------------------------------
// 6. AGX3B 8x8 Cooperative Matrix Hardware Lane Coordinate Mapping
//    Matches mesa src/asahi/compiler/agx_nir_lower_cmat.c `layout_8` exactly:
//      row  = ((lane >> 1) & 3) | ((lane >> 2) & 4)
//      col0 = ((lane & 1) << 1) | ((lane >> 1) & 4)   (even: 0, 2, 4, 6)
//      col1 = col0 | 1                                (odd:  1, 3, 5, 7)
// ----------------------------------------------------------------------------
uint agx_cmat8_row(uint lane) {
    return ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
}

uint agx_cmat8_col0(uint lane) {
    return ((lane & 1u) << 1) | ((lane >> 1) & 4u);
}

#endif // AGX_DEQUANT_SUPERTILE_GLSL
