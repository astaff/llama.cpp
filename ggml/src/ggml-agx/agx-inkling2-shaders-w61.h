#pragma once

// ============================================================================
// Wave 61 Lane A (Iter 2): Load-Time 32x256 Tile Repack of Q8_0 W_attn_in +
// Direct-Register ZERO-SRAM-K-Loop AGX3B f32matmad8x8 Kernel (<= 48 GPR32, 32 ActSG)
// ============================================================================
//
// Layout per (tile_32, chunk_256) = 8,704 B = 68 x 128B cache lines (0 B bloat):
//   [0 .. 511]    : uint16_t d[8][32]        (512 B = 4 cache lines; sg_id x 32 rows)
//   [512 .. 8703] : uvec2    qs[8][4][8][4]  (8192 B = 64 cache lines; sg_id x qtr x fm x fn2)
// Total per 32-row tile across K=2304 (9 chunks): 9 * 8,704 = 78,336 B = 612 x 128B cache lines.
//
// Improvements over Iter 1 (16x256):
//   - 32 rows/WG (acc0..acc3): 2x reuse of bx0/bx1 X loads, 2x fewer WGs (~280 WGs = 56 SGs/core)
//   - Overlapped weight prefetch (issue next q/sc before computing current 4x f32matmad8x8)
//   - 2-phase reuse of 4 KB sh_red[8][16][8] (preserves 32 ActSG max occupancy)
//   - Tail kernel dispatched FIRST with AGX_BARRIER_NONE so 3..11 tail WGs overlap 100% with MMA!

#include <cstdint>
#include <cstdlib>

struct agx_bo;
struct agx_kernel;
struct agx_inkling2_engine;

static constexpr uint32_t AGX_W61_ATTNIN_CHUNK_B = 8704u;   // 68 x 128B cache lines (32 rows x 256 cols)
static constexpr uint32_t AGX_W61_ATTNIN_TILE_B  = 78336u;  // 9 chunks * 8704B = 612 x 128B

// Env gate: GGML_AGX_W61_ATTNIN_MMA (default 1 = ON for M=2..8; 0 = OFF; 2 = ON for M=1..8; 4 = ON for M=4..8)
static inline uint32_t agx_w61_attnin_mma_mode() {
    static const uint32_t mode = []() -> uint32_t {
        const char * e = std::getenv("GGML_AGX_W61_ATTNIN_MMA");
        if (!e || !*e) return 1u;
        return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }();
    return mode;
}

struct agx_w61_attnin_layer_tile {
    uint64_t gpu_va      = 0;
    uint32_t n_tiles_q   = 0;
    uint32_t n_tiles_k   = 0;
    uint32_t n_tiles_v   = 0;
    uint32_t total_tiles = 0;
    bool     valid       = false;
};

struct agx_w61_attnin_state {
    agx_bo *                  tile_bo              = nullptr;
    agx_w61_attnin_layer_tile layers[24]           = {};
    const agx_kernel *        k_w61_attnin_mma_f16 = nullptr;
    const agx_kernel *        k_w61_attnin_tail    = nullptr;
    bool                      compiled             = false;
};

struct agx_w61_attnin_mma_push {
    uint64_t w_tile_va;
    uint64_t x_q_f16_va;
    uint64_t x_k_f16_va;
    uint64_t x_v_f16_va;
    uint64_t qkv_buf_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint32_t q_prefix_rows;
    uint32_t wk_rows;
    uint32_t wv_rows;
    uint32_t n_tiles_q;
    uint32_t n_tiles_k;
    uint32_t total_tiles;
    uint32_t M;
    uint32_t pad0;
};
static_assert(sizeof(agx_w61_attnin_mma_push) == 88u, "agx_w61_attnin_mma_push ABI");

struct agx_w61_attnin_tail_push {
    uint64_t x_q_va;
    uint64_t x_k_va;
    uint64_t x_v_va;
    uint64_t sink_proj_va;
    uint64_t sinks_va;
    uint64_t k_conv_proj_va;
    uint64_t v_conv_proj_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint32_t sink_wtype;
    uint32_t sink_row_B;
    uint32_t dyn_k_wtype;
    uint32_t dyn_k_row_B;
    uint32_t dyn_v_wtype;
    uint32_t dyn_v_row_B;
    uint32_t n_tokens;
    uint32_t pad0;
};
static_assert(sizeof(agx_w61_attnin_tail_push) == 104u, "agx_w61_attnin_tail_push ABI");

// Lifecycle & state accessors (implemented in agx-inkling2-discover.cpp)
agx_w61_attnin_state * agx_w61_attnin_get_state(const agx_inkling2_engine * eng);
void agx_w61_attnin_build_model(agx_inkling2_engine * eng);
void agx_w61_attnin_free_model(agx_inkling2_engine * eng);
void agx_w61_attnin_destroy_engine(agx_inkling2_engine * eng);

// ============================================================================
// Wave 61 Iter 2 Main Kernel: 256T 8-SG Split-K 32-Row/WG Direct-Reg f32matmad8x8
//   - Grid: (total_tiles, 1, 1) (~280 WGs = 56 SGs/core), Local: (256, 1, 1)
//   - 100% coalesced 32-lane loads (2x 128B cache lines per uvec2, 16B per u16)
//   - Overlapped weight prefetch (next q/sc in flight during current 4x MMA)
//   - ZERO SRAM/barriers in K-loop, 4 KB epilogue-only sh_red reused in 2 phases
//   - <= 48 GPR32 (32 ActSG), ZERO local arrays
// ============================================================================
[[maybe_unused]] static const char * k_agx_w61_q8_attnin_m28_mma_f16_glsl = R"GLSL(
#version 450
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

layout(push_constant, scalar) uniform PushArgs {
    uint64_t w_tile_va;
    uint64_t x_q_f16_va;
    uint64_t x_k_f16_va;
    uint64_t x_v_f16_va;
    uint64_t qkv_buf_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint     q_prefix_rows;
    uint     wk_rows;
    uint     wv_rows;
    uint     n_tiles_q;
    uint     n_tiles_k;
    uint     total_tiles;
    uint     M;
    uint     pad0;
} pc;

shared float sh_red[8][16][8]; // 4,096 B epilogue-only Split-K reduction (reused in 2 phases)

void w61_q8_mma8_tile(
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

void w61_reduce_and_store16(BufF32W yb, uint base_row, uint seg_rows, uint fm, uint fn, uint M) {
    const uint r0_raw = base_row + fm;
    const uint r1_raw = r0_raw + 8u;
    if (fn < M) {
        const float s0 = sh_red[0][fm     ][fn] + sh_red[1][fm     ][fn] + sh_red[2][fm     ][fn] + sh_red[3][fm     ][fn]
                       + sh_red[4][fm     ][fn] + sh_red[5][fm     ][fn] + sh_red[6][fm     ][fn] + sh_red[7][fm     ][fn];
        const float s1 = sh_red[0][fm + 8u][fn] + sh_red[1][fm + 8u][fn] + sh_red[2][fm + 8u][fn] + sh_red[3][fm + 8u][fn]
                       + sh_red[4][fm + 8u][fn] + sh_red[5][fm + 8u][fn] + sh_red[6][fm + 8u][fn] + sh_red[7][fm + 8u][fn];
        if (r0_raw < seg_rows) yb.v[fn * seg_rows + r0_raw] = s0;
        if (r1_raw < seg_rows) yb.v[fn * seg_rows + r1_raw] = s1;
    }
    if (fn + 1u < M) {
        const float s0 = sh_red[0][fm     ][fn + 1u] + sh_red[1][fm     ][fn + 1u] + sh_red[2][fm     ][fn + 1u] + sh_red[3][fm     ][fn + 1u]
                       + sh_red[4][fm     ][fn + 1u] + sh_red[5][fm     ][fn + 1u] + sh_red[6][fm     ][fn + 1u] + sh_red[7][fm     ][fn + 1u];
        const float s1 = sh_red[0][fm + 8u][fn + 1u] + sh_red[1][fm + 8u][fn + 1u] + sh_red[2][fm + 8u][fn + 1u] + sh_red[3][fm + 8u][fn + 1u]
                       + sh_red[4][fm + 8u][fn + 1u] + sh_red[5][fm + 8u][fn + 1u] + sh_red[6][fm + 8u][fn + 1u] + sh_red[7][fm + 8u][fn + 1u];
        if (r0_raw < seg_rows) yb.v[(fn + 1u) * seg_rows + r0_raw] = s0;
        if (r1_raw < seg_rows) yb.v[(fn + 1u) * seg_rows + r1_raw] = s1;
    }
}

void main() {
    const uint tile_idx = gl_WorkGroupID.x;
    if (tile_idx >= pc.total_tiles) return;

    const uint lane  = gl_SubgroupInvocationID;
    const uint sg_id = gl_SubgroupID;

    const uint fm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint fn  = ((lane & 1u) << 1u) | ((lane >> 1u) & 4u);
    const uint fn2 = fn >> 1u;
    const bool odd = ((fm & 1u) != 0u);

    uint64_t x_va = pc.x_q_f16_va;
    if (tile_idx >= pc.n_tiles_q) {
        x_va = (tile_idx < pc.n_tiles_q + pc.n_tiles_k) ? pc.x_k_f16_va : pc.x_v_f16_va;
    }

    const uint64_t tile_base = pc.w_tile_va + uint64_t(tile_idx) * 78336ul;
    uint64_t d0_va  = tile_base + uint64_t(sg_id * 64u + fm * 2u);
    uint64_t qs0_va = tile_base + 512ul + uint64_t(sg_id * 1024u + fm * 32u + fn2 * 8u);

    const uint m_max = max(pc.M, 1u) - 1u;
    BufU4R x_buf8    = BufU4R(x_va);
    uint   x0_idx    = min(fn,      m_max) * 288u + sg_id * 4u + (fm >> 1u);
    uint   x1_idx    = min(fn + 1u, m_max) * 288u + sg_id * 4u + (fm >> 1u);

    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc0 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc1 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc2 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator> acc3 =
        coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>(0.0);

    [[dont_unroll]] for (uint c = 0u; c < 9u; ++c) {
        // Issue X + first 2 weight subtiles together to maximize MLP
        const uvec4    bx0 = x_buf8.v[x0_idx];
        const uvec4    bx1 = x_buf8.v[x1_idx];
        const uint16_t d0  = BufU16R(d0_va).v[0];
        const uvec2    q0  = BufU2R(qs0_va).v[0];
        const uint16_t d1  = BufU16R(d0_va + 16ul).v[0];
        const uvec2    q1  = BufU2R(qs0_va + 256ul).v[0];

        const f16vec2 p0  = unpackFloat2x16(odd ? bx0.y : bx0.x);
        const f16vec2 p1  = unpackFloat2x16(odd ? bx0.w : bx0.z);
        const f16vec2 rx0 = unpackFloat2x16(odd ? bx1.y : bx1.x);
        const f16vec2 rx1 = unpackFloat2x16(odd ? bx1.w : bx1.z);

        const float16_t sc0 = unpackFloat2x16(uint(d0)).x * float16_t(128.0);
        w61_q8_mma8_tile(q0, sc0, p0, p1, rx0, rx1, acc0);

        // Overlap subtile 2 load with subtile 1 MMA
        const uint16_t d2  = BufU16R(d0_va + 32ul).v[0];
        const uvec2    q2  = BufU2R(qs0_va + 512ul).v[0];
        const float16_t sc1 = unpackFloat2x16(uint(d1)).x * float16_t(128.0);
        w61_q8_mma8_tile(q1, sc1, p0, p1, rx0, rx1, acc1);

        // Overlap subtile 3 load with subtile 2 MMA
        const uint16_t d3  = BufU16R(d0_va + 48ul).v[0];
        const uvec2    q3  = BufU2R(qs0_va + 768ul).v[0];
        const float16_t sc2 = unpackFloat2x16(uint(d2)).x * float16_t(128.0);
        w61_q8_mma8_tile(q2, sc2, p0, p1, rx0, rx1, acc2);

        const float16_t sc3 = unpackFloat2x16(uint(d3)).x * float16_t(128.0);
        w61_q8_mma8_tile(q3, sc3, p0, p1, rx0, rx1, acc3);

        d0_va  += 8704ul;
        qs0_va += 8704ul;
        x0_idx += 32u;
        x1_idx += 32u;
    }

    // Recompute segment metadata only in epilogue (zero live GPRs across K-loop)
    uint64_t y_va;
    uint     seg_rows;
    uint     seg_tile;
    if (tile_idx < pc.n_tiles_q) {
        y_va     = pc.qkv_buf_va;
        seg_rows = pc.q_prefix_rows;
        seg_tile = tile_idx;
    } else if (tile_idx < pc.n_tiles_q + pc.n_tiles_k) {
        y_va     = pc.k_raw_va;
        seg_rows = pc.wk_rows;
        seg_tile = tile_idx - pc.n_tiles_q;
    } else {
        y_va     = pc.v_raw_va;
        seg_rows = pc.wv_rows;
        seg_tile = tile_idx - (pc.n_tiles_q + pc.n_tiles_k);
    }
    BufF32W yb = BufF32W(y_va);

    // Phase 1: rows +0..+15
    sh_red[sg_id][fm     ][fn     ] = acc0[0];
    sh_red[sg_id][fm     ][fn + 1u] = acc0[1];
    sh_red[sg_id][fm + 8u][fn     ] = acc1[0];
    sh_red[sg_id][fm + 8u][fn + 1u] = acc1[1];
    barrier();
    if (sg_id == 0u) {
        w61_reduce_and_store16(yb, seg_tile * 32u, seg_rows, fm, fn, pc.M);
    }
    barrier();

    // Phase 2: rows +16..+31
    sh_red[sg_id][fm     ][fn     ] = acc2[0];
    sh_red[sg_id][fm     ][fn + 1u] = acc2[1];
    sh_red[sg_id][fm + 8u][fn     ] = acc3[0];
    sh_red[sg_id][fm + 8u][fn + 1u] = acc3[1];
    barrier();
    if (sg_id == 0u) {
        w61_reduce_and_store16(yb, seg_tile * 32u + 16u, seg_rows, fm, fn, pc.M);
    }
}
)GLSL";

// ============================================================================
// Wave 61 Tail Kernel: Concurrent 128T BF16/F16/F32 attn_sink_proj (24) + k/v_conv_proj (64)
//   - Dispatched FIRST with AGX_BARRIER_NONE before main MMA kernel so 3..11 tail WGs
//     launch immediately and overlap 100% with the ~280 MMA WGs!
//   - Scalar a0..a7 accumulators, ZERO local arrays, 0 B SRAM, 0-ULP bit-exact with Wave 52 tail
// ============================================================================
[[maybe_unused]] static const char * k_agx_w61_attnin_tail_m18_glsl = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer BufVec4R { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer BufU2R   { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W  { float v[]; };

layout(push_constant, scalar) uniform PushArgs {
    uint64_t x_q_va;
    uint64_t x_k_va;
    uint64_t x_v_va;
    uint64_t sink_proj_va;
    uint64_t sinks_va;
    uint64_t k_conv_proj_va;
    uint64_t v_conv_proj_va;
    uint64_t k_dyn_va;
    uint64_t v_dyn_va;
    uint     sink_wtype;
    uint     sink_row_B;
    uint     dyn_k_wtype;
    uint     dyn_k_row_B;
    uint     dyn_v_wtype;
    uint     dyn_v_row_B;
    uint     n_tokens;
    uint     pad0;
} pc;

void main() {
    const uint lane   = gl_SubgroupInvocationID;
    const uint sg_id  = gl_SubgroupID;
    const uint tail   = (gl_WorkGroupID.x * 4u + sg_id) * 2u + (lane >> 4u);
    const uint lane16 = lane & 15u;
    const uint n_tok  = max(pc.n_tokens, 1u);
    const uint m_max  = n_tok - 1u;

    const uint n_sinks = (pc.sink_proj_va != 0ul) ? 24u : 0u;
    uint64_t t_w_va = 0ul, t_x_va = 0ul, t_o_va = 0ul;
    uint t_wt = 0u, t_row = 0u, t_str = 0u;
    if (tail < n_sinks) {
        t_w_va = pc.sink_proj_va + uint64_t(tail) * uint64_t(pc.sink_row_B);
        t_wt   = pc.sink_wtype;
        t_x_va = pc.x_q_va;
        t_o_va = pc.sinks_va;
        t_row  = tail;
        t_str  = 24u;
    } else {
        const uint d_idx = tail - n_sinks;
        if (pc.k_conv_proj_va == 0ul || d_idx >= 64u) return;
        if (d_idx < 32u) {
            t_w_va = pc.k_conv_proj_va + uint64_t(d_idx) * uint64_t(pc.dyn_k_row_B);
            t_wt   = pc.dyn_k_wtype;
            t_x_va = pc.x_k_va;
            t_o_va = pc.k_dyn_va;
            t_row  = d_idx;
            t_str  = 32u;
        } else {
            const uint vr = d_idx - 32u;
            t_w_va = pc.v_conv_proj_va + uint64_t(vr) * uint64_t(pc.dyn_v_row_B);
            t_wt   = pc.dyn_v_wtype;
            t_x_va = pc.x_v_va;
            t_o_va = pc.v_dyn_va;
            t_row  = vr;
            t_str  = 32u;
        }
    }

    const uint K4 = 576u; // 2304 / 4
    BufVec4R xb = BufVec4R(t_x_va);
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;

    [[dont_unroll]] for (uint i4 = lane16; i4 < K4; i4 += 16u) {
        vec4 w;
        if (t_wt == 2u) {
            uvec2 p = BufU2R(t_w_va).v[i4];
            w = vec4(
                uintBitsToFloat((p.x & 0xFFFFu) << 16u),
                uintBitsToFloat(p.x & 0xFFFF0000u),
                uintBitsToFloat((p.y & 0xFFFFu) << 16u),
                uintBitsToFloat(p.y & 0xFFFF0000u));
        } else if (t_wt == 0u) {
            w = BufVec4R(t_w_va).v[i4];
        } else {
            uvec2 p = BufU2R(t_w_va).v[i4];
            w = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
        }
        a0 += dot(w, xb.v[i4]);
        a1 += dot(w, xb.v[min(1u, m_max) * K4 + i4]);
        a2 += dot(w, xb.v[min(2u, m_max) * K4 + i4]);
        a3 += dot(w, xb.v[min(3u, m_max) * K4 + i4]);
        a4 += dot(w, xb.v[min(4u, m_max) * K4 + i4]);
        a5 += dot(w, xb.v[min(5u, m_max) * K4 + i4]);
        a6 += dot(w, xb.v[min(6u, m_max) * K4 + i4]);
        a7 += dot(w, xb.v[min(7u, m_max) * K4 + i4]);
    }

    BufF32W ob = BufF32W(t_o_va);
    a0 += subgroupShuffleXor(a0, 1u); a0 += subgroupShuffleXor(a0, 2u); a0 += subgroupShuffleXor(a0, 4u); a0 += subgroupShuffleXor(a0, 8u);
    a1 += subgroupShuffleXor(a1, 1u); a1 += subgroupShuffleXor(a1, 2u); a1 += subgroupShuffleXor(a1, 4u); a1 += subgroupShuffleXor(a1, 8u);
    a2 += subgroupShuffleXor(a2, 1u); a2 += subgroupShuffleXor(a2, 2u); a2 += subgroupShuffleXor(a2, 4u); a2 += subgroupShuffleXor(a2, 8u);
    a3 += subgroupShuffleXor(a3, 1u); a3 += subgroupShuffleXor(a3, 2u); a3 += subgroupShuffleXor(a3, 4u); a3 += subgroupShuffleXor(a3, 8u);
    a4 += subgroupShuffleXor(a4, 1u); a4 += subgroupShuffleXor(a4, 2u); a4 += subgroupShuffleXor(a4, 4u); a4 += subgroupShuffleXor(a4, 8u);
    a5 += subgroupShuffleXor(a5, 1u); a5 += subgroupShuffleXor(a5, 2u); a5 += subgroupShuffleXor(a5, 4u); a5 += subgroupShuffleXor(a5, 8u);
    a6 += subgroupShuffleXor(a6, 1u); a6 += subgroupShuffleXor(a6, 2u); a6 += subgroupShuffleXor(a6, 4u); a6 += subgroupShuffleXor(a6, 8u);
    a7 += subgroupShuffleXor(a7, 1u); a7 += subgroupShuffleXor(a7, 2u); a7 += subgroupShuffleXor(a7, 4u); a7 += subgroupShuffleXor(a7, 8u);

    if (lane16 == 0u) {
        ob.v[t_row] = a0;
        if (1u < n_tok) ob.v[1u * t_str + t_row] = a1;
        if (2u < n_tok) ob.v[2u * t_str + t_row] = a2;
        if (3u < n_tok) ob.v[3u * t_str + t_row] = a3;
        if (4u < n_tok) ob.v[4u * t_str + t_row] = a4;
        if (5u < n_tok) ob.v[5u * t_str + t_row] = a5;
        if (6u < n_tok) ob.v[6u * t_str + t_row] = a6;
        if (7u < n_tok) ob.v[7u * t_str + t_row] = a7;
    }
}
)GLSL";
