#pragma once

#include "agx-common.h"
#include "agx-cdm.h"
#include "agx-compiler.h"
#include "agx-repack.h"

#include <cstdint>

// ============================================================================
// Pillar 2: Predicated B=1..5 Simdgroup Vec-Mat & 8x8 simdgroup_matrix GEMM
// ============================================================================
// Exposes both:
//   1. GGML-level MUL_MAT dispatch (`agx_gemm_supports_mul_mat`, `agx_gemm_mul_mat`)
//   2. Raw-VA CDM-stream dispatch (`agx_gemm_dispatch`) for Pillar 3 (Inkling 2
//      48-pass megakernel / LM head / DSpark MTP), Pillar 4-5 (MoE / attn), and
//      Pillar 2 roofline bandwidth / TFLOPS benchmarks.

enum agx_weight_layout : uint32_t {
    AGX_WEIGHT_NVFP4_REPACKED = 0, // AGX_NVFP4_32x16 super-tile (1152B = 9x128B)
    AGX_WEIGHT_NVFP4_RAW      = 1, // standard ggml block_nvfp4 (36B)
    AGX_WEIGHT_Q8_0_REPACKED  = 2, // AGX_Q8_0_8BLK planar (272B)
    AGX_WEIGHT_Q8_0_RAW       = 3, // standard ggml block_q8_0 (34B)
    AGX_WEIGHT_MXFP8_REPACKED = 4, // AGX_MXFP8_16BLK planar (528B)
    AGX_WEIGHT_F8_E4M3        = 5, // flat OCP FP8 E4M3 (1B/elem)
    AGX_WEIGHT_BF16           = 6, // flat BF16 (2B/elem)
    AGX_WEIGHT_F16            = 7, // flat F16 (2B/elem)
    AGX_WEIGHT_F32            = 8, // flat F32 (4B/elem)
    AGX_WEIGHT_Q4_K           = 9,  // standard ggml block_q4_K (144B / 256 weights)
    AGX_WEIGHT_Q4_0           = 10, // standard ggml block_q4_0 (18B / 32 weights)
    AGX_WEIGHT_Q4_0_REPACKED  = 11, // AGX_Q4_0_32x64 super-tile (1152B = 9x128B, NVFP4_32x16 geometry)
    AGX_WEIGHT_Q4_K_PLANAR    = 12, // AGX_Q4_K_PLANAR_32x256 super-tile (4608B = 36x128B)
};

static inline bool agx_weight_layout_is_repacked(agx_weight_layout layout) {
    return layout == AGX_WEIGHT_NVFP4_REPACKED ||
           layout == AGX_WEIGHT_Q8_0_REPACKED  ||
           layout == AGX_WEIGHT_MXFP8_REPACKED ||
           layout == AGX_WEIGHT_Q4_0_REPACKED  ||
           layout == AGX_WEIGHT_Q4_K_PLANAR;
}

enum agx_gemm_epilogue : uint32_t {
    AGX_GEMM_EPILOGUE_NONE             = 0,
    // Fused hc_down_inject (81x):
    //   v = raw * ep_scale + ep_bias
    //   n < ep_split_n  -> y_va[m * y_stride + n] = silu(v)
    //   n >= ep_split_n -> if (ep_aux_va != 0) ep_aux_va[m * ep_aux_stride + (n - ep_split_n)] = v
    AGX_GEMM_EPILOGUE_SCALE_SPLIT_SILU = 1,
    // Fused hc_up + dsv4_hc_pre_gated (81x, N == 4 * ep_split_n, D = ep_split_n, D % 32 == 0):
    //   4-SG strided {d, d+D, d+2D, d+3D} register fusion without materializing gate[M, 4*D]:
    //   y_va[m * y_stride + d] = ep_scale * sum_{c=0..3} ep_aux_va[m * ep_aux_stride + c*D + d] * sigmoid(gate[m, c*D + d])
    AGX_GEMM_EPILOGUE_DSV4_HC_PRE      = 2,
};

// Exact push-constant payload shared by nvfp4_vecmat.comp, mxfp8_q8_vecmat.comp,
// and agx_mma_gemm.comp (96 bytes, well within 256B AGX push window; first 64B preserved).
struct agx_gemm_push_args {
    uint64_t w_va;
    uint64_t x_va;
    uint64_t y_va;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t w_slice_bytes;
    uint32_t x_slice_elems;
    uint32_t y_slice_elems;
    uint32_t w_bcast_div;
    uint32_t _pad;
    // Epilogue payload (bytes 64..95; ignored when EPILOGUE == 0)
    uint64_t ep_aux_va;
    uint32_t ep_aux_stride;
    uint32_t ep_split_n;
    float    ep_scale;
    float    ep_bias;
    uint32_t ep_flags;
    uint32_t _ep_pad;
};
static_assert(sizeof(agx_gemm_push_args) == 96, "agx_gemm_push_args must be 96 bytes");

struct agx_gemm_desc {
    uint64_t          w_va           = 0;
    uint64_t          x_va           = 0;
    uint64_t          y_va           = 0;
    uint32_t          M              = 1;
    uint32_t          N              = 0;
    uint32_t          K              = 0;
    uint32_t          x_stride_elems = 0; // 0 -> K
    uint32_t          y_stride_elems = 0; // 0 -> N
    uint32_t          w_slice_bytes  = 0;
    uint32_t          x_slice_elems  = 0;
    uint32_t          y_slice_elems  = 0;
    uint32_t          batch_count    = 1; // grid_z slices (ne2 * ne3)
    uint32_t          w_bcast_div    = 1; // w_slice = slice / max(1, w_bcast_div)
    agx_weight_layout layout         = AGX_WEIGHT_F32;
    bool              prec_f32       = false; // use native FP32 8x8 MMA (no FP16 downcast/overflow)
    bool              force_mma      = false;
    bool              force_vecmat   = false;
    agx_barrier_mode  post_barrier   = AGX_BARRIER_STRONG_USC;
    // Optional fused store epilogue (default NONE -> zero overhead on normal GEMM)
    agx_gemm_epilogue epilogue       = AGX_GEMM_EPILOGUE_NONE;
    uint64_t          ep_aux_va      = 0;
    uint32_t          ep_aux_stride  = 0;
    uint32_t          ep_split_n     = 0;
    float             ep_scale       = 1.0f;
    float             ep_bias        = 0.0f;
};

// Query whether agx_gemm_dispatch supports the requested fused epilogue for `desc`
bool agx_gemm_supports_epilogue(const agx_gemm_desc & desc);

// Lifecycle (stored in ctx->gemm_state)
bool agx_gemm_init(agx_backend_context * ctx);
void agx_gemm_cleanup(agx_backend_context * ctx);

// Precompile all core Pillar 2 kernel specializations & verify 0:0 spills / <= 96 GPRs
bool agx_gemm_precompile_all(agx_backend_context * ctx);

// Infer weight layout from a ggml_tensor (honors agx_tensor_is_repacked(w))
bool agx_gemm_infer_weight_layout(const struct ggml_tensor * w, agx_weight_layout * out_layout);

// Raw-VA CDM-stream dispatch (M=1 vec-mat; M=2..8 repacked NVFP4/Q8_0 native 8x8 MMA
// TILE_MODE=3/4; M>=9 8x8 MMA GEMM TILE_MODE=0/1/2)
bool agx_gemm_dispatch(agx_backend_context * ctx,
                       agx_cdm_stream *      stream,
                       const agx_gemm_desc & desc);

// Raw-VA Q8_0_8BLK single-dispatch helper (e.g. Wave 4 coalesced W_attn_in)
bool agx_gemm_dispatch_raw_q8_0(agx_backend_context * ctx,
                                agx_cdm_stream *      stream,
                                uint64_t              w_va,
                                uint64_t              x_va,
                                uint64_t              y_va,
                                uint32_t              M,
                                uint32_t              N,
                                uint32_t              K,
                                agx_barrier_mode      post_barrier   = AGX_BARRIER_STRONG_USC,
                                uint32_t              x_stride_elems = 0,
                                uint32_t              y_stride_elems = 0);

// Direct ggml_tensor MUL_MAT helpers
bool agx_gemm_supports_mul_mat(const struct ggml_tensor * dst);
bool agx_gemm_mul_mat(agx_backend_context *      ctx,
                      agx_cdm_stream *           stream,
                      const struct ggml_tensor * dst,
                      agx_barrier_mode           post_barrier = AGX_BARRIER_STRONG_USC);
