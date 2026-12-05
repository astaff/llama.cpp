#include "agx-moe.h"
#include "agx-m48-shaders.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

// ============================================================================
// Host-side Exact Inkling 2 SiTU Reference (matches src/llama-graph.cpp:2636)
// ============================================================================

float agx_situ_ref(float gate, float up, float beta, float linear_beta) {
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    const float act = beta * std::tanh(gate / beta) * sig;
    const float u_a = (linear_beta > 0.0f) ? (linear_beta * std::tanh(up / linear_beta)) : up;
    return act * u_a;
}

// ============================================================================
// Push-Constant Structs (exact match with kernels/moe_bitonic_bucket.comp &
//                        kernels/fused_moe_gate_up_situ_down.comp)
// ============================================================================

struct agx_push_moe_bucket {
    uint64_t topk_ids_va;
    uint64_t topk_w_va;
    uint64_t header_va;
    uint64_t vecmat_buckets_va;
    uint64_t gemm_tiles_va;
    uint64_t sorted_tok_va;
    uint64_t sorted_kslot_va;
    uint64_t sorted_w_va;
    uint64_t moe_out_va;
    uint64_t skipped_slots_va;
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_expert;
    uint32_t n_ff;
    uint32_t n_embd;
    uint32_t wg_gate_up_vecmat;
    uint32_t wg_down_vecmat;
    uint32_t wg_gate_up_gemm;
    uint32_t wg_down_gemm;
    uint32_t max_vecmat_buckets;
    uint32_t max_gemm_tiles;
    uint32_t max_vecmat_m;
    uint32_t gemm_min_m;
    float    exp_scale0;
    uint32_t zero_elems;
    uint32_t ids_row_stride;
    uint32_t gemm_tile_m;
    uint32_t gemm_local_x;
};
static_assert(sizeof(agx_push_moe_bucket) == 152, "agx_push_moe_bucket size check");

struct agx_push_moe_exec {
    uint64_t header_va;
    uint64_t buckets_va;
    uint64_t sorted_tok_va;
    uint64_t sorted_kslot_va;
    uint64_t sorted_w_va;
    uint64_t x_va;
    uint64_t w_gate_va;
    uint64_t w_up_va;
    uint64_t y_va;
    uint64_t w_slice_B;
    uint32_t K;
    uint32_t N;
    uint32_t n_ff;
    uint32_t top_k;
    uint32_t flags;
    float    situ_beta;
    float    situ_linear_beta;
    uint32_t ids_row_stride; // PASS_STAGE=4,5,6: int32 elems between token rows in ids (0 -> top_k)
    uint64_t w_scale_va;     // optional per-expert FP32 2nd-level scale [n_expert] (0 -> 1.0f)
};
static_assert(sizeof(agx_push_moe_exec) == 120, "agx_push_moe_exec size check");

enum agx_moe_shader_flags : uint32_t {
    AGX_MOE_FLAG_SEPARATE_GU      = 1u << 0,
    AGX_MOE_FLAG_X_F16            = 1u << 1,
    AGX_MOE_FLAG_RAW_MMID         = 1u << 2,
    AGX_MOE_FLAG_ACT_SILU         = 1u << 3,
    AGX_MOE_FLAG_ACT_GELU         = 1u << 4,
    AGX_MOE_FLAG_RAW_MMID_PERSLOT = 1u << 5,
    AGX_MOE_FLAG_DOWN_NOSCATTER   = 1u << 6,
    AGX_MOE_FLAG_INTER_F16        = 1u << 7,
    AGX_MOE_FLAG_SWAP_XZ          = 1u << 8,
};

struct agx_push_moe_cvt_f16 {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_vec4;
    uint32_t _pad;
};
static_assert(sizeof(agx_push_moe_cvt_f16) == 24, "agx_push_moe_cvt_f16 size check");

struct agx_push_moe_group_m8 {
    uint64_t topk_ids_va;
    uint64_t header_va;
    uint64_t groups_va;
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_expert;
    uint32_t ids_row_stride;
    uint32_t gu_grid_z;
    uint32_t dn_grid_z;
    uint32_t s5_lx;
    uint32_t s6_lx;
};
static_assert(sizeof(agx_push_moe_group_m8) == 56, "agx_push_moe_group_m8 size check");

struct agx_push_moe_reduce_sconv {
    uint64_t topk_ids_va;
    uint64_t topk_w_va;
    uint64_t down_bf16_va;
    uint64_t past_va;
    uint64_t w_va;
    uint64_t cell_va;
    uint64_t post_add_va;
    uint64_t dst_va;
    uint32_t n_t;
    uint32_t n_ch;
    uint32_t top_k;
    uint32_t n_expert;
    uint32_t ids_row_stride;
    float    exp_scale0;
    uint32_t past_nb1;
    uint32_t w_nb1;
    float    res_scale;
    float    res_bias;
    uint32_t cell_n_slots;
    uint32_t cell_slot_nb1;
    uint32_t tile_t;
    uint32_t _pad0;
};
static_assert(sizeof(agx_push_moe_reduce_sconv) == 120, "agx_push_moe_reduce_sconv size check");

// ============================================================================
// MoE Runner State (SLC-pinned bucket table + hidden scratch + kernel cache)
// ============================================================================

static constexpr uint32_t AGX_MOE_WEIGHT_MODES = 13u;

struct agx_moe_mk_prof_ns {
    uint64_t     grp_ns    = 0;
    uint64_t     s5_ns     = 0;
    uint64_t     s6_ns     = 0;
    uint64_t     reduce_ns = 0;
    const char * mode      = "other";
};

static inline bool agx_moe_prof_flush(agx_cdm_stream * stream, uint64_t * accum_ns) {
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

struct agx_moe_runner {
    agx_drm_device * dev      = nullptr;
    agx_compiler *   compiler = nullptr;
    agx_moe_mk_prof_ns * mk_prof = nullptr;

    // SLC-pinned bucket & sort workspace (grows lazily for prefill M up to 8192)
    agx_bo * meta_bo            = nullptr;
    size_t   meta_cap_assigns   = 0;
    uint32_t max_vecmat_buckets = 0;
    uint32_t max_gemm_tiles     = 0;
    size_t   off_vecmat_buckets = 0;
    size_t   off_gemm_tiles     = 0;
    size_t   off_sorted_tok     = 0;
    size_t   off_sorted_kslot   = 0;
    size_t   off_sorted_w       = 0;
    size_t   off_skipped_slots  = 0;

    // SLC-pinned intermediate hidden activations: [M * top_k, n_ff] F32 or F16
    // (B=1 -> 36 KB, DSpark M=5 -> 184 KB, pp2048 FP16 -> 36 MiB SLC-resident!)
    agx_bo * hidden_bo        = nullptr;
    size_t   hidden_cap_bytes = 0;

    // Prefill & M>=2 zero-atomic down-projection scratch: [M * top_k, n_embd] BF16/F32
    // (or [M, n_embd] SLC-pinned F32 accumulator when down_is_f32_accum is true @ M>=1024)
    agx_bo * down_bo          = nullptr;
    size_t   down_cap_bytes   = 0;
    bool     down_is_f32_accum = false;

    // Wave 10 prefill F32->F16 X pre-conversion scratch (SLC-pinned <= 24 MiB, overlaps bucket!)
    agx_bo *           x_f16_bo        = nullptr;
    size_t             x_f16_cap_bytes = 0;
    const agx_kernel * k_cvt_f16       = nullptr;

    // Stream hazard tracking: avoids redundant entry STRONG_USC barrier when a barrier
    // has already occurred since the last MoE op, while protecting back-to-back MoE calls!
    const agx_cdm_stream * last_stream      = nullptr;
    uint64_t               last_stream_gen  = 0;
    uint64_t               last_strong_bars = UINT64_MAX;

    // Compiled kernels
    const agx_kernel * k_bucket_bitonic   = nullptr;
    const agx_kernel * k_bucket_histogram = nullptr;
    const agx_kernel * k_zero_out         = nullptr;
    const agx_kernel * k_zero_skipped     = nullptr;
    const agx_kernel * k_down_reduce            = nullptr;
    const agx_kernel * k_down_reduce_bf16       = nullptr;
    const agx_kernel * k_down_reduce_bf16_sconv = nullptr;
    const agx_kernel * k_down_sconv_f32         = nullptr;
    const agx_kernel * k_s6_m48_dedup           = nullptr;

    // Indexed by [weight_mode][batch_slot: 0=(cap 1), 1=(cap 4), 2=(cap 8)][inter_f16: 0|1]([down_bf16: 0|1])
    const agx_kernel * k_gu_vecmat[AGX_MOE_WEIGHT_MODES][3][2]             = {};
    const agx_kernel * k_down_vecmat[AGX_MOE_WEIGHT_MODES][3][2][2]        = {};
    const agx_kernel * k_down_vecmat_f32[AGX_MOE_WEIGHT_MODES][3][2]       = {};
    // Indexed by [weight_mode][tile_slot: 0=(32M), 1=(8M), 2=(16M)][inter_f16][x_f16][merged_gu][k_aligned]
    const agx_kernel * k_gu_gemm[AGX_MOE_WEIGHT_MODES][3][2][2][2][2]      = {};
    // Indexed by [weight_mode][tile_slot: 0=(32M), 1=(8M), 2=(16M)][inter_f16][raw_mmid][k_aligned][down_bf16]
    const agx_kernel * k_down_gemm[AGX_MOE_WEIGHT_MODES][3][2][2][2][2]    = {};
    // Wave 15: Direct zero-bucket M=5..8 (M*top_k <= 64) 8M MMA kernels
    // Indexed by [weight_mode][inter_f16][x_f16][merged_gu][k_aligned]
    const agx_kernel * k_gu_gemm_dir[AGX_MOE_WEIGHT_MODES][2][2][2][2]     = {};
    // Indexed by [weight_mode][inter_f16][k_aligned][down_bf16]
    const agx_kernel * k_down_gemm_dir[AGX_MOE_WEIGHT_MODES][2][2][2]      = {};
    const agx_kernel * k_direct_m1[AGX_MOE_WEIGHT_MODES]                   = {};
    const agx_kernel * k_direct_m1_f32[AGX_MOE_WEIGHT_MODES]               = {};
    const agx_kernel * k_direct_gu_situ[AGX_MOE_WEIGHT_MODES]              = {};
    const agx_kernel * k_direct_down_wsum[AGX_MOE_WEIGHT_MODES]            = {};
    // Wave 15b: M=2..4 2-stage direct fastpath (2-way ballot dedup s5 + 32-ActSG pipelined s6, FP16 X & inter)
    // Indexed by [weight_mode][x_f16][merged_gu] and [weight_mode]
    const agx_kernel * k_direct_gu_m24[AGX_MOE_WEIGHT_MODES][2][2]         = {};
    const agx_kernel * k_direct_dn_m24[AGX_MOE_WEIGHT_MODES]               = {};
    // Wave 41: M=2..8 True Unique-Expert Weight-Sharing s5/s6 (1-WG group -> indirect n_uniq s5 & s6 -> F32 reduce)
    //        + M=1 ultra-lean FP16 s5 (`MOE_M1_F16=1`, zero ballot, GPR32 <= 44 -> FULL ActSG=32!)
    const agx_kernel * k_group_m8                                          = nullptr;
    const agx_kernel * k_down_reduce_f32_m8                                = nullptr;
    const agx_kernel * k_grp_gu_m8[AGX_MOE_WEIGHT_MODES][2][2]             = {};
    const agx_kernel * k_grp_dn_m8[AGX_MOE_WEIGHT_MODES]                   = {};
    const agx_kernel * k_m1_gu_f16[AGX_MOE_WEIGHT_MODES][2][2]             = {};
    // Wave 39i: SLC-pinned F32 weighted-accumulate s3 (`fused_moe_pp64.comp`)
    // Indexed by [weight_mode][inter_f16][k_aligned]
    const agx_kernel * k_down_gemm_atomic[AGX_MOE_WEIGHT_MODES][2][2]      = {};
    // Wave 42: Full-supertile contiguous-burst 32-ActSG M=1 NVFP4 GEMV (`agx_nvfp4_qmv_wide.comp`)
    const agx_kernel * k_w42_qmv_s5[2][2]                                  = {}; // [x_f16][merged_gu]
};

static bool ensure_meta_bo(agx_moe_runner * r, size_t req_assigns) {
    const size_t cap = std::max<size_t>(req_assigns, 512u); // covers M<=64 with K=8
    if (r->meta_bo && cap <= r->meta_cap_assigns) {
        return true;
    }
    if (r->meta_bo) {
        agx_bo_free(r->dev, r->meta_bo);
        r->meta_bo = nullptr;
    }

    const uint32_t max_vm    = static_cast<uint32_t>(cap + AGX_MOE_MAX_EXPERTS + 16u);
    const uint32_t max_tiles = static_cast<uint32_t>(cap / AGX_MOE_GEMM_TILE_M_SML + AGX_MOE_MAX_EXPERTS + 16u);
    // Offset 0..127 = agx_moe_bucket_header; offset 128..151 = grid_zero_skipped (24B)
    size_t off = sizeof(agx_moe_bucket_header) + sizeof(agx_cdm_indirect_grid);
    const size_t off_vm   = agx_align_up(off, 128u); off = off_vm   + max_vm    * sizeof(agx_moe_bucket);
    const size_t off_gt   = agx_align_up(off, 128u); off = off_gt   + max_tiles * sizeof(agx_moe_bucket);
    const size_t off_tok  = agx_align_up(off, 128u); off = off_tok  + cap       * sizeof(uint32_t);
    const size_t off_ksl  = agx_align_up(off, 128u); off = off_ksl  + cap       * sizeof(uint32_t);
    const size_t off_w    = agx_align_up(off, 128u); off = off_w    + cap       * sizeof(float);
    const size_t off_skip = agx_align_up(off, 128u); off = off_skip + cap       * sizeof(uint32_t);
    const size_t total_B  = agx_align_up(off, AGX_PAGE_SIZE);

    // Pin hot meta_bo in SLC when <= 8 MiB; stream for huge stress tests (e.g. M=65536 -> 34 MiB!)
    const uint32_t meta_flags = (total_B <= 8u * 1024u * 1024u)
        ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_ZERO)
        : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK | AGX_BO_ZERO);
    r->meta_bo = agx_bo_alloc(r->dev, total_B, meta_flags, "moe-bucket-slc");
    if (!r->meta_bo) {
        return false;
    }
    r->meta_cap_assigns   = cap;
    r->max_vecmat_buckets = max_vm;
    r->max_gemm_tiles     = max_tiles;
    r->off_vecmat_buckets = off_vm;
    r->off_gemm_tiles     = off_gt;
    r->off_sorted_tok     = off_tok;
    r->off_sorted_kslot   = off_ksl;
    r->off_sorted_w       = off_w;
    r->off_skipped_slots  = off_skip;
    return true;
}

static bool ensure_hidden_bo(agx_moe_runner * r, size_t req_assigns, uint32_t n_ff, bool inter_f16 = false) {
    const size_t elem_B = inter_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t needed = req_assigns * static_cast<size_t>(n_ff) * elem_B;
    if (r->hidden_bo && needed <= r->hidden_cap_bytes) {
        return true;
    }
    if (r->hidden_bo) {
        agx_bo_free(r->dev, r->hidden_bo);
        r->hidden_bo = nullptr;
        r->hidden_cap_bytes = 0;
    }
    const size_t alloc_B = agx_align_up(std::max<size_t>(needed, 256u * 1024u), AGX_PAGE_SIZE);
    // Keep MoE hidden activations SLC-pinned up to 40 MiB (covers pp512 9 MiB & pp2048 36 MiB FP16!),
    // and ALWAYS include AGX_BO_WRITEBACK so GPU writes/re-reads cache in SLC!
    const uint32_t flags = (alloc_B <= 40u * 1024u * 1024u)
        ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
        : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
    r->hidden_bo = agx_bo_alloc(r->dev, alloc_B, flags, "moe-hidden-slc");
    if (!r->hidden_bo) {
        return false;
    }
    r->hidden_cap_bytes = alloc_B;
    return true;
}

static bool ensure_down_bo(agx_moe_runner * r, size_t req_assigns, uint32_t n_embd, bool down_bf16 = false) {
    const size_t elem_B = down_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t needed = req_assigns * static_cast<size_t>(n_embd) * elem_B;
    if (needed > 256u * 1024u * 1024u) {
        return false; // cap scratch at 256 MiB for huge synthetic stress tests
    }
    if (r->down_bo && needed <= r->down_cap_bytes) {
        return true;
    }
    if (r->down_bo) {
        agx_bo_free(r->dev, r->down_bo);
        r->down_bo = nullptr;
        r->down_cap_bytes = 0;
    }
    const size_t alloc_B = agx_align_up(std::max<size_t>(needed, 256u * 1024u), AGX_PAGE_SIZE);
    // Pin in SLC when <= 40 MiB (covers M=4 288 KiB, pp512 36 MiB F32, and pp1024 36 MiB BF16!)
    const uint32_t flags = (alloc_B <= 40u * 1024u * 1024u)
        ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
        : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
    r->down_bo = agx_bo_alloc(r->dev, alloc_B, flags, "moe-down-scratch");
    if (!r->down_bo) {
        return false;
    }
    r->down_cap_bytes = alloc_B;
    return true;
}

static bool ensure_x_f16_bo(agx_moe_runner * r, size_t req_bytes) {
    if (!r || !r->dev || req_bytes == 0 || req_bytes > 24u * 1024u * 1024u) {
        return false;
    }
    if (r->x_f16_bo && req_bytes <= r->x_f16_cap_bytes) {
        return true;
    }
    if (r->x_f16_bo) {
        agx_bo_free(r->dev, r->x_f16_bo);
        r->x_f16_bo = nullptr;
        r->x_f16_cap_bytes = 0;
    }
    const size_t alloc_B = agx_align_up(std::max<size_t>(req_bytes, 256u * 1024u), AGX_PAGE_SIZE);
    r->x_f16_bo = agx_bo_alloc(r->dev, alloc_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "moe-x-f16-slc");
    if (!r->x_f16_bo) {
        return false;
    }
    r->x_f16_cap_bytes = alloc_B;
    return true;
}

static const agx_kernel * get_moe_cvt_f16_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_cvt_f16) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  writeonly buffer BufH4W { f16vec4 v[]; };
layout(push_constant, scalar) uniform PushCvt {
    uint64_t src_va;
    uint64_t dst_va;
    uint     n_vec4;
    uint     _pad;
} pc;
void main() {
    const uint i = gl_GlobalInvocationID.x;
    if (i < pc.n_vec4) {
        BufH4W(pc.dst_va).v[i] = f16vec4(BufV4R(pc.src_va).v[i]);
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_cvt_f16);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_cvt_f16 = agx_compiler_compile_glsl(r->compiler, "agx_moe_cvt_f32_to_f16_v4", k_src, opts);
    }
    return r->k_cvt_f16;
}

static const agx_kernel * get_moe_down_reduce_bf16_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_down_reduce_bf16) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Wave 15: 32T (1 SG/WG) -> 18 exact WGs/token @ D=2304 (36 WGs @ M=2, 72 WGs @ M=4 -> full 40-core fill!)
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufI32R   { int      d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R   { float    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly  buffer BufU16R   { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly  buffer BufU16V4R { u16vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R    { vec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufV4W    { vec4     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W   { float    v[]; };
layout(push_constant, scalar) uniform PushMoeBucket {
    uint64_t topk_ids_va; uint64_t topk_w_va; uint64_t header_va;
    uint64_t vecmat_buckets_va; uint64_t gemm_tiles_va;
    uint64_t sorted_tok_va; uint64_t sorted_kslot_va; uint64_t sorted_w_va;
    uint64_t moe_out_va; uint64_t skipped_slots_va;
    uint n_tokens; uint top_k; uint n_expert; uint n_ff; uint n_embd;
    uint wg_gate_up_vecmat; uint wg_down_vecmat; uint wg_gate_up_gemm; uint wg_down_gemm;
    uint max_vecmat_buckets; uint max_gemm_tiles; uint max_vecmat_m; uint gemm_min_m;
    float exp_scale0; uint zero_elems; uint ids_row_stride; uint gemm_tile_m; uint gemm_local_x;
} pc;
vec4 bf16v4_to_vec4(u16vec4 b) {
    return vec4(
        uintBitsToFloat(uint(b.x) << 16u),
        uintBitsToFloat(uint(b.y) << 16u),
        uintBitsToFloat(uint(b.z) << 16u),
        uintBitsToFloat(uint(b.w) << 16u));
}
void main() {
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tokens) return;
    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const uint id_base    = tok * ids_stride;
    const uint slot_base  = tok * pc.top_k;
    const float esc       = (pc.exp_scale0 != 0.0f) ? pc.exp_scale0 : 1.0f;
    const bool has_w      = (pc.topk_w_va != 0ul);
    BufI32R ids_b         = BufI32R(pc.topk_ids_va);
    BufF32R w_b           = BufF32R(pc.topk_w_va);
    const uint idx        = gl_GlobalInvocationID.x;
    if ((pc.n_embd & 3u) == 0u) {
        const uint n4 = pc.n_embd >> 2u;
        if (idx >= n4) return;
        BufU16V4R d4 = BufU16V4R(pc.vecmat_buckets_va);
        precise vec4 acc = vec4(0.0);
        for (uint k = 0u; k < pc.top_k; ++k) {
            const int eid = ids_b.d[id_base + k];
            if (eid >= 0 && uint(eid) < pc.n_expert) {
                const uint slot = slot_base + k;
                const float wt  = (has_w ? w_b.v[slot] : 1.0f) * esc;
                acc = acc + bf16v4_to_vec4(d4.v[slot * n4 + idx]) * wt;
            }
        }
        const uint out_idx = tok * n4 + idx;
        if (pc.gemm_tiles_va != 0ul) {
            acc = acc + BufV4R(pc.gemm_tiles_va).v[out_idx];
        }
        BufV4W(pc.moe_out_va).v[out_idx] = acc;
    } else {
        if (idx >= pc.n_embd) return;
        BufU16R d1 = BufU16R(pc.vecmat_buckets_va);
        precise float acc = 0.0;
        for (uint k = 0u; k < pc.top_k; ++k) {
            const int eid = ids_b.d[id_base + k];
            if (eid >= 0 && uint(eid) < pc.n_expert) {
                const uint slot = slot_base + k;
                const float wt  = (has_w ? w_b.v[slot] : 1.0f) * esc;
                acc = acc + uintBitsToFloat(uint(d1.v[slot * pc.n_embd + idx]) << 16u) * wt;
            }
        }
        const uint out_idx = tok * pc.n_embd + idx;
        if (pc.gemm_tiles_va != 0ul) {
            acc = acc + BufF32R(pc.gemm_tiles_va).v[out_idx];
        }
        BufF32W(pc.moe_out_va).v[out_idx] = acc;
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_bucket);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_down_reduce_bf16 = agx_compiler_compile_glsl(r->compiler, "moe_down_reduce_bf16_w15", k_src, opts);
    }
    return r->k_down_reduce_bf16;
}

static const agx_kernel * get_moe_group_m8_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_group_m8) {
        const bool use_w51 = (agx_w51_moe_mask() & 0x01u) != 0u;
        if (use_w51) {
            static const char * k_src_w51 = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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

layout(buffer_reference, scalar, buffer_reference_align = 4)   readonly  buffer BufI32R { int d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16)  writeonly buffer BufGrpW { AgxMoeM8Group g[]; };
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

layout(push_constant, scalar) uniform PushGroupM8 {
    uint64_t topk_ids_va;
    uint64_t header_va;
    uint64_t groups_va;
    uint     n_tokens;
    uint     top_k;
    uint     n_expert;
    uint     ids_row_stride;
    uint     gu_grid_z;
    uint     dn_grid_z;
    uint     s5_lx;
    uint     s6_lx;
} pc;

shared int  sh_e[64];
shared uint sh_n0;

void main() {
    const uint t          = gl_LocalInvocationID.x;
    const uint n_slots    = pc.n_tokens * pc.top_k;
    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const bool contig_ids = (ids_stride == pc.top_k);
    const uint k_shift    = uint(findLSB(pc.top_k));
    const uint k_mask     = pc.top_k - 1u;

    int e = -1;
    if (t < n_slots) {
        const uint idx = contig_ids ? t : ((t >> k_shift) * ids_stride + (t & k_mask));
        const int  r0  = BufI32R(pc.topk_ids_va).d[idx];
        if (r0 >= 0 && uint(r0) < pc.n_expert) {
            e = r0;
        }
    }
    sh_e[t] = e;
    barrier();

    uint rank = 0u;
    if (e >= 0) {
        const uint t4 = t & ~3u;
        for (uint j = 0u; j < t4; j += 4u) {
            rank += uint(sh_e[j + 0u] == e) + uint(sh_e[j + 1u] == e)
                  + uint(sh_e[j + 2u] == e) + uint(sh_e[j + 3u] == e);
        }
        for (uint j = t4; j < t; ++j) {
            rank += uint(sh_e[j] == e);
        }
    }
    const bool is_leader = (e >= 0) && ((rank & 3u) == 0u);

    uint cnt     = 1u;
    uint sl_lo   = t;
    uint last_sl = t;
    if (is_leader) {
        for (uint j = t + 1u; j < n_slots && cnt < 4u; ++j) {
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

    const uvec4 bal   = subgroupBallot(is_leader);
    const uint  sg_id = gl_SubgroupID;
    const uint  sg_c  = subgroupBallotBitCount(bal);
    const uint  sg_ex = subgroupBallotExclusiveBitCount(bal);
    if (sg_id == 0u && gl_SubgroupInvocationID == 0u) {
        sh_n0 = sg_c;
    }
    barrier();

    const uint n0     = sh_n0;
    const uint my_idx = (sg_id == 0u) ? sg_ex : (n0 + sg_ex);
    if (is_leader) {
        BufGrpW(pc.groups_va).g[my_idx] = AgxMoeM8Group(uint(e), cnt, sl_lo, 0u);
    }
    if (sg_id == 1u && gl_SubgroupInvocationID == 0u) {
        const uint n_uniq = n0 + sg_c;
        BufHdrW hdr = BufHdrW(pc.header_va);
        hdr.n_active_experts = n_uniq;
        hdr.n_tokens         = pc.n_tokens;
        hdr.top_k            = pc.top_k;
        hdr.n_expert         = pc.n_expert;
        const uint safe_n = max(n_uniq, 1u);
        const uint gz_s5  = (n_uniq > 0u) ? pc.gu_grid_z : 1u;
        const uint gz_s6  = (n_uniq > 0u) ? pc.dn_grid_z : 1u;
        hdr.grid_s5 = AgxIndirectGrid(safe_n * pc.s5_lx, 1u, gz_s5, pc.s5_lx, 1u, 1u);
        hdr.grid_s6 = AgxIndirectGrid(safe_n * pc.s6_lx, 1u, gz_s6, pc.s6_lx, 1u, 1u);
    }
}
)GLSL";
            agx_compile_opts opts;
            opts.push_constant_bytes = sizeof(agx_push_moe_group_m8);
            opts.is_hot_kernel       = true;
            opts.strict_zero_spill   = true;
            r->k_group_m8 = agx_compiler_compile_glsl(r->compiler, "moe_group_m8_w51", k_src_w51, opts);
            return r->k_group_m8;
        }
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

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

layout(buffer_reference, scalar, buffer_reference_align = 4)   readonly  buffer BufI32R { int d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16)  writeonly buffer BufGrpW { AgxMoeM8Group g[]; };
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

layout(push_constant, scalar) uniform PushGroupM8 {
    uint64_t topk_ids_va;
    uint64_t header_va;
    uint64_t groups_va;
    uint     n_tokens;
    uint     top_k;
    uint     n_expert;
    uint     ids_row_stride;
    uint     gu_grid_z;
    uint     dn_grid_z;
    uint     s5_lx;
    uint     s6_lx;
} pc;

void main() {
    const uint lane       = gl_SubgroupInvocationID;
    const uint n_slots    = pc.n_tokens * pc.top_k;
    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const bool contig_ids = (ids_stride == pc.top_k);
    const uint k_shift    = uint(findLSB(pc.top_k));
    const uint k_mask     = pc.top_k - 1u;

    BufI32R ids_b = BufI32R(pc.topk_ids_va);
    int e_lo = -1;
    if (lane < n_slots) {
        const uint idx = contig_ids ? lane : ((lane >> k_shift) * ids_stride + (lane & k_mask));
        const int  r0  = ids_b.d[idx];
        if (r0 >= 0 && uint(r0) < pc.n_expert) {
            e_lo = r0;
        }
    }
    int e_hi = -1;
    const uint lane_hi = lane + 32u;
    if (lane_hi < n_slots) {
        const uint idx = contig_ids ? lane_hi : ((lane_hi >> k_shift) * ids_stride + (lane_hi & k_mask));
        const int  r0  = ids_b.d[idx];
        if (r0 >= 0 && uint(r0) < pc.n_expert) {
            e_hi = r0;
        }
    }

    BufGrpW grp_b = BufGrpW(pc.groups_va);
    uint rem_lo = (n_slots >= 32u) ? 0xFFFFFFFFu : ((1u << n_slots) - 1u);
    uint rem_hi = (n_slots > 32u)  ? ((n_slots >= 64u) ? 0xFFFFFFFFu : ((1u << (n_slots - 32u)) - 1u)) : 0u;
    uint n_uniq = 0u;

    while (rem_lo != 0u || rem_hi != 0u) {
        const uint s = (rem_lo != 0u) ? uint(findLSB(rem_lo)) : (32u + uint(findLSB(rem_hi)));
        const int eid = (s < 32u) ? subgroupBroadcast(e_lo, s) : subgroupBroadcast(e_hi, s - 32u);
        if (eid < 0) {
            if (s < 32u) rem_lo &= ~(1u << s);
            else         rem_hi &= ~(1u << (s - 32u));
            continue;
        }
        uint m_lo = subgroupBallot(e_lo == eid).x & rem_lo;
        uint m_hi = (n_slots > 32u) ? (subgroupBallot(e_hi == eid).x & rem_hi) : 0u;
        rem_lo &= ~m_lo;
        rem_hi &= ~m_hi;

        // Peel chunks of up to 4 slots (MAX_GROUP=4 -> GPR32<=56, FULL ActSG=32 on both s5 & s6!)
        while (m_lo != 0u || m_hi != 0u) {
            uint cnt     = 0u;
            uint sl_lo   = 0u;
            uint last_sl = s;
            for (uint i = 0u; i < 4u; ++i) {
                uint sl;
                if (m_lo != 0u) {
                    sl = uint(findLSB(m_lo));
                    m_lo &= (m_lo - 1u);
                    last_sl = sl;
                    ++cnt;
                } else if (m_hi != 0u) {
                    sl = 32u + uint(findLSB(m_hi));
                    m_hi &= (m_hi - 1u);
                    last_sl = sl;
                    ++cnt;
                } else {
                    sl = last_sl;
                }
                sl_lo |= (sl << (i * 8u));
            }
            if (lane == 0u) {
                grp_b.g[n_uniq] = AgxMoeM8Group(uint(eid), cnt, sl_lo, 0u);
            }
            ++n_uniq;
        }
    }

    if (lane == 0u) {
        BufHdrW hdr = BufHdrW(pc.header_va);
        hdr.n_active_experts = n_uniq;
        hdr.n_tokens         = pc.n_tokens;
        hdr.top_k            = pc.top_k;
        hdr.n_expert         = pc.n_expert;
        const uint safe_n = max(n_uniq, 1u);
        const uint gz_s5  = (n_uniq > 0u) ? pc.gu_grid_z : 1u;
        const uint gz_s6  = (n_uniq > 0u) ? pc.dn_grid_z : 1u;
        hdr.grid_s5 = AgxIndirectGrid(safe_n * pc.s5_lx, 1u, gz_s5, pc.s5_lx, 1u, 1u);
        hdr.grid_s6 = AgxIndirectGrid(safe_n * pc.s6_lx, 1u, gz_s6, pc.s6_lx, 1u, 1u);
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_group_m8);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_group_m8 = agx_compiler_compile_glsl(r->compiler, "moe_group_m8_w50", k_src, opts);
    }
    return r->k_group_m8;
}

static const agx_kernel * get_moe_down_reduce_f32_m8_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_down_reduce_f32_m8) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Wave 41: 32T (1 SG/WG) exact 0-ULP F32 weighted-sum reduce for M=2..8 grouped MoE (SLC-resident!)
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufI32R  { int   d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R  { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R   { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufV4W   { vec4  v[]; };
layout(push_constant, scalar) uniform PushMoeBucket {
    uint64_t topk_ids_va; uint64_t topk_w_va; uint64_t header_va;
    uint64_t vecmat_buckets_va; uint64_t gemm_tiles_va;
    uint64_t sorted_tok_va; uint64_t sorted_kslot_va; uint64_t sorted_w_va;
    uint64_t moe_out_va; uint64_t skipped_slots_va;
    uint n_tokens; uint top_k; uint n_expert; uint n_ff; uint n_embd;
    uint wg_gate_up_vecmat; uint wg_down_vecmat; uint wg_gate_up_gemm; uint wg_down_gemm;
    uint max_vecmat_buckets; uint max_gemm_tiles; uint max_vecmat_m; uint gemm_min_m;
    float exp_scale0; uint zero_elems; uint ids_row_stride; uint gemm_tile_m; uint gemm_local_x;
} pc;
void main() {
    const uint tok = gl_WorkGroupID.y;
    const uint idx = gl_GlobalInvocationID.x;
    const uint n4  = pc.n_embd >> 2u;
    if (tok >= pc.n_tokens || idx >= n4) return;
    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const uint id_base    = tok * ids_stride;
    const uint slot_base  = tok * pc.top_k;
    const float esc       = (pc.exp_scale0 != 0.0f) ? pc.exp_scale0 : 1.0f;
    const bool has_w      = (pc.topk_w_va != 0ul);
    BufI32R ids_b         = BufI32R(pc.topk_ids_va);
    BufF32R w_b           = BufF32R(pc.topk_w_va);
    BufV4R  d4            = BufV4R(pc.vecmat_buckets_va);
    precise vec4 acc      = vec4(0.0);
    if (pc.top_k == 8u) {
        const int e0 = ids_b.d[id_base + 0u], e1 = ids_b.d[id_base + 1u];
        const int e2 = ids_b.d[id_base + 2u], e3 = ids_b.d[id_base + 3u];
        const bool v0 = (e0 >= 0 && uint(e0) < pc.n_expert);
        const bool v1 = (e1 >= 0 && uint(e1) < pc.n_expert);
        const bool v2 = (e2 >= 0 && uint(e2) < pc.n_expert);
        const bool v3 = (e3 >= 0 && uint(e3) < pc.n_expert);
        const vec4 x0 = v0 ? d4.v[(slot_base + 0u) * n4 + idx] : vec4(0.0);
        const vec4 x1 = v1 ? d4.v[(slot_base + 1u) * n4 + idx] : vec4(0.0);
        const vec4 x2 = v2 ? d4.v[(slot_base + 2u) * n4 + idx] : vec4(0.0);
        const vec4 x3 = v3 ? d4.v[(slot_base + 3u) * n4 + idx] : vec4(0.0);
        if (v0) { precise vec4 p = x0 * ((has_w ? w_b.v[slot_base + 0u] : 1.0f) * esc); acc = acc + p; }
        if (v1) { precise vec4 p = x1 * ((has_w ? w_b.v[slot_base + 1u] : 1.0f) * esc); acc = acc + p; }
        if (v2) { precise vec4 p = x2 * ((has_w ? w_b.v[slot_base + 2u] : 1.0f) * esc); acc = acc + p; }
        if (v3) { precise vec4 p = x3 * ((has_w ? w_b.v[slot_base + 3u] : 1.0f) * esc); acc = acc + p; }

        const int e4 = ids_b.d[id_base + 4u], e5 = ids_b.d[id_base + 5u];
        const int e6 = ids_b.d[id_base + 6u], e7 = ids_b.d[id_base + 7u];
        const bool v4 = (e4 >= 0 && uint(e4) < pc.n_expert);
        const bool v5 = (e5 >= 0 && uint(e5) < pc.n_expert);
        const bool v6 = (e6 >= 0 && uint(e6) < pc.n_expert);
        const bool v7 = (e7 >= 0 && uint(e7) < pc.n_expert);
        const vec4 x4 = v4 ? d4.v[(slot_base + 4u) * n4 + idx] : vec4(0.0);
        const vec4 x5 = v5 ? d4.v[(slot_base + 5u) * n4 + idx] : vec4(0.0);
        const vec4 x6 = v6 ? d4.v[(slot_base + 6u) * n4 + idx] : vec4(0.0);
        const vec4 x7 = v7 ? d4.v[(slot_base + 7u) * n4 + idx] : vec4(0.0);
        if (v4) { precise vec4 p = x4 * ((has_w ? w_b.v[slot_base + 4u] : 1.0f) * esc); acc = acc + p; }
        if (v5) { precise vec4 p = x5 * ((has_w ? w_b.v[slot_base + 5u] : 1.0f) * esc); acc = acc + p; }
        if (v6) { precise vec4 p = x6 * ((has_w ? w_b.v[slot_base + 6u] : 1.0f) * esc); acc = acc + p; }
        if (v7) { precise vec4 p = x7 * ((has_w ? w_b.v[slot_base + 7u] : 1.0f) * esc); acc = acc + p; }
    } else {
        for (uint k = 0u; k < pc.top_k; ++k) {
            const int eid = ids_b.d[id_base + k];
            if (eid >= 0 && uint(eid) < pc.n_expert) {
                const uint  slot = slot_base + k;
                const float wt   = (has_w ? w_b.v[slot] : 1.0f) * esc;
                precise vec4 prod = d4.v[slot * n4 + idx] * wt;
                acc = acc + prod;
            }
        }
    }
    const uint out_idx = tok * n4 + idx;
    if (pc.gemm_tiles_va != 0ul) {
        acc = acc + BufV4R(pc.gemm_tiles_va).v[out_idx];
    }
    BufV4W(pc.moe_out_va).v[out_idx] = acc;
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_bucket);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_down_reduce_f32_m8 = agx_compiler_compile_glsl(r->compiler, "moe_down_reduce_f32_m8_w63", k_src, opts);
    }
    return r->k_down_reduce_f32_m8;
}

static uint32_t agx_w46_dspark_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W46_DSPARK");
        if (!env || !env[0]) {
            return 0x3u; // Bit 0: Planner v3 (speculative.cpp), Bit 1: s6_m48_dedup (agx-moe.cpp)
        }
        return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    return mask;
}

static const agx_kernel * get_moe_s6_m48_dedup_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_s6_m48_dedup) {
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_exec);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_s6_m48_dedup = agx_compiler_compile_glsl(
            r->compiler, "agx_moe_s6_m48_dedup_nvfp4_w46", k_agx_moe_s6_m48_dedup_nvfp4_glsl, opts);
    }
    return r->k_s6_m48_dedup;
}

static const agx_kernel * get_moe_down_reduce_bf16_sconv_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_down_reduce_bf16_sconv) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufI32R   { int     d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R   { float   v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly  buffer BufU16V4R { u16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R    { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufV4W    { vec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W   { float   v[]; };
layout(push_constant, scalar) uniform PushMoeReduceSconv {
    uint64_t topk_ids_va;
    uint64_t topk_w_va;
    uint64_t down_bf16_va;
    uint64_t past_va;
    uint64_t w_va;
    uint64_t cell_va;
    uint64_t post_add_va;
    uint64_t dst_va;
    uint     n_t;
    uint     n_ch;
    uint     top_k;
    uint     n_expert;
    uint     ids_row_stride;
    float    exp_scale0;
    uint     past_nb1;
    uint     w_nb1;
    float    res_scale;
    float    res_bias;
    uint     cell_n_slots;
    uint     cell_slot_nb1;
    uint     tile_t;
    uint     _pad0;
} pc;
vec4 bf16v4_to_vec4(u16vec4 b) {
    return vec4(
        uintBitsToFloat(uint(b.x) << 16u),
        uintBitsToFloat(uint(b.y) << 16u),
        uintBitsToFloat(uint(b.z) << 16u),
        uintBitsToFloat(uint(b.w) << 16u));
}
void main() {
    const uint ch4   = gl_GlobalInvocationID.x;
    const uint n_ch4 = pc.n_ch >> 2u;
    const uint t_beg = gl_WorkGroupID.y * pc.tile_t;
    if (ch4 >= n_ch4 || t_beg >= pc.n_t) return;

    const uint c0         = ch4 << 2u;
    const uint ids_stride = (pc.ids_row_stride != 0u) ? pc.ids_row_stride : pc.top_k;
    const float esc       = (pc.exp_scale0 != 0.0f) ? pc.exp_scale0 : 1.0f;
    const bool has_w      = (pc.topk_w_va != 0ul);
    const bool has_pa     = (pc.post_add_va != 0ul);

    BufF32R wf = BufF32R(pc.w_va);
    const uint w0b = (c0 + 0u) * pc.w_nb1;
    const uint w1b = (c0 + 1u) * pc.w_nb1;
    const uint w2b = (c0 + 2u) * pc.w_nb1;
    const uint w3b = (c0 + 3u) * pc.w_nb1;
    const vec4 wl3 = vec4(wf.v[w0b + 0u], wf.v[w1b + 0u], wf.v[w2b + 0u], wf.v[w3b + 0u]);
    const vec4 wl2 = vec4(wf.v[w0b + 1u], wf.v[w1b + 1u], wf.v[w2b + 1u], wf.v[w3b + 1u]);
    const vec4 wl1 = vec4(wf.v[w0b + 2u], wf.v[w1b + 2u], wf.v[w2b + 2u], wf.v[w3b + 2u]);
    const vec4 wl0 = vec4(wf.v[w0b + 3u], wf.v[w1b + 3u], wf.v[w2b + 3u], wf.v[w3b + 3u]);

    BufI32R   ids_b = BufI32R(pc.topk_ids_va);
    BufF32R   w_b   = BufF32R(pc.topk_w_va);
    BufU16V4R d4    = BufU16V4R(pc.down_bf16_va);
    BufF32R   pf    = BufF32R(pc.past_va);
    BufV4W    dstb  = BufV4W(pc.dst_va);

    vec4 xm3 = vec4(0.0), xm2 = vec4(0.0), xm1 = vec4(0.0);
    const int t_start = int(t_beg) - 3;
    const int t_end   = int(min(t_beg + pc.tile_t, pc.n_t));

    [[dont_unroll]] for (int t_s = t_start; t_s < t_end; ++t_s) {
        vec4 x0;
        if (t_s < 0) {
            const uint p_idx = uint(3 + t_s);
            x0 = vec4(
                pf.v[(c0 + 0u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 1u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 2u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 3u) * pc.past_nb1 + p_idx]);
        } else {
            const uint tok = uint(t_s);
            precise vec4 acc = vec4(0.0);
            for (uint k = 0u; k < pc.top_k; ++k) {
                const int eid = ids_b.d[tok * ids_stride + k];
                if (eid >= 0 && uint(eid) < pc.n_expert) {
                    const uint slot = tok * pc.top_k + k;
                    const float wt  = (has_w ? w_b.v[slot] : 1.0f) * esc;
                    acc = acc + bf16v4_to_vec4(d4.v[slot * n_ch4 + ch4]) * wt;
                }
            }
            x0 = acc;
        }

        if (t_s >= int(t_beg)) {
            const uint t   = uint(t_s);
            const vec4 sum = x0 * wl0 + xm1 * wl1 + xm2 * wl2 + xm3 * wl3;
            vec4 out_v = (x0 + sum) * pc.res_scale + vec4(pc.res_bias);
            const uint idx = t * n_ch4 + ch4;
            if (has_pa) {
                out_v += BufV4R(pc.post_add_va).v[idx];
            }
            dstb.v[idx] = out_v;

            const uint rb_k = (pc.n_t - 1u) - t;
            if (pc.cell_va != 0ul && rb_k < pc.cell_n_slots) {
                const uint cb = rb_k * pc.cell_slot_nb1 + c0 * 3u;
                BufF32W cb_f = BufF32W(pc.cell_va);
                cb_f.v[cb +  0u] = xm2.x; cb_f.v[cb +  1u] = xm1.x; cb_f.v[cb +  2u] = x0.x;
                cb_f.v[cb +  3u] = xm2.y; cb_f.v[cb +  4u] = xm1.y; cb_f.v[cb +  5u] = x0.y;
                cb_f.v[cb +  6u] = xm2.z; cb_f.v[cb +  7u] = xm1.z; cb_f.v[cb +  8u] = x0.z;
                cb_f.v[cb +  9u] = xm2.w; cb_f.v[cb + 10u] = xm1.w; cb_f.v[cb + 11u] = x0.w;
            }
        }
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_reduce_sconv);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_down_reduce_bf16_sconv = agx_compiler_compile_glsl(r->compiler, "moe_down_reduce_bf16_sconv_w14", k_src, opts);
    }
    return r->k_down_reduce_bf16_sconv;
}

static const agx_kernel * get_moe_down_sconv_f32_kernel(agx_moe_runner * r) {
    if (!r || !r->compiler) {
        return nullptr;
    }
    if (!r->k_down_sconv_f32) {
        static const char * k_src = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly  buffer BufF32R   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly  buffer BufV4R    { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer BufV4W    { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  writeonly buffer BufF32W   { float v[]; };
layout(push_constant, scalar) uniform PushMoeReduceSconv {
    uint64_t topk_ids_va;
    uint64_t topk_w_va;
    uint64_t down_f32_va;
    uint64_t past_va;
    uint64_t w_va;
    uint64_t cell_va;
    uint64_t post_add_va;
    uint64_t dst_va;
    uint     n_t;
    uint     n_ch;
    uint     top_k;
    uint     n_expert;
    uint     ids_row_stride;
    float    exp_scale0;
    uint     past_nb1;
    uint     w_nb1;
    float    res_scale;
    float    res_bias;
    uint     cell_n_slots;
    uint     cell_slot_nb1;
    uint     tile_t;
    uint     _pad0;
} pc;
void main() {
    const uint ch4   = gl_GlobalInvocationID.x;
    const uint n_ch4 = pc.n_ch >> 2u;
    const uint t_beg = gl_WorkGroupID.y * pc.tile_t;
    if (ch4 >= n_ch4 || t_beg >= pc.n_t) return;

    const uint c0     = ch4 << 2u;
    const bool has_pa = (pc.post_add_va != 0ul);

    BufF32R wf = BufF32R(pc.w_va);
    const uint w0b = (c0 + 0u) * pc.w_nb1;
    const uint w1b = (c0 + 1u) * pc.w_nb1;
    const uint w2b = (c0 + 2u) * pc.w_nb1;
    const uint w3b = (c0 + 3u) * pc.w_nb1;
    const vec4 wl3 = vec4(wf.v[w0b + 0u], wf.v[w1b + 0u], wf.v[w2b + 0u], wf.v[w3b + 0u]);
    const vec4 wl2 = vec4(wf.v[w0b + 1u], wf.v[w1b + 1u], wf.v[w2b + 1u], wf.v[w3b + 1u]);
    const vec4 wl1 = vec4(wf.v[w0b + 2u], wf.v[w1b + 2u], wf.v[w2b + 2u], wf.v[w3b + 2u]);
    const vec4 wl0 = vec4(wf.v[w0b + 3u], wf.v[w1b + 3u], wf.v[w2b + 3u], wf.v[w3b + 3u]);

    BufV4R  d4   = BufV4R(pc.down_f32_va);
    BufF32R pf   = BufF32R(pc.past_va);
    BufV4W  dstb = BufV4W(pc.dst_va);

    vec4 xm3 = vec4(0.0), xm2 = vec4(0.0), xm1 = vec4(0.0);
    const int t_start = int(t_beg) - 3;
    const int t_end   = int(min(t_beg + pc.tile_t, pc.n_t));

    [[dont_unroll]] for (int t_s = t_start; t_s < t_end; ++t_s) {
        vec4 x0;
        if (t_s < 0) {
            const uint p_idx = uint(3 + t_s);
            x0 = vec4(
                pf.v[(c0 + 0u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 1u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 2u) * pc.past_nb1 + p_idx],
                pf.v[(c0 + 3u) * pc.past_nb1 + p_idx]);
        } else {
            // Single coalesced vec4 load from 18.9 MB SLC-pinned F32 down_bo (zero top_k loop!)
            x0 = d4.v[uint(t_s) * n_ch4 + ch4];
        }

        if (t_s >= int(t_beg)) {
            const uint t   = uint(t_s);
            const vec4 sum = x0 * wl0 + xm1 * wl1 + xm2 * wl2 + xm3 * wl3;
            vec4 out_v = (x0 + sum) * pc.res_scale + vec4(pc.res_bias);
            const uint idx = t * n_ch4 + ch4;
            if (has_pa) {
                out_v += BufV4R(pc.post_add_va).v[idx];
            }
            dstb.v[idx] = out_v;

            const uint rb_k = (pc.n_t - 1u) - t;
            if (pc.cell_va != 0ul && rb_k < pc.cell_n_slots) {
                const uint cb = rb_k * pc.cell_slot_nb1 + c0 * 3u;
                BufF32W cb_f = BufF32W(pc.cell_va);
                cb_f.v[cb +  0u] = xm2.x; cb_f.v[cb +  1u] = xm1.x; cb_f.v[cb +  2u] = x0.x;
                cb_f.v[cb +  3u] = xm2.y; cb_f.v[cb +  4u] = xm1.y; cb_f.v[cb +  5u] = x0.y;
                cb_f.v[cb +  6u] = xm2.z; cb_f.v[cb +  7u] = xm1.z; cb_f.v[cb +  8u] = x0.z;
                cb_f.v[cb +  9u] = xm2.w; cb_f.v[cb + 10u] = xm1.w; cb_f.v[cb + 11u] = x0.w;
            }
        }
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }
}
)GLSL";
        agx_compile_opts opts;
        opts.push_constant_bytes = sizeof(agx_push_moe_reduce_sconv);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        r->k_down_sconv_f32 = agx_compiler_compile_glsl(r->compiler, "moe_down_sconv_f32_w39i", k_src, opts);
    }
    return r->k_down_sconv_f32;
}

static void moe_entry_barrier(agx_moe_runner * r, agx_cdm_stream * stream) {
    if (!agx_cdm_is_empty(stream)) {
        agx_cdm_stats st{};
        agx_cdm_get_stats(stream, &st);
        const uint64_t gen  = agx_cdm_stream_record_gen(stream);
        const uint64_t bars = st.strong_usc_barriers + st.memory_host_barriers;
        if (r->last_stream == stream && r->last_stream_gen == gen && bars == r->last_strong_bars) {
            agx_cdm_barrier_usc(stream);
        }
    }
}

static void moe_exit_record(agx_moe_runner * r, const agx_cdm_stream * stream) {
    agx_cdm_stats st{};
    agx_cdm_get_stats(stream, &st);
    r->last_stream      = stream;
    r->last_stream_gen  = agx_cdm_stream_record_gen(stream);
    r->last_strong_bars = st.strong_usc_barriers + st.memory_host_barriers;
}

static const agx_kernel * get_bucket_kernel(agx_moe_runner * r, uint32_t mode) {
    if (!r->compiler || mode > 4u) return nullptr;
    const agx_kernel ** slot = (mode == 0u) ? &r->k_bucket_bitonic
                             : (mode == 1u) ? &r->k_bucket_histogram
                             : (mode == 2u) ? &r->k_zero_out
                             : (mode == 3u) ? &r->k_zero_skipped
                                            : &r->k_down_reduce;
    if (!*slot) {
        agx_compile_opts opts;
        opts.defines.push_back("BUCKET_MODE=" + std::to_string(mode));
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const char * names[5] = {
            "moe_bitonic_bucket_sg32_w15",
            "moe_histogram_bucket",
            "moe_zero_out",
            "moe_zero_skipped",
            "moe_down_reduce"
        };
        *slot = agx_compiler_compile_file(r->compiler, names[mode], "moe_bitonic_bucket.comp", opts);
    }
    return *slot;
}

static uint32_t agx_w47_pp_moe_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W47_PP");
        if (!v || !*v) return 0x01u;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

static uint32_t agx_w48_pp_moe_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W48_PP");
        if (!v || !*v) return 0x01u;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

static bool agx_deterministic_mode() {
    static const bool enabled = []() -> bool {
        const char * v = std::getenv("GGML_AGX_DETERMINISTIC");
        return v && *v && std::strtoul(v, nullptr, 0) != 0;
    }();
    return enabled;
}

// Wave 62 Lane 3: MoE s5/s6 NVFP4 64T 2-SG/WG (`GGML_AGX_W62_MOE`, default 1 = ON; 0 = W61 32T baseline)
//   - 64T 2-SG/WG = 32 rows/WG = 1 full 128B-aligned NVFP4 supertile/WG (full 32 ActSG/core, 100% coalesced 128B scales)
static bool agx_w62_moe_64t_enabled() {
    static const bool enabled = []() -> bool {
        const char * v = std::getenv("GGML_AGX_W62_MOE");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

static uint32_t agx_w62_moe_nvfp4_lx() {
    return agx_w62_moe_64t_enabled() ? 64u : 32u;
}

static const agx_kernel * get_moe_exec_kernel(agx_moe_runner *  r,
                                              uint32_t          stage,
                                              agx_weight_layout layout,
                                              uint32_t          batch_cap,
                                              bool              prec_f32    = false,
                                              uint32_t          gemm_tile_m = AGX_MOE_GEMM_TILE_M,
                                              bool              inter_f16   = false,
                                              bool              x_f16       = false,
                                              bool              merged_gu   = false,
                                              bool              raw_mmid    = false,
                                              bool              k_aligned   = false,
                                              bool              down_bf16   = false,
                                              bool              direct_m8   = false,
                                              bool              moe_m24     = false,
                                              bool              moe_m8_grp  = false,
                                              bool              moe_m1_f16  = false) {
    if (!r->compiler) return nullptr;
    const uint32_t wm = static_cast<uint32_t>(layout);
    if (wm >= AGX_MOE_WEIGHT_MODES) return nullptr;

    const bool is_repacked      = (layout == AGX_WEIGHT_NVFP4_REPACKED || layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool is_q40_rep       = (layout == AGX_WEIGHT_Q4_0_REPACKED);
    const bool is_q4k_pl        = (layout == AGX_WEIGHT_Q4_K_PLANAR);
    const bool is_q4k           = (layout == AGX_WEIGHT_Q4_K);
    const bool is_fast_repacked = is_repacked || is_q40_rep || is_q4k_pl;
    const bool has_fast_moe     = is_fast_repacked || is_q4k;
    const uint32_t bslot = (batch_cap <= 1u) ? 0u
                         : (batch_cap <= AGX_MOE_VECMAT_MAX_M) ? 1u : 2u;
    const uint32_t bcap  = (bslot == 0u) ? 1u
                         : (bslot == 1u) ? AGX_MOE_VECMAT_MAX_M : AGX_MOE_VECMAT_DSPARK_M;
    const bool use_f32   = prec_f32 && has_fast_moe && (stage == 1u || stage == 4u);
    const uint32_t eff_tile_m = (stage == 2u || stage == 3u)
        ? ((gemm_tile_m == AGX_MOE_GEMM_TILE_M_SML && is_repacked)
               ? AGX_MOE_GEMM_TILE_M_SML
               : ((gemm_tile_m == AGX_MOE_GEMM_TILE_M_MID && has_fast_moe && !raw_mmid)
                      ? AGX_MOE_GEMM_TILE_M_MID
                      : AGX_MOE_GEMM_TILE_M))
        : AGX_MOE_GEMM_TILE_M;
    const uint32_t tslot = (eff_tile_m == AGX_MOE_GEMM_TILE_M_SML) ? 1u
                         : (eff_tile_m == AGX_MOE_GEMM_TILE_M_MID) ? 2u : 0u;
    const bool use_m1f16 = moe_m1_f16 && has_fast_moe && (stage == 5u);
    const bool use_m8grp = !use_m1f16 && moe_m8_grp && has_fast_moe && (stage == 5u || stage == 6u);
    const bool use_m24   = !use_m1f16 && !use_m8grp && moe_m24 &&
                           (is_repacked ? (stage == 5u || stage == 6u)
                                        : ((is_q4k || is_q40_rep || is_q4k_pl) && stage == 6u));
    const bool use_if16  = (inter_f16 && has_fast_moe && (stage <= 3u)) || use_m24 || use_m8grp || use_m1f16;
    const bool use_xf16  = x_f16     && ((stage == 2u) || (stage == 5u && (use_m24 || use_m8grp || use_m1f16)));
    const bool use_mrg   = merged_gu && has_fast_moe && ((stage == 2u) || (stage == 5u && (use_m24 || use_m8grp || use_m1f16)));
    const bool use_rmmid = raw_mmid  && (stage == 3u) && (eff_tile_m == AGX_MOE_GEMM_TILE_M);
    const bool use_ka    = k_aligned && has_fast_moe && (stage == 2u || stage == 3u);
    const bool use_bf16  = down_bf16 && !use_f32 && ((stage == 1u) || (stage == 3u && !use_rmmid));
    const bool use_dir   = direct_m8 && is_repacked && (stage == 2u || stage == 3u) && (tslot == 1u) && !use_rmmid;
    const uint32_t if16  = use_if16  ? 1u : 0u;
    const uint32_t xf16  = use_xf16  ? 1u : 0u;
    const uint32_t mrg   = use_mrg   ? 1u : 0u;
    const uint32_t rmmid = use_rmmid ? 1u : 0u;
    const uint32_t ka    = use_ka    ? 1u : 0u;
    const uint32_t bf16  = use_bf16  ? 1u : 0u;

    const agx_kernel ** slot = nullptr;
    if      (stage == 0u) slot = &r->k_gu_vecmat[wm][bslot][if16];
    else if (stage == 1u) slot = use_f32 ? &r->k_down_vecmat_f32[wm][bslot][if16] : &r->k_down_vecmat[wm][bslot][if16][bf16];
    else if (stage == 2u) slot = use_dir ? &r->k_gu_gemm_dir[wm][if16][xf16][mrg][ka] : &r->k_gu_gemm[wm][tslot][if16][xf16][mrg][ka];
    else if (stage == 3u) slot = use_dir ? &r->k_down_gemm_dir[wm][if16][ka][bf16]    : &r->k_down_gemm[wm][tslot][if16][rmmid][ka][bf16];
    else if (stage == 4u) slot = use_f32 ? &r->k_direct_m1_f32[wm] : &r->k_direct_m1[wm];
    else if (stage == 5u) slot = use_m1f16 ? &r->k_m1_gu_f16[wm][xf16][mrg]
                               : (use_m8grp ? &r->k_grp_gu_m8[wm][xf16][mrg]
                               : (use_m24   ? &r->k_direct_gu_m24[wm][xf16][mrg] : &r->k_direct_gu_situ[wm]));
    else if (stage == 6u) slot = use_m8grp ? &r->k_grp_dn_m8[wm]            : (use_m24 ? &r->k_direct_dn_m24[wm]            : &r->k_direct_down_wsum[wm]);
    else return nullptr;

    if (!*slot) {
        agx_compile_opts opts;
        opts.defines.push_back("PASS_STAGE=" + std::to_string(stage));
        opts.defines.push_back("WEIGHT_MODE=" + std::to_string(wm));
        if (stage <= 1u) {
            opts.defines.push_back("BATCH_CAP=" + std::to_string(bcap));
        }
        if (stage == 2u || stage == 3u) {
            if (eff_tile_m != AGX_MOE_GEMM_TILE_M) {
                opts.defines.push_back("GEMM_TILE_M=" + std::to_string(eff_tile_m));
            }
            if (use_rmmid) {
                opts.defines.push_back("MOE_RAW_MMID=1");
            }
            if (use_ka) {
                opts.defines.push_back("MOE_K_ALIGNED=1");
            }
            if (use_dir) {
                opts.defines.push_back("MOE_DIRECT_M8=1");
            }
        }
        if (use_m1f16) {
            opts.defines.push_back("MOE_M1_F16=1");
        }
        uint32_t w62_lx = 32u;
        if (use_m8grp) {
            opts.defines.push_back("MOE_M8_GRP=1");
            if (layout == AGX_WEIGHT_NVFP4_REPACKED || layout == AGX_WEIGHT_Q4_0_REPACKED) {
                w62_lx = agx_w62_moe_nvfp4_lx();
                if (w62_lx != 32u) {
                    opts.defines.push_back("MOE_M8_GRP_LX=" + std::to_string(w62_lx));
                }
            }
        }
        if (use_m24) {
            opts.defines.push_back("MOE_M24=1");
        }
        if (use_f32) {
            opts.defines.push_back("PREC_F32=1");
        }
        if (use_if16) {
            opts.defines.push_back("INTER_F16=1");
        }
        if (use_xf16) {
            opts.defines.push_back("MOE_X_F16=1");
        }
        if (use_mrg) {
            opts.defines.push_back("MERGED_GU=1");
        }
        if (use_bf16) {
            opts.defines.push_back("MOE_DOWN_BF16=1");
        }
        const uint32_t w47_pp   = agx_w47_pp_moe_mask();
        const bool     is_pp32  = (stage == 2u || stage == 3u) &&
                                  (eff_tile_m == AGX_MOE_GEMM_TILE_M || eff_tile_m == AGX_MOE_GEMM_TILE_M_MID) &&
                                  !use_rmmid;
        const bool     w47_tk64 = is_pp32 && has_fast_moe && ((w47_pp & 0x01u) != 0u);
        const bool     w48_pp   = w47_tk64 && ((agx_w48_pp_moe_mask() & 0x01u) != 0u);
        if (w47_tk64) {
            opts.defines.push_back("MOE_W47_TK64=1");
        }
        if (w48_pp) {
            opts.defines.push_back("MOE_W48_PP=1");
        }
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string prefix = (use_m1f16 || use_m8grp)
            ? "fused_moe_w41_s"
            : (use_m24
                ? "fused_moe_w15b_s"
                : ((tslot == 1u)
                    ? "fused_moe_w15_s"
                    : ((stage == 2u || stage == 3u || use_bf16) ? "fused_moe_w13_s" : "fused_moe_s")));
        const std::string kname = prefix + std::to_string(stage)
                                + "_w" + std::to_string(wm)
                                + (stage <= 1u ? ("_b" + std::to_string(bcap)) : "")
                                + (tslot == 1u ? "_m8" : (tslot == 2u ? "_m16" : ""))
                                + (use_dir ? "_dir" : "")
                                + (use_m1f16 ? "_m1f16" : "")
                                + (use_m8grp ? "_m8grp" : "")
                                + (use_m24 ? "_m24" : "")
                                + (use_f32 ? "_f32" : "")
                                + (use_if16 ? "_if16" : "")
                                + (use_xf16 ? "_xf16" : "")
                                + (use_mrg ? "_mrg" : "")
                                + (use_rmmid ? "_rmmid" : "")
                                + (use_ka ? "_ka" : "")
                                + (use_bf16 ? "_bf16" : "")
                                + (w48_pp ? "_tk64v5" : (w47_tk64 ? "_tk64v4" : ""))
                                + ((use_m8grp && w62_lx != 32u) ? ("_w62lx" + std::to_string(w62_lx)) : "")
                                + ((layout == AGX_WEIGHT_Q8_0_REPACKED && stage == 5u && (use_m1f16 || use_m8grp)) ? "_q8w64b"
                                   : (layout == AGX_WEIGHT_Q8_0_REPACKED && stage == 6u && (use_m8grp || use_m24)) ? "_q8w64" : "");
        *slot = agx_compiler_compile_file(
            r->compiler, kname.c_str(), "fused_moe_gate_up_situ_down.comp", opts);
    }
    return *slot;
}

static uint32_t agx_w42_qmv_wide_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W42_QMV_WIDE");
        if (!v || !*v) return 5u;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

static const agx_kernel * get_moe_w42_qmv_s5_kernel(agx_moe_runner * r, bool x_f16, bool merged_gu) {
    if (!r->compiler) return nullptr;
    const uint32_t xf = x_f16 ? 1u : 0u;
    const uint32_t mg = merged_gu ? 1u : 0u;
    const agx_kernel ** slot = &r->k_w42_qmv_s5[xf][mg];
    if (!*slot) {
        agx_compile_opts opts;
        opts.defines.push_back("QMV_MODE=0");
        opts.defines.push_back(std::string("MOE_X_F16=") + (x_f16 ? "1" : "0"));
        opts.defines.push_back(std::string("MERGED_GU=") + (merged_gu ? "1" : "0"));
        opts.push_constant_bytes = sizeof(agx_push_moe_exec);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        const std::string kname  = std::string("agx_w42v4_qmv_wide_s5_xf") + (x_f16 ? "1" : "0")
                                 + "_mrg" + (merged_gu ? "1" : "0");
        *slot = agx_compiler_compile_file(r->compiler, kname.c_str(), "agx_nvfp4_qmv_wide.comp", opts);
    }
    return *slot;
}

static const agx_kernel * get_moe_s3_atomic_kernel(agx_moe_runner *  r,
                                                   agx_weight_layout layout,
                                                   bool              inter_f16,
                                                   bool              k_aligned) {
    if (!r->compiler) return nullptr;
    const uint32_t wm = static_cast<uint32_t>(layout);
    if (wm >= AGX_MOE_WEIGHT_MODES) return nullptr;
    if (layout != AGX_WEIGHT_NVFP4_REPACKED && layout != AGX_WEIGHT_Q8_0_REPACKED) {
        return nullptr;
    }
    const uint32_t if16 = inter_f16 ? 1u : 0u;
    const uint32_t ka   = k_aligned ? 1u : 0u;
    const agx_kernel ** slot = &r->k_down_gemm_atomic[wm][if16][ka];
    if (!*slot) {
        const bool w47_tk64 = ((agx_w47_pp_moe_mask() & 0x01u) != 0u);
        const bool w48_pp   = w47_tk64 && ((agx_w48_pp_moe_mask() & 0x01u) != 0u);
        agx_compile_opts opts;
        opts.defines.push_back("WEIGHT_MODE=" + std::to_string(wm));
        opts.defines.push_back("INTER_F16=" + std::to_string(if16));
        opts.defines.push_back("MOE_K_ALIGNED=" + std::to_string(ka));
        if (w47_tk64) {
            opts.defines.push_back("MOE_W47_TK64=1");
        }
        if (w48_pp) {
            opts.defines.push_back("MOE_W48_PP=1");
        }
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        const std::string kname = "fused_moe_s3_atomic_w39i_w" + std::to_string(wm)
                                + (if16 ? "_if16" : "")
                                + (ka   ? "_ka"   : "")
                                + (w48_pp ? "_tk64v5" : (w47_tk64 ? "_tk64v4" : ""));
        *slot = agx_compiler_compile_file(r->compiler, kname.c_str(), "fused_moe_pp64.comp", opts);
    }
    return *slot;
}

agx_moe_runner * agx_moe_create(agx_drm_device * dev, agx_compiler * compiler) {
    if (!dev) {
        return nullptr;
    }
    auto * r = new agx_moe_runner();
    r->dev      = dev;
    r->compiler = compiler;
    if (!ensure_meta_bo(r, 512u) || !ensure_hidden_bo(r, 64u, 1152u) || !ensure_down_bo(r, 64u, 2304u, false)) {
        agx_moe_destroy(r);
        return nullptr;
    }
    return r;
}

void agx_moe_destroy(agx_moe_runner * r) {
    if (!r) return;
    if (r->meta_bo)   agx_bo_free(r->dev, r->meta_bo);
    if (r->hidden_bo) agx_bo_free(r->dev, r->hidden_bo);
    if (r->down_bo)   agx_bo_free(r->dev, r->down_bo);
    if (r->x_f16_bo)  agx_bo_free(r->dev, r->x_f16_bo);
    delete r;
}

bool agx_moe_precompile_inkling2(agx_moe_runner * r) {
    if (!r || !r->compiler) return false;
    bool ok = true;
    ok &= (get_bucket_kernel(r, 0u) != nullptr);
    ok &= (get_bucket_kernel(r, 1u) != nullptr);
    ok &= (get_bucket_kernel(r, 2u) != nullptr);
    ok &= (get_bucket_kernel(r, 3u) != nullptr);
    ok &= (get_bucket_kernel(r, 4u) != nullptr);
    ok &= (get_moe_cvt_f16_kernel(r) != nullptr);
    ok &= (get_moe_down_reduce_bf16_kernel(r) != nullptr);
    ok &= (get_moe_group_m8_kernel(r) != nullptr);
    ok &= (get_moe_down_reduce_f32_m8_kernel(r) != nullptr);
    ok &= (get_moe_down_reduce_bf16_sconv_kernel(r) != nullptr);
    ok &= (get_moe_down_sconv_f32_kernel(r) != nullptr);
    // Wave 42: Full-supertile contiguous-burst 32-ActSG M=1 NVFP4 s5
    ok &= (get_moe_w42_qmv_s5_kernel(r, true,  true) != nullptr);
    ok &= (get_moe_w42_qmv_s5_kernel(r, false, true) != nullptr);

    // Inkling 2 Mini hot kernel set (NVFP4 blk 0..19 + Q8_0 blk 20..23, repacked):
    // covers B=1 direct (s5/s6), Wave 15b M=2..4 2-stage direct (s5_m24/s6_m24, x_f16=0/1,
    // INTER_F16=1, 32 ActSGs), Wave 15 M=5..8 zero-bucket warp-ballot deduped 8M MMA
    // (s2_m8_dir/s3_m8_dir, x_f16=0/1, KA=1, IF16=1, BF16=1), bucketed 8M fallback,
    // and prefill 128T 32M pair-swizzled MMA (MOE_K_ALIGNED=1, MOE_DOWN_BF16=1).
    const agx_weight_layout layouts[] = {
        AGX_WEIGHT_NVFP4_REPACKED,
        AGX_WEIGHT_Q8_0_REPACKED,
    };
    for (agx_weight_layout wm : layouts) {
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u) != nullptr);
        ok &= (get_moe_exec_kernel(r, 6u, wm, 1u) != nullptr);
        // Wave 15b: M=1 2-stage direct fastpath (s5_m24 + 32-ActSG pipelined s6_m24)
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, true,  true, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, false, true, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 6u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, false, false, false, false, false, false, true) != nullptr);
        // Wave 41: M=1 ultra-lean FP16 s5 (GPR32<=44 -> FULL ActSG=32!) + M=2..8 Grouped s5/s6 (MOE_M8_GRP=1)
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, true,  true, false, false, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, false, true, false, false, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, true,  true, false, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 5u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, false, true, false, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 6u, wm, 1u, false, AGX_MOE_GEMM_TILE_M, true, false, false, false, false, false, false, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 4u, wm, 1u) != nullptr);
        ok &= (get_moe_exec_kernel(r, 0u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 1u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M, true, false, false, false, false, true) != nullptr);
        // Wave 15: M=5..8 zero-bucket direct-ballot deduped 8M MMA (128T, 4,096 B double-buf, KA=1, IF16=1, BF16=1)
        ok &= (get_moe_exec_kernel(r, 2u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML, true, true,  true,  false, true, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 2u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML, true, false, true,  false, true, false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 3u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML, true, false, false, false, true, true,  true) != nullptr);
        // Bucketed 8M MMA fallback (e.g. non-pow2 top_k or M*top_k > 64)
        ok &= (get_moe_exec_kernel(r, 2u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML, true, false, true,  false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 3u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML, true, false, false, false, true, true) != nullptr);
        // Prefill 32M MMA (128T 4-SG, exact 8,192 B SRAM, KA=1, BF16 down_bo)
        ok &= (get_moe_exec_kernel(r, 2u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M, true, true,  true,  false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 2u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M, true, false, true,  false, true) != nullptr);
        ok &= (get_moe_exec_kernel(r, 3u, wm, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M, true, false, false, false, true, true) != nullptr);
        // Wave 39i: SLC-pinned F32 weighted-accumulate s3 (kills 75.5 MB down_bo DRAM spill @ pp2048!)
        ok &= (get_moe_s3_atomic_kernel(r, wm, true, true) != nullptr);
    }
    if ((agx_w46_dspark_mask() & 0x2u) != 0u) {
        ok &= (get_moe_s6_m48_dedup_kernel(r) != nullptr);
        ok &= (get_moe_down_reduce_f32_m8_kernel(r) != nullptr);
    }
    return ok;
}

// ============================================================================
// Stage 5a: Bitonic / Histogram Bucketing Dispatch
// ============================================================================

static bool dispatch_bucket_internal(agx_moe_runner *           r,
                                     agx_cdm_stream *           stream,
                                     const agx_moe_stage_args & args,
                                     uint32_t                   max_vecmat_m,
                                     uint32_t                   gemm_min_m,
                                     uint32_t                   gemm_tile_m,
                                     agx_barrier_mode           post_barrier) {
    if (!r || !stream || args.n_tokens == 0 || args.top_k == 0 || args.n_expert == 0) {
        return false;
    }
    const size_t total_assigns = static_cast<size_t>(args.n_tokens) * args.top_k;
    if (!ensure_meta_bo(r, total_assigns)) {
        return false;
    }

    // Protect shared runner->meta_bo across consecutive MoE dispatches when no barrier intervened!
    moe_entry_barrier(r, stream);

    const bool use_bitonic = (total_assigns <= 64u);
    const agx_kernel * k_bkt = get_bucket_kernel(r, use_bitonic ? 0u : 1u);
    if (!k_bkt) {
        return false;
    }

    const uint64_t base_va = r->meta_bo->gpu_va;
    agx_push_moe_bucket pb = {};
    pb.topk_ids_va        = args.topk_ids_va;
    pb.topk_w_va          = args.topk_w_va;
    pb.header_va          = base_va;
    pb.vecmat_buckets_va  = base_va + r->off_vecmat_buckets;
    pb.gemm_tiles_va      = base_va + r->off_gemm_tiles;
    pb.sorted_tok_va      = base_va + r->off_sorted_tok;
    pb.sorted_kslot_va    = base_va + r->off_sorted_kslot;
    pb.sorted_w_va        = base_va + r->off_sorted_w;
    pb.moe_out_va         = args.moe_out_va;
    pb.skipped_slots_va   = base_va + r->off_skipped_slots;
    pb.n_tokens           = args.n_tokens;
    pb.top_k              = args.top_k;
    pb.n_expert           = args.n_expert;
    pb.n_ff               = args.n_ff;
    pb.n_embd             = args.n_embd;
    const uint32_t gu_vm_rows = (args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED) ? 4u : AGX_MOE_VECMAT_WG_PAIRS;
    const uint32_t dn_vm_rows = (args.down_layout    == AGX_WEIGHT_Q8_0_REPACKED) ? 8u : AGX_MOE_VECMAT_WG_OUT;
    pb.wg_gate_up_vecmat  = (args.n_ff   + gu_vm_rows - 1u) / gu_vm_rows;
    pb.wg_down_vecmat     = (args.n_embd + dn_vm_rows - 1u) / dn_vm_rows;
    pb.wg_gate_up_gemm    = (args.n_ff   + AGX_MOE_GEMM_WG_PAIRS - 1u) / AGX_MOE_GEMM_WG_PAIRS;
    pb.wg_down_gemm       = (args.n_embd + AGX_MOE_GEMM_WG_OUT   - 1u) / AGX_MOE_GEMM_WG_OUT;
    pb.max_vecmat_buckets = r->max_vecmat_buckets;
    pb.max_gemm_tiles     = r->max_gemm_tiles;
    pb.max_vecmat_m       = max_vecmat_m;
    pb.gemm_min_m         = gemm_min_m;
    pb.exp_scale0         = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
    pb.zero_elems         = args.n_tokens * args.n_embd;
    pb.ids_row_stride     = args.ids_row_stride ? args.ids_row_stride : args.top_k;
    pb.gemm_tile_m        = gemm_tile_m;
    pb.gemm_local_x       = 128u;

    if (!agx_cdm_dispatch(stream, k_bkt, 1u, 1u, 1u, &pb, sizeof(pb), post_barrier)) {
        return false;
    }
    moe_exit_record(r, stream);
    return true;
}

static bool moe_use_dspark_bcap8(uint32_t n_tokens, agx_weight_layout lay0, agx_weight_layout lay1) {
    const bool r0 = (lay0 == AGX_WEIGHT_NVFP4_REPACKED || lay0 == AGX_WEIGHT_Q8_0_REPACKED);
    const bool r1 = (lay1 == AGX_WEIGHT_NVFP4_REPACKED || lay1 == AGX_WEIGHT_Q8_0_REPACKED);
    return (n_tokens > AGX_MOE_VECMAT_MAX_M) && (n_tokens <= AGX_MOE_VECMAT_DSPARK_M) && r0 && r1;
}

bool agx_moe_dispatch_bucket(agx_moe_runner *           r,
                             agx_cdm_stream *           stream,
                             const agx_moe_stage_args & args,
                             agx_barrier_mode           post_barrier) {
    const bool use_b8      = moe_use_dspark_bcap8(args.n_tokens, args.gate_up_layout, args.down_layout);
    const uint32_t max_vm  = (args.n_tokens == 1u) ? 1u
                           : use_b8 ? AGX_MOE_VECMAT_DSPARK_M : AGX_MOE_VECMAT_MAX_M;
    const uint32_t gm_min  = (!use_b8 && args.n_tokens >= AGX_MOE_GEMM_MIN_M) ? AGX_MOE_GEMM_MIN_M : 0xFFFFFFFFu;
    return dispatch_bucket_internal(r, stream, args, max_vm, gm_min, AGX_MOE_GEMM_TILE_M, post_barrier);
}

// ============================================================================
// Direct 2-Stage MoE (`PASS_STAGE=5 -> PASS_STAGE=6`, M = 1..4):
//   - Strictly 2 dispatches + 1 STRONG_USC barrier (zero bucketing, zero zero-fill,
//     zero indirect grids, zero down_bo/down_reduce, zero atomics, 0-ULP wsum).
//   - M == 1: 100% untouched original `s5/s6` (`tg128` bit-identical).
//   - M = 2..4 (repacked NVFP4/Q8_0, pow2 top_k <= 8): Wave 15b `MOE_M24=1`
//     (2-way ballot-deduped s5 + 32-ActSG software-pipelined s6, FP16 X & moe_inter).
//   - M = 2..4 (non-repacked / fallback): untouched `s5/s6` with `SWAP_XZ`.
// ============================================================================

// ============================================================================
// Wave 41: True Unique-Expert Weight-Sharing M = 2..8 Grouped MoE (`MOE_M8_GRP=1`)
//   - 1-WG (32T) `moe_group_m8_w41` deduplicates M*top_k <= 64 slots into n_uniq
//     groups (each up to 8 slots) in SLC `meta_bo` (~0.15 us, 1 KB table).
//   - Indirect `s5` launches ONLY `n_uniq` WGs along X -> reads each unique
//     expert's `gate_up` weights EXACTLY ONCE across all 1..8 tokens!
//   - Indirect `s6` launches ONLY `n_uniq` WGs along X (32T NVFP4 / 128T Q8_0,
//     0 SRAM, 0 barriers, 0 atomics) -> reads each unique expert's `down` weights
//     EXACTLY ONCE across all 1..8 tokens -> writes SLC F32 `down_bo`.
//   - 32T `moe_down_reduce_f32_m8_w41` does exact 0-ULP sequential FP32 wsum!
// ============================================================================

static bool moe_m8_grp_enabled(uint32_t n_tokens, bool is_q4k = false) {
    static const int env_mode = []() -> int {
        const char * env = std::getenv("GGML_AGX_MOE_M8_GRP");
        if (!env || !*env) return -1;
        return (env[0] == '1') ? 1 : 0;
    }();
    if (env_mode >= 0) {
        return env_mode != 0;
    }
    if (is_q4k) {
        return (n_tokens >= 2u && n_tokens <= 8u);
    }
    if ((agx_w51_moe_mask() & 0x04u) != 0u) {
        return (n_tokens >= 4u && n_tokens <= 8u);
    }
    return ((agx_w50_m48_mask() & 0x04u) != 0u) && (n_tokens >= 6u && n_tokens <= 8u);
}

bool agx_moe_prepare_m8_grp(agx_moe_runner *      r,
                            uint32_t              n_tokens,
                            uint32_t              n_embd,
                            uint32_t              n_ff,
                            uint32_t              top_k,
                            agx_weight_layout     gate_up_layout,
                            agx_weight_layout     down_layout,
                            agx_moe_m8_grp_meta * out_meta) {
    const bool is_m28_grp = (gate_up_layout == AGX_WEIGHT_Q4_K || down_layout == AGX_WEIGHT_Q4_K ||
                             gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED || down_layout == AGX_WEIGHT_Q4_0_REPACKED ||
                             gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR   || down_layout == AGX_WEIGHT_Q4_K_PLANAR ||
                             gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED || down_layout == AGX_WEIGHT_Q8_0_REPACKED);
    if (!r || !out_meta || !moe_m8_grp_enabled(n_tokens, is_m28_grp) ||
        n_tokens < 2u || n_tokens > 8u || (n_embd & 3u) != 0u) {
        return false;
    }
    const bool is_fast_gu = (gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                             gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED  ||
                             (gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED && (n_embd & 63u) == 0u) ||
                             ((gate_up_layout == AGX_WEIGHT_Q4_K || gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) && (n_embd & 255u) == 0u));
    const bool is_fast_dn = (down_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                             down_layout == AGX_WEIGHT_Q8_0_REPACKED  ||
                             (down_layout == AGX_WEIGHT_Q4_0_REPACKED && (n_ff & 63u) == 0u) ||
                             ((down_layout == AGX_WEIGHT_Q4_K || down_layout == AGX_WEIGHT_Q4_K_PLANAR) && (n_ff & 255u) == 0u));
    if (!is_fast_gu || !is_fast_dn) {
        return false;
    }
    const size_t total_assigns = static_cast<size_t>(n_tokens) * top_k;
    if (total_assigns > 64u) {
        return false;
    }
    if (!ensure_meta_bo(r, 512u) || !ensure_down_bo(r, std::max<size_t>(total_assigns, 64u), n_embd, false)) {
        return false;
    }
    const uint32_t nv_lx       = agx_w62_moe_nvfp4_lx();
    const uint32_t nv_rows     = nv_lx >> 1u;
    const bool     gu_st4      = (gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED || gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED);
    const bool     dn_st4      = (down_layout    == AGX_WEIGHT_NVFP4_REPACKED || down_layout    == AGX_WEIGHT_Q4_0_REPACKED);
    const uint32_t gu_pairs_wg = gu_st4 ? nv_rows
                               : (gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) ? 32u
                               : (gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED) ? 4u : 8u;
    const uint32_t dn_rows_wg  = dn_st4 ? nv_rows
                               : (down_layout    == AGX_WEIGHT_Q4_K_PLANAR || down_layout == AGX_WEIGHT_Q8_0_REPACKED) ? 32u
                               : (down_layout    == AGX_WEIGHT_Q4_K)        ? 16u : 8u;
    out_meta->header_va  = r->meta_bo->gpu_va;
    out_meta->groups_va  = r->meta_bo->gpu_va + r->off_vecmat_buckets;
    out_meta->down_bo_va = r->down_bo->gpu_va;
    out_meta->gu_grid_z  = (n_ff   + gu_pairs_wg - 1u) / gu_pairs_wg;
    out_meta->dn_grid_z  = (n_embd + dn_rows_wg  - 1u) / dn_rows_wg;
    out_meta->s5_lx      = gu_st4 ? nv_lx : 128u;
    out_meta->s6_lx      = dn_st4 ? nv_lx : ((down_layout == AGX_WEIGHT_Q4_K_PLANAR) ? 32u : 128u);
    return true;
}

static bool try_dispatch_grouped_m8(agx_moe_runner *           r,
                                    agx_cdm_stream *           stream,
                                    const agx_moe_stage_args & args,
                                    uint64_t                   inter_va,
                                    agx_barrier_mode           post_barrier,
                                    bool *                     out_ok) {
    const bool is_m28_grp = (args.gate_up_layout == AGX_WEIGHT_Q4_K || args.down_layout == AGX_WEIGHT_Q4_K ||
                             args.gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED || args.down_layout == AGX_WEIGHT_Q4_0_REPACKED ||
                             args.gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR   || args.down_layout == AGX_WEIGHT_Q4_K_PLANAR ||
                             args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED || args.down_layout == AGX_WEIGHT_Q8_0_REPACKED);
    if (!moe_m8_grp_enabled(args.n_tokens, is_m28_grp) || args.n_tokens < 2u || args.n_tokens > 8u ||
        args.post_conv_desc_va != 0ull || (args.n_embd & 3u) != 0u) {
        return false;
    }
    const size_t total_assigns = static_cast<size_t>(args.n_tokens) * args.top_k;
    if (total_assigns > 64u) {
        return false;
    }
    if (!ensure_meta_bo(r, 512u) || !ensure_down_bo(r, std::max<size_t>(total_assigns, 64u), args.n_embd, false)) {
        return false;
    }

    const bool merged_gu = (args.gate_up_va != 0);
    const agx_kernel * k_grp = get_moe_group_m8_kernel(r);
    const agx_kernel * k_gu  = get_moe_exec_kernel(
        r, 5u, args.gate_up_layout, 1u, false, AGX_MOE_GEMM_TILE_M,
        /*inter_f16=*/true, /*x_f16=*/args.x_is_f16, /*merged_gu=*/merged_gu,
        false, false, false, false, /*moe_m24=*/false, /*moe_m8_grp=*/true);
    const agx_kernel * k_dn  = get_moe_exec_kernel(
        r, 6u, args.down_layout, 1u, false, AGX_MOE_GEMM_TILE_M,
        /*inter_f16=*/true, false, false, false, false, false, false, /*moe_m24=*/false, /*moe_m8_grp=*/true);
    const agx_kernel * k_red = get_moe_down_reduce_f32_m8_kernel(r);
    if (!k_grp || !k_gu || !k_dn || !k_red) {
        *out_ok = false;
        return true;
    }

    moe_entry_barrier(r, stream);

    const uint32_t ids_stride = args.ids_row_stride ? args.ids_row_stride : args.top_k;
    const uint64_t base_va    = r->meta_bo->gpu_va;
    const uint64_t groups_va  = base_va + r->off_vecmat_buckets;

    const uint32_t nv_lx       = agx_w62_moe_nvfp4_lx();
    const uint32_t nv_rows     = nv_lx >> 1u;
    const bool     gu_st4      = (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED || args.gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED);
    const bool     dn_st4      = (args.down_layout    == AGX_WEIGHT_NVFP4_REPACKED || args.down_layout    == AGX_WEIGHT_Q4_0_REPACKED);
    const uint32_t gu_pairs_wg = gu_st4 ? nv_rows
                               : (args.gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) ? 32u
                               : (args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED) ? 4u : 8u;
    const uint32_t dn_rows_wg  = dn_st4 ? nv_rows
                               : (args.down_layout == AGX_WEIGHT_Q4_K_PLANAR || args.down_layout == AGX_WEIGHT_Q8_0_REPACKED) ? 32u
                               : (args.down_layout == AGX_WEIGHT_Q4_K)        ? 16u : 8u;
    const uint32_t gu_grid_z   = (args.n_ff   + gu_pairs_wg - 1u) / gu_pairs_wg;
    const uint32_t dn_grid_z   = (args.n_embd + dn_rows_wg  - 1u) / dn_rows_wg;
    const uint32_t s5_lx       = gu_st4 ? nv_lx : 128u;
    const uint32_t s6_lx       = dn_st4 ? nv_lx : ((args.down_layout == AGX_WEIGHT_Q4_K_PLANAR) ? 32u : 128u);

    // 1. 1-WG (32T/64T) unique-expert grouping -> SLC groups[n_uniq] + indirect grids
    //    Wave 61: skipped when hm3_rtr last-WG epilogue already precomputed meta_bo!
    if (!args.grp_precomputed) {
        agx_push_moe_group_m8 pg = {};
        pg.topk_ids_va    = args.topk_ids_va;
        pg.header_va      = base_va;
        pg.groups_va      = groups_va;
        pg.n_tokens       = args.n_tokens;
        pg.top_k          = args.top_k;
        pg.n_expert       = args.n_expert;
        pg.ids_row_stride = ids_stride;
        pg.gu_grid_z      = gu_grid_z;
        pg.dn_grid_z      = dn_grid_z;
        pg.s5_lx          = s5_lx;
        pg.s6_lx          = s6_lx;
        if (!agx_cdm_dispatch(stream, k_grp, 1u, 1u, 1u, &pg, sizeof(pg), AGX_BARRIER_STRONG_USC)) {
            *out_ok = false;
            return true;
        }
        if (r->mk_prof) {
            r->mk_prof->mode = "grp";
            if (!agx_moe_prof_flush(stream, &r->mk_prof->grp_ns)) {
                *out_ok = false;
                return true;
            }
        }
    } else if (r->mk_prof) {
        r->mk_prof->mode = "grp";
    }

    uint32_t act_flags = AGX_MOE_FLAG_INTER_F16;
    if (args.act_op == AGX_MOE_ACT_SILU) act_flags |= AGX_MOE_FLAG_ACT_SILU;
    if (args.act_op == AGX_MOE_ACT_GELU) act_flags |= AGX_MOE_FLAG_ACT_GELU;
    if (!merged_gu)                      act_flags |= AGX_MOE_FLAG_SEPARATE_GU;
    if (args.x_is_f16)                   act_flags |= AGX_MOE_FLAG_X_F16;

    // 2. Indirect Stage 5 (`n_uniq` WGs): single-read Gate+Up + SiTU -> FP16 moe_inter
    agx_push_moe_exec p_gu = {};
    p_gu.header_va        = base_va;
    p_gu.buckets_va       = groups_va;
    p_gu.x_va             = args.ffn_x_va;
    p_gu.w_gate_va        = merged_gu ? args.gate_up_va : args.gate_va;
    p_gu.w_up_va          = merged_gu ? args.gate_up_va : args.up_va;
    p_gu.y_va             = inter_va;
    p_gu.w_slice_B        = args.gate_up_slice_B;
    p_gu.K                = args.n_embd;
    p_gu.N                = args.n_ff;
    p_gu.n_ff             = args.n_expert;
    p_gu.top_k            = args.top_k;
    p_gu.flags            = act_flags;
    p_gu.situ_beta        = args.situ_beta;
    p_gu.situ_linear_beta = args.situ_linear_beta;
    p_gu.ids_row_stride   = ids_stride;
    p_gu.w_scale_va       = args.gate_up_scale_va;
    if (!agx_cdm_dispatch_indirect(
            stream, k_gu,
            base_va + offsetof(agx_moe_bucket_header, grid_gate_up_vecmat),
            &p_gu, sizeof(p_gu), AGX_BARRIER_STRONG_USC)) {
        *out_ok = false;
        return true;
    }
    if (r->mk_prof && !agx_moe_prof_flush(stream, &r->mk_prof->s5_ns)) {
        *out_ok = false;
        return true;
    }

    // 3. Indirect Stage 6 (`n_uniq` WGs): single-read Down -> SLC F32 down_bo[slot, N]
    agx_push_moe_exec p_dn = {};
    p_dn.header_va        = base_va;
    p_dn.buckets_va       = groups_va;
    p_dn.x_va             = inter_va;
    p_dn.w_gate_va        = args.down_va;
    p_dn.y_va             = r->down_bo->gpu_va;
    p_dn.w_slice_B        = args.down_slice_B;
    p_dn.K                = args.n_ff;
    p_dn.N                = args.n_embd;
    p_dn.n_ff             = args.n_expert;
    p_dn.top_k            = args.top_k;
    p_dn.flags            = AGX_MOE_FLAG_X_F16;
    p_dn.ids_row_stride   = ids_stride;
    p_dn.w_scale_va       = args.down_scale_va;
    const agx_barrier_mode dn_bar = args.skip_down_reduce ? post_barrier : AGX_BARRIER_STRONG_USC;
    if (!agx_cdm_dispatch_indirect(
            stream, k_dn,
            base_va + offsetof(agx_moe_bucket_header, grid_down_vecmat),
            &p_dn, sizeof(p_dn), dn_bar)) {
        *out_ok = false;
        return true;
    }
    if (r->mk_prof && !agx_moe_prof_flush(stream, &r->mk_prof->s6_ns)) {
        *out_ok = false;
        return true;
    }

    if (args.skip_down_reduce) {
        moe_exit_record(r, stream);
        *out_ok = true;
        return true;
    }

    // 4. 32T Exact 0-ULP sequential FP32 weighted-sum reduce [+ res_va] -> moe_out
    agx_push_moe_bucket pr = {};
    pr.topk_ids_va       = args.topk_ids_va;
    pr.topk_w_va         = args.topk_w_va;
    pr.vecmat_buckets_va = r->down_bo->gpu_va;
    pr.gemm_tiles_va     = args.accumulate_out ? args.moe_out_va : args.res_va;
    pr.moe_out_va        = args.moe_out_va;
    pr.n_tokens          = args.n_tokens;
    pr.top_k             = args.top_k;
    pr.n_expert          = args.n_expert;
    pr.n_embd            = args.n_embd;
    pr.exp_scale0        = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
    pr.ids_row_stride    = ids_stride;
    const uint32_t red_gx = ((args.n_embd >> 2u) + 31u) / 32u;
    const bool ok = agx_cdm_dispatch(stream, k_red, red_gx, args.n_tokens, 1u,
                                     &pr, sizeof(pr), post_barrier);
    if (ok && r->mk_prof && !agx_moe_prof_flush(stream, &r->mk_prof->reduce_ns)) {
        *out_ok = false;
        return true;
    }
    if (ok) {
        moe_exit_record(r, stream);
    }
    *out_ok = ok;
    return true;
}

static bool try_dispatch_direct_s56(agx_moe_runner *           r,
                                    agx_cdm_stream *           stream,
                                    const agx_moe_stage_args & args,
                                    agx_barrier_mode           post_barrier,
                                    bool *                     out_ok) {
    const bool nvfp4_merged_ok =
        (args.gate_up_va == 0) ||
        (args.gate_up_layout != AGX_WEIGHT_NVFP4_REPACKED && args.gate_up_layout != AGX_WEIGHT_Q4_0_REPACKED) ||
        ((args.n_ff & 15u) == 0u);

    const bool accum_conflict = args.accumulate_out && args.res_va != 0 && args.res_va != args.moe_out_va;
    if (args.n_tokens == 0u || args.n_tokens > 8u || accum_conflict || !nvfp4_merged_ok) {
        return false;
    }

    const size_t total_assigns  = static_cast<size_t>(args.n_tokens) * args.top_k;
    const bool   is_repacked_gu = (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                   args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool   is_repacked_dn = (args.down_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                   args.down_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool   is_q40_gu      = (args.gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED) &&
                                  (args.n_embd >= 64u && (args.n_embd & 63u) == 0u);
    const bool   is_q40_dn      = (args.down_layout == AGX_WEIGHT_Q4_0_REPACKED) &&
                                  (args.n_ff >= 64u && (args.n_ff & 63u) == 0u);
    const bool   is_q4k_gu      = (args.gate_up_layout == AGX_WEIGHT_Q4_K || args.gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) &&
                                  ((args.n_embd & 255u) == 0u) &&
                                  (((args.gate_up_va ? args.gate_up_va : (args.gate_va | args.up_va)) & 15ull) == 0ull);
    const bool   is_q4k_dn      = (args.down_layout == AGX_WEIGHT_Q4_K || args.down_layout == AGX_WEIGHT_Q4_K_PLANAR) &&
                                  ((args.n_ff & 255u) == 0u) &&
                                  ((args.down_va & 15ull) == 0ull);
    const bool   is_q4_any      = is_q4k_gu || is_q4k_dn || is_q40_gu || is_q40_dn;
    const bool   q4_m28_ok      = (args.n_tokens == 1u) ||
                                  (moe_m8_grp_enabled(args.n_tokens, true) &&
                                   args.post_conv_desc_va == 0ull && (args.n_embd & 3u) == 0u);
    const bool   pow2_k         = (args.top_k != 0u) && ((args.top_k & (args.top_k - 1u)) == 0u);

    const bool use_m24 =
        (args.n_tokens >= 1u && args.n_tokens <= 8u) &&
        (is_repacked_gu || is_q4k_gu || is_q40_gu) && (is_repacked_dn || is_q4k_dn || is_q40_dn) &&
        (!is_q4_any || q4_m28_ok) &&
        pow2_k && (args.top_k <= 8u) && (total_assigns <= 64u) &&
        ((args.n_embd & 15u) == 0u) && ((args.n_ff & 15u) == 0u) &&
        ((args.ffn_x_va & 15ull) == 0ull) &&
        (args.gate_up_layout != AGX_WEIGHT_NVFP4_REPACKED || (args.n_embd >= 64u && (args.n_embd & 63u) == 0u)) &&
        (args.down_layout    != AGX_WEIGHT_NVFP4_REPACKED || (args.n_ff   >= 64u && (args.n_ff   & 63u) == 0u));

    if (!use_m24 && (args.n_tokens > 8u || args.x_is_f16)) {
        return false;
    }

    const size_t inter_elem_B = use_m24 ? sizeof(uint16_t) : sizeof(float);
    const size_t inter_bytes  = total_assigns * static_cast<size_t>(args.n_ff) * inter_elem_B;
    uint64_t inter_va = 0;
    if (args.moe_inter_va != 0 && inter_bytes <= AGX_SLC_ARENA_MOE_INTER_BYTES &&
        (!use_m24 || (args.moe_inter_va & 15ull) == 0ull)) {
        inter_va = args.moe_inter_va;
    } else {
        // Protect shared runner->hidden_bo across consecutive calls when no barrier intervened!
        moe_entry_barrier(r, stream);
        if (!ensure_hidden_bo(r, total_assigns, args.n_ff, use_m24)) {
            *out_ok = false;
            return true;
        }
        inter_va = r->hidden_bo->gpu_va;
    }

    // Wave 41: M = 2..8 True Unique-Expert Weight-Sharing s5/s6 (MOE_M8_GRP=1)
    if (use_m24 && args.n_tokens >= 2u) {
        if (try_dispatch_grouped_m8(r, stream, args, inter_va, post_barrier, out_ok)) {
            return true;
        }
    }

    const bool merged_gu = (args.gate_up_va != 0);
    const uint32_t w42_mask = agx_w42_qmv_wide_mask();
    const bool use_w42_s5 = ((w42_mask & 1u) != 0u) && use_m24 && (args.n_tokens == 1u) &&
                            (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED) &&
                            (!merged_gu || (args.n_ff & 31u) == 0u);
    const bool use_m1_s5 = !use_w42_s5 && use_m24 && (args.n_tokens == 1u);
    const agx_kernel * k_gu = use_w42_s5
        ? get_moe_w42_qmv_s5_kernel(r, args.x_is_f16, merged_gu)
        : (use_m1_s5
            ? get_moe_exec_kernel(r, 5u, args.gate_up_layout, 1u, false, AGX_MOE_GEMM_TILE_M,
                                  /*inter_f16=*/true, /*x_f16=*/args.x_is_f16, /*merged_gu=*/merged_gu,
                                  false, false, false, false, /*moe_m24=*/false, /*moe_m8_grp=*/false, /*moe_m1_f16=*/true)
            : (use_m24
                ? get_moe_exec_kernel(r, 5u, args.gate_up_layout, 1u, false, AGX_MOE_GEMM_TILE_M,
                                      /*inter_f16=*/true, /*x_f16=*/args.x_is_f16, /*merged_gu=*/merged_gu,
                                      false, false, false, false, /*moe_m24=*/true)
                : get_moe_exec_kernel(r, 5u, args.gate_up_layout, 1u)));
    const agx_kernel * k_dn = use_m24
        ? get_moe_exec_kernel(r, 6u, args.down_layout, 1u, false, AGX_MOE_GEMM_TILE_M,
                              /*inter_f16=*/true, false, false, false, false, false, false, /*moe_m24=*/true)
        : get_moe_exec_kernel(r, 6u, args.down_layout, 1u);
    if (!k_gu || !k_dn) {
        *out_ok = false;
        return true;
    }

    const bool swap_xz = use_m24 || (args.n_tokens >= 2u);
    uint32_t act_flags = 0u;
    if (args.act_op == AGX_MOE_ACT_SILU) act_flags |= AGX_MOE_FLAG_ACT_SILU;
    if (args.act_op == AGX_MOE_ACT_GELU) act_flags |= AGX_MOE_FLAG_ACT_GELU;
    if (!merged_gu)                      act_flags |= AGX_MOE_FLAG_SEPARATE_GU;
    if (swap_xz)                         act_flags |= AGX_MOE_FLAG_SWAP_XZ;
    if (use_m24) {
        act_flags |= AGX_MOE_FLAG_INTER_F16;
        if (args.x_is_f16) act_flags |= AGX_MOE_FLAG_X_F16;
    }

    const uint32_t ids_stride = args.ids_row_stride ? args.ids_row_stride : args.top_k;

    // Stage 2 (PASS_STAGE=5): Direct Fused Gate+Up + In-Register SiTU -> SLC moe_inter
    agx_push_moe_exec p_gu = {};
    p_gu.header_va        = use_m24 ? static_cast<uint64_t>(args.n_tokens) : 0ull;
    p_gu.buckets_va       = args.topk_ids_va;
    p_gu.x_va             = args.ffn_x_va;
    p_gu.w_gate_va        = merged_gu ? args.gate_up_va : args.gate_va;
    p_gu.w_up_va          = merged_gu ? args.gate_up_va : args.up_va;
    p_gu.y_va             = inter_va;
    p_gu.w_slice_B        = args.gate_up_slice_B;
    p_gu.K                = args.n_embd;
    p_gu.N                = args.n_ff;
    p_gu.n_ff             = args.n_expert;
    p_gu.top_k            = args.top_k;
    p_gu.flags            = act_flags;
    p_gu.situ_beta        = args.situ_beta;
    p_gu.situ_linear_beta = args.situ_linear_beta;
    p_gu.w_scale_va       = args.gate_up_scale_va;
    p_gu.ids_row_stride   = ids_stride;

    const bool q8_m1_rowmaj  = use_m1_s5 && (args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const uint32_t gu_pairs_wg = use_w42_s5 ? 32u
                               : q8_m1_rowmaj ? 4u
                               : (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED || args.gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED) ? 16u
                               : ((args.gate_up_layout == AGX_WEIGHT_Q4_K || args.gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) && use_m24) ? 8u
                               : (args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED)  ? 8u
                                                                                    : 4u;
    const uint32_t gu_grid_x = (args.n_ff + gu_pairs_wg - 1u) / gu_pairs_wg;
    const uint32_t gu_gx     = (use_w42_s5 || q8_m1_rowmaj) ? gu_grid_x : (use_m24 ? static_cast<uint32_t>(total_assigns) : (swap_xz ? args.n_tokens : gu_grid_x));
    const uint32_t gu_gy     = use_m24 ? 1u : args.top_k;
    const uint32_t gu_gz     = (use_w42_s5 || q8_m1_rowmaj) ? args.top_k : (swap_xz ? gu_grid_x : args.n_tokens);
    if (!agx_cdm_dispatch(stream, k_gu, gu_gx, gu_gy, gu_gz,
                          &p_gu, sizeof(p_gu), AGX_BARRIER_STRONG_USC)) {
        *out_ok = false;
        return true;
    }
    if (r->mk_prof && !agx_moe_prof_flush(stream, &r->mk_prof->s5_ns)) {
        *out_ok = false;
        return true;
    }

    // Stage 3 (PASS_STAGE=6): Wave 46 Direct Zero-Indirect 4-Way Warp-Ballot Deduped Down (M=2..8 NVFP4)
    //   - Cuts W_down DRAM reads by ~40% at M=4 and ~55% at M=8 vs w15b_s6_m24, zero meta_bo / zero indirect!
    //   - Reserves down_bo for max(total_assigns, 64) so gpu_va never reallocates across M=2..8 (CDM replay safe!)
    const bool use_w46_s6_dedup =
        ((agx_w46_dspark_mask() & 0x2u) != 0u) &&
        use_m24 &&
        (args.n_tokens >= 2u && args.n_tokens <= 8u) &&
        (args.down_layout == AGX_WEIGHT_NVFP4_REPACKED) &&
        (args.post_conv_desc_va == 0ull) &&
        ((args.n_embd & 3u) == 0u);
    if (use_w46_s6_dedup) {
        const agx_kernel * k_s6_d = get_moe_s6_m48_dedup_kernel(r);
        const agx_kernel * k_red  = get_moe_down_reduce_f32_m8_kernel(r);
        if (k_s6_d && k_red && ensure_down_bo(r, std::max<size_t>(total_assigns, 64u), args.n_embd, false)) {
            agx_push_moe_exec p_dn = {};
            p_dn.header_va      = static_cast<uint64_t>(args.n_tokens);
            p_dn.buckets_va     = args.topk_ids_va;
            p_dn.x_va           = inter_va;
            p_dn.w_gate_va      = args.down_va;
            p_dn.y_va           = r->down_bo->gpu_va;
            p_dn.w_slice_B      = args.down_slice_B;
            p_dn.K              = args.n_ff;
            p_dn.N              = args.n_embd;
            p_dn.n_ff           = args.n_expert;
            p_dn.top_k          = args.top_k;
            p_dn.flags          = AGX_MOE_FLAG_X_F16;
            p_dn.ids_row_stride = ids_stride;
            p_dn.w_scale_va     = args.down_scale_va;
            const uint32_t dn_grid_z = (args.n_embd + 15u) / 16u;
            if (!agx_cdm_dispatch(stream, k_s6_d, static_cast<uint32_t>(total_assigns), 1u, dn_grid_z,
                                  &p_dn, sizeof(p_dn), AGX_BARRIER_STRONG_USC)) {
                *out_ok = false;
                return true;
            }
            if (r->mk_prof) {
                r->mk_prof->mode = "s56d";
                if (!agx_moe_prof_flush(stream, &r->mk_prof->s6_ns)) {
                    *out_ok = false;
                    return true;
                }
            }
            agx_push_moe_bucket pr = {};
            pr.topk_ids_va       = args.topk_ids_va;
            pr.topk_w_va         = args.topk_w_va;
            pr.vecmat_buckets_va = r->down_bo->gpu_va;
            pr.gemm_tiles_va     = args.accumulate_out ? args.moe_out_va : args.res_va;
            pr.moe_out_va        = args.moe_out_va;
            pr.n_tokens          = args.n_tokens;
            pr.top_k             = args.top_k;
            pr.n_expert          = args.n_expert;
            pr.n_embd            = args.n_embd;
            pr.exp_scale0        = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
            pr.ids_row_stride    = ids_stride;
            const uint32_t red_gx = ((args.n_embd >> 2u) + 31u) / 32u;
            const bool ok = agx_cdm_dispatch(stream, k_red, red_gx, args.n_tokens, 1u,
                                             &pr, sizeof(pr), post_barrier);
            if (ok && r->mk_prof && !agx_moe_prof_flush(stream, &r->mk_prof->reduce_ns)) {
                *out_ok = false;
                return true;
            }
            if (ok) {
                moe_exit_record(r, stream);
            }
            *out_ok = ok;
            return true;
        }
    }

    // Stage 3 (PASS_STAGE=6): Direct Fused Down + Exact Sequential Weighted-Sum [+ res_va] -> moe_out
    // Wave 38B: When M==1 && use_m24 && post_conv_desc_va != 0, s6 fuses ffn_post_conv + residual + cell_va[3] rollback!
    agx_push_moe_exec p_dn = {};
    p_dn.header_va        = (args.n_tokens == 1u && use_m24) ? args.post_conv_desc_va : 0ull;
    p_dn.buckets_va       = args.topk_ids_va;
    p_dn.sorted_w_va      = args.topk_w_va;
    p_dn.x_va             = inter_va;
    p_dn.w_gate_va        = args.down_va;
    p_dn.w_up_va          = args.accumulate_out ? args.moe_out_va : args.res_va;
    p_dn.y_va             = args.moe_out_va;
    p_dn.w_slice_B        = args.down_slice_B;
    p_dn.K                = args.n_ff;
    p_dn.N                = args.n_embd;
    p_dn.n_ff             = args.n_expert;
    p_dn.top_k            = args.top_k;
    p_dn.flags            = (swap_xz ? AGX_MOE_FLAG_SWAP_XZ : 0u) | (use_m24 ? AGX_MOE_FLAG_X_F16 : 0u);
    p_dn.situ_beta        = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
    p_dn.ids_row_stride   = ids_stride;
    p_dn.w_scale_va       = args.down_scale_va;

    const uint32_t dn_rows_wg = (args.down_layout == AGX_WEIGHT_NVFP4_REPACKED || args.down_layout == AGX_WEIGHT_Q4_0_REPACKED) ? 16u
                              : (args.down_layout == AGX_WEIGHT_Q4_K_PLANAR && use_m24) ? 8u
                              : ((args.down_layout == AGX_WEIGHT_Q4_K || args.down_layout == AGX_WEIGHT_Q8_0_REPACKED) && use_m24) ? 4u
                              : (args.down_layout == AGX_WEIGHT_Q8_0_REPACKED)  ? 2u
                                                                                : 1u;
    const uint32_t dn_grid_x = (args.n_embd + dn_rows_wg - 1u) / dn_rows_wg;
    const uint32_t dn_gx     = swap_xz ? args.n_tokens : dn_grid_x;
    const uint32_t dn_gz     = swap_xz ? dn_grid_x     : args.n_tokens;
    const bool ok = agx_cdm_dispatch(stream, k_dn, dn_gx, 1u, dn_gz,
                                     &p_dn, sizeof(p_dn), post_barrier);
    if (ok && r->mk_prof) {
        r->mk_prof->mode = "s56";
        if (!agx_moe_prof_flush(stream, &r->mk_prof->s6_ns)) {
            *out_ok = false;
            return true;
        }
    }
    if (ok && inter_va != args.moe_inter_va) {
        moe_exit_record(r, stream);
    }
    *out_ok = ok;
    return true;
}

// ============================================================================
// Wave 15: Zero-Bucket Warp-Ballot Deduplicated 8M MMA MoE (M = 5..8, M*top_k <= 64)
//   - Proven +3.0 t/s win on Batch 8x (M=5..8); M=2..4 stays on 2-stage s5/s6!
//   - ZERO moe_bitonic_bucket, ZERO meta_bo, ZERO indirect grid, ZERO atomics!
//   - Deduplicates shared experts across M=5..8 tokens inside s2_m8_dir & s3_m8_dir
//     via 2x subgroupBallot -> reads each unique expert W_gate/W_up & W_down ONCE
//     from DRAM with hardware 8x8 coopmat MMA (128T, 4,096 B double-buf, 28 ActSGs/core).
//   - FP16 moe_inter (in SLC arena or hidden_bo) + BF16 down_bo + 32T down_reduce_bf16
//     (exact 0-ULP sequential precise-float wsum + optional res_va / accumulate_out).
// ============================================================================

static bool try_dispatch_direct_m8(agx_moe_runner *           r,
                                   agx_cdm_stream *           stream,
                                   const agx_moe_stage_args & args,
                                   bool                       skip_down_reduce,
                                   agx_barrier_mode           post_barrier,
                                   bool *                     out_ok) {
    const bool is_repacked_gu = (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                 args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool is_repacked_dn = (args.down_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                 args.down_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const size_t total_assigns = static_cast<size_t>(args.n_tokens) * args.top_k;
    const bool pow2_k          = (args.top_k != 0u) && ((args.top_k & (args.top_k - 1u)) == 0u);
    const bool accum_conflict  = args.accumulate_out && args.res_va != 0 && args.res_va != args.moe_out_va;

    if (args.n_tokens < 5u || args.n_tokens > 8u ||
        !pow2_k || total_assigns > 64u ||
        !is_repacked_gu || !is_repacked_dn || accum_conflict ||
        (args.n_embd & 3u) != 0u || (args.n_ff & 3u) != 0u ||
        (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED && (args.n_embd < 64u || (args.n_embd & 63u) != 0u)) ||
        (args.down_layout    == AGX_WEIGHT_NVFP4_REPACKED && (args.n_ff   < 64u || (args.n_ff   & 63u) != 0u))) {
        return false;
    }

    // Protect runner->down_bo (and hidden_bo if used) across back-to-back MoE calls without intervening barrier
    moe_entry_barrier(r, stream);

    const size_t inter_bytes = total_assigns * static_cast<size_t>(args.n_ff) * sizeof(uint16_t);
    uint64_t inter_va = 0;
    if (args.moe_inter_va != 0 && inter_bytes <= AGX_SLC_ARENA_MOE_INTER_BYTES) {
        inter_va = args.moe_inter_va;
    } else {
        if (!ensure_hidden_bo(r, total_assigns, args.n_ff, true)) {
            *out_ok = false;
            return true;
        }
        inter_va = r->hidden_bo->gpu_va;
    }

    if (!ensure_down_bo(r, total_assigns, args.n_embd, true)) {
        *out_ok = false;
        return true;
    }
    r->down_is_f32_accum = false;

    const bool merged_gu    = (args.gate_up_va != 0);
    const bool k_aligned_gu = ((args.n_embd & 127u) == 0u);
    const bool k_aligned_dn = ((args.n_ff   & 127u) == 0u);

    const agx_kernel * k_gu = get_moe_exec_kernel(
        r, 2u, args.gate_up_layout, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML,
        /*inter_f16=*/true, /*x_f16=*/args.x_is_f16, /*merged_gu=*/merged_gu,
        /*raw_mmid=*/false, /*k_aligned=*/k_aligned_gu, /*down_bf16=*/false, /*direct_m8=*/true);
    const agx_kernel * k_dn = get_moe_exec_kernel(
        r, 3u, args.down_layout, AGX_MOE_VECMAT_MAX_M, false, AGX_MOE_GEMM_TILE_M_SML,
        /*inter_f16=*/true, /*x_f16=*/false, /*merged_gu=*/false,
        /*raw_mmid=*/false, /*k_aligned=*/k_aligned_dn, /*down_bf16=*/true, /*direct_m8=*/true);
    const agx_kernel * k_red = skip_down_reduce ? nullptr : get_moe_down_reduce_bf16_kernel(r);
    if (!k_gu || !k_dn || (!skip_down_reduce && !k_red)) {
        *out_ok = false;
        return true;
    }

    const uint32_t ids_stride = args.ids_row_stride ? args.ids_row_stride : args.top_k;
    const uint64_t packed_hdr = static_cast<uint64_t>(args.n_tokens) |
                                (static_cast<uint64_t>(args.n_expert) << 32u);
    const uint32_t n_slots    = static_cast<uint32_t>(total_assigns);

    uint32_t act_flags = AGX_MOE_FLAG_INTER_F16;
    if (args.act_op == AGX_MOE_ACT_SILU) act_flags |= AGX_MOE_FLAG_ACT_SILU;
    if (args.act_op == AGX_MOE_ACT_GELU) act_flags |= AGX_MOE_FLAG_ACT_GELU;
    if (!merged_gu)                      act_flags |= AGX_MOE_FLAG_SEPARATE_GU;
    if (args.x_is_f16)                   act_flags |= AGX_MOE_FLAG_X_F16;

    // 1. Stage A (PASS_STAGE=2, GEMM_TILE_M=8, MOE_DIRECT_M8=1): Gate+Up + SiTU -> FP16 moe_inter
    agx_push_moe_exec p_gu = {};
    p_gu.header_va        = packed_hdr;
    p_gu.buckets_va       = args.topk_ids_va;
    p_gu.x_va             = args.ffn_x_va;
    p_gu.w_gate_va        = merged_gu ? args.gate_up_va : args.gate_va;
    p_gu.w_up_va          = merged_gu ? args.gate_up_va : args.up_va;
    p_gu.y_va             = inter_va;
    p_gu.w_slice_B        = args.gate_up_slice_B;
    p_gu.K                = args.n_embd;
    p_gu.N                = args.n_ff;
    p_gu.n_ff             = args.n_ff;
    p_gu.top_k            = args.top_k;
    p_gu.flags            = act_flags;
    p_gu.situ_beta        = args.situ_beta;
    p_gu.situ_linear_beta = args.situ_linear_beta;
    p_gu.ids_row_stride   = ids_stride;
    p_gu.w_scale_va       = args.gate_up_scale_va;

    const uint32_t gu_gx = (args.n_ff + AGX_MOE_GEMM_WG_PAIRS - 1u) / AGX_MOE_GEMM_WG_PAIRS;
    if (!agx_cdm_dispatch(stream, k_gu, gu_gx, n_slots, 1u,
                          &p_gu, sizeof(p_gu), AGX_BARRIER_STRONG_USC)) {
        *out_ok = false;
        return true;
    }

    // 2. Stage B (PASS_STAGE=3, GEMM_TILE_M=8, MOE_DIRECT_M8=1): Down -> BF16 down_bo
    agx_push_moe_exec p_dn = {};
    p_dn.header_va        = packed_hdr;
    p_dn.buckets_va       = args.topk_ids_va;
    p_dn.x_va             = inter_va;
    p_dn.w_gate_va        = args.down_va;
    p_dn.y_va             = r->down_bo->gpu_va;
    p_dn.w_slice_B        = args.down_slice_B;
    p_dn.K                = args.n_ff;
    p_dn.N                = args.n_embd;
    p_dn.n_ff             = args.n_ff;
    p_dn.top_k            = args.top_k;
    p_dn.flags            = AGX_MOE_FLAG_DOWN_NOSCATTER | AGX_MOE_FLAG_X_F16;
    p_dn.ids_row_stride   = ids_stride;
    p_dn.w_scale_va       = args.down_scale_va;

    const uint32_t dn_gx = (args.n_embd + AGX_MOE_GEMM_WG_OUT - 1u) / AGX_MOE_GEMM_WG_OUT;
    const agx_barrier_mode dn_bar = skip_down_reduce ? post_barrier : AGX_BARRIER_STRONG_USC;
    if (!agx_cdm_dispatch(stream, k_dn, dn_gx, n_slots, 1u,
                          &p_dn, sizeof(p_dn), dn_bar)) {
        *out_ok = false;
        return true;
    }

    // 3. Stage C (32T moe_down_reduce_bf16_w15): Exact sequential FP32 wsum [+ res_va] -> moe_out
    if (!skip_down_reduce) {
        agx_push_moe_bucket pr = {};
        pr.topk_ids_va       = args.topk_ids_va;
        pr.topk_w_va         = args.topk_w_va;
        pr.vecmat_buckets_va = r->down_bo->gpu_va;
        pr.gemm_tiles_va     = args.accumulate_out ? args.moe_out_va : args.res_va;
        pr.moe_out_va        = args.moe_out_va;
        pr.n_tokens          = args.n_tokens;
        pr.top_k             = args.top_k;
        pr.n_expert          = args.n_expert;
        pr.n_embd            = args.n_embd;
        pr.exp_scale0        = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
        pr.ids_row_stride    = ids_stride;
        const uint32_t red_work = args.n_embd >> 2u;
        const uint32_t red_gx   = (red_work + 31u) / 32u;
        if (!agx_cdm_dispatch(stream, k_red, red_gx, args.n_tokens, 1u,
                              &pr, sizeof(pr), post_barrier)) {
            *out_ok = false;
            return true;
        }
    }

    moe_exit_record(r, stream);
    *out_ok = true;
    return true;
}

// ============================================================================
// Full Pillar 5 Dispatch: Zero CPU Sync, Indirect Vec-Mat + 8x8 MMA Crossover
// ============================================================================

static bool agx_moe_dispatch_internal(agx_moe_runner *           r,
                                      agx_cdm_stream *           stream,
                                      const agx_moe_stage_args & args,
                                      bool                       preconverted_x_f16,
                                      bool                       skip_down_reduce,
                                      agx_barrier_mode           post_barrier) {
    if (!r || !stream || args.n_tokens == 0 || args.n_ff == 0 || args.n_embd == 0) {
        return false;
    }

    // M = 1..4: 2-stage direct fastpath (M=1 untouched s5/s6, M=2..4 Wave 15b s5_m24/s6_m24)
    if (!preconverted_x_f16 && !skip_down_reduce) {
        bool direct_ok = false;
        if (try_dispatch_direct_s56(r, stream, args, post_barrier, &direct_ok)) {
            return direct_ok;
        }
    }

    // Wave 15: M = 5..8 repacked zero-bucket warp-ballot deduped 8M MMA fastpath (+3.0 t/s Batch 8x)
    if (!preconverted_x_f16) {
        bool m8_ok = false;
        if (try_dispatch_direct_m8(r, stream, args, skip_down_reduce, post_barrier, &m8_ok)) {
            return m8_ok;
        }
    }

    const size_t total_assigns = static_cast<size_t>(args.n_tokens) * args.top_k;
    if (!ensure_meta_bo(r, total_assigns)) {
        return false;
    }

    const bool is_repacked_gu = (args.gate_up_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                 args.gate_up_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool is_repacked_dn = (args.down_layout == AGX_WEIGHT_NVFP4_REPACKED ||
                                 args.down_layout == AGX_WEIGHT_Q8_0_REPACKED);
    const bool is_q40_gu      = (args.gate_up_layout == AGX_WEIGHT_Q4_0_REPACKED) &&
                                ((args.n_embd & 63u) == 0u);
    const bool is_q40_dn      = (args.down_layout == AGX_WEIGHT_Q4_0_REPACKED) &&
                                ((args.n_ff & 63u) == 0u);
    const bool is_q4k_gu      = (args.gate_up_layout == AGX_WEIGHT_Q4_K || args.gate_up_layout == AGX_WEIGHT_Q4_K_PLANAR) &&
                                ((args.n_embd & 255u) == 0u) &&
                                (((args.gate_up_va ? args.gate_up_va : (args.gate_va | args.up_va)) & 15ull) == 0ull);
    const bool is_q4k_dn      = (args.down_layout == AGX_WEIGHT_Q4_K || args.down_layout == AGX_WEIGHT_Q4_K_PLANAR) &&
                                ((args.n_ff & 255u) == 0u) &&
                                ((args.down_va & 15ull) == 0ull);
    const bool is_fast_gu     = is_repacked_gu || is_q4k_gu || is_q40_gu;
    const bool is_fast_dn     = is_repacked_dn || is_q4k_dn || is_q40_dn;

    // M=5..8 (and M=2..4 non-direct fallback) deduplicated 8M direct-register 128T MMA fastpath
    // (skips s0/s1 vecmat, zero atomics via BF16 down_bo + moe_down_reduce_bf16)
    const bool use_m8_mma = (args.n_tokens >= 2u && args.n_tokens <= 8u) &&
                            is_repacked_gu && is_repacked_dn &&
                            ((args.n_embd & 3u) == 0u) && ((args.n_ff & 3u) == 0u) &&
                            (args.gate_up_layout != AGX_WEIGHT_NVFP4_REPACKED ||
                             (args.n_embd >= 64u && (args.n_embd & 63u) == 0u)) &&
                            (args.down_layout != AGX_WEIGHT_NVFP4_REPACKED ||
                             (args.n_ff >= 64u && (args.n_ff & 63u) == 0u));

    const bool     use_b8          = !use_m8_mma && moe_use_dspark_bcap8(args.n_tokens, args.gate_up_layout, args.down_layout);
    const uint32_t bcap            = (args.n_tokens == 1u) ? 1u
                                   : use_b8 ? AGX_MOE_VECMAT_DSPARK_M : AGX_MOE_VECMAT_MAX_M;
    const bool     want_down_bf16  = is_fast_dn;
    const bool     can_gemm_init   = use_m8_mma || (!use_b8 && args.n_tokens >= AGX_MOE_GEMM_MIN_M);
    // Wave 39i: When BF16 down_bo overflows M4 Max's 48 MiB SLC (>40 MiB, e.g. 75.5 MB @ pp2048),
    // accumulate weighted s3 directly into an 18.9 MB SLC-pinned [M, n_embd] F32 buffer!
    const size_t   down_bf16_B     = total_assigns * static_cast<size_t>(args.n_embd) * sizeof(uint16_t);
    const size_t   down_f32_B      = static_cast<size_t>(args.n_tokens) * static_cast<size_t>(args.n_embd) * sizeof(float);
    const bool     use_slc_f32_acc = !agx_deterministic_mode() && can_gemm_init && !use_m8_mma && is_repacked_dn && want_down_bf16 &&
                                     (down_bf16_B > 40u * 1024u * 1024u) &&
                                     (down_f32_B  <= 40u * 1024u * 1024u) &&
                                     (!skip_down_reduce || ensure_down_bo(r, args.n_tokens, args.n_embd, false));
    const bool     use_down_noscat = !use_slc_f32_acc && can_gemm_init && ensure_down_bo(r, total_assigns, args.n_embd, want_down_bf16);
    const bool     may_have_gemm   = can_gemm_init && (use_down_noscat || use_slc_f32_acc);
    const bool     q4k_skip_vm     = may_have_gemm && !use_m8_mma && (is_q4k_gu || is_q40_gu) && (is_q4k_dn || is_q40_dn) && (args.n_tokens >= 64u);
    const bool     skip_vecmat     = (use_m8_mma && may_have_gemm) || q4k_skip_vm;
    const uint32_t gemm_min_m      = skip_vecmat ? 1u : (may_have_gemm ? AGX_MOE_GEMM_MIN_M : 0xFFFFFFFFu);
    const uint32_t avg_tok_exp     = (args.n_tokens * args.top_k) / std::max(1u, args.n_expert);
    const bool     use_tile_m16    = may_have_gemm && !use_m8_mma && !use_slc_f32_acc &&
                                     is_fast_gu && is_fast_dn && (avg_tok_exp <= 12u);
    const uint32_t gemm_tile_m     = (use_m8_mma && may_have_gemm) ? AGX_MOE_GEMM_TILE_M_SML
                                   : use_tile_m16                  ? AGX_MOE_GEMM_TILE_M_MID
                                                                   : AGX_MOE_GEMM_TILE_M;
    const bool     eff_down_bf16   = use_down_noscat && want_down_bf16;
    r->down_is_f32_accum           = use_slc_f32_acc;

    // Store internal hidden_bo / SLC moe_inter as FP16 on prefill & 8M MMA (36 MiB <= 40 MiB on pp2048 -> 100% SLC hit)
    const bool inter_f16 = may_have_gemm && is_fast_gu && is_fast_dn;

    const size_t inter_bytes = total_assigns * static_cast<size_t>(args.n_ff) * (inter_f16 ? sizeof(uint16_t) : sizeof(float));
    uint64_t hidden_va = (args.moe_inter_va != 0 && inter_bytes <= AGX_SLC_ARENA_MOE_INTER_BYTES)
        ? args.moe_inter_va : 0ull;
    if (hidden_va == 0) {
        if (!ensure_hidden_bo(r, total_assigns, args.n_ff, inter_f16)) {
            return false;
        }
        hidden_va = r->hidden_bo->gpu_va;
    }

    const bool k_aligned_gu = is_fast_gu && ((args.n_embd & 127u) == 0u);
    const bool k_aligned_dn = is_fast_dn && ((args.n_ff   & 127u) == 0u);

    // Prefill X F32->F16 pre-conversion for PASS_STAGE=2 (either overlapped with router via
    // agx_moe_dispatch_cvt_x_f16 when preconverted_x_f16=true, or overlapped with bucket histogram)
    const bool want_cvt_x_f16 = !args.x_is_f16 &&
                                may_have_gemm && (gemm_tile_m >= AGX_MOE_GEMM_TILE_M_MID) &&
                                (args.n_tokens >= 64u) && is_fast_gu && ((args.n_embd & 3u) == 0u);
    bool cvt_x_f16 = false;
    bool need_dispatch_cvt_x = false;
    if (want_cvt_x_f16) {
        const size_t x_f16_B = static_cast<size_t>(args.n_tokens) * args.n_embd * sizeof(uint16_t);
        if (preconverted_x_f16 && r->x_f16_bo && r->x_f16_cap_bytes >= x_f16_B) {
            cvt_x_f16 = true;
        } else if (get_moe_cvt_f16_kernel(r) && ensure_x_f16_bo(r, x_f16_B)) {
            cvt_x_f16 = true;
            need_dispatch_cvt_x = true;
        }
    }
    const bool s2_x_f16 = args.x_is_f16 || cvt_x_f16;

    if (skip_down_reduce && !((use_down_noscat && eff_down_bf16) || use_slc_f32_acc)) {
        return false;
    }

    // 1. GPU-resident bucketing (bitonic for M<=8, histogram for M>8)
    //    Overlaps with optional X F32->F16 conversion and/or moe_out/down_bo zero-fill via AGX_BARRIER_NONE!
    const bool need_init_out = (use_slc_f32_acc && skip_down_reduce) ||
                               (!use_down_noscat && !args.accumulate_out &&
                                (args.res_va == 0 || args.res_va != args.moe_out_va));
    const uint64_t init_dst_va = (use_slc_f32_acc && skip_down_reduce) ? r->down_bo->gpu_va : args.moe_out_va;
    const uint64_t init_res_va = (use_slc_f32_acc && skip_down_reduce) ? 0ull : args.res_va;
    const agx_barrier_mode bkt_bar = (need_dispatch_cvt_x || need_init_out) ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC;
    if (!dispatch_bucket_internal(r, stream, args, bcap, gemm_min_m, gemm_tile_m, bkt_bar)) {
        return false;
    }

    const uint64_t base_va = r->meta_bo->gpu_va;

    if (need_dispatch_cvt_x) {
        const agx_kernel * k_cvt = get_moe_cvt_f16_kernel(r);
        if (!k_cvt) return false;
        agx_push_moe_cvt_f16 pcvt = {};
        pcvt.src_va = args.ffn_x_va;
        pcvt.dst_va = r->x_f16_bo->gpu_va;
        pcvt.n_vec4 = (args.n_tokens * args.n_embd) >> 2u;
        const uint32_t cvt_gx = (pcvt.n_vec4 + 127u) / 128u;
        if (!agx_cdm_dispatch(stream, k_cvt, cvt_gx, 1u, 1u, &pcvt, sizeof(pcvt),
                              need_init_out ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }

    if (need_init_out) {
        const agx_kernel * k_zero = get_bucket_kernel(r, 2u);
        if (!k_zero) return false;
        agx_push_moe_bucket pz = {};
        pz.topk_w_va  = init_res_va; // 0 = zero-fill; non-zero = copy residual res_va -> moe_out_va
        pz.moe_out_va = init_dst_va;
        pz.zero_elems = args.n_tokens * args.n_embd;
        const uint32_t zero_work = ((pz.zero_elems & 3u) == 0u) ? (pz.zero_elems >> 2) : pz.zero_elems;
        const uint32_t wg_zero   = (zero_work + 127u) / 128u;
        if (!agx_cdm_dispatch(stream, k_zero, wg_zero, 1u, 1u,
                              &pz, sizeof(pz), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }

    const bool merged_gu = (args.gate_up_va != 0);
    uint32_t act_flags = 0u;
    if (args.act_op == AGX_MOE_ACT_SILU) act_flags |= AGX_MOE_FLAG_ACT_SILU;
    if (args.act_op == AGX_MOE_ACT_GELU) act_flags |= AGX_MOE_FLAG_ACT_GELU;
    if (!merged_gu)                      act_flags |= AGX_MOE_FLAG_SEPARATE_GU;
    if (args.x_is_f16)                   act_flags |= AGX_MOE_FLAG_X_F16;
    if (inter_f16)                       act_flags |= AGX_MOE_FLAG_INTER_F16;

    // 2. Stage A: Fused Gate+Up + Exact SiTU (writes SLC-resident moe_inter / hidden_bo)
    //    - Vec-mat indirect dispatch for buckets with M_bucket < gemm_min_m (skipped on 8M MMA)
    //    - 8x8 MMA GEMM indirect dispatch for buckets with M_bucket >= gemm_min_m
    {
        agx_push_moe_exec p_gu = {};
        p_gu.header_va        = base_va;
        p_gu.buckets_va       = base_va + r->off_vecmat_buckets;
        p_gu.sorted_tok_va    = base_va + r->off_sorted_tok;
        p_gu.sorted_kslot_va  = base_va + r->off_sorted_kslot;
        p_gu.sorted_w_va      = base_va + r->off_sorted_w;
        p_gu.x_va             = args.ffn_x_va;
        p_gu.w_gate_va        = merged_gu ? args.gate_up_va : args.gate_va;
        p_gu.w_up_va          = merged_gu ? args.gate_up_va : args.up_va;
        p_gu.y_va             = hidden_va;
        p_gu.w_slice_B        = args.gate_up_slice_B;
        p_gu.K                = args.n_embd;
        p_gu.N                = args.n_ff;
        p_gu.n_ff             = args.n_ff;
        p_gu.top_k            = args.top_k;
        p_gu.flags            = act_flags;
        p_gu.situ_beta        = args.situ_beta;
        p_gu.situ_linear_beta = args.situ_linear_beta;
        p_gu.w_scale_va       = args.gate_up_scale_va;

        if (!skip_vecmat) {
            const agx_kernel * k_gu_vm = get_moe_exec_kernel(r, 0u, args.gate_up_layout, bcap, false, AGX_MOE_GEMM_TILE_M, inter_f16);
            if (!k_gu_vm) return false;
            const agx_barrier_mode gu_vm_bar = may_have_gemm ? AGX_BARRIER_NONE : AGX_BARRIER_STRONG_USC;
            if (!agx_cdm_dispatch_indirect(
                    stream, k_gu_vm,
                    base_va + offsetof(agx_moe_bucket_header, grid_gate_up_vecmat),
                    &p_gu, sizeof(p_gu), gu_vm_bar)) {
                return false;
            }
        }

        if (may_have_gemm) {
            const agx_kernel * k_gu_gm = get_moe_exec_kernel(
                r, 2u, args.gate_up_layout, bcap, false, gemm_tile_m, inter_f16, s2_x_f16, merged_gu, false, k_aligned_gu);
            if (!k_gu_gm) return false;
            p_gu.buckets_va = base_va + r->off_gemm_tiles;
            if (cvt_x_f16) {
                p_gu.x_va   = r->x_f16_bo->gpu_va;
                p_gu.flags |= AGX_MOE_FLAG_X_F16;
            }
            if (!agx_cdm_dispatch_indirect(
                    stream, k_gu_gm,
                    base_va + offsetof(agx_moe_bucket_header, grid_gate_up_gemm),
                    &p_gu, sizeof(p_gu), AGX_BARRIER_STRONG_USC)) {
                return false;
            }
        }
    }

    // 3. Stage B: Down Projection + Weighted Sum (zero-atomic BF16/F32 reduce on prefill & 8M MMA)
    {
        const uint32_t dn_base_flags =
            (use_down_noscat ? AGX_MOE_FLAG_DOWN_NOSCATTER : 0u) |
            (inter_f16       ? AGX_MOE_FLAG_X_F16          : 0u);

        agx_push_moe_exec p_dn = {};
        p_dn.header_va        = base_va;
        p_dn.buckets_va       = base_va + r->off_vecmat_buckets;
        p_dn.sorted_tok_va    = base_va + r->off_sorted_tok;
        p_dn.sorted_kslot_va  = base_va + r->off_sorted_kslot;
        p_dn.sorted_w_va      = base_va + r->off_sorted_w;
        p_dn.x_va             = hidden_va;
        p_dn.w_gate_va        = args.down_va;
        p_dn.w_up_va          = 0;
        p_dn.y_va             = (use_down_noscat || (use_slc_f32_acc && skip_down_reduce))
                                    ? r->down_bo->gpu_va : args.moe_out_va;
        p_dn.w_slice_B        = args.down_slice_B;
        p_dn.K                = args.n_ff;
        p_dn.N                = args.n_embd;
        p_dn.n_ff             = args.n_ff;
        p_dn.top_k            = args.top_k;
        p_dn.flags            = dn_base_flags;
        p_dn.w_scale_va       = args.down_scale_va;

        const agx_barrier_mode dn_end_bar = (use_down_noscat && !skip_down_reduce) ? AGX_BARRIER_STRONG_USC : post_barrier;
        if (!skip_vecmat) {
            const agx_kernel * k_dn_vm = get_moe_exec_kernel(
                r, 1u, args.down_layout, bcap, false, AGX_MOE_GEMM_TILE_M, inter_f16, false, false, false, false, eff_down_bf16);
            if (!k_dn_vm) return false;
            const agx_barrier_mode dn_vm_bar = may_have_gemm ? AGX_BARRIER_NONE : dn_end_bar;
            if (!agx_cdm_dispatch_indirect(
                    stream, k_dn_vm,
                    base_va + offsetof(agx_moe_bucket_header, grid_down_vecmat),
                    &p_dn, sizeof(p_dn), dn_vm_bar)) {
                return false;
            }
        }

        if (may_have_gemm) {
            const agx_kernel * k_dn_gm = use_slc_f32_acc
                ? get_moe_s3_atomic_kernel(r, args.down_layout, inter_f16, k_aligned_dn)
                : get_moe_exec_kernel(
                    r, 3u, args.down_layout, bcap, false, gemm_tile_m, inter_f16, false, false, false, k_aligned_dn, eff_down_bf16);
            if (!k_dn_gm) return false;
            p_dn.buckets_va = base_va + r->off_gemm_tiles;
            if (!agx_cdm_dispatch_indirect(
                    stream, k_dn_gm,
                    base_va + offsetof(agx_moe_bucket_header, grid_down_gemm),
                    &p_dn, sizeof(p_dn), dn_end_bar)) {
                return false;
            }
        }

        if (use_down_noscat && !skip_down_reduce) {
            const agx_kernel * k_red = eff_down_bf16 ? get_moe_down_reduce_bf16_kernel(r) : get_bucket_kernel(r, 4u);
            if (!k_red) return false;
            agx_push_moe_bucket pr = {};
            pr.topk_ids_va       = args.topk_ids_va;
            pr.topk_w_va         = args.topk_w_va;
            pr.vecmat_buckets_va = r->down_bo->gpu_va;
            pr.gemm_tiles_va     = args.accumulate_out ? args.moe_out_va : args.res_va;
            pr.moe_out_va        = args.moe_out_va;
            pr.n_tokens          = args.n_tokens;
            pr.top_k             = args.top_k;
            pr.n_expert          = args.n_expert;
            pr.n_embd            = args.n_embd;
            pr.exp_scale0        = (args.exp_scale0 != 0.0f) ? args.exp_scale0 : 1.0f;
            pr.ids_row_stride    = args.ids_row_stride ? args.ids_row_stride : args.top_k;
            const uint32_t red_work = ((args.n_embd & 3u) == 0u) ? (args.n_embd >> 2) : args.n_embd;
            const uint32_t red_lx   = eff_down_bf16 ? 32u : 128u;
            const uint32_t red_gx   = (red_work + red_lx - 1u) / red_lx;
            if (!agx_cdm_dispatch(stream, k_red, red_gx, args.n_tokens, 1u,
                                  &pr, sizeof(pr), post_barrier)) {
                return false;
            }
        }
    }

    moe_exit_record(r, stream);
    return true;
}

bool agx_moe_dispatch(agx_moe_runner *           r,
                      agx_cdm_stream *           stream,
                      const agx_moe_stage_args & args,
                      agx_barrier_mode           post_barrier) {
    return agx_moe_dispatch_internal(r, stream, args, false, false, post_barrier);
}

// Wave 14 internal helpers called by agx-graph-exec.cpp (no public header changes):
bool agx_moe_dispatch_cvt_x_f16(agx_moe_runner * r,
                                agx_cdm_stream * stream,
                                uint64_t         ffn_x_va,
                                uint32_t         n_tokens,
                                uint32_t         n_embd,
                                agx_barrier_mode post_barrier) {
    if (!r || !stream || !ffn_x_va || n_tokens == 0u || n_embd == 0u || (n_embd & 3u) != 0u) {
        return false;
    }
    const size_t x_f16_B = static_cast<size_t>(n_tokens) * n_embd * sizeof(uint16_t);
    const agx_kernel * k_cvt = get_moe_cvt_f16_kernel(r);
    if (!k_cvt || !ensure_x_f16_bo(r, x_f16_B)) {
        return false;
    }
    moe_entry_barrier(r, stream);
    agx_push_moe_cvt_f16 pcvt = {};
    pcvt.src_va = ffn_x_va;
    pcvt.dst_va = r->x_f16_bo->gpu_va;
    pcvt.n_vec4 = (n_tokens * n_embd) >> 2u;
    const uint32_t cvt_gx = (pcvt.n_vec4 + 127u) / 128u;
    if (!agx_cdm_dispatch(stream, k_cvt, cvt_gx, 1u, 1u, &pcvt, sizeof(pcvt), post_barrier)) {
        return false;
    }
    moe_exit_record(r, stream);
    return true;
}

bool agx_moe_dispatch_fused_prefill_opt(agx_moe_runner *           r,
                                        agx_cdm_stream *           stream,
                                        const agx_moe_stage_args & args,
                                        bool                       preconverted_x_f16,
                                        bool                       skip_down_reduce,
                                        agx_barrier_mode           post_barrier) {
    if (!r || !stream || args.n_tokens == 0u || args.n_ff == 0u || args.n_embd == 0u ||
        args.top_k == 0u || args.n_expert == 0u) {
        return false;
    }
    return agx_moe_dispatch_internal(r, stream, args, preconverted_x_f16, skip_down_reduce, post_barrier);
}

bool agx_moe_dispatch_down_reduce_bf16_sconv(agx_moe_runner * r,
                                             agx_cdm_stream * stream,
                                             uint64_t         topk_ids_va,
                                             uint64_t         topk_w_va,
                                             uint64_t         past_va,
                                             uint64_t         w_va,
                                             uint64_t         cell_va,
                                             uint64_t         post_add_va,
                                             uint64_t         dst_va,
                                             uint32_t         n_t,
                                             uint32_t         n_ch,
                                             uint32_t         top_k,
                                             uint32_t         n_expert,
                                             uint32_t         ids_row_stride,
                                             float            exp_scale0,
                                             uint32_t         past_nb1,
                                             uint32_t         w_nb1,
                                             float            res_scale,
                                             float            res_bias,
                                             uint32_t         cell_n_slots,
                                             uint32_t         cell_slot_nb1,
                                             agx_barrier_mode post_barrier) {
    if (!r || !stream || !r->down_bo || n_t == 0u || n_ch == 0u || (n_ch & 3u) != 0u || top_k == 0u) {
        return false;
    }
    const agx_kernel * k_red = r->down_is_f32_accum
        ? get_moe_down_sconv_f32_kernel(r)
        : get_moe_down_reduce_bf16_sconv_kernel(r);
    if (!k_red) {
        return false;
    }
    moe_entry_barrier(r, stream);
    const uint32_t tile_t = (n_t >= 1024u) ? 32u : ((n_t >= 256u) ? 16u : 8u);
    agx_push_moe_reduce_sconv pr = {};
    pr.topk_ids_va    = topk_ids_va;
    pr.topk_w_va      = topk_w_va;
    pr.down_bf16_va   = r->down_bo->gpu_va;
    pr.past_va        = past_va;
    pr.w_va           = w_va;
    pr.cell_va        = cell_va;
    pr.post_add_va    = post_add_va;
    pr.dst_va         = dst_va;
    pr.n_t            = n_t;
    pr.n_ch           = n_ch;
    pr.top_k          = top_k;
    pr.n_expert       = n_expert;
    pr.ids_row_stride = ids_row_stride ? ids_row_stride : top_k;
    pr.exp_scale0     = (exp_scale0 != 0.0f) ? exp_scale0 : 1.0f;
    pr.past_nb1       = past_nb1;
    pr.w_nb1          = w_nb1;
    pr.res_scale      = res_scale;
    pr.res_bias       = res_bias;
    pr.cell_n_slots   = cell_n_slots;
    pr.cell_slot_nb1  = cell_slot_nb1;
    pr.tile_t         = tile_t;
    const uint32_t gx = ((n_ch >> 2u) + 127u) / 128u;
    const uint32_t gy = (n_t + tile_t - 1u) / tile_t;
    if (!agx_cdm_dispatch(stream, k_red, gx, gy, 1u, &pr, sizeof(pr), post_barrier)) {
        return false;
    }
    moe_exit_record(r, stream);
    return true;
}

// ============================================================================
// Fused 2-Stage MoE (`gate_up + SiTU -> SLC moe_inter -> down + wsum [+ res_va]`)
// ============================================================================

void agx_moe_set_mk_profile(agx_moe_runner * r, agx_moe_mk_prof_ns * prof);
void agx_moe_set_mk_profile(agx_moe_runner * r, agx_moe_mk_prof_ns * prof) {
    if (r) {
        r->mk_prof = prof;
    }
}

bool agx_moe_dispatch_fused_situ_down(agx_moe_runner *           r,
                                      agx_cdm_stream *           stream,
                                      const agx_moe_stage_args & args,
                                      agx_barrier_mode           post_barrier) {
    if (!r || !stream || args.n_tokens == 0 || args.n_ff == 0 || args.n_embd == 0 ||
        args.top_k == 0 || args.n_expert == 0) {
        return false;
    }

    // M = 1..4: 2-stage direct fastpath (M=1 untouched s5/s6, M=2..4 Wave 15b s5_m24/s6_m24)
    {
        bool direct_ok = false;
        if (try_dispatch_direct_s56(r, stream, args, post_barrier, &direct_ok)) {
            return direct_ok;
        }
    }

    // Wave 15: M = 5..8 zero-bucket warp-ballot deduped 8M MMA (repacked NVFP4/Q8_0)
    //          + M >= 9 prefill 32M MMA
    return agx_moe_dispatch(r, stream, args, post_barrier);
}

// ============================================================================
// Generic GGML_OP_MUL_MAT_ID Bridge (for agx-graph-exec.cpp / test-backend-ops)
// ============================================================================

bool agx_moe_supports_mul_mat_id(const struct ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w   = dst->src[0]; // [K, N, n_expert]
    const ggml_tensor * x   = dst->src[1]; // [K, n_x_slots (1 or top_k), M]
    const ggml_tensor * ids = dst->src[2]; // [top_k, M] I32
    if (!w || !x || !ids) return false;
    if (ids->type != GGML_TYPE_I32 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    // Support non-contiguous 2D ids views (e.g. ffn_moe_topk view of 128-wide ARGSORT!)
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) || w->ne[2] <= 0 || w->ne[2] > AGX_MOE_MAX_EXPERTS) {
        return false;
    }
    // Support BOTH shared input (x->ne[1] == 1: gate_up) AND per-slot input (x->ne[1] == top_k: down)!
    if (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) {
        return false;
    }
    agx_weight_layout layout;
    if (!agx_gemm_infer_weight_layout(w, &layout)) {
        return false;
    }
    // Quantized formats require K multiple of 4 (and block size already verified by agx_gemm_infer_weight_layout)
    if ((w->ne[0] & 3) != 0 &&
        layout != AGX_WEIGHT_F32 && layout != AGX_WEIGHT_F16 && layout != AGX_WEIGHT_BF16) {
        return false;
    }
    return true;
}

bool agx_moe_dispatch_mul_mat_id(agx_moe_runner *           r,
                                 agx_cdm_stream *           stream,
                                 const struct ggml_tensor * dst,
                                 agx_barrier_mode           post_barrier) {
    if (!r || !stream || !agx_moe_supports_mul_mat_id(dst)) {
        return false;
    }
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];

    agx_weight_layout layout;
    if (!agx_gemm_infer_weight_layout(w, &layout)) {
        return false;
    }

    const uint32_t K        = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N        = static_cast<uint32_t>(w->ne[1]);
    const uint32_t n_expert = static_cast<uint32_t>(w->ne[2]);
    const uint32_t top_k    = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t M        = static_cast<uint32_t>(ids->ne[1]);
    const bool     per_slot = (x->ne[1] == top_k && top_k > 1u);

    const uint64_t slice_B = agx_tensor_is_repacked(w)
        ? static_cast<uint64_t>(agx_repack_slice_stride(w->type, w->ne[0], w->ne[1]))
        : static_cast<uint64_t>(w->nb[2]);

    // Force pure FP32 decode when F32 or BF16 src1 dynamic range is requested (avoids FP16
    // overflow on MUL_MAT_ID_PREC_SRC1_{BF16,F32}!).
    const bool req_prec_f32 =
        (ggml_prec_get_src(dst, 1) == GGML_PREC_BF16) ||
        (ggml_prec_get_src(dst, 1) == GGML_PREC_F32)  ||
        (ggml_prec_get_src(dst, 0) == GGML_PREC_F32);

    // ------------------------------------------------------------------------
    // M = 1..8 Direct Roofline Fastpath (B=1 decode + M=2..8 DSpark verify!):
    //   - ZERO bucketing, ZERO dst zero-fill, ZERO indirect grid, ZERO meta_bo barrier!
    //   - Eliminates 3 dispatches + 2 STRONG_USC barriers per MoE op across all 96 ops!
    //   - NVFP4_32x16: 64 rows/WG SWAR2 ffma16 + 2x K-unroll (<=56 GPR32, 0:0 spills)
    //   - Q8_0_8BLK:   8 rows/WG 16B uvec4 coalesced + 2x chunk-unroll (515 GB/s layout)
    //   - Exact eid < 0 / OOB -> 0.0f skip guard in-kernel; grid_z = M, grid_y = top_k.
    // ------------------------------------------------------------------------
    if (M <= AGX_MOE_DIRECT_MAX_M) {
        const agx_kernel * k_direct = get_moe_exec_kernel(r, 4u, layout, 1u, req_prec_f32);
        if (!k_direct) return false;

        agx_push_moe_exec p = {};
        p.buckets_va     = agx_tensor_gpu_va(ids);
        p.x_va           = agx_tensor_gpu_va(x);
        p.w_gate_va      = agx_tensor_gpu_va(w);
        p.y_va           = agx_tensor_gpu_va(dst);
        p.w_slice_B      = slice_B;
        p.K              = K;
        p.N              = N;
        p.n_ff           = n_expert; // n_expert bounds check for negative/OOB IDs
        p.top_k          = top_k;
        p.flags          = AGX_MOE_FLAG_RAW_MMID | (per_slot ? AGX_MOE_FLAG_RAW_MMID_PERSLOT : 0u);
        p.ids_row_stride = static_cast<uint32_t>(ids->nb[1] / sizeof(int32_t));

        const uint32_t rows_per_wg = (layout == AGX_WEIGHT_NVFP4_REPACKED || layout == AGX_WEIGHT_Q4_0_REPACKED) ? 64u
                                   : (layout == AGX_WEIGHT_Q4_K_PLANAR)                                          ? 128u
                                   : (layout == AGX_WEIGHT_Q8_0_REPACKED)                                        ? 8u
                                                                                                                 : 4u;
        const uint32_t grid_x = (N + rows_per_wg - 1u) / rows_per_wg;
        return agx_cdm_dispatch(stream, k_direct, grid_x, top_k, M, &p, sizeof(p), post_barrier);
    }

    const bool is_repacked_quant =
        (layout == AGX_WEIGHT_NVFP4_REPACKED) || (layout == AGX_WEIGHT_Q8_0_REPACKED);
    // Wave 5 DSpark M=5..8 fastpath: route ALL cnt=1..8 buckets into single-pass sh_x BATCH_CAP=8
    // vec-mat (0:0 spills, <=56 GPR32, 1x weight DRAM read, ZERO GEMM dispatches!)
    const bool use_dspark_b8 =
        !req_prec_f32 && is_repacked_quant &&
        (M > AGX_MOE_VECMAT_MAX_M) && (M <= AGX_MOE_VECMAT_DSPARK_M);

    const uint32_t min_m_for_gemm = is_repacked_quant ? AGX_MOE_GEMM_MIN_M : 16u;

    const bool force_fp32_vecmat =
        req_prec_f32 ||
        use_dspark_b8 ||
        (M < min_m_for_gemm) ||
        (K < 32u) || ((K & 3u) != 0u);

    const uint32_t bcap          = use_dspark_b8 ? AGX_MOE_VECMAT_DSPARK_M : AGX_MOE_VECMAT_MAX_M;
    const bool     may_have_gemm = !force_fp32_vecmat;
    const uint32_t gemm_min_m    = may_have_gemm ? AGX_MOE_GEMM_MIN_M : 0xFFFFFFFFu;
    const uint32_t gemm_tile_m   = AGX_MOE_GEMM_TILE_M;

    agx_moe_stage_args bargs = {};
    bargs.n_tokens       = M;
    bargs.n_embd         = N;
    bargs.n_ff           = K;
    bargs.n_expert       = n_expert;
    bargs.top_k          = top_k;
    bargs.exp_scale0     = 1.0f;
    bargs.topk_ids_va    = agx_tensor_gpu_va(ids);
    bargs.ids_row_stride = static_cast<uint32_t>(ids->nb[1] / sizeof(int32_t));
    bargs.topk_w_va      = 0;
    bargs.down_layout    = layout;

    if (!dispatch_bucket_internal(r, stream, bargs, bcap, gemm_min_m, gemm_tile_m, AGX_BARRIER_STRONG_USC)) {
        return false;
    }

    const uint64_t base_va = r->meta_bo->gpu_va;
    const agx_kernel * k_vm = get_moe_exec_kernel(r, 1u, layout, bcap, req_prec_f32);
    const agx_kernel * k_zs = get_bucket_kernel(r, 3u);
    if (!k_vm || !k_zs) return false;

    agx_push_moe_exec p = {};
    p.header_va       = base_va;
    p.buckets_va      = base_va + r->off_vecmat_buckets;
    p.sorted_tok_va   = base_va + r->off_sorted_tok;
    p.sorted_kslot_va = base_va + r->off_sorted_kslot;
    p.sorted_w_va     = base_va + r->off_sorted_w;
    p.x_va            = agx_tensor_gpu_va(x);
    p.w_gate_va       = agx_tensor_gpu_va(w);
    p.y_va            = agx_tensor_gpu_va(dst);
    p.w_slice_B       = slice_B;
    p.K               = K;
    p.N               = N;
    p.n_ff            = K;
    p.top_k           = top_k;
    p.flags           = AGX_MOE_FLAG_RAW_MMID | (per_slot ? AGX_MOE_FLAG_RAW_MMID_PERSLOT : 0u);

    const agx_barrier_mode final_bar = (post_barrier == AGX_BARRIER_NONE)
        ? AGX_BARRIER_STRONG_USC
        : post_barrier;

    // Sparse zero-fill of ONLY skipped (eid < 0) rows — overlaps concurrently with vec-mat/GEMM!
    // During real LLM prefill (n_skipped == 0), this exits in 5 ns with ZERO DRAM writes!
    {
        agx_push_moe_bucket pz = {};
        pz.header_va        = base_va;
        pz.skipped_slots_va = base_va + r->off_skipped_slots;
        pz.moe_out_va       = agx_tensor_gpu_va(dst);
        pz.n_embd           = N;
        if (!agx_cdm_dispatch_indirect(
                stream, k_zs,
                base_va + sizeof(agx_moe_bucket_header),
                &pz, sizeof(pz), AGX_BARRIER_NONE)) {
            return false;
        }
    }

    if (!agx_cdm_dispatch_indirect(
            stream, k_vm,
            base_va + offsetof(agx_moe_bucket_header, grid_down_vecmat),
            &p, sizeof(p), may_have_gemm ? AGX_BARRIER_NONE : final_bar)) {
        return false;
    }

    if (may_have_gemm) {
        const agx_kernel * k_gm = get_moe_exec_kernel(
            r, 3u, layout, bcap, false, gemm_tile_m, false, false, false, true);
        if (!k_gm) return false;
        p.buckets_va = base_va + r->off_gemm_tiles;
        if (!agx_cdm_dispatch_indirect(
                stream, k_gm,
                base_va + offsetof(agx_moe_bucket_header, grid_down_gemm),
                &p, sizeof(p), final_bar)) {
            return false;
        }
    }

    moe_exit_record(r, stream);
    return true;
}

// ============================================================================
// Diagnostic CPU Accessors (SLC-pinned bucket table inspection for unit tests)
// ============================================================================

const agx_moe_bucket_header * agx_moe_get_bucket_header_cpu(const agx_moe_runner * r) {
    return (r && r->meta_bo) ? static_cast<const agx_moe_bucket_header *>(r->meta_bo->cpu_ptr) : nullptr;
}

const agx_moe_bucket * agx_moe_get_vecmat_buckets_cpu(const agx_moe_runner * r) {
    return (r && r->meta_bo)
        ? reinterpret_cast<const agx_moe_bucket *>(static_cast<const uint8_t *>(r->meta_bo->cpu_ptr) + r->off_vecmat_buckets)
        : nullptr;
}

const agx_moe_bucket * agx_moe_get_gemm_tiles_cpu(const agx_moe_runner * r) {
    return (r && r->meta_bo)
        ? reinterpret_cast<const agx_moe_bucket *>(static_cast<const uint8_t *>(r->meta_bo->cpu_ptr) + r->off_gemm_tiles)
        : nullptr;
}

const uint32_t * agx_moe_get_sorted_tokens_cpu(const agx_moe_runner * r) {
    return (r && r->meta_bo)
        ? reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(r->meta_bo->cpu_ptr) + r->off_sorted_tok)
        : nullptr;
}

const float * agx_moe_get_sorted_weights_cpu(const agx_moe_runner * r) {
    return (r && r->meta_bo)
        ? reinterpret_cast<const float *>(static_cast<const uint8_t *>(r->meta_bo->cpu_ptr) + r->off_sorted_w)
        : nullptr;
}
