#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_AGX_NAME        "AGX"
#define GGML_AGX_MAX_DEVICES 4

// Backend API (bare-metal Apple Silicon AGX3 via Linux drm_asahi)
GGML_BACKEND_API ggml_backend_t             ggml_backend_agx_init(size_t dev_num);
GGML_BACKEND_API bool                       ggml_backend_is_agx(ggml_backend_t backend);

GGML_BACKEND_API int                        ggml_backend_agx_get_device_count(void);
GGML_BACKEND_API void                       ggml_backend_agx_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void                       ggml_backend_agx_get_device_memory(int device, size_t * free, size_t * total);

// Default SLC-aware unified memory buffer type (AGX0)
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_agx_buffer_type(size_t dev_num);
// Repacked 128B cache-line-aligned super-tile weight buffer type (AGX0_Repack)
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_agx_repack_buffer_type(size_t dev_num);
// Pinned host-visible coherent buffer type
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_agx_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t         ggml_backend_agx_reg(void);

// ============================================================================
// Wave 1: 1-Submit Batched GPU Sampler & Zero-Sync Device-to-Device Copy API
// Also exported via ggml_backend_reg_get_proc_address(agx_reg, "<name>")
// so dynamic-backend builds (GGML_BACKEND_DL) can resolve them without direct link.
// ============================================================================

typedef struct agx_sample_penalty_entry {
    int32_t token_id;
    int32_t count; // > 0: token occurrence count in penalty_last_n window
} agx_sample_penalty_entry;

typedef struct agx_sample_bias_entry {
    int32_t token_id;
    float   bias;
} agx_sample_bias_entry;

typedef struct agx_sample_slot_desc {
    // GPU F32 logits source: if logits_tensor != NULL, uses logits_tensor + logits_byte_offset;
    // otherwise uses batch-level default_logits_tensor at row `row_idx` (row_idx * nb[1]).
    const struct ggml_tensor * logits_tensor;
    size_t                     logits_byte_offset;
    int32_t                    row_idx;
    int32_t                    n_vocab; // <= 0 => use tensor->ne[0]

    // Sparse penalties (applied AFTER logit biases, exact llama_sampler_penalties formula):
    //   logit = (logit <= 0.0f) ? (logit * penalty_repeat) : (logit / penalty_repeat);
    //   logit -= float(count) * penalty_freq + (count > 0 ? penalty_present : 0.0f);
    const agx_sample_penalty_entry * penalties;
    uint32_t                         n_penalties;

    // Sparse logit biases (applied BEFORE penalties, e.g. suppress_tokens / ignore_eos)
    const agx_sample_bias_entry *    biases;
    uint32_t                         n_biases;

    float    penalty_repeat;  // 1.0f = disabled
    float    penalty_freq;    // 0.0f = disabled
    float    penalty_present; // 0.0f = disabled

    float    temp;            // <= 0.0f => exact greedy argmax (smallest token_id wins ties)
    int32_t  top_k;           // <= 0 => disabled; == 1 => greedy
    float    top_p;           // <= 0.0f or >= 1.0f => disabled
    float    min_p;           // <= 0.0f => disabled
    uint32_t min_keep;        // minimum candidates kept by top_p/min_p (0 => 1)
    uint64_t rng_seed;        // per-slot per-step RNG seed (used when temp > 0 && top_k != 1)
} agx_sample_slot_desc;

enum agx_sample_flags {
    AGX_SAMPLE_FLAG_NONE            = 0u,
    // Save & restore modified logits after sampling (default 0 allows in-place scatter on ephemeral logits)
    AGX_SAMPLE_FLAG_PRESERVE_LOGITS = 1u << 0,
};

typedef bool (*agx_sample_batch_logits_fn)(
    ggml_backend_t               backend,               // optional (NULL resolves AGX0 from logits tensor)
    const struct ggml_tensor *   default_logits_tensor, // optional if every slot sets logits_tensor
    const agx_sample_slot_desc * slots,
    uint32_t                     n_slots,
    uint32_t                     flags,
    int32_t *                    out_tokens,            // [n_slots]
    float *                      out_probs);            // optional [n_slots]

typedef bool (*agx_copy_tensor_bytes_async_fn)(
    ggml_backend_t             backend, // optional (NULL resolves AGX0 from src/dst tensor)
    const struct ggml_tensor * src,
    size_t                     src_offset,
    struct ggml_tensor *       dst,
    size_t                     dst_offset,
    size_t                     n_bytes);

GGML_BACKEND_API bool agx_sample_batch_logits(
    ggml_backend_t               backend,
    const struct ggml_tensor *   default_logits_tensor,
    const agx_sample_slot_desc * slots,
    uint32_t                     n_slots,
    uint32_t                     flags,
    int32_t *                    out_tokens,
    float *                      out_probs);

GGML_BACKEND_API bool agx_copy_tensor_bytes_async(
    ggml_backend_t             backend,
    const struct ggml_tensor * src,
    size_t                     src_offset,
    struct ggml_tensor *       dst,
    size_t                     dst_offset,
    size_t                     n_bytes);

#ifdef __cplusplus
}
#endif
