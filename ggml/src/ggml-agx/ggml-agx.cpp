#include "ggml-agx.h"
#include "agx-common.h"
#include "agx-drm.h"
#include "agx-cdm.h"
#include "agx-compiler.h"
#if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include "agx-graph-shaders.h"
#if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic pop
#endif

#include "ggml-backend-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// ============================================================================
// Weak Fallback Stubs for Pillar 2 (agx-repack.cpp) & Pillar 3 (agx-graph-exec.cpp)
// ============================================================================
// Strong definitions in agx-repack.cpp and agx-graph-exec.cpp automatically
// override these when linked into libggml-agx.

#if defined(__GNUC__) || defined(__clang__)
#    define AGX_WEAK __attribute__((weak))
#else
#    define AGX_WEAK
#endif

extern "C" {

AGX_WEAK bool agx_repack_supports_tensor(const struct ggml_tensor * tensor) {
    (void) tensor;
    return false;
}

AGX_WEAK size_t agx_repack_get_alloc_size(const struct ggml_tensor * tensor) {
    return tensor ? ggml_nbytes(tensor) : 0;
}

AGX_WEAK void agx_repack_set_tensor(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (tensor && tensor->data && data && size > 0) {
        std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    }
}

AGX_WEAK void agx_repack_get_tensor(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (tensor && tensor->data && data && size > 0) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
    }
}

AGX_WEAK bool agx_supports_op(const agx_drm_device * dev, const struct ggml_tensor * op) {
    (void) dev;
    (void) op;
    return false;
}

AGX_WEAK bool agx_inkling2_try_execute(agx_backend_context * ctx, struct ggml_cgraph * cgraph) {
    (void) ctx;
    (void) cgraph;
    return false;
}

AGX_WEAK enum ggml_status agx_graph_compute(agx_backend_context * ctx, struct ggml_cgraph * cgraph) {
    (void) ctx;
    (void) cgraph;
    return GGML_STATUS_FAILED;
}

AGX_WEAK void agx_graph_optimize(agx_backend_context * ctx, struct ggml_cgraph * cgraph,
                                 struct ggml_backend_graph_optimize_params * params) {
    (void) ctx;
    (void) cgraph;
    (void) params;
}

AGX_WEAK void agx_graph_exec_cleanup(agx_backend_context * ctx) {
    (void) ctx;
}

} // extern "C"

// ============================================================================
// Shared Device Singleton (One DRM VM shared across all AGX0 buffers & streams)
// ============================================================================

namespace {

// Threshold above which single non-repack allocations default to cold streaming VA policy
// (e.g. 14.7 GB MoE expert blobs or >1 GiB Full KV caches) to keep the 48 MB SLC free for
// hot working sets. Keep <= 1 GiB allocations (notably the ~646 MiB llama-server -c 40960
// compute/activation buffer, whose hot per-layer activation working set is ~25-40 MiB) on
// AGX_BO_SLC_PIN so multi-chunk PP activations hit the 48 MB SLC just like llama-bench.
constexpr size_t kAgxSlcPinMaxBufferBytes    = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kAgxRepackSlcPinMaxBytes    = AGX_SLC_BYTES; // 48 MiB

struct agx_device_state {
    int                    dev_num = 0;
    std::mutex             mtx;
    agx_drm_device *       drm     = nullptr;
    agx_compiler *         compiler = nullptr;
    std::string            name;
    std::string            description;
    agx_drm_device_info    info{};
    bool                   probed  = false;
    bool                   available = false;

    ggml_backend_device      dev{};
    ggml_backend_buffer_type buft_default{};
    ggml_backend_buffer_type buft_repack{};
    ggml_backend_buffer_type buft_host{};
    ggml_backend_buffer_type_t extra_bufts[2] = { nullptr, nullptr };

    // Wave 1: Lightweight auxiliary CDM stream & scratch BO for batched GPU sampling
    // and zero-sync D2D tensor copies (shares st->drm FIFO queue without touching ctx->stream replay cache).
    std::mutex               aux_mtx;
    std::atomic<bool>        aux_active{false};
    agx_cdm_stream *         aux_stream       = nullptr;
    agx_bo *                 aux_scratch_bo   = nullptr;
    size_t                   aux_scratch_cap  = 0;
    const agx_kernel *       k_copy_u32       = nullptr;
    const agx_kernel *       k_sample_scatter = nullptr;
    const agx_kernel *       k_sample_argmax  = nullptr;
    const agx_kernel *       k_sample_stoch   = nullptr;
};

static agx_device_state * g_agx_dev0 = nullptr;
static std::mutex         g_agx_global_mtx;

// Wave 5 Fail-Loud AGX0_Repack startup telemetry & regression guard (#120-proof)
static std::atomic<uint64_t> g_agx_repack_tensors_loaded{0};
static std::atomic<uint64_t> g_agx_repack_bytes_loaded{0};
static std::atomic<uint64_t> g_agx_unrepacked_large_eligible{0};
static std::atomic<bool>     g_agx_repack_startup_logged{false};

static agx_drm_device * agx_dev_ensure_open(agx_device_state * st) {
    if (!st) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    if (st->drm) {
        return st->drm;
    }
    st->drm = agx_drm_open(st->dev_num);
    if (st->drm) {
        st->info = agx_drm_get_info(st->drm);
        st->available = true;
    }
    return st->drm;
}

static agx_compiler * agx_dev_ensure_compiler(agx_device_state * st) {
    agx_drm_device * drm = agx_dev_ensure_open(st);
    if (!drm) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    if (!st->compiler) {
        const char * kdir = std::getenv("GGML_AGX_KERNEL_DIR");
#ifdef GGML_AGX_KERNEL_DIR
        if (!kdir || !kdir[0]) {
            kdir = GGML_AGX_KERNEL_DIR;
        }
#endif
        const char * cdir = std::getenv("GGML_AGX_CACHE_DIR");
        st->compiler = agx_compiler_create(drm, kdir, cdir);
    }
    return st->compiler;
}

static ggml_guid_t agx_backend_guid() {
    static ggml_guid guid = {
        0x41, 0x47, 0x58, 0x33, 0x42, 0x2d, 0x44, 0x52,
        0x4d, 0x2d, 0x43, 0x44, 0x4d, 0x30, 0x30, 0x31
    };
    return &guid;
}

// ============================================================================
// Wave 45 PP Multi-Chunk Async Overlap (Deferred set_tensor Staging)
// ============================================================================

extern "C" uint32_t agx_w45_pp_mask(void) {
    static const uint32_t mask = []() -> uint32_t {
        const char * v = std::getenv("GGML_AGX_W45_PP");
        if (!v || !*v) return 0x2u;
        return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    }();
    return mask;
}

extern "C" bool agx_w60_async_pp_enabled(void) {
    static const bool enabled = []() -> bool {
        const char * v = std::getenv("GGML_AGX_W60_ASYNC_PP");
        if (!v || !*v) return true; // default 1; set 0 for exact fc865e80f behavior
        return v[0] != '0';
    }();
    return enabled;
}

namespace {

struct agx_deferred_span {
    agx_drm_device * dev;
    uint8_t *        dst;
    size_t           off;
    size_t           size;
};

struct agx_deferred_queue {
    std::mutex                     mu;
    std::vector<agx_deferred_span> spans;
    std::vector<uint8_t>           staging;
};

agx_deferred_queue & agx_get_deferred_queue() {
    static agx_deferred_queue q;
    return q;
}

std::atomic<uint32_t> g_agx_pp_async_in_flight{0u};
std::atomic<uint32_t> g_agx_pp_has_deferred{0u};

void agx_enqueue_deferred_write(agx_drm_device * dev, void * dst, const void * src, size_t size) {
    auto & q = agx_get_deferred_queue();
    std::lock_guard<std::mutex> lk(q.mu);
    const size_t off = q.staging.size();
    q.staging.resize(off + size);
    std::memcpy(q.staging.data() + off, src, size);
    q.spans.push_back({dev, static_cast<uint8_t *>(dst), off, size});
    g_agx_pp_has_deferred.store(1u, std::memory_order_release);
}

} // namespace

extern "C" void agx_pp_set_async_in_flight(uint32_t v) {
    g_agx_pp_async_in_flight.store(v, std::memory_order_release);
}

extern "C" void agx_pp_flush_deferred_writes(agx_drm_device * dev) {
    if (g_agx_pp_has_deferred.load(std::memory_order_acquire) == 0u) {
        return;
    }
    auto & q = agx_get_deferred_queue();
    std::lock_guard<std::mutex> lk(q.mu);
    if (q.spans.empty()) {
        g_agx_pp_has_deferred.store(0u, std::memory_order_release);
        return;
    }
    agx_drm_device * synced_dev = nullptr;
    for (const auto & sp : q.spans) {
        agx_drm_device * target_dev = sp.dev ? sp.dev : dev;
        if (target_dev && target_dev != synced_dev) {
            agx_drm_sync_all(target_dev);
            synced_dev = target_dev;
        }
    }
    if (dev && dev != synced_dev) {
        agx_drm_sync_all(dev);
    }
    for (const auto & sp : q.spans) {
        std::memcpy(sp.dst, q.staging.data() + sp.off, sp.size);
    }
    q.spans.clear();
    q.staging.clear();
    g_agx_pp_has_deferred.store(0u, std::memory_order_release);
    g_agx_pp_async_in_flight.store(0u, std::memory_order_release);
}

// ============================================================================
// Buffer Interface (AGX0 / AGX0_Repack / AGX_Host)
// ============================================================================

static void agx_buf_free(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (bctx) {
        if (bctx->bo) {
            // Drain any in-flight async GPU work before unbinding/freeing a device BO.
            if (bctx->dev) {
                agx_pp_flush_deferred_writes(bctx->dev);
                agx_drm_sync_all(bctx->dev);
                agx_pp_set_async_in_flight(0u);
            }
            agx_bo_free(bctx->dev, bctx->bo);
        }
        delete bctx;
        buffer->context = nullptr;
    }
}

static void * agx_buf_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    return bctx ? bctx->cpu_ptr : nullptr;
}

static enum ggml_status agx_buf_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    (void) buffer;
    (void) tensor;
    return GGML_STATUS_SUCCESS;
}

static void agx_buf_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                  uint8_t value, size_t offset, size_t size) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (tensor && tensor->data && size > 0) {
        if (bctx && bctx->dev && bctx->bo) {
            agx_pp_flush_deferred_writes(bctx->dev);
            agx_drm_sync_all(bctx->dev);
            agx_pp_set_async_in_flight(0u);
        }
        std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
    }
}

static void agx_buf_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                               const void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (!tensor || !tensor->data || !data || size == 0) {
        return;
    }
    if (bctx && bctx->is_repacked && agx_repack_supports_tensor(tensor)) {
        agx_repack_set_tensor(tensor, data, offset, size);
        if (offset == 0) {
            g_agx_repack_tensors_loaded.fetch_add(1, std::memory_order_relaxed);
        }
        g_agx_repack_bytes_loaded.fetch_add(size, std::memory_order_relaxed);
        return;
    }
    // AGX_Host buffers are GPU-mapped DRM BOs read directly by in-flight CDM work (e.g.
    // tokens, pos, kq_mask, rel_pos). Under Wave 60 Ping-Pong Async PP, in-flight PP chunks
    // read from their private AgxPingPongPool<2> snapshot BO (never the live AGX_Host BO),
    // so host writes overlap safely while device-side AGX0 input writes are deferred until
    // right before the next chunk's agx_cdm_submit!
    if (bctx && bctx->dev && bctx->bo) {
        const bool is_host = ggml_backend_buffer_is_host(buffer);
        const bool w60_pp  = agx_w60_async_pp_enabled();
        const bool async_pp_live = (g_agx_pp_async_in_flight.load(std::memory_order_acquire) != 0u);
        if (w60_pp && is_host && async_pp_live) {
            std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
            return;
        }
        if (!is_host &&
            (w60_pp || (agx_w45_pp_mask() & 1u) != 0u) &&
            async_pp_live &&
            size <= 64ULL * 1024ULL * 1024ULL) {
            agx_enqueue_deferred_write(bctx->dev, static_cast<uint8_t *>(tensor->data) + offset, data, size);
            return;
        }
        agx_pp_flush_deferred_writes(bctx->dev);
        agx_drm_sync_all(bctx->dev);
        agx_pp_set_async_in_flight(0u);
    }
    if (bctx && !bctx->is_repacked && !bctx->is_host_import && offset == 0 &&
        bctx->size >= 256ULL * 1024ULL * 1024ULL &&
        ggml_nbytes(tensor) >= 4ULL * 1024ULL * 1024ULL &&
        agx_repack_supports_tensor(tensor)) {
        g_agx_unrepacked_large_eligible.fetch_add(1, std::memory_order_relaxed);
    }
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}

static void agx_buf_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
                               void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (!tensor || !tensor->data || !data || size == 0) {
        return;
    }
    if (bctx && bctx->dev && bctx->bo) {
        agx_pp_flush_deferred_writes(bctx->dev);
        agx_drm_sync_all(bctx->dev);
        agx_pp_set_async_in_flight(0u);
    }
    if (bctx && bctx->is_repacked && agx_repack_supports_tensor(tensor)) {
        agx_repack_get_tensor(tensor, data, offset, size);
        return;
    }
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}

static bool agx_buf_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    auto * dst_ctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (!src || !dst || !src->data || !dst->data) {
        return false;
    }
    if (dst_ctx && dst_ctx->dev && dst_ctx->bo) {
        agx_pp_flush_deferred_writes(dst_ctx->dev);
        agx_drm_sync_all(dst_ctx->dev);
        agx_pp_set_async_in_flight(0u);
    }
    const bool dst_repacked = dst_ctx && dst_ctx->is_repacked && agx_repack_supports_tensor(dst);
    const bool src_repacked = agx_tensor_is_repacked(src) && agx_repack_supports_tensor(src);

    if (dst_repacked && !src_repacked) {
        if (ggml_backend_buffer_is_host(src->buffer) || agx_tensor_gpu_va(src) != 0) {
            agx_repack_set_tensor(dst, src->data, 0, ggml_nbytes(src));
            return true;
        }
        return false;
    }
    if (!dst_repacked && src_repacked) {
        if (ggml_backend_buffer_is_host(dst->buffer) || agx_tensor_gpu_va(dst) != 0) {
            agx_repack_get_tensor(src, dst->data, 0, ggml_nbytes(dst));
            return true;
        }
        return false;
    }
    if (dst_repacked && src_repacked) {
        const size_t nbytes = agx_repack_get_alloc_size(dst);
        if (nbytes == agx_repack_get_alloc_size(src)) {
            std::memcpy(dst->data, src->data, nbytes);
            return true;
        }
        return false;
    }
    // Unified memory: both src and dst are CPU-mapped coherent BOs or host memory.
    if (ggml_backend_buffer_is_host(src->buffer) || agx_tensor_gpu_va(src) != 0) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void agx_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<agx_buffer_ctx *>(buffer->context);
    if (bctx && bctx->cpu_ptr && bctx->size > 0) {
        if (bctx->dev && bctx->bo) {
            agx_pp_flush_deferred_writes(bctx->dev);
            agx_drm_sync_all(bctx->dev);
            agx_pp_set_async_in_flight(0u);
        }
        std::memset(bctx->cpu_ptr, value, bctx->size);
    }
}

static ggml_backend_buffer_i g_agx_buf_iface = {
    /* .free_buffer   = */ agx_buf_free,
    /* .get_base      = */ agx_buf_get_base,
    /* .init_tensor   = */ agx_buf_init_tensor,
    /* .memset_tensor = */ agx_buf_memset_tensor,
    /* .set_tensor    = */ agx_buf_set_tensor,
    /* .get_tensor    = */ agx_buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ agx_buf_cpy_tensor,
    /* .clear         = */ agx_buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// ============================================================================
// Buffer Types: AGX0 (SLC-partitioned), AGX0_Repack (128B super-tile), AGX_Host
// ============================================================================

struct agx_buft_ctx {
    agx_device_state * dev_state;
    bool               is_repack;
    bool               is_host;
};

static const char * agx_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto * ctx = static_cast<agx_buft_ctx *>(buft->context);
    if (ctx->is_host)   return "AGX_Host";
    if (ctx->is_repack) return "AGX0_Repack";
    return "AGX0";
}

static ggml_backend_buffer_t agx_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = static_cast<agx_buft_ctx *>(buft->context);
    agx_drm_device * drm = agx_dev_ensure_open(ctx->dev_state);
    if (!drm) {
        AGX_LOG_ERROR("alloc_buffer: failed to open AGX DRM device");
        return nullptr;
    }

    // Zero-size probe buffers (used by llama-model-loader::weight_buft_supported and
    // llama-model::buft_supported) carry only buft/repack metadata with zero DRM ioctls.
    if (size == 0) {
        auto * bctx = new agx_buffer_ctx();
        bctx->dev            = drm;
        bctx->bo             = nullptr;
        bctx->gpu_va         = 0;
        bctx->cpu_ptr        = nullptr;
        bctx->size           = 0;
        bctx->policy         = ctx->is_repack ? AGX_CACHE_SLC_STREAM : AGX_CACHE_SLC_PIN;
        bctx->is_repacked    = ctx->is_repack;
        bctx->is_host_import = false;
        return ggml_backend_buffer_init(buft, g_agx_buf_iface, bctx, 0);
    }

    const size_t alloc_size = std::max<size_t>(size, AGX_CACHE_LINE_BYTES);

    // Pillar 4: Partition BO/VM cache policy between 48 MB SLC-pinned hot working sets
    // and cold streaming weight/KV allocations.
    uint32_t bo_flags = 0;
    agx_cache_policy policy = AGX_CACHE_SLC_PIN;
    if (ctx->is_host) {
        policy   = AGX_CACHE_SLC_PIN;
        bo_flags = AGX_BO_SLC_PIN | AGX_BO_WRITEBACK;
    } else if (ctx->is_repack) {
        if (alloc_size > kAgxRepackSlcPinMaxBytes) {
            policy   = AGX_CACHE_SLC_STREAM;
            bo_flags = AGX_BO_SLC_STREAM | AGX_BO_READONLY;
        } else {
            policy   = AGX_CACHE_SLC_PIN;
            bo_flags = AGX_BO_SLC_PIN | AGX_BO_WRITEBACK | AGX_BO_READONLY;
        }
    } else {
        if (alloc_size > kAgxSlcPinMaxBufferBytes) {
            policy   = AGX_CACHE_SLC_STREAM;
            // Wave 24: Keep GPU SLC_STREAM policy for >1 GiB non-repack buffers (e.g. cold
            // unrepacked model weights / huge Full KV caches) while enabling CPU Write-Back
            // (ASAHI_GEM_WRITEBACK) for fast CPU access (~60 GB/s).
            bo_flags = AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK;
        } else {
            policy   = AGX_CACHE_SLC_PIN;
            bo_flags = AGX_BO_SLC_PIN | AGX_BO_WRITEBACK;
        }
    }

    const char * label = ctx->is_host ? "agx_host" : (ctx->is_repack ? "agx_repack" : "agx_buf");
    agx_bo * bo = agx_bo_alloc(drm, alloc_size, bo_flags, label);
    if (!bo) {
        AGX_LOG_ERROR("alloc_buffer(%s, %zu bytes, policy=%u) failed", label, alloc_size, policy);
        return nullptr;
    }

    auto * bctx = new agx_buffer_ctx();
    bctx->dev            = drm;
    bctx->bo             = bo;
    bctx->gpu_va         = bo->gpu_va;
    bctx->cpu_ptr        = bo->cpu_ptr;
    bctx->size           = bo->size;
    bctx->policy         = policy;
    bctx->is_repacked    = ctx->is_repack;
    bctx->is_host_import = false;

    return ggml_backend_buffer_init(buft, g_agx_buf_iface, bctx, size);
}

static size_t agx_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    // Always 128-byte cache-line aligned for AGX3 SLC & super-tile loads.
    return AGX_CACHE_LINE_BYTES;
}

static size_t agx_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * ctx = static_cast<agx_buft_ctx *>(buft->context);
    constexpr size_t kMaxBoBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB per DRM BO
    if (ctx && ctx->dev_state && ctx->dev_state->info.client_memory_limit > 0) {
        return std::min<size_t>(ctx->dev_state->info.client_memory_limit, kMaxBoBytes);
    }
    return kMaxBoBytes;
}

static size_t agx_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    auto * ctx = static_cast<agx_buft_ctx *>(buft->context);
    if (ctx && ctx->is_repack && agx_repack_supports_tensor(tensor)) {
        return agx_align_up(agx_repack_get_alloc_size(tensor), AGX_CACHE_LINE_BYTES);
    }
    return ggml_nbytes(tensor);
}

static bool agx_buft_is_host(ggml_backend_buffer_type_t buft) {
    auto * ctx = static_cast<agx_buft_ctx *>(buft->context);
    return ctx ? ctx->is_host : false;
}

static ggml_backend_buffer_type_i g_agx_buft_iface = {
    /* .get_name         = */ agx_buft_get_name,
    /* .alloc_buffer     = */ agx_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ agx_buft_get_alignment,
    /* .get_max_size     = */ agx_buft_get_max_size,
    /* .get_alloc_size   = */ agx_buft_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ agx_buft_is_host,
};

// ============================================================================
// Backend Stream Interface (ggml_backend_i)
// ============================================================================

static const char * agx_backend_get_name(ggml_backend_t backend) {
    (void) backend;
    return "AGX0";
}

static void agx_backend_free(ggml_backend_t backend) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (ctx) {
        if (ctx->stream) {
            agx_cdm_wait(ctx->stream, nullptr);
        }
        agx_graph_exec_cleanup(ctx);
        if (ctx->slc_arena) {
            agx_slc_arena_destroy(ctx->drm, ctx->slc_arena);
            ctx->slc_arena = nullptr;
        }
        if (ctx->stream) {
            agx_cdm_stream_destroy(ctx->stream);
            ctx->stream = nullptr;
        }
        delete ctx;
    }
    delete backend;
}

static void agx_backend_synchronize(ggml_backend_t backend) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (ctx && ctx->drm) {
        agx_pp_flush_deferred_writes(ctx->drm);
    }
    if (ctx && ctx->stream) {
        agx_cdm_wait(ctx->stream, nullptr);
    }
    if (g_agx_dev0 && g_agx_dev0->aux_active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_agx_dev0->aux_mtx);
        if (g_agx_dev0->aux_stream && agx_cdm_in_flight_point(g_agx_dev0->aux_stream) != 0) {
            agx_cdm_wait(g_agx_dev0->aux_stream, nullptr);
        }
    }
    agx_pp_set_async_in_flight(0u);
}

static void agx_backend_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor,
                                         const void * data, size_t offset, size_t size) {
    const bool w60_pp = agx_w60_async_pp_enabled();
    if ((w60_pp || (agx_w45_pp_mask() & 1u) != 0u) &&
        g_agx_pp_async_in_flight.load(std::memory_order_acquire) != 0u &&
        tensor && tensor->buffer &&
        (w60_pp || !ggml_backend_buffer_is_host(tensor->buffer)) &&
        size <= 64ULL * 1024ULL * 1024ULL) {
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }
    agx_backend_synchronize(backend);
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void agx_backend_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor,
                                         void * data, size_t offset, size_t size) {
    agx_backend_synchronize(backend);
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static bool agx_backend_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                         const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (ggml_backend_is_agx(backend_src)) {
        agx_backend_synchronize(backend_src);
    }
    if (ggml_backend_is_agx(backend_dst) && backend_dst != backend_src) {
        agx_backend_synchronize(backend_dst);
    }
    return agx_buf_cpy_tensor(dst->buffer, src, dst);
}

static bool agx_stats_env_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_AGX_STATS");
        return v && v[0] && v[0] != '0';
    }();
    return enabled;
}

static bool agx_megakernel_enabled() {
    const char * v = std::getenv("GGML_AGX_NO_MEGAKERNEL");
    return !(v && v[0] && v[0] != '0');
}

extern "C" void     agx_inkling2_set_dspark_active_drafts(uint32_t n);
extern "C" uint32_t agx_inkling2_consume_dspark_active_drafts(void);

static std::atomic<uint32_t> g_agx_dspark_draft_hint_mirror{0u};

static void agx_set_dspark_active_drafts_wrapped(uint32_t n) {
    g_agx_dspark_draft_hint_mirror.store(n, std::memory_order_relaxed);
    agx_inkling2_set_dspark_active_drafts(n);
}

static inline uint64_t agx_mix64_a(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31);
}

static inline uint64_t agx_mix64_b(uint64_t h, uint64_t v) {
    h ^= (v * 0x94d049bb133111ebULL) + 0x517cc1b727220a95ULL;
    h = (h << 27) | (h >> 37);
    return h * 0x2545f4914f6cdd1dULL;
}

// Fast 128-bit structural + GPU-VA fingerprint of a ggml_cgraph (~15-25 us for 3,000 nodes).
// Captures every node op, type, flags, ne[4], nb[4], op_params[16], dst/src GPU VAs,
// view_offs/view_src VAs, and src op/type — guaranteeing zero aliasing across M, n_kv,
// kv_dtype, n_outputs, or tensor layout changes even when llama_context rebuilds the graph
// with a new cgraph->uid.
static void agx_compute_cgraph_fingerprint(const struct ggml_cgraph * cgraph,
                                           uint64_t *                 out_lo,
                                           uint64_t *                 out_hi) {
    uint64_t h0 = agx_mix64_a(0x243f6a8885a308d3ULL,
                              (static_cast<uint64_t>(static_cast<uint32_t>(cgraph->n_nodes)) << 32) |
                              static_cast<uint64_t>(static_cast<uint32_t>(cgraph->n_leafs)));
    uint64_t h1 = agx_mix64_b(0x13198a2e03707344ULL,
                              static_cast<uint64_t>(static_cast<uint32_t>(cgraph->n_nodes)));

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) {
            h0 = agx_mix64_a(h0, 0xdead0001ULL + static_cast<uint64_t>(i));
            h1 = agx_mix64_b(h1, 0xdead0002ULL + static_cast<uint64_t>(i));
            continue;
        }
        const uint64_t meta = (static_cast<uint64_t>(static_cast<uint32_t>(n->op)) << 40) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(n->type)) << 24) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(n->flags)) & 0xffffffULL);
        const uint64_t dst_va = agx_tensor_gpu_va(n);
        h0 = agx_mix64_a(h0, meta ^ dst_va);
        h1 = agx_mix64_b(h1, dst_va);

        const uint64_t ne01 = static_cast<uint64_t>(n->ne[0]) ^ (static_cast<uint64_t>(n->ne[1]) * 0x9e3779b185ebca87ULL);
        const uint64_t ne23 = static_cast<uint64_t>(n->ne[2]) ^ (static_cast<uint64_t>(n->ne[3]) * 0xc2b2ae3d27d4eb4fULL);
        const uint64_t nb01 = static_cast<uint64_t>(n->nb[0]) ^ (static_cast<uint64_t>(n->nb[1]) * 0x165667b19e3779f9ULL);
        const uint64_t nb23 = static_cast<uint64_t>(n->nb[2]) ^ (static_cast<uint64_t>(n->nb[3]) * 0x85ebca77c2b2ae63ULL);
        h0 = agx_mix64_a(h0, ne01 ^ nb23);
        h1 = agx_mix64_b(h1, ne23 ^ nb01);

        if (n->view_src) {
            const uint64_t vva = agx_tensor_gpu_va(n->view_src);
            h0 = agx_mix64_a(h0, vva ^ static_cast<uint64_t>(n->view_offs));
            h1 = agx_mix64_b(h1, static_cast<uint64_t>(n->view_offs));
        }

        // Hash all 64 bytes of op_params (8 x u64)
        uint64_t opp[8];
        static_assert(sizeof(n->op_params) == sizeof(opp), "GGML_MAX_OP_PARAMS expected 64 bytes");
        std::memcpy(opp, n->op_params, sizeof(opp));
        const uint64_t op_fold0 = opp[0] ^ (opp[1] * 0x9e3779b97f4a7c15ULL) ^ opp[2] ^ (opp[3] * 0xbf58476d1ce4e5b9ULL);
        const uint64_t op_fold1 = opp[4] ^ (opp[5] * 0x94d049bb133111ebULL) ^ opp[6] ^ (opp[7] * 0x2545f4914f6cdd1dULL);
        if ((op_fold0 | op_fold1) != 0ULL) {
            h0 = agx_mix64_a(h0, op_fold0);
            h1 = agx_mix64_b(h1, op_fold1);
        }

        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const struct ggml_tensor * src = n->src[s];
            if (!src) {
                continue;
            }
            const uint64_t sva = agx_tensor_gpu_va(src);
            const uint64_t smeta = (static_cast<uint64_t>(s) << 48) |
                                   (static_cast<uint64_t>(static_cast<uint32_t>(src->op)) << 24) |
                                   static_cast<uint64_t>(static_cast<uint32_t>(src->type));
            const uint64_t sne = static_cast<uint64_t>(src->ne[0]) ^
                                 (static_cast<uint64_t>(src->ne[1]) << 17) ^
                                 (static_cast<uint64_t>(src->ne[2]) << 34) ^
                                 (static_cast<uint64_t>(src->ne[3]) << 49);
            const uint64_t snb = static_cast<uint64_t>(src->nb[0]) ^
                                 (static_cast<uint64_t>(src->nb[1]) << 11) ^
                                 (static_cast<uint64_t>(src->nb[2]) << 23) ^
                                 (static_cast<uint64_t>(src->nb[3]) << 37);
            h0 = agx_mix64_a(h0, smeta ^ sva ^ sne);
            h1 = agx_mix64_b(h1, sva ^ snb);
            if (src->view_src) {
                h1 = agx_mix64_b(h1, agx_tensor_gpu_va(src->view_src) ^ static_cast<uint64_t>(src->view_offs));
            }
        }
    }

    for (int i = 0; i < cgraph->n_leafs; ++i) {
        const struct ggml_tensor * lf = cgraph->leafs[i];
        if (!lf) {
            continue;
        }
        const uint64_t lva = agx_tensor_gpu_va(lf);
        const uint64_t lne = static_cast<uint64_t>(lf->ne[0]) ^ (static_cast<uint64_t>(lf->ne[1]) << 21) ^
                             (static_cast<uint64_t>(static_cast<uint32_t>(lf->type)) << 48);
        h0 = agx_mix64_a(h0, lva ^ lne);
        h1 = agx_mix64_b(h1, lva);
    }

    *out_lo = h0;
    *out_hi = h1;
}

// Wave 1 multi-seq GDN safety signature for REPLAY-M8:
// For single-seq graphs (n_rs <= 1) or non-recurrent graphs, returns 0 (always safe).
// For multi-seq graphs (n_rs > 1), returns (0x8000 | base) iff rs_s_copy[i] == base + i
// for all i, else 0x7FFF (non-identity permutation/reset), guaranteeing that multi-seq
// in-place GET_ROWS absorption in agx-graph-exec.cpp never aliases across changing s_copy!
static uint16_t agx_compute_rs_scopy_sig(const struct ggml_cgraph * cgraph) {
    if (!cgraph) {
        return 0u;
    }
    const struct ggml_tensor * sc = nullptr;
    for (int i = 0; i < cgraph->n_leafs; ++i) {
        const struct ggml_tensor * lf = cgraph->leafs[i];
        if (lf && lf->type == GGML_TYPE_I32 && lf->name[0] == 'r' && std::strcmp(lf->name, "rs_s_copy") == 0) {
            sc = lf;
            break;
        }
    }
    if (!sc || sc->ne[0] <= 1 || !sc->data) {
        return 0u;
    }
    const int64_t n = sc->ne[0];
    const int32_t * vals = static_cast<const int32_t *>(sc->data);
    const int32_t base = vals[0];
    if (base < 0 || base > 0x7FFE) {
        return 0x7FFFu;
    }
    for (int64_t i = 1; i < n; ++i) {
        if (vals[i] != base + static_cast<int32_t>(i)) {
            return 0x7FFFu;
        }
    }
    return static_cast<uint16_t>(0x8000u | (static_cast<uint32_t>(base) & 0x7FFFu));
}

static enum ggml_status agx_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (!ctx || !ctx->drm || !ctx->stream) {
        return GGML_STATUS_FAILED;
    }
    if (!cgraph || cgraph->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // Wave 5 Fail-Loud AGX0_Repack startup verification: log active repacked count once
    // and hard-fail if a large (>64 MiB) model buffer loaded repackable weights without
    // AGX0_Repack while GGML_AGX_NO_REPACK is unset (#120 zero-size probe regression guard).
    if (!g_agx_repack_startup_logged.load(std::memory_order_acquire)) {
        const uint64_t n_rep   = g_agx_repack_tensors_loaded.load(std::memory_order_relaxed);
        const uint64_t b_rep   = g_agx_repack_bytes_loaded.load(std::memory_order_relaxed);
        const uint64_t n_unrep = g_agx_unrepacked_large_eligible.load(std::memory_order_relaxed);
        const bool no_repack   = (std::getenv("GGML_AGX_NO_REPACK") != nullptr);
        if (n_rep > 0 || n_unrep > 0) {
            if (!g_agx_repack_startup_logged.exchange(true, std::memory_order_acq_rel)) {
                AGX_LOG_INFO("AGX0_Repack startup audit: repacked=%llu tensors (%.2f MiB), unrepacked_large_eligible=%llu (GGML_AGX_NO_REPACK=%d)",
                             (unsigned long long) n_rep,
                             static_cast<double>(b_rep) / (1024.0 * 1024.0),
                             (unsigned long long) n_unrep,
                             no_repack ? 1 : 0);
            }
            if (!no_repack && n_rep == 0 && n_unrep >= 8) {
                AGX_LOG_ERROR("FAIL-LOUD: AGX0_Repack active count is 0 despite %llu large repack-eligible weight tensors (GGML_AGX_NO_REPACK unset)!",
                              (unsigned long long) n_unrep);
                return GGML_STATUS_FAILED;
            }
        }
    }

    const bool w60_async_pp = agx_w60_async_pp_enabled();
    // Detect large PP graphs (M > 8, n_nodes >= 1024) up front so we:
    //  1) bypass M=1..8 CDM replay cache under W60 ping-pong async PP (preserving
    //     double-buffered ring[0]/ring[1] and never caching ephemeral slot VAs),
    //  2) skip M<=8 megakernel discovery and keep deferred set_tensor writes pending
    //     through agx_graph_compute's CPU encode phase!
    bool is_large_pp = false;
    if ((w60_async_pp || (agx_w45_pp_mask() & 0x1u) != 0u) && cgraph->n_nodes >= 1024) {
        const int scan_lim = std::min(cgraph->n_nodes, 128);
        for (int i = 0; i < scan_lim; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (!nd || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !nd->src[0] || !nd->src[1]) continue;
            if (nd->op == GGML_OP_GET_ROWS &&
                std::strcmp(nd->src[0]->name, "token_embd.weight") == 0) {
                is_large_pp = (nd->src[1]->ne[0] > 8);
                break;
            }
        }
    }

    const bool use_megakernel = agx_megakernel_enabled();
    // Gate 8-slot M=1..8 CDM replay cache to full target graphs (n_nodes >= 1024, ~753 dispatches / 3.5ms encode)
    // AND Qwen4 1-layer MTP draft graphs (~100-180 nodes alternating Inject+Draft M=2..4 & Draft M=1, ~0.3ms encode!).
    // Small Inkling DSpark drafter graphs (3-layer Draft) stay on the Wave 12 0-wait pipelined double-ring!
    bool is_qwen4_mtp = false;
    if (cgraph->n_nodes >= 64 && cgraph->n_nodes < 1024) {
        const int scan_mtp = std::min(cgraph->n_nodes, 32);
        for (int i = 0; i < scan_mtp; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (nd && std::strncmp(nd->name, "mtp_", 4) == 0) {
                is_qwen4_mtp = true;
                break;
            }
        }
    }
    const bool use_cache_m8   = agx_cdm_cache_m8_enabled() &&
                                (cgraph->n_nodes >= 1024 || is_qwen4_mtp) &&
                                !(w60_async_pp && is_large_pp);
    if (!use_cache_m8 && ctx->last_replay_megakernel != use_megakernel) {
        agx_cdm_stream_invalidate_replay(ctx->stream);
    }

    const uint32_t dspark_hint  = g_agx_dspark_draft_hint_mirror.load(std::memory_order_relaxed);
    const uint16_t rs_scopy_sig = agx_compute_rs_scopy_sig(cgraph);
    const uint32_t replay_hint  = (dspark_hint & 0xFFFFu) | (static_cast<uint32_t>(rs_scopy_sig) << 16u);
    const bool can_replay = !ctx->debug && !ctx->profile &&
                            cgraph->uid != 0 &&
                            !(w60_async_pp && is_large_pp) &&
                            (use_cache_m8 || rs_scopy_sig == 0u) &&
                            agx_cdm_replay_enabled();

    agx_cdm_replay_key m8_key{};
    bool has_m8_fp = false;
    int  rec_slot  = -1;

    if (can_replay && use_cache_m8) {
        const void * first_node = cgraph->nodes[0];
        const void * last_node  = cgraph->nodes[cgraph->n_nodes - 1];
        const uint64_t bo_epoch = agx_drm_get_bo_epoch(ctx->drm);

        // 1. O(1) fast-path lookup by cgraph->uid across all 8 cache slots (< 50 ns)
        int hit_slot = agx_cdm_stream_find_cache_uid(ctx->stream, cgraph->uid, cgraph->n_nodes,
                                                     first_node, last_node, bo_epoch,
                                                     replay_hint, use_megakernel);
        // 2. Structural + VA 128-bit fingerprint lookup (~20 us) handles M-switches after
        //    llama_context rebuilds the graph with a brand-new cgraph->uid!
        if (hit_slot < 0) {
            m8_key.graph_uid      = cgraph->uid;
            m8_key.n_nodes        = cgraph->n_nodes;
            m8_key.first_node     = first_node;
            m8_key.last_node      = last_node;
            m8_key.bo_epoch       = bo_epoch;
            m8_key.dspark_hint    = replay_hint;
            m8_key.use_megakernel = use_megakernel;
            agx_compute_cgraph_fingerprint(cgraph, &m8_key.fp_lo, &m8_key.fp_hi);
            has_m8_fp = true;
            hit_slot = agx_cdm_stream_find_cache_fp(ctx->stream, m8_key);
        }

        if (hit_slot >= 0) {
            agx_pp_flush_deferred_writes(ctx->drm);
            if (agx_cdm_in_flight_point(ctx->stream) != 0) {
                if (agx_cdm_wait(ctx->stream, nullptr) != 0) {
                    agx_cdm_stream_invalidate_replay(ctx->stream);
                    return GGML_STATUS_FAILED;
                }
            }
            agx_pp_set_async_in_flight(0u);
            if (ctx->slc_arena) {
                agx_slc_arena_prepare_sense_barrier_replay(ctx->slc_arena);
            }
            if (dspark_hint != 0u) {
                (void) agx_inkling2_consume_dspark_active_drafts();
                g_agx_dspark_draft_hint_mirror.store(0u, std::memory_order_relaxed);
            }
            const bool sync_replay = agx_stats_env_enabled();
            int replay_ret = 0;
            if (agx_cdm_stream_replay_cache_slot(ctx->stream, hit_slot,
                                                 /*wait=*/sync_replay, /*out_gpu_ns=*/nullptr, &replay_ret)) {
                if (replay_ret != 0) {
                    AGX_LOG_ERROR("agx_backend_graph_compute: CDM M8 replay submit failed (%d)", replay_ret);
                    return GGML_STATUS_FAILED;
                }
                return GGML_STATUS_SUCCESS;
            }
        }

        // Miss: reserve an LRU victim slot so agx_cdm_stream_reset() records directly into it!
        rec_slot = agx_cdm_stream_prepare_cache_record(ctx->stream, bo_epoch);
    } else if (can_replay) {
        const void * first_node = cgraph->nodes[0];
        const void * last_node  = cgraph->nodes[cgraph->n_nodes - 1];
        const uint64_t bo_epoch = agx_drm_get_bo_epoch(ctx->drm);
        if (agx_cdm_stream_matches_replay(ctx->stream, cgraph->uid, cgraph->n_nodes,
                                          first_node, last_node, bo_epoch)) {
            agx_pp_flush_deferred_writes(ctx->drm);
            // Drain any in-flight async submission before resetting shared sense-barrier
            // state and re-submitting the same recorded CDM ring.
            if (agx_cdm_in_flight_point(ctx->stream) != 0) {
                if (agx_cdm_wait(ctx->stream, nullptr) != 0) {
                    agx_cdm_stream_invalidate_replay(ctx->stream);
                    return GGML_STATUS_FAILED;
                }
            }
            agx_pp_set_async_in_flight(0u);
            if (ctx->slc_arena) {
                agx_slc_arena_prepare_sense_barrier_replay(ctx->slc_arena);
            }
            if (dspark_hint != 0u) {
                (void) agx_inkling2_consume_dspark_active_drafts();
                g_agx_dspark_draft_hint_mirror.store(0u, std::memory_order_relaxed);
            }
            const bool sync_replay = agx_stats_env_enabled();
            int replay_ret = 0;
            if (agx_cdm_stream_try_replay(ctx->stream, cgraph->uid, cgraph->n_nodes,
                                          first_node, last_node, bo_epoch,
                                          /*wait=*/sync_replay, /*out_gpu_ns=*/nullptr, &replay_ret)) {
                if (replay_ret != 0) {
                    AGX_LOG_ERROR("agx_backend_graph_compute: CDM replay submit failed (%d)", replay_ret);
                    return GGML_STATUS_FAILED;
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

    const uint64_t submits_before = agx_cdm_stream_submit_count(ctx->stream);
    enum ggml_status st = GGML_STATUS_FAILED;
    bool handled = false;

    if (use_megakernel && !is_large_pp) {
        // Flush any deferred PP set_tensor writes before entering M=1..8 megakernel
        // or DSpark Inject/Draft (e.g. final M=4 tail chunk after an async M=2048 PP chunk).
        if (g_agx_pp_has_deferred.load(std::memory_order_acquire) != 0u) {
            agx_pp_flush_deferred_writes(ctx->drm);
        }
        if (agx_inkling2_try_execute(ctx, cgraph)) {
            handled = true;
            st = (agx_drm_vm_error(ctx->drm) == 0) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        } else if (agx_drm_vm_error(ctx->drm) != 0) {
            handled = true;
            st = GGML_STATUS_FAILED;
        }
    }
    if (!handled) {
        st = agx_graph_compute(ctx, cgraph);
    }

    if (dspark_hint != 0u) {
        g_agx_dspark_draft_hint_mirror.store(0u, std::memory_order_relaxed);
    }

    if (can_replay && use_cache_m8) {
        const uint64_t submits_after = agx_cdm_stream_submit_count(ctx->stream);
        if (st == GGML_STATUS_SUCCESS &&
            rec_slot >= 0 &&
            submits_after == submits_before + 1ULL &&
            agx_cdm_stream_is_replayable(ctx->stream) &&
            agx_drm_vm_error(ctx->drm) == 0) {
            if (!has_m8_fp) {
                m8_key.graph_uid      = cgraph->uid;
                m8_key.n_nodes        = cgraph->n_nodes;
                m8_key.first_node     = cgraph->nodes[0];
                m8_key.last_node      = cgraph->nodes[cgraph->n_nodes - 1];
                m8_key.dspark_hint    = replay_hint;
                m8_key.use_megakernel = use_megakernel;
                agx_compute_cgraph_fingerprint(cgraph, &m8_key.fp_lo, &m8_key.fp_hi);
            }
            m8_key.bo_epoch = agx_drm_get_bo_epoch(ctx->drm);
            agx_cdm_stream_commit_cache_record(ctx->stream, rec_slot, m8_key);
            ctx->last_replay_megakernel = use_megakernel;
        } else if (rec_slot >= 0) {
            agx_cdm_stream_abort_cache_record(ctx->stream, rec_slot);
        }
    } else if (st == GGML_STATUS_SUCCESS && can_replay) {
        const uint64_t submits_after = agx_cdm_stream_submit_count(ctx->stream);
        if (submits_after == submits_before + 1ULL &&
            agx_cdm_stream_is_replayable(ctx->stream) &&
            agx_drm_vm_error(ctx->drm) == 0) {
            const uint64_t bo_epoch_after = agx_drm_get_bo_epoch(ctx->drm);
            agx_cdm_stream_tag_replay(ctx->stream, cgraph->uid, cgraph->n_nodes,
                                      cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1],
                                      bo_epoch_after);
            ctx->last_replay_megakernel = use_megakernel;
        } else if (!agx_cdm_cache_m8_enabled()) {
            agx_cdm_stream_invalidate_replay(ctx->stream);
        }
    } else if (!agx_cdm_cache_m8_enabled()) {
        agx_cdm_stream_invalidate_replay(ctx->stream);
    }
    return st;
}

static void agx_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
                                       struct ggml_backend_graph_optimize_params * params) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (ctx) {
        // Under Wave 42 8-slot CDM replay cache, bo_epoch automatically invalidates
        // any cached slot if agx_graph_optimize allocates/frees a scratch BO; do NOT
        // wipe valid M-slots on every ggml_backend_sched_alloc_graph()!
        if (ctx->stream && !agx_cdm_cache_m8_enabled()) {
            agx_cdm_stream_invalidate_replay(ctx->stream);
        }
        agx_graph_optimize(ctx, cgraph, params);
    }
}

struct agx_event_state {
    std::atomic<agx_drm_device *> drm{nullptr};
    std::atomic<uint64_t>         timeline_point{0};
};

static void agx_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (event && event->context) {
        auto * ev = static_cast<agx_event_state *>(event->context);
        uint64_t pt = (ctx && ctx->stream) ? agx_cdm_in_flight_point(ctx->stream) : 0ULL;
        if (g_agx_dev0 && g_agx_dev0->aux_active.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(g_agx_dev0->aux_mtx);
            if (g_agx_dev0->aux_stream) {
                const uint64_t pt_aux = agx_cdm_in_flight_point(g_agx_dev0->aux_stream);
                if (pt_aux > pt) pt = pt_aux;
            }
        }
        ev->drm.store(ctx ? ctx->drm : nullptr, std::memory_order_relaxed);
        ev->timeline_point.store(pt, std::memory_order_release);
    }
}

static void agx_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<agx_backend_context *>(backend->context);
    if (!event || !event->context) {
        return;
    }
    auto * ev = static_cast<agx_event_state *>(event->context);
    const uint64_t pt = ev->timeline_point.load(std::memory_order_acquire);
    agx_drm_device * drm = ev->drm.load(std::memory_order_relaxed);
    // Same-device submits share a single FIFO hardware queue with automatic CDM barriers
    // in agx_drm_submit_cdm; only synchronize on host if waiting across different devices.
    if (pt != 0 && drm && (!ctx || ctx->drm != drm)) {
        agx_drm_wait_timeline(drm, pt, UINT64_MAX);
    }
}

static ggml_backend_i g_agx_backend_iface = {
    /* .get_name            = */ agx_backend_get_name,
    /* .free                = */ agx_backend_free,
    /* .set_tensor_async    = */ agx_backend_set_tensor_async,
    /* .get_tensor_async    = */ agx_backend_get_tensor_async,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ agx_backend_cpy_tensor_async,
    /* .synchronize         = */ agx_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ agx_backend_graph_compute,
    /* .event_record        = */ agx_backend_event_record,
    /* .event_wait          = */ agx_backend_event_wait,
    /* .graph_optimize      = */ agx_backend_graph_optimize,
};

// ============================================================================
// Device Interface (ggml_backend_device_i)
// ============================================================================

static const char * agx_dev_get_name(ggml_backend_dev_t dev) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    return st->name.c_str();
}

static const char * agx_dev_get_description(ggml_backend_dev_t dev) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    return st->description.c_str();
}

static void agx_dev_get_memory(ggml_backend_dev_t dev, size_t * free_bytes, size_t * total_bytes) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    agx_drm_device * drm = agx_dev_ensure_open(st);
    if (drm) {
        agx_drm_memory_stats mstats{};
        agx_drm_get_memory_stats(drm, &mstats);
        if (free_bytes)  *free_bytes  = static_cast<size_t>(mstats.free_estimate_bytes);
        if (total_bytes) *total_bytes = static_cast<size_t>(mstats.memory_limit_bytes);
        return;
    }
    if (free_bytes)  *free_bytes  = static_cast<size_t>(st->info.client_memory_limit);
    if (total_bytes) *total_bytes = static_cast<size_t>(st->info.client_memory_limit);
}

static enum ggml_backend_dev_type agx_dev_get_type(ggml_backend_dev_t dev) {
    (void) dev;
    // Matches ggml-metal so llama.cpp selects AGX0 as primary GPU on M4 Max.
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void agx_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = agx_dev_get_name(dev);
    props->description = agx_dev_get_description(dev);
    props->type        = agx_dev_get_type(dev);
    agx_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
    props->caps.async                = true;
    props->caps.host_buffer          = true;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events               = true;
}

static ggml_backend_t agx_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    (void) params;
    auto * st = static_cast<agx_device_state *>(dev->context);
    agx_drm_device * drm = agx_dev_ensure_open(st);
    if (!drm) {
        AGX_LOG_ERROR("init_backend: failed to open drm_asahi device %d", st->dev_num);
        return nullptr;
    }
    agx_compiler * compiler = agx_dev_ensure_compiler(st);
    agx_cdm_stream * stream = agx_cdm_stream_create(drm);
    if (!stream) {
        AGX_LOG_ERROR("init_backend: failed to create CDM command stream");
        return nullptr;
    }

    auto * ctx = new agx_backend_context();
    std::memset(ctx, 0, sizeof(*ctx));
    ctx->dev_num  = st->dev_num;
    ctx->drm      = drm;
    ctx->compiler = compiler;
    ctx->stream   = stream;
#ifdef GGML_AGX_DEBUG
    ctx->debug    = true;
#else
    ctx->debug    = (std::getenv("GGML_AGX_DEBUG") != nullptr);
#endif
    ctx->profile  = (std::getenv("GGML_AGX_PROFILE") != nullptr);

    auto * backend = new ggml_backend();
    backend->guid    = agx_backend_guid();
    backend->iface   = g_agx_backend_iface;
    backend->device  = dev;
    backend->context = ctx;
    return backend;
}

static ggml_backend_buffer_type_t agx_dev_get_buffer_type(ggml_backend_dev_t dev) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    return &st->buft_default;
}

static ggml_backend_buffer_type_t agx_dev_get_host_buffer_type(ggml_backend_dev_t dev) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    return &st->buft_host;
}

static ggml_backend_buffer_t agx_dev_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr,
                                                          size_t size, size_t max_tensor_size) {
    (void) max_tensor_size;
    auto * st = static_cast<agx_device_state *>(dev->context);
    agx_drm_device * drm = agx_dev_ensure_open(st);
    if (!drm || !ptr || size == 0) {
        return nullptr;
    }
    agx_bo * bo = agx_bo_import_userptr(drm, ptr, size, true, "agx_userptr");
    if (!bo) {
        return nullptr;
    }
    auto * bctx = new agx_buffer_ctx();
    bctx->dev            = drm;
    bctx->bo             = bo;
    bctx->gpu_va         = bo->gpu_va;
    bctx->cpu_ptr        = ptr;
    bctx->size           = size;
    bctx->policy         = AGX_CACHE_SLC_STREAM;
    bctx->is_repacked    = false;
    bctx->is_host_import = true;
    return ggml_backend_buffer_init(&st->buft_default, g_agx_buf_iface, bctx, size);
}

static bool agx_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto * st = static_cast<agx_device_state *>(dev->context);
    agx_drm_device * drm = agx_dev_ensure_open(st);
    if (!drm || !op) {
        return false;
    }
    if (!agx_supports_op(drm, op)) {
        return false;
    }

    // During model weight placement (`llama-model-loader.cpp:weight_buft_supported`),
    // `make_gpu_buft_list` probes `AGX0` (default) before `AGX0_Repack` (extra_bufts[0])
    // using a zero-size dummy buffer (`ggml_backend_buft_alloc_buffer(buft, 0)` short-circuits
    // with `buf->size == 0` and `buf->context == nullptr`). For repackable NVFP4/Q8_0
    // weight matrices used by MUL_MAT / MUL_MAT_ID, decline the default probe so
    // `select_weight_buft` advances directly to `AGX0_Repack` (128B super-tiles + Pillar 4
    // SLC streaming). Unallocated `test-backend-ops` probes (`w->buffer == nullptr`) and
    // real allocated buffers (`buf->size > 0 && bctx->bo != nullptr`) are unaffected.
    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&
        op->src[0] && op->src[0]->buffer &&
        std::getenv("GGML_AGX_NO_REPACK") == nullptr) {
        const ggml_backend_buffer_t buf = op->src[0]->buffer;
        const auto * bctx = static_cast<const agx_buffer_ctx *>(buf->context);
        const bool is_zero_probe = (buf->size == 0 && (bctx == nullptr || bctx->bo == nullptr));
        const bool is_q4_embd = (op->src[0]->type == GGML_TYPE_Q4_0 || op->src[0]->type == GGML_TYPE_Q4_K) &&
                                std::strstr(op->src[0]->name, "embd") != nullptr;
        if (is_zero_probe &&
            buf->buft == &st->buft_default &&
            !is_q4_embd &&
            agx_repack_supports_tensor(op->src[0])) {
            return false;
        }
    }

    return true;
}

static bool agx_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!dev || !buft) {
        return false;
    }
    auto * st = static_cast<agx_device_state *>(dev->context);
    return buft == &st->buft_default ||
           buft == &st->buft_repack  ||
           buft == &st->buft_host;
}

static bool agx_dev_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!op) {
        return false;
    }
    // Offload expensive matrix/attention/MoE ops to AGX0.
    const int min_batch_size = 1;
    return (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_FLASH_ATTN_EXT) &&
           ggml_nelements(op) >= min_batch_size &&
           agx_dev_supports_op(dev, op);
}

static ggml_backend_event_t agx_dev_event_new(ggml_backend_dev_t dev) {
    auto * ev = new ggml_backend_event();
    ev->device  = dev;
    ev->context = new agx_event_state();
    return ev;
}

static void agx_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void) dev;
    if (event) {
        delete static_cast<agx_event_state *>(event->context);
        delete event;
    }
}

static void agx_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void) dev;
    if (!event || !event->context) {
        return;
    }
    auto * ev = static_cast<agx_event_state *>(event->context);
    const uint64_t pt = ev->timeline_point.load(std::memory_order_acquire);
    agx_drm_device * drm = ev->drm.load(std::memory_order_relaxed);
    if (pt != 0 && drm) {
        agx_pp_flush_deferred_writes(drm);
        agx_drm_wait_timeline(drm, pt, UINT64_MAX);
        agx_pp_set_async_in_flight(0u);
    }
}

static ggml_backend_device_i g_agx_dev_iface = {
    /* .get_name             = */ agx_dev_get_name,
    /* .get_description      = */ agx_dev_get_description,
    /* .get_memory           = */ agx_dev_get_memory,
    /* .get_type             = */ agx_dev_get_type,
    /* .get_props            = */ agx_dev_get_props,
    /* .init_backend         = */ agx_dev_init_backend,
    /* .get_buffer_type      = */ agx_dev_get_buffer_type,
    /* .get_host_buffer_type = */ agx_dev_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ agx_dev_buffer_from_host_ptr,
    /* .supports_op          = */ agx_dev_supports_op,
    /* .supports_buft        = */ agx_dev_supports_buft,
    /* .offload_op           = */ agx_dev_offload_op,
    /* .event_new            = */ agx_dev_event_new,
    /* .event_free           = */ agx_dev_event_free,
    /* .event_synchronize    = */ agx_dev_event_synchronize,
};

// ============================================================================
// Backend Registry (ggml_backend_reg_i)
// ============================================================================

static agx_device_state * agx_get_or_init_dev0(ggml_backend_reg_t reg);

static const char * agx_reg_get_name(ggml_backend_reg_t reg) {
    (void) reg;
    return "AGX";
}

static size_t agx_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * st = agx_get_or_init_dev0(reg);
    return (st && st->available) ? 1u : 0u;
}

static ggml_backend_dev_t agx_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * st = agx_get_or_init_dev0(reg);
    if (index == 0 && st && st->available) {
        return &st->dev;
    }
    return nullptr;
}

static ggml_backend_buffer_type_t * agx_dev_get_extra_bufts(ggml_backend_dev_t dev) {
    if (!dev || !dev->context) {
        return nullptr;
    }
    auto * st = static_cast<agx_device_state *>(dev->context);
    return st->extra_bufts;
}

static ggml_backend_feature * agx_reg_get_features(ggml_backend_reg_t reg) {
    (void) reg;
    static ggml_backend_feature features[] = {
        { "DRM_ASAHI",   "1" },
        { "AGX3_HAL200", "1" },
        { "SLC_POLICY",  "1" },
        { "REPACK_128B", "1" },
        { nullptr,       nullptr },
    };
    return features;
}

static void * agx_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (!name) {
        return nullptr;
    }
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fn = agx_dev_get_extra_bufts;
        void * p = nullptr;
        static_assert(sizeof(p) == sizeof(fn), "function pointer size mismatch");
        std::memcpy(&p, &fn, sizeof(p));
        return p;
    }
    if (std::strcmp(name, "ggml_backend_get_features") == 0) {
        ggml_backend_get_features_t fn = agx_reg_get_features;
        void * p = nullptr;
        static_assert(sizeof(p) == sizeof(fn), "function pointer size mismatch");
        std::memcpy(&p, &fn, sizeof(p));
        return p;
    }
    if (std::strcmp(name, "agx_set_dspark_active_drafts") == 0) {
        using fn_t = void (*)(uint32_t);
        fn_t fn = agx_set_dspark_active_drafts_wrapped;
        void * p = nullptr;
        static_assert(sizeof(p) == sizeof(fn), "function pointer size mismatch");
        std::memcpy(&p, &fn, sizeof(p));
        return p;
    }
    if (std::strcmp(name, "agx_sample_batch_logits") == 0) {
        agx_sample_batch_logits_fn fn = agx_sample_batch_logits;
        void * p = nullptr;
        static_assert(sizeof(p) == sizeof(fn), "function pointer size mismatch");
        std::memcpy(&p, &fn, sizeof(p));
        return p;
    }
    if (std::strcmp(name, "agx_copy_tensor_bytes_async") == 0) {
        agx_copy_tensor_bytes_async_fn fn = agx_copy_tensor_bytes_async;
        void * p = nullptr;
        static_assert(sizeof(p) == sizeof(fn), "function pointer size mismatch");
        std::memcpy(&p, &fn, sizeof(p));
        return p;
    }
    return nullptr;
}

static ggml_backend_reg_i g_agx_reg_iface = {
    /* .get_name         = */ agx_reg_get_name,
    /* .get_device_count = */ agx_reg_get_device_count,
    /* .get_device       = */ agx_reg_get_device,
    /* .get_proc_address = */ agx_reg_get_proc_address,
};

static ggml_backend_reg g_agx_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ g_agx_reg_iface,
    /* .context     = */ nullptr,
};

static agx_device_state * agx_get_or_init_dev0(ggml_backend_reg_t reg) {
    std::lock_guard<std::mutex> lock(g_agx_global_mtx);
    if (g_agx_dev0) {
        return g_agx_dev0;
    }
    auto * st = new agx_device_state();
    st->dev_num = 0;
    st->name    = "AGX0";
    st->probed  = true;

    const int n = agx_drm_get_device_count();
    if (n > 0) {
        // Open device once so description & memory are accurate immediately.
        st->drm = agx_drm_open(0);
        if (st->drm) {
            st->info      = agx_drm_get_info(st->drm);
            st->available = true;
            char desc[256];
            std::snprintf(desc, sizeof(desc),
                          "Apple AGX3 (chip 0x%x, %u cores, HAL%u, %u MHz, direct drm_asahi)",
                          st->info.chip_id, st->info.num_cores, st->info.gpu_hal_generation,
                          st->info.max_frequency_khz / 1000u);
            st->description = desc;
        }
    }
    if (!st->available) {
        st->description = "Apple AGX3 (unavailable)";
    }

    st->dev.iface   = g_agx_dev_iface;
    st->dev.reg     = reg ? reg : &g_agx_reg;
    st->dev.context = st;

    auto * c_def = new agx_buft_ctx{ st, false, false };
    auto * c_rep = new agx_buft_ctx{ st, true,  false };
    auto * c_hst = new agx_buft_ctx{ st, false, true  };

    st->buft_default = { g_agx_buft_iface, &st->dev, c_def };
    st->buft_repack  = { g_agx_buft_iface, &st->dev, c_rep };
    st->buft_host    = { g_agx_buft_iface, &st->dev, c_hst };

    st->extra_bufts[0] = &st->buft_repack;
    st->extra_bufts[1] = nullptr;

    g_agx_dev0 = st;
    return g_agx_dev0;
}

#ifdef GGML_BACKEND_DL
static int agx_backend_score() {
    if (std::getenv("GGML_DISABLE_AGX") != nullptr) {
        return 0;
    }
    return agx_drm_get_device_count() > 0 ? 100 : 0;
}
#endif

static bool agx_tensor_range_valid(agx_device_state * st, const struct ggml_tensor * t,
                                   size_t offset, size_t n_bytes, uint64_t * out_va,
                                   bool * out_repacked = nullptr) {
    if (!st || !t || !t->buffer || !t->buffer->context || !t->data) {
        return false;
    }
    if (!agx_dev_supports_buft(&st->dev, t->buffer->buft)) {
        return false;
    }
    const auto * bctx = static_cast<const agx_buffer_ctx *>(t->buffer->context);
    if (!bctx->bo || bctx->gpu_va == 0ull || !bctx->cpu_ptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(bctx->cpu_ptr);
    const uintptr_t ptr  = reinterpret_cast<uintptr_t>(t->data);
    if (ptr < base) {
        return false;
    }
    const size_t rel = static_cast<size_t>(ptr - base);
    if (rel > bctx->size || offset > bctx->size - rel || n_bytes > bctx->size - rel - offset) {
        return false;
    }
    if (out_va) {
        *out_va = bctx->gpu_va + static_cast<uint64_t>(rel + offset);
    }
    if (out_repacked) {
        *out_repacked = bctx->is_repacked;
    }
    return true;
}

static agx_cdm_stream * agx_dev_ensure_aux_stream_locked(agx_device_state * st) {
    if (!st || !st->drm) {
        return nullptr;
    }
    if (!st->aux_stream) {
        st->aux_stream = agx_cdm_stream_create(st->drm, 64u * 1024u, 256u * 1024u, 256u * 1024u);
        if (st->aux_stream) {
            st->aux_active.store(true, std::memory_order_release);
        }
    }
    return st->aux_stream;
}

static agx_bo * agx_dev_ensure_aux_scratch_locked(agx_device_state * st, size_t need_bytes) {
    if (!st || !st->drm) {
        return nullptr;
    }
    if (st->aux_scratch_bo && st->aux_scratch_cap >= need_bytes) {
        return st->aux_scratch_bo;
    }
    if (st->aux_stream && agx_cdm_in_flight_point(st->aux_stream) != 0) {
        agx_cdm_wait(st->aux_stream, nullptr);
    }
    if (st->aux_scratch_bo) {
        agx_bo_free(st->drm, st->aux_scratch_bo);
        st->aux_scratch_bo  = nullptr;
        st->aux_scratch_cap = 0;
    }
    const size_t alloc_B = std::max<size_t>(256u * 1024u, agx_align_up(need_bytes, AGX_PAGE_SIZE));
    st->aux_scratch_bo = agx_bo_alloc(st->drm, alloc_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "agx-aux-scratch");
    if (st->aux_scratch_bo) {
        st->aux_scratch_cap = st->aux_scratch_bo->size;
    }
    return st->aux_scratch_bo;
}

static inline float agx_splitmix64_u01(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

} // namespace

// ============================================================================
// Public C API (ggml/include/ggml-agx.h)
// ============================================================================

extern "C" {

ggml_backend_t ggml_backend_agx_init(size_t dev_num) {
    if (dev_num != 0) {
        return nullptr;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    if (!st || !st->available) {
        return nullptr;
    }
    return agx_dev_init_backend(&st->dev, nullptr);
}

bool ggml_backend_is_agx(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, agx_backend_guid());
}

ggml_backend_buffer_type_t ggml_backend_agx_buffer_type(size_t dev_num) {
    if (dev_num != 0) {
        return nullptr;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    return (st && st->available) ? &st->buft_default : nullptr;
}

ggml_backend_buffer_type_t ggml_backend_agx_repack_buffer_type(size_t dev_num) {
    if (dev_num != 0) {
        return nullptr;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    return (st && st->available) ? &st->buft_repack : nullptr;
}

ggml_backend_buffer_type_t ggml_backend_agx_host_buffer_type(void) {
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    return (st && st->available) ? &st->buft_host : nullptr;
}

int ggml_backend_agx_get_device_count(void) {
    return agx_drm_get_device_count();
}

void ggml_backend_agx_get_device_description(int device, char * description, size_t description_size) {
    if (!description || description_size == 0) {
        return;
    }
    if (device != 0) {
        description[0] = '\0';
        return;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    std::snprintf(description, description_size, "%s", st ? st->description.c_str() : "");
}

void ggml_backend_agx_get_device_memory(int device, size_t * free_bytes, size_t * total_bytes) {
    if (device != 0) {
        if (free_bytes)  *free_bytes  = 0;
        if (total_bytes) *total_bytes = 0;
        return;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    if (st && st->available) {
        agx_dev_get_memory(&st->dev, free_bytes, total_bytes);
    } else {
        if (free_bytes)  *free_bytes  = 0;
        if (total_bytes) *total_bytes = 0;
    }
}

ggml_backend_reg_t ggml_backend_agx_reg(void) {
    agx_get_or_init_dev0(&g_agx_reg);
    return &g_agx_reg;
}

bool agx_copy_tensor_bytes_async(ggml_backend_t             backend,
                                 const struct ggml_tensor * src,
                                 size_t                     src_offset,
                                 struct ggml_tensor *       dst,
                                 size_t                     dst_offset,
                                 size_t                     n_bytes) {
    if (n_bytes == 0u) {
        return true;
    }
    if (!src || !dst) {
        return false;
    }
    if (backend && !ggml_backend_is_agx(backend)) {
        return false;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    if (!st || !st->available) {
        return false;
    }
    agx_drm_device * drm      = agx_dev_ensure_open(st);
    agx_compiler *   compiler = agx_dev_ensure_compiler(st);
    if (!drm || !compiler) {
        return false;
    }

    uint64_t src_va = 0ull, dst_va = 0ull;
    bool src_rep = false, dst_rep = false;
    if (!agx_tensor_range_valid(st, src, src_offset, n_bytes, &src_va, &src_rep) ||
        !agx_tensor_range_valid(st, dst, dst_offset, n_bytes, &dst_va, &dst_rep)) {
        return false;
    }
    if (src_rep || dst_rep) {
        return false;
    }
    if (src_va == dst_va) {
        return true;
    }
    if (((src_va | dst_va | n_bytes) & 3ull) != 0ull) {
        return false;
    }
    // Require non-overlapping ranges for parallel GPU memcpy
    if (!(src_va + n_bytes <= dst_va || dst_va + n_bytes <= src_va)) {
        return false;
    }
    if (n_bytes > static_cast<size_t>(UINT32_MAX) * 4u) {
        return false;
    }

    std::lock_guard<std::mutex> lk(st->aux_mtx);
    agx_cdm_stream * stream = agx_dev_ensure_aux_stream_locked(st);
    if (!stream) {
        return false;
    }
    if (!st->k_copy_u32) {
        agx_compile_opts opts{};
        opts.push_constant_bytes = sizeof(agx_copy_u32_push);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        st->k_copy_u32 = agx_compiler_compile_glsl(compiler, "agx_copy_u32_w1", k_glsl_agx_copy_u32, opts);
        if (!st->k_copy_u32) {
            return false;
        }
    }

    const uint32_t n_u32      = static_cast<uint32_t>(n_bytes >> 2u);
    const uint32_t use_vec4   = (((src_va | dst_va) & 15ull) == 0ull && (n_u32 & 3u) == 0u) ? 1u : 0u;
    const uint32_t work_items = use_vec4 ? (n_u32 >> 2u) : n_u32;
    const uint32_t gx         = std::min<uint32_t>(std::max<uint32_t>(1u, (work_items + 255u) / 256u), 160u);

    agx_copy_u32_push pc{};
    pc.src_va        = src_va;
    pc.dst_va        = dst_va;
    pc.n_u32         = n_u32;
    pc.use_vec4      = use_vec4;
    pc.total_threads = gx * 256u;

    agx_cdm_stream_reset(stream);
    if (!agx_cdm_dispatch(stream, st->k_copy_u32, gx, 1u, 1u, &pc, sizeof(pc), AGX_BARRIER_STRONG_USC)) {
        return false;
    }
    if (agx_cdm_submit(stream, /*wait=*/false, nullptr) != 0) {
        return false;
    }
    return true;
}

bool agx_sample_batch_logits(ggml_backend_t               backend,
                             const struct ggml_tensor *   default_logits_tensor,
                             const agx_sample_slot_desc * slots,
                             uint32_t                     n_slots,
                             uint32_t                     flags,
                             int32_t *                    out_tokens,
                             float *                      out_probs) {
    if (!slots || n_slots == 0u || !out_tokens) {
        return false;
    }
    if (backend && !ggml_backend_is_agx(backend)) {
        return false;
    }
    auto * st = agx_get_or_init_dev0(&g_agx_reg);
    if (!st || !st->available) {
        return false;
    }
    agx_drm_device * drm      = agx_dev_ensure_open(st);
    agx_compiler *   compiler = agx_dev_ensure_compiler(st);
    if (!drm || !compiler) {
        return false;
    }

    const bool preserve_logits = (flags & AGX_SAMPLE_FLAG_PRESERVE_LOGITS) != 0u;

    // Validate all slots and stage deduplicated biases / valid penalties
    struct staged_slot_meta {
        uint64_t logits_va = 0ull;
        uint32_t n_vocab   = 0u;
        uint32_t pen_beg   = 0u;
        uint32_t pen_cnt   = 0u;
        uint32_t bias_beg  = 0u;
        uint32_t bias_cnt  = 0u;
        bool     is_greedy = true;
    };

    std::vector<staged_slot_meta> meta(n_slots);
    std::vector<agx_sample_penalty_entry> staged_pens;
    std::vector<agx_sample_bias_entry>    staged_biases;

    uint32_t max_vocab   = 0u;
    uint32_t n_stoch     = 0u;
    bool     any_scatter = false;

    for (uint32_t s = 0u; s < n_slots; ++s) {
        const auto & sd = slots[s];
        const struct ggml_tensor * lt = sd.logits_tensor ? sd.logits_tensor : default_logits_tensor;
        if (!lt || lt->type != GGML_TYPE_F32) {
            return false;
        }
        const int32_t nv_i = (sd.n_vocab > 0) ? sd.n_vocab : static_cast<int32_t>(lt->ne[0]);
        if (nv_i <= 0) {
            return false;
        }
        size_t off_B = 0u;
        if (sd.logits_tensor) {
            off_B = sd.logits_byte_offset;
        } else {
            if (sd.row_idx < 0) {
                return false;
            }
            off_B = static_cast<size_t>(sd.row_idx) * lt->nb[1];
        }
        uint64_t lva = 0ull;
        bool is_rep = false;
        if (!agx_tensor_range_valid(st, lt, off_B, static_cast<size_t>(nv_i) * sizeof(float), &lva, &is_rep) || is_rep) {
            return false;
        }
        if ((lva & 3ull) != 0ull) {
            return false;
        }

        meta[s].logits_va = lva;
        meta[s].n_vocab   = static_cast<uint32_t>(nv_i);
        meta[s].is_greedy = (sd.temp <= 0.0f) || (sd.top_k == 1);
        if (!meta[s].is_greedy) {
            n_stoch++;
        }
        if (meta[s].n_vocab > max_vocab) {
            max_vocab = meta[s].n_vocab;
        }

        // Stage & deduplicate sparse biases (typically <= 64 entries)
        meta[s].bias_beg = static_cast<uint32_t>(staged_biases.size());
        if (sd.biases && sd.n_biases > 0u) {
            for (uint32_t i = 0u; i < sd.n_biases; ++i) {
                const int32_t tok = sd.biases[i].token_id;
                const float   b   = sd.biases[i].bias;
                if (tok < 0 || tok >= nv_i || b == 0.0f) {
                    continue;
                }
                bool merged = false;
                for (size_t k = meta[s].bias_beg; k < staged_biases.size(); ++k) {
                    if (staged_biases[k].token_id == tok) {
                        staged_biases[k].bias += b;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    staged_biases.push_back({ tok, b });
                }
            }
        }
        meta[s].bias_cnt = static_cast<uint32_t>(staged_biases.size()) - meta[s].bias_beg;

        // Stage sparse penalties (skip if all penalty knobs are disabled)
        meta[s].pen_beg = static_cast<uint32_t>(staged_pens.size());
        const float rep = (sd.penalty_repeat > 0.0f) ? sd.penalty_repeat : 1.0f;
        const bool  pen_active = (rep != 1.0f || sd.penalty_freq != 0.0f || sd.penalty_present != 0.0f);
        if (pen_active && sd.penalties && sd.n_penalties > 0u) {
            for (uint32_t i = 0u; i < sd.n_penalties; ++i) {
                const int32_t tok = sd.penalties[i].token_id;
                const int32_t cnt = sd.penalties[i].count;
                if (tok >= 0 && tok < nv_i && cnt > 0) {
                    staged_pens.push_back({ tok, cnt });
                }
            }
        }
        meta[s].pen_cnt = static_cast<uint32_t>(staged_pens.size()) - meta[s].pen_beg;
        if (meta[s].bias_cnt > 0u || meta[s].pen_cnt > 0u) {
            any_scatter = true;
        }
    }

    const uint32_t n_chunks = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (max_vocab + 4095u) / 4096u));
    const bool     any_stoch   = (n_stoch > 0u);
    const bool     any_restore = (preserve_logits && any_scatter);
    constexpr uint32_t kCandCap = 2048u;

    // Compute 128B-aligned scratch layout inside aux_scratch_bo
    size_t cur = 0u;
    auto alloc_slice = [&](size_t bytes) -> size_t {
        const size_t off = cur;
        cur += agx_align_up(std::max<size_t>(bytes, 16u), AGX_CACHE_LINE_BYTES);
        return off;
    };

    const size_t slots_off     = alloc_slice(n_slots * sizeof(agx_gpu_sample_slot));
    const size_t pen_off       = staged_pens.empty()   ? 0u : alloc_slice(staged_pens.size()   * sizeof(agx_sample_penalty_entry));
    const size_t bias_off      = staged_biases.empty() ? 0u : alloc_slice(staged_biases.size() * sizeof(agx_sample_bias_entry));
    const size_t save_pen_off  = (preserve_logits && !staged_pens.empty())   ? alloc_slice(staged_pens.size()   * sizeof(float)) : 0u;
    const size_t save_bias_off = (preserve_logits && !staged_biases.empty()) ? alloc_slice(staged_biases.size() * sizeof(float)) : 0u;
    const size_t part_val_off  = alloc_slice(static_cast<size_t>(n_slots) * n_chunks * sizeof(float));
    const size_t part_id_off   = alloc_slice(static_cast<size_t>(n_slots) * n_chunks * sizeof(int32_t));
    const size_t done_cnt_off  = alloc_slice(static_cast<size_t>(n_slots) * sizeof(uint32_t));
    const size_t gmax_val_off  = alloc_slice(static_cast<size_t>(n_slots) * sizeof(float));
    const size_t gmax_id_off   = alloc_slice(static_cast<size_t>(n_slots) * sizeof(int32_t));
    const size_t out_tok_off   = alloc_slice(static_cast<size_t>(n_slots) * sizeof(int32_t));
    const size_t out_prob_off  = alloc_slice(static_cast<size_t>(n_slots) * sizeof(float));

    size_t cand_cnt_off   = 0u;
    size_t stoch_done_off = 0u;
    size_t gumbel_val_off = 0u;
    size_t gumbel_id_off  = 0u;
    size_t cand_base_off  = 0u;
    if (any_stoch) {
        cand_cnt_off   = alloc_slice(static_cast<size_t>(n_slots) * sizeof(uint32_t));
        stoch_done_off = alloc_slice(static_cast<size_t>(n_slots) * sizeof(uint32_t));
        gumbel_val_off = alloc_slice(static_cast<size_t>(n_slots) * n_chunks * sizeof(float));
        gumbel_id_off  = alloc_slice(static_cast<size_t>(n_slots) * n_chunks * sizeof(int32_t));
        cand_base_off  = alloc_slice(static_cast<size_t>(n_stoch) * kCandCap * 8u);
    }

    if (g_agx_pp_has_deferred.load(std::memory_order_acquire) != 0u) {
        agx_pp_flush_deferred_writes(drm);
    }

    std::lock_guard<std::mutex> lk(st->aux_mtx);
    agx_cdm_stream * stream = agx_dev_ensure_aux_stream_locked(st);
    agx_bo *         sbo    = agx_dev_ensure_aux_scratch_locked(st, cur);
    if (!stream || !sbo || !sbo->cpu_ptr) {
        return false;
    }

    // Lazily compile only the kernels needed
    if (any_scatter && !st->k_sample_scatter) {
        agx_compile_opts opts{};
        opts.push_constant_bytes = sizeof(agx_sample_scatter_push);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        st->k_sample_scatter = agx_compiler_compile_glsl(compiler, "agx_sample_scatter_w1", k_glsl_agx_sample_scatter, opts);
        if (!st->k_sample_scatter) {
            return false;
        }
    }
    if (!st->k_sample_argmax) {
        agx_compile_opts opts{};
        opts.push_constant_bytes = sizeof(agx_sample_argmax_push);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        st->k_sample_argmax = agx_compiler_compile_glsl(compiler, "agx_sample_argmax_w1", k_glsl_agx_sample_argmax_stats, opts);
        if (!st->k_sample_argmax) {
            return false;
        }
    }
    if (any_stoch && !st->k_sample_stoch) {
        agx_compile_opts opts{};
        opts.push_constant_bytes = sizeof(agx_sample_stoch_push);
        opts.is_hot_kernel       = true;
        opts.strict_zero_spill   = true;
        st->k_sample_stoch = agx_compiler_compile_glsl(compiler, "agx_sample_stoch_w1", k_glsl_agx_sample_stoch, opts);
        if (!st->k_sample_stoch) {
            return false;
        }
    }

    // Ensure prior aux_stream work (if any) is complete before overwriting aux_scratch_bo
    if (agx_cdm_in_flight_point(stream) != 0) {
        agx_cdm_wait(stream, nullptr);
    }

    uint8_t * const base_cpu = static_cast<uint8_t *>(sbo->cpu_ptr);
    const uint64_t  base_va  = sbo->gpu_va;

    // Upload sparse penalties & biases
    if (!staged_pens.empty()) {
        std::memcpy(base_cpu + pen_off, staged_pens.data(), staged_pens.size() * sizeof(agx_sample_penalty_entry));
    }
    if (!staged_biases.empty()) {
        // Pack as uvec2(uint32_t token_id, floatBitsToUint(bias))
        uint32_t * bdst = reinterpret_cast<uint32_t *>(base_cpu + bias_off);
        for (size_t i = 0; i < staged_biases.size(); ++i) {
            uint32_t fb = 0u;
            std::memcpy(&fb, &staged_biases[i].bias, sizeof(float));
            bdst[2u * i + 0u] = static_cast<uint32_t>(staged_biases[i].token_id);
            bdst[2u * i + 1u] = fb;
        }
    }

    // Upload per-slot descriptors
    auto * gpu_slots = reinterpret_cast<agx_gpu_sample_slot *>(base_cpu + slots_off);
    uint32_t stoch_idx = 0u;
    for (uint32_t s = 0u; s < n_slots; ++s) {
        const auto & sd = slots[s];
        const auto & m  = meta[s];
        agx_gpu_sample_slot gs{};
        gs.logits_va       = m.logits_va;
        gs.pen_va          = (m.pen_cnt  > 0u) ? (base_va + pen_off  + static_cast<uint64_t>(m.pen_beg)  * 8ull) : 0ull;
        gs.bias_va         = (m.bias_cnt > 0u) ? (base_va + bias_off + static_cast<uint64_t>(m.bias_beg) * 8ull) : 0ull;
        gs.save_pen_va     = (preserve_logits && m.pen_cnt  > 0u) ? (base_va + save_pen_off  + static_cast<uint64_t>(m.pen_beg)  * 4ull) : 0ull;
        gs.save_bias_va    = (preserve_logits && m.bias_cnt > 0u) ? (base_va + save_bias_off + static_cast<uint64_t>(m.bias_beg) * 4ull) : 0ull;
        gs.n_vocab         = m.n_vocab;
        gs.n_penalties     = m.pen_cnt;
        gs.n_biases        = m.bias_cnt;
        gs.flags           = (m.is_greedy ? 1u : 0u) | (preserve_logits ? 2u : 0u);
        gs.penalty_repeat  = (sd.penalty_repeat > 0.0f) ? sd.penalty_repeat : 1.0f;
        gs.penalty_freq    = sd.penalty_freq;
        gs.penalty_present = sd.penalty_present;
        gs.temp            = sd.temp;
        gs.top_k           = sd.top_k;
        gs.top_p           = sd.top_p;
        gs.min_p           = sd.min_p;
        gs.min_keep        = (sd.min_keep > 0u) ? sd.min_keep : 1u;
        const uint64_t seed_s = sd.rng_seed ^ (static_cast<uint64_t>(s + 1u) * 0x9e3779b97f4a7c15ULL);
        gs.rng_u           = agx_splitmix64_u01(seed_s);
        gs.rng_lo          = static_cast<uint32_t>(seed_s & 0xFFFFFFFFULL);
        gs.rng_hi          = static_cast<uint32_t>(seed_s >> 32u);
        if (!m.is_greedy) {
            gs.cand_va = base_va + cand_base_off + static_cast<uint64_t>(stoch_idx++) * kCandCap * 8ull;
        }
        gpu_slots[s] = gs;
    }

    // Zero atomic completion & candidate counters
    std::memset(base_cpu + done_cnt_off, 0, static_cast<size_t>(n_slots) * sizeof(uint32_t));
    if (any_stoch) {
        std::memset(base_cpu + cand_cnt_off,   0, static_cast<size_t>(n_slots) * sizeof(uint32_t));
        std::memset(base_cpu + stoch_done_off, 0, static_cast<size_t>(n_slots) * sizeof(uint32_t));
    }

    // Encode single CDM submit on aux_stream (FIFO-ordered right behind llama_decode!)
    agx_cdm_stream_reset(stream);

    if (any_scatter) {
        agx_sample_scatter_push spc{};
        spc.slots_va = base_va + slots_off;
        spc.n_slots  = n_slots;
        spc.mode     = 0u;
        if (!agx_cdm_dispatch(stream, st->k_sample_scatter, n_slots, 1u, 1u,
                              &spc, sizeof(spc), AGX_BARRIER_STRONG_USC)) {
            return false;
        }
    }

    {
        agx_sample_argmax_push apc{};
        apc.slots_va    = base_va + slots_off;
        apc.part_val_va = base_va + part_val_off;
        apc.part_id_va  = base_va + part_id_off;
        apc.done_cnt_va = base_va + done_cnt_off;
        apc.gmax_val_va = base_va + gmax_val_off;
        apc.gmax_id_va  = base_va + gmax_id_off;
        apc.out_tok_va  = base_va + out_tok_off;
        apc.out_prob_va = base_va + out_prob_off;
        apc.n_slots     = n_slots;
        apc.n_chunks    = n_chunks;
        const agx_barrier_mode bar = (any_stoch || any_restore) ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_MEMORY_HOST;
        if (!agx_cdm_dispatch(stream, st->k_sample_argmax, n_chunks, n_slots, 1u,
                              &apc, sizeof(apc), bar)) {
            return false;
        }
    }

    if (any_stoch) {
        agx_sample_stoch_push stpc{};
        stpc.slots_va      = base_va + slots_off;
        stpc.gmax_val_va   = base_va + gmax_val_off;
        stpc.gmax_id_va    = base_va + gmax_id_off;
        stpc.cand_cnt_va   = base_va + cand_cnt_off;
        stpc.done_cnt_va   = base_va + stoch_done_off;
        stpc.gumbel_val_va = base_va + gumbel_val_off;
        stpc.gumbel_id_va  = base_va + gumbel_id_off;
        stpc.out_tok_va    = base_va + out_tok_off;
        stpc.out_prob_va   = base_va + out_prob_off;
        stpc.n_slots       = n_slots;
        stpc.n_chunks      = n_chunks;
        stpc.cand_cap      = kCandCap;
        const agx_barrier_mode bar = any_restore ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_MEMORY_HOST;
        if (!agx_cdm_dispatch(stream, st->k_sample_stoch, n_chunks, n_slots, 1u,
                              &stpc, sizeof(stpc), bar)) {
            return false;
        }
    }

    if (any_restore) {
        agx_sample_scatter_push rpc{};
        rpc.slots_va = base_va + slots_off;
        rpc.n_slots  = n_slots;
        rpc.mode     = 1u;
        if (!agx_cdm_dispatch(stream, st->k_sample_scatter, n_slots, 1u, 1u,
                              &rpc, sizeof(rpc), AGX_BARRIER_MEMORY_HOST)) {
            return false;
        }
    }

    if (agx_cdm_submit(stream, /*wait=*/true, nullptr) != 0 || agx_drm_vm_error(drm) != 0) {
        return false;
    }

    std::memcpy(out_tokens, base_cpu + out_tok_off, static_cast<size_t>(n_slots) * sizeof(int32_t));
    if (out_probs) {
        std::memcpy(out_probs, base_cpu + out_prob_off, static_cast<size_t>(n_slots) * sizeof(float));
    }
    return true;
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_agx_reg)
GGML_BACKEND_DL_SCORE_IMPL(agx_backend_score)
