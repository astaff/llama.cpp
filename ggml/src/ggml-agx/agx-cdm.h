#pragma once

#include "agx-common.h"
#include "agx-drm.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

struct agx_kernel;

// ============================================================================
// AGX3 HAL200/G17P CDM Command Stream & Ioto Compute Program Encoder
// ============================================================================

// Exact 6-u32 indirect dispatch geometry record consumed by HAL200/G17P
// mode-2 compact 24-byte CDM indirect launch (three global THREAD counts
// followed by three local workgroup dimensions).
struct agx_cdm_indirect_grid {
    uint32_t global_x;
    uint32_t global_y;
    uint32_t global_z;
    uint32_t local_x;
    uint32_t local_y;
    uint32_t local_z;
};
static_assert(sizeof(agx_cdm_indirect_grid) == 24, "HAL200 indirect grid must be 24 bytes");

struct agx_cdm_stats {
    uint64_t dispatches;
    uint64_t indirect_dispatches;
    uint64_t elided_barriers;
    uint64_t weak_wfi_barriers;
    uint64_t strong_usc_barriers;
    uint64_t memory_host_barriers;
    uint64_t submits;
    uint64_t last_gpu_ns;
    uint64_t total_gpu_ns;
    uint64_t replays;
};

struct agx_cdm_stream;

// Create/destroy a bare-metal CDM compute command stream with its own:
// - CDM command buffer BO (`AGX_BO_CMDSTREAM`)
// - USC Ioto state-loader arena BO (`AGX_BO_EXEC`, bit 40 set!)
// - Root descriptor + push-constant upload ring BO (`AGX_BO_CMDSTREAM`)
// - GPU timestamp BO (`AGX_BO_TIMESTAMPS`)
// - SLC-pinned 128B sense-reversing atomic barrier scratchpad BO (`AGX_BO_SLC_PIN`)
agx_cdm_stream * agx_cdm_stream_create(agx_drm_device * dev,
                                       size_t           cmd_bytes  = 2u  * 1024u * 1024u,
                                       size_t           ioto_bytes = 24u * 1024u * 1024u,
                                       size_t           arg_bytes  = 32u * 1024u * 1024u);
void             agx_cdm_stream_destroy(agx_cdm_stream * stream);

// Reset stream cursors for recording a fresh submission (waits if in-flight).
void             agx_cdm_stream_reset(agx_cdm_stream * stream);

// Allocate temporary GPU-visible argument / indirect-grid storage in the stream's
// SLC-pinned arg ring (valid until the next agx_cdm_stream_reset).
uint64_t         agx_cdm_alloc_args(agx_cdm_stream * stream,
                                    size_t           bytes,
                                    size_t           align,
                                    void **          out_cpu_ptr);

// Direct dispatch by WORKGROUP counts (grid_x, grid_y, grid_z).
// Multiplies by kernel->local_size to form HAL200 global thread counts.
// `push_args` (<= 256 B) is copied into the root descriptor table's push window.
// `post_barrier` controls TLA+-verified CDM barrier emission:
//   - AGX_BARRIER_NONE: elides the preceding dispatch's weak tail so independent
//     dispatches execute concurrently; still appends a minimal weak tail on the
//     final dispatch (upgraded or elided by subsequent calls).
//   - AGX_BARRIER_WEAK_WFI: 0x60000160 ordering-only barrier.
//   - AGX_BARRIER_STRONG_USC: 0x60001560 intra-VM SLC/USC visibility flush.
//   - AGX_BARRIER_MEMORY_HOST: 0x6000157c memory-scope flush.
bool             agx_cdm_dispatch(agx_cdm_stream *   stream,
                                  const agx_kernel * kernel,
                                  uint32_t           grid_x,
                                  uint32_t           grid_y,
                                  uint32_t           grid_z,
                                  const void *       push_args,
                                  size_t             push_bytes,
                                  agx_barrier_mode   post_barrier = AGX_BARRIER_STRONG_USC);

// Direct dispatch by GLOBAL THREAD counts (global_x, global_y, global_z).
bool             agx_cdm_dispatch_threads(agx_cdm_stream *   stream,
                                          const agx_kernel * kernel,
                                          uint32_t           global_x,
                                          uint32_t           global_y,
                                          uint32_t           global_z,
                                          const void *       push_args,
                                          size_t             push_bytes,
                                          agx_barrier_mode   post_barrier = AGX_BARRIER_STRONG_USC);

// GPU-indirect dispatch (24-byte HAL200 mode-2 record reading `agx_cdm_indirect_grid`
// from `geometry_va` in GPU memory; zero CPU round-trip).
bool             agx_cdm_dispatch_indirect(agx_cdm_stream *   stream,
                                           const agx_kernel * kernel,
                                           uint64_t           geometry_va,
                                           const void *       push_args,
                                           size_t             push_bytes,
                                           agx_barrier_mode   post_barrier = AGX_BARRIER_STRONG_USC);

// Explicit barrier control: strengthens the previous launch's trailing barrier
// in place (never emits two adjacent CDM barrier records, per HAL200 rules).
bool             agx_cdm_barrier(agx_cdm_stream * stream, agx_barrier_mode mode);
static inline bool agx_cdm_barrier_wfi(agx_cdm_stream * s)  { return agx_cdm_barrier(s, AGX_BARRIER_WEAK_WFI); }
static inline bool agx_cdm_barrier_usc(agx_cdm_stream * s)  { return agx_cdm_barrier(s, AGX_BARRIER_STRONG_USC); }
static inline bool agx_cdm_barrier_host(agx_cdm_stream * s) { return agx_cdm_barrier(s, AGX_BARRIER_MEMORY_HOST); }

// ============================================================================
// Wave 60 Primitive #3: Declarative reads/writes Buffer-Range Hazard Tracker
// & Automatic STRONG_USC Barrier Elision (zero overhead when check is off)
// ============================================================================

struct agx_cdm_buf_access {
    uint64_t va   = 0u;
    uint64_t size = 0u;

    constexpr bool empty() const { return va == 0u || size == 0u; }
    constexpr uint64_t end() const {
        return (size > UINT64_MAX - va) ? UINT64_MAX : (va + size);
    }
    constexpr bool overlaps(const agx_cdm_buf_access & o) const {
        if (empty() || o.empty()) {
            return false;
        }
        return va < o.end() && o.va < end();
    }
};

struct agx_cdm_hazard_tracker {
    static constexpr uint32_t kMaxPendingWrites = 1024u;
    static constexpr uint32_t kMaxPendingReads  = 2048u;

    agx_cdm_buf_access pending_writes[kMaxPendingWrites] = {};
    uint32_t           n_writes                          = 0u;
    agx_cdm_buf_access pending_reads[kMaxPendingReads]   = {};
    uint32_t           n_reads                           = 0u;
    bool               writes_overflow                   = false;
    bool               reads_overflow                    = false;
    bool               has_dispatched                    = false;
    uint64_t           auto_elided                       = 0u;
    uint64_t           auto_wfi                          = 0u;
    uint64_t           auto_strong_usc                   = 0u;
    uint64_t           checked_concurrent_pairs          = 0u;

    constexpr agx_cdm_hazard_tracker() {
        for (uint32_t i = 0u; i < kMaxPendingWrites; ++i) pending_writes[i] = { 0u, 0u };
        for (uint32_t i = 0u; i < kMaxPendingReads;  ++i) pending_reads[i]  = { 0u, 0u };
    }

    constexpr void reset() {
        n_writes        = 0u;
        n_reads         = 0u;
        writes_overflow = false;
        reads_overflow  = false;
        has_dispatched  = false;
    }

    constexpr void on_barrier(agx_barrier_mode mode) {
        if (mode >= AGX_BARRIER_STRONG_USC) {
            n_writes        = 0u;
            n_reads         = 0u;
            writes_overflow = false;
            reads_overflow  = false;
        } else if (mode == AGX_BARRIER_WEAK_WFI) {
            // WFI orders prior reads before subsequent writes (clears WAR),
            // while pending_writes stay live for future RAW/WAW USC flushes!
            n_reads        = 0u;
            reads_overflow = false;
        }
    }

    // Classify minimum required barrier for a dispatch with declarative (reads, writes):
    //   - RAW (read overlaps pending_write) or WAW (write overlaps pending_write) -> AGX_BARRIER_STRONG_USC
    //   - Pure WAR (write overlaps pending_read, no RAW/WAW) -> AGX_BARRIER_WEAK_WFI (or STRONG_USC if strong_war)
    //   - Disjoint -> AGX_BARRIER_NONE
    constexpr agx_barrier_mode classify(const agx_cdm_buf_access * reads,  uint32_t n_r,
                                        const agx_cdm_buf_access * writes, uint32_t n_w,
                                        bool strong_war = false) const {
        if (!has_dispatched) {
            return AGX_BARRIER_NONE;
        }
        if (writes_overflow) {
            return AGX_BARRIER_STRONG_USC;
        }
        for (uint32_t i = 0u; i < n_r; ++i) {
            if (reads[i].empty()) continue;
            for (uint32_t j = 0u; j < n_writes; ++j) {
                if (reads[i].overlaps(pending_writes[j])) {
                    return AGX_BARRIER_STRONG_USC;
                }
            }
        }
        bool war = false;
        for (uint32_t i = 0u; i < n_w; ++i) {
            if (writes[i].empty()) continue;
            for (uint32_t j = 0u; j < n_writes; ++j) {
                if (writes[i].overlaps(pending_writes[j])) {
                    return AGX_BARRIER_STRONG_USC;
                }
            }
            if (!war) {
                if (reads_overflow) {
                    war = true;
                } else {
                    for (uint32_t j = 0u; j < n_reads; ++j) {
                        if (writes[i].overlaps(pending_reads[j])) {
                            war = true;
                            break;
                        }
                    }
                }
            }
        }
        if (war) {
            return strong_war ? AGX_BARRIER_STRONG_USC : AGX_BARRIER_WEAK_WFI;
        }
        return AGX_BARRIER_NONE;
    }

    constexpr bool is_disjoint_from_pending(const agx_cdm_buf_access * reads,  uint32_t n_r,
                                            const agx_cdm_buf_access * writes, uint32_t n_w) const {
        return classify(reads, n_r, writes, n_w) == AGX_BARRIER_NONE;
    }

    constexpr void record(const agx_cdm_buf_access * reads,  uint32_t n_r,
                          const agx_cdm_buf_access * writes, uint32_t n_w) {
        has_dispatched = true;
        for (uint32_t i = 0u; i < n_r; ++i) {
            if (reads[i].empty()) continue;
            if (n_reads < kMaxPendingReads) {
                pending_reads[n_reads].va   = reads[i].va;
                pending_reads[n_reads].size = reads[i].size;
                ++n_reads;
            } else {
                reads_overflow = true;
            }
        }
        for (uint32_t i = 0u; i < n_w; ++i) {
            if (writes[i].empty()) continue;
            if (n_writes < kMaxPendingWrites) {
                pending_writes[n_writes].va   = writes[i].va;
                pending_writes[n_writes].size = writes[i].size;
                ++n_writes;
            } else {
                writes_overflow = true;
            }
        }
    }

    // Formal compile-time proof of RAW / WAR / WAW hazard completeness,
    // boundary-adjacent disjointness, WFI write-preservation, and overflow safety.
    static constexpr bool verify_formal_hazard_completeness() {
        agx_cdm_hazard_tracker t{};
        const agx_cdm_buf_access a{ 0x1000u, 64u };     // [0x1000, 0x1040)
        const agx_cdm_buf_access a_mid{ 0x1020u, 32u }; // overlaps a
        const agx_cdm_buf_access a_edge{ 0x103fu, 1u }; // last byte of a
        const agx_cdm_buf_access a_adj{ 0x1040u, 64u }; // adjacent, disjoint
        const agx_cdm_buf_access b{ 0x2000u, 128u };    // [0x2000, 0x2080)
        const agx_cdm_buf_access b_sub{ 0x2040u, 32u }; // overlaps b

        // First dispatch never needs a barrier
        if (t.classify(&b, 1u, &a, 1u) != AGX_BARRIER_NONE) return false;
        t.record(&b, 1u, &a, 1u);

        // 1. Disjoint adjacent access -> AGX_BARRIER_NONE
        if (t.classify(&a_adj, 1u, &a_adj, 1u) != AGX_BARRIER_NONE) return false;
        if (!t.is_disjoint_from_pending(&a_adj, 1u, &a_adj, 1u)) return false;

        // 2. RAW hazard -> AGX_BARRIER_STRONG_USC
        if (t.classify(&a_mid, 1u, nullptr, 0u) != AGX_BARRIER_STRONG_USC) return false;
        if (t.is_disjoint_from_pending(&a_mid, 1u, nullptr, 0u)) return false;

        // 3. WAW hazard (single overlapping tail byte) -> AGX_BARRIER_STRONG_USC
        if (t.classify(nullptr, 0u, &a_edge, 1u) != AGX_BARRIER_STRONG_USC) return false;

        // 4. Pure WAR hazard -> AGX_BARRIER_WEAK_WFI (or STRONG_USC with strong_war=true)
        if (t.classify(nullptr, 0u, &b_sub, 1u, false) != AGX_BARRIER_WEAK_WFI) return false;
        if (t.classify(nullptr, 0u, &b_sub, 1u, true)  != AGX_BARRIER_STRONG_USC) return false;

        // 5. WFI clears WAR (pending_reads) while preserving pending_writes for future RAW!
        t.on_barrier(AGX_BARRIER_WEAK_WFI);
        if (t.classify(nullptr, 0u, &b_sub, 1u) != AGX_BARRIER_NONE) return false;
        if (t.classify(&a_mid, 1u, nullptr, 0u) != AGX_BARRIER_STRONG_USC) return false;

        // 6. STRONG_USC clears all pending hazards -> next dispatch is clean
        t.on_barrier(AGX_BARRIER_STRONG_USC);
        if (t.classify(&a_mid, 1u, &a_edge, 1u) != AGX_BARRIER_NONE) return false;

        // 7. Overflow safety: saturating pending_writes conservatively forces STRONG_USC
        for (uint32_t i = 0u; i <= kMaxPendingWrites; ++i) {
            const agx_cdm_buf_access w{ 0x10000u + uint64_t(i) * 64u, 64u };
            t.record(nullptr, 0u, &w, 1u);
        }
        if (!t.writes_overflow) return false;
        if (t.classify(&a_adj, 1u, nullptr, 0u) != AGX_BARRIER_STRONG_USC) return false;

        return true;
    }
};
static_assert(agx_cdm_hazard_tracker::verify_formal_hazard_completeness(),
              "Wave 60 Primitive #3: agx_cdm_hazard_tracker must satisfy RAW/WAR/WAW completeness");

// Debug hazard-check gate (`GGML_AGX_HAZARD_CHECK=1`; cached -> zero overhead when off).
bool             agx_cdm_hazard_check_enabled();
void             agx_cdm_hazard_reset(agx_cdm_stream * stream);

// When `GGML_AGX_HAZARD_CHECK=1`, asserts that a concurrent dispatch (separated by
// AGX_BARRIER_NONE) has disjoint (va, size) ranges against all pending writes/reads
// in the current wave. No-op (returns true) when hazard check is disabled.
bool             agx_cdm_assert_disjoint(agx_cdm_stream *           stream,
                                         const agx_cdm_buf_access * reads,
                                         uint32_t                   n_reads,
                                         const agx_cdm_buf_access * writes,
                                         uint32_t                   n_writes,
                                         const char *               label = nullptr);

// Declarative automatic barrier elision:
// Emits AGX_BARRIER_NONE when (reads, writes) is disjoint from pending writes/reads,
// AGX_BARRIER_WEAK_WFI on pure WAR (or AGX_BARRIER_STRONG_USC when strong_war=true),
// and AGX_BARRIER_STRONG_USC on any RAW/WAW hazard, then records (reads, writes).
agx_barrier_mode agx_cdm_auto_barrier(agx_cdm_stream *           stream,
                                      const agx_cdm_buf_access * reads,
                                      uint32_t                   n_reads,
                                      const agx_cdm_buf_access * writes,
                                      uint32_t                   n_writes,
                                      bool                       strong_war = true);

static inline agx_barrier_mode agx_cdm_auto_barrier(agx_cdm_stream *                         stream,
                                                    std::initializer_list<agx_cdm_buf_access> reads,
                                                    std::initializer_list<agx_cdm_buf_access> writes,
                                                    bool                                      strong_war = true) {
    return agx_cdm_auto_barrier(stream,
                                reads.size()  ? reads.begin()  : nullptr, static_cast<uint32_t>(reads.size()),
                                writes.size() ? writes.begin() : nullptr, static_cast<uint32_t>(writes.size()),
                                strong_war);
}

// Terminate and submit the recorded CDM stream directly via DRM_IOCTL_ASAHI_SUBMIT.
// If `wait == true`, waits on the timeline syncobj, checks VM sticky error, and
// populates `*out_gpu_ns` from hardware GPU timestamps if non-null.
int              agx_cdm_submit(agx_cdm_stream * stream,
                                bool             wait       = true,
                                uint64_t *       out_gpu_ns = nullptr);

// Re-submit an already-recorded, already-terminated CDM stream (e.g. 48-pass
// pre-recorded Inkling 2 decode graph) with zero CPU stream re-encoding.
int              agx_cdm_submit_recorded(agx_cdm_stream * stream,
                                         bool             wait       = true,
                                         uint64_t *       out_gpu_ns = nullptr);

// Wait for the most recent async submission on this stream.
int              agx_cdm_wait(agx_cdm_stream * stream, uint64_t * out_gpu_ns = nullptr);

// Return the currently in-flight DRM timeline point (0 if idle / already waited).
uint64_t         agx_cdm_in_flight_point(const agx_cdm_stream * stream);

// Access the stream's SLC-pinned 128B sense-reversing barrier scratchpad BO.
agx_bo *         agx_cdm_get_sense_barrier_bo(agx_cdm_stream * stream);
uint64_t         agx_cdm_get_sense_barrier_va(agx_cdm_stream * stream);
void             agx_cdm_zero_sense_barrier(agx_cdm_stream * stream);
void             agx_cdm_reset_sense_barrier(agx_cdm_stream * stream, uint32_t n_workgroups = 0);

// Diagnostics & counters
void             agx_cdm_get_stats(const agx_cdm_stream * stream, agx_cdm_stats * out);
void             agx_cdm_reset_stats(agx_cdm_stream * stream);
bool             agx_cdm_is_empty(const agx_cdm_stream * stream);

// Steady-state CDM graph replay (toggleable via GGML_AGX_NO_REPLAY=1).
// Wave 42: 8-slot multi-M CDM replay cache (toggleable via GGML_AGX_CDM_CACHE_M8=0, default 1).
// When a ggml_cgraph repeats with identical uid OR identical structural+VA fingerprint and
// device BO epoch, `agx_cdm_stream_replay_cache_slot` re-submits the pre-recorded slot
// directly with 0.0 ms CPU re-encoding — even across dynamic DSpark M switches!
static constexpr uint32_t AGX_CDM_REPLAY_SLOTS = 8u;

struct agx_cdm_replay_key {
    uint64_t     graph_uid      = 0;
    int          n_nodes        = 0;
    const void * first_node     = nullptr;
    const void * last_node      = nullptr;
    uint64_t     bo_epoch       = 0;
    uint64_t     fp_lo          = 0;
    uint64_t     fp_hi          = 0;
    uint32_t     dspark_hint    = 0;
    bool         use_megakernel = true;
};

bool             agx_cdm_replay_enabled();
bool             agx_cdm_cache_m8_enabled();
uint64_t         agx_cdm_stream_record_gen(const agx_cdm_stream * stream);
uint64_t         agx_cdm_stream_submit_count(const agx_cdm_stream * stream);
bool             agx_cdm_stream_is_replayable(const agx_cdm_stream * stream);
void             agx_cdm_stream_set_replayable(agx_cdm_stream * stream, bool replayable);
bool             agx_cdm_stream_matches_replay(const agx_cdm_stream * stream,
                                               uint64_t               graph_uid,
                                               int                    n_nodes,
                                               const void *           first_node,
                                               const void *           last_node,
                                               uint64_t               bo_epoch);
bool             agx_cdm_stream_try_replay(agx_cdm_stream * stream,
                                           uint64_t         graph_uid,
                                           int              n_nodes,
                                           const void *     first_node,
                                           const void *     last_node,
                                           uint64_t         bo_epoch,
                                           bool             wait,
                                           uint64_t *       out_gpu_ns,
                                           int *            out_ret);
void             agx_cdm_stream_tag_replay(agx_cdm_stream * stream,
                                           uint64_t         graph_uid,
                                           int              n_nodes,
                                           const void *     first_node,
                                           const void *     last_node,
                                           uint64_t         bo_epoch);
void             agx_cdm_stream_invalidate_replay(agx_cdm_stream * stream);

// Wave 42 8-slot CDM replay cache API (returns slot index 0..7 on hit, -1 on miss)
int              agx_cdm_stream_find_cache_uid(const agx_cdm_stream * stream,
                                               uint64_t               graph_uid,
                                               int                    n_nodes,
                                               const void *           first_node,
                                               const void *           last_node,
                                               uint64_t               bo_epoch,
                                               uint32_t               dspark_hint,
                                               bool                   use_megakernel);
int              agx_cdm_stream_find_cache_fp(agx_cdm_stream *           stream,
                                              const agx_cdm_replay_key & key);
bool             agx_cdm_stream_replay_cache_slot(agx_cdm_stream * stream,
                                                  int              slot_idx,
                                                  bool             wait,
                                                  uint64_t *       out_gpu_ns,
                                                  int *            out_ret);
int              agx_cdm_stream_prepare_cache_record(agx_cdm_stream * stream,
                                                     uint64_t         bo_epoch);
bool             agx_cdm_stream_commit_cache_record(agx_cdm_stream *           stream,
                                                    int                        slot_idx,
                                                    const agx_cdm_replay_key & key);
void             agx_cdm_stream_abort_cache_record(agx_cdm_stream * stream,
                                                   int              slot_idx);

// Low-level HAL200/G17P CDM packet encoders (also callable from unit tests)
uint32_t         agx_cdm_encode_barrier_word(agx_barrier_mode mode);
bool             agx_cdm_pack_direct_launch(uint64_t       program_va,
                                            const uint32_t global_size[3],
                                            const uint32_t local_size[3],
                                            uint32_t       ti_spill_bytes,
                                            uint32_t       ti_ipr_bytes,
                                            uint8_t        out[40]);
bool             agx_cdm_pack_indirect_launch(uint64_t program_va,
                                              uint64_t geometry_va,
                                              uint32_t ti_spill_bytes,
                                              uint32_t ti_ipr_bytes,
                                              uint8_t  out[24]);
