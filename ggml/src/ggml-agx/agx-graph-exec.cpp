#include "agx-graph-exec.h"
#include "agx-inkling2.h"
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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================================
// Pillar 3: Generic ggml_cgraph Lowering, Subgraph Fusion & Barrier Elision
// ============================================================================
// Every generic GLSL 450 shader below is compiled once via Borealis (`0:0`
// spills, `<= 48` GPRs) and launched over ONE `agx_cdm_stream` submission per
// `ggml_backend_graph_compute` call with interval-based RAW hazard tracking
// (TLA+-verified `AGX_BARRIER_NONE` vs `AGX_BARRIER_STRONG_USC`).

#include "agx-graph-shaders.h"

// Wave 14 internal MoE prefill fusion helpers (defined in agx-moe.cpp)
bool agx_moe_dispatch_cvt_x_f16(agx_moe_runner * r,
                                agx_cdm_stream * stream,
                                uint64_t         ffn_x_va,
                                uint32_t         n_tokens,
                                uint32_t         n_embd,
                                agx_barrier_mode post_barrier);
bool agx_moe_dispatch_fused_prefill_opt(agx_moe_runner *           r,
                                        agx_cdm_stream *           stream,
                                        const agx_moe_stage_args & args,
                                        bool                       preconverted_x_f16,
                                        bool                       skip_down_reduce,
                                        agx_barrier_mode           post_barrier);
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
                                             agx_barrier_mode post_barrier);

struct agx_moe_reduce_sconv_payload {
    uint64_t topk_ids_va, topk_w_va, past_va, w_va, cell_va, post_add_va, dst_va;
    uint32_t n_t, n_ch, top_k, n_expert, ids_row_stride;
    float    exp_scale0;
    uint32_t past_nb1, w_nb1;
    float    res_scale, res_bias;
    uint32_t cell_n_slots, cell_slot_nb1;
};
static_assert(sizeof(agx_moe_reduce_sconv_payload) <= 160u, "agx_moe_reduce_sconv_payload > 160B");

// ============================================================================
// Graph Executor State & Lazy Kernel Compilation
// ============================================================================

struct agx_va_range {
    uint64_t beg;
    uint64_t end;
};

static inline bool va_range_overlap(agx_va_range a, agx_va_range b) {
    return a.beg < a.end && b.beg < b.end && a.beg < b.end && b.beg < a.end;
}

struct agx_ptr_count_map {
    std::vector<const struct ggml_tensor *> keys;
    std::vector<uint32_t>                   vals;
    size_t                                  mask = 0;

    void reset(size_t expected_entries) {
        size_t cap = 64u;
        while (cap < expected_entries * 2u) cap <<= 1u;
        if (keys.size() != cap) {
            keys.assign(cap, nullptr);
            vals.assign(cap, 0u);
        } else {
            std::fill(keys.begin(), keys.end(), nullptr);
            std::fill(vals.begin(), vals.end(), 0u);
        }
        mask = cap - 1u;
    }

    static inline size_t hash_ptr(const struct ggml_tensor * p) {
        uintptr_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 16;
        x *= 0x45d9f3bu;
        x ^= x >> 16;
        return (size_t) x;
    }

    void inc(const struct ggml_tensor * p) {
        if (!p) return;
        size_t idx = hash_ptr(p) & mask;
        while (keys[idx] != nullptr && keys[idx] != p) {
            idx = (idx + 1u) & mask;
        }
        keys[idx] = p;
        vals[idx]++;
    }

    uint32_t get(const struct ggml_tensor * p) const {
        if (!p || keys.empty()) return 0u;
        size_t idx = hash_ptr(p) & mask;
        while (keys[idx] != nullptr) {
            if (keys[idx] == p) return vals[idx];
            idx = (idx + 1u) & mask;
        }
        return 0u;
    }
};

struct agx_ptr_node_map {
    std::vector<const struct ggml_tensor *> keys;
    std::vector<struct ggml_tensor *>       vals;
    size_t                                  mask = 0;

    void reset(size_t expected_entries) {
        size_t cap = 64u;
        while (cap < expected_entries * 2u) cap <<= 1u;
        if (keys.size() != cap) {
            keys.assign(cap, nullptr);
            vals.assign(cap, nullptr);
        } else {
            std::fill(keys.begin(), keys.end(), nullptr);
            std::fill(vals.begin(), vals.end(), nullptr);
        }
        mask = cap - 1u;
    }

    void set_if_empty(const struct ggml_tensor * k, struct ggml_tensor * v) {
        if (!k || !v) return;
        size_t idx = agx_ptr_count_map::hash_ptr(k) & mask;
        while (keys[idx] != nullptr && keys[idx] != k) {
            idx = (idx + 1u) & mask;
        }
        if (keys[idx] == nullptr) {
            keys[idx] = k;
            vals[idx] = v;
        }
    }

    struct ggml_tensor * get(const struct ggml_tensor * k) const {
        if (!k || keys.empty()) return nullptr;
        size_t idx = agx_ptr_count_map::hash_ptr(k) & mask;
        while (keys[idx] != nullptr) {
            if (keys[idx] == k) return vals[idx];
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }
};

struct agx_ptr_idx_map {
    std::vector<const struct ggml_tensor *> keys;
    std::vector<int32_t>                    vals;
    size_t                                  mask = 0;

    void reset(size_t expected_entries) {
        size_t cap = 64u;
        while (cap < expected_entries * 2u) cap <<= 1u;
        if (keys.size() != cap) {
            keys.assign(cap, nullptr);
            vals.assign(cap, -1);
        } else {
            std::fill(keys.begin(), keys.end(), nullptr);
            std::fill(vals.begin(), vals.end(), -1);
        }
        mask = cap - 1u;
    }

    void set(const struct ggml_tensor * k, int32_t v) {
        if (!k) return;
        size_t idx = agx_ptr_count_map::hash_ptr(k) & mask;
        while (keys[idx] != nullptr && keys[idx] != k) {
            idx = (idx + 1u) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
    }

    int32_t get(const struct ggml_tensor * k) const {
        if (!k || keys.empty()) return -1;
        size_t idx = agx_ptr_count_map::hash_ptr(k) & mask;
        while (keys[idx] != nullptr) {
            if (keys[idx] == k) return vals[idx];
            idx = (idx + 1u) & mask;
        }
        return -1;
    }
};

enum agx_exec_kind : uint8_t {
    ITEM_GENERIC_NODE = 0,
    ITEM_PREP_STORE,
    ITEM_GLU,
    ITEM_SOFTCAP,
    ITEM_CTRL_NORM_CAT,
    ITEM_CTRL_MIX,
    ITEM_CTRL_NORM_DOWN,
    ITEM_CTRL_UP_MIX,
    ITEM_ROW_REDUCE,
    ITEM_BIN_OP,
    ITEM_UNARY_OP,
    ITEM_DSV4_HC_POST,
    ITEM_GATED_DELTA_NET,
    ITEM_GDN_S128,
    ITEM_GDN_CONV_PREP,
    ITEM_LIGHTNING_INDEXER,
    ITEM_TOP_K_MASK,
    ITEM_MIX_ATTN,
    ITEM_MOE_WSUM,
    ITEM_SSM_CONV,
    ITEM_FULL_SHORTCONV,
    ITEM_SCONV_PREP_STORE,
    ITEM_ROUTER_TOPK,
    ITEM_REL_BIAS,
    ITEM_REL_SAVE_TMP,
    ITEM_DSPARK_MARKOV_W4,
    ITEM_MOE_CVT_X,
    ITEM_FUSED_MOE,
    ITEM_MOE_REDUCE_SCONV,
    ITEM_FA_MASK_BOUNDS,
    ITEM_FLASH_ATTN,
    ITEM_GEMM_REDIRECT,
    ITEM_SET_ROWS_BATCH,
    // Wave 4 Pillar 2 General 32-ActSG Fusions
    ITEM_HC_POST_NORM,
    ITEM_GEMM_EPILOGUE,
    ITEM_ROUTER_GEMM_TOP8,
    ITEM_SHEXP_GU_SILU,
    ITEM_SHEXP_DOWN_GATED,
    ITEM_QSA_PREP,
    // Wave 5 Pillar 3 Compute-Roofline Long-Context Prefill
    ITEM_GDN_WY,
    ITEM_QSA_INDEX_SELECT,
    ITEM_FA_D256_SPARSE,
};

struct agx_dspark_w4_item_args {
    agx_dspark_mtp_tensors w;
    uint64_t anchor_toks_va = 0;
    uint64_t base_logits_va = 0;
    uint64_t hidden_va      = 0;
    uint64_t f_rnn_va       = 0;
    uint64_t rnn_state_va   = 0;
    uint64_t out_logits_va  = 0;
    uint64_t out_h_nextn_va = 0;
    uint32_t n_blocks       = 1;
    uint32_t block_drafts   = 1;
};

struct agx_exec_item {
    agx_exec_kind        kind               = ITEM_GENERIC_NODE;
    struct ggml_tensor * node               = nullptr;
    uint32_t             gx = 1, gy = 1, gz = 1;
    uint32_t             nodes_covered      = 1;
    agx_va_range         reads[12]          = {};
    uint8_t              n_reads            = 0;
    agx_va_range         writes[6]          = {};
    uint8_t              n_writes           = 0;
    bool                 uses_moe_scratch   = false;
    bool                 uses_attn_scratch  = false;
    bool                 uses_alias_scratch = false;
    alignas(8) uint8_t   push[256]          = {};
    uint32_t             push_bytes         = 0;
    uint64_t             va0 = 0, va1 = 0;
    uint32_t             u0 = 0, u1 = 0;
    float                f0 = 0.0f;
    agx_dspark_w4_item_args dspark_w4       = {};
    agx_moe_stage_args      moe_args        = {};
    agx_ggml_flash_attn_epi fa_epi          = {};
    size_t                  alias_tmp_need_B = 0;
    uint32_t                alias_tmp_off_B  = 0; // byte offset in alias_tmp_bo (e.g. sinks slot)
    uint32_t                alias_floats0    = 0; // element count for alias copy 0 (or dst copy)
    uint32_t                alias_floats1    = 0; // element count for alias copy 1 (sinks)
    uint8_t                 alias_flags      = 0; // item-specific alias trampoline bitmask

    void add_read(agx_va_range r) {
        if (r.beg < r.end && n_reads < 12u) reads[n_reads++] = r;
    }
    void add_write(agx_va_range w) {
        if (w.beg < w.end && n_writes < 6u) writes[n_writes++] = w;
    }
    template <typename T>
    void set_push(const T & p) {
        static_assert(sizeof(T) <= sizeof(push), "push payload exceeds 256B");
        std::memcpy(push, &p, sizeof(T));
        push_bytes = (uint32_t) sizeof(T);
    }
};

struct agx_raw_node_vas {
    agx_va_range w;
    agx_va_range r[GGML_MAX_SRC];
    uint8_t      nr;
};

struct agx_anchor_slice {
    uint32_t beg = 0u;
    uint32_t cnt = 0u;
};

// ============================================================================
// Wave 60 Primitive #2: Move-Only InFlight<ScratchSlot> 2-Slot Ping-Pong Pool
// ============================================================================
// Eliminates the Wave 53 inter-chunk sync_submit CPU bubble on 4k-32k prefill
// while strictly enforcing NoWriteWhileInFlight and NoDeadlock via move-only
// RAII ownership (AgxRecordingLease) and per-slot DRM timeline fences.

enum class AgxSlotState : uint8_t {
    Idle      = 0,
    Recording = 1,
    InFlight  = 2,
};

struct AgxInFlightSlot {
    agx_bo *     bo          = nullptr;
    size_t       cap_bytes   = 0;
    uint64_t     fence_point = 0;
    AgxSlotState state       = AgxSlotState::Idle;

    AgxInFlightSlot() = default;
    AgxInFlightSlot(const AgxInFlightSlot &) = delete;
    AgxInFlightSlot & operator=(const AgxInFlightSlot &) = delete;

    AgxInFlightSlot(AgxInFlightSlot && o) noexcept
        : bo(o.bo), cap_bytes(o.cap_bytes), fence_point(o.fence_point), state(o.state) {
        o.bo          = nullptr;
        o.cap_bytes   = 0;
        o.fence_point = 0;
        o.state       = AgxSlotState::Idle;
    }

    AgxInFlightSlot & operator=(AgxInFlightSlot && o) noexcept {
        if (this != &o) {
            bo            = o.bo;
            cap_bytes     = o.cap_bytes;
            fence_point   = o.fence_point;
            state         = o.state;
            o.bo          = nullptr;
            o.cap_bytes   = 0;
            o.fence_point = 0;
            o.state       = AgxSlotState::Idle;
        }
        return *this;
    }
};

template <size_t N = 2>
class AgxPingPongPool;

template <size_t N = 2>
class AgxRecordingLease {
public:
    struct SavedVa {
        agx_buffer_ctx * bctx;
        uint64_t         orig_gpu_va;
    };

    AgxRecordingLease() = default;
    AgxRecordingLease(AgxPingPongPool<N> * pool, uint32_t slot_idx) noexcept
        : pool_(pool), slot_idx_(slot_idx), active_(pool != nullptr) {}

    AgxRecordingLease(const AgxRecordingLease &) = delete;
    AgxRecordingLease & operator=(const AgxRecordingLease &) = delete;

    AgxRecordingLease(AgxRecordingLease && o) noexcept
        : pool_(o.pool_),
          slot_idx_(o.slot_idx_),
          active_(o.active_),
          committed_(o.committed_),
          saved_vas_(std::move(o.saved_vas_)) {
        o.pool_      = nullptr;
        o.active_    = false;
        o.committed_ = true;
    }

    AgxRecordingLease & operator=(AgxRecordingLease && o) noexcept {
        if (this != &o) {
            release_aborted();
            pool_        = o.pool_;
            slot_idx_    = o.slot_idx_;
            active_      = o.active_;
            committed_   = o.committed_;
            saved_vas_   = std::move(o.saved_vas_);
            o.pool_      = nullptr;
            o.active_    = false;
            o.committed_ = true;
        }
        return *this;
    }

    ~AgxRecordingLease() {
        release_aborted();
    }

    bool active() const noexcept { return active_ && pool_ != nullptr; }
    uint32_t slot_index() const noexcept { return slot_idx_; }

    bool ensure_capacity(agx_drm_device * drm, size_t need_bytes);
    uint8_t * cpu_ptr() const noexcept;
    uint64_t  gpu_va() const noexcept;

    void remap_buffer_va(agx_buffer_ctx * bctx, uint64_t new_gpu_va) {
        if (!bctx) return;
        saved_vas_.push_back({ bctx, bctx->gpu_va });
        bctx->gpu_va = new_gpu_va;
    }

    void restore_vas() noexcept {
        for (size_t i = saved_vas_.size(); i > 0u; --i) {
            const auto & sv = saved_vas_[i - 1u];
            if (sv.bctx) {
                sv.bctx->gpu_va = sv.orig_gpu_va;
            }
        }
        saved_vas_.clear();
    }

    void commit_in_flight(uint64_t timeline_point) noexcept;

private:
    void release_aborted() noexcept;

    AgxPingPongPool<N> * pool_      = nullptr;
    uint32_t             slot_idx_  = 0u;
    bool                 active_    = false;
    bool                 committed_ = false;
    std::vector<SavedVa> saved_vas_;
};

template <size_t N>
class AgxPingPongPool {
    static_assert(N >= 2u && (N & (N - 1u)) == 0u, "AgxPingPongPool<N> requires power-of-2 N >= 2");

public:
    AgxPingPongPool() = default;
    AgxPingPongPool(const AgxPingPongPool &) = delete;
    AgxPingPongPool & operator=(const AgxPingPongPool &) = delete;

    AgxRecordingLease<N> acquire(agx_drm_device * drm) {
        const uint32_t idx = cur_;
        cur_ = (cur_ + 1u) & static_cast<uint32_t>(N - 1u);
        AgxInFlightSlot & sl = slots_[idx];
        if (sl.state == AgxSlotState::InFlight && sl.fence_point != 0u) {
            const uint64_t wait_pt = sl.fence_point;
            if (drm) {
                agx_drm_wait_timeline(drm, wait_pt, UINT64_MAX);
            }
            for (size_t i = 0u; i < N; ++i) {
                if (slots_[i].state == AgxSlotState::InFlight && slots_[i].fence_point <= wait_pt) {
                    slots_[i].fence_point = 0u;
                    slots_[i].state       = AgxSlotState::Idle;
                }
            }
        }
        sl.state       = AgxSlotState::Recording;
        sl.fence_point = 0u;
        return AgxRecordingLease<N>(this, idx);
    }

    void wait_all(agx_drm_device * drm) {
        uint64_t max_pt = 0u;
        for (size_t i = 0u; i < N; ++i) {
            if (slots_[i].state == AgxSlotState::InFlight && slots_[i].fence_point > max_pt) {
                max_pt = slots_[i].fence_point;
            }
        }
        if (max_pt != 0u && drm) {
            agx_drm_wait_timeline(drm, max_pt, UINT64_MAX);
        }
        for (size_t i = 0u; i < N; ++i) {
            if (slots_[i].state == AgxSlotState::InFlight) {
                slots_[i].fence_point = 0u;
                slots_[i].state       = AgxSlotState::Idle;
            }
        }
    }

    void destroy(agx_drm_device * drm) {
        wait_all(drm);
        for (size_t i = 0u; i < N; ++i) {
            if (slots_[i].bo && drm) {
                agx_bo_free(drm, slots_[i].bo);
            }
            slots_[i].bo          = nullptr;
            slots_[i].cap_bytes   = 0u;
            slots_[i].fence_point = 0u;
            slots_[i].state       = AgxSlotState::Idle;
        }
        cur_ = 0u;
    }

    // Formal compile-time state-machine verification for AgxPingPongPool<2>:
    // Proves NoWriteWhileInFlight, NoDeadlock, and MonotonicFence across
    // multi-chunk ping-pong sequences, aborts, and wait_all drains.
    static constexpr bool verify_formal_state_machine() {
        struct SimSlot {
            AgxSlotState state = AgxSlotState::Idle;
            uint64_t     fence = 0u;
        };
        SimSlot  s[2]       = {};
        uint32_t cur        = 0u;
        uint64_t gpu_done   = 0u;
        uint64_t next_pt    = 1u;

        auto count_recording = [&]() -> uint32_t {
            uint32_t c = 0u;
            for (int i = 0; i < 2; ++i) {
                if (s[i].state == AgxSlotState::Recording) c++;
            }
            return c;
        };

        auto acquire_sim = [&]() -> int {
            const uint32_t idx = cur;
            cur = (cur + 1u) & 1u;
            if (s[idx].state == AgxSlotState::Recording) return -1; // deadlock / double borrow
            if (s[idx].state == AgxSlotState::InFlight && s[idx].fence != 0u) {
                if (gpu_done < s[idx].fence) {
                    gpu_done = s[idx].fence; // wait_timeline advances GPU to this slot's fence only
                }
                for (int i = 0; i < 2; ++i) {
                    if (s[i].state == AgxSlotState::InFlight && s[i].fence <= gpu_done) {
                        s[i].state = AgxSlotState::Idle;
                        s[i].fence = 0u;
                    }
                }
            }
            // Invariant NoWriteWhileInFlight: slot must be Idle and fence <= gpu_done
            if (s[idx].state != AgxSlotState::Idle || s[idx].fence > gpu_done) return -1;
            s[idx].state = AgxSlotState::Recording;
            if (count_recording() > 1u) return -1;
            return static_cast<int>(idx);
        };

        auto commit_sim = [&](int idx) -> bool {
            if (idx < 0 || idx > 1 || s[idx].state != AgxSlotState::Recording) return false;
            const uint64_t pt = next_pt++;
            if (pt <= gpu_done) return false; // MonotonicFence
            s[idx].state = AgxSlotState::InFlight;
            s[idx].fence = pt;
            return true;
        };

        auto abort_sim = [&](int idx) -> bool {
            if (idx < 0 || idx > 1 || s[idx].state != AgxSlotState::Recording) return false;
            s[idx].state = AgxSlotState::Idle;
            s[idx].fence = 0u;
            return true;
        };

        // 1. Simulate 16-chunk (32k) ping-pong prefill: verify chunk 1 starts while chunk 0 is still InFlight!
        int sl0 = acquire_sim();
        if (sl0 != 0 || !commit_sim(sl0)) return false;
        int sl1 = acquire_sim();
        if (sl1 != 1) return false;
        // Chunk 0 MUST still be InFlight while chunk 1 is Recording (proves true overlap, no premature sync!)
        if (s[0].state != AgxSlotState::InFlight || gpu_done != 0u) return false;
        if (!commit_sim(sl1)) return false;

        // Remaining 14 chunks alternate 0, 1, 0, 1... waiting ONLY on the reused slot
        for (int chunk = 2; chunk < 16; ++chunk) {
            const int prev = (chunk - 1) & 1;
            const uint64_t prev_fence = s[prev].fence;
            const int idx = acquire_sim();
            if (idx != (chunk & 1)) return false;
            // Previous chunk on the opposite slot remains InFlight while we record this slot!
            if (s[prev].state != AgxSlotState::InFlight || s[prev].fence != prev_fence) return false;
            if (!commit_sim(idx)) return false;
        }

        // 2. Simulate an aborted recording (error path) -> NoDeadlock, slot returns to Idle
        const int ab = acquire_sim();
        if (ab < 0 || !abort_sim(ab)) return false;
        if (s[ab].state != AgxSlotState::Idle || count_recording() != 0u) return false;

        // 3. Simulate wait_all -> all slots drain to Idle
        uint64_t max_pt = 0u;
        for (int i = 0; i < 2; ++i) {
            if (s[i].state == AgxSlotState::InFlight && s[i].fence > max_pt) max_pt = s[i].fence;
        }
        if (gpu_done < max_pt) gpu_done = max_pt;
        for (int i = 0; i < 2; ++i) {
            if (s[i].state == AgxSlotState::InFlight && s[i].fence <= gpu_done) {
                s[i].state = AgxSlotState::Idle;
                s[i].fence = 0u;
            }
        }
        return s[0].state == AgxSlotState::Idle && s[1].state == AgxSlotState::Idle && count_recording() == 0u;
    }

private:
    friend class AgxRecordingLease<N>;

    bool ensure_slot_capacity(agx_drm_device * drm, uint32_t idx, size_t need_bytes) {
        if (!drm || idx >= N || slots_[idx].state != AgxSlotState::Recording) {
            return false;
        }
        AgxInFlightSlot & sl = slots_[idx];
        if (sl.bo && sl.cap_bytes >= need_bytes) {
            return true;
        }
        if (sl.bo) {
            agx_bo_free(drm, sl.bo);
            sl.bo        = nullptr;
            sl.cap_bytes = 0u;
        }
        const size_t alloc_B = agx_align_up(std::max<size_t>(need_bytes, AGX_PAGE_SIZE), AGX_PAGE_SIZE);
        const uint32_t flags = (alloc_B <= 32u * 1024u * 1024u)
            ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
            : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
        sl.bo = agx_bo_alloc(drm, alloc_B, flags, idx == 0u ? "pp-pingpong-0" : "pp-pingpong-1");
        if (!sl.bo) {
            return false;
        }
        sl.cap_bytes = alloc_B;
        return true;
    }

    AgxInFlightSlot slots_[N];
    uint32_t        cur_ = 0u;
};

template <size_t N>
bool AgxRecordingLease<N>::ensure_capacity(agx_drm_device * drm, size_t need_bytes) {
    return active() && pool_->ensure_slot_capacity(drm, slot_idx_, need_bytes);
}

template <size_t N>
uint8_t * AgxRecordingLease<N>::cpu_ptr() const noexcept {
    if (!active() || !pool_->slots_[slot_idx_].bo) return nullptr;
    return static_cast<uint8_t *>(pool_->slots_[slot_idx_].bo->cpu_ptr);
}

template <size_t N>
uint64_t AgxRecordingLease<N>::gpu_va() const noexcept {
    if (!active() || !pool_->slots_[slot_idx_].bo) return 0ull;
    return pool_->slots_[slot_idx_].bo->gpu_va;
}

template <size_t N>
void AgxRecordingLease<N>::commit_in_flight(uint64_t timeline_point) noexcept {
    restore_vas();
    if (!active_ || !pool_ || committed_) {
        return;
    }
    AgxInFlightSlot & sl = pool_->slots_[slot_idx_];
    sl.fence_point = timeline_point;
    sl.state       = (timeline_point != 0u) ? AgxSlotState::InFlight : AgxSlotState::Idle;
    committed_     = true;
    active_        = false;
}

template <size_t N>
void AgxRecordingLease<N>::release_aborted() noexcept {
    restore_vas();
    if (active_ && pool_ && !committed_) {
        AgxInFlightSlot & sl = pool_->slots_[slot_idx_];
        sl.fence_point = 0u;
        sl.state       = AgxSlotState::Idle;
        committed_     = true;
        active_        = false;
    }
}

static_assert(AgxPingPongPool<2>::verify_formal_state_machine(),
              "Wave 60 Primitive #2: AgxPingPongPool<2> must satisfy NoWriteWhileInFlight, NoDeadlock, MonotonicFence");

struct agx_graph_exec_state {
    const agx_kernel * k_bin_op              = nullptr;
    const agx_kernel * k_unary_op            = nullptr;
    const agx_kernel * k_cpy_cast            = nullptr;
    const agx_kernel * k_row_reduce          = nullptr;
    const agx_kernel * k_softmax             = nullptr;
    const agx_kernel * k_get_rows            = nullptr;
    const agx_kernel * k_set_rows            = nullptr;
    const agx_kernel * k_concat_pad          = nullptr;
    const agx_kernel * k_ssm_conv            = nullptr;
    const agx_kernel * k_rope                = nullptr;
    const agx_kernel * k_topk_argsort        = nullptr;
    const agx_kernel * k_glu                 = nullptr;
    const agx_kernel * k_add_id              = nullptr;
    const agx_kernel * k_ctrl_mix[2]         = { nullptr, nullptr };
    const agx_kernel * k_ctrl_norm_cat       = nullptr;
    const agx_kernel * k_ctrl_norm_down      = nullptr;
    const agx_kernel * k_ctrl_up_mix         = nullptr;
    const agx_kernel * k_ctrl_norm_down_w45  = nullptr;
    const agx_kernel * k_mix_attn[5]         = { nullptr, nullptr, nullptr, nullptr, nullptr };
    const agx_kernel * k_moe_wsum            = nullptr;
    const agx_kernel * k_prep_norm_fwht_store = nullptr;
    const agx_kernel * k_full_shortconv      = nullptr;
    const agx_kernel * k_sconv_prep_store    = nullptr;
    const agx_kernel * k_router_topk_norm    = nullptr;
    const agx_kernel * k_rel_bias_gather[4][2] = {};
    const agx_kernel * k_fa_mask_bounds      = nullptr;
    const agx_kernel * k_dsv4_hc_pre         = nullptr;
    const agx_kernel * k_dsv4_hc_post        = nullptr;
    const agx_kernel * k_gated_delta_net     = nullptr;
    const agx_kernel * k_gdn_s128_norm_gated[2]  = { nullptr, nullptr };
    const agx_kernel * k_gdn_conv_prep       = nullptr;
    const agx_kernel * k_lightning_indexer   = nullptr;
    const agx_kernel * k_top_k_mask          = nullptr;
    const agx_kernel * k_topk_radix          = nullptr;
    const agx_kernel * k_topk_argmax_par     = nullptr;
    // Wave 4 Pillar 2 General 32-ActSG Fusions
    const agx_kernel * k_hc_post_norm[3]         = { nullptr, nullptr, nullptr };
    const agx_kernel * k_router_gemm_top8_grp[3] = { nullptr, nullptr, nullptr };
    const agx_kernel * k_shexp_gu_silu[5]        = { nullptr, nullptr, nullptr, nullptr, nullptr };
    const agx_kernel * k_shexp_down_gated[5]     = { nullptr, nullptr, nullptr, nullptr, nullptr };
    const agx_kernel * k_qsa_prep            = nullptr;
    // Wave 5 Pillar 3 Compute-Roofline Long-Context Prefill
    const agx_kernel * k_gdn_wy[2]           = { nullptr, nullptr };
    const agx_kernel * k_lightning_indexer_mma = nullptr;
    const agx_kernel * k_qsa_index_select    = nullptr;
    // Vision / General Ops (lazy-compiled on first use)
    const agx_kernel * k_im2col              = nullptr;
    const agx_kernel * k_upscale             = nullptr;

    agx_ptr_count_map           use_map;
    agx_ptr_node_map            first_use;
    agx_ptr_idx_map             exec_idx_map;
    std::vector<int>              exec_nodes;
    std::vector<agx_exec_item>    items;
    std::vector<agx_exec_item>    ordered_items;
    // Wave 44: Persistent per-graph scratch vectors (eliminates ~14 heap allocs/chunk)
    std::vector<agx_raw_node_vas> scratch_raw_vas;
    std::vector<uint8_t>          scratch_consumed;
    std::vector<agx_anchor_slice> scratch_anchors;
    std::vector<uint8_t>          scratch_alias_locked;
    std::vector<agx_exec_item>    scratch_pre_items;
    std::vector<uint8_t>          scratch_redir_locked[4];
    std::vector<uint32_t>         scratch_sched_order;
    std::vector<uint32_t>         scratch_wave_off;
    std::vector<agx_va_range>     scratch_all_w;
    std::vector<agx_va_range>     scratch_w_union;
    std::vector<uint32_t>         scratch_item_lvl;
    std::vector<uint32_t>         scratch_bucket_cur;
    std::vector<agx_va_range>     scratch_dirty_vas;
    std::vector<agx_va_range>     scratch_read_vas;
    agx_inkling2_engine *       inkling2       = nullptr;
    agx_bo *                    alias_tmp_bo   = nullptr;
    size_t                      alias_tmp_cap_B = 0;
    agx_bo *                    fa_bounds_bo   = nullptr;
    size_t                      fa_bounds_cap_B = 0;
    agx_bo *                    redirect_tmp_bo = nullptr;
    size_t                      redirect_tmp_cap_B = 0;
    agx_bo *                    ctrl_pipe_bo   = nullptr;
    size_t                      ctrl_pipe_cap_B = 0;
    agx_bo *                    ctrl_gate_bo   = nullptr;
    size_t                      ctrl_gate_cap_B = 0;
    agx_bo *                    rtr_cnt_bo     = nullptr; // 4 KiB SLC-pinned zeroed self-resetting router atomic counters (32 x 128B)
    agx_bo *                    rtr_io_bo      = nullptr; // 128 KiB SLC-pinned rotating router internal logits/ids/weights (8 x 16 KiB)
    agx_bo *                    topk_par_bo    = nullptr; // 128 KiB SLC-pinned zeroed multi-WG parallel ARGMAX/TOP_K scratch + counters
    agx_bo *                    gdn_wy_ws_bo   = nullptr; // Wave 5 Chunked WY-GDN workspace BO
    size_t                      gdn_wy_ws_cap_B = 0;
    agx_bo *                    qsa_idx_bo     = nullptr; // Wave 5 Compact QSA sparse index BO
    size_t                      qsa_idx_cap_B  = 0;
    AgxPingPongPool<2>          pp_ping_pong;
    agx_graph_exec_stats        stats          = {};
    int64_t                     max_batch_tokens = 0;
    int64_t                     opt_max_tokens = 0;
    bool                        initialized    = false;
    bool                        precompiled_llm = false;
};

static inline void agx_wait_and_free_bo(agx_backend_context * ctx, agx_bo *& bo) {
    if (!bo) {
        return;
    }
    if (ctx && ctx->stream && agx_cdm_in_flight_point(ctx->stream) != 0) {
        agx_cdm_wait(ctx->stream, nullptr);
    }
    if (ctx && ctx->drm) {
        agx_bo_free(ctx->drm, bo);
    }
    bo = nullptr;
}

static agx_graph_exec_state * get_exec_state(agx_backend_context * ctx) {
    if (!ctx) return nullptr;
    if (!ctx->graph_exec_state) {
        ctx->graph_exec_state = new agx_graph_exec_state();
    }
    auto * st = static_cast<agx_graph_exec_state *>(ctx->graph_exec_state);
    if (!st->initialized && ctx->compiler) {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        st->k_bin_op               = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_bin_op",               k_glsl_bin_op,               opts);
        st->k_unary_op             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_unary_op",             k_glsl_unary_op,             opts);
        st->k_cpy_cast             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_cpy_cast",             k_glsl_cpy_cast,             opts);
        st->k_row_reduce           = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_row_reduce",           k_glsl_row_reduce,           opts);
        st->k_softmax              = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_softmax",              k_glsl_softmax,              opts);
        st->k_get_rows             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_get_rows",             k_glsl_get_rows,             opts);
        st->k_set_rows             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_set_rows_w12",         k_glsl_set_rows,             opts);
        st->k_concat_pad           = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_concat_pad",           k_glsl_concat_pad,           opts);
        st->k_ssm_conv             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_ssm_conv",             k_glsl_ssm_conv,             opts);
        st->k_rope                 = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_rope_v2",              k_glsl_rope,                 opts);
        st->k_topk_argsort         = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_topk_argsort",         k_glsl_topk_argsort,         opts);
        st->k_glu                  = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_glu",                  k_glsl_glu,                  opts);
        st->k_add_id               = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_add_id",               k_glsl_add_id,               opts);
        st->k_ctrl_norm_cat        = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_ctrl_norm_cat",        k_glsl_ctrl_norm_cat,        opts);
        st->k_ctrl_norm_down       = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_ctrl_norm_down_w43",   k_glsl_ctrl_norm_down,       opts);
        st->k_ctrl_up_mix          = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_ctrl_up_mix_w43",      k_glsl_ctrl_up_mix,          opts);
        st->k_ctrl_norm_down_w45   = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_ctrl_norm_down_w45v2", k_glsl_ctrl_norm_down_w45,   opts);
        st->k_moe_wsum             = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_moe_wsum",             k_glsl_moe_wsum,             opts);
        st->k_prep_norm_fwht_store = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_prep_norm_fwht_store", k_glsl_prep_norm_fwht_store, opts);
        st->k_full_shortconv       = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_full_shortconv_w12",   k_glsl_full_shortconv,       opts);
        st->k_sconv_prep_store     = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_sconv_prep_store_w12", k_glsl_sconv_prep_store,     opts);
        st->k_router_topk_norm     = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_router_topk_norm",     k_glsl_router_topk_norm,     opts);
        st->k_fa_mask_bounds       = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_fa_mask_bounds_w13",   k_glsl_fa_mask_bounds,       opts);
        st->initialized            = (st->k_bin_op && st->k_unary_op && st->k_cpy_cast && st->k_row_reduce &&
                                      st->k_softmax && st->k_get_rows && st->k_set_rows && st->k_concat_pad &&
                                      st->k_ssm_conv && st->k_rope && st->k_topk_argsort && st->k_glu &&
                                      st->k_add_id && st->k_ctrl_norm_cat &&
                                      st->k_ctrl_norm_down && st->k_ctrl_up_mix &&
                                      st->k_ctrl_norm_down_w45 &&
                                      st->k_moe_wsum && st->k_prep_norm_fwht_store &&
                                      st->k_full_shortconv && st->k_sconv_prep_store &&
                                      st->k_router_topk_norm && st->k_fa_mask_bounds);
    }
    return st;
}

static const agx_kernel * get_k_ctrl_mix(agx_backend_context * ctx, agx_graph_exec_state * st, uint32_t mode) {
    mode = (mode == 0u) ? 0u : 1u;
    if (!st->k_ctrl_mix[mode]) {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        opts.defines.push_back(std::string("CTRL_MIX_MODE=") + std::to_string(mode));
        static const char * k_names[2] = { "agx_ge_ctrl_mix_w43_v4n", "agx_ge_ctrl_mix_w43_gen" };
        st->k_ctrl_mix[mode] = agx_compiler_compile_glsl(ctx->compiler, k_names[mode], k_glsl_ctrl_mix, opts);
    }
    return st->k_ctrl_mix[mode];
}

static const agx_kernel * get_k_mix_attn(agx_backend_context * ctx, agx_graph_exec_state * st, uint32_t mode) {
    if (mode > 4u) mode = 4u;
    if (!st->k_mix_attn[mode]) {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        opts.defines.push_back(std::string("MIX_MODE=") + std::to_string(mode));
        static const char * k_names[5] = {
            "agx_ge_mix_attn_w43_q1_rms",
            "agx_ge_mix_attn_w43_q2_rms",
            "agx_ge_mix_attn_w43_q3_rms",
            "agx_ge_mix_attn_w43_plain",
            "agx_ge_mix_attn_w43_scalar",
        };
        st->k_mix_attn[mode] = agx_compiler_compile_glsl(ctx->compiler, k_names[mode], k_glsl_mix_attn, opts);
    }
    return st->k_mix_attn[mode];
}

static const agx_kernel * get_k_rel_bias_gather(agx_backend_context * ctx, agx_graph_exec_state * st,
                                                uint32_t wtype, uint32_t v4) {
    wtype = std::min(wtype, 3u);
    v4    = v4 ? 1u : 0u;
    if (!st->k_rel_bias_gather[wtype][v4]) {
        agx_compile_opts opts;
        opts.is_hot_kernel     = true;
        opts.strict_zero_spill = true;
        opts.defines.push_back(std::string("BIAS_WTYPE=") + std::to_string(wtype));
        opts.defines.push_back(std::string("VEC4_F16=") + std::to_string(v4));
        char name[64];
        std::snprintf(name, sizeof(name), "agx_ge_rel_bias_gather_w43_wt%u_v%u", wtype, v4);
        st->k_rel_bias_gather[wtype][v4] = agx_compiler_compile_glsl(ctx->compiler, name, k_glsl_rel_bias_gather, opts);
    }
    return st->k_rel_bias_gather[wtype][v4];
}

agx_inkling2_engine * agx_graph_exec_get_inkling2(agx_backend_context * ctx) {
    auto * st = get_exec_state(ctx);
    if (!st) return nullptr;
    if (!st->inkling2) {
        agx_inkling2_hparams hp;
        agx_inkling2_fill_default_hparams(&hp);
        st->inkling2 = agx_inkling2_engine_create(ctx, hp, 8u);
    }
    return st->inkling2;
}

void agx_graph_exec_get_stats(const agx_backend_context * ctx, agx_graph_exec_stats * out) {
    if (!out) return;
    if (!ctx || !ctx->graph_exec_state) {
        std::memset(out, 0, sizeof(*out));
        return;
    }
    *out = static_cast<const agx_graph_exec_state *>(ctx->graph_exec_state)->stats;
}

void agx_graph_exec_reset_stats(agx_backend_context * ctx) {
    if (ctx && ctx->graph_exec_state) {
        static_cast<agx_graph_exec_state *>(ctx->graph_exec_state)->stats = {};
    }
}

// ============================================================================
// Helper Utilities for TLA+-Verified Hazard Tracking & Type Mapping
// ============================================================================

static bool is_view_only_op(enum ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool cpy_type_code(enum ggml_type t, uint32_t * out) {
    switch (t) {
        case GGML_TYPE_F32:  *out = 0u; return true;
        case GGML_TYPE_F16:  *out = 1u; return true;
        case GGML_TYPE_BF16: *out = 2u; return true;
        case GGML_TYPE_I32:  *out = 3u; return true;
        default: return false;
    }
}

static size_t tensor_byte_span(const struct ggml_tensor * x) {
    size_t span = ggml_nbytes(x);
    if (x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0 && x->ne[3] > 0) {
        const size_t blk = ggml_blck_size(x->type);
        const size_t n0_blks = ((size_t) x->ne[0] + blk - 1u) / blk;
        const size_t last =
            (n0_blks > 0 ? (n0_blks - 1u) : 0u) * x->nb[0] +
            (size_t) (x->ne[1] - 1) * x->nb[1] +
            (size_t) (x->ne[2] - 1) * x->nb[2] +
            (size_t) (x->ne[3] - 1) * x->nb[3] +
            ggml_type_size(x->type);
        if (last > span) span = last;
    }
    return span ? span : 4u;
}

static agx_va_range tensor_va_range(const struct ggml_tensor * t) {
    if (!t || ggml_nelements(t) == 0) return { 0, 0 };
    uint64_t va = agx_tensor_gpu_va(t);
    if (!va) return { 0, 0 };
    return { va, va + tensor_byte_span(t) };
}

static uint32_t agx_w44_pp_fuse_mask() {
    static const uint32_t mask = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W44_PP_FUSE");
        if (!env || !env[0]) return 0x1u;
        return (uint32_t) std::strtoul(env, nullptr, 0);
    }();
    return mask;
}

// Provably byte-disjoint check for strided 4D recurrent-state SET_ROWS views
// (e.g. K_cell_sr vs V_cell_sr on Full layers when cparams.n_rs_seq > 0):
// Both views have shape [n_cols, K, channels, n_seqs] with nb[3] == row_size,
// nb[1] % row_size == 0, and inner (dim0 + dim2) spans lying in disjoint
// [off, off + span) intervals modulo row_size.
static bool tensors_strided_disjoint(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b || a == b) return false;
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) return false;
    const uint64_t va_a = agx_tensor_gpu_va(a);
    const uint64_t va_b = agx_tensor_gpu_va(b);
    if (va_a == 0ull || va_b == 0ull) return false;

    const size_t P = a->nb[3];
    if (P == 0u || b->nb[3] != P) return false;
    if (a->nb[1] == 0u || b->nb[1] == 0u) return false;
    if ((a->nb[1] % P) != 0u || (b->nb[1] % P) != 0u) return false;
    if (a->ne[0] <= 0 || a->ne[2] <= 0 || b->ne[0] <= 0 || b->ne[2] <= 0) return false;

    const size_t span_a = (size_t) (a->ne[0] - 1) * a->nb[0] + sizeof(float)
                        + (size_t) (a->ne[2] - 1) * a->nb[2];
    const size_t span_b = (size_t) (b->ne[0] - 1) * b->nb[0] + sizeof(float)
                        + (size_t) (b->ne[2] - 1) * b->nb[2];
    if (span_a == 0u || span_b == 0u || span_a > P || span_b > P) return false;

    const uint64_t delta = (va_b >= va_a)
        ? ((va_b - va_a) % (uint64_t) P)
        : (((uint64_t) P - ((va_a - va_b) % (uint64_t) P)) % (uint64_t) P);
    return ((uint64_t) span_a <= delta) && (delta + (uint64_t) span_b <= (uint64_t) P);
}

static bool ranges_overlap(const std::vector<agx_va_range> & dirty, agx_va_range q) {
    if (q.beg == q.end) return false;
    for (const auto & r : dirty) {
        if (q.beg < r.end && r.beg < q.end) return true;
    }
    return false;
}

static uint32_t map_unary_op_code(enum ggml_unary_op u) {
    switch (u) {
        case GGML_UNARY_OP_ABS:         return 10u;
        case GGML_UNARY_OP_SGN:         return 11u;
        case GGML_UNARY_OP_NEG:         return 12u;
        case GGML_UNARY_OP_STEP:        return 13u;
        case GGML_UNARY_OP_TANH:        return 14u;
        case GGML_UNARY_OP_ELU:         return 15u;
        case GGML_UNARY_OP_RELU:        return 16u;
        case GGML_UNARY_OP_SIGMOID:     return 17u;
        case GGML_UNARY_OP_GELU:        return 18u;
        case GGML_UNARY_OP_GELU_QUICK:  return 19u;
        case GGML_UNARY_OP_SILU:        return 20u;
        case GGML_UNARY_OP_EXP:         return 21u;
        case GGML_UNARY_OP_EXPM1:       return 22u;
        case GGML_UNARY_OP_SOFTPLUS:    return 23u;
        case GGML_UNARY_OP_GELU_ERF:    return 24u;
        case GGML_UNARY_OP_FLOOR:       return 25u;
        case GGML_UNARY_OP_CEIL:        return 26u;
        case GGML_UNARY_OP_ROUND:       return 27u;
        case GGML_UNARY_OP_TRUNC:       return 28u;
        case GGML_UNARY_OP_HARDSWISH:   return 29u;
        case GGML_UNARY_OP_HARDSIGMOID: return 30u;
        default:                        return 0xFFFFFFFFu;
    }
}

// ============================================================================
// Cross-Module Entrypoints (`agx-common.h` extern "C")
// ============================================================================

extern "C" {

bool agx_supports_op(const agx_drm_device * dev, const struct ggml_tensor * op) {
    (void) dev;
    if (!op) return false;

    const struct ggml_tensor * s0 = op->src[0];
    const struct ggml_tensor * s1 = op->src[1];
    uint32_t tc0 = 0, tc1 = 0;

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;

        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_CUMSUM:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   s0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);

        case GGML_OP_FILL:
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;

        case GGML_OP_ARGMAX:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   s0->nb[0] == sizeof(float) && op->nb[0] == sizeof(int32_t);

        case GGML_OP_UNARY:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   map_unary_op_code(ggml_get_unary_op(op)) != 0xFFFFFFFFu;

        case GGML_OP_GLU: {
            const enum ggml_glu_op gop = ggml_get_glu_op(op);
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   (!s1 || (s1->type == GGML_TYPE_F32 && ggml_is_contiguous(s1))) &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op) &&
                   (gop == GGML_GLU_OP_REGLU || gop == GGML_GLU_OP_GEGLU ||
                    gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_SWIGLU_OAI ||
                    gop == GGML_GLU_OP_SWIGLU_CLAMP);
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return s0 && cpy_type_code(s0->type, &tc0) && cpy_type_code(op->type, &tc1);

        case GGML_OP_REPEAT:
            return s0 && (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_I32) &&
                   op->type == s0->type && ggml_is_contiguous(op);

        case GGML_OP_PAD:
            return s0 && (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_I32) &&
                   op->type == s0->type && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 8) == 0; // non-circular pad

        case GGML_OP_CONCAT:
            return s0 && s1 && (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_I32) &&
                   s1->type == s0->type && op->type == s0->type && ggml_is_contiguous(op);

        case GGML_OP_SOFT_MAX:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op) &&
                   (!s1 || ((s1->type == GGML_TYPE_F16 || s1->type == GGML_TYPE_F32) && ggml_is_contiguous(s1))) &&
                   (!op->src[2] || (op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2])));

        case GGML_OP_GET_ROWS:
            return s0 && s1 && s1->type == GGML_TYPE_I32 &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_I32 && s0->type == GGML_TYPE_I32)) &&
                   (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16 ||
                    s0->type == GGML_TYPE_BF16 || s0->type == GGML_TYPE_Q8_0 ||
                    s0->type == GGML_TYPE_Q4_0 || s0->type == GGML_TYPE_Q4_K ||
                    s0->type == GGML_TYPE_I32) &&
                   !(agx_tensor_is_repacked(s0) && (s0->type == GGML_TYPE_Q4_0 || s0->type == GGML_TYPE_Q4_K)) &&
                   s0->nb[0] == ggml_type_size(s0->type) && op->nb[0] == ggml_type_size(op->type);

        case GGML_OP_SET_ROWS:
            return s0 && s1 && s0->type == GGML_TYPE_F32 &&
                   (s1->type == GGML_TYPE_I64 || s1->type == GGML_TYPE_I32) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 ||
                    (op->type == GGML_TYPE_Q8_0 && (s0->ne[0] % 32) == 0)) &&
                   s0->nb[0] == sizeof(float) && op->nb[0] == ggml_type_size(op->type);

        case GGML_OP_ADD_ID:
            return s0 && s1 && op->src[2] && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                   s0->nb[0] == sizeof(float) && s1->nb[0] == sizeof(float) &&
                   op->src[2]->nb[0] == sizeof(int32_t) && op->nb[0] == sizeof(float) && op->ne[3] == 1;

        case GGML_OP_SSM_CONV:
            return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) &&
                   ggml_is_contiguous(op) && s0->ne[3] == 1 && op->ne[3] == 1;

        case GGML_OP_ROPE: {
            float ext_factor = 0.0f;
            std::memcpy(&ext_factor, (const char *) op->op_params + 28, sizeof(float));
            const int n_dims = ggml_get_op_params_i32(op, 1);
            const int mode   = ggml_get_op_params_i32(op, 2);
            const int n_offs = ggml_get_op_params_i32(op, 15);
            const bool mode_ok = ((mode & ~(2 | 8 | 32)) == 0) ||
                                 (mode == GGML_ROPE_TYPE_VISION && n_offs == 0 && s0 && n_dims == s0->ne[0] / 2);
            return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_F32 && s0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_is_contiguous(s1) &&
                   (!op->src[2] || (op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]))) &&
                   mode_ok && ext_factor == 0.0f &&
                   n_offs >= 0 && (n_offs & 1) == 0 &&
                   n_dims > 0 && n_offs + n_dims <= s0->ne[0] && (n_dims & 1) == 0;
        }

        case GGML_OP_IM2COL:
            return s0 && s1 &&
                   (s1->type == GGML_TYPE_F32 || s1->type == GGML_TYPE_F16) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   !(s1->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32) &&
                   s1->nb[0] == ggml_type_size(s1->type) && ggml_is_contiguous(op);

        case GGML_OP_UPSCALE: {
            const int32_t mf   = ggml_get_op_params_i32(op, 0);
            const int32_t mode = mf & 0xFF;
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   (s0->nb[0] % sizeof(float)) == 0 && (s0->nb[1] % sizeof(float)) == 0 &&
                   (s0->nb[2] % sizeof(float)) == 0 && (s0->nb[3] % sizeof(float)) == 0 &&
                   (op->nb[0] % sizeof(float)) == 0 && (op->nb[1] % sizeof(float)) == 0 &&
                   (op->nb[2] % sizeof(float)) == 0 && (op->nb[3] % sizeof(float)) == 0 &&
                   (mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR || mode == GGML_SCALE_MODE_BICUBIC);
        }

        case GGML_OP_ARGSORT:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op) &&
                   s0->ne[0] <= 262144 && op->ne[0] <= 256;

        case GGML_OP_TOP_K:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op) &&
                   s0->ne[0] <= 262144 && op->ne[0] <= 4096;

        case GGML_OP_DSV4_HC_PRE:
            return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 && s0->ne[1] == 4 && s0->ne[3] == 1 && op->ne[3] == 1;

        case GGML_OP_DSV4_HC_POST:
            return s0 && s1 && op->src[2] &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   (!op->src[3] || op->src[3]->type == GGML_TYPE_F32) &&
                   op->type == GGML_TYPE_F32 && s1->ne[1] == 4 && op->ne[3] == 1;

        case GGML_OP_GATED_DELTA_NET: {
            const struct ggml_tensor * s2 = op->src[2];
            const struct ggml_tensor * s3 = op->src[3];
            const struct ggml_tensor * s4 = op->src[4];
            const struct ggml_tensor * s5 = op->src[5];
            if (!s0 || !s1 || !s2 || !s3 || !s4 || !s5) return false;
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || s2->type != GGML_TYPE_F32 ||
                s3->type != GGML_TYPE_F32 || s4->type != GGML_TYPE_F32 || s5->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) return false;
            const int64_t sv = s2->ne[0];
            if (sv != 32 && sv != 64 && sv != 128) return false;
            if (s0->ne[0] != sv || s1->ne[0] != sv || (s3->ne[0] != 1 && s3->ne[0] != sv)) return false;
            if (op->src[6]) {
                if (!op->src[7] || !op->src[8] || !op->src[9]) return false;
                if (op->src[6]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_F32 ||
                    op->src[8]->type != GGML_TYPE_F32 || op->src[9]->type != GGML_TYPE_I32) return false;
            }
            return true;
        }

        case GGML_OP_LIGHTNING_INDEXER: {
            const struct ggml_tensor * s2 = op->src[2];
            const struct ggml_tensor * s3 = op->src[3];
            if (!s0 || !s1 || !s2 || !s3) return false;
            if (s0->type != GGML_TYPE_F32 || s0->ne[0] != 128 || s2->type != GGML_TYPE_F32 ||
                s3->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32) return false;
            return s1->type == GGML_TYPE_F32 || s1->type == GGML_TYPE_F16 ||
                   s1->type == GGML_TYPE_BF16 || s1->type == GGML_TYPE_Q8_0;
        }

        case GGML_OP_TOP_K_MASK:
            return s0 && s1 &&
                   (s0->type == GGML_TYPE_F16 || s0->type == GGML_TYPE_F32) &&
                   op->type == s0->type && s1->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(s1) &&
                   s0->nb[0] == ggml_type_size(s0->type) && op->nb[0] == ggml_type_size(op->type) &&
                   (!op->src[2] || (op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]))) &&
                   (!op->src[3] || (op->src[3]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[3]))) &&
                   (!op->src[4] || (op->src[4]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[4])));

        case GGML_OP_MUL_MAT:
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                s1 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(s1) && (s1->ne[0] == 64 || s1->ne[0] == 128)) {
                return true;
            }
            return agx_gemm_supports_mul_mat(op);

        case GGML_OP_MUL_MAT_ID:
            return agx_moe_supports_mul_mat_id(op);

        case GGML_OP_FLASH_ATTN_EXT:
            return agx_kv_hybrid_supports_ggml_flash_attn(op);

        default:
            return false;
    }
}

void agx_graph_optimize(agx_backend_context *                       ctx,
                        struct ggml_cgraph *                        cgraph,
                        struct ggml_backend_graph_optimize_params * params) {
    (void) params;
    if (!ctx || !ctx->drm || !ctx->compiler || !cgraph || cgraph->n_nodes < 16) {
        return;
    }

    auto * st_fast = static_cast<agx_graph_exec_state *>(ctx->graph_exec_state);
    if (st_fast && st_fast->precompiled_llm) {
        if (cgraph->n_nodes < 256) {
            return;
        }
        // Wave 42: Fast O(1)-amortized check — if precompiled and peak scratch BOs are
        // already sized for >= this graph's batch size, skip redundant per-rebuild scans.
        if (st_fast->fa_bounds_bo && st_fast->opt_max_tokens > 0) {
            int64_t cur_max_tok = 0;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const struct ggml_tensor * nd = cgraph->nodes[i];
                if (nd && (nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_FLASH_ATTN_EXT)) {
                    const int64_t t = (nd->op == GGML_OP_MUL_MAT && nd->src[1]) ? nd->src[1]->ne[1]
                                    : (nd->src[0] ? nd->src[0]->ne[1] : 0);
                    if (t > cur_max_tok) {
                        cur_max_tok = t;
                        if (cur_max_tok > st_fast->opt_max_tokens) {
                            break;
                        }
                    }
                }
            }
            if (cur_max_tok <= st_fast->opt_max_tokens) {
                return;
            }
        }
    }

    // Wave 11: Detect Inkling-2 target and DSpark draft/inject graphs even when n_nodes < 256
    // (e.g. 3-layer DSpark draft context has ~90-150 nodes during graph_reserve()), so BOTH
    // ctx_tgt and ctx_dft precompile Inkling-2 + W4/DSpark shaders at load time with ZERO
    // cold-compile tax during the first timed prompt (eliminating Novel 1k cli -270 t/s tax!).
    bool has_inkling2 = false;
    bool has_dspark   = false;
    if (!st_fast || !st_fast->precompiled_llm) {
        auto check_arch_name = [&](const struct ggml_tensor * t) {
            if (!t || !t->name[0]) return;
            const char * nm = t->name;
            if (std::strcmp(nm, "output_res_query.weight") == 0 ||
                std::strcmp(nm, "blk.0.attn_res_query.weight") == 0 ||
                std::strcmp(nm, "blk.0.attn_rel_bias.weight") == 0) {
                has_inkling2 = true;
            } else if (std::strcmp(nm, "markov_w1.weight") == 0 ||
                       std::strcmp(nm, "markov_w2.weight") == 0 ||
                       std::strcmp(nm, "markov_ctx_mix.weight") == 0 ||
                       std::strcmp(nm, "blk.0.ctx_mix.weight") == 0 ||
                       std::strcmp(nm, "blk.0.attn_k_ctx.weight") == 0 ||
                       std::strcmp(nm, "mask_embd.weight") == 0 ||
                       std::strcmp(nm, "dspark_mask_embd.weight") == 0) {
                has_dspark = true;
            }
        };
        for (int i = 0; i < cgraph->n_leafs && (!has_inkling2 || !has_dspark); ++i) {
            check_arch_name(cgraph->leafs[i]);
        }
        for (int i = 0; i < cgraph->n_nodes && (!has_inkling2 || !has_dspark); ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (!nd) continue;
            check_arch_name(nd);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nd->src[s]) check_arch_name(nd->src[s]);
            }
        }
    }

    if (cgraph->n_nodes < 256 && !has_dspark && !has_inkling2) {
        return;
    }

    auto * st = get_exec_state(ctx);
    if (!st) {
        return;
    }

    // 1. Pre-compile ALL hot prefill/decode shaders ONCE during llama_context::graph_reserve()
    //    so the first timed prompt (e.g. Code 1k / Novel 1k cli) pays ZERO cold compile tax!
    if (!st->precompiled_llm) {
        st->precompiled_llm = true;
        agx_gemm_precompile_all(ctx);

        bool has_moe = false;
        struct fa_dt_key {
            uint32_t     head_dim;
            agx_kv_dtype k_dt;
            agx_kv_dtype v_dt;
        };
        fa_dt_key fa_keys[4] = {};
        int       n_fa_keys  = 0;

        auto map_kv_dt = [](enum ggml_type t, agx_kv_dtype * out) -> bool {
            switch (t) {
                case GGML_TYPE_F8_E4M3: *out = AGX_KV_F8_E4M3;   return true;
                case GGML_TYPE_F16:     *out = AGX_KV_F16;       return true;
                case GGML_TYPE_F32:     *out = AGX_KV_F32;       return true;
                case GGML_TYPE_Q8_0:    *out = AGX_KV_Q8_0_GGML; return true;
                default:                return false;
            }
        };

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (!nd) continue;
            if (nd->op == GGML_OP_MUL_MAT_ID) {
                has_moe = true;
            } else if (nd->op == GGML_OP_FLASH_ATTN_EXT && nd->src[0] && nd->src[1] && nd->src[2]) {
                const uint32_t d = static_cast<uint32_t>(nd->src[0]->ne[0]);
                agx_kv_dtype k_dt, v_dt;
                if ((d == 64u || d == 128u) &&
                    map_kv_dt(nd->src[1]->type, &k_dt) &&
                    map_kv_dt(nd->src[2]->type, &v_dt)) {
                    bool seen = false;
                    for (int k = 0; k < n_fa_keys; ++k) {
                        if (fa_keys[k].head_dim == d && fa_keys[k].k_dt == k_dt && fa_keys[k].v_dt == v_dt) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen && n_fa_keys < 4) {
                        fa_keys[n_fa_keys++] = { d, k_dt, v_dt };
                    }
                }
            }
        }

        if (has_moe) {
            if (!ctx->moe_state) {
                ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
            }
            if (ctx->moe_state) {
                agx_moe_precompile_inkling2(static_cast<agx_moe_runner *>(ctx->moe_state));
            }
        }

        if (n_fa_keys > 0) {
            if (!ctx->kv_hybrid_state) {
                agx_kv_hybrid_config kcfg;
                kcfg.n_slots = 48;
                kcfg.max_full_tokens = 4096;
                ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
            }
            if (ctx->kv_hybrid_state) {
                auto * pool = static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state);
                for (int k = 0; k < n_fa_keys; ++k) {
                    agx_kv_hybrid_precompile_ext_dtype(pool, fa_keys[k].head_dim, fa_keys[k].k_dt, fa_keys[k].v_dt);
                }
            }
        }

        if (has_inkling2 || has_dspark) {
            agx_inkling2_engine * eng = agx_graph_exec_get_inkling2(ctx);
            if (eng) {
                agx_inkling2_precompile_w4(eng);
            }
        }
    }

    if (cgraph->n_nodes < 256) {
        return;
    }

    // 2. Pre-size scratch BOs (fa_bounds_bo, redirect_tmp_bo, ctrl_pipe_bo) to the reserved
    //    n_ubatch peak graph so Code 1k..32k pay ZERO BO free/alloc/VM-bind stalls!
    constexpr size_t k_fa_bounds_pool_B = 131072u;
    if (!st->fa_bounds_bo || st->fa_bounds_cap_B < k_fa_bounds_pool_B) {
        agx_wait_and_free_bo(ctx, st->fa_bounds_bo);
        st->fa_bounds_bo = agx_bo_alloc(ctx->drm, k_fa_bounds_pool_B,
                                        AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "ge-fa-bounds");
        st->fa_bounds_cap_B = st->fa_bounds_bo ? k_fa_bounds_pool_B : 0u;
    }

    const bool no_fusion = (std::getenv("GGML_AGX_NO_FUSION") != nullptr &&
                            std::atoi(std::getenv("GGML_AGX_NO_FUSION")) != 0);

    if (!no_fusion) {
        size_t max_redir_elem_B = 0u;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (nd && nd->type == GGML_TYPE_F32 && nd->ne[0] > 0 && nd->ne[0] <= 8192 &&
                (nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_MUL_MAT_ID ||
                 nd->op == GGML_OP_ADD || nd->op == GGML_OP_MUL)) {
                const size_t nb = ggml_nbytes(nd);
                if (nb <= 32u * 1024u * 1024u && nb > max_redir_elem_B) {
                    max_redir_elem_B = nb;
                }
            }
        }
        if (max_redir_elem_B > 0u) {
            const size_t cand_slot_B  = agx_align_up(max_redir_elem_B, AGX_PAGE_SIZE);
            const size_t total_need_B = cand_slot_B * 4u;
            if (!st->redirect_tmp_bo || st->redirect_tmp_cap_B < total_need_B) {
                agx_wait_and_free_bo(ctx, st->redirect_tmp_bo);
                const uint32_t rflags = (total_need_B <= 32u * 1024u * 1024u)
                    ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
                    : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
                st->redirect_tmp_bo    = agx_bo_alloc(ctx->drm, total_need_B, rflags, "ge-redir-tmp");
                st->redirect_tmp_cap_B = st->redirect_tmp_bo ? total_need_B : 0u;
            }
        }
    }

    if (!no_fusion) {
        std::vector<const struct ggml_tensor *> exec_nd;
        exec_nd.reserve((size_t) cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (nd && !is_view_only_op(nd->op)) {
                exec_nd.push_back(nd);
            }
        }
        constexpr int64_t k_ctrl_fused_min_m = 768;
        size_t n_ctrl_cand = 0u;
        size_t m1 = 0u, m2 = 0u, m3 = 0u, m7 = 0u;
        bool any_ctrl_fused = false;
        bool all_ctrl_fused = true;
        for (size_t e = 0; e + 10u < exec_nd.size(); ++e) {
            const struct ggml_tensor * nd = exec_nd[e];
            if (nd->op != GGML_OP_CONCAT || nd->ne[1] != 2 || nd->ne[3] != 1) continue;
            const struct ggml_tensor * c1 = exec_nd[e + 1u];
            const struct ggml_tensor * c2 = exec_nd[e + 2u];
            const struct ggml_tensor * c3 = exec_nd[e + 3u];
            const struct ggml_tensor * c7 = exec_nd[e + 7u];
            if (c1->op == GGML_OP_RMS_NORM && c2->op == GGML_OP_MUL_MAT &&
                c3->op == GGML_OP_MUL_MAT && c7->op == GGML_OP_MUL_MAT) {
                n_ctrl_cand++;
                m1 = std::max(m1, ggml_nbytes(c1));
                m2 = std::max(m2, ggml_nbytes(c2));
                m3 = std::max(m3, ggml_nbytes(c3));
                m7 = std::max(m7, ggml_nbytes(c7));
                const struct ggml_tensor * wd = c2->src[0];
                const struct ggml_tensor * wf = c3->src[0];
                const struct ggml_tensor * wg = c7->src[0];
                const int64_t D = nd->ne[0], M = nd->ne[2], R = wd ? wd->ne[1] : 0;
                const bool fused_ok = (M >= k_ctrl_fused_min_m && D > 0 && D <= 3840 && (D & 7) == 0 &&
                    R >= 8 && R <= 64 && (R & 7) == 0 && wd && wf && wg &&
                    wd->type == GGML_TYPE_F32 && wf->type == GGML_TYPE_F32 && wg->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(wd) && ggml_is_contiguous(wf) && ggml_is_contiguous(wg) &&
                    wd->ne[0] == 2 * D && wd->ne[2] == 1 && wd->ne[3] == 1 &&
                    wf->ne[0] == R && wf->ne[1] == D && wf->ne[2] == 1 && wf->ne[3] == 1 &&
                    wg->ne[0] == R && wg->ne[1] == D && wg->ne[2] == 1 && wg->ne[3] == 1);
                if (fused_ok) any_ctrl_fused = true;
                else          all_ctrl_fused = false;
            }
        }
        if (n_ctrl_cand >= 2u && m2 > 0u && any_ctrl_fused) {
            const size_t gate_total_B = agx_align_up(m2, AGX_PAGE_SIZE) * 3u;
            if (gate_total_B <= 32u * 1024u * 1024u && (!st->ctrl_gate_bo || st->ctrl_gate_cap_B < gate_total_B)) {
                agx_wait_and_free_bo(ctx, st->ctrl_gate_bo);
                st->ctrl_gate_bo    = agx_bo_alloc(ctx->drm, gate_total_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "ge-ctrl-gate");
                st->ctrl_gate_cap_B = st->ctrl_gate_bo ? gate_total_B : 0u;
            }
        }
        if (n_ctrl_cand >= 2u && !all_ctrl_fused && m1 > 0u && m2 > 0u && m3 > 0u && m7 > 0u) {
            const size_t bank_B  = agx_align_up(m1, AGX_PAGE_SIZE) + agx_align_up(m2, AGX_PAGE_SIZE)
                                 + agx_align_up(m3, AGX_PAGE_SIZE) + agx_align_up(m7, AGX_PAGE_SIZE);
            const size_t total_B = bank_B * 3u;
            if (total_B <= 384u * 1024u * 1024u && (!st->ctrl_pipe_bo || st->ctrl_pipe_cap_B < total_B)) {
                agx_wait_and_free_bo(ctx, st->ctrl_pipe_bo);
                const uint32_t cflags = (total_B <= 32u * 1024u * 1024u)
                    ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
                    : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
                st->ctrl_pipe_bo    = agx_bo_alloc(ctx->drm, total_B, cflags, "ge-ctrl-pipe");
                st->ctrl_pipe_cap_B = st->ctrl_pipe_bo ? total_B : 0u;
            }
        }
    }

    // Record the max token count this graph was pre-sized for
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (nd && (nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_FLASH_ATTN_EXT)) {
            const int64_t t = (nd->op == GGML_OP_MUL_MAT && nd->src[1]) ? nd->src[1]->ne[1]
                            : (nd->src[0] ? nd->src[0]->ne[1] : 0);
            if (t > st->opt_max_tokens) {
                st->opt_max_tokens = t;
            }
        }
    }
}

void agx_graph_exec_cleanup(agx_backend_context * ctx) {
    if (!ctx) return;
    if (ctx->graph_exec_state) {
        auto * st = static_cast<agx_graph_exec_state *>(ctx->graph_exec_state);
        if (st->inkling2) {
            agx_inkling2_engine_destroy(st->inkling2);
            st->inkling2 = nullptr;
        }
        if (st->alias_tmp_bo) {
            agx_bo_free(ctx->drm, st->alias_tmp_bo);
            st->alias_tmp_bo = nullptr;
            st->alias_tmp_cap_B = 0;
        }
        if (st->fa_bounds_bo) {
            agx_bo_free(ctx->drm, st->fa_bounds_bo);
            st->fa_bounds_bo = nullptr;
            st->fa_bounds_cap_B = 0;
        }
        if (st->redirect_tmp_bo) {
            agx_bo_free(ctx->drm, st->redirect_tmp_bo);
            st->redirect_tmp_bo = nullptr;
            st->redirect_tmp_cap_B = 0;
        }
        if (st->ctrl_pipe_bo) {
            agx_bo_free(ctx->drm, st->ctrl_pipe_bo);
            st->ctrl_pipe_bo = nullptr;
            st->ctrl_pipe_cap_B = 0;
        }
        if (st->ctrl_gate_bo) {
            agx_bo_free(ctx->drm, st->ctrl_gate_bo);
            st->ctrl_gate_bo = nullptr;
            st->ctrl_gate_cap_B = 0;
        }
        if (st->rtr_cnt_bo) {
            agx_bo_free(ctx->drm, st->rtr_cnt_bo);
            st->rtr_cnt_bo = nullptr;
        }
        if (st->rtr_io_bo) {
            agx_bo_free(ctx->drm, st->rtr_io_bo);
            st->rtr_io_bo = nullptr;
        }
        if (st->topk_par_bo) {
            agx_bo_free(ctx->drm, st->topk_par_bo);
            st->topk_par_bo = nullptr;
        }
        if (st->gdn_wy_ws_bo) {
            agx_bo_free(ctx->drm, st->gdn_wy_ws_bo);
            st->gdn_wy_ws_bo = nullptr;
            st->gdn_wy_ws_cap_B = 0;
        }
        if (st->qsa_idx_bo) {
            agx_bo_free(ctx->drm, st->qsa_idx_bo);
            st->qsa_idx_bo = nullptr;
            st->qsa_idx_cap_B = 0;
        }
        st->pp_ping_pong.destroy(ctx->drm);
        delete st;
        ctx->graph_exec_state = nullptr;
    }
    if (ctx->kv_hybrid_state) {
        agx_kv_hybrid_destroy(static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state));
        ctx->kv_hybrid_state = nullptr;
    }
    if (ctx->moe_state) {
        agx_moe_destroy(static_cast<agx_moe_runner *>(ctx->moe_state));
        ctx->moe_state = nullptr;
    }
    if (ctx->gemm_state) {
        agx_gemm_cleanup(ctx);
    }
}

// ============================================================================
// Single-CDM-Stream Generic + DAG-Fused + Wave-Scheduled ggml_cgraph Execution
// ============================================================================

struct agx_interval_lvl {
    uint64_t beg;
    uint64_t end;
    uint32_t lvl;
};

static void insert_interval_lvl(std::vector<agx_interval_lvl> & vec, agx_va_range q, uint32_t lv) {
    if (q.beg >= q.end) return;
    size_t i = 0;
    while (i < vec.size()) {
        auto & e = vec[i];
        if (e.beg == q.beg && e.end == q.end) {
            if (lv > e.lvl) e.lvl = lv;
            return;
        }
        if (e.beg <= q.beg && q.end <= e.end && e.lvl >= lv) {
            return; // already dominated
        }
        if (q.beg <= e.beg && e.end <= q.end && e.lvl <= lv) {
            vec[i] = vec.back();
            vec.pop_back();
            continue;
        }
        ++i;
    }
    vec.push_back({ q.beg, q.end, lv });
}

static uint32_t query_interval_max_lvl(const std::vector<agx_interval_lvl> & vec, agx_va_range q, bool * found) {
    uint32_t mx = 0u;
    bool hit = false;
    if (q.beg >= q.end) {
        *found = false;
        return 0u;
    }
    for (const auto & e : vec) {
        if (q.beg < e.end && e.beg < q.end) {
            if (!hit || e.lvl > mx) mx = e.lvl;
            hit = true;
        }
    }
    *found = hit;
    return mx;
}

static void prune_contained_intervals(std::vector<agx_interval_lvl> & vec, agx_va_range w, uint32_t lv) {
    size_t i = 0;
    while (i < vec.size()) {
        const auto & e = vec[i];
        if (w.beg <= e.beg && e.end <= w.end && e.lvl <= lv) {
            vec[i] = vec.back();
            vec.pop_back();
            continue;
        }
        ++i;
    }
}

static bool can_gemm_redirect(const struct ggml_tensor * dst) {
    return dst && dst->op == GGML_OP_MUL_MAT &&
           (dst->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
           ggml_get_op_params_i32(dst, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
           agx_gemm_supports_mul_mat(dst);
}

static bool dispatch_gemm_to_va(agx_backend_context *      ctx,
                                agx_cdm_stream *           stream,
                                const struct ggml_tensor * dst,
                                uint64_t                   out_va_override,
                                uint64_t                   x_va_override,
                                agx_barrier_mode           post_barrier) {
    if (!can_gemm_redirect(dst) || (out_va_override == 0ull && x_va_override == 0ull)) {
        return false;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    agx_weight_layout layout;
    if (!agx_gemm_infer_weight_layout(src0, &layout)) {
        return false;
    }
    const uint64_t w_va   = agx_tensor_gpu_va(src0);
    const uint64_t x_va   = (x_va_override   != 0ull) ? x_va_override   : agx_tensor_gpu_va(src1);
    const uint64_t out_va = (out_va_override != 0ull) ? out_va_override : agx_tensor_gpu_va(dst);
    if (w_va == 0ull || x_va == 0ull || out_va == 0ull) {
        return false;
    }
    const int64_t K    = src0->ne[0];
    const int64_t N    = src0->ne[1];
    const int64_t M    = src1->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t r2   = ne12 / ne02;
    const int64_t r3   = ne13 / ne03;

    uint64_t w_nb2 = 0ull, w_nb3 = 0ull;
    if (agx_weight_layout_is_repacked(layout)) {
        w_nb2 = static_cast<uint64_t>(agx_repack_slice_stride(src0->type, K, N));
        w_nb3 = w_nb2 * static_cast<uint64_t>(ne02);
    } else {
        w_nb2 = static_cast<uint64_t>(src0->nb[2]);
        w_nb3 = static_cast<uint64_t>(src0->nb[3]);
    }
    const enum ggml_prec p_src0 = ggml_prec_get_src(dst, 0);
    const enum ggml_prec p_src1 = ggml_prec_get_src(dst, 1);

    agx_gemm_desc desc{};
    desc.M              = static_cast<uint32_t>(M);
    desc.N              = static_cast<uint32_t>(N);
    desc.K              = static_cast<uint32_t>(K);
    desc.x_stride_elems = static_cast<uint32_t>(src1->nb[1] / sizeof(float));
    desc.y_stride_elems = static_cast<uint32_t>(dst->nb[1] / sizeof(float));
    desc.w_slice_bytes  = static_cast<uint32_t>(w_nb2);
    desc.x_slice_elems  = static_cast<uint32_t>(src1->nb[2] / sizeof(float));
    desc.y_slice_elems  = static_cast<uint32_t>(dst->nb[2] / sizeof(float));
    desc.batch_count    = static_cast<uint32_t>(ne12);
    desc.w_bcast_div    = static_cast<uint32_t>(r2);
    desc.layout         = layout;
    desc.prec_f32       = (p_src1 == GGML_PREC_F32 || p_src1 == GGML_PREC_BF16 ||
                           p_src0 == GGML_PREC_F32 || p_src0 == GGML_PREC_BF16 ||
                           src0->type == GGML_TYPE_F32);
    if (ne13 == 1) {
        desc.w_va         = w_va;
        desc.x_va         = x_va;
        desc.y_va         = out_va;
        desc.post_barrier = post_barrier;
        return agx_gemm_dispatch(ctx, stream, desc);
    }
    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        const int64_t w_i3 = i3 / r3;
        desc.w_va         = w_va + static_cast<uint64_t>(w_i3) * w_nb3;
        desc.x_va         = x_va + static_cast<uint64_t>(i3)   * static_cast<uint64_t>(src1->nb[3]);
        desc.y_va         = out_va + static_cast<uint64_t>(i3) * static_cast<uint64_t>(dst->nb[3]);
        desc.post_barrier = (i3 + 1 == ne13) ? post_barrier : AGX_BARRIER_NONE;
        if (!agx_gemm_dispatch(ctx, stream, desc)) {
            return false;
        }
    }
    return true;
}

enum ggml_status agx_graph_compute(agx_backend_context * ctx, struct ggml_cgraph * cgraph) {
    if (!ctx || !ctx->drm || !ctx->stream || !cgraph) {
        return GGML_STATUS_FAILED;
    }
    if (cgraph->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }
    if (agx_drm_vm_error(ctx->drm) != 0) {
        return GGML_STATUS_FAILED;
    }

    auto * st = get_exec_state(ctx);
    if (!st || !st->initialized) {
        AGX_LOG_ERROR("agx_graph_compute: failed to initialize generic compute kernels");
        return GGML_STATUS_FAILED;
    }

    const auto t_enc_beg = std::chrono::steady_clock::now();

    agx_cdm_stream * stream = ctx->stream;
    agx_cdm_stream_reset(stream);

    agx_cdm_stats cdm_before{};
    agx_cdm_get_stats(stream, &cdm_before);

    const bool force_barrier = (std::getenv("GGML_AGX_FORCE_BARRIER") != nullptr &&
                                std::getenv("GGML_AGX_FORCE_BARRIER")[0] == '1');
    const bool no_fusion     = (std::getenv("GGML_AGX_NO_FUSION") != nullptr &&
                                std::getenv("GGML_AGX_NO_FUSION")[0] == '1');
    const bool print_stats   = (std::getenv("GGML_AGX_STATS") != nullptr &&
                                std::getenv("GGML_AGX_STATS")[0] == '1');
    const bool stage_profile = (std::getenv("GGML_AGX_STAGE_PROFILE") != nullptr &&
                                std::getenv("GGML_AGX_STAGE_PROFILE")[0] == '1');

    auto va_disjoint = [](const struct ggml_tensor * a, const struct ggml_tensor * b) -> bool {
        if (!a || !b) return true;
        return !va_range_overlap(tensor_va_range(a), tensor_va_range(b));
    };
    auto va_same_or_disjoint = [&](const struct ggml_tensor * a, const struct ggml_tensor * b) -> bool {
        if (!a || !b) return true;
        return agx_tensor_gpu_va(a) == agx_tensor_gpu_va(b) || va_disjoint(a, b);
    };

    // ------------------------------------------------------------------------
    // Phase 0: Precompute O(1) refcounts, first-consumer map, exec_nodes, & VA table
    // ------------------------------------------------------------------------
    st->use_map.reset((size_t) cgraph->n_nodes + 16u);
    st->first_use.reset((size_t) cgraph->n_nodes + 16u);
    st->exec_nodes.clear();
    st->exec_nodes.reserve((size_t) cgraph->n_nodes);

    for (int k = 0; k < cgraph->n_nodes; ++k) {
        struct ggml_tensor * n = cgraph->nodes[k];
        if (!n) continue;
        // Honor GGML_TENSOR_FLAG_COMPUTE (ggml_build_forward_select / ggml_build_forward_order):
        // unselected branches (e.g. mixed-batch SET_ROWS/GET_ROWS when !ubatch.is_mixed()) have
        // uninitialized host inputs and MUST NOT be executed or counted in use_map!
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        bool view_counted = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->op == GGML_OP_CPY && s == 1 && n->src[s] == n) continue; // ggml_cast self-ref
            if (n->src[s]) {
                st->use_map.inc(n->src[s]);
                st->first_use.set_if_empty(n->src[s], n);
                if (n->src[s] == n->view_src) view_counted = true;
            }
        }
        if (n->view_src && !view_counted && !is_view_only_op(n->op)) {
            st->use_map.inc(n->view_src);
            st->first_use.set_if_empty(n->view_src, n);
        }
        if (is_view_only_op(n->op)) {
            st->stats.view_nodes_elided++;
        } else if (ggml_nelements(n) > 0) {
            st->exec_nodes.push_back(k);
        }
    }
    if (cgraph->n_nodes > 0 && cgraph->nodes[cgraph->n_nodes - 1]) {
        st->use_map.inc(cgraph->nodes[cgraph->n_nodes - 1]); // pin graph output
    }

    const size_t n_exec = st->exec_nodes.size();
    st->exec_idx_map.reset(n_exec + 16u);

    // Wave 60 Primitive #2: Move-only AgxPingPongPool<2> host-input snapshot for
    // multi-chunk async prefill (GGML_AGX_W60_ASYNC_PP=1, default on).
    // Snapshots all read-only AGX_Host input spans (kq_mask, rel_pos, k_idxs, v_idxs,
    // out_ids, etc.) into slot[cur].bo and temporarily redirects bctx->gpu_va during
    // CDM encoding so chunk N+1's CPU set_inputs never races with in-flight chunk N!
    extern bool agx_w60_async_pp_enabled(void);
    bool w60_is_large_pp = false;
    if (agx_w60_async_pp_enabled() &&
        !stage_profile && !print_stats && !ctx->profile && !ctx->debug &&
        n_exec >= 64u && cgraph->n_nodes >= 1024) {
        const int scan_lim = std::min(cgraph->n_nodes, 128);
        for (int i = 0; i < scan_lim; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (!nd || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !nd->src[0] || !nd->src[1]) continue;
            if (nd->op == GGML_OP_GET_ROWS &&
                std::strcmp(nd->src[0]->name, "token_embd.weight") == 0) {
                w60_is_large_pp = (nd->src[1]->ne[0] > 8);
                break;
            }
        }
    }
    AgxRecordingLease<2> pp_lease;
    bool w60_pp_async_ready = false;
    if (w60_is_large_pp) {
        struct host_span {
            size_t beg;
            size_t end;
        };
        struct host_buf_snap {
            agx_buffer_ctx *       bctx    = nullptr;
            std::vector<host_span> spans;
            size_t                 min_off = 0u;
            size_t                 max_off = 0u;
        };
        std::vector<host_buf_snap> host_bufs;
        bool host_written_by_gpu = false;

        auto add_host_tensor = [&](const struct ggml_tensor * t) {
            if (!t || !t->buffer || !t->buffer->context || !t->data || ggml_nelements(t) == 0) {
                return;
            }
            if (!ggml_backend_buffer_is_host(t->buffer)) {
                return;
            }
            auto * bctx = static_cast<agx_buffer_ctx *>(t->buffer->context);
            if (!bctx->bo || !bctx->cpu_ptr || bctx->size == 0u) {
                host_written_by_gpu = true; // un-snapshottable host buffer -> force safe sync
                return;
            }
            const uintptr_t base = reinterpret_cast<uintptr_t>(bctx->cpu_ptr);
            const uintptr_t ptr  = reinterpret_cast<uintptr_t>(t->data);
            if (ptr < base || (ptr - base) > bctx->size) {
                host_written_by_gpu = true;
                return;
            }
            const size_t off  = static_cast<size_t>(ptr - base);
            const size_t span = tensor_byte_span(t);
            const size_t end  = std::min<size_t>(bctx->size, off + span);
            if (end <= off) {
                return;
            }
            host_buf_snap * found = nullptr;
            for (auto & hb : host_bufs) {
                if (hb.bctx == bctx) { found = &hb; break; }
            }
            if (!found) {
                host_bufs.push_back({ bctx, {}, 0u, 0u });
                found = &host_bufs.back();
            }
            found->spans.push_back({ off, end });
        };

        for (size_t e = 0; e < n_exec && !host_written_by_gpu; ++e) {
            const struct ggml_tensor * node = cgraph->nodes[st->exec_nodes[e]];
            if (node->buffer && ggml_backend_buffer_is_host(node->buffer)) {
                host_written_by_gpu = true;
                break;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (node->op == GGML_OP_CPY && s == 1) continue;
                if (node->src[s]) add_host_tensor(node->src[s]);
            }
            if (node->view_src) add_host_tensor(node->view_src);
        }

        if (!host_written_by_gpu) {
            if (host_bufs.empty()) {
                w60_pp_async_ready = true;
            } else {
                size_t total_need_B = 0u;
                for (auto & hb : host_bufs) {
                    std::sort(hb.spans.begin(), hb.spans.end(),
                              [](const host_span & a, const host_span & b) { return a.beg < b.beg; });
                    size_t w = 0u;
                    for (size_t i = 0u; i < hb.spans.size(); ++i) {
                        if (w == 0u || hb.spans[i].beg > hb.spans[w - 1u].end) {
                            hb.spans[w++] = hb.spans[i];
                        } else if (hb.spans[i].end > hb.spans[w - 1u].end) {
                            hb.spans[w - 1u].end = hb.spans[i].end;
                        }
                    }
                    hb.spans.resize(w);
                    hb.min_off = hb.spans.front().beg & ~(size_t(AGX_CACHE_LINE_BYTES) - 1u);
                    hb.max_off = std::min<size_t>(hb.bctx->size, agx_align_up(hb.spans.back().end, AGX_CACHE_LINE_BYTES));
                    total_need_B += agx_align_up(hb.max_off - hb.min_off, 256u);
                }

                AgxRecordingLease<2> lease = st->pp_ping_pong.acquire(ctx->drm);
                if (lease.ensure_capacity(ctx->drm, total_need_B)) {
                    uint8_t * const dst_base = lease.cpu_ptr();
                    const uint64_t  dst_va   = lease.gpu_va();
                    size_t          cursor   = 0u;
                    bool            ok_snap  = (dst_base != nullptr && dst_va != 0ull);
                    for (const auto & hb : host_bufs) {
                        if (!ok_snap) break;
                        if (hb.min_off > dst_va + cursor) {
                            ok_snap = false;
                            break;
                        }
                        const uint8_t * src_base = static_cast<const uint8_t *>(hb.bctx->cpu_ptr);
                        for (const auto & sp : hb.spans) {
                            std::memcpy(dst_base + cursor + (sp.beg - hb.min_off),
                                        src_base + sp.beg,
                                        sp.end - sp.beg);
                        }
                        lease.remap_buffer_va(hb.bctx, dst_va + cursor - hb.min_off);
                        cursor += agx_align_up(hb.max_off - hb.min_off, 256u);
                    }
                    if (ok_snap) {
                        agx_cdm_stream_set_replayable(stream, false);
                        pp_lease           = std::move(lease);
                        w60_pp_async_ready = true;
                    }
                }
            }
        }
    }

    // Precompute exact VA ranges & validate non-null GPU VAs up front
    const bool w44_strided_disjoint = (agx_w44_pp_fuse_mask() & 1u) != 0u;
    auto & raw_vas = st->scratch_raw_vas;
    raw_vas.resize(n_exec);
    for (size_t e = 0; e < n_exec; ++e) {
        const int i = st->exec_nodes[e];
        struct ggml_tensor * node = cgraph->nodes[i];
        if (agx_tensor_gpu_va(node) == 0) {
            AGX_LOG_ERROR("agx_graph_compute: node %d (%s) dst has null GPU VA", i, ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        st->exec_idx_map.set(node, (int32_t) e);
        raw_vas[e].w  = tensor_va_range(node);
        raw_vas[e].nr = 0u;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->op == GGML_OP_CPY && s == 1) continue; // src[1] is write-only dst alias
            if (w44_strided_disjoint && node->op == GGML_OP_SET_ROWS && s == 2) continue; // src[2] is write-only dst alias
            if (node->src[s] && ggml_nelements(node->src[s]) > 0) {
                if (agx_tensor_gpu_va(node->src[s]) == 0) {
                    AGX_LOG_ERROR("agx_graph_compute: node %d (%s) src[%d] has null GPU VA",
                                  i, ggml_op_name(node->op), s);
                    return GGML_STATUS_FAILED;
                }
                const agx_va_range sr = tensor_va_range(node->src[s]);
                if (sr.beg < sr.end) {
                    raw_vas[e].r[raw_vas[e].nr++] = sr;
                }
            }
        }
    }

    // Helper lambdas for graph pattern matching & exact VA non-interference checks
    auto strip_reshape = [](const struct ggml_tensor * t) -> const struct ggml_tensor * {
        while (t && t->op == GGML_OP_RESHAPE && t->src[0]) {
            t = t->src[0];
        }
        return t;
    };

    auto strip_reshape_fullview = [](const struct ggml_tensor * t) -> const struct ggml_tensor * {
        while (t) {
            if (t->op == GGML_OP_RESHAPE && t->src[0]) {
                t = t->src[0];
            } else if (t->op == GGML_OP_VIEW && (t->src[0] || t->view_src) && t->view_offs == 0 &&
                       ggml_is_contiguous(t)) {
                const struct ggml_tensor * base = t->src[0] ? t->src[0] : t->view_src;
                if (ggml_nelements(t) == ggml_nelements(base)) {
                    t = base;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        return t;
    };

    auto chain_uses_exact = [&](const struct ggml_tensor * leaf,
                                const struct ggml_tensor * target,
                                uint32_t target_uses = 1u) -> bool {
        const struct ggml_tensor * p = leaf;
        while (p && p != target) {
            if (p->op != GGML_OP_RESHAPE || !p->src[0]) return false;
            if ((p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if (st->use_map.get(p) != 1u) return false;
            p = p->src[0];
        }
        if (p != target) return false;
        if ((target->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        return st->use_map.get(target) == target_uses;
    };

    auto next_single_use_compute = [&](const struct ggml_tensor * t, bool allow_full_view) -> struct ggml_tensor * {
        const struct ggml_tensor * cur = t;
        while (cur) {
            if ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return nullptr;
            if (st->use_map.get(cur) != 1u) return nullptr;
            struct ggml_tensor * u = st->first_use.get(cur);
            if (!u) return nullptr;
            if (u->op == GGML_OP_RESHAPE && u->src[0] == cur) {
                cur = u;
                continue;
            }
            if (allow_full_view && u->op == GGML_OP_VIEW &&
                (u->src[0] == cur || u->view_src == cur) &&
                u->view_offs == 0 && ggml_is_contiguous(u) &&
                ggml_nelements(u) == ggml_nelements(cur)) {
                cur = u;
                continue;
            }
            return is_view_only_op(u->op) ? nullptr : u;
        }
        return nullptr;
    };

    auto read_scale_params = [](const struct ggml_tensor * sc_node, float * s, float * b) {
        std::memcpy(s, sc_node->op_params, sizeof(float));
        std::memcpy(b, (const char *) sc_node->op_params + 4, sizeof(float));
    };

    // ------------------------------------------------------------------------
    // Phase A: Non-Adjacent DAG Fusion Pass -> st->items + anchor_slices
    // ------------------------------------------------------------------------
    auto & consumed = st->scratch_consumed;
    consumed.assign(n_exec, 0u);
    auto & anchors = st->scratch_anchors;
    anchors.assign(n_exec, agx_anchor_slice{});
    st->items.clear();
    st->items.reserve(n_exec);

    auto in_idx_set = [](size_t j, const int32_t * set_arr, int set_n) -> bool {
        for (int k = 0; k < set_n; ++k) {
            if ((size_t) set_arr[k] == j) return true;
        }
        return false;
    };

    // Exact VA non-interference check for placing fused op at e_min or e_max.
    // `all_ins_prod[r]` is the exec index that produces `all_ins[r]` (-1 if external/input/weight),
    // so placing at e_max allows `j == all_ins_prod[r]` (its legitimate producer in (e_min, e_max))
    // while still rejecting any clobbering write at j > all_ins_prod[r].
    // `outs_exec[w]` is the original exec index that produces `outs[w]`:
    //   - Placing at e_min moves write earlier (outs_exec[w] -> e_min): check j in (e_min, outs_exec[w]).
    //   - Placing at e_max moves write later (outs_exec[w] -> e_max): check j in (outs_exec[w], e_max).
    //     When outs_exec[w] == e_max (every single-output fusion!), (e_max, e_max) is empty so dead
    //     intermediates before e_max whose VA was reused by outs[w] never falsely block fusion!
    auto find_safe_anchor = [&](const int32_t * set_arr, int set_n,
                                const agx_va_range * all_ins, const int32_t * all_ins_prod, int n_all_ins,
                                const agx_va_range * extra_ins_for_first, int n_extra_first,
                                const agx_va_range * outs, const int32_t * outs_exec, int n_outs,
                                bool require_last = false, int32_t e_mid = -1,
                                const struct ggml_tensor * const * outs_t = nullptr) -> int32_t {
        if (set_n <= 0) return -1;
        size_t e_min = (size_t) set_arr[0];
        size_t e_max = (size_t) set_arr[0];
        for (int k = 0; k < set_n; ++k) {
            if (set_arr[k] < 0 || (size_t) set_arr[k] >= n_exec) return -1;
            if (consumed[(size_t) set_arr[k]]) return -1;
            if ((size_t) set_arr[k] < e_min) e_min = (size_t) set_arr[k];
            if ((size_t) set_arr[k] > e_max) e_max = (size_t) set_arr[k];
        }
        if (e_min == e_max) return (int32_t) e_min;

        auto write_conflicts_out = [&](size_t j, int w) -> bool {
            if (!va_range_overlap(raw_vas[j].w, outs[w])) return false;
            if (w44_strided_disjoint && outs_t && outs_t[w] &&
                tensors_strided_disjoint(cgraph->nodes[st->exec_nodes[j]], outs_t[w])) {
                return false;
            }
            return true;
        };

        // Try placing at e_min first (optimal for K/V SET_ROWS since src is guaranteed live at e_min!)
        if (!require_last) {
            bool ok_first = true;
            for (size_t j = e_min + 1u; j <= e_max && ok_first; ++j) {
                if (in_idx_set(j, set_arr, set_n)) continue;
                for (int r = 0; r < n_extra_first; ++r) {
                    if (va_range_overlap(raw_vas[j].w, extra_ins_for_first[r])) { ok_first = false; break; }
                }
                for (int w = 0; ok_first && w < n_outs; ++w) {
                    if (outs_exec && outs_exec[w] >= 0 && (int32_t) j >= outs_exec[w]) continue;
                    if (write_conflicts_out(j, w)) { ok_first = false; break; }
                    for (uint8_t jr = 0; jr < raw_vas[j].nr; ++jr) {
                        if (va_range_overlap(raw_vas[j].r[jr], outs[w])) { ok_first = false; break; }
                    }
                }
            }
            if (ok_first) return (int32_t) e_min;
        }

        // Optional interior anchor e_mid (e.g. sc_res for dynamic K/V ShortConv + Prep + SET_ROWS,
        // where dyn_t is computed after e_min and cur is reused by wv before e_max!)
        if (!require_last && e_mid > (int32_t) e_min && e_mid < (int32_t) e_max &&
            in_idx_set((size_t) e_mid, set_arr, set_n)) {
            bool ok_mid = true;
            for (int r = 0; r < n_all_ins; ++r) {
                if (all_ins_prod && all_ins_prod[r] >= e_mid) { ok_mid = false; break; }
            }
            for (size_t j = e_min; j <= e_max && ok_mid; ++j) {
                if (in_idx_set(j, set_arr, set_n)) continue;
                if (j < (size_t) e_mid) {
                    for (int r = 0; r < n_all_ins; ++r) {
                        if (all_ins_prod && all_ins_prod[r] >= 0 && (int32_t) j <= all_ins_prod[r]) continue;
                        if (va_range_overlap(raw_vas[j].w, all_ins[r])) { ok_mid = false; break; }
                    }
                }
                for (int w = 0; ok_mid && w < n_outs; ++w) {
                    const int32_t ox = (outs_exec && outs_exec[w] >= 0) ? outs_exec[w] : (int32_t) e_max;
                    const bool in_move_span = (ox > e_mid)
                        ? ((int32_t) j > e_mid && (int32_t) j < ox)
                        : ((int32_t) j > ox    && (int32_t) j < e_mid);
                    if (!in_move_span) continue;
                    if (write_conflicts_out(j, w)) { ok_mid = false; break; }
                    for (uint8_t jr = 0; jr < raw_vas[j].nr; ++jr) {
                        if (va_range_overlap(raw_vas[j].r[jr], outs[w])) { ok_mid = false; break; }
                    }
                }
            }
            if (ok_mid) return e_mid;
        }

        // Fall back to placing at e_max (e.g. when an extra input like sinks/dyn is computed in (e_min, e_max))
        bool ok_last = true;
        for (int r = 0; r < n_all_ins; ++r) {
            if (all_ins_prod && all_ins_prod[r] >= (int32_t) e_max) { ok_last = false; break; }
        }
        for (size_t j = e_min; j < e_max && ok_last; ++j) {
            if (in_idx_set(j, set_arr, set_n)) continue;
            for (int r = 0; r < n_all_ins; ++r) {
                if (all_ins_prod && all_ins_prod[r] >= 0 && (int32_t) j <= all_ins_prod[r]) continue;
                if (va_range_overlap(raw_vas[j].w, all_ins[r])) { ok_last = false; break; }
            }
            for (int w = 0; ok_last && w < n_outs; ++w) {
                if (outs_exec && outs_exec[w] >= 0 && (int32_t) j <= outs_exec[w]) continue;
                if (write_conflicts_out(j, w)) { ok_last = false; break; }
                for (uint8_t jr = 0; jr < raw_vas[j].nr; ++jr) {
                    if (va_range_overlap(raw_vas[j].r[jr], outs[w])) { ok_last = false; break; }
                }
            }
        }
        return ok_last ? (int32_t) e_max : -1;
    };

    auto tensor_prod_idx = [&](const struct ggml_tensor * t) -> int32_t {
        if (!t) return -1;
        const struct ggml_tensor * r = t;
        while (r->view_src) r = r->view_src;
        return st->exec_idx_map.get(r);
    };

    // Check if an already-emitted single-node generic op at e_prev < e_cur can be backward-absorbed
    // (optionally ignoring writes from other to-be-absorbed nodes skip0..skip2).
    auto can_absorb_prev = [&](int32_t e_prev, size_t e_cur, const agx_va_range * new_ins, int n_new_ins,
                               int32_t skip0 = -1, int32_t skip1 = -1, int32_t skip2 = -1) -> bool {
        if (e_prev < 0 || (size_t) e_prev >= e_cur) return false;
        if (consumed[(size_t) e_prev]) return false;
        const auto & sl = anchors[(size_t) e_prev];
        if (sl.cnt != 1u || st->items[sl.beg].kind != ITEM_GENERIC_NODE) return false;
        for (size_t j = (size_t) e_prev + 1u; j < e_cur; ++j) {
            if ((int32_t) j == skip0 || (int32_t) j == skip1 || (int32_t) j == skip2) continue;
            for (int r = 0; r < n_new_ins; ++r) {
                if (va_range_overlap(raw_vas[j].w, new_ins[r])) return false;
            }
        }
        return true;
    };

    auto commit_single_item = [&](int32_t anchor_e, const int32_t * set_arr, int set_n, const agx_exec_item & it) {
        const uint32_t idx = (uint32_t) st->items.size();
        st->items.push_back(it);
        anchors[(size_t) anchor_e] = { idx, 1u };
        for (int k = 0; k < set_n; ++k) {
            consumed[(size_t) set_arr[k]] = 1u;
        }
    };

    // Helper to recognize strided CONT(VIEW_3D(src, 1, n_embd, n_tokens, nb1, nb2, off))
    auto match_cont_view3d = [&](const struct ggml_tensor * t, int64_t n_embd, int64_t n_tokens,
                                 const struct ggml_tensor ** out_view, uint32_t * out_nb0, uint32_t * out_nb1,
                                 int32_t * out_e_cont) -> bool {
        if (!t || t->op != GGML_OP_CONT || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        if (st->use_map.get(t) != 1u) return false;
        const struct ggml_tensor * v = t->src[0];
        if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32) return false;
        if (v->ne[0] != 1 || v->ne[1] != n_embd || v->ne[2] != n_tokens || v->ne[3] != 1) return false;
        if ((v->nb[1] & 3u) != 0 || (v->nb[2] & 3u) != 0) return false;
        if (agx_tensor_gpu_va(v) == 0) return false;
        int32_t ec = st->exec_idx_map.get(t);
        if (ec < 0) return false;
        *out_view   = v;
        *out_nb0    = (uint32_t) (v->nb[1] / 4u);
        *out_nb1    = (uint32_t) (v->nb[2] / 4u);
        *out_e_cont = ec;
        return true;
    };

    uint64_t g_l2_clip = 0, g_situ = 0, g_softcap = 0, g_ctrl = 0, g_rms_mul = 0, g_add_sc = 0, g_sig_mul = 0;
    uint64_t g_mix = 0, g_moe_wsum = 0, g_ssm_res = 0, g_moe_norm = 0;
    uint64_t g_prep_store = 0, g_full_sconv = 0, g_router = 0, g_rel_bias = 0, g_cont_abs = 0, g_fused_moe = 0;
    uint64_t g_sprep = 0, g_fa_epi = 0, g_mix_rms = 0, g_rel_bskip = 0;
    uint64_t g_ctrl_ovlp = 0, g_redir = 0, g_ctrl_pipe = 0, g_wfi_bar = 0, g_sr_batch = 0;
    uint64_t g_inl_rel = 0, g_rs_rb = 0, g_ctrl_f2 = 0, g_moe_rsconv = 0, g_moe_cvtx = 0;
    uint64_t g_hc_post = 0, g_sc_silu = 0, g_sig_add = 0, g_rms_gated = 0;
    uint64_t g_gdn_ip = 0, g_gdn_gb = 0, g_gdn_cp = 0, g_gdn_ng = 0, g_qsa_f = 0;
    uint64_t g_hcpn = 0, g_ep_ss = 0, g_ep_hc = 0, g_rtr_g = 0, g_rtr_grp = 0;
    uint64_t g_sh_gu = 0, g_sh_dn = 0, g_moe_res = 0, g_qsa_p = 0;
    uint64_t g_gdn_wy = 0, g_li_mma = 0, g_qsa_sel = 0, g_fa_sp = 0;
    uint32_t rtr_cnt_slot = 0u;
    uint32_t rtr_io_slot  = 0u;

    struct agx_qsa_idx_entry {
        const struct ggml_tensor * mask_t;
        uint64_t idx_va;
        size_t   idx_bytes;
        uint32_t k_sel;
        uint32_t idx_nb1;
        uint32_t idx_is_u16;
    };
    std::vector<agx_qsa_idx_entry> qsa_idx_map;

    static const uint32_t w4_mask = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W4_FUSE");
        if (!env || !env[0]) return 0x3Fu;
        return (uint32_t) std::strtoul(env, nullptr, 0);
    }();
    static const uint32_t w5_mask = []() -> uint32_t {
        const char * env = std::getenv("GGML_AGX_W5_FUSE");
        // Default 0x6 (limma + qsas + fasp ON; gdnwy 0x1 opt-in while workspace DRAM cost > k_gdn_s128 at S=512..2048)
        if (!env || !env[0]) return 0x6u;
        return (uint32_t) std::strtoul(env, nullptr, 0);
    }();

    auto is_scopy_inplace_safe = [&](const struct ggml_tensor * src_all,
                                     const struct ggml_tensor * scopy,
                                     const struct ggml_tensor * cpy_dst,
                                     size_t                     dst_seq_stride,
                                     int64_t                    n_s_chk) -> bool {
        if (n_s_chk <= 1) return true;
        if (!src_all || !scopy) return false;
        if (!cpy_dst || va_disjoint(src_all, cpy_dst)) return true;
        const struct ggml_tensor * sc_root = (scopy->view_src && scopy->view_offs == 0) ? scopy->view_src : scopy;
        if (scopy->view_offs != 0 || !sc_root->data || sc_root->type != GGML_TYPE_I32 ||
            sc_root->nb[0] != sizeof(int32_t) || sc_root->ne[0] < n_s_chk) {
            return false;
        }
        const bool is_rs_scopy = (std::strcmp(sc_root->name, "rs_s_copy") == 0);
        if (!is_rs_scopy) return false;
        const uint64_t sva = agx_tensor_gpu_va(src_all);
        const uint64_t dva = agx_tensor_gpu_va(cpy_dst);
        const size_t   str = src_all->nb[1];
        if (sva == 0ull || dva < sva || str == 0u || dst_seq_stride != str) return false;
        const uint64_t diff = dva - sva;
        if ((diff % str) != 0ull) return false;
        const int64_t dst_row0 = (int64_t) (diff / str);
        const int32_t * sc = static_cast<const int32_t *>(sc_root->data);
        for (int64_t i = 0; i < sc_root->ne[0]; ++i) {
            if (sc[i] != (int32_t) (dst_row0 + i)) return false;
        }
        return true;
    };

    auto is_single_live_use = [&](const struct ggml_tensor * t, int32_t e_t) -> bool {
        if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        const uint32_t u = st->use_map.get(t);
        if (u == 1u) return true;
        if (e_t < 0 || u == 0u) return false;
        const int k_t = st->exec_nodes[(size_t) e_t];
        uint32_t zero_uses = 0u;
        const int k_lim = std::min(cgraph->n_nodes, k_t + 16);
        for (int k = k_t + 1; k < k_lim; ++k) {
            const struct ggml_tensor * n = cgraph->nodes[k];
            if (n && ggml_nelements(n) == 0 && (n->src[0] == t || n->view_src == t)) {
                zero_uses++;
            }
        }
        return (u > zero_uses) && (u - zero_uses) == 1u;
    };

    auto can_absorb_prev_set = [&](const int32_t * prev_es, int n_prev, size_t e_cur,
                                   const agx_va_range * new_ins, int n_new_ins) -> bool {
        if (n_prev <= 0) return false;
        int32_t min_ep = prev_es[0];
        for (int p = 0; p < n_prev; ++p) {
            const int32_t ep = prev_es[p];
            if (ep < 0 || (size_t) ep >= e_cur || consumed[(size_t) ep]) return false;
            const auto & sl = anchors[(size_t) ep];
            if (sl.cnt != 1u || st->items[sl.beg].kind != ITEM_GENERIC_NODE) return false;
            if (ep < min_ep) min_ep = ep;
        }
        for (size_t j = (size_t) min_ep + 1u; j < e_cur; ++j) {
            bool is_skip = false;
            for (int p = 0; p < n_prev; ++p) {
                if ((int32_t) j == prev_es[p]) { is_skip = true; break; }
            }
            if (is_skip) continue;
            const auto & sl = anchors[j];
            for (uint32_t k = 0u; k < sl.cnt; ++k) {
                const auto & item = st->items[sl.beg + k];
                for (uint8_t w = 0u; w < item.n_writes; ++w) {
                    for (int r = 0; r < n_new_ins; ++r) {
                        if (va_range_overlap(item.writes[w], new_ins[r])) return false;
                    }
                }
            }
        }
        return true;
    };
    auto & alias_scratch_locked = st->scratch_alias_locked;
    alias_scratch_locked.assign(n_exec, 0u);
    auto & pre_items = st->scratch_pre_items;
    pre_items.clear();

    // 4-slot SLC-writeback zero-copy GEMM/MoE/FA output redirect pool:
    // Eliminates gallocr VA-reuse fusion blocks on faepi (wqkv_gate & tail_n->wo),
    // and post-ShortConv (wo_out / moe_out) alias trampolines without any emit_f32_copy!
    constexpr size_t k_redir_slots = 4u;
    size_t redir_slot_cap_B = 0u;
    auto & redir_slot_locked = st->scratch_redir_locked;
    for (size_t s = 0; s < k_redir_slots; ++s) redir_slot_locked[s].clear();
    size_t redir_rr = 0u;
    if (!no_fusion && n_exec >= 16u) {
        size_t max_redir_elem_B = 0u;
        for (size_t e = 0; e < n_exec; ++e) {
            const struct ggml_tensor * nd = cgraph->nodes[st->exec_nodes[e]];
            if (nd && nd->type == GGML_TYPE_F32 && nd->ne[0] > 0 && nd->ne[0] <= 8192 &&
                (nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_MUL_MAT_ID ||
                 nd->op == GGML_OP_ADD || nd->op == GGML_OP_MUL)) {
                const size_t nb = ggml_nbytes(nd);
                if (nb <= 32u * 1024u * 1024u && nb > max_redir_elem_B) max_redir_elem_B = nb;
            }
        }
        if (max_redir_elem_B > 0u) {
            const size_t cand_slot_B = agx_align_up(max_redir_elem_B, AGX_PAGE_SIZE);
            const size_t total_need_B = cand_slot_B * k_redir_slots;
            if (!st->redirect_tmp_bo || st->redirect_tmp_cap_B < total_need_B) {
                agx_wait_and_free_bo(ctx, st->redirect_tmp_bo);
                const uint32_t rflags = (total_need_B <= 32u * 1024u * 1024u)
                    ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
                    : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
                st->redirect_tmp_bo    = agx_bo_alloc(ctx->drm, total_need_B, rflags, "ge-redir-tmp");
                st->redirect_tmp_cap_B = st->redirect_tmp_bo ? total_need_B : 0u;
            }
            if (st->redirect_tmp_bo) {
                redir_slot_cap_B = cand_slot_B;
                for (size_t s = 0; s < k_redir_slots; ++s) {
                    redir_slot_locked[s].assign(n_exec, 0u);
                }
            }
        }
    }

    auto try_reserve_redir_slot = [&](size_t e_lo, size_t e_hi, size_t need_B,
                                      agx_va_range * out_r, int * out_slot = nullptr) -> bool {
        *out_r = { 0, 0 };
        if (out_slot) *out_slot = -1;
        if (!st->redirect_tmp_bo || need_B == 0u || need_B > redir_slot_cap_B ||
            e_lo > e_hi || e_hi >= n_exec) {
            return false;
        }
        for (size_t off = 0; off < k_redir_slots; ++off) {
            const size_t s = (redir_rr + off) % k_redir_slots;
            bool free_ok = true;
            for (size_t j = e_lo; j <= e_hi; ++j) {
                if (redir_slot_locked[s][j]) { free_ok = false; break; }
            }
            if (free_ok) {
                for (size_t j = e_lo; j <= e_hi; ++j) {
                    redir_slot_locked[s][j] = 1u;
                }
                redir_rr = (s + 1u) % k_redir_slots;
                const uint64_t bva = st->redirect_tmp_bo->gpu_va + s * redir_slot_cap_B;
                *out_r = { bva, bva + need_B };
                if (out_slot) *out_slot = (int) s;
                return true;
            }
        }
        return false;
    };

    auto unlock_redir_slot = [&](int slot, size_t e_lo, size_t e_hi) {
        if (slot < 0 || (size_t) slot >= k_redir_slots || e_lo > e_hi || e_hi >= n_exec) return;
        for (size_t j = e_lo; j <= e_hi; ++j) {
            redir_slot_locked[(size_t) slot][j] = 0u;
        }
    };

    // Wave 9: 3-bank zero-copy scratch BO for Inkling 2 `control()` streams (Fusion 4):
    // Breaks gallocr VA sharing across the 3 independent Q/K/V `control()` streams per looped layer
    // so all 3 execute in 4 lockstep waves (3x NORM_CAT -> 3x W_down -> 6x W_fg -> 3x CTRL_MIX),
    // eliminating up to ~192 strong_usc barriers on pp512/pp2048!
    constexpr size_t  k_ctrl_pipe_banks  = 3u;
    constexpr int64_t k_ctrl_fused_min_m = 768;
    size_t ctrl_n1_B = 0u, ctrl_n2_B = 0u, ctrl_n3_B = 0u, ctrl_n7_B = 0u, ctrl_bank_B = 0u;
    size_t ctrl_gate_bank_B = 0u;
    size_t ctrl_pipe_rr = 0u;
    if (!no_fusion && n_exec >= 32u) {
        size_t n_ctrl_cand = 0u;
        size_t m1 = 0u, m2 = 0u, m3 = 0u, m7 = 0u;
        bool any_ctrl_fused = false;
        bool all_ctrl_fused = true;
        for (size_t e = 0; e + 10u < n_exec; ++e) {
            const struct ggml_tensor * nd = cgraph->nodes[st->exec_nodes[e]];
            if (!nd || nd->op != GGML_OP_CONCAT || nd->ne[1] != 2 || nd->ne[3] != 1) continue;
            const struct ggml_tensor * c1 = cgraph->nodes[st->exec_nodes[e + 1u]];
            const struct ggml_tensor * c2 = cgraph->nodes[st->exec_nodes[e + 2u]];
            const struct ggml_tensor * c3 = cgraph->nodes[st->exec_nodes[e + 3u]];
            const struct ggml_tensor * c7 = cgraph->nodes[st->exec_nodes[e + 7u]];
            if (c1->op == GGML_OP_RMS_NORM && c2->op == GGML_OP_MUL_MAT &&
                c3->op == GGML_OP_MUL_MAT && c7->op == GGML_OP_MUL_MAT) {
                n_ctrl_cand++;
                m1 = std::max(m1, ggml_nbytes(c1));
                m2 = std::max(m2, ggml_nbytes(c2));
                m3 = std::max(m3, ggml_nbytes(c3));
                m7 = std::max(m7, ggml_nbytes(c7));
                const struct ggml_tensor * wd = c2->src[0];
                const struct ggml_tensor * wf = c3->src[0];
                const struct ggml_tensor * wg = c7->src[0];
                const int64_t D = nd->ne[0], M = nd->ne[2], R = wd ? wd->ne[1] : 0;
                const bool fused_ok = (M >= k_ctrl_fused_min_m && D > 0 && D <= 3840 && (D & 7) == 0 &&
                    R >= 8 && R <= 64 && (R & 7) == 0 && wd && wf && wg &&
                    wd->type == GGML_TYPE_F32 && wf->type == GGML_TYPE_F32 && wg->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(wd) && ggml_is_contiguous(wf) && ggml_is_contiguous(wg) &&
                    wd->ne[0] == 2 * D && wd->ne[2] == 1 && wd->ne[3] == 1 &&
                    wf->ne[0] == R && wf->ne[1] == D && wf->ne[2] == 1 && wf->ne[3] == 1 &&
                    wg->ne[0] == R && wg->ne[1] == D && wg->ne[2] == 1 && wg->ne[3] == 1);
                if (fused_ok) any_ctrl_fused = true;
                else          all_ctrl_fused = false;
            }
        }
        if (n_ctrl_cand >= 2u && m2 > 0u && any_ctrl_fused) {
            const size_t s2 = agx_align_up(m2, AGX_PAGE_SIZE);
            const size_t gate_total_B = s2 * k_ctrl_pipe_banks;
            if (gate_total_B <= 32u * 1024u * 1024u) {
                if (!st->ctrl_gate_bo || st->ctrl_gate_cap_B < gate_total_B) {
                    agx_wait_and_free_bo(ctx, st->ctrl_gate_bo);
                    st->ctrl_gate_bo    = agx_bo_alloc(ctx->drm, gate_total_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "ge-ctrl-gate");
                    st->ctrl_gate_cap_B = st->ctrl_gate_bo ? gate_total_B : 0u;
                }
                if (st->ctrl_gate_bo) {
                    ctrl_gate_bank_B = s2;
                }
            }
        }
        if (n_ctrl_cand >= 2u && !all_ctrl_fused && m1 > 0u && m2 > 0u && m3 > 0u && m7 > 0u) {
            const size_t s1 = agx_align_up(m1, AGX_PAGE_SIZE);
            const size_t s2 = agx_align_up(m2, AGX_PAGE_SIZE);
            const size_t s3 = agx_align_up(m3, AGX_PAGE_SIZE);
            const size_t s7 = agx_align_up(m7, AGX_PAGE_SIZE);
            const size_t bank_B  = s1 + s2 + s3 + s7;
            const size_t total_B = bank_B * k_ctrl_pipe_banks;
            if (total_B <= 384u * 1024u * 1024u) {
                if (!st->ctrl_pipe_bo || st->ctrl_pipe_cap_B < total_B) {
                    agx_wait_and_free_bo(ctx, st->ctrl_pipe_bo);
                    const uint32_t cflags = (total_B <= 32u * 1024u * 1024u)
                        ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
                        : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
                    st->ctrl_pipe_bo    = agx_bo_alloc(ctx->drm, total_B, cflags, "ge-ctrl-pipe");
                    st->ctrl_pipe_cap_B = st->ctrl_pipe_bo ? total_B : 0u;
                }
                if (st->ctrl_pipe_bo) {
                    ctrl_n1_B = s1; ctrl_n2_B = s2; ctrl_n3_B = s3; ctrl_n7_B = s7;
                    ctrl_bank_B = bank_B;
                }
            }
        }
    }

    // Map `Fusion 12` kq_b_rel_pos output tensor -> underlying 1-head base mask tensor
    // so `ITEM_REL_BIAS` & `PASS_MODE=3` FlashAttn share 1 Wave-0 [kv_beg, kv_end) bounds scan!
    struct rel_mask_entry {
        const struct ggml_tensor * kq_b_out;
        const struct ggml_tensor * base_mask;
        uint64_t                   bounds_va;
        agx_va_range               bounds_range;
    };
    std::vector<rel_mask_entry> rel_mask_map;
    rel_mask_map.reserve(64u);

    struct fa_bounds_slot {
        uint64_t mask_va;
        uint32_t n_kv;
        uint32_t n_tokens;
        uint32_t mask_nb1;
        uint32_t is_f16;
        uint32_t q_br;
        uint64_t bounds_va;
        agx_va_range bounds_range;
    };
    std::vector<fa_bounds_slot> fa_bounds_slots;
    fa_bounds_slots.reserve(8u);
    size_t fa_bounds_used_B = 0u;
    const size_t k_fa_bounds_pool_B = 131072u; // 128 KiB fixed VA pool (covers >= 16 unique masks at Br=16/32 up to M=16384)

    auto get_or_alloc_fa_bounds = [&](const struct ggml_tensor * bm,
                                      uint32_t n_kv_u,
                                      uint32_t n_tok_u,
                                      uint32_t q_br_u,
                                      uint64_t * out_va,
                                      agx_va_range * out_r) -> bool {
        *out_va = 0ull;
        *out_r  = { 0, 0 };
        if (!bm || tensor_prod_idx(bm) >= 0) return false;
        if (bm->ne[0] < (int64_t) n_kv_u || bm->ne[1] < (int64_t) n_tok_u || bm->ne[2] != 1 || bm->ne[3] != 1) return false;
        if ((bm->type != GGML_TYPE_F16 && bm->type != GGML_TYPE_F32) || bm->nb[0] != ggml_type_size(bm->type)) return false;
        const uint64_t bm_va   = agx_tensor_gpu_va(bm);
        const uint32_t m_nb1_u = (uint32_t) bm->nb[1];
        const uint32_t is_f16  = (bm->type == GGML_TYPE_F16) ? 1u : 0u;
        const uint32_t br_u    = (q_br_u > 16u) ? 32u : 16u;
        if (bm_va == 0ull) return false;
        for (const auto & sl : fa_bounds_slots) {
            if (sl.mask_va == bm_va && sl.n_kv == n_kv_u && sl.n_tokens == n_tok_u &&
                sl.mask_nb1 == m_nb1_u && sl.is_f16 == is_f16 && sl.q_br == br_u) {
                *out_va = sl.bounds_va;
                *out_r  = sl.bounds_range;
                return true;
            }
        }
        const uint32_t n_qt = (n_tok_u + br_u - 1u) / br_u;
        const size_t need_B = agx_align_up((size_t) n_qt * 16u, 256u);
        if (fa_bounds_used_B + need_B > k_fa_bounds_pool_B) return false;
        if (!st->fa_bounds_bo || st->fa_bounds_cap_B < k_fa_bounds_pool_B) {
            agx_wait_and_free_bo(ctx, st->fa_bounds_bo);
            st->fa_bounds_bo = agx_bo_alloc(ctx->drm, k_fa_bounds_pool_B, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "ge-fa-bounds");
            st->fa_bounds_cap_B = st->fa_bounds_bo ? k_fa_bounds_pool_B : 0u;
        }
        if (!st->fa_bounds_bo) return false;
        const uint64_t bva = st->fa_bounds_bo->gpu_va + fa_bounds_used_B;
        const agx_va_range br = { bva, bva + need_B };
        fa_bounds_used_B += need_B;
        fa_bounds_slots.push_back({ bm_va, n_kv_u, n_tok_u, m_nb1_u, is_f16, br_u, bva, br });

        fa_mask_bounds_push bpc{};
        bpc.mask_va           = bm_va;
        bpc.bounds_va         = bva;
        bpc.n_kv              = n_kv_u;
        bpc.n_tokens          = n_tok_u;
        bpc.mask_nb1          = m_nb1_u;
        bpc.is_f16            = is_f16;
        bpc.q_br              = br_u;
        bpc._pad0             = 0u;

        agx_exec_item bit{};
        bit.kind          = ITEM_FA_MASK_BOUNDS;
        bit.gx            = n_qt;
        bit.gy            = 1u;
        bit.gz            = 1u;
        bit.nodes_covered = 0u;
        bit.add_read(tensor_va_range(bm));
        bit.add_write(br);
        bit.set_push(bpc);
        pre_items.push_back(bit);

        *out_va = bva;
        *out_r  = br;
        return true;
    };

    // ------------------------------------------------------------------------
    // Wave 4 Fusion 12: DSpark Markov Head Tail Fusion (~320 ops -> 21 high-BW dispatches!)
    // Matches src/models/dspark.cpp:build_dspark_markov_head (RNN + Top-64 CDF draw + softcap)
    // ------------------------------------------------------------------------
    if (!no_fusion && n_exec >= 64u) {
        const struct ggml_tensor * w1_t = nullptr, * w2_t = nullptr, * w2_s_t = nullptr, * w2_b_t = nullptr;
        const struct ggml_tensor * jp_t = nullptr, * jp_b_t = nullptr;
        const struct ggml_tensor * base_t = nullptr, * hid_t = nullptr;
        bool has_d2t_or_conf = false;
        int32_t e_base = -1, e_hid = -1, e_first_w1 = -1;

        for (size_t e = 0; e < n_exec; ++e) {
            const struct ggml_tensor * nd = cgraph->nodes[st->exec_nodes[e]];
            if (nd->name[0]) {
                if (std::strcmp(nd->name, "result_output") == 0) { base_t = nd; e_base = (int32_t) e; }
                else if (std::strcmp(nd->name, "result_norm") == 0) { hid_t = nd; e_hid = (int32_t) e; }
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const struct ggml_tensor * src = nd->src[s];
                if (!src || !src->name[0]) continue;
                if      (std::strcmp(src->name, "markov_w1.weight") == 0) { w1_t = src; if (e_first_w1 < 0) e_first_w1 = (int32_t) e; }
                else if (std::strcmp(src->name, "markov_w2.weight") == 0) w2_t = src;
                else if (std::strcmp(src->name, "markov_w2.scale") == 0)  w2_s_t = src;
                else if (std::strcmp(src->name, "markov_w2.bias") == 0)   w2_b_t = src;
                else if (std::strcmp(src->name, "joint_proj.weight") == 0) jp_t = src;
                else if (std::strcmp(src->name, "joint_proj.bias") == 0)  jp_b_t = src;
                else if (std::strcmp(src->name, "d2t") == 0 ||
                         std::strcmp(src->name, "conf_proj.weight") == 0) has_d2t_or_conf = true;
            }
        }

        if (w1_t && w2_t && jp_t && base_t && hid_t && !has_d2t_or_conf &&
            e_base >= 0 && e_hid >= 0 && e_first_w1 > e_base && e_first_w1 > e_hid) {
            // Find the start of build_dspark_markov_head: CONT(VIEW_2D(inp_tokens, 1, n_blocks))
            const int32_t markov_beg = e_base + 1;
            const struct ggml_tensor * prev_cont = cgraph->nodes[st->exec_nodes[(size_t) markov_beg]];
            const struct ggml_tensor * inp_toks  = (prev_cont->op == GGML_OP_CONT && prev_cont->src[0] &&
                                                    prev_cont->src[0]->op == GGML_OP_VIEW)
                                                   ? prev_cont->src[0]->view_src : nullptr;
            const struct ggml_tensor * final_out = cgraph->nodes[st->exec_nodes[n_exec - 1u]];

            if (inp_toks && inp_toks->type == GGML_TYPE_I32 &&
                prev_cont->type == GGML_TYPE_I32 && prev_cont->ne[0] >= 1 && prev_cont->ne[0] <= 4 &&
                final_out->op == GGML_OP_CONT && final_out->type == GGML_TYPE_F32 &&
                base_t->type == GGML_TYPE_F32 && hid_t->type == GGML_TYPE_F32 &&
                base_t->ne[1] == hid_t->ne[1] && base_t->ne[1] == inp_toks->ne[0] &&
                (base_t->ne[1] % prev_cont->ne[0]) == 0 &&
                ggml_nelements(final_out) == ggml_nelements(base_t)) {
                const uint32_t n_blocks     = (uint32_t) prev_cont->ne[0];
                const uint32_t block_drafts = (uint32_t) (base_t->ne[1] / prev_cont->ne[0]);
                const uint32_t n_vocab      = (uint32_t) base_t->ne[0];
                const uint32_t n_embd       = (uint32_t) hid_t->ne[0];
                const uint32_t rank         = (uint32_t) w1_t->ne[0];

                // Locate optional rnn_state (from f_rnn CONT(VIEW_2D(rnn_state, n_embd, n_blocks)) right after prev_cont)
                const struct ggml_tensor * rnn_state = nullptr;
                const struct ggml_tensor * final_h_nextn = nullptr;
                bool sample_from_anchor = true;
                float softcap = 0.0f;

                for (size_t e = (size_t) markov_beg + 1u; e < (size_t) e_first_w1; ++e) {
                    const struct ggml_tensor * nd = cgraph->nodes[st->exec_nodes[e]];
                    if (!rnn_state && nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
                        nd->src[0]->view_src && nd->src[0]->view_src->type == GGML_TYPE_F32 &&
                        nd->src[0]->view_src->ne[0] == (int64_t) n_embd &&
                        nd->src[0]->view_src->ne[1] == base_t->ne[1] &&
                        nd->src[0]->view_src != hid_t) {
                        rnn_state = nd->src[0]->view_src;
                    }
                    if (nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
                        nd->src[0]->view_src == base_t && nd->src[0]->view_offs == 0) {
                        sample_from_anchor = false;
                    }
                }
                if (rnn_state && n_exec >= 2u) {
                    // final_h_nextn is the CONT(PERMUTE(cat_draw)) right before final_out
                    const struct ggml_tensor * cand_h = cgraph->nodes[st->exec_nodes[n_exec - 2u]];
                    if (cand_h->op == GGML_OP_CONT && cand_h->type == GGML_TYPE_F32 &&
                        ggml_nelements(cand_h) == (int64_t) n_embd * base_t->ne[1]) {
                        final_h_nextn = cand_h;
                    }
                }
                // Detect softcap on first col: SCALE(1/c) -> TANH -> SCALE(c) with ne[0] == n_vocab
                for (size_t e = (size_t) e_first_w1; e + 2u < n_exec; ++e) {
                    const struct ggml_tensor * s0 = cgraph->nodes[st->exec_nodes[e]];
                    const struct ggml_tensor * u1 = cgraph->nodes[st->exec_nodes[e + 1u]];
                    const struct ggml_tensor * s2 = cgraph->nodes[st->exec_nodes[e + 2u]];
                    if (s0->op == GGML_OP_SCALE && s0->ne[0] == (int64_t) n_vocab &&
                        u1->op == GGML_OP_UNARY && ggml_get_unary_op(u1) == GGML_UNARY_OP_TANH &&
                        s2->op == GGML_OP_SCALE && u1->src[0] == s0 && s2->src[0] == u1) {
                        float cap = 0.0f, b = 0.0f;
                        read_scale_params(s2, &cap, &b);
                        if (cap > 0.0f && b == 0.0f) { softcap = cap; break; }
                    }
                }

                // Verify NO external side effects (SET_ROWS / unexpected OUTPUT) inside [markov_beg .. n_exec-1]
                bool tail_clean = (block_drafts >= 2u && rank <= 512u && n_embd <= 2304u) &&
                                  (!rnn_state || final_h_nextn != nullptr) &&
                                  va_disjoint(base_t, final_out) &&
                                  (!final_h_nextn || va_disjoint(rnn_state, final_h_nextn));
                for (size_t e = (size_t) markov_beg; tail_clean && e < n_exec; ++e) {
                    const struct ggml_tensor * nd = cgraph->nodes[st->exec_nodes[e]];
                    if (nd->op == GGML_OP_SET_ROWS) tail_clean = false;
                    if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 &&
                        nd != final_out && nd != final_h_nextn) {
                        tail_clean = false;
                    }
                }

                if (tail_clean) {
                    agx_exec_item it{};
                    it.kind          = ITEM_DSPARK_MARKOV_W4;
                    it.nodes_covered = (uint32_t) (n_exec - (size_t) markov_beg);
                    it.add_read(tensor_va_range(inp_toks));
                    it.add_read(tensor_va_range(base_t));
                    it.add_read(tensor_va_range(hid_t));
                    if (rnn_state) it.add_read(tensor_va_range(rnn_state));
                    it.add_write(tensor_va_range(final_out));
                    if (final_h_nextn) it.add_write(tensor_va_range(final_h_nextn));

                    auto & da = it.dspark_w4;
                    da.w.markov_w1          = w1_t;
                    da.w.markov_w2          = w2_t;
                    da.w.markov_w2_s        = w2_s_t;
                    da.w.markov_w2_b        = w2_b_t;
                    da.w.joint_proj         = jp_t;
                    da.w.joint_proj_b       = jp_b_t;
                    da.w.n_embd             = n_embd;
                    da.w.rank               = rank;
                    da.w.n_vocab            = n_vocab;
                    da.w.block_size         = block_drafts;
                    da.w.sample_from_anchor = sample_from_anchor;
                    da.w.has_f_rnn          = (rnn_state != nullptr);
                    da.w.softcap            = softcap;
                    da.anchor_toks_va       = agx_tensor_gpu_va(inp_toks);
                    da.base_logits_va       = agx_tensor_gpu_va(base_t);
                    da.hidden_va            = agx_tensor_gpu_va(hid_t);
                    da.f_rnn_va             = rnn_state ? agx_tensor_gpu_va(rnn_state) : 0ull;
                    da.rnn_state_va         = rnn_state ? agx_tensor_gpu_va(rnn_state) : 0ull;
                    da.out_logits_va        = agx_tensor_gpu_va(final_out);
                    da.out_h_nextn_va       = final_h_nextn ? agx_tensor_gpu_va(final_h_nextn) : 0ull;
                    da.n_blocks             = n_blocks;
                    da.block_drafts         = block_drafts;

                    const uint32_t idx = (uint32_t) st->items.size();
                    st->items.push_back(it);
                    anchors[(size_t) markov_beg] = { idx, 1u };
                    for (size_t e = (size_t) markov_beg; e < n_exec; ++e) {
                        consumed[e] = 1u;
                    }
                    st->stats.fused_dspark_hits++;
                }
            }
        }
    }

    for (size_t e = 0; e < n_exec; ++e) {
        if (consumed[e]) continue;
        struct ggml_tensor * node = cgraph->nodes[st->exec_nodes[e]];

        // --------------------------------------------------------------------
        // Fusion 1 (Wave 3 Upgraded): Q/K/V/R Prep + FWHT + SET_ROWS(F32/F16/Q8_0)
        //   [MUL(clip_scale)] -> (L2_NORM+SCALE | RMS_NORM) -> [MUL(tau)] -> [FWHT64/128] -> [SET_ROWS]
        // --------------------------------------------------------------------
        if (!no_fusion &&
            (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM || node->op == GGML_OP_RMS_NORM)) {
            int32_t fset[8];
            int fset_n = 0;

            const struct ggml_tensor * raw_src   = nullptr;
            const struct ggml_tensor * clip_sc_t = nullptr;
            struct ggml_tensor *       norm_n    = nullptr;
            struct ggml_tensor *       tail_n    = nullptr;
            bool is_l2_clip = false;
            float norm_param = 0.0f;
            bool head_ok = false;

            if (node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 &&
                node->ne[0] > 0 && node->ne[0] <= 128 && node->ne[1] > 0 && node->ne[2] > 0 && node->ne[3] == 1) {
                struct ggml_tensor * l2n = next_single_use_compute(node, false);
                if (l2n && l2n->op == GGML_OP_L2_NORM) {
                    struct ggml_tensor * scn = next_single_use_compute(l2n, false);
                    if (scn && scn->op == GGML_OP_SCALE) {
                        float t0 = 0.0f, s0 = 0.0f, b0 = 0.0f;
                        std::memcpy(&t0, l2n->op_params, sizeof(float));
                        read_scale_params(scn, &s0, &b0);
                        const struct ggml_tensor * a = node->src[0];
                        const struct ggml_tensor * b = node->src[1];
                        if (b0 == 0.0f && t0 > 0.0f && std::fabs(t0 - s0) < 1e-6f && a && b &&
                            a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(a) && ggml_is_contiguous(b)) {
                            const int64_t D = node->ne[0], H = node->ne[1], M = node->ne[2];
                            if (b->ne[0] == D && b->ne[1] == H && b->ne[2] == 1 && b->ne[3] == 1 &&
                                a->ne[0] == D && a->ne[1] == H && a->ne[2] == M && a->ne[3] == 1) {
                                raw_src = a; clip_sc_t = b;
                            } else if (a->ne[0] == D && a->ne[1] == H && a->ne[2] == 1 && a->ne[3] == 1 &&
                                       b->ne[0] == D && b->ne[1] == H && b->ne[2] == M && b->ne[3] == 1) {
                                raw_src = b; clip_sc_t = a;
                            }
                            if (raw_src && clip_sc_t) {
                                norm_n = l2n; tail_n = scn;
                                is_l2_clip = true; norm_param = t0;
                                fset[fset_n++] = (int32_t) e;
                                fset[fset_n++] = st->exec_idx_map.get(l2n);
                                fset[fset_n++] = st->exec_idx_map.get(scn);
                                head_ok = true;
                            }
                        }
                    }
                }
            } else if (node->op == GGML_OP_L2_NORM && node->ne[0] > 0 && node->ne[0] <= 128 &&
                       node->ne[1] > 0 && node->ne[2] > 0 && node->ne[3] == 1) {
                struct ggml_tensor * scn = next_single_use_compute(node, false);
                if (scn && scn->op == GGML_OP_SCALE) {
                    float t0 = 0.0f, s0 = 0.0f, b0 = 0.0f;
                    std::memcpy(&t0, node->op_params, sizeof(float));
                    read_scale_params(scn, &s0, &b0);
                    if (b0 == 0.0f && t0 > 0.0f && std::fabs(t0 - s0) < 1e-6f &&
                        node->src[0] && ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(scn)) {
                        raw_src = node->src[0];
                        norm_n = node; tail_n = scn;
                        is_l2_clip = true; norm_param = t0;
                        fset[fset_n++] = (int32_t) e;
                        fset[fset_n++] = st->exec_idx_map.get(scn);
                        head_ok = true;
                    }
                }
            } else if (node->op == GGML_OP_RMS_NORM && node->ne[0] > 0 && node->ne[0] <= 128 &&
                       node->ne[1] > 0 && node->ne[2] > 0 && node->ne[3] == 1 &&
                       node->src[0] && ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node)) {
                raw_src = node->src[0];
                norm_n = node; tail_n = node;
                is_l2_clip = false;
                std::memcpy(&norm_param, node->op_params, sizeof(float));
                fset[fset_n++] = (int32_t) e;
                head_ok = true;
            }

            if (head_ok) {
                const int64_t D = norm_n->ne[0];
                const int64_t H = norm_n->ne[1];
                const int64_t M = norm_n->ne[2];

                // Optional trailing MUL(tau) where tau is [1, 1, M, 1]
                const struct ggml_tensor * tau_t = nullptr;
                if (struct ggml_tensor * u = next_single_use_compute(tail_n, false)) {
                    if (u->op == GGML_OP_MUL && u->type == GGML_TYPE_F32 && ggml_is_contiguous(u) &&
                        u->ne[0] == D && u->ne[1] == H && u->ne[2] == M && u->ne[3] == 1) {
                        const struct ggml_tensor * other = nullptr;
                        if (strip_reshape(u->src[0]) == tail_n) other = u->src[1];
                        else if (strip_reshape(u->src[1]) == tail_n) other = u->src[0];
                        if (other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                            other->ne[0] == 1 && other->ne[1] == 1 && other->ne[2] == M && other->ne[3] == 1 &&
                            agx_tensor_gpu_va(other) != 0) {
                            tau_t  = other;
                            tail_n = u;
                            fset[fset_n++] = st->exec_idx_map.get(u);
                        }
                    }
                }

                // Optional trailing MUL_MAT(FWHT64/128)
                uint32_t fwht_flag = 0u;
                if (struct ggml_tensor * u = next_single_use_compute(tail_n, false)) {
                    if (u->op == GGML_OP_MUL_MAT &&
                        ggml_get_op_params_i32(u, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                        u->src[1] && strip_reshape(u->src[1]) == tail_n &&
                        u->type == GGML_TYPE_F32 && ggml_is_contiguous(u) &&
                        ggml_nelements(u) == D * H * M) {
                        const int64_t fd = u->src[1]->ne[0];
                        if ((fd == 128 && D == 128) || (fd == 64 && (D == 64 || D == 128))) {
                            fwht_flag = (fd == 128) ? 8u : 4u;
                            tail_n    = u;
                            fset[fset_n++] = st->exec_idx_map.get(u);
                        }
                    }
                }

                // Optional trailing SET_ROWS(F32 / F16 / Q8_0)
                struct ggml_tensor * sr_n = nullptr;
                uint32_t store_mode = 0u;
                if (struct ggml_tensor * u = next_single_use_compute(tail_n, true)) {
                    if (u->op == GGML_OP_SET_ROWS && u->src[0] && u->src[1] &&
                        strip_reshape_fullview(u->src[0]) == tail_n &&
                        u->src[0]->ne[0] == D * H && u->src[0]->ne[1] == M &&
                        u->src[0]->ne[2] == 1 && u->src[0]->ne[3] == 1 &&
                        u->src[1]->ne[0] == M && u->src[1]->ne[1] == 1 && u->src[1]->ne[2] == 1 &&
                        u->ne[2] == 1 && u->ne[3] == 1 &&
                        (u->src[1]->type == GGML_TYPE_I64 || u->src[1]->type == GGML_TYPE_I32)) {
                        if (u->type == GGML_TYPE_F32) store_mode = 1u;
                        else if (u->type == GGML_TYPE_F16) store_mode = 2u;
                        else if (u->type == GGML_TYPE_Q8_0 && (D % 32) == 0) store_mode = 3u;
                        if (store_mode != 0u) {
                            sr_n   = u;
                            tail_n = u;
                            fset[fset_n++] = st->exec_idx_map.get(u);
                        }
                    }
                }

                // Require at least 2 fused ops (so plain RMS_NORM falls through to Fusion 5 or generic!)
                if (fset_n >= 2) {
                    struct ggml_tensor * final_dst = tail_n;
                    const struct ggml_tensor * ids_t = sr_n ? sr_n->src[1] : nullptr;
                    const bool va_ok = (store_mode == 0u)
                        ? (va_same_or_disjoint(final_dst, raw_src) && va_disjoint(final_dst, clip_sc_t) && va_disjoint(final_dst, tau_t))
                        : (va_disjoint(final_dst, raw_src) && va_disjoint(final_dst, clip_sc_t) &&
                           va_disjoint(final_dst, tau_t) && va_disjoint(final_dst, ids_t));
                    if (va_ok && agx_tensor_gpu_va(final_dst) != 0) {
                        agx_va_range all_ins[4];
                        int32_t      all_prods[4];
                        int n_all = 0;
                        all_ins[n_all] = tensor_va_range(raw_src);   all_prods[n_all++] = tensor_prod_idx(raw_src);
                        if (clip_sc_t) { all_ins[n_all] = tensor_va_range(clip_sc_t); all_prods[n_all++] = tensor_prod_idx(clip_sc_t); }
                        if (tau_t)     { all_ins[n_all] = tensor_va_range(tau_t);     all_prods[n_all++] = tensor_prod_idx(tau_t); }
                        if (ids_t)     { all_ins[n_all] = tensor_va_range(ids_t);     all_prods[n_all++] = tensor_prod_idx(ids_t); }

                        agx_va_range extra_ins[3];
                        int n_extra = 0;
                        if (tau_t) extra_ins[n_extra++] = tensor_va_range(tau_t);
                        if (ids_t) extra_ins[n_extra++] = tensor_va_range(ids_t);

                        agx_va_range outs[1]    = { tensor_va_range(final_dst) };
                        int32_t      outs_ex[1] = { st->exec_idx_map.get(final_dst) };
                        const int32_t anc = find_safe_anchor(fset, fset_n, all_ins, all_prods, n_all, extra_ins, n_extra, outs, outs_ex, 1);
                        if (anc >= 0) {
                            prep_norm_fwht_store_push pc{};
                            pc.src_va     = agx_tensor_gpu_va(raw_src);
                            pc.scale_va   = clip_sc_t ? agx_tensor_gpu_va(clip_sc_t) : 0ull;
                            pc.tau_va     = tau_t     ? agx_tensor_gpu_va(tau_t)     : 0ull;
                            pc.ids_va     = ids_t     ? agx_tensor_gpu_va(ids_t)     : 0ull;
                            pc.dst_va     = agx_tensor_gpu_va(final_dst);
                            pc.head_dim   = (uint32_t) D;
                            pc.n_head     = (uint32_t) H;
                            pc.n_tokens   = (uint32_t) M;
                            pc.flags      = (is_l2_clip ? 1u : 2u) | fwht_flag;
                            pc.store_mode = store_mode;
                            pc.ids_is_i64 = (ids_t && ids_t->type == GGML_TYPE_I64) ? 1u : 0u;
                            pc.i_nb0      = ids_t ? (uint32_t) ids_t->nb[0] : 0u;
                            pc.d_nb1      = sr_n  ? (uint32_t) sr_n->nb[1]  : 0u;
                            pc.param      = norm_param;
                            pc.s_nb1      = (uint32_t) D;
                            pc.s_nb2      = (uint32_t) (D * H);

                            agx_exec_item it{};
                            it.kind          = ITEM_PREP_STORE;
                            it.gx            = (pc.n_head + 3u) / 4u;
                            it.gy            = pc.n_tokens;
                            it.gz            = 1u;
                            it.nodes_covered = (uint32_t) fset_n;
                            for (int r = 0; r < n_all; ++r) it.add_read(all_ins[r]);
                            it.add_write(outs[0]);
                            it.set_push(pc);
                            commit_single_item(anc, fset, fset_n, it);

                            st->stats.fused_prep_store_hits++;
                            g_prep_store++;
                            if (is_l2_clip) { st->stats.fused_l2_clip_hits++; g_l2_clip++; }
                            if (fwht_flag)  { st->stats.fused_fwht_hits++; }
                            continue;
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 2: Inkling 2 MoE SiTU Activation (9-op DAG -> 1 k_glu dispatch)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_SCALE && e + 8u < n_exec) {
            struct ggml_tensor * n1 = cgraph->nodes[st->exec_nodes[e + 1u]];
            struct ggml_tensor * n2 = cgraph->nodes[st->exec_nodes[e + 2u]];
            struct ggml_tensor * n3 = cgraph->nodes[st->exec_nodes[e + 3u]];
            struct ggml_tensor * n4 = cgraph->nodes[st->exec_nodes[e + 4u]];
            struct ggml_tensor * n5 = cgraph->nodes[st->exec_nodes[e + 5u]];
            struct ggml_tensor * n6 = cgraph->nodes[st->exec_nodes[e + 6u]];
            struct ggml_tensor * n7 = cgraph->nodes[st->exec_nodes[e + 7u]];
            struct ggml_tensor * n8 = cgraph->nodes[st->exec_nodes[e + 8u]];
            bool any_c = false;
            for (size_t k = 1u; k <= 8u; ++k) if (consumed[e + k]) any_c = true;
            if (!any_c &&
                n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_TANH &&
                n2->op == GGML_OP_SCALE &&
                n3->op == GGML_OP_UNARY && ggml_get_unary_op(n3) == GGML_UNARY_OP_SIGMOID &&
                n4->op == GGML_OP_MUL &&
                n5->op == GGML_OP_SCALE &&
                n6->op == GGML_OP_UNARY && ggml_get_unary_op(n6) == GGML_UNARY_OP_TANH &&
                n7->op == GGML_OP_SCALE &&
                n8->op == GGML_OP_MUL &&
                n3->src[0] == node->src[0] &&
                chain_uses_exact(n1->src[0], node) &&
                chain_uses_exact(n2->src[0], n1) &&
                ((chain_uses_exact(n4->src[0], n2) && chain_uses_exact(n4->src[1], n3)) ||
                 (chain_uses_exact(n4->src[1], n2) && chain_uses_exact(n4->src[0], n3))) &&
                chain_uses_exact(n6->src[0], n5) &&
                chain_uses_exact(n7->src[0], n6) &&
                ((chain_uses_exact(n8->src[0], n4) && chain_uses_exact(n8->src[1], n7)) ||
                 (chain_uses_exact(n8->src[1], n4) && chain_uses_exact(n8->src[0], n7)))) {
                float s0 = 0, b0 = 0, s2 = 0, b2 = 0, s5 = 0, b5 = 0, s7 = 0, b7 = 0;
                read_scale_params(node, &s0, &b0);
                read_scale_params(n2,   &s2, &b2);
                read_scale_params(n5,   &s5, &b5);
                read_scale_params(n7,   &s7, &b7);
                const struct ggml_tensor * g = node->src[0];
                const struct ggml_tensor * u = n5->src[0];
                if (b0 == 0.0f && b2 == 0.0f && b5 == 0.0f && b7 == 0.0f &&
                    s2 > 0.0f && s7 > 0.0f &&
                    std::fabs(s0 * s2 - 1.0f) < 1e-4f && std::fabs(s5 * s7 - 1.0f) < 1e-4f &&
                    g && u && g->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 && n8->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(g, u) && ggml_are_same_shape(g, n8) &&
                    g->nb[0] == sizeof(float) && u->nb[0] == sizeof(float) && ggml_is_contiguous(n8) &&
                    g->ne[3] == 1 && u->ne[3] == 1 &&
                    (g->ne[2] == 1 || g->nb[2] == (size_t) g->ne[1] * g->nb[1]) &&
                    (u->ne[2] == 1 || u->nb[2] == (size_t) u->ne[1] * u->nb[1]) &&
                    agx_tensor_gpu_va(u) != 0 && agx_tensor_gpu_va(n8) != 0 &&
                    va_disjoint(g, n8) && va_disjoint(u, n8)) {
                    glu_push pc{};
                    pc.g_va    = agx_tensor_gpu_va(g);
                    pc.u_va    = agx_tensor_gpu_va(u);
                    pc.d_va    = agx_tensor_gpu_va(n8);
                    pc.ne0     = (uint32_t) n8->ne[0];
                    pc.n_rows  = (uint32_t) ggml_nrows(n8);
                    pc.g_nb1   = (uint32_t) (g->nb[1] / 4);
                    pc.u_nb1   = (uint32_t) (u->nb[1] / 4);
                    pc.d_nb1   = (uint32_t) (n8->nb[1] / 4);
                    pc.glu_op  = 99u;
                    pc.swapped = 0u;
                    pc.alpha   = s2;
                    pc.limit   = s7;

                    int32_t fset[9];
                    for (int k = 0; k < 9; ++k) fset[k] = (int32_t) (e + (size_t) k);
                    agx_exec_item it{};
                    it.kind          = ITEM_GLU;
                    it.gx            = (pc.ne0 + 255u) / 256u;
                    it.gy            = pc.n_rows;
                    it.gz            = 1u;
                    it.nodes_covered = 9u;
                    it.add_read(tensor_va_range(g));
                    it.add_read(tensor_va_range(u));
                    it.add_write(tensor_va_range(n8));
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, 9, it);
                    st->stats.fused_situ_hits++;
                    g_situ++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 3: Inkling 2 Logit Softcap (`SCALE(1/c) -> TANH -> SCALE(c)`)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_SCALE && e + 2u < n_exec &&
            !consumed[e + 1u] && !consumed[e + 2u]) {
            struct ggml_tensor * u_node  = cgraph->nodes[st->exec_nodes[e + 1u]];
            struct ggml_tensor * s2_node = cgraph->nodes[st->exec_nodes[e + 2u]];
            if (u_node->op == GGML_OP_UNARY && ggml_get_unary_op(u_node) == GGML_UNARY_OP_TANH &&
                s2_node->op == GGML_OP_SCALE &&
                chain_uses_exact(u_node->src[0], node) &&
                chain_uses_exact(s2_node->src[0], u_node)) {
                float s1 = 0.0f, b1 = 0.0f, s2 = 0.0f, b2 = 0.0f;
                read_scale_params(node,    &s1, &b1);
                read_scale_params(s2_node, &s2, &b2);
                if (b1 == 0.0f && b2 == 0.0f && s2 > 0.0f && std::fabs(s1 * s2 - 1.0f) < 1e-4f &&
                    ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(s2_node) &&
                    agx_tensor_gpu_va(s2_node) != 0) {
                    int32_t fset[3] = { (int32_t) e, (int32_t) (e + 1u), (int32_t) (e + 2u) };
                    agx_exec_item it{};
                    it.kind          = ITEM_SOFTCAP;
                    it.nodes_covered = 3u;
                    it.va0           = agx_tensor_gpu_va(node->src[0]);
                    it.va1           = agx_tensor_gpu_va(s2_node);
                    it.u0            = (uint32_t) s2_node->ne[0];
                    it.u1            = (uint32_t) ggml_nrows(s2_node);
                    it.f0            = s2;
                    it.add_read(tensor_va_range(node->src[0]));
                    it.add_write(tensor_va_range(s2_node));
                    commit_single_item((int32_t) e, fset, 3, it);
                    st->stats.fused_softcap_hits++;
                    g_softcap++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 4 (Wave 3 Upgraded): Inkling 2 Cross-Pass Rank-64 Controller Gate
        //   + backward CONT(VIEW_3D) absorption on cur/msg
        //   + wave-schedulable B<16 sub-items so Q/K/V controllers run in lockstep waves!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_CONCAT && e + 10u < n_exec &&
            ggml_get_op_params_i32(node, 0) == 1) {
            bool any_c = false;
            for (size_t k = 1u; k <= 10u; ++k) if (consumed[e + k]) any_c = true;
            if (!any_c) {
                struct ggml_tensor * n1  = cgraph->nodes[st->exec_nodes[e + 1u]];
                struct ggml_tensor * n2  = cgraph->nodes[st->exec_nodes[e + 2u]];
                struct ggml_tensor * n3  = cgraph->nodes[st->exec_nodes[e + 3u]];
                struct ggml_tensor * n4  = cgraph->nodes[st->exec_nodes[e + 4u]];
                struct ggml_tensor * n5  = cgraph->nodes[st->exec_nodes[e + 5u]];
                struct ggml_tensor * n6  = cgraph->nodes[st->exec_nodes[e + 6u]];
                struct ggml_tensor * n7  = cgraph->nodes[st->exec_nodes[e + 7u]];
                struct ggml_tensor * n8  = cgraph->nodes[st->exec_nodes[e + 8u]];
                struct ggml_tensor * n9  = cgraph->nodes[st->exec_nodes[e + 9u]];
                struct ggml_tensor * n10 = cgraph->nodes[st->exec_nodes[e + 10u]];
                const struct ggml_tensor * cur = strip_reshape(node->src[0]);
                const struct ggml_tensor * msg = strip_reshape(node->src[1]);
                if (cur && msg && cur != msg &&
                    n1->op == GGML_OP_RMS_NORM &&
                    n2->op == GGML_OP_MUL_MAT &&
                    n3->op == GGML_OP_MUL_MAT &&
                    n4->op == GGML_OP_UNARY && ggml_get_unary_op(n4) == GGML_UNARY_OP_TANH &&
                    n5->op == GGML_OP_MUL &&
                    n6->op == GGML_OP_SUB &&
                    n7->op == GGML_OP_MUL_MAT &&
                    n8->op == GGML_OP_UNARY && ggml_get_unary_op(n8) == GGML_UNARY_OP_TANH &&
                    n9->op == GGML_OP_MUL &&
                    n10->op == GGML_OP_ADD &&
                    chain_uses_exact(n1->src[0], node) &&
                    chain_uses_exact(n2->src[1], n1) &&
                    chain_uses_exact(n3->src[1], n2, 2u) &&
                    chain_uses_exact(n7->src[1], n2, 2u) &&
                    chain_uses_exact(n4->src[0], n3) &&
                    ((chain_uses_exact(n5->src[0], n4) && strip_reshape(n5->src[1]) == cur) ||
                     (chain_uses_exact(n5->src[1], n4) && strip_reshape(n5->src[0]) == cur)) &&
                    strip_reshape(n6->src[0]) == cur && chain_uses_exact(n6->src[1], n5) &&
                    chain_uses_exact(n8->src[0], n7) &&
                    ((chain_uses_exact(n9->src[0], n8) && strip_reshape(n9->src[1]) == msg) ||
                     (chain_uses_exact(n9->src[1], n8) && strip_reshape(n9->src[0]) == msg)) &&
                    ((chain_uses_exact(n10->src[0], n6) && chain_uses_exact(n10->src[1], n9)) ||
                     (chain_uses_exact(n10->src[1], n6) && chain_uses_exact(n10->src[0], n9)))) {

                    const struct ggml_tensor * w_down   = n2->src[0];
                    const struct ggml_tensor * w_forget = n3->src[0];
                    const struct ggml_tensor * w_gain   = n7->src[0];
                    const int64_t n_embd   = node->ne[0];
                    const int64_t n_tokens = node->ne[2];
                    const int64_t rank     = w_down ? w_down->ne[1] : 0;

                    if (node->ne[1] == 2 && node->ne[3] == 1 &&
                        cur->type == GGML_TYPE_F32 && msg->type == GGML_TYPE_F32 && n10->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(cur) && ggml_is_contiguous(msg) && ggml_is_contiguous(n10) &&
                        ggml_nelements(cur) == n_embd * n_tokens &&
                        ggml_nelements(msg) == n_embd * n_tokens &&
                        ggml_nelements(n10) == n_embd * n_tokens &&
                        n_embd > 0 && n_embd <= 3840 && n_tokens > 0 && rank > 0 && rank <= 256 &&
                        w_down && w_forget && w_gain &&
                        w_down->ne[0] == 2 * n_embd && w_forget->ne[0] == rank && w_forget->ne[1] == n_embd &&
                        w_gain->ne[0] == rank && w_gain->ne[1] == n_embd &&
                        agx_tensor_gpu_va(n10) != 0) {

                        struct ggml_tensor * final_dst = n10;
                        const struct ggml_tensor * norm_w = nullptr;
                        float eps_ctrl = 1e-6f, eps_norm = 1e-6f;
                        std::memcpy(&eps_ctrl, n1->op_params, sizeof(float));
                        size_t advance = 10u;

                        if (e + 12u < n_exec && !consumed[e + 11u] && !consumed[e + 12u]) {
                            struct ggml_tensor * n11 = cgraph->nodes[st->exec_nodes[e + 11u]];
                            struct ggml_tensor * n12 = cgraph->nodes[st->exec_nodes[e + 12u]];
                            if (n11->op == GGML_OP_RMS_NORM && n12->op == GGML_OP_MUL &&
                                chain_uses_exact(n11->src[0], n10) && ggml_is_contiguous(n12) &&
                                agx_tensor_gpu_va(n12) != 0) {
                                const struct ggml_tensor * nw = nullptr;
                                if (chain_uses_exact(n12->src[0], n11)) nw = n12->src[1];
                                else if (chain_uses_exact(n12->src[1], n11)) nw = n12->src[0];
                                if (nw && nw->type == GGML_TYPE_F32 && ggml_is_contiguous(nw) &&
                                    nw->ne[0] == n_embd && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
                                    agx_tensor_gpu_va(nw) != 0) {
                                    std::memcpy(&eps_norm, n11->op_params, sizeof(float));
                                    norm_w    = nw;
                                    final_dst = n12;
                                    advance   = 12u;
                                }
                            }
                        }

                        // Wave-schedulable 8x8 MMA + CONT(VIEW_3D)-absorbing controller pipeline
                        if (agx_tensor_gpu_va(n1) != 0 && agx_tensor_gpu_va(n2) != 0 &&
                            agx_tensor_gpu_va(n3) != 0 && agx_tensor_gpu_va(n6) != 0 &&
                            agx_tensor_gpu_va(n7) != 0 &&
                            agx_gemm_supports_mul_mat(n2) && agx_gemm_supports_mul_mat(n3) &&
                            agx_gemm_supports_mul_mat(n7)) {
                            const struct ggml_tensor * cur_act = cur;
                            const struct ggml_tensor * msg_act = msg;
                            uint32_t cur_nb0 = 1u, cur_nb1 = (uint32_t) n_embd;
                            uint32_t msg_nb0 = 1u, msg_nb1 = (uint32_t) n_embd;
                            int32_t ec_cur = -1, ec_msg = -1;

                            auto match_ctrl_cont_view = [&](const struct ggml_tensor * t, uint32_t expected_uses,
                                                            const struct ggml_tensor ** out_v, int32_t * out_ec) -> bool {
                                *out_v  = nullptr;
                                *out_ec = -1;
                                if (!t || t->op != GGML_OP_CONT || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                                const uint32_t uc = st->use_map.get(t);
                                if (uc != 1u && uc != expected_uses) return false;
                                if (uc == 1u) {
                                    struct ggml_tensor * u = st->first_use.get(t);
                                    if (!u || u->op != GGML_OP_RESHAPE || (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                        st->use_map.get(u) != expected_uses) return false;
                                }
                                const struct ggml_tensor * v = t->src[0];
                                if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32) return false;
                                if (v->ne[0] != 1 || v->ne[1] != n_embd || v->ne[2] != n_tokens || v->ne[3] != 1) return false;
                                if ((v->nb[1] & 3u) != 0 || (v->nb[2] & 3u) != 0 || agx_tensor_gpu_va(v) == 0) return false;
                                int32_t ec = st->exec_idx_map.get(t);
                                if (ec < 0) return false;
                                *out_v  = v;
                                *out_ec = ec;
                                return true;
                            };

                            const struct ggml_tensor * cv_cand = nullptr, * mv_cand = nullptr;
                            int32_t ec_c0 = -1, ec_m0 = -1;
                            const bool has_cv = match_ctrl_cont_view(cur, 3u, &cv_cand, &ec_c0);
                            const bool has_mv = match_ctrl_cont_view(msg, 2u, &mv_cand, &ec_m0);
                            if (has_cv && has_mv) {
                                agx_va_range vr_c = tensor_va_range(cv_cand);
                                agx_va_range vr_m = tensor_va_range(mv_cand);
                                if (can_absorb_prev(ec_c0, e, &vr_c, 1, ec_m0) &&
                                    can_absorb_prev(ec_m0, e, &vr_m, 1, ec_c0)) {
                                    cur_act = cv_cand; cur_nb0 = (uint32_t) (cv_cand->nb[1] / 4u); cur_nb1 = (uint32_t) (cv_cand->nb[2] / 4u); ec_cur = ec_c0;
                                    msg_act = mv_cand; msg_nb0 = (uint32_t) (mv_cand->nb[1] / 4u); msg_nb1 = (uint32_t) (mv_cand->nb[2] / 4u); ec_msg = ec_m0;
                                } else {
                                    if (can_absorb_prev(ec_c0, e, &vr_c, 1)) {
                                        cur_act = cv_cand; cur_nb0 = (uint32_t) (cv_cand->nb[1] / 4u); cur_nb1 = (uint32_t) (cv_cand->nb[2] / 4u); ec_cur = ec_c0;
                                    }
                                    if (can_absorb_prev(ec_m0, e, &vr_m, 1)) {
                                        msg_act = mv_cand; msg_nb0 = (uint32_t) (mv_cand->nb[1] / 4u); msg_nb1 = (uint32_t) (mv_cand->nb[2] / 4u); ec_msg = ec_m0;
                                    }
                                }
                            } else if (has_cv) {
                                agx_va_range vr_c = tensor_va_range(cv_cand);
                                if (can_absorb_prev(ec_c0, e, &vr_c, 1)) {
                                    cur_act = cv_cand; cur_nb0 = (uint32_t) (cv_cand->nb[1] / 4u); cur_nb1 = (uint32_t) (cv_cand->nb[2] / 4u); ec_cur = ec_c0;
                                }
                            } else if (has_mv) {
                                agx_va_range vr_m = tensor_va_range(mv_cand);
                                if (can_absorb_prev(ec_m0, e, &vr_m, 1)) {
                                    msg_act = mv_cand; msg_nb0 = (uint32_t) (mv_cand->nb[1] / 4u); msg_nb1 = (uint32_t) (mv_cand->nb[2] / 4u); ec_msg = ec_m0;
                                }
                            }

                            auto dst_ok_with = [&](const struct ggml_tensor * d, const struct ggml_tensor * s, uint32_t nb0) -> bool {
                                return (nb0 > 1u) ? va_disjoint(d, s) : va_same_or_disjoint(d, s);
                            };
                            auto dst_ok_fused = [&](const struct ggml_tensor * d, const struct ggml_tensor * s,
                                                    uint32_t nb0, uint32_t nb1) -> bool {
                                return (nb0 == 1u && nb1 == (uint32_t) n_embd) ? va_same_or_disjoint(d, s) : va_disjoint(d, s);
                            };

                            const size_t n1_bytes = ggml_nbytes(n1);
                            const size_t n2_bytes = ggml_nbytes(n2);
                            const size_t n3_bytes = ggml_nbytes(n3);
                            const size_t n7_bytes = ggml_nbytes(n7);
                            const uint64_t wd_va = agx_tensor_gpu_va(w_down);
                            const uint64_t wf_va = agx_tensor_gpu_va(w_forget);
                            const uint64_t wg_va = agx_tensor_gpu_va(w_gain);
                            const bool can_ctrl_fused =
                                st->ctrl_gate_bo != nullptr && ctrl_gate_bank_B > 0u &&
                                n2_bytes > 0u && n2_bytes <= ctrl_gate_bank_B &&
                                n_tokens >= k_ctrl_fused_min_m && (n_embd & 7) == 0 &&
                                rank >= 8 && rank <= 64 && (rank & 7) == 0 &&
                                w_down->type == GGML_TYPE_F32 && w_forget->type == GGML_TYPE_F32 && w_gain->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(w_down) && ggml_is_contiguous(w_forget) && ggml_is_contiguous(w_gain) &&
                                w_down->ne[2] == 1 && w_down->ne[3] == 1 &&
                                w_forget->ne[2] == 1 && w_forget->ne[3] == 1 &&
                                w_gain->ne[2] == 1 && w_gain->ne[3] == 1 &&
                                wd_va != 0ull && wf_va != 0ull && wg_va != 0ull &&
                                ((wd_va | wf_va | wg_va) & 7ull) == 0ull &&
                                va_disjoint(final_dst, w_forget) && va_disjoint(final_dst, w_gain) &&
                                (!norm_w || va_disjoint(final_dst, norm_w));

                            const bool can_ctrl_pipe =
                                st->ctrl_pipe_bo != nullptr && ctrl_bank_B > 0u &&
                                n1_bytes > 0u && n1_bytes <= ctrl_n1_B &&
                                n2_bytes > 0u && n2_bytes <= ctrl_n2_B &&
                                n3_bytes > 0u && n3_bytes <= ctrl_n3_B &&
                                n7_bytes > 0u && n7_bytes <= ctrl_n7_B &&
                                can_gemm_redirect(n2) && can_gemm_redirect(n3) && can_gemm_redirect(n7) &&
                                n2->src[1] && ggml_is_contiguous(n2->src[1]) && n2->src[1]->view_offs == 0 &&
                                n3->src[1] && ggml_is_contiguous(n3->src[1]) && n3->src[1]->view_offs == 0 &&
                                n7->src[1] && ggml_is_contiguous(n7->src[1]) && n7->src[1]->view_offs == 0;

                            bool can_redir_n7 = st->redirect_tmp_bo &&
                                                n7_bytes > 0u && n7_bytes <= redir_slot_cap_B &&
                                                st->use_map.get(n7) == 1u && can_gemm_redirect(n7);
                            if (can_redir_n7) {
                                bool any_free = false;
                                for (size_t s = 0; s < k_redir_slots; ++s) {
                                    if (!redir_slot_locked[s][e]) { any_free = true; break; }
                                }
                                can_redir_n7 = any_free;
                            }

                            auto check_ctrl_va = [&](const struct ggml_tensor * ca, uint32_t c_nb0, uint32_t c_nb1,
                                                     const struct ggml_tensor * ma, uint32_t m_nb0, uint32_t m_nb1) -> bool {
                                if (can_ctrl_fused &&
                                    dst_ok_fused(final_dst, ca, c_nb0, c_nb1) &&
                                    dst_ok_fused(final_dst, ma, m_nb0, m_nb1)) {
                                    return true;
                                }
                                if (can_ctrl_pipe &&
                                    dst_ok_with(final_dst, ca, c_nb0) &&
                                    dst_ok_with(final_dst, ma, m_nb0)) {
                                    return true;
                                }
                                const bool base_ok =
                                    va_disjoint(n1, ca) && va_disjoint(n1, ma) &&
                                    va_disjoint(n2, ca) && va_disjoint(n2, ma) &&
                                    va_disjoint(n3, ca) && va_disjoint(n3, ma);
                                if (!base_ok) return false;
                                const bool ovlp_redir_ok = can_redir_n7 &&
                                    dst_ok_with(final_dst, ca, c_nb0) &&
                                    dst_ok_with(final_dst, ma, m_nb0) &&
                                    va_same_or_disjoint(final_dst, n3);
                                if (ovlp_redir_ok) return true;
                                return dst_ok_with(n6, ca, c_nb0) && va_disjoint(n6, ma) && va_same_or_disjoint(n6, n3) &&
                                       va_disjoint(n7, n6) && va_disjoint(n7, ma) &&
                                       va_same_or_disjoint(final_dst, n6) && dst_ok_with(final_dst, ma, m_nb0) &&
                                       va_same_or_disjoint(final_dst, n7);
                            };

                            if (!check_ctrl_va(cur_act, cur_nb0, cur_nb1, msg_act, msg_nb0, msg_nb1) && (ec_cur >= 0 || ec_msg >= 0)) {
                                // Try dropping only the conflicting CONT absorption(s) before giving up both
                                if (ec_cur >= 0 && ec_msg >= 0) {
                                    if (check_ctrl_va(cur, 1u, (uint32_t) n_embd, msg_act, msg_nb0, msg_nb1)) {
                                        cur_act = cur; cur_nb0 = 1u; cur_nb1 = (uint32_t) n_embd; ec_cur = -1;
                                    } else if (check_ctrl_va(cur_act, cur_nb0, cur_nb1, msg, 1u, (uint32_t) n_embd)) {
                                        msg_act = msg; msg_nb0 = 1u; msg_nb1 = (uint32_t) n_embd; ec_msg = -1;
                                    } else {
                                        cur_act = cur; cur_nb0 = 1u; cur_nb1 = (uint32_t) n_embd; ec_cur = -1;
                                        msg_act = msg; msg_nb0 = 1u; msg_nb1 = (uint32_t) n_embd; ec_msg = -1;
                                    }
                                } else {
                                    cur_act = cur; cur_nb0 = 1u; cur_nb1 = (uint32_t) n_embd; ec_cur = -1;
                                    msg_act = msg; msg_nb0 = 1u; msg_nb1 = (uint32_t) n_embd; ec_msg = -1;
                                }
                            }

                            const bool va_safe = check_ctrl_va(cur_act, cur_nb0, cur_nb1, msg_act, msg_nb0, msg_nb1);

                            if (va_safe) {
                                if (ec_cur >= 0) {
                                    anchors[(size_t) ec_cur].cnt = 0u;
                                    consumed[(size_t) ec_cur]    = 1u;
                                    st->stats.fused_cont_absorbed++;
                                    g_cont_abs++;
                                }
                                if (ec_msg >= 0) {
                                    anchors[(size_t) ec_msg].cnt = 0u;
                                    consumed[(size_t) ec_msg]    = 1u;
                                    st->stats.fused_cont_absorbed++;
                                    g_cont_abs++;
                                }

                                const uint32_t slice_beg = (uint32_t) st->items.size();
                                const uint32_t extra_cov = (ec_cur >= 0 ? 1u : 0u) + (ec_msg >= 0 ? 1u : 0u);
                                const bool use_ctrl_fused =
                                    can_ctrl_fused &&
                                    dst_ok_fused(final_dst, cur_act, cur_nb0, cur_nb1) &&
                                    dst_ok_fused(final_dst, msg_act, msg_nb0, msg_nb1);
                                const bool use_ctrl_pipe =
                                    !use_ctrl_fused &&
                                    can_ctrl_pipe &&
                                    dst_ok_with(final_dst, cur_act, cur_nb0) &&
                                    dst_ok_with(final_dst, msg_act, msg_nb0);

                                if (use_ctrl_fused) {
                                    // Wave 14 Fused 2-Wave Native-FP32 8x8 Coopmat control():
                                    //   Wave 1: ITEM_CTRL_NORM_DOWN (cur+msg RMSNorm + W_down -> SLC-pinned gate)
                                    //   Wave 2: ITEM_CTRL_UP_MIX    (W_forget & W_gain + mix + optional RMSNorm)
                                    const size_t bank = ctrl_pipe_rr++ % k_ctrl_pipe_banks;
                                    const uint64_t va_n2 = st->ctrl_gate_bo->gpu_va + bank * ctrl_gate_bank_B;
                                    const agx_va_range r_n2 = { va_n2, va_n2 + n2_bytes };
                                    const uint32_t wg_m32 = ((uint32_t) n_tokens + 31u) / 32u;
                                    g_ctrl_pipe++;
                                    g_ctrl_ovlp++;
                                    g_ctrl_f2++;

                                    {
                                        ctrl_norm_down_push ndpc{};
                                        ndpc.cur_va    = agx_tensor_gpu_va(cur_act);
                                        ndpc.msg_va    = agx_tensor_gpu_va(msg_act);
                                        ndpc.w_down_va = wd_va;
                                        ndpc.gate_va   = va_n2;
                                        ndpc.n_embd    = (uint32_t) n_embd;
                                        ndpc.rank      = (uint32_t) rank;
                                        ndpc.n_tokens  = (uint32_t) n_tokens;
                                        ndpc.eps       = eps_ctrl;
                                        ndpc.cur_nb0   = cur_nb0;
                                        ndpc.cur_nb1   = cur_nb1;
                                        ndpc.msg_nb0   = msg_nb0;
                                        ndpc.msg_nb1   = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind          = ITEM_CTRL_NORM_DOWN;
                                        it.gx            = wg_m32;
                                        it.gy            = 1u;
                                        it.gz            = 1u;
                                        it.nodes_covered = 3u + extra_cov;
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_read(tensor_va_range(w_down));
                                        it.add_write(r_n2);
                                        it.set_push(ndpc);
                                        st->items.push_back(it);
                                    }
                                    {
                                        ctrl_up_mix_push umpc{};
                                        umpc.cur_va      = agx_tensor_gpu_va(cur_act);
                                        umpc.msg_va      = agx_tensor_gpu_va(msg_act);
                                        umpc.gate_va     = va_n2;
                                        umpc.w_forget_va = wf_va;
                                        umpc.w_gain_va   = wg_va;
                                        umpc.norm_w_va   = norm_w ? agx_tensor_gpu_va(norm_w) : 0ull;
                                        umpc.out_va      = agx_tensor_gpu_va(final_dst);
                                        umpc.n_embd      = (uint32_t) n_embd;
                                        umpc.rank        = (uint32_t) rank;
                                        umpc.n_tokens    = (uint32_t) n_tokens;
                                        umpc.eps_norm    = eps_norm;
                                        umpc.cur_nb0     = cur_nb0;
                                        umpc.cur_nb1     = cur_nb1;
                                        umpc.msg_nb0     = msg_nb0;
                                        umpc.msg_nb1     = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind          = ITEM_CTRL_UP_MIX;
                                        it.gx            = wg_m32;
                                        it.gy            = 1u;
                                        it.gz            = 1u;
                                        it.nodes_covered = (uint32_t) (advance + 1u - 3u);
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_read(r_n2);
                                        it.add_read(tensor_va_range(w_forget));
                                        it.add_read(tensor_va_range(w_gain));
                                        if (norm_w) it.add_read(tensor_va_range(norm_w));
                                        it.add_write(tensor_va_range(final_dst));
                                        it.set_push(umpc);
                                        st->items.push_back(it);
                                    }
                                } else if (use_ctrl_pipe) {
                                    const size_t bank = ctrl_pipe_rr++ % k_ctrl_pipe_banks;
                                    const uint64_t b0 = st->ctrl_pipe_bo->gpu_va + bank * ctrl_bank_B;
                                    const uint64_t va_n1 = b0;
                                    const uint64_t va_n2 = va_n1 + ctrl_n1_B;
                                    const uint64_t va_n3 = va_n2 + ctrl_n2_B;
                                    const uint64_t va_n7 = va_n3 + ctrl_n3_B;
                                    const agx_va_range r_n1 = { va_n1, va_n1 + n1_bytes };
                                    const agx_va_range r_n2 = { va_n2, va_n2 + n2_bytes };
                                    const agx_va_range r_n3 = { va_n3, va_n3 + n3_bytes };
                                    const agx_va_range r_n7 = { va_n7, va_n7 + n7_bytes };
                                    g_ctrl_pipe++;
                                    g_ctrl_ovlp++;

                                    // Sub-item 1: k_ctrl_norm_cat -> va_n1
                                    {
                                        ctrl_norm_cat_push ncpc{};
                                        ncpc.cur_va   = agx_tensor_gpu_va(cur_act);
                                        ncpc.msg_va   = agx_tensor_gpu_va(msg_act);
                                        ncpc.dst_va   = va_n1;
                                        ncpc.n_embd   = (uint32_t) n_embd;
                                        ncpc.n_tokens = (uint32_t) n_tokens;
                                        ncpc.eps      = eps_ctrl;
                                        ncpc.cur_nb0  = cur_nb0;
                                        ncpc.cur_nb1  = cur_nb1;
                                        ncpc.msg_nb0  = msg_nb0;
                                        ncpc.msg_nb1  = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind          = ITEM_CTRL_NORM_CAT;
                                        it.gx            = 2u;
                                        it.gy            = ncpc.n_tokens;
                                        it.gz            = 1u;
                                        it.nodes_covered = 2u + extra_cov;
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_write(r_n1);
                                        it.set_push(ncpc);
                                        st->items.push_back(it);
                                    }
                                    // Sub-item 2: W_down (n2): va_n1 -> va_n2
                                    {
                                        agx_exec_item it{};
                                        it.kind          = ITEM_GEMM_REDIRECT;
                                        it.node          = n2;
                                        it.va0           = va_n2;
                                        it.va1           = va_n1;
                                        it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n2->src[0]));
                                        it.add_read(r_n1);
                                        it.add_write(r_n2);
                                        st->items.push_back(it);
                                    }
                                    // Sub-item 3: W_forget (n3): va_n2 -> va_n3
                                    {
                                        agx_exec_item it{};
                                        it.kind          = ITEM_GEMM_REDIRECT;
                                        it.node          = n3;
                                        it.va0           = va_n3;
                                        it.va1           = va_n2;
                                        it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n3->src[0]));
                                        it.add_read(r_n2);
                                        it.add_write(r_n3);
                                        st->items.push_back(it);
                                    }
                                    // Sub-item 4: W_gain (n7): va_n2 -> va_n7
                                    {
                                        agx_exec_item it{};
                                        it.kind          = ITEM_GEMM_REDIRECT;
                                        it.node          = n7;
                                        it.va0           = va_n7;
                                        it.va1           = va_n2;
                                        it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n7->src[0]));
                                        it.add_read(r_n2);
                                        it.add_write(r_n7);
                                        st->items.push_back(it);
                                    }
                                    // Sub-item 5: k_ctrl_mix (reads va_n3, va_n7 -> writes final_dst)
                                    {
                                        ctrl_mix_push mpc{};
                                        mpc.cur_va    = agx_tensor_gpu_va(cur_act);
                                        mpc.msg_va    = agx_tensor_gpu_va(msg_act);
                                        mpc.forget_va = va_n3;
                                        mpc.gain_va   = va_n7;
                                        mpc.norm_w_va = norm_w ? agx_tensor_gpu_va(norm_w) : 0ull;
                                        mpc.out_va    = agx_tensor_gpu_va(final_dst);
                                        mpc.n_embd    = (uint32_t) n_embd;
                                        mpc.n_tokens  = (uint32_t) n_tokens;
                                        mpc.eps_norm  = eps_norm;
                                        mpc.mode      = 0u;
                                        mpc.cur_nb0   = cur_nb0; mpc.cur_nb1 = cur_nb1;
                                        mpc.msg_nb0   = msg_nb0; mpc.msg_nb1 = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind = ITEM_CTRL_MIX;
                                        it.gx = mpc.n_tokens; it.gy = 1u; it.gz = 1u;
                                        it.nodes_covered = (uint32_t) (advance + 1u - 5u);
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_read(r_n3);
                                        it.add_read(r_n7);
                                        if (norm_w) it.add_read(tensor_va_range(norm_w));
                                        it.add_write(tensor_va_range(final_dst));
                                        it.set_push(mpc);
                                        st->items.push_back(it);
                                    }
                                } else {
                                // Sub-item 1: k_ctrl_norm_cat -> n1
                                {
                                    ctrl_norm_cat_push ncpc{};
                                    ncpc.cur_va   = agx_tensor_gpu_va(cur_act);
                                    ncpc.msg_va   = agx_tensor_gpu_va(msg_act);
                                    ncpc.dst_va   = agx_tensor_gpu_va(n1);
                                    ncpc.n_embd   = (uint32_t) n_embd;
                                    ncpc.n_tokens = (uint32_t) n_tokens;
                                    ncpc.eps      = eps_ctrl;
                                    ncpc.cur_nb0  = cur_nb0;
                                    ncpc.cur_nb1  = cur_nb1;
                                    ncpc.msg_nb0  = msg_nb0;
                                    ncpc.msg_nb1  = msg_nb1;
                                    agx_exec_item it{};
                                    it.kind          = ITEM_CTRL_NORM_CAT;
                                    it.gx            = 2u;
                                    it.gy            = ncpc.n_tokens;
                                    it.gz            = 1u;
                                    it.nodes_covered = 2u + extra_cov;
                                    it.add_read(tensor_va_range(cur_act));
                                    it.add_read(tensor_va_range(msg_act));
                                    it.add_write(tensor_va_range(n1));
                                    it.set_push(ncpc);
                                    st->items.push_back(it);
                                }
                                // Sub-item 2: W_down (n2)
                                {
                                    agx_exec_item it{};
                                    it.kind          = ITEM_GENERIC_NODE;
                                    it.node          = n2;
                                    it.nodes_covered = 1u;
                                    it.add_read(tensor_va_range(n2->src[0]));
                                    it.add_read(tensor_va_range(n2->src[1]));
                                    it.add_write(tensor_va_range(n2));
                                    st->items.push_back(it);
                                }

                                const bool ovlp_tail_ok =
                                    dst_ok_with(final_dst, cur_act, cur_nb0) &&
                                    dst_ok_with(final_dst, msg_act, msg_nb0) &&
                                    va_same_or_disjoint(final_dst, n3);
                                const bool native_overlap_fg =
                                    ovlp_tail_ok && va_disjoint(n3, n7) &&
                                    va_disjoint(n7, cur_act) && va_disjoint(n7, msg_act) &&
                                    va_same_or_disjoint(final_dst, n7);
                                agx_va_range n7_redir_r = { 0, 0 };
                                const bool use_n7_redir = !native_overlap_fg && ovlp_tail_ok && can_redir_n7 &&
                                                          try_reserve_redir_slot(e, e, n7_bytes, &n7_redir_r);
                                const bool can_overlap_fg = native_overlap_fg || use_n7_redir;
                                if (can_overlap_fg) {
                                    g_ctrl_ovlp++;
                                    {
                                        agx_exec_item it{};
                                        it.kind = ITEM_GENERIC_NODE; it.node = n3; it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n3->src[0]));
                                        it.add_read(tensor_va_range(n3->src[1]));
                                        it.add_write(tensor_va_range(n3));
                                        st->items.push_back(it);
                                    }
                                    {
                                        agx_exec_item it{};
                                        it.kind = use_n7_redir ? ITEM_GEMM_REDIRECT : ITEM_GENERIC_NODE;
                                        it.node = n7;
                                        it.va0  = use_n7_redir ? n7_redir_r.beg : 0ull;
                                        it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n7->src[0]));
                                        it.add_read(tensor_va_range(n7->src[1]));
                                        it.add_write(use_n7_redir ? n7_redir_r : tensor_va_range(n7));
                                        st->items.push_back(it);
                                        if (use_n7_redir) g_redir++;
                                    }
                                    {
                                        ctrl_mix_push mpc{};
                                        mpc.cur_va    = agx_tensor_gpu_va(cur_act);
                                        mpc.msg_va    = agx_tensor_gpu_va(msg_act);
                                        mpc.forget_va = agx_tensor_gpu_va(n3);
                                        mpc.gain_va   = use_n7_redir ? n7_redir_r.beg : agx_tensor_gpu_va(n7);
                                        mpc.norm_w_va = norm_w ? agx_tensor_gpu_va(norm_w) : 0ull;
                                        mpc.out_va    = agx_tensor_gpu_va(final_dst);
                                        mpc.n_embd    = (uint32_t) n_embd;
                                        mpc.n_tokens  = (uint32_t) n_tokens;
                                        mpc.eps_norm  = eps_norm;
                                        mpc.mode      = 0u;
                                        mpc.cur_nb0   = cur_nb0; mpc.cur_nb1 = cur_nb1;
                                        mpc.msg_nb0   = msg_nb0; mpc.msg_nb1 = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind = ITEM_CTRL_MIX;
                                        it.gx = mpc.n_tokens; it.gy = 1u; it.gz = 1u;
                                        it.nodes_covered = (uint32_t) (advance + 1u - 5u);
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_read(tensor_va_range(n3));
                                        it.add_read(use_n7_redir ? n7_redir_r : tensor_va_range(n7));
                                        if (norm_w) it.add_read(tensor_va_range(norm_w));
                                        it.add_write(tensor_va_range(final_dst));
                                        it.set_push(mpc);
                                        st->items.push_back(it);
                                    }
                                } else {
                                    {
                                        agx_exec_item it{};
                                        it.kind = ITEM_GENERIC_NODE; it.node = n3; it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n3->src[0]));
                                        it.add_read(tensor_va_range(n3->src[1]));
                                        it.add_write(tensor_va_range(n3));
                                        st->items.push_back(it);
                                    }
                                    {
                                        ctrl_mix_push fpc{};
                                        fpc.cur_va    = agx_tensor_gpu_va(cur_act);
                                        fpc.forget_va = agx_tensor_gpu_va(n3);
                                        fpc.out_va    = agx_tensor_gpu_va(n6);
                                        fpc.n_embd    = (uint32_t) n_embd;
                                        fpc.n_tokens  = (uint32_t) n_tokens;
                                        fpc.mode      = 1u;
                                        fpc.cur_nb0   = cur_nb0; fpc.cur_nb1 = cur_nb1;
                                        fpc.msg_nb0   = 1u;      fpc.msg_nb1 = (uint32_t) n_embd;
                                        agx_exec_item it{};
                                        it.kind = ITEM_CTRL_MIX;
                                        it.gx = fpc.n_tokens; it.gy = 1u; it.gz = 1u;
                                        it.nodes_covered = 3u;
                                        it.add_read(tensor_va_range(cur_act));
                                        it.add_read(tensor_va_range(n3));
                                        it.add_write(tensor_va_range(n6));
                                        it.set_push(fpc);
                                        st->items.push_back(it);
                                    }
                                    {
                                        agx_exec_item it{};
                                        it.kind = ITEM_GENERIC_NODE; it.node = n7; it.nodes_covered = 1u;
                                        it.add_read(tensor_va_range(n7->src[0]));
                                        it.add_read(tensor_va_range(n7->src[1]));
                                        it.add_write(tensor_va_range(n7));
                                        st->items.push_back(it);
                                    }
                                    {
                                        ctrl_mix_push gpc{};
                                        gpc.cur_va    = agx_tensor_gpu_va(n6);
                                        gpc.msg_va    = agx_tensor_gpu_va(msg_act);
                                        gpc.gain_va   = agx_tensor_gpu_va(n7);
                                        gpc.norm_w_va = norm_w ? agx_tensor_gpu_va(norm_w) : 0ull;
                                        gpc.out_va    = agx_tensor_gpu_va(final_dst);
                                        gpc.n_embd    = (uint32_t) n_embd;
                                        gpc.n_tokens  = (uint32_t) n_tokens;
                                        gpc.eps_norm  = eps_norm;
                                        gpc.mode      = 2u;
                                        gpc.cur_nb0   = 1u;      gpc.cur_nb1 = (uint32_t) n_embd;
                                        gpc.msg_nb0   = msg_nb0; gpc.msg_nb1 = msg_nb1;
                                        agx_exec_item it{};
                                        it.kind = ITEM_CTRL_MIX;
                                        it.gx = gpc.n_tokens; it.gy = 1u; it.gz = 1u;
                                        it.nodes_covered = (uint32_t) (advance + 1u - 8u);
                                        it.add_read(tensor_va_range(n6));
                                        it.add_read(tensor_va_range(msg_act));
                                        it.add_read(tensor_va_range(n7));
                                        if (norm_w) it.add_read(tensor_va_range(norm_w));
                                        it.add_write(tensor_va_range(final_dst));
                                        it.set_push(gpc);
                                        st->items.push_back(it);
                                    }
                                }
                                }

                                anchors[e] = { slice_beg, (uint32_t) (st->items.size() - slice_beg) };
                                for (size_t k = 0; k <= advance; ++k) consumed[e + k] = 1u;
                                st->stats.fused_ctrl_gate_hits++;
                                g_ctrl++;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion W4-5a (Qwen4 QSA Prep + MTP KV-Only):
        //   Path A (11x): Q(RMSNorm->MUL->RoPE) + K(RMSNorm->MUL->RoPE->SET_ROWS) + V(SET_ROWS) -> 1 dispatch!
        //   Path B (MTP KV-only): K(RMSNorm->MUL->RoPE->SET_ROWS) + [V(SET_ROWS)] -> 1 dispatch!
        // --------------------------------------------------------------------
        if (!no_fusion && (w4_mask & 32u) != 0u && node->op == GGML_OP_RMS_NORM &&
            node->type == GGML_TYPE_F32 && node->ne[0] > 0 && node->ne[0] <= 256 &&
            node->ne[3] == 1 && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == sizeof(float) && (node->src[0]->nb[1] & 3u) == 0 && (node->src[0]->nb[2] & 3u) == 0) {
            auto match_rmsnorm_mul_rope = [&](struct ggml_tensor * rn,
                                              const struct ggml_tensor ** out_nw,
                                              struct ggml_tensor ** out_mul,
                                              struct ggml_tensor ** out_rope,
                                              float * out_eps) -> bool {
                if (!rn || rn->op != GGML_OP_RMS_NORM || rn->type != GGML_TYPE_F32 ||
                    rn->ne[3] != 1 || !rn->src[0] || rn->src[0]->type != GGML_TYPE_F32 ||
                    rn->src[0]->nb[0] != sizeof(float) || (rn->src[0]->nb[1] & 3u) != 0 || (rn->src[0]->nb[2] & 3u) != 0) {
                    return false;
                }
                struct ggml_tensor * mn = next_single_use_compute(rn, false);
                if (!mn || mn->op != GGML_OP_MUL || mn->type != GGML_TYPE_F32 || !ggml_are_same_shape(mn, rn)) {
                    return false;
                }
                const struct ggml_tensor * nw = nullptr;
                if (chain_uses_exact(mn->src[0], rn))      nw = mn->src[1];
                else if (chain_uses_exact(mn->src[1], rn)) nw = mn->src[0];
                if (!nw || nw->type != GGML_TYPE_F32 || !ggml_is_contiguous(nw) ||
                    nw->ne[0] != rn->ne[0] || nw->ne[1] != 1 || nw->ne[2] != 1 || nw->ne[3] != 1) {
                    return false;
                }
                struct ggml_tensor * rp = next_single_use_compute(mn, false);
                if (!rp || rp->op != GGML_OP_ROPE || rp->type != GGML_TYPE_F32 ||
                    !rp->src[0] || !rp->src[1] || !chain_uses_exact(rp->src[0], mn) ||
                    rp->ne[0] != rn->ne[0] || rp->ne[1] != rn->ne[1] || rp->ne[2] != rn->ne[2] || rp->ne[3] != 1 ||
                    rp->nb[0] != sizeof(float) || (rp->nb[1] & 3u) != 0 || (rp->nb[2] & 3u) != 0) {
                    return false;
                }
                float ext_f = 0.0f;
                std::memcpy(&ext_f, (const char *) rp->op_params + 28, sizeof(float));
                const int r_mode = ggml_get_op_params_i32(rp, 2);
                const int r_dims = ggml_get_op_params_i32(rp, 1);
                const int r_offs = ggml_get_op_params_i32(rp, 15);
                if (ext_f != 0.0f || (r_mode & ~(2 | 8 | 32)) != 0 ||
                    r_dims <= 0 || (r_dims & 1) != 0 || r_offs < 0 || (r_offs & 1) != 0 ||
                    r_offs + r_dims > rp->ne[0]) {
                    return false;
                }
                std::memcpy(out_eps, rn->op_params, sizeof(float));
                *out_nw   = nw;
                *out_mul  = mn;
                *out_rope = rp;
                return true;
            };
            auto kv_dst_type_code = [](ggml_type t, int64_t D) -> uint32_t {
                if (t == GGML_TYPE_F32) return 0u;
                if (t == GGML_TYPE_F16) return 1u;
                if (t == GGML_TYPE_Q8_0 && (D & 31) == 0) return 2u;
                return 99u;
            };

            const struct ggml_tensor * n0_nw = nullptr;
            struct ggml_tensor * n0_mul = nullptr, * n0_rope = nullptr;
            float n0_eps = 1e-6f;
            if (match_rmsnorm_mul_rope(node, &n0_nw, &n0_mul, &n0_rope, &n0_eps)) {
                const int64_t D = node->ne[0];
                const int64_t M = node->ne[2];
                struct ggml_tensor * n0_sr = next_single_use_compute(n0_rope, true);
                const bool n0_is_k = n0_sr && n0_sr->op == GGML_OP_SET_ROWS &&
                    n0_sr->src[0] && n0_sr->src[1] &&
                    strip_reshape_fullview(n0_sr->src[0]) == n0_rope &&
                    n0_sr->src[0]->ne[0] == D * node->ne[1] && n0_sr->src[0]->ne[1] == M &&
                    n0_sr->src[0]->ne[2] == 1 && n0_sr->src[0]->ne[3] == 1 &&
                    n0_sr->src[1]->ne[0] == M && n0_sr->src[1]->ne[1] == 1 && n0_sr->src[1]->ne[2] == 1 &&
                    n0_sr->ne[2] == 1 && n0_sr->ne[3] == 1 &&
                    (n0_sr->src[1]->type == GGML_TYPE_I64 || n0_sr->src[1]->type == GGML_TYPE_I32) &&
                    kv_dst_type_code(n0_sr->type, D) <= 2u;

                struct ggml_tensor * q_rms = nullptr, * q_mul = nullptr, * q_rope = nullptr;
                const struct ggml_tensor * q_nw = nullptr;
                struct ggml_tensor * k_rms = nullptr, * k_mul = nullptr, * k_rope = nullptr, * sr_k = nullptr;
                const struct ggml_tensor * k_nw = nullptr;
                struct ggml_tensor * sr_v = nullptr;
                float k_eps = n0_eps;

                if (n0_is_k) {
                    k_rms = node; k_nw = n0_nw; k_mul = n0_mul; k_rope = n0_rope; sr_k = n0_sr;
                } else {
                    q_rms = node; q_nw = n0_nw; q_mul = n0_mul; q_rope = n0_rope;
                    const size_t k_lim = std::min(n_exec, e + 32u);
                    for (size_t j = e + 1u; j < k_lim; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op != GGML_OP_RMS_NORM || cand->ne[0] != D || cand->ne[2] != M || cand->ne[3] != 1) continue;
                        const struct ggml_tensor * knw_c = nullptr;
                        struct ggml_tensor * km_c = nullptr, * kr_c = nullptr;
                        float ke_c = 0.0f;
                        if (!match_rmsnorm_mul_rope(cand, &knw_c, &km_c, &kr_c, &ke_c)) continue;
                        if (std::fabs(ke_c - n0_eps) > 1e-9f) continue;
                        if (kr_c->src[1] != q_rope->src[1] || kr_c->src[2] != q_rope->src[2] ||
                            std::memcmp(kr_c->op_params, q_rope->op_params, sizeof(kr_c->op_params)) != 0) continue;
                        struct ggml_tensor * sr_c = next_single_use_compute(kr_c, true);
                        if (sr_c && sr_c->op == GGML_OP_SET_ROWS && sr_c->src[0] && sr_c->src[1] &&
                            strip_reshape_fullview(sr_c->src[0]) == kr_c &&
                            sr_c->src[0]->ne[0] == D * cand->ne[1] && sr_c->src[0]->ne[1] == M &&
                            sr_c->src[0]->ne[2] == 1 && sr_c->src[0]->ne[3] == 1 &&
                            sr_c->src[1]->ne[0] == M && sr_c->src[1]->ne[1] == 1 && sr_c->src[1]->ne[2] == 1 &&
                            sr_c->ne[2] == 1 && sr_c->ne[3] == 1 &&
                            (sr_c->src[1]->type == GGML_TYPE_I64 || sr_c->src[1]->type == GGML_TYPE_I32) &&
                            kv_dst_type_code(sr_c->type, D) <= 2u) {
                            k_rms = cand; k_nw = knw_c; k_mul = km_c; k_rope = kr_c; sr_k = sr_c; k_eps = ke_c;
                            break;
                        }
                    }
                }

                if (k_rms && sr_k) {
                    const int64_t Hkv = k_rms->ne[1];
                    const int32_t e_srk = st->exec_idx_map.get(sr_k);
                    const size_t v_beg = (e_srk > 4) ? (size_t) (e_srk - 4) : 0u;
                    const size_t v_end = std::min(n_exec, (size_t) e_srk + 8u);
                    for (size_t j = v_beg; j < v_end; ++j) {
                        if (consumed[j] || (int32_t) j == e_srk) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_SET_ROWS && cand->src[0] && cand->src[1] &&
                            cand->src[0]->type == GGML_TYPE_F32 &&
                            cand->src[0]->ne[0] == D * Hkv && cand->src[0]->ne[1] == M &&
                            cand->src[0]->ne[2] == 1 && cand->src[0]->ne[3] == 1 &&
                            cand->src[0]->nb[0] == sizeof(float) && (cand->src[0]->nb[1] & 3u) == 0 &&
                            cand->src[1]->ne[0] == M && cand->src[1]->ne[1] == 1 && cand->src[1]->ne[2] == 1 &&
                            cand->ne[2] == 1 && cand->ne[3] == 1 &&
                            (cand->src[1]->type == GGML_TYPE_I64 || cand->src[1]->type == GGML_TYPE_I32) &&
                            kv_dst_type_code(cand->type, D) <= 2u &&
                            va_disjoint(cand, sr_k) &&
                            (!q_rope || va_disjoint(cand, q_rope))) {
                            if ((size_t) j > e) {
                                sr_v = cand;
                                break;
                            }
                        }
                    }

                    const struct ggml_tensor * q_src  = q_rms ? q_rms->src[0] : nullptr;
                    const struct ggml_tensor * k_src  = k_rms->src[0];
                    const struct ggml_tensor * v_src  = sr_v ? sr_v->src[0] : nullptr;
                    const struct ggml_tensor * k_idxs = sr_k->src[1];
                    const struct ggml_tensor * v_idxs = sr_v ? sr_v->src[1] : nullptr;
                    const struct ggml_tensor * pos_t  = k_rope->src[1];
                    const struct ggml_tensor * freq_t = k_rope->src[2];

                    const bool va_ok =
                        va_disjoint(sr_k, k_src) && va_disjoint(sr_k, k_nw) && va_disjoint(sr_k, k_idxs) &&
                        va_disjoint(sr_k, pos_t) && va_disjoint(sr_k, freq_t) &&
                        va_disjoint(sr_k, q_src) && va_disjoint(sr_k, v_src) &&
                        (!sr_v || (va_disjoint(sr_v, v_src) && va_disjoint(sr_v, v_idxs) && va_disjoint(sr_v, k_src) &&
                                   va_disjoint(sr_v, q_src) && va_disjoint(sr_v, pos_t))) &&
                        (!q_rope || (va_disjoint(q_rope, q_src) && va_disjoint(q_rope, q_nw) && va_disjoint(q_rope, k_src) &&
                                     va_disjoint(q_rope, k_nw) && va_disjoint(q_rope, v_src) && va_disjoint(q_rope, pos_t) &&
                                     va_disjoint(q_rope, freq_t) && va_disjoint(q_rope, sr_k) && va_disjoint(q_rope, sr_v)));

                    if (va_ok) {
                        int32_t fset[8];
                        int fn = 0;
                        if (q_rms) {
                            fset[fn++] = st->exec_idx_map.get(q_rms);
                            fset[fn++] = st->exec_idx_map.get(q_mul);
                            fset[fn++] = st->exec_idx_map.get(q_rope);
                        }
                        fset[fn++] = st->exec_idx_map.get(k_rms);
                        fset[fn++] = st->exec_idx_map.get(k_mul);
                        fset[fn++] = st->exec_idx_map.get(k_rope);
                        fset[fn++] = e_srk;
                        if (sr_v) fset[fn++] = st->exec_idx_map.get(sr_v);

                        agx_va_range all_ins[9];
                        int32_t      all_prods[9];
                        int n_ins = 0;
                        auto add_qi = [&](const struct ggml_tensor * t) {
                            if (t && n_ins < 9) {
                                all_ins[n_ins]   = tensor_va_range(t);
                                all_prods[n_ins] = tensor_prod_idx(t);
                                n_ins++;
                            }
                        };
                        add_qi(q_src); add_qi(q_nw);
                        add_qi(k_src); add_qi(k_nw); add_qi(k_idxs);
                        add_qi(v_src); add_qi(v_idxs);
                        add_qi(pos_t); add_qi(freq_t);

                        agx_va_range extra_ins[9];
                        int n_extra = 0;
                        for (int r = 0; r < n_ins; ++r) {
                            if (all_prods[r] >= (int32_t) e) {
                                extra_ins[n_extra++] = all_ins[r];
                            }
                        }

                        agx_va_range outs[3];
                        int32_t      outs_ex[3];
                        int n_outs = 0;
                        if (q_rope) { outs[n_outs] = tensor_va_range(q_rope); outs_ex[n_outs++] = st->exec_idx_map.get(q_rope); }
                        outs[n_outs] = tensor_va_range(sr_k); outs_ex[n_outs++] = e_srk;
                        if (sr_v)   { outs[n_outs] = tensor_va_range(sr_v);   outs_ex[n_outs++] = st->exec_idx_map.get(sr_v); }

                        const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                             extra_ins, n_extra, outs, outs_ex, n_outs);
                        if (anc >= 0) {
                            qsa_prep_push pc{};
                            pc.q_src_va    = q_src  ? agx_tensor_gpu_va(q_src)  : 0ull;
                            pc.q_norm_w_va = q_nw   ? agx_tensor_gpu_va(q_nw)   : 0ull;
                            pc.q_dst_va    = q_rope ? agx_tensor_gpu_va(q_rope) : 0ull;
                            pc.k_src_va    = agx_tensor_gpu_va(k_src);
                            pc.k_norm_w_va = agx_tensor_gpu_va(k_nw);
                            pc.k_cache_va  = agx_tensor_gpu_va(sr_k);
                            pc.k_idxs_va   = agx_tensor_gpu_va(k_idxs);
                            pc.v_src_va    = v_src  ? agx_tensor_gpu_va(v_src)  : 0ull;
                            pc.v_cache_va  = sr_v   ? agx_tensor_gpu_va(sr_v)   : 0ull;
                            pc.v_idxs_va   = v_idxs ? agx_tensor_gpu_va(v_idxs) : 0ull;
                            pc.pos_va      = agx_tensor_gpu_va(pos_t);
                            pc.freq_va     = freq_t ? agx_tensor_gpu_va(freq_t) : 0ull;
                            pc.head_dim    = (uint32_t) D;
                            pc.n_hq        = q_rms ? (uint32_t) q_rms->ne[1] : 0u;
                            pc.n_hkv       = (uint32_t) Hkv;
                            pc.n_tokens    = (uint32_t) M;
                            if (q_src) {
                                pc.qs_nb1  = (uint32_t) (q_src->nb[1] / 4u);
                                pc.qs_nb2  = (uint32_t) (q_src->nb[2] / 4u);
                                pc.qd_nb1  = (uint32_t) (q_rope->nb[1] / 4u);
                                pc.qd_nb2  = (uint32_t) (q_rope->nb[2] / 4u);
                            }
                            pc.ks_nb1      = (uint32_t) (k_src->nb[1] / 4u);
                            pc.ks_nb2      = (uint32_t) (k_src->nb[2] / 4u);
                            if (v_src) {
                                pc.vs_nb1  = (uint32_t) D;
                                pc.vs_nb2  = (uint32_t) (v_src->nb[1] / 4u);
                            }
                            pc.kc_nb1      = (uint32_t) sr_k->nb[1];
                            pc.kc_nb2      = (uint32_t) ggml_row_size(sr_k->type, D);
                            if (sr_v) {
                                pc.vc_nb1  = (uint32_t) sr_v->nb[1];
                                pc.vc_nb2  = (uint32_t) ggml_row_size(sr_v->type, D);
                            }
                            pc.k_ids_nb0   = (uint32_t) k_idxs->nb[0];
                            pc.v_ids_nb0   = v_idxs ? (uint32_t) v_idxs->nb[0] : 0u;
                            pc.n_dims      = (uint32_t) ggml_get_op_params_i32(k_rope, 1);
                            pc.rope_mode   = (uint32_t) ggml_get_op_params_i32(k_rope, 2);
                            pc.n_offs      = (uint32_t) ggml_get_op_params_i32(k_rope, 15);
                            pc.sec0        = (uint32_t) ggml_get_op_params_i32(k_rope, 11);
                            pc.sec1        = (uint32_t) ggml_get_op_params_i32(k_rope, 12);
                            pc.sec2        = (uint32_t) ggml_get_op_params_i32(k_rope, 13);
                            pc.sec3        = (uint32_t) ggml_get_op_params_i32(k_rope, 14);
                            float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                            std::memcpy(&freq_base,   (const char *) k_rope->op_params + 20, sizeof(float));
                            std::memcpy(&freq_scale,  (const char *) k_rope->op_params + 24, sizeof(float));
                            std::memcpy(&attn_factor, (const char *) k_rope->op_params + 32, sizeof(float));
                            pc.theta_scale = std::pow(freq_base, -2.0f / (float) pc.n_dims);
                            pc.freq_scale  = freq_scale;
                            pc.attn_factor = attn_factor;
                            pc.norm_eps    = k_eps;
                            pc.k_dst_type  = kv_dst_type_code(sr_k->type, D);
                            pc.v_dst_type  = sr_v ? kv_dst_type_code(sr_v->type, D) : 0u;
                            pc.ids_flags   = ((k_idxs->type == GGML_TYPE_I64) ? 1u : 0u) |
                                             ((v_idxs && v_idxs->type == GGML_TYPE_I64) ? 2u : 0u);

                            agx_exec_item it{};
                            it.kind          = ITEM_QSA_PREP;
                            it.gx            = pc.n_hq + pc.n_hkv + (sr_v ? pc.n_hkv : 0u);
                            it.gy            = pc.n_tokens;
                            it.gz            = 1u;
                            it.nodes_covered = (uint32_t) fn;
                            for (int r = 0; r < n_ins; ++r)  it.add_read(all_ins[r]);
                            for (int ow = 0; ow < n_outs; ++ow) it.add_write(outs[ow]);
                            it.set_push(pc);
                            commit_single_item(anc, fset, fn, it);
                            g_qsa_p++;
                            continue;
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 5 (Wave 3 + Qwen4 Upgraded):
        //   5a: `[CONT(VIEW_3D)] -> RMS_NORM -> MUL(1D/2D w) [-> SIGMOID(z) -> MUL]`
        //   5b: `RMS_NORM -> SCALE(s, 0)` (e.g. GDN L2_NORM)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_RMS_NORM && e + 1u < n_exec && !consumed[e + 1u]) {
            struct ggml_tensor * mul_node = cgraph->nodes[st->exec_nodes[e + 1u]];
            if (mul_node->op == GGML_OP_MUL && mul_node->type == GGML_TYPE_F32 &&
                mul_node->nb[0] == sizeof(float) && agx_tensor_gpu_va(mul_node) != 0) {
                const struct ggml_tensor * w = nullptr;
                if (chain_uses_exact(mul_node->src[0], node))      w = mul_node->src[1];
                else if (chain_uses_exact(mul_node->src[1], node)) w = mul_node->src[0];
                if (w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                    w->ne[0] == node->ne[0] && (w->ne[1] == 1 || w->ne[1] == node->ne[1]) &&
                    w->ne[2] == 1 && w->ne[3] == 1 &&
                    ggml_are_same_shape(node, mul_node) && agx_tensor_gpu_va(w) != 0) {
                    const struct ggml_tensor * a = node->src[0];
                    uint32_t nb00 = 1u;
                    uint32_t nb01 = (uint32_t) (a->nb[1] / 4u);
                    uint32_t nb02 = (uint32_t) (a->nb[2] / 4u);
                    uint32_t nb03 = (uint32_t) (a->nb[3] / 4u);
                    const struct ggml_tensor * a_act = a;
                    int32_t ec_cont = -1;

                    if (node->ne[2] == 1 && node->ne[3] == 1) {
                        const struct ggml_tensor * a_cont = strip_reshape(a);
                        const struct ggml_tensor * v = nullptr;
                        uint32_t v_nb0 = 1u, v_nb1 = 0u;
                        int32_t ec = -1;
                        if (match_cont_view3d(a_cont, node->ne[0], node->ne[1], &v, &v_nb0, &v_nb1, &ec)) {
                            agx_va_range vr = tensor_va_range(v);
                            if (can_absorb_prev(ec, e, &vr, 1) && (v_nb0 == 1u ? va_same_or_disjoint(mul_node, v) : va_disjoint(mul_node, v))) {
                                a_act = v;
                                nb00  = v_nb0;
                                nb01  = v_nb1;
                                nb02  = 0u;
                                nb03  = 0u;
                                ec_cont = ec;
                            }
                        }
                    }

                    auto rms_row_va_ok = [&](const struct ggml_tensor * dst_t, const struct ggml_tensor * src_t) -> bool {
                        if (va_disjoint(dst_t, src_t)) return true;
                        return ec_cont < 0 && node->ne[0] <= 4096 &&
                               ggml_is_contiguous(src_t) && ggml_is_contiguous(dst_t) &&
                               src_t->nb[0] == dst_t->nb[0] && src_t->nb[1] == dst_t->nb[1] &&
                               src_t->nb[2] == dst_t->nb[2] && src_t->nb[3] == dst_t->nb[3] &&
                               agx_tensor_gpu_va(dst_t) == agx_tensor_gpu_va(src_t);
                    };

                    // Check optional trailing `SIGMOID(z) -> MUL(normalized, sig_z)` (e.g. Qwen4 GDN build_norm_gated)
                    struct ggml_tensor *       dst_node = mul_node;
                    const struct ggml_tensor * z_t      = nullptr;
                    int32_t fset[4] = { (int32_t) e, (int32_t) (e + 1u), -1, -1 };
                    int     fn      = 2;
                    int32_t anc     = (int32_t) e;

                    if (ec_cont < 0) {
                        struct ggml_tensor * gmul = next_single_use_compute(mul_node, false);
                        if (gmul && gmul->op == GGML_OP_MUL && gmul->type == GGML_TYPE_F32 &&
                            gmul->nb[0] == sizeof(float) && ggml_are_same_shape(mul_node, gmul) &&
                            agx_tensor_gpu_va(gmul) != 0) {
                            const struct ggml_tensor * other_leaf =
                                chain_uses_exact(gmul->src[0], mul_node) ? gmul->src[1] :
                                (chain_uses_exact(gmul->src[1], mul_node) ? gmul->src[0] : nullptr);
                            const struct ggml_tensor * sig_n = other_leaf ? strip_reshape(other_leaf) : nullptr;
                            if (sig_n && sig_n->op == GGML_OP_UNARY &&
                                ggml_get_unary_op(sig_n) == GGML_UNARY_OP_SIGMOID &&
                                chain_uses_exact(other_leaf, sig_n) && sig_n->src[0]) {
                                const struct ggml_tensor * zcand = sig_n->src[0];
                                const int32_t e_sig  = st->exec_idx_map.get(sig_n);
                                const int32_t e_gmul = st->exec_idx_map.get(gmul);
                                if (e_sig > (int32_t) (e + 1u) && e_gmul > e_sig &&
                                    !consumed[(size_t) e_sig] && !consumed[(size_t) e_gmul] &&
                                    zcand->type == GGML_TYPE_F32 && zcand->nb[0] == sizeof(float) &&
                                    (zcand->nb[1] & 3u) == 0 && (zcand->nb[2] & 3u) == 0 && (zcand->nb[3] & 3u) == 0 &&
                                    ggml_are_same_shape(zcand, gmul) && agx_tensor_gpu_va(zcand) != 0 &&
                                    va_disjoint(gmul, w) && va_disjoint(gmul, zcand) &&
                                    rms_row_va_ok(gmul, a_act)) {
                                    int32_t cand_fset[4] = { (int32_t) e, (int32_t) (e + 1u), e_sig, e_gmul };
                                    agx_va_range all_ins[3] = { tensor_va_range(a_act), tensor_va_range(w), tensor_va_range(zcand) };
                                    int32_t all_prods[3]    = { tensor_prod_idx(a_act), tensor_prod_idx(w), tensor_prod_idx(zcand) };
                                    agx_va_range extra_ins[2] = { tensor_va_range(w), tensor_va_range(zcand) };
                                    agx_va_range outs[1]    = { tensor_va_range(gmul) };
                                    int32_t outs_ex[1]      = { e_gmul };
                                    const int32_t cand_anc = find_safe_anchor(cand_fset, 4, all_ins, all_prods, 3,
                                                                              extra_ins, 2, outs, outs_ex, 1);
                                    if (cand_anc >= 0) {
                                        dst_node = gmul;
                                        z_t      = zcand;
                                        fset[2]  = e_sig;
                                        fset[3]  = e_gmul;
                                        fn       = 4;
                                        anc      = cand_anc;
                                    }
                                }
                            }
                        }
                    }

                    if (!z_t && (!va_disjoint(dst_node, w) ||
                                 (ec_cont < 0 && !rms_row_va_ok(dst_node, a_act)))) {
                        anc = -1;
                    }
                    if (anc < 0) {
                        // Fall through cleanly if dst_node aliases a_act/w at a non-identical layout
                    } else {
                    if (ec_cont >= 0) {
                        anchors[(size_t) ec_cont].cnt = 0u;
                        consumed[(size_t) ec_cont]    = 1u;
                        st->stats.fused_cont_absorbed++;
                        g_cont_abs++;
                    }

                    row_reduce_push pc{};
                    pc.a_va  = agx_tensor_gpu_va(a_act);
                    pc.d_va  = agx_tensor_gpu_va(dst_node);
                    pc.w_va  = agx_tensor_gpu_va(w);
                    pc.z_va  = z_t ? agx_tensor_gpu_va(z_t) : 0ull;
                    pc.ne0   = (uint32_t) node->ne[0]; pc.ne1 = (uint32_t) node->ne[1];
                    pc.ne2   = (uint32_t) node->ne[2]; pc.ne3 = (uint32_t) node->ne[3];
                    pc.nb01  = nb01; pc.nb02 = nb02; pc.nb03 = nb03;
                    pc.nb1   = (uint32_t) (dst_node->nb[1] / 4u);
                    pc.nb2   = (uint32_t) (dst_node->nb[2] / 4u);
                    pc.nb3   = (uint32_t) (dst_node->nb[3] / 4u);
                    std::memcpy(&pc.eps, node->op_params, sizeof(float));
                    pc.op_kind = 0u;
                    pc.nb00    = nb00;
                    pc.w_nb1   = (w->ne[1] > 1) ? (uint32_t) (w->nb[1] / 4u) : 0u;
                    if (z_t) {
                        pc.nbz1 = (uint32_t) (z_t->nb[1] / 4u);
                        pc.nbz2 = (uint32_t) (z_t->nb[2] / 4u);
                        pc.nbz3 = (uint32_t) (z_t->nb[3] / 4u);
                    }

                    agx_exec_item it{};
                    it.kind          = ITEM_ROW_REDUCE;
                    it.gx            = pc.ne1 * pc.ne2 * pc.ne3;
                    it.gy            = 1u;
                    it.gz            = 1u;
                    it.nodes_covered = (uint32_t) fn + (ec_cont >= 0 ? 1u : 0u);
                    it.add_read(tensor_va_range(a_act));
                    it.add_read(tensor_va_range(w));
                    if (z_t) it.add_read(tensor_va_range(z_t));
                    it.add_write(tensor_va_range(dst_node));
                    it.set_push(pc);
                    commit_single_item(anc, fset, fn, it);
                    st->stats.fused_rms_mul_hits++;
                    g_rms_mul++;
                    if (z_t) g_rms_gated++;
                    continue;
                    }
                }
            } else if (mul_node->op == GGML_OP_SCALE && mul_node->type == GGML_TYPE_F32 &&
                       mul_node->nb[0] == sizeof(float) && chain_uses_exact(mul_node->src[0], node) &&
                       ggml_are_same_shape(node, mul_node) && agx_tensor_gpu_va(mul_node) != 0) {
                float sc_v = 0.0f, bi_v = 0.0f;
                read_scale_params(mul_node, &sc_v, &bi_v);
                const struct ggml_tensor * a = node->src[0];
                const bool rms_sc_va_ok = va_disjoint(mul_node, a) ||
                    (node->ne[0] <= 4096 && ggml_is_contiguous(a) && ggml_is_contiguous(mul_node) &&
                     a->nb[0] == mul_node->nb[0] && a->nb[1] == mul_node->nb[1] &&
                     a->nb[2] == mul_node->nb[2] && a->nb[3] == mul_node->nb[3] &&
                     agx_tensor_gpu_va(mul_node) == agx_tensor_gpu_va(a));
                if (bi_v == 0.0f && sc_v != 0.0f && rms_sc_va_ok) {
                    row_reduce_push pc{};
                    pc.a_va    = agx_tensor_gpu_va(a);
                    pc.d_va    = agx_tensor_gpu_va(mul_node);
                    pc.ne0     = (uint32_t) node->ne[0]; pc.ne1 = (uint32_t) node->ne[1];
                    pc.ne2     = (uint32_t) node->ne[2]; pc.ne3 = (uint32_t) node->ne[3];
                    pc.nb01    = (uint32_t) (a->nb[1] / 4u);
                    pc.nb02    = (uint32_t) (a->nb[2] / 4u);
                    pc.nb03    = (uint32_t) (a->nb[3] / 4u);
                    pc.nb1     = (uint32_t) (mul_node->nb[1] / 4u);
                    pc.nb2     = (uint32_t) (mul_node->nb[2] / 4u);
                    pc.nb3     = (uint32_t) (mul_node->nb[3] / 4u);
                    std::memcpy(&pc.eps, node->op_params, sizeof(float));
                    pc.op_kind = 0u;
                    pc.scale   = sc_v;
                    pc.nb00    = 1u;

                    int32_t fset[2] = { (int32_t) e, (int32_t) (e + 1u) };
                    agx_exec_item it{};
                    it.kind          = ITEM_ROW_REDUCE;
                    it.gx            = pc.ne1 * pc.ne2 * pc.ne3;
                    it.gy            = 1u;
                    it.gz            = 1u;
                    it.nodes_covered = 2u;
                    it.add_read(tensor_va_range(a));
                    it.add_write(tensor_va_range(mul_node));
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, 2, it);
                    st->stats.fused_rms_mul_hits++;
                    g_rms_mul++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 6: Residual + Scale (`ADD -> SCALE`)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_ADD && e + 1u < n_exec && !consumed[e + 1u]) {
            struct ggml_tensor * sc_node = cgraph->nodes[st->exec_nodes[e + 1u]];
            if (sc_node->op == GGML_OP_SCALE && chain_uses_exact(sc_node->src[0], node) &&
                ggml_are_same_shape(node, sc_node) && agx_tensor_gpu_va(sc_node) != 0) {
                const auto * a = node->src[0];
                const auto * b = node->src[1];
                auto add_sc_va_ok = [&](const struct ggml_tensor * s) -> bool {
                    if (va_disjoint(sc_node, s)) return true;
                    return ggml_are_same_shape(s, sc_node) && ggml_is_contiguous(s) && ggml_is_contiguous(sc_node) &&
                           agx_tensor_gpu_va(s) == agx_tensor_gpu_va(sc_node);
                };
                if (!add_sc_va_ok(a) || !add_sc_va_ok(b)) {
                    // Fall through to generic ADD + SCALE if sc_node aliases a/b with non-identical layout
                } else {
                bin_op_push pc{};
                pc.a_va = agx_tensor_gpu_va(a);
                pc.b_va = agx_tensor_gpu_va(b);
                pc.d_va = agx_tensor_gpu_va(sc_node);
                pc.ne0  = (uint32_t) sc_node->ne[0]; pc.ne1  = (uint32_t) sc_node->ne[1];
                pc.ne2  = (uint32_t) sc_node->ne[2]; pc.ne3  = (uint32_t) sc_node->ne[3];
                pc.ne00 = (uint32_t) a->ne[0];       pc.ne01 = (uint32_t) a->ne[1];
                pc.ne02 = (uint32_t) a->ne[2];       pc.ne03 = (uint32_t) a->ne[3];
                pc.ne10 = (uint32_t) b->ne[0];       pc.ne11 = (uint32_t) b->ne[1];
                pc.ne12 = (uint32_t) b->ne[2];       pc.ne13 = (uint32_t) b->ne[3];
                pc.nb00 = (uint32_t) (a->nb[0] / 4); pc.nb01 = (uint32_t) (a->nb[1] / 4);
                pc.nb02 = (uint32_t) (a->nb[2] / 4); pc.nb03 = (uint32_t) (a->nb[3] / 4);
                pc.nb10 = (uint32_t) (b->nb[0] / 4); pc.nb11 = (uint32_t) (b->nb[1] / 4);
                pc.nb12 = (uint32_t) (b->nb[2] / 4); pc.nb13 = (uint32_t) (b->nb[3] / 4);
                pc.nb0  = (uint32_t) (sc_node->nb[0] / 4); pc.nb1 = (uint32_t) (sc_node->nb[1] / 4);
                pc.nb2  = (uint32_t) (sc_node->nb[2] / 4); pc.nb3 = (uint32_t) (sc_node->nb[3] / 4);
                pc.op_kind = 4u;
                pc.total   = (uint32_t) ggml_nelements(sc_node);
                read_scale_params(sc_node, &pc.p0, &pc.p1);
                const bool vec4_ok = ggml_are_same_shape(a, b) && ggml_are_same_shape(a, sc_node) &&
                                     ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(sc_node) &&
                                     (pc.total & 3u) == 0u && ((pc.a_va | pc.b_va | pc.d_va) & 15ull) == 0ull;
                if (vec4_ok) pc.op_kind |= 0x100u;

                int32_t fset[2] = { (int32_t) e, (int32_t) (e + 1u) };
                agx_exec_item it{};
                it.kind = ITEM_BIN_OP;
                it.gx = vec4_ok ? (((pc.total >> 2u) + 255u) / 256u) : ((pc.total + 255u) / 256u);
                it.gy = 1u; it.gz = 1u;
                it.nodes_covered = 2u;
                it.add_read(tensor_va_range(a));
                it.add_read(tensor_va_range(b));
                it.add_write(tensor_va_range(sc_node));
                it.set_push(pc);
                commit_single_item((int32_t) e, fset, 2, it);
                st->stats.fused_add_scale_hits++;
                g_add_sc++;
                continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 11A (Wave 3 + Qwen4 Upgraded): Full MoE Router
        //   (SIGMOID | SOFT_MAX) -> [ADD(bias)] -> ARGSORT(DESC) -> VIEW(K) -> GET_ROWS
        //   -> SUM_ROWS -> (SCALE_BIAS | CLAMP(min, +inf)) -> DIV [+ SCALE]
        // --------------------------------------------------------------------
        if (!no_fusion &&
            ((node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) ||
             (node->op == GGML_OP_SOFT_MAX && !node->src[1] && !node->src[2])) &&
            node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
            node->ne[0] > 0 && node->ne[0] <= 512 && node->ne[2] == 1 && node->ne[3] == 1 &&
            st->use_map.get(node) == 2u && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const bool is_softmax_rtr = (node->op == GGML_OP_SOFT_MAX);
            bool sm_params_ok = true;
            if (is_softmax_rtr) {
                float sm_s = 1.0f, sm_mb = 0.0f;
                std::memcpy(&sm_s, node->op_params, sizeof(float));
                std::memcpy(&sm_mb, (const char *) node->op_params + 4, sizeof(float));
                sm_params_ok = (sm_s == 1.0f && sm_mb == 0.0f);
            }
            const int64_t n_exp    = node->ne[0];
            const int64_t n_tokens = node->ne[1];
            const struct ggml_tensor * logits = node->src[0];

            struct ggml_tensor * add_b   = nullptr;
            const struct ggml_tensor * bias_t = nullptr;
            struct ggml_tensor * argsort = nullptr;
            struct ggml_tensor * get_r   = nullptr;
            const size_t w_end = sm_params_ok ? std::min(n_exec, e + 12u) : 0u;
            for (size_t j = e + 1u; j < w_end; ++j) {
                if (consumed[j]) continue;
                struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                if (!add_b && !argsort && cand->op == GGML_OP_ADD &&
                    (cand->src[0] == node || cand->src[1] == node)) {
                    const struct ggml_tensor * ob = (cand->src[0] == node) ? cand->src[1] : cand->src[0];
                    if (ob && ob->type == GGML_TYPE_F32 && ggml_is_contiguous(ob) &&
                        ob->ne[0] == n_exp && ob->ne[1] == 1 && ob->ne[2] == 1 && ob->ne[3] == 1) {
                        add_b  = cand;
                        bias_t = ob;
                    }
                } else if (!argsort && cand->op == GGML_OP_ARGSORT &&
                           ggml_get_op_params_i32(cand, 0) == GGML_SORT_ORDER_DESC &&
                           cand->src[0] == (add_b ? add_b : node) &&
                           (!add_b || chain_uses_exact(cand->src[0], add_b))) {
                    argsort = cand;
                } else if (argsort && !get_r && cand->op == GGML_OP_GET_ROWS &&
                           cand->src[0] && strip_reshape(cand->src[0]) == node &&
                           cand->src[1] && cand->src[1]->op == GGML_OP_VIEW &&
                           cand->src[1]->view_src == argsort && cand->src[1]->view_offs == 0 &&
                           st->use_map.get(argsort) == 1u && (argsort->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    get_r = cand;
                    break;
                }
            }
            if (argsort && get_r) {
                const struct ggml_tensor * topk_view = get_r->src[1];
                const int64_t k_out = topk_view->ne[0];
                if (k_out > 0 && k_out <= 32 && topk_view->ne[1] == n_tokens &&
                    topk_view->ne[2] == 1 && topk_view->ne[3] == 1 &&
                    st->use_map.get(get_r) == 1u && (get_r->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    struct ggml_tensor * w_2d = st->first_use.get(get_r);
                    const struct ggml_tensor * w_in = (w_2d && w_2d->op == GGML_OP_RESHAPE &&
                                                       (w_2d->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                                       st->use_map.get(w_2d) == 2u)
                                                      ? w_2d : (const struct ggml_tensor *) get_r;
                    int32_t e_gr = st->exec_idx_map.get(get_r);
                    struct ggml_tensor * sum_n = nullptr;
                    struct ggml_tensor * sb_n  = nullptr;
                    struct ggml_tensor * div_n = nullptr;
                    if (e_gr >= 0 && (size_t) e_gr + 3u < n_exec) {
                        struct ggml_tensor * c1 = cgraph->nodes[st->exec_nodes[(size_t) e_gr + 1u]];
                        struct ggml_tensor * c2 = cgraph->nodes[st->exec_nodes[(size_t) e_gr + 2u]];
                        struct ggml_tensor * c3 = cgraph->nodes[st->exec_nodes[(size_t) e_gr + 3u]];
                        if (c1->op == GGML_OP_SUM_ROWS && c1->src[0] == w_in &&
                            (c2->op == GGML_OP_SCALE || c2->op == GGML_OP_CLAMP) &&
                            chain_uses_exact(c2->src[0], c1) &&
                            c3->op == GGML_OP_DIV && c3->src[0] == w_in && chain_uses_exact(c3->src[1], c2)) {
                            sum_n = c1; sb_n = c2; div_n = c3;
                        }
                    }
                    if (sum_n && sb_n && div_n) {
                        bool  norm_ok   = false;
                        bool  use_clamp = false;
                        float norm_eps  = 0.0f;
                        if (sb_n->op == GGML_OP_SCALE) {
                            float s1 = 0.0f, b1 = 0.0f;
                            read_scale_params(sb_n, &s1, &b1);
                            norm_ok  = (s1 == 1.0f && b1 >= 0.0f);
                            norm_eps = b1;
                        } else {
                            float cmin = 0.0f, cmax = 0.0f;
                            std::memcpy(&cmin, sb_n->op_params, sizeof(float));
                            std::memcpy(&cmax, (const char *) sb_n->op_params + 4, sizeof(float));
                            norm_ok   = (cmin >= 0.0f && std::isinf(cmax) && cmax > 0.0f);
                            use_clamp = true;
                            norm_eps  = cmin;
                        }
                        if (norm_ok && ggml_is_contiguous(div_n) &&
                            ggml_nelements(div_n) == k_out * n_tokens) {
                            struct ggml_tensor * final_w = div_n;
                            float w_scale = 1.0f;
                            struct ggml_tensor * sc_n = nullptr;
                            if (struct ggml_tensor * u = next_single_use_compute(div_n, false)) {
                                if (u->op == GGML_OP_SCALE && ggml_is_contiguous(u) &&
                                    ggml_nelements(u) == k_out * n_tokens) {
                                    float s3 = 0.0f, b3 = 0.0f;
                                    read_scale_params(u, &s3, &b3);
                                    if (b3 == 0.0f) {
                                        sc_n    = u;
                                        final_w = u;
                                        w_scale = s3;
                                    }
                                }
                            }
                            const bool argsort_ok = va_disjoint(logits, argsort) ||
                                (n_tokens == 1) ||
                                (agx_tensor_gpu_va(logits) == agx_tensor_gpu_va(argsort) && logits->nb[1] == argsort->nb[1]);
                            const bool need_w_alias = (n_tokens > 1) && !va_disjoint(logits, final_w);
                            if (va_disjoint(bias_t, argsort) && va_disjoint(bias_t, final_w) &&
                                va_disjoint(argsort, final_w)) {
                                int32_t fset[8];
                                int fn = 0;
                                fset[fn++] = (int32_t) e;
                                if (add_b) fset[fn++] = st->exec_idx_map.get(add_b);
                                fset[fn++] = st->exec_idx_map.get(argsort);
                                fset[fn++] = e_gr;
                                fset[fn++] = st->exec_idx_map.get(sum_n);
                                fset[fn++] = st->exec_idx_map.get(sb_n);
                                fset[fn++] = st->exec_idx_map.get(div_n);
                                if (sc_n) fset[fn++] = st->exec_idx_map.get(sc_n);

                                agx_va_range all_ins[2];
                                int32_t      all_prods[2];
                                int n_ins = 0;
                                all_ins[n_ins] = tensor_va_range(logits); all_prods[n_ins++] = tensor_prod_idx(logits);
                                if (bias_t) { all_ins[n_ins] = tensor_va_range(bias_t); all_prods[n_ins++] = tensor_prod_idx(bias_t); }
                                agx_va_range extra_ins[1];
                                int n_extra = 0;
                                if (bias_t) extra_ins[n_extra++] = tensor_va_range(bias_t);
                                agx_va_range outs[2]    = { tensor_va_range(argsort), tensor_va_range(final_w) };
                                int32_t      outs_ex[2] = { st->exec_idx_map.get(argsort), st->exec_idx_map.get(final_w) };

                                const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins, extra_ins, n_extra, outs, outs_ex, 2);
                                // Wave 4 (W4-3): Lock-free last-WG Router GEMM + Softmax/Sigmoid + Top-8 (+ optional M=2..8 AgxMoeM8Group)
                                // Internal logits_va is placed in rotating rtr_io_bo (zero false WAW/WAR with shared expert!),
                                // and last WG reads all M tokens + hits barrier() before writing ids_dst_va / w_dst_va ->
                                // arbitrary overlap of argsort / final_w with logits or rx is 100% race-free for ALL M = 1..8!
                                if (anc >= 0 && (w4_mask & 8u) != 0u &&
                                    n_tokens >= 1 && n_tokens <= 8 && n_exp <= 256 && k_out == 8 &&
                                    logits->op == GGML_OP_MUL_MAT && logits->src[0] && logits->src[1] &&
                                    logits->ne[2] == 1 && logits->ne[3] == 1 &&
                                    st->use_map.get(logits) == 1u && (logits->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                    const struct ggml_tensor * rw = logits->src[0];
                                    const struct ggml_tensor * rx = logits->src[1];
                                    const uint32_t rw_wt = (rw->type == GGML_TYPE_F32)  ? 0u :
                                                           (rw->type == GGML_TYPE_F16)  ? 1u :
                                                           (rw->type == GGML_TYPE_BF16) ? 2u : 99u;
                                    const int64_t K_rtr = rw->ne[0];
                                    const uint64_t rw_va = agx_tensor_gpu_va(rw);
                                    const uint64_t rx_va = agx_tensor_gpu_va(rx);
                                    const uint64_t rw_align = (rw_wt == 0u) ? 15ull : 7ull;
                                    if (rw_wt <= 2u && !agx_tensor_is_repacked(rw) &&
                                        K_rtr > 0 && (K_rtr & 3) == 0 && rw->ne[1] == n_exp &&
                                        rx->type == GGML_TYPE_F32 && rx->nb[0] == sizeof(float) && (rx->nb[1] & 15u) == 0 &&
                                        rw->nb[0] == ggml_type_size(rw->type) && ((rw->nb[1] & rw_align) == 0u) &&
                                        ((rw_va & rw_align) == 0ull) && ((rx_va & 15ull) == 0ull) &&
                                        va_disjoint(rw, argsort) && va_disjoint(rw, final_w)) {
                                        const int32_t e_lmm = st->exec_idx_map.get(logits);
                                        agx_va_range rtr_pins[2] = { tensor_va_range(rw), tensor_va_range(rx) };
                                        bool rx_live_to_anc = true;
                                        for (size_t j = e; j < (size_t) anc && rx_live_to_anc; ++j) {
                                            if (in_idx_set(j, fset, fn)) continue;
                                            if (va_range_overlap(raw_vas[j].w, rtr_pins[0]) ||
                                                va_range_overlap(raw_vas[j].w, rtr_pins[1])) {
                                                rx_live_to_anc = false;
                                            }
                                        }
                                        if (rx_live_to_anc && e_lmm >= 0 && (size_t) e_lmm < e && can_absorb_prev(e_lmm, e, rtr_pins, 2)) {
                                            if (!st->rtr_cnt_bo) {
                                                st->rtr_cnt_bo = agx_bo_alloc(ctx->drm, AGX_PAGE_SIZE, AGX_BO_SLC_PIN | AGX_BO_ZERO, "ge-rtr-cnt");
                                            }
                                            if (!st->rtr_io_bo) {
                                                st->rtr_io_bo = agx_bo_alloc(ctx->drm, 128u * 1024u, AGX_BO_SLC_PIN | AGX_BO_WRITEBACK, "ge-rtr-io");
                                            }
                                            if (st->rtr_cnt_bo && st->rtr_io_bo) {
                                                anchors[(size_t) e_lmm].cnt = 0u;
                                                consumed[(size_t) e_lmm]    = 1u;
                                                const uint32_t io_slot   = rtr_io_slot++ & 7u;
                                                const uint64_t rtr_lg_va = st->rtr_io_bo->gpu_va + (uint64_t) io_slot * 16384ull;
                                                const uint32_t n_wgs     = (uint32_t) ((n_exp + 3) / 4);
                                                router_gemm_top8_push rpc{};
                                                rpc.w_va        = rw_va;
                                                rpc.x_va        = rx_va;
                                                rpc.logits_va   = rtr_lg_va;
                                                rpc.bias_va     = bias_t ? agx_tensor_gpu_va(bias_t) : 0ull;
                                                rpc.ids_dst_va  = agx_tensor_gpu_va(argsort);
                                                rpc.w_dst_va    = agx_tensor_gpu_va(final_w);
                                                rpc.cnt_va      = st->rtr_cnt_bo->gpu_va + (uint64_t) ((rtr_cnt_slot++ & 31u) * 128u);
                                                rpc.K           = (uint32_t) K_rtr;
                                                rpc.n_exp       = (uint32_t) n_exp;
                                                rpc.n_tokens    = (uint32_t) n_tokens;
                                                rpc.n_wgs       = n_wgs;
                                                rpc.w_row_B     = (uint32_t) rw->nb[1];
                                                rpc.x_nb1_v4    = (uint32_t) (rx->nb[1] / 16u);
                                                rpc.ids_nb1     = (uint32_t) (argsort->nb[1] / 4u);
                                                rpc.rw_wt       = rw_wt;
                                                rpc.flags       = (is_softmax_rtr ? 1u : 0u) | (use_clamp ? 2u : 0u);
                                                rpc.norm_eps    = norm_eps;
                                                rpc.w_scale     = w_scale;

                                                agx_exec_item it{};
                                                it.kind          = ITEM_ROUTER_GEMM_TOP8;
                                                it.gx            = n_wgs;
                                                it.gy            = 1u;
                                                it.gz            = 1u;
                                                it.u1            = io_slot;
                                                it.nodes_covered = (uint32_t) fn + 1u;
                                                it.add_read(tensor_va_range(rw));
                                                it.add_read(tensor_va_range(rx));
                                                if (bias_t) it.add_read(tensor_va_range(bias_t));
                                                it.add_write({ rtr_lg_va, rtr_lg_va + (uint64_t) n_exp * (uint64_t) n_tokens * sizeof(float) });
                                                it.add_write(outs[0]);
                                                it.add_write(outs[1]);
                                                it.set_push(rpc);
                                                commit_single_item(anc, fset, fn, it);
                                                st->stats.fused_router_hits++;
                                                g_router++;
                                                g_rtr_g++;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                if (anc >= 0 && argsort_ok && (!need_w_alias || !alias_scratch_locked[(size_t) anc])) {
                                    router_topk_norm_push pc{};
                                    pc.logits_va  = agx_tensor_gpu_va(logits);
                                    pc.bias_va    = bias_t ? agx_tensor_gpu_va(bias_t) : 0ull;
                                    pc.ids_dst_va = agx_tensor_gpu_va(argsort);
                                    pc.w_dst_va   = agx_tensor_gpu_va(final_w);
                                    pc.n_exp      = (uint32_t) n_exp;
                                    pc.k_out      = (uint32_t) k_out;
                                    pc.n_tokens   = (uint32_t) n_tokens;
                                    pc.ids_nb1    = (uint32_t) (argsort->nb[1] / 4u);
                                    pc.norm_eps   = norm_eps;
                                    pc.w_scale    = w_scale;
                                    pc.flags      = (is_softmax_rtr ? 1u : 0u) | (use_clamp ? 2u : 0u);

                                    agx_exec_item it{};
                                    it.kind          = ITEM_ROUTER_TOPK;
                                    it.gx            = pc.n_tokens;
                                    it.gy            = 1u;
                                    it.gz            = 1u;
                                    it.nodes_covered = (uint32_t) fn;
                                    if (need_w_alias) {
                                        it.uses_alias_scratch = true;
                                        it.alias_flags        = 1u;
                                        it.alias_floats0      = (uint32_t) (k_out * n_tokens);
                                        it.alias_tmp_need_B   = (size_t) it.alias_floats0 * sizeof(float);
                                        alias_scratch_locked[(size_t) anc] = 1u;
                                    }
                                    for (int r = 0; r < n_ins; ++r) it.add_read(all_ins[r]);
                                    it.add_write(outs[0]);
                                    it.add_write(outs[1]);
                                    it.set_push(pc);
                                    commit_single_item(anc, fset, fn, it);
                                    st->stats.fused_router_hits++;
                                    g_router++;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 14 (Qwen4 HC Mix): `SCALE -> [VIEW_2D(0..n_lo)] -> SILU`
        //   Fuses `lo_inject = SCALE(raw, 0.25)` + `lo = SILU(lo_inject[0:256])` into 1 WG/token!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->ne[1] <= 65535 &&
            ggml_is_contiguous(node) && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(node->src[0]) && ggml_are_same_shape(node, node->src[0]) &&
            e + 1u < n_exec && !consumed[e + 1u]) {
            struct ggml_tensor * silu_n = cgraph->nodes[st->exec_nodes[e + 1u]];
            if (silu_n && silu_n->op == GGML_OP_UNARY && ggml_get_unary_op(silu_n) == GGML_UNARY_OP_SILU &&
                silu_n->type == GGML_TYPE_F32 && ggml_is_contiguous(silu_n) &&
                silu_n->ne[1] == node->ne[1] && silu_n->ne[2] == 1 && silu_n->ne[3] == 1 &&
                silu_n->src[0] && agx_tensor_gpu_va(silu_n) != 0) {
                const bool pure_chain = chain_uses_exact(silu_n->src[0], node) && silu_n->ne[0] == node->ne[0];
                const bool split_view = !pure_chain &&
                    silu_n->src[0]->op == GGML_OP_VIEW && silu_n->src[0]->view_src == node &&
                    silu_n->src[0]->view_offs == 0 &&
                    silu_n->src[0]->ne[0] == silu_n->ne[0] && silu_n->ne[0] <= node->ne[0] &&
                    silu_n->src[0]->ne[1] == node->ne[1] && silu_n->src[0]->ne[2] == 1 && silu_n->src[0]->ne[3] == 1 &&
                    silu_n->src[0]->nb[0] == sizeof(float) && silu_n->src[0]->nb[1] == node->nb[1];
                const struct ggml_tensor * a = node->src[0];
                if ((pure_chain || split_view) &&
                    (pure_chain ? va_same_or_disjoint(a, silu_n) : va_disjoint(a, silu_n)) &&
                    (pure_chain || (va_disjoint(node, silu_n) && va_same_or_disjoint(a, node)))) {
                    unary_op_push pc{};
                    pc.a_va    = agx_tensor_gpu_va(a);
                    pc.d_va    = agx_tensor_gpu_va(silu_n);
                    pc.d2_va   = pure_chain ? 0ull : agx_tensor_gpu_va(node);
                    pc.ne0     = (uint32_t) node->ne[0];
                    pc.ne1     = (uint32_t) node->ne[1];
                    pc.ne2     = 1u;
                    pc.ne3     = 1u;
                    pc.nb00    = 1u;
                    pc.nb01    = (uint32_t) (a->nb[1] / 4u);
                    pc.nb0     = 1u;
                    pc.nb1     = (uint32_t) (silu_n->nb[1] / 4u);
                    pc.op_kind = 32u;
                    pc.total   = (uint32_t) ggml_nelements(node);
                    read_scale_params(node, &pc.p0, &pc.p1);
                    pc.split_n = (uint32_t) silu_n->ne[0];
                    pc.d2_nb1  = (uint32_t) (node->nb[1] / 4u);

                    int32_t fset[2] = { (int32_t) e, (int32_t) (e + 1u) };
                    agx_exec_item it{};
                    it.kind          = ITEM_UNARY_OP;
                    it.gx            = (pc.ne0 <= 1024u) ? 1u : ((pc.ne0 + 255u) / 256u);
                    it.gy            = pc.ne1;
                    it.gz            = 1u;
                    it.nodes_covered = 2u;
                    it.add_read(tensor_va_range(a));
                    it.add_write(tensor_va_range(silu_n));
                    if (!pure_chain) it.add_write(tensor_va_range(node));
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, 2, it);
                    g_sc_silu++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 15 (Qwen4 HC Combine): `SIGMOID(inject) -> [SCALE(2.0)] -> DSV4_HC_POST`
        //   Absorbs tiny 4-float SIGMOID + SCALE(2.0) directly into k_glsl_dsv4_hc_post!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
            node->type == GGML_TYPE_F32 && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            node->ne[0] == 4 && node->ne[2] == 1 && node->ne[3] == 1) {
            struct ggml_tensor * sc_n   = nullptr;
            struct ggml_tensor * post_n = next_single_use_compute(node, false);
            float p_scale = 1.0f, p_bias = 0.0f;
            if (post_n && post_n->op == GGML_OP_SCALE && post_n->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node, post_n)) {
                sc_n = post_n;
                read_scale_params(sc_n, &p_scale, &p_bias);
                post_n = next_single_use_compute(sc_n, false);
            }
            const struct ggml_tensor * p_leaf = sc_n ? (const struct ggml_tensor *) sc_n : (const struct ggml_tensor *) node;
            if (post_n && post_n->op == GGML_OP_DSV4_HC_POST && post_n->src[0] && post_n->src[1] && post_n->src[2] &&
                chain_uses_exact(post_n->src[2], p_leaf)) {
                const struct ggml_tensor * x     = post_n->src[0];
                const struct ggml_tensor * r     = post_n->src[1];
                const struct ggml_tensor * p_raw = node->src[0];
                const struct ggml_tensor * c     = post_n->src[3];
                if (p_raw->ne[0] == 4 && p_raw->ne[1] == x->ne[1] && p_raw->ne[2] == 1 && p_raw->ne[3] == 1 &&
                    (p_raw->nb[0] & 3u) == 0 && (p_raw->nb[1] & 3u) == 0 && agx_tensor_gpu_va(p_raw) != 0) {
                    int32_t fset[3];
                    int fn = 0;
                    fset[fn++] = (int32_t) e;
                    if (sc_n) fset[fn++] = st->exec_idx_map.get(sc_n);
                    const int32_t e_post = st->exec_idx_map.get(post_n);
                    fset[fn++] = e_post;

                    agx_va_range all_ins[4];
                    int32_t      all_prods[4];
                    int n_ins = 0;
                    all_ins[n_ins] = tensor_va_range(x);     all_prods[n_ins++] = tensor_prod_idx(x);
                    all_ins[n_ins] = tensor_va_range(r);     all_prods[n_ins++] = tensor_prod_idx(r);
                    all_ins[n_ins] = tensor_va_range(p_raw); all_prods[n_ins++] = tensor_prod_idx(p_raw);
                    if (c) { all_ins[n_ins] = tensor_va_range(c); all_prods[n_ins++] = tensor_prod_idx(c); }
                    agx_va_range extra_ins[3] = { tensor_va_range(x), tensor_va_range(r), c ? tensor_va_range(c) : agx_va_range{0, 0} };
                    const int n_extra = c ? 3 : 2;
                    agx_va_range outs[1] = { tensor_va_range(post_n) };
                    int32_t outs_ex[1]   = { e_post };

                    const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                         extra_ins, n_extra, outs, outs_ex, 1);
                    // Wave 4 (W4-1): Fuse trailing grouped RMSNorm+MUL (`build_hc_mix`) directly into DSV4_HC_POST!
                    //   Computes BOTH res_hc = DSV4_HC_POST(...) and xn = RMSNorm(res_hc) * w_norm in 1 pass (80x/tok)!
                    bool did_hcpn = false;
                    if (anc >= 0 && (w4_mask & 1u) != 0u &&
                        post_n->ne[1] == 4 && post_n->ne[3] == 1 && (x->ne[0] & 3) == 0 &&
                        x->nb[0] == sizeof(float) && r->nb[0] == sizeof(float) && post_n->nb[0] == sizeof(float) &&
                        (x->nb[1] & 15u) == 0 && (r->nb[1] & 15u) == 0 && (r->nb[2] & 15u) == 0 &&
                        (post_n->nb[1] & 15u) == 0 && (post_n->nb[2] & 15u) == 0 &&
                        (((agx_tensor_gpu_va(x) | agx_tensor_gpu_va(r) | agx_tensor_gpu_va(post_n)) & 15ull) == 0ull)) {
                        struct ggml_tensor * rms_n = nullptr;
                        struct ggml_tensor * mul_n = nullptr;
                        const struct ggml_tensor * w_norm = nullptr;
                        const size_t rms_end = std::min(n_exec, (size_t) e_post + 8u);
                        for (size_t j = (size_t) e_post + 1u; j < rms_end; ++j) {
                            if (consumed[j]) continue;
                            struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                            if (cand->op == GGML_OP_RMS_NORM && cand->type == GGML_TYPE_F32 &&
                                cand->src[0] && strip_reshape(cand->src[0]) == post_n &&
                                ggml_are_same_shape(cand, post_n)) {
                                struct ggml_tensor * mn = next_single_use_compute(cand, false);
                                if (mn && mn->op == GGML_OP_MUL && mn->type == GGML_TYPE_F32 &&
                                    ggml_are_same_shape(mn, cand) && mn->nb[0] == sizeof(float) &&
                                    (mn->nb[1] & 15u) == 0 && (mn->nb[2] & 15u) == 0 &&
                                    (agx_tensor_gpu_va(mn) & 15ull) == 0ull) {
                                    const struct ggml_tensor * wn = nullptr;
                                    if (chain_uses_exact(mn->src[0], cand))      wn = mn->src[1];
                                    else if (chain_uses_exact(mn->src[1], cand)) wn = mn->src[0];
                                    if (wn && wn->type == GGML_TYPE_F32 && wn->nb[0] == sizeof(float) &&
                                        wn->ne[0] == x->ne[0] && (wn->ne[1] == 4 || wn->ne[1] == 1) &&
                                        wn->ne[2] == 1 && wn->ne[3] == 1 &&
                                        (wn->ne[1] == 1 || (wn->nb[1] & 15u) == 0) &&
                                        (agx_tensor_gpu_va(wn) & 15ull) == 0ull) {
                                        rms_n  = cand;
                                        mul_n  = mn;
                                        w_norm = wn;
                                        break;
                                    }
                                }
                            }
                        }
                        const bool mul_r_safe = (c == nullptr && x->ne[0] <= 4096 &&
                                                 mul_n && mul_n->nb[1] == r->nb[1] && mul_n->nb[2] == r->nb[2])
                                              ? va_same_or_disjoint(mul_n, r)
                                              : va_disjoint(mul_n, r);
                        const bool fast_4wg_ok =
                            rms_n && mul_n && w_norm &&
                            va_disjoint(mul_n, post_n) && va_disjoint(mul_n, x) && mul_r_safe &&
                            va_disjoint(mul_n, p_raw)  && va_disjoint(mul_n, c) && va_disjoint(mul_n, w_norm) &&
                            va_disjoint(post_n, x)     && va_disjoint(post_n, p_raw) &&
                            va_disjoint(post_n, c)     && va_disjoint(post_n, w_norm) &&
                            (c == nullptr ? va_same_or_disjoint(post_n, r) : va_disjoint(post_n, r));
                        // 1-WG-per-token alias-safe rescue (flags |= 4u, gx=1, n_embd <= 2048):
                        //   Reads ALL inputs (x, r[0..3], p_raw, c) into registers before barrier(), then writes
                        //   post_n & mul_n -> 100% race-free at M==1 (single WG) or token-aligned in-place for M>=2!
                        const bool tok1_r_safe = (x->ne[1] == 1) ||
                            ((mul_n && mul_n->nb[2] == r->nb[2]) ? va_same_or_disjoint(mul_n, r) : va_disjoint(mul_n, r));
                        const bool tok1_pr_safe = (x->ne[1] == 1) ||
                            ((post_n->nb[2] == r->nb[2]) ? va_same_or_disjoint(post_n, r) : va_disjoint(post_n, r));
                        const bool safe_1wg_ok =
                            !fast_4wg_ok && rms_n && mul_n && w_norm && x->ne[0] <= 2048 &&
                            va_disjoint(mul_n, post_n) && va_disjoint(mul_n, w_norm) && va_disjoint(post_n, w_norm) &&
                            (x->ne[1] == 1
                                ? true
                                : (va_disjoint(mul_n, x) && va_disjoint(mul_n, p_raw) && va_disjoint(mul_n, c) &&
                                   va_disjoint(post_n, x) && va_disjoint(post_n, p_raw) && va_disjoint(post_n, c) &&
                                   tok1_r_safe && tok1_pr_safe));
                        // 1-WG 2-pass all-token alias-safe rescue (flags |= 8u, gx=1, gy=1, M=2..16):
                        //   Preloads all tokens of (p, c) into SRAM before Pass 1 writes post_n (and loads
                        //   rv0..rv3 before writing db[0..3]), then Pass 2 normalizes post_n -> mul_n!
                        const bool r_same_2p = (post_n->nb[1] == r->nb[1] && post_n->nb[2] == r->nb[2])
                                             ? va_same_or_disjoint(post_n, r)
                                             : va_disjoint(post_n, r);
                        const bool safe_2pass_ok =
                            !fast_4wg_ok && !safe_1wg_ok && rms_n && mul_n && w_norm &&
                            x->ne[1] >= 2 && x->ne[1] <= 16 &&
                            va_disjoint(mul_n, post_n) && va_disjoint(mul_n, w_norm) && va_disjoint(post_n, w_norm) &&
                            va_disjoint(post_n, x) && r_same_2p;
                        if (fast_4wg_ok || safe_1wg_ok || safe_2pass_ok) {
                            const bool use_1wg    = safe_1wg_ok;
                            const bool use_2pass  = safe_2pass_ok;
                            int32_t pfset[5];
                            int pfn = 0;
                            for (int k = 0; k < fn; ++k) pfset[pfn++] = fset[k];
                            pfset[pfn++] = st->exec_idx_map.get(rms_n);
                            const int32_t e_mul = st->exec_idx_map.get(mul_n);
                            pfset[pfn++] = e_mul;

                            agx_va_range p_ins[5];
                            int32_t      p_prods[5];
                            int np_ins = 0;
                            for (int k = 0; k < n_ins; ++k) { p_ins[np_ins] = all_ins[k]; p_prods[np_ins++] = all_prods[k]; }
                            p_ins[np_ins] = tensor_va_range(w_norm); p_prods[np_ins++] = tensor_prod_idx(w_norm);

                            agx_va_range p_extra[5];
                            int np_extra = 0;
                            for (int k = 0; k < np_ins; ++k) {
                                if (p_prods[k] >= (int32_t) e) p_extra[np_extra++] = p_ins[k];
                            }
                            agx_va_range p_outs[2]   = { tensor_va_range(post_n), tensor_va_range(mul_n) };
                            int32_t      p_out_ex[2] = { e_post, e_mul };
                            const int32_t panc = find_safe_anchor(pfset, pfn, p_ins, p_prods, np_ins,
                                                                  p_extra, np_extra, p_outs, p_out_ex, 2);
                            if (panc >= 0) {
                                hc_post_norm_push hpc{};
                                hpc.x_va     = agx_tensor_gpu_va(x);
                                hpc.r_va     = agx_tensor_gpu_va(r);
                                hpc.p_va     = agx_tensor_gpu_va(p_raw);
                                hpc.c_va     = c ? agx_tensor_gpu_va(c) : 0ull;
                                hpc.d_va     = agx_tensor_gpu_va(post_n);
                                hpc.w_va     = agx_tensor_gpu_va(w_norm);
                                hpc.xn_va    = agx_tensor_gpu_va(mul_n);
                                hpc.n_embd   = (uint32_t) x->ne[0];
                                hpc.n_tokens = (uint32_t) x->ne[1];
                                hpc.nbx1     = (uint32_t) (x->nb[1] / 4u);
                                hpc.nbr1     = (uint32_t) (r->nb[1] / 4u);
                                hpc.nbr2     = (uint32_t) (r->nb[2] / 4u);
                                hpc.nbp0     = (uint32_t) (p_raw->nb[0] / 4u);
                                hpc.nbp1     = (uint32_t) (p_raw->nb[1] / 4u);
                                if (c) {
                                    hpc.nbc0 = (uint32_t) (c->nb[0] / 4u);
                                    hpc.nbc1 = (uint32_t) (c->nb[1] / 4u);
                                    hpc.nbc2 = (uint32_t) (c->nb[2] / 4u);
                                }
                                hpc.nbd1     = (uint32_t) (post_n->nb[1] / 4u);
                                hpc.nbd2     = (uint32_t) (post_n->nb[2] / 4u);
                                hpc.nbw1     = (uint32_t) (w_norm->nb[1] / 4u);
                                hpc.nbxn1    = (uint32_t) (mul_n->nb[1] / 4u);
                                hpc.nbxn2    = (uint32_t) (mul_n->nb[2] / 4u);
                                hpc.flags    = 1u | (w_norm->ne[1] == 1 ? 2u : 0u) | (use_1wg ? 4u : 0u) |
                                               (use_2pass ? 8u : 0u);
                                hpc.p_scale  = p_scale;
                                hpc.p_bias   = p_bias;
                                std::memcpy(&hpc.norm_eps, rms_n->op_params, sizeof(float));

                                agx_exec_item it{};
                                it.kind          = ITEM_HC_POST_NORM;
                                it.gx            = (use_1wg || use_2pass) ? 1u : 4u;
                                it.gy            = use_2pass ? 1u : hpc.n_tokens;
                                it.gz            = 1u;
                                it.nodes_covered = (uint32_t) pfn;
                                for (int k = 0; k < np_ins; ++k) it.add_read(p_ins[k]);
                                it.add_write(p_outs[0]);
                                it.add_write(p_outs[1]);
                                it.set_push(hpc);
                                commit_single_item(panc, pfset, pfn, it);
                                g_hcpn++;
                                g_hc_post++;
                                g_rms_mul++;
                                did_hcpn = true;
                            }
                        }
                    }
                    if (did_hcpn) continue;
                    const bool hcp_va_ok = va_disjoint(post_n, x) && va_disjoint(post_n, p_raw) &&
                                           va_disjoint(post_n, c) &&
                                           (c == nullptr ? va_same_or_disjoint(post_n, r) : va_disjoint(post_n, r));
                    if (anc >= 0 && hcp_va_ok) {
                        dsv4_hc_post_push pc{};
                        pc.x_va     = agx_tensor_gpu_va(x);
                        pc.r_va     = agx_tensor_gpu_va(r);
                        pc.p_va     = agx_tensor_gpu_va(p_raw);
                        pc.c_va     = c ? agx_tensor_gpu_va(c) : 0ull;
                        pc.d_va     = agx_tensor_gpu_va(post_n);
                        pc.n_embd   = (uint32_t) x->ne[0];
                        pc.n_tokens = (uint32_t) x->ne[1];
                        pc.nbx0     = (uint32_t) (x->nb[0] / 4);
                        pc.nbx1     = (uint32_t) (x->nb[1] / 4);
                        pc.nbr0     = (uint32_t) (r->nb[0] / 4);
                        pc.nbr1     = (uint32_t) (r->nb[1] / 4);
                        pc.nbr2     = (uint32_t) (r->nb[2] / 4);
                        pc.nbp0     = (uint32_t) (p_raw->nb[0] / 4);
                        pc.nbp1     = (uint32_t) (p_raw->nb[1] / 4);
                        if (c) {
                            pc.nbc0 = (uint32_t) (c->nb[0] / 4);
                            pc.nbc1 = (uint32_t) (c->nb[1] / 4);
                            pc.nbc2 = (uint32_t) (c->nb[2] / 4);
                        }
                        pc.nbd0    = (uint32_t) (post_n->nb[0] / 4);
                        pc.nbd1    = (uint32_t) (post_n->nb[1] / 4);
                        pc.nbd2    = (uint32_t) (post_n->nb[2] / 4);
                        pc.flags   = 1u;
                        pc.p_scale = p_scale;
                        pc.p_bias  = p_bias;
                        const bool v4_ok = (pc.nbx0 == 1u && pc.nbr0 == 1u && pc.nbd0 == 1u) &&
                                           ((pc.n_embd & 3u) == 0u) &&
                                           ((pc.nbx1 & 3u) == 0u) && ((pc.nbr1 & 3u) == 0u) && ((pc.nbr2 & 3u) == 0u) &&
                                           ((pc.nbd1 & 3u) == 0u) && ((pc.nbd2 & 3u) == 0u) &&
                                           (((pc.x_va | pc.r_va | pc.d_va) & 15ull) == 0ull);
                        if (v4_ok) pc.flags |= 2u;

                        agx_exec_item it{};
                        it.kind          = ITEM_DSV4_HC_POST;
                        it.gx            = v4_ok ? (((pc.n_embd >> 2u) + 255u) / 256u) : ((pc.n_embd + 255u) / 256u);
                        it.gy            = pc.n_tokens;
                        it.gz            = 1u;
                        it.nodes_covered = (uint32_t) fn;
                        for (int k = 0; k < n_ins; ++k) it.add_read(all_ins[k]);
                        it.add_write(outs[0]);
                        it.set_push(pc);
                        commit_single_item(anc, fset, fn, it);
                        g_hc_post++;
                        continue;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 7 (Upgraded): Sigmoid Gate (`SIGMOID(b) -> MUL(a, sig_b) [-> ADD(c, mul)]`)
        //   Covers Qwen4 Shared Experts (`moe_out + ffn_shexp * sigmoid(shared_gate)`) and FullAttn Gate!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
            struct ggml_tensor * mul_node = next_single_use_compute(node, false);
            if (mul_node && mul_node->op == GGML_OP_MUL && mul_node->type == GGML_TYPE_F32 &&
                agx_tensor_gpu_va(mul_node) != 0) {
                const struct ggml_tensor * a = nullptr;
                const struct ggml_tensor * sig_arg = nullptr;
                if (chain_uses_exact(mul_node->src[1], node))      { a = mul_node->src[0]; sig_arg = mul_node->src[1]; }
                else if (chain_uses_exact(mul_node->src[0], node)) { a = mul_node->src[1]; sig_arg = mul_node->src[0]; }
                const struct ggml_tensor * b = node->src[0];
                const int32_t e_mul = st->exec_idx_map.get(mul_node);
                if (a && b && sig_arg && ggml_are_same_shape(sig_arg, node) &&
                    e_mul > (int32_t) e && !consumed[(size_t) e_mul] &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(b, node) && agx_tensor_gpu_va(a) != 0) {
                    auto elem_va_safe = [&](const struct ggml_tensor * dst_t, const struct ggml_tensor * src_t) -> bool {
                        if (!src_t || va_disjoint(dst_t, src_t)) return true;
                        return ggml_are_same_shape(src_t, dst_t) && ggml_is_contiguous(src_t) &&
                               ggml_is_contiguous(dst_t) && agx_tensor_gpu_va(src_t) == agx_tensor_gpu_va(dst_t);
                    };
                    struct ggml_tensor *       dst_node = mul_node;
                    const struct ggml_tensor * c        = nullptr;
                    int32_t fset[3] = { (int32_t) e, e_mul, -1 };
                    int     fn      = 2;
                    int32_t anc     = -1;

                    // Optional trailing ADD(c, mul_node): `c + a * sigmoid(b)` (40x/tok in Qwen4 Shared Experts!)
                    struct ggml_tensor * add_n = next_single_use_compute(mul_node, false);
                    if (add_n && add_n->op == GGML_OP_ADD && add_n->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(mul_node, add_n) && ggml_is_contiguous(add_n) &&
                        agx_tensor_gpu_va(add_n) != 0) {
                        const struct ggml_tensor * c_cand =
                            chain_uses_exact(add_n->src[0], mul_node) ? add_n->src[1] :
                            (chain_uses_exact(add_n->src[1], mul_node) ? add_n->src[0] : nullptr);
                        const int32_t e_add = st->exec_idx_map.get(add_n);
                        if (c_cand && e_add > e_mul && !consumed[(size_t) e_add] &&
                            c_cand->type == GGML_TYPE_F32 && ggml_is_contiguous(c_cand) &&
                            ggml_are_same_shape(c_cand, add_n) && agx_tensor_gpu_va(c_cand) != 0 &&
                            elem_va_safe(add_n, a) && elem_va_safe(add_n, b) && elem_va_safe(add_n, c_cand)) {
                            int32_t cand_fset[3] = { (int32_t) e, e_mul, e_add };
                            agx_va_range all_ins[3] = { tensor_va_range(a), tensor_va_range(b), tensor_va_range(c_cand) };
                            int32_t all_prods[3]    = { tensor_prod_idx(a), tensor_prod_idx(b), tensor_prod_idx(c_cand) };
                            agx_va_range extra_ins[2] = { tensor_va_range(a), tensor_va_range(c_cand) };
                            agx_va_range outs[1]    = { tensor_va_range(add_n) };
                            int32_t outs_ex[1]      = { e_add };
                            const int32_t cand_anc = find_safe_anchor(cand_fset, 3, all_ins, all_prods, 3,
                                                                      extra_ins, 2, outs, outs_ex, 1);
                            if (cand_anc >= 0) {
                                dst_node = add_n;
                                c        = c_cand;
                                fset[2]  = e_add;
                                fn       = 3;
                                anc      = cand_anc;
                            }
                        }
                    }

                    if (anc < 0 && elem_va_safe(mul_node, a) && elem_va_safe(mul_node, b)) {
                        agx_va_range all_ins[2] = { tensor_va_range(a), tensor_va_range(b) };
                        int32_t all_prods[2]    = { tensor_prod_idx(a), tensor_prod_idx(b) };
                        agx_va_range extra_ins[1] = { tensor_va_range(a) };
                        agx_va_range outs[1]    = { tensor_va_range(mul_node) };
                        int32_t outs_ex[1]      = { e_mul };
                        anc = find_safe_anchor(fset, 2, all_ins, all_prods, 2,
                                               extra_ins, 1, outs, outs_ex, 1);
                    }

                    if (anc >= 0) {
                        bin_op_push pc{};
                        pc.a_va = agx_tensor_gpu_va(a);
                        pc.b_va = agx_tensor_gpu_va(b);
                        pc.d_va = agx_tensor_gpu_va(dst_node);
                        pc.c_va = c ? agx_tensor_gpu_va(c) : 0ull;
                        pc.ne0  = (uint32_t) dst_node->ne[0]; pc.ne1  = (uint32_t) dst_node->ne[1];
                        pc.ne2  = (uint32_t) dst_node->ne[2]; pc.ne3  = (uint32_t) dst_node->ne[3];
                        pc.ne00 = (uint32_t) a->ne[0];        pc.ne01 = (uint32_t) a->ne[1];
                        pc.ne02 = (uint32_t) a->ne[2];        pc.ne03 = (uint32_t) a->ne[3];
                        pc.ne10 = (uint32_t) b->ne[0];        pc.ne11 = (uint32_t) b->ne[1];
                        pc.ne12 = (uint32_t) b->ne[2];        pc.ne13 = (uint32_t) b->ne[3];
                        pc.nb00 = (uint32_t) (a->nb[0] / 4);  pc.nb01 = (uint32_t) (a->nb[1] / 4);
                        pc.nb02 = (uint32_t) (a->nb[2] / 4);  pc.nb03 = (uint32_t) (a->nb[3] / 4);
                        pc.nb10 = (uint32_t) (b->nb[0] / 4);  pc.nb11 = (uint32_t) (b->nb[1] / 4);
                        pc.nb12 = (uint32_t) (b->nb[2] / 4);  pc.nb13 = (uint32_t) (b->nb[3] / 4);
                        pc.nb0  = (uint32_t) (dst_node->nb[0] / 4); pc.nb1 = (uint32_t) (dst_node->nb[1] / 4);
                        pc.nb2  = (uint32_t) (dst_node->nb[2] / 4); pc.nb3 = (uint32_t) (dst_node->nb[3] / 4);
                        pc.op_kind = c ? 6u : 5u;
                        pc.total   = (uint32_t) ggml_nelements(dst_node);
                        const bool c_v4_ok = (!c || (pc.c_va & 15ull) == 0ull);
                        const bool vec4_ok = c_v4_ok && ggml_are_same_shape(a, b) && ggml_are_same_shape(a, dst_node) &&
                                             ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(dst_node) &&
                                             (pc.total & 3u) == 0u && ((pc.a_va | pc.b_va | pc.d_va) & 15ull) == 0ull;
                        const bool bcast3d_ok = !vec4_ok && c_v4_ok && ggml_are_same_shape(a, dst_node) &&
                                                ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(dst_node) &&
                                                dst_node->ne[3] == 1 && b->ne[3] == 1 &&
                                                (pc.ne0 & 3u) == 0u && pc.ne1 <= 65535u && pc.ne2 <= 65535u &&
                                                (pc.ne10 == pc.ne0 || pc.ne10 == 1u) &&
                                                (pc.ne11 == pc.ne1 || pc.ne11 == 1u) &&
                                                (pc.ne12 == pc.ne2 || pc.ne12 == 1u) &&
                                                ((pc.a_va | pc.d_va) & 15ull) == 0ull &&
                                                (pc.ne10 == 1u || (pc.b_va & 15ull) == 0ull);

                        agx_exec_item it{};
                        it.kind = ITEM_BIN_OP;
                        if (vec4_ok) {
                            pc.op_kind |= 0x100u;
                            it.gx = ((pc.total >> 2u) + 255u) / 256u;
                            it.gy = 1u; it.gz = 1u;
                        } else if (bcast3d_ok) {
                            pc.op_kind |= 0x200u;
                            it.gx = ((pc.ne0 >> 2u) + 255u) / 256u;
                            it.gy = pc.ne1; it.gz = pc.ne2;
                        } else {
                            it.gx = (pc.total + 255u) / 256u;
                            it.gy = 1u; it.gz = 1u;
                        }
                        it.nodes_covered = (uint32_t) fn;
                        it.add_read(tensor_va_range(a));
                        it.add_read(tensor_va_range(b));
                        if (c) it.add_read(tensor_va_range(c));
                        it.add_write(tensor_va_range(dst_node));
                        it.set_push(pc);
                        commit_single_item(anc, fset, fn, it);
                        st->stats.fused_sig_mul_hits++;
                        g_sig_mul++;
                        if (c) g_sig_add++;
                        continue;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion W4-2a (Qwen4 HC Down+Inject):
        //   MUL_MAT(w_down_inject, xn) -> SCALE(0.25) -> [VIEW_2D(0..n_lo)] -> SILU
        //   Fused via Track A `AGX_GEMM_EPILOGUE_SCALE_SPLIT_SILU` (81x/tok)!
        // --------------------------------------------------------------------
        if (!no_fusion && (w4_mask & 2u) != 0u && node->op == GGML_OP_MUL_MAT &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_is_contiguous(node) && node->src[0] && node->src[1] &&
            node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == sizeof(float) &&
            (node->src[1]->nb[1] & 3u) == 0 && agx_gemm_supports_mul_mat(node)) {
            struct ggml_tensor * sc_n = next_single_use_compute(node, false);
            if (sc_n && sc_n->op == GGML_OP_SCALE && sc_n->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(sc_n) && ggml_are_same_shape(sc_n, node) &&
                (sc_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const int32_t e_sc = st->exec_idx_map.get(sc_n);
                struct ggml_tensor * silu_n = nullptr;
                bool pure_chain = false;
                bool split_view = false;
                const size_t s_end = (e_sc >= 0) ? std::min(n_exec, (size_t) e_sc + 4u) : 0u;
                for (size_t j = (size_t) e_sc + 1u; j < s_end; ++j) {
                    if (consumed[j]) continue;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                    if (cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SILU &&
                        cand->type == GGML_TYPE_F32 && ggml_is_contiguous(cand) &&
                        cand->ne[1] == sc_n->ne[1] && cand->ne[2] == 1 && cand->ne[3] == 1 &&
                        cand->src[0] && agx_tensor_gpu_va(cand) != 0ull) {
                        if (chain_uses_exact(cand->src[0], sc_n) && cand->ne[0] == sc_n->ne[0]) {
                            silu_n = cand; pure_chain = true; break;
                        }
                        if (cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == sc_n &&
                            cand->src[0]->view_offs == 0 &&
                            cand->src[0]->ne[0] == cand->ne[0] && cand->ne[0] < sc_n->ne[0] &&
                            cand->src[0]->ne[1] == sc_n->ne[1] && cand->src[0]->ne[2] == 1 && cand->src[0]->ne[3] == 1 &&
                            cand->src[0]->nb[0] == sizeof(float) && cand->src[0]->nb[1] == sc_n->nb[1] &&
                            st->use_map.get(cand->src[0]) == 1u && st->use_map.get(sc_n) == 2u) {
                            const size_t n_lo_B = (size_t) cand->ne[0] * sizeof(float);
                            bool other_is_tail_view = false;
                            const int k_sc = st->exec_nodes[(size_t) e_sc];
                            for (int k = k_sc + 1; k < cgraph->n_nodes; ++k) {
                                const struct ggml_tensor * u = cgraph->nodes[k];
                                if (u && u != cand->src[0] && u->op == GGML_OP_VIEW &&
                                    u->view_src == sc_n && u->view_offs >= n_lo_B) {
                                    other_is_tail_view = true;
                                    break;
                                }
                            }
                            if (other_is_tail_view) {
                                silu_n = cand; split_view = true; break;
                            }
                        }
                    }
                }
                if (silu_n && (pure_chain || split_view)) {
                    const struct ggml_tensor * w = node->src[0];
                    const struct ggml_tensor * x = node->src[1];
                    agx_weight_layout w_layout = AGX_WEIGHT_F32;
                    if (agx_gemm_infer_weight_layout(w, &w_layout)) {
                        const uint32_t n_lo = (uint32_t) silu_n->ne[0];
                        agx_gemm_desc desc{};
                        desc.w_va           = agx_tensor_gpu_va(w);
                        desc.x_va           = agx_tensor_gpu_va(x);
                        desc.y_va           = agx_tensor_gpu_va(silu_n);
                        desc.M              = (uint32_t) x->ne[1];
                        desc.N              = (uint32_t) w->ne[1];
                        desc.K              = (uint32_t) w->ne[0];
                        desc.x_stride_elems = (uint32_t) (x->nb[1] / 4u);
                        desc.y_stride_elems = (uint32_t) (silu_n->nb[1] / 4u);
                        desc.batch_count    = 1u;
                        desc.w_bcast_div    = 1u;
                        desc.layout         = w_layout;
                        desc.prec_f32       = (ggml_get_op_params_i32(node, 0) == GGML_PREC_F32);
                        desc.post_barrier   = AGX_BARRIER_NONE;
                        desc.epilogue       = AGX_GEMM_EPILOGUE_SCALE_SPLIT_SILU;
                        desc.ep_aux_va      = split_view ? (agx_tensor_gpu_va(sc_n) + (uint64_t) n_lo * sizeof(float)) : 0ull;
                        desc.ep_aux_stride  = split_view ? (uint32_t) (sc_n->nb[1] / 4u) : 0u;
                        desc.ep_split_n     = n_lo;
                        read_scale_params(sc_n, &desc.ep_scale, &desc.ep_bias);

                        if (agx_gemm_supports_epilogue(desc) &&
                            va_disjoint(x, silu_n) && va_disjoint(w, silu_n) &&
                            (!split_view || (va_disjoint(x, sc_n) && va_disjoint(w, sc_n) && va_disjoint(silu_n, sc_n)))) {
                            const int32_t e_silu = st->exec_idx_map.get(silu_n);
                            int32_t fset[3] = { (int32_t) e, e_sc, e_silu };
                            agx_va_range all_ins[2]  = { tensor_va_range(w), tensor_va_range(x) };
                            int32_t      all_prods[2] = { tensor_prod_idx(w), tensor_prod_idx(x) };
                            agx_va_range outs[2]     = { tensor_va_range(silu_n), split_view ? tensor_va_range(sc_n) : agx_va_range{0, 0} };
                            int32_t      outs_ex[2]  = { e_silu, e_sc };
                            const int    n_outs      = split_view ? 2 : 1;
                            const int32_t anc = find_safe_anchor(fset, 3, all_ins, all_prods, 2,
                                                                 nullptr, 0, outs, outs_ex, n_outs);
                            if (anc >= 0) {
                                agx_exec_item it{};
                                it.kind          = ITEM_GEMM_EPILOGUE;
                                it.node          = node;
                                it.nodes_covered = 3u;
                                it.add_read(all_ins[0]);
                                it.add_read(all_ins[1]);
                                for (int ow = 0; ow < n_outs; ++ow) it.add_write(outs[ow]);
                                it.set_push(desc);
                                commit_single_item(anc, fset, 3, it);
                                g_ep_ss++;
                                g_sc_silu++;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion W4-2b (Qwen4 HC Up + Pre-Gated):
        //   MUL_MAT(w_up, lo) -> DSV4_HC_PRE_GATED(xn, gate, 0.25)
        //   Fused via Track A `AGX_GEMM_EPILOGUE_DSV4_HC_PRE` (80x/tok, eliminates gate DRAM!)
        // --------------------------------------------------------------------
        if (!no_fusion && (w4_mask & 4u) != 0u && node->op == GGML_OP_MUL_MAT &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_is_contiguous(node) && node->src[0] && node->src[1] &&
            node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == sizeof(float) &&
            (node->src[1]->nb[1] & 3u) == 0 && agx_gemm_supports_mul_mat(node)) {
            struct ggml_tensor * hc_n = next_single_use_compute(node, false);
            if (hc_n && hc_n->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(hc_n, 1) != 0 &&
                hc_n->type == GGML_TYPE_F32 && hc_n->src[0] && hc_n->src[1] &&
                strip_reshape(hc_n->src[1]) == node && chain_uses_exact(hc_n->src[1], node)) {
                const struct ggml_tensor * xn = hc_n->src[0];
                const int64_t D = xn->ne[0];
                const int64_t M = xn->ne[2];
                if (xn->type == GGML_TYPE_F32 && xn->ne[1] == 4 && xn->ne[3] == 1 &&
                    xn->nb[0] == sizeof(float) && xn->nb[1] == (size_t) D * sizeof(float) && (xn->nb[2] & 3u) == 0 &&
                    node->ne[0] == 4 * D && node->ne[1] == M &&
                    hc_n->ne[0] == D && hc_n->ne[1] == M && hc_n->ne[2] == 1 && hc_n->ne[3] == 1 &&
                    hc_n->nb[0] == sizeof(float) && (hc_n->nb[1] & 3u) == 0) {
                    const struct ggml_tensor * w = node->src[0];
                    const struct ggml_tensor * x = node->src[1];
                    agx_weight_layout w_layout = AGX_WEIGHT_F32;
                    if (agx_gemm_infer_weight_layout(w, &w_layout)) {
                        agx_gemm_desc desc{};
                        desc.w_va           = agx_tensor_gpu_va(w);
                        desc.x_va           = agx_tensor_gpu_va(x);
                        desc.y_va           = agx_tensor_gpu_va(hc_n);
                        desc.M              = (uint32_t) M;
                        desc.N              = (uint32_t) (4 * D);
                        desc.K              = (uint32_t) w->ne[0];
                        desc.x_stride_elems = (uint32_t) (x->nb[1] / 4u);
                        desc.y_stride_elems = (uint32_t) (hc_n->nb[1] / 4u);
                        desc.batch_count    = 1u;
                        desc.w_bcast_div    = 1u;
                        desc.layout         = w_layout;
                        desc.prec_f32       = (ggml_get_op_params_i32(node, 0) == GGML_PREC_F32);
                        desc.post_barrier   = AGX_BARRIER_NONE;
                        desc.epilogue       = AGX_GEMM_EPILOGUE_DSV4_HC_PRE;
                        desc.ep_aux_va      = agx_tensor_gpu_va(xn);
                        desc.ep_aux_stride  = (uint32_t) (xn->nb[2] / 4u);
                        desc.ep_split_n     = (uint32_t) D;
                        desc.ep_scale       = ggml_get_op_params_f32(hc_n, 0);
                        desc.ep_bias        = 0.0f;

                        const bool x_va_ok = va_disjoint(hc_n, x);
                        int32_t e_lo_ep = -1;
                        if (!x_va_ok && st->redirect_tmp_bo && st->use_map.get(x) == 1u &&
                            (x->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_nbytes(x) <= redir_slot_cap_B) {
                            const int32_t ex = st->exec_idx_map.get(x);
                            if (ex >= 0 && (size_t) ex < e) {
                                const size_t j_lo = (ex > 4) ? (size_t) (ex - 4) : 0u;
                                for (size_t j = (size_t) ex + 1u; j-- > j_lo; ) {
                                    if (anchors[j].cnt == 1u && st->items[anchors[j].beg].kind == ITEM_GEMM_EPILOGUE) {
                                        agx_gemm_desc ldesc{};
                                        std::memcpy(&ldesc, st->items[anchors[j].beg].push, sizeof(ldesc));
                                        if (ldesc.y_va == agx_tensor_gpu_va(x)) {
                                            e_lo_ep = (int32_t) j;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if (agx_gemm_supports_epilogue(desc) &&
                            va_disjoint(hc_n, w) && (x_va_ok || e_lo_ep >= 0) && va_disjoint(hc_n, xn)) {
                            const int32_t e_hc = st->exec_idx_map.get(hc_n);
                            int32_t fset[2] = { (int32_t) e, e_hc };
                            agx_va_range all_ins[3]   = { tensor_va_range(w), tensor_va_range(xn),
                                                          x_va_ok ? tensor_va_range(x) : agx_va_range{0, 0} };
                            int32_t      all_prods[3] = { tensor_prod_idx(w), tensor_prod_idx(xn),
                                                          x_va_ok ? tensor_prod_idx(x) : -1 };
                            const int    n_ins        = x_va_ok ? 3 : 2;
                            agx_va_range extra_ins[1];
                            int n_extra = 0;
                            if (all_prods[1] >= (int32_t) e) extra_ins[n_extra++] = all_ins[1];
                            agx_va_range out_r  = tensor_va_range(hc_n);
                            int32_t      out_ex = e_hc;
                            const int32_t anc = find_safe_anchor(fset, 2, all_ins, all_prods, n_ins,
                                                                 extra_ins, n_extra, &out_r, &out_ex, 1);
                            agx_va_range lo_redir = { 0, 0 };
                            bool lo_redir_ok = x_va_ok;
                            if (anc >= 0 && !x_va_ok) {
                                lo_redir_ok = try_reserve_redir_slot((size_t) e_lo_ep, (size_t) anc,
                                                                     ggml_nbytes(x), &lo_redir);
                            }
                            if (anc >= 0 && lo_redir_ok) {
                                if (!x_va_ok) {
                                    auto & lit = st->items[anchors[(size_t) e_lo_ep].beg];
                                    agx_gemm_desc ldesc{};
                                    std::memcpy(&ldesc, lit.push, sizeof(ldesc));
                                    ldesc.y_va = lo_redir.beg;
                                    lit.set_push(ldesc);
                                    for (uint8_t ow = 0u; ow < lit.n_writes; ++ow) {
                                        if (lit.writes[ow].beg == agx_tensor_gpu_va(x)) {
                                            lit.writes[ow] = lo_redir;
                                            break;
                                        }
                                    }
                                    desc.x_va = lo_redir.beg;
                                    g_redir++;
                                }
                                agx_exec_item it{};
                                it.kind          = ITEM_GEMM_EPILOGUE;
                                it.node          = node;
                                it.nodes_covered = 2u;
                                for (int r = 0; r < n_ins; ++r) it.add_read(all_ins[r]);
                                if (!x_va_ok) it.add_read(lo_redir);
                                it.add_write(out_r);
                                it.set_push(desc);
                                commit_single_item(anc, fset, 2, it);
                                g_ep_hc++;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion W4-4a (Qwen4 Shared Expert Gate+Up+SwiGLU + optional Shared Gate Sigmoid, M=1..8):
        //   MUL_MAT(w_up, x) + MUL_MAT(w_gate, x) -> GLU(SWIGLU) [+ MUL_MAT(w_sg, x) -> SIGMOID] -> 1 dispatch!
        // --------------------------------------------------------------------
        if (!no_fusion && (w4_mask & 16u) != 0u && node->op == GGML_OP_MUL_MAT &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[0] > 0 && node->ne[0] <= 4096 &&
            ggml_is_contiguous(node) && node->src[0] && node->src[1] &&
            node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == sizeof(float) &&
            (node->src[1]->nb[1] & 15u) == 0 && (agx_tensor_gpu_va(node->src[1]) & 15ull) == 0ull &&
            e + 1u < n_exec && !consumed[e + 1u]) {
            auto shexp_w_mode = [](const struct ggml_tensor * w, uint32_t * out_row_B) -> uint32_t {
                if (!w || w->ne[2] != 1 || w->ne[3] != 1 || (w->ne[0] & 3) != 0) return 99u;
                const uint64_t va = agx_tensor_gpu_va(w);
                if (w->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(w) &&
                    (w->ne[0] & 255) == 0 && (va & 15ull) == 0ull) {
                    *out_row_B = (uint32_t) ((w->ne[0] >> 8) * 272);
                    return 0u;
                }
                if (w->type == GGML_TYPE_BF16 && !agx_tensor_is_repacked(w) &&
                    w->nb[0] == 2u && (w->nb[1] & 7u) == 0u && (va & 7ull) == 0ull) {
                    *out_row_B = (uint32_t) w->nb[1];
                    return 1u;
                }
                if (w->type == GGML_TYPE_F32 && !agx_tensor_is_repacked(w) &&
                    w->nb[0] == 4u && (w->nb[1] & 15u) == 0u && (va & 15ull) == 0ull) {
                    *out_row_B = (uint32_t) w->nb[1];
                    return 2u;
                }
                return 99u;
            };
            uint32_t w1_row_B = 0u, w2_row_B = 0u;
            const uint32_t wm1 = shexp_w_mode(node->src[0], &w1_row_B);
            struct ggml_tensor * mm2 = cgraph->nodes[st->exec_nodes[e + 1u]];
            if (wm1 <= 2u && mm2 && mm2->op == GGML_OP_MUL_MAT && mm2->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(mm2) && ggml_are_same_shape(mm2, node) &&
                mm2->src[0] && mm2->src[1] == node->src[1] &&
                shexp_w_mode(mm2->src[0], &w2_row_B) == wm1 && w2_row_B == w1_row_B &&
                st->use_map.get(node) == 1u && st->use_map.get(mm2) == 1u &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (mm2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const struct ggml_tensor * w_gate = nullptr;
                const struct ggml_tensor * w_up   = nullptr;
                struct ggml_tensor * silu_n = nullptr;
                struct ggml_tensor * act_n  = nullptr;
                const size_t a_end = std::min(n_exec, e + 6u);
                for (size_t j = e + 2u; j < a_end; ++j) {
                    if (consumed[j]) continue;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                    if (cand->op == GGML_OP_GLU && ggml_get_glu_op(cand) == GGML_GLU_OP_SWIGLU &&
                        cand->type == GGML_TYPE_F32 && ggml_is_contiguous(cand) &&
                        ggml_are_same_shape(cand, node) && cand->src[0] && cand->src[1]) {
                        if (cand->src[0] == node && cand->src[1] == mm2) {
                            w_gate = node->src[0]; w_up = mm2->src[0]; act_n = cand; break;
                        }
                        if (cand->src[0] == mm2 && cand->src[1] == node) {
                            w_gate = mm2->src[0]; w_up = node->src[0]; act_n = cand; break;
                        }
                    } else if (!silu_n && cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SILU &&
                               cand->type == GGML_TYPE_F32 && ggml_are_same_shape(cand, node) &&
                               (cand->src[0] == node || cand->src[0] == mm2)) {
                        struct ggml_tensor * mn = next_single_use_compute(cand, false);
                        if (mn && mn->op == GGML_OP_MUL && mn->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(mn) && ggml_are_same_shape(mn, node)) {
                            const struct ggml_tensor * other_mm = (cand->src[0] == node) ? mm2 : node;
                            if ((mn->src[0] == cand && mn->src[1] == other_mm) ||
                                (mn->src[1] == cand && mn->src[0] == other_mm)) {
                                silu_n = cand;
                                act_n  = mn;
                                w_gate = cand->src[0]->src[0];
                                w_up   = other_mm->src[0];
                                break;
                            }
                        }
                    }
                }
                if (act_n && w_gate && w_up) {
                    const struct ggml_tensor * x = node->src[1];
                    const int64_t K = w_gate->ne[0];
                    const int64_t N = w_gate->ne[1];
                    const int64_t M = x->ne[1];
                    struct ggml_tensor * sg_mm  = nullptr;
                    struct ggml_tensor * sg_sig = nullptr;
                    uint32_t wsg_mode = 99u;
                    const int32_t e_act = st->exec_idx_map.get(act_n);
                    const size_t sg_end = std::min(n_exec, (size_t) e_act + 12u);
                    for (size_t j = (size_t) e_act + 1u; j < sg_end; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_MUL_MAT && cand->type == GGML_TYPE_F32 &&
                            cand->ne[0] == 1 && cand->ne[1] == M && cand->ne[2] == 1 && cand->ne[3] == 1 &&
                            cand->src[0] && cand->src[1] == x && cand->src[0]->ne[0] == K && cand->src[0]->ne[1] == 1 &&
                            st->use_map.get(cand) == 1u && (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                            const struct ggml_tensor * wsg = cand->src[0];
                            const uint64_t wsg_va = agx_tensor_gpu_va(wsg);
                            uint32_t wm = 99u;
                            if (wsg->type == GGML_TYPE_F32 && !agx_tensor_is_repacked(wsg) && (wsg_va & 15ull) == 0ull) wm = 0u;
                            else if (wsg->type == GGML_TYPE_F16 && !agx_tensor_is_repacked(wsg) && (wsg_va & 7ull) == 0ull) wm = 1u;
                            else if (wsg->type == GGML_TYPE_BF16 && !agx_tensor_is_repacked(wsg) && (wsg_va & 7ull) == 0ull) wm = 2u;
                            else if (wsg->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(wsg) && (K & 255) == 0 && (wsg_va & 15ull) == 0ull) wm = 3u;
                            if (wm <= 3u) {
                                struct ggml_tensor * sn = next_single_use_compute(cand, false);
                                if (sn && sn->op == GGML_OP_UNARY && ggml_get_unary_op(sn) == GGML_UNARY_OP_SIGMOID &&
                                    sn->type == GGML_TYPE_F32 && ggml_is_contiguous(sn) && ggml_are_same_shape(sn, cand) &&
                                    va_disjoint(sn, x) && va_disjoint(sn, w_gate) && va_disjoint(sn, w_up) &&
                                    va_disjoint(sn, wsg) && va_disjoint(sn, act_n)) {
                                    sg_mm = cand; sg_sig = sn; wsg_mode = wm;
                                    break;
                                }
                            }
                        }
                    }

                    if (va_disjoint(act_n, x) && va_disjoint(act_n, w_gate) && va_disjoint(act_n, w_up)) {
                        for (int spass = (sg_sig ? 0 : 1); spass < 2; ++spass) {
                            const bool with_sg = (spass == 0);
                            int32_t fset[6];
                            int fn = 0;
                            fset[fn++] = (int32_t) e;
                            fset[fn++] = (int32_t) (e + 1u);
                            if (silu_n) fset[fn++] = st->exec_idx_map.get(silu_n);
                            fset[fn++] = e_act;
                            if (with_sg) {
                                fset[fn++] = st->exec_idx_map.get(sg_mm);
                                fset[fn++] = st->exec_idx_map.get(sg_sig);
                            }

                            agx_va_range all_ins[4]   = { tensor_va_range(w_gate), tensor_va_range(w_up), tensor_va_range(x),
                                                          with_sg ? tensor_va_range(sg_mm->src[0]) : agx_va_range{0, 0} };
                            int32_t      all_prods[4] = { tensor_prod_idx(w_gate), tensor_prod_idx(w_up), tensor_prod_idx(x),
                                                          with_sg ? tensor_prod_idx(sg_mm->src[0]) : -1 };
                            const int    n_ins        = with_sg ? 4 : 3;
                            agx_va_range outs[2]      = { tensor_va_range(act_n), with_sg ? tensor_va_range(sg_sig) : agx_va_range{0, 0} };
                            int32_t      outs_ex[2]   = { e_act, with_sg ? st->exec_idx_map.get(sg_sig) : -1 };
                            const int    n_outs       = with_sg ? 2 : 1;

                            const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                                 nullptr, 0, outs, outs_ex, n_outs);
                            if (anc >= 0) {
                                const uint32_t n_gu_wgs = (uint32_t) ((N + 3) / 4);
                                shexp_gu_silu_push spc{};
                                spc.wg_va     = agx_tensor_gpu_va(w_gate);
                                spc.wu_va     = agx_tensor_gpu_va(w_up);
                                spc.x_va      = agx_tensor_gpu_va(x);
                                spc.act_va    = agx_tensor_gpu_va(act_n);
                                spc.wsg_va    = with_sg ? agx_tensor_gpu_va(sg_mm->src[0]) : 0ull;
                                spc.sg_dst_va = with_sg ? agx_tensor_gpu_va(sg_sig) : 0ull;
                                spc.K         = (uint32_t) K;
                                spc.N         = (uint32_t) N;
                                spc.M         = (uint32_t) M;
                                spc.n_gu_wgs  = n_gu_wgs;
                                spc.w_row_B   = w1_row_B;
                                spc.x_nb1_v4  = (uint32_t) (x->nb[1] / 16u);
                                spc.act_nb1   = (uint32_t) (act_n->nb[1] / 4u);
                                spc.w_mode    = wm1;
                                spc.wsg_mode  = with_sg ? wsg_mode : 0u;

                                agx_exec_item it{};
                                it.kind          = ITEM_SHEXP_GU_SILU;
                                it.gx            = n_gu_wgs + (with_sg ? 1u : 0u);
                                it.gy            = 1u;
                                it.gz            = 1u;
                                it.nodes_covered = (uint32_t) fn;
                                for (int r = 0; r < n_ins; ++r)  it.add_read(all_ins[r]);
                                for (int ow = 0; ow < n_outs; ++ow) it.add_write(outs[ow]);
                                it.set_push(spc);
                                commit_single_item(anc, fset, fn, it);
                                g_sh_gu++;
                                goto w4_shexp_gu_done;
                            }
                        }
                    }
                }
            }
        }
        if (false) { w4_shexp_gu_done: continue; }

        // --------------------------------------------------------------------
        // Fusion W4-4b (Qwen4 Shared Expert Down*Sigmoid(Gate) + Concurrent MoE res_va, M=1..8):
        //   MUL_MAT(w_down, act) -> MUL(down, [SIGMOID](sg)) [-> ADD(moe_out, shexp_g)]
        //   When paired with preceding ITEM_FUSED_MOE, folds down_shexp (AGX_BARRIER_NONE concurrent
        //   with MoE Stage 5!) + MoE Stage 6 `res_va` into the SAME wave — 0 extra barriers, 0 ADD!
        // --------------------------------------------------------------------
        if (!no_fusion && (w4_mask & 16u) != 0u && node->op == GGML_OP_MUL_MAT &&
            node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[0] > 0 && node->ne[0] <= 8192 &&
            ggml_is_contiguous(node) && node->src[0] && node->src[1] &&
            node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == sizeof(float) &&
            (node->src[1]->nb[1] & 15u) == 0 && (agx_tensor_gpu_va(node->src[1]) & 15ull) == 0ull) {
            const struct ggml_tensor * wd  = node->src[0];
            const struct ggml_tensor * act = node->src[1];
            uint32_t wd_row_B = 0u;
            uint32_t wd_mode  = 99u;
            const uint64_t wd_va = agx_tensor_gpu_va(wd);
            if (wd->ne[2] == 1 && wd->ne[3] == 1 && (wd->ne[0] & 3) == 0) {
                if (wd->type == GGML_TYPE_Q8_0 && agx_tensor_is_repacked(wd) &&
                    (wd->ne[0] & 255) == 0 && (wd_va & 15ull) == 0ull) {
                    wd_mode = 0u; wd_row_B = (uint32_t) ((wd->ne[0] >> 8) * 272);
                } else if (wd->type == GGML_TYPE_BF16 && !agx_tensor_is_repacked(wd) &&
                           wd->nb[0] == 2u && (wd->nb[1] & 7u) == 0u && (wd_va & 7ull) == 0ull) {
                    wd_mode = 1u; wd_row_B = (uint32_t) wd->nb[1];
                } else if (wd->type == GGML_TYPE_F32 && !agx_tensor_is_repacked(wd) &&
                           wd->nb[0] == 4u && (wd->nb[1] & 15u) == 0u && (wd_va & 15ull) == 0ull) {
                    wd_mode = 2u; wd_row_B = (uint32_t) wd->nb[1];
                }
            }
            struct ggml_tensor * mul_sg = (wd_mode <= 2u) ? next_single_use_compute(node, false) : nullptr;
            if (mul_sg && mul_sg->op == GGML_OP_MUL && mul_sg->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(mul_sg) && ggml_are_same_shape(mul_sg, node)) {
                const struct ggml_tensor * sg_arg = nullptr;
                if (chain_uses_exact(mul_sg->src[0], node))      sg_arg = mul_sg->src[1];
                else if (chain_uses_exact(mul_sg->src[1], node)) sg_arg = mul_sg->src[0];
                if (sg_arg && sg_arg->type == GGML_TYPE_F32 && ggml_is_contiguous(sg_arg) &&
                    sg_arg->ne[0] == 1 && sg_arg->ne[1] == node->ne[1] && sg_arg->ne[2] == 1 && sg_arg->ne[3] == 1 &&
                    va_disjoint(mul_sg, wd)) {
                    const bool act_va_ok = va_disjoint(mul_sg, act);
                    const bool sg_va_ok  = va_disjoint(mul_sg, sg_arg);
                    int32_t e_act_gu = -1;
                    int32_t e_sg_gu  = -1;
                    const bool want_act_gu = st->redirect_tmp_bo && st->use_map.get(act) == 1u &&
                                             (act->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                             ggml_nbytes(act) <= redir_slot_cap_B;
                    const bool want_sg_gu  = !sg_va_ok && st->redirect_tmp_bo && st->use_map.get(sg_arg) == 1u &&
                                             (sg_arg->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                             ggml_nbytes(sg_arg) <= redir_slot_cap_B;
                    if (want_act_gu || want_sg_gu) {
                        const size_t j_lo = (e > 96u) ? (e - 96u) : 0u;
                        for (size_t j = e; j-- > j_lo; ) {
                            if (anchors[j].cnt == 1u && st->items[anchors[j].beg].kind == ITEM_SHEXP_GU_SILU) {
                                shexp_gu_silu_push gpc{};
                                std::memcpy(&gpc, st->items[anchors[j].beg].push, sizeof(gpc));
                                if (want_act_gu && e_act_gu < 0 && gpc.act_va == agx_tensor_gpu_va(act)) {
                                    e_act_gu = (int32_t) j;
                                }
                                if (want_sg_gu && e_sg_gu < 0 && gpc.sg_dst_va == agx_tensor_gpu_va(sg_arg)) {
                                    e_sg_gu = (int32_t) j;
                                }
                                if ((!want_act_gu || e_act_gu >= 0) && (!want_sg_gu || e_sg_gu >= 0)) break;
                            }
                        }
                    }
                    const struct ggml_tensor * sg_in = sg_arg;
                    bool sg_is_raw = false;
                    int32_t e_abs_sg = -1;
                    int32_t e_fwd_sg = -1;
                    if (sg_arg->op == GGML_OP_UNARY && ggml_get_unary_op(sg_arg) == GGML_UNARY_OP_SIGMOID &&
                        sg_arg->src[0] && sg_arg->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(sg_arg->src[0]) &&
                        st->use_map.get(sg_arg) == 1u && (sg_arg->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        va_disjoint(mul_sg, sg_arg->src[0])) {
                        const int32_t esg = st->exec_idx_map.get(sg_arg);
                        if (esg > (int32_t) e && !consumed[(size_t) esg]) {
                            e_fwd_sg  = esg;
                            sg_in     = sg_arg->src[0];
                            sg_is_raw = true;
                        } else if (esg >= 0 && (size_t) esg < e) {
                            agx_va_range sr = tensor_va_range(sg_arg->src[0]);
                            if (can_absorb_prev(esg, e, &sr, 1)) {
                                e_abs_sg  = esg;
                                sg_in     = sg_arg->src[0];
                                sg_is_raw = true;
                            }
                        }
                    }

                    bool did_moe_res = false;
                    struct ggml_tensor * add_n = next_single_use_compute(mul_sg, false);
                    if (add_n && add_n->op == GGML_OP_ADD && add_n->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(add_n) && ggml_are_same_shape(add_n, mul_sg) &&
                        (mul_sg->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        const struct ggml_tensor * moe_t = nullptr;
                        if (chain_uses_exact(add_n->src[0], mul_sg))      moe_t = add_n->src[1];
                        else if (chain_uses_exact(add_n->src[1], mul_sg)) moe_t = add_n->src[0];
                        if (moe_t && st->use_map.get(moe_t) == 1u && (moe_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                            const uint64_t moe_va = agx_tensor_gpu_va(moe_t);
                            int32_t anc_moe = -1;
                            const size_t j_lo = (e > 96u) ? (e - 96u) : 0u;
                            for (size_t j = e; j-- > j_lo; ) {
                                if (anchors[j].cnt == 1u) {
                                    const auto & cand_it = st->items[anchors[j].beg];
                                    if (cand_it.kind == ITEM_FUSED_MOE &&
                                        cand_it.moe_args.moe_out_va == moe_va &&
                                        cand_it.moe_args.res_va == 0ull &&
                                        !cand_it.moe_args.accumulate_out &&
                                        (cand_it.u0 & 7u) == 0u &&
                                        cand_it.moe_args.n_tokens == (uint32_t) node->ne[1] &&
                                        cand_it.moe_args.n_embd == (uint32_t) node->ne[0] &&
                                        (cand_it.moe_args.n_ff & 15u) == 0u) {
                                        anc_moe = (int32_t) j;
                                        break;
                                    }
                                }
                            }
                            if (anc_moe >= 0) {
                                const auto & orig_moe = st->items[anchors[(size_t) anc_moe].beg];
                                const agx_va_range msg_r = tensor_va_range(mul_sg);
                                const agx_va_range add_r = tensor_va_range(add_n);
                                // Check whether mul_sg itself is disjoint from orig_moe reads & wd/act/sg_in;
                                // if not, redirect mul_sg (purely internal between down_shexp and MoE Stage 6!) into redirect_tmp_bo!
                                // Note: down_shexp finishes BEFORE MoE Stage 5->6 STRONG_USC, so add_n (written in Stage 6)
                                // may safely overlap act, sg_in, or ffn_x_va!
                                bool need_msg_redir = !act_va_ok || !va_disjoint(mul_sg, sg_in) || !va_same_or_disjoint(add_n, mul_sg);
                                bool move_ok = va_disjoint(add_n, wd);
                                for (uint8_t r = 0u; r < orig_moe.n_reads && move_ok; ++r) {
                                    if (va_range_overlap(orig_moe.reads[r], msg_r)) need_msg_redir = true;
                                    const bool is_x = (orig_moe.reads[r].beg == orig_moe.moe_args.ffn_x_va);
                                    if (!is_x && va_range_overlap(orig_moe.reads[r], add_r)) move_ok = false;
                                }
                                // Only verify intervening items (anc_moe, e) do not clobber orig_moe's inputs or use moe_scratch!
                                for (size_t j = (size_t) anc_moe + 1u; j < e && move_ok; ++j) {
                                    const auto & sl = anchors[j];
                                    for (uint32_t k = 0u; k < sl.cnt && move_ok; ++k) {
                                        const auto & jit = st->items[sl.beg + k];
                                        if (jit.uses_moe_scratch) { move_ok = false; break; }
                                        for (uint8_t w = 0u; w < jit.n_writes; ++w) {
                                            for (uint8_t r = 0u; r < orig_moe.n_reads; ++r) {
                                                if (va_range_overlap(jit.writes[w], orig_moe.reads[r])) { move_ok = false; break; }
                                            }
                                        }
                                    }
                                }
                                if (move_ok) {
                                    const int32_t e_mul = st->exec_idx_map.get(mul_sg);
                                    const int32_t e_add = st->exec_idx_map.get(add_n);
                                    int32_t fset[4];
                                    int fn = 0;
                                    fset[fn++] = (int32_t) e;
                                    if (e_fwd_sg >= 0) fset[fn++] = e_fwd_sg;
                                    fset[fn++] = e_mul;
                                    fset[fn++] = e_add;

                                    agx_va_range all_ins[12];
                                    int32_t      all_prods[12];
                                    int n_ins = 0;
                                    auto add_mi = [&](agx_va_range r, int32_t p) {
                                        if (r.beg < r.end && n_ins < 12) { all_ins[n_ins] = r; all_prods[n_ins++] = p; }
                                    };
                                    add_mi(tensor_va_range(wd),    tensor_prod_idx(wd));
                                    add_mi(tensor_va_range(act),   tensor_prod_idx(act));
                                    add_mi(tensor_va_range(sg_in), tensor_prod_idx(sg_in));
                                    for (uint8_t r = 0u; r < orig_moe.n_reads; ++r) add_mi(orig_moe.reads[r], -1);

                                    agx_va_range extra_ins[3];
                                    int n_extra = 0;
                                    for (int k = 0; k < std::min(n_ins, 3); ++k) {
                                        if (all_prods[k] >= (int32_t) e) extra_ins[n_extra++] = all_ins[k];
                                    }
                                    agx_va_range outs[2]    = { add_r, msg_r };
                                    int32_t      outs_ex[2] = { e_add, e_mul };
                                    const bool   can_redir  = (st->redirect_tmp_bo != nullptr && ggml_nbytes(mul_sg) <= redir_slot_cap_B);
                                    bool         use_act_redir = false;
                                    int32_t      anc        = -1;
                                    if (!need_msg_redir) {
                                        anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                               extra_ins, n_extra, outs, outs_ex, 2);
                                        if (anc < 0 && can_redir) {
                                            need_msg_redir = true;
                                        }
                                    }
                                    if (need_msg_redir && can_redir) {
                                        anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                               extra_ins, n_extra, outs, outs_ex, 1);
                                    }
                                    // Rescue when intervening sg_mm (when shexp_gu ran without with_sg) clobbers act's freed VA:
                                    // redirect sole-use act out of ITEM_SHEXP_GU_SILU into redirect_tmp_bo!
                                    if (anc < 0 && e_act_gu >= 0) {
                                        agx_va_range na_ins[12];
                                        int32_t      na_prods[12];
                                        int na_n = 0;
                                        auto add_na = [&](agx_va_range r, int32_t p) {
                                            if (r.beg < r.end && na_n < 12) { na_ins[na_n] = r; na_prods[na_n++] = p; }
                                        };
                                        add_na(tensor_va_range(wd),    tensor_prod_idx(wd));
                                        add_na(tensor_va_range(sg_in), tensor_prod_idx(sg_in));
                                        for (uint8_t r = 0u; r < orig_moe.n_reads; ++r) add_na(orig_moe.reads[r], -1);
                                        agx_va_range na_extra[2];
                                        int na_ne = 0;
                                        for (int k = 0; k < std::min(na_n, 2); ++k) {
                                            if (na_prods[k] >= (int32_t) e) na_extra[na_ne++] = na_ins[k];
                                        }
                                        if (!need_msg_redir) {
                                            anc = find_safe_anchor(fset, fn, na_ins, na_prods, na_n,
                                                                   na_extra, na_ne, outs, outs_ex, 2);
                                            if (anc < 0 && can_redir) {
                                                need_msg_redir = true;
                                            }
                                        }
                                        if (anc < 0 && need_msg_redir && can_redir) {
                                            anc = find_safe_anchor(fset, fn, na_ins, na_prods, na_n,
                                                                   na_extra, na_ne, outs, outs_ex, 1);
                                        }
                                        if (anc >= 0) {
                                            use_act_redir = true;
                                        }
                                    }
                                    agx_va_range act_m_redir = { 0, 0 };
                                    agx_va_range msg_redir   = { 0, 0 };
                                    int act_m_slot = -1;
                                    bool act_m_ok     = !use_act_redir;
                                    bool msg_redir_ok = !need_msg_redir;
                                    if (anc >= 0 && use_act_redir) {
                                        act_m_ok = try_reserve_redir_slot((size_t) e_act_gu, (size_t) anc,
                                                                          ggml_nbytes(act), &act_m_redir, &act_m_slot);
                                    }
                                    if (anc >= 0 && act_m_ok && need_msg_redir) {
                                        msg_redir_ok = try_reserve_redir_slot((size_t) anc, (size_t) anc,
                                                                              ggml_nbytes(mul_sg), &msg_redir);
                                        if (!msg_redir_ok && act_m_slot >= 0) {
                                            unlock_redir_slot(act_m_slot, (size_t) e_act_gu, (size_t) anc);
                                        }
                                    }
                                    if (anc >= 0 && act_m_ok && msg_redir_ok) {
                                        if (use_act_redir) {
                                            auto & git = st->items[anchors[(size_t) e_act_gu].beg];
                                            shexp_gu_silu_push gpc{};
                                            std::memcpy(&gpc, git.push, sizeof(gpc));
                                            gpc.act_va = act_m_redir.beg;
                                            git.set_push(gpc);
                                            for (uint8_t ow = 0u; ow < git.n_writes; ++ow) {
                                                if (git.writes[ow].beg == agx_tensor_gpu_va(act)) {
                                                    git.writes[ow] = act_m_redir;
                                                    break;
                                                }
                                            }
                                            g_redir++;
                                        }
                                        if (e_abs_sg >= 0) {
                                            anchors[(size_t) e_abs_sg].cnt = 0u;
                                            consumed[(size_t) e_abs_sg]    = 1u;
                                        }
                                        agx_exec_item merged_it = orig_moe;
                                        anchors[(size_t) anc_moe].cnt = 0u;
                                        shexp_down_gated_push dpc{};
                                        dpc.wd_va      = wd_va;
                                        dpc.act_va     = use_act_redir ? act_m_redir.beg : agx_tensor_gpu_va(act);
                                        dpc.sg_va      = agx_tensor_gpu_va(sg_in);
                                        dpc.dst_va     = need_msg_redir ? msg_redir.beg : agx_tensor_gpu_va(mul_sg);
                                        dpc.K          = (uint32_t) wd->ne[0];
                                        dpc.N_out      = (uint32_t) wd->ne[1];
                                        dpc.M          = (uint32_t) act->ne[1];
                                        dpc.w_row_B    = wd_row_B;
                                        dpc.act_nb1_v4 = (uint32_t) (act->nb[1] / 16u);
                                        dpc.dst_nb1    = (uint32_t) (mul_sg->nb[1] / 4u);
                                        dpc.w_mode     = wd_mode;
                                        dpc.sg_is_raw  = sg_is_raw ? 1u : 0u;

                                        merged_it.u0                 |= 4u;
                                        merged_it.alias_flags         = 0u;
                                        merged_it.uses_alias_scratch  = false;
                                        merged_it.moe_args.res_va     = dpc.dst_va;
                                        merged_it.moe_args.moe_out_va = agx_tensor_gpu_va(add_n);
                                        merged_it.nodes_covered      += (uint32_t) fn + (e_abs_sg >= 0 ? 1u : 0u);
                                        merged_it.add_read(tensor_va_range(wd));
                                        merged_it.add_read(use_act_redir ? act_m_redir : tensor_va_range(act));
                                        merged_it.add_read(tensor_va_range(sg_in));
                                        merged_it.n_writes = 0u;
                                        merged_it.add_write(need_msg_redir ? msg_redir : msg_r);
                                        merged_it.add_write(add_r);
                                        merged_it.set_push(dpc);
                                        commit_single_item(anc, fset, fn, merged_it);
                                        if (need_msg_redir) g_redir++;
                                        g_sh_dn++;
                                        g_moe_res++;
                                        did_moe_res = true;
                                    }
                                }
                            }
                        }
                    }
                    if (did_moe_res) continue;
                    if ((sg_va_ok || e_sg_gu >= 0) && (act_va_ok || e_act_gu >= 0)) {

                    const int32_t e_mul = st->exec_idx_map.get(mul_sg);
                    int32_t fset[3];
                    int fn = 0;
                    fset[fn++] = (int32_t) e;
                    if (e_fwd_sg >= 0) fset[fn++] = e_fwd_sg;
                    fset[fn++] = e_mul;
                    agx_va_range all_ins[3];
                    int32_t      all_prods[3];
                    int          n_ins = 0;
                    all_ins[n_ins] = tensor_va_range(wd); all_prods[n_ins++] = tensor_prod_idx(wd);
                    const int sg_in_idx = sg_va_ok ? n_ins : -1;
                    if (sg_va_ok) { all_ins[n_ins] = tensor_va_range(sg_in); all_prods[n_ins++] = tensor_prod_idx(sg_in); }
                    if (act_va_ok) { all_ins[n_ins] = tensor_va_range(act); all_prods[n_ins++] = tensor_prod_idx(act); }
                    agx_va_range extra_ins[1];
                    int n_extra = 0;
                    if (sg_in_idx >= 0 && all_prods[sg_in_idx] >= (int32_t) e) extra_ins[n_extra++] = all_ins[sg_in_idx];
                    agx_va_range out_r  = tensor_va_range(mul_sg);
                    int32_t      out_ex = e_mul;
                    bool force_act_redir = !act_va_ok;
                    int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                   extra_ins, n_extra, &out_r, &out_ex, 1);
                    if (anc < 0 && !force_act_redir && e_act_gu >= 0) {
                        // Retry with act redirected out of ITEM_SHEXP_GU_SILU (e.g. sg_mm clobbered act!)
                        n_ins--;
                        anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                               extra_ins, n_extra, &out_r, &out_ex, 1);
                        if (anc >= 0) force_act_redir = true;
                    }
                    agx_va_range act_redir = { 0, 0 };
                    agx_va_range sg_redir  = { 0, 0 };
                    int act_slot = -1;
                    bool act_redir_ok = !force_act_redir;
                    bool sg_redir_ok  = sg_va_ok;
                    if (anc >= 0 && force_act_redir) {
                        act_redir_ok = try_reserve_redir_slot((size_t) e_act_gu, (size_t) anc,
                                                              ggml_nbytes(act), &act_redir, &act_slot);
                    }
                    if (anc >= 0 && act_redir_ok && !sg_va_ok) {
                        sg_redir_ok = try_reserve_redir_slot((size_t) e_sg_gu, (size_t) anc,
                                                             ggml_nbytes(sg_arg), &sg_redir);
                        if (!sg_redir_ok && act_slot >= 0) {
                            unlock_redir_slot(act_slot, (size_t) e_act_gu, (size_t) anc);
                        }
                    }
                    if (anc >= 0 && act_redir_ok && sg_redir_ok) {
                        if (force_act_redir) {
                            auto & git = st->items[anchors[(size_t) e_act_gu].beg];
                            shexp_gu_silu_push gpc{};
                            std::memcpy(&gpc, git.push, sizeof(gpc));
                            gpc.act_va = act_redir.beg;
                            git.set_push(gpc);
                            for (uint8_t ow = 0u; ow < git.n_writes; ++ow) {
                                if (git.writes[ow].beg == agx_tensor_gpu_va(act)) {
                                    git.writes[ow] = act_redir;
                                    break;
                                }
                            }
                            g_redir++;
                        }
                        if (!sg_va_ok) {
                            auto & git = st->items[anchors[(size_t) e_sg_gu].beg];
                            shexp_gu_silu_push gpc{};
                            std::memcpy(&gpc, git.push, sizeof(gpc));
                            gpc.sg_dst_va = sg_redir.beg;
                            git.set_push(gpc);
                            for (uint8_t ow = 0u; ow < git.n_writes; ++ow) {
                                if (git.writes[ow].beg == agx_tensor_gpu_va(sg_arg)) {
                                    git.writes[ow] = sg_redir;
                                    break;
                                }
                            }
                            g_redir++;
                        }
                        if (e_abs_sg >= 0) {
                            anchors[(size_t) e_abs_sg].cnt = 0u;
                            consumed[(size_t) e_abs_sg]    = 1u;
                        }
                        shexp_down_gated_push dpc{};
                        dpc.wd_va      = wd_va;
                        dpc.act_va     = force_act_redir ? act_redir.beg : agx_tensor_gpu_va(act);
                        dpc.sg_va      = sg_va_ok ? agx_tensor_gpu_va(sg_in) : sg_redir.beg;
                        dpc.dst_va     = agx_tensor_gpu_va(mul_sg);
                        dpc.K          = (uint32_t) wd->ne[0];
                        dpc.N_out      = (uint32_t) wd->ne[1];
                        dpc.M          = (uint32_t) act->ne[1];
                        dpc.w_row_B    = wd_row_B;
                        dpc.act_nb1_v4 = (uint32_t) (act->nb[1] / 16u);
                        dpc.dst_nb1    = (uint32_t) (mul_sg->nb[1] / 4u);
                        dpc.w_mode     = wd_mode;
                        dpc.sg_is_raw  = (sg_va_ok && sg_is_raw) ? 1u : 0u;

                        agx_exec_item it{};
                        it.kind          = ITEM_SHEXP_DOWN_GATED;
                        it.gx            = (dpc.N_out + 7u) / 8u;
                        it.gy            = 1u;
                        it.gz            = 1u;
                        it.nodes_covered = (uint32_t) fn + (e_abs_sg >= 0 ? 1u : 0u);
                        for (int r = 0; r < n_ins; ++r) it.add_read(all_ins[r]);
                        if (force_act_redir) it.add_read(act_redir);
                        if (!sg_va_ok)       it.add_read(sg_redir);
                        it.add_write(out_r);
                        it.set_push(dpc);
                        commit_single_item(anc, fset, fn, it);
                        g_sh_dn++;
                        continue;
                    }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 8 (Wave 7 Upgraded): Inkling 2 `mix()` / `msg_mix()` Depth-Mix Attention
        //   - Non-adjacent DAG matching (`mm1 -> sm -> mm2` + `cnt = CONT(TRANSPOSE(states))`)
        //   - Backward absorption of `REPEAT(query)`, `CONT(TRANSPOSE)`, `CONCAT`, & `RMS_NORM(cur, 1e-6)`
        //   - Skips to-be-absorbed `e_rep`/`e_cnt`/`e_cat` in `can_absorb_prev` & supports `alias_tmp_bo`
        //     trampoline when `mm2` aliases `base_states`/`extra_t` at block boundaries (`mix=120/120`!)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_MUL_MAT) {
            struct ggml_tensor * mm1 = node;
            struct ggml_tensor * sm  = next_single_use_compute(mm1, false);
            struct ggml_tensor * mm2 = (sm && sm->op == GGML_OP_SOFT_MAX && !sm->src[1] && !sm->src[2])
                                       ? next_single_use_compute(sm, false) : nullptr;
            if (sm && mm2 && mm2->op == GGML_OP_MUL_MAT &&
                chain_uses_exact(mm2->src[0], sm) && mm2->src[1]) {
                struct ggml_tensor * cnt = mm2->src[1];
                while (cnt && cnt->op == GGML_OP_RESHAPE && cnt->src[0]) cnt = cnt->src[0];
                if (cnt && cnt->op == GGML_OP_CONT && cnt->src[0] &&
                    cnt->src[0]->op == GGML_OP_TRANSPOSE &&
                    cnt->src[0]->src[0] == mm1->src[0] &&
                    chain_uses_exact(mm2->src[1], cnt)) {
                    const struct ggml_tensor * states = mm1->src[0];
                    const struct ggml_tensor * q_in   = mm1->src[1];
                    const struct ggml_tensor * rep_n  = nullptr;
                    const struct ggml_tensor * orig_q = q_in;
                    if (q_in && q_in->op == GGML_OP_REPEAT && q_in->src[0] &&
                        q_in->ne[0] == q_in->src[0]->ne[0] && q_in->ne[1] == q_in->src[0]->ne[1] &&
                        q_in->ne[2] == states->ne[2] && q_in->ne[3] == 1) {
                        rep_n  = q_in;
                        orig_q = q_in->src[0];
                    }
                    float sm_scale = 1.0f, sm_max_bias = 0.0f;
                    std::memcpy(&sm_scale,    sm->op_params, sizeof(float));
                    std::memcpy(&sm_max_bias, (const char *) sm->op_params + 4, sizeof(float));
                    if (sm_max_bias == 0.0f && states && orig_q &&
                        states->type == GGML_TYPE_F32 && orig_q->type == GGML_TYPE_F32 && mm2->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(states) && ggml_is_contiguous(orig_q) && ggml_is_contiguous(mm2) &&
                        states->ne[3] == 1 && orig_q->ne[3] == 1 && mm2->ne[3] == 1 &&
                        states->ne[1] > 0 && states->ne[1] <= 32 &&
                        orig_q->ne[0] == states->ne[0] && orig_q->ne[1] > 0 &&
                        (orig_q->ne[2] == 1 || orig_q->ne[2] == states->ne[2]) &&
                        mm2->ne[0] == orig_q->ne[1] && mm2->ne[1] == states->ne[0] && mm2->ne[2] == states->ne[2] &&
                        agx_tensor_gpu_va(states) != 0 && agx_tensor_gpu_va(orig_q) != 0 && agx_tensor_gpu_va(mm2) != 0) {

                        const int32_t e_sm  = st->exec_idx_map.get(sm);
                        const int32_t e_cnt = st->exec_idx_map.get(cnt);
                        const int32_t e_mm2 = st->exec_idx_map.get(mm2);
                        const int32_t e_rep = rep_n ? st->exec_idx_map.get(rep_n) : -1;

                        int32_t fset[16];
                        int n_fset = 0;
                        fset[n_fset++] = (int32_t) e;
                        fset[n_fset++] = e_sm;
                        if (e_cnt > (int32_t) e) fset[n_fset++] = e_cnt;
                        fset[n_fset++] = e_mm2;

                        // Pre-check backward-absorbable REPEAT(query) and pre-emitted CONT(TRANSPOSE)
                        // so their dead writes do not falsely block absorbing CONCAT / RMS_NORM!
                        agx_va_range orig_q_r = tensor_va_range(orig_q);
                        int32_t e_abs_rep = -1;
                        if (rep_n && e_rep >= 0 && e_rep < (int32_t) e &&
                            st->use_map.get(rep_n) == 1u && (rep_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            can_absorb_prev(e_rep, e, &orig_q_r, 1)) {
                            e_abs_rep = e_rep;
                        }
                        int32_t e_abs_cnt = -1;
                        if (e_cnt >= 0 && e_cnt < (int32_t) e && !consumed[(size_t) e_cnt] &&
                            anchors[(size_t) e_cnt].cnt == 1u &&
                            st->items[anchors[(size_t) e_cnt].beg].kind == ITEM_GENERIC_NODE) {
                            e_abs_cnt = e_cnt;
                        }

                        const struct ggml_tensor * base_states = states;
                        const struct ggml_tensor * extra_t     = nullptr;
                        uint32_t extra_do_rms = 0u;
                        float    extra_eps    = 1e-6f;
                        int32_t  e_abs_cat    = -1;
                        int32_t  e_abs_rms    = -1;

                        if (states->op == GGML_OP_CONCAT && ggml_get_op_params_i32(states, 0) == 1 &&
                            (states->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            st->use_map.get(states) == 2u && states->src[0] && states->src[1]) {
                            const struct ggml_tensor * bs = states->src[0];
                            const struct ggml_tensor * ex = states->src[1];
                            if (bs->type == GGML_TYPE_F32 && ex->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(bs) && ggml_is_contiguous(ex) &&
                                bs->ne[0] == states->ne[0] && bs->ne[1] == states->ne[1] - 1 &&
                                bs->ne[2] == states->ne[2] && bs->ne[3] == 1 &&
                                ex->ne[0] == states->ne[0] && ex->ne[1] == 1 &&
                                ex->ne[2] == states->ne[2] && ex->ne[3] == 1) {
                                int32_t e_cat = st->exec_idx_map.get(states);
                                agx_va_range cat_ins[2] = { tensor_va_range(bs), tensor_va_range(ex) };
                                if (can_absorb_prev(e_cat, e, cat_ins, 2, e_abs_rep, e_abs_cnt)) {
                                    e_abs_cat   = e_cat;
                                    base_states = bs;
                                    extra_t     = ex;
                                    const struct ggml_tensor * ex_r = strip_reshape(ex);
                                    if (ex_r && ex_r->op == GGML_OP_RMS_NORM &&
                                        (ex_r->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        st->use_map.get(ex_r) == 1u &&
                                        ex_r->src[0] && ex_r->src[0]->type == GGML_TYPE_F32 &&
                                        ggml_is_contiguous(ex_r->src[0]) &&
                                        ggml_nelements(ex_r->src[0]) == ggml_nelements(ex)) {
                                        int32_t e_rms = st->exec_idx_map.get(ex_r);
                                        agx_va_range rms_in = tensor_va_range(ex_r->src[0]);
                                        if (can_absorb_prev(e_rms, e, &rms_in, 1, e_abs_cat, e_abs_rep, e_abs_cnt)) {
                                            e_abs_rms    = e_rms;
                                            extra_t      = ex_r->src[0];
                                            extra_do_rms = 1u;
                                            std::memcpy(&extra_eps, ex_r->op_params, sizeof(float));
                                        }
                                    }
                                }
                            }
                        } else if (states->ne[1] == 1 && states->op == GGML_OP_RMS_NORM &&
                                   (states->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                   st->use_map.get(states) == 2u &&
                                   states->src[0] && states->src[0]->type == GGML_TYPE_F32 &&
                                   ggml_is_contiguous(states->src[0])) {
                            int32_t e_rms = st->exec_idx_map.get(states);
                            agx_va_range rms_in = tensor_va_range(states->src[0]);
                            if (can_absorb_prev(e_rms, e, &rms_in, 1, e_abs_rep, e_abs_cnt)) {
                                e_abs_rms    = e_rms;
                                base_states  = nullptr;
                                extra_t      = states->src[0];
                                extra_do_rms = 1u;
                                std::memcpy(&extra_eps, states->op_params, sizeof(float));
                            }
                        }

                        // Wave 8: Try fusing trailing `[CONT(VIEW_3D)] -> RMS_NORM -> MUL(1D w)` (56/58 of rms=58!)
                        const int64_t D_mix = states->ne[0];
                        const int64_t Q_mix = orig_q->ne[1];
                        const int64_t M_mix = states->ne[2];
                        const uint64_t bs_va = base_states ? agx_tensor_gpu_va(base_states) : 0ull;
                        const uint64_t ex_va = extra_t     ? agx_tensor_gpu_va(extra_t)     : 0ull;
                        const uint64_t oq_va = agx_tensor_gpu_va(orig_q);
                        const bool q4_in_ok  = (Q_mix >= 1 && Q_mix <= 3) && ((D_mix & 3) == 0) &&
                                               (((bs_va | ex_va | oq_va) & 15ull) == 0ull);

                        auto match_mix_rms_mul = [&](const struct ggml_tensor * src_t,
                                                     float * out_eps,
                                                     const struct ggml_tensor ** out_w,
                                                     struct ggml_tensor ** out_rms,
                                                     struct ggml_tensor ** out_mul) -> bool {
                            struct ggml_tensor * rn = next_single_use_compute(src_t, false);
                            if (!rn || rn->op != GGML_OP_RMS_NORM ||
                                rn->ne[0] != D_mix || rn->ne[1] != M_mix || rn->ne[2] != 1 || rn->ne[3] != 1) {
                                return false;
                            }
                            struct ggml_tensor * mn = next_single_use_compute(rn, false);
                            if (!mn || mn->op != GGML_OP_MUL || mn->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(mn) || !ggml_are_same_shape(rn, mn)) {
                                return false;
                            }
                            const uint64_t mva = agx_tensor_gpu_va(mn);
                            if (mva == 0ull || (mva & 15ull) != 0ull) return false;
                            const struct ggml_tensor * w = nullptr;
                            if (chain_uses_exact(mn->src[0], rn))      w = mn->src[1];
                            else if (chain_uses_exact(mn->src[1], rn)) w = mn->src[0];
                            if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
                                w->ne[0] != D_mix || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
                                return false;
                            }
                            const uint64_t wva = agx_tensor_gpu_va(w);
                            if (wva == 0ull || (wva & 15ull) != 0ull || !va_disjoint(mn, w)) return false;
                            std::memcpy(out_eps, rn->op_params, sizeof(float));
                            *out_w   = w;
                            *out_rms = rn;
                            *out_mul = mn;
                            return true;
                        };

                        uint32_t mix_norm_flags = 0u;
                        float    mix_norm_eps   = 1e-6f;
                        uint32_t mix_rms_cnt    = 0u;
                        uint32_t mix_cont_cnt   = 0u;
                        struct ggml_tensor *       mix_outs_t[3] = { mm2, nullptr, nullptr };
                        const struct ggml_tensor * mix_nw_t[3]   = { nullptr, nullptr, nullptr };
                        int32_t extra_fset[9];
                        int     n_extra_fset = 0;

                        if (q4_in_ok &&
                            (mm2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && e_mm2 > (int32_t) e) {
                            if (Q_mix == 1 && st->use_map.get(mm2) == 1u) {
                                struct ggml_tensor * u0 = st->first_use.get(mm2);
                                struct ggml_tensor * c0 = nullptr;
                                if (u0 && u0->op == GGML_OP_VIEW && (u0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                    u0->view_src == mm2 && u0->view_offs == 0u &&
                                    u0->ne[0] == 1 && u0->ne[1] == D_mix && u0->ne[2] == M_mix && u0->ne[3] == 1 &&
                                    u0->nb[1] == mm2->nb[1] && u0->nb[2] == mm2->nb[2] &&
                                    st->use_map.get(u0) == 1u) {
                                    struct ggml_tensor * cand_c = st->first_use.get(u0);
                                    if (cand_c && cand_c->op == GGML_OP_CONT && ggml_is_contiguous(cand_c) &&
                                        cand_c->type == GGML_TYPE_F32 && ggml_nelements(cand_c) == D_mix * M_mix) {
                                        c0 = cand_c;
                                    }
                                }
                                float eps0 = 1e-6f;
                                const struct ggml_tensor * nw0 = nullptr;
                                struct ggml_tensor * rn0 = nullptr, * mn0 = nullptr;
                                if (c0 && match_mix_rms_mul(c0, &eps0, &nw0, &rn0, &mn0)) {
                                    extra_fset[n_extra_fset++] = st->exec_idx_map.get(c0);
                                    extra_fset[n_extra_fset++] = st->exec_idx_map.get(rn0);
                                    extra_fset[n_extra_fset++] = st->exec_idx_map.get(mn0);
                                    mix_outs_t[0]  = mn0;
                                    mix_nw_t[0]    = nw0;
                                    mix_norm_eps   = eps0;
                                    mix_norm_flags = 3u;
                                    mix_rms_cnt    = 1u;
                                    mix_cont_cnt   = 1u;
                                } else if (!c0 && match_mix_rms_mul(mm2, &eps0, &nw0, &rn0, &mn0)) {
                                    extra_fset[n_extra_fset++] = st->exec_idx_map.get(rn0);
                                    extra_fset[n_extra_fset++] = st->exec_idx_map.get(mn0);
                                    mix_outs_t[0]  = mn0;
                                    mix_nw_t[0]    = nw0;
                                    mix_norm_eps   = eps0;
                                    mix_norm_flags = 2u;
                                    mix_rms_cnt    = 1u;
                                }
                            } else if ((Q_mix == 2 || Q_mix == 3) && st->use_map.get(mm2) == (uint32_t) Q_mix) {
                                struct ggml_tensor * c_arr[3] = {}, * r_arr[3] = {}, * m_arr[3] = {};
                                const struct ggml_tensor * w_arr[3] = {};
                                float eps_arr[3] = {};
                                int found_mask = 0;
                                const size_t scan_end = std::min(n_exec, (size_t) e_mm2 + 32u);
                                for (size_t j = (size_t) e_mm2 + 1u; j < scan_end; ++j) {
                                    if (consumed[j]) continue;
                                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                                    if (cand->op != GGML_OP_CONT || !cand->src[0] || cand->src[0]->op != GGML_OP_VIEW) continue;
                                    const struct ggml_tensor * v = cand->src[0];
                                    if (v->view_src != mm2 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                        st->use_map.get(v) != 1u ||
                                        v->ne[0] != 1 || v->ne[1] != D_mix || v->ne[2] != M_mix || v->ne[3] != 1 ||
                                        v->nb[1] != mm2->nb[1] || v->nb[2] != mm2->nb[2]) continue;
                                    if ((v->view_offs % sizeof(float)) != 0u) continue;
                                    const int64_t qj = (int64_t) (v->view_offs / sizeof(float));
                                    if (qj < 0 || qj >= Q_mix || (found_mask & (1 << qj)) != 0) continue;
                                    if (match_mix_rms_mul(cand, &eps_arr[qj], &w_arr[qj], &r_arr[qj], &m_arr[qj])) {
                                        c_arr[qj] = cand;
                                        found_mask |= (1 << qj);
                                    }
                                }
                                if (found_mask == ((1 << Q_mix) - 1)) {
                                    bool multi_ok = true;
                                    for (int64_t qj = 0; qj < Q_mix && multi_ok; ++qj) {
                                        if (std::fabs(eps_arr[qj] - eps_arr[0]) > 1e-9f) multi_ok = false;
                                        for (int64_t qk = 0; qk < Q_mix; ++qk) {
                                            if (!va_disjoint(w_arr[qk], m_arr[qj])) multi_ok = false;
                                            if (qk < qj && !va_disjoint(m_arr[qk], m_arr[qj])) multi_ok = false;
                                        }
                                    }
                                    if (multi_ok) {
                                        for (int64_t qj = 0; qj < Q_mix; ++qj) {
                                            extra_fset[n_extra_fset++] = st->exec_idx_map.get(c_arr[qj]);
                                            extra_fset[n_extra_fset++] = st->exec_idx_map.get(r_arr[qj]);
                                            extra_fset[n_extra_fset++] = st->exec_idx_map.get(m_arr[qj]);
                                            mix_outs_t[qj] = m_arr[qj];
                                            mix_nw_t[qj]   = w_arr[qj];
                                        }
                                        mix_norm_eps   = eps_arr[0];
                                        mix_norm_flags = 3u;
                                        mix_rms_cnt    = (uint32_t) Q_mix;
                                        mix_cont_cnt   = (uint32_t) Q_mix;
                                    }
                                }
                            }
                        }

                        // Attempt fused mix + trailing rms_norm first; fall back cleanly to plain mix if anchor is blocked!
                        bool mix_committed = false;
                        for (int pass = (mix_norm_flags != 0u ? 0 : 1); pass < 2 && !mix_committed; ++pass) {
                            const bool with_rms = (pass == 0);
                            int cur_fset_n = n_fset;
                            if (with_rms) {
                                for (int k = 0; k < n_extra_fset; ++k) fset[cur_fset_n++] = extra_fset[k];
                            }

                            agx_va_range all_ins[6];
                            int32_t      all_prods[6];
                            int          n_all_ins = 0;
                            if (base_states) {
                                all_ins[n_all_ins]   = tensor_va_range(base_states);
                                all_prods[n_all_ins] = tensor_prod_idx(base_states);
                                n_all_ins++;
                            }
                            if (extra_t) {
                                all_ins[n_all_ins]   = tensor_va_range(extra_t);
                                all_prods[n_all_ins] = tensor_prod_idx(extra_t);
                                n_all_ins++;
                            }
                            all_ins[n_all_ins]   = orig_q_r;
                            all_prods[n_all_ins] = tensor_prod_idx(orig_q);
                            n_all_ins++;

                            agx_va_range extra_first[4];
                            int          n_extra_first = 0;
                            extra_first[n_extra_first++] = orig_q_r;

                            int n_outs = 1;
                            agx_va_range outs_r[3];
                            int32_t      outs_ex[3];
                            if (with_rms) {
                                n_outs = (Q_mix >= 2) ? (int) Q_mix : 1;
                                for (int qj = 0; qj < n_outs; ++qj) {
                                    outs_r[qj]  = tensor_va_range(mix_outs_t[qj]);
                                    outs_ex[qj] = st->exec_idx_map.get(mix_outs_t[qj]);
                                    all_ins[n_all_ins]       = tensor_va_range(mix_nw_t[qj]);
                                    all_prods[n_all_ins++]   = tensor_prod_idx(mix_nw_t[qj]);
                                    extra_first[n_extra_first++] = tensor_va_range(mix_nw_t[qj]);
                                }
                            } else {
                                outs_r[0]  = tensor_va_range(mm2);
                                outs_ex[0] = e_mm2;
                            }

                            struct ggml_tensor * out0_t = with_rms ? mix_outs_t[0] : mm2;
                            const bool fused_q4 = (Q_mix <= 4) && ((D_mix & 3) == 0) &&
                                                  (((bs_va | ex_va | oq_va) & 15ull) == 0ull);
                            const uint32_t S_base_mix = (uint32_t) states->ne[1] - (extra_t ? 1u : 0u);
                            auto mix_out_safe_vs_inputs = [&](const struct ggml_tensor * oq, bool single_dm_out) -> bool {
                                const uint64_t oq_out_va = agx_tensor_gpu_va(oq);
                                const bool inplace_ok = fused_q4 && single_dm_out;
                                const bool ex_ok = !extra_t || va_disjoint(extra_t, oq) || (inplace_ok && oq_out_va == ex_va);
                                const bool bs_ok = !base_states || va_disjoint(base_states, oq) ||
                                                   (inplace_ok && S_base_mix == 1u && oq_out_va == bs_va);
                                return ex_ok && bs_ok && va_disjoint(orig_q, oq);
                            };
                            uint8_t mix_amask = 0u;
                            uint32_t n_alias_slots = 0u;
                            if (with_rms && n_outs >= 2) {
                                for (int qj = 0; qj < n_outs; ++qj) {
                                    const struct ggml_tensor * oq = mix_outs_t[qj];
                                    if (!mix_out_safe_vs_inputs(oq, true)) {
                                        mix_amask |= (uint8_t) (2u << qj);
                                        n_alias_slots++;
                                    }
                                }
                            } else {
                                if (!mix_out_safe_vs_inputs(out0_t, with_rms || Q_mix == 1) ||
                                    (with_rms && mix_nw_t[0] && !va_disjoint(mix_nw_t[0], out0_t))) {
                                    mix_amask     = 1u;
                                    n_alias_slots = 1u;
                                }
                            }
                            const bool mix_alias = (mix_amask != 0u);

                            const int32_t anc = find_safe_anchor(fset, cur_fset_n, all_ins, all_prods, n_all_ins,
                                                                 extra_first, n_extra_first, outs_r, outs_ex, n_outs,
                                                                 false, e_mm2);
                            if (anc >= 0 && (!mix_alias || !alias_scratch_locked[(size_t) anc])) {
                                if (e_abs_cat >= 0) { anchors[(size_t) e_abs_cat].cnt = 0u; consumed[(size_t) e_abs_cat] = 1u; }
                                if (e_abs_rms >= 0) { anchors[(size_t) e_abs_rms].cnt = 0u; consumed[(size_t) e_abs_rms] = 1u; }
                                if (e_abs_rep >= 0) { anchors[(size_t) e_abs_rep].cnt = 0u; consumed[(size_t) e_abs_rep] = 1u; }
                                if (e_abs_cnt >= 0) { anchors[(size_t) e_abs_cnt].cnt = 0u; consumed[(size_t) e_abs_cnt] = 1u; }

                                mix_attn_push mpc{};
                                mpc.states_va    = bs_va;
                                mpc.extra_va     = ex_va;
                                mpc.queries_va   = oq_va;
                                mpc.out_va       = agx_tensor_gpu_va(out0_t);
                                mpc.out1_va      = (with_rms && n_outs >= 2) ? agx_tensor_gpu_va(mix_outs_t[1]) : 0ull;
                                mpc.out2_va      = (with_rms && n_outs >= 3) ? agx_tensor_gpu_va(mix_outs_t[2]) : 0ull;
                                mpc.norm_w0_va   = (with_rms && mix_nw_t[0]) ? agx_tensor_gpu_va(mix_nw_t[0])   : 0ull;
                                mpc.norm_w1_va   = (with_rms && mix_nw_t[1]) ? agx_tensor_gpu_va(mix_nw_t[1])   : 0ull;
                                mpc.norm_w2_va   = (with_rms && mix_nw_t[2]) ? agx_tensor_gpu_va(mix_nw_t[2])   : 0ull;
                                mpc.n_embd       = (uint32_t) D_mix;
                                mpc.n_states     = (uint32_t) states->ne[1];
                                mpc.n_queries    = (uint32_t) Q_mix;
                                mpc.n_tokens     = (uint32_t) M_mix;
                                mpc.q_ne2        = (uint32_t) orig_q->ne[2];
                                mpc.extra_do_rms = extra_do_rms;
                                mpc.scale        = sm_scale;
                                mpc.extra_eps    = extra_eps;
                                mpc.norm_eps     = with_rms ? mix_norm_eps   : 1e-6f;
                                mpc.norm_flags   = with_rms ? mix_norm_flags : 0u;

                                agx_exec_item it{};
                                it.kind          = ITEM_MIX_ATTN;
                                it.gx            = fused_q4 ? 1u : mpc.n_queries;
                                it.gy            = mpc.n_tokens;
                                it.gz            = 1u;
                                it.nodes_covered = (uint32_t) cur_fset_n
                                                 + (e_abs_cat >= 0 ? 1u : 0u) + (e_abs_rms >= 0 ? 1u : 0u)
                                                 + (e_abs_rep >= 0 ? 1u : 0u) + (e_abs_cnt >= 0 ? 1u : 0u);
                                if (mix_alias) {
                                    const uint32_t one_floats = (with_rms ? 1u : mpc.n_queries) * mpc.n_embd * mpc.n_tokens;
                                    const size_t   slot_B     = agx_align_up((size_t) one_floats * sizeof(float), 256u);
                                    it.uses_alias_scratch = true;
                                    it.alias_flags        = mix_amask;
                                    it.alias_floats0      = one_floats;
                                    it.alias_tmp_off_B    = (uint32_t) slot_B;
                                    it.alias_tmp_need_B   = agx_align_up(slot_B * n_alias_slots, AGX_PAGE_SIZE);
                                }
                                for (int r = 0; r < n_all_ins; ++r) it.add_read(all_ins[r]);
                                for (int w = 0; w < n_outs; ++w)    it.add_write(outs_r[w]);
                                it.set_push(mpc);
                                commit_single_item(anc, fset, cur_fset_n, it);
                                st->stats.fused_mix_hits++;
                                g_mix++;
                                if (with_rms) {
                                    st->stats.fused_rms_mul_hits += mix_rms_cnt;
                                    g_rms_mul                    += mix_rms_cnt;
                                    g_mix_rms                    += mix_rms_cnt;
                                    st->stats.fused_cont_absorbed += mix_cont_cnt;
                                    g_cont_abs                    += mix_cont_cnt;
                                }
                                mix_committed = true;
                            }
                        }
                        if (mix_committed) continue;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 13 (Wave 6 NEW): Full Fused MoE Block (`M = 1..8192`)
        //   MUL_MAT_ID(gate_up) -> [NVFP4 scale2] -> SiTU / SwiGLU / GeGLU ->
        //   MUL_MAT_ID(down)    -> [NVFP4 scale2] -> MUL(router_w) -> (K-1)x ADD
        //   Collapsed into ONE `agx_moe_dispatch_fused_situ_down` call!
        //   Eliminates ~150+ ms/ubatch of unfused scale2/SiTU/wsum DRAM traffic on pp512/pp2048!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_MUL_MAT_ID &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(node) && agx_moe_supports_mul_mat_id(node)) {
            struct ggml_tensor * mm_gu = node;
            const struct ggml_tensor * w_gu = mm_gu->src[0];
            const struct ggml_tensor * x_in = mm_gu->src[1];
            const struct ggml_tensor * ids  = mm_gu->src[2];
            agx_weight_layout gu_layout = AGX_WEIGHT_F32;
            const int64_t n_embd   = w_gu->ne[0];
            const int64_t n_ff     = w_gu->ne[1] / 2;
            const int64_t n_expert = w_gu->ne[2];
            const int64_t top_k    = ids->ne[0];
            const int64_t M        = ids->ne[1];
            if (x_in->ne[1] == 1 && (w_gu->ne[1] & 1) == 0 && n_ff > 0 && n_embd > 0 &&
                M >= 1 && M <= 8192 && top_k >= 2 && top_k <= 32 &&
                n_expert > 0 && n_expert <= (int64_t) AGX_MOE_MAX_EXPERTS &&
                agx_gemm_infer_weight_layout(w_gu, &gu_layout) &&
                ((gu_layout != AGX_WEIGHT_NVFP4_REPACKED && gu_layout != AGX_WEIGHT_Q4_0_REPACKED) || (n_ff & 15) == 0)) {

                struct mmid_scale2_match {
                    struct ggml_tensor *       out = nullptr;
                    const struct ggml_tensor * w_s = nullptr;
                    struct ggml_tensor *       rep = nullptr;
                    struct ggml_tensor *       gr  = nullptr;
                    struct ggml_tensor *       mul = nullptr;
                };
                auto match_mmid_scale2 = [&](struct ggml_tensor * mm_n) -> mmid_scale2_match {
                    mmid_scale2_match m;
                    m.out = mm_n;
                    if (st->use_map.get(mm_n) != 1u) return m;
                    struct ggml_tensor * cand = st->first_use.get(mm_n);
                    if (!cand || cand->op != GGML_OP_MUL || (cand->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                        cand->type != GGML_TYPE_F32 || !ggml_is_contiguous(cand)) return m;
                    struct ggml_tensor * s_gr = (cand->src[0] == mm_n) ? cand->src[1]
                                              : ((cand->src[1] == mm_n) ? cand->src[0] : nullptr);
                    if (!s_gr || s_gr->op != GGML_OP_GET_ROWS || (s_gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                        st->use_map.get(s_gr) != 1u || s_gr->src[1] != ids || !s_gr->src[0]) return m;
                    struct ggml_tensor * s_rep = nullptr;
                    const struct ggml_tensor * w_s = nullptr;
                    if (s_gr->src[0]->op == GGML_OP_REPEAT &&
                        (s_gr->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        st->use_map.get(s_gr->src[0]) == 1u && s_gr->src[0]->src[0]) {
                        s_rep = s_gr->src[0];
                        w_s   = strip_reshape(s_rep->src[0]);
                    } else {
                        w_s   = strip_reshape(s_gr->src[0]);
                    }
                    if (!w_s || w_s->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_s) ||
                        ggml_nelements(w_s) != n_expert || agx_tensor_gpu_va(w_s) == 0) return m;
                    m.out = cand;
                    m.w_s = w_s;
                    m.rep = s_rep;
                    m.gr  = s_gr;
                    m.mul = cand;
                    return m;
                };

                mmid_scale2_match gu_m = match_mmid_scale2(mm_gu);
                struct ggml_tensor * gu_out = gu_m.out;

                // Locate downstream `mm_dn = MUL_MAT_ID(down_exps, act_out, ids)` in window
                struct ggml_tensor * mm_dn = nullptr;
                const size_t w_dn_end = std::min(n_exec, e + 48u);
                for (size_t j = e + 1u; j < w_dn_end; ++j) {
                    if (consumed[j]) continue;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                    if (cand->op == GGML_OP_MUL_MAT_ID && cand->src[2] == ids &&
                        cand->src[0] && cand->src[0]->ne[0] == n_ff &&
                        cand->src[0]->ne[1] == n_embd && cand->src[0]->ne[2] == n_expert &&
                        (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && cand->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(cand) && agx_moe_supports_mul_mat_id(cand)) {
                        mm_dn = cand;
                        break;
                    }
                }

                agx_weight_layout dn_layout = AGX_WEIGHT_F32;
                if (mm_dn && mm_dn->src[1] &&
                    st->use_map.get(gu_out) == 2u &&
                    st->use_map.get(mm_dn->src[1]) == 1u &&
                    (mm_dn->src[1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    agx_gemm_infer_weight_layout(mm_dn->src[0], &dn_layout)) {

                    auto is_gu_half_view = [&](const struct ggml_tensor * v, size_t off_B) -> bool {
                        return v && v->op == GGML_OP_VIEW && v->view_src == gu_out && v->view_offs == off_B &&
                               v->ne[0] == n_ff && v->ne[1] == top_k && v->ne[2] == M && v->ne[3] == 1 &&
                               v->nb[0] == sizeof(float) && v->nb[1] == gu_out->nb[1] && v->nb[2] == gu_out->nb[2];
                    };

                    struct ggml_tensor * act_out = mm_dn->src[1];
                    struct ggml_tensor * act_nodes[10] = {};
                    int n_act_nodes = 0;
                    bool act_ok = false;
                    agx_moe_act_op act_op = AGX_MOE_ACT_SITU;
                    float situ_beta = 0.0f, situ_lb = 0.0f;

                    if (act_out->op == GGML_OP_MUL && act_out->src[0] && act_out->src[1]) {
                        auto try_situ_order = [&](struct ggml_tensor * m1, struct ggml_tensor * up_br) -> bool {
                            if (!m1 || m1->op != GGML_OP_MUL || st->use_map.get(m1) != 1u ||
                                (m1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !m1->src[0] || !m1->src[1]) return false;
                            // Match gate branch: m1 = MUL(SCALE(TANH(SCALE(gate_v, 1/b)), b), SIGMOID(gate_v))
                            struct ggml_tensor * s2 = nullptr, * sg = nullptr;
                            if (m1->src[0]->op == GGML_OP_SCALE && m1->src[1]->op == GGML_OP_UNARY) {
                                s2 = m1->src[0]; sg = m1->src[1];
                            } else if (m1->src[1]->op == GGML_OP_SCALE && m1->src[0]->op == GGML_OP_UNARY) {
                                s2 = m1->src[1]; sg = m1->src[0];
                            } else {
                                return false;
                            }
                            if (ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID ||
                                st->use_map.get(s2) != 1u || (s2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                st->use_map.get(sg) != 1u || (sg->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                            struct ggml_tensor * t1 = s2->src[0];
                            if (!t1 || t1->op != GGML_OP_UNARY || ggml_get_unary_op(t1) != GGML_UNARY_OP_TANH ||
                                st->use_map.get(t1) != 1u || (t1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                            struct ggml_tensor * s1 = t1->src[0];
                            if (!s1 || s1->op != GGML_OP_SCALE ||
                                st->use_map.get(s1) != 1u || (s1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                            const struct ggml_tensor * gate_v = s1->src[0];
                            if (!gate_v || sg->src[0] != gate_v ||
                                !is_gu_half_view(gate_v, 0u) || st->use_map.get(gate_v) != 2u) return false;
                            float k1 = 0, b1 = 0, k2 = 0, b2 = 0;
                            read_scale_params(s1, &k1, &b1);
                            read_scale_params(s2, &k2, &b2);
                            if (b1 != 0.0f || b2 != 0.0f || k2 <= 0.0f || std::fabs(k1 * k2 - 1.0f) >= 1e-4f) return false;

                            // Match up branch: either SCALE(TANH(SCALE(up_v, 1/lb)), lb) or raw up_v
                            int na = 0;
                            act_nodes[na++] = s1;
                            act_nodes[na++] = t1;
                            act_nodes[na++] = s2;
                            act_nodes[na++] = sg;
                            act_nodes[na++] = m1;
                            float lb = 0.0f;
                            if (up_br && up_br->op == GGML_OP_SCALE) {
                                struct ggml_tensor * s4 = up_br;
                                if (st->use_map.get(s4) != 1u || (s4->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                                struct ggml_tensor * t2 = s4->src[0];
                                if (!t2 || t2->op != GGML_OP_UNARY || ggml_get_unary_op(t2) != GGML_UNARY_OP_TANH ||
                                    st->use_map.get(t2) != 1u || (t2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                                struct ggml_tensor * s3 = t2->src[0];
                                if (!s3 || s3->op != GGML_OP_SCALE ||
                                    st->use_map.get(s3) != 1u || (s3->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                                const struct ggml_tensor * up_v = s3->src[0];
                                if (!is_gu_half_view(up_v, (size_t) n_ff * sizeof(float)) || st->use_map.get(up_v) != 1u) return false;
                                float k3 = 0, b3 = 0, k4 = 0, b4 = 0;
                                read_scale_params(s3, &k3, &b3);
                                read_scale_params(s4, &k4, &b4);
                                if (b3 != 0.0f || b4 != 0.0f || k4 <= 0.0f || std::fabs(k3 * k4 - 1.0f) >= 1e-4f) return false;
                                lb = k4;
                                act_nodes[na++] = s3;
                                act_nodes[na++] = t2;
                                act_nodes[na++] = s4;
                            } else if (is_gu_half_view(up_br, (size_t) n_ff * sizeof(float)) && st->use_map.get(up_br) == 1u) {
                                lb = 0.0f;
                            } else {
                                return false;
                            }
                            act_nodes[na++] = act_out;
                            n_act_nodes = na;
                            act_op    = AGX_MOE_ACT_SITU;
                            situ_beta = k2;
                            situ_lb   = lb;
                            return true;
                        };
                        act_ok = try_situ_order(act_out->src[0], act_out->src[1]) ||
                                 try_situ_order(act_out->src[1], act_out->src[0]);
                    } else if (act_out->op == GGML_OP_GLU && act_out->src[0] && act_out->src[1] &&
                               ggml_get_op_params_i32(act_out, 1) == 0 &&
                               is_gu_half_view(act_out->src[0], 0u) && st->use_map.get(act_out->src[0]) == 1u &&
                               is_gu_half_view(act_out->src[1], (size_t) n_ff * sizeof(float)) && st->use_map.get(act_out->src[1]) == 1u) {
                        const auto gop = ggml_get_glu_op(act_out);
                        if (gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU) {
                            act_op = (gop == GGML_GLU_OP_SWIGLU) ? AGX_MOE_ACT_SILU : AGX_MOE_ACT_GELU;
                            act_nodes[0] = act_out;
                            n_act_nodes  = 1;
                            act_ok       = true;
                        }
                    }

                    if (act_ok) {
                        mmid_scale2_match dn_m = match_mmid_scale2(mm_dn);
                        struct ggml_tensor * dn_out = dn_m.out;
                        struct ggml_tensor * mul_w  = next_single_use_compute(dn_out, false);
                        const struct ggml_tensor * weights = nullptr;
                        if (mul_w && mul_w->op == GGML_OP_MUL && mul_w->type == GGML_TYPE_F32 &&
                            (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_is_contiguous(mul_w) &&
                            mul_w->ne[0] == n_embd && mul_w->ne[1] == top_k && mul_w->ne[2] == M && mul_w->ne[3] == 1 &&
                            st->use_map.get(mul_w) == (uint32_t) top_k) {
                            weights = (mul_w->src[0] == dn_out) ? mul_w->src[1]
                                    : ((mul_w->src[1] == dn_out) ? mul_w->src[0] : nullptr);
                        }
                        if (weights && weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) &&
                            weights->ne[0] == 1 && weights->ne[1] == top_k && weights->ne[2] == M && weights->ne[3] == 1 &&
                            agx_tensor_gpu_va(weights) != 0) {
                            const int32_t e_mul_w = st->exec_idx_map.get(mul_w);
                            auto is_w_view = [&](const struct ggml_tensor * v, int64_t k_idx) -> bool {
                                return v && v->op == GGML_OP_VIEW && v->view_src == mul_w &&
                                       v->view_offs == (size_t) k_idx * mul_w->nb[1] &&
                                       v->ne[0] == n_embd && v->ne[1] == M && v->ne[2] == 1 && v->ne[3] == 1 &&
                                       v->nb[1] == mul_w->nb[2] &&
                                       st->use_map.get(v) == 1u && (v->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                            };
                            bool adds_ok = (e_mul_w > (int32_t) e && (size_t) e_mul_w + (size_t) (top_k - 1) < n_exec);
                            struct ggml_tensor * prev_add = nullptr;
                            int32_t add_idxs[32];
                            int     n_adds = 0;
                            for (int64_t k = 1; adds_ok && k < top_k; ++k) {
                                const size_t ek = (size_t) e_mul_w + (size_t) k;
                                if (consumed[ek]) { adds_ok = false; break; }
                                struct ggml_tensor * ak = cgraph->nodes[st->exec_nodes[ek]];
                                if (ak->op != GGML_OP_ADD || ak->type != GGML_TYPE_F32) { adds_ok = false; break; }
                                if (k == 1) {
                                    if (!((is_w_view(ak->src[0], 0) && is_w_view(ak->src[1], 1)) ||
                                          (is_w_view(ak->src[1], 0) && is_w_view(ak->src[0], 1)))) {
                                        adds_ok = false; break;
                                    }
                                } else {
                                    if (!((chain_uses_exact(ak->src[0], prev_add) && is_w_view(ak->src[1], k)) ||
                                          (chain_uses_exact(ak->src[1], prev_add) && is_w_view(ak->src[0], k)))) {
                                        adds_ok = false; break;
                                    }
                                }
                                prev_add = ak;
                                add_idxs[n_adds++] = (int32_t) ek;
                            }

                            if (adds_ok && prev_add && ggml_is_contiguous(prev_add) &&
                                prev_add->ne[0] == n_embd && prev_add->ne[1] == M &&
                                prev_add->ne[2] == 1 && prev_add->ne[3] == 1 &&
                                agx_tensor_gpu_va(prev_add) != 0) {
                                // Build fset[] (all forward exec nodes >= e) and optional bset[] (scale2 helpers < e)
                                int32_t fset[64];
                                int     n_fset = 0;
                                int32_t bset[8];
                                int     n_bset = 0;
                                auto add_exec_node = [&](struct ggml_tensor * t) -> bool {
                                    if (!t) return true;
                                    int32_t ei = st->exec_idx_map.get(t);
                                    if (ei < 0) return false;
                                    if (ei < (int32_t) e) {
                                        for (int b = 0; b < n_bset; ++b) if (bset[b] == ei) return true;
                                        if (n_bset < 8) bset[n_bset++] = ei;
                                        return true;
                                    }
                                    for (int f = 0; f < n_fset; ++f) if (fset[f] == ei) return true;
                                    if (n_fset >= 64) return false;
                                    fset[n_fset++] = ei;
                                    return true;
                                };
                                bool set_ok = add_exec_node(mm_gu) &&
                                              add_exec_node(gu_m.rep) && add_exec_node(gu_m.gr) && add_exec_node(gu_m.mul) &&
                                              add_exec_node(mm_dn) &&
                                              add_exec_node(dn_m.rep) && add_exec_node(dn_m.gr) && add_exec_node(dn_m.mul) &&
                                              add_exec_node(mul_w);
                                for (int k = 0; set_ok && k < n_act_nodes; ++k) set_ok = add_exec_node(act_nodes[k]);
                                for (int k = 0; set_ok && k < n_adds; ++k) {
                                    if (n_fset >= 64) { set_ok = false; break; }
                                    fset[n_fset++] = add_idxs[k];
                                }

                                if (set_ok) {
                                    agx_va_range all_ins[7];
                                    int32_t      all_prods[7];
                                    int          n_ins = 0;
                                    auto push_in = [&](const struct ggml_tensor * t) {
                                        if (!t) return;
                                        all_ins[n_ins]   = tensor_va_range(t);
                                        all_prods[n_ins] = tensor_prod_idx(t);
                                        n_ins++;
                                    };
                                    push_in(w_gu);
                                    push_in(x_in);
                                    push_in(ids);
                                    push_in(mm_dn->src[0]);
                                    push_in(weights);
                                    push_in(gu_m.w_s);
                                    push_in(dn_m.w_s);

                                    agx_va_range extra_ins[4];
                                    int          n_extra = 0;
                                    extra_ins[n_extra++] = tensor_va_range(mm_dn->src[0]);
                                    extra_ins[n_extra++] = tensor_va_range(weights);
                                    if (gu_m.w_s) extra_ins[n_extra++] = tensor_va_range(gu_m.w_s);
                                    if (dn_m.w_s) extra_ins[n_extra++] = tensor_va_range(dn_m.w_s);
                                    agx_va_range out_r  = tensor_va_range(prev_add);
                                    int32_t      out_ex = st->exec_idx_map.get(prev_add);

                                    const bool is_repacked_gu = agx_weight_layout_is_repacked(gu_layout);
                                    const bool is_repacked_dn = agx_weight_layout_is_repacked(dn_layout);
                                    const size_t dn_scratch_B = (size_t) M * (size_t) top_k * (size_t) n_embd *
                                                                (is_repacked_dn ? sizeof(uint16_t) : sizeof(float));
                                    const bool m8_mma_ok = (M >= 2 && M <= 8) && is_repacked_gu && is_repacked_dn &&
                                        (n_embd & 3) == 0 && (n_ff & 3) == 0 &&
                                        ((gu_layout != AGX_WEIGHT_NVFP4_REPACKED && gu_layout != AGX_WEIGHT_Q4_0_REPACKED) || (n_embd >= 64 && (n_embd & 63) == 0)) &&
                                        ((dn_layout != AGX_WEIGHT_NVFP4_REPACKED && dn_layout != AGX_WEIGHT_Q4_0_REPACKED) || (n_ff >= 64 && (n_ff & 63) == 0)) &&
                                        (gu_layout != AGX_WEIGHT_Q4_K_PLANAR || (n_embd >= 256 && (n_embd & 255) == 0)) &&
                                        (dn_layout != AGX_WEIGHT_Q4_K_PLANAR || (n_ff >= 256 && (n_ff & 255) == 0));
                                    // Direct s5/s6 (M<=4) and zero-atomic noscatter (down_bo) finish reading x_in
                                    // before writing moe_out_va (separated by STRONG_USC barriers), so x_in == prev_add is safe!
                                    const bool x_alias_safe = (M <= 8) ||
                                        ((m8_mma_ok || M >= (int64_t) AGX_MOE_GEMM_MIN_M) && dn_scratch_B <= 256u * 1024u * 1024u);
                                    bool moe_alias = (!x_alias_safe && !va_disjoint(x_in, prev_add)) ||
                                                     !va_disjoint(ids, prev_add) ||
                                                     !va_disjoint(weights, prev_add);
                                    const int32_t anc = find_safe_anchor(fset, n_fset, all_ins, all_prods, n_ins,
                                                                         extra_ins, n_extra, &out_r, &out_ex, 1);
                                    const bool x_only_alias = !x_alias_safe && !va_disjoint(x_in, prev_add);
                                    if (anc >= 0 && (!x_only_alias || !alias_scratch_locked[(size_t) anc])) {
                                        const struct ggml_tensor * w_dn = mm_dn->src[0];
                                        agx_moe_stage_args ma{};
                                        ma.n_tokens         = (uint32_t) M;
                                        ma.n_embd           = (uint32_t) n_embd;
                                        ma.n_ff             = (uint32_t) n_ff;
                                        ma.n_expert         = (uint32_t) n_expert;
                                        ma.top_k            = (uint32_t) top_k;
                                        ma.act_op           = act_op;
                                        ma.situ_beta        = situ_beta;
                                        ma.situ_linear_beta = situ_lb;
                                        ma.exp_scale0       = 1.0f;
                                        ma.ffn_x_va         = agx_tensor_gpu_va(x_in);
                                        ma.topk_ids_va      = agx_tensor_gpu_va(ids);
                                        ma.ids_row_stride   = (uint32_t) (ids->nb[1] / sizeof(int32_t));
                                        ma.topk_w_va        = agx_tensor_gpu_va(weights);
                                        ma.moe_out_va       = agx_tensor_gpu_va(prev_add);
                                        ma.gate_up_va       = agx_tensor_gpu_va(w_gu);
                                        ma.down_va          = agx_tensor_gpu_va(w_dn);
                                        ma.gate_up_slice_B  = agx_tensor_is_repacked(w_gu)
                                            ? (uint64_t) agx_repack_slice_stride(w_gu->type, w_gu->ne[0], w_gu->ne[1])
                                            : (uint64_t) w_gu->nb[2];
                                        ma.down_slice_B     = agx_tensor_is_repacked(w_dn)
                                            ? (uint64_t) agx_repack_slice_stride(w_dn->type, w_dn->ne[0], w_dn->ne[1])
                                            : (uint64_t) w_dn->nb[2];
                                        ma.gate_up_layout   = gu_layout;
                                        ma.down_layout      = dn_layout;
                                        ma.gate_up_scale_va = gu_m.w_s ? agx_tensor_gpu_va(gu_m.w_s) : 0ull;
                                        ma.down_scale_va    = dn_m.w_s ? agx_tensor_gpu_va(dn_m.w_s) : 0ull;

                                        // Wave 14: Overlap F32->F16 X pre-conversion with router GEMM (Wave R1)!
                                        const bool emit_cvt_x =
                                            M >= 64 && is_repacked_gu && is_repacked_dn &&
                                            (n_embd & 3) == 0 && (ma.ffn_x_va & 15ull) == 0ull &&
                                            ((size_t) M * (size_t) n_embd * sizeof(uint16_t) <= 24u * 1024u * 1024u) &&
                                            (dn_scratch_B <= 256u * 1024u * 1024u);

                                        // Patch preceding ITEM_ROUTER_GEMM_TOP8:
                                        //  1) Redirect sole-use ids/weights into rtr_io_bo (eliminates moe_alias AND
                                        //     gallocr VA-reuse blocks on mres/shdn across ALL M=1..8!)
                                        //  2) Precompute M=2..8 AgxMoeM8Group (W4-3, 128-anchor window)!
                                        int32_t rtr_anc_j = -1;
                                        uint32_t rtr_item_k = 0u;
                                        bool can_rtr_io = false;
                                        if ((w4_mask & 8u) != 0u && M >= 1 && M <= 8 && top_k == 8 && !emit_cvt_x) {
                                            const size_t r_lo = (anc > 128) ? (size_t) (anc - 128) : 0u;
                                            for (size_t j = (size_t) anc + 1u; j-- > r_lo; ) {
                                                const auto & sl = anchors[j];
                                                bool scratch_hit = false;
                                                for (uint32_t k = sl.cnt; k-- > 0u; ) {
                                                    const auto & rit = st->items[sl.beg + k];
                                                    if (rit.uses_moe_scratch) { scratch_hit = true; break; }
                                                    if (rit.kind == ITEM_ROUTER_GEMM_TOP8) {
                                                        router_gemm_top8_push rpc{};
                                                        std::memcpy(&rpc, rit.push, sizeof(rpc));
                                                        if (rpc.ids_dst_va == ma.topk_ids_va && rpc.w_dst_va == ma.topk_w_va &&
                                                            rpc.n_tokens == ma.n_tokens && rpc.moe_grp_header_va == 0ull) {
                                                            rtr_anc_j  = (int32_t) j;
                                                            rtr_item_k = sl.beg + k;
                                                            break;
                                                        }
                                                    }
                                                }
                                                if (scratch_hit || rtr_anc_j >= 0) break;
                                            }
                                            if (rtr_anc_j >= 0 && st->rtr_io_bo &&
                                                st->use_map.get(ids) == 3u && (ids->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                                st->use_map.get(weights) == 1u && (weights->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                                (weights->op != GGML_OP_RESHAPE ||
                                                 (weights->view_src && st->use_map.get(weights->view_src) == 1u &&
                                                  (weights->view_src->flags & GGML_TENSOR_FLAG_OUTPUT) == 0))) {
                                                can_rtr_io = true;
                                                const agx_va_range ids_orig_r = tensor_va_range(ids);
                                                const agx_va_range w_orig_r   = tensor_va_range(weights);
                                                for (size_t j = (size_t) rtr_anc_j + 1u; j < (size_t) anc && can_rtr_io; ++j) {
                                                    const auto & sl = anchors[j];
                                                    for (uint32_t k = 0u; k < sl.cnt && can_rtr_io; ++k) {
                                                        const auto & mid = st->items[sl.beg + k];
                                                        for (uint8_t r = 0u; r < mid.n_reads; ++r) {
                                                            if (va_range_overlap(mid.reads[r], ids_orig_r) ||
                                                                va_range_overlap(mid.reads[r], w_orig_r)) {
                                                                can_rtr_io = false;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (can_rtr_io) {
                                            moe_alias = x_only_alias;
                                        }
                                        if (moe_alias && alias_scratch_locked[(size_t) anc]) {
                                            // Cannot commit without alias scratch
                                        } else {
                                        uint32_t abs_cnt = 0u;
                                        for (int b = 0; b < n_bset; ++b) {
                                            if (can_absorb_prev(bset[b], e, all_ins, n_ins)) {
                                                anchors[(size_t) bset[b]].cnt = 0u;
                                                consumed[(size_t) bset[b]]    = 1u;
                                                abs_cnt++;
                                            }
                                        }
                                        if (rtr_anc_j >= 0) {
                                            auto & rit = st->items[rtr_item_k];
                                            router_gemm_top8_push rpc{};
                                            std::memcpy(&rpc, rit.push, sizeof(rpc));
                                            bool rpc_changed = false;
                                            if (can_rtr_io) {
                                                const uint64_t slot_base = st->rtr_io_bo->gpu_va + (uint64_t) rit.u1 * 16384ull;
                                                const uint64_t ids_io_va = slot_base + 8192ull;
                                                const uint64_t w_io_va   = slot_base + 8704ull;
                                                const agx_va_range ids_io_r = { ids_io_va, ids_io_va + (uint64_t) M * 8u * sizeof(int32_t) };
                                                const agx_va_range w_io_r   = { w_io_va,   w_io_va   + (uint64_t) M * 8u * sizeof(float) };
                                                const uint64_t old_ids_va = ma.topk_ids_va;
                                                const uint64_t old_w_va   = ma.topk_w_va;
                                                rpc.ids_dst_va = ids_io_va;
                                                rpc.ids_nb1    = 8u;
                                                rpc.w_dst_va   = w_io_va;
                                                for (uint8_t ow = 0u; ow < rit.n_writes; ++ow) {
                                                    if (rit.writes[ow].beg == old_ids_va) rit.writes[ow] = ids_io_r;
                                                    else if (rit.writes[ow].beg == old_w_va) rit.writes[ow] = w_io_r;
                                                }
                                                for (int r = 0; r < n_ins; ++r) {
                                                    if (all_ins[r].beg == old_ids_va) all_ins[r] = ids_io_r;
                                                    else if (all_ins[r].beg == old_w_va) all_ins[r] = w_io_r;
                                                }
                                                ma.topk_ids_va    = ids_io_va;
                                                ma.ids_row_stride = 8u;
                                                ma.topk_w_va      = w_io_va;
                                                rpc_changed       = true;
                                                g_redir++;
                                            }
                                            if (M >= 2) {
                                                if (!ctx->moe_state) {
                                                    ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
                                                }
                                                if (ctx->moe_state) {
                                                    agx_moe_m8_grp_meta gmeta{};
                                                    if (agx_moe_prepare_m8_grp(static_cast<agx_moe_runner *>(ctx->moe_state),
                                                                               ma.n_tokens, ma.n_embd, ma.n_ff, ma.top_k,
                                                                               ma.gate_up_layout, ma.down_layout, &gmeta)) {
                                                        rpc.moe_grp_header_va = gmeta.header_va;
                                                        rpc.moe_grp_groups_va = gmeta.groups_va;
                                                        rpc.moe_gu_grid_z     = gmeta.gu_grid_z;
                                                        rpc.moe_dn_grid_z     = gmeta.dn_grid_z;
                                                        rpc.moe_s5_lx         = gmeta.s5_lx;
                                                        rpc.moe_s6_lx         = gmeta.s6_lx;
                                                        rit.uses_moe_scratch  = true;
                                                        ma.grp_precomputed    = true;
                                                        rpc_changed           = true;
                                                        g_rtr_grp++;
                                                    }
                                                }
                                            }
                                            if (rpc_changed) rit.set_push(rpc);
                                        }

                                        agx_exec_item it{};
                                        it.kind             = ITEM_FUSED_MOE;
                                        it.nodes_covered    = (uint32_t) n_fset + abs_cnt;
                                        it.uses_moe_scratch = true;
                                        it.u0               = emit_cvt_x ? 1u : 0u; // bit0=preconverted_x_f16, bit1=skip_down_reduce, bit2=concurrent_shexp_down
                                        it.moe_args         = ma;
                                        if (moe_alias) {
                                            const uint32_t out_floats = ma.n_tokens * ma.n_embd;
                                            it.uses_alias_scratch = true;
                                            it.alias_flags        = 1u;
                                            it.alias_floats0      = out_floats;
                                            it.alias_tmp_need_B   = agx_align_up((size_t) out_floats * sizeof(float), AGX_PAGE_SIZE);
                                        }
                                        for (int r = 0; r < n_ins; ++r) it.add_read(all_ins[r]);
                                        it.add_write(out_r);
                                        if (emit_cvt_x) {
                                            agx_exec_item cvt_it{};
                                            cvt_it.kind             = ITEM_MOE_CVT_X;
                                            cvt_it.nodes_covered    = 0u;
                                            cvt_it.uses_moe_scratch = true;
                                            cvt_it.va0              = ma.ffn_x_va;
                                            cvt_it.u0               = ma.n_tokens;
                                            cvt_it.u1               = ma.n_embd;
                                            cvt_it.add_read(tensor_va_range(x_in));
                                            const uint32_t sbeg = (uint32_t) st->items.size();
                                            st->items.push_back(cvt_it);
                                            st->items.push_back(it);
                                            anchors[(size_t) anc] = { sbeg, 2u };
                                            for (int k = 0; k < n_fset; ++k) consumed[(size_t) fset[k]] = 1u;
                                            g_moe_cvtx++;
                                        } else {
                                            commit_single_item(anc, fset, n_fset, it);
                                        }
                                        st->stats.fused_moe_wsum_hits++;
                                        g_fused_moe++;
                                        continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 13b: Separate Gate + Up MoE Block (`M = 1..8192`, e.g. Qwen4)
        //   MUL_MAT_ID(up_exps) + MUL_MAT_ID(gate_exps) -> GLU(SWIGLU/GEGLU) ->
        //   MUL_MAT_ID(down_exps) -> MUL(router_w) -> (K-1)x ADD
        //   Collapsed into ONE `agx_moe_dispatch_fused_situ_down` (SEPARATE_GU)!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_MUL_MAT_ID &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(node) && agx_moe_supports_mul_mat_id(node) &&
            st->use_map.get(node) == 1u) {
            struct ggml_tensor * mm_a = node;
            const struct ggml_tensor * w_a  = mm_a->src[0];
            const struct ggml_tensor * x_in = mm_a->src[1];
            const struct ggml_tensor * ids  = mm_a->src[2];
            agx_weight_layout gu_layout = AGX_WEIGHT_F32;
            const int64_t n_embd   = w_a->ne[0];
            const int64_t n_ff     = w_a->ne[1];
            const int64_t n_expert = w_a->ne[2];
            const int64_t top_k    = ids->ne[0];
            const int64_t M        = ids->ne[1];
            struct ggml_tensor * act_out = st->first_use.get(mm_a);
            if (x_in->ne[1] == 1 && n_ff > 0 && n_embd > 0 &&
                M >= 1 && M <= 8192 && top_k >= 2 && top_k <= 32 &&
                n_expert > 0 && n_expert <= (int64_t) AGX_MOE_MAX_EXPERTS &&
                agx_gemm_infer_weight_layout(w_a, &gu_layout) &&
                act_out && act_out->op == GGML_OP_GLU &&
                (act_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && act_out->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(act_out) && ggml_get_op_params_i32(act_out, 1) == 0 &&
                st->use_map.get(act_out) == 1u && act_out->src[0] && act_out->src[1]) {
                const auto gop = ggml_get_glu_op(act_out);
                struct ggml_tensor * mm_gate = act_out->src[0];
                struct ggml_tensor * mm_up   = act_out->src[1];
                struct ggml_tensor * mm_b    = (mm_a == mm_gate) ? mm_up : ((mm_a == mm_up) ? mm_gate : nullptr);
                const int32_t e_b            = mm_b ? st->exec_idx_map.get(mm_b) : -1;
                agx_weight_layout b_layout   = AGX_WEIGHT_F32;
                if ((gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU) &&
                    mm_b && e_b > (int32_t) e && !consumed[(size_t) e_b] &&
                    mm_b->op == GGML_OP_MUL_MAT_ID && (mm_b->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    mm_b->type == GGML_TYPE_F32 && ggml_is_contiguous(mm_b) &&
                    agx_moe_supports_mul_mat_id(mm_b) && st->use_map.get(mm_b) == 1u &&
                    mm_b->src[1] == x_in && mm_b->src[2] == ids &&
                    mm_b->src[0] && mm_b->src[0]->ne[0] == n_embd &&
                    mm_b->src[0]->ne[1] == n_ff && mm_b->src[0]->ne[2] == n_expert &&
                    agx_gemm_infer_weight_layout(mm_b->src[0], &b_layout) && b_layout == gu_layout) {
                    const struct ggml_tensor * w_gate = mm_gate->src[0];
                    const struct ggml_tensor * w_up   = mm_up->src[0];
                    const uint64_t g_slice = agx_tensor_is_repacked(w_gate)
                        ? (uint64_t) agx_repack_slice_stride(w_gate->type, w_gate->ne[0], w_gate->ne[1])
                        : (uint64_t) w_gate->nb[2];
                    const uint64_t u_slice = agx_tensor_is_repacked(w_up)
                        ? (uint64_t) agx_repack_slice_stride(w_up->type, w_up->ne[0], w_up->ne[1])
                        : (uint64_t) w_up->nb[2];
                    struct ggml_tensor * mm_dn = st->first_use.get(act_out);
                    const int32_t e_act = st->exec_idx_map.get(act_out);
                    const int32_t e_dn  = mm_dn ? st->exec_idx_map.get(mm_dn) : -1;
                    agx_weight_layout dn_layout = AGX_WEIGHT_F32;
                    if (g_slice == u_slice && e_act > (int32_t) e && !consumed[(size_t) e_act] &&
                        mm_dn && e_dn > (int32_t) e && !consumed[(size_t) e_dn] &&
                        mm_dn->op == GGML_OP_MUL_MAT_ID && mm_dn->src[1] == act_out && mm_dn->src[2] == ids &&
                        mm_dn->src[0] && mm_dn->src[0]->ne[0] == n_ff &&
                        mm_dn->src[0]->ne[1] == n_embd && mm_dn->src[0]->ne[2] == n_expert &&
                        (mm_dn->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && mm_dn->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(mm_dn) && agx_moe_supports_mul_mat_id(mm_dn) &&
                        agx_gemm_infer_weight_layout(mm_dn->src[0], &dn_layout)) {
                        struct ggml_tensor * mul_w = next_single_use_compute(mm_dn, false);
                        const struct ggml_tensor * weights = nullptr;
                        if (mul_w && mul_w->op == GGML_OP_MUL && mul_w->type == GGML_TYPE_F32 &&
                            (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_is_contiguous(mul_w) &&
                            mul_w->ne[0] == n_embd && mul_w->ne[1] == top_k && mul_w->ne[2] == M && mul_w->ne[3] == 1 &&
                            st->use_map.get(mul_w) == (uint32_t) top_k) {
                            weights = (mul_w->src[0] == mm_dn) ? mul_w->src[1]
                                    : ((mul_w->src[1] == mm_dn) ? mul_w->src[0] : nullptr);
                        }
                        if (weights && weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) &&
                            weights->ne[0] == 1 && weights->ne[1] == top_k && weights->ne[2] == M && weights->ne[3] == 1 &&
                            agx_tensor_gpu_va(weights) != 0) {
                            const int32_t e_mul_w = st->exec_idx_map.get(mul_w);
                            auto is_w_view = [&](const struct ggml_tensor * v, int64_t k_idx) -> bool {
                                return v && v->op == GGML_OP_VIEW && v->view_src == mul_w &&
                                       v->view_offs == (size_t) k_idx * mul_w->nb[1] &&
                                       v->ne[0] == n_embd && v->ne[1] == M && v->ne[2] == 1 && v->ne[3] == 1 &&
                                       v->nb[1] == mul_w->nb[2] &&
                                       st->use_map.get(v) == 1u && (v->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                            };
                            bool adds_ok = (e_mul_w > (int32_t) e && !consumed[(size_t) e_mul_w] &&
                                            (size_t) e_mul_w + (size_t) (top_k - 1) < n_exec);
                            struct ggml_tensor * prev_add = nullptr;
                            int32_t add_idxs[32];
                            int     n_adds = 0;
                            for (int64_t k = 1; adds_ok && k < top_k; ++k) {
                                const size_t ek = (size_t) e_mul_w + (size_t) k;
                                if (consumed[ek]) { adds_ok = false; break; }
                                struct ggml_tensor * ak = cgraph->nodes[st->exec_nodes[ek]];
                                if (ak->op != GGML_OP_ADD || ak->type != GGML_TYPE_F32) { adds_ok = false; break; }
                                if (k == 1) {
                                    if (!((is_w_view(ak->src[0], 0) && is_w_view(ak->src[1], 1)) ||
                                          (is_w_view(ak->src[1], 0) && is_w_view(ak->src[0], 1)))) {
                                        adds_ok = false; break;
                                    }
                                } else {
                                    if (!((chain_uses_exact(ak->src[0], prev_add) && is_w_view(ak->src[1], k)) ||
                                          (chain_uses_exact(ak->src[1], prev_add) && is_w_view(ak->src[0], k)))) {
                                        adds_ok = false; break;
                                    }
                                }
                                prev_add = ak;
                                add_idxs[n_adds++] = (int32_t) ek;
                            }
                            if (adds_ok && prev_add && ggml_is_contiguous(prev_add) &&
                                prev_add->ne[0] == n_embd && prev_add->ne[1] == M &&
                                prev_add->ne[2] == 1 && prev_add->ne[3] == 1 &&
                                agx_tensor_gpu_va(prev_add) != 0) {
                                int32_t fset[64];
                                int     n_fset = 0;
                                fset[n_fset++] = (int32_t) e;
                                fset[n_fset++] = e_b;
                                fset[n_fset++] = e_act;
                                fset[n_fset++] = e_dn;
                                fset[n_fset++] = e_mul_w;
                                for (int k = 0; k < n_adds; ++k) fset[n_fset++] = add_idxs[k];

                                agx_va_range all_ins[6];
                                int32_t      all_prods[6];
                                int          n_ins = 0;
                                auto push_in = [&](const struct ggml_tensor * t) {
                                    all_ins[n_ins]   = tensor_va_range(t);
                                    all_prods[n_ins] = tensor_prod_idx(t);
                                    n_ins++;
                                };
                                push_in(w_gate);
                                push_in(w_up);
                                push_in(x_in);
                                push_in(ids);
                                push_in(mm_dn->src[0]);
                                push_in(weights);

                                agx_va_range extra_ins[3] = {
                                    tensor_va_range(mm_b->src[0]),
                                    tensor_va_range(mm_dn->src[0]),
                                    tensor_va_range(weights)
                                };
                                agx_va_range out_r  = tensor_va_range(prev_add);
                                int32_t      out_ex = st->exec_idx_map.get(prev_add);

                                const bool is_repacked_dn = agx_weight_layout_is_repacked(dn_layout);
                                const size_t dn_scratch_B = (size_t) M * (size_t) top_k * (size_t) n_embd *
                                                            (is_repacked_dn ? sizeof(uint16_t) : sizeof(float));
                                const bool x_alias_safe = (M <= 8) ||
                                    (M >= (int64_t) AGX_MOE_GEMM_MIN_M && dn_scratch_B <= 256u * 1024u * 1024u);
                                const bool x_only_alias = !x_alias_safe && !va_disjoint(x_in, prev_add);
                                bool moe_alias = x_only_alias ||
                                                 !va_disjoint(ids, prev_add) ||
                                                 !va_disjoint(weights, prev_add);
                                const int32_t anc = find_safe_anchor(fset, n_fset, all_ins, all_prods, n_ins,
                                                                     extra_ins, 3, &out_r, &out_ex, 1);
                                if (anc >= 0 && (!x_only_alias || !alias_scratch_locked[(size_t) anc])) {
                                    const struct ggml_tensor * w_dn = mm_dn->src[0];
                                    agx_moe_stage_args ma{};
                                    ma.n_tokens         = (uint32_t) M;
                                    ma.n_embd           = (uint32_t) n_embd;
                                    ma.n_ff             = (uint32_t) n_ff;
                                    ma.n_expert         = (uint32_t) n_expert;
                                    ma.top_k            = (uint32_t) top_k;
                                    ma.act_op           = (gop == GGML_GLU_OP_SWIGLU) ? AGX_MOE_ACT_SILU : AGX_MOE_ACT_GELU;
                                    ma.exp_scale0       = 1.0f;
                                    ma.ffn_x_va         = agx_tensor_gpu_va(x_in);
                                    ma.topk_ids_va      = agx_tensor_gpu_va(ids);
                                    ma.ids_row_stride   = (uint32_t) (ids->nb[1] / sizeof(int32_t));
                                    ma.topk_w_va        = agx_tensor_gpu_va(weights);
                                    ma.moe_out_va       = agx_tensor_gpu_va(prev_add);
                                    ma.gate_up_va       = 0ull;
                                    ma.gate_va          = agx_tensor_gpu_va(w_gate);
                                    ma.up_va            = agx_tensor_gpu_va(w_up);
                                    ma.down_va          = agx_tensor_gpu_va(w_dn);
                                    ma.gate_up_slice_B  = g_slice;
                                    ma.down_slice_B     = agx_tensor_is_repacked(w_dn)
                                        ? (uint64_t) agx_repack_slice_stride(w_dn->type, w_dn->ne[0], w_dn->ne[1])
                                        : (uint64_t) w_dn->nb[2];
                                    ma.gate_up_layout   = gu_layout;
                                    ma.down_layout      = dn_layout;

                                    // Patch preceding ITEM_ROUTER_GEMM_TOP8:
                                    //  1) Redirect sole-use ids/weights into rtr_io_bo (eliminates moe_alias AND
                                    //     gallocr VA-reuse blocks on mres/shdn across ALL M=1..8!)
                                    //  2) Precompute M=2..8 AgxMoeM8Group (W4-3, 128-anchor window)!
                                    int32_t rtr_anc_j = -1;
                                    uint32_t rtr_item_k = 0u;
                                    bool can_rtr_io = false;
                                    if ((w4_mask & 8u) != 0u && M >= 1 && M <= 8 && top_k == 8) {
                                        const size_t r_lo = (anc > 128) ? (size_t) (anc - 128) : 0u;
                                        for (size_t j = (size_t) anc + 1u; j-- > r_lo; ) {
                                            const auto & sl = anchors[j];
                                            bool scratch_hit = false;
                                            for (uint32_t k = sl.cnt; k-- > 0u; ) {
                                                const auto & rit = st->items[sl.beg + k];
                                                if (rit.uses_moe_scratch) { scratch_hit = true; break; }
                                                if (rit.kind == ITEM_ROUTER_GEMM_TOP8) {
                                                    router_gemm_top8_push rpc{};
                                                    std::memcpy(&rpc, rit.push, sizeof(rpc));
                                                    if (rpc.ids_dst_va == ma.topk_ids_va && rpc.w_dst_va == ma.topk_w_va &&
                                                        rpc.n_tokens == ma.n_tokens && rpc.moe_grp_header_va == 0ull) {
                                                        rtr_anc_j  = (int32_t) j;
                                                        rtr_item_k = sl.beg + k;
                                                        break;
                                                    }
                                                }
                                            }
                                            if (scratch_hit || rtr_anc_j >= 0) break;
                                        }
                                        if (rtr_anc_j >= 0 && st->rtr_io_bo &&
                                            st->use_map.get(ids) == 4u && (ids->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                            st->use_map.get(weights) == 1u && (weights->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                            (weights->op != GGML_OP_RESHAPE ||
                                             (weights->view_src && st->use_map.get(weights->view_src) == 1u &&
                                              (weights->view_src->flags & GGML_TENSOR_FLAG_OUTPUT) == 0))) {
                                            can_rtr_io = true;
                                            const agx_va_range ids_orig_r = tensor_va_range(ids);
                                            const agx_va_range w_orig_r   = tensor_va_range(weights);
                                            for (size_t j = (size_t) rtr_anc_j + 1u; j < (size_t) anc && can_rtr_io; ++j) {
                                                const auto & sl = anchors[j];
                                                for (uint32_t k = 0u; k < sl.cnt && can_rtr_io; ++k) {
                                                    const auto & mid = st->items[sl.beg + k];
                                                    for (uint8_t r = 0u; r < mid.n_reads; ++r) {
                                                        if (va_range_overlap(mid.reads[r], ids_orig_r) ||
                                                            va_range_overlap(mid.reads[r], w_orig_r)) {
                                                            can_rtr_io = false;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (can_rtr_io) {
                                        moe_alias = x_only_alias;
                                    }
                                    if (!moe_alias || !alias_scratch_locked[(size_t) anc]) {
                                    if (rtr_anc_j >= 0) {
                                        auto & rit = st->items[rtr_item_k];
                                        router_gemm_top8_push rpc{};
                                        std::memcpy(&rpc, rit.push, sizeof(rpc));
                                        bool rpc_changed = false;
                                        if (can_rtr_io) {
                                            const uint64_t slot_base = st->rtr_io_bo->gpu_va + (uint64_t) rit.u1 * 16384ull;
                                            const uint64_t ids_io_va = slot_base + 8192ull;
                                            const uint64_t w_io_va   = slot_base + 8704ull;
                                            const agx_va_range ids_io_r = { ids_io_va, ids_io_va + (uint64_t) M * 8u * sizeof(int32_t) };
                                            const agx_va_range w_io_r   = { w_io_va,   w_io_va   + (uint64_t) M * 8u * sizeof(float) };
                                            const uint64_t old_ids_va = ma.topk_ids_va;
                                            const uint64_t old_w_va   = ma.topk_w_va;
                                            rpc.ids_dst_va = ids_io_va;
                                            rpc.ids_nb1    = 8u;
                                            rpc.w_dst_va   = w_io_va;
                                            for (uint8_t ow = 0u; ow < rit.n_writes; ++ow) {
                                                if (rit.writes[ow].beg == old_ids_va) rit.writes[ow] = ids_io_r;
                                                else if (rit.writes[ow].beg == old_w_va) rit.writes[ow] = w_io_r;
                                            }
                                            for (int r = 0; r < n_ins; ++r) {
                                                if (all_ins[r].beg == old_ids_va) all_ins[r] = ids_io_r;
                                                else if (all_ins[r].beg == old_w_va) all_ins[r] = w_io_r;
                                            }
                                            ma.topk_ids_va    = ids_io_va;
                                            ma.ids_row_stride = 8u;
                                            ma.topk_w_va      = w_io_va;
                                            rpc_changed       = true;
                                            g_redir++;
                                        }
                                        if (M >= 2) {
                                            if (!ctx->moe_state) {
                                                ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
                                            }
                                            if (ctx->moe_state) {
                                                agx_moe_m8_grp_meta gmeta{};
                                                if (agx_moe_prepare_m8_grp(static_cast<agx_moe_runner *>(ctx->moe_state),
                                                                           ma.n_tokens, ma.n_embd, ma.n_ff, ma.top_k,
                                                                           ma.gate_up_layout, ma.down_layout, &gmeta)) {
                                                    rpc.moe_grp_header_va = gmeta.header_va;
                                                    rpc.moe_grp_groups_va = gmeta.groups_va;
                                                    rpc.moe_gu_grid_z     = gmeta.gu_grid_z;
                                                    rpc.moe_dn_grid_z     = gmeta.dn_grid_z;
                                                    rpc.moe_s5_lx         = gmeta.s5_lx;
                                                    rpc.moe_s6_lx         = gmeta.s6_lx;
                                                    rit.uses_moe_scratch  = true;
                                                    ma.grp_precomputed    = true;
                                                    rpc_changed           = true;
                                                    g_rtr_grp++;
                                                }
                                            }
                                        }
                                        if (rpc_changed) rit.set_push(rpc);
                                    }

                                    agx_exec_item it{};
                                    it.kind             = ITEM_FUSED_MOE;
                                    it.nodes_covered    = (uint32_t) n_fset;
                                    it.uses_moe_scratch = true;
                                    it.u0               = 0u;
                                    it.moe_args         = ma;
                                    if (moe_alias) {
                                        const uint32_t out_floats = ma.n_tokens * ma.n_embd;
                                        it.uses_alias_scratch = true;
                                        it.alias_flags        = 1u;
                                        it.alias_floats0      = out_floats;
                                        it.alias_tmp_need_B   = agx_align_up((size_t) out_floats * sizeof(float), AGX_PAGE_SIZE);
                                    }
                                    for (int r = 0; r < n_ins; ++r) it.add_read(all_ins[r]);
                                    it.add_write(out_r);
                                    commit_single_item(anc, fset, n_fset, it);
                                    st->stats.fused_moe_wsum_hits++;
                                    g_fused_moe++;
                                    continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 9: MoE Expert Weighted Sum (`MUL(experts, weights) + (K-1)x ADD(view_k)`)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_is_contiguous(node) && node->ne[3] == 1) {
            const struct ggml_tensor * exp_t = node->src[0];
            const struct ggml_tensor * w_t   = node->src[1];
            if (exp_t && w_t && exp_t->ne[0] == 1 && w_t->ne[0] > 1) {
                std::swap(exp_t, w_t);
            }
            const int64_t D = exp_t ? exp_t->ne[0] : 0;
            const int64_t K = exp_t ? exp_t->ne[1] : 0;
            const int64_t T = exp_t ? exp_t->ne[2] : 0;
            if (exp_t && w_t && D > 1 && K >= 2 && K <= 32 && T > 0 &&
                exp_t->type == GGML_TYPE_F32 && w_t->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(exp_t) && ggml_is_contiguous(w_t) &&
                exp_t->ne[3] == 1 && w_t->ne[0] == 1 && w_t->ne[1] == K && w_t->ne[2] == T && w_t->ne[3] == 1 &&
                node->ne[0] == D && node->ne[1] == K && node->ne[2] == T &&
                st->use_map.get(node) == (uint32_t) K &&
                e + (size_t) (K - 1) < n_exec) {
                auto is_exp_view = [&](const struct ggml_tensor * v, int64_t k_idx) -> bool {
                    return v && v->op == GGML_OP_VIEW && v->view_src == node &&
                           v->view_offs == (size_t) k_idx * node->nb[1] &&
                           v->ne[0] == D && v->ne[1] == T && v->ne[2] == 1 && v->ne[3] == 1 &&
                           v->nb[1] == node->nb[2] &&
                           st->use_map.get(v) == 1u && (v->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                };
                bool match = true;
                struct ggml_tensor * prev_add = nullptr;
                for (int64_t k = 1; k < K; ++k) {
                    if (consumed[e + (size_t) k]) { match = false; break; }
                    struct ggml_tensor * add_k = cgraph->nodes[st->exec_nodes[e + (size_t) k]];
                    if (add_k->op != GGML_OP_ADD || add_k->type != GGML_TYPE_F32) { match = false; break; }
                    if (k == 1) {
                        if (!((is_exp_view(add_k->src[0], 0) && is_exp_view(add_k->src[1], 1)) ||
                              (is_exp_view(add_k->src[1], 0) && is_exp_view(add_k->src[0], 1)))) {
                            match = false; break;
                        }
                    } else {
                        if (!((chain_uses_exact(add_k->src[0], prev_add) && is_exp_view(add_k->src[1], k)) ||
                              (chain_uses_exact(add_k->src[1], prev_add) && is_exp_view(add_k->src[0], k)))) {
                            match = false; break;
                        }
                    }
                    prev_add = add_k;
                }
                if (match && prev_add && ggml_is_contiguous(prev_add) &&
                    prev_add->ne[0] == D && prev_add->ne[1] == T && prev_add->ne[2] == 1 && prev_add->ne[3] == 1 &&
                    agx_tensor_gpu_va(prev_add) != 0 &&
                    (va_disjoint(exp_t, prev_add) || (T == 1 && agx_tensor_gpu_va(prev_add) == agx_tensor_gpu_va(exp_t))) &&
                    va_disjoint(w_t, prev_add)) {
                    moe_wsum_push mpc{};
                    mpc.exp_va   = agx_tensor_gpu_va(exp_t);
                    mpc.w_va     = agx_tensor_gpu_va(w_t);
                    mpc.out_va   = agx_tensor_gpu_va(prev_add);
                    mpc.D        = (uint32_t) D;
                    mpc.n_exp    = (uint32_t) K;
                    mpc.n_tokens = (uint32_t) T;

                    int32_t fset[32];
                    for (int64_t k = 0; k < K; ++k) fset[k] = (int32_t) (e + (size_t) k);
                    agx_exec_item it{};
                    it.kind          = ITEM_MOE_WSUM;
                    it.gx            = (mpc.D + 255u) / 256u;
                    it.gy            = mpc.n_tokens;
                    it.gz            = 1u;
                    it.nodes_covered = (uint32_t) K;
                    it.add_read(tensor_va_range(exp_t));
                    it.add_read(tensor_va_range(w_t));
                    it.add_write(tensor_va_range(prev_add));
                    it.set_push(mpc);
                    commit_single_item((int32_t) e, fset, (int) K, it);
                    st->stats.fused_moe_wsum_hits++;
                    g_moe_wsum++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 17 (Qwen4 GDN Conv Prep):
        //   [GET_ROWS(conv_states_all)] + [GET_ROWS(hist, win_cols)] + CONCAT + [CONT(TRANSPOSE)]
        //   + CPY(conv_state) + SSM_CONV(nc=4) + SILU + L2_NORM(Q) + L2_NORM(K) -> 1 dispatch!
        //   Supports both standard (dim=0) and MTP rs_replay (dim=1, keep=0/1) modes!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_CONCAT && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->ne[3] == 1 && node->src[0] && node->src[1] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32) {
            const int32_t cat_dim = ggml_get_op_params_i32(node, 0);
            bool replay_mode = false;
            bool replay_keep = false;
            const struct ggml_tensor * past_t     = nullptr;
            const struct ggml_tensor * cur_3d     = nullptr;
            const struct ggml_tensor * win_cols_t = nullptr;
            struct ggml_tensor *       gr_win_n   = nullptr;
            struct ggml_tensor *       cont_n     = nullptr;
            struct ggml_tensor *       conv_in_n  = nullptr;
            int64_t n_ch = 0, n_t = 0, n_s = 0;

            if (cat_dim == 0 && node->src[0]->ne[0] == 3 && node->src[0]->nb[0] == sizeof(float) &&
                node->src[1]->op == GGML_OP_TRANSPOSE && node->src[1]->src[0]) {
                past_t    = node->src[0];
                cur_3d    = node->src[1]->src[0];
                conv_in_n = node;
                n_ch      = past_t->ne[1];
                n_s       = past_t->ne[2];
                n_t       = node->ne[0] - 3;
            } else if (cat_dim == 1 && node->src[0]->op == GGML_OP_GET_ROWS &&
                       node->src[0]->ne[1] == 3 && node->src[0]->ne[3] == 1 &&
                       node->src[0]->src[0] && node->src[0]->src[1] &&
                       node->src[0]->src[0]->type == GGML_TYPE_F32 &&
                       node->src[0]->src[1]->type == GGML_TYPE_I32 &&
                       node->src[0]->src[1]->ne[0] == 3 &&
                       st->use_map.get(node->src[0]) == 1u &&
                       (node->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                replay_mode = true;
                gr_win_n    = node->src[0];
                past_t      = gr_win_n->src[0];
                win_cols_t  = gr_win_n->src[1];
                cur_3d      = node->src[1];
                n_ch        = node->ne[0];
                n_t         = cur_3d->ne[1];
                n_s         = node->ne[2];
            }

            if (past_t && cur_3d && n_ch > 0 && n_t > 0 && n_s > 0 &&
                cur_3d->type == GGML_TYPE_F32 && cur_3d->nb[0] == sizeof(float) &&
                (cur_3d->nb[1] & 3u) == 0 && (cur_3d->nb[2] & 3u) == 0 &&
                cur_3d->ne[0] == n_ch && cur_3d->ne[1] == n_t && cur_3d->ne[2] == n_s && cur_3d->ne[3] == 1 &&
                past_t->nb[0] == sizeof(float) && (past_t->nb[1] & 3u) == 0 && (past_t->nb[2] & 3u) == 0 &&
                st->use_map.get(node) == 2u) {
                struct ggml_tensor * cpy_n = nullptr;
                struct ggml_tensor * ssm_n = nullptr;
                const size_t w_end = std::min(n_exec, e + 48u);
                for (size_t j = e + 1u; j < w_end; ++j) {
                    if (consumed[j]) continue;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                    if (replay_mode && !cont_n && cand->op == GGML_OP_CONT && cand->type == GGML_TYPE_F32 &&
                        cand->src[0] && cand->src[0]->op == GGML_OP_TRANSPOSE && cand->src[0]->src[0] == node &&
                        st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 1u &&
                        (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        cont_n    = cand;
                        conv_in_n = cand;
                    } else if (!cpy_n && cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_F32 &&
                               cand->src[0] && cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == node &&
                               st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                               (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                               cand->nb[0] == sizeof(float) && (cand->nb[1] & 3u) == 0 && (cand->nb[2] & 3u) == 0) {
                        const struct ggml_tensor * vsrc = cand->src[0];
                        if (!replay_mode) {
                            if (vsrc->view_offs == (size_t) n_t * sizeof(float) &&
                                vsrc->ne[0] == 3 && vsrc->ne[1] == n_ch && vsrc->ne[2] == n_s && vsrc->ne[3] == 1 &&
                                cand->ne[0] == 3 * n_ch && cand->ne[1] == n_s && cand->ne[2] == 1 && cand->ne[3] == 1) {
                                cpy_n = cand;
                            }
                        } else {
                            const int64_t n_dst = vsrc->ne[1];
                            if (vsrc->ne[0] == n_ch && vsrc->ne[2] == n_s && vsrc->ne[3] == 1 &&
                                cand->ne[0] == n_ch && cand->ne[1] == n_dst && cand->ne[2] == n_s && cand->ne[3] == 1 &&
                                ((n_dst == 3 && vsrc->view_offs == (size_t) n_t * node->nb[1]) ||
                                 (n_dst == 3 + n_t && vsrc->view_offs == 0))) {
                                cpy_n       = cand;
                                replay_keep = (n_dst == 3 + n_t);
                            }
                        }
                    } else if (conv_in_n && !ssm_n && cand->op == GGML_OP_SSM_CONV &&
                               cand->src[0] == conv_in_n && cand->src[1] &&
                               cand->src[1]->type == GGML_TYPE_F32 &&
                               cand->src[1]->ne[0] == 4 && cand->src[1]->ne[1] == n_ch) {
                        ssm_n = cand;
                    }
                    if (cpy_n && ssm_n && (!replay_mode || cont_n)) break;
                }

                struct ggml_tensor * silu_n = (cpy_n && ssm_n && (!replay_mode || cont_n))
                    ? next_single_use_compute(ssm_n, false) : nullptr;
                if (silu_n && silu_n->op == GGML_OP_UNARY && ggml_get_unary_op(silu_n) == GGML_UNARY_OP_SILU &&
                    silu_n->type == GGML_TYPE_F32 && ggml_is_contiguous(silu_n) &&
                    ggml_nelements(silu_n) == n_ch * n_t * n_s &&
                    st->use_map.get(silu_n) == 3u && (silu_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const int32_t e_silu = st->exec_idx_map.get(silu_n);
                    struct ggml_tensor * q_rms = nullptr;
                    struct ggml_tensor * k_rms = nullptr;
                    const size_t qk_end = (e_silu >= 0) ? std::min(n_exec, (size_t) e_silu + 64u) : 0u;
                    for (size_t j = (size_t) e_silu + 1u; j < qk_end; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_RMS_NORM && cand->type == GGML_TYPE_F32 &&
                            cand->src[0] && cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == silu_n &&
                            cand->src[0]->ne[2] == n_t && cand->src[0]->ne[3] == n_s &&
                            cand->src[0]->nb[0] == sizeof(float) &&
                            cand->src[0]->nb[1] == (size_t) cand->src[0]->ne[0] * sizeof(float) &&
                            cand->src[0]->nb[2] == (size_t) n_ch * sizeof(float) &&
                            cand->src[0]->nb[3] == (size_t) (n_ch * n_t) * sizeof(float)) {
                            // NOTE: In MTP rs_replay (`store(k, ck, 0)`), k_rms appears BEFORE q_rms!
                            if (!q_rms && cand->src[0]->view_offs == 0) {
                                q_rms = cand;
                            } else if (!k_rms &&
                                       cand->src[0]->view_offs == (size_t) (cand->src[0]->ne[0] * cand->src[0]->ne[1]) * sizeof(float)) {
                                k_rms = cand;
                            }
                            if (q_rms && k_rms) break;
                        }
                    }
                    if (q_rms && k_rms &&
                        (k_rms->src[0]->ne[0] != q_rms->src[0]->ne[0] || k_rms->src[0]->ne[1] != q_rms->src[0]->ne[1])) {
                        k_rms = nullptr;
                    }

                    struct ggml_tensor * q_sc = q_rms ? next_single_use_compute(q_rms, false) : nullptr;
                    struct ggml_tensor * k_sc = k_rms ? next_single_use_compute(k_rms, false) : nullptr;
                    if (q_sc && k_sc && q_sc->op == GGML_OP_SCALE && k_sc->op == GGML_OP_SCALE &&
                        ggml_are_same_shape(q_rms, q_sc) && ggml_are_same_shape(k_rms, k_sc) &&
                        q_sc->nb[0] == sizeof(float) && k_sc->nb[0] == sizeof(float)) {
                        const int64_t head_dim = q_rms->ne[0];
                        const int64_t n_kh     = q_rms->ne[1];
                        const int64_t v_ch     = n_ch - 2 * head_dim * n_kh;
                        float q_eps = 0.0f, k_eps = 0.0f, q_s = 0.0f, q_b = 0.0f, k_s = 0.0f, k_b = 0.0f;
                        std::memcpy(&q_eps, q_rms->op_params, sizeof(float));
                        std::memcpy(&k_eps, k_rms->op_params, sizeof(float));
                        read_scale_params(q_sc, &q_s, &q_b);
                        read_scale_params(k_sc, &k_s, &k_b);

                        if (head_dim > 0 && head_dim <= 128 && v_ch > 0 && (v_ch % head_dim) == 0 &&
                            q_b == 0.0f && k_b == 0.0f && q_eps == k_eps && q_s == k_s) {
                            const int64_t n_vh = v_ch / head_dim;
                            const struct ggml_tensor * w_t = ssm_n->src[1];

                            // Check optional backward absorption of GET_ROWS(conv_states_all, s_copy) (single-seq decode)
                            const struct ggml_tensor * past_act  = past_t;
                            const struct ggml_tensor * scopy_t   = nullptr;
                            int32_t e_gr0 = -1;
                            int32_t e_gr1 = replay_mode ? st->exec_idx_map.get(gr_win_n) : -1;
                            uint32_t past_nb1_f = (uint32_t) (past_t->nb[1] / 4u);
                            uint32_t past_nb2_f = (uint32_t) (past_t->nb[2] / 4u);

                            // Try joint backward absorption of GET_ROWS(conv_states_all, s_copy) + GET_ROWS(hist, win_cols)
                            // FIRST! Absorbing both eliminates `past_t` (which gallocr frees right after gr1 and reuses
                            // for qkvz between e_gr1 and e, causing standalone gr1_ok to falsely reject on rs_replay!).
                            bool gr1_ok = !replay_mode;
                            if (n_s >= 1) {
                                const struct ggml_tensor * pr = strip_reshape(past_t);
                                const struct ggml_tensor * gr0_cand = pr;
                                if (pr && pr->op == GGML_OP_VIEW && pr->view_src && pr->view_offs == 0 &&
                                    st->use_map.get(pr) == 1u && pr->view_src->op == GGML_OP_GET_ROWS) {
                                    gr0_cand = pr->view_src;
                                }
                                const size_t cpy_seq_stride = replay_mode ? cpy_n->nb[2] : cpy_n->nb[1];
                                if (gr0_cand && gr0_cand->op == GGML_OP_GET_ROWS && gr0_cand->type == GGML_TYPE_F32 &&
                                    gr0_cand->ne[1] == n_s && gr0_cand->ne[2] == 1 && gr0_cand->ne[3] == 1 &&
                                    gr0_cand->src[0] && gr0_cand->src[1] &&
                                    gr0_cand->src[0]->type == GGML_TYPE_F32 && gr0_cand->src[0]->nb[0] == sizeof(float) &&
                                    (gr0_cand->src[0]->nb[1] & 3u) == 0 &&
                                    gr0_cand->src[1]->type == GGML_TYPE_I32 && gr0_cand->src[1]->nb[0] == sizeof(int32_t) &&
                                    (!replay_mode || past_t->view_offs == 0) &&
                                    is_scopy_inplace_safe(gr0_cand->src[0], gr0_cand->src[1], cpy_n, cpy_seq_stride, n_s)) {
                                    const int32_t cand_e0 = st->exec_idx_map.get(gr0_cand);
                                    if (cand_e0 >= 0 && is_single_live_use(gr0_cand, cand_e0)) {
                                        int32_t pset[2] = { cand_e0, e_gr1 };
                                        const int np = replay_mode ? 2 : 1;
                                        agx_va_range pins[3] = {
                                            tensor_va_range(gr0_cand->src[0]),
                                            tensor_va_range(gr0_cand->src[1]),
                                            win_cols_t ? tensor_va_range(win_cols_t) : agx_va_range{0, 0}
                                        };
                                        if (can_absorb_prev_set(pset, np, e, pins, replay_mode ? 3 : 2)) {
                                            e_gr0      = cand_e0;
                                            gr1_ok     = true;
                                            past_act   = gr0_cand->src[0];
                                            scopy_t    = gr0_cand->src[1];
                                            past_nb1_f = replay_mode ? (uint32_t) n_ch : 3u;
                                            past_nb2_f = (uint32_t) (past_act->nb[1] / 4u);
                                        }
                                    }
                                }
                            }
                            if (replay_mode && !gr1_ok) {
                                agx_va_range gr1_ins[2] = { tensor_va_range(past_t), tensor_va_range(win_cols_t) };
                                gr1_ok = can_absorb_prev_set(&e_gr1, 1, e, gr1_ins, 2);
                            }

                            const bool cur_va_ok =
                                va_disjoint(cur_3d, cpy_n) && va_disjoint(cur_3d, q_sc) &&
                                va_disjoint(cur_3d, k_sc)  && va_disjoint(cur_3d, silu_n);
                            // Zero-copy redirect rescue when gallocr reuses cur_3d's freed VA for silu_n/q_sc/k_sc
                            // (e.g. MTP M=2 rs_replay after n_outputs==0 compute buffer shift!).
                            int32_t e_cur_mm = -1;
                            const struct ggml_tensor * cur_mm_base = nullptr;
                            if (!cur_va_ok && st->redirect_tmp_bo) {
                                const struct ggml_tensor * cb = strip_reshape(cur_3d);
                                if (cb && cb->op == GGML_OP_MUL_MAT && can_gemm_redirect(cb) &&
                                    cur_3d->view_offs == 0 && ggml_is_contiguous(cur_3d) &&
                                    ggml_nelements(cur_3d) == ggml_nelements(cb) &&
                                    chain_uses_exact(cur_3d, cb, 1u) &&
                                    ggml_nbytes(cb) <= redir_slot_cap_B) {
                                    const int32_t ecb = st->exec_idx_map.get(cb);
                                    if (ecb >= 0 && (size_t) ecb < e &&
                                        anchors[(size_t) ecb].cnt == 1u &&
                                        st->items[anchors[(size_t) ecb].beg].kind == ITEM_GENERIC_NODE) {
                                        e_cur_mm    = ecb;
                                        cur_mm_base = cb;
                                    }
                                }
                            }

                            if (gr1_ok &&
                                (cur_va_ok || e_cur_mm >= 0) &&
                                va_disjoint(q_sc, k_sc)    && va_disjoint(q_sc, silu_n) &&
                                va_disjoint(k_sc, silu_n)  && va_disjoint(cpy_n, q_sc) &&
                                va_disjoint(cpy_n, k_sc)   && va_disjoint(cpy_n, silu_n) &&
                                (e_gr0 >= 0 || va_disjoint(past_act, cpy_n)) &&
                                va_disjoint(past_act, q_sc) && va_disjoint(past_act, k_sc) && va_disjoint(past_act, silu_n)) {
                                int32_t fset[10];
                                int fn = 0;
                                fset[fn++] = (int32_t) e;
                                if (cont_n) fset[fn++] = st->exec_idx_map.get(cont_n);
                                const int32_t e_cpy = st->exec_idx_map.get(cpy_n);
                                const int32_t e_qsc = st->exec_idx_map.get(q_sc);
                                const int32_t e_ksc = st->exec_idx_map.get(k_sc);
                                fset[fn++] = e_cpy;
                                fset[fn++] = st->exec_idx_map.get(ssm_n);
                                fset[fn++] = e_silu;
                                fset[fn++] = st->exec_idx_map.get(q_rms);
                                fset[fn++] = e_qsc;
                                fset[fn++] = st->exec_idx_map.get(k_rms);
                                fset[fn++] = e_ksc;

                                agx_va_range all_ins[5];
                                int32_t      all_prods[5];
                                int n_ins = 0;
                                all_ins[n_ins] = tensor_va_range(past_act); all_prods[n_ins++] = tensor_prod_idx(past_act);
                                const int cur_in_idx = n_ins;
                                if (cur_va_ok) {
                                    all_ins[n_ins] = tensor_va_range(cur_3d); all_prods[n_ins++] = tensor_prod_idx(cur_3d);
                                }
                                all_ins[n_ins] = tensor_va_range(w_t);      all_prods[n_ins++] = tensor_prod_idx(w_t);
                                if (scopy_t)    { all_ins[n_ins] = tensor_va_range(scopy_t);    all_prods[n_ins++] = tensor_prod_idx(scopy_t); }
                                if (win_cols_t) { all_ins[n_ins] = tensor_va_range(win_cols_t); all_prods[n_ins++] = tensor_prod_idx(win_cols_t); }

                                // Only inputs produced at or after e_min can block placing at e_min!
                                // Inputs already live before e_min (e.g. cur_3d, past_act) are read AT e_min
                                // before any later j > e_min can reuse their freed VA.
                                agx_va_range extra_first[5];
                                int n_extra_first = 0;
                                for (int k = 0; k < n_ins; ++k) {
                                    if (all_prods[k] >= (int32_t) e) {
                                        extra_first[n_extra_first++] = all_ins[k];
                                    }
                                }

                                agx_va_range outs[4] = {
                                    tensor_va_range(cpy_n),
                                    tensor_va_range(q_sc),
                                    tensor_va_range(k_sc),
                                    tensor_va_range(silu_n)
                                };
                                int32_t outs_ex[4] = { e_cpy, e_qsc, e_ksc, e_silu };
                                const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                                     extra_first, n_extra_first, outs, outs_ex, 4);
                                agx_va_range cur_redir = { 0, 0 };
                                bool cur_redir_ok = cur_va_ok;
                                if (anc >= 0 && !cur_va_ok) {
                                    cur_redir_ok = try_reserve_redir_slot((size_t) e_cur_mm, (size_t) anc,
                                                                          ggml_nbytes(cur_mm_base), &cur_redir);
                                }
                                if (anc >= 0 && cur_redir_ok) {
                                    if (!cur_va_ok) {
                                        auto & prod_it = st->items[anchors[(size_t) e_cur_mm].beg];
                                        prod_it.kind      = ITEM_GEMM_REDIRECT;
                                        prod_it.va0       = cur_redir.beg;
                                        prod_it.va1       = 0ull;
                                        prod_it.n_writes  = 0u;
                                        prod_it.add_write(cur_redir);
                                        g_redir++;
                                    }
                                    if (e_gr1 >= 0) {
                                        anchors[(size_t) e_gr1].cnt = 0u;
                                        consumed[(size_t) e_gr1]    = 1u;
                                    }
                                    if (e_gr0 >= 0) {
                                        anchors[(size_t) e_gr0].cnt = 0u;
                                        consumed[(size_t) e_gr0]    = 1u;
                                    }

                                    const uint32_t tile_t = (e_gr0 >= 0 || n_t <= 32) ? (uint32_t) n_t : 32u;
                                    gdn_conv_prep_push pc{};
                                    pc.past_va     = agx_tensor_gpu_va(past_act);
                                    pc.cur_va      = cur_va_ok ? agx_tensor_gpu_va(cur_3d) : cur_redir.beg;
                                    pc.w_va        = agx_tensor_gpu_va(w_t);
                                    pc.cell_va     = agx_tensor_gpu_va(cpy_n);
                                    pc.q_dst_va    = agx_tensor_gpu_va(q_sc);
                                    pc.k_dst_va    = agx_tensor_gpu_va(k_sc);
                                    pc.v_dst_va    = agx_tensor_gpu_va(silu_n) + (uint64_t) (2 * head_dim * n_kh) * sizeof(float);
                                    pc.scopy_va    = scopy_t ? agx_tensor_gpu_va(scopy_t) : 0ull;
                                    pc.win_cols_va = win_cols_t ? agx_tensor_gpu_va(win_cols_t) : 0ull;
                                    pc.head_dim    = (uint32_t) head_dim;
                                    pc.n_kh        = (uint32_t) n_kh;
                                    pc.n_vh        = (uint32_t) n_vh;
                                    pc.n_t         = (uint32_t) n_t;
                                    pc.n_s         = (uint32_t) n_s;
                                    pc.tile_t      = tile_t;
                                    pc.flags       = (replay_mode ? 1u : 0u) | (scopy_t ? 2u : 0u) | (replay_keep ? 4u : 0u);
                                    pc.w_nb1       = (uint32_t) (w_t->nb[1] / 4u);
                                    pc.past_nb1    = past_nb1_f;
                                    pc.past_nb2    = past_nb2_f;
                                    pc.cur_nb1     = (uint32_t) (cur_3d->nb[1] / 4u);
                                    pc.cur_nb2     = (uint32_t) (cur_3d->nb[2] / 4u);
                                    pc.cell_nb1    = (uint32_t) (cpy_n->nb[1] / 4u);
                                    pc.cell_nb2    = replay_mode ? (uint32_t) (cpy_n->nb[2] / 4u) : 0u;
                                    pc.win_nb1     = win_cols_t ? (uint32_t) (win_cols_t->nb[1] / 4u) : 0u;
                                    pc.qd_nb1      = (uint32_t) (q_sc->nb[1] / 4u);
                                    pc.qd_nb2      = (uint32_t) (q_sc->nb[2] / 4u);
                                    pc.qd_nb3      = (uint32_t) (q_sc->nb[3] / 4u);
                                    pc.kd_nb1      = (uint32_t) (k_sc->nb[1] / 4u);
                                    pc.kd_nb2      = (uint32_t) (k_sc->nb[2] / 4u);
                                    pc.kd_nb3      = (uint32_t) (k_sc->nb[3] / 4u);
                                    pc.vd_nb1      = (uint32_t) head_dim;
                                    pc.vd_nb2      = (uint32_t) n_ch;
                                    pc.vd_nb3      = (uint32_t) (n_ch * n_t);
                                    pc.eps_n       = q_eps;
                                    pc.l2_scale    = q_s;

                                    agx_exec_item it{};
                                    it.kind          = ITEM_GDN_CONV_PREP;
                                    it.gx            = (uint32_t) (2 * n_kh + n_vh);
                                    it.gy            = (uint32_t) n_s;
                                    it.gz            = ((uint32_t) n_t + tile_t - 1u) / tile_t;
                                    it.nodes_covered = (uint32_t) fn + (e_gr1 >= 0 ? 1u : 0u) + (e_gr0 >= 0 ? 1u : 0u);
                                    (void) cur_in_idx;
                                    for (int k = 0; k < n_ins; ++k) it.add_read(all_ins[k]);
                                    if (!cur_va_ok) it.add_read(cur_redir);
                                    for (int k = 0; k < 4; ++k)     it.add_write(outs[k]);
                                    it.set_push(pc);
                                    commit_single_item(anc, fset, fn, it);
                                    g_gdn_cp++;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 16 (Qwen4 GDN In-Place State + Fused Beta/Alpha/Gate Prep):
        //   [GET_ROWS(ssm_states_all)] + [SIGMOID(beta) + ADD(alpha,dt) + SOFTPLUS + MUL(a)]
        //   + GATED_DELTA_NET + [CPY(new_state -> ssm_states_all)] + [MTP CPY(g/b -> spgb)]
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_GATED_DELTA_NET) {
            const struct ggml_tensor * sq   = node->src[0];
            const struct ggml_tensor * sk   = node->src[1];
            const struct ggml_tensor * sv   = node->src[2];
            const struct ggml_tensor * sg   = node->src[3];
            const struct ggml_tensor * sb   = node->src[4];
            const struct ggml_tensor * ss   = node->src[5];
            const struct ggml_tensor * spk  = node->src[6];
            const struct ggml_tensor * spv  = node->src[7];
            const struct ggml_tensor * spgb = node->src[8];
            const struct ggml_tensor * snr  = node->src[9];

            const uint32_t S_v      = (uint32_t) sv->ne[0];
            const uint32_t H        = (uint32_t) sv->ne[1];
            const uint32_t n_tokens = (uint32_t) sv->ne[2];
            const uint32_t n_seqs   = (uint32_t) sv->ne[3];
            const uint32_t s_off    = S_v * H * n_tokens * n_seqs;
            const uint32_t K_val    = (uint32_t) ggml_get_op_params_i32(node, 0);
            const bool     kda_f    = (sg->ne[0] == (int64_t) S_v);
            const bool     replay_f = (spk != nullptr);
            const uint32_t n_pend   = replay_f ? (uint32_t) ggml_get_op_params_i32(node, 1) : 0u;
            const bool     keep_f   = replay_f && (ggml_get_op_params_i32(node, 2) != 0);

            if (K_val == 1u && !kda_f) {
                // 1. Forward absorption of CPY(new_state -> ssm_states_all[kv_head])
                struct ggml_tensor * cpy_state = nullptr;
                int32_t e_cpy_state = -1;
                uint32_t dst_state_nb1 = S_v * S_v * H;
                if (st->use_map.get(node) == 2u && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const size_t w_end = std::min(n_exec, e + 24u);
                    for (size_t j = e + 1u; j < w_end; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_F32 &&
                            cand->src[0] && cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == node &&
                            cand->src[0]->view_offs == (size_t) s_off * sizeof(float) &&
                            ggml_is_contiguous(cand->src[0]) &&
                            ggml_nelements(cand->src[0]) == (int64_t) S_v * S_v * H * n_seqs &&
                            ggml_nelements(cand) == (int64_t) S_v * S_v * H * n_seqs &&
                            st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                            (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && cand->nb[0] == sizeof(float)) {
                            const bool ok_2d = (cand->ne[0] == (int64_t) S_v * S_v * H && cand->ne[1] == (int64_t) n_seqs &&
                                                cand->ne[2] == 1 && cand->ne[3] == 1 && (cand->nb[1] & 3u) == 0);
                            const bool ok_4d = (cand->ne[0] == (int64_t) S_v && cand->ne[1] == (int64_t) S_v &&
                                                cand->ne[2] == (int64_t) H && cand->ne[3] == (int64_t) n_seqs &&
                                                ggml_is_contiguous(cand));
                            if (ok_2d || ok_4d) {
                                cpy_state     = cand;
                                e_cpy_state   = (int32_t) j;
                                dst_state_nb1 = ok_2d ? (uint32_t) (cand->nb[1] / 4u) : (S_v * S_v * H);
                                break;
                            }
                        }
                    }
                }

                // 2. Backward absorption of GET_ROWS(ssm_states_all, s_copy) (single-seq & identity multi-seq in-place!)
                //    + optional joint absorption of replay GET_ROWS(spk/spv/spgb, s_copy) (90 dispatches on Qwen4 MTP!)
                const struct ggml_tensor * state_act = ss;
                const struct ggml_tensor * scopy_t   = nullptr;
                const struct ggml_tensor * spk_act   = spk;
                const struct ggml_tensor * spv_act   = spv;
                const struct ggml_tensor * spgb_act  = spgb;
                int32_t  e_gr_st   = -1;
                int32_t  e_gr_pk   = -1;
                int32_t  e_gr_pv   = -1;
                int32_t  e_gr_pgb  = -1;
                bool     read_p_scopy = false;
                uint32_t state_nb1 = S_v * S_v * H;
                if (n_seqs >= 1u) {
                    const struct ggml_tensor * sr = strip_reshape(ss);
                    const struct ggml_tensor * gr_cand = sr;
                    if (sr && sr->op == GGML_OP_VIEW && sr->view_src && sr->view_offs == 0 &&
                        st->use_map.get(sr) == 1u && sr->view_src->op == GGML_OP_GET_ROWS) {
                        gr_cand = sr->view_src;
                    }
                    const size_t dst_st_stride = (size_t) dst_state_nb1 * sizeof(float);
                    if (gr_cand && gr_cand->op == GGML_OP_GET_ROWS && gr_cand->type == GGML_TYPE_F32 &&
                        gr_cand->ne[0] == (int64_t) S_v * S_v * H && gr_cand->ne[1] == (int64_t) n_seqs &&
                        gr_cand->ne[2] == 1 && gr_cand->ne[3] == 1 &&
                        gr_cand->src[0] && gr_cand->src[1] &&
                        gr_cand->src[0]->type == GGML_TYPE_F32 && gr_cand->src[0]->nb[0] == sizeof(float) &&
                        (gr_cand->src[0]->nb[1] & 3u) == 0 &&
                        gr_cand->src[1]->type == GGML_TYPE_I32 && gr_cand->src[1]->nb[0] == sizeof(int32_t) &&
                        is_scopy_inplace_safe(gr_cand->src[0], gr_cand->src[1], cpy_state, dst_st_stride, (int64_t) n_seqs)) {
                        const int32_t cand_egr = st->exec_idx_map.get(gr_cand);
                        if (cand_egr >= 0 && is_single_live_use(gr_cand, cand_egr)) {
                            agx_va_range gins[2] = { tensor_va_range(gr_cand->src[0]), tensor_va_range(gr_cand->src[1]) };
                            if (can_absorb_prev_set(&cand_egr, 1, e, gins, 2)) {
                                e_gr_st   = cand_egr;
                                state_act = gr_cand->src[0];
                                scopy_t   = gr_cand->src[1];
                                state_nb1 = (uint32_t) (state_act->nb[1] / 4u);
                            }
                        }
                    }
                    // Jointly absorb replay pk/pv/pgb GET_ROWS(..., s_copy) when S_v == 128 and sharing scopy_t
                    if (replay_f && e_gr_st >= 0 && scopy_t && S_v == 128u && n_pend > 0u &&
                        spk && spv && spgb) {
                        auto match_p_gr = [&](const struct ggml_tensor * p, int64_t expect_ne0,
                                              bool need_16B, int32_t * out_e) -> const struct ggml_tensor * {
                            const struct ggml_tensor * pr = strip_reshape(p);
                            if (pr && pr->op == GGML_OP_VIEW && pr->view_src && pr->view_offs == 0 &&
                                st->use_map.get(pr) == 1u && pr->view_src->op == GGML_OP_GET_ROWS) {
                                pr = pr->view_src;
                            }
                            if (!pr || pr->op != GGML_OP_GET_ROWS || pr->type != GGML_TYPE_F32 ||
                                pr->ne[0] != expect_ne0 || pr->ne[1] != (int64_t) n_seqs ||
                                pr->ne[2] != 1 || pr->ne[3] != 1 ||
                                !pr->src[0] || !pr->src[1] || pr->src[1] != scopy_t ||
                                pr->src[0]->type != GGML_TYPE_F32 || pr->src[0]->nb[0] != sizeof(float) ||
                                pr->src[0]->nb[1] != (size_t) expect_ne0 * sizeof(float) ||
                                (need_16B && (agx_tensor_gpu_va(pr->src[0]) & 15ull) != 0ull)) {
                                return nullptr;
                            }
                            const int32_t ep = st->exec_idx_map.get(pr);
                            if (ep < 0 || !is_single_live_use(pr, ep)) return nullptr;
                            *out_e = ep;
                            return pr->src[0];
                        };
                        int32_t epk = -1, epv = -1, epgb = -1;
                        const struct ggml_tensor * pk_a  = match_p_gr(spk,  (int64_t) (128u * (uint32_t) sq->ne[1] * n_pend), true,  &epk);
                        const struct ggml_tensor * pv_a  = match_p_gr(spv,  (int64_t) (128u * H * n_pend),                     true,  &epv);
                        const struct ggml_tensor * pgb_a = match_p_gr(spgb, (int64_t) (2u * n_pend * H),                       false, &epgb);
                        if (pk_a && pv_a && pgb_a) {
                            int32_t pset[4] = { e_gr_st, epk, epv, epgb };
                            agx_va_range pins[5] = {
                                tensor_va_range(state_act),
                                tensor_va_range(scopy_t),
                                tensor_va_range(pk_a),
                                tensor_va_range(pv_a),
                                tensor_va_range(pgb_a)
                            };
                            if (can_absorb_prev_set(pset, 4, e, pins, 5)) {
                                e_gr_pk      = epk;
                                e_gr_pv      = epv;
                                e_gr_pgb     = epgb;
                                spk_act      = pk_a;
                                spv_act      = pv_a;
                                spgb_act     = pgb_a;
                                read_p_scopy = true;
                            }
                        }
                    }
                }

                // 3. Backward absorption of SIGMOID(beta) + ADD(alpha, ssm_dt) + SOFTPLUS + MUL(ssm_a)
                //    + optional MTP replay CPY(g/b -> spgb)
                bool fuse_gb = false;
                bool store_pgb = false;
                const struct ggml_tensor * beta_raw  = sb;
                const struct ggml_tensor * alpha_raw = sg;
                const struct ggml_tensor * dt_t      = nullptr;
                const struct ggml_tensor * a_t       = nullptr;
                struct ggml_tensor *       cpy_g     = nullptr;
                struct ggml_tensor *       cpy_b     = nullptr;
                int32_t prev_gb[4] = { -1, -1, -1, -1 };
                uint32_t gb_sb1 = (uint32_t) (sb->nb[1] / 4u);
                uint32_t gb_sb2 = (uint32_t) (sb->nb[2] / 4u);
                uint32_t gb_sb3 = (uint32_t) (sb->nb[3] / 4u);

                const struct ggml_tensor * sig_b = strip_reshape(sb);
                const struct ggml_tensor * mul_a = strip_reshape(sg);
                if (sig_b && sig_b->op == GGML_OP_UNARY && ggml_get_unary_op(sig_b) == GGML_UNARY_OP_SIGMOID &&
                    sig_b->src[0] && sig_b->src[0]->type == GGML_TYPE_F32 &&
                    mul_a && mul_a->op == GGML_OP_MUL && mul_a->src[0] && mul_a->src[1]) {
                    const struct ggml_tensor * sp_n   = nullptr;
                    const struct ggml_tensor * a_cand = nullptr;
                    if (mul_a->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(mul_a->src[0]) == GGML_UNARY_OP_SOFTPLUS) {
                        sp_n = mul_a->src[0]; a_cand = mul_a->src[1];
                    } else if (mul_a->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(mul_a->src[1]) == GGML_UNARY_OP_SOFTPLUS) {
                        sp_n = mul_a->src[1]; a_cand = mul_a->src[0];
                    }
                    const struct ggml_tensor * add_dt = (sp_n && sp_n->src[0] && sp_n->src[0]->op == GGML_OP_ADD)
                        ? sp_n->src[0] : nullptr;
                    if (add_dt && add_dt->src[0] && add_dt->src[1] &&
                        a_cand && a_cand->type == GGML_TYPE_F32 && ggml_is_contiguous(a_cand) &&
                        a_cand->ne[0] == (int64_t) H && a_cand->ne[1] == 1 && a_cand->ne[2] == 1 && a_cand->ne[3] == 1 &&
                        chain_uses_exact(sp_n, sp_n) && chain_uses_exact(add_dt, add_dt)) {
                        const struct ggml_tensor * al_cand = nullptr;
                        const struct ggml_tensor * dt_cand = nullptr;
                        if (add_dt->src[1]->ne[0] == (int64_t) H && add_dt->src[1]->ne[1] == 1 &&
                            add_dt->src[1]->ne[2] == 1 && add_dt->src[1]->ne[3] == 1 &&
                            ggml_is_contiguous(add_dt->src[1]) && add_dt->src[1]->type == GGML_TYPE_F32) {
                            al_cand = add_dt->src[0]; dt_cand = add_dt->src[1];
                        } else if (add_dt->src[0]->ne[0] == (int64_t) H && add_dt->src[0]->ne[1] == 1 &&
                                   add_dt->src[0]->ne[2] == 1 && add_dt->src[0]->ne[3] == 1 &&
                                   ggml_is_contiguous(add_dt->src[0]) && add_dt->src[0]->type == GGML_TYPE_F32) {
                            al_cand = add_dt->src[1]; dt_cand = add_dt->src[0];
                        }
                        const struct ggml_tensor * br_cand = sig_b->src[0];
                        if (al_cand && dt_cand && al_cand->type == GGML_TYPE_F32 &&
                            br_cand->ne[0] == 1 && br_cand->ne[1] == (int64_t) H &&
                            br_cand->ne[2] == (int64_t) n_tokens && br_cand->ne[3] == (int64_t) n_seqs &&
                            (br_cand->nb[1] & 3u) == 0 && (br_cand->nb[2] & 3u) == 0 && (br_cand->nb[3] & 3u) == 0) {
                            const uint32_t b1 = (uint32_t) (br_cand->nb[1] / 4u);
                            const uint32_t b2 = (uint32_t) (br_cand->nb[2] / 4u);
                            const uint32_t b3 = (uint32_t) (br_cand->nb[3] / 4u);
                            const bool al_3d = (al_cand->ne[0] == (int64_t) H && al_cand->ne[1] == (int64_t) n_tokens &&
                                                al_cand->ne[2] == (int64_t) n_seqs && al_cand->ne[3] == 1 &&
                                                (al_cand->nb[0] / 4u) == b1 && (al_cand->nb[1] / 4u) == b2 && (al_cand->nb[2] / 4u) == b3);
                            const bool al_4d = (al_cand->ne[0] == 1 && al_cand->ne[1] == (int64_t) H &&
                                                al_cand->ne[2] == (int64_t) n_tokens && al_cand->ne[3] == (int64_t) n_seqs &&
                                                (al_cand->nb[1] / 4u) == b1 && (al_cand->nb[2] / 4u) == b2 && (al_cand->nb[3] / 4u) == b3);
                            if (al_3d || al_4d) {
                                bool gb_uses_ok = false;
                                struct ggml_tensor * cg_cand = nullptr;
                                struct ggml_tensor * cb_cand = nullptr;
                                if (!replay_f &&
                                    chain_uses_exact(sb, sig_b, 1u) && chain_uses_exact(sg, mul_a, 1u)) {
                                    gb_uses_ok = true;
                                } else if (replay_f && n_pend > 0u &&
                                           st->use_map.get(sig_b) == 2u && (sig_b->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                           st->use_map.get(mul_a) == 1u && (mul_a->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                           sg->op == GGML_OP_RESHAPE && sg->src[0] == mul_a &&
                                           st->use_map.get(sg) == 2u && (sg->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                    const int64_t n_st = std::min<int64_t>(n_tokens, n_pend);
                                    const size_t w_end = std::min(n_exec, e + 48u);
                                    for (size_t j = e + 1u; j < w_end; ++j) {
                                        if (consumed[j]) continue;
                                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                                        if (cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_F32 &&
                                            cand->src[0] && cand->src[0]->op == GGML_OP_VIEW &&
                                            cand->src[0]->view_offs == 0 &&
                                            cand->ne[0] == 1 && cand->ne[1] == (int64_t) H &&
                                            cand->ne[2] == n_st && cand->ne[3] == (int64_t) n_seqs &&
                                            cand->nb[0] == sizeof(float) && cand->nb[1] == sizeof(float) &&
                                            cand->nb[2] == (size_t) H * sizeof(float) &&
                                            cand->nb[3] == (size_t) (2u * n_pend * H) * sizeof(float) &&
                                            st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                                            (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                            if (!cg_cand && (cand->src[0]->view_src == sg || cand->src[0]->view_src == mul_a)) {
                                                cg_cand = cand;
                                            } else if (!cb_cand && (cand->src[0]->view_src == sb || cand->src[0]->view_src == sig_b)) {
                                                cb_cand = cand;
                                            }
                                        }
                                    }
                                    const bool pgb_safe = read_p_scopy
                                        ? is_scopy_inplace_safe(spgb_act, scopy_t, cg_cand, (size_t) (2u * n_pend * H) * sizeof(float), (int64_t) n_seqs)
                                        : (va_disjoint(spgb_act, cg_cand) && va_disjoint(spgb_act, cb_cand));
                                    if (cg_cand && cb_cand &&
                                        agx_tensor_gpu_va(cb_cand) == agx_tensor_gpu_va(cg_cand) + (uint64_t) (n_pend * H) * sizeof(float) &&
                                        pgb_safe &&
                                        va_disjoint(spk_act, cg_cand) && va_disjoint(spk_act, cb_cand) &&
                                        va_disjoint(spv_act, cg_cand) && va_disjoint(spv_act, cb_cand) &&
                                        va_disjoint(al_cand, cg_cand) && va_disjoint(al_cand, cb_cand) &&
                                        va_disjoint(br_cand, cg_cand) && va_disjoint(br_cand, cb_cand) &&
                                        va_disjoint(sq, cg_cand) && va_disjoint(sq, cb_cand) &&
                                        va_disjoint(sk, cg_cand) && va_disjoint(sk, cb_cand) &&
                                        va_disjoint(sv, cg_cand) && va_disjoint(sv, cb_cand) &&
                                        va_disjoint(state_act, cg_cand) && va_disjoint(state_act, cb_cand) &&
                                        va_disjoint(cpy_state, cg_cand) && va_disjoint(cpy_state, cb_cand)) {
                                        gb_uses_ok = true;
                                    }
                                }

                                if (gb_uses_ok) {
                                    int32_t cand_prev[4] = {
                                        st->exec_idx_map.get(sig_b),
                                        st->exec_idx_map.get(add_dt),
                                        st->exec_idx_map.get(sp_n),
                                        st->exec_idx_map.get(mul_a)
                                    };
                                    agx_va_range gbins[4] = {
                                        tensor_va_range(br_cand),
                                        tensor_va_range(al_cand),
                                        tensor_va_range(dt_cand),
                                        tensor_va_range(a_cand)
                                    };
                                    if (can_absorb_prev_set(cand_prev, 4, e, gbins, 4)) {
                                        fuse_gb   = true;
                                        beta_raw  = br_cand;
                                        alpha_raw = al_cand;
                                        dt_t      = dt_cand;
                                        a_t       = a_cand;
                                        gb_sb1    = b1;
                                        gb_sb2    = b2;
                                        gb_sb3    = b3;
                                        for (int p = 0; p < 4; ++p) prev_gb[p] = cand_prev[p];
                                        if (cg_cand && cb_cand) {
                                            cpy_g     = cg_cand;
                                            cpy_b     = cb_cand;
                                            store_pgb = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 4. Forward absorption of build_norm_gated (`RMS_NORM(output) -> MUL(ssm_norm) -> SIGMOID(z) -> MUL`)
                //    into k_glsl_gdn_s128_norm_gated (16-SG vec4 4-token tile)!
                //    When gallocr reuses sq/sk/sv VA for ng_gmul, redirect ng_gmul -> ssm_out via SLC-pinned redir_tmp_bo (0 copy, 0 barrier)!
                struct ggml_tensor *       ng_rms   = nullptr;
                struct ggml_tensor *       ng_mul   = nullptr;
                struct ggml_tensor *       ng_sig   = nullptr;
                struct ggml_tensor *       ng_gmul  = nullptr;
                struct ggml_tensor *       ng_mm    = nullptr;
                int32_t                    e_ng_mm  = -1;
                agx_va_range               ng_redir = { 0, 0 };
                const struct ggml_tensor * ng_w     = nullptr;
                const struct ggml_tensor * ng_z     = nullptr;
                float                      ng_eps   = 0.0f;

                const bool s128_base_ok = (S_v == 128u) &&
                    ((agx_tensor_gpu_va(sq) | agx_tensor_gpu_va(sk) | agx_tensor_gpu_va(sv) |
                      agx_tensor_gpu_va(state_act) | agx_tensor_gpu_va(node)) & 15ull) == 0ull &&
                    (!cpy_state || (agx_tensor_gpu_va(cpy_state) & 15ull) == 0ull) &&
                    ((sq->nb[1] | sq->nb[2] | sq->nb[3] |
                      sk->nb[1] | sk->nb[2] | sk->nb[3] |
                      sv->nb[1] | sv->nb[2] | sv->nb[3]) & 15u) == 0u &&
                    (state_nb1 & 3u) == 0u && (dst_state_nb1 & 3u) == 0u &&
                    (!replay_f || (ggml_is_contiguous(spk_act) && ggml_is_contiguous(spv_act) && ggml_is_contiguous(spgb_act) &&
                                   ((agx_tensor_gpu_va(spk_act) | agx_tensor_gpu_va(spv_act)) & 15ull) == 0ull));

                // 3b. Forward absorption of MTP replay CPY(v -> spv_all[kv_head]) (30 dispatches on Qwen4!)
                //     Each head_id owns its disjoint slice [128] of spv_all, so in-place store after replay is 100% race-free!
                struct ggml_tensor * cpy_v = nullptr;
                bool store_pv = false;
                if (s128_base_ok && replay_f && n_pend > 0u) {
                    const int64_t n_st = std::min<int64_t>(n_tokens, n_pend);
                    const size_t w_end = std::min(n_exec, e + 48u);
                    for (size_t j = e + 1u; j < w_end; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_F32 &&
                            cand->src[0] && cand->src[0]->op == GGML_OP_VIEW &&
                            cand->src[0]->view_src == sv && cand->src[0]->view_offs == 0 &&
                            cand->ne[0] == 128 && cand->ne[1] == (int64_t) H &&
                            cand->ne[2] == n_st && cand->ne[3] == (int64_t) n_seqs &&
                            cand->nb[0] == sizeof(float) &&
                            cand->nb[1] == 128u * sizeof(float) &&
                            cand->nb[2] == (size_t) (128u * H) * sizeof(float) &&
                            cand->nb[3] == (size_t) (128u * H * n_pend) * sizeof(float) &&
                            (agx_tensor_gpu_va(cand) & 15ull) == 0ull &&
                            st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                            (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                            const bool pv_safe = read_p_scopy
                                ? is_scopy_inplace_safe(spv_act, scopy_t, cand, (size_t) (128u * H * n_pend) * sizeof(float), (int64_t) n_seqs)
                                : va_disjoint(spv_act, cand);
                            if (pv_safe &&
                                va_disjoint(spk_act, cand) && va_disjoint(spgb_act, cand) &&
                                va_disjoint(sq, cand) && va_disjoint(sk, cand) && va_disjoint(sv, cand) &&
                                va_disjoint(alpha_raw, cand) && va_disjoint(beta_raw, cand) &&
                                va_disjoint(state_act, cand) && va_disjoint(cpy_state, cand) &&
                                va_disjoint(cpy_g, cand) && va_disjoint(cpy_b, cand) &&
                                va_disjoint(snr, cand) && va_disjoint(scopy_t, cand)) {
                                cpy_v    = cand;
                                store_pv = true;
                                break;
                            }
                        }
                    }
                }

                if (s128_base_ok && cpy_state) {
                    const size_t w_end = std::min(n_exec, e + 48u);
                    for (size_t j = e + 1u; j < w_end; ++j) {
                        if (consumed[j]) continue;
                        struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_RMS_NORM && cand->type == GGML_TYPE_F32 &&
                            cand->src[0] && cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == node &&
                            cand->src[0]->view_offs == 0 && ggml_is_contiguous(cand->src[0]) &&
                            ggml_nelements(cand->src[0]) == (int64_t) s_off &&
                            cand->ne[0] == 128 && cand->ne[1] == (int64_t) H &&
                            cand->ne[2] == (int64_t) n_tokens && cand->ne[3] == (int64_t) n_seqs &&
                            st->use_map.get(cand->src[0]) == 1u) {
                            struct ggml_tensor * m1 = next_single_use_compute(cand, false);
                            if (m1 && m1->op == GGML_OP_MUL && m1->type == GGML_TYPE_F32 &&
                                ggml_are_same_shape(cand, m1)) {
                                const struct ggml_tensor * wc =
                                    chain_uses_exact(m1->src[0], cand) ? m1->src[1] :
                                    (chain_uses_exact(m1->src[1], cand) ? m1->src[0] : nullptr);
                                if (wc && wc->type == GGML_TYPE_F32 && ggml_is_contiguous(wc) &&
                                    wc->ne[0] == 128 && wc->ne[1] == 1 && wc->ne[2] == 1 && wc->ne[3] == 1 &&
                                    (agx_tensor_gpu_va(wc) & 15ull) == 0ull) {
                                    struct ggml_tensor * gm = next_single_use_compute(m1, false);
                                    if (gm && gm->op == GGML_OP_MUL && gm->type == GGML_TYPE_F32 &&
                                        ggml_is_contiguous(gm) && ggml_are_same_shape(m1, gm) &&
                                        (agx_tensor_gpu_va(gm) & 15ull) == 0ull) {
                                        const struct ggml_tensor * oleaf =
                                            chain_uses_exact(gm->src[0], m1) ? gm->src[1] :
                                            (chain_uses_exact(gm->src[1], m1) ? gm->src[0] : nullptr);
                                        struct ggml_tensor * sn = oleaf ? const_cast<struct ggml_tensor *>(strip_reshape(oleaf)) : nullptr;
                                        if (sn && sn->op == GGML_OP_UNARY && ggml_get_unary_op(sn) == GGML_UNARY_OP_SIGMOID &&
                                            chain_uses_exact(oleaf, sn) && sn->src[0]) {
                                            const struct ggml_tensor * zc = sn->src[0];
                                            const int32_t e_sn = st->exec_idx_map.get(sn);
                                            const int32_t e_gm = st->exec_idx_map.get(gm);
                                            if (e_sn > (int32_t) e && e_gm > e_sn &&
                                                !consumed[(size_t) e_sn] && !consumed[(size_t) e_gm] &&
                                                zc->type == GGML_TYPE_F32 && zc->nb[0] == sizeof(float) &&
                                                ggml_are_same_shape(zc, gm) &&
                                                ((agx_tensor_gpu_va(zc) | zc->nb[1] | zc->nb[2] | zc->nb[3]) & 15ull) == 0ull) {
                                                const bool native_ok =
                                                    va_disjoint(gm, wc) && va_disjoint(gm, zc) &&
                                                    va_disjoint(gm, state_act) && va_disjoint(gm, cpy_state) &&
                                                    va_disjoint(gm, sq) && va_disjoint(gm, sk) && va_disjoint(gm, sv) &&
                                                    va_disjoint(gm, alpha_raw) && va_disjoint(gm, beta_raw) &&
                                                    va_disjoint(gm, spk_act) && va_disjoint(gm, spv_act) && va_disjoint(gm, spgb_act) &&
                                                    va_disjoint(gm, snr) && va_disjoint(gm, scopy_t) &&
                                                    va_disjoint(gm, cpy_g) && va_disjoint(gm, cpy_b) && va_disjoint(gm, cpy_v) &&
                                                    va_disjoint(gm, dt_t) && va_disjoint(gm, a_t);
                                                if (native_ok) {
                                                    ng_rms  = cand;
                                                    ng_mul  = m1;
                                                    ng_sig  = sn;
                                                    ng_gmul = gm;
                                                    ng_w    = wc;
                                                    ng_z    = zc;
                                                    std::memcpy(&ng_eps, cand->op_params, sizeof(float));
                                                } else {
                                                    struct ggml_tensor * mm_c = next_single_use_compute(gm, false);
                                                    if (mm_c && can_gemm_redirect(mm_c) && mm_c->src[1] &&
                                                        strip_reshape(mm_c->src[1]) == gm &&
                                                        chain_uses_exact(mm_c->src[1], gm) &&
                                                        ggml_is_contiguous(mm_c->src[1]) &&
                                                        mm_c->src[1]->view_offs == 0 &&
                                                        ggml_nbytes(gm) <= redir_slot_cap_B) {
                                                        const int32_t e_mc = st->exec_idx_map.get(mm_c);
                                                        if (e_mc > e_gm && !consumed[(size_t) e_mc]) {
                                                            ng_rms  = cand;
                                                            ng_mul  = m1;
                                                            ng_sig  = sn;
                                                            ng_gmul = gm;
                                                            ng_mm   = mm_c;
                                                            e_ng_mm = e_mc;
                                                            ng_w    = wc;
                                                            ng_z    = zc;
                                                            std::memcpy(&ng_eps, cand->op_params, sizeof(float));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                }

                if (cpy_state || e_gr_st >= 0 || fuse_gb || s128_base_ok) {
                    if (!s128_base_ok && read_p_scopy) {
                        read_p_scopy = false;
                        e_gr_pk = e_gr_pv = e_gr_pgb = -1;
                        spk_act = spk; spv_act = spv; spgb_act = spgb;
                    }
                    int32_t fset[10];
                    int fn = 0;
                    fset[fn++] = (int32_t) e;
                    if (cpy_state) fset[fn++] = e_cpy_state;
                    if (store_pgb) {
                        fset[fn++] = st->exec_idx_map.get(cpy_g);
                        fset[fn++] = st->exec_idx_map.get(cpy_b);
                    }
                    if (store_pv) {
                        fset[fn++] = st->exec_idx_map.get(cpy_v);
                    }
                    if (ng_gmul) {
                        fset[fn++] = st->exec_idx_map.get(ng_rms);
                        fset[fn++] = st->exec_idx_map.get(ng_mul);
                        fset[fn++] = st->exec_idx_map.get(ng_sig);
                        fset[fn++] = st->exec_idx_map.get(ng_gmul);
                    }

                    agx_va_range all_ins[12];
                    int32_t      all_prods[12];
                    int n_ins = 0;
                    auto add_in = [&](const struct ggml_tensor * t) {
                        if (t && n_ins < 12) {
                            all_ins[n_ins]   = tensor_va_range(t);
                            all_prods[n_ins] = tensor_prod_idx(t);
                            n_ins++;
                        }
                    };
                    add_in(sq); add_in(sk); add_in(sv);
                    add_in(alpha_raw); add_in(beta_raw); add_in(state_act);
                    if (ng_gmul)    { add_in(ng_z); } // ng_w, dt_t, a_t are read-only weights
                    if (scopy_t)    { add_in(scopy_t); }
                    if (replay_f)   { add_in(spk_act); add_in(spv_act); add_in(spgb_act); add_in(snr); }

                    const uint64_t node_va = agx_tensor_gpu_va(node);
                    const agx_va_range node_out_r = cpy_state
                        ? agx_va_range{ node_va, node_va + (uint64_t) s_off * sizeof(float) }
                        : tensor_va_range(node);
                    auto node_out_gb_ok = [&]() -> bool {
                        if (store_pv && va_range_overlap(node_out_r, tensor_va_range(cpy_v))) return false;
                        if (!fuse_gb) return true;
                        return !va_range_overlap(node_out_r, tensor_va_range(alpha_raw)) &&
                               !va_range_overlap(node_out_r, tensor_va_range(beta_raw)) &&
                               (!store_pgb || (!va_range_overlap(node_out_r, tensor_va_range(cpy_g)) &&
                                               !va_range_overlap(node_out_r, tensor_va_range(cpy_b))));
                    };
                    if (!ng_gmul && !node_out_gb_ok()) {
                        fuse_gb = false; store_pgb = false; store_pv = false;
                        alpha_raw = sg; beta_raw = sb;
                        dt_t = a_t = nullptr; cpy_g = cpy_b = cpy_v = nullptr;
                        gb_sb1 = (uint32_t) (sb->nb[1] / 4u);
                        gb_sb2 = (uint32_t) (sb->nb[2] / 4u);
                        gb_sb3 = (uint32_t) (sb->nb[3] / 4u);
                        fn = 1 + (cpy_state ? 1 : 0);
                        n_ins = 0;
                        add_in(sq); add_in(sk); add_in(sv);
                        add_in(alpha_raw); add_in(beta_raw); add_in(state_act);
                        if (scopy_t)  { add_in(scopy_t); }
                        if (replay_f) { add_in(spk_act); add_in(spv_act); add_in(spgb_act); add_in(snr); }
                    }

                    agx_va_range outs[5];
                    int32_t      outs_ex[5];
                    int n_outs = 0;
                    if (ng_gmul) {
                        if (ng_mm) {
                            // Redirected output is in redirect_tmp_bo (disjoint from all graph tensors)
                            outs[n_outs]    = agx_va_range{ 0ull, 0ull };
                            outs_ex[n_outs] = st->exec_idx_map.get(ng_gmul);
                        } else {
                            outs[n_outs]    = tensor_va_range(ng_gmul);
                            outs_ex[n_outs] = st->exec_idx_map.get(ng_gmul);
                        }
                        n_outs++;
                    } else {
                        outs[n_outs]    = node_out_r;
                        outs_ex[n_outs] = (int32_t) e;
                        n_outs++;
                    }
                    if (cpy_state) {
                        outs[n_outs]    = tensor_va_range(cpy_state);
                        outs_ex[n_outs] = e_cpy_state;
                        n_outs++;
                    }
                    if (store_pgb) {
                        outs[n_outs]    = tensor_va_range(cpy_g);
                        outs_ex[n_outs] = st->exec_idx_map.get(cpy_g);
                        n_outs++;
                        outs[n_outs]    = tensor_va_range(cpy_b);
                        outs_ex[n_outs] = st->exec_idx_map.get(cpy_b);
                        n_outs++;
                    }
                    if (store_pv) {
                        outs[n_outs]    = tensor_va_range(cpy_v);
                        outs_ex[n_outs] = st->exec_idx_map.get(cpy_v);
                        n_outs++;
                    }

                    agx_va_range gdn_extra[12];
                    int n_gdn_extra = 0;
                    for (int k = 0; k < n_ins; ++k) {
                        if (all_prods[k] >= (int32_t) e) {
                            gdn_extra[n_gdn_extra++] = all_ins[k];
                        }
                    }

                    int32_t anc = (fn == 1)
                        ? (int32_t) e
                        : find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                           gdn_extra, n_gdn_extra, outs, outs_ex, n_outs);
                    if (anc >= 0 && ng_gmul && ng_mm) {
                        if (anc < e_ng_mm &&
                            try_reserve_redir_slot((size_t) anc, (size_t) e_ng_mm, ggml_nbytes(ng_gmul), &ng_redir)) {
                            outs[0] = ng_redir;
                        } else {
                            anc = -1; // retry without norm_gated
                        }
                    }
                    // If norm_gated forward absorption failed anchor or redir check, retry without norm_gated
                    if (anc < 0 && ng_gmul) {
                        ng_rms = ng_mul = ng_sig = ng_gmul = ng_mm = nullptr;
                        e_ng_mm = -1;
                        ng_redir = { 0, 0 };
                        ng_w = ng_z = nullptr;
                        fn -= 4;
                        if (!node_out_gb_ok()) {
                            fuse_gb = false;
                            if (store_pv) {
                                store_pv = false;
                                fn -= 1;
                                n_outs -= 1;
                                cpy_v = nullptr;
                            }
                            if (store_pgb) {
                                store_pgb = false;
                                fn -= 2;
                                n_outs -= 2;
                            }
                            alpha_raw = sg; beta_raw = sb;
                            dt_t = a_t = nullptr; cpy_g = cpy_b = nullptr;
                            gb_sb1 = (uint32_t) (sb->nb[1] / 4u);
                            gb_sb2 = (uint32_t) (sb->nb[2] / 4u);
                            gb_sb3 = (uint32_t) (sb->nb[3] / 4u);
                        }
                        n_ins = 0;
                        add_in(sq); add_in(sk); add_in(sv);
                        add_in(alpha_raw); add_in(beta_raw); add_in(state_act);
                        if (scopy_t)    { add_in(scopy_t); }
                        if (replay_f)   { add_in(spk_act); add_in(spv_act); add_in(spgb_act); add_in(snr); }
                        n_gdn_extra = 0;
                        for (int k = 0; k < n_ins; ++k) {
                            if (all_prods[k] >= (int32_t) e) {
                                gdn_extra[n_gdn_extra++] = all_ins[k];
                            }
                        }
                        outs[0]    = node_out_r;
                        outs_ex[0] = (int32_t) e;
                        anc = (fn == 1)
                            ? (int32_t) e
                            : find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                               gdn_extra, n_gdn_extra, outs, outs_ex, n_outs);
                    }
                    if (anc >= 0) {
                        if (e_gr_st >= 0) {
                            anchors[(size_t) e_gr_st].cnt = 0u;
                            consumed[(size_t) e_gr_st]    = 1u;
                        }
                        if (read_p_scopy) {
                            anchors[(size_t) e_gr_pk].cnt  = 0u; consumed[(size_t) e_gr_pk]  = 1u;
                            anchors[(size_t) e_gr_pv].cnt  = 0u; consumed[(size_t) e_gr_pv]  = 1u;
                            anchors[(size_t) e_gr_pgb].cnt = 0u; consumed[(size_t) e_gr_pgb] = 1u;
                        }
                        if (fuse_gb) {
                            for (int p = 0; p < 4; ++p) {
                                anchors[(size_t) prev_gb[p]].cnt = 0u;
                                consumed[(size_t) prev_gb[p]]    = 1u;
                            }
                        }

                        if (s128_base_ok) {
                            // Wave 5 (W5-1): Numerically-safe Strict-FP32 Chunked WY-GDN (C=64, S_v=128)
                            // for long-context prefill (n_tokens >= 64, !replay_f) using 8x8x8 FP32 Coopmat MMA!
                            const uint32_t wy_n_chunks = (n_tokens + 63u) / 64u;
                            const size_t   wy_ws_need  = (size_t) n_seqs * (size_t) H * (size_t) wy_n_chunks * (size_t) AGX_GDN_WY_CHUNK_BYTES;
                            bool use_gdn_wy = (w5_mask & 1u) != 0u && !replay_f && n_tokens >= 64u &&
                                              wy_ws_need > 0u && wy_ws_need <= 192u * 1024u * 1024u;
                            if (use_gdn_wy) {
                                const size_t cap_need = agx_align_up(wy_ws_need, AGX_PAGE_SIZE);
                                if (!st->gdn_wy_ws_bo || st->gdn_wy_ws_cap_B < cap_need) {
                                    agx_wait_and_free_bo(ctx, st->gdn_wy_ws_bo);
                                    const uint32_t wflags = (cap_need <= 32u * 1024u * 1024u)
                                        ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK) : AGX_BO_WRITEBACK;
                                    st->gdn_wy_ws_bo = agx_bo_alloc(ctx->drm, cap_need, wflags, "ge-gdn-wy-ws");
                                    st->gdn_wy_ws_cap_B = st->gdn_wy_ws_bo ? cap_need : 0u;
                                }
                                if (!st->gdn_wy_ws_bo) use_gdn_wy = false;
                            }
                            if (use_gdn_wy) {
                                gdn_wy_push wpc{};
                                wpc.q_va          = agx_tensor_gpu_va(sq);
                                wpc.k_va          = agx_tensor_gpu_va(sk);
                                wpc.v_va          = agx_tensor_gpu_va(sv);
                                wpc.g_va          = agx_tensor_gpu_va(alpha_raw);
                                wpc.beta_va       = agx_tensor_gpu_va(beta_raw);
                                wpc.state_va      = agx_tensor_gpu_va(state_act);
                                wpc.dst_va        = ng_gmul ? (ng_mm ? ng_redir.beg : agx_tensor_gpu_va(ng_gmul)) : node_va;
                                wpc.dst_state_va  = cpy_state ? agx_tensor_gpu_va(cpy_state) : 0ull;
                                wpc.dt_va         = dt_t ? agx_tensor_gpu_va(dt_t) : 0ull;
                                wpc.a_va          = a_t ? agx_tensor_gpu_va(a_t) : 0ull;
                                wpc.scopy_va      = scopy_t ? agx_tensor_gpu_va(scopy_t) : 0ull;
                                wpc.norm_w_va     = ng_w ? agx_tensor_gpu_va(ng_w) : 0ull;
                                wpc.z_va          = ng_z ? agx_tensor_gpu_va(ng_z) : 0ull;
                                wpc.ws_va         = st->gdn_wy_ws_bo->gpu_va;
                                wpc.H             = H;
                                wpc.n_tokens      = n_tokens;
                                wpc.n_seqs        = n_seqs;
                                wpc.s_off         = s_off;
                                // NOTE: gdn_wy_chunk.comp takes FLOAT strides (nb / 4)!
                                wpc.sq1           = (uint32_t) (sq->nb[1] / 4u);
                                wpc.sq2           = (uint32_t) (sq->nb[2] / 4u);
                                wpc.sq3           = (uint32_t) (sq->nb[3] / 4u);
                                wpc.sk1           = (uint32_t) (sk->nb[1] / 4u);
                                wpc.sk2           = (uint32_t) (sk->nb[2] / 4u);
                                wpc.sk3           = (uint32_t) (sk->nb[3] / 4u);
                                wpc.sv1           = (uint32_t) (sv->nb[1] / 4u);
                                wpc.sv2           = (uint32_t) (sv->nb[2] / 4u);
                                wpc.sv3           = (uint32_t) (sv->nb[3] / 4u);
                                wpc.sb1           = gb_sb1;
                                wpc.sb2           = gb_sb2;
                                wpc.sb3           = gb_sb3;
                                if (ng_z) {
                                    wpc.sz1       = (uint32_t) (ng_z->nb[1] / 4u);
                                    wpc.sz2       = (uint32_t) (ng_z->nb[2] / 4u);
                                    wpc.sz3       = (uint32_t) (ng_z->nb[3] / 4u);
                                }
                                wpc.neq1          = (uint32_t) sq->ne[1];
                                wpc.rq3           = (uint32_t) (sv->ne[3] / sq->ne[3]);
                                wpc.scale         = 1.0f / std::sqrt(128.0f);
                                wpc.norm_eps      = ng_eps;
                                wpc.flags_pack    = (fuse_gb ? (1u << 19u) : 0u) |
                                                    (scopy_t ? (1u << 20u) : 0u) |
                                                    (cpy_state ? (1u << 21u) : 0u) |
                                                    (ng_gmul ? (1u << 23u) : 0u);
                                wpc.state_nb1     = state_nb1;
                                wpc.dst_state_nb1 = dst_state_nb1;
                                wpc.n_chunks      = wy_n_chunks;

                                agx_exec_item it{};
                                it.kind          = ITEM_GDN_WY;
                                it.gx            = wy_n_chunks;
                                it.gy            = H;
                                it.gz            = n_seqs;
                                it.nodes_covered = (uint32_t) fn + (e_gr_st >= 0 ? 1u : 0u) + (fuse_gb ? 4u : 0u);
                                for (int k = 0; k < n_ins; ++k) it.add_read(all_ins[k]);
                                for (int k = 0; k < n_outs; ++k) it.add_write(outs[k]);
                                const agx_va_range ws_r = { wpc.ws_va, wpc.ws_va + (uint64_t) wy_ws_need };
                                it.add_read(ws_r);
                                it.add_write(ws_r);
                                it.set_push(wpc);
                                commit_single_item(anc, fset, fn, it);
                                if (ng_gmul && ng_mm) {
                                    agx_exec_item mit{};
                                    mit.kind          = ITEM_GEMM_REDIRECT;
                                    mit.node          = ng_mm;
                                    mit.va0           = 0ull;
                                    mit.va1           = ng_redir.beg;
                                    mit.nodes_covered = 1u;
                                    mit.add_read(tensor_va_range(ng_mm->src[0]));
                                    mit.add_read(ng_redir);
                                    mit.add_write(tensor_va_range(ng_mm));
                                    const uint32_t mi = (uint32_t) st->items.size();
                                    st->items.push_back(mit);
                                    anchors[(size_t) e_ng_mm]  = { mi, 1u };
                                    consumed[(size_t) e_ng_mm] = 1u;
                                    g_redir++;
                                }
                                if (cpy_state || e_gr_st >= 0) g_gdn_ip++;
                                if (fuse_gb) g_gdn_gb++;
                                if (ng_gmul) g_gdn_ng++;
                                g_gdn_wy++;
                                continue;
                            }

                            gdn_s128_push pc{};
                            pc.q_va          = agx_tensor_gpu_va(sq);
                            pc.k_va          = agx_tensor_gpu_va(sk);
                            pc.v_va          = agx_tensor_gpu_va(sv);
                            pc.g_va          = agx_tensor_gpu_va(alpha_raw);
                            pc.beta_va       = agx_tensor_gpu_va(beta_raw);
                            pc.state_va      = agx_tensor_gpu_va(state_act);
                            pc.dst_va        = ng_gmul ? (ng_mm ? ng_redir.beg : agx_tensor_gpu_va(ng_gmul)) : node_va;
                            pc.dst_state_va  = cpy_state ? agx_tensor_gpu_va(cpy_state) : 0ull;
                            pc.dt_va         = dt_t ? agx_tensor_gpu_va(dt_t) : 0ull;
                            pc.a_va          = a_t ? agx_tensor_gpu_va(a_t) : 0ull;
                            pc.scopy_va      = scopy_t ? agx_tensor_gpu_va(scopy_t) : 0ull;
                            pc.dst_pgb_va    = store_pgb ? agx_tensor_gpu_va(cpy_g) : 0ull;
                            pc.norm_w_va     = ng_w ? agx_tensor_gpu_va(ng_w) : 0ull;
                            pc.z_va          = ng_z ? agx_tensor_gpu_va(ng_z) : 0ull;
                            pc.pk_va         = spk_act  ? agx_tensor_gpu_va(spk_act)  : 0ull;
                            pc.pv_va         = spv_act  ? agx_tensor_gpu_va(spv_act)  : 0ull;
                            pc.pgb_va        = spgb_act ? agx_tensor_gpu_va(spgb_act) : 0ull;
                            pc.nrep_va       = snr      ? agx_tensor_gpu_va(snr)      : 0ull;
                            pc.dst_pv_va     = store_pv ? agx_tensor_gpu_va(cpy_v)    : 0ull;
                            pc.H_nseqs       = (H & 0xFFFFu) | ((n_seqs & 0xFFFFu) << 16u);
                            pc.n_tokens      = n_tokens;
                            pc.s_off         = s_off;
                            pc.sq1           = (uint32_t) (sq->nb[1] / 16u);
                            pc.sq2           = (uint32_t) (sq->nb[2] / 16u);
                            pc.sq3           = (uint32_t) (sq->nb[3] / 16u);
                            pc.sk1           = (uint32_t) (sk->nb[1] / 16u);
                            pc.sk2           = (uint32_t) (sk->nb[2] / 16u);
                            pc.sk3           = (uint32_t) (sk->nb[3] / 16u);
                            pc.sv1           = (uint32_t) (sv->nb[1] / 16u);
                            pc.sv2           = (uint32_t) (sv->nb[2] / 16u);
                            pc.sv3           = (uint32_t) (sv->nb[3] / 16u);
                            pc.sb1           = gb_sb1;
                            pc.sb2           = gb_sb2;
                            pc.sb3           = gb_sb3;
                            if (ng_z) {
                                pc.sz1       = (uint32_t) (ng_z->nb[1] / 16u);
                                pc.sz2       = (uint32_t) (ng_z->nb[2] / 16u);
                                pc.sz3       = (uint32_t) (ng_z->nb[3] / 16u);
                            }
                            pc.neq1_rq3      = ((uint32_t) sq->ne[1] & 0xFFFFu) |
                                               (((uint32_t) (sv->ne[3] / sq->ne[3]) & 0xFFFFu) << 16u);
                            pc.scale         = 1.0f / std::sqrt(128.0f);
                            pc.norm_eps      = ng_eps;
                            pc.flags_pack    = ((n_pend & 0xFFu) << 8u) |
                                               (keep_f ? (1u << 16u) : 0u) |
                                               (replay_f ? (1u << 18u) : 0u) |
                                               (fuse_gb ? (1u << 19u) : 0u) |
                                               (scopy_t ? (1u << 20u) : 0u) |
                                               (cpy_state ? (1u << 21u) : 0u) |
                                               (store_pgb ? (1u << 22u) : 0u) |
                                               (ng_gmul ? (1u << 23u) : 0u) |
                                               (read_p_scopy ? (1u << 24u) : 0u) |
                                               (store_pv ? (1u << 25u) : 0u);
                            pc.state_nb1     = state_nb1 >> 2u;
                            pc.dst_state_nb1 = dst_state_nb1 >> 2u;

                            agx_exec_item it{};
                            it.kind          = ITEM_GDN_S128;
                            it.gx            = H;
                            it.gy            = n_seqs;
                            it.gz            = 1u;
                            it.nodes_covered = (uint32_t) fn + (e_gr_st >= 0 ? 1u : 0u) + (read_p_scopy ? 3u : 0u) + (fuse_gb ? 4u : 0u);
                            for (int k = 0; k < n_ins; ++k) it.add_read(all_ins[k]);
                            for (int k = 0; k < n_outs; ++k) it.add_write(outs[k]);
                            it.set_push(pc);
                            commit_single_item(anc, fset, fn, it);
                            if (ng_gmul && ng_mm) {
                                agx_exec_item mit{};
                                mit.kind          = ITEM_GEMM_REDIRECT;
                                mit.node          = ng_mm;
                                mit.va0           = 0ull;
                                mit.va1           = ng_redir.beg;
                                mit.nodes_covered = 1u;
                                mit.add_read(tensor_va_range(ng_mm->src[0]));
                                mit.add_read(ng_redir);
                                mit.add_write(tensor_va_range(ng_mm));
                                const int32_t mfset[1] = { e_ng_mm };
                                commit_single_item(e_ng_mm, mfset, 1, mit);
                                g_redir++;
                            }
                            if (cpy_state || e_gr_st >= 0) g_gdn_ip++;
                            if (fuse_gb) g_gdn_gb++;
                            if (ng_gmul) g_gdn_ng++;
                            continue;
                        }

                        gated_delta_net_push pc{};
                        pc.q_va          = agx_tensor_gpu_va(sq);
                        pc.k_va          = agx_tensor_gpu_va(sk);
                        pc.v_va          = agx_tensor_gpu_va(sv);
                        pc.g_va          = agx_tensor_gpu_va(alpha_raw);
                        pc.beta_va       = agx_tensor_gpu_va(beta_raw);
                        pc.state_va      = agx_tensor_gpu_va(state_act);
                        pc.dst_va        = node_va;
                        pc.dst_state_va  = cpy_state ? agx_tensor_gpu_va(cpy_state) : 0ull;
                        pc.dt_va         = dt_t ? agx_tensor_gpu_va(dt_t) : 0ull;
                        pc.a_va          = a_t ? agx_tensor_gpu_va(a_t) : 0ull;
                        pc.scopy_va      = scopy_t ? agx_tensor_gpu_va(scopy_t) : 0ull;
                        pc.dst_pgb_va    = store_pgb ? agx_tensor_gpu_va(cpy_g) : 0ull;
                        pc.pk_va         = spk  ? agx_tensor_gpu_va(spk)  : 0ull;
                        pc.pv_va         = spv  ? agx_tensor_gpu_va(spv)  : 0ull;
                        pc.pgb_va        = spgb ? agx_tensor_gpu_va(spgb) : 0ull;
                        pc.nrep_va       = snr  ? agx_tensor_gpu_va(snr)  : 0ull;
                        pc.S_v           = S_v;
                        pc.H             = H;
                        pc.n_tokens      = n_tokens;
                        pc.n_seqs        = n_seqs;
                        pc.s_off         = s_off;
                        pc.sq1           = (uint32_t) (sq->nb[1] / 4u);
                        pc.sq2           = (uint32_t) (sq->nb[2] / 4u);
                        pc.sq3           = (uint32_t) (sq->nb[3] / 4u);
                        pc.sk1           = (uint32_t) (sk->nb[1] / 4u);
                        pc.sk2           = (uint32_t) (sk->nb[2] / 4u);
                        pc.sk3           = (uint32_t) (sk->nb[3] / 4u);
                        pc.sv1           = (uint32_t) (sv->nb[1] / 4u);
                        pc.sv2           = (uint32_t) (sv->nb[2] / 4u);
                        pc.sv3           = (uint32_t) (sv->nb[3] / 4u);
                        pc.sb1           = gb_sb1;
                        pc.sb2           = gb_sb2;
                        pc.sb3           = gb_sb3;
                        pc.neq1          = (uint32_t) sq->ne[1];
                        pc.rq3           = (uint32_t) (sv->ne[3] / sq->ne[3]);
                        pc.scale         = 1.0f / std::sqrt((float) S_v);
                        pc.flags_pack    = (K_val & 0xFFu) | ((n_pend & 0xFFu) << 8u) |
                                           (keep_f ? (1u << 16u) : 0u) |
                                           (replay_f ? (1u << 18u) : 0u) |
                                           (fuse_gb ? (1u << 19u) : 0u) |
                                           (scopy_t ? (1u << 20u) : 0u) |
                                           (cpy_state ? (1u << 21u) : 0u) |
                                           (store_pgb ? (1u << 22u) : 0u);
                        if (replay_f) {
                            pc.spk1 = (uint32_t) (spk->nb[1]  / 4u);
                            pc.spk2 = (uint32_t) (spk->nb[2]  / 4u);
                            pc.spk3 = (uint32_t) (spk->nb[3]  / 4u);
                            pc.spv1 = (uint32_t) (spv->nb[1]  / 4u);
                            pc.spv2 = (uint32_t) (spv->nb[2]  / 4u);
                            pc.spv3 = (uint32_t) (spv->nb[3]  / 4u);
                            pc.spg1 = (uint32_t) (spgb->nb[1] / 4u);
                            pc.spg2 = (uint32_t) (spgb->nb[2] / 4u);
                            pc.spg3 = (uint32_t) (spgb->nb[3] / 4u);
                        }
                        pc.state_nb1     = state_nb1;
                        pc.dst_state_nb1 = dst_state_nb1;

                        agx_exec_item it{};
                        it.kind          = ITEM_GATED_DELTA_NET;
                        it.gx            = H;
                        it.gy            = n_seqs;
                        it.gz            = S_v / 4u;
                        it.nodes_covered = (uint32_t) fn + (e_gr_st >= 0 ? 1u : 0u) + (fuse_gb ? 4u : 0u);
                        for (int k = 0; k < n_ins; ++k) it.add_read(all_ins[k]);
                        for (int k = 0; k < n_outs; ++k) it.add_write(outs[k]);
                        it.set_push(pc);
                        commit_single_item(anc, fset, fn, it);
                        if (cpy_state || e_gr_st >= 0) g_gdn_ip++;
                        if (fuse_gb) g_gdn_gb++;
                        continue;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 18 (Qwen4 QSA): Absorb constant `FILL` weights into `LIGHTNING_INDEXER` (-10 dispatches)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_LIGHTNING_INDEXER && node->src[2] &&
            node->src[2]->op == GGML_OP_FILL && node->src[2]->type == GGML_TYPE_F32 &&
            st->use_map.get(node->src[2]) == 1u && (node->src[2]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const int32_t e_fill = st->exec_idx_map.get(node->src[2]);
            if (e_fill >= 0 && can_absorb_prev_set(&e_fill, 1, e, nullptr, 0)) {
                anchors[(size_t) e_fill].cnt = 0u;
                consumed[(size_t) e_fill]    = 1u;

                const auto * q = node->src[0];
                const auto * k = node->src[1];
                const auto * m = node->src[3];
                float w_const = 0.0f;
                std::memcpy(&w_const, node->src[2]->op_params, sizeof(float));

                lightning_indexer_push pc{};
                pc.q_va     = agx_tensor_gpu_va(q);
                pc.k_va     = agx_tensor_gpu_va(k);
                pc.w_va     = 0ull;
                pc.m_va     = agx_tensor_gpu_va(m);
                pc.d_va     = agx_tensor_gpu_va(node);
                pc.n_kv     = (uint32_t) k->ne[2];
                pc.n_heads  = (uint32_t) q->ne[1];
                pc.n_tokens = (uint32_t) q->ne[2];
                pc.n_masks  = (uint32_t) m->ne[3];
                pc.q_nb1    = (uint32_t) (q->nb[1] / 4u);
                pc.q_nb2    = (uint32_t) (q->nb[2] / 4u);
                pc.q_nb3    = (uint32_t) (q->nb[3] / 4u);
                pc.k_nb2    = (uint32_t) k->nb[2];
                pc.k_nb3    = (uint32_t) k->nb[3];
                pc.m_nb1    = (uint32_t) (m->nb[1] / 2u);
                pc.m_nb3    = (uint32_t) (m->nb[3] / 2u);
                pc.d_nb1    = (uint32_t) (node->nb[1] / 4u);
                pc.d_nb3    = (uint32_t) (node->nb[3] / 4u);
                pc.k_type   = (k->type == GGML_TYPE_F32)  ? 0u :
                              (k->type == GGML_TYPE_F16)  ? 1u :
                              (k->type == GGML_TYPE_BF16) ? 2u : 3u;
                pc.w_const  = w_const;

                const bool use_li_mma = (w5_mask & 2u) != 0u && pc.n_tokens >= 16u;
                int32_t fset[1] = { (int32_t) e };
                agx_exec_item it{};
                it.kind          = ITEM_LIGHTNING_INDEXER;
                it.gx            = use_li_mma ? ((pc.n_kv + 31u) / 32u)     : ((pc.n_kv + 63u) / 64u);
                it.gy            = use_li_mma ? ((pc.n_tokens + 15u) / 16u) : ((pc.n_tokens + 7u) / 8u);
                it.gz            = (uint32_t) q->ne[3];
                it.u0            = use_li_mma ? 1u : 0u;
                it.nodes_covered = 2u;
                it.add_read(tensor_va_range(q));
                it.add_read(tensor_va_range(k));
                it.add_read(tensor_va_range(m));
                it.add_write(tensor_va_range(node));
                it.set_push(pc);
                commit_single_item((int32_t) e, fset, 1, it);
                g_qsa_f++;
                if (use_li_mma) g_li_mma++;
                continue;
            }
        }

        // --------------------------------------------------------------------
        // Fusion 19 (Qwen4 QSA): Absorb `FILL(0.0)` keep mask into `TOP_K_MASK` (-10 dispatches)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_TOP_K_MASK && node->src[0] &&
            node->src[0]->op == GGML_OP_FILL &&
            st->use_map.get(node->src[0]) == 1u && (node->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            float fval = 1.0f;
            std::memcpy(&fval, node->src[0]->op_params, sizeof(float));
            const int32_t e_fill = st->exec_idx_map.get(node->src[0]);
            if (fval == 0.0f && e_fill >= 0 && can_absorb_prev_set(&e_fill, 1, e, nullptr, 0)) {
                anchors[(size_t) e_fill].cnt = 0u;
                consumed[(size_t) e_fill]    = 1u;

                const auto * m = node->src[0];
                const auto * k = node->src[1];
                const auto * s = node->src[2];
                const auto * b = node->src[3];
                const auto * ex = node->src[4];

                // Wave 5 (W5-3): Zero-Mask Index-Direct QSA (`k_qsa_index_select` -> `fa_d256_sparse_mma.comp`)
                // Replaces O(M * N_kv) dense F16 mask (up to 2.68 GB/chunk!) with compact [k_sel, M] U16/I32 indices!
                if ((w5_mask & 4u) != 0u && node->ne[2] == 1 && node->ne[3] == 1 &&
                    st->use_map.get(node) == 1u && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const uint32_t n_kv_u   = (uint32_t) m->ne[0];
                    const uint32_t n_top_u  = (uint32_t) k->ne[0];
                    const uint32_t n_pick_u = (uint32_t) (b ? b->ne[1] : (s ? s->ne[0] : m->ne[0]));
                    const uint32_t n_blk_u  = b  ? (uint32_t) b->ne[0]  : 0u;
                    const uint32_t n_ext_u  = ex ? (uint32_t) ex->ne[0] : 0u;
                    const uint32_t k_sel_u  = n_top_u * std::max<uint32_t>(n_blk_u, 1u) + n_ext_u;
                    const uint32_t n_rows_u = (uint32_t) node->ne[1];
                    bool fa_sp_consumer = false;
                    const size_t fa_lim = std::min(n_exec, e + 64u);
                    for (size_t j = e + 1u; j < fa_lim; ++j) {
                        if (consumed[j]) continue;
                        const struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                        if (cand->op == GGML_OP_FLASH_ATTN_EXT && cand->src[0] && cand->src[1] && cand->src[2] &&
                            cand->src[3] && strip_reshape(cand->src[3]) == node &&
                            !cand->src[5] && !ggml_flash_attn_ext_has_banded_rel_bias(cand) &&
                            cand->src[0]->ne[0] == 256 &&
                            cand->src[1]->ne[2] > 0 && (cand->src[0]->ne[2] % cand->src[1]->ne[2]) == 0 &&
                            ((cand->src[0]->ne[2] / cand->src[1]->ne[2]) % 8) == 0 &&
                            agx_kv_hybrid_supports_ggml_flash_attn(cand)) {
                            fa_sp_consumer = true;
                            break;
                        }
                    }
                    if (fa_sp_consumer && k_sel_u > 0u && n_rows_u > 0u) {
                        const uint32_t out_u16  = (n_kv_u <= 65534u) ? 1u : 0u;
                        const uint32_t d_nb1    = (k_sel_u + 7u) & ~7u;
                        const size_t   need_B   = (size_t) n_rows_u * (size_t) d_nb1 * (out_u16 ? 2u : 4u);
                        const size_t   cap_need = agx_align_up(need_B, AGX_PAGE_SIZE);
                        if (!st->qsa_idx_bo || st->qsa_idx_cap_B < cap_need) {
                            if (qsa_idx_map.empty()) {
                                agx_wait_and_free_bo(ctx, st->qsa_idx_bo);
                                const uint32_t qflags = (cap_need <= 32u * 1024u * 1024u)
                                    ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK) : AGX_BO_WRITEBACK;
                                st->qsa_idx_bo = agx_bo_alloc(ctx->drm, cap_need, qflags, "ge-qsa-idx");
                                st->qsa_idx_cap_B = st->qsa_idx_bo ? cap_need : 0u;
                            }
                        }
                        if (st->qsa_idx_bo && st->qsa_idx_cap_B >= cap_need) {
                            qsa_index_select_push spc{};
                            spc.k_va      = agx_tensor_gpu_va(k);
                            spc.s_va      = s  ? agx_tensor_gpu_va(s)  : 0ull;
                            spc.b_va      = b  ? agx_tensor_gpu_va(b)  : 0ull;
                            spc.e_va      = ex ? agx_tensor_gpu_va(ex) : 0ull;
                            spc.d_va      = st->qsa_idx_bo->gpu_va;
                            spc.n_kv      = n_kv_u;
                            spc.n_top     = n_top_u;
                            spc.n_pick    = n_pick_u;
                            spc.n_blk     = n_blk_u;
                            spc.n_extra   = n_ext_u;
                            spc.k_sel     = k_sel_u;
                            spc.n_rows    = n_rows_u;
                            spc.has_score = s ? 1u : 0u;
                            spc.out_u16   = out_u16;
                            spc.d_nb1     = d_nb1;

                            int32_t fset[1] = { (int32_t) e };
                            agx_exec_item it{};
                            it.kind              = ITEM_QSA_INDEX_SELECT;
                            it.gx                = (k_sel_u + 255u) / 256u;
                            it.gy                = n_rows_u;
                            it.gz                = 1u;
                            it.nodes_covered     = 2u;
                            it.uses_attn_scratch = true;
                            it.add_read(tensor_va_range(k));
                            if (s)  it.add_read(tensor_va_range(s));
                            if (b)  it.add_read(tensor_va_range(b));
                            if (ex) it.add_read(tensor_va_range(ex));
                            it.add_write(agx_va_range{ spc.d_va, spc.d_va + (uint64_t) need_B });
                            it.set_push(spc);
                            commit_single_item((int32_t) e, fset, 1, it);
                            qsa_idx_map.push_back({ node, spc.d_va, need_B, k_sel_u, d_nb1, out_u16 });
                            g_qsa_f++;
                            g_qsa_sel++;
                            continue;
                        }
                    }
                }

                const size_t esz = ggml_type_size(node->type);

                top_k_mask_push pc{};
                pc.m_va      = 0ull;
                pc.k_va      = agx_tensor_gpu_va(k);
                pc.s_va      = s  ? agx_tensor_gpu_va(s)  : 0ull;
                pc.b_va      = b  ? agx_tensor_gpu_va(b)  : 0ull;
                pc.e_va      = ex ? agx_tensor_gpu_va(ex) : 0ull;
                pc.d_va      = agx_tensor_gpu_va(node);
                pc.n_kv      = (uint32_t) m->ne[0];
                pc.n_top     = (uint32_t) k->ne[0];
                pc.n_pick    = (uint32_t) (b ? b->ne[1] : (s ? s->ne[0] : m->ne[0]));
                pc.n_blk     = b  ? (uint32_t) b->ne[0]  : 0u;
                pc.n_extra   = ex ? (uint32_t) ex->ne[0] : 0u;
                pc.has_score = s  ? 1u : 0u;
                pc.dst_f16   = (node->type == GGML_TYPE_F16) ? 1u : 0u;
                pc.ne1       = (uint32_t) node->ne[1];
                pc.ne2       = (uint32_t) node->ne[2];
                pc.m1        = (uint32_t) m->ne[1];
                pc.m2        = (uint32_t) m->ne[2];
                pc.m3        = (uint32_t) m->ne[3];
                pc.nbd1      = (uint32_t) (node->nb[1] / esz);
                pc.nbd2      = (uint32_t) (node->nb[2] / esz);
                pc.nbd3      = (uint32_t) (node->nb[3] / esz);

                int32_t fset[1] = { (int32_t) e };
                agx_exec_item it{};
                it.kind          = ITEM_TOP_K_MASK;
                it.gx            = (uint32_t) node->ne[1];
                it.gy            = (uint32_t) node->ne[2];
                it.gz            = (uint32_t) node->ne[3];
                it.nodes_covered = 2u;
                it.add_read(tensor_va_range(k));
                if (s)  it.add_read(tensor_va_range(s));
                if (b)  it.add_read(tensor_va_range(b));
                if (ex) it.add_read(tensor_va_range(ex));
                it.add_write(tensor_va_range(node));
                it.set_push(pc);
                commit_single_item((int32_t) e, fset, 1, it);
                g_qsa_f++;
                continue;
            }
        }

        // --------------------------------------------------------------------
        // Fusion 20 (Qwen4 QSA K-Pool): `CONT(slice0) + (kpool-1)*ADD + SCALE(1/kpool) + RMS_NORM + MUL(w)` -> 1 dispatch!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_CONT && node->type == GGML_TYPE_F32 &&
            node->ne[2] == 1 && node->ne[3] == 1 && ggml_is_contiguous(node) &&
            node->src[0] && node->src[0]->op == GGML_OP_VIEW && node->src[0]->view_offs == 0 &&
            node->src[0]->view_src && node->src[0]->view_src->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(node->src[0]->view_src) &&
            node->src[0]->ne[0] == node->ne[0] && node->src[0]->ne[1] == node->ne[1] &&
            node->src[0]->nb[0] == sizeof(float)) {
            const struct ggml_tensor * base_rows = node->src[0]->view_src;
            const int64_t D     = node->ne[0];
            const int64_t n_new = node->ne[1];
            const size_t  slice_B = (size_t) D * sizeof(float);
            const size_t  row_B   = node->src[0]->nb[1];
            if (D > 0 && n_new > 0 && row_B >= 2u * slice_B && (row_B % slice_B) == 0u) {
                const int64_t kpool = (int64_t) (row_B / slice_B);
                if (kpool >= 2 && kpool <= 16 && ggml_nelements(base_rows) == D * kpool * n_new) {
                    int32_t fset[20];
                    int fn = 0;
                    fset[fn++] = (int32_t) e;
                    struct ggml_tensor * cur_acc = node;
                    bool adds_ok = true;
                    for (int64_t k = 1; k < kpool && adds_ok; ++k) {
                        struct ggml_tensor * add_k = next_single_use_compute(cur_acc, false);
                        if (!add_k || add_k->op != GGML_OP_ADD || add_k->type != GGML_TYPE_F32) {
                            adds_ok = false; break;
                        }
                        const struct ggml_tensor * sl_k =
                            (add_k->src[0] == cur_acc) ? add_k->src[1] :
                            ((add_k->src[1] == cur_acc) ? add_k->src[0] : nullptr);
                        if (!sl_k || sl_k->op != GGML_OP_VIEW || sl_k->view_src != base_rows ||
                            sl_k->view_offs != (size_t) k * slice_B ||
                            sl_k->ne[0] != D || sl_k->ne[1] != n_new || sl_k->nb[1] != row_B) {
                            adds_ok = false; break;
                        }
                        fset[fn++] = st->exec_idx_map.get(add_k);
                        cur_acc = add_k;
                    }
                    struct ggml_tensor * sc_n  = adds_ok ? next_single_use_compute(cur_acc, false) : nullptr;
                    struct ggml_tensor * rms_n = (sc_n && sc_n->op == GGML_OP_SCALE) ? next_single_use_compute(sc_n, false) : nullptr;
                    struct ggml_tensor * mul_n = (rms_n && rms_n->op == GGML_OP_RMS_NORM) ? next_single_use_compute(rms_n, false) : nullptr;
                    if (mul_n && mul_n->op == GGML_OP_MUL && mul_n->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(mul_n) && mul_n->ne[0] == D && mul_n->ne[1] == n_new &&
                        mul_n->ne[2] == 1 && mul_n->ne[3] == 1) {
                        const struct ggml_tensor * w =
                            chain_uses_exact(mul_n->src[0], rms_n) ? mul_n->src[1] :
                            (chain_uses_exact(mul_n->src[1], rms_n) ? mul_n->src[0] : nullptr);
                        float sc_v = 0.0f, bi_v = 0.0f;
                        read_scale_params(sc_n, &sc_v, &bi_v);
                        if (w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                            w->ne[0] == D && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                            bi_v == 0.0f && va_disjoint(base_rows, mul_n) && va_disjoint(w, mul_n)) {
                            fset[fn++] = st->exec_idx_map.get(sc_n);
                            fset[fn++] = st->exec_idx_map.get(rms_n);
                            const int32_t e_mul = st->exec_idx_map.get(mul_n);
                            fset[fn++] = e_mul;
                            agx_va_range all_ins[2] = { tensor_va_range(base_rows), tensor_va_range(w) };
                            int32_t all_prods[2]    = { tensor_prod_idx(base_rows), tensor_prod_idx(w) };
                            agx_va_range outs[1]    = { tensor_va_range(mul_n) };
                            int32_t outs_ex[1]      = { e_mul };
                            const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, 2,
                                                                 all_ins, 2, outs, outs_ex, 1);
                            if (anc >= 0) {
                                row_reduce_push pc{};
                                pc.a_va    = agx_tensor_gpu_va(base_rows);
                                pc.d_va    = agx_tensor_gpu_va(mul_n);
                                pc.w_va    = agx_tensor_gpu_va(w);
                                pc.ne0     = (uint32_t) D;
                                pc.ne1     = (uint32_t) n_new;
                                pc.ne2     = (uint32_t) kpool;
                                pc.ne3     = 1u;
                                pc.op_kind = 8u;
                                std::memcpy(&pc.eps, rms_n->op_params, sizeof(float));
                                pc.scale   = sc_v;

                                agx_exec_item it{};
                                it.kind          = ITEM_ROW_REDUCE;
                                it.gx            = (uint32_t) n_new;
                                it.gy            = 1u;
                                it.gz            = 1u;
                                it.nodes_covered = (uint32_t) fn;
                                it.add_read(all_ins[0]);
                                it.add_read(all_ins[1]);
                                it.add_write(outs[0]);
                                it.set_push(pc);
                                commit_single_item(anc, fset, fn, it);
                                g_qsa_f++;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 10A (Wave 3 NEW): Full Static/Dynamic ShortConv + History Concat + State Store + Res + Scale [+ Post-Add]
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 0 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node->ne[3] == 1 &&
            node->src[0] && node->src[1] && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == sizeof(float) && node->src[0]->ne[0] >= 1 && node->src[0]->ne[0] <= 8 &&
            node->src[1]->op == GGML_OP_TRANSPOSE && node->src[1]->src[0]) {
            const struct ggml_tensor * past   = node->src[0];
            const struct ggml_tensor * cur_3d = node->src[1]->src[0];
            const struct ggml_tensor * cur    = strip_reshape(cur_3d);
            const int64_t n_hist = past->ne[0];
            const int64_t n_conv = n_hist + 1;
            const int64_t n_ch   = past->ne[1];
            const int64_t n_s    = past->ne[2];
            const int64_t n_t    = node->ne[0] - n_hist;

            if (cur && cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
                n_t > 0 && n_ch > 0 && n_s > 0 &&
                cur_3d->ne[0] == n_ch && cur_3d->ne[1] == n_t && cur_3d->ne[2] == n_s && cur_3d->ne[3] == 1 &&
                ggml_nelements(cur) == n_ch * n_t * n_s &&
                (past->nb[1] & 3u) == 0 && (past->nb[2] & 3u) == 0) {
                struct ggml_tensor * cpy_n     = nullptr;
                struct ggml_tensor * cell_sr_n = nullptr;
                int64_t              cell_sr_kw = 0;
                int32_t              rb_aux[3] = { -1, -1, -1 };
                int                  n_rb_aux  = 0;
                struct ggml_tensor * ssm_n     = nullptr;
                const size_t w_end = std::min(n_exec, e + 256u);
                for (size_t j = e + 1u; j < w_end; ++j) {
                    if (consumed[j]) continue;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[j]];
                    if (!cpy_n && !cell_sr_n && cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_F32 &&
                        cand->src[0] && cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == node &&
                        cand->src[0]->view_offs == (size_t) n_t * sizeof(float) &&
                        cand->src[0]->ne[0] == n_hist && cand->src[0]->ne[1] == n_ch &&
                        cand->src[0]->ne[2] == n_s && cand->src[0]->ne[3] == 1 &&
                        cand->ne[0] == n_hist * n_ch && cand->ne[1] == n_s &&
                        cand->ne[2] == 1 && cand->ne[3] == 1 &&
                        cand->nb[0] == sizeof(float) && (cand->nb[1] & 3u) == 0 &&
                        st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                        (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        cpy_n = cand;
                    } else if (!cpy_n && !cell_sr_n &&
                               cand->op == GGML_OP_SET_ROWS && cand->type == GGML_TYPE_F32 &&
                               cand->src[0] && cand->src[1] &&
                               cand->src[0]->op == GGML_OP_VIEW && cand->src[0]->view_src == node &&
                               cand->ne[0] == n_hist && cand->ne[1] >= 1 &&
                               cand->ne[2] == n_ch && cand->ne[3] == n_s &&
                               cand->nb[0] == sizeof(float) && (cand->nb[1] & 3u) == 0 &&
                               cand->nb[2] == (size_t) n_hist * sizeof(float) && (cand->nb[3] & 3u) == 0 &&
                               st->use_map.get(cand->src[0]) == 1u && st->use_map.get(cand) == 0u &&
                               (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        const struct ggml_tensor * win = cand->src[0];
                        const struct ggml_tensor * ord = cand->src[1];
                        const int64_t K  = cand->ne[1];
                        const int64_t Kw = win->ne[1];
                        if (Kw >= 1 && Kw <= K && Kw <= n_t &&
                            win->ne[0] == n_hist && win->ne[2] == n_ch && win->ne[3] == n_s &&
                            win->nb[0] == sizeof(float) && win->nb[1] == sizeof(float) &&
                            win->nb[2] == node->nb[1] && win->nb[3] == node->nb[2] &&
                            win->view_offs == (size_t) (n_t - (Kw - 1)) * sizeof(float) &&
                            ord->type == GGML_TYPE_I32 && ord->ne[0] == Kw &&
                            ord->ne[1] == 1 && ord->ne[2] == 1 && ord->ne[3] == 1) {
                            const struct ggml_tensor * s_cast = (ord->op == GGML_OP_VIEW && ord->view_src) ? ord->view_src : ord;
                            const size_t ord_offs = (ord->op == GGML_OP_VIEW) ? ord->view_offs : 0u;
                            if (ord_offs == (size_t) (K - Kw) * sizeof(int32_t) &&
                                s_cast && s_cast->op == GGML_OP_CPY && s_cast->type == GGML_TYPE_I32 &&
                                s_cast->ne[0] == K && s_cast->ne[1] == 1 && s_cast->ne[2] == 1 && s_cast->ne[3] == 1 &&
                                s_cast->src[0] && s_cast->src[0]->op == GGML_OP_SCALE &&
                                s_cast->src[0]->ne[0] == K && s_cast->src[0]->src[0] &&
                                s_cast->src[0]->src[0]->op == GGML_OP_ARANGE &&
                                s_cast->src[0]->src[0]->ne[0] == K) {
                                const struct ggml_tensor * s_sc = s_cast->src[0];
                                const struct ggml_tensor * s_ar = s_sc->src[0];
                                float sc_v = 0.0f, bi_v = 0.0f, ar_start = -1.0f, ar_step = 0.0f;
                                read_scale_params(s_sc, &sc_v, &bi_v);
                                std::memcpy(&ar_start, s_ar->op_params, sizeof(float));
                                std::memcpy(&ar_step, (const char *) s_ar->op_params + 8, sizeof(float));
                                if (std::fabs(sc_v - (-1.0f)) < 1e-6f &&
                                    std::fabs(bi_v - (float) (K - 1)) < 1e-5f &&
                                    std::fabs(ar_start - 0.0f) < 1e-6f &&
                                    std::fabs(ar_step - 1.0f) < 1e-6f) {
                                    cell_sr_n  = cand;
                                    cell_sr_kw = Kw;
                                    const bool ord_single = (ord == s_cast) || (st->use_map.get(ord) == 1u);
                                    const int32_t e_ar   = st->exec_idx_map.get(s_ar);
                                    const int32_t e_sc   = st->exec_idx_map.get(s_sc);
                                    const int32_t e_cast = st->exec_idx_map.get(s_cast);
                                    if (ord_single &&
                                        st->use_map.get(s_cast) == 1u && (s_cast->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        st->use_map.get(s_sc)   == 1u && (s_sc->flags   & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        st->use_map.get(s_ar)   == 1u && (s_ar->flags   & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        e_ar > (int32_t) e && e_sc > (int32_t) e && e_cast > (int32_t) e &&
                                        !consumed[(size_t) e_ar] && !consumed[(size_t) e_sc] && !consumed[(size_t) e_cast]) {
                                        rb_aux[0] = e_ar;
                                        rb_aux[1] = e_sc;
                                        rb_aux[2] = e_cast;
                                        n_rb_aux  = 3;
                                    }
                                }
                            }
                        }
                    } else if (!ssm_n && cand->op == GGML_OP_SSM_CONV && cand->src[0] == node &&
                               cand->src[1] && cand->src[1]->ne[0] == n_conv && cand->src[1]->ne[1] == n_ch) {
                        ssm_n = cand;
                    }
                    if ((cpy_n || cell_sr_n) && ssm_n) break;
                }

                if (ssm_n) {
                    struct ggml_tensor * cell_n = cpy_n ? cpy_n : cell_sr_n;
                    int32_t fset[40];
                    int fn = 0;
                    fset[fn++] = (int32_t) e;
                    for (int ak = 0; ak < n_rb_aux; ++ak) fset[fn++] = rb_aux[ak];
                    if (cell_n) fset[fn++] = st->exec_idx_map.get(cell_n);
                    fset[fn++] = st->exec_idx_map.get(ssm_n);

                    const struct ggml_tensor * dyn_t = nullptr;
                    int64_t n_heads = 0;
                    struct ggml_tensor * cur_out = ssm_n;
                    bool dyn_ok = false;

                    if (struct ggml_tensor * first_add = next_single_use_compute(ssm_n, false)) {
                        if (first_add->op == GGML_OP_ADD &&
                            strip_reshape(first_add->src[0]) != cur && strip_reshape(first_add->src[1]) != cur) {
                            int32_t dyn_fset[32];
                            int dyn_fn = 0;
                            struct ggml_tensor * lag_out = ssm_n;
                            bool all_lags_ok = true;
                            for (int64_t lag = 0; lag < n_conv && all_lags_ok; ++lag) {
                                struct ggml_tensor * add_k = next_single_use_compute(lag_out, false);
                                if (!add_k || add_k->op != GGML_OP_ADD) { all_lags_ok = false; break; }
                                const struct ggml_tensor * other = (strip_reshape(add_k->src[0]) == lag_out)
                                    ? strip_reshape(add_k->src[1]) : strip_reshape(add_k->src[0]);
                                if (!other || other->op != GGML_OP_MUL || !chain_uses_exact(
                                        (strip_reshape(add_k->src[0]) == lag_out) ? add_k->src[1] : add_k->src[0], other)) {
                                    all_lags_ok = false; break;
                                }
                                const struct ggml_tensor * m0 = other->src[0];
                                const struct ggml_tensor * m1 = other->src[1];
                                const struct ggml_tensor * tap = nullptr;
                                const struct ggml_tensor * win_c = nullptr;
                                const struct ggml_tensor * win_leaf = nullptr;
                                if (m0 && m1) {
                                    const struct ggml_tensor * s0 = strip_reshape(m0);
                                    const struct ggml_tensor * s1 = strip_reshape(m1);
                                    if (s0 && s0->op == GGML_OP_CONT && m1->op == GGML_OP_VIEW) { win_c = s0; win_leaf = m0; tap = m1; }
                                    else if (s1 && s1->op == GGML_OP_CONT && m0->op == GGML_OP_VIEW) { win_c = s1; win_leaf = m1; tap = m0; }
                                }
                                if (!tap || !win_c || !chain_uses_exact(win_leaf, win_c) ||
                                    !win_c->src[0] || win_c->src[0]->op != GGML_OP_TRANSPOSE ||
                                    !win_c->src[0]->src[0] || win_c->src[0]->src[0]->op != GGML_OP_VIEW) {
                                    all_lags_ok = false; break;
                                }
                                const struct ggml_tensor * win_v = win_c->src[0]->src[0];
                                if (win_v->view_src != node ||
                                    win_v->view_offs != (size_t) (n_conv - 1 - lag) * node->nb[0] ||
                                    win_v->ne[0] != n_t || win_v->ne[1] != n_ch || win_v->ne[2] != n_s ||
                                    st->use_map.get(win_v) != 1u || st->use_map.get(win_c->src[0]) != 1u) {
                                    all_lags_ok = false; break;
                                }
                                // Note: ggml_view_impl short-circuits tap->view_src through RESHAPE_3D to the 2D dyn_root!
                                const struct ggml_tensor * dyn_root = strip_reshape(tap->view_src);
                                const int64_t tap_heads = tap->ne[1];
                                if (!dyn_root || dyn_root->type != GGML_TYPE_F32 ||
                                    !ggml_is_contiguous(dyn_root) ||
                                    tap->type != GGML_TYPE_F32 ||
                                    tap->ne[0] != 1 || tap_heads <= 0 ||
                                    tap->ne[2] != n_t * n_s || tap->ne[3] != 1 ||
                                    tap->nb[1] != (size_t) n_conv * sizeof(float) ||
                                    tap->nb[2] != (size_t) (n_conv * tap_heads) * sizeof(float) ||
                                    tap->view_offs != (size_t) lag * sizeof(float) ||
                                    ggml_nelements(dyn_root) != n_conv * tap_heads * n_t * n_s ||
                                    (n_ch % tap_heads) != 0) {
                                    all_lags_ok = false; break;
                                }
                                if (lag == 0) {
                                    dyn_t   = dyn_root;
                                    n_heads = tap_heads;
                                } else if (dyn_root != dyn_t || tap_heads != n_heads) {
                                    all_lags_ok = false; break;
                                }
                                dyn_fset[dyn_fn++] = st->exec_idx_map.get(win_c);
                                dyn_fset[dyn_fn++] = st->exec_idx_map.get(other);
                                dyn_fset[dyn_fn++] = st->exec_idx_map.get(add_k);
                                lag_out = add_k;
                            }
                            if (all_lags_ok && dyn_t) {
                                for (int k = 0; k < dyn_fn; ++k) fset[fn++] = dyn_fset[k];
                                cur_out = lag_out;
                                dyn_ok  = true;
                            }
                        }
                    }

                    const uint32_t expected_x_uses = 1u + (cell_n ? 1u : 0u) + (dyn_ok ? (uint32_t) n_conv : 0u);
                    if (st->use_map.get(node) == expected_x_uses) {
                        struct ggml_tensor * add_res = next_single_use_compute(cur_out, false);
                        struct ggml_tensor * sc_res  = add_res ? next_single_use_compute(add_res, false) : nullptr;
                        if (add_res && add_res->op == GGML_OP_ADD &&
                            sc_res  && sc_res->op  == GGML_OP_SCALE &&
                            ((strip_reshape(add_res->src[0]) == cur && strip_reshape(add_res->src[1]) == cur_out) ||
                             (strip_reshape(add_res->src[1]) == cur && strip_reshape(add_res->src[0]) == cur_out)) &&
                            ggml_is_contiguous(sc_res) && ggml_nelements(sc_res) == n_ch * n_t * n_s) {
                            fset[fn++] = st->exec_idx_map.get(add_res);
                            fset[fn++] = st->exec_idx_map.get(sc_res);

                            const struct ggml_tensor * w = ssm_n->src[1];

                            // Wave 8 High-ROI Fusion 1: Fuse [K_conv / V_conv + L2_CLIP / RMS_NORM + [tau] + [FWHT] + [SET_ROWS]]!
                            if (struct ggml_tensor * u0 = next_single_use_compute(sc_res, false)) {
                                    const struct ggml_tensor * clip_sc_t = nullptr;
                                    struct ggml_tensor *       norm_n    = nullptr;
                                    struct ggml_tensor *       tail_n    = nullptr;
                                    bool  is_l2_clip = false;
                                    float norm_param = 0.0f;
                                    bool  p_head_ok  = false;
                                    int32_t p_fset[48];
                                    int p_fn = 0;
                                    for (int k = 0; k < fn; ++k) p_fset[p_fn++] = fset[k];

                                    if (u0->op == GGML_OP_MUL && u0->type == GGML_TYPE_F32 &&
                                        u0->ne[0] > 0 && u0->ne[0] <= 128 && u0->ne[1] > 0 &&
                                        u0->ne[0] * u0->ne[1] == n_ch && u0->ne[2] == n_t * n_s && u0->ne[3] == 1) {
                                        struct ggml_tensor * l2n = next_single_use_compute(u0, false);
                                        struct ggml_tensor * scn = (l2n && l2n->op == GGML_OP_L2_NORM)
                                            ? next_single_use_compute(l2n, false) : nullptr;
                                        if (l2n && scn && scn->op == GGML_OP_SCALE) {
                                            float t0 = 0.0f, s0 = 0.0f, b0 = 0.0f;
                                            std::memcpy(&t0, l2n->op_params, sizeof(float));
                                            read_scale_params(scn, &s0, &b0);
                                            const struct ggml_tensor * a = u0->src[0];
                                            const struct ggml_tensor * b = u0->src[1];
                                            const int64_t Dp = u0->ne[0], Hp = u0->ne[1], Mp = u0->ne[2];
                                            if (b0 == 0.0f && t0 > 0.0f && std::fabs(t0 - s0) < 1e-6f && a && b &&
                                                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                                                ggml_is_contiguous(a) && ggml_is_contiguous(b)) {
                                                if (strip_reshape(a) == sc_res && a->ne[0] == Dp && a->ne[1] == Hp && a->ne[2] == Mp &&
                                                    b->ne[0] == Dp && b->ne[1] == Hp && b->ne[2] == 1 && b->ne[3] == 1) {
                                                    clip_sc_t = b;
                                                } else if (strip_reshape(b) == sc_res && b->ne[0] == Dp && b->ne[1] == Hp && b->ne[2] == Mp &&
                                                           a->ne[0] == Dp && a->ne[1] == Hp && a->ne[2] == 1 && a->ne[3] == 1) {
                                                    clip_sc_t = a;
                                                }
                                                if (clip_sc_t) {
                                                    norm_n = l2n; tail_n = scn;
                                                    is_l2_clip = true; norm_param = t0;
                                                    p_fset[p_fn++] = st->exec_idx_map.get(u0);
                                                    p_fset[p_fn++] = st->exec_idx_map.get(l2n);
                                                    p_fset[p_fn++] = st->exec_idx_map.get(scn);
                                                    p_head_ok = true;
                                                }
                                            }
                                        }
                                    } else if (u0->op == GGML_OP_L2_NORM &&
                                               u0->ne[0] > 0 && u0->ne[0] <= 128 && u0->ne[1] > 0 &&
                                               u0->ne[0] * u0->ne[1] == n_ch && u0->ne[2] == n_t * n_s && u0->ne[3] == 1 &&
                                               u0->src[0] && strip_reshape(u0->src[0]) == sc_res) {
                                        struct ggml_tensor * scn = next_single_use_compute(u0, false);
                                        if (scn && scn->op == GGML_OP_SCALE && ggml_is_contiguous(scn)) {
                                            float t0 = 0.0f, s0 = 0.0f, b0 = 0.0f;
                                            std::memcpy(&t0, u0->op_params, sizeof(float));
                                            read_scale_params(scn, &s0, &b0);
                                            if (b0 == 0.0f && t0 > 0.0f && std::fabs(t0 - s0) < 1e-6f) {
                                                norm_n = u0; tail_n = scn;
                                                is_l2_clip = true; norm_param = t0;
                                                p_fset[p_fn++] = st->exec_idx_map.get(u0);
                                                p_fset[p_fn++] = st->exec_idx_map.get(scn);
                                                p_head_ok = true;
                                            }
                                        }
                                    } else if (u0->op == GGML_OP_RMS_NORM &&
                                               u0->ne[0] > 0 && u0->ne[0] <= 128 && u0->ne[1] > 0 &&
                                               u0->ne[0] * u0->ne[1] == n_ch && u0->ne[2] == n_t * n_s && u0->ne[3] == 1 &&
                                               u0->src[0] && strip_reshape(u0->src[0]) == sc_res && ggml_is_contiguous(u0)) {
                                        norm_n = u0; tail_n = u0;
                                        is_l2_clip = false;
                                        std::memcpy(&norm_param, u0->op_params, sizeof(float));
                                        p_fset[p_fn++] = st->exec_idx_map.get(u0);
                                        p_head_ok = true;
                                    }

                                    if (p_head_ok) {
                                        const int64_t Dp = norm_n->ne[0];
                                        const int64_t Hp = norm_n->ne[1];
                                        const int64_t Mp = norm_n->ne[2];

                                        const struct ggml_tensor * tau_t = nullptr;
                                        if (struct ggml_tensor * ut = next_single_use_compute(tail_n, false)) {
                                            if (ut->op == GGML_OP_MUL && ut->type == GGML_TYPE_F32 && ggml_is_contiguous(ut) &&
                                                ut->ne[0] == Dp && ut->ne[1] == Hp && ut->ne[2] == Mp && ut->ne[3] == 1) {
                                                const struct ggml_tensor * other = nullptr;
                                                if (strip_reshape(ut->src[0]) == tail_n) other = ut->src[1];
                                                else if (strip_reshape(ut->src[1]) == tail_n) other = ut->src[0];
                                                if (other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                                                    other->ne[0] == 1 && other->ne[1] == 1 && other->ne[2] == Mp && other->ne[3] == 1 &&
                                                    agx_tensor_gpu_va(other) != 0) {
                                                    tau_t  = other;
                                                    tail_n = ut;
                                                    p_fset[p_fn++] = st->exec_idx_map.get(ut);
                                                }
                                            }
                                        }

                                        uint32_t fwht_flag = 0u;
                                        if (struct ggml_tensor * uf = next_single_use_compute(tail_n, false)) {
                                            if (uf->op == GGML_OP_MUL_MAT &&
                                                ggml_get_op_params_i32(uf, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                                                uf->src[1] && strip_reshape(uf->src[1]) == tail_n &&
                                                uf->type == GGML_TYPE_F32 && ggml_is_contiguous(uf) &&
                                                ggml_nelements(uf) == Dp * Hp * Mp) {
                                                const int64_t fd = uf->src[1]->ne[0];
                                                if ((fd == 128 && Dp == 128) || (fd == 64 && (Dp == 64 || Dp == 128))) {
                                                    fwht_flag = (fd == 128) ? 8u : 4u;
                                                    tail_n    = uf;
                                                    p_fset[p_fn++] = st->exec_idx_map.get(uf);
                                                }
                                            }
                                        }

                                        struct ggml_tensor * sr_n = nullptr;
                                        uint32_t store_mode = 0u;
                                        if (struct ggml_tensor * us = next_single_use_compute(tail_n, true)) {
                                            if (us->op == GGML_OP_SET_ROWS && us->src[0] && us->src[1] &&
                                                strip_reshape_fullview(us->src[0]) == tail_n &&
                                                us->src[0]->ne[0] == Dp * Hp && us->src[0]->ne[1] == Mp &&
                                                us->src[0]->ne[2] == 1 && us->src[0]->ne[3] == 1 &&
                                                us->src[1]->ne[0] == Mp && us->src[1]->ne[1] == 1 && us->src[1]->ne[2] == 1 &&
                                                us->ne[2] == 1 && us->ne[3] == 1 &&
                                                (us->src[1]->type == GGML_TYPE_I64 || us->src[1]->type == GGML_TYPE_I32)) {
                                                if (us->type == GGML_TYPE_F32) store_mode = 1u;
                                                else if (us->type == GGML_TYPE_F16) store_mode = 2u;
                                                else if (us->type == GGML_TYPE_Q8_0 && (Dp % 32) == 0) store_mode = 3u;
                                                if (store_mode != 0u) {
                                                    sr_n   = us;
                                                    tail_n = us;
                                                    p_fset[p_fn++] = st->exec_idx_map.get(us);
                                                }
                                            }
                                        }

                                        const struct ggml_tensor * ids_t = sr_n ? sr_n->src[1] : nullptr;
                                        const bool sp_dst_ok =
                                            agx_tensor_gpu_va(tail_n) != 0ull &&
                                            va_disjoint(past, tail_n) && va_disjoint(w, tail_n) &&
                                            va_disjoint(dyn_t, tail_n) && va_disjoint(cell_n, tail_n) &&
                                            va_disjoint(clip_sc_t, tail_n) && va_disjoint(tau_t, tail_n) &&
                                            va_disjoint(ids_t, tail_n) &&
                                            ((store_mode != 0u || n_t > 1) ? va_disjoint(cur, tail_n) : va_same_or_disjoint(cur, tail_n));
                                        const bool sp_cell_ok = (!cell_n) || (
                                            va_disjoint(cur, cell_n) && va_disjoint(w, cell_n) &&
                                            va_disjoint(dyn_t, cell_n) && va_disjoint(clip_sc_t, cell_n) &&
                                            va_disjoint(tau_t, cell_n) && va_disjoint(ids_t, cell_n) &&
                                            (n_t == 1 || va_disjoint(past, cell_n)));

                                        if (sp_dst_ok && sp_cell_ok) {
                                            agx_va_range sp_ins[7];
                                            int32_t      sp_prods[7];
                                            int n_sp_ins = 0;
                                            sp_ins[n_sp_ins] = tensor_va_range(past); sp_prods[n_sp_ins++] = tensor_prod_idx(past);
                                            sp_ins[n_sp_ins] = tensor_va_range(cur);  sp_prods[n_sp_ins++] = tensor_prod_idx(cur);
                                            sp_ins[n_sp_ins] = tensor_va_range(w);    sp_prods[n_sp_ins++] = tensor_prod_idx(w);
                                            if (dyn_t)     { sp_ins[n_sp_ins] = tensor_va_range(dyn_t);     sp_prods[n_sp_ins++] = tensor_prod_idx(dyn_t); }
                                            if (clip_sc_t) { sp_ins[n_sp_ins] = tensor_va_range(clip_sc_t); sp_prods[n_sp_ins++] = tensor_prod_idx(clip_sc_t); }
                                            if (tau_t)     { sp_ins[n_sp_ins] = tensor_va_range(tau_t);     sp_prods[n_sp_ins++] = tensor_prod_idx(tau_t); }
                                            if (ids_t)     { sp_ins[n_sp_ins] = tensor_va_range(ids_t);     sp_prods[n_sp_ins++] = tensor_prod_idx(ids_t); }

                                            agx_va_range sp_extra[5];
                                            int n_sp_extra = 0;
                                            sp_extra[n_sp_extra++] = tensor_va_range(w);
                                            if (dyn_t)     sp_extra[n_sp_extra++] = tensor_va_range(dyn_t);
                                            if (clip_sc_t) sp_extra[n_sp_extra++] = tensor_va_range(clip_sc_t);
                                            if (tau_t)     sp_extra[n_sp_extra++] = tensor_va_range(tau_t);
                                            if (ids_t)     sp_extra[n_sp_extra++] = tensor_va_range(ids_t);

                                            agx_va_range sp_outs[2];
                                            int32_t      sp_outs_ex[2];
                                            const struct ggml_tensor * sp_outs_t[2];
                                            int n_sp_outs = 0;
                                            sp_outs[n_sp_outs] = tensor_va_range(tail_n); sp_outs_t[n_sp_outs] = tail_n; sp_outs_ex[n_sp_outs++] = st->exec_idx_map.get(tail_n);
                                            if (cell_n) { sp_outs[n_sp_outs] = tensor_va_range(cell_n); sp_outs_t[n_sp_outs] = cell_n; sp_outs_ex[n_sp_outs++] = st->exec_idx_map.get(cell_n); }

                                            const int32_t sp_anc = find_safe_anchor(p_fset, p_fn, sp_ins, sp_prods, n_sp_ins,
                                                                                    sp_extra, n_sp_extra, sp_outs, sp_outs_ex, n_sp_outs,
                                                                                    false, st->exec_idx_map.get(sc_res), sp_outs_t);
                                            if (sp_anc < 0 && dyn_ok && print_stats) {
                                                static int s_dbg_cnt = 0;
                                                if (s_dbg_cnt < 2) {
                                                    s_dbg_cnt++;
                                                    std::fprintf(stderr,
                                                                 "[w44-sconv-dbg] e=%zu sc_res=%d cell=%d(nb1=%zu nb3=%zu) tail=%d n_t=%lld\n",
                                                                 e, st->exec_idx_map.get(sc_res),
                                                                 cell_n ? st->exec_idx_map.get(cell_n) : -1,
                                                                 cell_n ? cell_n->nb[1] : 0u, cell_n ? cell_n->nb[3] : 0u,
                                                                 st->exec_idx_map.get(tail_n), (long long) n_t);
                                                }
                                            }
                                            if (sp_anc >= 0) {
                                                sconv_prep_store_push spc{};
                                                spc.past_va       = agx_tensor_gpu_va(past);
                                                spc.cur_va        = agx_tensor_gpu_va(cur);
                                                spc.w_va          = agx_tensor_gpu_va(w);
                                                spc.dyn_va        = dyn_t     ? agx_tensor_gpu_va(dyn_t)     : 0ull;
                                                spc.cell_va       = cell_n    ? agx_tensor_gpu_va(cell_n)    : 0ull;
                                                spc.scale_va      = clip_sc_t ? agx_tensor_gpu_va(clip_sc_t) : 0ull;
                                                spc.tau_va        = tau_t     ? agx_tensor_gpu_va(tau_t)     : 0ull;
                                                spc.ids_va        = ids_t     ? agx_tensor_gpu_va(ids_t)     : 0ull;
                                                spc.dst_va        = agx_tensor_gpu_va(tail_n);
                                                spc.past_nb1      = (uint32_t) (past->nb[1] / 4u);
                                                spc.past_nb2      = (uint32_t) (past->nb[2] / 4u);
                                                spc.w_nb1         = (uint32_t) (w->nb[1] / 4u);
                                                spc.cell_nb1      = cpy_n ? (uint32_t) (cpy_n->nb[1] / 4u)
                                                                          : (cell_sr_n ? (uint32_t) (cell_sr_n->nb[3] / 4u) : 0u);
                                                spc.n_conv        = (uint32_t) n_conv;
                                                spc.head_dim      = (uint32_t) Dp;
                                                spc.n_head        = (uint32_t) Hp;
                                                spc.n_t           = (uint32_t) n_t;
                                                spc.n_s           = (uint32_t) n_s;
                                                spc.dyn_heads     = (uint32_t) (dyn_ok ? n_heads : Hp);
                                                spc.flags         = (is_l2_clip ? 1u : 2u) | fwht_flag;
                                                spc.store_mode    = store_mode;
                                                spc.ids_is_i64    = (ids_t && ids_t->type == GGML_TYPE_I64) ? 1u : 0u;
                                                spc.i_nb0         = ids_t ? (uint32_t) ids_t->nb[0] : 0u;
                                                spc.d_nb1         = sr_n  ? (uint32_t) sr_n->nb[1]  : 0u;
                                                read_scale_params(sc_res, &spc.res_scale, &spc.res_bias);
                                                spc.param         = norm_param;
                                                spc.cell_n_slots  = cpy_n ? 1u : (cell_sr_n ? (uint32_t) cell_sr_kw : 0u);
                                                spc.cell_slot_nb1 = cell_sr_n ? (uint32_t) (cell_sr_n->nb[1] / 4u) : 0u;

                                                agx_exec_item it{};
                                                it.kind          = ITEM_SCONV_PREP_STORE;
                                                it.gx            = (spc.n_head + 3u) / 4u;
                                                it.gy            = (uint32_t) Mp;
                                                it.gz            = 1u;
                                                it.nodes_covered = (uint32_t) p_fn;
                                                for (int r = 0; r < n_sp_ins; ++r)   it.add_read(sp_ins[r]);
                                                for (int ow = 0; ow < n_sp_outs; ++ow) it.add_write(sp_outs[ow]);
                                                it.set_push(spc);
                                                commit_single_item(sp_anc, p_fset, p_fn, it);
                                                st->stats.fused_full_sconv_hits++;
                                                st->stats.fused_prep_store_hits++;
                                                g_full_sconv++;
                                                g_prep_store++;
                                                g_sprep++;
                                                if (cell_sr_n)  { g_rs_rb++; }
                                                if (is_l2_clip) { st->stats.fused_l2_clip_hits++; g_l2_clip++; }
                                                if (fwht_flag)  { st->stats.fused_fwht_hits++; }
                                                continue;
                                            }
                                        }
                                    }
                            }

                            struct ggml_tensor * final_dst = sc_res;
                            const struct ggml_tensor * post_add_t = nullptr;
                            if (struct ggml_tensor * pa = next_single_use_compute(sc_res, false)) {
                                if (pa->op == GGML_OP_ADD && pa->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(pa) && ggml_are_same_shape(pa, sc_res)) {
                                    const struct ggml_tensor * other = (strip_reshape(pa->src[0]) == sc_res)
                                        ? pa->src[1] : pa->src[0];
                                    if (other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                                        ggml_are_same_shape(other, sc_res) &&
                                        va_same_or_disjoint(pa, other)) {
                                        post_add_t = other;
                                        final_dst  = pa;
                                        fset[fn++] = st->exec_idx_map.get(pa);
                                    }
                                }
                            }

                            const bool sconv_alias_dst =
                                !va_disjoint(past, final_dst) || !va_disjoint(dyn_t, final_dst) ||
                                (n_t > 1 ? !va_disjoint(cur, final_dst) : !va_same_or_disjoint(cur, final_dst)) ||
                                !va_same_or_disjoint(post_add_t, final_dst);
                            const bool dst_va_ok = va_disjoint(w, final_dst) && va_disjoint(cell_n, final_dst);
                            const bool cell_va_ok = (!cell_n) || (
                                va_disjoint(cur, cell_n) && va_disjoint(w, cell_n) &&
                                va_disjoint(dyn_t, cell_n) && va_disjoint(post_add_t, cell_n) &&
                                (n_t == 1 || va_disjoint(past, cell_n)));

                            if (dst_va_ok && cell_va_ok) {
                                agx_va_range all_ins[5];
                                int32_t      all_prods[5];
                                int n_ins = 0;
                                all_ins[n_ins] = tensor_va_range(past); all_prods[n_ins++] = tensor_prod_idx(past);
                                all_ins[n_ins] = tensor_va_range(cur);  all_prods[n_ins++] = tensor_prod_idx(cur);
                                all_ins[n_ins] = tensor_va_range(w);    all_prods[n_ins++] = tensor_prod_idx(w);
                                if (dyn_t)      { all_ins[n_ins] = tensor_va_range(dyn_t);      all_prods[n_ins++] = tensor_prod_idx(dyn_t); }
                                if (post_add_t) { all_ins[n_ins] = tensor_va_range(post_add_t); all_prods[n_ins++] = tensor_prod_idx(post_add_t); }

                                agx_va_range extra_ins[3];
                                int n_extra = 0;
                                extra_ins[n_extra++] = tensor_va_range(w);
                                if (dyn_t)      extra_ins[n_extra++] = tensor_va_range(dyn_t);
                                if (post_add_t) extra_ins[n_extra++] = tensor_va_range(post_add_t);

                                agx_va_range outs[2];
                                int32_t      outs_ex[2];
                                const struct ggml_tensor * outs_t[2];
                                int n_outs = 0;
                                outs[n_outs] = tensor_va_range(final_dst); outs_t[n_outs] = final_dst; outs_ex[n_outs++] = st->exec_idx_map.get(final_dst);
                                if (cell_n) { outs[n_outs] = tensor_va_range(cell_n); outs_t[n_outs] = cell_n; outs_ex[n_outs++] = st->exec_idx_map.get(cell_n); }

                                const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_ins,
                                                                     extra_ins, n_extra, outs, outs_ex, n_outs,
                                                                     false, -1, outs_t);
                                if (anc >= 0) {
                                    // Wave 14: Fuse BF16 MoE down-reduce DIRECTLY into static n_conv=4 ffn_post_conv!
                                    // Eliminates 48 STRONG_USC barriers, 48 dispatches, and 1.81 GB F32 moe_out DRAM on pp2048!
                                    const uint64_t fdst_va = agx_tensor_gpu_va(final_dst);
                                    const uint64_t padd_va = post_add_t ? agx_tensor_gpu_va(post_add_t) : 0ull;
                                    if (!dyn_ok && n_conv == 4 && n_s == 1 && (n_ch & 3) == 0 && n_t >= 32 &&
                                        va_disjoint(past, final_dst) && va_same_or_disjoint(post_add_t, final_dst) &&
                                        ((fdst_va | padd_va) & 15ull) == 0ull &&
                                        (cur->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        st->use_map.get(cur) == 2u &&
                                        (cur_3d == cur || (cur_3d->op == GGML_OP_RESHAPE &&
                                                           (cur_3d->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                                           st->use_map.get(cur_3d) == 1u))) {
                                        const int32_t e_cur_p = st->exec_idx_map.get(cur);
                                        const uint64_t cur_va_orig = agx_tensor_gpu_va(cur);
                                        int32_t anc_moe = -1;
                                        if (e_cur_p >= 0 && e_cur_p < anc) {
                                            const size_t j_lo = (e_cur_p > 48) ? (size_t) (e_cur_p - 48) : 0u;
                                            for (size_t j = (size_t) e_cur_p + 1u; j-- > j_lo; ) {
                                                if (anchors[j].cnt >= 1u) {
                                                    const auto & tail_it = st->items[anchors[j].beg + anchors[j].cnt - 1u];
                                                    if (tail_it.kind == ITEM_FUSED_MOE &&
                                                        tail_it.moe_args.moe_out_va == cur_va_orig) {
                                                        anc_moe = (int32_t) j;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if (anc_moe >= 0 && anc_moe < anc) {
                                            auto & prod_it = st->items[anchors[(size_t) anc_moe].beg + anchors[(size_t) anc_moe].cnt - 1u];
                                            const auto & ma = prod_it.moe_args;
                                            const bool dn_bf16_ok =
                                                (prod_it.u0 & 2u) == 0u &&
                                                ma.n_tokens == (uint32_t) n_t && ma.n_embd == (uint32_t) n_ch &&
                                                !ma.accumulate_out && ma.res_va == 0ull &&
                                                agx_weight_layout_is_repacked(ma.down_layout) &&
                                                ((size_t) ma.n_tokens * (size_t) ma.top_k * (size_t) ma.n_embd * sizeof(uint16_t)
                                                 <= 256u * 1024u * 1024u);
                                            if (dn_bf16_ok) {
                                                const uint32_t istr = ma.ids_row_stride ? ma.ids_row_stride : ma.top_k;
                                                agx_va_range ids_r = {
                                                    ma.topk_ids_va,
                                                    ma.topk_ids_va + ((size_t) (ma.n_tokens - 1u) * istr + ma.top_k) * sizeof(int32_t)
                                                };
                                                agx_va_range w_r = ma.topk_w_va
                                                    ? agx_va_range{ ma.topk_w_va, ma.topk_w_va + (size_t) ma.n_tokens * ma.top_k * sizeof(float) }
                                                    : agx_va_range{ 0ull, 0ull };
                                                for (uint8_t ri = 0; ri < prod_it.n_reads; ++ri) {
                                                    if (prod_it.reads[ri].beg == ma.topk_ids_va) ids_r = prod_it.reads[ri];
                                                    if (ma.topk_w_va && prod_it.reads[ri].beg == ma.topk_w_va) w_r = prod_it.reads[ri];
                                                }
                                                const agx_va_range dst_r  = tensor_va_range(final_dst);
                                                const agx_va_range cell_r = cell_n ? tensor_va_range(cell_n) : agx_va_range{ 0ull, 0ull };
                                                bool bridge_ok = !va_range_overlap(dst_r, ids_r) && !va_range_overlap(dst_r, w_r) &&
                                                                 !va_range_overlap(cell_r, ids_r) && !va_range_overlap(cell_r, w_r);
                                                for (size_t j = (size_t) anc_moe + 1u; bridge_ok && j < (size_t) anc; ++j) {
                                                    if (in_idx_set(j, fset, fn)) continue;
                                                    if (j < e) {
                                                        for (uint32_t k = 0u; k < anchors[j].cnt; ++k) {
                                                            const auto & mid = st->items[anchors[j].beg + k];
                                                            if (mid.uses_moe_scratch) { bridge_ok = false; break; }
                                                            for (uint8_t wi = 0u; wi < mid.n_writes; ++wi) {
                                                                if (va_range_overlap(mid.writes[wi], ids_r) ||
                                                                    va_range_overlap(mid.writes[wi], w_r)) {
                                                                    bridge_ok = false;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                    } else if (!consumed[j]) {
                                                        const struct ggml_tensor * ndj = cgraph->nodes[st->exec_nodes[j]];
                                                        if ((ndj && ndj->op == GGML_OP_MUL_MAT_ID) ||
                                                            va_range_overlap(raw_vas[j].w, ids_r) ||
                                                            va_range_overlap(raw_vas[j].w, w_r)) {
                                                            bridge_ok = false;
                                                        }
                                                    }
                                                }
                                                if (bridge_ok) {
                                                    // Stop ITEM_FUSED_MOE after down_bo BF16 write; consume down_bo directly here!
                                                    prod_it.u0                |= 2u;
                                                    prod_it.n_writes           = 0u;
                                                    prod_it.uses_alias_scratch = false;
                                                    prod_it.alias_flags        = 0u;
                                                    prod_it.alias_floats0      = 0u;
                                                    prod_it.alias_tmp_need_B   = 0u;

                                                    agx_moe_reduce_sconv_payload rp{};
                                                    rp.topk_ids_va    = ma.topk_ids_va;
                                                    rp.topk_w_va      = ma.topk_w_va;
                                                    rp.past_va        = agx_tensor_gpu_va(past);
                                                    rp.w_va           = agx_tensor_gpu_va(w);
                                                    rp.cell_va        = cell_n     ? agx_tensor_gpu_va(cell_n) : 0ull;
                                                    rp.post_add_va    = padd_va;
                                                    rp.dst_va         = fdst_va;
                                                    rp.n_t            = (uint32_t) n_t;
                                                    rp.n_ch           = (uint32_t) n_ch;
                                                    rp.top_k          = ma.top_k;
                                                    rp.n_expert       = ma.n_expert;
                                                    rp.ids_row_stride = ma.ids_row_stride;
                                                    rp.exp_scale0     = ma.exp_scale0;
                                                    rp.past_nb1       = (uint32_t) (past->nb[1] / 4u);
                                                    rp.w_nb1          = (uint32_t) (w->nb[1] / 4u);
                                                    read_scale_params(sc_res, &rp.res_scale, &rp.res_bias);
                                                    rp.cell_n_slots   = cpy_n ? 1u : (cell_sr_n ? (uint32_t) cell_sr_kw : 0u);
                                                    rp.cell_slot_nb1  = cell_sr_n ? (uint32_t) (cell_sr_n->nb[1] / 4u) : 0u;

                                                    agx_exec_item it{};
                                                    it.kind             = ITEM_MOE_REDUCE_SCONV;
                                                    it.nodes_covered    = (uint32_t) fn;
                                                    it.uses_moe_scratch = true;
                                                    it.add_read(tensor_va_range(past));
                                                    it.add_read(tensor_va_range(w));
                                                    if (post_add_t) it.add_read(tensor_va_range(post_add_t));
                                                    it.add_read(ids_r);
                                                    if (w_r.beg < w_r.end) it.add_read(w_r);
                                                    for (int ow = 0; ow < n_outs; ++ow) it.add_write(outs[ow]);
                                                    it.set_push(rp);
                                                    commit_single_item(anc, fset, fn, it);
                                                    st->stats.fused_full_sconv_hits++;
                                                    g_full_sconv++;
                                                    g_moe_rsconv++;
                                                    if (cell_sr_n) g_rs_rb++;
                                                    continue;
                                                }
                                            }
                                        }
                                    }

                                    bool use_sconv_alias = sconv_alias_dst;
                                    agx_va_range cur_redir_r = { 0, 0 };
                                    if (use_sconv_alias && st->redirect_tmp_bo &&
                                        va_disjoint(past, final_dst) && va_disjoint(dyn_t, final_dst) &&
                                        va_same_or_disjoint(post_add_t, final_dst) && !dyn_ok &&
                                        (cur->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        st->use_map.get(cur) == 2u &&
                                        (cur_3d == cur || (cur_3d->op == GGML_OP_RESHAPE &&
                                                           (cur_3d->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                                           st->use_map.get(cur_3d) == 1u))) {
                                        const int32_t e_cur_p = st->exec_idx_map.get(cur);
                                        int32_t anc_cur = -1;
                                        if (e_cur_p >= 0 && e_cur_p < anc) {
                                            if (anchors[(size_t) e_cur_p].cnt == 1u &&
                                                (st->items[anchors[(size_t) e_cur_p].beg].kind == ITEM_GENERIC_NODE ||
                                                 (st->items[anchors[(size_t) e_cur_p].beg].kind == ITEM_GEMM_REDIRECT &&
                                                  st->items[anchors[(size_t) e_cur_p].beg].va0 == 0ull)) &&
                                                st->items[anchors[(size_t) e_cur_p].beg].node == cur &&
                                                can_gemm_redirect(cur)) {
                                                anc_cur = e_cur_p;
                                            } else {
                                                const uint64_t cur_va_orig = agx_tensor_gpu_va(cur);
                                                const size_t j_lo = (e_cur_p > 48) ? (size_t) (e_cur_p - 48) : 0u;
                                                for (size_t j = (size_t) e_cur_p + 1u; j-- > j_lo; ) {
                                                    if (anchors[j].cnt >= 1u &&
                                                        st->items[anchors[j].beg + anchors[j].cnt - 1u].kind == ITEM_FUSED_MOE &&
                                                        st->items[anchors[j].beg + anchors[j].cnt - 1u].moe_args.moe_out_va == cur_va_orig) {
                                                        anc_cur = (int32_t) j;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if (anc_cur >= 0 && anc_cur < anc &&
                                            try_reserve_redir_slot((size_t) anc_cur, (size_t) anc, ggml_nbytes(cur), &cur_redir_r)) {
                                            auto & prod_it = st->items[anchors[(size_t) anc_cur].beg + anchors[(size_t) anc_cur].cnt - 1u];
                                            if (prod_it.kind == ITEM_GENERIC_NODE || prod_it.kind == ITEM_GEMM_REDIRECT) {
                                                prod_it.kind      = ITEM_GEMM_REDIRECT;
                                                prod_it.va0       = cur_redir_r.beg;
                                                prod_it.writes[0] = cur_redir_r;
                                                prod_it.n_writes  = 1u;
                                            } else {
                                                prod_it.moe_args.moe_out_va = cur_redir_r.beg;
                                                prod_it.writes[0]           = cur_redir_r;
                                                prod_it.n_writes            = 1u;
                                                prod_it.uses_alias_scratch  = false;
                                                prod_it.alias_flags         = 0u;
                                                prod_it.alias_floats0       = 0u;
                                                prod_it.alias_tmp_need_B    = 0u;
                                            }
                                            all_ins[1]      = cur_redir_r;
                                            use_sconv_alias = false;
                                            g_redir++;
                                        }
                                    }

                                    if (!use_sconv_alias || !alias_scratch_locked[(size_t) anc]) {
                                        full_shortconv_push pc{};
                                        pc.past_va       = agx_tensor_gpu_va(past);
                                        pc.cur_va        = (cur_redir_r.beg != 0ull) ? cur_redir_r.beg : agx_tensor_gpu_va(cur);
                                        pc.w_va          = agx_tensor_gpu_va(w);
                                        pc.dyn_va        = dyn_t      ? agx_tensor_gpu_va(dyn_t)      : 0ull;
                                        pc.cell_va       = cell_n     ? agx_tensor_gpu_va(cell_n)     : 0ull;
                                        pc.post_add_va   = post_add_t ? agx_tensor_gpu_va(post_add_t) : 0ull;
                                        pc.dst_va        = agx_tensor_gpu_va(final_dst);
                                        pc.past_nb1      = (uint32_t) (past->nb[1] / 4u);
                                        pc.past_nb2      = (uint32_t) (past->nb[2] / 4u);
                                        pc.w_nb1         = (uint32_t) (w->nb[1] / 4u);
                                        pc.cell_nb1      = cpy_n ? (uint32_t) (cpy_n->nb[1] / 4u)
                                                                 : (cell_sr_n ? (uint32_t) (cell_sr_n->nb[3] / 4u) : 0u);
                                        pc.n_conv        = (uint32_t) n_conv;
                                        pc.n_ch          = (uint32_t) n_ch;
                                        pc.n_t           = (uint32_t) n_t;
                                        pc.n_s           = (uint32_t) n_s;
                                        pc.n_heads       = (uint32_t) (dyn_ok ? n_heads : 1);
                                        pc.head_dim      = (uint32_t) (dyn_ok ? (n_ch / n_heads) : n_ch);
                                        read_scale_params(sc_res, &pc.res_scale, &pc.res_bias);
                                        pc.cell_n_slots  = cpy_n ? 1u : (cell_sr_n ? (uint32_t) cell_sr_kw : 0u);
                                        pc.cell_slot_nb1 = cell_sr_n ? (uint32_t) (cell_sr_n->nb[1] / 4u) : 0u;
                                        const bool use_vec4_tile = !dyn_ok &&
                                            n_conv == 4 && (n_ch & 3) == 0 && n_t >= 32 &&
                                            (((pc.cur_va | (use_sconv_alias ? 0ull : pc.dst_va) | pc.post_add_va) & 15ull) == 0ull);
                                        pc.tile_t        = use_vec4_tile ? 8u : 0u;
                                        pc._pad0         = 0u;

                                        agx_exec_item it{};
                                        it.kind          = ITEM_FULL_SHORTCONV;
                                        it.gx            = use_vec4_tile ? (((pc.n_ch >> 2u) + 255u) / 256u)
                                                                         : ((pc.n_ch + 255u) / 256u);
                                        it.gy            = use_vec4_tile ? ((pc.n_t + 7u) / 8u) : pc.n_t;
                                        it.gz            = pc.n_s;
                                        it.nodes_covered = (uint32_t) fn;
                                        if (use_sconv_alias) {
                                            const uint32_t out_floats = pc.n_ch * pc.n_t * pc.n_s;
                                            it.uses_alias_scratch = true;
                                            it.alias_flags        = 1u;
                                            it.alias_floats0      = out_floats;
                                            it.alias_tmp_need_B   = agx_align_up((size_t) out_floats * sizeof(float), AGX_PAGE_SIZE);
                                        }
                                        for (int r = 0; r < n_ins; ++r)    it.add_read(all_ins[r]);
                                        for (int ow = 0; ow < n_outs; ++ow) it.add_write(outs[ow]);
                                        it.set_push(pc);
                                        commit_single_item(anc, fset, fn, it);
                                        st->stats.fused_full_sconv_hits++;
                                        g_full_sconv++;
                                        if (cell_sr_n) g_rs_rb++;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 10B (Fallback when state store is SET_ROWS, e.g. DSpark n_rs_seq > 0):
        //   `SSM_CONV -> ADD(res, out) -> SCALE(s, b)`
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_SSM_CONV && e + 2u < n_exec &&
            !consumed[e + 1u] && !consumed[e + 2u]) {
            struct ggml_tensor * add_n = cgraph->nodes[st->exec_nodes[e + 1u]];
            struct ggml_tensor * sc_n  = cgraph->nodes[st->exec_nodes[e + 2u]];
            if (add_n->op == GGML_OP_ADD && sc_n->op == GGML_OP_SCALE &&
                chain_uses_exact(sc_n->src[0], add_n)) {
                const struct ggml_tensor * res = nullptr;
                if (chain_uses_exact(add_n->src[0], node))      res = add_n->src[1];
                else if (chain_uses_exact(add_n->src[1], node)) res = add_n->src[0];
                if (res && res->type == GGML_TYPE_F32 && ggml_is_contiguous(res) &&
                    ggml_is_contiguous(sc_n) &&
                    ggml_nelements(res) == ggml_nelements(node) &&
                    ggml_nelements(sc_n) == ggml_nelements(node) &&
                    agx_tensor_gpu_va(res) != 0 && agx_tensor_gpu_va(sc_n) != 0 &&
                    va_disjoint(node->src[0], sc_n) && va_disjoint(node->src[1], sc_n)) {
                    const auto * s0 = node->src[0];
                    const auto * s1 = node->src[1];
                    ssm_conv_push pc{};
                    pc.src0_va = agx_tensor_gpu_va(s0);
                    pc.src1_va = agx_tensor_gpu_va(s1);
                    pc.dst_va  = agx_tensor_gpu_va(sc_n);
                    pc.res_va  = agx_tensor_gpu_va(res);
                    pc.nb01    = (uint32_t) (s0->nb[1] / 4);
                    pc.nb02    = (uint32_t) (s0->nb[2] / 4);
                    pc.nb11    = (uint32_t) (s1->nb[1] / 4);
                    pc.d_nb1   = (uint32_t) (node->nb[1] / 4);
                    pc.d_nb2   = (uint32_t) (node->nb[2] / 4);
                    pc.nc      = (uint32_t) s1->ne[0];
                    pc.nr      = (uint32_t) s0->ne[1];
                    pc.n_t     = (uint32_t) node->ne[1];
                    pc.n_s     = (uint32_t) node->ne[2];
                    read_scale_params(sc_n, &pc.res_scale, &pc.res_bias);

                    int32_t fset[3] = { (int32_t) e, (int32_t) (e + 1u), (int32_t) (e + 2u) };
                    agx_exec_item it{};
                    it.kind          = ITEM_SSM_CONV;
                    it.gx            = (pc.nr + 31u) / 32u;
                    it.gy            = (pc.n_t + 7u) / 8u;
                    it.gz            = pc.n_s;
                    it.nodes_covered = 3u;
                    it.add_read(tensor_va_range(s0));
                    it.add_read(tensor_va_range(s1));
                    it.add_read(tensor_va_range(res));
                    it.add_write(tensor_va_range(sc_n));
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, 3, it);
                    st->stats.fused_ssm_res_hits++;
                    g_ssm_res++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 11 (Fallback): MoE Router Weights Norm (`SUM_ROWS -> SCALE_BIAS(1, eps) -> DIV [-> SCALE]`)
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_SUM_ROWS && e + 2u < n_exec &&
            !consumed[e + 1u] && !consumed[e + 2u]) {
            struct ggml_tensor * sb_n  = cgraph->nodes[st->exec_nodes[e + 1u]];
            struct ggml_tensor * div_n = cgraph->nodes[st->exec_nodes[e + 2u]];
            if (sb_n->op == GGML_OP_SCALE && div_n->op == GGML_OP_DIV &&
                chain_uses_exact(sb_n->src[0], node) &&
                chain_uses_exact(div_n->src[1], sb_n) &&
                div_n->src[0] == node->src[0]) {
                float s1 = 0.0f, b1 = 0.0f;
                read_scale_params(sb_n, &s1, &b1);
                const struct ggml_tensor * a = node->src[0];
                if (s1 == 1.0f && b1 >= 0.0f && a && a->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a) && ggml_are_same_shape(a, div_n) &&
                    ggml_is_contiguous(div_n) && agx_tensor_gpu_va(div_n) != 0) {
                    struct ggml_tensor * final_dst = div_n;
                    float w_scale = 1.0f;
                    size_t adv = 2u;
                    if (e + 3u < n_exec && !consumed[e + 3u]) {
                        struct ggml_tensor * sc_n = cgraph->nodes[st->exec_nodes[e + 3u]];
                        if (sc_n->op == GGML_OP_SCALE && chain_uses_exact(sc_n->src[0], div_n) &&
                            ggml_is_contiguous(sc_n) && ggml_nelements(sc_n) == ggml_nelements(div_n) &&
                            agx_tensor_gpu_va(sc_n) != 0) {
                            float s3 = 0.0f, b3 = 0.0f;
                            read_scale_params(sc_n, &s3, &b3);
                            if (b3 == 0.0f) {
                                final_dst = sc_n;
                                w_scale   = s3;
                                adv       = 3u;
                            }
                        }
                    }
                    row_reduce_push pc{};
                    pc.a_va    = agx_tensor_gpu_va(a);
                    pc.d_va    = agx_tensor_gpu_va(final_dst);
                    pc.ne0     = (uint32_t) a->ne[0]; pc.ne1 = (uint32_t) a->ne[1];
                    pc.ne2     = (uint32_t) a->ne[2]; pc.ne3 = (uint32_t) a->ne[3];
                    pc.nb01    = (uint32_t) (a->nb[1] / 4); pc.nb02 = (uint32_t) (a->nb[2] / 4); pc.nb03 = (uint32_t) (a->nb[3] / 4);
                    pc.nb1     = pc.nb01; pc.nb2 = pc.nb02; pc.nb3 = pc.nb03;
                    pc.op_kind = 7u;
                    pc.eps     = b1;
                    pc.scale   = w_scale;
                    pc.nb00    = 1u;

                    int32_t fset[4];
                    for (size_t k = 0; k <= adv; ++k) fset[k] = (int32_t) (e + k);
                    agx_exec_item it{};
                    it.kind          = ITEM_ROW_REDUCE;
                    it.gx            = pc.ne1 * pc.ne2 * pc.ne3;
                    it.gy            = 1u;
                    it.gz            = 1u;
                    it.nodes_covered = (uint32_t) (adv + 1u);
                    it.add_read(tensor_va_range(a));
                    it.add_write(tensor_va_range(final_dst));
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, (int) (adv + 1u), it);
                    st->stats.fused_moe_norm_hits++;
                    g_moe_norm++;
                    continue;
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 12 (Wave 7 Upgraded): Direct Relative-Position Bias Gather
        //   PAD(rel_bias, 0,1,0,0) -> MUL_MAT(Rcur) -> SUB(sinks) -> CONT(PERM 1,0,2,3) ->
        //   GET_ROWS(rel_pos) -> CONT(PERM 2,0,1,3) [-> ADD([CAST(mask,F32)]) -> CAST(F16)]
        //   Supports `alias_tmp_bo` trampoline (both inline and pre-saved at e_mm/e_sub) so
        //   48/48 layers fuse even at `-ub 2048` where 192-384 MiB output reuses rcur/sinks!
        // --------------------------------------------------------------------
        if (!no_fusion && node->op == GGML_OP_PAD && node->src[0] &&
            ggml_get_op_params_i32(node, 0) == 0 && ggml_get_op_params_i32(node, 2) == 0 &&
            ggml_get_op_params_i32(node, 4) == 0 && ggml_get_op_params_i32(node, 6) == 0 &&
            node->ne[0] == node->src[0]->ne[0] && node->ne[1] == node->src[0]->ne[1] + 1 &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->ne[0] > 0 && node->ne[0] <= 64) {
            const struct ggml_tensor * orig_bias = node->src[0];
            struct ggml_tensor * mm  = next_single_use_compute(node, false);
            struct ggml_tensor * sub = (mm && mm->op == GGML_OP_MUL_MAT && mm->src[0] == node) ? next_single_use_compute(mm, false) : nullptr;
            if (mm && sub && sub->op == GGML_OP_SUB && sub->src[0] == mm && sub->src[1]) {
                struct ggml_tensor * p1 = (st->use_map.get(sub) == 1u && (sub->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)
                                          ? st->first_use.get(sub) : nullptr;
                struct ggml_tensor * c1 = (p1 && p1->op == GGML_OP_PERMUTE && st->use_map.get(p1) == 1u &&
                                           (p1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                           p1->nb[0] == sub->nb[1] && p1->nb[1] == sub->nb[0] && p1->nb[2] == sub->nb[2])
                                          ? st->first_use.get(p1) : nullptr;
                struct ggml_tensor * gr = (c1 && c1->op == GGML_OP_CONT) ? next_single_use_compute(c1, false) : nullptr;
                if (c1 && gr && gr->op == GGML_OP_GET_ROWS && gr->src[0] == c1 && gr->src[1]) {
                    const struct ggml_tensor * r4 = (st->use_map.get(gr) == 1u && (gr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)
                                                    ? st->first_use.get(gr) : nullptr;
                    const struct ggml_tensor * p2_in = (r4 && r4->op == GGML_OP_RESHAPE &&
                                                        st->use_map.get(r4) == 1u &&
                                                        (r4->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)
                                                       ? r4 : (const struct ggml_tensor *) gr;
                    struct ggml_tensor * p2 = (p2_in && st->use_map.get(p2_in) == 1u) ? st->first_use.get(p2_in) : nullptr;
                    struct ggml_tensor * c2 = (p2 && p2->op == GGML_OP_PERMUTE && st->use_map.get(p2) == 1u &&
                                               (p2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                               p2->nb[0] == p2_in->nb[1] && p2->nb[1] == p2_in->nb[2] &&
                                               p2->nb[2] == p2_in->nb[0] && p2->nb[3] == p2_in->nb[3])
                                              ? st->first_use.get(p2) : nullptr;
                    if (c2 && c2->op == GGML_OP_CONT && ggml_is_contiguous(c2)) {
                        const struct ggml_tensor * rcur    = mm->src[1];
                        const struct ggml_tensor * sinks   = strip_reshape(sub->src[1]);
                        const struct ggml_tensor * rel_pos = gr->src[1];
                        const int64_t n_rel    = orig_bias->ne[0];
                        const int64_t n_extent = orig_bias->ne[1];
                        const int64_t n_head   = rcur ? rcur->ne[1] : 0;
                        const int64_t n_tokens = rcur ? rcur->ne[2] : 0;
                        const int64_t n_kv     = rel_pos->ne[0];
                        const int64_t n_t      = c2->ne[1];
                        const int64_t n_stream = c2->ne[3];
                        uint32_t rb = 0u;
                        const uint32_t bwtype = agx_inkling2_tensor_wtype(orig_bias, &rb);
                        const bool bias_dtype_ok =
                            orig_bias->type == GGML_TYPE_F32 || orig_bias->type == GGML_TYPE_F16 ||
                            orig_bias->type == GGML_TYPE_BF16 ||
                            (orig_bias->type == GGML_TYPE_Q8_0 && bwtype == 3u);
                        if (rcur && sinks && bias_dtype_ok &&
                            rcur->type == GGML_TYPE_F32 && sinks->type == GGML_TYPE_F32 &&
                            rel_pos->type == GGML_TYPE_I32 && c2->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(orig_bias) && ggml_is_contiguous(rcur) && ggml_is_contiguous(sinks) &&
                            rcur->ne[0] == n_rel && rcur->ne[3] == 1 &&
                            sub->src[1]->ne[0] == 1 && sub->src[1]->ne[1] == n_head && sub->src[1]->ne[2] == n_tokens &&
                            ggml_nelements(sinks) == n_head * n_tokens &&
                            rel_pos->ne[1] == n_tokens && rel_pos->ne[2] == 1 && rel_pos->ne[3] == 1 &&
                            c2->ne[0] == n_kv && c2->ne[2] == n_head && n_t * n_stream == n_tokens &&
                            ((n_kv + 127) / 128) <= 65535 && n_head <= 65535 && n_tokens <= 65535 &&
                            (uint64_t) n_tokens * (uint64_t) n_head * (uint64_t) n_kv <= 0xFFFFFFFFull) {

                            // Optionally absorb trailing `[CAST(mask_f16 -> F32)] -> ADD(c2, mask) -> [CAST(F16)]`
                            // (eliminates 73.6 GB DRAM + 96.6B divides on -ub 2048 & enables exact -inf early-exit!)
                            struct ggml_tensor *       final_dst    = c2;
                            struct ggml_tensor *       add_m        = nullptr;
                            struct ggml_tensor *       cast_m       = nullptr;
                            struct ggml_tensor *       cast_out     = nullptr;
                            const struct ggml_tensor * mask_t       = nullptr;
                            bool                       mask_is_f16  = false;
                            bool                       dst_is_f16   = false;
                            int32_t                    e_abs_cast_m = -1;

                            if (struct ggml_tensor * u_add = next_single_use_compute(c2, false)) {
                                if (u_add->op == GGML_OP_ADD && u_add->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(u_add) && ggml_are_same_shape(u_add, c2) &&
                                    u_add->src[0] && u_add->src[1]) {
                                    struct ggml_tensor * other = (u_add->src[0] == c2) ? u_add->src[1]
                                                               : ((u_add->src[1] == c2) ? u_add->src[0] : nullptr);
                                    const struct ggml_tensor * cand_m = nullptr;
                                    bool cand_f16 = false;
                                    struct ggml_tensor * cand_cast_m = nullptr;
                                    int32_t cand_abs_cm = -1;
                                    if (other && other->op == GGML_OP_CPY && other->type == GGML_TYPE_F32 &&
                                        other->src[0] && other->src[0]->type == GGML_TYPE_F16 &&
                                        ggml_is_contiguous(other->src[0]) && ggml_are_same_shape(other, other->src[0]) &&
                                        st->use_map.get(other) == 1u && (other->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                        int32_t e_cm = st->exec_idx_map.get(other);
                                        agx_va_range mr = tensor_va_range(other->src[0]);
                                        if (e_cm > (int32_t) e) {
                                            cand_m      = other->src[0];
                                            cand_f16    = true;
                                            cand_cast_m = other;
                                        } else if (e_cm >= 0 && can_absorb_prev(e_cm, e, &mr, 1)) {
                                            cand_m      = other->src[0];
                                            cand_f16    = true;
                                            cand_abs_cm = e_cm;
                                        }
                                    }
                                    if (!cand_m && other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other)) {
                                        cand_m   = other;
                                        cand_f16 = false;
                                    }
                                    if (cand_m && agx_tensor_gpu_va(cand_m) != 0 &&
                                        cand_m->ne[0] == n_kv && cand_m->ne[1] == n_t &&
                                        (cand_m->ne[2] == 1 || cand_m->ne[2] == n_head) &&
                                        (cand_m->ne[3] == 1 || cand_m->ne[3] == n_stream)) {
                                        add_m        = u_add;
                                        cast_m       = cand_cast_m;
                                        e_abs_cast_m = cand_abs_cm;
                                        mask_t       = cand_m;
                                        mask_is_f16  = cand_f16;
                                        final_dst    = u_add;
                                        if (struct ggml_tensor * u_co = next_single_use_compute(u_add, false)) {
                                            if (u_co->op == GGML_OP_CPY && u_co->src[0] == u_add &&
                                                u_co->type == GGML_TYPE_F16 && ggml_is_contiguous(u_co) &&
                                                ggml_are_same_shape(u_co, u_add) && agx_tensor_gpu_va(u_co) != 0) {
                                                cast_out   = u_co;
                                                final_dst  = u_co;
                                                dst_is_f16 = true;
                                            }
                                        }
                                    }
                                }
                            }

                            if (va_disjoint(orig_bias, final_dst) && va_disjoint(rel_pos, final_dst) &&
                                va_disjoint(mask_t, final_dst)) {
                                const int32_t e_mm  = st->exec_idx_map.get(mm);
                                const int32_t e_sub = st->exec_idx_map.get(sub);
                                int32_t fset[9];
                                int fn = 0;
                                fset[fn++] = (int32_t) e;
                                fset[fn++] = e_mm;
                                fset[fn++] = e_sub;
                                fset[fn++] = st->exec_idx_map.get(c1);
                                fset[fn++] = st->exec_idx_map.get(gr);
                                fset[fn++] = st->exec_idx_map.get(c2);
                                if (cast_m)   fset[fn++] = st->exec_idx_map.get(cast_m);
                                if (add_m)    fset[fn++] = st->exec_idx_map.get(add_m);
                                if (cast_out) fset[fn++] = st->exec_idx_map.get(cast_out);

                                size_t e_min_r = (size_t) fset[0], e_max_r = (size_t) fset[0];
                                bool fset_valid = true;
                                for (int k = 0; k < fn; ++k) {
                                    if (fset[k] < 0 || (size_t) fset[k] >= n_exec || consumed[(size_t) fset[k]]) {
                                        fset_valid = false; break;
                                    }
                                    if ((size_t) fset[k] < e_min_r) e_min_r = (size_t) fset[k];
                                    if ((size_t) fset[k] > e_max_r) e_max_r = (size_t) fset[k];
                                }

                                if (fset_valid) {
                                    const agx_va_range rcur_r  = tensor_va_range(rcur);
                                    const agx_va_range sinks_r = tensor_va_range(sinks);
                                    const int32_t p_rcur       = tensor_prod_idx(rcur);
                                    const int32_t p_sinks      = tensor_prod_idx(sinks);

                                    // Check if any non-fset node in (prod, e_max_r) clobbers rcur or sinks
                                    bool rcur_clob  = false;
                                    bool sinks_clob = false;
                                    for (size_t j = e_min_r; j < e_max_r; ++j) {
                                        if (in_idx_set(j, fset, fn)) continue;
                                        if ((p_rcur  < 0 || (int32_t) j > p_rcur)  && va_range_overlap(raw_vas[j].w, rcur_r))  rcur_clob  = true;
                                        if ((p_sinks < 0 || (int32_t) j > p_sinks) && va_range_overlap(raw_vas[j].w, sinks_r)) sinks_clob = true;
                                    }

                                    auto presave_window_ok = [&](int32_t e_save, agx_va_range r, int32_t prod) -> bool {
                                        if (e_save <= (int32_t) e_min_r || e_save >= (int32_t) e_max_r) return false;
                                        if (prod >= e_save) return false;
                                        for (size_t j = e_min_r; j < (size_t) e_save; ++j) {
                                            if (in_idx_set(j, fset, fn)) continue;
                                            if ((prod < 0 || (int32_t) j > prod) && va_range_overlap(raw_vas[j].w, r)) return false;
                                        }
                                        for (size_t j = (size_t) e_save; j <= e_max_r; ++j) {
                                            if (alias_scratch_locked[j]) return false;
                                            if (j > (size_t) e_save && j < e_max_r && anchors[j].cnt > 0u) {
                                                for (uint32_t k = 0; k < anchors[j].cnt; ++k) {
                                                    if (st->items[anchors[j].beg + k].uses_alias_scratch) return false;
                                                }
                                            }
                                        }
                                        return true;
                                    };

                                    const bool rcur_presave  = rcur_clob  && presave_window_ok(e_mm,  rcur_r,  p_rcur);
                                    const bool sinks_presave = sinks_clob && presave_window_ok(e_sub, sinks_r, p_sinks);
                                    if ((!rcur_clob || rcur_presave) && (!sinks_clob || sinks_presave)) {
                                        agx_va_range all_ins[5];
                                        int32_t      all_prods[5];
                                        int n_all = 0;
                                        all_ins[n_all] = tensor_va_range(orig_bias); all_prods[n_all++] = tensor_prod_idx(orig_bias);
                                        if (!rcur_presave)  { all_ins[n_all] = rcur_r;  all_prods[n_all++] = p_rcur; }
                                        if (!sinks_presave) { all_ins[n_all] = sinks_r; all_prods[n_all++] = p_sinks; }
                                        all_ins[n_all] = tensor_va_range(rel_pos);   all_prods[n_all++] = tensor_prod_idx(rel_pos);
                                        if (mask_t) { all_ins[n_all] = tensor_va_range(mask_t); all_prods[n_all++] = tensor_prod_idx(mask_t); }

                                        agx_va_range extra_ins[4];
                                        int n_extra = 0;
                                        if (!rcur_presave)  extra_ins[n_extra++] = rcur_r;
                                        if (!sinks_presave) extra_ins[n_extra++] = sinks_r;
                                        extra_ins[n_extra++] = tensor_va_range(rel_pos);
                                        if (mask_t) extra_ins[n_extra++] = tensor_va_range(mask_t);

                                        agx_va_range outs[1]    = { tensor_va_range(final_dst) };
                                        int32_t      outs_ex[1] = { st->exec_idx_map.get(final_dst) };
                                        const bool need_last    = rcur_presave || sinks_presave;
                                        const int32_t anc = find_safe_anchor(fset, fn, all_ins, all_prods, n_all,
                                                                             extra_ins, n_extra, outs, outs_ex, 1, need_last);
                                        uint8_t rel_amask = 0u;
                                        if (rcur_presave)                        rel_amask |= 4u;
                                        else if (!va_disjoint(rcur, final_dst))  rel_amask |= 1u;
                                        if (sinks_presave)                       rel_amask |= 8u;
                                        else if (!va_disjoint(sinks, final_dst)) rel_amask |= 2u;

                                        if (anc >= 0 && (rel_amask == 0u || !alias_scratch_locked[(size_t) anc])) {
                                            if (e_abs_cast_m >= 0) {
                                                anchors[(size_t) e_abs_cast_m].cnt = 0u;
                                                consumed[(size_t) e_abs_cast_m]    = 1u;
                                            }
                                            const uint32_t n_rcur_f    = (uint32_t) (n_rel * n_head * n_tokens);
                                            const uint32_t n_sinks_f   = (uint32_t) (n_head * n_tokens);
                                            const uint32_t rcur_slot_B = (uint32_t) agx_align_up((size_t) n_rcur_f * sizeof(float), 256u);
                                            const uint32_t tot_slot_B  = rcur_slot_B + (uint32_t) agx_align_up((size_t) n_sinks_f * sizeof(float), 256u);

                                            rel_bias_gather_push pc{};
                                            pc.rcur_va    = agx_tensor_gpu_va(rcur);
                                            pc.bias_va    = agx_tensor_gpu_va(orig_bias);
                                            pc.sinks_va   = agx_tensor_gpu_va(sinks);
                                            pc.rel_pos_va = agx_tensor_gpu_va(rel_pos);
                                            pc.mask_va    = mask_t ? agx_tensor_gpu_va(mask_t) : 0ull;
                                            pc.dst_va     = agx_tensor_gpu_va(final_dst);
                                            pc.n_rel      = (uint32_t) n_rel;
                                            pc.n_extent   = (uint32_t) n_extent;
                                            pc.n_kv       = (uint32_t) n_kv;
                                            pc.n_head     = (uint32_t) n_head;
                                            pc.n_t        = (uint32_t) n_t;
                                            pc.n_stream   = (uint32_t) n_stream;
                                            pc.bias_wtype = bwtype;
                                            pc.bias_nb1   = (uint32_t) orig_bias->nb[1];
                                            pc.rpos_nb0   = (uint32_t) rel_pos->nb[0];
                                            pc.rpos_nb1   = (uint32_t) rel_pos->nb[1];
                                            pc.mask_ne2   = mask_t ? (uint32_t) mask_t->ne[2] : 1u;
                                            pc.mask_ne3   = mask_t ? (uint32_t) mask_t->ne[3] : 1u;
                                            const bool vec4_f16 = dst_is_f16 && (mask_t != nullptr) && ((pc.n_kv & 3u) == 0u) &&
                                                                  (pc.rpos_nb0 == 4u) && ((pc.rpos_nb1 & 15u) == 0u) &&
                                                                  ((pc.dst_va & 7ull) == 0ull) && ((pc.rel_pos_va & 15ull) == 0ull) &&
                                                                  ((pc.mask_va & (mask_is_f16 ? 7ull : 15ull)) == 0ull);
                                            uint64_t     rel_bounds_va = 0ull;
                                            agx_va_range rel_bounds_r  = { 0, 0 };
                                            if (mask_t && n_stream == 1 && n_all < 8 &&
                                                st->use_map.get(final_dst) == 1u &&
                                                (final_dst->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                                struct ggml_tensor * fa_u = st->first_use.get(final_dst);
                                                if (fa_u && fa_u->op == GGML_OP_FLASH_ATTN_EXT && fa_u->src[3] == final_dst &&
                                                    agx_kv_hybrid_supports_ggml_flash_attn(fa_u)) {
                                                    const struct ggml_tensor * fq = fa_u->src[0];
                                                    const struct ggml_tensor * fk = fa_u->src[1];
                                                    const struct ggml_tensor * fv = fa_u->src[2];
                                                    if (fq->ne[0] == 128 && fq->ne[1] == n_tokens && fq->ne[1] >= 64 &&
                                                        fk->ne[1] == n_kv && fk->ne[1] >= 128 && fq->ne[3] == 1 &&
                                                        fk->type != GGML_TYPE_F32 && fv->type != GGML_TYPE_F32) {
                                                        get_or_alloc_fa_bounds(mask_t, (uint32_t) n_kv, (uint32_t) n_tokens,
                                                                               16u, &rel_bounds_va, &rel_bounds_r);
                                                    }
                                                }
                                            }
                                            pc.bounds_va  = rel_bounds_va;
                                            pc.flags      = (mask_is_f16 ? 1u : 0u) | (dst_is_f16 ? 2u : 0u) | (vec4_f16 ? 4u : 0u);

                                            agx_exec_item it{};
                                            it.kind          = ITEM_REL_BIAS;
                                            it.gx            = vec4_f16 ? (((pc.n_kv >> 2u) + 127u) / 128u) : ((pc.n_kv + 127u) / 128u);
                                            it.gy            = pc.n_head;
                                            it.gz            = (uint32_t) n_tokens;
                                            it.nodes_covered = (uint32_t) fn + (e_abs_cast_m >= 0 ? 1u : 0u);
                                            if (rel_amask != 0u) {
                                                it.uses_alias_scratch = true;
                                                it.alias_flags        = rel_amask;
                                                it.alias_tmp_off_B    = rcur_slot_B;
                                                it.alias_floats0      = n_rcur_f;
                                                it.alias_floats1      = n_sinks_f;
                                                it.alias_tmp_need_B   = agx_align_up((size_t) tot_slot_B, AGX_PAGE_SIZE);
                                            }
                                            for (int r = 0; r < n_all; ++r) it.add_read(all_ins[r]);
                                            if (rel_bounds_va != 0ull) {
                                                it.add_read(rel_bounds_r);
                                                g_rel_bskip++;
                                            }
                                            it.add_write(outs[0]);
                                            it.set_push(pc);
                                            commit_single_item(anc, fset, fn, it);

                                            if (rcur_presave) {
                                                agx_exec_item sv{};
                                                sv.kind               = ITEM_REL_SAVE_TMP;
                                                sv.nodes_covered      = 0u;
                                                sv.uses_alias_scratch = true;
                                                sv.va0                = agx_tensor_gpu_va(rcur);
                                                sv.alias_tmp_off_B    = 0u;
                                                sv.alias_floats0      = n_rcur_f;
                                                sv.alias_tmp_need_B   = agx_align_up((size_t) tot_slot_B, AGX_PAGE_SIZE);
                                                sv.add_read(rcur_r);
                                                const uint32_t sv_idx = (uint32_t) st->items.size();
                                                st->items.push_back(sv);
                                                anchors[(size_t) e_mm] = { sv_idx, 1u };
                                                for (size_t j = (size_t) e_mm; j <= (size_t) anc; ++j) alias_scratch_locked[j] = 1u;
                                            }
                                            if (sinks_presave) {
                                                agx_exec_item sv{};
                                                sv.kind               = ITEM_REL_SAVE_TMP;
                                                sv.nodes_covered      = 0u;
                                                sv.uses_alias_scratch = true;
                                                sv.va0                = agx_tensor_gpu_va(sinks);
                                                sv.alias_tmp_off_B    = rcur_slot_B;
                                                sv.alias_floats0      = n_sinks_f;
                                                sv.alias_tmp_need_B   = agx_align_up((size_t) tot_slot_B, AGX_PAGE_SIZE);
                                                sv.add_read(sinks_r);
                                                const uint32_t sv_idx = (uint32_t) st->items.size();
                                                st->items.push_back(sv);
                                                anchors[(size_t) e_sub] = { sv_idx, 1u };
                                                for (size_t j = (size_t) e_sub; j <= (size_t) anc; ++j) alias_scratch_locked[j] = 1u;
                                            }

                                            if (mask_t && n_stream == 1 && mask_t->ne[2] == 1 && mask_t->ne[3] == 1 &&
                                                (mask_t->type == GGML_TYPE_F16 || mask_t->type == GGML_TYPE_F32) &&
                                                mask_t->nb[0] == ggml_type_size(mask_t->type)) {
                                                rel_mask_map.push_back({ final_dst, mask_t, rel_bounds_va, rel_bounds_r });
                                            }
                                            st->stats.fused_rel_bias_hits++;
                                            g_rel_bias++;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Fusion 14 (Wave 8 NEW): FlashAttn + [FWHT64(v_rot)] + [SIGMOID(q_gate) * cur]
        //   + Shared Wave-0 [kv_beg, kv_end) SWA/Causal Tile Bounds Pre-Scan!
        //   Eliminates 48-96 dispatches, 48-96 strong_usc barriers, & 3.6-6.0 GB F32 DRAM RW!
        // --------------------------------------------------------------------
        if (node->op == GGML_OP_FLASH_ATTN_EXT && agx_kv_hybrid_supports_ggml_flash_attn(node) &&
            (node->src[0]->ne[0] == 64 || node->src[0]->ne[0] == 128 || node->src[0]->ne[0] == 256)) {
            const struct ggml_tensor * q         = node->src[0];
            const struct ggml_tensor * k         = node->src[1];
            const struct ggml_tensor * v         = node->src[2];
            const struct ggml_tensor * mask      = node->src[3];
            const struct ggml_tensor * sinks     = node->src[4];
            const struct ggml_tensor * rel_table = ggml_flash_attn_ext_has_banded_rel_bias(node) ? node->src[6] : nullptr;
            const struct ggml_tensor * rel_pos   = ggml_flash_attn_ext_has_banded_rel_bias(node) ? node->src[7] : nullptr;
            const int64_t D  = q->ne[0];
            const int64_t N  = q->ne[1];
            const int64_t Hq = q->ne[2];
            const int64_t B  = q->ne[3];

            // Wave 5 (W5-3): Check if mask was replaced by compact ITEM_QSA_INDEX_SELECT
            const agx_qsa_idx_entry * qsa_idx = nullptr;
            if (mask && D == 256 && !qsa_idx_map.empty()) {
                const struct ggml_tensor * mbase = strip_reshape(mask);
                for (const auto & qe : qsa_idx_map) {
                    if (qe.mask_t == mbase) {
                        qsa_idx = &qe;
                        break;
                    }
                }
            }

            // Check if PASS_MODE=3 prefill fastpath can use 1-head base mask [kv_beg, kv_end) bounds!
            agx_va_range bounds_r  = { 0, 0 };
            uint64_t     bounds_va = 0ull;
            if (D == 128 && N >= 32 && k->ne[1] >= 128 && B == 1 &&
                k->type != GGML_TYPE_F32 && v->type != GGML_TYPE_F32 && mask != nullptr) {
                const uint32_t fa_q_br = agx_kv_hybrid_prefill_br_for_tokens((uint32_t) N);
                for (const auto & rm : rel_mask_map) {
                    if (rm.kq_b_out == mask) {
                        if (rm.bounds_va != 0ull && fa_q_br == 16u) {
                            bounds_va = rm.bounds_va;
                            bounds_r  = rm.bounds_range;
                        } else {
                            get_or_alloc_fa_bounds(rm.base_mask, (uint32_t) k->ne[1], (uint32_t) N,
                                                   fa_q_br, &bounds_va, &bounds_r);
                        }
                        break;
                    }
                }
                if (bounds_va == 0ull && mask->ne[2] == 1 && mask->ne[3] == 1) {
                    get_or_alloc_fa_bounds(mask, (uint32_t) k->ne[1], (uint32_t) N, fa_q_br, &bounds_va, &bounds_r);
                }
            }

            int32_t epi_fset[5] = { (int32_t) e, -1, -1, -1, -1 };
            int     epi_fn      = 1;
            struct ggml_tensor *       epi_tail  = node;
            const struct ggml_tensor * q_gate_t  = nullptr;
            int32_t                    e_abs_sig = -1;
            int32_t                    e_abs_qgc = -1;
            uint32_t                   qg_custom_nb1 = 0u; // token stride in bytes (for D=256 CONT_2D absorb)
            uint32_t                   qg_custom_nb2 = 0u; // head stride in bytes
            uint32_t                   only_epi  = 0u;
            bool                       did_fwht  = false;
            bool                       did_qgate = false;

            if (!no_fusion &&
                node->ne[0] == D && node->ne[1] == Hq && node->ne[2] == N && node->ne[3] == B) {
                if (struct ggml_tensor * uf = next_single_use_compute(epi_tail, false)) {
                    if (uf->op == GGML_OP_MUL_MAT &&
                        ggml_get_op_params_i32(uf, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                        uf->src[1] && strip_reshape(uf->src[1]) == epi_tail &&
                        uf->src[1]->ne[0] == 64 && (D == 64 || D == 128) &&
                        uf->type == GGML_TYPE_F32 && ggml_is_contiguous(uf) &&
                        ggml_nelements(uf) == D * Hq * N * B) {
                        only_epi |= AGX_ATTN_FLAG_FWHT64;
                        epi_tail  = uf;
                        epi_fset[epi_fn++] = st->exec_idx_map.get(uf);
                        did_fwht  = true;
                    }
                }
                if (struct ggml_tensor * um = next_single_use_compute(epi_tail, false)) {
                    if (um->op == GGML_OP_MUL && um->type == GGML_TYPE_F32 && ggml_is_contiguous(um) &&
                        ggml_nelements(um) == D * Hq * N * B) {
                        const struct ggml_tensor * other_arg = nullptr;
                        if (strip_reshape(um->src[0]) == epi_tail && chain_uses_exact(um->src[0], epi_tail)) {
                            other_arg = um->src[1];
                        } else if (strip_reshape(um->src[1]) == epi_tail && chain_uses_exact(um->src[1], epi_tail)) {
                            other_arg = um->src[0];
                        }
                        const struct ggml_tensor * s_cand = strip_reshape(other_arg);
                        if (s_cand && s_cand->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(s_cand) == GGML_UNARY_OP_SIGMOID &&
                            chain_uses_exact(other_arg, s_cand) &&
                            s_cand->src[0] && ggml_is_contiguous(s_cand->src[0]) &&
                            ggml_nelements(s_cand->src[0]) == D * Hq * N * B &&
                            (s_cand->src[0]->type == GGML_TYPE_F32 || s_cand->src[0]->type == GGML_TYPE_F16) &&
                            (B == 1 || s_cand->src[0]->ne[3] == B ||
                             (s_cand->src[0]->ne[2] == B && s_cand->src[0]->ne[3] == 1))) {
                            const int32_t es = st->exec_idx_map.get(s_cand);
                            const agx_va_range gr = tensor_va_range(s_cand->src[0]);
                            if (es > (int32_t) e && !consumed[(size_t) es]) {
                                q_gate_t   = s_cand->src[0];
                                epi_fset[epi_fn++] = es;
                                epi_fset[epi_fn++] = st->exec_idx_map.get(um);
                                epi_tail   = um;
                                did_qgate  = true;
                                only_epi  |= (q_gate_t->type == GGML_TYPE_F16)
                                    ? AGX_ATTN_FLAG_QGATE_F16 : AGX_ATTN_FLAG_QGATE_F32;
                            } else if (es >= 0 && es < (int32_t) e && can_absorb_prev(es, e, &gr, 1)) {
                                e_abs_sig  = es;
                                q_gate_t   = s_cand->src[0];
                                epi_fset[epi_fn++] = st->exec_idx_map.get(um);
                                epi_tail   = um;
                                did_qgate  = true;
                                only_epi  |= (q_gate_t->type == GGML_TYPE_F16)
                                    ? AGX_ATTN_FLAG_QGATE_F16 : AGX_ATTN_FLAG_QGATE_F32;
                            }
                            // Wave 4 (W4-5b): Absorb CONT_2D(VIEW_3D(Qcur_full, D, Hq, N, 2*D*4, 2*D*Hq*4, D*4))
                            // directly into D=256 FA q_gate epilogue! Eliminates CONT_2D dispatch & unblocks faepi=10/10!
                            if (did_qgate && D == 256 && (w4_mask & 32u) != 0u &&
                                q_gate_t && q_gate_t->op == GGML_OP_CONT && q_gate_t->src[0] &&
                                q_gate_t->src[0]->op == GGML_OP_VIEW &&
                                st->use_map.get(q_gate_t) == 1u && (q_gate_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                const struct ggml_tensor * gv = q_gate_t->src[0];
                                if (gv->type == q_gate_t->type && gv->ne[0] == D && gv->ne[1] == Hq &&
                                    gv->ne[2] == N * B && gv->ne[3] == 1 &&
                                    gv->nb[0] == ggml_type_size(gv->type) &&
                                    (gv->nb[1] & 3u) == 0u && (gv->nb[2] & 3u) == 0u &&
                                    agx_tensor_gpu_va(gv) != 0ull) {
                                    const int32_t egc = st->exec_idx_map.get(q_gate_t);
                                    if (egc > (int32_t) e && !consumed[(size_t) egc] && epi_fn < 5) {
                                        epi_fset[epi_fn++] = egc;
                                        q_gate_t           = gv;
                                        qg_custom_nb1      = (uint32_t) gv->nb[2];
                                        qg_custom_nb2      = (uint32_t) gv->nb[1];
                                    } else if (egc >= 0 && egc < (int32_t) e) {
                                        const agx_va_range gvr = tensor_va_range(gv);
                                        if (can_absorb_prev(egc, e, &gvr, 1, e_abs_sig)) {
                                            e_abs_qgc     = egc;
                                            q_gate_t      = gv;
                                            qg_custom_nb1 = (uint32_t) gv->nb[2];
                                            qg_custom_nb2 = (uint32_t) gv->nb[1];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Wave 12: Absorb preceding single-use `rel_table = MUL_MAT(rel_bias_v, rc2)` directly into
            // PASS_MODE=3 Br=32 via tile-local 2-pass 8x8 MMA (`AGX_ATTN_FLAG_INLINE_REL_BIAS`),
            // eliminating 22.5-29.0 GB F32 rel_table DRAM traffic + 48 slow BF16 GEMMs + 48 barriers!
            const struct ggml_tensor * inl_rb_w   = nullptr;
            const struct ggml_tensor * inl_rc_x   = nullptr;
            int32_t                    e_abs_tb2  = -1;
            uint32_t                   inl_wtype  = 0u;
            bool                       inl_ok_epi = false;
            bool                       inl_ok_raw = false;
            if (!no_fusion && rel_table && rel_pos && B == 1 &&
                agx_kv_hybrid_will_use_prefill_br32(node)) {
                float fa_max_bias = 0.0f, fa_softcap = 0.0f;
                std::memcpy(&fa_max_bias, (const float *) node->op_params + 1, sizeof(float));
                std::memcpy(&fa_softcap,  (const float *) node->op_params + 2, sizeof(float));
                const struct ggml_tensor * tb2 = strip_reshape(rel_table);
                if (fa_max_bias == 0.0f && fa_softcap == 0.0f && tb2 && tb2->op == GGML_OP_MUL_MAT &&
                    chain_uses_exact(rel_table, tb2, 1u) && tb2->src[0] && tb2->src[1]) {
                    const struct ggml_tensor * rb_w = tb2->src[0];
                    const struct ggml_tensor * rc_x = tb2->src[1];
                    const uint32_t wt = (rb_w->type == GGML_TYPE_F32)  ? 0u :
                                        (rb_w->type == GGML_TYPE_F16)  ? 1u :
                                        (rb_w->type == GGML_TYPE_BF16) ? 2u : 99u;
                    const uint64_t rb_va = agx_tensor_gpu_va(rb_w);
                    const uint64_t rc_va = agx_tensor_gpu_va(rc_x);
                    if (wt <= 2u && rb_va != 0ull && rc_va != 0ull &&
                        (rb_va & 3ull) == 0ull && (rb_w->nb[1] & 3u) == 0u && (rc_va & 3ull) == 0ull &&
                        rb_w->nb[0] == ggml_type_size(rb_w->type) &&
                        rb_w->ne[0] >= 4 && rb_w->ne[0] <= 32 && (rb_w->ne[0] & 3) == 0 &&
                        rb_w->ne[1] == rel_table->ne[0] && rb_w->ne[2] == 1 && rb_w->ne[3] == 1 &&
                        rc_x->type == GGML_TYPE_F32 && ggml_is_contiguous(rc_x) &&
                        rc_x->ne[0] == rb_w->ne[0] &&
                        ggml_nelements(rc_x) == rb_w->ne[0] * Hq * N) {
                        const int32_t e_tb2 = st->exec_idx_map.get(tb2);
                        const agx_va_range inl_ins[2] = { tensor_va_range(rb_w), tensor_va_range(rc_x) };
                        const bool ok_raw = can_absorb_prev(e_tb2, e, inl_ins, 2);
                        const bool ok_epi = ok_raw || (e_abs_sig >= 0 && can_absorb_prev(e_tb2, e, inl_ins, 2, e_abs_sig));
                        if (ok_raw || ok_epi) {
                            inl_rb_w   = rb_w;
                            inl_rc_x   = rc_x;
                            e_abs_tb2  = e_tb2;
                            inl_wtype  = wt;
                            inl_ok_raw = ok_raw;
                            inl_ok_epi = ok_epi;
                        }
                    }
                }
            }

            // Try with epilogue + inline rel first; fall back gracefully so inline rel never blocks faepi or kv_bounds!
            bool fa_committed = false;
            const bool try_epi_passes[4] = { true,  true,  false, false };
            const bool try_inl_passes[4] = { true,  false, true,  false };
            for (int fpass = (only_epi != 0u ? 0 : 2); fpass < 4 && !fa_committed; ++fpass) {
                const bool with_epi = try_epi_passes[fpass];
                const bool with_inl = try_inl_passes[fpass];
                if (with_epi && only_epi == 0u) continue;
                if (with_inl && !(with_epi ? inl_ok_epi : inl_ok_raw)) continue;
                const uint32_t cur_flags = (with_epi ? only_epi : 0u)
                                         | (bounds_va != 0ull ? AGX_ATTN_FLAG_KV_BOUNDS : 0u)
                                         | (with_inl ? AGX_ATTN_FLAG_INLINE_REL_BIAS : 0u);
                if (cur_flags == 0u && !qsa_idx) continue;

                struct ggml_tensor * tail_n = with_epi ? epi_tail : node;
                const struct ggml_tensor * cur_qg = with_epi ? q_gate_t : nullptr;
                const int fn = with_epi ? epi_fn : 1;

                const bool fa_base_va_ok =
                    agx_tensor_gpu_va(tail_n) != 0ull &&
                    va_disjoint(tail_n, q) && va_disjoint(tail_n, k) && va_disjoint(tail_n, v) &&
                    (qsa_idx != nullptr || va_disjoint(tail_n, mask)) && va_disjoint(tail_n, sinks) &&
                    (with_inl ? (va_disjoint(tail_n, inl_rb_w) && va_disjoint(tail_n, inl_rc_x))
                              : va_disjoint(tail_n, rel_table)) &&
                    va_disjoint(tail_n, rel_pos);
                const bool fa_va_ok = fa_base_va_ok &&
                    ((qg_custom_nb1 == 0u && cur_qg && cur_qg->type == tail_n->type)
                         ? va_same_or_disjoint(tail_n, cur_qg)
                         : va_disjoint(tail_n, cur_qg));

                if (fa_va_ok) {
                    agx_va_range fa_ins[10];
                    int32_t      fa_prods[10];
                    int n_fa_ins = 0;
                    fa_ins[n_fa_ins] = tensor_va_range(q); fa_prods[n_fa_ins++] = tensor_prod_idx(q);
                    fa_ins[n_fa_ins] = tensor_va_range(k); fa_prods[n_fa_ins++] = tensor_prod_idx(k);
                    fa_ins[n_fa_ins] = tensor_va_range(v); fa_prods[n_fa_ins++] = tensor_prod_idx(v);
                    if (qsa_idx) {
                        fa_ins[n_fa_ins]   = agx_va_range{ qsa_idx->idx_va, qsa_idx->idx_va + (uint64_t) qsa_idx->idx_bytes };
                        fa_prods[n_fa_ins++] = -1;
                    } else if (mask) {
                        fa_ins[n_fa_ins] = tensor_va_range(mask); fa_prods[n_fa_ins++] = tensor_prod_idx(mask);
                    }
                    if (sinks)     { fa_ins[n_fa_ins] = tensor_va_range(sinks);     fa_prods[n_fa_ins++] = tensor_prod_idx(sinks); }
                    if (with_inl) {
                        fa_ins[n_fa_ins] = tensor_va_range(inl_rb_w); fa_prods[n_fa_ins++] = tensor_prod_idx(inl_rb_w);
                        fa_ins[n_fa_ins] = tensor_va_range(inl_rc_x); fa_prods[n_fa_ins++] = tensor_prod_idx(inl_rc_x);
                    } else if (rel_table) {
                        fa_ins[n_fa_ins] = tensor_va_range(rel_table); fa_prods[n_fa_ins++] = tensor_prod_idx(rel_table);
                    }
                    if (rel_pos)   { fa_ins[n_fa_ins] = tensor_va_range(rel_pos);   fa_prods[n_fa_ins++] = tensor_prod_idx(rel_pos); }
                    if (cur_qg)    { fa_ins[n_fa_ins] = tensor_va_range(cur_qg);    fa_prods[n_fa_ins++] = tensor_prod_idx(cur_qg); }

                    agx_va_range fa_extra[1];
                    int n_fa_extra = 0;
                    if (cur_qg && tensor_prod_idx(cur_qg) >= (int32_t) e) {
                        fa_extra[n_fa_extra++] = tensor_va_range(cur_qg);
                    }

                    agx_va_range fa_out_r  = tensor_va_range(tail_n);
                    int32_t      fa_out_ex = st->exec_idx_map.get(tail_n);
                    const int32_t fa_anc = find_safe_anchor(epi_fset, fn, fa_ins, fa_prods, n_fa_ins,
                                                            fa_extra, n_fa_extra, &fa_out_r, &fa_out_ex, 1);
                    if (fa_anc >= 0) {
                        if (with_epi && e_abs_sig >= 0) {
                            anchors[(size_t) e_abs_sig].cnt = 0u;
                            consumed[(size_t) e_abs_sig]    = 1u;
                        }
                        if (with_epi && e_abs_qgc >= 0) {
                            anchors[(size_t) e_abs_qgc].cnt = 0u;
                            consumed[(size_t) e_abs_qgc]    = 1u;
                        }
                        if (with_inl && e_abs_tb2 >= 0) {
                            anchors[(size_t) e_abs_tb2].cnt = 0u;
                            consumed[(size_t) e_abs_tb2]    = 1u;
                        }
                        const size_t elem_B    = sizeof(float);
                        const size_t slice_B   = (size_t) (D * Hq * N) * elem_B;
                        const size_t qg_elem_B = cur_qg ? ggml_type_size(cur_qg->type) : 4u;
                        const size_t qg_slice  = (qg_custom_nb1 != 0u)
                            ? ((size_t) qg_custom_nb1 * (size_t) N)
                            : ((size_t) (D * Hq * N) * qg_elem_B);

                        agx_exec_item it{};
                        it.kind              = qsa_idx ? ITEM_FA_D256_SPARSE : ITEM_FLASH_ATTN;
                        it.node              = node;
                        it.nodes_covered     = (uint32_t) fn + ((with_epi && e_abs_sig >= 0) ? 1u : 0u)
                                             + ((with_epi && e_abs_qgc >= 0) ? 1u : 0u) + (with_inl ? 1u : 0u);
                        it.uses_attn_scratch = qsa_idx != nullptr || agx_kv_hybrid_ggml_flash_attn_uses_scratch(node);
                        if (qsa_idx) {
                            it.va0 = qsa_idx->idx_va;
                            it.u0  = qsa_idx->k_sel;
                            it.u1  = (qsa_idx->idx_nb1 << 1u) | (qsa_idx->idx_is_u16 & 1u);
                        }
                        it.fa_epi.extra_flags  = cur_flags;
                        it.fa_epi.out_va       = agx_tensor_gpu_va(tail_n);
                        it.fa_epi.out_nb3      = (uint64_t) slice_B;
                        it.fa_epi.q_gate_va    = cur_qg ? agx_tensor_gpu_va(cur_qg) : 0ull;
                        it.fa_epi.q_gate_nb3   = (uint64_t) qg_slice;
                        it.fa_epi.kv_bounds_va = bounds_va;
                        if (with_inl) {
                            it.fa_epi.inline_rel_bias_va = agx_tensor_gpu_va(inl_rb_w);
                            it.fa_epi.inline_rcur_va     = agx_tensor_gpu_va(inl_rc_x);
                            it.fa_epi.inline_n_rel       = (uint32_t) inl_rb_w->ne[0];
                            it.fa_epi.inline_bias_wtype  = inl_wtype;
                            it.fa_epi.inline_bias_nb1    = (uint32_t) inl_rb_w->nb[1];
                        } else if (with_epi && qg_custom_nb1 != 0u) {
                            it.fa_epi.inline_n_rel       = qg_custom_nb1;
                            it.fa_epi.inline_bias_nb1    = qg_custom_nb2;
                        }
                        for (int r = 0; r < n_fa_ins; ++r) it.add_read(fa_ins[r]);
                        if (bounds_va != 0ull) it.add_read(bounds_r);
                        it.add_write(fa_out_r);
                        commit_single_item(fa_anc, epi_fset, fn, it);
                        if (with_epi) {
                            g_fa_epi++;
                            if (did_fwht)  st->stats.fused_fwht_hits++;
                            if (did_qgate) { st->stats.fused_sig_mul_hits++; g_sig_mul++; }
                        }
                        if (qsa_idx) g_fa_sp++;
                        if (with_inl) g_inl_rel++;
                        fa_committed = true;
                    }
                }

                // Wave 9 Dual-VA Redirect Rescue (`faepi: 12 -> 48/48`):
                // Rescues missed faepi when (a) `tail_n` (`um`) reused `Qcur`/`kq_b`/`rel_table`/`Rcur` freed VA
                // (`!fa_base_va_ok`, 36/48 visits!) via `out_redir_r` + `wo` `ITEM_GEMM_REDIRECT(va1=out_redir_r.beg)`,
                // and/or (b) `wqkv_gate` (`eqg > e`) reused freed VA via `qg_redir_r`!
                if (!fa_committed && with_epi && st->redirect_tmp_bo &&
                    agx_tensor_gpu_va(tail_n) != 0ull) {
                    const int32_t eqg_cand = (did_qgate && e_abs_sig < 0 && cur_qg &&
                                              st->use_map.get(cur_qg) == 1u && can_gemm_redirect(cur_qg))
                                           ? st->exec_idx_map.get(cur_qg) : -1;
                    const bool need_qg_redir = (eqg_cand > (int32_t) e && !consumed[(size_t) eqg_cand]);

                    struct ggml_tensor * wo_cand = next_single_use_compute(tail_n, false);
                    int32_t e_wo = -1;
                    bool can_out_redir = false;
                    if (wo_cand && can_gemm_redirect(wo_cand) && wo_cand->src[1] &&
                        strip_reshape(wo_cand->src[1]) == tail_n &&
                        chain_uses_exact(wo_cand->src[1], tail_n) &&
                        ggml_is_contiguous(wo_cand->src[1]) &&
                        wo_cand->src[1]->view_offs == 0 &&
                        ggml_nbytes(tail_n) <= redir_slot_cap_B) {
                        e_wo = st->exec_idx_map.get(wo_cand);
                        if (e_wo > (int32_t) e && !consumed[(size_t) e_wo]) {
                            can_out_redir = true;
                        }
                    }

                    for (int opass = (fa_base_va_ok && need_qg_redir ? 0 : 1); opass < 2 && !fa_committed; ++opass) {
                        const bool use_out_redir = (opass == 1);
                        if (use_out_redir && !can_out_redir) break;
                        if (!use_out_redir && !need_qg_redir) continue;

                        int32_t r_fset[6];
                        int r_fn = 0;
                        for (int k = 0; k < fn; ++k) r_fset[r_fn++] = epi_fset[k];
                        if (need_qg_redir) r_fset[r_fn++] = eqg_cand;

                        agx_va_range r_ins[12];
                        int32_t      r_prods[12];
                        int n_r_ins = 0;
                        r_ins[n_r_ins] = tensor_va_range(q);               r_prods[n_r_ins++] = tensor_prod_idx(q);
                        r_ins[n_r_ins] = tensor_va_range(k);               r_prods[n_r_ins++] = tensor_prod_idx(k);
                        r_ins[n_r_ins] = tensor_va_range(v);               r_prods[n_r_ins++] = tensor_prod_idx(v);
                        if (qsa_idx) {
                            r_ins[n_r_ins]   = agx_va_range{ qsa_idx->idx_va, qsa_idx->idx_va + (uint64_t) qsa_idx->idx_bytes };
                            r_prods[n_r_ins++] = -1;
                        } else if (mask) {
                            r_ins[n_r_ins] = tensor_va_range(mask); r_prods[n_r_ins++] = tensor_prod_idx(mask);
                        }
                        if (sinks)     { r_ins[n_r_ins] = tensor_va_range(sinks);     r_prods[n_r_ins++] = tensor_prod_idx(sinks); }
                        if (with_inl) {
                            r_ins[n_r_ins] = tensor_va_range(inl_rb_w); r_prods[n_r_ins++] = tensor_prod_idx(inl_rb_w);
                            r_ins[n_r_ins] = tensor_va_range(inl_rc_x); r_prods[n_r_ins++] = tensor_prod_idx(inl_rc_x);
                        } else if (rel_table) {
                            r_ins[n_r_ins] = tensor_va_range(rel_table); r_prods[n_r_ins++] = tensor_prod_idx(rel_table);
                        }
                        if (rel_pos)   { r_ins[n_r_ins] = tensor_va_range(rel_pos);   r_prods[n_r_ins++] = tensor_prod_idx(rel_pos); }

                        agx_va_range r_extra[2];
                        int n_r_extra = 0;
                        if (need_qg_redir) {
                            r_ins[n_r_ins] = tensor_va_range(cur_qg->src[0]); r_prods[n_r_ins++] = tensor_prod_idx(cur_qg->src[0]);
                            r_ins[n_r_ins] = tensor_va_range(cur_qg->src[1]); r_prods[n_r_ins++] = tensor_prod_idx(cur_qg->src[1]);
                            r_extra[n_r_extra++] = tensor_va_range(cur_qg->src[0]);
                            r_extra[n_r_extra++] = tensor_va_range(cur_qg->src[1]);
                        } else if (cur_qg) {
                            r_ins[n_r_ins] = tensor_va_range(cur_qg); r_prods[n_r_ins++] = tensor_prod_idx(cur_qg);
                            if (tensor_prod_idx(cur_qg) >= (int32_t) e) {
                                r_extra[n_r_extra++] = tensor_va_range(cur_qg);
                            }
                        }

                        agx_va_range fa_out_r  = tensor_va_range(tail_n);
                        int32_t      fa_out_ex = st->exec_idx_map.get(tail_n);
                        const int32_t r_anc = find_safe_anchor(
                            r_fset, r_fn, r_ins, r_prods, n_r_ins,
                            r_extra, n_r_extra,
                            use_out_redir ? nullptr : &fa_out_r,
                            use_out_redir ? nullptr : &fa_out_ex,
                            use_out_redir ? 0 : 1);
                        if (r_anc < 0) continue;
                        if (use_out_redir && r_anc >= e_wo) continue;

                        agx_va_range out_redir_r = { 0, 0 };
                        agx_va_range qg_redir_r  = { 0, 0 };
                        int out_slot = -1;
                        bool slots_ok = true;
                        if (use_out_redir) {
                            slots_ok = try_reserve_redir_slot((size_t) r_anc, (size_t) e_wo,
                                                              ggml_nbytes(tail_n), &out_redir_r, &out_slot);
                        }
                        if (slots_ok && need_qg_redir) {
                            slots_ok = try_reserve_redir_slot((size_t) r_anc, (size_t) r_anc,
                                                              ggml_nbytes(cur_qg), &qg_redir_r);
                            if (!slots_ok && out_slot >= 0) {
                                unlock_redir_slot(out_slot, (size_t) r_anc, (size_t) e_wo);
                            }
                        }
                        if (!slots_ok) continue;

                        if (!need_qg_redir && e_abs_sig >= 0) {
                            anchors[(size_t) e_abs_sig].cnt = 0u;
                            consumed[(size_t) e_abs_sig]    = 1u;
                        }
                        if (!need_qg_redir && e_abs_qgc >= 0) {
                            anchors[(size_t) e_abs_qgc].cnt = 0u;
                            consumed[(size_t) e_abs_qgc]    = 1u;
                        }
                        if (with_inl && e_abs_tb2 >= 0) {
                            anchors[(size_t) e_abs_tb2].cnt = 0u;
                            consumed[(size_t) e_abs_tb2]    = 1u;
                        }
                        const size_t slice_B   = (size_t) (D * Hq * N) * sizeof(float);
                        const size_t qg_elem_B = cur_qg ? ggml_type_size(cur_qg->type) : 4u;
                        const size_t qg_slice  = (qg_custom_nb1 != 0u && !need_qg_redir)
                            ? ((size_t) qg_custom_nb1 * (size_t) N)
                            : ((size_t) (D * Hq * N) * qg_elem_B);
                        const uint32_t sbeg    = (uint32_t) st->items.size();
                        uint32_t scnt = 0u;

                        if (need_qg_redir) {
                            agx_exec_item git{};
                            git.kind          = ITEM_GEMM_REDIRECT;
                            git.node          = const_cast<struct ggml_tensor *>(cur_qg);
                            git.va0           = qg_redir_r.beg;
                            git.nodes_covered = 1u;
                            git.add_read(tensor_va_range(cur_qg->src[0]));
                            git.add_read(tensor_va_range(cur_qg->src[1]));
                            git.add_write(qg_redir_r);
                            st->items.push_back(git);
                            scnt++;
                        }

                        agx_exec_item it{};
                        it.kind              = qsa_idx ? ITEM_FA_D256_SPARSE : ITEM_FLASH_ATTN;
                        it.node              = node;
                        it.nodes_covered     = (uint32_t) fn + ((!need_qg_redir && e_abs_sig >= 0) ? 1u : 0u)
                                             + ((!need_qg_redir && e_abs_qgc >= 0) ? 1u : 0u) + (with_inl ? 1u : 0u);
                        it.uses_attn_scratch = qsa_idx != nullptr || agx_kv_hybrid_ggml_flash_attn_uses_scratch(node);
                        if (qsa_idx) {
                            it.va0 = qsa_idx->idx_va;
                            it.u0  = qsa_idx->k_sel;
                            it.u1  = (qsa_idx->idx_nb1 << 1u) | (qsa_idx->idx_is_u16 & 1u);
                        }
                        it.fa_epi.extra_flags  = cur_flags;
                        it.fa_epi.out_va       = use_out_redir ? out_redir_r.beg : agx_tensor_gpu_va(tail_n);
                        it.fa_epi.out_nb3      = (uint64_t) slice_B;
                        it.fa_epi.q_gate_va    = need_qg_redir ? qg_redir_r.beg : (cur_qg ? agx_tensor_gpu_va(cur_qg) : 0ull);
                        it.fa_epi.q_gate_nb3   = (uint64_t) qg_slice;
                        it.fa_epi.kv_bounds_va = bounds_va;
                        if (with_inl) {
                            it.fa_epi.inline_rel_bias_va = agx_tensor_gpu_va(inl_rb_w);
                            it.fa_epi.inline_rcur_va     = agx_tensor_gpu_va(inl_rc_x);
                            it.fa_epi.inline_n_rel       = (uint32_t) inl_rb_w->ne[0];
                            it.fa_epi.inline_bias_wtype  = inl_wtype;
                            it.fa_epi.inline_bias_nb1    = (uint32_t) inl_rb_w->nb[1];
                        } else if (!need_qg_redir && qg_custom_nb1 != 0u) {
                            it.fa_epi.inline_n_rel       = qg_custom_nb1;
                            it.fa_epi.inline_bias_nb1    = qg_custom_nb2;
                        }
                        it.add_read(tensor_va_range(q));
                        it.add_read(tensor_va_range(k));
                        it.add_read(tensor_va_range(v));
                        if (qsa_idx)   it.add_read(agx_va_range{ qsa_idx->idx_va, qsa_idx->idx_va + (uint64_t) qsa_idx->idx_bytes });
                        else if (mask) it.add_read(tensor_va_range(mask));
                        if (sinks)     it.add_read(tensor_va_range(sinks));
                        if (with_inl) {
                            it.add_read(tensor_va_range(inl_rb_w));
                            it.add_read(tensor_va_range(inl_rc_x));
                        } else if (rel_table) {
                            it.add_read(tensor_va_range(rel_table));
                        }
                        if (rel_pos)   it.add_read(tensor_va_range(rel_pos));
                        if (need_qg_redir)  it.add_read(qg_redir_r);
                        else if (cur_qg)    it.add_read(tensor_va_range(cur_qg));
                        if (bounds_va != 0ull) it.add_read(bounds_r);
                        it.add_write(use_out_redir ? out_redir_r : fa_out_r);
                        st->items.push_back(it);
                        scnt++;

                        anchors[(size_t) r_anc] = { sbeg, scnt };
                        for (int k = 0; k < r_fn; ++k) consumed[(size_t) r_fset[k]] = 1u;

                        if (use_out_redir) {
                            agx_exec_item wo_it{};
                            wo_it.kind          = ITEM_GEMM_REDIRECT;
                            wo_it.node          = wo_cand;
                            wo_it.va0           = 0ull;
                            wo_it.va1           = out_redir_r.beg;
                            wo_it.nodes_covered = 1u;
                            wo_it.add_read(tensor_va_range(wo_cand->src[0]));
                            wo_it.add_read(out_redir_r);
                            wo_it.add_write(tensor_va_range(wo_cand));
                            const uint32_t wo_idx = (uint32_t) st->items.size();
                            st->items.push_back(wo_it);
                            anchors[(size_t) e_wo]  = { wo_idx, 1u };
                            consumed[(size_t) e_wo] = 1u;
                            g_redir++;
                        }
                        if (need_qg_redir) g_redir++;
                        g_fa_epi++;
                        if (qsa_idx) g_fa_sp++;
                        if (with_inl) g_inl_rel++;
                        if (did_fwht)  st->stats.fused_fwht_hits++;
                        if (did_qgate) { st->stats.fused_sig_mul_hits++; g_sig_mul++; }
                        fa_committed = true;
                    }
                }
            }
            if (fa_committed) continue;
        }

        // --------------------------------------------------------------------
        // Fusion 15 (Wave 11 NEW): Multi-Column Batched vec4 F32 SET_ROWS
        //   Collapses DSpark build_layer_inp_dev()'s 4 consecutive strided F32 SET_ROWS
        //   (4 scalar dispatches + 3 STRONG_USC barriers) into 1 vectorized vec4 dispatch!
        // --------------------------------------------------------------------
        if (!no_fusion &&
            node->op == GGML_OP_SET_ROWS && node->type == GGML_TYPE_F32 &&
            node->src[0] && node->src[1] && node->src[0]->type == GGML_TYPE_F32 &&
            node->ne[2] == 1 && node->ne[3] == 1 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1) {
            const struct ggml_tensor * s0    = node->src[0];
            const struct ggml_tensor * ids_t = node->src[1];
            const int64_t  ne0    = s0->ne[0];
            const int64_t  ne1    = s0->ne[1];
            const uint64_t d_nb1  = (uint64_t) node->nb[1];
            const uint64_t row_B  = (uint64_t) ne0 * sizeof(float);
            const uint64_t ids_va = agx_tensor_gpu_va(ids_t);
            const uint64_t s0_va  = agx_tensor_gpu_va(s0);
            const uint64_t d0_va  = agx_tensor_gpu_va(node);
            if (ne0 > 0 && ne1 > 0 && (ne0 & 3) == 0 && d_nb1 >= row_B && (d_nb1 & 15ull) == 0ull &&
                ids_va != 0ull && s0_va != 0ull && d0_va != 0ull &&
                ((s0_va | d0_va) & 15ull) == 0ull && (s0->nb[1] & 15u) == 0u &&
                va_disjoint(s0, node) && va_disjoint(ids_t, node)) {
                struct ggml_tensor * batch[4] = { node, nullptr, nullptr, nullptr };
                uint64_t s_vas[4]  = { s0_va, 0ull, 0ull, 0ull };
                uint64_t d_vas[4]  = { d0_va, 0ull, 0ull, 0ull };
                uint32_t s_nb1s[4] = { (uint32_t) s0->nb[1], 0u, 0u, 0u };
                int nb = 1;

                auto dst_cols_disjoint = [&](const struct ggml_tensor * a, uint64_t a_va,
                                             const struct ggml_tensor * b, uint64_t b_va) -> bool {
                    if (!va_range_overlap(tensor_va_range(a), tensor_va_range(b))) return true;
                    const uint64_t lo   = std::min(a_va, b_va);
                    const uint64_t hi   = std::max(a_va, b_va);
                    const uint64_t diff = hi - lo;
                    return diff >= row_B && (diff + row_B) <= d_nb1;
                };

                for (size_t k = 1u; k < 4u && e + k < n_exec; ++k) {
                    if (consumed[e + k]) break;
                    struct ggml_tensor * cand = cgraph->nodes[st->exec_nodes[e + k]];
                    if (!cand || cand->op != GGML_OP_SET_ROWS || cand->type != GGML_TYPE_F32 ||
                        !cand->src[0] || !cand->src[1] || cand->src[0]->type != GGML_TYPE_F32 ||
                        cand->ne[2] != 1 || cand->ne[3] != 1 ||
                        cand->src[0]->ne[0] != ne0 || cand->src[0]->ne[1] != ne1 ||
                        cand->src[0]->ne[2] != 1 || cand->src[0]->ne[3] != 1 ||
                        (uint64_t) cand->nb[1] != d_nb1 ||
                        cand->src[1]->type != ids_t->type || cand->src[1]->nb[0] != ids_t->nb[0] ||
                        cand->src[1]->ne[1] != 1 || cand->src[1]->ne[2] != 1 ||
                        agx_tensor_gpu_va(cand->src[1]) != ids_va) {
                        break;
                    }
                    const uint64_t sk_va = agx_tensor_gpu_va(cand->src[0]);
                    const uint64_t dk_va = agx_tensor_gpu_va(cand);
                    if (!sk_va || !dk_va || ((sk_va | dk_va) & 15ull) != 0ull || (cand->src[0]->nb[1] & 15u) != 0u) {
                        break;
                    }
                    if (!va_disjoint(cand->src[0], cand) || !va_disjoint(ids_t, cand)) {
                        break;
                    }
                    bool pair_ok = true;
                    for (int j = 0; j < nb; ++j) {
                        if (!va_disjoint(cand->src[0], batch[j]) ||
                            !va_disjoint(batch[j]->src[0], cand) ||
                            !dst_cols_disjoint(batch[j], d_vas[j], cand, dk_va)) {
                            pair_ok = false;
                            break;
                        }
                    }
                    if (!pair_ok) break;
                    batch[nb]  = cand;
                    s_vas[nb]  = sk_va;
                    d_vas[nb]  = dk_va;
                    s_nb1s[nb] = (uint32_t) cand->src[0]->nb[1];
                    ++nb;
                }

                if (nb >= 2) {
                    set_rows_push pc{};
                    pc.src_va       = s_vas[0];
                    pc.ids_va       = ids_va;
                    pc.dst_va       = d_vas[0];
                    pc.ne0          = (uint32_t) ne0;
                    pc.ne1          = (uint32_t) ne1;
                    pc.ne2          = 1u;
                    pc.ne3          = 1u;
                    pc.s_nb1        = s_nb1s[0];
                    pc.i_nb0        = (uint32_t) ids_t->nb[0];
                    pc.i_ne1        = 1u;
                    pc.i_ne2        = 1u;
                    pc.d_nb1        = (uint32_t) d_nb1;
                    pc.dst_type     = 5u;
                    pc.ids_is_i64   = (ids_t->type == GGML_TYPE_I64) ? 1u : 0u;
                    pc.n_batch_srcs = (uint32_t) nb;
                    pc.src1_va      = s_vas[1];
                    pc.src2_va      = s_vas[2];
                    pc.src3_va      = s_vas[3];
                    pc.dst1_va      = d_vas[1];
                    pc.dst2_va      = d_vas[2];
                    pc.dst3_va      = d_vas[3];
                    pc.s1_nb1       = s_nb1s[1];
                    pc.s2_nb1       = s_nb1s[2];
                    pc.s3_nb1       = s_nb1s[3];
                    uint32_t min_d_ne1 = (uint32_t) batch[0]->ne[1];
                    for (int j = 1; j < nb; ++j) {
                        min_d_ne1 = std::min<uint32_t>(min_d_ne1, (uint32_t) batch[j]->ne[1]);
                    }
                    pc.d_ne1        = min_d_ne1;

                    int32_t fset[4];
                    agx_exec_item it{};
                    it.kind          = ITEM_SET_ROWS_BATCH;
                    it.gx            = ((pc.ne0 >> 2u) + 255u) / 256u;
                    it.gy            = pc.ne1;
                    it.gz            = 1u;
                    it.nodes_covered = (uint32_t) nb;
                    it.add_read(tensor_va_range(ids_t));
                    for (int j = 0; j < nb; ++j) {
                        fset[j] = (int32_t) (e + (size_t) j);
                        it.add_read(tensor_va_range(batch[j]->src[0]));
                        it.add_write(tensor_va_range(batch[j]));
                    }
                    it.set_push(pc);
                    commit_single_item((int32_t) e, fset, nb, it);
                    g_sr_batch++;
                    continue;
                }
            }
        }

        // Default: emit plain single-node generic item at anchor `e`
        {
            const bool is_topk_par =
                (node->op == GGML_OP_ARGMAX && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
                 ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
                 node->src[0]->ne[0] >= 4096 && ggml_nrows(node->src[0]) >= 1 && ggml_nrows(node->src[0]) <= 16) ||
                (node->op == GGML_OP_TOP_K && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
                 ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
                 node->src[0]->ne[0] >= 4096 && node->ne[0] >= 1 && node->ne[0] <= 32 &&
                 ggml_nrows(node->src[0]) >= 1 && ggml_nrows(node->src[0]) <= 16);
            agx_exec_item it{};
            it.kind               = ITEM_GENERIC_NODE;
            it.node               = node;
            it.nodes_covered      = 1u;
            it.uses_moe_scratch   = (node->op == GGML_OP_MUL_MAT_ID);
            it.uses_attn_scratch  = (node->op == GGML_OP_FLASH_ATTN_EXT) &&
                                    agx_kv_hybrid_ggml_flash_attn_uses_scratch(node);
            it.uses_alias_scratch = is_topk_par;
            for (uint8_t r = 0; r < raw_vas[e].nr; ++r) it.add_read(raw_vas[e].r[r]);
            it.add_write(raw_vas[e].w);
            const uint32_t idx = (uint32_t) st->items.size();
            st->items.push_back(it);
            anchors[e] = { idx, 1u };
        }
    }

    // Compact items in original anchor program order (with Wave-0 mask bounds pre-items first)
    st->ordered_items.clear();
    st->ordered_items.reserve(pre_items.size() + st->items.size());
    for (const auto & pit : pre_items) {
        st->ordered_items.push_back(pit);
    }
    for (size_t e = 0; e < n_exec; ++e) {
        const auto & sl = anchors[e];
        for (uint32_t k = 0; k < sl.cnt; ++k) {
            st->ordered_items.push_back(st->items[sl.beg + k]);
        }
    }
    const size_t n_items = st->ordered_items.size();

    // ------------------------------------------------------------------------
    // Phase B: Exact VA-Dependency Wave Scheduler (RAW + WAR + WAW + Scratch!)
    //   Preserves 100% of ggml_gallocr VA reuse while batching independent ops
    //   into waves -> 1 STRONG_USC barrier per wave instead of per node!
    // ------------------------------------------------------------------------
    auto & sched_order = st->scratch_sched_order;
    sched_order.resize(n_items);
    auto & wave_off = st->scratch_wave_off;
    wave_off.clear();
    uint32_t num_waves = 0u;

    if (force_barrier || n_items <= 2u) {
        for (size_t u = 0; u < n_items; ++u) sched_order[u] = (uint32_t) u;
        num_waves = (uint32_t) n_items;
        wave_off.resize(num_waves + 1u);
        for (uint32_t w = 0u; w <= num_waves; ++w) wave_off[w] = w;
    } else {
        // 1. Build sorted disjoint union of all written VA ranges so read-only weights are skipped in O(log W)
        auto & all_w = st->scratch_all_w;
        all_w.clear();
        all_w.reserve(n_items + 16u);
        for (size_t u = 0; u < n_items; ++u) {
            const auto & it = st->ordered_items[u];
            for (uint8_t w = 0; w < it.n_writes; ++w) {
                all_w.push_back(it.writes[w]);
            }
        }
        std::sort(all_w.begin(), all_w.end(), [](const agx_va_range & a, const agx_va_range & b) {
            return a.beg < b.beg || (a.beg == b.beg && a.end < b.end);
        });
        auto & w_union = st->scratch_w_union;
        w_union.clear();
        w_union.reserve(64u);
        for (const auto & r : all_w) {
            if (!w_union.empty() && r.beg <= w_union.back().end) {
                if (r.end > w_union.back().end) w_union.back().end = r.end;
            } else {
                w_union.push_back(r);
            }
        }
        auto overlaps_any_write = [&](agx_va_range q) -> bool {
            if (q.beg >= q.end || w_union.empty()) return false;
            size_t lo = 0, hi = w_union.size();
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1u);
                if (w_union[mid].end <= q.beg) lo = mid + 1u;
                else hi = mid;
            }
            return lo < w_union.size() && w_union[lo].beg < q.end;
        };

        // 2. Exact ASAP level computation over RAW + WAR + WAW + internal-scratch DAG
        auto & item_lvl = st->scratch_item_lvl;
        item_lvl.assign(n_items, 0u);
        std::vector<agx_interval_lvl> active_writes;
        std::vector<agx_interval_lvl> active_reads;
        active_writes.reserve(128u);
        active_reads.reserve(128u);
        int32_t last_moe_lvl   = -1;
        int32_t last_attn_lvl  = -1;
        int32_t last_alias_lvl = -1;
        uint32_t max_lvl = 0u;

        for (size_t u = 0; u < n_items; ++u) {
            const auto & it = st->ordered_items[u];
            uint32_t lv = 0u;
            if (it.uses_moe_scratch   && last_moe_lvl   >= 0) lv = std::max(lv, (uint32_t) last_moe_lvl   + 1u);
            if (it.uses_attn_scratch  && last_attn_lvl  >= 0) lv = std::max(lv, (uint32_t) last_attn_lvl  + 1u);
            if (it.uses_alias_scratch && last_alias_lvl >= 0) lv = std::max(lv, (uint32_t) last_alias_lvl + 1u);

            // RAW: any dynamic read overlapping an active write
            for (uint8_t r = 0; r < it.n_reads; ++r) {
                if (!overlaps_any_write(it.reads[r])) continue;
                bool hit = false;
                uint32_t pl = query_interval_max_lvl(active_writes, it.reads[r], &hit);
                if (hit) lv = std::max(lv, pl + 1u);
            }
            // WAW & WAR: any write overlapping an active write or active read
            for (uint8_t w = 0; w < it.n_writes; ++w) {
                bool hit = false;
                uint32_t pl = query_interval_max_lvl(active_writes, it.writes[w], &hit);
                if (hit) lv = std::max(lv, pl + 1u);
                uint32_t rl = query_interval_max_lvl(active_reads, it.writes[w], &hit);
                if (hit) lv = std::max(lv, rl + 1u);
            }

            item_lvl[u] = lv;
            if (lv > max_lvl) max_lvl = lv;

            if (it.uses_moe_scratch)   last_moe_lvl   = (int32_t) lv;
            if (it.uses_attn_scratch)  last_attn_lvl  = (int32_t) lv;
            if (it.uses_alias_scratch) last_alias_lvl = (int32_t) lv;

            for (uint8_t r = 0; r < it.n_reads; ++r) {
                if (!overlaps_any_write(it.reads[r])) continue;
                insert_interval_lvl(active_reads, it.reads[r], lv);
            }
            for (uint8_t w = 0; w < it.n_writes; ++w) {
                insert_interval_lvl(active_writes, it.writes[w], lv);
                prune_contained_intervals(active_reads, it.writes[w], lv);
            }
        }

        // 3. Stable counting sort into wave order, preserving exact [wave_off[w], wave_off[w+1]) bounds
        num_waves = max_lvl + 1u;
        wave_off.assign(num_waves + 1u, 0u);
        for (size_t u = 0; u < n_items; ++u) wave_off[item_lvl[u] + 1u]++;
        for (uint32_t w = 1u; w <= num_waves; ++w) wave_off[w] += wave_off[w - 1u];
        auto & bucket_cur = st->scratch_bucket_cur;
        bucket_cur = wave_off;
        for (size_t u = 0; u < n_items; ++u) {
            sched_order[bucket_cur[item_lvl[u]]++] = (uint32_t) u;
        }
        // Within each wave, place single-dispatch items before multi-dispatch items (e.g. ITEM_FUSED_MOE)
        // so single-dispatch work overlaps concurrently with MoE bucketing before MoE's internal barrier!
        auto is_multi_disp = [&](uint32_t u) -> bool {
            const auto & it = st->ordered_items[u];
            return it.alias_flags != 0u ||
                   it.kind == ITEM_FUSED_MOE ||
                   it.kind == ITEM_DSPARK_MARKOV_W4 ||
                   (it.kind == ITEM_GENERIC_NODE && it.node && it.node->op == GGML_OP_MUL_MAT_ID);
        };
        for (uint32_t w = 0u; w < num_waves; ++w) {
            const uint32_t wb = wave_off[w];
            const uint32_t we = wave_off[w + 1u];
            if (we - wb > 1u) {
                std::stable_partition(sched_order.begin() + wb, sched_order.begin() + we,
                                      [&](uint32_t u) { return !is_multi_disp(u); });
            }
        }
        st->stats.wave_sched_waves += num_waves;
    }

    // ------------------------------------------------------------------------
    // Phase C: Single-CDM-Stream Dispatch Loop with Live Hazard Safety Net
    // ------------------------------------------------------------------------
    // Pre-size shared alias-trampoline BO ONCE before encoding the CDM stream so
    // its GPU VA never moves mid-submission!
    size_t max_alias_tmp_B = 0u;
    int64_t graph_max_tokens = 0;
    for (size_t u = 0; u < n_items; ++u) {
        const auto & it = st->ordered_items[u];
        if (it.alias_tmp_need_B > max_alias_tmp_B) {
            max_alias_tmp_B = it.alias_tmp_need_B;
        }
        if (it.node && it.node->ne[1] > graph_max_tokens) {
            graph_max_tokens = it.node->ne[1];
        }
    }
    if (graph_max_tokens > st->max_batch_tokens) {
        // Drain any in-flight async work before dispatching a larger batch so
        // downstream runners (MoE / GEMM / FA) never free an in-flight scratch BO.
        if (agx_cdm_in_flight_point(stream) != 0) {
            agx_cdm_wait(stream, nullptr);
        }
        st->max_batch_tokens = graph_max_tokens;
    }
    if (max_alias_tmp_B > 0u && (!st->alias_tmp_bo || max_alias_tmp_B > st->alias_tmp_cap_B)) {
        agx_wait_and_free_bo(ctx, st->alias_tmp_bo);
        const uint32_t aflags = (max_alias_tmp_B <= 24u * 1024u * 1024u)
            ? (AGX_BO_SLC_PIN | AGX_BO_WRITEBACK)
            : (AGX_BO_SLC_STREAM | AGX_BO_WRITEBACK);
        st->alias_tmp_bo = agx_bo_alloc(ctx->drm, max_alias_tmp_B, aflags, "ge-alias-tmp");
        if (!st->alias_tmp_bo) { st->alias_tmp_cap_B = 0; return GGML_STATUS_FAILED; }
        st->alias_tmp_cap_B = max_alias_tmp_B;
    }

    auto emit_f32_copy = [&](uint64_t src_va, uint64_t dst_va, uint32_t n_floats, agx_barrier_mode bm) -> bool {
        cpy_cast_push cpc{};
        cpc.src_va = src_va;
        cpc.dst_va = dst_va;
        cpc.ne0    = n_floats; cpc.ne1 = 1u; cpc.ne2 = 1u; cpc.ne3 = 1u;
        cpc.d_ne0  = n_floats; cpc.d_ne1 = 1u; cpc.d_ne2 = 1u; cpc.d_ne3 = 1u;
        cpc.s_nb0  = 4u; cpc.s_nb1 = n_floats * 4u; cpc.s_nb2 = cpc.s_nb1; cpc.s_nb3 = cpc.s_nb1;
        cpc.d_nb0  = 4u; cpc.d_nb1 = n_floats * 4u; cpc.d_nb2 = cpc.d_nb1; cpc.d_nb3 = cpc.d_nb1;
        cpc.src_type = 0u;
        cpc.dst_type = 0u;
        cpc.total    = n_floats;
        const bool v4_cp = ((n_floats & 3u) == 0u) && (((src_va | dst_va) & 15ull) == 0ull);
        cpc.d_is_linear  = v4_cp ? 2u : 1u;
        return agx_cdm_dispatch(stream, st->k_cpy_cast,
                                v4_cp ? (((n_floats >> 2u) + 255u) / 256u) : ((n_floats + 255u) / 256u),
                                1u, 1u, &cpc, sizeof(cpc), bm);
    };

    auto & dirty_vas = st->scratch_dirty_vas;
    auto & read_vas  = st->scratch_read_vas;
    dirty_vas.clear();
    read_vas.clear();
    dirty_vas.reserve(64);
    read_vas.reserve(128);
    bool has_dispatched     = false;
    bool used_moe_scratch   = false;
    bool used_attn_scratch  = false;
    bool used_alias_scratch = false;

    auto item_hazard = [&](const agx_exec_item & it, bool * out_strong, bool * out_war) {
        bool ns = force_barrier;
        bool nw = false;
        if (!ns && has_dispatched) {
            if ((it.uses_moe_scratch   && used_moe_scratch) ||
                (it.uses_attn_scratch  && used_attn_scratch) ||
                (it.uses_alias_scratch && used_alias_scratch)) {
                ns = true;
            }
            for (uint8_t r = 0; !ns && r < it.n_reads; ++r) {
                if (ranges_overlap(dirty_vas, it.reads[r])) ns = true;
            }
            for (uint8_t w = 0; !ns && w < it.n_writes; ++w) {
                if (ranges_overlap(dirty_vas, it.writes[w])) {
                    ns = true;
                } else if (ranges_overlap(read_vas, it.writes[w])) {
                    nw = true;
                }
            }
        }
        *out_strong = ns;
        *out_war    = nw;
    };

    auto ensure_item_ready = [&](const agx_exec_item & it, bool wave_bar_already_emitted) {
        bool need_strong   = false;
        bool need_weak_war = false;
        item_hazard(it, &need_strong, &need_weak_war);
        if (need_strong && has_dispatched) {
            agx_cdm_barrier_usc(stream);
            dirty_vas.clear();
            read_vas.clear();
            used_moe_scratch   = false;
            used_attn_scratch  = false;
            used_alias_scratch = false;
        } else if (need_weak_war && has_dispatched) {
            // Pure WAR hazard (zero RAW / WAW / scratch conflict): 0x60000160 WFI ordering-only
            // barrier ensures all prior readers finish before this write; dirty_vas & scratch
            // stay intact so every future RAW/WAW still receives a full STRONG_USC cache flush!
            agx_cdm_barrier_wfi(stream);
            read_vas.clear();
            g_wfi_bar++;
        } else if (has_dispatched && !wave_bar_already_emitted) {
            st->stats.barriers_elided++;
        }
    };

    auto record_item_dispatch = [&](const agx_exec_item & it) {
        has_dispatched = true;
        for (uint8_t r = 0; r < it.n_reads; ++r)  read_vas.push_back(it.reads[r]);
        for (uint8_t w = 0; w < it.n_writes; ++w) dirty_vas.push_back(it.writes[w]);
        if (it.uses_moe_scratch)   used_moe_scratch   = true;
        if (it.uses_attn_scratch)  used_attn_scratch  = true;
        if (it.uses_alias_scratch) used_alias_scratch = true;
        if (__builtin_expect(agx_cdm_hazard_check_enabled(), 0)) {
            agx_cdm_buf_access r_acc[12] = {};
            agx_cdm_buf_access w_acc[6]  = {};
            const uint32_t nr = std::min<uint32_t>(it.n_reads, 12u);
            const uint32_t nw = std::min<uint32_t>(it.n_writes, 6u);
            for (uint32_t r = 0u; r < nr; ++r) {
                r_acc[r] = { it.reads[r].beg, (it.reads[r].end > it.reads[r].beg) ? (it.reads[r].end - it.reads[r].beg) : 0ull };
            }
            for (uint32_t w = 0u; w < nw; ++w) {
                w_acc[w] = { it.writes[w].beg, (it.writes[w].end > it.writes[w].beg) ? (it.writes[w].end - it.writes[w].beg) : 0ull };
            }
            agx_cdm_assert_disjoint(stream, r_acc, nr, w_acc, nw,
                                    (it.node && it.node->name[0]) ? it.node->name : "exec_item");
        }
    };

    enum agx_stage_prof_cat : uint8_t {
        SP_GEMM_WQ_QGATE = 0,
        SP_GEMM_WK_WV,
        SP_GEMM_WREL,
        SP_GEMM_WO,
        SP_GEMM_ROUTER,
        SP_GEMM_OTHER,
        SP_MOE_CVT_X,
        SP_MOE_FUSED,
        SP_MOE_REDUCE_SCONV,
        SP_FA_SWA,
        SP_FA_FULL,
        SP_QKV_PREP_SCONV_FWHT_KV,
        SP_CTRL_DOWN_UP,
        SP_DEPTH_MIX_RMS,
        SP_ROUTER_TOPK,
        SP_OTHER_GENERIC,
        SP_COUNT
    };
    static const char * k_sp_names[SP_COUNT] = {
        "Dense GEMM: Wq/QGate (N=3072)",
        "Dense GEMM: Wk/Wv (N=1024)",
        "Dense GEMM: W_rel (N=768)",
        "Dense GEMM: Wo (N=2304, K=3072)",
        "Dense GEMM: Router (N=128)",
        "Dense GEMM: LM Head / Other",
        "MoE cvt_x",
        "MoE fused (bucket + s2 + s3)",
        "MoE reduce + sconv",
        "FlashAttn (SWA)",
        "FlashAttn (Full)",
        "QKV prep + sconv + FWHT + KV store",
        "ctrl_norm_down + ctrl_up_mix",
        "depth_mix + RMSNorm",
        "router_topk_norm",
        "other generic ops",
    };
    uint64_t sp_ns[SP_COUNT]  = {};
    uint32_t sp_cnt[SP_COUNT] = {};
    uint64_t sp_total_ns      = 0u;
    int64_t  sp_n_tokens      = 0;
    struct sp_other_gemm_entry {
        int64_t  K, N;
        uint32_t cnt;
        uint64_t ns;
        char     sample[64];
    };
    sp_other_gemm_entry sp_og[16] = {};
    int                 sp_n_og   = 0;

    auto classify_stage_item = [&](const agx_exec_item & it) -> agx_stage_prof_cat {
        auto classify_gemm = [](const struct ggml_tensor * nd) -> agx_stage_prof_cat {
            if (!nd || !nd->src[0]) return SP_GEMM_OTHER;
            const struct ggml_tensor * w = nd->src[0];
            const char * wn = w->name;
            if (wn[0]) {
                if (std::strstr(wn, "attn_q.weight") || std::strstr(wn, "attn_q_gate") || std::strstr(wn, "wqkv_gate"))
                    return SP_GEMM_WQ_QGATE;
                if (std::strstr(wn, "attn_k.weight") || std::strstr(wn, "attn_v.weight"))
                    return SP_GEMM_WK_WV;
                if (std::strstr(wn, "attn_rel.weight") || std::strstr(wn, "attn_rel_proj"))
                    return SP_GEMM_WREL;
                if (std::strstr(wn, "attn_output.weight"))
                    return SP_GEMM_WO;
                if (std::strstr(wn, "ffn_gate_inp.weight"))
                    return SP_GEMM_ROUTER;
            }
            const int64_t K = w->ne[0];
            const int64_t N = w->ne[1];
            if (N == 3072 || N == 6144)           return SP_GEMM_WQ_QGATE;
            if (N == 1024 && K == 2304)           return SP_GEMM_WK_WV;
            if (N == 768  && K == 2304)           return SP_GEMM_WREL;
            if (N == 2304 && K == 3072)           return SP_GEMM_WO;
            if (N == 128  && K == 2304)           return SP_GEMM_ROUTER;
            return SP_GEMM_OTHER;
        };
        auto classify_fa = [](const struct ggml_tensor * nd) -> agx_stage_prof_cat {
            if (!nd) return SP_FA_FULL;
            auto has_swa = [](const struct ggml_tensor * t) -> bool {
                for (int depth = 0; t && depth < 4; ++depth, t = t->view_src) {
                    if (t->name[0] && std::strstr(t->name, "swa") != nullptr) return true;
                }
                return false;
            };
            if (has_swa(nd->src[7]) || has_swa(nd->src[3]) || has_swa(nd->src[1])) {
                return SP_FA_SWA;
            }
            return SP_FA_FULL;
        };
        switch (it.kind) {
            case ITEM_GEMM_REDIRECT:
            case ITEM_GEMM_EPILOGUE:
                return classify_gemm(it.node);
            case ITEM_MOE_CVT_X:
                return SP_MOE_CVT_X;
            case ITEM_FUSED_MOE:
            case ITEM_SHEXP_GU_SILU:
            case ITEM_SHEXP_DOWN_GATED:
                return SP_MOE_FUSED;
            case ITEM_MOE_REDUCE_SCONV:
            case ITEM_MOE_WSUM:
                return SP_MOE_REDUCE_SCONV;
            case ITEM_FLASH_ATTN:
            case ITEM_FA_D256_SPARSE:
                return classify_fa(it.node);
            case ITEM_PREP_STORE:
            case ITEM_SSM_CONV:
            case ITEM_FULL_SHORTCONV:
            case ITEM_SCONV_PREP_STORE:
            case ITEM_GDN_CONV_PREP:
            case ITEM_GDN_WY:
            case ITEM_QSA_PREP:
            case ITEM_QSA_INDEX_SELECT:
            case ITEM_SET_ROWS_BATCH:
            case ITEM_FA_MASK_BOUNDS:
            case ITEM_REL_BIAS:
            case ITEM_REL_SAVE_TMP:
                return SP_QKV_PREP_SCONV_FWHT_KV;
            case ITEM_CTRL_NORM_DOWN:
            case ITEM_CTRL_UP_MIX:
            case ITEM_CTRL_NORM_CAT:
            case ITEM_CTRL_MIX:
                return SP_CTRL_DOWN_UP;
            case ITEM_MIX_ATTN:
            case ITEM_ROW_REDUCE:
            case ITEM_HC_POST_NORM:
                return SP_DEPTH_MIX_RMS;
            case ITEM_ROUTER_TOPK:
            case ITEM_ROUTER_GEMM_TOP8:
                return SP_ROUTER_TOPK;
            case ITEM_GENERIC_NODE: {
                const struct ggml_tensor * nd = it.node;
                if (!nd) return SP_OTHER_GENERIC;
                switch (nd->op) {
                    case GGML_OP_MUL_MAT:
                        if (!no_fusion && ggml_get_op_params_i32(nd, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                            nd->src[1] && nd->src[1]->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(nd->src[1]) &&
                            (nd->src[1]->ne[0] == 64 || nd->src[1]->ne[0] == 128)) {
                            return SP_QKV_PREP_SCONV_FWHT_KV;
                        }
                        return classify_gemm(nd);
                    case GGML_OP_MUL_MAT_ID:
                        return SP_MOE_FUSED;
                    case GGML_OP_FLASH_ATTN_EXT:
                        return classify_fa(nd);
                    case GGML_OP_SET_ROWS:
                    case GGML_OP_SSM_CONV:
                    case GGML_OP_ROPE:
                        return SP_QKV_PREP_SCONV_FWHT_KV;
                    case GGML_OP_RMS_NORM:
                    case GGML_OP_NORM:
                    case GGML_OP_L2_NORM:
                        return SP_DEPTH_MIX_RMS;
                    case GGML_OP_TOP_K:
                    case GGML_OP_ARGSORT:
                        return SP_ROUTER_TOPK;
                    default:
                        return SP_OTHER_GENERIC;
                }
            }
            default:
                return SP_OTHER_GENERIC;
        }
    };

    // Wave-aware barrier coalescing (Wave 14): scan all items in wave w up-front so a WAR-only item
    // followed by a RAW/WAW/scratch item in the same wave emits ONE STRONG_USC instead of WFI + STRONG_USC!
    for (uint32_t w = 0u; w < num_waves; ++w) {
        const uint32_t wbeg = wave_off[w];
        const uint32_t wend = wave_off[w + 1u];
        if (wbeg >= wend) continue;

        bool wave_bar_emitted = false;
        if (has_dispatched && !force_barrier) {
            bool wave_strong = false;
            bool wave_war    = false;
            for (uint32_t k = wbeg; k < wend && !wave_strong; ++k) {
                bool ns = false, nw = false;
                item_hazard(st->ordered_items[sched_order[k]], &ns, &nw);
                wave_strong |= ns;
                wave_war    |= nw;
            }
            if (wave_strong) {
                agx_cdm_barrier_usc(stream);
                dirty_vas.clear();
                read_vas.clear();
                used_moe_scratch   = false;
                used_attn_scratch  = false;
                used_alias_scratch = false;
                wave_bar_emitted   = true;
            } else if (wave_war) {
                agx_cdm_barrier_wfi(stream);
                read_vas.clear();
                g_wfi_bar++;
                wave_bar_emitted = true;
            }
        }

        for (size_t idx = wbeg; idx < wend; ++idx) {
        const agx_exec_item & it = st->ordered_items[sched_order[idx]];
        ensure_item_ready(it, wave_bar_emitted && idx == wbeg);

        bool ok = false;
        switch (it.kind) {
            case ITEM_PREP_STORE:
                ok = agx_cdm_dispatch(stream, st->k_prep_norm_fwht_store, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_GLU:
                ok = agx_cdm_dispatch(stream, st->k_glu, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_SOFTCAP: {
                auto * eng = agx_graph_exec_get_inkling2(ctx);
                ok = eng && agx_inkling2_dispatch_softcap_argmax(eng, stream, it.va0, it.va1, 0ull,
                                                                 it.u0, it.u0, it.u1, it.f0, false, AGX_BARRIER_NONE);
            } break;

            case ITEM_CTRL_NORM_CAT:
                ok = agx_cdm_dispatch(stream, st->k_ctrl_norm_cat, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_CTRL_MIX: {
                ctrl_mix_push cpc{};
                std::memcpy(&cpc, it.push, sizeof(cpc));
                const uint32_t c_nb0 = cpc.cur_nb0 ? cpc.cur_nb0 : 1u;
                const uint32_t c_nb1 = cpc.cur_nb1 ? cpc.cur_nb1 : cpc.n_embd;
                const uint32_t m_nb0 = cpc.msg_nb0 ? cpc.msg_nb0 : 1u;
                const uint32_t m_nb1 = cpc.msg_nb1 ? cpc.msg_nb1 : cpc.n_embd;
                const bool v4_norm = (cpc.mode != 1u) && (cpc.norm_w_va != 0ull) &&
                                     ((cpc.n_embd & 3u) == 0u) &&
                                     (c_nb0 == 1u) && ((c_nb1 & 3u) == 0u) &&
                                     (m_nb0 == 1u) && ((m_nb1 & 3u) == 0u) &&
                                     (((cpc.cur_va | cpc.msg_va | cpc.out_va | cpc.forget_va | cpc.gain_va | cpc.norm_w_va) & 15ull) == 0ull);
                const agx_kernel * k = get_k_ctrl_mix(ctx, st, v4_norm ? 0u : 1u);
                ok = k && agx_cdm_dispatch(stream, k, it.gx, it.gy, it.gz,
                                           it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_CTRL_NORM_DOWN: {
                extern uint32_t agx_w45_pp_mask(void);
                const agx_kernel * k = ((agx_w45_pp_mask() & 2u) != 0u) ? st->k_ctrl_norm_down_w45 : st->k_ctrl_norm_down;
                ok = agx_cdm_dispatch(stream, k, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_CTRL_UP_MIX:
                ok = agx_cdm_dispatch(stream, st->k_ctrl_up_mix, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_ROW_REDUCE:
                ok = agx_cdm_dispatch(stream, st->k_row_reduce, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_BIN_OP:
                ok = agx_cdm_dispatch(stream, st->k_bin_op, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_UNARY_OP:
                ok = agx_cdm_dispatch(stream, st->k_unary_op, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_DSV4_HC_POST:
                if (!st->k_dsv4_hc_post && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_dsv4_hc_post = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_dsv4_hc_post", k_glsl_dsv4_hc_post, o);
                }
                ok = st->k_dsv4_hc_post && agx_cdm_dispatch(stream, st->k_dsv4_hc_post, it.gx, it.gy, it.gz,
                                                            it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_HC_POST_NORM: {
                hc_post_norm_push hpc{};
                std::memcpy(&hpc, it.push, sizeof(hpc));
                const uint32_t hc_mode = (hpc.flags & 8u) ? 2u : ((hpc.flags & 4u) ? 1u : 0u);
                if (!st->k_hc_post_norm[hc_mode] && ctx->compiler) {
                    static const char * k_hc_names[3] = {
                        "agx_ge_hc_post_norm_4wg_v4",
                        "agx_ge_hc_post_norm_1wg_v4",
                        "agx_ge_hc_post_norm_2p_v4",
                    };
                    agx_compile_opts o;
                    o.defines.push_back(std::string("HC_MODE=") + std::to_string(hc_mode));
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_hc_post_norm[hc_mode] = agx_compiler_compile_glsl(ctx->compiler, k_hc_names[hc_mode], k_glsl_hc_post_norm, o);
                }
                ok = st->k_hc_post_norm[hc_mode] && agx_cdm_dispatch(stream, st->k_hc_post_norm[hc_mode], it.gx, it.gy, it.gz,
                                                                     it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_GEMM_EPILOGUE: {
                if (!agx_gemm_init(ctx)) return GGML_STATUS_FAILED;
                agx_gemm_desc desc{};
                std::memcpy(&desc, it.push, sizeof(desc));
                desc.post_barrier = AGX_BARRIER_NONE;
                ok = agx_gemm_dispatch(ctx, stream, desc);
            } break;

            case ITEM_ROUTER_GEMM_TOP8: {
                router_gemm_top8_push rpc{};
                std::memcpy(&rpc, it.push, sizeof(rpc));
                const uint32_t rtr_idx = (rpc.n_tokens <= 1u) ? 0u : ((rpc.n_tokens <= 4u) ? 1u : 2u);
                if (!st->k_router_gemm_top8_grp[rtr_idx] && ctx->compiler) {
                    static const uint32_t k_rtr_max_m[3] = { 1u, 4u, 8u };
                    static const char *   k_rtr_names[3] = {
                        "agx_ge_router_gemm_top8_m1_v5",
                        "agx_ge_router_gemm_top8_m4_v5",
                        "agx_ge_router_gemm_top8_m8_v5",
                    };
                    agx_compile_opts o;
                    o.defines.push_back(std::string("RTR_MAX_M=") + std::to_string(k_rtr_max_m[rtr_idx]));
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_router_gemm_top8_grp[rtr_idx] = agx_compiler_compile_glsl(ctx->compiler, k_rtr_names[rtr_idx],
                                                                                    k_glsl_router_gemm_top8_grp, o);
                }
                ok = st->k_router_gemm_top8_grp[rtr_idx] && agx_cdm_dispatch(stream, st->k_router_gemm_top8_grp[rtr_idx],
                                                                             it.gx, it.gy, it.gz,
                                                                             it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_SHEXP_GU_SILU: {
                shexp_gu_silu_push spc{};
                std::memcpy(&spc, it.push, sizeof(spc));
                const uint32_t sm_idx = (spc.M >= 1u && spc.M <= 4u) ? (spc.M - 1u) : 4u;
                if (!st->k_shexp_gu_silu[sm_idx] && ctx->compiler) {
                    static const uint32_t k_sm_vals[5]  = { 1u, 2u, 3u, 4u, 8u };
                    static const char *   k_sgu_names[5] = {
                        "agx_ge_shexp_gu_silu_m1_v2",
                        "agx_ge_shexp_gu_silu_m2_v2",
                        "agx_ge_shexp_gu_silu_m3_v2",
                        "agx_ge_shexp_gu_silu_m4_v2",
                        "agx_ge_shexp_gu_silu_m8_v2",
                    };
                    agx_compile_opts o;
                    o.defines.push_back(std::string("SHEXP_M=") + std::to_string(k_sm_vals[sm_idx]));
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_shexp_gu_silu[sm_idx] = agx_compiler_compile_glsl(ctx->compiler, k_sgu_names[sm_idx], k_glsl_shexp_gu_silu, o);
                }
                ok = st->k_shexp_gu_silu[sm_idx] && agx_cdm_dispatch(stream, st->k_shexp_gu_silu[sm_idx], it.gx, it.gy, it.gz,
                                                                     it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_SHEXP_DOWN_GATED: {
                shexp_down_gated_push dpc{};
                std::memcpy(&dpc, it.push, sizeof(dpc));
                const uint32_t sm_idx = (dpc.M >= 1u && dpc.M <= 4u) ? (dpc.M - 1u) : 4u;
                if (!st->k_shexp_down_gated[sm_idx] && ctx->compiler) {
                    static const uint32_t k_sm_vals[5]   = { 1u, 2u, 3u, 4u, 8u };
                    static const char *   k_sdn_names[5] = {
                        "agx_ge_shexp_down_gated_m1_v2",
                        "agx_ge_shexp_down_gated_m2_v2",
                        "agx_ge_shexp_down_gated_m3_v2",
                        "agx_ge_shexp_down_gated_m4_v2",
                        "agx_ge_shexp_down_gated_m8_v2",
                    };
                    agx_compile_opts o;
                    o.defines.push_back(std::string("SHEXP_M=") + std::to_string(k_sm_vals[sm_idx]));
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_shexp_down_gated[sm_idx] = agx_compiler_compile_glsl(ctx->compiler, k_sdn_names[sm_idx], k_glsl_shexp_down_gated, o);
                }
                ok = st->k_shexp_down_gated[sm_idx] && agx_cdm_dispatch(stream, st->k_shexp_down_gated[sm_idx], it.gx, it.gy, it.gz,
                                                                        it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_QSA_PREP:
                if (!st->k_qsa_prep && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_qsa_prep = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_qsa_prep", k_glsl_qsa_prep, o);
                }
                ok = st->k_qsa_prep && agx_cdm_dispatch(stream, st->k_qsa_prep, it.gx, it.gy, it.gz,
                                                        it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_GATED_DELTA_NET:
                if (!st->k_gated_delta_net && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_gated_delta_net = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_gated_delta_net", k_glsl_gated_delta_net, o);
                }
                ok = st->k_gated_delta_net && agx_cdm_dispatch(stream, st->k_gated_delta_net, it.gx, it.gy, it.gz,
                                                               it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_GDN_S128: {
                gdn_s128_push gpc{};
                std::memcpy(&gpc, it.push, sizeof(gpc));
                const bool use_m1 = (gpc.n_tokens == 1u) && ((gpc.flags_pack & (1u << 18u)) == 0u);
                const uint32_t gdn_mode = use_m1 ? 0u : 1u;
                if (!st->k_gdn_s128_norm_gated[gdn_mode] && ctx->compiler) {
                    static const char * k_gdn_names[2] = {
                        "agx_ge_gdn_s128_m1_v4",
                        "agx_ge_gdn_s128_mn_v5",
                    };
                    agx_compile_opts o;
                    o.defines.push_back(std::string("GDN_MODE=") + std::to_string(gdn_mode));
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_gdn_s128_norm_gated[gdn_mode] = agx_compiler_compile_glsl(ctx->compiler, k_gdn_names[gdn_mode], k_glsl_gdn_s128_norm_gated, o);
                }
                ok = st->k_gdn_s128_norm_gated[gdn_mode] && agx_cdm_dispatch(stream, st->k_gdn_s128_norm_gated[gdn_mode], it.gx, it.gy, it.gz,
                                                                             it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_GDN_CONV_PREP:
                if (!st->k_gdn_conv_prep && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_gdn_conv_prep = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_gdn_conv_prep", k_glsl_gdn_conv_prep, o);
                }
                ok = st->k_gdn_conv_prep && agx_cdm_dispatch(stream, st->k_gdn_conv_prep, it.gx, it.gy, it.gz,
                                                             it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_GDN_WY: {
                if (!st->k_gdn_wy[0] && ctx->compiler) {
                    agx_compile_opts o0;
                    o0.defines.push_back("PASS_STAGE=0");
                    o0.push_constant_bytes = sizeof(gdn_wy_push);
                    o0.is_hot_kernel       = true;
                    o0.strict_zero_spill   = false;
                    st->k_gdn_wy[0] = agx_compiler_compile_file(ctx->compiler, "agx_ge_gdn_wy_s0", "gdn_wy_chunk.comp", o0);
                }
                if (!st->k_gdn_wy[1] && ctx->compiler) {
                    agx_compile_opts o1;
                    o1.defines.push_back("PASS_STAGE=1");
                    o1.push_constant_bytes = sizeof(gdn_wy_push);
                    o1.is_hot_kernel       = true;
                    o1.strict_zero_spill   = false;
                    st->k_gdn_wy[1] = agx_compiler_compile_file(ctx->compiler, "agx_ge_gdn_wy_s1", "gdn_wy_chunk.comp", o1);
                }
                ok = st->k_gdn_wy[0] && st->k_gdn_wy[1] &&
                     agx_cdm_dispatch(stream, st->k_gdn_wy[0], it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_STRONG_USC) &&
                     agx_cdm_dispatch(stream, st->k_gdn_wy[1], it.gy, it.gz, 1u,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
            } break;

            case ITEM_QSA_INDEX_SELECT:
                if (!st->k_qsa_index_select && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_qsa_index_select = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_qsa_index_select", k_glsl_qsa_index_select, o);
                }
                ok = st->k_qsa_index_select && agx_cdm_dispatch(stream, st->k_qsa_index_select, it.gx, it.gy, it.gz,
                                                                it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_FA_D256_SPARSE: {
                if (!ctx->kv_hybrid_state) {
                    agx_kv_hybrid_config kcfg;
                    kcfg.n_slots = 48;
                    kcfg.max_full_tokens = 4096;
                    ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
                    if (!ctx->kv_hybrid_state) return GGML_STATUS_FAILED;
                }
                extern bool agx_kv_hybrid_dispatch_fa_d256_sparse_mma(
                    agx_kv_hybrid_pool *, agx_cdm_stream *, const struct ggml_tensor *,
                    const agx_ggml_flash_attn_epi *, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, agx_barrier_mode);
                const uint32_t idx_nb1    = it.u1 >> 1u;
                const uint32_t idx_is_u16 = it.u1 & 1u;
                const uint32_t n_tok_b    = (uint32_t) it.node->src[0]->ne[1];
                ok = agx_kv_hybrid_dispatch_fa_d256_sparse_mma(
                    static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state),
                    stream, it.node, &it.fa_epi,
                    it.va0, it.u0, idx_nb1, 0u, idx_nb1 * n_tok_b, idx_is_u16, AGX_BARRIER_NONE);
            } break;

            case ITEM_LIGHTNING_INDEXER:
                if (it.u0 != 0u) {
                    if (!st->k_lightning_indexer_mma && ctx->compiler) {
                        agx_compile_opts o;
                        o.is_hot_kernel = true;
                        o.strict_zero_spill = false;
                        st->k_lightning_indexer_mma = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_lightning_indexer_mma", k_glsl_lightning_indexer_mma, o);
                    }
                    ok = st->k_lightning_indexer_mma && agx_cdm_dispatch(stream, st->k_lightning_indexer_mma, it.gx, it.gy, it.gz,
                                                                         it.push, it.push_bytes, AGX_BARRIER_NONE);
                } else {
                    if (!st->k_lightning_indexer && ctx->compiler) {
                        agx_compile_opts o;
                        o.is_hot_kernel = true;
                        o.strict_zero_spill = false;
                        st->k_lightning_indexer = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_lightning_indexer", k_glsl_lightning_indexer, o);
                    }
                    ok = st->k_lightning_indexer && agx_cdm_dispatch(stream, st->k_lightning_indexer, it.gx, it.gy, it.gz,
                                                                     it.push, it.push_bytes, AGX_BARRIER_NONE);
                }
                break;

            case ITEM_TOP_K_MASK:
                if (!st->k_top_k_mask && ctx->compiler) {
                    agx_compile_opts o;
                    o.is_hot_kernel = true;
                    o.strict_zero_spill = false;
                    st->k_top_k_mask = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_top_k_mask", k_glsl_top_k_mask, o);
                }
                ok = st->k_top_k_mask && agx_cdm_dispatch(stream, st->k_top_k_mask, it.gx, it.gy, it.gz,
                                                          it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_MIX_ATTN: {
                mix_attn_push mpc{};
                std::memcpy(&mpc, it.push, sizeof(mpc));
                const bool fused_q4 = (mpc.n_queries <= 4u) && ((mpc.n_embd & 3u) == 0u) &&
                                      (((mpc.states_va | mpc.extra_va | mpc.queries_va) & 15ull) == 0ull);
                uint32_t mix_mode = 4u;
                if (fused_q4) {
                    if      (mpc.n_queries == 1u && (mpc.norm_flags & 2u) != 0u) mix_mode = 0u;
                    else if (mpc.n_queries == 2u && (mpc.norm_flags & 2u) != 0u) mix_mode = 1u;
                    else if (mpc.n_queries == 3u && (mpc.norm_flags & 2u) != 0u) mix_mode = 2u;
                    else                                                         mix_mode = 3u;
                }
                const agx_kernel * k_mix = get_k_mix_attn(ctx, st, mix_mode);
                if (!k_mix) {
                    ok = false;
                } else if (it.alias_flags != 0u) {
                    if ((it.alias_flags & 1u) != 0u) {
                        const uint64_t final_out_va = mpc.out_va;
                        mpc.out_va = st->alias_tmp_bo->gpu_va;
                        ok = agx_cdm_dispatch(stream, k_mix, it.gx, it.gy, it.gz,
                                              &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC);
                        if (ok) {
                            ok = emit_f32_copy(st->alias_tmp_bo->gpu_va, final_out_va, it.alias_floats0, AGX_BARRIER_NONE);
                        }
                    } else {
                        uint64_t orig_vas[3] = { mpc.out_va, mpc.out1_va, mpc.out2_va };
                        uint64_t tmp_vas[3]  = {};
                        uint32_t slot = 0u;
                        for (uint32_t qj = 0u; qj < 3u; ++qj) {
                            if ((it.alias_flags & (2u << qj)) != 0u) {
                                tmp_vas[qj] = st->alias_tmp_bo->gpu_va + (uint64_t) slot * it.alias_tmp_off_B;
                                slot++;
                                if      (qj == 0u) mpc.out_va  = tmp_vas[qj];
                                else if (qj == 1u) mpc.out1_va = tmp_vas[qj];
                                else               mpc.out2_va = tmp_vas[qj];
                            }
                        }
                        ok = agx_cdm_dispatch(stream, k_mix, it.gx, it.gy, it.gz,
                                              &mpc, sizeof(mpc), AGX_BARRIER_STRONG_USC);
                        for (uint32_t qj = 0u; ok && qj < 3u; ++qj) {
                            if ((it.alias_flags & (2u << qj)) != 0u) {
                                ok = emit_f32_copy(tmp_vas[qj], orig_vas[qj], it.alias_floats0, AGX_BARRIER_NONE);
                            }
                        }
                    }
                } else {
                    ok = agx_cdm_dispatch(stream, k_mix, it.gx, it.gy, it.gz,
                                          it.push, it.push_bytes, AGX_BARRIER_NONE);
                }
            } break;

            case ITEM_MOE_WSUM:
                ok = agx_cdm_dispatch(stream, st->k_moe_wsum, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_SSM_CONV:
                ok = agx_cdm_dispatch(stream, st->k_ssm_conv, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_FULL_SHORTCONV:
                if (it.alias_flags != 0u) {
                    full_shortconv_push pc{};
                    std::memcpy(&pc, it.push, sizeof(pc));
                    const uint64_t final_dst_va = pc.dst_va;
                    pc.dst_va = st->alias_tmp_bo->gpu_va;
                    ok = agx_cdm_dispatch(stream, st->k_full_shortconv, it.gx, it.gy, it.gz,
                                          &pc, sizeof(pc), AGX_BARRIER_STRONG_USC);
                    if (ok) {
                        ok = emit_f32_copy(st->alias_tmp_bo->gpu_va, final_dst_va, it.alias_floats0, AGX_BARRIER_NONE);
                    }
                } else {
                    ok = agx_cdm_dispatch(stream, st->k_full_shortconv, it.gx, it.gy, it.gz,
                                          it.push, it.push_bytes, AGX_BARRIER_NONE);
                }
                break;

            case ITEM_SCONV_PREP_STORE:
                ok = agx_cdm_dispatch(stream, st->k_sconv_prep_store, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_FA_MASK_BOUNDS:
                ok = agx_cdm_dispatch(stream, st->k_fa_mask_bounds, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_FLASH_ATTN: {
                if (!ctx->kv_hybrid_state) {
                    agx_kv_hybrid_config kcfg;
                    kcfg.n_slots = 48;
                    kcfg.max_full_tokens = 4096;
                    ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
                    if (!ctx->kv_hybrid_state) return GGML_STATUS_FAILED;
                }
                ok = agx_kv_hybrid_dispatch_ggml_flash_attn_ext(
                    static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state),
                    stream, it.node, &it.fa_epi, AGX_BARRIER_NONE);
            } break;

            case ITEM_GEMM_REDIRECT: {
                if (!agx_gemm_init(ctx)) return GGML_STATUS_FAILED;
                ok = dispatch_gemm_to_va(ctx, stream, it.node, it.va0, it.va1, AGX_BARRIER_NONE);
            } break;

            case ITEM_SET_ROWS_BATCH:
                ok = agx_cdm_dispatch(stream, st->k_set_rows, it.gx, it.gy, it.gz,
                                      it.push, it.push_bytes, AGX_BARRIER_NONE);
                break;

            case ITEM_ROUTER_TOPK:
                if (it.alias_flags & 1u) {
                    router_topk_norm_push rpc{};
                    std::memcpy(&rpc, it.push, sizeof(rpc));
                    const uint64_t orig_w_va = rpc.w_dst_va;
                    rpc.w_dst_va = st->alias_tmp_bo->gpu_va;
                    ok = agx_cdm_dispatch(stream, st->k_router_topk_norm, it.gx, it.gy, it.gz,
                                          &rpc, sizeof(rpc), AGX_BARRIER_STRONG_USC);
                    if (ok) {
                        ok = emit_f32_copy(st->alias_tmp_bo->gpu_va, orig_w_va, it.alias_floats0, AGX_BARRIER_NONE);
                    }
                } else {
                    ok = agx_cdm_dispatch(stream, st->k_router_topk_norm, it.gx, it.gy, it.gz,
                                          it.push, it.push_bytes, AGX_BARRIER_NONE);
                }
                break;

            case ITEM_REL_SAVE_TMP:
                ok = emit_f32_copy(it.va0, st->alias_tmp_bo->gpu_va + it.alias_tmp_off_B,
                                   it.alias_floats0, AGX_BARRIER_NONE);
                break;

            case ITEM_REL_BIAS: {
                rel_bias_gather_push pc{};
                std::memcpy(&pc, it.push, sizeof(pc));
                const agx_kernel * k_rb = get_k_rel_bias_gather(ctx, st, pc.bias_wtype, (pc.flags & 4u) ? 1u : 0u);
                if (!k_rb) {
                    ok = false;
                } else if (it.alias_flags != 0u) {
                    const uint64_t tmp_base = st->alias_tmp_bo->gpu_va;
                    ok = true;
                    bool did_copy = false;
                    if (it.alias_flags & 1u) {
                        ok = ok && emit_f32_copy(pc.rcur_va, tmp_base, it.alias_floats0, AGX_BARRIER_NONE);
                        pc.rcur_va = tmp_base;
                        did_copy = true;
                    } else if (it.alias_flags & 4u) {
                        pc.rcur_va = tmp_base;
                    }
                    if (it.alias_flags & 2u) {
                        ok = ok && emit_f32_copy(pc.sinks_va, tmp_base + it.alias_tmp_off_B, it.alias_floats1, AGX_BARRIER_NONE);
                        pc.sinks_va = tmp_base + it.alias_tmp_off_B;
                        did_copy = true;
                    } else if (it.alias_flags & 8u) {
                        pc.sinks_va = tmp_base + it.alias_tmp_off_B;
                    }
                    if (ok && did_copy) {
                        agx_cdm_barrier_usc(stream);
                    }
                    if (ok) {
                        ok = agx_cdm_dispatch(stream, k_rb, it.gx, it.gy, it.gz,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    }
                } else {
                    ok = agx_cdm_dispatch(stream, k_rb, it.gx, it.gy, it.gz,
                                          it.push, it.push_bytes, AGX_BARRIER_NONE);
                }
            } break;

            case ITEM_DSPARK_MARKOV_W4: {
                auto * eng = agx_graph_exec_get_inkling2(ctx);
                const auto & da = it.dspark_w4;
                ok = eng && agx_dspark_dispatch_markov_head_w4(eng, stream, da.w,
                                                               da.anchor_toks_va, da.base_logits_va,
                                                               da.hidden_va, da.f_rnn_va, da.rnn_state_va,
                                                               da.out_logits_va, da.out_h_nextn_va,
                                                               da.n_blocks, da.block_drafts, AGX_BARRIER_NONE);
            } break;

            case ITEM_MOE_CVT_X: {
                if (!ctx->moe_state) {
                    ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
                    if (!ctx->moe_state) return GGML_STATUS_FAILED;
                }
                auto * mr = static_cast<agx_moe_runner *>(ctx->moe_state);
                ok = agx_moe_dispatch_cvt_x_f16(mr, stream, it.va0, it.u0, it.u1, AGX_BARRIER_NONE);
            } break;

            case ITEM_FUSED_MOE: {
                if (!ctx->moe_state) {
                    ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
                    if (!ctx->moe_state) return GGML_STATUS_FAILED;
                }
                auto * mr = static_cast<agx_moe_runner *>(ctx->moe_state);
                agx_moe_stage_args ma = it.moe_args;
                const bool pre_x_f16   = (it.u0 & 1u) != 0u;
                const bool skip_reduce = (it.u0 & 2u) != 0u;
                const bool conc_shexp  = (it.u0 & 4u) != 0u;
                ok = true;
                if (conc_shexp) {
                    shexp_down_gated_push dpc{};
                    std::memcpy(&dpc, it.push, sizeof(dpc));
                    const uint32_t sm_idx = (dpc.M >= 1u && dpc.M <= 4u) ? (dpc.M - 1u) : 4u;
                    if (!st->k_shexp_down_gated[sm_idx] && ctx->compiler) {
                        static const uint32_t k_sm_vals[5]   = { 1u, 2u, 3u, 4u, 8u };
                        static const char *   k_sdn_names[5] = {
                            "agx_ge_shexp_down_gated_m1_v2",
                            "agx_ge_shexp_down_gated_m2_v2",
                            "agx_ge_shexp_down_gated_m3_v2",
                            "agx_ge_shexp_down_gated_m4_v2",
                            "agx_ge_shexp_down_gated_m8_v2",
                        };
                        agx_compile_opts o;
                        o.defines.push_back(std::string("SHEXP_M=") + std::to_string(k_sm_vals[sm_idx]));
                        o.is_hot_kernel = true;
                        o.strict_zero_spill = false;
                        st->k_shexp_down_gated[sm_idx] = agx_compiler_compile_glsl(ctx->compiler, k_sdn_names[sm_idx], k_glsl_shexp_down_gated, o);
                    }
                    // Launched AGX_BARRIER_NONE right before MoE Stage 5 -> overlaps 100% with Stage 5;
                    // MoE's internal Stage 5->6 STRONG_USC guarantees res_va is visible before Stage 6/k_red!
                    ok = st->k_shexp_down_gated[sm_idx] &&
                         agx_cdm_dispatch(stream, st->k_shexp_down_gated[sm_idx], (dpc.N_out + 7u) / 8u, 1u, 1u,
                                          &dpc, sizeof(dpc), AGX_BARRIER_NONE);
                }
                if (ok && it.alias_flags != 0u) {
                    const uint64_t final_out_va = ma.moe_out_va;
                    ma.moe_out_va = st->alias_tmp_bo->gpu_va;
                    ok = (pre_x_f16 || skip_reduce)
                        ? agx_moe_dispatch_fused_prefill_opt(mr, stream, ma, pre_x_f16, skip_reduce, AGX_BARRIER_STRONG_USC)
                        : agx_moe_dispatch_fused_situ_down(mr, stream, ma, AGX_BARRIER_STRONG_USC);
                    if (ok) {
                        ok = emit_f32_copy(st->alias_tmp_bo->gpu_va, final_out_va, it.alias_floats0, AGX_BARRIER_NONE);
                    }
                } else if (ok) {
                    ok = (pre_x_f16 || skip_reduce)
                        ? agx_moe_dispatch_fused_prefill_opt(mr, stream, ma, pre_x_f16, skip_reduce, AGX_BARRIER_NONE)
                        : agx_moe_dispatch_fused_situ_down(mr, stream, ma, AGX_BARRIER_NONE);
                }
            } break;

            case ITEM_MOE_REDUCE_SCONV: {
                if (!ctx->moe_state) return GGML_STATUS_FAILED;
                auto * mr = static_cast<agx_moe_runner *>(ctx->moe_state);
                agx_moe_reduce_sconv_payload rp{};
                std::memcpy(&rp, it.push, sizeof(rp));
                ok = agx_moe_dispatch_down_reduce_bf16_sconv(
                    mr, stream,
                    rp.topk_ids_va, rp.topk_w_va, rp.past_va, rp.w_va,
                    rp.cell_va, rp.post_add_va, rp.dst_va,
                    rp.n_t, rp.n_ch, rp.top_k, rp.n_expert,
                    rp.ids_row_stride, rp.exp_scale0,
                    rp.past_nb1, rp.w_nb1, rp.res_scale, rp.res_bias,
                    rp.cell_n_slots, rp.cell_slot_nb1, AGX_BARRIER_NONE);
            } break;

            case ITEM_GENERIC_NODE: {
                struct ggml_tensor * node = it.node;
                switch (node->op) {
                    case GGML_OP_ADD:
                    case GGML_OP_SUB:
                    case GGML_OP_MUL:
                    case GGML_OP_DIV: {
                        const auto * a = node->src[0];
                        const auto * b = node->src[1];
                        bin_op_push pc{};
                        pc.a_va = agx_tensor_gpu_va(a);
                        pc.b_va = agx_tensor_gpu_va(b);
                        pc.d_va = agx_tensor_gpu_va(node);
                        pc.ne0  = (uint32_t) node->ne[0]; pc.ne1  = (uint32_t) node->ne[1];
                        pc.ne2  = (uint32_t) node->ne[2]; pc.ne3  = (uint32_t) node->ne[3];
                        pc.ne00 = (uint32_t) a->ne[0];    pc.ne01 = (uint32_t) a->ne[1];
                        pc.ne02 = (uint32_t) a->ne[2];    pc.ne03 = (uint32_t) a->ne[3];
                        pc.ne10 = (uint32_t) b->ne[0];    pc.ne11 = (uint32_t) b->ne[1];
                        pc.ne12 = (uint32_t) b->ne[2];    pc.ne13 = (uint32_t) b->ne[3];
                        pc.nb00 = (uint32_t) (a->nb[0] / 4); pc.nb01 = (uint32_t) (a->nb[1] / 4);
                        pc.nb02 = (uint32_t) (a->nb[2] / 4); pc.nb03 = (uint32_t) (a->nb[3] / 4);
                        pc.nb10 = (uint32_t) (b->nb[0] / 4); pc.nb11 = (uint32_t) (b->nb[1] / 4);
                        pc.nb12 = (uint32_t) (b->nb[2] / 4); pc.nb13 = (uint32_t) (b->nb[3] / 4);
                        pc.nb0  = (uint32_t) (node->nb[0] / 4); pc.nb1 = (uint32_t) (node->nb[1] / 4);
                        pc.nb2  = (uint32_t) (node->nb[2] / 4); pc.nb3 = (uint32_t) (node->nb[3] / 4);
                        pc.op_kind = (node->op == GGML_OP_ADD) ? 0u :
                                     (node->op == GGML_OP_SUB) ? 1u :
                                     (node->op == GGML_OP_MUL) ? 2u : 3u;
                        pc.total = (uint32_t) ggml_nelements(node);
                        const bool vec4_ok = ggml_are_same_shape(a, b) && ggml_are_same_shape(a, node) &&
                                             ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(node) &&
                                             (pc.total & 3u) == 0u && ((pc.a_va | pc.b_va | pc.d_va) & 15ull) == 0ull;
                        const bool bcast3d_ok = !vec4_ok && ggml_are_same_shape(a, node) &&
                                                ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(node) &&
                                                node->ne[3] == 1 && b->ne[3] == 1 &&
                                                (pc.ne0 & 3u) == 0u && pc.ne1 <= 65535u && pc.ne2 <= 65535u &&
                                                (pc.ne10 == pc.ne0 || pc.ne10 == 1u) &&
                                                (pc.ne11 == pc.ne1 || pc.ne11 == 1u) &&
                                                (pc.ne12 == pc.ne2 || pc.ne12 == 1u) &&
                                                ((pc.a_va | pc.d_va) & 15ull) == 0ull &&
                                                (pc.ne10 == 1u || (pc.b_va & 15ull) == 0ull);
                        if (vec4_ok) {
                            pc.op_kind |= 0x100u;
                            ok = agx_cdm_dispatch(stream, st->k_bin_op, ((pc.total >> 2u) + 255u) / 256u,
                                                  1, 1, &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else if (bcast3d_ok) {
                            pc.op_kind |= 0x200u;
                            ok = agx_cdm_dispatch(stream, st->k_bin_op, ((pc.ne0 >> 2u) + 255u) / 256u,
                                                  pc.ne1, pc.ne2, &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else {
                            ok = agx_cdm_dispatch(stream, st->k_bin_op, (pc.total + 255u) / 256u,
                                                  1, 1, &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_SCALE:
                    case GGML_OP_CLAMP:
                    case GGML_OP_SQR:
                    case GGML_OP_SQRT:
                    case GGML_OP_LOG:
                    case GGML_OP_SIN:
                    case GGML_OP_COS:
                    case GGML_OP_FILL:
                    case GGML_OP_ARANGE:
                    case GGML_OP_UNARY: {
                        const auto * a = node->src[0];
                        unary_op_push pc{};
                        pc.a_va = a ? agx_tensor_gpu_va(a) : 0ull;
                        pc.d_va = agx_tensor_gpu_va(node);
                        pc.ne0  = (uint32_t) node->ne[0]; pc.ne1 = (uint32_t) node->ne[1];
                        pc.ne2  = (uint32_t) node->ne[2]; pc.ne3 = (uint32_t) node->ne[3];
                        if (a) {
                            pc.nb00 = (uint32_t) (a->nb[0] / 4); pc.nb01 = (uint32_t) (a->nb[1] / 4);
                            pc.nb02 = (uint32_t) (a->nb[2] / 4); pc.nb03 = (uint32_t) (a->nb[3] / 4);
                        }
                        pc.nb0 = (uint32_t) (node->nb[0] / 4); pc.nb1 = (uint32_t) (node->nb[1] / 4);
                        pc.nb2 = (uint32_t) (node->nb[2] / 4); pc.nb3 = (uint32_t) (node->nb[3] / 4);
                        pc.total = (uint32_t) ggml_nelements(node);

                        if (node->op == GGML_OP_SCALE) {
                            pc.op_kind = 0u;
                            std::memcpy(&pc.p0, node->op_params, sizeof(float));
                            std::memcpy(&pc.p1, (const char *) node->op_params + 4, sizeof(float));
                        } else if (node->op == GGML_OP_CLAMP) {
                            pc.op_kind = 1u;
                            std::memcpy(&pc.p0, node->op_params, sizeof(float));
                            std::memcpy(&pc.p1, (const char *) node->op_params + 4, sizeof(float));
                        } else if (node->op == GGML_OP_SQR)  { pc.op_kind = 2u; }
                        else if   (node->op == GGML_OP_SQRT) { pc.op_kind = 3u; }
                        else if   (node->op == GGML_OP_LOG)  { pc.op_kind = 4u; }
                        else if   (node->op == GGML_OP_SIN)  { pc.op_kind = 5u; }
                        else if   (node->op == GGML_OP_COS)  { pc.op_kind = 6u; }
                        else if   (node->op == GGML_OP_FILL) {
                            if (node->type == GGML_TYPE_F16) {
                                pc.op_kind = 9u;
                                pc.nb0 = (uint32_t) (node->nb[0] / 2); pc.nb1 = (uint32_t) (node->nb[1] / 2);
                                pc.nb2 = (uint32_t) (node->nb[2] / 2); pc.nb3 = (uint32_t) (node->nb[3] / 2);
                            } else {
                                pc.op_kind = 7u;
                            }
                            std::memcpy(&pc.p0, node->op_params, sizeof(float));
                        } else if (node->op == GGML_OP_ARANGE) {
                            pc.op_kind = 8u;
                            std::memcpy(&pc.p0, node->op_params, sizeof(float));
                            std::memcpy(&pc.p1, (const char *) node->op_params + 8, sizeof(float));
                        } else {
                            pc.op_kind = map_unary_op_code(ggml_get_unary_op(node));
                        }
                        ok = agx_cdm_dispatch(stream, st->k_unary_op, (pc.total + 255u) / 256u, 1, 1,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_CPY:
                    case GGML_OP_CONT:
                    case GGML_OP_DUP: {
                        const auto * s = node->src[0];
                        cpy_cast_push pc{};
                        pc.src_va = agx_tensor_gpu_va(s);
                        pc.dst_va = agx_tensor_gpu_va(node);
                        pc.ne0    = (uint32_t) s->ne[0]; pc.ne1 = (uint32_t) s->ne[1];
                        pc.ne2    = (uint32_t) s->ne[2]; pc.ne3 = (uint32_t) s->ne[3];
                        pc.d_ne0  = (uint32_t) node->ne[0]; pc.d_ne1 = (uint32_t) node->ne[1];
                        pc.d_ne2  = (uint32_t) node->ne[2]; pc.d_ne3 = (uint32_t) node->ne[3];
                        pc.s_nb0  = (uint32_t) s->nb[0]; pc.s_nb1 = (uint32_t) s->nb[1];
                        pc.s_nb2  = (uint32_t) s->nb[2]; pc.s_nb3 = (uint32_t) s->nb[3];
                        pc.d_nb0  = (uint32_t) node->nb[0]; pc.d_nb1 = (uint32_t) node->nb[1];
                        pc.d_nb2  = (uint32_t) node->nb[2]; pc.d_nb3 = (uint32_t) node->nb[3];
                        cpy_type_code(s->type,    &pc.src_type);
                        cpy_type_code(node->type, &pc.dst_type);
                        pc.total = (uint32_t) ggml_nelements(s);
                        const bool contig_v4 = ggml_is_contiguous(s) && ggml_is_contiguous(node) && ((pc.total & 3u) == 0u);
                        const bool v4_cp     = contig_v4 && (s->type == node->type) &&
                                               (pc.src_type == 0u || pc.src_type == 3u) &&
                                               (((pc.src_va | pc.dst_va) & 15ull) == 0ull);
                        const bool v4_f16_to_f32 = contig_v4 && (pc.src_type == 1u && pc.dst_type == 0u) &&
                                                   ((pc.src_va & 7ull) == 0ull) && ((pc.dst_va & 15ull) == 0ull);
                        const bool v4_f32_to_f16 = contig_v4 && (pc.src_type == 0u && pc.dst_type == 1u) &&
                                                   ((pc.src_va & 15ull) == 0ull) && ((pc.dst_va & 7ull) == 0ull);
                        const bool v4_any = v4_cp || v4_f16_to_f32 || v4_f32_to_f16;
                        pc.d_is_linear = v4_cp ? 2u : (v4_f16_to_f32 ? 3u : (v4_f32_to_f16 ? 4u : (ggml_is_contiguous(node) ? 1u : 0u)));
                        ok = agx_cdm_dispatch(stream, st->k_cpy_cast,
                                              v4_any ? (((pc.total >> 2u) + 255u) / 256u) : ((pc.total + 255u) / 256u),
                                              1, 1, &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_RMS_NORM:
                    case GGML_OP_NORM:
                    case GGML_OP_L2_NORM:
                    case GGML_OP_SUM_ROWS:
                    case GGML_OP_MEAN:
                    case GGML_OP_CUMSUM:
                    case GGML_OP_ARGMAX: {
                        const auto * a = node->src[0];
                        const uint32_t n_rows = (uint32_t) (a->ne[1] * a->ne[2] * a->ne[3]);
                        if (node->op == GGML_OP_ARGMAX && a->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(a) && ggml_is_contiguous(node) &&
                            a->ne[0] >= 4096 && n_rows >= 1u && n_rows <= 16u) {
                            if (!st->k_topk_argmax_par && ctx->compiler) {
                                agx_compile_opts o;
                                o.is_hot_kernel = true;
                                o.strict_zero_spill = false;
                                st->k_topk_argmax_par = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_topk_argmax_par_v1", k_glsl_topk_argmax_par, o);
                            }
                            if (!st->topk_par_bo) {
                                st->topk_par_bo = agx_bo_alloc(ctx->drm, 128u * 1024u, AGX_BO_SLC_PIN | AGX_BO_ZERO, "ge-topk-par");
                            }
                            if (st->k_topk_argmax_par && st->topk_par_bo) {
                                topk_argmax_par_push tpc{};
                                tpc.src_va     = agx_tensor_gpu_va(a);
                                tpc.dst_va     = agx_tensor_gpu_va(node);
                                tpc.cnt_va     = st->topk_par_bo->gpu_va;
                                tpc.tmp_val_va = st->topk_par_bo->gpu_va + 4096ull;
                                tpc.tmp_idx_va = st->topk_par_bo->gpu_va + 4096ull + 32768ull;
                                tpc.ne0        = (uint32_t) a->ne[0];
                                tpc.k_out      = 1u;
                                tpc.n_rows     = n_rows;
                                tpc.n_chunks   = 32u;
                                ok = agx_cdm_dispatch(stream, st->k_topk_argmax_par, tpc.n_chunks, n_rows, 1u,
                                                      &tpc, sizeof(tpc), AGX_BARRIER_NONE);
                                break;
                            }
                        }
                        row_reduce_push pc{};
                        pc.a_va = agx_tensor_gpu_va(a);
                        pc.d_va = agx_tensor_gpu_va(node);
                        pc.ne0  = (uint32_t) a->ne[0]; pc.ne1 = (uint32_t) a->ne[1];
                        pc.ne2  = (uint32_t) a->ne[2]; pc.ne3 = (uint32_t) a->ne[3];
                        pc.nb01 = (uint32_t) (a->nb[1] / 4); pc.nb02 = (uint32_t) (a->nb[2] / 4); pc.nb03 = (uint32_t) (a->nb[3] / 4);
                        if (node->op == GGML_OP_ARGMAX) {
                            pc.nb1 = (uint32_t) (node->nb[0] / 4);
                            pc.nb2 = (uint32_t) (node->nb[1] / 4);
                            pc.nb3 = (uint32_t) (node->nb[2] / 4);
                        } else {
                            pc.nb1 = (uint32_t) (node->nb[1] / 4);
                            pc.nb2 = (uint32_t) (node->nb[2] / 4);
                            pc.nb3 = (uint32_t) (node->nb[3] / 4);
                        }
                        if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM || node->op == GGML_OP_L2_NORM) {
                            std::memcpy(&pc.eps, node->op_params, sizeof(float));
                        }
                        pc.op_kind = (node->op == GGML_OP_RMS_NORM) ? 0u :
                                     (node->op == GGML_OP_NORM)     ? 1u :
                                     (node->op == GGML_OP_L2_NORM)  ? 2u :
                                     (node->op == GGML_OP_SUM_ROWS) ? 3u :
                                     (node->op == GGML_OP_MEAN)     ? 4u :
                                     (node->op == GGML_OP_CUMSUM)   ? 5u : 6u;
                        pc.nb00 = 1u;
                        ok = agx_cdm_dispatch(stream, st->k_row_reduce, n_rows, 1, 1,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_SOFT_MAX: {
                        const auto * s     = node->src[0];
                        const auto * mask  = node->src[1];
                        const auto * sinks = node->src[2];
                        softmax_push pc{};
                        pc.src_va      = agx_tensor_gpu_va(s);
                        pc.mask_va     = mask  ? agx_tensor_gpu_va(mask)  : 0ull;
                        pc.sinks_va    = sinks ? agx_tensor_gpu_va(sinks) : 0ull;
                        pc.dst_va      = agx_tensor_gpu_va(node);
                        pc.ne0         = (uint32_t) s->ne[0]; pc.ne1 = (uint32_t) s->ne[1];
                        pc.ne2         = (uint32_t) s->ne[2]; pc.ne3 = (uint32_t) s->ne[3];
                        pc.m_ne1       = mask ? (uint32_t) mask->ne[1] : 1u;
                        pc.m_ne2       = mask ? (uint32_t) mask->ne[2] : 1u;
                        pc.m_ne3       = mask ? (uint32_t) mask->ne[3] : 1u;
                        pc.mask_is_f16 = (mask && mask->type == GGML_TYPE_F16) ? 1u : 0u;
                        std::memcpy(&pc.scale,    node->op_params, sizeof(float));
                        std::memcpy(&pc.max_bias, (const char *) node->op_params + 4, sizeof(float));
                        const uint32_t n_head = pc.ne2;
                        const uint32_t n_log2 = 1u << (uint32_t) std::floor(std::log2((double) std::max<uint32_t>(n_head, 1u)));
                        pc.n_head_log2 = n_log2;
                        pc.m0 = (pc.max_bias > 0.0f) ? std::pow(2.0f, -pc.max_bias / (float) n_log2) : 1.0f;
                        pc.m1 = (pc.max_bias > 0.0f) ? std::pow(2.0f, -pc.max_bias / (float) (2u * n_log2)) : 1.0f;
                        const uint32_t n_rows = pc.ne1 * pc.ne2 * pc.ne3;
                        ok = agx_cdm_dispatch(stream, st->k_softmax, n_rows, 1, 1, &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_GET_ROWS: {
                        const auto * s   = node->src[0];
                        const auto * ids = node->src[1];
                        uint32_t rb = 0;
                        get_rows_push pc{};
                        pc.src_va = agx_tensor_gpu_va(s);
                        pc.ids_va = agx_tensor_gpu_va(ids);
                        pc.dst_va = agx_tensor_gpu_va(node);
                        pc.ne0    = (uint32_t) node->ne[0]; pc.ne1 = (uint32_t) node->ne[1];
                        pc.ne2    = (uint32_t) node->ne[2]; pc.ne3 = (uint32_t) node->ne[3];
                        pc.wtype  = (s->type == GGML_TYPE_I32)  ? 5u :
                                    (s->type == GGML_TYPE_Q4_0) ? 6u :
                                    (s->type == GGML_TYPE_Q4_K) ? 7u :
                                    agx_inkling2_tensor_wtype(s, &rb);
                        pc.s_nb1  = (pc.wtype == AGX_WTYPE_Q8_0_8BLK) ? rb : (uint32_t) s->nb[1];
                        const uint32_t rep_s2 = (pc.wtype == AGX_WTYPE_Q8_0_8BLK)
                            ? (uint32_t) agx_repack_slice_stride(s->type, s->ne[0], s->ne[1])
                            : (uint32_t) s->nb[2];
                        pc.s_nb2  = rep_s2;
                        pc.s_nb3  = (pc.wtype == AGX_WTYPE_Q8_0_8BLK)
                            ? (uint32_t) ((uint64_t) rep_s2 * (uint64_t) s->ne[2])
                            : (uint32_t) s->nb[3];
                        pc.i_nb0  = (uint32_t) ids->nb[0]; pc.i_nb1 = (uint32_t) ids->nb[1]; pc.i_nb2 = (uint32_t) ids->nb[2];
                        pc.d_nb1  = (uint32_t) node->nb[1]; pc.d_nb2 = (uint32_t) node->nb[2]; pc.d_nb3 = (uint32_t) node->nb[3];
                        ok = agx_cdm_dispatch(stream, st->k_get_rows, (pc.ne0 + 255u) / 256u, pc.ne1, pc.ne2 * pc.ne3,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_SET_ROWS: {
                        const auto * s   = node->src[0];
                        const auto * ids = node->src[1];
                        set_rows_push pc{};
                        pc.src_va     = agx_tensor_gpu_va(s);
                        pc.ids_va     = agx_tensor_gpu_va(ids);
                        pc.dst_va     = agx_tensor_gpu_va(node);
                        pc.ne0        = (uint32_t) s->ne[0]; pc.ne1 = (uint32_t) s->ne[1];
                        pc.ne2        = (uint32_t) s->ne[2]; pc.ne3 = (uint32_t) s->ne[3];
                        pc.s_nb1      = (uint32_t) s->nb[1]; pc.s_nb2 = (uint32_t) s->nb[2]; pc.s_nb3 = (uint32_t) s->nb[3];
                        pc.i_nb0      = (uint32_t) ids->nb[0]; pc.i_nb1 = (uint32_t) ids->nb[1]; pc.i_nb2 = (uint32_t) ids->nb[2];
                        pc.i_ne1      = (uint32_t) ids->ne[1]; pc.i_ne2 = (uint32_t) ids->ne[2];
                        pc.d_nb1      = (uint32_t) node->nb[1]; pc.d_nb2 = (uint32_t) node->nb[2]; pc.d_nb3 = (uint32_t) node->nb[3];
                        pc.d_ne1      = (uint32_t) node->ne[1];
                        pc.ids_is_i64 = (ids->type == GGML_TYPE_I64) ? 1u : 0u;
                        const bool sr_vec4_ok = (node->type == GGML_TYPE_F32 &&
                                                 (pc.ne0 & 3u) == 0u &&
                                                 ((pc.src_va | pc.dst_va) & 15ull) == 0ull &&
                                                 ((pc.s_nb1 | pc.s_nb2 | pc.s_nb3 | pc.d_nb1 | pc.d_nb2 | pc.d_nb3) & 15u) == 0u);
                        if (sr_vec4_ok) {
                            pc.dst_type = 4u;
                            ok = agx_cdm_dispatch(stream, st->k_set_rows, ((pc.ne0 >> 2u) + 255u) / 256u, pc.ne1, pc.ne2 * pc.ne3,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else {
                            pc.dst_type = (node->type == GGML_TYPE_Q8_0) ? 2u :
                                          (node->type == GGML_TYPE_F16)  ? 1u : 0u;
                            ok = agx_cdm_dispatch(stream, st->k_set_rows, (pc.ne0 + 255u) / 256u, pc.ne1, pc.ne2 * pc.ne3,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_ADD_ID: {
                        const auto * a   = node->src[0];
                        const auto * b   = node->src[1];
                        const auto * ids = node->src[2];
                        add_id_push pc{};
                        pc.a_va   = agx_tensor_gpu_va(a);
                        pc.b_va   = agx_tensor_gpu_va(b);
                        pc.ids_va = agx_tensor_gpu_va(ids);
                        pc.d_va   = agx_tensor_gpu_va(node);
                        pc.ne0    = (uint32_t) node->ne[0]; pc.ne1 = (uint32_t) node->ne[1]; pc.ne2 = (uint32_t) node->ne[2];
                        pc.a_nb1  = (uint32_t) (a->nb[1] / 4); pc.a_nb2 = (uint32_t) (a->nb[2] / 4);
                        pc.b_nb1  = (uint32_t) (b->nb[1] / 4);
                        pc.i_nb1  = (uint32_t) (ids->nb[1] / 4);
                        pc.d_nb1  = (uint32_t) (node->nb[1] / 4); pc.d_nb2 = (uint32_t) (node->nb[2] / 4);
                        ok = agx_cdm_dispatch(stream, st->k_add_id, (pc.ne0 + 255u) / 256u, pc.ne1, pc.ne2,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_CONCAT:
                    case GGML_OP_PAD:
                    case GGML_OP_REPEAT: {
                        const auto * a = node->src[0];
                        const auto * b = node->src[1];
                        concat_pad_push pc{};
                        pc.a_va  = agx_tensor_gpu_va(a);
                        pc.b_va  = b ? agx_tensor_gpu_va(b) : 0ull;
                        pc.d_va  = agx_tensor_gpu_va(node);
                        pc.ne0   = (uint32_t) node->ne[0]; pc.ne1   = (uint32_t) node->ne[1];
                        pc.ne2   = (uint32_t) node->ne[2]; pc.ne3   = (uint32_t) node->ne[3];
                        pc.a_ne0 = (uint32_t) a->ne[0];    pc.a_ne1 = (uint32_t) a->ne[1];
                        pc.a_ne2 = (uint32_t) a->ne[2];    pc.a_ne3 = (uint32_t) a->ne[3];
                        pc.a_nb0 = (uint32_t) (a->nb[0] / 4); pc.a_nb1 = (uint32_t) (a->nb[1] / 4);
                        pc.a_nb2 = (uint32_t) (a->nb[2] / 4); pc.a_nb3 = (uint32_t) (a->nb[3] / 4);
                        if (b) {
                            pc.b_nb0 = (uint32_t) (b->nb[0] / 4); pc.b_nb1 = (uint32_t) (b->nb[1] / 4);
                            pc.b_nb2 = (uint32_t) (b->nb[2] / 4); pc.b_nb3 = (uint32_t) (b->nb[3] / 4);
                        }
                        if (node->op == GGML_OP_CONCAT) {
                            pc.mode = 0u;
                            pc.p0   = (uint32_t) ggml_get_op_params_i32(node, 0);
                        } else if (node->op == GGML_OP_PAD) {
                            pc.mode = 1u;
                            pc.p0   = (uint32_t) ggml_get_op_params_i32(node, 0);
                            pc.p1   = (uint32_t) ggml_get_op_params_i32(node, 2);
                            pc.p2   = (uint32_t) ggml_get_op_params_i32(node, 4);
                            pc.p3   = (uint32_t) ggml_get_op_params_i32(node, 6);
                        } else {
                            pc.mode = 2u;
                        }
                        pc.total = (uint32_t) ggml_nelements(node);
                        const bool fast_cat1 = (node->op == GGML_OP_CONCAT) && (pc.p0 == 1u) && b &&
                                               (node->ne[3] == 1) && (a->ne[3] == 1) && (b->ne[3] == 1) &&
                                               ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(node) &&
                                               (pc.ne0 & 3u) == 0u && (((pc.a_va | pc.b_va | pc.d_va) & 15ull) == 0ull) &&
                                               pc.ne1 <= 65535u && pc.ne2 <= 65535u;
                        if (fast_cat1) {
                            pc.mode = 3u;
                            ok = agx_cdm_dispatch(stream, st->k_concat_pad,
                                                  ((pc.ne0 >> 2u) + 255u) / 256u, pc.ne1, pc.ne2,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else {
                            ok = agx_cdm_dispatch(stream, st->k_concat_pad, (pc.total + 255u) / 256u, 1, 1,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_SSM_CONV: {
                        const auto * s0 = node->src[0];
                        const auto * s1 = node->src[1];
                        ssm_conv_push pc{};
                        pc.src0_va = agx_tensor_gpu_va(s0);
                        pc.src1_va = agx_tensor_gpu_va(s1);
                        pc.dst_va  = agx_tensor_gpu_va(node);
                        pc.nb01    = (uint32_t) (s0->nb[1] / 4);
                        pc.nb02    = (uint32_t) (s0->nb[2] / 4);
                        pc.nb11    = (uint32_t) (s1->nb[1] / 4);
                        pc.d_nb1   = (uint32_t) (node->nb[1] / 4);
                        pc.d_nb2   = (uint32_t) (node->nb[2] / 4);
                        pc.nc      = (uint32_t) s1->ne[0];
                        pc.nr      = (uint32_t) s0->ne[1];
                        pc.n_t     = (uint32_t) node->ne[1];
                        pc.n_s     = (uint32_t) node->ne[2];
                        ok = agx_cdm_dispatch(stream, st->k_ssm_conv,
                                              (pc.nr + 31u) / 32u, (pc.n_t + 7u) / 8u, pc.n_s,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_ROPE: {
                        const auto * s    = node->src[0];
                        const auto * pos  = node->src[1];
                        const auto * freq = node->src[2];
                        rope_push pc{};
                        pc.src_va  = agx_tensor_gpu_va(s);
                        pc.pos_va  = agx_tensor_gpu_va(pos);
                        pc.freq_va = freq ? agx_tensor_gpu_va(freq) : 0ull;
                        pc.dst_va  = agx_tensor_gpu_va(node);
                        pc.ne0     = (uint32_t) s->ne[0]; pc.ne1 = (uint32_t) s->ne[1];
                        pc.ne2     = (uint32_t) s->ne[2]; pc.ne3 = (uint32_t) s->ne[3];
                        pc.s_nb1   = (uint32_t) (s->nb[1] / 4); pc.s_nb2 = (uint32_t) (s->nb[2] / 4); pc.s_nb3 = (uint32_t) (s->nb[3] / 4);
                        pc.d_nb1   = (uint32_t) (node->nb[1] / 4); pc.d_nb2 = (uint32_t) (node->nb[2] / 4); pc.d_nb3 = (uint32_t) (node->nb[3] / 4);
                        pc.n_dims  = (uint32_t) ggml_get_op_params_i32(node, 1);
                        pc.mode    = (uint32_t) ggml_get_op_params_i32(node, 2);
                        float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                        std::memcpy(&freq_base,   (const char *) node->op_params + 20, sizeof(float));
                        std::memcpy(&freq_scale,  (const char *) node->op_params + 24, sizeof(float));
                        std::memcpy(&attn_factor, (const char *) node->op_params + 32, sizeof(float));
                        pc.theta_scale = std::pow(freq_base, -2.0f / (float) pc.n_dims);
                        pc.freq_scale  = freq_scale;
                        pc.attn_factor = attn_factor;
                        pc.n_offs      = (uint32_t) ggml_get_op_params_i32(node, 15);
                        pc.sec0        = (uint32_t) ggml_get_op_params_i32(node, 11);
                        pc.sec1        = (uint32_t) ggml_get_op_params_i32(node, 12);
                        pc.sec2        = (uint32_t) ggml_get_op_params_i32(node, 13);
                        pc.sec3        = (uint32_t) ggml_get_op_params_i32(node, 14);
                        ok = agx_cdm_dispatch(stream, st->k_rope,
                                              ((pc.ne0 >> 1u) + 63u) / 64u, pc.ne1, pc.ne2 * pc.ne3,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_IM2COL: {
                        if (!st->k_im2col && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel     = true;
                            o.strict_zero_spill = false;
                            st->k_im2col = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_im2col", k_glsl_im2col, o);
                        }
                        if (!st->k_im2col) { ok = false; break; }
                        const auto * s0 = node->src[0];
                        const auto * s1 = node->src[1];
                        const int32_t s_0  = ggml_get_op_params_i32(node, 0);
                        const int32_t s_1  = ggml_get_op_params_i32(node, 1);
                        const int32_t p_0  = ggml_get_op_params_i32(node, 2);
                        const int32_t p_1  = ggml_get_op_params_i32(node, 3);
                        const int32_t d_0  = ggml_get_op_params_i32(node, 4);
                        const int32_t d_1  = ggml_get_op_params_i32(node, 5);
                        const bool   is_2d = ggml_get_op_params_i32(node, 6) == 1;
                        const size_t elem_B = ggml_type_size(s1->type);

                        im2col_push pc{};
                        pc.src_va     = agx_tensor_gpu_va(s1);
                        pc.dst_va     = agx_tensor_gpu_va(node);
                        pc.IW         = (uint32_t) s1->ne[0];
                        pc.IH         = (uint32_t) (is_2d ? s1->ne[1] : 1);
                        pc.IC         = (uint32_t) (is_2d ? s1->ne[2] : s1->ne[1]);
                        pc.N          = (uint32_t) (is_2d ? s1->ne[3] : s1->ne[2]);
                        pc.KW         = (uint32_t) s0->ne[0];
                        pc.KH         = (uint32_t) (is_2d ? s0->ne[1] : 1);
                        pc.OW         = (uint32_t) node->ne[1];
                        pc.OH         = (uint32_t) (is_2d ? node->ne[2] : 1);
                        pc.s0         = s_0; pc.s1 = s_1;
                        pc.p0         = p_0; pc.p1 = p_1;
                        pc.d0         = d_0; pc.d1 = d_1;
                        pc.s_nb_h     = (uint32_t) (is_2d ? (s1->nb[1] / elem_B) : (size_t) pc.IW);
                        pc.s_nb_ic    = (uint32_t) ((is_2d ? s1->nb[2] : s1->nb[1]) / elem_B);
                        pc.s_nb_n     = (uint32_t) ((is_2d ? s1->nb[3] : s1->nb[2]) / elem_B);
                        pc.col_len    = pc.IC * pc.KH * pc.KW;
                        pc.src_is_f16 = (s1->type == GGML_TYPE_F16) ? 1u : 0u;
                        pc.dst_is_f16 = (node->type == GGML_TYPE_F16) ? 1u : 0u;
                        const uint32_t n_pos = pc.OH * pc.OW;
                        if (pc.col_len == 0u || n_pos == 0u || pc.N == 0u) {
                            ok = true;
                        } else {
                            const uint32_t gx = (pc.col_len + 255u) / 256u;
                            const uint32_t gy = std::min<uint32_t>(n_pos, 65535u);
                            pc.gy_stride = gy;
                            ok = agx_cdm_dispatch(stream, st->k_im2col, gx, gy, pc.N,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_UPSCALE: {
                        if (!st->k_upscale && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel     = true;
                            o.strict_zero_spill = false;
                            st->k_upscale = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_upscale", k_glsl_upscale, o);
                        }
                        if (!st->k_upscale) { ok = false; break; }
                        const auto * s0 = node->src[0];
                        const int32_t mf = ggml_get_op_params_i32(node, 0);
                        float sf0 = (float) node->ne[0] / (float) s0->ne[0];
                        float sf1 = (float) node->ne[1] / (float) s0->ne[1];
                        float sf2 = (float) node->ne[2] / (float) s0->ne[2];
                        float sf3 = (float) node->ne[3] / (float) s0->ne[3];
                        float pixel_offset = 0.5f;
                        if (mf & GGML_SCALE_FLAG_ALIGN_CORNERS) {
                            pixel_offset = 0.0f;
                            if (node->ne[0] > 1 && s0->ne[0] > 1) sf0 = (float) (node->ne[0] - 1) / (float) (s0->ne[0] - 1);
                            if (node->ne[1] > 1 && s0->ne[1] > 1) sf1 = (float) (node->ne[1] - 1) / (float) (s0->ne[1] - 1);
                        }
                        upscale_push pc{};
                        pc.src_va       = agx_tensor_gpu_va(s0);
                        pc.dst_va       = agx_tensor_gpu_va(node);
                        pc.s_ne0        = (uint32_t) s0->ne[0];   pc.s_ne1 = (uint32_t) s0->ne[1];
                        pc.s_ne2        = (uint32_t) s0->ne[2];   pc.s_ne3 = (uint32_t) s0->ne[3];
                        pc.d_ne0        = (uint32_t) node->ne[0]; pc.d_ne1 = (uint32_t) node->ne[1];
                        pc.d_ne2        = (uint32_t) node->ne[2]; pc.d_ne3 = (uint32_t) node->ne[3];
                        pc.s_nb0        = (uint32_t) (s0->nb[0] / 4);   pc.s_nb1 = (uint32_t) (s0->nb[1] / 4);
                        pc.s_nb2        = (uint32_t) (s0->nb[2] / 4);   pc.s_nb3 = (uint32_t) (s0->nb[3] / 4);
                        pc.d_nb0        = (uint32_t) (node->nb[0] / 4); pc.d_nb1 = (uint32_t) (node->nb[1] / 4);
                        pc.d_nb2        = (uint32_t) (node->nb[2] / 4); pc.d_nb3 = (uint32_t) (node->nb[3] / 4);
                        pc.sf0          = sf0; pc.sf1 = sf1; pc.sf2 = sf2; pc.sf3 = sf3;
                        pc.pixel_offset = pixel_offset;
                        pc.mode_flags   = (uint32_t) mf;
                        const uint32_t plane = pc.d_ne0 * pc.d_ne1;
                        if (plane == 0u || pc.d_ne2 == 0u || pc.d_ne3 == 0u) {
                            ok = true;
                        } else {
                            const uint32_t gx = std::min<uint32_t>((plane + 255u) / 256u, 65535u);
                            const uint32_t gy = std::min<uint32_t>(pc.d_ne2, 65535u);
                            pc.gx_stride = gx * 256u;
                            pc.gy_stride = gy;
                            ok = agx_cdm_dispatch(stream, st->k_upscale, gx, gy, pc.d_ne3,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_ARGSORT:
                    case GGML_OP_TOP_K: {
                        const auto * s = node->src[0];
                        const uint32_t n_rows = (uint32_t) ggml_nrows(s);
                        if (node->op == GGML_OP_TOP_K && s->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(s) && ggml_is_contiguous(node) &&
                            s->ne[0] >= 4096 && node->ne[0] >= 1 && node->ne[0] <= 32 &&
                            n_rows >= 1u && n_rows <= 16u) {
                            if (!st->k_topk_argmax_par && ctx->compiler) {
                                agx_compile_opts o;
                                o.is_hot_kernel = true;
                                o.strict_zero_spill = false;
                                st->k_topk_argmax_par = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_topk_argmax_par_v1", k_glsl_topk_argmax_par, o);
                            }
                            if (!st->topk_par_bo) {
                                st->topk_par_bo = agx_bo_alloc(ctx->drm, 128u * 1024u, AGX_BO_SLC_PIN | AGX_BO_ZERO, "ge-topk-par");
                            }
                            if (st->k_topk_argmax_par && st->topk_par_bo) {
                                topk_argmax_par_push tpc{};
                                tpc.src_va     = agx_tensor_gpu_va(s);
                                tpc.dst_va     = agx_tensor_gpu_va(node);
                                tpc.cnt_va     = st->topk_par_bo->gpu_va;
                                tpc.tmp_val_va = st->topk_par_bo->gpu_va + 4096ull;
                                tpc.tmp_idx_va = st->topk_par_bo->gpu_va + 4096ull + 32768ull;
                                tpc.ne0        = (uint32_t) s->ne[0];
                                tpc.k_out      = (uint32_t) node->ne[0];
                                tpc.n_rows     = n_rows;
                                tpc.n_chunks   = (tpc.k_out == 1u) ? 32u : 16u;
                                ok = agx_cdm_dispatch(stream, st->k_topk_argmax_par, tpc.n_chunks, n_rows, 1u,
                                                      &tpc, sizeof(tpc), AGX_BARRIER_NONE);
                                break;
                            }
                        }
                        if (node->op == GGML_OP_TOP_K && node->ne[0] > 256) {
                            if (!st->k_topk_radix && ctx->compiler) {
                                agx_compile_opts o;
                                o.is_hot_kernel = true;
                                o.strict_zero_spill = false;
                                st->k_topk_radix = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_topk_radix", k_glsl_topk_radix, o);
                            }
                            if (!st->k_topk_radix) { ok = false; break; }
                            topk_radix_push pc{};
                            pc.src_va = agx_tensor_gpu_va(s);
                            pc.dst_va = agx_tensor_gpu_va(node);
                            pc.ncols  = (uint32_t) s->ne[0];
                            pc.k      = (uint32_t) node->ne[0];
                            pc.nrows  = n_rows;
                            ok = agx_cdm_dispatch(stream, st->k_topk_radix, pc.nrows, 1, 1,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else {
                            topk_argsort_push pc{};
                            pc.src_va = agx_tensor_gpu_va(s);
                            pc.dst_va = agx_tensor_gpu_va(node);
                            pc.ne0    = (uint32_t) s->ne[0];
                            pc.k_out  = (uint32_t) node->ne[0];
                            pc.n_rows = n_rows;
                            pc.desc   = (node->op == GGML_OP_TOP_K) ? 1u :
                                        (ggml_get_op_params_i32(node, 0) == GGML_SORT_ORDER_DESC ? 1u : 0u);
                            ok = agx_cdm_dispatch(stream, st->k_topk_argsort, pc.n_rows, 1, 1,
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_DSV4_HC_PRE: {
                        if (!st->k_dsv4_hc_pre && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel = true;
                            o.strict_zero_spill = false;
                            st->k_dsv4_hc_pre = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_dsv4_hc_pre", k_glsl_dsv4_hc_pre, o);
                        }
                        if (!st->k_dsv4_hc_pre) { ok = false; break; }
                        const auto * x = node->src[0];
                        const auto * w = node->src[1];
                        dsv4_hc_pre_push pc{};
                        pc.x_va     = agx_tensor_gpu_va(x);
                        pc.w_va     = agx_tensor_gpu_va(w);
                        pc.d_va     = agx_tensor_gpu_va(node);
                        pc.n_embd   = (uint32_t) x->ne[0];
                        pc.n_tokens = (uint32_t) x->ne[2];
                        pc.nbx0     = (uint32_t) (x->nb[0] / 4);
                        pc.nbx1     = (uint32_t) (x->nb[1] / 4);
                        pc.nbx2     = (uint32_t) (x->nb[2] / 4);
                        pc.nbw0     = (uint32_t) (w->nb[0] / 4);
                        pc.nbw1     = (uint32_t) (w->nb[1] / 4);
                        pc.nbw2     = (uint32_t) (w->nb[2] / 4);
                        pc.nbd0     = (uint32_t) (node->nb[0] / 4);
                        pc.nbd1     = (uint32_t) (node->nb[1] / 4);
                        pc.scale    = ggml_get_op_params_f32(node, 0);
                        pc.gated    = ggml_get_op_params_i32(node, 1) != 0 ? 1u : 0u;
                        const bool v4_ok = (pc.nbx0 == 1u && pc.nbd0 == 1u) &&
                                           ((pc.n_embd & 3u) == 0u) &&
                                           ((pc.nbx1 & 3u) == 0u) && ((pc.nbx2 & 3u) == 0u) && ((pc.nbd1 & 3u) == 0u) &&
                                           (((pc.x_va | pc.d_va) & 15ull) == 0ull) &&
                                           (pc.gated == 0u || (pc.nbw0 == 1u && ((pc.nbw1 & 3u) == 0u) && ((pc.nbw2 & 3u) == 0u) && ((pc.w_va & 15ull) == 0ull)));
                        if (v4_ok) pc.gated |= 2u;
                        ok = agx_cdm_dispatch(stream, st->k_dsv4_hc_pre,
                                              v4_ok ? (((pc.n_embd >> 2u) + 255u) / 256u) : ((pc.n_embd + 255u) / 256u),
                                              pc.n_tokens, 1,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_DSV4_HC_POST: {
                        if (!st->k_dsv4_hc_post && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel = true;
                            o.strict_zero_spill = false;
                            st->k_dsv4_hc_post = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_dsv4_hc_post", k_glsl_dsv4_hc_post, o);
                        }
                        if (!st->k_dsv4_hc_post) { ok = false; break; }
                        const auto * x = node->src[0];
                        const auto * r = node->src[1];
                        const auto * p = node->src[2];
                        const auto * c = node->src[3];
                        dsv4_hc_post_push pc{};
                        pc.x_va     = agx_tensor_gpu_va(x);
                        pc.r_va     = agx_tensor_gpu_va(r);
                        pc.p_va     = agx_tensor_gpu_va(p);
                        pc.c_va     = c ? agx_tensor_gpu_va(c) : 0ull;
                        pc.d_va     = agx_tensor_gpu_va(node);
                        pc.n_embd   = (uint32_t) x->ne[0];
                        pc.n_tokens = (uint32_t) x->ne[1];
                        pc.nbx0     = (uint32_t) (x->nb[0] / 4);
                        pc.nbx1     = (uint32_t) (x->nb[1] / 4);
                        pc.nbr0     = (uint32_t) (r->nb[0] / 4);
                        pc.nbr1     = (uint32_t) (r->nb[1] / 4);
                        pc.nbr2     = (uint32_t) (r->nb[2] / 4);
                        pc.nbp0     = (uint32_t) (p->nb[0] / 4);
                        pc.nbp1     = (uint32_t) (p->nb[1] / 4);
                        if (c) {
                            pc.nbc0 = (uint32_t) (c->nb[0] / 4);
                            pc.nbc1 = (uint32_t) (c->nb[1] / 4);
                            pc.nbc2 = (uint32_t) (c->nb[2] / 4);
                        }
                        pc.nbd0     = (uint32_t) (node->nb[0] / 4);
                        pc.nbd1     = (uint32_t) (node->nb[1] / 4);
                        pc.nbd2     = (uint32_t) (node->nb[2] / 4);
                        const bool v4_ok = (pc.nbx0 == 1u && pc.nbr0 == 1u && pc.nbd0 == 1u) &&
                                           ((pc.n_embd & 3u) == 0u) &&
                                           ((pc.nbx1 & 3u) == 0u) && ((pc.nbr1 & 3u) == 0u) && ((pc.nbr2 & 3u) == 0u) &&
                                           ((pc.nbd1 & 3u) == 0u) && ((pc.nbd2 & 3u) == 0u) &&
                                           (((pc.x_va | pc.r_va | pc.d_va) & 15ull) == 0ull);
                        if (v4_ok) pc.flags = 2u;
                        ok = agx_cdm_dispatch(stream, st->k_dsv4_hc_post,
                                              v4_ok ? (((pc.n_embd >> 2u) + 255u) / 256u) : ((pc.n_embd + 255u) / 256u),
                                              pc.n_tokens, 1,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_GATED_DELTA_NET: {
                        if (!st->k_gated_delta_net && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel = true;
                            o.strict_zero_spill = false;
                            st->k_gated_delta_net = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_gated_delta_net", k_glsl_gated_delta_net, o);
                        }
                        if (!st->k_gated_delta_net) { ok = false; break; }
                        const auto * sq   = node->src[0];
                        const auto * sk   = node->src[1];
                        const auto * sv   = node->src[2];
                        const auto * sg   = node->src[3];
                        const auto * sb   = node->src[4];
                        const auto * ss   = node->src[5];
                        const auto * spk  = node->src[6];
                        const auto * spv  = node->src[7];
                        const auto * spgb = node->src[8];
                        const auto * snr  = node->src[9];
                        gated_delta_net_push pc{};
                        pc.q_va     = agx_tensor_gpu_va(sq);
                        pc.k_va     = agx_tensor_gpu_va(sk);
                        pc.v_va     = agx_tensor_gpu_va(sv);
                        pc.g_va     = agx_tensor_gpu_va(sg);
                        pc.beta_va  = agx_tensor_gpu_va(sb);
                        pc.state_va = agx_tensor_gpu_va(ss);
                        pc.dst_va   = agx_tensor_gpu_va(node);
                        pc.pk_va    = spk  ? agx_tensor_gpu_va(spk)  : 0ull;
                        pc.pv_va    = spv  ? agx_tensor_gpu_va(spv)  : 0ull;
                        pc.pgb_va   = spgb ? agx_tensor_gpu_va(spgb) : 0ull;
                        pc.nrep_va  = snr  ? agx_tensor_gpu_va(snr)  : 0ull;
                        pc.S_v      = (uint32_t) sv->ne[0];
                        pc.H        = (uint32_t) sv->ne[1];
                        pc.n_tokens = (uint32_t) sv->ne[2];
                        pc.n_seqs   = (uint32_t) sv->ne[3];
                        pc.s_off    = pc.S_v * pc.H * pc.n_tokens * pc.n_seqs;
                        pc.sq1      = (uint32_t) (sq->nb[1] / 4);
                        pc.sq2      = (uint32_t) (sq->nb[2] / 4);
                        pc.sq3      = (uint32_t) (sq->nb[3] / 4);
                        pc.sk1      = (uint32_t) (sk->nb[1] / 4);
                        pc.sk2      = (uint32_t) (sk->nb[2] / 4);
                        pc.sk3      = (uint32_t) (sk->nb[3] / 4);
                        pc.sv1      = (uint32_t) (sv->nb[1] / 4);
                        pc.sv2      = (uint32_t) (sv->nb[2] / 4);
                        pc.sv3      = (uint32_t) (sv->nb[3] / 4);
                        pc.sb1      = (uint32_t) (sb->nb[1] / 4);
                        pc.sb2      = (uint32_t) (sb->nb[2] / 4);
                        pc.sb3      = (uint32_t) (sb->nb[3] / 4);
                        pc.neq1     = (uint32_t) sq->ne[1];
                        pc.rq3      = (uint32_t) (sv->ne[3] / sq->ne[3]);
                        pc.scale    = 1.0f / std::sqrt((float) pc.S_v);
                        const uint32_t k_v   = (uint32_t) ggml_get_op_params_i32(node, 0);
                        const uint32_t kda_v = (sg->ne[0] == (int64_t) pc.S_v) ? 1u : 0u;
                        const uint32_t rep_v = spk ? 1u : 0u;
                        const uint32_t np_v  = spk ? (uint32_t) ggml_get_op_params_i32(node, 1) : 0u;
                        const uint32_t kp_v  = (spk && ggml_get_op_params_i32(node, 2) != 0) ? 1u : 0u;
                        pc.flags_pack = (k_v & 0xFFu) | ((np_v & 0xFFu) << 8u) |
                                        (kp_v  ? (1u << 16u) : 0u) |
                                        (kda_v ? (1u << 17u) : 0u) |
                                        (rep_v ? (1u << 18u) : 0u);
                        if (spk) {
                            pc.spk1 = (uint32_t) (spk->nb[1]  / 4);
                            pc.spk2 = (uint32_t) (spk->nb[2]  / 4);
                            pc.spk3 = (uint32_t) (spk->nb[3]  / 4);
                            pc.spv1 = (uint32_t) (spv->nb[1]  / 4);
                            pc.spv2 = (uint32_t) (spv->nb[2]  / 4);
                            pc.spv3 = (uint32_t) (spv->nb[3]  / 4);
                            pc.spg1 = (uint32_t) (spgb->nb[1] / 4);
                            pc.spg2 = (uint32_t) (spgb->nb[2] / 4);
                            pc.spg3 = (uint32_t) (spgb->nb[3] / 4);
                        }
                        ok = agx_cdm_dispatch(stream, st->k_gated_delta_net,
                                              pc.H, pc.n_seqs, pc.S_v / 4u,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_LIGHTNING_INDEXER: {
                        if (!st->k_lightning_indexer && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel = true;
                            o.strict_zero_spill = false;
                            st->k_lightning_indexer = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_lightning_indexer", k_glsl_lightning_indexer, o);
                        }
                        if (!st->k_lightning_indexer) { ok = false; break; }
                        const auto * q = node->src[0];
                        const auto * k = node->src[1];
                        const auto * w = node->src[2];
                        const auto * m = node->src[3];
                        lightning_indexer_push pc{};
                        pc.q_va     = agx_tensor_gpu_va(q);
                        pc.k_va     = agx_tensor_gpu_va(k);
                        pc.w_va     = agx_tensor_gpu_va(w);
                        pc.m_va     = agx_tensor_gpu_va(m);
                        pc.d_va     = agx_tensor_gpu_va(node);
                        pc.n_kv     = (uint32_t) k->ne[2];
                        pc.n_heads  = (uint32_t) q->ne[1];
                        pc.n_tokens = (uint32_t) q->ne[2];
                        pc.n_masks  = (uint32_t) m->ne[3];
                        pc.q_nb1    = (uint32_t) (q->nb[1] / 4);
                        pc.q_nb2    = (uint32_t) (q->nb[2] / 4);
                        pc.q_nb3    = (uint32_t) (q->nb[3] / 4);
                        pc.k_nb2    = (uint32_t) k->nb[2];
                        pc.k_nb3    = (uint32_t) k->nb[3];
                        pc.w_nb1    = (uint32_t) (w->nb[1] / 4);
                        pc.w_nb3    = (uint32_t) (w->nb[3] / 4);
                        pc.m_nb1    = (uint32_t) (m->nb[1] / 2);
                        pc.m_nb3    = (uint32_t) (m->nb[3] / 2);
                        pc.d_nb1    = (uint32_t) (node->nb[1] / 4);
                        pc.d_nb3    = (uint32_t) (node->nb[3] / 4);
                        pc.k_type   = (k->type == GGML_TYPE_F32)  ? 0u :
                                      (k->type == GGML_TYPE_F16)  ? 1u :
                                      (k->type == GGML_TYPE_BF16) ? 2u : 3u;
                        if ((w5_mask & 2u) != 0u && pc.n_tokens >= 16u) {
                            if (!st->k_lightning_indexer_mma && ctx->compiler) {
                                agx_compile_opts o;
                                o.is_hot_kernel = true;
                                o.strict_zero_spill = false;
                                st->k_lightning_indexer_mma = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_lightning_indexer_mma", k_glsl_lightning_indexer_mma, o);
                            }
                            ok = st->k_lightning_indexer_mma &&
                                 agx_cdm_dispatch(stream, st->k_lightning_indexer_mma,
                                                  (pc.n_kv + 31u) / 32u, (pc.n_tokens + 15u) / 16u, (uint32_t) q->ne[3],
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        } else {
                            ok = agx_cdm_dispatch(stream, st->k_lightning_indexer,
                                                  (pc.n_kv + 63u) / 64u, (pc.n_tokens + 7u) / 8u, (uint32_t) q->ne[3],
                                                  &pc, sizeof(pc), AGX_BARRIER_NONE);
                        }
                    } break;

                    case GGML_OP_TOP_K_MASK: {
                        if (!st->k_top_k_mask && ctx->compiler) {
                            agx_compile_opts o;
                            o.is_hot_kernel = true;
                            o.strict_zero_spill = false;
                            st->k_top_k_mask = agx_compiler_compile_glsl(ctx->compiler, "agx_ge_top_k_mask", k_glsl_top_k_mask, o);
                        }
                        if (!st->k_top_k_mask) { ok = false; break; }
                        const auto * m = node->src[0];
                        const auto * k = node->src[1];
                        const auto * s = node->src[2];
                        const auto * b = node->src[3];
                        const auto * e = node->src[4];
                        const size_t esz = ggml_type_size(node->type);
                        top_k_mask_push pc{};
                        pc.m_va      = agx_tensor_gpu_va(m);
                        pc.k_va      = agx_tensor_gpu_va(k);
                        pc.s_va      = s ? agx_tensor_gpu_va(s) : 0ull;
                        pc.b_va      = b ? agx_tensor_gpu_va(b) : 0ull;
                        pc.e_va      = e ? agx_tensor_gpu_va(e) : 0ull;
                        pc.d_va      = agx_tensor_gpu_va(node);
                        pc.n_kv      = (uint32_t) m->ne[0];
                        pc.n_top     = (uint32_t) k->ne[0];
                        pc.n_pick    = (uint32_t) (b ? b->ne[1] : (s ? s->ne[0] : m->ne[0]));
                        pc.n_blk     = b ? (uint32_t) b->ne[0] : 0u;
                        pc.n_extra   = e ? (uint32_t) e->ne[0] : 0u;
                        pc.has_score = s ? 1u : 0u;
                        pc.dst_f16   = (node->type == GGML_TYPE_F16) ? 1u : 0u;
                        pc.ne1       = (uint32_t) node->ne[1];
                        pc.ne2       = (uint32_t) node->ne[2];
                        pc.m1        = (uint32_t) m->ne[1];
                        pc.m2        = (uint32_t) m->ne[2];
                        pc.m3        = (uint32_t) m->ne[3];
                        pc.nbm1      = (uint32_t) (m->nb[1] / esz);
                        pc.nbm2      = (uint32_t) (m->nb[2] / esz);
                        pc.nbm3      = (uint32_t) (m->nb[3] / esz);
                        pc.nbd1      = (uint32_t) (node->nb[1] / esz);
                        pc.nbd2      = (uint32_t) (node->nb[2] / esz);
                        pc.nbd3      = (uint32_t) (node->nb[3] / esz);
                        ok = agx_cdm_dispatch(stream, st->k_top_k_mask,
                                              (uint32_t) node->ne[1], (uint32_t) node->ne[2], (uint32_t) node->ne[3],
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_GLU: {
                        const auto * s0 = node->src[0];
                        const auto * s1 = node->src[1];
                        glu_push pc{};
                        pc.g_va   = agx_tensor_gpu_va(s0);
                        pc.u_va   = s1 ? agx_tensor_gpu_va(s1) : (pc.g_va + (uint64_t) node->ne[0] * sizeof(float));
                        pc.d_va   = agx_tensor_gpu_va(node);
                        pc.ne0    = (uint32_t) node->ne[0];
                        pc.n_rows = (uint32_t) ggml_nrows(node);
                        pc.g_nb1  = (uint32_t) (s0->nb[1] / 4);
                        pc.u_nb1  = s1 ? (uint32_t) (s1->nb[1] / 4) : pc.g_nb1;
                        pc.d_nb1  = (uint32_t) (node->nb[1] / 4);
                        pc.glu_op  = (uint32_t) ggml_get_glu_op(node);
                        pc.swapped = (uint32_t) ggml_get_op_params_i32(node, 1);
                        std::memcpy(&pc.alpha, (const char *) node->op_params + 8,  sizeof(float));
                        std::memcpy(&pc.limit, (const char *) node->op_params + 12, sizeof(float));
                        ok = agx_cdm_dispatch(stream, st->k_glu, (pc.ne0 + 255u) / 256u, pc.n_rows, 1,
                                              &pc, sizeof(pc), AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_MUL_MAT: {
                        if (!no_fusion && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                            node->src[1] && node->src[1]->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(node->src[1]) &&
                            (node->src[1]->ne[0] == 64 || node->src[1]->ne[0] == 128)) {
                            auto * eng = agx_graph_exec_get_inkling2(ctx);
                            if (eng) {
                                agx_conv_clip_fwht_push fpc{};
                                fpc.src_va       = agx_tensor_gpu_va(node->src[1]);
                                fpc.dst_va       = agx_tensor_gpu_va(node);
                                fpc.head_dim     = (uint32_t) node->src[1]->ne[0];
                                fpc.n_head       = (uint32_t) ggml_nrows(node->src[1]);
                                fpc.n_seq_tokens = 1u;
                                fpc.n_seqs       = 1u;
                                fpc.flags        = (fpc.head_dim == 128u) ? AGX_PREP_FLAG_FWHT_128 : AGX_PREP_FLAG_FWHT_64;
                                ok = agx_inkling2_dispatch_conv_clip_fwht(eng, stream, fpc, AGX_BARRIER_NONE);
                                if (ok) st->stats.fused_fwht_hits++;
                                break;
                            }
                        }
                        if (!agx_gemm_init(ctx)) return GGML_STATUS_FAILED;
                        ok = agx_gemm_mul_mat(ctx, stream, node, AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_MUL_MAT_ID: {
                        if (!ctx->moe_state) {
                            ctx->moe_state = agx_moe_create(ctx->drm, ctx->compiler);
                            if (!ctx->moe_state) return GGML_STATUS_FAILED;
                        }
                        ok = agx_moe_dispatch_mul_mat_id(static_cast<agx_moe_runner *>(ctx->moe_state),
                                                         stream, node, AGX_BARRIER_NONE);
                    } break;

                    case GGML_OP_FLASH_ATTN_EXT: {
                        if (!ctx->kv_hybrid_state) {
                            agx_kv_hybrid_config kcfg;
                            kcfg.n_slots = 48;
                            kcfg.max_full_tokens = 4096;
                            ctx->kv_hybrid_state = agx_kv_hybrid_create(ctx->drm, ctx->compiler, kcfg);
                            if (!ctx->kv_hybrid_state) return GGML_STATUS_FAILED;
                        }
                        ok = agx_kv_hybrid_dispatch_ggml_flash_attn(static_cast<agx_kv_hybrid_pool *>(ctx->kv_hybrid_state),
                                                                    stream, node, AGX_BARRIER_NONE);
                    } break;

                    default:
                        AGX_LOG_ERROR("agx_graph_compute: unsupported op %s (%d)", ggml_op_name(node->op), (int) node->op);
                        return GGML_STATUS_FAILED;
                }
            } break;
        }

        if (!ok) {
            AGX_LOG_ERROR("agx_graph_compute: dispatch failed for item %zu (kind=%u)", idx, (unsigned) it.kind);
            return GGML_STATUS_FAILED;
        }
        record_item_dispatch(it);
        st->stats.nodes_executed += it.nodes_covered;

        if (__builtin_expect(stage_profile, 0)) {
            agx_cdm_barrier_host(stream);
            uint64_t item_gpu_ns = 0;
            if (agx_cdm_submit(stream, true, &item_gpu_ns) != 0) {
                AGX_LOG_ERROR("agx_graph_compute: stage_profile CDM submit failed");
                return GGML_STATUS_FAILED;
            }
            agx_cdm_stream_reset(stream);
            dirty_vas.clear();
            read_vas.clear();
            used_moe_scratch   = false;
            used_attn_scratch  = false;
            used_alias_scratch = false;
            has_dispatched     = false;
            const agx_stage_prof_cat cat = classify_stage_item(it);
            sp_ns[cat]    += item_gpu_ns;
            sp_cnt[cat]   += 1u;
            sp_total_ns   += item_gpu_ns;
            if (cat == SP_GEMM_OTHER && it.node && it.node->src[0]) {
                const int64_t ok_k = it.node->src[0]->ne[0];
                const int64_t ok_n = it.node->src[0]->ne[1];
                int found = -1;
                for (int oi = 0; oi < sp_n_og; ++oi) {
                    if (sp_og[oi].K == ok_k && sp_og[oi].N == ok_n) { found = oi; break; }
                }
                if (found < 0 && sp_n_og < 16) {
                    found = sp_n_og++;
                    sp_og[found].K = ok_k;
                    sp_og[found].N = ok_n;
                    sp_og[found].cnt = 0;
                    sp_og[found].ns = 0;
                    std::snprintf(sp_og[found].sample, sizeof(sp_og[found].sample), "%s",
                                  it.node->src[0]->name[0] ? it.node->src[0]->name : it.node->name);
                }
                if (found >= 0) {
                    sp_og[found].cnt++;
                    sp_og[found].ns += item_gpu_ns;
                }
            }
            if (sp_n_tokens == 0 && it.node) {
                if ((it.kind == ITEM_FLASH_ATTN || it.node->op == GGML_OP_FLASH_ATTN_EXT) && it.node->src[0]) {
                    sp_n_tokens = it.node->src[0]->ne[1];
                } else if (it.node->op == GGML_OP_MUL_MAT && it.node->src[1] && it.node->src[1]->ne[1] > 1) {
                    sp_n_tokens = it.node->src[1]->ne[1];
                }
            }
        }
        }
    }

    const auto t_enc_end = std::chrono::steady_clock::now();
    const uint64_t cpu_encode_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_beg).count();
    st->stats.total_cpu_encode_ns += cpu_encode_ns;

    uint64_t gpu_ns = 0;
    if (stage_profile) {
        gpu_ns = sp_total_ns;
        st->stats.total_gpu_ns += gpu_ns;
        if (n_exec >= 64u) {
            const double total_ms = (double) sp_total_ns * 1e-6;
            std::fprintf(stderr,
                         "\n[ggml-agx STAGE_PROFILE] n_tokens=%lld n_nodes=%d n_exec=%zu n_items=%zu total_gpu=%.3f ms\n",
                         (long long) sp_n_tokens, cgraph->n_nodes, n_exec, n_items, total_ms);
            std::fprintf(stderr, "%-36s | %6s | %10s | %9s | %10s\n",
                         "category", "count", "total_ms", "%_of_total", "avg_us");
            std::fprintf(stderr, "-------------------------------------+--------+------------+-----------+-----------\n");
            for (int c = 0; c < SP_COUNT; ++c) {
                const double c_ms  = (double) sp_ns[c] * 1e-6;
                const double c_pct = (sp_total_ns > 0u) ? (100.0 * (double) sp_ns[c] / (double) sp_total_ns) : 0.0;
                const double c_us  = (sp_cnt[c] > 0u) ? ((double) sp_ns[c] * 1e-3 / (double) sp_cnt[c]) : 0.0;
                std::fprintf(stderr, "%-36s | %6u | %10.3f | %8.2f%% | %10.1f\n",
                             k_sp_names[c], sp_cnt[c], c_ms, c_pct, c_us);
            }
            std::fprintf(stderr, "-------------------------------------+--------+------------+-----------+-----------\n");
            std::fprintf(stderr, "%-36s | %6zu | %10.3f | %8.2f%% | %10.1f\n",
                         "TOTAL", n_items, total_ms, 100.0,
                         (n_items > 0u) ? ((double) sp_total_ns * 1e-3 / (double) n_items) : 0.0);
            if (sp_n_og > 0) {
                std::fprintf(stderr, "  [LM Head / Other GEMM breakdown]:\n");
                for (int oi = 0; oi < sp_n_og; ++oi) {
                    std::fprintf(stderr, "    K=%-5lld N=%-6lld cnt=%-4u total=%8.3f ms (%5.2f%%) sample=%s\n",
                                 (long long) sp_og[oi].K, (long long) sp_og[oi].N, sp_og[oi].cnt,
                                 (double) sp_og[oi].ns * 1e-6,
                                 (sp_total_ns > 0u) ? (100.0 * (double) sp_og[oi].ns / (double) sp_total_ns) : 0.0,
                                 sp_og[oi].sample);
                }
            }
            std::fprintf(stderr, "\n");
        }
    } else if (has_dispatched) {
        // Single memory-scope host visibility barrier at end of entire graph!
        // Wave 45: Flush any deferred set_tensor writes RIGHT BEFORE submit, after CPU
        // graph-build + kq_mask generation + CDM encoding have overlapped with chunk i!
        extern void agx_pp_flush_deferred_writes(agx_drm_device * dev);
        extern void agx_pp_set_async_in_flight(uint32_t v);
        extern uint32_t agx_w45_pp_mask(void);
        agx_pp_flush_deferred_writes(ctx->drm);

        // Wave 60 Primitive #2: With AgxPingPongPool<2> snapshotting all AGX_Host inputs
        // into slot[cur].bo, multi-chunk prefill submits asynchronously (sync_submit=false)
        // so chunk N+1's CPU graph-build + kq_mask/rel_pos/inp_tokens prep + CDM encode
        // overlap 100% with GPU execution of chunk N!
        // Setting GGML_AGX_W60_ASYNC_PP=0 restores exact Wave 53 (fc865e80f) sync_submit.
        const bool sync_submit = print_stats || ctx->profile || ctx->debug ||
                                 (n_exec >= 64u && !w60_pp_async_ready && (agx_w45_pp_mask() & 1u) == 0u);
        agx_cdm_barrier_host(stream);
        if (agx_cdm_submit(stream, sync_submit, sync_submit ? &gpu_ns : nullptr) != 0) {
            AGX_LOG_ERROR("agx_graph_compute: CDM submit failed");
            return GGML_STATUS_FAILED;
        }
        if (pp_lease.active()) {
            pp_lease.commit_in_flight(sync_submit ? 0ull : agx_cdm_in_flight_point(stream));
        }
        if (!sync_submit && n_exec >= 64u && (w60_pp_async_ready || (agx_w45_pp_mask() & 1u) != 0u)) {
            agx_pp_set_async_in_flight(1u);
        } else {
            agx_pp_set_async_in_flight(0u);
        }
        if (sync_submit) {
            st->stats.total_gpu_ns += gpu_ns;
        }
    }

    if (print_stats && n_exec >= 64u) {
        agx_cdm_stats cdm_after{};
        agx_cdm_get_stats(stream, &cdm_after);
        const uint64_t d_disp  = cdm_after.dispatches          - cdm_before.dispatches;
        const uint64_t d_usc   = cdm_after.strong_usc_barriers - cdm_before.strong_usc_barriers;
        const uint64_t d_elide = cdm_after.elided_barriers     - cdm_before.elided_barriers;
        const uint64_t d_sub   = cdm_after.submits             - cdm_before.submits;
        std::fprintf(stderr,
                     "[ggml-agx STATS] nodes=%d exec=%zu items=%zu waves=%u wave_sched=%d dispatches=%llu submits=%llu usc_bar=%llu wfi_bar=%llu elided=%llu "
                     "cpu_enc=%.2fms gpu=%.2fms fusions(prep=%llu sconv=%llu rel=%llu rtr=%llu cont=%llu rms=%llu rmsg=%llu situ=%llu ctrl=%llu mix=%llu moe=%llu wsum=%llu ssm=%llu mnorm=%llu clip=%llu sc=%llu addsc=%llu sigm=%llu sigadd=%llu scsilu=%llu hcp=%llu gdnip=%llu gdngb=%llu gdncp=%llu gdnng=%llu qsaf=%llu sprep=%llu faepi=%llu mrms=%llu relb=%llu covlp=%llu redir=%llu cpipe=%llu cf2=%llu mrs=%llu mcx=%llu srb=%llu inlrel=%llu rsrb=%llu hcpn=%llu epss=%llu ephc=%llu rtrg=%llu rgrp=%llu shgu=%llu shdn=%llu mres=%llu qsap=%llu gdnwy=%llu limma=%llu qsas=%llu fasp=%llu)\n",
                     cgraph->n_nodes, n_exec, n_items, num_waves, (force_barrier || n_items <= 2u) ? 0 : 1,
                     (unsigned long long) d_disp, (unsigned long long) d_sub,
                     (unsigned long long) d_usc, (unsigned long long) g_wfi_bar, (unsigned long long) d_elide,
                     (double) cpu_encode_ns * 1e-6, (double) gpu_ns * 1e-6,
                     (unsigned long long) g_prep_store, (unsigned long long) g_full_sconv,
                     (unsigned long long) g_rel_bias, (unsigned long long) g_router,
                     (unsigned long long) g_cont_abs,
                     (unsigned long long) g_rms_mul, (unsigned long long) g_rms_gated, (unsigned long long) g_situ,
                     (unsigned long long) g_ctrl, (unsigned long long) g_mix,
                     (unsigned long long) g_fused_moe,
                     (unsigned long long) g_moe_wsum, (unsigned long long) g_ssm_res,
                     (unsigned long long) g_moe_norm, (unsigned long long) g_l2_clip,
                     (unsigned long long) g_softcap, (unsigned long long) g_add_sc,
                     (unsigned long long) g_sig_mul, (unsigned long long) g_sig_add,
                     (unsigned long long) g_sc_silu, (unsigned long long) g_hc_post,
                     (unsigned long long) g_gdn_ip, (unsigned long long) g_gdn_gb, (unsigned long long) g_gdn_cp,
                     (unsigned long long) g_gdn_ng, (unsigned long long) g_qsa_f,
                     (unsigned long long) g_sprep, (unsigned long long) g_fa_epi,
                     (unsigned long long) g_mix_rms, (unsigned long long) g_rel_bskip,
                     (unsigned long long) g_ctrl_ovlp, (unsigned long long) g_redir,
                     (unsigned long long) g_ctrl_pipe, (unsigned long long) g_ctrl_f2,
                     (unsigned long long) g_moe_rsconv, (unsigned long long) g_moe_cvtx,
                     (unsigned long long) g_sr_batch,
                     (unsigned long long) g_inl_rel, (unsigned long long) g_rs_rb,
                     (unsigned long long) g_hcpn, (unsigned long long) g_ep_ss, (unsigned long long) g_ep_hc,
                     (unsigned long long) g_rtr_g, (unsigned long long) g_rtr_grp,
                     (unsigned long long) g_sh_gu, (unsigned long long) g_sh_dn,
                     (unsigned long long) g_moe_res, (unsigned long long) g_qsa_p,
                     (unsigned long long) g_gdn_wy, (unsigned long long) g_li_mma,
                     (unsigned long long) g_qsa_sel, (unsigned long long) g_fa_sp);
    }

    st->stats.graphs_executed++;
    return GGML_STATUS_SUCCESS;
}

} // extern "C"
