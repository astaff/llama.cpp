------------------------- MODULE AgxWave13Cleanup -------------------------
(*
 * Wave 13 Cleanup & Dead-Code Purge Formal Protocol Specification for ggml-agx
 * on Apple M4 Max (40-core AGX3B / G16C B1, 32 KiB TG-SRAM/core,
 * 1,152 GPR32/core, 48 MiB SLC, direct drm_asahi CDM).
 *
 * Machine-checked via TLC (0 errors, safety + liveness) for the simplified
 * Wave 13 single-path execution graph after deleting `persist_b1`,
 * `HYBRID_M_512`, `t5/t6/t7/t8`, `s7/s8`, and legacy sync fallbacks:
 *
 *   1. Concurrent `AGX_BARRIER_NONE` `k_glsl_w12_qkv_prep` +
 *      `k_glsl_w12_swa_rel_mask` / `k_glsl_w12_rel_bias_table_m`:
 *      Models true concurrent execution across both SWA and Full-Attn layers,
 *      verifying Bernstein data-race freedom (disjoint write sets, zero RAW,
 *      zero WAR, zero WAW) AND intra-WG barrier protection before rollback
 *      cell writes, followed by the trailing `AGX_BARRIER_STRONG_USC`.
 *
 *   2. Always-ON `ASYNC_INJECT` Double-Ring CDM Synchronization & Scratch
 *      Realloc Guard (`agx-cdm.cpp:701-740, 1582-1670`, `agx-inkling2.cpp:6387,6659`):
 *      Models concurrent CPU recording/resetting and asynchronous GPU timeline
 *      completion across 2 CDM rings (`ring_cmd[2]`, `ring_ioto[2]`, `ring_arg[2]`),
 *      verifying ZERO ring overwrite while in-flight, strict KV/f_rnn ordering
 *      on the drm_asahi timeline, AND mandatory `agx_cdm_wait` before freeing
 *      and reallocating `dspark_scratch_bo` in BOTH Inject and Draft paths
 *      (ZERO use-after-free!).
 *
 *   3. `SENSE_BARRIER` Occupancy & Zero-Deadlock Safety:
 *      Verifies all 7 surviving Wave 13 `HYBRID_MODE` kernels (zero `persist_b1`,
 *      zero `HYBRID_M_512`): `512T` ONLY for `B=1 HYBRID_MODE=0,1,2 <= 64 GPR32`,
 *      and `256T` for ALL `M=2..8 HYBRID_MODE=3,4 <= 72 GPR32`, guaranteeing
 *      strict `< 1,152` GPR32/core headroom and >= 40 co-resident WGs on 40 cores
 *      across a modeled 2-WG sense-reversing barrier handshake.
 *
 *   4. Inline BF16 `8x8` MMA RelBias in `PASS_MODE=3 Br=32` (`16,384 B` SRAM
 *      Aliasing Safety, `fused_full_flash_decode.comp:1194-1410`):
 *      Models true concurrent 2-subgroup execution across `MaxFaTiles` KV tiles
 *      with BOTH inline BF16 2-pass MMA tiles (`use_inline_mma = TRUE`:
 *      `sh_lo = [0..511]` for `Rcur`, `sh_hi = [512..2047]` for `RbAcc[48x32]`)
 *      AND out-of-band / non-inline tiles (`use_inline_mma = FALSE`), transitioning
 *      into `S` -> in-place `P[0..31]+eM[32]` -> `O`, verifying exact `16,384 B`
 *      SRAM fit (2 WGs/core) and ZERO RAW/WAR/WAW races!
 *)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    MaxRounds,      \* Speculative Verify -> Async Inject -> Draft rounds (e.g. 2)
    MaxFaTiles      \* KV tiles modeled in PASS_MODE=3 Br=32 INLINE_REL_MODE=1 (e.g. 2)

\* Apple M4 Max AGX3B / G16C B1 hardware constants
M4Cores          == 40
M4SimdWidth      == 32
M4SramPerCore    == 32768
M4Gpr32PerCore   == 1152

\* Exact AGX3B occupancy table (mesa/src/asahi/compiler/agx_performance.c:16-19)
MaxThreadsByGpr(g) ==
    IF      g <= 52 THEN 1024
    ELSE IF g <= 56 THEN 896
    ELSE IF g <= 64 THEN 832
    ELSE IF g <= 68 THEN 768
    ELSE IF g <= 72 THEN 704
    ELSE IF g <= 80 THEN 640
    ELSE IF g <= 92 THEN 576
    ELSE                 512

MinVal(a, b) == IF a <= b THEN a ELSE b

ActSgsPerCore(wgT, gpr, sram) ==
    MinVal(MaxThreadsByGpr(gpr) \div wgT, M4SramPerCore \div sram) * (wgT \div M4SimdWidth)

Gpr32PerWg(wgT, gpr) == (wgT \div M4SimdWidth) * gpr

\* --- Subsystem 1 Buffer Sets (exact match to agx-inkling2.cpp:1040-1840) ---
QkvPrepReadSet      == {"q_raw", "k_raw", "v_raw", "qgate_raw", "k_dyn", "v_dyn",
                        "q_clip", "k_conv_w", "v_conv_w", "inp_pos", "s_copy",
                        "k_idxs", "v_idxs", "k_cell_rb", "v_cell_rb"}
QkvPrepWriteMainSet == {"q_out", "qgate_compact", "k_store", "v_store"}
QkvPrepWriteRbSet   == {"k_cell_rb", "v_cell_rb"}
QkvPrepWriteAll     == QkvPrepWriteMainSet \cup QkvPrepWriteRbSet

SwaRelMaskReadSet   == {"r_raw", "sinks_raw", "r_clip", "rel_bias", "inp_pos", "rel_pos", "base_mask"}
SwaRelMaskWriteSet  == {"kq_mask_out"}

RelTableReadSet     == {"r_raw", "sinks_raw", "r_clip", "rel_bias", "inp_pos"}
RelTableWriteSet    == {"rel_table_out", "sinks_compact"}

RelReadSet(lk)  == IF lk = "swa" THEN SwaRelMaskReadSet  ELSE RelTableReadSet
RelWriteSet(lk) == IF lk = "swa" THEN SwaRelMaskWriteSet ELSE RelTableWriteSet

LayerKindSeq == <<"swa", "full">>

\* --- Subsystem 3 Surviving Wave 13 SENSE_BARRIER Hybrid Modes (NO persist_b1, NO HYBRID_M_512) ---
HybridModeSeq == <<"b1_m0", "b1_m1", "b1_m2", "m2to8_m3_nl", "m2to8_m3_lp", "m2to8_m4_nl", "m2to8_m4_lp">>
HybridModes   == {"b1_m0", "b1_m1", "b1_m2", "m2to8_m3_nl", "m2to8_m3_lp", "m2to8_m4_nl", "m2to8_m4_lp"}

HybridSpec(m) ==
    IF      m = "b1_m0"       THEN [batchM |-> 1, hybMode |-> 0, wgT |-> 512, gpr |-> 64, sram |-> 16384]
    ELSE IF m = "b1_m1"       THEN [batchM |-> 1, hybMode |-> 1, wgT |-> 512, gpr |-> 64, sram |-> 16384]
    ELSE IF m = "b1_m2"       THEN [batchM |-> 1, hybMode |-> 2, wgT |-> 512, gpr |-> 64, sram |-> 16384]
    ELSE IF m = "m2to8_m3_nl" THEN [batchM |-> 4, hybMode |-> 3, wgT |-> 256, gpr |-> 72, sram |-> 16384]
    ELSE IF m = "m2to8_m3_lp" THEN [batchM |-> 4, hybMode |-> 3, wgT |-> 256, gpr |-> 72, sram |-> 16384]
    ELSE IF m = "m2to8_m4_nl" THEN [batchM |-> 8, hybMode |-> 4, wgT |-> 256, gpr |-> 56, sram |-> 16384]
    ELSE                           [batchM |-> 8, hybMode |-> 4, wgT |-> 256, gpr |-> 64, sram |-> 16384]

\* --- Subsystem 4 Exact Br=32 INLINE_REL_MODE=1 SRAM Geometry ---
Br32ShQBytes   == 128 * 16 * 4       \* 8,192 B (packed f16vec2 Q)
Br32ShBufU32   == 32 * 64            \* 2,048 u32 words = 8,192 B
Br32ShBufBytes == Br32ShBufU32 * 4   \* 8,192 B
Br32RcurU32    == 32 * 16            \*   512 u32 words: sh_buf[0..511]
Br32RbAccU32   == 48 * 32            \* 1,536 u32 words: sh_buf[512..2047]
Br32TotalSram  == Br32ShQBytes + Br32ShBufBytes  \* 16,384 B

Subgroups == {1, 2}
Rings     == {0, 1}
MaxTl     == 3 * MaxRounds + 1

VARIABLES
    \* --- Subsystem 1: Concurrent AGX_BARRIER_NONE w12_qkv_prep || RelBias ---
    layer_idx,          \* 1..(Len(LayerKindSeq) + 1)
    qkv_pc,             \* "read_write_main" | "intra_bar" | "write_rb" | "wait_usc" | "done"
    rel_pc,             \* "read_inputs" | "write_out" | "wait_usc" | "done"
    qkv_active_r,       \* current active read set of w12_qkv_prep
    qkv_active_w,       \* current active write set of w12_qkv_prep
    rel_active_r,       \* current active read set of concurrent RelBias kernel
    rel_active_w,       \* current active write set of concurrent RelBias kernel
    qkv_rel_race,       \* sticky latch: TRUE on any RAW/WAR/WAW hazard or missing intra-WG barrier

    \* --- Subsystem 2: Always-ON ASYNC_INJECT Double-Ring CDM + Scratch Realloc ---
    round,              \* 1..(MaxRounds + 1)
    cdm_phase,          \* "verify_rec" | "verify_wait" | "inject_realloc_chk" | "inject_rec" |
                        \* "draft_realloc_chk" | "draft_reset" | "draft_rec" | "draft_wait" | "done"
    cur_ring,           \* active recording ring in {0, 1}
    ring_in_flight,     \* [Rings -> 0..MaxTl] timeline point executing on GPU from ring (0 = idle)
    in_flight_point,    \* stream->in_flight_point (0 = drained)
    next_tl,            \* monotonic drm_asahi timeline point
    gpu_completed_tl,   \* latest timeline point completed by GPU asynchronously
    inj_tl,             \* timeline point of latest Inject
    inj_kv_epoch,       \* GPU KV/f_rnn epoch written when Inject completes
    dft_kv_seen,        \* GPU KV/f_rnn epoch seen when Draft runs on GPU
    scratch_gen,        \* generation counter of dspark_scratch_bo in 1..3
    scratch_gpu_tl,     \* latest GPU timeline point that references dspark_scratch_bo
    ring_overwrite_race,\* sticky latch: TRUE if CPU writes a ring while GPU still reads it
    scratch_uaf_race,   \* sticky latch: TRUE if CPU frees dspark_scratch_bo while GPU still uses it
    cdm_order_race,     \* sticky latch: TRUE if Draft observes stale Inject KV/f_rnn epoch

    \* --- Subsystem 3: SENSE_BARRIER Occupancy Safety & 2-WG Handshake ---
    hyb_idx,            \* 1..(Len(HybridModeSeq) + 1)
    sense_wg_pc,        \* [Subgroups -> {"pre", "arrived", "released"}]
    sense_flag,         \* BOOLEAN sense-reversing barrier parity
    sense_occ_violation,\* sticky latch: TRUE if any mode violates GPR32/core or 40-WG co-residency

    \* --- Subsystem 4: PASS_MODE=3 Br=32 INLINE_REL_MODE=1 16,384 B sh_buf Aliasing ---
    fa_sg_pc,           \* [Subgroups -> {"tile_choose", "pre_rcur", "wait_pre_rcur", "load_rcur", "wait_rcur",
                        \*  "mma_rb", "wait_rb_ready", "read_rb", "wait_rb_pass",
                        \*  "p1_qk", "wait_before_s", "p1_write_s", "wait_b1",
                        \*  "p2_read_s", "p2_write_p", "wait_b2", "p3_pv", "done"}]
    fa_tile,            \* [Subgroups -> 1..(MaxFaTiles + 1)]
    fa_tile_inline,     \* WG-uniform BOOLEAN for current tile (TRUE = 2-pass inline MMA, FALSE = non-inline)
    fa_rb_pass,         \* [Subgroups -> 0..1] 2-pass BF16 RelBias MMA (48 distances/pass = 96)
    prev_sh_live,       \* [Subgroups -> BOOLEAN] tracks whether sh_buf still has live readers
    sh_lo_tag,          \* {"empty", "Rcur", "S", "P"} — sh_buf[0..511]
    sh_hi_tag,          \* {"empty", "Rb0", "Rb1", "S", "P"} — sh_buf[512..2047]
    sh_row_tag,         \* [Subgroups -> {"empty", "S", "P"}] per-SG disjoint row partitions in Phase 2
    sh_row_tile,        \* [Subgroups -> 0..MaxFaTiles]
    sram_alias_race     \* sticky latch: TRUE on any RAW/WAR/WAW race in sh_buf[0..2047]

vars == <<
    layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
    round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
    inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
    ring_overwrite_race, scratch_uaf_race, cdm_order_race,
    hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
    fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
    sh_row_tag, sh_row_tile, sram_alias_race
>>

-----------------------------------------------------------------------------
(* Initial State *)

Init ==
    /\ layer_idx           = 1
    /\ qkv_pc              = "read_write_main"
    /\ rel_pc              = "read_inputs"
    /\ qkv_active_r        = {}
    /\ qkv_active_w        = {}
    /\ rel_active_r        = {}
    /\ rel_active_w        = {}
    /\ qkv_rel_race        = FALSE
    /\ round               = 1
    /\ cdm_phase           = "verify_rec"
    /\ cur_ring            = 0
    /\ ring_in_flight      = [r \in Rings |-> 0]
    /\ in_flight_point     = 0
    /\ next_tl             = 0
    /\ gpu_completed_tl    = 0
    /\ inj_tl              = 0
    /\ inj_kv_epoch        = 0
    /\ dft_kv_seen         = 0
    /\ scratch_gen         = 1
    /\ scratch_gpu_tl      = 0
    /\ ring_overwrite_race = FALSE
    /\ scratch_uaf_race    = FALSE
    /\ cdm_order_race      = FALSE
    /\ hyb_idx             = 1
    /\ sense_wg_pc         = [s \in Subgroups |-> "pre"]
    /\ sense_flag          = FALSE
    /\ sense_occ_violation = FALSE
    /\ fa_sg_pc            = [s \in Subgroups |-> "tile_choose"]
    /\ fa_tile             = [s \in Subgroups |-> 1]
    /\ fa_tile_inline      = TRUE
    /\ fa_rb_pass          = [s \in Subgroups |-> 0]
    /\ prev_sh_live        = [s \in Subgroups |-> FALSE]
    /\ sh_lo_tag           = "empty"
    /\ sh_hi_tag           = "empty"
    /\ sh_row_tag          = [s \in Subgroups |-> "empty"]
    /\ sh_row_tile         = [s \in Subgroups |-> 0]
    /\ sram_alias_race     = FALSE

-----------------------------------------------------------------------------
(* Subsystem 1: Concurrent AGX_BARRIER_NONE w12_qkv_prep || RelBias *)

Sub1Done == layer_idx > Len(LayerKindSeq)

QkvPrepMainStep ==
    /\ ~Sub1Done
    /\ qkv_pc = "read_write_main"
    /\ LET rset == QkvPrepReadSet
           wset == QkvPrepWriteMainSet
           haz  == (wset \cap rel_active_w # {}) \/
                   (wset \cap rel_active_r # {}) \/
                   (rset \cap rel_active_w # {})
       IN  /\ qkv_active_r' = rset
           /\ qkv_active_w' = wset
           /\ qkv_rel_race' = (qkv_rel_race \/ haz)
           /\ qkv_pc'       = "intra_bar"
    /\ UNCHANGED <<layer_idx, rel_pc, rel_active_r, rel_active_w,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Intra-WG barrier inside k_glsl_w12_qkv_prep (line 1333) releases hist_cell readers before rollback write
QkvPrepIntraWgBarrier ==
    /\ ~Sub1Done
    /\ qkv_pc = "intra_bar"
    /\ qkv_active_r' = {}
    /\ qkv_pc'       = "write_rb"
    /\ UNCHANGED <<layer_idx, rel_pc, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

QkvPrepRollbackWrite ==
    /\ ~Sub1Done
    /\ qkv_pc = "write_rb"
    /\ LET wset == QkvPrepWriteAll
           haz  == (wset \cap rel_active_w # {}) \/ (wset \cap rel_active_r # {})
       IN  /\ qkv_active_w' = wset
           /\ qkv_rel_race' = (qkv_rel_race \/ haz)
           /\ qkv_pc'       = "wait_usc"
    /\ UNCHANGED <<layer_idx, rel_pc, qkv_active_r, rel_active_r, rel_active_w,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

RelKernelReadStep ==
    /\ ~Sub1Done
    /\ rel_pc = "read_inputs"
    /\ LET lk   == LayerKindSeq[layer_idx]
           rset == RelReadSet(lk)
           haz  == (rset \cap qkv_active_w # {})
       IN  /\ rel_active_r' = rset
           /\ qkv_rel_race' = (qkv_rel_race \/ haz)
           /\ rel_pc'       = "write_out"
    /\ UNCHANGED <<layer_idx, qkv_pc, qkv_active_r, qkv_active_w, rel_active_w,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

RelKernelWriteStep ==
    /\ ~Sub1Done
    /\ rel_pc = "write_out"
    /\ LET lk   == LayerKindSeq[layer_idx]
           wset == RelWriteSet(lk)
           haz  == (wset \cap qkv_active_w # {}) \/ (wset \cap qkv_active_r # {})
       IN  /\ rel_active_w' = wset
           /\ qkv_rel_race' = (qkv_rel_race \/ haz)
           /\ rel_pc'       = "wait_usc"
    /\ UNCHANGED <<layer_idx, qkv_pc, qkv_active_r, qkv_active_w, rel_active_r,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Trailing AGX_BARRIER_STRONG_USC retires BOTH concurrent kernels before Attention starts
StrongUscRetireLayer ==
    /\ ~Sub1Done
    /\ qkv_pc = "wait_usc"
    /\ rel_pc = "wait_usc"
    /\ LET nxt == layer_idx + 1
       IN  /\ layer_idx'    = nxt
           /\ qkv_pc'       = IF nxt > Len(LayerKindSeq) THEN "done" ELSE "read_write_main"
           /\ rel_pc'       = IF nxt > Len(LayerKindSeq) THEN "done" ELSE "read_inputs"
           /\ qkv_active_r' = {}
           /\ qkv_active_w' = {}
           /\ rel_active_r' = {}
           /\ rel_active_w' = {}
    /\ UNCHANGED <<qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

-----------------------------------------------------------------------------
(* Subsystem 2: Always-ON ASYNC_INJECT Double-Ring CDM + Scratch Realloc *)

Sub2Done == cdm_phase = "done"

\* GPU asynchronously advances the drm_asahi timeline queue by 1 completed submission
GpuCompleteNextPoint ==
    /\ Sub1Done
    /\ ~Sub2Done
    /\ gpu_completed_tl < next_tl
    /\ LET done_pt == gpu_completed_tl + 1
       IN  /\ gpu_completed_tl' = done_pt
           /\ inj_kv_epoch'     = IF done_pt = inj_tl THEN inj_kv_epoch + 1 ELSE inj_kv_epoch
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl,
                   inj_tl, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2a: Target Verify records into cur_ring and submits synchronously (wait = TRUE)
CdmVerifyRecordAndSubmit ==
    /\ Sub1Done
    /\ cdm_phase = "verify_rec"
    /\ round <= MaxRounds
    /\ LET busy == ring_in_flight[cur_ring] > gpu_completed_tl
           pt   == next_tl + 1
       IN  /\ ring_overwrite_race' = (ring_overwrite_race \/ busy)
           /\ next_tl'             = pt
           /\ in_flight_point'     = pt
           /\ ring_in_flight'      = [ring_in_flight EXCEPT ![cur_ring] = pt]
           /\ cdm_phase'           = "verify_wait"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gen, scratch_gpu_tl, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Verify waits via agx_cdm_wait -> clears in_flight_point & both ring_in_flight entries
CdmVerifyWaitDone ==
    /\ cdm_phase = "verify_wait"
    /\ gpu_completed_tl >= in_flight_point
    /\ in_flight_point' = 0
    /\ ring_in_flight'  = [r \in Rings |-> 0]
    /\ cdm_phase'       = "inject_realloc_chk"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, next_tl, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gen, scratch_gpu_tl, ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2b-pre: Inject scratch realloc check (agx-inkling2.cpp:6387-6398: agx_cdm_wait before free!)
CdmInjectNoRealloc ==
    /\ cdm_phase = "inject_realloc_chk"
    /\ cdm_phase' = "inject_rec"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

CdmInjectWaitAndReallocScratch ==
    /\ cdm_phase = "inject_realloc_chk"
    /\ scratch_gen = 1
    /\ gpu_completed_tl >= in_flight_point   \* models agx_cdm_wait(ctx->stream, nullptr) at line 6389
    /\ LET uaf == (scratch_gpu_tl > gpu_completed_tl)
       IN  /\ scratch_uaf_race' = (scratch_uaf_race \/ uaf)
           /\ scratch_gen'      = 2
           /\ in_flight_point'  = 0
           /\ ring_in_flight'   = [r \in Rings |-> 0]
           /\ cdm_phase'        = "inject_rec"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, next_tl, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gpu_tl, ring_overwrite_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2b: Inject records into cur_ring using dspark_scratch_bo & submits ALWAYS-ON ASYNC (wait = FALSE)!
CdmInjectSubmitAsync ==
    /\ cdm_phase = "inject_rec"
    /\ LET busy == ring_in_flight[cur_ring] > gpu_completed_tl
           pt   == next_tl + 1
       IN  /\ ring_overwrite_race' = (ring_overwrite_race \/ busy)
           /\ next_tl'             = pt
           /\ inj_tl'              = pt
           /\ in_flight_point'     = pt
           /\ ring_in_flight'      = [ring_in_flight EXCEPT ![cur_ring] = pt]
           /\ scratch_gpu_tl'      = pt   \* GPU will read/write dspark_scratch_bo until pt finishes!
           /\ cdm_phase'           = "draft_realloc_chk"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, gpu_completed_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gen, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2c (branch A): dspark_scratch_bo already large enough -> proceed with Inject STILL IN-FLIGHT!
CdmDraftNoRealloc ==
    /\ cdm_phase = "draft_realloc_chk"
    /\ cdm_phase' = "draft_reset"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2c (branch B): dspark_scratch_bo needs growth -> agx_cdm_wait MUST finish BEFORE agx_bo_free!
CdmDraftWaitAndReallocScratch ==
    /\ cdm_phase = "draft_realloc_chk"
    /\ scratch_gen < 3
    /\ gpu_completed_tl >= in_flight_point   \* models blocking agx_cdm_wait(ctx->stream, nullptr) at line 6661
    /\ LET uaf == (scratch_gpu_tl > gpu_completed_tl)
       IN  /\ scratch_uaf_race' = (scratch_uaf_race \/ uaf)
           /\ scratch_gen'      = scratch_gen + 1
           /\ in_flight_point'  = 0
           /\ ring_in_flight'   = [r \in Rings |-> 0]
           /\ cdm_phase'        = "draft_reset"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, next_tl, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gpu_tl, ring_overwrite_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2d: agx_cdm_stream_reset switches to next_ring = cur_ring ^ 1 whenever in_flight_point != 0,
\* waiting ONLY if next_ring itself still had an older in-flight submission!
CdmDraftResetSwitchRing ==
    /\ cdm_phase = "draft_reset"
    /\ IF in_flight_point # 0 THEN
           LET nxt_ring == 1 - cur_ring
           IN  /\ (ring_in_flight[nxt_ring] = 0 \/ gpu_completed_tl >= ring_in_flight[nxt_ring])
               /\ ring_in_flight' = [ring_in_flight EXCEPT ![nxt_ring] = 0]
               /\ cur_ring'       = nxt_ring
               /\ cdm_phase'      = "draft_rec"
       ELSE
           /\ UNCHANGED <<cur_ring, ring_in_flight>>
           /\ cdm_phase' = "draft_rec"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, in_flight_point, next_tl, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gen, scratch_gpu_tl, ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2e: Draft records into cur_ring (the OTHER ring while Inject is still in-flight!) & submits
CdmDraftRecordAndSubmit ==
    /\ cdm_phase = "draft_rec"
    /\ LET busy == ring_in_flight[cur_ring] > gpu_completed_tl
           pt   == next_tl + 1
       IN  /\ ring_overwrite_race' = (ring_overwrite_race \/ busy)
           /\ next_tl'             = pt
           /\ in_flight_point'     = pt
           /\ ring_in_flight'      = [ring_in_flight EXCEPT ![cur_ring] = pt]
           /\ scratch_gpu_tl'      = pt
           /\ cdm_phase'           = "draft_wait"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cur_ring, gpu_completed_tl, inj_tl, inj_kv_epoch, dft_kv_seen,
                   scratch_gen, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

\* Step 2f: Draft completes on GPU after Inject on the same drm_asahi timeline (strict KV ordering!)
CdmDraftWaitDone ==
    /\ cdm_phase = "draft_wait"
    /\ gpu_completed_tl >= in_flight_point
    /\ LET stale == (inj_kv_epoch < round)
           nxt_r == round + 1
       IN  /\ cdm_order_race'  = (cdm_order_race \/ stale)
           /\ dft_kv_seen'     = inj_kv_epoch
           /\ in_flight_point' = 0
           /\ ring_in_flight'  = [r \in Rings |-> 0]
           /\ round'           = nxt_r
           /\ cdm_phase'       = IF nxt_r > MaxRounds THEN "done" ELSE "verify_rec"
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   cur_ring, next_tl, gpu_completed_tl, inj_tl, inj_kv_epoch,
                   scratch_gen, scratch_gpu_tl, ring_overwrite_race, scratch_uaf_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

-----------------------------------------------------------------------------
(* Subsystem 3: SENSE_BARRIER Occupancy Safety & 2-WG Sense Handshake *)

Sub3Done == hyb_idx > Len(HybridModeSeq)

SenseWgArrive(s) ==
    /\ Sub2Done
    /\ ~Sub3Done
    /\ sense_wg_pc[s] = "pre"
    /\ LET sp       == HybridSpec(HybridModeSeq[hyb_idx])
           wgs_core == MinVal(MaxThreadsByGpr(sp.gpr) \div sp.wgT, M4SramPerCore \div sp.sram)
           bad_rule == \/ (sp.wgT = 512 /\ (sp.batchM # 1 \/ sp.gpr > 64))
                       \/ (sp.batchM > 1 /\ (sp.wgT # 256 \/ sp.gpr > 72))
                       \/ (Gpr32PerWg(sp.wgT, sp.gpr) >= M4Gpr32PerCore)
                       \/ (wgs_core * M4Cores < 40)
       IN  /\ sense_occ_violation' = (sense_occ_violation \/ bad_rule)
           /\ sense_wg_pc'         = [sense_wg_pc EXCEPT ![s] = "arrived"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_flag,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

SenseBarrierFlip ==
    /\ Sub2Done
    /\ ~Sub3Done
    /\ \A s \in Subgroups : sense_wg_pc[s] = "arrived"
    /\ LET nxt == hyb_idx + 1
       IN  /\ sense_flag'  = ~sense_flag
           /\ hyb_idx'     = nxt
           /\ sense_wg_pc' = [s \in Subgroups |-> IF nxt > Len(HybridModeSeq) THEN "released" ELSE "pre"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   sense_occ_violation,
                   fa_sg_pc, fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag,
                   sh_row_tag, sh_row_tile, sram_alias_race>>

-----------------------------------------------------------------------------
(* Subsystem 4: PASS_MODE=3 Br=32 INLINE_REL_MODE=1 16,384 B sh_buf Aliasing *)

\* WG-uniform tile classification: either use_inline_mma = TRUE (2-pass BF16 MMA) or FALSE (non-inline tile)
FaChooseTileMode(use_inl) ==
    /\ Sub3Done
    /\ \A s \in Subgroups : fa_sg_pc[s] = "tile_choose" /\ fa_tile[s] <= MaxFaTiles
    /\ fa_tile_inline' = use_inl
    /\ fa_sg_pc'       = [s \in Subgroups |-> IF use_inl THEN "pre_rcur" ELSE "p1_qk"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Entry to inline-MMA KV tile: if prev_sh_live (tile > 1), wait at barrier (line 1196) before writing Rcur
FaPreRcur(s) ==
    /\ Sub3Done
    /\ fa_sg_pc[s] = "pre_rcur"
    /\ IF prev_sh_live[s] THEN
           fa_sg_pc' = [fa_sg_pc EXCEPT ![s] = "wait_pre_rcur"]
       ELSE
           fa_sg_pc' = [fa_sg_pc EXCEPT ![s] = "load_rcur"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

FaBarPreRcur ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_pre_rcur"
    /\ fa_sg_pc'     = [s \in Subgroups |-> "load_rcur"]
    /\ prev_sh_live' = [s \in Subgroups |-> FALSE]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Load Rcur into sh_buf[0..511] (sh_lo) — ZERO WAR iff no peer is still in Phase 3 reading prior tile's sh_buf!
FaLoadRcur(s) ==
    /\ fa_sg_pc[s] = "load_rcur"
    /\ LET peer_reading_prev == \E p \in Subgroups : fa_sg_pc[p] \in {"p2_read_s", "p2_write_p", "p3_pv", "mma_rb"}
       IN  /\ sram_alias_race' = (sram_alias_race \/ peer_reading_prev)
           /\ sh_lo_tag'       = "Rcur"
           /\ fa_sg_pc'        = [fa_sg_pc EXCEPT ![s] = "wait_rcur"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_hi_tag, sh_row_tag, sh_row_tile>>

\* Barrier at line 1229: Rcur in sh_buf[0..511] visible to all SGs
FaBarRcur ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_rcur"
    /\ fa_sg_pc'   = [s \in Subgroups |-> "mma_rb"]
    /\ fa_rb_pass' = [s \in Subgroups |-> 0]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Inline BF16 8x8 MMA pass (pass in {0, 1}): reads Rcur from sh_lo [0..511], writes RbAcc to disjoint sh_hi [512..2047]!
FaInlineMmaWriteRb(s) ==
    /\ fa_sg_pc[s] = "mma_rb"
    /\ LET rcur_ok    == (sh_lo_tag = "Rcur")
           peer_rd_hi == \E p \in Subgroups : fa_sg_pc[p] \in {"read_rb", "p1_write_s", "p3_pv"}
           rb_tag     == IF fa_rb_pass[s] = 0 THEN "Rb0" ELSE "Rb1"
       IN  /\ sram_alias_race' = (sram_alias_race \/ ~rcur_ok \/ peer_rd_hi)
           /\ sh_hi_tag'       = rb_tag
           /\ fa_sg_pc'        = [fa_sg_pc EXCEPT ![s] = "wait_rb_ready"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_row_tag, sh_row_tile>>

\* Barrier at line 1291: RbAcc[48x32] in sh_buf[512..2047] visible to all SGs
FaBarRbReady ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_rb_ready"
    /\ fa_sg_pc' = [s \in Subgroups |-> "read_rb"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Read RbAcc from sh_buf[512..2047] into private SfMat[4]; pass 0 -> wait_rb_pass (line 1253), pass 1 -> p1_qk with prev_sh_live=TRUE!
FaInlineReadRb(s) ==
    /\ fa_sg_pc[s] = "read_rb"
    /\ LET expected_tag == IF fa_rb_pass[s] = 0 THEN "Rb0" ELSE "Rb1"
           hi_ok        == (sh_hi_tag = expected_tag)
       IN  /\ sram_alias_race' = (sram_alias_race \/ ~hi_ok)
           /\ IF fa_rb_pass[s] = 0 THEN
                  /\ fa_rb_pass'   = [fa_rb_pass   EXCEPT ![s] = 1]
                  /\ fa_sg_pc'     = [fa_sg_pc     EXCEPT ![s] = "wait_rb_pass"]
                  /\ UNCHANGED prev_sh_live
              ELSE
                  /\ prev_sh_live' = [prev_sh_live EXCEPT ![s] = TRUE]
                  /\ fa_sg_pc'     = [fa_sg_pc     EXCEPT ![s] = "p1_qk"]
                  /\ UNCHANGED fa_rb_pass
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile>>

\* Barrier at line 1253: all SGs finished reading pass 0 sh_buf[512..2047] before pass 1 writes it
FaBarRbPass ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_rb_pass"
    /\ fa_sg_pc' = [s \in Subgroups |-> "mma_rb"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Phase 1a: Q*K^T reads sh_q only (disjoint from sh_buf), then waits at prev_sh_live barrier (line 1400) before overwriting sh_buf!
FaPhase1Qk(s) ==
    /\ fa_sg_pc[s] = "p1_qk"
    /\ fa_sg_pc' = [fa_sg_pc EXCEPT ![s] = IF prev_sh_live[s] THEN "wait_before_s" ELSE "p1_write_s"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Barrier at line 1400: drains all SGs from InlineReadRb (or prior tile Phase 3) before ANY writes S into sh_buf[0..2047]
FaBarBeforeWriteS ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_before_s"
    /\ fa_sg_pc'     = [s \in Subgroups |-> "p1_write_s"]
    /\ prev_sh_live' = [s \in Subgroups |-> FALSE]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Phase 1b: Write FP32 scores S into sh_buf[0..2047]
FaPhase1WriteS(s) ==
    /\ fa_sg_pc[s] = "p1_write_s"
    /\ LET peer_busy == \E p \in Subgroups : fa_sg_pc[p] \in {"load_rcur", "mma_rb", "read_rb", "p2_read_s", "p2_write_p", "p3_pv"}
       IN  /\ sram_alias_race' = (sram_alias_race \/ peer_busy)
           /\ sh_lo_tag'       = "S"
           /\ sh_hi_tag'       = "S"
           /\ sh_row_tag'      = [sh_row_tag  EXCEPT ![s] = "S"]
           /\ sh_row_tile'     = [sh_row_tile EXCEPT ![s] = fa_tile[s]]
           /\ fa_sg_pc'        = [fa_sg_pc    EXCEPT ![s] = "wait_b1"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live>>

FaBar1 ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_b1"
    /\ fa_sg_pc' = [s \in Subgroups |-> "p2_read_s"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Phase 2a: Disjoint row-owned read of S
FaPhase2ReadS(s) ==
    /\ fa_sg_pc[s] = "p2_read_s"
    /\ LET own_ok == (sh_row_tag[s] = "S") /\ (sh_row_tile[s] = fa_tile[s])
       IN  /\ sram_alias_race' = (sram_alias_race \/ ~own_ok)
           /\ fa_sg_pc'        = [fa_sg_pc EXCEPT ![s] = "p2_write_p"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile>>

\* Phase 2b: In-place write of packed f16vec2 P[0..31] + eM[32] to SG's own disjoint rows
FaPhase2WriteP(s) ==
    /\ fa_sg_pc[s] = "p2_write_p"
    /\ sh_row_tag' = [sh_row_tag EXCEPT ![s] = "P"]
    /\ fa_sg_pc'   = [fa_sg_pc   EXCEPT ![s] = "wait_b2"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_lo_tag, sh_hi_tag, sh_row_tile, sram_alias_race>>

FaBar2 ==
    /\ \A s \in Subgroups : fa_sg_pc[s] = "wait_b2"
    /\ sh_lo_tag' = "P"
    /\ sh_hi_tag' = "P"
    /\ fa_sg_pc'  = [s \in Subgroups |-> "p3_pv"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile, fa_tile_inline, fa_rb_pass, prev_sh_live, sh_row_tag, sh_row_tile, sram_alias_race>>

\* Phase 3: All SGs read P & eM across sh_buf, setting prev_sh_live=TRUE for next tile!
FaPhase3ReadP(s) ==
    /\ fa_sg_pc[s] = "p3_pv"
    /\ LET all_p == \A p \in Subgroups : (sh_row_tag[p] = "P" /\ sh_row_tile[p] = fa_tile[s])
           nxt   == fa_tile[s] + 1
       IN  /\ sram_alias_race' = (sram_alias_race \/ ~all_p)
           /\ fa_tile'         = [fa_tile      EXCEPT ![s] = nxt]
           /\ prev_sh_live'    = [prev_sh_live EXCEPT ![s] = TRUE]
           /\ fa_sg_pc'        = [fa_sg_pc     EXCEPT ![s] = IF nxt > MaxFaTiles THEN "done" ELSE "tile_choose"]
    /\ UNCHANGED <<layer_idx, qkv_pc, rel_pc, qkv_active_r, qkv_active_w, rel_active_r, rel_active_w, qkv_rel_race,
                   round, cdm_phase, cur_ring, ring_in_flight, in_flight_point, next_tl, gpu_completed_tl,
                   inj_tl, inj_kv_epoch, dft_kv_seen, scratch_gen, scratch_gpu_tl,
                   ring_overwrite_race, scratch_uaf_race, cdm_order_race,
                   hyb_idx, sense_wg_pc, sense_flag, sense_occ_violation,
                   fa_tile_inline, fa_rb_pass, sh_lo_tag, sh_hi_tag, sh_row_tag, sh_row_tile>>

DoneStutter ==
    /\ Sub1Done
    /\ Sub2Done
    /\ Sub3Done
    /\ \A s \in Subgroups : fa_sg_pc[s] = "done"
    /\ UNCHANGED vars

-----------------------------------------------------------------------------
(* Next-State Relation & Specification *)

Next ==
    \/ QkvPrepMainStep
    \/ QkvPrepIntraWgBarrier
    \/ QkvPrepRollbackWrite
    \/ RelKernelReadStep
    \/ RelKernelWriteStep
    \/ StrongUscRetireLayer
    \/ GpuCompleteNextPoint
    \/ CdmVerifyRecordAndSubmit
    \/ CdmVerifyWaitDone
    \/ CdmInjectNoRealloc
    \/ CdmInjectWaitAndReallocScratch
    \/ CdmInjectSubmitAsync
    \/ CdmDraftNoRealloc
    \/ CdmDraftWaitAndReallocScratch
    \/ CdmDraftResetSwitchRing
    \/ CdmDraftRecordAndSubmit
    \/ CdmDraftWaitDone
    \/ \E s \in Subgroups : SenseWgArrive(s)
    \/ SenseBarrierFlip
    \/ \E b \in {TRUE, FALSE} : FaChooseTileMode(b)
    \/ \E s \in Subgroups : FaPreRcur(s)
    \/ FaBarPreRcur
    \/ \E s \in Subgroups : FaLoadRcur(s)
    \/ FaBarRcur
    \/ \E s \in Subgroups : FaInlineMmaWriteRb(s)
    \/ FaBarRbReady
    \/ \E s \in Subgroups : FaInlineReadRb(s)
    \/ FaBarRbPass
    \/ \E s \in Subgroups : FaPhase1Qk(s)
    \/ FaBarBeforeWriteS
    \/ \E s \in Subgroups : FaPhase1WriteS(s)
    \/ FaBar1
    \/ \E s \in Subgroups : FaPhase2ReadS(s)
    \/ \E s \in Subgroups : FaPhase2WriteP(s)
    \/ FaBar2
    \/ \E s \in Subgroups : FaPhase3ReadP(s)
    \/ DoneStutter

Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(QkvPrepMainStep)
    /\ WF_vars(QkvPrepIntraWgBarrier)
    /\ WF_vars(QkvPrepRollbackWrite)
    /\ WF_vars(RelKernelReadStep)
    /\ WF_vars(RelKernelWriteStep)
    /\ WF_vars(StrongUscRetireLayer)
    /\ WF_vars(GpuCompleteNextPoint)
    /\ WF_vars(CdmVerifyRecordAndSubmit)
    /\ WF_vars(CdmVerifyWaitDone)
    /\ WF_vars(CdmInjectNoRealloc)
    /\ WF_vars(CdmInjectWaitAndReallocScratch)
    /\ WF_vars(CdmInjectSubmitAsync)
    /\ WF_vars(CdmDraftNoRealloc)
    /\ WF_vars(CdmDraftWaitAndReallocScratch)
    /\ WF_vars(CdmDraftResetSwitchRing)
    /\ WF_vars(CdmDraftRecordAndSubmit)
    /\ WF_vars(CdmDraftWaitDone)
    /\ \A s \in Subgroups : WF_vars(SenseWgArrive(s))
    /\ WF_vars(SenseBarrierFlip)
    /\ WF_vars(\E b \in {TRUE, FALSE} : FaChooseTileMode(b))
    /\ \A s \in Subgroups : WF_vars(FaPreRcur(s))
    /\ WF_vars(FaBarPreRcur)
    /\ \A s \in Subgroups : WF_vars(FaLoadRcur(s))
    /\ WF_vars(FaBarRcur)
    /\ \A s \in Subgroups : WF_vars(FaInlineMmaWriteRb(s))
    /\ WF_vars(FaBarRbReady)
    /\ \A s \in Subgroups : WF_vars(FaInlineReadRb(s))
    /\ WF_vars(FaBarRbPass)
    /\ \A s \in Subgroups : WF_vars(FaPhase1Qk(s))
    /\ WF_vars(FaBarBeforeWriteS)
    /\ \A s \in Subgroups : WF_vars(FaPhase1WriteS(s))
    /\ WF_vars(FaBar1)
    /\ \A s \in Subgroups : WF_vars(FaPhase2ReadS(s))
    /\ \A s \in Subgroups : WF_vars(FaPhase2WriteP(s))
    /\ WF_vars(FaBar2)
    /\ \A s \in Subgroups : WF_vars(FaPhase3ReadP(s))

-----------------------------------------------------------------------------
(* Safety Invariants *)

TypeOK ==
    /\ layer_idx        \in 1..(Len(LayerKindSeq) + 1)
    /\ round            \in 1..(MaxRounds + 1)
    /\ cur_ring         \in Rings
    /\ next_tl          \in 0..MaxTl
    /\ gpu_completed_tl \in 0..MaxTl
    /\ gpu_completed_tl <= next_tl
    /\ scratch_gen      \in 1..3
    /\ hyb_idx          \in 1..(Len(HybridModeSeq) + 1)
    /\ \A s \in Subgroups : fa_tile[s] \in 1..(MaxFaTiles + 1)
    /\ \A s \in Subgroups : fa_rb_pass[s] \in {0, 1}

\* 1. Concurrent AGX_BARRIER_NONE w12_qkv_prep || RelBias disjoint write-set & Bernstein race freedom
ConcurrentQkvRelDisjointSafe ==
    /\ ~qkv_rel_race
    /\ (qkv_active_w \cap rel_active_w = {})
    /\ (qkv_active_w \cap rel_active_r = {})
    /\ (rel_active_w \cap qkv_active_r = {})
    /\ (QkvPrepWriteAll \cap SwaRelMaskWriteSet = {})
    /\ (QkvPrepWriteAll \cap RelTableWriteSet   = {})

\* 2. Always-ON ASYNC_INJECT double-ring CDM synchronization & scratch realloc guard
DoubleRingCdmSafe ==
    /\ ~ring_overwrite_race
    /\ ~scratch_uaf_race
    /\ ~cdm_order_race
    /\ (cdm_phase \in {"verify_rec", "inject_rec", "draft_rec"}) =>
         (ring_in_flight[cur_ring] <= gpu_completed_tl)
    /\ \A r \in Rings : ring_in_flight[r] <= next_tl

\* 3. SENSE_BARRIER occupancy & zero-deadlock safety across all surviving Wave 13 HYBRID_MODEs
SenseBarrierOccupancySafe ==
    /\ ~sense_occ_violation
    /\ \A m \in HybridModes :
        LET sp == HybridSpec(m)
            wgs_core == MinVal(MaxThreadsByGpr(sp.gpr) \div sp.wgT, M4SramPerCore \div sp.sram)
        IN  /\ (sp.wgT = 512 => (sp.batchM = 1 /\ sp.gpr <= 64))
            /\ (sp.batchM > 1 => (sp.wgT = 256 /\ sp.gpr <= 72))
            /\ Gpr32PerWg(sp.wgT, sp.gpr) < M4Gpr32PerCore
            /\ wgs_core * M4Cores >= 40

\* 4. Inline BF16 8x8 MMA RelBias in PASS_MODE=3 Br=32 16,384 B SRAM aliasing safety
InlineRelBr32SramSafe ==
    /\ ~sram_alias_race
    /\ Br32TotalSram = 16384
    /\ Br32RcurU32 + Br32RbAccU32 = Br32ShBufU32
    /\ M4SramPerCore \div Br32TotalSram = 2
    /\ ActSgsPerCore(256, 88, Br32TotalSram) = 16
    /\ \A s1, s2 \in Subgroups :
        (fa_sg_pc[s1] = "load_rcur") =>
            (fa_sg_pc[s2] \notin {"mma_rb", "read_rb", "p1_write_s", "p2_read_s", "p2_write_p", "p3_pv"})
    /\ \A s1, s2 \in Subgroups :
        (fa_sg_pc[s1] = "mma_rb") =>
            (fa_sg_pc[s2] \notin {"load_rcur", "read_rb", "p1_write_s", "p2_read_s", "p2_write_p", "p3_pv"})
    /\ \A s1, s2 \in Subgroups :
        (fa_sg_pc[s1] = "p1_write_s") =>
            (fa_sg_pc[s2] \notin {"load_rcur", "mma_rb", "read_rb", "p2_read_s", "p2_write_p", "p3_pv"})
    /\ \A s1, s2 \in Subgroups :
        (fa_sg_pc[s1] = "p3_pv") =>
            (fa_sg_pc[s2] \notin {"load_rcur", "mma_rb", "read_rb", "p1_write_s", "p2_read_s", "p2_write_p"})

-----------------------------------------------------------------------------
(* Temporal Liveness Property *)

Wave13Complete ==
    <>( /\ Sub1Done
        /\ Sub2Done
        /\ Sub3Done
        /\ \A s \in Subgroups : fa_sg_pc[s] = "done" )

=============================================================================
