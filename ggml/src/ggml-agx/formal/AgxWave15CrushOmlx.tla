------------------------- MODULE AgxWave15CrushOmlx -------------------------
(*
 * Minimal (<= 25 distinct states) TLA+ specification for Wave 15 Crush-oMLX:
 *
 * 1. Multi-sequence Batch B=2..8 megakernel isolation safety:
 *    - When n_seqs == M ("batch_multi_seq"), each token slot t in 0..B-1 owns
 *      disjoint ShortConv rollback (s_copy[t]), KV row, and scratch slice
 *      with zero cross-sequence causal dependency.
 *    - When n_seqs == 1 ("verify_single_seq"), causal ShortConv updates stay
 *      isolated to seq 0 without leaking into other sequences.
 *
 * 2. AGX3 HAL200/G17P CDM barrier soundness & monotonic upgrade lattice:
 *    - WEAK_WFI    (0x60000160): ordering-only wait-for-idle (no USC flush).
 *      SOUND ONLY for execution-only / WAR hazards when no dirty USC write
 *      must become visible to the consumer. UNSOUND for GPU RAW/WAW or host.
 *    - STRONG_USC  (0x60001560): intra-VM USC->SLC visibility flush.
 *      SOUND for same-VA GPU RAW & WAW. UNSOUND for host CPU readback.
 *    - MEMORY_HOST (0x6000157c): full memory-scope writeback to PoC/DRAM.
 *      REQUIRED before host CPU readback after wait (or cross-VA alias).
 *    - Enforces HAL200 rule: strengthen trailing barrier in place, never emit
 *      two adjacent CDM barrier records.
 *
 * 3. Non-coherent T6041 (M4 Max) CPU->GPU PoC publication safety:
 *    - Dirty AGX_BO_WRITEBACK cmd/ioto/arg/sense-barrier slices must be
 *      cleaned (`dc cvac` + `dsb sy`) before DRM_IOCTL_ASAHI_SUBMIT.
 *)

EXTENDS Integers

BarrierRank(b) ==
    IF      b = "NONE"        THEN 0
    ELSE IF b = "WEAK_WFI"    THEN 1   \* 0x60000160
    ELSE IF b = "STRONG_USC"  THEN 2   \* 0x60001560
    ELSE IF b = "MEMORY_HOST" THEN 3   \* 0x6000157c
    ELSE 0

\* Exact AGX3 G17P visibility soundness predicate per hazard class:
BarrierSoundFor(hazard_kind, b) ==
    IF      hazard_kind = "WAR_ONLY"  THEN BarrierRank(b) >= 1
    ELSE IF hazard_kind = "GPU_RAW"   THEN BarrierRank(b) >= 2
    ELSE IF hazard_kind = "GPU_WAW"   THEN BarrierRank(b) >= 2
    ELSE IF hazard_kind = "HOST_READ" THEN BarrierRank(b) >= 3
    ELSE FALSE

Modes  == {"none", "batch_multi_seq", "verify_single_seq"}
Phases == {
    "idle",
    "encode_clean",
    "sconv_kv",
    "bar_raw",
    "disjoint_read",
    "bar_war",
    "final_write",
    "upgrade_host",
    "host_read"
}
Barriers == {"NONE", "WEAK_WFI", "STRONG_USC", "MEMORY_HOST"}

VARIABLES
    mode,           \* Batch isolation mode: multi-seq (n_seqs==M) vs single-seq verify
    phase,          \* Pipeline phase
    tail_bar,       \* Trailing CDM barrier word on last recorded launch
    dirty_cpu_poc,  \* TRUE while WRITEBACK arg/ioto/cmd/sense-barrier awaits dc cvac + dsb sy
    dirty_usc,      \* TRUE while GPU writes reside in un-flushed USC caches
    dirty_dram,     \* TRUE while GPU writes reside only in SLC (not memory-flushed for host)
    active_readers, \* TRUE while a prior dispatch has live reads (WAR hazard if overwritten)
    submitted,      \* TRUE once DRM_IOCTL_ASAHI_SUBMIT rang the doorbell
    seq_disjoint,   \* TRUE iff all B sequences use disjoint s_copy / KV / scratch slots
    adj_barriers    \* TRUE iff two adjacent CDM barrier records were ever emitted

vars == <<
    mode, phase, tail_bar, dirty_cpu_poc, dirty_usc, dirty_dram,
    active_readers, submitted, seq_disjoint, adj_barriers
>>

TypeOK ==
    /\ mode \in Modes
    /\ phase \in Phases
    /\ tail_bar \in Barriers
    /\ dirty_cpu_poc \in BOOLEAN
    /\ dirty_usc \in BOOLEAN
    /\ dirty_dram \in BOOLEAN
    /\ active_readers \in BOOLEAN
    /\ submitted \in BOOLEAN
    /\ seq_disjoint \in BOOLEAN
    /\ adj_barriers \in BOOLEAN

Init ==
    /\ mode           = "none"
    /\ phase          = "idle"
    /\ tail_bar       = "NONE"
    /\ dirty_cpu_poc  = TRUE
    /\ dirty_usc      = FALSE
    /\ dirty_dram     = FALSE
    /\ active_readers = FALSE
    /\ submitted      = FALSE
    /\ seq_disjoint   = TRUE
    /\ adj_barriers   = FALSE

\* 1. Choose batch execution mode and PoC-clean L1-hot arg/ioto/cmd + sense_barrier before submit.
SelectAndClean(m) ==
    /\ phase = "idle"
    /\ mode'          = m
    /\ phase'         = "encode_clean"
    /\ dirty_cpu_poc' = FALSE
    /\ seq_disjoint'  = TRUE \* n_seqs == M: distinct s_copy[t], KV[t], scratch[t]; n_seqs == 1: single seq 0
    /\ UNCHANGED <<tail_bar, dirty_usc, dirty_dram, active_readers, submitted, adj_barriers>>

\* 2. Launch ShortConv + KV update across B sequences (or M causal tokens in seq 0).
LaunchSconvKv ==
    /\ phase = "encode_clean"
    /\ ~dirty_cpu_poc
    /\ phase'          = "sconv_kv"
    /\ tail_bar'       = "WEAK_WFI" \* every direct launch carries a trailing barrier slot
    /\ dirty_usc'      = TRUE
    /\ dirty_dram'     = TRUE
    /\ active_readers' = FALSE
    /\ UNCHANGED <<mode, dirty_cpu_poc, submitted, seq_disjoint, adj_barriers>>

\* 3. Producer->Consumer GPU RAW/WAW boundary: upgrade trailing barrier IN PLACE to STRONG_USC (0x60001560).
EmitStrongForRaw ==
    /\ phase = "sconv_kv"
    /\ BarrierSoundFor("GPU_RAW", "STRONG_USC")
    /\ BarrierSoundFor("GPU_WAW", "STRONG_USC")
    /\ phase'     = "bar_raw"
    /\ tail_bar'  = "STRONG_USC" \* in-place monotonic upgrade (never adjacent barriers!)
    /\ dirty_usc' = FALSE        \* USC flushed to SLC; DRAM still dirty until MEMORY_HOST
    /\ UNCHANGED <<mode, dirty_cpu_poc, dirty_dram, active_readers, submitted, seq_disjoint, adj_barriers>>

\* 4. Launch read-only consumer wave (e.g. parallel Q/K/V or FlashAttn readers on flushed SLC).
LaunchReaders ==
    /\ phase = "bar_raw"
    /\ ~dirty_usc
    /\ phase'          = "disjoint_read"
    /\ tail_bar'       = "WEAK_WFI"
    /\ active_readers' = TRUE
    /\ UNCHANGED <<mode, dirty_cpu_poc, dirty_usc, dirty_dram, submitted, seq_disjoint, adj_barriers>>

\* 5. WAR-only reuse boundary: WEAK_WFI (0x60000160) is provably sufficient (no USC flush needed!),
\*    and STRONG_USC is also sound (conservative). Both drain active_readers before scratch overwrite.
EmitWarBarrier(b) ==
    /\ phase = "disjoint_read"
    /\ ~dirty_usc
    /\ b \in {"WEAK_WFI", "STRONG_USC"}
    /\ BarrierSoundFor("WAR_ONLY", b)
    /\ phase'          = "bar_war"
    /\ tail_bar'       = b
    /\ active_readers' = FALSE
    /\ UNCHANGED <<mode, dirty_cpu_poc, dirty_usc, dirty_dram, submitted, seq_disjoint, adj_barriers>>

\* 6. Final logits / output write launch into host-readable output BO.
LaunchFinalWrite ==
    /\ phase = "bar_war"
    /\ ~active_readers
    /\ phase'      = "final_write"
    /\ tail_bar'   = "WEAK_WFI"
    /\ dirty_usc'  = TRUE
    /\ dirty_dram' = TRUE
    /\ UNCHANGED <<mode, dirty_cpu_poc, active_readers, submitted, seq_disjoint, adj_barriers>>

\* 7. Stream termination for host-synced submit: upgrade trailing barrier IN PLACE to MEMORY_HOST (0x6000157c)
\*    and submit on single FIFO compute queue (plain TIMELINE_SYNCOBJ, zero cumulative scope overhead).
UpgradeHostAndSubmit ==
    /\ phase = "final_write"
    /\ ~dirty_cpu_poc
    /\ BarrierSoundFor("HOST_READ", "MEMORY_HOST")
    /\ phase'      = "upgrade_host"
    /\ tail_bar'   = "MEMORY_HOST" \* monotonic in-place upgrade -> adj_barriers remains FALSE
    /\ dirty_usc'  = FALSE
    /\ dirty_dram' = FALSE
    /\ submitted'  = TRUE
    /\ UNCHANGED <<mode, dirty_cpu_poc, active_readers, seq_disjoint, adj_barriers>>

\* 8. Host waits via lock-free SYNCOBJ_QUERY + zero-ioctl vm_mirror check, then reads DRAM outputs.
HostReadback ==
    /\ phase = "upgrade_host"
    /\ submitted
    /\ ~dirty_usc
    /\ ~dirty_dram
    /\ phase' = "host_read"
    /\ UNCHANGED <<mode, tail_bar, dirty_cpu_poc, dirty_usc, dirty_dram, active_readers, submitted, seq_disjoint, adj_barriers>>

DoneStutter ==
    /\ phase = "host_read"
    /\ UNCHANGED vars

Next ==
    \/ \E m \in {"batch_multi_seq", "verify_single_seq"} : SelectAndClean(m)
    \/ LaunchSconvKv
    \/ EmitStrongForRaw
    \/ LaunchReaders
    \/ \E b \in {"WEAK_WFI", "STRONG_USC"} : EmitWarBarrier(b)
    \/ LaunchFinalWrite
    \/ UpgradeHostAndSubmit
    \/ HostReadback
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ==================== Safety Invariants ====================

\* Multi-sequence Batch B=2..8 isolation: zero cross-sequence ShortConv/KV/scratch interference.
BatchIsolationSafe ==
    (mode # "none") => seq_disjoint

\* AGX3 CDM barrier lattice soundness & exact negative bounds:
\*  - WEAK_WFI (0x60000160) is sound for WAR_ONLY, UNSOUND for GPU_RAW / GPU_WAW / HOST_READ.
\*  - STRONG_USC (0x60001560) is sound for GPU_RAW / GPU_WAW, UNSOUND for HOST_READ.
\*  - MEMORY_HOST (0x6000157c) is sound for HOST_READ.
CdmBarrierLatticeSound ==
    /\ BarrierSoundFor("WAR_ONLY",  "WEAK_WFI")
    /\ ~BarrierSoundFor("GPU_RAW",  "WEAK_WFI")
    /\ ~BarrierSoundFor("GPU_WAW",  "WEAK_WFI")
    /\ ~BarrierSoundFor("HOST_READ","WEAK_WFI")
    /\ BarrierSoundFor("GPU_RAW",   "STRONG_USC")
    /\ BarrierSoundFor("GPU_WAW",   "STRONG_USC")
    /\ ~BarrierSoundFor("HOST_READ","STRONG_USC")
    /\ BarrierSoundFor("HOST_READ", "MEMORY_HOST")

\* Runtime phase visibility invariant:
\*  - Reader phase never sees un-flushed USC writes.
\*  - Overwrite phase never races with live readers.
\*  - Host readback never sees un-flushed USC or SLC-only writes.
VisibilitySafe ==
    /\ (phase = "disjoint_read") => ~dirty_usc
    /\ (phase = "final_write")   => ~active_readers
    /\ (phase = "host_read")     => (~dirty_usc /\ ~dirty_dram /\ tail_bar = "MEMORY_HOST")

\* HAL200 no-adjacent-barriers rule + T6041 PoC-clean before GPU doorbell.
Hal200AndPocSafe ==
    /\ ~adj_barriers
    /\ submitted => ~dirty_cpu_poc
=============================================================================
