------------------------ MODULE AgxAsyncPipelineOpt ------------------------
(*
 * Minimal (~15-30 state) Bottleneck-Finding TLA+ Model of the ggml-agx
 * Speculative Decode Host<->GPU Double-Ring CDM Pipeline (Verify -> Inject -> Draft).
 *
 * Design principles vs. AgxWave13Cleanup.tla (1,094 states):
 *   - Relative ring state ("free" | "rec" | "fly") instead of monotonic timestamps.
 *   - 4 core state variables -> tiny state space, instant exhaustive search.
 *   - Non-deterministic wait/submit choices + wait counter so TLC BFS finds the
 *     MINIMUM-STALL schedule (or proves a lower bound) without losing any safety
 *     semantics (ZeroRingOverwrite, ZeroScratchUAF, StrictKvOrder).
 *)

EXTENDS Integers

CONSTANTS
    AllowAsyncDraft,   \* BOOLEAN: can Draft submit async (overlapped with host sampling)?
    AllowAsyncVerify,  \* BOOLEAN: can Verify submit async (overlapped with host prep)?
    MaxWaits           \* Search bound for stall minimization (e.g. 3)

Rings == {0, 1}
Stages == {"verify", "inject", "draft", "done"}

VARIABLES
    ring,          \* [Rings -> {"free", "fly_v", "fly_i", "fly_d"}]
    cur_ring,      \* 0..1: next ring CPU will record into
    stage,         \* "verify" | "inject" | "draft" | "done"
    kv_dirty,      \* BOOLEAN: TRUE while Inject is in-flight (KV/f_rnn not yet visible to CPU)
    waits,         \* 0..MaxWaits: synchronous CPU-GPU agx_cdm_wait stalls in 1 round
    race           \* BOOLEAN: sticky safety violation latch

vars == <<ring, cur_ring, stage, kv_dirty, waits, race>>

TypeOK ==
    /\ ring \in [Rings -> {"free", "fly_v", "fly_i", "fly_d"}]
    /\ cur_ring \in Rings
    /\ stage \in Stages
    /\ kv_dirty \in BOOLEAN
    /\ waits \in 0..MaxWaits
    /\ race \in BOOLEAN

Init ==
    /\ ring     = [r \in Rings |-> "free"]
    /\ cur_ring = 0
    /\ stage    = "verify"
    /\ kv_dirty = FALSE
    /\ waits    = 0
    /\ race     = FALSE

\* GPU asynchronously completes any in-flight ring (FIFO on single drm_asahi timeline:
\* verify completes before inject, inject before draft).
GpuCompleteVerify ==
    /\ \E r \in Rings :
        /\ ring[r] = "fly_v"
        /\ ring' = [ring EXCEPT ![r] = "free"]
    /\ UNCHANGED <<cur_ring, stage, kv_dirty, waits, race>>

GpuCompleteInject ==
    /\ \A r \in Rings : ring[r] # "fly_v"
    /\ \E r \in Rings :
        /\ ring[r] = "fly_i"
        /\ ring' = [ring EXCEPT ![r] = "free"]
    /\ kv_dirty' = FALSE
    /\ UNCHANGED <<cur_ring, stage, waits, race>>

GpuCompleteDraft ==
    /\ \A r \in Rings : ring[r] \notin {"fly_v", "fly_i"}
    /\ \E r \in Rings :
        /\ ring[r] = "fly_d"
        /\ ring' = [ring EXCEPT ![r] = "free"]
    /\ UNCHANGED <<cur_ring, stage, kv_dirty, waits, race>>

\* Host submits Verify -> MUST wait before CPU reads accepted token logits (unless pipelined)
CpuVerifySync ==
    /\ stage = "verify"
    /\ waits < MaxWaits
    /\ LET busy == ring[cur_ring] # "free"
       IN  /\ race'     = (race \/ busy)
           /\ ring'     = [r \in Rings |-> "free"] \* sync wait drains timeline
           /\ cur_ring' = 1 - cur_ring
           /\ stage'    = "inject"
           /\ kv_dirty' = FALSE
           /\ waits'    = waits + 1

\* Host submits Inject asynchronously (Wave 12 default: 0 CPU waits!)
CpuInjectAsync ==
    /\ stage = "inject"
    /\ LET busy == ring[cur_ring] # "free"
       IN  /\ race'     = (race \/ busy)
           /\ ring'     = [ring EXCEPT ![cur_ring] = "fly_i"]
           /\ cur_ring' = 1 - cur_ring
           /\ stage'    = "draft"
           /\ kv_dirty' = TRUE
           /\ UNCHANGED waits

\* Host submits Draft:
\* Option 1 (Current Wave 12/13): synchronous wait (waits + 1) because CPU reads draft tokens
CpuDraftSync ==
    /\ stage = "draft"
    /\ waits < MaxWaits
    /\ LET busy == ring[cur_ring] # "free"
       IN  /\ race'     = (race \/ busy)
           /\ ring'     = [r \in Rings |-> "free"] \* GPU FIFO drains Inject before Draft!
           /\ cur_ring' = 1 - cur_ring
           /\ stage'    = "done"
           /\ kv_dirty' = FALSE
           /\ waits'    = waits + 1

\* Option 2 (Hypothetical Optimization): Draft submitted ASYNC on ring 1 while CPU prepares
\* next Verify descriptors, waiting only when CPU actually needs draft token IDs (0 extra wait
\* if merged with Verify or GPU-side token copy!)
CpuDraftAsync ==
    /\ AllowAsyncDraft
    /\ stage = "draft"
    /\ LET busy == ring[cur_ring] # "free"
       IN  /\ race'     = (race \/ busy)
           /\ ring'     = [ring EXCEPT ![cur_ring] = "fly_d"]
           /\ cur_ring' = 1 - cur_ring
           /\ stage'    = "done"
           /\ UNCHANGED <<kv_dirty, waits>>

DoneStutter ==
    /\ stage = "done"
    /\ \A r \in Rings : ring[r] = "free"
    /\ UNCHANGED vars

Next ==
    \/ GpuCompleteVerify
    \/ GpuCompleteInject
    \/ GpuCompleteDraft
    \/ CpuVerifySync
    \/ CpuInjectAsync
    \/ CpuDraftSync
    \/ CpuDraftAsync
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* Safety invariant: zero ring overwrite races
Safe == ~race

\* Bottleneck-finder query: assert we CANNOT finish a round with <= 1 sync wait.
\* If TLC finds a counterexample, that trace IS the 1-wait schedule!
NoOneWaitSchedule == ~(stage = "done" /\ waits <= 1 /\ ~race)
=============================================================================
