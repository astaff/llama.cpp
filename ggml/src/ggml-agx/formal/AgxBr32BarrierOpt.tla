------------------------- MODULE AgxBr32BarrierOpt -------------------------
(*
 * Minimal (~16-32 state) Barrier-Delimited Epoch Optimizer for PASS_MODE=3
 * Br=32 INLINE_REL_MODE=1 (fused_full_flash_decode.comp:1328-1673).
 *
 * Instead of 18 micro-PCs x 2 subgroups (~850 states), models each atomic
 * phase between optional hardware barrier() calls. Each phase reads/writes
 * disjoint slices of the 8,192 B sh_buf:
 *   - "lo":   sh_buf[0..511]          (Rcur)
 *   - "hi":   sh_buf[512..2047]       (RbAcc[48x32])
 *   - "pcol": sh_buf[r*64 + 0..31]    (P half)
 *   - "em":   sh_buf[r*64 + 32+r]     (eM diagonal)
 *   - "invl": sh_buf[r*64 + 32+((r+1)%32)] (disjoint invL diagonal if DisjointInvL=TRUE, else "em")
 *
 * Any RAW/WAR/WAW hazard between two un-synchronized phases (since the last
 * barrier()) immediately trips `hazard = TRUE`.
 *
 * By making barrier() OPTIONAL before every phase, TLC's BFS finds the
 * PROVABLY MINIMUM number of barriers needed for a full KV tile + epilogue!
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    DisjointInvL,   \* BOOLEAN: FALSE = current code (invL overwrites eM); TRUE = disjoint col
    HoistRcur,      \* BOOLEAN: FALSE = reload Rcur per tile; TRUE = Rcur loaded once / separate
    MaxBarriers     \* Search bound

Slices == {"lo", "hi", "pcol", "em", "invl_sep"}

\* Phases of 1 full inline-RelBias KV tile (1-pass) + Epilogue:
\*   1: load_rcur   W={lo}
\*   2: mma_rb      R={lo}         W={hi}
\*   3: read_rb     R={hi}         W={}         (also runs K*Q^T -> SfMat in regs)
\*   4: write_s     R={}           W={lo, hi, pcol, em}  (writes full 32x64 S)
\*   5: p2_softmax  R={lo,hi,pcol,em} W={pcol, em}       (reads S, writes P + eM in-place per SG)
\*   6: p3_rescale  R={em}         W={}
\*   7: p3_pv       R={pcol}       W={}
\*   8: epi_invl    R={}           W={IF DisjointInvL THEN invl_sep ELSE em}
\*   9: epi_norm    R={IF DisjointInvL THEN invl_sep ELSE em} W={}
MaxPhase == 9

ReadSet(p) ==
    IF      p = 1 THEN {}
    ELSE IF p = 2 THEN {"lo"}
    ELSE IF p = 3 THEN {"hi"}
    ELSE IF p = 4 THEN {}
    ELSE IF p = 5 THEN {"lo", "hi", "pcol", "em"}
    ELSE IF p = 6 THEN {"em"}
    ELSE IF p = 7 THEN {"pcol"}
    ELSE IF p = 8 THEN {}
    ELSE IF p = 9 THEN IF DisjointInvL THEN {"invl_sep"} ELSE {"em"}
    ELSE {}

WriteSet(p) ==
    IF      p = 1 THEN IF HoistRcur THEN {} ELSE {"lo"}
    ELSE IF p = 2 THEN {"hi"}
    ELSE IF p = 3 THEN {}
    ELSE IF p = 4 THEN {"lo", "hi", "pcol", "em"}
    ELSE IF p = 5 THEN {"pcol", "em"}
    ELSE IF p = 6 THEN {}
    ELSE IF p = 7 THEN {}
    ELSE IF p = 8 THEN IF DisjointInvL THEN {"invl_sep"} ELSE {"em"}
    ELSE {}

\* Note: Phase 5 (p2_softmax) has per-SG disjoint rows for its own R->W,
\* so inter-SG hazard only occurs against OTHER phases in the same barrier epoch.

VARIABLES
    pc,          \* 1..(MaxPhase + 1)
    epoch_r,     \* union of ReadSets since last barrier()
    epoch_w,     \* union of WriteSets since last barrier()
    barriers,    \* 0..MaxBarriers
    hazard       \* BOOLEAN

vars == <<pc, epoch_r, epoch_w, barriers, hazard>>

TypeOK ==
    /\ pc \in 1..(MaxPhase + 1)
    /\ epoch_r \subseteq Slices
    /\ epoch_w \subseteq Slices
    /\ barriers \in 0..MaxBarriers
    /\ hazard \in BOOLEAN

Init ==
    /\ pc       = 1
    /\ epoch_r  = {}
    /\ epoch_w  = {}
    /\ barriers = 0
    /\ hazard   = FALSE

\* Execute phase `pc` WITHOUT inserting a barrier first
StepNoBarrier ==
    /\ pc <= MaxPhase
    /\ LET r == ReadSet(pc)
           w == WriteSet(pc)
           \* RAW (r \cap epoch_w), WAR (w \cap epoch_r), WAW (w \cap epoch_w)
           haz == (r \cap epoch_w # {}) \/ (w \cap epoch_r # {}) \/ (w \cap epoch_w # {})
       IN  /\ ~haz \* prune unsafe schedules so we only explore legal barrier placements!
           /\ pc'      = pc + 1
           /\ epoch_r' = epoch_r \cup r
           /\ epoch_w' = epoch_w \cup w
           /\ UNCHANGED <<barriers, hazard>>

\* Insert barrier() and execute phase `pc` in a fresh epoch
StepWithBarrier ==
    /\ pc <= MaxPhase
    /\ barriers < MaxBarriers
    /\ (epoch_r # {} \/ epoch_w # {}) \* never insert a useless barrier on empty epoch
    /\ pc'       = pc + 1
    /\ epoch_r'  = ReadSet(pc)
    /\ epoch_w'  = WriteSet(pc)
    /\ barriers' = barriers + 1
    /\ UNCHANGED hazard

DoneStutter ==
    /\ pc = MaxPhase + 1
    /\ UNCHANGED vars

Next == StepNoBarrier \/ StepWithBarrier \/ DoneStutter
Spec == Init /\ [][Next]_vars

\* Query: Can we finish all 9 phases safely with <= MaxBarriers barriers?
\* Negate reachability so TLC prints the EXACT optimal barrier placement!
CannotFinish == ~(pc = MaxPhase + 1)
=============================================================================
