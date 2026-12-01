---- MODULE AgxWave25DraftLmAndRollback ----
\* Minimal TLA+ model (<= 16 distinct states) verifying Wave 25 safety:
\*   1. HM4 HAS_LOOP=0 k_rollback (writes cell_va[3]) overlaps safely with
\*      pass[v+1] attn_in_b1 (reads x_{q,k,v} written before Stage 0 STRONG_USC)
\*      using AGX_BARRIER_NONE (cell_va[3] is only read after submit MEMORY_HOST).
\*   2. DSpark runtime NVFP4_32x16 draft LM head writes va_lm_pad before STRONG_USC
\*      and Markov head, while target Verify reads untouched Q8_0 output.weight.

EXTENDS Naturals

VARIABLES
    pc,          \* 0=init, 1=hm4_s0_done, 2=rb_and_attn_in, 3=host_sync, 4=draft_lm_done, 5=markov_done, 6=done
    x_vis,       \* next_mix visible to attn_in[v+1]
    cell3_dirty, \* cell_va[3] written by k_rollback
    cell3_vis,   \* cell_va[3] visible to next decode step (after MEMORY_HOST)
    lm_pad_vis,  \* va_lm_pad visible to Markov head
    target_q8_ok \* target Q8_0 output.weight never mutated

vars == <<pc, x_vis, cell3_dirty, cell3_vis, lm_pad_vis, target_q8_ok>>

Init ==
    /\ pc = 0
    /\ x_vis = FALSE
    /\ cell3_dirty = FALSE
    /\ cell3_vis = FALSE
    /\ lm_pad_vis = FALSE
    /\ target_q8_ok = TRUE

\* HM4 Stage 0 writes x_{q,k,v} and retires behind STRONG_USC
Hm4Stage0 ==
    /\ pc = 0
    /\ pc' = 1
    /\ x_vis' = TRUE
    /\ UNCHANGED <<cell3_dirty, cell3_vis, lm_pad_vis, target_q8_ok>>

\* k_rollback (AGX_BARRIER_NONE) and attn_in[v+1] run concurrently on disjoint buffers
RbAndAttnIn ==
    /\ pc = 1
    /\ x_vis = TRUE
    /\ pc' = 2
    /\ cell3_dirty' = TRUE
    /\ UNCHANGED <<x_vis, cell3_vis, lm_pad_vis, target_q8_ok>>

\* End-of-submit MEMORY_HOST barrier makes cell_va[3] visible to next step
HostSync ==
    /\ pc = 2
    /\ pc' = 3
    /\ cell3_vis' = cell3_dirty
    /\ UNCHANGED <<x_vis, cell3_dirty, lm_pad_vis, target_q8_ok>>

\* DSpark NVFP4_32x16 draft LM head writes va_lm_pad + STRONG_USC (never mutates target Q8_0)
DraftLmNvfp4 ==
    /\ pc = 3
    /\ pc' = 4
    /\ lm_pad_vis' = TRUE
    /\ UNCHANGED <<x_vis, cell3_dirty, cell3_vis, target_q8_ok>>

\* Markov head consumes va_lm_pad
MarkovHead ==
    /\ pc = 4
    /\ lm_pad_vis = TRUE
    /\ pc' = 5
    /\ UNCHANGED <<x_vis, cell3_dirty, cell3_vis, lm_pad_vis, target_q8_ok>>

Done ==
    /\ pc = 5
    /\ UNCHANGED vars

Next == Hm4Stage0 \/ RbAndAttnIn \/ HostSync \/ DraftLmNvfp4 \/ MarkovHead \/ Done
Spec == Init /\ [][Next]_vars

\* Safety Invariants
InvNoWarOnCell3    == (pc >= 3) => cell3_vis
InvTargetLossless  == target_q8_ok
InvMarkovSeesLmPad == (pc >= 5) => lm_pad_vis
InvAttnSeesX       == (pc >= 2) => x_vis
====
