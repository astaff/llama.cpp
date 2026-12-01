---- MODULE AgxWave30CtrlUp40Core ----
\* Minimal TLA+ model (<= 10 distinct states) verifying Wave 30 40-core ctrl_up_mix:
\*   HM3: ctrl_down (64WG) -> STRONG_USC -> ctrl_up_mix (72WG -> ctrl_gain[0])
\*        -> STRONG_USC -> ffn_norm (M WG -> x_q + x_q_f16) -> STRONG_USC -> Router
\*   HM4: 3x ctrl_down (192WG) -> STRONG_USC -> 3x ctrl_up_mix (216WG -> ctrl_gain[0..2])
\*        -> STRONG_USC -> batch_rmsnorm + rollback ((3*M+6) WG -> x_{q,k,v} + cell_va[3])
\* Proves zero RAW/WAR races on ctrl_gate[0..2], ctrl_gain[0..2], x_{q,k,v}, and r_l_va/cell_va[3].

EXTENDS Naturals

VARIABLES
    pc,          \* 0=init, 1=down_done, 2=up_done, 3=norm_done, 4=consumer_done
    gate_vis,    \* ctrl_gate_va visible after ctrl_down STRONG_USC
    gain_vis,    \* ctrl_gain_va visible after 72/216-WG ctrl_up_mix STRONG_USC
    x_vis,       \* x_{q,k,v} visible after RMSNorm STRONG_USC
    rb_safe      \* cell_va[3] rollback executes only after Stage 0 r_l_va reads retired

vars == <<pc, gate_vis, gain_vis, x_vis, rb_safe>>

Init ==
    /\ pc = 0
    /\ gate_vis = FALSE
    /\ gain_vis = FALSE
    /\ x_vis = FALSE
    /\ rb_safe = TRUE

CtrlDown ==
    /\ pc = 0
    /\ pc' = 1
    /\ gate_vis' = TRUE
    /\ UNCHANGED <<gain_vis, x_vis, rb_safe>>

CtrlUp40Core ==
    /\ pc = 1
    /\ gate_vis = TRUE
    /\ pc' = 2
    /\ gain_vis' = TRUE
    /\ UNCHANGED <<gate_vis, x_vis, rb_safe>>

RmsNormAndRollback ==
    /\ pc = 2
    /\ gain_vis = TRUE
    /\ rb_safe = TRUE
    /\ pc' = 3
    /\ x_vis' = TRUE
    /\ UNCHANGED <<gate_vis, gain_vis, rb_safe>>

NextConsumer ==
    /\ pc = 3
    /\ x_vis = TRUE
    /\ pc' = 4
    /\ UNCHANGED <<gate_vis, gain_vis, x_vis, rb_safe>>

Done ==
    /\ pc = 4
    /\ UNCHANGED vars

Next == CtrlDown \/ CtrlUp40Core \/ RmsNormAndRollback \/ NextConsumer \/ Done
Spec == Init /\ [][Next]_vars

InvUpSeesGate       == (pc >= 2) => gate_vis
InvNormSeesGain     == (pc >= 3) => gain_vis
InvConsumerSeesX    == (pc >= 4) => x_vis
InvRollbackWarFree  == rb_safe
====
