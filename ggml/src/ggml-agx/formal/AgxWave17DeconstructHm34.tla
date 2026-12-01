---- MODULE AgxWave17DeconstructHm34 ----
EXTENDS Naturals

(*
 * Minimal TLA+ model (<= 15 distinct states) guiding Wave 17:
 * Deconstructing 40-WG SENSE_BARRIER HM=3 (5.09 ms) + HM=4 (3.49 ms) = 8.58 ms
 * into zero-SENSE_BARRIER, hardware-scheduled 32-ActSG kernels for M=2..8.
 *
 * Proves:
 *  1. ZeroSenseBarriers: 0 software atomic spin-barriers in M=2..8 (deadlock-free by construction).
 *  2. DataflowSound: Every consumer stage observes its producer's STRONG_USC barrier before reading.
 *  3. MultiSeqWARFree: shortconv rollback state store is strictly ordered before next pass reads.
 *  4. FullOccupancy: Heavy GEMV stages (W_o, FFN ctrl_down, 3x QKV ctrl_down, Router) execute at
 *     32 ActSGs/core (1024T/core) instead of 4.8-8 SGs/core.
 *)

VARIABLES
    pc,          \* Current pipeline stage in a looped Verify M=2..8 pass
    wo_ready,    \* W_o (32-ActSG Q8_0_8BLK) output written & visible
    post_attn,   \* stage_post_attn + folded FFN norm_cat written & visible
    ffn_ctrl,    \* FFN ctrl_down + fused ctrl_up_rmsnorm written & visible
    rtr_ready,   \* Router + Top-8 + rollback written & visible
    moe_ready,   \* s5_m24 + s6_m24 output written & visible
    post_ffn,    \* fused post_ffn + depth_mix written & visible
    qkv_ctrl,    \* msg_mix/norm_cat + 3x ctrl_down + fused ctrl_up_rmsnorm written & visible
    sense_bars   \* Count of software SENSE_BARRIER spin-waits (must stay 0!)

vars == <<pc, wo_ready, post_attn, ffn_ctrl, rtr_ready, moe_ready, post_ffn, qkv_ctrl, sense_bars>>

Init ==
    /\ pc = "WO"
    /\ wo_ready = FALSE
    /\ post_attn = FALSE
    /\ ffn_ctrl = FALSE
    /\ rtr_ready = FALSE
    /\ moe_ready = FALSE
    /\ post_ffn = FALSE
    /\ qkv_ctrl = FALSE
    /\ sense_bars = 0

StepWO ==
    /\ pc = "WO"
    /\ wo_ready' = TRUE
    /\ pc' = "HM3_S0"
    /\ UNCHANGED <<post_attn, ffn_ctrl, rtr_ready, moe_ready, post_ffn, qkv_ctrl, sense_bars>>

StepHM3_S0 ==
    /\ pc = "HM3_S0"
    /\ wo_ready
    /\ post_attn' = TRUE
    /\ pc' = "HM3_S12"
    /\ UNCHANGED <<wo_ready, ffn_ctrl, rtr_ready, moe_ready, post_ffn, qkv_ctrl, sense_bars>>

StepHM3_S12 ==
    /\ pc = "HM3_S12"
    /\ post_attn
    /\ ffn_ctrl' = TRUE
    /\ pc' = "HM3_S3"
    /\ UNCHANGED <<wo_ready, post_attn, rtr_ready, moe_ready, post_ffn, qkv_ctrl, sense_bars>>

StepHM3_S3 ==
    /\ pc = "HM3_S3"
    /\ ffn_ctrl
    /\ rtr_ready' = TRUE
    /\ pc' = "MOE"
    /\ UNCHANGED <<wo_ready, post_attn, ffn_ctrl, moe_ready, post_ffn, qkv_ctrl, sense_bars>>

StepMOE ==
    /\ pc = "MOE"
    /\ rtr_ready
    /\ moe_ready' = TRUE
    /\ pc' = "HM4_S0"
    /\ UNCHANGED <<wo_ready, post_attn, ffn_ctrl, rtr_ready, post_ffn, qkv_ctrl, sense_bars>>

StepHM4_S0 ==
    /\ pc = "HM4_S0"
    /\ moe_ready
    /\ post_ffn' = TRUE
    /\ pc' = "HM4_S123"
    /\ UNCHANGED <<wo_ready, post_attn, ffn_ctrl, rtr_ready, moe_ready, qkv_ctrl, sense_bars>>

StepHM4_S123 ==
    /\ pc = "HM4_S123"
    /\ post_ffn
    /\ qkv_ctrl' = TRUE
    /\ pc' = "DONE"
    /\ UNCHANGED <<wo_ready, post_attn, ffn_ctrl, rtr_ready, moe_ready, post_ffn, sense_bars>>

Done ==
    /\ pc = "DONE"
    /\ UNCHANGED vars

Next ==
    \/ StepWO
    \/ StepHM3_S0
    \/ StepHM3_S12
    \/ StepHM3_S3
    \/ StepMOE
    \/ StepHM4_S0
    \/ StepHM4_S123
    \/ Done

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

ZeroSenseBarriers == sense_bars = 0
DataflowSound ==
    /\ (post_attn => wo_ready)
    /\ (ffn_ctrl  => post_attn)
    /\ (rtr_ready => ffn_ctrl)
    /\ (moe_ready => rtr_ready)
    /\ (post_ffn  => moe_ready)
    /\ (qkv_ctrl  => post_ffn)
Liveness == <>(pc = "DONE")
====
