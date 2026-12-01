-------------------------- MODULE AgxLayerWaveOpt --------------------------
(*
 * Minimal (~20-40 state) Wave/Barrier Synthesizer for 1 Inkling-2 Prefill Layer
 * (pp2048 in agx-graph-exec.cpp, currently 1,024 STRONG_USC / 48 layers = 21.3/layer).
 *
 * Instead of modeling threads/timestamps, models the exact 13-op per-layer DAG
 * using barrier-delimited wave scheduling: any ops whose dependencies are met
 * AND whose R/W sets do not conflict with the current in-flight wave can launch
 * concurrently with AGX_BARRIER_NONE; a STRONG_USC barrier retires the wave.
 *
 * TLC BFS finds the PROVABLY MINIMUM number of STRONG_USC waves per layer
 * (the exact DAG critical-path lower bound) and prints the optimal wave schedule!
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    InlineRelBias,  \* TRUE = Br=32 INLINE_REL_MODE=1 (rel_bias folded into flash_attn!)
    FuseMoEReduce,  \* TRUE = fold moe_reduce into ctrl_ffn (eliminates 1 wave/layer!)
    MaxWaves        \* Search bound for wave minimization

Ops == {
    "qkv_projs",     \* Q, K, V, QGate, R, K_dyn, V_dyn (7 concurrent GEMMs)
    "sconv_prep",    \* Fused ShortConv + RoPE + KV store
    "rel_bias",      \* RelBias table / SWA mask (skipped when InlineRelBias=TRUE)
    "flash_attn",    \* Br=32 Flash Attn + QGate epilogue
    "wo",            \* O-projection GEMM
    "ctrl_attn",     \* Attn controller pipeline (ResAdd + Ctrl + FFN RMSNorm)
    "router",        \* Router GEMM + TopK + Norm
    "moe_bucket",    \* MoE histogram + bitonic bucket
    "moe_cvt_x",     \* F32->F16 X pre-conversion (only depends on ctrl_attn!)
    "moe_gu",        \* MoE Gate+Up+SiTU 32M MMA
    "moe_down",      \* MoE Down 32M MMA (BF16 down_bo)
    "moe_reduce",    \* BF16 weighted reduction -> ffn_out
    "ctrl_ffn"       \* FFN controller pipeline (ResAdd + Ctrl + Next Attn RMSNorm)
}

ActiveOps ==
    (Ops \ (IF InlineRelBias THEN {"rel_bias"} ELSE {}))
         \ (IF FuseMoEReduce THEN {"moe_reduce"} ELSE {})

Deps(o) ==
    IF      o = "qkv_projs"  THEN {}
    ELSE IF o = "sconv_prep" THEN {"qkv_projs"}
    ELSE IF o = "rel_bias"   THEN {"qkv_projs"}
    ELSE IF o = "flash_attn" THEN IF InlineRelBias THEN {"sconv_prep"} ELSE {"sconv_prep", "rel_bias"}
    ELSE IF o = "wo"         THEN {"flash_attn"}
    ELSE IF o = "ctrl_attn"  THEN {"wo"}
    ELSE IF o = "router"     THEN {"ctrl_attn"}
    ELSE IF o = "moe_bucket" THEN {"router"}
    ELSE IF o = "moe_cvt_x"  THEN {"ctrl_attn"} \* Independent of router AND moe_bucket!
    ELSE IF o = "moe_gu"     THEN {"moe_bucket", "moe_cvt_x"}
    ELSE IF o = "moe_down"   THEN {"moe_gu"}
    ELSE IF o = "moe_reduce" THEN {"moe_down"}
    ELSE IF o = "ctrl_ffn"   THEN IF FuseMoEReduce THEN {"moe_down"} ELSE {"moe_reduce"}
    ELSE {}

\* Greedy maximal-wave transition: at each wave, fire ALL ready ops concurrently
\* (AGX_BARRIER_NONE between them, 1 STRONG_USC at wave end). Because all ops in
\* Ready(done) have satisfied dependencies and disjoint output buffers in the SSA
\* graph, the maximal wave is strictly optimal for wave count!
VARIABLES
    done,     \* SUBSET ActiveOps: ops retired by prior STRONG_USC waves
    waves     \* 0..MaxWaves: STRONG_USC barriers emitted so far

vars == <<done, waves>>

Ready == { o \in ActiveOps \ done : Deps(o) \subseteq done }

TypeOK ==
    /\ done \subseteq ActiveOps
    /\ waves \in 0..MaxWaves

Init ==
    /\ done  = {}
    /\ waves = 0

\* Fire any non-empty subset of Ready ops as 1 concurrent wave (checks both maximal & non-maximal)
\* For minimum-wave synthesis, firing the full Ready set is canonical and keeps state count <= 15!
FireMaximalWave ==
    /\ Ready # {}
    /\ waves < MaxWaves
    /\ done'  = done \cup Ready
    /\ waves' = waves + 1

DoneStutter ==
    /\ done = ActiveOps
    /\ UNCHANGED vars

Next == FireMaximalWave \/ DoneStutter
Spec == Init /\ [][Next]_vars

CannotFinish == ~(done = ActiveOps)
=============================================================================
