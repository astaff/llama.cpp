------------------------- MODULE AgxDsparkDecodeOpt -------------------------
(*
 * Minimal (~10-20 state) Barrier & Fusion Bottleneck Synthesizer for DSpark Decode:
 *   - Path A: Target Verify (M=2..8, 48 layers/round, agx-inkling2.cpp:6040-6260)
 *   - Path B: DSpark Draft  (M=1..4,  3 layers/round, agx-inkling2.cpp:4577-4854)
 *
 * Models the exact per-layer op DAG and tests concrete fusion hypotheses so TLC
 * immediately proves the exact barrier floor (barriers/layer and total barriers/round).
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    Mode,            \* "verify" | "draft"
    FuseWoPost,      \* TRUE: fuse W_o GEMV epilogue into post_attn ResAdd+RMSNorm
    FuseDownPost,    \* TRUE: fuse ffn_down / moe_down epilogue into post_ffn ResAdd+RMSNorm
    FuseQkvRope,     \* TRUE: fuse Draft QKV GEMV + RoPE/KV-store (or Verify attn_in + qkv_prep)
    MaxWaves

VerifyBaseOps == {
    "attn_in",       \* 1-dispatch fused Q,K,V,QGate,R,K_dyn,V_dyn
    "qkv_prep",      \* ShortConv + RoPE + KV store
    "rel_bias",      \* SWA RelMask / Full RelTable (concurrent with qkv_prep!)
    "full_attn",     \* Flash Attn (PASS_MODE=4)
    "wo",            \* O-proj GEMV (or fused into post_attn)
    "post_attn_rtr", \* 40-WG SENSE_BARRIER ResAdd + Ctrl + FFN RMSNorm + Router
    "moe_gu",        \* Direct MoE Gate+Up+SiTU (s5 / s2_m8)
    "moe_down",      \* Direct MoE Down+WSum (s6 / s3_m8)
    "post_ffn_ctrl"  \* 40-WG SENSE_BARRIER ResAdd + Ctrl + Next Attn RMSNorm
}

DraftBaseOps == {
    "inp_block",     \* Embd + Attn RMSNorm (layer 0) / already fused in post_ffn (layers 1..2)
    "w_qkv",         \* Packed QKV GEMV
    "qkv_rope",      \* RoPE + KV store
    "full_attn",     \* Flash Attn
    "wo",            \* O-proj GEMV
    "post_attn",     \* ResAdd + FFN RMSNorm
    "gate_up_glu",   \* Direct-L1 Fused Gate+Up+GLU (Mode 8)
    "ffn_down",      \* Down proj GEMV
    "post_ffn"       \* ResAdd + Next-Layer Attn RMSNorm
}

ActiveOps ==
    IF Mode = "verify" THEN
        (((VerifyBaseOps
            \ (IF FuseWoPost   THEN {"wo"}       ELSE {}))
            \ (IF FuseDownPost THEN {"moe_down"} ELSE {}))
            \ (IF FuseQkvRope  THEN {"qkv_prep"} ELSE {}))
    ELSE
        ((((DraftBaseOps
            \ {"inp_block"})
            \ (IF FuseWoPost   THEN {"post_attn"} ELSE {}))
            \ (IF FuseDownPost THEN {"post_ffn"}  ELSE {}))
            \ (IF FuseQkvRope  THEN {"qkv_rope"}  ELSE {}))

VerifyDeps(o) ==
    IF      o = "attn_in"       THEN {}
    ELSE IF o = "qkv_prep"      THEN {"attn_in"}
    ELSE IF o = "rel_bias"      THEN {"attn_in"}
    ELSE IF o = "full_attn"     THEN IF FuseQkvRope THEN {"attn_in", "rel_bias"} ELSE {"qkv_prep", "rel_bias"}
    ELSE IF o = "wo"            THEN {"full_attn"}
    ELSE IF o = "post_attn_rtr" THEN IF FuseWoPost THEN {"full_attn"} ELSE {"wo"}
    ELSE IF o = "moe_gu"        THEN {"post_attn_rtr"}
    ELSE IF o = "moe_down"      THEN {"moe_gu"}
    ELSE IF o = "post_ffn_ctrl" THEN IF FuseDownPost THEN {"moe_gu"} ELSE {"moe_down"}
    ELSE {}

DraftDeps(o) ==
    IF      o = "w_qkv"       THEN {}
    ELSE IF o = "qkv_rope"    THEN {"w_qkv"}
    ELSE IF o = "full_attn"   THEN IF FuseQkvRope THEN {"w_qkv"} ELSE {"qkv_rope"}
    ELSE IF o = "wo"          THEN {"full_attn"}
    ELSE IF o = "post_attn"   THEN {"wo"}
    ELSE IF o = "gate_up_glu" THEN IF FuseWoPost THEN {"wo"} ELSE {"post_attn"}
    ELSE IF o = "ffn_down"    THEN {"gate_up_glu"}
    ELSE IF o = "post_ffn"    THEN {"ffn_down"}
    ELSE {}

Deps(o) == IF Mode = "verify" THEN VerifyDeps(o) ELSE DraftDeps(o)

VARIABLES
    done,
    waves

vars == <<done, waves>>

Ready == { o \in ActiveOps \ done : Deps(o) \subseteq done }

TypeOK ==
    /\ done \subseteq ActiveOps
    /\ waves \in 0..MaxWaves

Init ==
    /\ done  = {}
    /\ waves = 0

FireWave ==
    /\ Ready # {}
    /\ waves < MaxWaves
    /\ done'  = done \cup Ready
    /\ waves' = waves + 1

DoneStutter ==
    /\ done = ActiveOps
    /\ UNCHANGED vars

Next == FireWave \/ DoneStutter
Spec == Init /\ [][Next]_vars

CannotFinish == ~(done = ActiveOps)
=============================================================================
