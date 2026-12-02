#include "agx-inkling2-scratch.h"
#include "agx-inkling2-shaders-w61.h"
#include <mutex>
#include <unordered_map>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

static void w4_read_scale_params(const struct ggml_tensor * t, float * s, float * b) {
    std::memcpy(s, t->op_params, sizeof(float));
    std::memcpy(b, reinterpret_cast<const char *>(t->op_params) + 4, sizeof(float));
}

static bool w4_tensor_in_va_range(const struct ggml_tensor * t, uint64_t base, uint64_t size) {
    const uint64_t va = agx_tensor_gpu_va(t);
    return va != 0 && va >= base && va < base + size;
}

static bool w4_parse_blk_name(const char * name, int * out_blk, const char ** out_suffix) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return false;
    char * endp = nullptr;
    long idx = std::strtol(name + 4, &endp, 10);
    if (!endp || *endp != '.' || idx < 0 || idx >= (long) AGX_INKLING2_MAX_PHYS_LAYERS) return false;
    *out_blk = (int) idx;
    *out_suffix = endp + 1;
    return true;
}

static void w4_register_weight_tensor(const struct ggml_tensor * t, agx_inkling2_model_tensors & W) {
    if (!t || !t->name[0] || agx_tensor_gpu_va(t) == 0) return;
    const char * nm = t->name;
    if (std::strcmp(nm, "token_embd.weight") == 0)        { W.tok_embd = t; return; }
    if (std::strcmp(nm, "token_embd_norm.weight") == 0 ||
        std::strcmp(nm, "blk.0.token_embd_norm.weight") == 0) { W.tok_norm = t; return; }
    if (std::strcmp(nm, "output.weight") == 0)            { W.output = t; return; }
    if (std::strcmp(nm, "output_norm.weight") == 0)       { W.output_norm = t; return; }
    if (std::strcmp(nm, "output_res_query.weight") == 0)  { W.output_res_query = t; return; }

    int blk = -1;
    const char * sfx = nullptr;
    if (!w4_parse_blk_name(nm, &blk, &sfx)) return;

    auto & L = W.layers[blk];
    if      (std::strcmp(sfx, "attn_q.weight") == 0)          L.wq = t;
    else if (std::strcmp(sfx, "attn_k.weight") == 0)          L.wk = t;
    else if (std::strcmp(sfx, "attn_v.weight") == 0)          L.wv = t;
    else if (std::strcmp(sfx, "attn_output.weight") == 0)     L.wo = t;
    else if (std::strcmp(sfx, "attn_gate.weight") == 0)       L.wqkv_gate = t;
    else if (std::strcmp(sfx, "attn_q_clip.weight") == 0)     L.attn_q_clip = t;
    else if (std::strcmp(sfx, "attn_sink_proj.weight") == 0)  L.attn_sink_proj = t;
    else if (std::strcmp(sfx, "attn_rel.weight") == 0)        L.attn_rel = t;
    else if (std::strcmp(sfx, "attn_rel_bias.weight") == 0)   L.attn_rel_bias = t;
    else if (std::strcmp(sfx, "attn_rel_clip.weight") == 0)   L.attn_rel_clip = t;
    else if (std::strcmp(sfx, "attn_k_conv.weight") == 0)     L.attn_k_conv = t;
    else if (std::strcmp(sfx, "attn_v_conv.weight") == 0)     L.attn_v_conv = t;
    else if (std::strcmp(sfx, "attn_post_conv.weight") == 0)  L.attn_post_conv = t;
    else if (std::strcmp(sfx, "ffn_post_conv.weight") == 0)   L.ffn_post_conv = t;
    else if (std::strcmp(sfx, "attn_norm.weight") == 0)       L.attn_norm = t;
    else if (std::strcmp(sfx, "attn_q_inp_norm.weight") == 0) L.attn_q_inp_norm = t;
    else if (std::strcmp(sfx, "attn_k_inp_norm.weight") == 0) L.attn_k_inp_norm = t;
    else if (std::strcmp(sfx, "attn_v_inp_norm.weight") == 0) L.attn_v_inp_norm = t;
    else if (std::strcmp(sfx, "attn_k_conv_proj.weight") == 0) L.attn_k_conv_proj = t;
    else if (std::strcmp(sfx, "attn_v_conv_proj.weight") == 0) L.attn_v_conv_proj = t;
    else if (std::strcmp(sfx, "attn_res_query.weight") == 0)  L.attn_res_query = t;
    else if (std::strcmp(sfx, "ffn_res_query.weight") == 0)   L.ffn_res_query = t;
    else if (std::strcmp(sfx, "ffn_norm.weight") == 0)        L.ffn_norm = t;
    else if (std::strcmp(sfx, "ffn_gate_inp.weight") == 0)    L.ffn_gate_inp = t;
    else if (std::strcmp(sfx, "exp_probs_b.bias") == 0 ||
             std::strcmp(sfx, "ffn_exp_probs_b.bias") == 0)    L.ffn_exp_probs_b = t;
    else if (std::strcmp(sfx, "ffn_gate_up_exps.weight") == 0) L.ffn_gate_up_exps   = t;
    else if (std::strcmp(sfx, "ffn_down_exps.weight") == 0)    L.ffn_down_exps      = t;
    else if (std::strcmp(sfx, "ffn_gate_up_exps.scale") == 0)  L.ffn_gate_up_exps_s = t;
    else if (std::strcmp(sfx, "ffn_down_exps.scale") == 0)     L.ffn_down_exps_s    = t;
    else if (blk >= 6 && blk < 18) {
        auto & LP = W.loop_layers[blk - 6];
        if      (std::strcmp(sfx, "loop_msg_query.weight") == 0)        LP.msg_query = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_down.weight") == 0)      LP.ctrl_down[0] = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_gain.weight") == 0)      LP.ctrl_gain[0] = t;
        else if (std::strcmp(sfx, "loop_q_ctrl_forget.weight") == 0)    LP.ctrl_forget[0] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_down.weight") == 0)      LP.ctrl_down[1] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_gain.weight") == 0)      LP.ctrl_gain[1] = t;
        else if (std::strcmp(sfx, "loop_k_ctrl_forget.weight") == 0)    LP.ctrl_forget[1] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_down.weight") == 0)      LP.ctrl_down[2] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_gain.weight") == 0)      LP.ctrl_gain[2] = t;
        else if (std::strcmp(sfx, "loop_v_ctrl_forget.weight") == 0)    LP.ctrl_forget[2] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_down.weight") == 0)    LP.ctrl_down[3] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_gain.weight") == 0)    LP.ctrl_gain[3] = t;
        else if (std::strcmp(sfx, "loop_ffn_ctrl_forget.weight") == 0)  LP.ctrl_forget[3] = t;
    }
}

bool agx_i2_discover_inkling2_cgraph(const struct ggml_cgraph * cgraph, w4_discovered_graph & out) {
    if (!cgraph || cgraph->n_nodes < 512) return false;

    const bool   mk_dbg     = agx_flag_mk_debug();
    static int   mk_dbg_fail_prints = 0;
#define W4_MK_FAIL(...) do { \
        if (mk_dbg && mk_dbg_fail_prints < 8) { \
            ++mk_dbg_fail_prints; \
            std::fprintf(stderr, "[ggml-agx MK DISCOVER FAIL] " __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
        return false; \
    } while (0)

    agx_inkling2_fill_default_hparams(&out.hp);

    // 1. Scan leafs & nodes to harvest weights, inputs, 48 FLASH_ATTN_EXT, 48 RS GET_ROWS, and outputs
    for (int i = 0; i < cgraph->n_leafs; ++i) {
        w4_register_weight_tensor(cgraph->leafs[i], out.W);
    }

    const struct ggml_tensor * fa_nodes[48]      = {};
    int                        fa_node_idx[48]   = {};
    int                        n_fa              = 0;
    const struct ggml_tensor * rs_get_rows[48]   = {};
    int                        n_rs_gr           = 0;
    const struct ggml_tensor * l_out_nodes[48]   = {};
    const struct ggml_tensor * inp_tokens        = nullptr;
    const struct ggml_tensor * inp_pos           = nullptr;
    const struct ggml_tensor * rs_s_copy         = nullptr;
    const struct ggml_tensor * inp_out_ids       = nullptr;
    const struct ggml_tensor * tok_norm_out      = nullptr;
    const struct ggml_tensor * out_norm_out      = nullptr;
    const struct ggml_tensor * result_norm_node  = nullptr;
    const struct ggml_tensor * lm_head_node      = nullptr;
    const struct ggml_tensor * result_output     = nullptr;

    const struct ggml_tensor * rtr_div_node = nullptr;
    bool found_situ_params     = false;
    bool found_tau_params      = false;
    bool found_rtr_params      = false;
    bool found_qk_clip         = false;
    bool found_rel_clip        = false;
    bool cgraph_uses_exp_bias  = false;
    bool cgraph_uses_exp_scale = false;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) {
                w4_register_weight_tensor(n->src[s], out.W);
                if (n->src[s]->name[0]) {
                    if (std::strstr(n->src[s]->name, "exp_probs_b") != nullptr) cgraph_uses_exp_bias = true;
                    if (std::strstr(n->src[s]->name, "_exps.scale") != nullptr) cgraph_uses_exp_scale = true;
                }
            }
        }
        if (n->op == GGML_OP_ADD && n->ne[0] == 128 && n->src[0] &&
            n->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(n->src[0]) == GGML_UNARY_OP_SIGMOID) {
            cgraph_uses_exp_bias = true;
        }

        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            if (n_fa >= 48) return false; // not 48-pass Inkling-2-Mini
            fa_nodes[n_fa]    = n;
            fa_node_idx[n_fa] = i;
            ++n_fa;
        } else if (n->op == GGML_OP_GET_ROWS && n->src[0] && n->src[1]) {
            if (std::strcmp(n->src[0]->name, "token_embd.weight") == 0) {
                inp_tokens = n->src[1];
            } else if (std::strncmp(n->src[1]->name, "rs_s_copy", 9) == 0) {
                rs_s_copy = n->src[1];
                if (n_rs_gr < 48) rs_get_rows[n_rs_gr++] = n;
            } else if (std::strncmp(n->src[1]->name, "out_ids", 7) == 0 ||
                       std::strncmp(n->src[1]->name, "inp_out_ids", 11) == 0) {
                inp_out_ids = n->src[1];
            }
        } else if (n->op == GGML_OP_MUL && n->src[0] && n->src[1]) {
            if (std::strcmp(n->src[1]->name, "token_embd_norm.weight") == 0 ||
                std::strcmp(n->src[1]->name, "blk.0.token_embd_norm.weight") == 0) {
                tok_norm_out = n;
                if (n->src[0]->op == GGML_OP_RMS_NORM) {
                    std::memcpy(&out.hp.f_norm_rms_eps, n->src[0]->op_params, sizeof(float));
                }
            } else if (std::strcmp(n->src[1]->name, "output_norm.weight") == 0) {
                out_norm_out = n;
            }
        } else if (n->op == GGML_OP_MUL_MAT && n->src[0] && std::strcmp(n->src[0]->name, "output.weight") == 0) {
            lm_head_node = n;
        }

        if (n->name[0]) {
            if (std::strcmp(n->name, "result_output") == 0) {
                result_output = n;
            } else if (std::strcmp(n->name, "result_norm") == 0) {
                result_norm_node = n;
                if (!inp_out_ids && n->op == GGML_OP_GET_ROWS && n->src[1]) {
                    inp_out_ids = n->src[1];
                }
            } else if (std::strncmp(n->name, "l_out-", 6) == 0) {
                int il = std::atoi(n->name + 6);
                // Prefer the primary residual ADD node so backend_sched split-copies never clobber l_out_nodes[il]
                if (il >= 0 && il < 48 && (!l_out_nodes[il] || n->op == GGML_OP_ADD)) {
                    l_out_nodes[il] = n;
                }
            }
        }

        // Structural (+ name-independent) SiTU extraction:
        //   situ(gate, up) = MUL(MUL(SCALE(TANH(SCALE(gate, 1/beta)), beta), SIGMOID(gate)), [SCALE(TANH(SCALE(up, 1/lb)), lb)])
        if (!found_situ_params && n->op == GGML_OP_MUL && n->src[0] && n->src[1]) {
            const struct ggml_tensor * act_mul = n->src[0];
            const struct ggml_tensor * up_node = n->src[1];
            if (act_mul->op == GGML_OP_MUL && act_mul->src[0] && act_mul->src[1] &&
                act_mul->src[0]->op == GGML_OP_SCALE &&
                act_mul->src[0]->src[0] && act_mul->src[0]->src[0]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(act_mul->src[0]->src[0]) == GGML_UNARY_OP_TANH &&
                act_mul->src[1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(act_mul->src[1]) == GGML_UNARY_OP_SIGMOID) {
                float sb = 1.0f, bb = 0.0f;
                w4_read_scale_params(act_mul->src[0], &sb, &bb);
                out.hp.situ_beta = sb;
                if (up_node->op == GGML_OP_SCALE && up_node->src[0] && up_node->src[0]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(up_node->src[0]) == GGML_UNARY_OP_TANH) {
                    float slb = 1.0f, blb = 0.0f;
                    w4_read_scale_params(up_node, &slb, &blb);
                    out.hp.situ_linear_beta = slb;
                } else {
                    out.hp.situ_linear_beta = 0.0f;
                }
                found_situ_params = true;
            }
        }

        // Direct tau subgraph extraction from outer SCALE_BIAS(LOG(CLAMP(SCALE(SCALE(CPY(inp_pos))))))
        if (!found_tau_params && n->op == GGML_OP_SCALE && n->src[0] && n->src[0]->op == GGML_OP_LOG) {
            const struct ggml_tensor * lg = n->src[0];
            if (lg->src[0] && lg->src[0]->op == GGML_OP_CLAMP &&
                lg->src[0]->src[0] && lg->src[0]->src[0]->op == GGML_OP_SCALE &&
                lg->src[0]->src[0]->src[0] && lg->src[0]->src[0]->src[0]->op == GGML_OP_SCALE &&
                lg->src[0]->src[0]->src[0]->src[0] && lg->src[0]->src[0]->src[0]->src[0]->op == GGML_OP_CPY) {
                const struct ggml_tensor * pos_t = lg->src[0]->src[0]->src[0]->src[0]->src[0];
                if (pos_t && pos_t->type == GGML_TYPE_I32) {
                    inp_pos = pos_t;
                    float inv_floor = 0.0f, b0 = 0.0f;
                    w4_read_scale_params(lg->src[0]->src[0], &inv_floor, &b0);
                    if (inv_floor > 0.0f) {
                        out.hp.n_log_scale_floor = (uint32_t) std::llround(1.0 / (double) inv_floor);
                    }
                    float alpha = 0.0f, one = 0.0f;
                    w4_read_scale_params(n, &alpha, &one);
                    out.hp.f_log_scale_alpha = alpha;
                    found_tau_params = true;
                }
            }
        }

        // Capture Q/R clip thresholds from first Qcur / Rcur L2_NORM
        if (!found_qk_clip && n->op == GGML_OP_L2_NORM &&
            ((n->ne[0] == 128 && n->ne[1] == 24) ||
             (n->src[0] && n->src[0]->op == GGML_OP_MUL && n->src[0]->src[1] &&
              std::strstr(n->src[0]->src[1]->name, "attn_q_clip") != nullptr))) {
            std::memcpy(&out.hp.f_qk_clip, n->op_params, sizeof(float));
            found_qk_clip = true;
        }
        if (!found_rel_clip && n->op == GGML_OP_L2_NORM &&
            ((n->ne[0] <= 64 && n->ne[1] == 24) ||
             (n->src[0] && n->src[0]->op == GGML_OP_MUL && n->src[0]->src[1] &&
              std::strstr(n->src[0]->src[1]->name, "attn_rel_clip") != nullptr))) {
            std::memcpy(&out.hp.f_relative_clip, n->op_params, sizeof(float));
            found_rel_clip = true;
        }

        // Capture router norm_eps (from DIV) & weights_scale (from downstream SCALE through ggml_reshape_3d!)
        if (!found_rtr_params && n->op == GGML_OP_DIV && n->src[1] && n->src[1]->op == GGML_OP_SCALE &&
            n->src[1]->src[0] && n->src[1]->src[0]->op == GGML_OP_SUM_ROWS && n->ne[0] == 8) {
            float s1 = 1.0f, b1 = 0.0f;
            w4_read_scale_params(n->src[1], &s1, &b1);
            out.hp.expert_weights_norm_eps = b1;
            out.hp.expert_weights_scale    = 1.0f;
            rtr_div_node                   = n;
            found_rtr_params               = true;
        } else if (rtr_div_node && n->op == GGML_OP_SCALE && n->src[0] &&
                   w4_strip_views(n->src[0]) == rtr_div_node) {
            float ws = 1.0f, wb = 0.0f;
            w4_read_scale_params(n, &ws, &wb);
            if (wb == 0.0f && ws > 0.0f) {
                out.hp.expert_weights_scale = ws;
            }
            rtr_div_node = nullptr; // captured first layer's exact expert_weights_scale
        }
    }

    // Must be 48-pass Inkling-2-Mini decode with 1 <= M <= 8 and all hparams verified
    if (n_fa != 48) {
        return false; // not a 48-pass Inkling-2-Mini graph (e.g., DSpark, prefill split, other model)
    }
    if (n_rs_gr != 48 || !inp_tokens || !inp_pos || !rs_s_copy ||
        !tok_norm_out || !out_norm_out || !lm_head_node || !result_output ||
        !found_situ_params || !found_tau_params || !found_rtr_params || !found_qk_clip || !found_rel_clip) {
        W4_MK_FAIL("basic: n_fa=%d n_rs=%d tok=%d pos=%d scopy=%d tn=%d on=%d lm=%d ro=%d "
                       "situ=%d tau=%d rtr=%d qk=%d rel=%d",
                       n_fa, n_rs_gr, !!inp_tokens, !!inp_pos, !!rs_s_copy, !!tok_norm_out,
                       !!out_norm_out, !!lm_head_node, !!result_output,
                       (int) found_situ_params, (int) found_tau_params, (int) found_rtr_params,
                       (int) found_qk_clip, (int) found_rel_clip);
    }
    if (inp_tokens->type != GGML_TYPE_I32 || inp_tokens->ne[1] != 1 ||
        inp_tokens->ne[0] < 1 || inp_tokens->ne[0] > (int64_t) AGX_SLC_ARENA_MAX_M) {
        W4_MK_FAIL("M=%lld ne1=%lld type=%d (max_M=%u)",
                       (long long) inp_tokens->ne[0], (long long) inp_tokens->ne[1],
                       (int) inp_tokens->type, (unsigned) AGX_SLC_ARENA_MAX_M);
    }
    if (rs_s_copy->ne[0] < 1 || rs_s_copy->ne[0] > (int64_t) AGX_SLC_ARENA_MAX_M) {
        W4_MK_FAIL("rs_s_copy->ne[0]=%lld out of [1..%u]",
                       (long long) rs_s_copy->ne[0], (unsigned) AGX_SLC_ARENA_MAX_M);
    }

    // Harvest attn_rel_bias from fa_nodes[v]->src[6] (banded) or src[3] (legacy) BEFORE weight check:
    // Because BF16 GGML_OP_PAD may run on CPU in split 0, the GPU split often sees the
    // already-padded [n_rel, n_extent+1] GPU split-copy as table->src[0] without the original weight name!
    for (uint32_t v = 0; v < 48; ++v) {
        uint32_t ip = (v < 18u) ? v : ((v < 30u) ? (6u + (v - 18u)) : ((v < 42u) ? (6u + (v - 30u)) : (18u + (v - 42u))));
        if (out.W.layers[ip].attn_rel_bias) continue;
        if (ggml_flash_attn_ext_has_banded_rel_bias(fa_nodes[v])) {
            const struct ggml_tensor * tbl = fa_nodes[v]->src[6];
            if (tbl) {
                if (tbl->op == GGML_OP_CONT) tbl = tbl->src[0];
                tbl = w4_strip_views(tbl);
                if (tbl && tbl->op == GGML_OP_MUL_MAT && tbl->src[0]) {
                    const struct ggml_tensor * rb = w4_strip_views(tbl->src[0]);
                    if (rb && agx_tensor_gpu_va(rb) != 0) {
                        out.W.layers[ip].attn_rel_bias = rb;
                        out.rel_bias_padded[ip]        = false;
                    }
                }
            }
            continue;
        }
        const struct ggml_tensor * m_in  = fa_nodes[v]->src[3];
        const struct ggml_tensor * add_m = (m_in && m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
        if (!add_m || add_m->op != GGML_OP_ADD || !add_m->src[0]) continue;
        const struct ggml_tensor * gr = add_m->src[0];
        if (gr->op == GGML_OP_CONT) gr = gr->src[0];
        gr = w4_strip_views(gr);
        if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0]) continue;
        const struct ggml_tensor * tbl = gr->src[0];
        if (tbl->op == GGML_OP_CONT) tbl = tbl->src[0];
        tbl = w4_strip_views(tbl);
        if (tbl && tbl->op == GGML_OP_SUB) tbl = tbl->src[0];
        if (tbl && tbl->op == GGML_OP_MUL_MAT && tbl->src[0]) {
            const struct ggml_tensor * rb = tbl->src[0];
            if (rb->op == GGML_OP_PAD && rb->src[0] && agx_tensor_gpu_va(rb->src[0]) != 0) {
                out.W.layers[ip].attn_rel_bias = rb->src[0];
                out.rel_bias_padded[ip]        = false;
            } else if (agx_tensor_gpu_va(rb) != 0) {
                out.W.layers[ip].attn_rel_bias = rb;
                out.rel_bias_padded[ip]        = true;
            }
        }
    }

    // Verify all 24 physical layers + 12 loop layers + core weights are present with supported dtypes
    auto is_wtype_supported = [](const struct ggml_tensor * t) -> bool {
        if (!t) return false;
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
               t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0;
    };
    const auto & W = out.W;
    if (!W.tok_embd || !W.tok_norm || !W.output || !W.output_norm || !W.output_res_query) {
        W4_MK_FAIL("core weights missing: emb=%d tn=%d out=%d on=%d orq=%d",
                       !!W.tok_embd, !!W.tok_norm, !!W.output, !!W.output_norm, !!W.output_res_query);
    }
    if (W.tok_embd->ne[0] != 2304 || W.output->ne[0] != 2304) {
        W4_MK_FAIL("n_embd mismatch: emb=%lld out=%lld",
                       (long long) W.tok_embd->ne[0], (long long) W.output->ne[0]);
    }
    if (!is_wtype_supported(W.tok_embd) || W.tok_norm->type != GGML_TYPE_F32 ||
        W.output_norm->type != GGML_TYPE_F32 || W.output_res_query->type != GGML_TYPE_F32) {
        W4_MK_FAIL("core weight dtype unsupported");
    }

    out.n_tokens         = (uint32_t) inp_tokens->ne[0];
    out.n_out            = (uint32_t) result_output->ne[1];
    out.inp_tokens_va    = agx_tensor_gpu_va(inp_tokens);
    out.inp_pos_va       = agx_tensor_gpu_va(inp_pos);
    out.s_copy_va        = agx_tensor_gpu_va(rs_s_copy);
    out.inp_out_ids_va   = inp_out_ids ? agx_tensor_gpu_va(inp_out_ids) : 0ull;
    out.lm_head_pad_va   = agx_tensor_gpu_va(lm_head_node);
    out.result_output_va = agx_tensor_gpu_va(result_output);
    out.hp.n_vocab_padded   = (uint32_t) W.output->ne[1];
    out.hp.n_vocab_unpadded = (uint32_t) result_output->ne[0];
    if (!out.inp_tokens_va || !out.inp_pos_va || !out.s_copy_va || !out.lm_head_pad_va || !out.result_output_va) {
        W4_MK_FAIL("missing core GPU VA: tok=%llu pos=%llu sc=%llu lm=%llu ro=%llu",
                       (unsigned long long) out.inp_tokens_va, (unsigned long long) out.inp_pos_va,
                       (unsigned long long) out.s_copy_va, (unsigned long long) out.lm_head_pad_va,
                       (unsigned long long) out.result_output_va);
    }

    // Check final logit softcapping between lm_head_node and result_output
    out.hp.f_final_logit_softcapping = 0.0f;
    {
        const struct ggml_tensor * ro_src = result_output->src[0];
        if (ro_src && ro_src->op == GGML_OP_VIEW) ro_src = ro_src->src[0];
        if (ro_src && ro_src->op == GGML_OP_SCALE && ro_src->src[0] && ro_src->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(ro_src->src[0]) == GGML_UNARY_OP_TANH) {
            float cap = 0.0f, b = 0.0f;
            w4_read_scale_params(ro_src, &cap, &b);
            if (cap > 0.0f && b == 0.0f) out.hp.f_final_logit_softcapping = cap;
        }
    }

    for (uint32_t ip = 0; ip < 24; ++ip) {
        const auto & L = W.layers[ip];
        const bool is_swa = (ip % 6u != 5u);
        if (!L.wq || !L.wk || !L.wv || !L.wo || !L.wqkv_gate ||
            !L.attn_q_clip || !L.attn_sink_proj || !L.attn_rel || !L.attn_rel_bias || !L.attn_rel_clip ||
            !L.attn_k_conv || !L.attn_v_conv || !L.attn_post_conv || !L.ffn_post_conv ||
            !L.ffn_res_query || !L.ffn_norm || !L.ffn_gate_inp || !L.ffn_gate_up_exps || !L.ffn_down_exps) {
            W4_MK_FAIL("layer %u missing weight (rb=%d wq=%d exp=%d)",
                           ip, !!L.attn_rel_bias, !!L.wq, !!L.ffn_gate_up_exps);
        }
        if (ip > 0 && !L.attn_res_query) W4_MK_FAIL("layer %u missing attn_res_query", ip);
        if (is_swa && !L.attn_norm) W4_MK_FAIL("layer %u missing attn_norm", ip);
        if (!is_swa && (!L.attn_q_inp_norm || !L.attn_k_inp_norm || !L.attn_v_inp_norm ||
                        !L.attn_k_conv_proj || !L.attn_v_conv_proj)) {
            W4_MK_FAIL("layer %u missing full-attn norm/conv_proj", ip);
        }
        if (L.attn_k_conv->ne[0] != 4 || L.attn_v_conv->ne[0] != 4 ||
            L.attn_post_conv->ne[0] != 4 || L.ffn_post_conv->ne[0] != 4) {
            W4_MK_FAIL("layer %u conv kernel != 4", ip);
        }
        if (!is_wtype_supported(L.attn_rel_bias) ||
            L.attn_k_conv->type != GGML_TYPE_F32 || L.attn_v_conv->type != GGML_TYPE_F32 ||
            L.attn_post_conv->type != GGML_TYPE_F32 || L.ffn_post_conv->type != GGML_TYPE_F32 ||
            L.attn_q_clip->type != GGML_TYPE_F32 || L.attn_rel_clip->type != GGML_TYPE_F32 ||
            L.ffn_res_query->type != GGML_TYPE_F32 || L.ffn_norm->type != GGML_TYPE_F32 ||
            (L.attn_res_query && L.attn_res_query->type != GGML_TYPE_F32) ||
            (L.attn_norm && L.attn_norm->type != GGML_TYPE_F32) ||
            (L.attn_q_inp_norm && L.attn_q_inp_norm->type != GGML_TYPE_F32) ||
            (L.attn_k_inp_norm && L.attn_k_inp_norm->type != GGML_TYPE_F32) ||
            (L.attn_v_inp_norm && L.attn_v_inp_norm->type != GGML_TYPE_F32)) {
            W4_MK_FAIL("layer %u unsupported dtype (rb=%d)", ip, (int) L.attn_rel_bias->type);
        }
        const uint32_t eff_ext = (uint32_t) (L.attn_rel_bias->ne[1] - (out.rel_bias_padded[ip] ? 1 : 0));
        if (ip == 0) {
            out.hp.n_relative = (uint32_t) L.attn_rel_bias->ne[0];
            out.hp.n_swa      = eff_ext;
            out.hp.n_expert   = (uint32_t) L.ffn_gate_inp->ne[1];
            out.hp.n_ff_exp   = (uint32_t) L.ffn_down_exps->ne[0];
        } else if (ip == 5) {
            out.hp.n_relative_extent = eff_ext;
        }
        // Wave 5 Fail-Loud Guardrails (#120 & #130 regression-proof):
        // Hard-fail loudly if router bias (exp_probs_b) or NVFP4 2nd-level scale (scale2) is missing!
        if (cgraph_uses_exp_bias && !L.ffn_exp_probs_b) {
            AGX_LOG_ERROR("FAIL-LOUD: discover_inkling2_cgraph layer %u missing required exp_probs_b.bias tensor!", ip);
            return false;
        }
        // Standard llama-quantize NVFP4 layers have unit 2nd-level scale (no .scale tensor -> w_scale_va = 0 -> 1.0f).
        // Only fail if a layer has one of {gate_up, down} .scale tensors without the other.
        (void) cgraph_uses_exp_scale;
        if (L.ffn_gate_up_exps->type == GGML_TYPE_NVFP4 && L.ffn_down_exps->type == GGML_TYPE_NVFP4 &&
            (L.ffn_gate_up_exps_s != nullptr) != (L.ffn_down_exps_s != nullptr)) {
            AGX_LOG_ERROR("FAIL-LOUD: discover_inkling2_cgraph layer %u asymmetric NVFP4 .scale tensors!", ip);
            return false;
        }
    }
    // Wave 5 Fail-Loud AGX0_Repack Audit: verify repackable Inkling-2 weights are active when GGML_AGX_NO_REPACK is unset
    if (!agx_flag_no_repack()) {
        uint32_t n_eligible = 0u, n_repacked = 0u;
        auto check_rep = [&](const struct ggml_tensor * t) {
            if (t && agx_repack_supports_tensor(t)) {
                ++n_eligible;
                if (agx_tensor_is_repacked(t)) ++n_repacked;
            }
        };
        check_rep(W.output);
        for (uint32_t ip = 0; ip < 24u; ++ip) {
            const auto & L = W.layers[ip];
            check_rep(L.wq); check_rep(L.wk); check_rep(L.wv); check_rep(L.wo);
            check_rep(L.wqkv_gate); check_rep(L.attn_rel);
            check_rep(L.ffn_gate_up_exps); check_rep(L.ffn_down_exps);
        }
        static bool logged_mk_repack = false;
        if (!logged_mk_repack) {
            logged_mk_repack = true;
            AGX_LOG_INFO("Inkling-2 AGX0_Repack audit: %u/%u repack-eligible weight tensors active",
                         n_repacked, n_eligible);
        }
        if (n_eligible > 0u && n_repacked == 0u) {
            AGX_LOG_ERROR("FAIL-LOUD: 0/%u Inkling-2 weight tensors repacked in AGX0_Repack (GGML_AGX_NO_REPACK unset)!",
                          n_eligible);
            return false;
        }
    }
    for (uint32_t l = 0; l < 12; ++l) {
        const auto & LP = W.loop_layers[l];
        if (!LP.msg_query) W4_MK_FAIL("loop %u missing msg_query", l);
        for (int c = 0; c < 4; ++c) {
            if (!LP.ctrl_down[c] || !LP.ctrl_gain[c] || !LP.ctrl_forget[c]) {
                W4_MK_FAIL("loop %u ctrl %d missing", l, c);
            }
        }
        if (l == 0) out.hp.gate_rank = (uint32_t) LP.ctrl_down[0]->ne[1];
    }

    // 2. Discover per-pass (visit 0..47) KV cache, mask, rel_pos, and recurrent conv state VAs
    uint32_t expected_n_stream = 0u;
    uint32_t expected_n_seqs   = 0u;
    for (uint32_t v = 0; v < 48; ++v) {
        uint32_t il = 0, ip = 0;
        bool has_loop = false;
        if (v < 6u) {
            il = v; ip = v;
        } else if (v < 18u) {
            il = v; ip = v;
        } else if (v < 30u) {
            il = 24u + (v - 18u); ip = 6u + (v - 18u); has_loop = true;
        } else if (v < 42u) {
            il = 36u + (v - 30u); ip = 6u + (v - 30u); has_loop = true;
        } else {
            il = 18u + (v - 42u); ip = 18u + (v - 42u);
        }

        auto & P = out.passes[v];
        P.il       = il;
        P.ip       = ip;
        P.is_swa   = (ip % 6u != 5u);
        P.has_loop = has_loop;

        const struct ggml_tensor * fa   = fa_nodes[v];
        const struct ggml_tensor * q_in = fa->src[0];
        const struct ggml_tensor * k_l  = fa->src[1];
        const struct ggml_tensor * v_l  = fa->src[2];
        const struct ggml_tensor * m_in = fa->src[3];
        if (!q_in || !k_l || !v_l || !m_in) W4_MK_FAIL("v=%u missing fa src", v);
        const bool is_unified_kv = (q_in->ne[1] == (int64_t) out.n_tokens && q_in->ne[3] == 1 &&
                                    k_l->ne[3] == 1 && v_l->ne[3] == 1);
        const bool is_split_kv   = (out.n_tokens > 1u && q_in->ne[1] == 1 &&
                                    q_in->ne[3] == (int64_t) out.n_tokens &&
                                    k_l->ne[3] == (int64_t) out.n_tokens &&
                                    v_l->ne[3] == (int64_t) out.n_tokens);
        if (q_in->ne[0] != 128 || q_in->ne[2] != 24 || k_l->ne[2] != 8 || v_l->ne[2] != 8 ||
            (!is_unified_kv && !is_split_kv)) {
            W4_MK_FAIL("v=%u fa dims q=[%lld,%lld,%lld,%lld] k=[%lld,%lld] v=[%lld,%lld]", v,
                           (long long) q_in->ne[0], (long long) q_in->ne[1],
                           (long long) q_in->ne[2], (long long) q_in->ne[3],
                           (long long) k_l->ne[2], (long long) k_l->ne[3],
                           (long long) v_l->ne[2], (long long) v_l->ne[3]);
        }
        const uint32_t cur_n_stream = is_split_kv ? out.n_tokens : 1u;
        if (expected_n_stream == 0u) {
            expected_n_stream = cur_n_stream;
        } else if (expected_n_stream != cur_n_stream) {
            W4_MK_FAIL("v=%u mixed n_stream=%u vs %u", v, cur_n_stream, expected_n_stream);
        }
        if ((k_l->type != GGML_TYPE_F16 && k_l->type != GGML_TYPE_Q8_0) || k_l->type != v_l->type) {
            W4_MK_FAIL("v=%u kv type k=%d v=%d", v, (int) k_l->type, (int) v_l->type);
        }
        P.kv_is_q8 = (k_l->type == GGML_TYPE_Q8_0);
        P.k_va     = agx_tensor_gpu_va(k_l);
        P.v_va     = agx_tensor_gpu_va(v_l);
        P.k_nb1    = (uint32_t) k_l->nb[1];
        P.k_nb2    = (uint32_t) k_l->nb[2];
        P.k_nb3    = (uint32_t) k_l->nb[3];
        P.v_nb1    = (uint32_t) v_l->nb[1];
        P.v_nb2    = (uint32_t) v_l->nb[2];
        P.v_nb3    = (uint32_t) v_l->nb[3];
        P.n_kv     = (uint32_t) k_l->ne[1];
        P.graph_mask_va  = agx_tensor_gpu_va(m_in);
        P.graph_mask_nb1 = (uint32_t) m_in->nb[1];
        if (!P.k_va || !P.v_va || !P.graph_mask_va) W4_MK_FAIL("v=%u missing kv/mask VA", v);

        // Detect k_rot Hadamard on Q/K (exact block size: 64 or 128!)
        const struct ggml_tensor * q_root = w4_strip_views(q_in);
        if (q_root && q_root->op == GGML_OP_MUL_MAT &&
            ggml_get_op_params_i32(q_root, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            const uint32_t rd = (q_root->src[0]) ? (uint32_t) q_root->src[0]->ne[0] : 128u;
            if (rd != 64u && rd != 128u) W4_MK_FAIL("v=%u unsupported k_rot_dim=%u", v, rd);
            P.has_k_rot = true;
            P.k_rot_dim = rd;
        }
        // Detect v_rot Hadamard on kqv_out right after fa_nodes[v] (exact block size: 64 or 128!)
        const int next_idx = fa_node_idx[v] + 1;
        for (int j = next_idx; j < std::min(cgraph->n_nodes, next_idx + 8); ++j) {
            const struct ggml_tensor * cand = cgraph->nodes[j];
            if (cand && cand->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(cand, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                const struct ggml_tensor * s1 = w4_strip_views(cand->src[1]);
                if (s1 == fa || (s1 && s1->op == GGML_OP_CONT && w4_strip_views(s1->src[0]) == fa)) {
                    const uint32_t rd = (cand->src[0]) ? (uint32_t) cand->src[0]->ne[0] : 128u;
                    if (rd != 64u && rd != 128u) W4_MK_FAIL("v=%u unsupported v_rot_dim=%u", v, rd);
                    P.has_v_rot = true;
                    P.v_rot_dim = rd;
                    break;
                }
            }
        }

        if (ggml_flash_attn_ext_has_banded_rel_bias(fa)) {
            // Wave 10: O(n_kv) banded rel-bias FA (src[3]=1-head base_mask, src[6]=rel_table, src[7]=rel_pos_pack, 2D sinks)
            const struct ggml_tensor * raw_m = (m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
            const struct ggml_tensor * rtab  = fa->src[6];
            const struct ggml_tensor * rpos  = fa->src[7];
            if (!raw_m || (raw_m->type != GGML_TYPE_F16 && raw_m->type != GGML_TYPE_F32) ||
                raw_m->ne[2] != 1 || !rtab || rtab->type != GGML_TYPE_F32 ||
                !rpos || rpos->type != GGML_TYPE_I32) {
                W4_MK_FAIL("v=%u banded fa invalid raw_m/rtab/rpos", v);
            }
            if (is_split_kv && (raw_m->ne[1] != 1 || raw_m->ne[3] != (int64_t) out.n_tokens)) {
                W4_MK_FAIL("v=%u split-kv raw_m dims=[%lld,%lld,%lld,%lld]", v,
                               (long long) raw_m->ne[0], (long long) raw_m->ne[1],
                               (long long) raw_m->ne[2], (long long) raw_m->ne[3]);
            }
            if (out.W.layers[ip].attn_rel_bias->ne[0] > 32) {
                W4_MK_FAIL("v=%u banded n_rel=%lld > 32", v, (long long) out.W.layers[ip].attn_rel_bias->ne[0]);
            }
            P.has_banded_rel  = true;
            P.base_mask_va    = agx_tensor_gpu_va(raw_m);
            P.bmask_nb1       = is_split_kv ? (uint32_t) raw_m->nb[3] : (uint32_t) raw_m->nb[1];
            P.bmask_is_f16    = (raw_m->type == GGML_TYPE_F16);
            P.rel_table_va    = agx_tensor_gpu_va(rtab);
            P.rel_pos_pack_va = agx_tensor_gpu_va(rpos);
            P.rel_table_len   = (uint32_t) rtab->ne[0];
            P.rel_extent      = (uint32_t) fa->op_params[6];
            P.rel_pos_va      = P.rel_pos_pack_va; // for B=1 SWA HYBRID_MODE=0 banded pack mode!
            P.rpos_nb1        = 0u;
            if (!P.base_mask_va || !P.rel_table_va || !P.rel_pos_pack_va || P.rel_table_len == 0u) {
                W4_MK_FAIL("v=%u banded missing VA/len", v);
            }
        } else {
            // Unwrap kq_mask_rel_pos -> ADD(kq_b, raw_mask) -> rel_pos + base_mask
            const struct ggml_tensor * add_m = (m_in->op == GGML_OP_CPY) ? m_in->src[0] : m_in;
            if (!add_m || add_m->op != GGML_OP_ADD || !add_m->src[0] || !add_m->src[1]) {
                W4_MK_FAIL("v=%u m_in unwrap failed (op=%d)", v, add_m ? (int) add_m->op : -1);
            }
            const struct ggml_tensor * kq_b_t = add_m->src[0];
            const struct ggml_tensor * raw_m  = add_m->src[1];
            if (raw_m->op == GGML_OP_CPY) raw_m = raw_m->src[0];
            if (!raw_m || (raw_m->type != GGML_TYPE_F16 && raw_m->type != GGML_TYPE_F32)) {
                W4_MK_FAIL("v=%u raw_m bad type=%d", v, raw_m ? (int) raw_m->type : -1);
            }
            P.base_mask_va = agx_tensor_gpu_va(raw_m);
            P.bmask_nb1    = is_split_kv ? (uint32_t) raw_m->nb[3] : (uint32_t) raw_m->nb[1];
            P.bmask_is_f16 = (raw_m->type == GGML_TYPE_F16);

            // kq_b_t = CONT(PERMUTE(RESHAPE(GET_ROWS(table, rel_pos))))
            const struct ggml_tensor * gr = kq_b_t;
            if (gr->op == GGML_OP_CONT) gr = gr->src[0];
            gr = w4_strip_views(gr);
            if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[1] || gr->src[1]->type != GGML_TYPE_I32) {
                W4_MK_FAIL("v=%u kq_b gr unwrap failed (op=%d)", v, gr ? (int) gr->op : -1);
            }
            P.rel_pos_va = agx_tensor_gpu_va(gr->src[1]);
            P.rpos_nb1   = (uint32_t) gr->src[1]->nb[1];
            if (!P.base_mask_va || !P.rel_pos_va) W4_MK_FAIL("v=%u missing bmask/rpos VA", v);
        }

        // Recurrent state base r_l[il] from rs_get_rows[v]
        const struct ggml_tensor * r_src = rs_get_rows[v]->src[0];
        const struct ggml_tensor * r_raw = (r_src && r_src->op == GGML_OP_RESHAPE) ? r_src->src[0] : r_src;
        if (!r_raw || r_raw->type != GGML_TYPE_F32) W4_MK_FAIL("v=%u r_raw invalid", v);
        P.r_l_va    = agx_tensor_gpu_va(r_raw);
        P.r_nb1_f32 = (uint32_t) (r_raw->nb[1] / sizeof(float));
        if (!P.r_l_va || P.r_nb1_f32 < 6656u * 3u) {
            W4_MK_FAIL("v=%u r_l_va=%llu r_nb1_f32=%u", v, (unsigned long long) P.r_l_va, P.r_nb1_f32);
        }

        const uint64_t r_size_B = (uint64_t) ggml_nbytes(r_raw);
        const struct ggml_tensor * k_base = w4_root_base(k_l);
        const struct ggml_tensor * v_base = w4_root_base(v_l);
        const uint64_t k_base_va = (k_base && agx_tensor_gpu_va(k_base) != 0ull) ? agx_tensor_gpu_va(k_base) : P.k_va;
        const uint64_t v_base_va = (v_base && agx_tensor_gpu_va(v_base) != 0ull) ? agx_tensor_gpu_va(v_base) : P.v_va;
        const uint64_t k_size_B  = k_base ? (uint64_t) ggml_nbytes(k_base) : (uint64_t) ggml_nbytes(k_l);
        const uint64_t v_size_B  = v_base ? (uint64_t) ggml_nbytes(v_base) : (uint64_t) ggml_nbytes(v_l);

        // Scan pass window [win_beg, win_end) to find k/v SET_ROWS, rs_zero FILL, and 4 conv state stores
        const int win_beg = (v == 0u) ? 0 : fa_node_idx[v - 1];
        const int win_end = (v + 1u < 48u) ? fa_node_idx[v + 1] : cgraph->n_nodes;

        int n_conv_stores = 0;
        for (int j = win_beg; j < win_end; ++j) {
            const struct ggml_tensor * nd = cgraph->nodes[j];
            if (!nd) continue;
            if (j < fa_node_idx[v] && nd->op == GGML_OP_SET_ROWS && nd->src[0] && nd->src[1]) {
                if (!P.k_store_va && w4_tensor_in_va_range(nd, k_base_va, k_size_B) && nd->ne[0] == 1024) {
                    P.k_store_va   = agx_tensor_gpu_va(nd);
                    P.k_store_nb1  = (uint32_t) nd->nb[1];
                    P.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    P.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    P.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                } else if (!P.v_store_va && w4_tensor_in_va_range(nd, v_base_va, v_size_B) && nd->ne[0] == 1024) {
                    P.v_store_va   = agx_tensor_gpu_va(nd);
                    P.v_store_nb1  = (uint32_t) nd->nb[1];
                    P.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    P.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    P.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                }
            }
            if (j < fa_node_idx[v] && nd->op == GGML_OP_FILL && ggml_nelements(nd) > 0 &&
                w4_tensor_in_va_range(nd, P.r_l_va, r_size_B)) {
                P.rs_zero_va    = agx_tensor_gpu_va(nd);
                P.rs_zero_elems = (uint32_t) ggml_nelements(nd);
            }
            if ((nd->op == GGML_OP_CPY || nd->op == GGML_OP_SET_ROWS) &&
                w4_tensor_in_va_range(nd, P.r_l_va, r_size_B)) {
                // Skip zero-size extra-state copy (`states_extra` when n_rs == n_seqs)
                if (ggml_nelements(nd) == 0) continue;
                // Non-empty `states_extra` (ne[0] == 6656*3, n_rs > n_seqs):
                // Wave 64: handle via 2-slot ping-pong gather (before attn_in barrier) + scatter (after hm4).
                if (nd->op == GGML_OP_CPY && nd->ne[0] == 6656 * 3) {
                    static const bool w64_states_extra = []() {
                        const char * e = std::getenv("GGML_AGX_W64_STATES_EXTRA");
                        return !(e && e[0] == '0' && e[1] == '\0');
                    }();
                    if (!w64_states_extra) {
                        W4_MK_FAIL("v=%u states_extra non-empty ne1=%lld (GGML_AGX_W64_STATES_EXTRA=0)", v, (long long) nd->ne[1]);
                    }
                    const uint32_t n_extra = (uint32_t) nd->ne[1];
                    const uint32_t n_elems = (uint32_t) nd->ne[0];
                    const uint64_t dst_va  = nd->src[1] ? agx_tensor_gpu_va(nd->src[1]) : 0ull;
                    if (!dst_va || n_extra == 0u || n_extra > w4_pass_runtime::MAX_STATES_EXTRA ||
                        n_elems != P.r_nb1_f32 || nd->nb[1] != (size_t) P.r_nb1_f32 * sizeof(float) ||
                        P.states_extra_dst_va != 0ull) {
                        W4_MK_FAIL("v=%u states_extra unsupported dst=%llu n=%u elems=%u r_nb1=%u nb1=%zu",
                                   v, (unsigned long long) dst_va, n_extra, n_elems, P.r_nb1_f32, nd->nb[1]);
                    }
                    P.states_extra_dst_va = dst_va;
                    P.states_extra_n      = n_extra;
                    P.states_extra_elems  = n_elems;
                    continue;
                }
                if (n_conv_stores >= 4) continue;
                const uint64_t cva = agx_tensor_gpu_va(nd);
                uint32_t store_n_seqs = 0u;
                if (nd->op == GGML_OP_CPY) {
                    store_n_seqs               = (uint32_t) nd->ne[1];
                    P.cell_va[n_conv_stores++] = cva;
                    P.rollback_slots           = 1u;
                    P.rollback_stride_f32      = 0u;
                } else if (nd->op == GGML_OP_SET_ROWS && nd->src[0]) {
                    store_n_seqs               = (uint32_t) nd->ne[3];
                    P.cell_va[n_conv_stores++] = cva;
                    P.rollback_slots           = (uint32_t) nd->src[0]->ne[1];
                    P.rollback_stride_f32      = (uint32_t) (nd->nb[1] / sizeof(float));
                }
                if (store_n_seqs != 1u && store_n_seqs != out.n_tokens) {
                    W4_MK_FAIL("v=%u unsupported store_n_seqs=%u (M=%u)", v, store_n_seqs, out.n_tokens);
                }
                if (expected_n_seqs == 0u) {
                    expected_n_seqs = store_n_seqs;
                } else if (expected_n_seqs != store_n_seqs) {
                    W4_MK_FAIL("v=%u mixed store_n_seqs=%u vs %u", v, store_n_seqs, expected_n_seqs);
                }
            }
        }
        if (!P.k_store_va || !P.v_store_va || !P.k_idxs_va || !P.v_idxs_va || n_conv_stores != 4) {
            W4_MK_FAIL("v=%u stores ks=%d vs=%d ki=%d vi=%d conv=%d",
                           v, !!P.k_store_va, !!P.v_store_va, !!P.k_idxs_va, !!P.v_idxs_va, n_conv_stores);
        }
        // Sanity check the 4 channel offsets in r_l[il]: 0, 1024*12, 2048*12, 4352*12
        if (P.cell_va[1] - P.cell_va[0] != 1024ULL * 3ULL * 4ULL ||
            P.cell_va[2] - P.cell_va[0] != 2048ULL * 3ULL * 4ULL ||
            P.cell_va[3] - P.cell_va[0] != 4352ULL * 3ULL * 4ULL) {
            W4_MK_FAIL("v=%u cell_va deltas=(%lld,%lld,%lld)", v,
                           (long long) (P.cell_va[1] - P.cell_va[0]),
                           (long long) (P.cell_va[2] - P.cell_va[0]),
                           (long long) (P.cell_va[3] - P.cell_va[0]));
        }
        if (expected_n_seqs > 1u && P.rollback_slots != 1u) {
            W4_MK_FAIL("v=%u multi_seq requires rollback_slots==1 (got %u)", v, P.rollback_slots);
        }
    }
    const uint32_t n_seqs_eff = expected_n_seqs ? expected_n_seqs : 1u;
    if (rs_s_copy->ne[0] < (int64_t) n_seqs_eff) {
        W4_MK_FAIL("n_rs=%lld < n_seqs=%u", (long long) rs_s_copy->ne[0], n_seqs_eff);
    }
    const uint32_t expected_extra = (uint32_t) (rs_s_copy->ne[0] - (int64_t) n_seqs_eff);
    if (expected_extra > 0u) {
        static const bool w64_states_extra = []() {
            const char * e = std::getenv("GGML_AGX_W64_STATES_EXTRA");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (!w64_states_extra || expected_extra > w4_pass_runtime::MAX_STATES_EXTRA) {
            W4_MK_FAIL("n_rs=%lld n_seqs=%u extra=%u unsupported",
                       (long long) rs_s_copy->ne[0], n_seqs_eff, expected_extra);
        }
        for (uint32_t v = 0; v < 48u; ++v) {
            if (out.passes[v].states_extra_n != expected_extra || out.passes[v].states_extra_dst_va == 0ull) {
                W4_MK_FAIL("v=%u states_extra mismatch got=%u expected=%u",
                           v, out.passes[v].states_extra_n, expected_extra);
            }
        }
    } else {
        for (uint32_t v = 0; v < 48u; ++v) {
            if (out.passes[v].states_extra_n != 0u) {
                W4_MK_FAIL("v=%u unexpected states_extra=%u with n_rs==n_seqs", v, out.passes[v].states_extra_n);
            }
        }
    }
    out.n_seqs       = n_seqs_eff;
    out.is_multi_seq = (out.n_seqs == out.n_tokens && out.n_tokens > 1u);
    out.n_stream     = expected_n_stream ? expected_n_stream : 1u;

    // 3. Audit EVERY GGML_TENSOR_FLAG_OUTPUT node in cgraph (handles DSpark t_layer_inp[0..48] & -bs greedy outputs!)
    auto trace_ro_row = [&](const struct ggml_tensor * t, uint32_t * out_row) -> bool {
        if (!t) return false;
        const struct ggml_tensor * base = t->view_src ? t->view_src : t;
        size_t offs = t->view_src ? t->view_offs : 0u;
        while (base && base->view_src) {
            offs += base->view_offs;
            base = base->view_src;
        }
        if (base && base->op == GGML_OP_PAD && base->src[0]) {
            const struct ggml_tensor * ps0 = w4_strip_views(base->src[0]);
            if (ps0 != result_output && ps0 && (ps0->op == GGML_OP_CPY || ps0->op == GGML_OP_CONT)) {
                ps0 = w4_strip_views(ps0->src[0]);
            }
            if (ps0 == result_output) {
                base = result_output;
            }
        }
        if (base != result_output) return false;
        const size_t row_B = (size_t) out.hp.n_vocab_unpadded * sizeof(float);
        if (row_B == 0u || (offs % row_B) != 0u) return false;
        const uint32_t row = (uint32_t) (offs / row_B);
        if (row >= out.n_out) return false;
        *out_row = row;
        return true;
    };

    // Recursively unwrap greedy-invariant logit transforms before temp<=0 / greedy:
    //   - direct logits_seq = VIEW(PAD(result_output), row)
    //   - logit_bias (--ignore-eos / suppress_tokens): ADD(logits, RESHAPE(SET_ROWS(FILL(0), bias_vals, bias_idxs)))
    //   - min_p (default 0.05): ADD(logits, LOG(STEP(SUB(logits, SCALE_BIAS(GET_ROWS(logits, ARGMAX(logits)), 1.0, log(p)<=0)))))
    //     (exact mathematical identity for both argmax and max_logit since log(p) <= 0!)
    struct w15_traced_logits {
        uint32_t            row = 0u;
        w15_greedy_row_bias bias{};
    };
    auto trace_greedy_logits = [&](const struct ggml_tensor * t, w15_traced_logits * res) -> bool {
        res->row  = 0u;
        res->bias = w15_greedy_row_bias{};
        const struct ggml_tensor * cur = t;
        for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
            if (trace_ro_row(cur, &res->row)) {
                return true;
            }
            // Strip zero-offset RESHAPE/VIEW wrappers sitting on top of ADD
            while (cur && (cur->op == GGML_OP_RESHAPE || (cur->op == GGML_OP_VIEW && cur->view_offs == 0u)) && cur->src[0]) {
                cur = cur->src[0];
                if (trace_ro_row(cur, &res->row)) {
                    return true;
                }
            }
            if (!cur || cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) {
                return false;
            }
            bool unwrapped = false;
            for (int side = 0; side < 2 && !unwrapped; ++side) {
                const struct ggml_tensor * a = cur->src[side];
                const struct ggml_tensor * b = cur->src[1 - side];
                const struct ggml_tensor * bs = w4_strip_views(b);

                // Pattern A: logit_bias = SET_ROWS(FILL(0.0f), inp_logit_bias [1, n], inp_logit_idxs [n])
                if (bs && bs->op == GGML_OP_SET_ROWS && bs->src[0] && bs->src[1] && bs->src[2] &&
                    bs->src[0]->type == GGML_TYPE_F32 && bs->src[0]->ne[0] == 1 &&
                    bs->src[1]->type == GGML_TYPE_I32 && bs->src[1]->ne[0] == bs->src[0]->ne[1] &&
                    bs->src[1]->ne[0] >= 1 && bs->src[1]->ne[0] <= 64 && res->bias.n_bias == 0u) {
                    const struct ggml_tensor * fill = w4_strip_views(bs->src[2]);
                    float fill_val = 1.0f;
                    if (fill && fill->op == GGML_OP_FILL) {
                        std::memcpy(&fill_val, fill->op_params, sizeof(float));
                    }
                    const uint64_t bva = agx_tensor_gpu_va(bs->src[0]);
                    const uint64_t iva = agx_tensor_gpu_va(bs->src[1]);
                    if (fill && fill->op == GGML_OP_FILL && fill_val == 0.0f && bva != 0ull && iva != 0ull) {
                        res->bias.vals_va = bva;
                        res->bias.idxs_va = iva;
                        res->bias.n_bias  = (uint32_t) bs->src[1]->ne[0];
                        cur               = a;
                        unwrapped         = true;
                        continue;
                    }
                }

                // Pattern B: min_p = LOG(STEP(SUB(a, SCALE_BIAS(GET_ROWS(a, ARGMAX(a)), 1.0f, log(p)<=0.0f))))
                if (bs && bs->op == GGML_OP_LOG && bs->src[0] &&
                    bs->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(bs->src[0]) == GGML_UNARY_OP_STEP &&
                    bs->src[0]->src[0] && bs->src[0]->src[0]->op == GGML_OP_SUB &&
                    bs->src[0]->src[0]->src[0] && bs->src[0]->src[0]->src[1]) {
                    const struct ggml_tensor * sub = bs->src[0]->src[0];
                    const struct ggml_tensor * th  = sub->src[1];
                    if (w4_strip_views(sub->src[0]) == w4_strip_views(a) &&
                        th->op == GGML_OP_SCALE && th->src[0] &&
                        th->src[0]->op == GGML_OP_GET_ROWS && th->src[0]->src[0] && th->src[0]->src[1]) {
                        float sc = 0.0f, bi = 1.0f;
                        w4_read_scale_params(th, &sc, &bi);
                        const struct ggml_tensor * gr_a = th->src[0];
                        const struct ggml_tensor * am   = w4_strip_views(gr_a->src[1]);
                        if (sc == 1.0f && bi <= 0.0f &&
                            w4_strip_views(gr_a->src[0]) == w4_strip_views(a) &&
                            am && am->op == GGML_OP_ARGMAX && am->src[0] &&
                            w4_strip_views(am->src[0]) == w4_strip_views(a)) {
                            cur       = a;
                            unwrapped = true;
                            continue;
                        }
                    }
                }
            }
            if (!unwrapped) return false;
        }
        return false;
    };

    auto register_row_bias = [&](uint32_t row, const w15_greedy_row_bias & b) -> bool {
        if (row >= AGX_SLC_ARENA_MAX_M) return false;
        if (b.n_bias == 0u) return true;
        auto & dst = out.greedy_row_bias[row];
        if (dst.n_bias == 0u) {
            dst = b;
            out.has_greedy_row_bias = true;
            return true;
        }
        return dst.vals_va == b.vals_va && dst.idxs_va == b.idxs_va && dst.n_bias == b.n_bias;
    };

    std::vector<std::pair<const struct ggml_tensor *, w15_traced_logits>> argmax_rows;
    auto find_argmax_row = [&](const struct ggml_tensor * t, w15_traced_logits * out_tr) -> bool {
        const struct ggml_tensor * st = w4_strip_views(t);
        for (const auto & kv : argmax_rows) {
            if (kv.first == st) {
                *out_tr = kv.second;
                return true;
            }
        }
        return false;
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n || n->op != GGML_OP_ARGMAX || n->type != GGML_TYPE_I32 ||
            ggml_nelements(n) != 1 || !n->src[0]) continue;
        w15_traced_logits tr{};
        if (ggml_nelements(n->src[0]) == (int64_t) out.hp.n_vocab_unpadded &&
            trace_greedy_logits(n->src[0], &tr)) {
            argmax_rows.emplace_back(n, tr);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n || (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
        if (n == result_output) continue;
        if (n == result_norm_node) {
            out.result_norm_va = agx_tensor_gpu_va(n);
            continue;
        }
        if (n == tok_norm_out) {
            out.export_tok_norm = agx_tensor_gpu_va(n);
            continue;
        }
        if (n == out_norm_out) {
            out.export_out_norm = agx_tensor_gpu_va(n);
            continue;
        }
        bool matched_lout = false;
        for (uint32_t v = 0; v < 48; ++v) {
            if (l_out_nodes[out.passes[v].il] == n) {
                out.passes[v].export_l_out_va = agx_tensor_gpu_va(n);
                matched_lout = true;
                break;
            }
        }
        if (matched_lout) continue;
        // Skip unselected ggml_build_forward_select sampler branches (marked OUTPUT for host lifetime, COMPUTE == 0!)
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;

        // Wave 15: Match -bs backend greedy sampling outputs (temp<=0 + greedy, optional logit_bias/min_p)
        w15_traced_logits tr{};
        if (find_argmax_row(n, &tr)) {
            // temp_max_idx OR standalone greedy_argmax on result_output[row]
            const uint64_t va = agx_tensor_gpu_va(n);
            if (!va || !register_row_bias(tr.row, tr.bias)) {
                W4_MK_FAIL("greedy argmax OUTPUT '%s' bad VA or conflicting row bias", n->name);
            }
            out.greedy_writes.push_back({ va, tr.row, 0u });
            continue;
        }
        if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_F32 &&
            ggml_nelements(n) == 1 && n->src[0] && n->src[1]) {
            // max_logit = GET_ROWS(reshape(logits_seq/[biased]/[min_p]), temp_max_idx)
            w15_traced_logits tr0{}, tr1{};
            if (ggml_nelements(n->src[0]) == (int64_t) out.hp.n_vocab_unpadded &&
                trace_greedy_logits(n->src[0], &tr0) && find_argmax_row(n->src[1], &tr1) &&
                tr0.row == tr1.row && tr0.bias.n_bias == tr1.bias.n_bias &&
                tr0.bias.vals_va == tr1.bias.vals_va && tr0.bias.idxs_va == tr1.bias.idxs_va) {
                const uint64_t va = agx_tensor_gpu_va(n);
                if (!va || !register_row_bias(tr0.row, tr0.bias)) {
                    W4_MK_FAIL("greedy max_logit OUTPUT '%s' bad VA or conflicting row bias", n->name);
                }
                out.greedy_writes.push_back({ va, tr0.row, 1u });
                continue;
            }
        }
        if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_I32 &&
            ggml_nelements(n) == 1 && n->src[0] && n->src[1]) {
            // greedy_sampled_token = GET_ROWS(temp_max_idx, greedy_argmax(1-elem max_logit))
            w15_traced_logits tr0{};
            const struct ggml_tensor * idx_node = w4_strip_views(n->src[1]);
            if (find_argmax_row(n->src[0], &tr0) && idx_node && idx_node->op == GGML_OP_ARGMAX &&
                idx_node->src[0] && ggml_nelements(idx_node->src[0]) == 1) {
                const uint64_t va = agx_tensor_gpu_va(n);
                if (!va || !register_row_bias(tr0.row, tr0.bias)) {
                    W4_MK_FAIL("greedy_sampled_token OUTPUT '%s' bad VA or conflicting row bias", n->name);
                }
                out.greedy_writes.push_back({ va, tr0.row, 0u });
                continue;
            }
        }
        uint32_t row = 0u;
        if (n->op == GGML_OP_VIEW && n->type == GGML_TYPE_F32 &&
            ggml_nelements(n) == (int64_t) out.hp.n_vocab_unpadded && trace_ro_row(n, &row)) {
            // Standalone greedy logits_seq OUTPUT (view of PAD(result_output))
            const uint64_t va = agx_tensor_gpu_va(n);
            if (!va) W4_MK_FAIL("greedy logits_seq OUTPUT '%s' missing GPU VA", n->name);
            if (va != out.result_output_va + (uint64_t) row * out.hp.n_vocab_unpadded * sizeof(float)) {
                out.logits_copies.push_back({ va, row });
            }
            continue;
        }

        // Unknown output tensor requested by caller -> fall back cleanly to Wave 3 generic graph
        const struct ggml_tensor * s0 = n->src[0];
        const struct ggml_tensor * s0_base = s0 ? w4_strip_views(s0) : nullptr;
        W4_MK_FAIL("unknown OUTPUT tensor '%s' op=%d src0='%s'(op=%d,ne0=%lld) base='%s'(op=%d)",
                       n->name, (int) n->op,
                       s0 ? s0->name : "null", s0 ? (int) s0->op : -1, s0 ? (long long) s0->ne[0] : -1LL,
                       s0_base ? s0_base->name : "null", s0_base ? (int) s0_base->op : -1);
    }

    // 4. Discover DSpark GPU layer_inp_dev SET_ROWS side-effect writes (ne[0]==2304, F32, src0 in t_layer_inp[0..48])
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd || nd->op != GGML_OP_SET_ROWS || nd->ne[0] != 2304 || !nd->src[0] || !nd->src[1]) continue;
        if (nd->type != GGML_TYPE_F32 ||
            (nd->src[1]->type != GGML_TYPE_I64 && nd->src[1]->type != GGML_TYPE_I32)) {
            W4_MK_FAIL("unsupported 2304-wide SET_ROWS type=%d idx_type=%d", (int) nd->type, (int) nd->src[1]->type);
        }
        w4_layer_inp_store st{};
        st.dst_va     = agx_tensor_gpu_va(nd);
        st.ids_va     = agx_tensor_gpu_va(nd->src[1]);
        st.dst_nb1_B  = (uint32_t) nd->nb[1];
        st.ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
        if (!st.dst_va || !st.ids_va) {
            W4_MK_FAIL("2304-wide SET_ROWS missing GPU VA");
        }
        const struct ggml_tensor * s0 = w4_strip_views(nd->src[0]);
        while (s0 && (s0->op == GGML_OP_CONT || s0->op == GGML_OP_CPY || s0->op == GGML_OP_DUP)) {
            s0 = w4_strip_views(s0->src[0]);
        }
        if (s0 == tok_norm_out) {
            out.tok_norm_stores.push_back(st);
            continue;
        }
        if (s0 == out_norm_out) {
            out.out_norm_stores.push_back(st);
            continue;
        }
        bool matched = false;
        const int s0_lout_il = (s0 && s0->name[0] && std::strncmp(s0->name, "l_out-", 6) == 0)
            ? std::atoi(s0->name + 6) : -1;
        for (uint32_t v = 0; v < 48u; ++v) {
            if (l_out_nodes[out.passes[v].il] == s0 ||
                (s0_lout_il >= 0 && s0_lout_il == (int) out.passes[v].il)) {
                out.passes[v].layer_inp_stores.push_back(st);
                matched = true;
                break;
            }
        }
        if (!matched) {
            W4_MK_FAIL("unknown 2304-wide SET_ROWS src '%s' op=%d", s0 ? s0->name : "null", s0 ? (int) s0->op : -1);
        }
    }

#undef W4_MK_FAIL
    return true;
}

static inline uint16_t agx_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// ============================================================================
// Wave 61 Lane A: Load-Time 16x256 Tile Repack of Coalesced Q8_0 W_attn_in
// ============================================================================
namespace {
std::mutex g_w61_attnin_mu;
std::unordered_map<const agx_inkling2_engine *, agx_w61_attnin_state> g_w61_attnin_states;

void w61_pack_q8_8blk_segment_to_t32(const uint8_t * src_base,
                                     uint32_t        row_start,
                                     uint32_t        n_rows,
                                     uint8_t *       dst_tiles) {
    const uint32_t n_tiles = (n_rows + 31u) / 32u;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        uint8_t * tile_dst = dst_tiles + static_cast<size_t>(t) * AGX_W61_ATTNIN_TILE_B;
        for (uint32_t c = 0u; c < 9u; ++c) {
            uint8_t *  chk_dst = tile_dst + static_cast<size_t>(c) * AGX_W61_ATTNIN_CHUNK_B;
            uint16_t * d_dst   = reinterpret_cast<uint16_t *>(chk_dst);
            uint8_t *  qs_dst  = chk_dst + 512u;
            for (uint32_t r32 = 0u; r32 < 32u; ++r32) {
                const uint32_t r_local = t * 32u + r32;
                const uint32_t qtr     = r32 >> 3u;
                const uint32_t fm      = r32 & 7u;
                if (r_local < n_rows) {
                    const uint8_t *  src_chk = src_base + static_cast<size_t>(row_start + r_local) * 2448u
                                             + static_cast<size_t>(c) * 272u;
                    const uint16_t * src_d   = reinterpret_cast<const uint16_t *>(src_chk);
                    const uint8_t *  src_qs  = src_chk + 16u;
                    for (uint32_t sg = 0u; sg < 8u; ++sg) {
                        d_dst[sg * 32u + r32] = src_d[sg];
                        std::memcpy(qs_dst + sg * 1024u + qtr * 256u + fm * 32u,
                                    src_qs + sg * 32u, 32u);
                    }
                } else {
                    for (uint32_t sg = 0u; sg < 8u; ++sg) {
                        d_dst[sg * 32u + r32] = 0u;
                        std::memset(qs_dst + sg * 1024u + qtr * 256u + fm * 32u, 0, 32u);
                    }
                }
            }
        }
    }
}
} // namespace

agx_w61_attnin_state * agx_w61_attnin_get_state(const agx_inkling2_engine * eng) {
    if (!eng) return nullptr;
    std::lock_guard<std::mutex> lk(g_w61_attnin_mu);
    return &g_w61_attnin_states[eng];
}

void agx_w61_attnin_free_model(agx_inkling2_engine * eng) {
    if (!eng) return;
    agx_bo * bo_to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_w61_attnin_mu);
        auto it = g_w61_attnin_states.find(eng);
        if (it != g_w61_attnin_states.end()) {
            bo_to_free = it->second.tile_bo;
            it->second.tile_bo = nullptr;
            for (uint32_t ip = 0u; ip < 24u; ++ip) {
                it->second.layers[ip] = agx_w61_attnin_layer_tile{};
            }
        }
    }
    if (bo_to_free && eng->ctx && eng->ctx->drm) {
        agx_bo_free(eng->ctx->drm, bo_to_free);
    }
}

void agx_w61_attnin_destroy_engine(agx_inkling2_engine * eng) {
    if (!eng) return;
    agx_w61_attnin_free_model(eng);
    std::lock_guard<std::mutex> lk(g_w61_attnin_mu);
    g_w61_attnin_states.erase(eng);
}

void agx_w61_attnin_build_model(agx_inkling2_engine * eng) {
    if (!eng || !eng->ctx || !eng->ctx->drm) return;
    agx_w61_attnin_free_model(eng);
    if (agx_w61_attnin_mma_mode() == 0u) return;

    uint32_t layer_nq[24] = {};
    uint32_t layer_nk[24] = {};
    uint32_t layer_nv[24] = {};
    bool     layer_ok[24] = {};
    size_t   total_tiles_all = 0u;
    uint32_t n_layers_ok     = 0u;

    for (uint32_t ip = 0u; ip < 24u; ++ip) {
        const auto & C = eng->w4_model.layers[ip];
        if (!C.valid || !C.w_attn_in.cpu_ptr ||
            C.w_attn_in.K != 2304u || C.w_attn_in.row_stride_b != 2448u) {
            continue;
        }
        const uint32_t rq = C.q_prefix_rows;
        const uint32_t rk = C.row_cnt[4];
        const uint32_t rv = C.row_cnt[5];
        if (rq == 0u || rk == 0u || rv == 0u || (rq + rk + rv) != C.total_coal_rows) {
            continue;
        }
        layer_nq[ip] = (rq + 31u) / 32u;
        layer_nk[ip] = (rk + 31u) / 32u;
        layer_nv[ip] = (rv + 31u) / 32u;
        layer_ok[ip] = true;
        total_tiles_all += static_cast<size_t>(layer_nq[ip] + layer_nk[ip] + layer_nv[ip]);
        ++n_layers_ok;
    }

    if (total_tiles_all == 0u) return;

    const size_t total_bytes = total_tiles_all * AGX_W61_ATTNIN_TILE_B;
    agx_bo * bo = agx_bo_alloc(eng->ctx->drm, total_bytes,
                               AGX_BO_SLC_STREAM | AGX_BO_READONLY, "w61_attnin_t32");
    if (!bo || !bo->cpu_ptr || bo->gpu_va == 0ull) {
        if (bo) agx_bo_free(eng->ctx->drm, bo);
        AGX_LOG_WARN("agx-inkling2: w61_attnin_t32 BO alloc (%.1f MiB) failed; falling back to Wave 52 attn_in",
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        return;
    }

    auto * dst_u8  = static_cast<uint8_t *>(bo->cpu_ptr);
    size_t cur_off = 0u;
    agx_w61_attnin_layer_tile built[24] = {};

    for (uint32_t ip = 0u; ip < 24u; ++ip) {
        if (!layer_ok[ip]) continue;
        const auto &    C        = eng->w4_model.layers[ip];
        const uint8_t * src_base = static_cast<const uint8_t *>(C.w_attn_in.cpu_ptr);
        const uint32_t  rq       = C.q_prefix_rows;
        const uint32_t  rk       = C.row_cnt[4];
        const uint32_t  rv       = C.row_cnt[5];

        built[ip].gpu_va      = bo->gpu_va + static_cast<uint64_t>(cur_off);
        built[ip].n_tiles_q   = layer_nq[ip];
        built[ip].n_tiles_k   = layer_nk[ip];
        built[ip].n_tiles_v   = layer_nv[ip];
        built[ip].total_tiles = layer_nq[ip] + layer_nk[ip] + layer_nv[ip];
        built[ip].valid       = true;

        w61_pack_q8_8blk_segment_to_t32(src_base, 0u,      rq, dst_u8 + cur_off);
        cur_off += static_cast<size_t>(layer_nq[ip]) * AGX_W61_ATTNIN_TILE_B;

        w61_pack_q8_8blk_segment_to_t32(src_base, rq,      rk, dst_u8 + cur_off);
        cur_off += static_cast<size_t>(layer_nk[ip]) * AGX_W61_ATTNIN_TILE_B;

        w61_pack_q8_8blk_segment_to_t32(src_base, rq + rk, rv, dst_u8 + cur_off);
        cur_off += static_cast<size_t>(layer_nv[ip]) * AGX_W61_ATTNIN_TILE_B;
    }

    {
        std::lock_guard<std::mutex> lk(g_w61_attnin_mu);
        auto & st = g_w61_attnin_states[eng];
        st.tile_bo = bo;
        for (uint32_t ip = 0u; ip < 24u; ++ip) {
            st.layers[ip] = built[ip];
        }
    }

    AGX_LOG_INFO("agx-inkling2: Wave 61 32x256 Q8_0 W_attn_in tile repack active (%u/24 layers, %zu tiles, %.1f MiB)",
                 n_layers_ok, total_tiles_all, static_cast<double>(total_bytes) / (1024.0 * 1024.0));
}

bool agx_i2_ensure_w4_bound_model(agx_inkling2_engine * eng, const agx_inkling2_model_tensors & W) {
    const uint64_t tok_va = agx_tensor_gpu_va(W.tok_embd);
    const uint64_t out_va = agx_tensor_gpu_va(W.output);
    if (eng->w4_model.bound && eng->w4_model.tok_embd_va == tok_va && eng->w4_model.output_va == out_va) {
        return true;
    }

    // Free any previously bound model's coalesced W_attn_in BOs and BF16 loop controllers
    agx_w61_attnin_free_model(eng);
    for (uint32_t ip = 0; ip < AGX_INKLING2_MAX_PHYS_LAYERS; ++ip) {
        if (eng->w4_model.layers[ip].valid) {
            agx_repack_coalesced_free(eng->ctx->drm, &eng->w4_model.layers[ip].w_attn_in);
            eng->w4_model.layers[ip] = agx_w4_layer_coalesced{};
        }
    }
    if (eng->w4_model.ctrl_bf16_bo) {
        agx_bo_free(eng->ctx->drm, eng->w4_model.ctrl_bf16_bo);
        eng->w4_model.ctrl_bf16_bo = nullptr;
    }
    eng->w4_model.ctrl_bf16_valid = false;
    std::memset(eng->w4_model.ctrl_down_bf16_va,   0, sizeof(eng->w4_model.ctrl_down_bf16_va));
    std::memset(eng->w4_model.ctrl_gain_bf16_va,   0, sizeof(eng->w4_model.ctrl_gain_bf16_va));
    std::memset(eng->w4_model.ctrl_forget_bf16_va, 0, sizeof(eng->w4_model.ctrl_forget_bf16_va));
    if (eng->w4_model.conv_proj_f32_bo) {
        agx_bo_free(eng->ctx->drm, eng->w4_model.conv_proj_f32_bo);
        eng->w4_model.conv_proj_f32_bo = nullptr;
    }
    std::memset(eng->w4_model.k_conv_proj_f32_va, 0, sizeof(eng->w4_model.k_conv_proj_f32_va));
    std::memset(eng->w4_model.v_conv_proj_f32_va, 0, sizeof(eng->w4_model.v_conv_proj_f32_va));
    std::memset(eng->w4_model.k_conv_proj_f32_rb, 0, sizeof(eng->w4_model.k_conv_proj_f32_rb));
    std::memset(eng->w4_model.v_conv_proj_f32_rb, 0, sizeof(eng->w4_model.v_conv_proj_f32_rb));
    eng->w4_model.bound = false;

    for (uint32_t ip = 0; ip < 24u; ++ip) {
        const auto & L = W.layers[ip];
        // Exact order: [0]=wq, [1]=wqkv_gate, [2]=attn_rel, [3]=attn_sink_proj, [4]=wk, [5]=wv
        const struct ggml_tensor * mats_all[6] = {
            L.wq, L.wqkv_gate, L.attn_rel, L.attn_sink_proj, L.wk, L.wv
        };
        const struct ggml_tensor * q8_mats[6] = {};
        uint32_t q8_src_idx[6] = {};
        uint32_t n_q8 = 0;
        uint32_t q_prefix_cnt = 0;

        for (uint32_t m = 0; m < 6u; ++m) {
            if (mats_all[m] && mats_all[m]->type == GGML_TYPE_Q8_0 && mats_all[m]->ne[0] == 2304) {
                q8_mats[n_q8]    = mats_all[m];
                q8_src_idx[n_q8] = m;
                if (m < 4u) q_prefix_cnt++;
                n_q8++;
            }
        }

        auto & C = eng->w4_model.layers[ip];
        if (n_q8 >= 2u) {
            if (!agx_repack_coalesce_q8_0_matrices(eng->ctx->drm, q8_mats, n_q8, &C.w_attn_in)) {
                AGX_LOG_WARN("agx-inkling2: W_attn_in[%u] coalesce failed; falling back to per-mat GEMM", ip);
                C.valid = false;
            } else {
                C.valid           = true;
                C.total_coal_rows = C.w_attn_in.total_rows;
                C.q_prefix_rows   = 0u;
                for (uint32_t k = 0; k < n_q8; ++k) {
                    const uint32_t m = q8_src_idx[k];
                    C.in_coal[m]  = true;
                    C.coal_idx[m] = k;
                    C.row_off[m]  = C.w_attn_in.row_offsets[k];
                    C.row_cnt[m]  = C.w_attn_in.row_counts[k];
                    C.byte_off[m] = C.w_attn_in.byte_offsets[k];
                    if (k < q_prefix_cnt) {
                        C.q_prefix_rows += C.row_cnt[m];
                    }
                }
            }
        }
    }

    // Wave 61 Lane A: Load-time 16x256 tile repack of coalesced Q8_0 W_attn_in for f32matmad8x8
    agx_w61_attnin_build_model(eng);

    // Wave 37A: Load-time F32 -> BF16 (RNE) conversion of all 12 * 4 loop controllers (54.0 MiB SLC-stream RO BO)
    {
        bool all_ctrl_f32 = true;
        for (uint32_t l = 0; l < 12u && all_ctrl_f32; ++l) {
            const auto & LP = W.loop_layers[l];
            for (uint32_t c = 0; c < 4u; ++c) {
                const ggml_tensor * td = LP.ctrl_down[c];
                const ggml_tensor * tg = LP.ctrl_gain[c];
                const ggml_tensor * tf = LP.ctrl_forget[c];
                if (!td || !tg || !tf ||
                    td->type != GGML_TYPE_F32 || tg->type != GGML_TYPE_F32 || tf->type != GGML_TYPE_F32 ||
                    !td->data || !tg->data || !tf->data ||
                    !ggml_is_contiguous(td) || !ggml_is_contiguous(tg) || !ggml_is_contiguous(tf) ||
                    td->ne[0] != 4608 || td->ne[1] != 64 ||
                    tg->ne[0] != 64   || tg->ne[1] != 2304 ||
                    tf->ne[0] != 64   || tf->ne[1] != 2304) {
                    all_ctrl_f32 = false;
                    break;
                }
            }
        }
        if (all_ctrl_f32) {
            constexpr size_t k_down_elems = 4608u * 64u;
            constexpr size_t k_up_elems   = 64u * 2304u;
            constexpr size_t k_down_bytes = k_down_elems * sizeof(uint16_t); // 589,824 B
            constexpr size_t k_up_bytes   = k_up_elems   * sizeof(uint16_t); // 294,912 B
            constexpr size_t k_total_bytes = 12u * 4u * (k_down_bytes + 2u * k_up_bytes); // 56,623,104 B (54.0 MiB)
            static_assert(k_total_bytes == 56623104u, "w37_ctrl_bf16 size mismatch");

            agx_bo * bo = agx_bo_alloc(eng->ctx->drm, k_total_bytes,
                                       AGX_BO_SLC_STREAM | AGX_BO_READONLY, "w37_ctrl_bf16");
            if (bo && bo->cpu_ptr && bo->gpu_va != 0ull) {
                auto * dst_u8  = static_cast<uint8_t *>(bo->cpu_ptr);
                size_t cur_off = 0u;
                auto convert_tensor = [&](const ggml_tensor * t, size_t n_elems, uint64_t * out_va) {
                    const auto * src = static_cast<const float *>(t->data);
                    auto *       dst = reinterpret_cast<uint16_t *>(dst_u8 + cur_off);
                    for (size_t i = 0; i < n_elems; ++i) {
                        dst[i] = agx_f32_to_bf16_rne(src[i]);
                    }
                    *out_va = bo->gpu_va + static_cast<uint64_t>(cur_off);
                    cur_off += n_elems * sizeof(uint16_t);
                };
                for (uint32_t l = 0; l < 12u; ++l) {
                    const auto & LP = W.loop_layers[l];
                    for (uint32_t c = 0; c < 4u; ++c) {
                        convert_tensor(LP.ctrl_down[c],   k_down_elems, &eng->w4_model.ctrl_down_bf16_va[l][c]);
                        convert_tensor(LP.ctrl_gain[c],   k_up_elems,   &eng->w4_model.ctrl_gain_bf16_va[l][c]);
                        convert_tensor(LP.ctrl_forget[c], k_up_elems,   &eng->w4_model.ctrl_forget_bf16_va[l][c]);
                    }
                }
                eng->w4_model.ctrl_bf16_bo    = bo;
                eng->w4_model.ctrl_bf16_valid = true;
            } else {
                if (bo) agx_bo_free(eng->ctx->drm, bo);
                AGX_LOG_WARN("agx-inkling2: w37_ctrl_bf16 BO alloc failed; falling back to F32 loop controllers");
            }
        }
    }

    // Load-time lossless Q8_0 -> F32 dequantization of full-attention attn_{k,v}_conv_proj.weight
    // (2.25 MiB for 4 full-attn layers x 2 x [2304, 32] F32; 0-ULP bit-exact with ggml Q8_0).
    {
        const int64_t q8_blk = ggml_blck_size(GGML_TYPE_Q8_0);
        auto is_q8_conv_proj = [q8_blk](const ggml_tensor * t) -> bool {
            return t && t->type == GGML_TYPE_Q8_0 && t->data && ggml_is_contiguous(t) &&
                   t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] == 1 && t->ne[3] == 1 &&
                   q8_blk > 0 && (t->ne[0] % q8_blk) == 0;
        };

        size_t total_bytes = 0u;
        uint32_t n_tensors = 0u;
        for (uint32_t ip = 0; ip < AGX_INKLING2_MAX_PHYS_LAYERS; ++ip) {
            const ggml_tensor * pair[2] = { W.layers[ip].attn_k_conv_proj, W.layers[ip].attn_v_conv_proj };
            for (const ggml_tensor * t : pair) {
                if (is_q8_conv_proj(t)) {
                    const size_t f32_bytes = static_cast<size_t>(t->ne[0]) * static_cast<size_t>(t->ne[1]) * sizeof(float);
                    total_bytes += agx_align_up(f32_bytes, AGX_CACHE_LINE_BYTES);
                    ++n_tensors;
                }
            }
        }

        const auto * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (total_bytes > 0u && q8_traits && q8_traits->to_float) {
            agx_bo * bo = agx_bo_alloc(eng->ctx->drm, total_bytes,
                                       AGX_BO_SLC_STREAM | AGX_BO_READONLY, "i2_conv_proj_f32");
            if (bo && bo->cpu_ptr && bo->gpu_va != 0ull) {
                auto * dst_u8 = static_cast<uint8_t *>(bo->cpu_ptr);
                size_t cur_off = 0u;
                std::vector<uint8_t> raw_buf;

                auto dequant_tensor = [&](const ggml_tensor * t, uint64_t * out_va, uint32_t * out_rb) {
                    const size_t nbytes = ggml_nbytes(t);
                    raw_buf.resize(nbytes);
                    if (agx_tensor_is_repacked(t)) {
                        agx_repack_get_tensor(t, raw_buf.data(), 0, nbytes);
                    } else {
                        std::memcpy(raw_buf.data(), t->data, nbytes);
                    }
                    const int64_t n_elems = t->ne[0] * t->ne[1];
                    auto * dst_f32 = reinterpret_cast<float *>(dst_u8 + cur_off);
                    q8_traits->to_float(raw_buf.data(), dst_f32, n_elems);
                    *out_va = bo->gpu_va + static_cast<uint64_t>(cur_off);
                    *out_rb = static_cast<uint32_t>(static_cast<size_t>(t->ne[0]) * sizeof(float));
                    cur_off += agx_align_up(static_cast<size_t>(n_elems) * sizeof(float), AGX_CACHE_LINE_BYTES);
                };

                for (uint32_t ip = 0; ip < AGX_INKLING2_MAX_PHYS_LAYERS; ++ip) {
                    if (is_q8_conv_proj(W.layers[ip].attn_k_conv_proj)) {
                        dequant_tensor(W.layers[ip].attn_k_conv_proj,
                                       &eng->w4_model.k_conv_proj_f32_va[ip],
                                       &eng->w4_model.k_conv_proj_f32_rb[ip]);
                    }
                    if (is_q8_conv_proj(W.layers[ip].attn_v_conv_proj)) {
                        dequant_tensor(W.layers[ip].attn_v_conv_proj,
                                       &eng->w4_model.v_conv_proj_f32_va[ip],
                                       &eng->w4_model.v_conv_proj_f32_rb[ip]);
                    }
                }
                eng->w4_model.conv_proj_f32_bo = bo;
                AGX_LOG_INFO("agx-inkling2: dequantized %u Q8_0 attn_{k,v}_conv_proj tensors to F32 (%.2f MiB)",
                             n_tensors, static_cast<double>(total_bytes) / (1024.0 * 1024.0));
            } else {
                if (bo) agx_bo_free(eng->ctx->drm, bo);
                AGX_LOG_WARN("agx-inkling2: i2_conv_proj_f32 BO alloc failed; Q8_0 conv_proj layers will use fallback");
            }
        }
    }

    eng->w4_model.bound       = true;
    eng->w4_model.tok_embd_va = tok_va;
    eng->w4_model.output_va   = out_va;
    return true;
}

// ============================================================================
// Wave 7: Fused DSpark Draft Megakernel (3-Layer Q8_0 Body + LM Head + 4-Step Markov Head)
// Collapses ~230 generic dispatches (4.76 ms) -> ~42 fused wire-speed dispatches (~2.2 ms)!
// ============================================================================


bool agx_i2_discover_dspark_draft_cgraph(const struct ggml_cgraph * cgraph, w7_dspark_draft_graph & out) {
    if (!cgraph || cgraph->n_nodes < 64) return false;

    const bool   mk_dbg  = agx_flag_mk_debug();
    static int   dsp_fail_prints = 0;
#define W7_DSP_FAIL(...) do { \
        if (mk_dbg && dsp_fail_prints < 8) { \
            ++dsp_fail_prints; \
            std::fprintf(stderr, "[ggml-agx DSPARK MK DISCOVER FAIL] " __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
        return false; \
    } while (0)

    // Quick presence check: must have markov_w1.weight, markov_w2.weight, joint_proj.weight
    const struct ggml_tensor * fa_nodes[AGX_W7_DSPARK_MAX_LAYERS] = {};
    int                        fa_idx[AGX_W7_DSPARK_MAX_LAYERS]   = {};
    uint32_t                   n_fa = 0u;

    const struct ggml_tensor * inp_tokens       = nullptr;
    const struct ggml_tensor * inp_pos          = nullptr;
    const struct ggml_tensor * base_t           = nullptr;
    const struct ggml_tensor * hid_t            = nullptr;
    const struct ggml_tensor * lm_head_node     = nullptr;
    const struct ggml_tensor * rnn_state        = nullptr;
    const struct ggml_tensor * final_out        = nullptr;
    const struct ggml_tensor * final_h_nextn    = nullptr;
    int                        base_idx         = -1;
    int                        first_w1_idx     = -1;

    auto reg_tensor = [&](const struct ggml_tensor * t) -> bool {
        if (!t || !t->name[0]) return true;
        const char * nm = t->name;
        if      (std::strcmp(nm, "markov_w1.weight")  == 0) out.markov.markov_w1   = t;
        else if (std::strcmp(nm, "markov_w2.weight")  == 0) out.markov.markov_w2   = t;
        else if (std::strcmp(nm, "markov_w2.scale")   == 0) out.markov.markov_w2_s = t;
        else if (std::strcmp(nm, "markov_w2.bias")    == 0) out.markov.markov_w2_b = t;
        else if (std::strcmp(nm, "joint_proj.weight") == 0) out.markov.joint_proj  = t;
        else if (std::strcmp(nm, "joint_proj.bias")   == 0) out.markov.joint_proj_b = t;
        else if (std::strcmp(nm, "token_embd.weight") == 0) out.tok_embd    = t;
        else if (std::strcmp(nm, "token_embd_norm.weight") == 0 ||
                 std::strcmp(nm, "blk.0.token_embd_norm.weight") == 0) out.tok_norm = t;
        else if (std::strcmp(nm, "mask_embd.weight")  == 0) out.mask_embd   = t;
        else if (std::strcmp(nm, "output_norm.weight")== 0) out.output_norm = t;
        else if (std::strcmp(nm, "output.weight")     == 0) out.output      = t;
        else if (std::strcmp(nm, "d2t") == 0 ||
                 std::strcmp(nm, "conf_proj.weight") == 0 ||
                 std::strstr(nm, "hc_attn_fn") != nullptr ||
                 std::strstr(nm, "attn_kv_a_mqa") != nullptr ||
                 std::strstr(nm, "attn_conv_proj") != nullptr ||
                 std::strstr(nm, "ffn_conv_proj") != nullptr) {
            return false; // unsupported DSpark variant -> clean fallback
        } else {
            int blk = -1;
            const char * sfx = nullptr;
            if (w4_parse_blk_name(nm, &blk, &sfx) && blk >= 0 && blk < (int) AGX_W7_DSPARK_MAX_LAYERS) {
                auto & L = out.layers[blk];
                if      (std::strcmp(sfx, "attn_norm.weight")           == 0) L.attn_norm      = t;
                else if (std::strcmp(sfx, "attn_q.weight")              == 0) L.wq             = t;
                else if (std::strcmp(sfx, "attn_k.weight")              == 0) L.wk             = t;
                else if (std::strcmp(sfx, "attn_v.weight")              == 0) L.wv             = t;
                else if (std::strcmp(sfx, "attn_output.weight")         == 0) L.wo             = t;
                else if (std::strcmp(sfx, "attn_q_norm.weight")         == 0) L.attn_q_norm    = t;
                else if (std::strcmp(sfx, "attn_k_norm.weight")         == 0) L.attn_k_norm    = t;
                else if (std::strcmp(sfx, "post_attention_norm.weight") == 0) L.attn_post_norm = t;
                else if (std::strcmp(sfx, "post_ffw_norm.weight")       == 0) L.ffn_post_norm  = t;
                else if (std::strcmp(sfx, "layer_output_scale.weight")  == 0) L.out_scale      = t;
                else if (std::strcmp(sfx, "attn_sinks.weight")          == 0) L.attn_sinks     = t;
                else if (std::strcmp(sfx, "ffn_norm.weight")            == 0) L.ffn_norm       = t;
                else if (std::strcmp(sfx, "ffn_gate.weight")            == 0) L.ffn_gate       = t;
                else if (std::strcmp(sfx, "ffn_up.weight")              == 0) L.ffn_up         = t;
                else if (std::strcmp(sfx, "ffn_down.weight")            == 0) L.ffn_down       = t;
            }
        }
        return true;
    };

    for (int i = 0; i < cgraph->n_leafs; ++i) {
        if (!reg_tensor(cgraph->leafs[i])) return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) {
                if (!reg_tensor(n->src[s])) return false;
                if (first_w1_idx < 0 && n->src[s]->name[0] &&
                    std::strcmp(n->src[s]->name, "markov_w1.weight") == 0) {
                    first_w1_idx = i;
                }
            }
        }
        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            if (n_fa >= AGX_W7_DSPARK_MAX_LAYERS) return false;
            fa_nodes[n_fa] = n;
            fa_idx[n_fa]   = i;
            ++n_fa;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && std::strcmp(n->src[0]->name, "output.weight") == 0) {
            lm_head_node = n;
        }
        if (n->name[0]) {
            if (std::strcmp(n->name, "result_output") == 0) { base_t = n; base_idx = i; }
            else if (std::strcmp(n->name, "result_norm") == 0) hid_t = n;
            else if (std::strcmp(n->name, "attn_out_scaled") == 0) return false; // attn_value_scale not supported
        }
        if (n->op == GGML_OP_RMS_NORM && out.rms_eps == 1e-6f) {
            float eps = 0.0f;
            std::memcpy(&eps, n->op_params, sizeof(float));
            if (eps > 0.0f) out.rms_eps = eps;
        }
    }

    if (!out.markov.markov_w1 || !out.markov.markov_w2 || !out.markov.joint_proj ||
        n_fa == 0u || !base_t || !hid_t || !lm_head_node || !out.tok_embd || !out.output || !out.output_norm ||
        base_idx < 0 || first_w1_idx <= base_idx) {
        return false;
    }

    // Extract n_blocks, block_drafts, inp_tokens, rnn_state across the ENTIRE Markov tail [base_idx+1 .. n_nodes-1]
    // (Note: ggml_build_forward_expand visits w1_prev BEFORE f_rnn, so f_rnn / rnn_state has node index > first_w1_idx!)
    const struct ggml_tensor * prev_cont = nullptr;
    for (int i = base_idx + 1; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (!prev_cont && i < first_w1_idx && nd->op == GGML_OP_CONT && nd->type == GGML_TYPE_I32 &&
            nd->src[0] && nd->src[0]->op == GGML_OP_VIEW && nd->src[0]->view_src &&
            nd->src[0]->view_src->type == GGML_TYPE_I32) {
            prev_cont  = nd;
            inp_tokens = nd->src[0]->view_src;
        }
        if (!rnn_state && nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
            nd->src[0]->view_src && nd->src[0]->view_src->type == GGML_TYPE_F32 &&
            nd->src[0]->view_src->ne[0] == hid_t->ne[0] &&
            nd->src[0]->view_src->ne[1] == base_t->ne[1] &&
            nd->src[0]->view_src != hid_t) {
            rnn_state = nd->src[0]->view_src;
        }
    }
    if (!inp_tokens || !prev_cont || prev_cont->ne[0] < 1 || prev_cont->ne[0] > 4) {
        W7_DSP_FAIL("inp_tokens/prev_cont missing or n_blocks=%lld", prev_cont ? (long long) prev_cont->ne[0] : -1LL);
    }

    out.n_layers       = n_fa;
    out.n_tokens       = (uint32_t) base_t->ne[1];
    out.n_blocks       = (uint32_t) prev_cont->ne[0];
    if (out.n_tokens == 0u || out.n_tokens > 16u || (out.n_tokens % out.n_blocks) != 0u ||
        base_t->ne[1] != hid_t->ne[1] || base_t->ne[1] != inp_tokens->ne[0]) {
        W7_DSP_FAIL("token/block shape mismatch M=%u blk=%u", out.n_tokens, out.n_blocks);
    }
    out.block_drafts   = out.n_tokens / out.n_blocks;
    out.n_embd         = (uint32_t) hid_t->ne[0];
    out.n_vocab        = (uint32_t) base_t->ne[0];
    out.n_vocab_padded = (uint32_t) lm_head_node->ne[0];
    if (out.block_drafts < 2u || out.n_embd > 3072u || (out.n_embd % 4u) != 0u) {
        W7_DSP_FAIL("unsupported dims drafts=%u D=%u", out.block_drafts, out.n_embd);
    }

    // Check optional embedding scale on inp_noise_embd
    for (int i = 0; i < fa_idx[0]; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (nd && nd->name[0] && std::strcmp(nd->name, "inp_noise_embd") == 0 && nd->op == GGML_OP_SCALE) {
            float s = 0.0f, b = 0.0f;
            w4_read_scale_params(nd, &s, &b);
            if (b != 0.0f) W7_DSP_FAIL("inp_noise_embd bias != 0");
            out.embd_scale = s;
        }
    }

    // Detect sample_from_anchor, final_out, final_h_nextn, and softcap in [base_idx+1 .. n_nodes-1]
    // NOTE: ggml_build_forward_expand expands res->t_h_nextn BEFORE res->t_logits, so scan ALL
    //       tail nodes for CONT(PERMUTE(...)) rather than assuming n_exec - 2!
    bool sample_from_anchor = true;
    float softcap = 0.0f;
    for (int i = base_idx + 1; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_VIEW &&
            nd->src[0]->view_src == base_t && nd->src[0]->view_offs == 0) {
            sample_from_anchor = false;
        }
        if (nd->op == GGML_OP_CONT && nd->type == GGML_TYPE_F32 &&
            nd->src[0] && nd->src[0]->op == GGML_OP_PERMUTE) {
            if (ggml_nelements(nd) == (int64_t) out.n_vocab * out.n_tokens) {
                final_out = nd;
            } else if (rnn_state && ggml_nelements(nd) == (int64_t) out.n_embd * out.n_tokens) {
                final_h_nextn = nd;
            }
        }
        if (softcap == 0.0f && i >= first_w1_idx && i + 2 < cgraph->n_nodes) {
            const struct ggml_tensor * s0 = cgraph->nodes[i];
            const struct ggml_tensor * u1 = cgraph->nodes[i + 1];
            const struct ggml_tensor * s2 = cgraph->nodes[i + 2];
            if (s0 && u1 && s2 &&
                s0->op == GGML_OP_SCALE && s0->ne[0] == (int64_t) out.n_vocab &&
                u1->op == GGML_OP_UNARY && ggml_get_unary_op(u1) == GGML_UNARY_OP_TANH &&
                s2->op == GGML_OP_SCALE && u1->src[0] == s0 && s2->src[0] == u1) {
                float cap = 0.0f, b = 0.0f;
                w4_read_scale_params(s2, &cap, &b);
                if (cap > 0.0f && b == 0.0f) softcap = cap;
            }
        }
    }
    if (!final_out || (rnn_state && !final_h_nextn)) {
        W7_DSP_FAIL("missing final_out=%d final_h_nextn=%d (rnn=%d)", !!final_out, !!final_h_nextn, !!rnn_state);
    }

    // Per-layer discovery: weights, RoPE, K/V SET_ROWS, FLASH_ATTN_EXT, GLU
    for (uint32_t il = 0u; il < n_fa; ++il) {
        auto & L = out.layers[il];
        if (!L.attn_norm || !L.wq || !L.wk || !L.wo || !L.attn_q_norm || !L.attn_k_norm ||
            !L.ffn_norm || !L.ffn_gate || !L.ffn_up || !L.ffn_down) {
            W7_DSP_FAIL("layer %u missing required weight", il);
        }
        if (L.attn_norm->type != GGML_TYPE_F32 || L.attn_q_norm->type != GGML_TYPE_F32 ||
            L.attn_k_norm->type != GGML_TYPE_F32 || L.ffn_norm->type != GGML_TYPE_F32 ||
            (L.attn_post_norm && L.attn_post_norm->type != GGML_TYPE_F32) ||
            (L.ffn_post_norm  && L.ffn_post_norm->type  != GGML_TYPE_F32) ||
            (L.out_scale      && L.out_scale->type      != GGML_TYPE_F32)) {
            W7_DSP_FAIL("layer %u non-F32 norm/scale", il);
        }

        const struct ggml_tensor * fa   = fa_nodes[il];
        const struct ggml_tensor * q_in = fa->src[0];
        const struct ggml_tensor * k_l  = fa->src[1];
        const struct ggml_tensor * v_l  = fa->src[2];
        const struct ggml_tensor * m_in = fa->src[3];
        const struct ggml_tensor * s_in = fa->src[4];
        if (!q_in || !k_l || !v_l) W7_DSP_FAIL("layer %u fa missing src", il);
        if ((k_l->type != GGML_TYPE_F16 && k_l->type != GGML_TYPE_Q8_0) || k_l->type != v_l->type) {
            W7_DSP_FAIL("layer %u kv type k=%d v=%d", il, (int) k_l->type, (int) v_l->type);
        }
        if (il == 0u) {
            out.head_dim  = (uint32_t) q_in->ne[0];
            out.n_head_q  = (uint32_t) q_in->ne[2];
            out.n_head_kv = (uint32_t) k_l->ne[2];
            out.n_ff      = (uint32_t) L.ffn_gate->ne[1];
            if (out.head_dim > 256u || (out.head_dim % 32u) != 0u || out.n_head_kv == 0u ||
                (out.n_head_q % out.n_head_kv) != 0u) {
                W7_DSP_FAIL("unsupported head dims hd=%u Hq=%u Hkv=%u", out.head_dim, out.n_head_q, out.n_head_kv);
            }
        } else if ((uint32_t) q_in->ne[0] != out.head_dim || (uint32_t) q_in->ne[2] != out.n_head_q ||
                   (uint32_t) k_l->ne[2] != out.n_head_kv || (uint32_t) L.ffn_gate->ne[1] != out.n_ff) {
            W7_DSP_FAIL("layer %u heterogeneous dims", il);
        }

        L.kv_is_q8 = (k_l->type == GGML_TYPE_Q8_0);
        L.k_va     = agx_tensor_gpu_va(k_l);
        L.v_va     = agx_tensor_gpu_va(v_l);
        L.k_nb1    = (uint32_t) k_l->nb[1];
        L.k_nb2    = (uint32_t) k_l->nb[2];
        L.v_nb1    = (uint32_t) v_l->nb[1];
        L.v_nb2    = (uint32_t) v_l->nb[2];
        L.n_kv     = (uint32_t) k_l->ne[1];
        if (!L.k_va || !L.v_va) W7_DSP_FAIL("layer %u missing kv VA", il);
        if (m_in) {
            if (m_in->type != GGML_TYPE_F16 && m_in->type != GGML_TYPE_F32) {
                W7_DSP_FAIL("layer %u unsupported mask type=%d", il, (int) m_in->type);
            }
            L.kq_mask_va  = agx_tensor_gpu_va(m_in);
            L.kq_mask_nb1 = (uint32_t) m_in->nb[1];
            L.kq_mask_nb2 = (m_in->ne[2] > 1) ? (uint32_t) m_in->nb[2] : 0u;
            L.kq_mask_ne2 = (uint32_t) std::max<int64_t>(1, m_in->ne[2]);
            L.kq_mask_f16 = (m_in->type == GGML_TYPE_F16);
            if (!L.kq_mask_va) W7_DSP_FAIL("layer %u missing mask VA", il);
        }
        if (s_in) {
            L.sinks_va = agx_tensor_gpu_va(s_in);
            if (!L.sinks_va) W7_DSP_FAIL("layer %u missing sinks VA", il);
        }
        std::memcpy(&L.kq_scale,      (const char *) fa->op_params + 0, sizeof(float));
        std::memcpy(&L.max_bias,      (const char *) fa->op_params + 4, sizeof(float));
        std::memcpy(&L.logit_softcap, (const char *) fa->op_params + 8, sizeof(float));

        // Hadamard rotation checks (exact block size: 64 or 128!)
        const struct ggml_tensor * q_root = w4_strip_views(q_in);
        if (q_root && q_root->op == GGML_OP_MUL_MAT &&
            ggml_get_op_params_i32(q_root, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            const uint32_t rd = (q_root->src[0]) ? (uint32_t) q_root->src[0]->ne[0] : 128u;
            if ((rd != 64u && rd != 128u) || out.head_dim != 128u) {
                W7_DSP_FAIL("layer %u unsupported k_rot_dim=%u (hd=%u)", il, rd, out.head_dim);
            }
            L.has_k_rot = true;
            L.k_rot_dim = rd;
        }
        for (int j = fa_idx[il] + 1; j < std::min(cgraph->n_nodes, fa_idx[il] + 8); ++j) {
            const struct ggml_tensor * cand = cgraph->nodes[j];
            if (cand && cand->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(cand, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                const struct ggml_tensor * s1 = w4_strip_views(cand->src[1]);
                if (s1 == fa || (s1 && s1->op == GGML_OP_CONT && w4_strip_views(s1->src[0]) == fa)) {
                    const uint32_t rd = (cand->src[0]) ? (uint32_t) cand->src[0]->ne[0] : 128u;
                    L.has_v_rot = true;
                    L.v_rot_dim = rd;
                    break;
                }
            }
        }
        if (L.has_v_rot && (L.v_rot_dim != 64u || out.head_dim != 128u)) {
            W7_DSP_FAIL("layer %u v_rot_dim=%u on draft unsupported (only 64 supported)", il, L.v_rot_dim);
        }

        // Scan window [win_beg, win_end) for RoPE, K/V SET_ROWS, and GLU
        const int win_beg = (il == 0u) ? 0 : fa_idx[il - 1u];
        const int win_end = (il + 1u < n_fa) ? fa_idx[il + 1u] : base_idx;
        const uint64_t k_size_B = (uint64_t) ggml_nbytes(k_l);
        const uint64_t v_size_B = (uint64_t) ggml_nbytes(v_l);
        const int64_t  kv_dim   = (int64_t) out.n_head_kv * out.head_dim;

        bool found_glu = false;
        for (int j = win_beg; j < win_end; ++j) {
            const struct ggml_tensor * nd = cgraph->nodes[j];
            if (!nd) continue;
            if (j < fa_idx[il] && nd->op == GGML_OP_ROPE && !L.has_rope) {
                const uint32_t mode = (uint32_t) ggml_get_op_params_i32(nd, 2);
                if (mode & 8u) W7_DSP_FAIL("layer %u M-RoPE unsupported", il);
                L.has_rope    = true;
                L.rope_n_dims = (uint32_t) ggml_get_op_params_i32(nd, 1);
                L.rope_mode   = mode;
                float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                std::memcpy(&freq_base,   (const char *) nd->op_params + 20, sizeof(float));
                std::memcpy(&freq_scale,  (const char *) nd->op_params + 24, sizeof(float));
                std::memcpy(&attn_factor, (const char *) nd->op_params + 32, sizeof(float));
                L.theta_scale  = std::pow(freq_base, -2.0f / (float) L.rope_n_dims);
                L.freq_scale   = freq_scale;
                L.attn_factor  = attn_factor;
                L.rope_freq_va = nd->src[2] ? agx_tensor_gpu_va(nd->src[2]) : 0ull;
                if (nd->src[1]) inp_pos = nd->src[1];
            }
            if (j < fa_idx[il] && nd->op == GGML_OP_SET_ROWS && nd->src[0] && nd->src[1]) {
                if (!L.k_store_va && w4_tensor_in_va_range(nd, L.k_va, k_size_B) && nd->ne[0] == kv_dim) {
                    L.k_store_va   = agx_tensor_gpu_va(nd);
                    L.k_store_nb1  = (uint32_t) nd->nb[1];
                    L.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    L.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    L.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                } else if (!L.v_store_va && w4_tensor_in_va_range(nd, L.v_va, v_size_B) && nd->ne[0] == kv_dim) {
                    L.v_store_va   = agx_tensor_gpu_va(nd);
                    L.v_store_nb1  = (uint32_t) nd->nb[1];
                    L.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
                    L.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
                    L.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
                }
            }
            if (j > fa_idx[il] && !found_glu) {
                if (nd->op == GGML_OP_GLU && nd->ne[0] == (int64_t) out.n_ff) {
                    L.glu_op = (uint32_t) ggml_get_glu_op(nd);
                    if (ggml_get_op_params_i32(nd, 1) != 0) W7_DSP_FAIL("layer %u swapped GLU", il);
                    std::memcpy(&L.glu_alpha, (const char *) nd->op_params + 8,  sizeof(float));
                    std::memcpy(&L.glu_limit, (const char *) nd->op_params + 12, sizeof(float));
                    found_glu = true;
                } else if (nd->op == GGML_OP_MUL && nd->ne[0] == (int64_t) out.n_ff &&
                           nd->src[0] && nd->src[0]->op == GGML_OP_UNARY) {
                    const enum ggml_unary_op uop = ggml_get_unary_op(nd->src[0]);
                    if      (uop == GGML_UNARY_OP_SILU)       { L.glu_op = 2u; found_glu = true; }
                    else if (uop == GGML_UNARY_OP_GELU)       { L.glu_op = 1u; found_glu = true; }
                    else if (uop == GGML_UNARY_OP_GELU_QUICK) { L.glu_op = 5u; found_glu = true; }
                }
            }
        }
        if (!L.k_store_va || !L.v_store_va || !L.k_idxs_va || !L.v_idxs_va || !found_glu) {
            W7_DSP_FAIL("layer %u missing kv store or glu (ks=%d vs=%d glu=%d)",
                        il, !!L.k_store_va, !!L.v_store_va, (int) found_glu);
        }
    }

    // Verify no unexpected SET_ROWS or OUTPUT tensors exist in the graph.
    // Accept backend-sampling TOP_K + GET_ROWS (top_k_rows) OUTPUT pairs on rows of final_out (or PAD(final_out))!
    auto trace_final_out_row = [&](const struct ggml_tensor * t, uint32_t * out_row) -> bool {
        uint64_t total_offs = 0;
        const struct ggml_tensor * cur = t;
        while (cur && (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_VIEW ||
                       cur->op == GGML_OP_PERMUTE || cur->op == GGML_OP_TRANSPOSE)) {
            if (cur->op == GGML_OP_VIEW) total_offs += (uint64_t) cur->view_offs;
            cur = cur->src[0];
        }
        if (!cur) return false;
        const bool is_final = (cur == final_out) ||
                              (cur->op == GGML_OP_PAD && w4_strip_views(cur->src[0]) == final_out);
        if (!is_final) return false;
        const uint64_t row_bytes = (uint64_t) out.n_vocab * sizeof(float);
        if (row_bytes == 0 || (total_offs % row_bytes) != 0) return false;
        const uint64_t r = total_offs / row_bytes;
        if (r >= (uint64_t) out.n_tokens) return false;
        *out_row = (uint32_t) r;
        return true;
    };

    out.topk_rows.assign(out.n_tokens, agx_w7_dspark_topk_entry{ 0ull, 0ull, 0ull });
    out.has_any_topk = false;
    std::vector<const struct ggml_tensor *> topk_nodes(out.n_tokens, nullptr);

    uint32_t total_set_rows = 0u;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_SET_ROWS) ++total_set_rows;
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            const struct ggml_tensor * root = w4_strip_views(nd);
            if (root == final_out || root == final_h_nextn || root == hid_t || root == base_t) {
                continue;
            }
            // Skip unselected ggml_build_forward_select sampler branches (marked OUTPUT for host lifetime, COMPUTE == 0!)
            if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (nd->op == GGML_OP_TOP_K && nd->type == GGML_TYPE_I32 &&
                nd->ne[0] >= 1 && nd->ne[0] <= 64 && ggml_nelements(nd) == nd->ne[0]) {
                uint32_t r = 0u;
                const uint64_t va = agx_tensor_gpu_va(nd);
                if (va != 0ull && trace_final_out_row(nd->src[0], &r) && topk_nodes[r] == nullptr) {
                    topk_nodes[r]         = nd;
                    out.topk_rows[r].ids_va = va;
                    out.topk_rows[r].k_u64  = (uint64_t) nd->ne[0];
                    out.has_any_topk      = true;
                    continue;
                }
            }
            if (nd->op == GGML_OP_GET_ROWS && nd->type == GGML_TYPE_F32 && nd->src[1]) {
                uint32_t r = 0u;
                const uint64_t va = agx_tensor_gpu_va(nd);
                if (va != 0ull && trace_final_out_row(nd->src[0], &r) &&
                    topk_nodes[r] != nullptr && w4_strip_views(nd->src[1]) == topk_nodes[r] &&
                    ggml_nelements(nd) == (int64_t) out.topk_rows[r].k_u64 &&
                    out.topk_rows[r].vals_va == 0ull) {
                    out.topk_rows[r].vals_va = va;
                    continue;
                }
            }
            W7_DSP_FAIL("unexpected OUTPUT '%s' op=%d", nd->name, (int) nd->op);
        }
    }
    if (total_set_rows != 2u * n_fa) {
        W7_DSP_FAIL("unexpected SET_ROWS count=%u != %u", total_set_rows, 2u * n_fa);
    }

    out.inp_tokens_va    = agx_tensor_gpu_va(inp_tokens);
    out.inp_pos_va       = inp_pos ? agx_tensor_gpu_va(inp_pos) : 0ull;
    out.rnn_state_va     = rnn_state ? agx_tensor_gpu_va(rnn_state) : 0ull;
    out.result_norm_va   = agx_tensor_gpu_va(hid_t);
    out.lm_head_pad_va   = agx_tensor_gpu_va(lm_head_node);
    out.final_out_va     = agx_tensor_gpu_va(final_out);
    out.final_h_nextn_va = final_h_nextn ? agx_tensor_gpu_va(final_h_nextn) : 0ull;
    if (!out.inp_tokens_va || !out.final_out_va || !out.lm_head_pad_va ||
        (rnn_state && (!out.rnn_state_va || !out.final_h_nextn_va))) {
        W7_DSP_FAIL("missing core GPU VA");
    }

    // Check if lm_head_pad_va overlaps final_out_va (gallocr reuse)
    const uint64_t lm_sz = (uint64_t) ggml_nbytes(lm_head_node);
    const uint64_t fo_sz = (uint64_t) ggml_nbytes(final_out);
    out.lm_pad_aliases_out =
        !(out.lm_head_pad_va + lm_sz <= out.final_out_va || out.final_out_va + fo_sz <= out.lm_head_pad_va) ||
        ((base_t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
    out.lm_head_prec_f32 = (ggml_prec_get_acc(lm_head_node) == GGML_PREC_F32 ||
                            ggml_prec_get_src(lm_head_node, 0) == GGML_PREC_F32 ||
                            ggml_prec_get_src(lm_head_node, 1) == GGML_PREC_F32);

    // Populate Markov head descriptor
    out.markov.n_embd             = out.n_embd;
    out.markov.rank               = (uint32_t) out.markov.markov_w1->ne[0];
    out.markov.n_vocab            = out.n_vocab;
    out.markov.block_size         = out.block_drafts;
    out.markov.sample_from_anchor = sample_from_anchor;
    out.markov.has_f_rnn          = (rnn_state != nullptr);
    out.markov.softcap            = softcap;
    out.markov.rms_eps            = out.rms_eps;
    if (out.markov.rank == 0u || out.markov.rank > 512u) {
        W7_DSP_FAIL("unsupported markov rank=%u", out.markov.rank);
    }

#undef W7_DSP_FAIL
    return true;
}


bool agx_i2_discover_dspark_inject_cgraph(const struct ggml_cgraph * cgraph, w8_dspark_inject_graph & out) {
    if (!cgraph || cgraph->n_nodes < 8 || cgraph->n_nodes > 128) return false;

    const bool   inj_dbg = agx_flag_mk_debug();
    static uint32_t inj_fail_logs = 0u;
    auto inj_fail = [&](const char * reason) -> bool {
        if (inj_dbg && inj_fail_logs < 8u) {
            ++inj_fail_logs;
            std::fprintf(stderr, "[ggml-agx DSPARK INJECT SKIP] n_nodes=%d M=%u reason=%s\n",
                         cgraph->n_nodes, out.n_tokens, reason);
        }
        return false;
    };

    constexpr uint32_t max_inject_m = 65535u;

    int max_blk = -1;
    const struct ggml_tensor * feats_node = nullptr;
    const struct ggml_tensor * f_rnn_node = nullptr;

    auto reg_t = [&](const struct ggml_tensor * t) -> bool {
        if (!t || !t->name[0]) return true;
        const char * nm = t->name;
        if      (std::strcmp(nm, "markov_ctx_mix.weight")  == 0) out.markov_ctx_mix  = t;
        else if (std::strcmp(nm, "markov_ctx_norm.weight") == 0) out.markov_ctx_norm = t;
        else {
            int blk = -1;
            const char * sfx = nullptr;
            if (w4_parse_blk_name(nm, &blk, &sfx)) {
                if (blk < 0 || blk >= (int) AGX_W7_DSPARK_MAX_LAYERS) {
                    if (std::strstr(sfx, "ctx_") != nullptr) return false;
                    return true;
                }
                auto & L = out.layers[blk];
                bool hit = true;
                if      (std::strcmp(sfx, "ctx_mix.weight")         == 0) L.ctx_mix    = t;
                else if (std::strcmp(sfx, "ctx_norm.weight")        == 0) L.ctx_norm   = t;
                else if (std::strcmp(sfx, "attn_k_ctx.weight")      == 0) L.wk_ctx     = t;
                else if (std::strcmp(sfx, "attn_v_ctx.weight")      == 0) L.wv_ctx     = t;
                else if (std::strcmp(sfx, "attn_k_ctx_norm.weight") == 0) L.k_ctx_norm = t;
                else hit = false;
                if (hit && blk > max_blk) max_blk = blk;
            }
        }
        return true;
    };

    for (int i = 0; i < cgraph->n_leafs; ++i) {
        if (!reg_t(cgraph->leafs[i])) return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if (nd->op == GGML_OP_FLASH_ATTN_EXT) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] && !reg_t(nd->src[s])) return false;
        }
        if (nd->name[0]) {
            if (std::strcmp(nd->name, "inp_target_features") == 0) feats_node = nd;
            else if (std::strcmp(nd->name, "f_rnn") == 0)          f_rnn_node = nd;
        }
        if (nd->op == GGML_OP_RMS_NORM && out.rms_eps == 1e-6f) {
            float eps = 0.0f;
            std::memcpy(&eps, nd->op_params, sizeof(float));
            if (eps > 0.0f) out.rms_eps = eps;
        }
    }

    if (max_blk < 0 || !out.layers[0].ctx_mix || !out.layers[0].wk_ctx || !feats_node) {
        return false;
    }
    out.n_layers = (uint32_t) (max_blk + 1);
    if (out.n_layers > 3u) return inj_fail("n_layers > 3");

    if (!f_rnn_node && out.markov_ctx_norm) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * nd = cgraph->nodes[i];
            if (nd && nd->op == GGML_OP_MUL &&
                (nd->src[0] == out.markov_ctx_norm || nd->src[1] == out.markov_ctx_norm)) {
                f_rnn_node = nd;
                break;
            }
        }
    }

    // Unwrap inp_target_features: CONT(PERMUTE(RESHAPE_3D(feats_raw, n_embd, n_target, n_tokens), 1, 0, 2, 3))
    if (feats_node->op != GGML_OP_CONT || !feats_node->src[0] || feats_node->src[0]->op != GGML_OP_PERMUTE) {
        return inj_fail("feats_node not CONT(PERMUTE)");
    }
    const struct ggml_tensor * perm = feats_node->src[0];
    if (ggml_get_op_params_i32(perm, 0) != 1 || ggml_get_op_params_i32(perm, 1) != 0 ||
        ggml_get_op_params_i32(perm, 2) != 2 || ggml_get_op_params_i32(perm, 3) != 3) {
        return inj_fail("perm axes mismatch");
    }
    out.n_target = (uint32_t) feats_node->ne[0];
    out.n_embd   = (uint32_t) feats_node->ne[1];
    out.n_tokens = (uint32_t) feats_node->ne[2];
    if (out.n_tokens == 0u || out.n_tokens > max_inject_m ||
        out.n_target == 0u || out.n_target > 16u ||
        out.n_embd == 0u || out.n_embd > 3072u || (out.n_embd % 4u) != 0u) {
        return inj_fail("dims out of range");
    }

    const struct ggml_tensor * feats_raw = w4_strip_views(perm->src[0]);
    if (!feats_raw || feats_raw->type != GGML_TYPE_F32) return inj_fail("feats_raw not F32");
    if (feats_raw->op == GGML_OP_GET_ROWS) {
        const struct ggml_tensor * src_tbl = feats_raw->src[0];
        const struct ggml_tensor * rows_id = feats_raw->src[1];
        if (!src_tbl || !rows_id || src_tbl->type != GGML_TYPE_F32 || rows_id->type != GGML_TYPE_I32 ||
            rows_id->nb[0] != sizeof(int32_t) ||
            src_tbl->nb[0] != sizeof(float) || (src_tbl->nb[1] % 16u) != 0u ||
            src_tbl->ne[0] != (int64_t) out.n_embd * out.n_target || rows_id->ne[0] != (int64_t) out.n_tokens) {
            return inj_fail("feats GET_ROWS shape/stride");
        }
        out.feat_src_va  = agx_tensor_gpu_va(src_tbl);
        out.embd_rows_va = agx_tensor_gpu_va(rows_id);
        out.feat_row_f32 = (uint32_t) (src_tbl->nb[1] / sizeof(float));
        if (!out.feat_src_va || !out.embd_rows_va) return inj_fail("feats GET_ROWS null va");
    } else if (feats_raw->op == GGML_OP_NONE) {
        if (feats_raw->nb[0] != sizeof(float) || (feats_raw->nb[1] % 16u) != 0u ||
            feats_raw->ne[0] != (int64_t) out.n_embd * out.n_target || feats_raw->ne[1] != (int64_t) out.n_tokens) {
            return inj_fail("feats NONE shape/stride");
        }
        out.feat_src_va  = agx_tensor_gpu_va(feats_raw);
        out.embd_rows_va = 0ull;
        out.feat_row_f32 = (uint32_t) (feats_raw->nb[1] / sizeof(float));
        if (!out.feat_src_va) return inj_fail("feats NONE null va");
    } else {
        return inj_fail("feats_raw unexpected op");
    }

    if (out.markov_ctx_mix || out.markov_ctx_norm || f_rnn_node) {
        if (!out.markov_ctx_mix || !out.markov_ctx_norm || !f_rnn_node ||
            out.markov_ctx_norm->type != GGML_TYPE_F32 ||
            f_rnn_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(f_rnn_node) ||
            ggml_nelements(f_rnn_node) != (int64_t) out.n_embd * (int64_t) out.n_tokens) {
            return inj_fail("f_rnn shape/type");
        }
        uint32_t rb_tmp = 0;
        if (agx_inkling2_tensor_wtype(out.markov_ctx_mix, &rb_tmp) > 2u) return inj_fail("markov_ctx_mix wtype");
        out.has_f_rnn = true;
        out.f_rnn_va  = agx_tensor_gpu_va(f_rnn_node);
        if (!out.f_rnn_va) return inj_fail("f_rnn null va");
    }

    for (uint32_t il = 0u; il < out.n_layers; ++il) {
        const auto & L = out.layers[il];
        if (!L.ctx_mix || !L.ctx_norm || !L.wk_ctx || !L.k_ctx_norm) return inj_fail("layer weights missing");
        if (L.ctx_norm->type != GGML_TYPE_F32 || L.k_ctx_norm->type != GGML_TYPE_F32) return inj_fail("layer norm not F32");
        uint32_t rb_tmp = 0;
        if (agx_inkling2_tensor_wtype(L.ctx_mix, &rb_tmp) > 2u) return inj_fail("ctx_mix wtype");
        const uint32_t hd = (uint32_t) L.k_ctx_norm->ne[0];
        if (hd == 0u || hd > 256u || (hd % 32u) != 0u || (L.wk_ctx->ne[1] % hd) != 0) return inj_fail("head_dim invalid");
        const uint32_t hkv = (uint32_t) (L.wk_ctx->ne[1] / hd);
        if (L.wv_ctx && L.wv_ctx->ne[1] != L.wk_ctx->ne[1]) return inj_fail("wv_ctx rows mismatch");
        if (il == 0u) {
            out.head_dim  = hd;
            out.n_head_kv = hkv;
        } else if (hd != out.head_dim || hkv != out.n_head_kv) {
            return inj_fail("layer head mismatch");
        }
    }

    // Trace all SET_ROWS nodes back to their originating blk.<il>.attn_{k,v}_ctx.weight!
    const int64_t kv_dim = (int64_t) out.n_head_kv * out.head_dim;
    bool have_global_rope = false;
    uint32_t total_set_rows = 0u;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        if (!nd) continue;
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            if (nd->op != GGML_OP_SET_ROWS && w4_strip_views(nd) != f_rnn_node) {
                return inj_fail("unexpected OUTPUT node");
            }
        }
        if (nd->op != GGML_OP_SET_ROWS) continue;
        ++total_set_rows;
        if (!nd->src[0] || !nd->src[1] || nd->ne[0] != kv_dim) return inj_fail("SET_ROWS ne0 mismatch");
        if (nd->type != GGML_TYPE_F16 && nd->type != GGML_TYPE_Q8_0) return inj_fail("SET_ROWS dst type");
        if (nd->src[1]->type != GGML_TYPE_I64 && nd->src[1]->type != GGML_TYPE_I32) return inj_fail("SET_ROWS idxs type");

        bool has_rot = false;
        uint32_t rot_dim = 0u;
        const struct ggml_tensor * rope_nd = nullptr;
        const struct ggml_tensor * t = w4_strip_views(nd->src[0]);
        if (t && t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            if (out.head_dim != 128u) return inj_fail("FWHT head_dim != 128");
            rot_dim = (t->src[0]) ? (uint32_t) t->src[0]->ne[0] : 128u;
            if (rot_dim != 64u && rot_dim != 128u) return inj_fail("FWHT rot_dim");
            has_rot = true;
            t = w4_strip_views(t->src[1]);
        }
        if (t && t->op == GGML_OP_ROPE) {
            rope_nd = t;
            t = w4_strip_views(t->src[0]);
        }
        if (t && t->op == GGML_OP_MUL) {
            const struct ggml_tensor * r0 = w4_strip_views(t->src[0]);
            const struct ggml_tensor * r1 = w4_strip_views(t->src[1]);
            if (r0 && r0->op == GGML_OP_RMS_NORM)      t = w4_strip_views(r0->src[0]);
            else if (r1 && r1->op == GGML_OP_RMS_NORM) t = w4_strip_views(r1->src[0]);
        } else if (t && t->op == GGML_OP_RMS_NORM) {
            t = w4_strip_views(t->src[0]);
        }
        if (!t || t->op != GGML_OP_MUL_MAT || !t->src[0]) return inj_fail("SET_ROWS trace not MUL_MAT");

        int matched_il = -1;
        bool is_k = false;
        for (uint32_t il = 0u; il < out.n_layers; ++il) {
            if (t->src[0] == out.layers[il].wk_ctx && !out.layers[il].k_store_va) {
                matched_il = (int) il;
                is_k = true;
                break;
            }
            if (out.layers[il].wv_ctx && t->src[0] == out.layers[il].wv_ctx && !out.layers[il].v_store_va) {
                matched_il = (int) il;
                is_k = false;
                break;
            }
            if (!out.layers[il].wv_ctx && t->src[0] == out.layers[il].wk_ctx && !out.layers[il].v_store_va) {
                matched_il = (int) il;
                is_k = false;
                break;
            }
        }
        if (matched_il < 0) return inj_fail("SET_ROWS unmatched layer");

        auto & L = out.layers[matched_il];
        const bool is_q8 = (nd->type == GGML_TYPE_Q8_0);
        if (is_k) {
            L.k_store_va   = agx_tensor_gpu_va(nd);
            L.k_store_nb1  = (uint32_t) nd->nb[1];
            L.k_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
            L.k_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
            L.k_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
            L.kv_is_q8     = is_q8;
            L.has_k_rot    = has_rot;
            L.k_rot_dim    = rot_dim;
            if (rope_nd) {
                const uint32_t mode = (uint32_t) ggml_get_op_params_i32(rope_nd, 2);
                if (mode & 8u) return inj_fail("rope mode & 8");
                const uint32_t rdims = (uint32_t) ggml_get_op_params_i32(rope_nd, 1);
                float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
                std::memcpy(&freq_base,   (const char *) rope_nd->op_params + 20, sizeof(float));
                std::memcpy(&freq_scale,  (const char *) rope_nd->op_params + 24, sizeof(float));
                std::memcpy(&attn_factor, (const char *) rope_nd->op_params + 32, sizeof(float));
                const float    t_sc   = std::pow(freq_base, -2.0f / (float) rdims);
                const uint64_t rf_va  = rope_nd->src[2] ? agx_tensor_gpu_va(rope_nd->src[2]) : 0ull;
                const uint64_t pos_va = (rope_nd->src[1] && rope_nd->src[1]->nb[0] == sizeof(int32_t))
                    ? agx_tensor_gpu_va(rope_nd->src[1]) : 0ull;
                if (!pos_va) return inj_fail("rope pos_va invalid");
                L.has_rope = true;
                if (!have_global_rope) {
                    have_global_rope = true;
                    out.rope_n_dims  = rdims;
                    out.rope_mode    = mode;
                    out.theta_scale  = t_sc;
                    out.freq_scale   = freq_scale;
                    out.attn_factor  = attn_factor;
                    out.rope_freq_va = rf_va;
                    out.inp_pos_va   = pos_va;
                } else if (out.rope_n_dims != rdims || out.rope_mode != mode ||
                           out.rope_freq_va != rf_va || out.inp_pos_va != pos_va) {
                    return inj_fail("rope global mismatch");
                }
            }
        } else {
            L.v_store_va   = agx_tensor_gpu_va(nd);
            L.v_store_nb1  = (uint32_t) nd->nb[1];
            L.v_idxs_va    = agx_tensor_gpu_va(nd->src[1]);
            L.v_ids_is_i64 = (nd->src[1]->type == GGML_TYPE_I64);
            L.v_ids_nb0    = (uint32_t) nd->src[1]->nb[0];
            L.has_v_rot    = has_rot;
            L.v_rot_dim    = rot_dim;
            if (L.k_store_va && L.kv_is_q8 != is_q8) return inj_fail("K/V dtype mismatch");
            L.kv_is_q8     = is_q8;
        }
    }

    if (total_set_rows != 2u * out.n_layers) return inj_fail("total_set_rows != 2*n_layers");
    for (uint32_t il = 0u; il < out.n_layers; ++il) {
        const auto & L = out.layers[il];
        if (!L.k_store_va || !L.v_store_va || !L.k_idxs_va || !L.v_idxs_va) return inj_fail("layer store/idxs missing");
        if (il > 0u && (L.k_ids_nb0 != out.layers[0].k_ids_nb0 || L.v_ids_nb0 != out.layers[0].v_ids_nb0)) {
            return inj_fail("layer ids_nb0 mismatch");
        }
    }
    return true;
}

