#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

// Exported by src/llama-context.cpp for zero-sync GPU-resident h_nextn row copies on AGX.
extern "C" bool llama_copy_embeddings_nextn_rows_async(struct llama_context * ctx, int64_t src_row0, int64_t dst_row0, int64_t n_rows);

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

bool common_speculative_timer_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_AGX_SPEC_TIMER");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

common_speculative_round_timing & common_speculative_round_timing_state() {
    static thread_local common_speculative_round_timing st;
    return st;
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) reset per-seq transient state at request/slot boundary
    virtual void reset(llama_seq_id /*seq_id*/) {}

    // (optional) flush deferred catch-up work before next target decode
    virtual void flush(llama_seq_id /*seq_id*/ = -1) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // (optional) emit per-position acceptance stats ([DSPARK_POS]) on request completion
    virtual void print_pos_stats(llama_seq_id /*seq_id*/) const {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        const bool spec_timer = common_speculative_timer_enabled();
        auto & st = common_speculative_round_timing_state();
        if (spec_timer) {
            st.inj_prep_us   = 0;
            st.inj_decode_us = 0;
            st.inj_store_us  = 0;
            st.inj_dev_feat  = use_dev_features ? 1 : 0;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    const int64_t t0 = spec_timer ? ggml_time_us() : 0;
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }
                    const int64_t t1 = spec_timer ? ggml_time_us() : 0;

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    const int64_t t2 = spec_timer ? ggml_time_us() : 0;
                    store_context_features(seq_id, n_chunk);
                    if (spec_timer) {
                        const int64_t t3 = ggml_time_us();
                        st.inj_prep_us   += (t1 - t0);
                        st.inj_decode_us += (t2 - t1);
                        st.inj_store_us  += (t3 - t2);
                    }
                    continue;
                }

                const int64_t t0 = spec_timer ? ggml_time_us() : 0;
                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int64_t t1 = spec_timer ? ggml_time_us() : 0;
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                const int64_t t2 = spec_timer ? ggml_time_us() : 0;
                store_context_features(seq_id, n_chunk);
                if (spec_timer) {
                    const int64_t t3 = ggml_time_us();
                    st.inj_prep_us   += (t1 - t0);
                    st.inj_decode_us += (t2 - t1);
                    st.inj_store_us  += (t3 - t2);
                }
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// Cost-calibrated, CDM-replay-aware dynamic draft-width planner for DSpark (Wave 40).
// Maintains per-sequence:
//   1. Online confidence calibration p(slot, conf) via hierarchical binned EMA
//      plus a sequence-level geometric acceptance rate estimator p_hat, updated from
//      observed (slot, conf, accepted) outcomes on each verified round.
//   2. Online steady-state round wall-time table round_ms[0..K_MAX] updated via EMA
//      from measured [draft -> accept] wall-clock duration on CDM-replay-hit rounds
//      (skipping M-switch rounds so replay misses never pollute round_ms[k]).
//   3. Sticky regime width active_k (starts at min(3, n_max) so low-acceptance prose
//      never pays M=8 warmup or replay-miss thrashing) with hysteresis + a one-time
//      2-round high-width probe on high-acceptance sequences to measure true M=n_max+1
//      latency automatically across context lengths (1k..32k) and hardware/kernel builds.
//   4. Per-round throughput-maximizing width selection with explicit CDM replay-miss
//      switch penalty (2 * k_switch_ms for single-round early trim in wide regimes).
struct dspark_width_planner {
    static constexpr int32_t K_MAX          = 16;
    static constexpr int32_t N_BINS         = 8;
    static constexpr float   k_cal_decay    = 0.94f;
    static constexpr float   k_bin_decay    = 0.94f;
    static constexpr float   k_slot_decay   = 0.95f;
    static constexpr float   k_seq_decay    = 0.94f;
    static constexpr float   k_bin_prior_w  = 2.0f;
    static constexpr float   k_slot_prior_w = 6.0f;
    static constexpr float   k_switch_ms    = 3.5f;  // Legacy 1-slot CDM replay miss cost (when GGML_AGX_CDM_CACHE_M8=0)
    static constexpr float   k_hyst_ratio   = 1.06f; // Legacy hysteresis ratio (when GGML_AGX_CDM_CACHE_M8=0)

    static uint32_t w46_dspark_mask() {
        static const uint32_t mask = []() -> uint32_t {
            const char * v = std::getenv("GGML_AGX_W46_DSPARK");
            if (!v || !v[0]) {
                return 0x3u; // Bit 0: Wave 46 Planner v3, Bit 1: agx-moe s6_m48_dedup
            }
            return (uint32_t) std::strtoul(v, nullptr, 0);
        }();
        return mask;
    }

    // Wave 55 DSpark Acceptance Yield & Planner bitmask (0x00 = exact 476147701 behavior):
    //   Bit 0 (0x01): Unbiased decayed-prior seq_p_hat() (fixes permanent +3.25/+5.0 downward bias)
    //   Bit 1 (0x02): 3-tier silicon-calibrated sticky regime {3, 5, 7} (removes p_hat>=0.85 ceiling)
    //   Bit 2 (0x04): Bypass recovery grace + confirmation guard (stops Code 1k false k=0 lock-in)
    //   Bit 3 (0x08): Proportional context-length latency scaling for unvisited widths (fixes 16k/32k round_ms[0]/7)
    static uint32_t w55_dspark_mask() {
        static const uint32_t mask = []() -> uint32_t {
            const char * v = std::getenv("GGML_AGX_W55_DSPARK");
            if (!v || !v[0]) {
                return 0x0Fu;
            }
            return (uint32_t) std::strtoul(v, nullptr, 0);
        }();
        return mask;
    }

    static bool w55_unbiased_p_hat()   { return (w55_dspark_mask() & 0x01u) != 0u; }
    static bool w55_multi_width()      { return (w55_dspark_mask() & 0x02u) != 0u; }
    static bool w55_bypass_guard()     { return (w55_dspark_mask() & 0x04u) != 0u; }
    static bool w55_prop_lat_scale()   { return (w55_dspark_mask() & 0x08u) != 0u; }

    // Wave 61: Silicon-calibrated priors + empirical survival curve (eliminates Jensen bias on bursty code)
    // + 3-tier {3,5,7} regime selector with faster warmup & direct 3->7 jump (default ON; set 0 for W55 baseline).
    static bool w61_planner_enabled() {
        static const bool enabled = []() {
            const char * v = std::getenv("GGML_AGX_W61_PLANNER");
            if (!v || !v[0]) {
                return true;
            }
            return std::atoi(v) != 0;
        }();
        return enabled;
    }

    // Wave 62: Surgical fixes on top of W61 planner (default ON when W61_PLANNER=1; set 0 for exact W61 A/B):
    //   1. Additive context-length latency shift for delta > 0 (j >= 1) + round_ms[0] >= priors[0] floor
    //      (prevents 32k round_ms[7] inflation and 1k round_ms[0] underflow).
    //   2. Sustained-low bypass gate (n_rounds >= 8 fast / >= 12 std, p_hat < 0.36) + n_acc >= 1 probe grace
    //      (stops novel_4096 & code_16384 hard-opening false k=0 lock-in while unseen_prose_1 still bypasses).
    static bool w62_planner_enabled() {
        static const bool enabled = []() {
            const char * v = std::getenv("GGML_AGX_W62_PLANNER");
            if (!v || !v[0]) {
                return true;
            }
            return std::atoi(v) != 0;
        }();
        return enabled;
    }

    static bool planner_v3_enabled() {
        return (w46_dspark_mask() & 0x1u) != 0u;
    }

    static bool cdm_cache_m8_enabled() {
        static const bool enabled = []() {
            const char * v = std::getenv("GGML_AGX_CDM_CACHE_M8");
            if (v && v[0] == '0') {
                return false;
            }
            return planner_v3_enabled();
        }();
        return enabled;
    }

    // Non-uniform confidence bin upper edges (finer resolution in [0.60, 1.0])
    static constexpr float k_bin_edges[N_BINS] = {
        0.25f, 0.45f, 0.60f, 0.72f, 0.82f, 0.90f, 0.96f, 1.01f
    };

    // Initial round latency prior (ms) for k = 0..7 (trunk verify M = 1..8),
    // seeded from Wave 40 Phase 0 wall-clock measurements (d1k, oQ4e-match, F16 KV).
    // Online EMA adapts this automatically to context length (1k..32k) and hardware.
    static constexpr float k_default_round_ms[8] = {
        15.50f, 19.67f, 23.34f, 25.76f, 32.83f, 36.59f, 37.25f, 39.55f
    };

    // Wave 46 recalibrated priors (d1k, oQ4e-match, F16 KV, with s6_m48_dedup):
    // round_ms[0] = true no-draft Plain M=1 wall-clock (12.4 ms);
    // round_ms[1..7] = DSpark draft (~2.5 ms) + target verify M=2..8.
    static constexpr float k_v3_round_ms[8] = {
        12.40f, 18.50f, 22.00f, 23.90f, 27.50f, 29.80f, 31.80f, 33.80f
    };

    // Wave 55 silicon-calibrated priors (Wave 53 476147701 Suite A 1k F16 KV truth):
    // M=1: 12.14, M=2: 19.51, M=4: 24.07, M=8: 33.97 (interpolated M=3,5,6,7).
    static constexpr float k_v55_round_ms[8] = {
        12.14f, 19.51f, 21.80f, 24.07f, 26.55f, 29.00f, 31.50f, 33.97f
    };

    // Wave 61 silicon-calibrated priors (48403d708 F16 KV short-ctx truth: M=1 ~12.85, M=4 ~24.0, M=8 ~32.0):
    static constexpr float k_v61_round_ms[8] = {
        12.85f, 19.20f, 21.60f, 24.00f, 26.00f, 28.00f, 30.00f, 32.00f
    };

    static const float * active_priors() {
        if (!planner_v3_enabled()) {
            return k_default_round_ms;
        }
        if (w61_planner_enabled()) {
            return k_v61_round_ms;
        }
        return w55_multi_width() ? k_v55_round_ms : k_v3_round_ms;
    }

    // Calibration state
    float cal_acc          = 0.0f;
    float cal_pred         = 0.0f;
    float bin_acc[N_BINS]  = {};
    float bin_tot[N_BINS]  = {};
    float slot_acc[K_MAX]  = {};
    float slot_pred[K_MAX] = {};

    // Sequence-level geometric acceptance rate estimator
    float seq_ema_acc    = 0.0f;
    float seq_ema_trials = 0.0f;

    // Wave 61: per-position empirical survival EMA P(n_acc >= i+1) for non-parametric E[tokens(k)]
    float surv_ema[K_MAX]     = {};
    float surv_obs_ema[K_MAX] = {};

    // Latency model state: steady-state CDM-replay-hit round wall-time (ms)
    float    round_ms[K_MAX + 1]  = {};
    uint32_t obs_count[K_MAX + 1] = {};

    // Last drafted round state (for calibration + latency update in accept())
    int64_t  last_draft_start_us = 0;
    int32_t  last_k              = 0;
    int32_t  prev_executed_k     = -1;
    bool     last_single_seq     = false;
    float    last_conf[K_MAX]    = {};

    // Sticky regime width (also drives agx_set_dspark_active_drafts Markov early-stop cap)
    int32_t  active_k           = 3;
    int32_t  steady_rounds      = 0;
    uint32_t n_rounds           = 0;
    uint32_t warmed_k_mask      = 0u;
    bool     probed_high        = false;
    int32_t  probe_rem          = 0;

    // Wave 46 Planner v3: true k=0 Plain M=1 bypass + online draft latency tracking
    float    draft_ms_ema       = 2.50f;
    int32_t  bypass_rem         = 0;
    int32_t  bypass_len         = 8;
    int32_t  bypass_grace       = 0;
    bool     last_was_bypass    = false;
    bool     probe_after_bypass = false;
    int64_t  last_bypass_us     = 0;
    uint32_t bypass_streak      = 0;

    // Diagnostic stats (for SPC_DBG / LLAMA_DSPARK_PLANNER_DEBUG)
    uint32_t k_hist[K_MAX + 1] = {};
    uint32_t n_switches        = 0;

    void reset(int32_t n_max_cfg) {
        cal_acc        = 0.0f;
        cal_pred       = 0.0f;
        if (w55_unbiased_p_hat()) {
            // Decayed prior: starts at 1.30 / 2.0 = 0.65 and decays naturally to zero bias
            seq_ema_acc    = 1.30f;
            seq_ema_trials = 2.00f;
        } else {
            seq_ema_acc    = 0.0f;
            seq_ema_trials = 0.0f;
        }
        std::memset(bin_acc,      0, sizeof(bin_acc));
        std::memset(bin_tot,      0, sizeof(bin_tot));
        std::memset(slot_acc,     0, sizeof(slot_acc));
        std::memset(slot_pred,    0, sizeof(slot_pred));
        std::memset(surv_ema,     0, sizeof(surv_ema));
        std::memset(surv_obs_ema, 0, sizeof(surv_obs_ema));
        std::memset(obs_count,    0, sizeof(obs_count));
        std::memset(last_conf,    0, sizeof(last_conf));
        std::memset(k_hist,       0, sizeof(k_hist));

        const float * priors = active_priors();
        for (int32_t k = 0; k <= K_MAX; ++k) {
            if (k < 8) {
                round_ms[k] = priors[k];
            } else {
                round_ms[k] = priors[7] + 2.0f * (float) (k - 7);
            }
        }

        last_draft_start_us = 0;
        last_k              = 0;
        prev_executed_k     = -1;
        last_single_seq     = false;
        // Start at min(3, n_max_cfg) so prose pays zero M=8 warmup or CDM replay misses
        active_k            = std::clamp<int32_t>(std::min<int32_t>(3, n_max_cfg), 1, K_MAX);
        steady_rounds       = 0;
        n_rounds            = 0;
        warmed_k_mask       = 0u;
        probed_high         = false;
        probe_rem           = 0;
        draft_ms_ema        = 2.50f;
        bypass_rem          = 0;
        bypass_len          = 8;
        bypass_grace        = 0;
        last_was_bypass     = false;
        probe_after_bypass  = false;
        last_bypass_us      = 0;
        bypass_streak       = 0;
        n_switches          = 0;
    }

    // Wave 46 Planner v3: called at entry of draft() before building ctx_dft batch.
    // Returns true if this sequence should bypass DSpark completely (k=0, Plain M=1 verify,
    // skipping llama_process(ctx_dft)). Also updates true round_ms[0] from consecutive bypass rounds.
    bool on_draft_entry(int64_t t_now_us, bool single_seq, int32_t n_min) {
        if (!planner_v3_enabled()) {
            return false;
        }
        if (last_was_bypass && single_seq && bypass_streak >= 1u && last_bypass_us > 0 && t_now_us > last_bypass_us) {
            const float obs_ms = (float) (t_now_us - last_bypass_us) * 1e-3f;
            if (obs_ms >= 3.0f && obs_ms <= 200.0f && (obs_count[0] == 0 || obs_ms <= 3.0f * round_ms[0])) {
                const float alpha = (obs_count[0] == 0) ? 0.70f : ((obs_count[0] < 3) ? 0.35f : 0.15f);
                round_ms[0] += alpha * (obs_ms - round_ms[0]);
                obs_count[0]++;
                if (round_ms[0] > round_ms[1] - 0.5f) {
                    round_ms[0] = std::max(1.0f, round_ms[1] - 0.5f);
                }
            }
        }
        if (bypass_rem > 0 && n_min <= 0) {
            bypass_rem--;
            last_was_bypass = true;
            last_bypass_us  = t_now_us;
            bypass_streak++;
            last_k          = 0;
            k_hist[0]++;
            return true;
        }
        last_was_bypass = false;
        last_bypass_us  = 0;
        bypass_streak   = 0;
        return false;
    }

    void observe_draft_ms(float d_ms) {
        if (d_ms >= 0.2f && d_ms <= 50.0f) {
            draft_ms_ema = 0.85f * draft_ms_ema + 0.15f * d_ms;
        }
    }

    static int32_t bin_of(float c) {
        for (int32_t b = 0; b < N_BINS - 1; ++b) {
            if (c < k_bin_edges[b]) {
                return b;
            }
        }
        return N_BINS - 1;
    }

    float seq_p_hat() const {
        if (w55_unbiased_p_hat()) {
            return std::clamp(seq_ema_acc / std::max(seq_ema_trials, 1e-3f), 0.15f, 0.98f);
        }
        return std::clamp((seq_ema_acc + 3.25f) / (seq_ema_trials + 5.0f), 0.15f, 0.98f);
    }

    float predict_bin_prob(float c) const {
        const float c_clamped = std::clamp(c, 0.01f, 0.995f);
        // Sequence-level calibration multiplier (shrinks toward 0.90 prior on round 0)
        const float r_seq   = std::clamp((cal_acc + 1.35f) / (cal_pred + 1.50f), 0.25f, 1.15f);
        const float prior_p = std::clamp(c_clamped * r_seq, 0.02f, 0.99f);
        const int32_t b     = bin_of(c_clamped);
        return (bin_acc[b] + k_bin_prior_w * prior_p) / (bin_tot[b] + k_bin_prior_w);
    }

    float predict_prob(int32_t slot, float c) const {
        const float p_bin  = predict_bin_prob(c);
        const int32_t s    = std::clamp<int32_t>(slot, 0, K_MAX - 1);
        const float r_slot = std::clamp((slot_acc[s] + k_slot_prior_w) / (slot_pred[s] + k_slot_prior_w), 0.55f, 1.15f);
        const float p_slot = std::clamp(p_bin * r_slot, 0.01f, 0.995f);
        return std::clamp(0.75f * p_slot + 0.25f * seq_p_hat(), 0.02f, 0.995f);
    }

    static double expected_tokens_regime(int32_t k, float p_hat) {
        double surv    = 1.0;
        double exp_tok = 1.0;
        for (int32_t j = 0; j < k; ++j) {
            surv    *= (double) p_hat;
            exp_tok += surv;
        }
        return exp_tok;
    }

    // Wave 61: Non-parametric empirical survival curve for observed slots [0..obs_max]
    // plus conditional tail continuation p_tail for wider unobserved slots (eliminates
    // Jensen's inequality underestimation on bursty code/repetitive text).
    double expected_tokens_w61(int32_t k, float p_hat) const {
        k = std::clamp<int32_t>(k, 0, K_MAX);
        if (k == 0) {
            return 1.0;
        }
        int32_t last_obs = -1;
        for (int32_t j = 0; j < K_MAX; ++j) {
            if (surv_obs_ema[j] >= 1.5f) {
                last_obs = j;
            } else {
                break;
            }
        }
        if (last_obs < 1) {
            return expected_tokens_regime(k, p_hat);
        }
        const float s_last = std::clamp(surv_ema[last_obs] / surv_obs_ema[last_obs], 0.0f, 0.99f);
        const float s_prev = std::clamp(surv_ema[last_obs - 1] / surv_obs_ema[last_obs - 1], 0.0f, 0.99f);
        const float p_cond = (s_prev > 0.08f) ? std::clamp(s_last / s_prev, 0.15f, 0.92f) : p_hat;
        const float p_tail = 0.65f * p_cond + 0.35f * p_hat;

        double exp_tok = 1.0;
        double surv    = 1.0;
        for (int32_t j = 0; j < k; ++j) {
            if (j <= last_obs) {
                surv = (double) std::clamp(surv_ema[j] / surv_obs_ema[j], 0.0f, 0.99f);
            } else {
                surv *= (double) p_tail;
            }
            exp_tok += surv;
        }
        return exp_tok;
    }

    int32_t select_width(const float * raw_conf, int32_t n_avail, int32_t n_min) const {
        n_avail = std::clamp<int32_t>(n_avail, 0, K_MAX);
        if (n_avail == 0) {
            return 0;
        }
        // During a high-width latency probe, keep full width for a clean steady-state sample
        if (probe_rem > 0) {
            return n_avail;
        }

        const bool m8_cache = cdm_cache_m8_enabled();
        const bool v3       = planner_v3_enabled();
        if (v3) {
            // Wave 46 v3.1: llama_decode pays ~4-5 ms CPU graph-rebuild/alloc whenever M changes!
            // Keep steady-state regimes (sw=0) for active_k <= 3, and only trim wide regimes
            // when a single-round drop beats the real 2 * 4.5 ms switch cost.
            if (active_k <= 3) {
                return n_avail;
            }
            const int32_t k_lo = std::max<int32_t>(n_min, std::min<int32_t>(3, n_avail));
            double  best_tps = -1.0;
            int32_t best_k   = n_avail;
            double  surv     = 1.0;
            double  exp_tok  = 1.0;
            for (int32_t k = 1; k <= n_avail; ++k) {
                const float p_i = predict_prob(k - 1, raw_conf[k - 1]);
                surv    *= (double) p_i;
                exp_tok += surv;
                if (k < k_lo) {
                    continue;
                }
                const float sw_pen = (k != n_avail) ? 9.0f : 0.0f;
                const double tps   = exp_tok / (double) std::max(round_ms[k] + sw_pen, 0.5f);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k   = k;
                }
            }
            return best_k;
        }
        if (!m8_cache && active_k <= 3) {
            // Legacy 1-slot CDM mode: avoid replay thrashing in narrow regimes
            return n_avail;
        }

        const int32_t k_lo = std::max<int32_t>(n_min, std::min<int32_t>(3, n_avail));

        double  best_tps = -1.0;
        int32_t best_k   = n_avail;

        double surv    = 1.0;
        double exp_tok = 1.0;
        for (int32_t k = 1; k <= n_avail; ++k) {
            const float p_i = predict_prob(k - 1, raw_conf[k - 1]);
            surv    *= (double) p_i;
            exp_tok += surv;
            if (k < k_lo) {
                continue;
            }
            float sw_pen = 0.0f;
            if (!m8_cache) {
                sw_pen = (k != n_avail) ? (2.0f * k_switch_ms) : 0.0f;
            } else if (k != n_avail && k < 32 && (warmed_k_mask & (1u << k)) == 0u) {
                // Amortized one-time cold-slot warmup guard (0.0 ms once warmed!)
                sw_pen = 0.35f;
            }
            const double tps = exp_tok / (double) std::max(round_ms[k] + sw_pen, 0.5f);
            if (tps > best_tps) {
                best_tps = tps;
                best_k   = k;
            }
        }

        return best_k;
    }

    void record_draft(int32_t k_chosen, const float * raw_conf, int64_t t_start_us, bool single_seq) {
        last_k              = std::clamp<int32_t>(k_chosen, 0, K_MAX);
        last_draft_start_us = t_start_us;
        last_single_seq     = single_seq;
        for (int32_t i = 0; i < last_k; ++i) {
            last_conf[i] = std::clamp(raw_conf[i], 0.01f, 0.995f);
        }
        k_hist[last_k]++;
    }

    void observe_accept(int32_t n_accepted, int64_t t_now_us, int32_t n_max_cfg, int32_t n_min_cfg = 0) {
        const int32_t k          = last_k;
        const int64_t t_start    = last_draft_start_us;
        const bool    single_seq = last_single_seq;
        last_k              = 0;
        last_draft_start_us = 0;
        last_single_seq     = false;

        if (k <= 0 || k > K_MAX) {
            return;
        }

        const bool is_switch = (prev_executed_k > 0 && k != prev_executed_k);
        if (is_switch) {
            n_switches++;
            steady_rounds = 0;
        } else {
            steady_rounds++;
        }
        prev_executed_k = k;
        n_rounds++;

        // 1. Update confidence calibration + sequence-level geometric acceptance rate
        const int32_t n_acc    = std::clamp<int32_t>(n_accepted, 0, k);
        const int32_t n_tested = std::min<int32_t>(n_acc + 1, k);
        seq_ema_acc    = k_seq_decay * seq_ema_acc    + (float) n_acc;
        seq_ema_trials = k_seq_decay * seq_ema_trials + (float) n_tested;

        for (int32_t i = 0; i < k; ++i) {
            surv_ema[i]     = k_seq_decay * surv_ema[i]     + ((i < n_acc) ? 1.0f : 0.0f);
            surv_obs_ema[i] = k_seq_decay * surv_obs_ema[i] + 1.0f;
        }

        for (int32_t i = 0; i < n_tested; ++i) {
            const float c       = std::clamp(last_conf[i], 0.01f, 0.995f);
            const float outcome = (i < n_acc) ? 1.0f : 0.0f;
            const float p_bin   = predict_bin_prob(c);
            const int32_t b     = bin_of(c);

            cal_acc      = k_cal_decay  * cal_acc      + outcome;
            cal_pred     = k_cal_decay  * cal_pred     + c;
            bin_acc[b]   = k_bin_decay  * bin_acc[b]   + outcome;
            bin_tot[b]   = k_bin_decay  * bin_tot[b]   + 1.0f;
            slot_acc[i]  = k_slot_decay * slot_acc[i]  + outcome;
            slot_pred[i] = k_slot_decay * slot_pred[i] + p_bin;
        }

        const bool m8_cache  = cdm_cache_m8_enabled();
        const bool is_cold_k = (k < 32) && ((warmed_k_mask & (1u << k)) == 0u);
        if (k < 32) {
            warmed_k_mask |= (1u << k);
        }

        // 2. Update steady-state round latency model:
        //    Skip switch rounds AND cold-k warmup rounds (round 0 pays ~16ms cold CDM encode;
        //    M switches pay ~4-5ms host graph rebuild) so round_ms[k] tracks true steady-state!
        static const uint32_t w49_host_mask = []() -> uint32_t {
            const char * e = std::getenv("GGML_AGX_W49_HOST");
            if (!e || !*e) return 0x0Du;
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }();
        const bool w49_lat_fix = (w49_host_mask & 0x04u) != 0u;
        const bool skip_lat_sample = w49_lat_fix
            ? (is_switch || is_cold_k)
            : (planner_v3_enabled() ? is_switch : (m8_cache ? is_cold_k : is_switch));
        const float * priors = active_priors();
        auto prior_val = [&](int32_t j) -> float {
            return (j < 8) ? priors[j] : (priors[7] + 2.0f * (float) (j - 7));
        };
        auto prior_floor = [&](int32_t j) -> float {
            if (!w49_lat_fix) return 1.0f;
            return std::max(1.0f, 0.65f * prior_val(j));
        };
        if (single_seq && !skip_lat_sample && t_start > 0 && t_now_us > t_start) {
            const float obs_ms = (float) (t_now_us - t_start) * 1e-3f;
            const float cur_ms = round_ms[k];
            if (obs_ms >= 1.0f && obs_ms <= 500.0f && (obs_count[k] == 0 || obs_ms <= 3.0f * cur_ms)) {
                const float alpha = (obs_count[k] == 0) ? (w49_lat_fix ? 0.55f : 0.85f) : ((obs_count[k] < 3) ? 0.35f : 0.15f);
                const float delta = obs_ms - cur_ms;
                round_ms[k] = std::max(prior_floor(k), round_ms[k] + alpha * delta);
                obs_count[k]++;

                // Coupled shift for unvisited widths:
                //   - W62: for long-context positive delta > 0, use additive KV scaling (ratio=1.0 for j>=1,
                //     0.75 for j==0) so 8k/16k/32k don't inflate round_ms[7] or under-shift round_ms[0];
                //     for delta <= 0 (1k fast path), keep proportional scaling and never push unvisited
                //     round_ms[0] below its 1k silicon prior floor.
                //   - W55 bit 3: legacy proportional scaling.
                const bool  w62_lat = w61_planner_enabled() && w62_planner_enabled();
                const float pk = std::max(prior_val(k), 1.0f);
                for (int32_t j = 0; j <= K_MAX; ++j) {
                    if (j == k) {
                        continue;
                    }
                    if (w62_lat && delta > 0.0f) {
                        const float ratio   = (j == 0) ? 0.75f : 1.00f;
                        const float c_alpha = (obs_count[j] == 0) ? std::min(alpha, 0.55f) : 0.02f;
                        round_ms[j] = std::max(prior_floor(j), round_ms[j] + c_alpha * delta * ratio);
                    } else if (w55_prop_lat_scale()) {
                        const float ratio   = std::clamp(prior_val(j) / pk, 0.45f, 1.65f);
                        const float c_alpha = (obs_count[j] == 0) ? std::min(alpha, 0.55f) : 0.02f;
                        const float floor_j = (w62_lat && j == 0 && obs_count[0] == 0) ? prior_val(0) : prior_floor(j);
                        round_ms[j] = std::max(floor_j, round_ms[j] + c_alpha * delta * ratio);
                    } else {
                        const float dist    = (float) std::abs(j - k);
                        const float c_alpha = (obs_count[j] == 0) ? (std::min(alpha, 0.35f) / (1.0f + 0.50f * dist)) : 0.02f;
                        round_ms[j] = std::max(prior_floor(j), round_ms[j] + c_alpha * delta);
                    }
                }

                // Enforce strict monotonicity round_ms[j] <= round_ms[j+1] - 0.05f around k
                for (int32_t j = k - 1; j >= 0; --j) {
                    if (round_ms[j] > round_ms[j + 1] - 0.05f) {
                        round_ms[j] = std::max(prior_floor(j), round_ms[j + 1] - 0.05f);
                    }
                }
                for (int32_t j = k + 1; j <= K_MAX; ++j) {
                    if (round_ms[j] < round_ms[j - 1] + 0.05f) {
                        round_ms[j] = round_ms[j - 1] + 0.05f;
                    }
                }
            }
        }

        // 3. Regime update (drives agx_set_dspark_active_drafts Markov early-stop cap + k=0 bypass)
        const int32_t cap_max      = std::clamp<int32_t>(n_max_cfg, 1, K_MAX);
        const float   p_hat        = seq_p_hat();
        const bool    v3           = planner_v3_enabled();

        if (v3) {
            const bool    w61   = w61_planner_enabled();
            const bool    w62   = w61 && w62_planner_enabled();
            const int32_t k_mid = std::min<int32_t>(3, cap_max);
            const double  tps_0 = 1.0 / (double) std::max(round_ms[0], 0.5f);
            auto exp_tok_fn = [&](int32_t kc) -> double {
                return w61 ? expected_tokens_w61(kc, p_hat) : expected_tokens_regime(kc, p_hat);
            };
            double best_draft_tps = -1.0;
            for (int32_t kc = k_mid; kc <= cap_max; ++kc) {
                const double tps = exp_tok_fn(kc) / (double) std::max(round_ms[kc], 0.5f);
                if (tps > best_draft_tps) {
                    best_draft_tps = tps;
                }
            }
            // True k=0 Plain M=1 bypass:
            //   - W55 Bit 2 (w55_bypass_guard): adds recovery grace window (4 rounds on n_acc>=2,
            //     1 confirmation round on n_acc==1) so short hard prefixes on Code 1k/16k never
            //     lock into exponential bypass while true prose (unseen_prose_1) still hits bypass.
            //   - W62: gates k=0 bypass to genuinely dead speculation (n_rounds>=12, p_hat<0.20, 1.10x margin)
            //     and grants 2-round probe grace on any n_acc>=1, because Wave 61/62 M=4 (k=3) beats Plain M=1
            //     down to ~30% acceptance once round-trip M-switch cost is included (recovers novel_1024,
            //     novel_4096, unseen_prose_1, and code_16384 from false k=0 bypass lock-in).
            if (w55_bypass_guard()) {
                const bool from_probe = probe_after_bypass;
                probe_after_bypass = false;
                if (from_probe && (n_acc >= 2 || n_acc >= active_k)) {
                    bypass_grace = 4;
                    bypass_len   = 10;
                } else if (from_probe && n_acc == 1 && (w62 || p_hat >= 0.35f)) {
                    bypass_grace = w62 ? 2 : 1;
                    bypass_len   = std::min<int32_t>(bypass_len, 12);
                } else if (bypass_grace > 0) {
                    bypass_grace--;
                }
                const bool   fast_prose_byp = w62 ? (n_rounds >= 12u && p_hat < 0.20f) : (n_rounds >= 5u && p_hat < 0.28f);
                const bool   std_prose_byp  = w62 ? false : (n_rounds >= 8u && p_hat < 0.44f);
                const double byp_margin     = w62 ? 1.10 : 1.04;
                if (bypass_grace == 0 && n_min_cfg <= 0 && (fast_prose_byp || std_prose_byp) && tps_0 > best_draft_tps * byp_margin) {
                    bypass_rem         = fast_prose_byp ? std::max<int32_t>(bypass_len, 16) : std::max<int32_t>(bypass_len, 10);
                    if ((w49_host_mask & 0x08u) != 0u) {
                        bypass_len     = std::min<int32_t>(bypass_rem * 2, fast_prose_byp ? 64 : 32);
                    } else {
                        bypass_len     = std::min<int32_t>(bypass_rem + 4, fast_prose_byp ? 24 : 18);
                    }
                    probe_after_bypass = true;
                    active_k           = k_mid;
                    steady_rounds      = 0;
                    return;
                }
                if (bypass_grace == 0) {
                    bypass_len = 10;
                }
            } else {
                const bool probe_recovered = probe_after_bypass && (n_acc >= 2);
                const bool fast_prose_byp  = (n_rounds >= 4u && p_hat < 0.35f);
                const bool std_prose_byp   = (n_rounds >= 8u && p_hat < 0.44f);
                if (!probe_recovered && n_min_cfg <= 0 && (fast_prose_byp || std_prose_byp) && tps_0 > best_draft_tps * 1.04) {
                    bypass_rem         = fast_prose_byp ? std::max<int32_t>(bypass_len, 16) : bypass_len;
                    if ((w49_host_mask & 0x08u) != 0u) {
                        bypass_len     = std::min<int32_t>(bypass_rem * 2, fast_prose_byp ? 64 : 32);
                    } else {
                        bypass_len     = std::min<int32_t>(bypass_rem + 4, fast_prose_byp ? 24 : 18);
                    }
                    probe_after_bypass = true;
                    active_k           = k_mid;
                    steady_rounds      = 0;
                    return;
                }
                bypass_len         = 10;
                probe_after_bypass = false;
            }

            if (w61) {
                // Wave 61: 3-tier silicon-calibrated sticky regime selector {k_mid=3, k_wide=5, cap_max=7}
                // using non-parametric empirical survival + conditional tail extrapolation.
                if (probe_rem > 0) {
                    probe_rem--;
                    if (probe_rem > 0) {
                        return;
                    }
                } else if (n_rounds < 4u || steady_rounds < ((active_k > k_mid) ? 2 : 3)) {
                    return;
                }

                const int32_t k_wide = std::min<int32_t>(5, cap_max);
                const int32_t cands[3] = { k_mid, k_wide, cap_max };
                const double  tps_cur  = exp_tok_fn(active_k) / (double) std::max(round_ms[active_k], 0.5f);
                double        best_tps = tps_cur;
                int32_t       best_k   = active_k;
                for (int32_t ci = 0; ci < 3; ++ci) {
                    const int32_t kc = cands[ci];
                    if (kc == active_k) {
                        continue;
                    }
                    const double tps_c = exp_tok_fn(kc) / (double) std::max(round_ms[kc], 0.5f);
                    if (kc > active_k && active_k > k_mid && steady_rounds < 4) {
                        continue; // Avoid double-promoting k=5 -> k=7 immediately after entering k=5
                    }
                    const double hyst  = (kc < active_k) ? 1.02 : 1.03;
                    if (tps_c > tps_cur * hyst && tps_c > best_tps) {
                        best_tps = tps_c;
                        best_k   = kc;
                    }
                }
                if (best_k != active_k) {
                    active_k      = best_k;
                    steady_rounds = 0;
                    if (best_k > k_mid && obs_count[best_k] == 0) {
                        probe_rem = 2;
                    }
                }
                return;
            }

            if (w55_multi_width()) {
                // Wave 55 Bit 1: 3-tier silicon-calibrated sticky regime selector {k_mid=3, k_wide=5, cap_max=7}.
                // Require n_rounds >= 6 and >= 6% throughput win to promote (amortizes ~20ms cold-M switch cost).
                if (probe_rem > 0) {
                    probe_rem--;
                    if (probe_rem > 0) {
                        return;
                    }
                } else if (n_rounds < 6u || steady_rounds < ((active_k > k_mid) ? 2 : 4)) {
                    return;
                }

                const int32_t k_wide = std::min<int32_t>(5, cap_max);
                const int32_t cands[3] = { k_mid, k_wide, cap_max };
                const double  tps_cur  = expected_tokens_regime(active_k, p_hat) / (double) std::max(round_ms[active_k], 0.5f);
                double        best_tps = tps_cur;
                int32_t       best_k   = active_k;
                for (int32_t ci = 0; ci < 3; ++ci) {
                    const int32_t kc = cands[ci];
                    if (kc == active_k) {
                        continue;
                    }
                    const double tps_c = expected_tokens_regime(kc, p_hat) / (double) std::max(round_ms[kc], 0.5f);
                    if (kc > active_k && active_k > k_mid && steady_rounds < 6) {
                        continue; // Avoid double-promoting k=3 -> k=5 -> k=7 within a few rounds
                    }
                    const double hyst  = (kc < active_k) ? 1.02 : 1.06;
                    if (tps_c > tps_cur * hyst && tps_c > best_tps) {
                        best_tps = tps_c;
                        best_k   = kc;
                    }
                }
                if (best_k != active_k) {
                    active_k      = best_k;
                    steady_rounds = 0;
                    if (best_k > k_mid && obs_count[best_k] == 0) {
                        probe_rem = 2;
                    }
                }
                return;
            }

            // Legacy Wave 46 sticky 2-regime selector (k_mid=3 vs cap_max=7):
            if (probe_rem > 0) {
                probe_rem--;
                if (probe_rem > 0) {
                    return;
                }
            } else if (!probed_high && cap_max > active_k && n_rounds >= 6u && p_hat >= 0.85f) {
                const float  opt_ms  = round_ms[active_k] + 2.2f * (float) (cap_max - active_k);
                const double tps_cur = expected_tokens_regime(active_k, p_hat) / (double) std::max(round_ms[active_k], 0.5f);
                const double tps_opt = expected_tokens_regime(cap_max,  p_hat) / (double) std::max(opt_ms, 0.5f);
                if (tps_opt > tps_cur * 1.04) {
                    probed_high = true;
                    active_k    = cap_max;
                    probe_rem   = 2;
                    return;
                }
            } else if (steady_rounds < ((active_k > k_mid) ? 2 : 4)) {
                return;
            }

            const double tps_cur = expected_tokens_regime(active_k, p_hat) / (double) std::max(round_ms[active_k], 0.5f);
            const int32_t alt_k  = (active_k == k_mid) ? cap_max : k_mid;
            if (alt_k != active_k) {
                const double tps_alt = expected_tokens_regime(alt_k, p_hat) / (double) std::max(round_ms[alt_k], 0.5f);
                const double hyst    = (alt_k < active_k) ? 1.02 : 1.05;
                if (tps_alt > tps_cur * hyst && (alt_k < active_k || p_hat >= 0.85f)) {
                    active_k      = alt_k;
                    steady_rounds = 0;
                }
            }
            return;
        }

        const float   hyst_ratio   = m8_cache ? 1.03f : k_hyst_ratio;
        const int32_t cooldown_rnd = m8_cache ? 2 : 6;
        const uint32_t probe_min_r = m8_cache ? 3u : 6u;
        const float   probe_min_p  = m8_cache ? 0.78f : 0.82f;
        // Only allow stepping down below 3 when acceptance is genuinely low (< 0.45)
        const int32_t k_lo         = std::min<int32_t>(cap_max, (p_hat < 0.45f) ? 2 : 3);

        if (probe_rem > 0) {
            probe_rem--;
            if (probe_rem > 0) {
                return; // complete 2-round probe (1 cold fill + 1 steady-state sample) before re-evaluating
            }
        } else if (!probed_high && cap_max > active_k && n_rounds >= probe_min_r && p_hat >= probe_min_p) {
            // Only probe cap_max if it could plausibly beat active_k under an optimistic fast-M8 slope
            const float  opt_ms  = round_ms[active_k] + 1.5f * (float) (cap_max - active_k);
            const double tps_cur = expected_tokens_regime(active_k, p_hat) / (double) std::max(round_ms[active_k], 0.5f);
            const double tps_opt = expected_tokens_regime(cap_max,  p_hat) / (double) std::max(opt_ms, 0.5f);
            if (tps_opt > tps_cur * (double) hyst_ratio) {
                probed_high = true;
                active_k    = cap_max;
                probe_rem   = 2;
                return;
            }
        } else if (steady_rounds < cooldown_rnd) {
            return;
        }

        const double tps_cur = expected_tokens_regime(active_k, p_hat) / (double) std::max(round_ms[active_k], 0.5f);
        double  best_tps = tps_cur;
        int32_t best_k   = active_k;
        for (int32_t kc = k_lo; kc <= cap_max; ++kc) {
            const double tps = expected_tokens_regime(kc, p_hat) / (double) std::max(round_ms[kc], 0.5f);
            if (tps > best_tps) {
                best_tps = tps;
                best_k   = kc;
            }
        }
        if (best_k != active_k && best_tps > tps_cur * (double) hyst_ratio) {
            active_k      = best_k;
            steady_rounds = 0;
        }
    }

    // Effective drafter Markov cap for the upcoming round
    int32_t get_draft_cap(int32_t n_max_cfg) const {
        return std::clamp<int32_t>(active_k, 1, std::clamp<int32_t>(n_max_cfg, 1, K_MAX));
    }

    static float candidate_top1_prob(const llama_token_data_array * cur_p) {
        if (!cur_p || cur_p->size == 0) {
            return 0.5f;
        }
        const float p = cur_p->data[0].p;
        if (p > 0.0f && p <= 1.0f) {
            return p;
        }
        // fallback: softmax over available candidate logits
        float max_l = cur_p->data[0].logit;
        for (size_t k = 1; k < cur_p->size; ++k) {
            max_l = std::max(max_l, cur_p->data[k].logit);
        }
        double sum = 0.0;
        for (size_t k = 0; k < cur_p->size; ++k) {
            sum += std::exp((double) (cur_p->data[k].logit - max_l));
        }
        return sum > 0.0 ? (float) (std::exp((double) (cur_p->data[0].logit - max_l)) / sum) : 0.5f;
    }
};

// Wave 61: Zero-cost (< 5 us) CPU prompt/history copy proposer for DSpark.
// Indexes every committed 4-gram into a 4-way 8192-bucket L2-resident hash table.
// When the trailing N >= 5 tokens (or N >= 4 during an active copy streak) match an
// earlier span in the prompt or generated history, proposes up to n_max verbatim tokens
// directly and skips the ~3 ms DSpark GPU forward pass completely (100% lossless in greedy mode).
struct dspark_copy_proposer {
    static constexpr uint32_t TABLE_BITS = 13u;
    static constexpr uint32_t TABLE_SIZE = 1u << TABLE_BITS;
    static constexpr uint32_t TABLE_MASK = TABLE_SIZE - 1u;
    static constexpr uint32_t EMPTY_POS  = 0xFFFFFFFFu;
    static constexpr int32_t  WAYS       = 4;

    std::vector<llama_token>               history;
    std::vector<std::array<uint32_t, WAYS>> table;
    llama_tokens                           last_draft;

    bool     synced          = false;
    bool     cur_inserted    = false;
    bool     last_was_copy   = false;
    bool     in_copy_streak  = false;
    int32_t  copy_cooldown   = 0;
    float    copy_acc_ema    = 0.85f;
    float    copy_tr_ema     = 1.00f;

    uint32_t n_copy_rounds   = 0;
    uint32_t n_copy_drafted  = 0;
    uint32_t n_copy_accepted = 0;

    static inline uint32_t hash4(llama_token t0, llama_token t1, llama_token t2, llama_token t3) {
        uint64_t h = (uint64_t) (uint32_t) t0 * 0x9E3779B185EBCA87ull;
        h ^= (uint64_t) (uint32_t) t1 * 0xC2B2AE3D27D4EB4Full;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        h ^= (uint64_t) (uint32_t) t2 * 0x165667B19E3779F9ull;
        h = (h ^ (h >> 31)) * 0xD6E8FEB86659FD93ull;
        h ^= (uint64_t) (uint32_t) t3 * 0xA0761D6478BD642Full;
        return (uint32_t) ((h ^ (h >> 32)) & (uint64_t) TABLE_MASK);
    }

    inline void insert_pos(uint32_t end_pos) {
        if (end_pos < 3u || end_pos >= history.size()) {
            return;
        }
        const uint32_t b = hash4(history[end_pos - 3u], history[end_pos - 2u], history[end_pos - 1u], history[end_pos]);
        auto & slot = table[b];
        slot[3] = slot[2];
        slot[2] = slot[1];
        slot[1] = slot[0];
        slot[0] = end_pos;
    }

    void reset(const llama_tokens & prompt) {
        if (table.size() != TABLE_SIZE) {
            table.resize(TABLE_SIZE);
        }
        for (auto & slot : table) {
            slot.fill(EMPTY_POS);
        }
        history = prompt;
        const size_t n = history.size();
        for (size_t i = 3; i < n; ++i) {
            insert_pos((uint32_t) i);
        }
        last_draft.clear();
        synced          = true;
        cur_inserted    = true;
        last_was_copy   = false;
        in_copy_streak  = false;
        copy_cooldown   = 0;
        copy_acc_ema    = 0.85f;
        copy_tr_ema     = 1.00f;
        n_copy_rounds   = 0;
        n_copy_drafted  = 0;
        n_copy_accepted = 0;
    }

    void on_draft_begin(llama_pos pos0, llama_token id_last) {
        if (!synced || pos0 < 0) {
            synced = false;
            return;
        }
        const size_t p0 = (size_t) pos0;
        if (history.size() == p0) {
            history.push_back(id_last);
            cur_inserted = false;
        } else if (history.size() > p0) {
            // Checkpoint rollback/truncation: resync tail cleanly
            history.resize(p0);
            history.push_back(id_last);
            cur_inserted = false;
        } else {
            synced = false;
        }
    }

    void insert_cur() {
        if (synced && !cur_inserted && history.size() >= 4u) {
            insert_pos((uint32_t) (history.size() - 1u));
            cur_inserted = true;
        }
    }

    bool propose(int32_t n_max, const llama_vocab * vocab, llama_tokens & out) {
        if (!synced || n_max < 2 || history.size() < 9u) {
            insert_cur();
            return false;
        }
        const uint32_t cur = (uint32_t) (history.size() - 1u);
        const uint32_t b   = hash4(history[cur - 3u], history[cur - 2u], history[cur - 1u], history[cur]);
        const auto & slot  = table[b];

        const int32_t min_len  = in_copy_streak ? 5 : (copy_cooldown > 0 ? 10 : 8);
        int32_t       best_len = 0;
        uint32_t      best_pos = EMPTY_POS;

        for (int32_t w = 0; w < WAYS; ++w) {
            const uint32_t cand = slot[w];
            if (cand == EMPTY_POS || cand < 3u || cand + 2u > cur) {
                continue;
            }
            if (history[cand]      != history[cur]      ||
                history[cand - 1u] != history[cur - 1u] ||
                history[cand - 2u] != history[cur - 2u] ||
                history[cand - 3u] != history[cur - 3u]) {
                continue;
            }
            int32_t mlen = 4;
            const int32_t max_back = (int32_t) std::min<uint32_t>(16u, cand + 1u);
            while (mlen < max_back && history[cand - (uint32_t) mlen] == history[cur - (uint32_t) mlen]) {
                mlen++;
            }
            if (mlen > best_len || (mlen == best_len && (best_pos == EMPTY_POS || cand > best_pos))) {
                best_len = mlen;
                best_pos = cand;
            }
        }

        insert_cur();

        if (best_pos == EMPTY_POS || best_len < min_len) {
            return false;
        }

        const int32_t k_copy = std::min<int32_t>(n_max, (int32_t) (cur - best_pos));
        if (k_copy < 2) {
            return false;
        }

        out.clear();
        out.reserve((size_t) k_copy);
        for (int32_t j = 0; j < k_copy; ++j) {
            const llama_token tok = history[best_pos + 1u + (uint32_t) j];
            out.push_back(tok);
            if (vocab && llama_vocab_is_eog(vocab, tok)) {
                break;
            }
        }

        last_draft    = out;
        last_was_copy = true;
        return !out.empty();
    }

    void record_dspark_draft(const llama_tokens & draft) {
        last_draft    = draft;
        last_was_copy = false;
    }

    bool on_accept(uint16_t n_accepted) {
        const size_t n_add = std::min<size_t>((size_t) n_accepted, last_draft.size());
        if (synced) {
            for (size_t j = 0; j < n_add; ++j) {
                history.push_back(last_draft[j]);
                insert_pos((uint32_t) (history.size() - 1u));
            }
        }
        const bool was_copy = last_was_copy;
        if (was_copy) {
            n_copy_rounds++;
            n_copy_drafted  += (uint32_t) last_draft.size();
            n_copy_accepted += (uint32_t) n_add;
            in_copy_streak   = (n_add >= 3u);
            const float n_tr = (float) std::min<size_t>(n_add + 1u, last_draft.size());
            copy_acc_ema     = 0.85f * copy_acc_ema + (float) n_add;
            copy_tr_ema      = 0.85f * copy_tr_ema  + n_tr;
            if (n_add == 0u && (copy_acc_ema / std::max(copy_tr_ema, 1e-3f)) < 0.45f) {
                copy_cooldown = 8;
            } else if (copy_cooldown > 0) {
                copy_cooldown--;
            }
        } else {
            in_copy_streak = false;
            if (copy_cooldown > 0) {
                copy_cooldown--;
            }
        }
        last_draft.clear();
        last_was_copy = false;
        return was_copy;
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context  = false;
    bool has_confidence_head = false;
    bool planner_enabled     = true;
    bool planner_debug       = false;
    int32_t fixed_n          = 0;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    // Wave 40: per-sequence cost-calibrated dynamic draft-width planner (active when planner_enabled && params.n_max >= 2)
    std::vector<dspark_width_planner> planners;

    // Wave 61: opt-in zero-cost CPU prompt-copy proposer (LLAMA_DSPARK_COPY_PROPOSER=1)
    bool                              copy_proposer_enabled = false;
    std::vector<dspark_copy_proposer> copy_proposers;

    // Legacy per-sequence adaptive draft length state (used when LLAMA_DSPARK_PLANNER=0 && params.n_max >= 3):
    // exponentially decayed (accepted, trials) sums estimate per-token acceptance probability p
    // without denominator-shrinkage bias when cur_n_max steps down from 3 to 2; mapped back to
    // the equivalent n_max=3 acceptance rate (p + p^2 + p^3)/3 for hysteresis gating.
    static constexpr float   k_adapt_decay     = 0.96f;
    static constexpr float   k_adapt_init_acc  = 0.80f; // prior: 1.0 trial at p=0.80 => r3 ~= 0.65
    static constexpr float   k_adapt_init_tr   = 1.00f;
    static constexpr float   k_adapt_lo        = 0.45f; // step down >=3 -> 2 below this equivalent r3
    static constexpr float   k_adapt_hi        = 0.52f; // step up     2 -> 3 above this equivalent r3
    static constexpr int32_t k_adapt_min_round = 4;     // warmup rounds before allowing step-down

    std::vector<float>   adapt_ema_acc;
    std::vector<float>   adapt_ema_trials;
    std::vector<int32_t> adapt_n_rounds;
    std::vector<int32_t> adapt_cur_n_max;
    std::vector<int32_t> adapt_n_draft_last;

    // Wave 60: per-request per-position acceptance stats (acc_pos[1..7])
    bool                                 pos_stats_enabled = false;
    std::vector<uint32_t>                pos_rounds;
    mutable std::vector<uint32_t>        pos_printed_rounds;
    std::vector<std::array<uint32_t, 7>> pos_acc;

    // Wave 63: opt-in per-round DSpark trace (LLAMA_DSPARK_TRACE=1)
    bool                                 trace_enabled = false;
    std::vector<llama_pos>               trace_pos0;
    std::vector<llama_token>             trace_id_last;
    std::vector<llama_tokens>            trace_draft;

    using agx_set_active_drafts_fn = void (*)(uint32_t);
    agx_set_active_drafts_fn agx_set_active_drafts = nullptr;

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) >= 0) {
                has_confidence_head = std::strcmp(buf, "true") == 0;
            } else {
                has_confidence_head = !has_markov_context;
            }
        }

        if (const char * env = getenv("LLAMA_DSPARK_PLANNER")) {
            planner_enabled = atoi(env) != 0;
        }
        if (const char * env = getenv("LLAMA_DSPARK_PLANNER_DEBUG")) {
            planner_debug = atoi(env) != 0;
        }
        if (const char * env = getenv("LLAMA_DSPARK_POS_STATS")) {
            pos_stats_enabled = atoi(env) != 0;
        }
        if (planner_debug) {
            pos_stats_enabled = true;
        }
        if (const char * env = getenv("LLAMA_DSPARK_FIXED_N")) {
            fixed_n = std::max(0, atoi(env));
        }
        if (const char * env = getenv("LLAMA_DSPARK_COPY_PROPOSER")) {
            copy_proposer_enabled = atoi(env) != 0;
        }
        if (const char * env = getenv("LLAMA_DSPARK_TRACE")) {
            trace_enabled = atoi(env) != 0;
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s, has_confidence_head=%s, planner=%s, w61_planner=%s, w62_planner=%s, copy_proposer=%s, fixed_n=%d\n", __func__,
                sample_from_anchor ? "true" : "false",
                has_markov_context ? "true" : "false",
                has_confidence_head ? "true" : "false",
                planner_enabled ? "true" : "false",
                dspark_width_planner::w61_planner_enabled() ? "true" : "false",
                (dspark_width_planner::w61_planner_enabled() && dspark_width_planner::w62_planner_enabled()) ? "true" : "false",
                copy_proposer_enabled ? "true" : "false",
                fixed_n);

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });

        adapt_ema_acc     .assign(n_seq, k_adapt_init_acc);
        adapt_ema_trials  .assign(n_seq, k_adapt_init_tr);

        if (ggml_backend_reg_t agx_reg = ggml_backend_reg_by_name("AGX")) {
            void * fn_p = ggml_backend_reg_get_proc_address(agx_reg, "agx_set_dspark_active_drafts");
            if (fn_p) {
                std::memcpy(&agx_set_active_drafts, &fn_p, sizeof(agx_set_active_drafts));
            }
        }
        adapt_n_rounds    .assign(n_seq, 0);
        adapt_cur_n_max   .assign(n_seq, this->params.n_max);
        adapt_n_draft_last.assign(n_seq, 0);

        pos_rounds        .assign(n_seq, 0u);
        pos_printed_rounds.assign(n_seq, 0u);
        pos_acc           .assign(n_seq, {});
        if (trace_enabled) {
            trace_pos0   .assign(n_seq, -1);
            trace_id_last.assign(n_seq, LLAMA_TOKEN_NULL);
            trace_draft  .assign(n_seq, {});
        }

        planners.resize(n_seq);
        for (uint32_t s = 0; s < n_seq; ++s) {
            planners[s].reset(this->params.n_max);
        }
        if (copy_proposer_enabled) {
            copy_proposers.resize(n_seq);
        }
    }

protected:
    void reset_adaptive(llama_seq_id seq_id) {
        adapt_ema_acc     [seq_id] = k_adapt_init_acc;
        adapt_ema_trials  [seq_id] = k_adapt_init_tr;
        adapt_n_rounds    [seq_id] = 0;
        adapt_cur_n_max   [seq_id] = params.n_max;
        adapt_n_draft_last[seq_id] = 0;
        pos_rounds        [seq_id] = 0u;
        pos_printed_rounds[seq_id] = 0u;
        pos_acc           [seq_id].fill(0u);
        if (seq_id >= 0 && seq_id < (llama_seq_id) planners.size()) {
            planners[seq_id].reset(params.n_max);
        }
    }
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            if (trace_enabled) {
                std::fprintf(stderr, "[DSPARK_TRACE] seq=%d store_context_features: llama_get_embeddings_nextn returned NULL (n_chunk=%d)\n",
                             (int) seq_id, (int) n_chunk);
            }
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void reset(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (has_markov_context) {
            draw_seed[seq_id] = -1;
            if (ctx_rows > 0) {
                const size_t base = (size_t) seq_id * ctx_rows;
                if (base + ctx_rows <= ctx_pos.size()) {
                    std::fill(ctx_pos.begin() + base, ctx_pos.begin() + base + ctx_rows, (llama_pos) -1);
                }
            }
        }
        reset_adaptive(seq_id);
        if (copy_proposer_enabled && seq_id < (llama_seq_id) copy_proposers.size()) {
            copy_proposers[seq_id].reset({});
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // the markov context draws: reseed per request rather than per round, or two identical requests differ
            if (has_markov_context) {
                draw_seed[seq_id] = -1;
            }
            reset_adaptive(seq_id);
            if (copy_proposer_enabled && seq_id < (llama_seq_id) copy_proposers.size()) {
                copy_proposers[seq_id].reset(prompt);
            }
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const bool spec_timer = common_speculative_timer_enabled();
        auto & st = common_speculative_round_timing_state();
        const int64_t t_d0 = spec_timer ? ggml_time_us() : 0;
        if (spec_timer) {
            st.dft_prep_us   = 0;
            st.dft_decode_us = 0;
            st.dft_sample_us = 0;
        }
        if (params.n_max <= 0) {
            return;
        }
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        const bool use_planner = (fixed_n <= 0) && planner_enabled && params.n_max >= 2;
        int32_t n_drafting_req = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting) {
                n_drafting_req++;
            }
        }
        const bool    req_single_seq = (n_drafting_req == 1);
        const int64_t t_entry_us     = use_planner ? ggml_time_us() : 0;

        const llama_vocab * vocab_copy = copy_proposer_enabled ? llama_model_get_vocab(llama_get_model(ctx_dft)) : nullptr;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            adapt_n_draft_last[seq_id] = 0;
            if (trace_enabled) {
                trace_pos0[seq_id]    = dp.pos0;
                trace_id_last[seq_id] = dp.id_last;
                trace_draft[seq_id].clear();
            }

            if (copy_proposer_enabled) {
                copy_proposers[seq_id].on_draft_begin(dp.pos0, dp.id_last);
                const bool prob_reject = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
                if (fixed_n <= 0 && !prob_reject) {
                    int32_t n_copy_max = params.n_max;
                    if (dp.n_max > 0) {
                        n_copy_max = std::min<int32_t>(n_copy_max, dp.n_max);
                    }
                    if (copy_proposers[seq_id].propose(n_copy_max, vocab_copy, *dp.result)) {
                        adapt_n_draft_last[seq_id] = (int32_t) dp.result->size();
                        continue; // Wave 61: zero-cost CPU prompt-copy hit (skips ctx_dft!)
                    }
                } else {
                    copy_proposers[seq_id].insert_cur();
                }
            }

            if (use_planner && planners[seq_id].on_draft_entry(t_entry_us, req_single_seq, params.n_min)) {
                continue; // Wave 46 Planner v3: k=0 Plain M=1 bypass (skips ctx_dft!)
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                if (trace_enabled) {
                    std::fprintf(stderr, "[DSPARK_TRACE] seq=%d skip draft: missing context state for pos0-1=%d\n",
                                 (int) seq_id, (int) (dp.pos0 - 1));
                }
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // keep the draft batch shape fixed at params.n_max so DSpark graph replay stays cached;
            // adaptive truncation below limits only the tokens returned to the target verifier
            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                if (trace_enabled) {
                    std::fprintf(stderr, "[DSPARK_TRACE] seq=%d skip draft: pos0(%d)+blk(%d) > n_ctx_seq(%u)\n",
                                 (int) seq_id, (int) dp.pos0, (int) n_block_tokens, (unsigned) llama_n_ctx_seq(ctx_dft));
                }
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        int32_t n_active_seqs = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] >= 0) {
                n_active_seqs++;
            }
        }
        const bool single_seq = (n_active_seqs == 1);

        const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
        if (agx_set_active_drafts) {
            uint32_t max_draft_end = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t req_cap = (fixed_n > 0)
                    ? fixed_n
                    : (use_planner
                        ? planners[seq_id].get_draft_cap(params.n_max)
                        : adapt_cur_n_max[seq_id]);
                const int32_t n_draft_cur = std::clamp<int32_t>(req_cap, 0, n_block[seq_id] - i_draft_beg);
                max_draft_end = std::max<uint32_t>(max_draft_end, (uint32_t) (i_draft_beg + n_draft_cur));
            }
            agx_set_active_drafts(max_draft_end);
        }

        const int64_t t_draft_start_us = (use_planner || spec_timer) ? ggml_time_us() : 0;
        if (spec_timer) {
            st.dft_prep_us = t_draft_start_us - t_d0;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        const int64_t t_draft_dec_end_us = (use_planner || spec_timer) ? ggml_time_us() : 0;
        if (spec_timer) {
            st.dft_decode_us = t_draft_dec_end_us - t_draft_start_us;
        }
        if (ret != 0) {
            if (trace_enabled) {
                std::fprintf(stderr, "[DSPARK_TRACE] draft llama_process(ctx_dft) failed ret=%d\n", ret);
            }
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        if (use_planner && single_seq && t_draft_start_us > 0) {
            const float d_ms = (float) (t_draft_dec_end_us - t_draft_start_us) * 1e-3f;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    planners[seq_id].observe_draft_ms(d_ms);
                    break;
                }
            }
        }

        const llama_vocab * vocab_dft = use_planner ? llama_model_get_vocab(llama_get_model(ctx_dft)) : nullptr;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t req_cap = (fixed_n > 0)
                ? fixed_n
                : (use_planner
                    ? planners[seq_id].get_draft_cap(params.n_max)
                    : adapt_cur_n_max[seq_id]);
            const int32_t n_draft_cur = std::clamp<int32_t>(req_cap, 0, n_block_tokens - i_draft_beg);
            const int32_t i_draft_end = i_draft_beg + n_draft_cur;

            float raw_conf[dspark_width_planner::K_MAX] = {};
            int32_t n_conf = 0;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < i_draft_end; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];
                    const llama_token drawn_id = (llama_token) row[0];

                    float p_draw = (n_cand > 0) ? row[2 + n_cand] : 0.5f;
                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const llama_token cid = (llama_token) row[2 + k];
                        const float p = row[2 + n_cand + k];
                        q.push_back({ cid, std::log(p), p });
                        if (cid == drawn_id) {
                            p_draw = p;
                        }
                    }
                    result.push_back(drawn_id);
                    if (n_conf < dspark_width_planner::K_MAX) {
                        raw_conf[n_conf++] = std::clamp(p_draw, 0.01f, 0.995f);
                    }
                    if (use_planner && vocab_dft && llama_vocab_is_eog(vocab_dft, drawn_id)) {
                        break;
                    }
                }
            } else {
                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = (fixed_n <= 0 && has_confidence_head && (use_planner || params.p_min > 0.0f))
                    ? llama_get_embeddings_nextn(ctx_dft)
                    : nullptr;
                for (int32_t i = i_draft_beg; i < i_draft_end; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && params.p_min > 0.0f && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                    if (n_conf < dspark_width_planner::K_MAX) {
                        const float c_i = conf
                            ? conf[(size_t) idx * n_embd_dec]
                            : dspark_width_planner::candidate_top1_prob(cur_p);
                        raw_conf[n_conf++] = std::clamp(c_i, 0.01f, 0.995f);
                    }
                    if (use_planner && vocab_dft && llama_vocab_is_eog(vocab_dft, id)) {
                        break;
                    }
                }
            }

            if (use_planner) {
                int32_t n_avail = (int32_t) result.size();
                if (dp.n_max > 0) {
                    n_avail = std::min<int32_t>(n_avail, dp.n_max);
                }
                const int32_t k_star = planners[seq_id].select_width(raw_conf, n_avail, params.n_min);
                result.resize((size_t) k_star);
                if (sampled[seq_id] && dp.result_q) {
                    dp.result_q->resize((size_t) k_star);
                }
                planners[seq_id].record_draft(k_star, raw_conf, t_draft_start_us, single_seq);
                adapt_n_draft_last[seq_id] = k_star;

                if (planner_debug && ((planners[seq_id].n_rounds % 8u) == 0u || planners[seq_id].n_rounds <= 4u)) {
                    const auto & pl = planners[seq_id];
                    const float r_seq = (pl.cal_acc + 1.35f) / (pl.cal_pred + 1.50f);
                    LOG_INF("dspark-planner seq=%d rnd=%u k*=%d act=%d sw=%u p_hat=%.3f r_seq=%.3f w55=0x%x ms=[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f] hist=[%u,%u,%u,%u,%u,%u,%u,%u]\n",
                            (int) seq_id, pl.n_rounds, (int) k_star, (int) pl.active_k, pl.n_switches,
                            (double) pl.seq_p_hat(), (double) r_seq, (unsigned) dspark_width_planner::w55_dspark_mask(),
                            (double) pl.round_ms[0], (double) pl.round_ms[1], (double) pl.round_ms[2], (double) pl.round_ms[3],
                            (double) pl.round_ms[4], (double) pl.round_ms[5], (double) pl.round_ms[6], (double) pl.round_ms[7],
                            pl.k_hist[0], pl.k_hist[1], pl.k_hist[2], pl.k_hist[3],
                            pl.k_hist[4], pl.k_hist[5], pl.k_hist[6], pl.k_hist[7]);
                }
            } else {
                if (fixed_n <= 0 && result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (sampled[seq_id] && dp.result_q) {
                        dp.result_q->clear();
                    }
                }
                adapt_n_draft_last[seq_id] = dp.n_max > 0
                    ? std::min<int32_t>((int32_t) result.size(), dp.n_max)
                    : (int32_t) result.size();
            }

            if (copy_proposer_enabled) {
                copy_proposers[seq_id].record_dspark_draft(result);
            }
            if (trace_enabled) {
                trace_pos0[seq_id]    = dp.pos0;
                trace_id_last[seq_id] = dp.id_last;
                trace_draft[seq_id]   = result;
            }
        }
        if (spec_timer) {
            st.dft_sample_us = ggml_time_us() - t_draft_dec_end_us;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        pos_rounds[seq_id]++;
        for (uint32_t i = 0; i < 7u && i < (uint32_t) n_accepted; ++i) {
            pos_acc[seq_id][i]++;
        }

        if (trace_enabled) {
            const auto & d = trace_draft[seq_id];
            const int32_t k_dft = (int32_t) d.size();
            const int32_t first_rej = ((int32_t) n_accepted < k_dft) ? (int32_t) n_accepted : -1;
            std::fprintf(stderr, "[DSPARK_TRACE] seq=%d rnd=%u pos=%d id=%d k=%d acc=%u first_rej=%d draft=[",
                         (int) seq_id, pos_rounds[seq_id], (int) trace_pos0[seq_id], (int) trace_id_last[seq_id],
                         k_dft, (unsigned) n_accepted, first_rej);
            for (int32_t j = 0; j < k_dft; ++j) {
                std::fprintf(stderr, "%s%d", j > 0 ? "," : "", (int) d[j]);
            }
            std::fprintf(stderr, "]\n");
            std::fflush(stderr);
        }

        if (copy_proposer_enabled && seq_id < (llama_seq_id) copy_proposers.size()) {
            const bool was_copy = copy_proposers[seq_id].on_accept(n_accepted);
            if (was_copy) {
                adapt_n_draft_last[seq_id] = 0;
                return;
            }
        }

        if (fixed_n > 0) {
            adapt_n_draft_last[seq_id] = 0;
            return;
        }

        if (planner_enabled && params.n_max >= 2) {
            planners[seq_id].observe_accept((int32_t) n_accepted, ggml_time_us(), params.n_max, params.n_min);
            adapt_n_draft_last[seq_id] = 0;
            return;
        }

        const int32_t n_drafted = adapt_n_draft_last[seq_id];
        adapt_n_draft_last[seq_id] = 0;

        if (params.n_max < 3 || n_drafted <= 0) {
            return;
        }

        const int32_t n_acc    = std::min<int32_t>(n_accepted, n_drafted);
        const int32_t n_trials = std::min<int32_t>(n_acc + 1, n_drafted);

        adapt_ema_acc   [seq_id] = k_adapt_decay * adapt_ema_acc   [seq_id] + (float) n_acc;
        adapt_ema_trials[seq_id] = k_adapt_decay * adapt_ema_trials[seq_id] + (float) n_trials;
        adapt_n_rounds  [seq_id]++;

        const float p_hat      = adapt_ema_acc[seq_id] / adapt_ema_trials[seq_id];
        const float accept_ema = (p_hat + p_hat * p_hat + p_hat * p_hat * p_hat) * (1.0f / 3.0f);

        if (adapt_n_rounds[seq_id] >= k_adapt_min_round) {
            int32_t & cur = adapt_cur_n_max[seq_id];
            if (cur >= 3 && accept_ema < k_adapt_lo) {
                const int32_t next = std::min<int32_t>(params.n_max, std::max<int32_t>(2, params.n_min));
                if (next != cur) {
                    SPC_DBG("dspark adaptive n_max seq=%d: %d -> %d (ema=%.3f, p_hat=%.3f, rounds=%d)\n",
                            (int) seq_id, (int) cur, (int) next, (double) accept_ema, (double) p_hat, (int) adapt_n_rounds[seq_id]);
                    cur = next;
                }
            } else if (cur == 2 && accept_ema > k_adapt_hi) {
                const int32_t next = std::min<int32_t>(3, params.n_max);
                if (next != cur) {
                    SPC_DBG("dspark adaptive n_max seq=%d: %d -> %d (ema=%.3f, p_hat=%.3f, rounds=%d)\n",
                            (int) seq_id, (int) cur, (int) next, (double) accept_ema, (double) p_hat, (int) adapt_n_rounds[seq_id]);
                    cur = next;
                }
            }
        }
    }

    void print_pos_stats(llama_seq_id seq_id) const override {
        if (!pos_stats_enabled) {
            return;
        }
        const llama_seq_id s_beg = (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) ? seq_id : 0;
        const llama_seq_id s_end = (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) ? (seq_id + 1) : (llama_seq_id) n_seq;
        for (llama_seq_id s = s_beg; s < s_end; ++s) {
            const uint32_t r = pos_rounds[s];
            if (r == 0u || r == pos_printed_rounds[s]) {
                continue;
            }
            pos_printed_rounds[s] = r;
            const auto & c = pos_acc[s];
            const double inv_r = 1.0 / (double) r;
            std::fprintf(stderr,
                "[DSPARK_POS] rounds=%u pos_acc=[%u,%u,%u,%u,%u,%u,%u] "
                "p=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]\n",
                r, c[0], c[1], c[2], c[3], c[4], c[5], c[6],
                c[0] * inv_r, c[1] * inv_r, c[2] * inv_r, c[3] * inv_r,
                c[4] * inv_r, c[5] * inv_r, c[6] * inv_r);
            if (copy_proposer_enabled && s < (llama_seq_id) copy_proposers.size() && copy_proposers[s].n_copy_rounds > 0u) {
                const auto & cp = copy_proposers[s];
                const double pct = cp.n_copy_drafted > 0u ? (100.0 * (double) cp.n_copy_accepted / (double) cp.n_copy_drafted) : 0.0;
                std::fprintf(stderr,
                    "[DSPARK_COPY] rounds=%u acc=%u/%u (%.1f%%)\n",
                    cp.n_copy_rounds, cp.n_copy_accepted, cp.n_copy_drafted, pct);
            }
            std::fflush(stderr);
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id holds the GPU-resident persistent pending_h for seq_id.
    bool    dev_rows    = false;
    bool    dev_d2d_ok  = false;
    bool    fuse_inject = true;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0;       // [n_seq] device row of the first verify row, see verify_h_rows
    std::vector<bool>    pending_dev_valid; // [n_seq] true when h_nextn_dev[n_batch_tgt + seq_id] is up-to-date on GPU
    std::vector<bool>    seq_begun;         // [n_seq] true after begin() (decode phase), false during prompt prefill

    // Deferred Inject tokens fused into the next single-submit draft() call (zero separate Inject submit!).
    struct deferred_tok {
        llama_token id;
        llama_pos   pos;
        int32_t     state_row;
    };
    std::vector<std::vector<deferred_tok>> deferred_inj;         // [n_seq]
    std::vector<int32_t>                   deferred_pending_src; // [n_seq] device row in h_nextn_dev to promote to pending slot

    // Adaptive MTP width planner: dmax in {0, 1, 2} bounded by user's configured n_max.
    // EWMA acceptance p_acc (decay 0.85): <0.45 -> dmax=0 (probe 1 draft every 16 steps),
    // [0.45, 0.86) -> dmax=1, >=0.86 (after warmup) -> dmax=2.
    struct mtp_planner_state {
        double   p_acc        = 0.75;
        uint32_t n_rounds     = 0;
        uint32_t n_bypass     = 0;
        uint16_t last_drafted = 0;
        bool     is_probe     = false;
    };
    bool adaptive_enabled = true;
    std::vector<mtp_planner_state> planner;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        // Only request h_nextn readback from ctx_dft when multi-step drafting (n_max > 1) or chained heads need it.
        const bool need_dft_h = chain_heads || this->params.n_max > 1;
        llama_set_embeddings_nextn(ctx_dft, need_dft_h, /*masked*/ true);

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);
        pending_dev_valid.assign(n_seq, false);
        seq_begun.assign(n_seq, false);
        deferred_inj.assign(n_seq, {});
        deferred_pending_src.assign(n_seq, -1);
        planner.assign(n_seq, {});

        if (const char * e = std::getenv("GGML_AGX_MTP_ADAPTIVE")) {
            adaptive_enabled = (e[0] != '\0' && e[0] != '0');
        }
        if (const char * e = std::getenv("GGML_AGX_MTP_FUSE_INJ")) {
            fuse_inject = (e[0] != '\0' && e[0] != '0');
        }

        // Wave 6 Batched MTP: keep multi-seq equal_seqs batches with rs_replay in ONE target ubatch
        // (unless the user explicitly overrides GGML_AGX_SPLIT_MULTI_SEQ_SPEC).
#ifndef _WIN32
        bool batched_mtp = true;
        if (const char * e = std::getenv("GGML_AGX_BATCHED_MTP")) {
            batched_mtp = (e[0] != '\0' && e[0] != '0');
        }
        if (batched_mtp && n_seq >= 2 && !is_mem_shared && !chain_heads) {
            setenv("GGML_AGX_SPLIT_MULTI_SEQ_SPEC", "0", 0);
        }
#endif

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            } else {
                // Probe GPU-to-GPU async row copy capability
                dev_d2d_ok = llama_copy_embeddings_nextn_rows_async(ctx_tgt, 0, n_batch_tgt, 1);
            }
        }
        SPC_TRC("- target h rows on the device: %s (gpu_d2d=%s, fuse_inj=%s, adaptive=%s)\n",
                dev_rows ? "yes" : "no", dev_d2d_ok ? "yes" : "no",
                fuse_inject ? "yes" : "no", adaptive_enabled ? "yes" : "no");
    }

    void ensure_pending_on_dev(llama_seq_id seq_id) {
        if (!dev_rows || pending_dev_valid[seq_id]) {
            return;
        }
        llama_set_embeddings_nextn_rows(this->params.ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
        pending_dev_valid[seq_id] = true;
    }

    void commit_pending_row(llama_seq_id seq_id, int32_t src_row) {
        if (src_row < 0) {
            return;
        }
        if (dev_rows && dev_d2d_ok) {
            if (llama_copy_embeddings_nextn_rows_async(this->params.ctx_tgt, src_row, n_batch_tgt + seq_id, 1)) {
                pending_dev_valid[seq_id] = true;
                return;
            }
            dev_d2d_ok = false;
        }
        llama_get_embeddings_nextn_rows(this->params.ctx_tgt, src_row, 1, pending_h[seq_id].data());
        pending_dev_valid[seq_id] = false;
    }

    void flush_deferred_seqs(const std::vector<bool> * skip_seqs = nullptr) {
        if (!dev_rows || is_mem_shared || chain_heads) {
            return;
        }
        bool any = false;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (!deferred_inj[s].empty() && (!skip_seqs || !(*skip_seqs)[s])) {
                any = true;
                break;
            }
        }
        if (!any) {
            return;
        }

        batch.clear();
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (deferred_inj[s].empty() || (skip_seqs && (*skip_seqs)[s])) {
                continue;
            }
            ensure_pending_on_dev(s);
            for (const auto & dt : deferred_inj[s]) {
                const int32_t idx = batch.add(dt.id, dt.pos, s, false);
                batch.set_embd_state_row(idx, dt.state_row);
            }
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(this->params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("flush_deferred_seqs: llama_process(ctx_dft) failed rc=%d\n", (int) rc);
            }
        }

        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (deferred_inj[s].empty() || (skip_seqs && (*skip_seqs)[s])) {
                continue;
            }
            commit_pending_row(s, deferred_pending_src[s]);
            deferred_inj[s].clear();
            deferred_pending_src[s] = -1;
        }
    }

    void flush(llama_seq_id seq_id = -1) override {
        if (seq_id < 0) {
            flush_deferred_seqs(nullptr);
            return;
        }
        if (seq_id >= (llama_seq_id) n_seq || deferred_inj[seq_id].empty()) {
            return;
        }
        std::vector<bool> skip(n_seq, true);
        skip[seq_id] = false;
        flush_deferred_seqs(&skip);
    }

    void reset(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        deferred_inj[seq_id].clear();
        deferred_pending_src[seq_id] = -1;
        verify_h_rows[seq_id]        = 0;
        verify_row0[seq_id]          = -1;
        pending_dev_valid[seq_id]    = false;
        seq_begun[seq_id]            = false;
        planner[seq_id]              = {};
        std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        flush(seq_id);
        seq_begun[seq_id] = true;
        planner[seq_id]   = {};

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // Single-submit fused Inject+Draft: for small decode/verify batches where every sequence has already
        // finished prompt processing (seq_begun) and h_nextn stays resident on AGX GPU, stash the catch-up
        // tokens instead of launching a separate MTP Inject submit. accept() trims rejected draft tokens,
        // and the upcoming draft() fuses accepted Inject + Draft into ONE MTP submit!
        bool can_defer = fuse_inject && dev_rows && dev_d2d_ok && !is_mem_shared && !chain_heads &&
                         n_tokens <= 16 && !batch_in.has_embd();
        if (can_defer) {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_batch_beg[s] >= 0) {
                    if (!seq_begun[s] || !deferred_inj[s].empty()) {
                        can_defer = false;
                        break;
                    }
                    // Verify sequence tokens are contiguous in batch_in so h_nextn_dev rows [beg..end] match 1:1
                    for (int32_t k = i_batch_beg[s]; k <= i_batch_end[s]; ++k) {
                        if (batch_in.tokens[k].seq_id != s) {
                            can_defer = false;
                            break;
                        }
                    }
                    if (!can_defer) {
                        break;
                    }
                }
            }
        }

        if (can_defer) {
            GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_batch_beg[s] < 0) {
                    continue;
                }
                ensure_pending_on_dev(s);
                const int32_t beg    = i_batch_beg[s];
                const int32_t end    = i_batch_end[s];
                const int32_t n_rows = end - beg + 1;

                verify_h_rows[s]        = n_rows;
                verify_row0[s]          = beg;
                deferred_pending_src[s] = end;

                auto & inj = deferred_inj[s];
                inj.clear();
                inj.reserve(n_rows);
                for (int32_t k = beg; k <= end; ++k) {
                    const auto & t = batch_in.tokens[k];
                    const int32_t srow = (k == beg) ? (n_batch_tgt + s) : (k - 1);
                    inj.push_back({ t.id, t.pos[0], srow });
                }
            }
            return true;
        }

        // Flush any previously deferred catch-up tokens before running the non-deferred path.
        flush_deferred_seqs(nullptr);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        ensure_pending_on_dev(seq_id);
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // Keep pending_h resident on GPU via zero-sync D2D copy (unbroken Wave 60 Async PP!).
                verify_row0[seq_id] = h_offset;
                commit_pending_row(seq_id, h_offset + h_rows - 1);
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        // Determine per-slot effective draft width (adaptive dmax in {0, 1, 2}, bounded by user n_max).
        // When >= 2 sequences draft together (Wave 6 Batched MTP), enforce uniform all-or-nothing dmax=1
        // and p_min=0.0 so every active sequence emits identical n_seq_tokens==2 (ubatch.equal_seqs()).
        int n_req_drafting = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting) {
                n_req_drafting++;
            }
        }
        const bool batched_uniform = (n_req_drafting >= 2) && !is_mem_shared && !chain_heads;

        int n_drafting = 0;
        std::vector<bool>    drafting(n_seq, false);
        std::vector<int32_t> eff_n_max(n_seq, 0);

        if (batched_uniform) {
            bool all_allow_one = (params.n_max >= 1 && params.n_min <= 1);
            double sum_p_acc = 0.0;
            uint32_t min_bypass = UINT32_MAX;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                const int32_t user_max = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
                if (user_max < 1) {
                    all_allow_one = false;
                    break;
                }
                sum_p_acc += planner[seq_id].p_acc;
                min_bypass = std::min(min_bypass, planner[seq_id].n_bypass);
            }

            bool batch_go = all_allow_one;
            bool batch_probe = false;
            if (batch_go && adaptive_enabled) {
                const double avg_p_acc = sum_p_acc / (double) n_req_drafting;
                if (avg_p_acc < 0.45) {
                    if (min_bypass >= 16) {
                        batch_probe = true;
                    } else {
                        batch_go = false;
                    }
                }
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!dparams[seq_id].drafting) {
                    continue;
                }
                auto & st = planner[seq_id];
                if (batch_go) {
                    st.n_bypass       = 0;
                    st.is_probe       = batch_probe;
                    eff_n_max[seq_id] = 1;
                    drafting[seq_id]  = true;
                    n_drafting++;
                } else {
                    st.n_bypass++;
                    st.is_probe       = false;
                    st.last_drafted   = 0;
                }
            }
        } else {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];

                if (!dp.drafting) {
                    continue;
                }

                const int32_t user_max = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
                int32_t chosen = user_max;

                if (adaptive_enabled && !is_mem_shared && !chain_heads) {
                    auto & st = planner[seq_id];
                    if (st.p_acc < 0.45) {
                        if (st.n_bypass >= 16) {
                            chosen      = std::min(user_max, 1);
                            st.n_bypass = 0;
                            st.is_probe = true;
                        } else {
                            chosen      = 0;
                            st.n_bypass++;
                            st.is_probe = false;
                        }
                    } else if (st.p_acc >= 0.86 && st.n_rounds >= 4) {
                        chosen      = std::min(user_max, 2);
                        st.n_bypass = 0;
                        st.is_probe = false;
                    } else {
                        chosen      = std::min(user_max, 1);
                        st.n_bypass = 0;
                        st.is_probe = false;
                    }
                }

                if (chosen <= 0) {
                    planner[seq_id].last_drafted = 0;
                    continue;
                }

                eff_n_max[seq_id] = chosen;
                drafting[seq_id]  = true;
                n_drafting++;
            }
        }

        // Flush any deferred Inject tokens for non-drafting / bypassed sequences before target overwrites h_nextn_dev.
        flush_deferred_seqs(&drafting);

        if (n_drafting == 0) {
            return;
        }

        const bool use_dev_state_i0 = dev_rows && !is_mem_shared && !chain_heads;
        std::vector<int32_t> commit_src_after_i0(n_seq, -1);

        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!drafting[seq_id]) {
                continue;
            }

            auto & dp = dparams[seq_id];

            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            if (use_dev_state_i0) {
                ensure_pending_on_dev(seq_id);

                // Fuse any deferred accepted Inject tokens right before the draft token in ONE ubatch!
                int32_t draft_state_row = n_batch_tgt + seq_id;
                if (!deferred_inj[seq_id].empty()) {
                    for (const auto & dt : deferred_inj[seq_id]) {
                        const int32_t inj_idx = batch.add(dt.id, dt.pos, seq_id, false);
                        batch.set_embd_state_row(inj_idx, dt.state_row);
                    }
                    draft_state_row              = deferred_pending_src[seq_id];
                    commit_src_after_i0[seq_id]  = deferred_pending_src[seq_id];
                    deferred_inj[seq_id].clear();
                    deferred_pending_src[seq_id] = -1;
                }

                const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
                batch.set_embd_state_row(idx, draft_state_row);
                i_last[seq_id] = idx;
            } else {
                const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

                i_last[seq_id] = idx;

                if (chain_heads) {
                    chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
                }
            }
        }

        int i = 0;
        bool step0_ran = false;

        while (n_drafting > 0) {
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }
            if (i == 0) {
                step0_ran = true;
            }

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const int32_t n_vocab_dft = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                const llama_token id = (cur_p && cur_p->size > 0)
                    ? (dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id)
                    : LLAMA_TOKEN_NULL;
                if (id < 0 || id >= n_vocab_dft) {
                    SPC_WRN("draft_mtp: invalid draft token %d for seq_id=%d (n_vocab=%d, i_last=%d, cur_p_sz=%zu, logit=%.4f, batched=%d); dropping draft\n",
                            (int) id, (int) seq_id, (int) n_vocab_dft, (int) i_last[seq_id],
                            cur_p ? cur_p->size : 0u,
                            (cur_p && cur_p->size > 0) ? cur_p->data[0].logit : 0.0f,
                            (int) batched_uniform);
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                // only collect very high-confidence draft tokens (batched_uniform enforces p_min=0.0 for equal_seqs)
                const float eff_p_min = batched_uniform ? 0.0f : params.p_min;
                if (eff_p_min > 0.0f && cur_p->data[0].p < eff_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (eff_n_max[seq_id] <= (int) result.size()) {
                    // Final draft step: skip unused llama_get_embeddings_nextn_ith()!
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        // Promote newly accepted pending_h row on GPU asynchronously AFTER draft sampling finishes
        // so draft sampling waits ONLY for ctx_dft (not aux_stream's tiny 8 KiB copy!), while the
        // async D2D copy stays strictly FIFO-ordered before the next ctx_tgt verify submit.
        if (step0_ran && use_dev_state_i0) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (commit_src_after_i0[seq_id] >= 0) {
                    commit_pending_row(seq_id, commit_src_after_i0[seq_id]);
                    commit_src_after_i0[seq_id] = -1;
                }
            }
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        if (batched_uniform) {
            // Hard safety invariant: all drafting sequences must emit identical draft length (1) or all 0.
            bool all_ok = true;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (dp.drafting && dp.result->size() != 1) {
                    all_ok = false;
                    break;
                }
            }
            if (!all_ok) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    auto & dp = dparams[seq_id];
                    if (dp.drafting) {
                        dp.result->clear();
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                    }
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
            planner[seq_id].last_drafted = (uint16_t) dp.result->size();
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (!is_other) {
            auto & st = planner[seq_id];
            if (st.last_drafted > 0) {
                const double acc1 = (n_accepted >= 1) ? 1.0 : 0.0;
                if (st.is_probe && n_accepted >= 1) {
                    st.p_acc = std::max(0.85 * st.p_acc + 0.15 * acc1, 0.50);
                } else {
                    st.p_acc = 0.85 * st.p_acc + 0.15 * acc1;
                }
                st.n_rounds++;
                st.last_drafted = 0;
                st.is_probe     = false;
            }
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);

        // Deferred fused path: trim rejected draft tokens so ctx_dft never evaluates them, and
        // update deferred_pending_src to the last accepted token's GPU row (zero host sync!).
        if (!deferred_inj[seq_id].empty()) {
            const size_t keep = std::min<size_t>((size_t) (i_h + 1), deferred_inj[seq_id].size());
            deferred_inj[seq_id].resize(keep);
            deferred_pending_src[seq_id] = verify_row0[seq_id] + i_h;
            return;
        }

        if (dev_rows) {
            // process() already promoted the last row; only update on partial accept/reject
            if (i_h != n_rows - 1) {
                commit_pending_row(seq_id, verify_row0[seq_id] + i_h);
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        if (dev_rows) {
            const int32_t src_row = !deferred_inj[seq_id].empty() && deferred_pending_src[seq_id] >= 0
                ? deferred_pending_src[seq_id]
                : (pending_dev_valid[seq_id] ? (n_batch_tgt + seq_id) : -1);
            if (src_row >= 0) {
                if (llama_get_embeddings_nextn_rows(params.ctx_tgt, src_row, 1, reinterpret_cast<float *>(data.data()))) {
                    return true;
                }
            }
        }
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        deferred_inj[seq_id].clear();
        deferred_pending_src[seq_id] = -1;
        pending_dev_valid[seq_id]    = false;
        seq_begun[seq_id]            = false;
        planner[seq_id]              = {};
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_reset(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    const llama_seq_id n_seq = (llama_seq_id) spec->dparams.size();
    const llama_seq_id s_beg = (seq_id >= 0 && seq_id < n_seq) ? seq_id : 0;
    const llama_seq_id s_end = (seq_id >= 0 && seq_id < n_seq) ? (seq_id + 1) : n_seq;

    for (llama_seq_id s = s_beg; s < s_end; ++s) {
        spec->dparams[s].drafting = false;
        if (s < (llama_seq_id) spec->impl_last.size()) {
            spec->impl_last[s] = nullptr;
        }
        for (auto & impl : spec->impls) {
            impl->reset(s);
        }
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->flush(seq_id);
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

bool common_speculative_needs_prompt(const common_speculative * spec) {
    if (!spec || spec->impls.empty()) {
        return true;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH &&
            impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK &&
            impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
            return true;
        }
    }
    return false;
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
    common_speculative_print_pos_stats(spec, -1);
}

void common_speculative_print_pos_stats(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }
    for (const auto & impl : spec->impls) {
        impl->print_pos_stats(seq_id);
    }
}
