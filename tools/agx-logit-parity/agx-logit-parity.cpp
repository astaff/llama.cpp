#include "common.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr char     DUMP_MAGIC[4] = { 'A', 'G', 'X', 'L' };
constexpr uint32_t DUMP_VERSION  = 1;

constexpr char     TOK_MAGIC[4]  = { 'A', 'G', 'X', 'T' };
constexpr uint32_t TOK_VERSION   = 1;

struct TokenDumpHeader {
    char     magic[4];
    uint32_t version;
    int32_t  n_prompt;
    int32_t  n_tokens;
    int32_t  n_vocab;
};

struct DumpHeader {
    char     magic[4];
    uint32_t version;
    int32_t  n_prompt;
    int32_t  n_tokens;
    int32_t  n_vocab;
    int32_t  batch_m;
};

struct Config {
    std::string model_path;
    std::string prompt_file;
    std::string prompt_text;
    std::string dump_logits_path;
    std::string compare_logits_path;

    // Mode C: Teacher-forced / greedy DSpark acceptance replay
    std::string draft_model_path;
    std::string dump_tokens_path;
    std::string replay_tokens_path;
    bool        dspark_replay   = false;
    int32_t     dspark_n_draft  = 7;
    int32_t     dspark_ctx_dft  = 0;
    int32_t     replay_step     = 0; // 0 = advance by n_acc + 1; >0 = fixed stride S
    enum ggml_type kv_type      = GGML_TYPE_F16;

    int32_t n_tokens        = 32;
    int32_t batch_m         = 8;
    bool    batch_m_set     = false;
    int32_t n_ctx           = 0;
    int32_t n_batch         = 2048;
    int32_t n_ubatch        = 2048;
    int32_t n_gpu_layers    = 99;
    enum llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    float   max_tol         = -1.0f; // auto: 0.05 (M=1 vs M=M) or 0.025 (compare-logits) for t=0 (and all t with --strict-global)
    float   mean_tol        = 0.05f; // max allowed mean|diff| at any position t
    float   p99_tol         = 0.25f; // max allowed p99|diff| at any position t
    float   top2_tol        = -1.0f; // optional local top-2 |diff| gate when > 0
    float   local_tie_cap   = 0.05f; // max local top-2 |diff| allowed to classify an argmax flip as TRUE_TIE
    float   tie_factor      = 2.5f;
    bool    strict_global   = false;
    bool    fresh_kv        = false;
    bool    quiet_ok        = false;
};

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --model <path> [options]\n"
        "\n"
        "Teacher-forced logit parity gate for ggml-agx.\n"
        "\n"
        "Modes:\n"
        "  Mode A (default): single-process M=1 greedy vs M=<batch-m> teacher-forced.\n"
        "  Mode B (dump):    --dump-logits <bin>   (generates M=1 tokens, evaluates at --batch-m, dumps bin)\n"
        "  Mode B (compare): --compare-logits <bin> (replays exact prompt + tokens from bin at --batch-m)\n"
        "  Mode C (dspark):  --dspark-replay --draft-model <path> [options]\n"
        "                    Runs greedy or teacher-forced (--replay-tokens) DSpark acceptance replay,\n"
        "                    logging per-round target argmax, DSpark draft d[0..k-1], first_rej, and acc.\n"
        "\n"
        "Options:\n"
        "  -m, --model <path>          GGUF model path (required)\n"
        "  --prompt-file <path>        Prompt text file (required unless --prompt or --compare-logits)\n"
        "  --prompt <text>             Inline prompt text\n"
        "  --n-tokens <N>              Number of teacher-forced decode positions (default: 32)\n"
        "  --batch-m <M>               Teacher-forced chunk size M (default: 8)\n"
        "  -c, --ctx-size <C>          Context size (default: auto = max(P+N+256, 8192))\n"
        "  -b, --n-batch <B>           Logical batch size (default: 2048)\n"
        "  -ub, --n-ubatch <UB>        Physical ubatch size (default: 2048)\n"
        "  -ngl, --n-gpu-layers <N>    GPU layers (default: 99)\n"
        "  -fa, --flash-attn <v>       Flash attention: on|off|auto (default: on)\n"
        "  --max-tol <float>           Max allowed t=0 max|diff| (default: 0.05 Mode A, 0.025 Mode B)\n"
        "  --mean-tol <float>          Max allowed mean|diff| at any t (default: 0.05)\n"
        "  --p99-tol <float>           Max allowed p99|diff| at any t (default: 0.25)\n"
        "  --top2-tol <float>          Optional local top-2 |diff| gate at all t\n"
        "  --local-tie-cap <float>     Max local top-2 |diff| for TRUE_TIE (default: 0.05)\n"
        "  --tie-factor <float>        TRUE_TIE margin multiplier (default: 2.5)\n"
        "  --strict-global             Also fail if global max|diff| > --max-tol at any t > 0\n"
        "  --dump-logits <file>        Write binary reference dump\n"
        "  --compare-logits <file>     Compare against binary reference dump\n"
        "  --dspark-replay             Enable DSpark acceptance replay mode (requires --draft-model)\n"
        "  --draft-model <path>        GGUF draft model path for --dspark-replay\n"
        "  --dspark-n-draft <K>        Max draft tokens per round (default: 7)\n"
        "  --dspark-ctx-dft <C>        Draft context size (default: auto = target ctx)\n"
        "  --dump-tokens <file>        Write prompt + generated token stream for teacher-forced replay\n"
        "  --replay-tokens <file>      Teacher-force exact prompt + target tokens during --dspark-replay\n"
        "  --replay-step <S>           Fixed stride S for --replay-tokens (0 = natural n_acc+1, >0 = fixed S)\n"
        "  --kv-type <f16|q8_0>        KV cache dtype for target & draft (default: f16)\n"
        "  --fresh-kv                  Clear full KV and re-prefill instead of seq_rm rollback\n"
        "  --quiet-ok                  Only print summary and mismatch/exceed positions\n"
        "  -h, --help                  Show this help\n",
        prog);
}

bool parse_args(int argc, char ** argv, Config & cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char * opt) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", opt);
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "-m" || a == "--model") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.model_path = v;
        } else if (a == "--prompt-file") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.prompt_file = v;
        } else if (a == "--prompt") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.prompt_text = v;
        } else if (a == "--n-tokens") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.n_tokens = std::atoi(v);
        } else if (a == "--batch-m") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.batch_m = std::atoi(v);
            cfg.batch_m_set = true;
        } else if (a == "-c" || a == "--ctx-size") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.n_ctx = std::atoi(v);
        } else if (a == "-b" || a == "--n-batch") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.n_batch = std::atoi(v);
        } else if (a == "-ub" || a == "--n-ubatch") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.n_ubatch = std::atoi(v);
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.n_gpu_layers = std::atoi(v);
        } else if (a == "-fa" || a == "--flash-attn") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            std::string s = v;
            if (s == "on" || s == "1")        cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            else if (s == "off" || s == "0")  cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            else if (s == "auto")             cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
            else {
                std::fprintf(stderr, "error: invalid --flash-attn '%s'\n", v);
                return false;
            }
        } else if (a == "--max-tol") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.max_tol = std::strtof(v, nullptr);
        } else if (a == "--mean-tol") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.mean_tol = std::strtof(v, nullptr);
        } else if (a == "--p99-tol") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.p99_tol = std::strtof(v, nullptr);
        } else if (a == "--top2-tol") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.top2_tol = std::strtof(v, nullptr);
        } else if (a == "--local-tie-cap") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.local_tie_cap = std::strtof(v, nullptr);
        } else if (a == "--tie-factor") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.tie_factor = std::strtof(v, nullptr);
        } else if (a == "--strict-global") {
            cfg.strict_global = true;
        } else if (a == "--dump-logits") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.dump_logits_path = v;
        } else if (a == "--compare-logits") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.compare_logits_path = v;
        } else if (a == "--dspark-replay") {
            cfg.dspark_replay = true;
        } else if (a == "--draft-model") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.draft_model_path = v;
        } else if (a == "--dspark-n-draft") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.dspark_n_draft = std::atoi(v);
        } else if (a == "--dspark-ctx-dft") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.dspark_ctx_dft = std::atoi(v);
        } else if (a == "--dump-tokens") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.dump_tokens_path = v;
        } else if (a == "--replay-tokens") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.replay_tokens_path = v;
        } else if (a == "--replay-step") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            cfg.replay_step = std::atoi(v);
        } else if (a == "--kv-type") {
            const char * v = need_val(a.c_str()); if (!v) return false;
            std::string s = v;
            if (s == "f16" || s == "F16")       cfg.kv_type = GGML_TYPE_F16;
            else if (s == "q8_0" || s == "Q8_0") cfg.kv_type = GGML_TYPE_Q8_0;
            else {
                std::fprintf(stderr, "error: invalid --kv-type '%s' (expected f16 or q8_0)\n", v);
                return false;
            }
        } else if (a == "--fresh-kv") {
            cfg.fresh_kv = true;
        } else if (a == "--quiet-ok") {
            cfg.quiet_ok = true;
        } else {
            std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
            return false;
        }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (!cfg.dump_logits_path.empty() && !cfg.compare_logits_path.empty()) {
        std::fprintf(stderr, "error: --dump-logits and --compare-logits are mutually exclusive\n");
        return false;
    }
    if (cfg.dspark_replay && cfg.draft_model_path.empty()) {
        std::fprintf(stderr, "error: --dspark-replay requires --draft-model <path>\n");
        return false;
    }
    if (cfg.dspark_replay && (!cfg.dump_logits_path.empty() || !cfg.compare_logits_path.empty())) {
        std::fprintf(stderr, "error: --dspark-replay cannot be combined with --dump-logits/--compare-logits\n");
        return false;
    }
    if (cfg.compare_logits_path.empty() && cfg.replay_tokens_path.empty() &&
        cfg.prompt_file.empty() && cfg.prompt_text.empty()) {
        std::fprintf(stderr, "error: --prompt-file or --prompt is required\n");
        return false;
    }
    if (cfg.n_tokens <= 0 || cfg.batch_m <= 0 || cfg.dspark_n_draft <= 0) {
        std::fprintf(stderr, "error: --n-tokens, --batch-m, and --dspark-n-draft must be > 0\n");
        return false;
    }
    if (cfg.max_tol < 0.0f) {
        cfg.max_tol = cfg.compare_logits_path.empty() ? 0.05f : 0.025f;
    }
    return true;
}

bool read_file_text(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: failed to open prompt file '%s'\n", path.c_str());
        return false;
    }
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return true;
}

bool write_dump(
    const std::string & path,
    const std::vector<llama_token> & prompt_tokens,
    const std::vector<llama_token> & in_tokens,
    const std::vector<float> & logits,
    int32_t n_vocab,
    int32_t batch_m) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: failed to open '%s' for writing\n", path.c_str());
        return false;
    }
    DumpHeader hdr {};
    std::memcpy(hdr.magic, DUMP_MAGIC, 4);
    hdr.version  = DUMP_VERSION;
    hdr.n_prompt = (int32_t) prompt_tokens.size();
    hdr.n_tokens = (int32_t) in_tokens.size();
    hdr.n_vocab  = n_vocab;
    hdr.batch_m  = batch_m;

    f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char *>(prompt_tokens.data()), prompt_tokens.size() * sizeof(llama_token));
    f.write(reinterpret_cast<const char *>(in_tokens.data()), in_tokens.size() * sizeof(llama_token));
    f.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
    if (!f) {
        std::fprintf(stderr, "error: failed writing logit dump '%s'\n", path.c_str());
        return false;
    }
    return true;
}

bool read_dump(
    const std::string & path,
    DumpHeader & hdr,
    std::vector<llama_token> & prompt_tokens,
    std::vector<llama_token> & in_tokens,
    std::vector<float> & logits) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: failed to open logit dump '%s'\n", path.c_str());
        return false;
    }
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, DUMP_MAGIC, 4) != 0 || hdr.version != DUMP_VERSION) {
        std::fprintf(stderr, "error: invalid logit dump header in '%s'\n", path.c_str());
        return false;
    }
    if (hdr.n_prompt <= 0 || hdr.n_tokens <= 0 || hdr.n_vocab <= 0 || hdr.batch_m <= 0) {
        std::fprintf(stderr, "error: corrupt header dimensions in '%s'\n", path.c_str());
        return false;
    }
    prompt_tokens.resize((size_t) hdr.n_prompt);
    in_tokens.resize((size_t) hdr.n_tokens);
    logits.resize((size_t) hdr.n_tokens * (size_t) hdr.n_vocab);

    f.read(reinterpret_cast<char *>(prompt_tokens.data()), prompt_tokens.size() * sizeof(llama_token));
    f.read(reinterpret_cast<char *>(in_tokens.data()), in_tokens.size() * sizeof(llama_token));
    f.read(reinterpret_cast<char *>(logits.data()), logits.size() * sizeof(float));
    if (!f) {
        std::fprintf(stderr, "error: truncated logit dump '%s'\n", path.c_str());
        return false;
    }
    return true;
}

bool write_token_dump(
    const std::string & path,
    const std::vector<llama_token> & prompt_tokens,
    const std::vector<llama_token> & gen_tokens,
    int32_t n_vocab) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: failed to open '%s' for writing\n", path.c_str());
        return false;
    }
    TokenDumpHeader hdr {};
    std::memcpy(hdr.magic, TOK_MAGIC, 4);
    hdr.version  = TOK_VERSION;
    hdr.n_prompt = (int32_t) prompt_tokens.size();
    hdr.n_tokens = (int32_t) gen_tokens.size();
    hdr.n_vocab  = n_vocab;

    f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char *>(prompt_tokens.data()), prompt_tokens.size() * sizeof(llama_token));
    f.write(reinterpret_cast<const char *>(gen_tokens.data()), gen_tokens.size() * sizeof(llama_token));
    if (!f) {
        std::fprintf(stderr, "error: failed writing token dump '%s'\n", path.c_str());
        return false;
    }
    return true;
}

bool read_token_dump(
    const std::string & path,
    TokenDumpHeader & hdr,
    std::vector<llama_token> & prompt_tokens,
    std::vector<llama_token> & gen_tokens) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: failed to open token dump '%s'\n", path.c_str());
        return false;
    }
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, TOK_MAGIC, 4) != 0 || hdr.version != TOK_VERSION) {
        std::fprintf(stderr, "error: invalid token dump header in '%s'\n", path.c_str());
        return false;
    }
    if (hdr.n_prompt <= 0 || hdr.n_tokens <= 0 || hdr.n_vocab <= 0) {
        std::fprintf(stderr, "error: corrupt token dump header in '%s'\n", path.c_str());
        return false;
    }
    prompt_tokens.resize((size_t) hdr.n_prompt);
    gen_tokens.resize((size_t) hdr.n_tokens);
    f.read(reinterpret_cast<char *>(prompt_tokens.data()), prompt_tokens.size() * sizeof(llama_token));
    f.read(reinterpret_cast<char *>(gen_tokens.data()), gen_tokens.size() * sizeof(llama_token));
    if (!f) {
        std::fprintf(stderr, "error: truncated token dump '%s'\n", path.c_str());
        return false;
    }
    return true;
}

uint64_t hash_tokens_fnv1a(const std::vector<llama_token> & toks) {
    uint64_t h = 14695981039346656037ull;
    for (llama_token t : toks) {
        uint32_t u = (uint32_t) t;
        for (int b = 0; b < 4; ++b) {
            h ^= (uint64_t) ((u >> (b * 8)) & 0xFFu);
            h *= 1099511628211ull;
        }
    }
    return h;
}

llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (logits[v] > best_v) {
            best_v = logits[v];
            best = v;
        }
    }
    return best;
}

std::string sanitize_piece(const llama_vocab * vocab, llama_token tok) {
    std::string s = common_token_to_piece(vocab, tok, true);
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\n')      out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c >= 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out.push_back((char) c);
        }
    }
    return out;
}

bool decode_batch_chunked(llama_context * ctx, common_batch & batch, int32_t n_batch) {
    for (int32_t i = 0; i < batch.size(); i += n_batch) {
        const int32_t n = std::min(n_batch, batch.size() - i);
        const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n));
        if (ret != 0) {
            std::fprintf(stderr, "error: llama_process failed (off=%d, n=%d, ret=%d)\n", i, n, ret);
            return false;
        }
    }
    llama_synchronize(ctx);
    return true;
}

bool prefill_prompt(
    llama_context * ctx,
    common_batch & batch,
    const std::vector<llama_token> & prompt_tokens,
    int32_t n_batch,
    llama_token & out_first_tok) {
    llama_memory_clear(llama_get_memory(ctx), true);
    batch.clear();
    const int32_t P = (int32_t) prompt_tokens.size();
    for (int32_t i = 0; i < P; ++i) {
        batch.add(prompt_tokens[i], i, 0, i == P - 1);
    }
    if (!decode_batch_chunked(ctx, batch, n_batch)) {
        return false;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        std::fprintf(stderr, "error: llama_get_logits_ith(-1) returned NULL after prefill\n");
        return false;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    out_first_tok = argmax_logits(logits, n_vocab);
    return true;
}

bool reset_kv_to_prompt_end(
    llama_context * ctx,
    common_batch & batch,
    const std::vector<llama_token> & prompt_tokens,
    int32_t n_batch,
    bool force_fresh_kv) {
    const int32_t P = (int32_t) prompt_tokens.size();
    auto * mem = llama_get_memory(ctx);
    if (!force_fresh_kv) {
        if (llama_memory_seq_rm(mem, 0, P, -1)) {
            return true;
        }
        std::fprintf(stderr, "note: llama_memory_seq_rm(0, %d, -1) unsupported; falling back to fresh KV + re-prefill\n", P);
    }
    llama_token dummy = 0;
    return prefill_prompt(ctx, batch, prompt_tokens, n_batch, dummy);
}

bool run_m1_greedy(
    llama_context * ctx,
    common_batch & batch,
    int32_t prompt_len,
    llama_token first_tok,
    int32_t n_tokens,
    int32_t n_vocab,
    std::vector<llama_token> & out_in_tokens,
    std::vector<float> & out_logits) {
    out_in_tokens.resize((size_t) n_tokens);
    out_logits.resize((size_t) n_tokens * (size_t) n_vocab);

    llama_token cur = first_tok;
    for (int32_t t = 0; t < n_tokens; ++t) {
        out_in_tokens[t] = cur;
        batch.clear();
        batch.add(cur, prompt_len + t, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "error: M=1 decode failed at t=%d\n", t);
            return false;
        }
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (!logits) {
            std::fprintf(stderr, "error: M=1 logits NULL at t=%d\n", t);
            return false;
        }
        std::memcpy(&out_logits[(size_t) t * (size_t) n_vocab], logits, (size_t) n_vocab * sizeof(float));
        cur = argmax_logits(logits, n_vocab);
    }
    llama_synchronize(ctx);
    return true;
}

bool run_teacher_forced_chunks(
    llama_context * ctx,
    common_batch & batch,
    int32_t prompt_len,
    const std::vector<llama_token> & in_tokens,
    int32_t batch_m,
    int32_t n_vocab,
    std::vector<float> & out_logits) {
    const int32_t N = (int32_t) in_tokens.size();
    out_logits.resize((size_t) N * (size_t) n_vocab);

    for (int32_t base = 0; base < N; base += batch_m) {
        const int32_t chunk = std::min(batch_m, N - base);
        batch.clear();
        for (int32_t j = 0; j < chunk; ++j) {
            batch.add(in_tokens[base + j], prompt_len + base + j, 0, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "error: teacher-forced M=%d decode failed at base=%d (chunk=%d)\n", batch_m, base, chunk);
            return false;
        }
        for (int32_t j = 0; j < chunk; ++j) {
            const float * logits = llama_get_logits_ith(ctx, j);
            if (!logits) {
                std::fprintf(stderr, "error: teacher-forced logits NULL at base=%d j=%d\n", base, j);
                return false;
            }
            std::memcpy(&out_logits[(size_t) (base + j) * (size_t) n_vocab], logits, (size_t) n_vocab * sizeof(float));
        }
    }
    llama_synchronize(ctx);
    return true;
}

int compare_and_report(
    const llama_vocab * vocab,
    const std::vector<float> & L_ref,
    const std::vector<float> & L_test,
    int32_t n_tokens,
    int32_t n_vocab,
    const Config & cfg,
    const char * ref_label,
    const char * test_label) {

    float   t0_max_diff     = 0.0f;
    float   worst_max_diff  = 0.0f;
    int32_t worst_t         = -1;
    float   worst_mean_diff = 0.0f;
    int32_t worst_mean_t    = -1;
    float   worst_p99_diff  = 0.0f;
    int32_t worst_p99_t     = -1;
    float   worst_top2_diff = 0.0f;
    int32_t worst_top2_t    = -1;
    int32_t n_mismatches    = 0;
    int32_t n_true_ties     = 0;
    int32_t n_bugs          = 0;
    int32_t n_tol_exceed    = 0;

    std::vector<float> all_max_diffs;
    std::vector<float> all_top2_diffs;
    std::vector<float> diffs;
    all_max_diffs.reserve((size_t) n_tokens);
    all_top2_diffs.reserve((size_t) n_tokens);
    diffs.reserve((size_t) n_vocab);

    std::printf("\n=== Logit Parity Comparison: %s (ref) vs %s (test) ===\n", ref_label, test_label);
    std::printf(
        "  n_tokens=%d  n_vocab=%d  t0_max_tol=%.6g  mean_tol=%.6g  p99_tol=%.6g  local_tie_cap=%.6g  tie_factor=%.2f%s\n",
        n_tokens, n_vocab, cfg.max_tol, cfg.mean_tol, cfg.p99_tol, cfg.local_tie_cap, cfg.tie_factor,
        cfg.strict_global ? "  [strict-global]" : "");

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float * r = &L_ref[(size_t) t * (size_t) n_vocab];
        const float * s = &L_test[(size_t) t * (size_t) n_vocab];

        llama_token top1_r = 0, top2_r = 0, top1_s = 0;
        float v1_r = -std::numeric_limits<float>::infinity();
        float v2_r = -std::numeric_limits<float>::infinity();
        float v1_s = -std::numeric_limits<float>::infinity();

        float   max_diff   = 0.0f;
        int32_t max_diff_v = 0;
        double  sum_abs    = 0.0;
        double  sum_sq     = 0.0;
        int32_t non_finite = 0;
        diffs.clear();

        for (int32_t v = 0; v < n_vocab; ++v) {
            const float rv = r[v];
            const float sv = s[v];
            if (!std::isfinite(rv) || !std::isfinite(sv)) {
                ++non_finite;
                continue;
            }
            if (rv > v1_r) {
                v2_r   = v1_r;
                top2_r = top1_r;
                v1_r   = rv;
                top1_r = v;
            } else if (rv > v2_r) {
                v2_r   = rv;
                top2_r = v;
            }
            if (sv > v1_s) {
                v1_s   = sv;
                top1_s = v;
            }
            const float d = std::fabs(sv - rv);
            diffs.push_back(d);
            if (d > max_diff) {
                max_diff   = d;
                max_diff_v = v;
            }
            sum_abs += (double) d;
            sum_sq  += (double) d * (double) d;
        }

        const int32_t n_fin     = std::max((int32_t) diffs.size(), 1);
        const float mean_diff   = (float) (sum_abs / (double) n_fin);
        const float rms_diff    = (float) std::sqrt(sum_sq / (double) n_fin);
        float p99_diff = 0.0f;
        if (!diffs.empty()) {
            const size_t p99_idx = std::min(diffs.size() - 1, (size_t) ((diffs.size() * 99) / 100));
            std::nth_element(diffs.begin(), diffs.begin() + (std::ptrdiff_t) p99_idx, diffs.end());
            p99_diff = diffs[p99_idx];
        }

        const float top2_margin = v1_r - v2_r;
        const float d_top1      = std::fabs(s[top1_r] - r[top1_r]);
        const float d_top2      = std::fabs(s[top2_r] - r[top2_r]);
        const float d_s1        = std::fabs(s[top1_s] - r[top1_s]);
        const float local_top2  = std::max({ d_top1, d_top2, d_s1 });

        all_max_diffs.push_back(max_diff);
        all_top2_diffs.push_back(local_top2);

        if (t == 0) {
            t0_max_diff = max_diff;
        }
        if (max_diff > worst_max_diff) {
            worst_max_diff = max_diff;
            worst_t        = t;
        }
        if (mean_diff > worst_mean_diff) {
            worst_mean_diff = mean_diff;
            worst_mean_t    = t;
        }
        if (p99_diff > worst_p99_diff) {
            worst_p99_diff = p99_diff;
            worst_p99_t    = t;
        }
        if (local_top2 > worst_top2_diff) {
            worst_top2_diff = local_top2;
            worst_top2_t    = t;
        }

        const bool t0_exceed     = (t == 0) && (max_diff > cfg.max_tol);
        const bool mean_exceed   = (mean_diff > cfg.mean_tol);
        const bool p99_exceed    = (p99_diff > cfg.p99_tol);
        const bool top2_exceed   = (cfg.top2_tol > 0.0f) && (local_top2 > cfg.top2_tol);
        const bool global_exceed = cfg.strict_global && (max_diff > cfg.max_tol);
        const bool tol_exceed    = (non_finite > 0) || t0_exceed || mean_exceed || p99_exceed || top2_exceed || global_exceed;
        if (tol_exceed) {
            ++n_tol_exceed;
        }

        const bool argmax_diff = (top1_r != top1_s);
        const char * status = "OK";
        if (non_finite > 0) {
            status = "BUG(NON_FINITE)";
            ++n_bugs;
        } else if (argmax_diff) {
            ++n_mismatches;
            const float ref_gap_to_s1 = v1_r - r[top1_s];
            const bool is_true_tie = (ref_gap_to_s1 <= cfg.tie_factor * local_top2) && (local_top2 < cfg.local_tie_cap);
            if (is_true_tie) {
                status = "TRUE_TIE";
                ++n_true_ties;
            } else {
                status = "BUG";
                ++n_bugs;
            }
        } else if (tol_exceed) {
            status = "TOL_EXCEED";
        }

        if (!cfg.quiet_ok || argmax_diff || tol_exceed || non_finite > 0) {
            std::printf(
                "  t=%3d | max=%.5f(v=%6d) mean=%.5f p99=%.5f top2=%.5f rms=%.5f | margin=%.5f | argmax %6d vs %6d | %s",
                t, max_diff, max_diff_v, mean_diff, p99_diff, local_top2, rms_diff, top2_margin, top1_r, top1_s, status);
            if (argmax_diff) {
                std::printf(
                    "\n        -> MISMATCH t=%d: ref_top1=%d(\"%s\") test_top1=%d(\"%s\") ref_top2=%d(\"%s\") "
                    "| top2_margin_ref=%.6f | |d[top1]|=%.6f |d[top2]|=%.6f |d[test_top1]|=%.6f => %s",
                    t,
                    top1_r, sanitize_piece(vocab, top1_r).c_str(),
                    top1_s, sanitize_piece(vocab, top1_s).c_str(),
                    top2_r, sanitize_piece(vocab, top2_r).c_str(),
                    top2_margin, d_top1, d_top2, d_s1, status);
            }
            if (non_finite > 0) {
                std::printf(" (non_finite=%d)", non_finite);
            }
            std::printf("\n");
        }
    }

    auto median_of = [](std::vector<float> v) -> float {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const float med_max_diff  = median_of(all_max_diffs);
    const float med_top2_diff = median_of(all_top2_diffs);

    const bool pass = (n_bugs == 0) && (n_tol_exceed == 0);
    std::printf(
        "\n=== SUMMARY ===\n"
        "  verdict         : %s\n"
        "  t0_max_diff     : %.6f (t0_max_tol=%.6g)\n"
        "  worst_max_diff  : %.6f (at t=%d, median=%.6f)\n"
        "  worst_mean_diff : %.6f (at t=%d, mean_tol=%.6g)\n"
        "  worst_p99_diff  : %.6f (at t=%d, p99_tol=%.6g)\n"
        "  worst_top2_diff : %.6f (at t=%d, median=%.6f, top2_tol=%.6g)\n"
        "  argmax_mismatch : %d (TRUE_TIE=%d, BUG=%d)\n"
        "  tol_exceed      : %d\n",
        pass ? "PASS" : "FAIL",
        t0_max_diff, cfg.max_tol,
        worst_max_diff, worst_t, med_max_diff,
        worst_mean_diff, worst_mean_t, cfg.mean_tol,
        worst_p99_diff, worst_p99_t, cfg.p99_tol,
        worst_top2_diff, worst_top2_t, med_top2_diff, cfg.top2_tol,
        n_mismatches, n_true_ties, n_bugs,
        n_tol_exceed);

    return pass ? 0 : 1;
}

int run_dspark_replay(
    llama_context * ctx_tgt,
    const llama_vocab * vocab,
    const std::vector<llama_token> & prompt_tokens,
    const std::vector<llama_token> & ref_gen_tokens,
    int32_t n_batch,
    int32_t req_ctx,
    const Config & cfg) {

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t P       = (int32_t) prompt_tokens.size();
    const bool    tf_mode = !ref_gen_tokens.empty();
    const int32_t target_n = tf_mode ? (int32_t) ref_gen_tokens.size() : cfg.n_tokens;

    llama_model_params dmparams = llama_model_default_params();
    dmparams.n_gpu_layers = cfg.n_gpu_layers;

    llama_model * model_dft = llama_model_load_from_file(cfg.draft_model_path.c_str(), dmparams);
    if (!model_dft) {
        std::fprintf(stderr, "error: failed to load draft model '%s'\n", cfg.draft_model_path.c_str());
        return 2;
    }

    const int32_t req_ctx_dft = (cfg.dspark_ctx_dft > 0) ? cfg.dspark_ctx_dft : req_ctx;
    const uint32_t dft_ubatch = (uint32_t) std::min<int32_t>(std::max(cfg.n_ubatch, cfg.dspark_n_draft + 1), 512);
    llama_context_params dcparams = llama_context_default_params();
    dcparams.n_ctx           = (uint32_t) req_ctx_dft;
    dcparams.n_batch         = dft_ubatch;
    dcparams.n_ubatch        = dft_ubatch;
    dcparams.n_seq_max             = 1;
    dcparams.n_outputs_max         = (uint32_t) (cfg.dspark_n_draft + 1);
    dcparams.n_outputs_max_per_seq = (uint32_t) (cfg.dspark_n_draft + 1);
    dcparams.flash_attn_type       = cfg.flash_attn;
    dcparams.type_k          = cfg.kv_type;
    dcparams.type_v          = cfg.kv_type;
    dcparams.ctx_other       = ctx_tgt;
    dcparams.no_perf         = true;

    llama_context * ctx_dft = llama_init_from_model(model_dft, dcparams);
    if (!ctx_dft) {
        std::fprintf(stderr, "error: failed to create draft llama_context\n");
        llama_model_free(model_dft);
        return 2;
    }

    common_params_speculative sparams;
    sparams.types = common_speculative_types_from_gguf(cfg.draft_model_path);
    if (sparams.types.empty() ||
        (sparams.types.size() == 1 && sparams.types[0] == COMMON_SPECULATIVE_TYPE_NONE)) {
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    }
    sparams.draft.ctx_tgt          = ctx_tgt;
    sparams.draft.ctx_dft          = ctx_dft;
    sparams.draft.n_max            = cfg.dspark_n_draft;
    sparams.draft.n_min            = 0;
    sparams.draft.p_min            = 0.0f;
    sparams.draft.probabilistic    = false;
    sparams.draft.backend_sampling = true;
    sparams.draft.cache_type_k     = cfg.kv_type;
    sparams.draft.cache_type_v     = cfg.kv_type;

    common_speculative * spec = common_speculative_init(sparams, 1);
    if (!spec) {
        std::fprintf(stderr, "error: common_speculative_init failed\n");
        llama_free(ctx_dft);
        llama_model_free(model_dft);
        return 2;
    }

    std::printf(
        "dspark-replay: mode=%s prompt_tokens=%d target_tokens=%d n_draft=%d spec_n_max=%d replay_step=%d n_ctx=%d n_ctx_dft=%d n_rs_seq=%u\n",
        tf_mode ? "teacher-forced" : "greedy-spec",
        P, target_n, cfg.dspark_n_draft, common_speculative_n_max(spec), cfg.replay_step, req_ctx, req_ctx_dft,
        (unsigned) llama_n_rs_seq(ctx_tgt));
    std::fflush(stdout);

    // 1. Prefill prompt on target + inject features into draft chunk by chunk
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    llama_memory_clear(llama_get_memory(ctx_dft), true);
    common_batch batch_tgt(ctx_tgt);

    for (int32_t i = 0; i < P; i += n_batch) {
        const int32_t n = std::min(n_batch, P - i);
        batch_tgt.clear();
        for (int32_t j = 0; j < n; ++j) {
            const bool out = (i + j == P - 1);
            batch_tgt.add(prompt_tokens[i + j], i + j, 0, out);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            std::fprintf(stderr, "error: prefill target llama_process failed at off=%d n=%d\n", i, n);
            common_speculative_free(spec);
            llama_free(ctx_dft);
            llama_model_free(model_dft);
            return 2;
        }
        if (!common_speculative_process(spec, batch_tgt)) {
            std::fprintf(stderr, "error: prefill common_speculative_process failed at off=%d n=%d\n", i, n);
            common_speculative_free(spec);
            llama_free(ctx_dft);
            llama_model_free(model_dft);
            return 2;
        }
    }
    llama_synchronize(ctx_tgt);

    const float * p_logits = llama_get_logits_ith(ctx_tgt, -1);
    if (!p_logits) {
        std::fprintf(stderr, "error: NULL prefill logits\n");
        common_speculative_free(spec);
        llama_free(ctx_dft);
        llama_model_free(model_dft);
        return 2;
    }
    llama_token prefill_first = argmax_logits(p_logits, n_vocab);
    if (tf_mode && prefill_first != ref_gen_tokens[0]) {
        std::fprintf(stderr, "note: prefill argmax differs (cur=%d vs ref=%d); teacher-forcing ref[0]\n",
                     (int) prefill_first, (int) ref_gen_tokens[0]);
    }

    common_speculative_begin(spec, 0, prompt_tokens);

    std::vector<llama_token> all_tokens = prompt_tokens;
    std::vector<llama_token> gen_tokens;
    gen_tokens.reserve((size_t) target_n + 16u);

    std::array<uint32_t, 16> pos_acc {};
    std::array<uint32_t, 16> pos_trials {};
    uint32_t n_rounds      = 0;
    uint32_t total_acc     = 0;
    uint32_t total_drafted = 0;

    llama_token id_last = tf_mode ? ref_gen_tokens[0] : prefill_first;
    int32_t     pos_next = P;
    int32_t     n_gen    = 0;

    auto * mem_tgt = llama_get_memory(ctx_tgt);
    auto * mem_dft = llama_get_memory(ctx_dft);

    while (n_gen < target_n) {
        ++n_rounds;
        llama_tokens draft;
        const int32_t rem = target_n - n_gen;
        const int32_t k_req = std::min<int32_t>(cfg.dspark_n_draft, std::max<int32_t>(0, rem - 1));

        if (k_req > 0) {
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.n_max    = k_req;
            dp.pos0     = pos_next;
            dp.id_last  = id_last;
            dp.prompt   = &all_tokens;
            dp.result   = &draft;
            dp.result_q = nullptr;
            dp.temp     = 0.0f;
            dp.seed     = LLAMA_DEFAULT_SEED;

            common_speculative_draft(spec);

            // Rollback temporary noise block written to draft KV
            if (!llama_memory_seq_rm(mem_dft, 0, pos_next, -1)) {
                std::fprintf(stderr, "error: draft llama_memory_seq_rm(0, %d, -1) failed at round %u\n", pos_next, n_rounds);
                common_speculative_free(spec);
                llama_free(ctx_dft);
                llama_model_free(model_dft);
                return 2;
            }
        }

        const int32_t k_dft = (int32_t) draft.size();
        total_drafted += (uint32_t) k_dft;

        std::vector<llama_token> tgt_argmax;
        int32_t n_acc     = 0;
        int32_t first_rej = -1;
        llama_token next_id = LLAMA_TOKEN_NULL;

        if (tf_mode) {
            // Teacher-forced comparison against exact ref_gen_tokens
            const int32_t k_cmp = std::min<int32_t>(k_dft, std::max<int32_t>(0, target_n - (n_gen + 1)));
            tgt_argmax.resize((size_t) k_cmp);
            for (int32_t j = 0; j < k_cmp; ++j) {
                tgt_argmax[j] = ref_gen_tokens[n_gen + 1 + j];
            }
            while (n_acc < k_cmp && draft[n_acc] == tgt_argmax[n_acc]) {
                ++n_acc;
            }
            if (n_acc < k_cmp) {
                first_rej = n_acc;
            }

            const int32_t stride = (cfg.replay_step > 0)
                ? std::min<int32_t>(cfg.replay_step, target_n - n_gen)
                : std::min<int32_t>(n_acc + 1, target_n - n_gen);

            batch_tgt.clear();
            for (int32_t j = 0; j < stride; ++j) {
                const llama_token tok = ref_gen_tokens[n_gen + j];
                batch_tgt.add(tok, pos_next + j, 0, j == stride - 1);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0 ||
                !common_speculative_process(spec, batch_tgt)) {
                std::fprintf(stderr, "error: teacher-forced advance failed at round %u pos=%d\n", n_rounds, pos_next);
                common_speculative_free(spec);
                llama_free(ctx_dft);
                llama_model_free(model_dft);
                return 2;
            }
            common_speculative_accept(spec, 0, (uint16_t) n_acc);

            for (int32_t j = 0; j < stride; ++j) {
                const llama_token tok = ref_gen_tokens[n_gen + j];
                gen_tokens.push_back(tok);
                all_tokens.push_back(tok);
            }

            for (int32_t j = 0; j < k_cmp && j < 16; ++j) {
                pos_trials[j]++;
                if (j < n_acc) pos_acc[j]++;
            }
            total_acc += (uint32_t) n_acc;

            std::printf("  R=%3u pos=%5d id=%6d | draft=[", n_rounds, pos_next, (int) id_last);
            for (int32_t j = 0; j < k_dft; ++j) std::printf("%s%d", j > 0 ? "," : "", (int) draft[j]);
            std::printf("] | ref=[");
            for (int32_t j = 0; j < k_cmp; ++j) std::printf("%s%d", j > 0 ? "," : "", (int) tgt_argmax[j]);
            std::printf("] | acc=%d/%d first_rej=%d", n_acc, k_cmp, first_rej);
            if (first_rej >= 0) {
                std::printf(" (dft=%d\"%s\" vs ref=%d\"%s\")",
                            (int) draft[first_rej], sanitize_piece(vocab, draft[first_rej]).c_str(),
                            (int) tgt_argmax[first_rej], sanitize_piece(vocab, tgt_argmax[first_rej]).c_str());
            }
            std::printf("\n");

            pos_next += stride;
            n_gen    += stride;
            if (n_gen < target_n) {
                id_last = ref_gen_tokens[n_gen];
            }
        } else {
            // Greedy speculative verify on target
            batch_tgt.clear();
            batch_tgt.add(id_last, pos_next, 0, true);
            for (int32_t j = 0; j < k_dft; ++j) {
                batch_tgt.add(draft[j], pos_next + 1 + j, 0, true);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0 ||
                !common_speculative_process(spec, batch_tgt)) {
                std::fprintf(stderr, "error: verify decode failed at round %u pos=%d\n", n_rounds, pos_next);
                common_speculative_free(spec);
                llama_free(ctx_dft);
                llama_model_free(model_dft);
                return 2;
            }

            tgt_argmax.resize((size_t) (k_dft + 1));
            for (int32_t j = 0; j <= k_dft; ++j) {
                const float * lg = llama_get_logits_ith(ctx_tgt, j);
                if (!lg) {
                    std::fprintf(stderr, "error: NULL verify logits at round %u j=%d\n", n_rounds, j);
                    common_speculative_free(spec);
                    llama_free(ctx_dft);
                    llama_model_free(model_dft);
                    return 2;
                }
                tgt_argmax[j] = argmax_logits(lg, n_vocab);
            }

            while (n_acc < k_dft && draft[n_acc] == tgt_argmax[n_acc]) {
                ++n_acc;
            }
            if (n_acc < k_dft) {
                first_rej = n_acc;
            }
            next_id = tgt_argmax[n_acc];

            // Rollback rejected positions in both target and draft KV
            const int32_t keep_end = pos_next + n_acc + 1;
            if (n_acc < k_dft) {
                if (!llama_memory_seq_rm(mem_tgt, 0, keep_end, -1)) {
                    std::fprintf(stderr, "error: target llama_memory_seq_rm(0, %d, -1) failed (n_rs_seq=%u)\n",
                                 keep_end, (unsigned) llama_n_rs_seq(ctx_tgt));
                    common_speculative_free(spec);
                    llama_free(ctx_dft);
                    llama_model_free(model_dft);
                    return 2;
                }
                if (!llama_memory_seq_rm(mem_dft, 0, keep_end, -1)) {
                    std::fprintf(stderr, "error: draft llama_memory_seq_rm(0, %d, -1) failed\n", keep_end);
                    common_speculative_free(spec);
                    llama_free(ctx_dft);
                    llama_model_free(model_dft);
                    return 2;
                }
            }
            common_speculative_accept(spec, 0, (uint16_t) n_acc);

            for (int32_t j = 0; j < k_dft && j < 16; ++j) {
                pos_trials[j]++;
                if (j < n_acc) pos_acc[j]++;
            }
            total_acc += (uint32_t) n_acc;

            std::printf("  R=%3u pos=%5d id=%6d | draft=[", n_rounds, pos_next, (int) id_last);
            for (int32_t j = 0; j < k_dft; ++j) std::printf("%s%d", j > 0 ? "," : "", (int) draft[j]);
            std::printf("] | tgt=[");
            for (int32_t j = 0; j <= k_dft; ++j) std::printf("%s%d", j > 0 ? "," : "", (int) tgt_argmax[j]);
            std::printf("] | acc=%d/%d first_rej=%d", n_acc, k_dft, first_rej);
            if (first_rej >= 0) {
                std::printf(" (dft=%d\"%s\" vs tgt=%d\"%s\")",
                            (int) draft[first_rej], sanitize_piece(vocab, draft[first_rej]).c_str(),
                            (int) tgt_argmax[first_rej], sanitize_piece(vocab, tgt_argmax[first_rej]).c_str());
            }
            std::printf("\n");

            gen_tokens.push_back(id_last);
            all_tokens.push_back(id_last);
            for (int32_t j = 0; j < n_acc && (int32_t) gen_tokens.size() < target_n; ++j) {
                gen_tokens.push_back(draft[j]);
                all_tokens.push_back(draft[j]);
            }
            pos_next = keep_end;
            n_gen    = (int32_t) gen_tokens.size();
            id_last  = next_id;
        }
    }

    if (!cfg.dump_tokens_path.empty()) {
        if (!write_token_dump(cfg.dump_tokens_path, prompt_tokens, gen_tokens, n_vocab)) {
            common_speculative_free(spec);
            llama_free(ctx_dft);
            llama_model_free(model_dft);
            return 2;
        }
        std::printf("Wrote token dump to %s (%zu prompt + %zu gen tokens)\n",
                    cfg.dump_tokens_path.c_str(), prompt_tokens.size(), gen_tokens.size());
    }

    const double acc_per_step = (n_rounds > 0u) ? ((double) total_acc / (double) n_rounds) : 0.0;
    const double acc_rate     = (total_drafted > 0u) ? (100.0 * (double) total_acc / (double) total_drafted) : 0.0;
    const uint64_t tok_hash   = hash_tokens_fnv1a(gen_tokens);

    std::printf(
        "\n=== DSPARK REPLAY SUMMARY ===\n"
        "  mode          : %s\n"
        "  rounds        : %u\n"
        "  tokens        : %zu\n"
        "  acc_total     : %u / %u (%.2f%%, acc/step=%.3f)\n"
        "  fnv1a64       : %016llx\n"
        "  pos_acc       : [",
        tf_mode ? "teacher-forced" : "greedy-spec",
        n_rounds, gen_tokens.size(), total_acc, total_drafted, acc_rate, acc_per_step,
        (unsigned long long) tok_hash);
    const int32_t n_pos_show = std::min<int32_t>(cfg.dspark_n_draft, 16);
    for (int32_t j = 0; j < n_pos_show; ++j) {
        std::printf("%s%u/%u(%.2f)", j > 0 ? ", " : "",
                    pos_acc[j], pos_trials[j],
                    pos_trials[j] > 0u ? ((double) pos_acc[j] / (double) pos_trials[j]) : 0.0);
    }
    std::printf("]\n");
    std::fflush(stdout);

    common_speculative_free(spec);
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }

    const bool mode_dump    = !cfg.dump_logits_path.empty();
    const bool mode_compare = !cfg.compare_logits_path.empty();
    const bool mode_dspark  = cfg.dspark_replay;
    const bool mode_replay_toks = !cfg.replay_tokens_path.empty();

    DumpHeader ref_hdr {};
    std::vector<llama_token> ref_prompt_tokens;
    std::vector<llama_token> ref_in_tokens;
    std::vector<float>       ref_logits;

    TokenDumpHeader tok_hdr {};
    std::vector<llama_token> ref_gen_tokens;

    if (mode_compare) {
        if (!read_dump(cfg.compare_logits_path, ref_hdr, ref_prompt_tokens, ref_in_tokens, ref_logits)) {
            return 2;
        }
        if (!cfg.batch_m_set) {
            cfg.batch_m = ref_hdr.batch_m;
        }
        cfg.n_tokens = ref_hdr.n_tokens;
    } else if (mode_replay_toks) {
        if (!read_token_dump(cfg.replay_tokens_path, tok_hdr, ref_prompt_tokens, ref_gen_tokens)) {
            return 2;
        }
        cfg.n_tokens = tok_hdr.n_tokens;
    }

    std::string prompt_text = cfg.prompt_text;
    if (!cfg.prompt_file.empty()) {
        if (!read_file_text(cfg.prompt_file, prompt_text)) {
            return 2;
        }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.n_gpu_layers;

    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model '%s'\n", cfg.model_path.c_str());
        llama_backend_free();
        return 2;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens;
    if (mode_compare || mode_replay_toks) {
        const int32_t expected_vocab = mode_compare ? ref_hdr.n_vocab : tok_hdr.n_vocab;
        if (expected_vocab != n_vocab) {
            std::fprintf(stderr, "error: vocab mismatch (dump=%d vs model=%d)\n", expected_vocab, n_vocab);
            llama_model_free(model);
            llama_backend_free();
            return 2;
        }
        prompt_tokens = ref_prompt_tokens;
        if (!prompt_text.empty()) {
            auto check_toks = common_tokenize(vocab, prompt_text, true, true);
            if (check_toks != prompt_tokens) {
                std::fprintf(stderr, "warning: --prompt-file tokens (%zu) differ from dump (%zu); using dump's exact prompt tokens\n",
                    check_toks.size(), prompt_tokens.size());
            }
        }
    } else {
        prompt_tokens = common_tokenize(vocab, prompt_text, true, true);
        if (prompt_tokens.empty()) {
            std::fprintf(stderr, "error: prompt tokenized to 0 tokens\n");
            llama_model_free(model);
            llama_backend_free();
            return 2;
        }
    }

    const int32_t P = (int32_t) prompt_tokens.size();
    const int32_t min_ctx = P + cfg.n_tokens + 256;
    const int32_t req_ctx = (cfg.n_ctx > 0) ? cfg.n_ctx : std::max(min_ctx, 8192);
    if (req_ctx < P + cfg.n_tokens + 16) {
        std::fprintf(stderr, "error: ctx_size (%d) too small for prompt (%d) + n_tokens (%d)\n",
            req_ctx, P, cfg.n_tokens);
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) req_ctx;
    cparams.n_batch         = (uint32_t) std::max(cfg.n_batch, std::max(cfg.batch_m, cfg.dspark_n_draft + 1));
    cparams.n_ubatch        = (uint32_t) std::max(cfg.n_ubatch, std::max(cfg.batch_m, cfg.dspark_n_draft + 1));
    cparams.n_seq_max       = 1;
    cparams.n_outputs_max   = 0;
    cparams.flash_attn_type = cfg.flash_attn;
    cparams.type_k          = cfg.kv_type;
    cparams.type_v          = cfg.kv_type;
    if (mode_dspark) {
        cparams.n_batch               = std::min<uint32_t>(cparams.n_batch, 512u);
        cparams.n_ubatch              = std::min<uint32_t>(cparams.n_ubatch, 512u);
        cparams.n_rs_seq              = (uint32_t) cfg.dspark_n_draft;
        cparams.n_outputs_max         = (uint32_t) (cfg.dspark_n_draft + 1);
        cparams.n_outputs_max_per_seq = (uint32_t) (cfg.dspark_n_draft + 1);
    }
    cparams.no_perf         = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to create llama_context\n");
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    std::printf("llama-agx-logit-parity: prompt_tokens=%d n_tokens=%d batch_m=%d n_ctx=%d n_vocab=%d\n",
        P, cfg.n_tokens, cfg.batch_m, req_ctx, n_vocab);
    std::fflush(stdout);

    common_batch batch(ctx);
    int exit_code = 0;

    if (mode_dspark) {
        exit_code = run_dspark_replay(
            ctx, vocab, prompt_tokens, ref_gen_tokens,
            (int32_t) cparams.n_batch, req_ctx, cfg);
    } else if (mode_compare) {
        llama_token first_tok = 0;
        if (!prefill_prompt(ctx, batch, prompt_tokens, (int32_t) cparams.n_batch, first_tok)) {
            exit_code = 2;
        } else {
            if (first_tok != ref_in_tokens[0]) {
                std::fprintf(stderr, "note: prefill argmax differs (test=%d vs ref=%d); still teacher-forcing exact ref tokens!\n",
                    first_tok, ref_in_tokens[0]);
            }
            std::vector<float> test_logits;
            if (!run_teacher_forced_chunks(ctx, batch, P, ref_in_tokens, cfg.batch_m, n_vocab, test_logits)) {
                exit_code = 2;
            } else {
                char ref_lbl[64], test_lbl[64];
                std::snprintf(ref_lbl, sizeof(ref_lbl), "dump(M=%d)", ref_hdr.batch_m);
                std::snprintf(test_lbl, sizeof(test_lbl), "cur(M=%d)", cfg.batch_m);
                exit_code = compare_and_report(
                    vocab, ref_logits, test_logits, cfg.n_tokens, n_vocab,
                    cfg, ref_lbl, test_lbl);
            }
        }
    } else {
        llama_token first_tok = 0;
        std::vector<llama_token> in_tokens;
        std::vector<float> logits_m1;

        if (!prefill_prompt(ctx, batch, prompt_tokens, (int32_t) cparams.n_batch, first_tok) ||
            !run_m1_greedy(ctx, batch, P, first_tok, cfg.n_tokens, n_vocab, in_tokens, logits_m1)) {
            exit_code = 2;
        } else if (mode_dump) {
            if (cfg.batch_m == 1) {
                if (!write_dump(cfg.dump_logits_path, prompt_tokens, in_tokens, logits_m1, n_vocab, 1)) {
                    exit_code = 2;
                } else {
                    std::printf("Wrote M=1 reference logit dump to %s (%d tokens x %d vocab)\n",
                        cfg.dump_logits_path.c_str(), cfg.n_tokens, n_vocab);
                }
            } else {
                std::vector<float> logits_m;
                if (!reset_kv_to_prompt_end(ctx, batch, prompt_tokens, (int32_t) cparams.n_batch, cfg.fresh_kv) ||
                    !run_teacher_forced_chunks(ctx, batch, P, in_tokens, cfg.batch_m, n_vocab, logits_m)) {
                    exit_code = 2;
                } else if (!write_dump(cfg.dump_logits_path, prompt_tokens, in_tokens, logits_m, n_vocab, cfg.batch_m)) {
                    exit_code = 2;
                } else {
                    std::printf("Wrote M=%d teacher-forced logit dump to %s (%d tokens x %d vocab)\n",
                        cfg.batch_m, cfg.dump_logits_path.c_str(), cfg.n_tokens, n_vocab);
                }
            }
        } else {
            // Mode A: single-process M=1 vs M=batch_m teacher-forced
            std::vector<float> logits_m;
            if (!reset_kv_to_prompt_end(ctx, batch, prompt_tokens, (int32_t) cparams.n_batch, cfg.fresh_kv) ||
                !run_teacher_forced_chunks(ctx, batch, P, in_tokens, cfg.batch_m, n_vocab, logits_m)) {
                exit_code = 2;
            } else {
                char test_lbl[64];
                std::snprintf(test_lbl, sizeof(test_lbl), "M=%d", cfg.batch_m);
                exit_code = compare_and_report(
                    vocab, logits_m1, logits_m, cfg.n_tokens, n_vocab,
                    cfg, "M=1", test_lbl);
            }
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return exit_code;
}
