// =============================================================================
// infer — CLI inference tool for the Tier A 1.37B 6-Language LLM
//
// Supports three modes:
//   1. Chat mode (default): interactive multi-turn REPL with chat format
//   2. --prompt "text"    : single-shot generation, prints output then exits
//   3. --stdin            : read prompts line-by-line from stdin
//
// Usage:
//   ./infer --model  checkpoints/sft_final.safetensors \
//           --config config_1b.json \
//           --vocab  vocab_10 \
//           --prompt "<|system|>You are helpful.<|user|>Hello<|assistant|>"
// =============================================================================

#include "../transformer/transformer.h"
#include "../transformer/model_config.h"
#include "../bpe/bpe_tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <iomanip>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "\n"
        << "Required:\n"
        << "  --model  PATH    path to .safetensors model\n"
        << "  --config PATH    path to config.json (e.g. config_1b.json)\n"
        << "  --vocab  DIR     path to vocab directory (vocab.txt + merges.txt)\n"
        << "  --bpe    FILE    alternative to --vocab: path to packed bpe.bin (BP2)\n"
        << "\n"
        << "Input:\n"
        << "  --prompt TEXT        single prompt, generate and exit\n"
        << "  --prompt_file PATH   read UTF-8 multiline prompt from file, generate and exit\n"
        << "  --stdin              read prompts from stdin (one per line)\n"
        << "  --score_stdin        score candidate continuations from stdin (PROMPT\\tC1\\tC2...)\n"
        << "  --score_reuse_prefix allow shared-prefix KV reuse in --score_stdin when ring-safe\n"
        << "  --strict_context     fail nonzero before prefix truncation if prompt+max_tokens > ctx\n"
        << "  (no flag)            interactive multi-turn chat REPL\n"
        << "\n"
        << "Generation:\n"
        << "  --ctx N          cap KV-cache context length (default: config max_seq_len)\n"
        << "  --max_tokens N   max new tokens  (default: 200)\n"
        << "  --temperature F  temperature     (default: 0.0 = greedy)\n"
        << "  --top_p F        top-p cutoff    (default: 0.9)\n"
        << "  --top_k N        top-k           (default: 50)\n"
        << "  --seed N         RNG seed for reproducible sampling (default: random)\n"
        << "  --rep_penalty F  repetition penalty; >1 penalises repeated tokens (default: 1.3)\n"
        << "  --rep_window N   look-back window for rep penalty (default: 64)\n"
        << "  --greedy         greedy decoding (temperature=0, rep penalty still applies)\n"
        << "  --hard_block N   ban non-special tokens seen >= N times in the window, and the\n"
        << "                   previous token (default: 0 = off; hurts legitimate repeats)\n"
        << "  --no_bos         do not prepend <|endoftext|> (training always does)\n"
        << "  --eot_marker     print <<<EOT>>> after each generation\n"
        << "  --show_probs     show top-k token probabilities at each generation step\n"
        << "  --show_probs_topk N  how many top tokens to show (default: 5)\n"
        << "\n"
        << "Chat:\n"
        << "  --chat_format    wrap prompt as <|user|>PROMPT<|assistant|>\n"
        << "  --system TEXT    system prompt text (implies --chat_format)\n"
        << "\n"
        << "Examples:\n"
        << "  ./infer --model sft.safetensors --config config_1b.json --vocab vocab_10 \\\n"
        << "          --prompt \"<|system|>You are helpful.<|user|>What is Python?<|assistant|>\" \\\n"
        << "          --max_tokens 150 --rep_penalty 1.3\n";
}

static bool g_eot_marker = false;  // --eot_marker: print <<<EOT>>> after each generation
// --hard_block N: ban any non-special token seen >= N times in the repetition
// window, and always ban the token generated one step ago. 0 = off (default).
// This is a blunt anti-loop hack for under-trained models; it also bans
// legitimate repeats ("no, no", "bye bye", ああ, repeated digits), so it must be
// opt-in and is never wanted for translation.
static int  g_hard_block = 0;
// BOS: training always prepends <|endoftext|> (encode(text, true, true)), so the
// prompt must start with it too. --no_bos turns that off.
static bool g_add_bos = true;

// Return length of the longest valid UTF-8 prefix of `s` (holding 0..3 trailing
// incomplete multi-byte bytes so streaming never splits a Kanji across flushes).
static size_t utf8_complete_prefix_len(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t need = 0;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }
        if (i + need > n) break;
        bool valid = true;
        for (size_t k = 1; k < need; ++k) {
            if (((unsigned char)s[i + k] & 0xC0) != 0x80) { valid = false; break; }
        }
        if (!valid) { i++; continue; }
        i += need;
    }
    return i;
}

// Render a single decoded byte-BPE token safely for --show_probs:
// complete UTF-8 codepoints print normally; incomplete/orphan bytes print as <xx>
// instead of U+FFFD replacement characters.
static std::string sanitize_utf8_token_display(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t need = 0;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        bool ok = (need >= 1 && i + need <= n);
        if (ok) {
            for (size_t k = 1; k < need; ++k) {
                if (((unsigned char)s[i + k] & 0xC0) != 0x80) { ok = false; break; }
            }
        }
        if (ok) {
            if (need == 1 && (c == '\n' || c == '\r')) out.push_back(' ');
            else out.append(s, i, need);
            i += need;
        } else {
            char hex[8];
            snprintf(hex, sizeof(hex), "<%02x>", (unsigned)c);
            out += hex;
            i++;
        }
    }
    return out;
}

static uint32_t safe_argmax(const std::vector<float>& logits) {
    uint32_t best = 0;
    float best_v = -1e38f;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i]) && logits[i] > best_v) {
            best_v = logits[i];
            best = (uint32_t)i;
        }
    }
    return best;
}

static void print_topk_probs(const std::vector<float>& logits,
                             float display_temp,
                             const BPEEncoder& enc,
                             int show_probs_topk) {
    if (show_probs_topk <= 0 || logits.empty()) return;
    float inv_t = (display_temp > 0.0f) ? (1.0f / display_temp) : 1.0f;
    float max_l = -1e38f;
    for (float v : logits) if (std::isfinite(v) && v > max_l) max_l = v;
    std::vector<float> probs(logits.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        float e = std::exp((logits[i] - max_l) * inv_t);
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) return;
    std::vector<std::pair<float, int>> sorted;
    sorted.reserve(64);
    for (size_t i = 0; i < probs.size(); ++i) {
        float p = (float)(probs[i] / sum);
        if (p > 1e-8f) sorted.push_back({p, (int)i});
    }
    int n = std::min(show_probs_topk, (int)sorted.size());
    std::partial_sort(sorted.begin(), sorted.begin() + n, sorted.end(),
                      [](const auto& a, const auto& b){ return a.first > b.first; });
    std::cerr << "    [";
    for (int i = 0; i < n; ++i) {
        std::string tok_str = sanitize_utf8_token_display(
            enc.decode({(uint32_t)sorted[i].second}, false));
        if (tok_str.size() > 40) {
            size_t cut = utf8_complete_prefix_len(tok_str.substr(0, 37));
            tok_str = tok_str.substr(0, cut) + "...";
        }
        size_t start = tok_str.find_first_not_of(" ");
        size_t end   = tok_str.find_last_not_of(" ");
        if (start != std::string::npos && end != std::string::npos)
            tok_str = tok_str.substr(start, end - start + 1);
        if (tok_str.empty()) tok_str = "(space)";
        std::cerr << (i > 0 ? ", " : "") << tok_str << " "
                  << std::fixed << std::setprecision(1)
                  << (sorted[i].first * 100.0f) << "%";
    }
    std::cerr << "]\n" << std::flush;
}

static bool g_strict_context = false;

static bool check_strict_context(size_t prompt_toks, int max_new_tokens, int max_ctx) {
    const size_t reserve = (max_new_tokens > 0) ? (size_t)max_new_tokens : 0u;
    const size_t total_needed = prompt_toks + reserve;
    const bool exceeds_budget = (total_needed > (size_t)max_ctx) || ((int)prompt_toks >= max_ctx);
    const bool will_truncate = ((int)prompt_toks >= max_ctx);
    std::cerr << "[infer] prompt_tokens=" << prompt_toks
              << " max_new_tokens=" << max_new_tokens
              << " ctx=" << max_ctx
              << " truncated=" << ((will_truncate && !g_strict_context) ? 1 : 0) << "\n";
    if (g_strict_context && exceeds_budget) {
        std::cerr << "[infer] ERROR (--strict_context): prompt (" << prompt_toks
                  << ") + max_tokens (" << max_new_tokens
                  << ") = " << total_needed << " exceeds ctx (" << max_ctx << ")\n";
        return false;
    }
    return true;
}

static void stream_generate(
        Transformer&          model,
        const BPEEncoder&     enc,
        const std::vector<uint32_t>& prompt_ids_in,
        const Transformer::GenerateConfig& gcfg,
        std::mt19937&         rng,
        float rep_penalty     = 1.3f,
        int   rep_window      = 64,
        bool  show_probs      = false,
        int   show_probs_topk = 5,
        bool  keep_kv         = false,
        int*  io_kv_pos       = nullptr) {

    if (prompt_ids_in.empty()) {
        std::cerr << "[infer] WARN: empty prompt, skipping generation\n";
        if (g_eot_marker) std::cout << "<<<EOT>>>\n" << std::flush;
        return;
    }

    const int max_ctx = (int)model.max_ctx();
    int kv_pos = (keep_kv && io_kv_pos) ? *io_kv_pos : 0;
    if (!keep_kv || kv_pos == 0) {
        model.reset_kv_cache();
        kv_pos = 0;
    }

    std::vector<uint32_t> prompt_ids = prompt_ids_in;
    if (kv_pos + (int)prompt_ids.size() >= max_ctx) {
        if (keep_kv && kv_pos > 0) {
            std::cerr << "[infer] WARN: context limit (" << max_ctx
                      << ") reached; resetting KV cache for this turn\n";
            model.reset_kv_cache();
            kv_pos = 0;
        }
        if ((int)prompt_ids.size() >= max_ctx) {
            std::cerr << "[infer] WARN: prompt (" << prompt_ids.size()
                      << " tokens) >= ctx (" << max_ctx << "); truncating prefix\n";
            prompt_ids.erase(prompt_ids.begin(),
                             prompt_ids.end() - (max_ctx - 1));
        }
    }

    // Process prompt tokens (fill KV cache, no output)
    std::vector<float> logits;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        model.forward_one_token(logits, (int)prompt_ids[i], kv_pos++);
    }
    if (logits.empty()) {
        if (g_eot_marker) std::cout << "<<<EOT>>>\n" << std::flush;
        return;
    }

    // Generate new tokens
    std::vector<uint32_t> generated;
    std::vector<uint32_t> recent;   // sliding window for rep penalty
    std::string pending_utf8;       // buffer for incomplete multi-byte UTF-8 pieces
    auto t_start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < gcfg.max_new_tokens; ++step) {
        uint32_t next_tok = 0;

        // ── Repetition penalty + hard-block (applied once for BOTH greedy & sampling) ──
        std::unordered_map<uint32_t, int> freq;
        for (uint32_t t : recent) freq[t]++;

        if (rep_penalty > 1.0f) {
            for (auto& [tok, cnt] : freq) {
                if (tok < (uint32_t)logits.size()) {
                    float& l = logits[tok];
                    float p = rep_penalty + (cnt - 1) * 0.2f;
                    l = (l > 0) ? l / p : l * p;
                }
            }
        }

        if (g_hard_block > 0) {
            for (auto& [tok, cnt] : freq) {
                if (cnt >= g_hard_block && tok >= 16 && tok < (uint32_t)logits.size())
                    logits[tok] = -1e30f;
            }
            if (!recent.empty() && recent.back() >= 16 && recent.back() < (uint32_t)logits.size())
                logits[recent.back()] = -1e30f;
        }

        // Show top-k probabilities in BOTH greedy and sampling modes
        if (show_probs && show_probs_topk > 0) {
            print_topk_probs(logits, (gcfg.temperature > 0.0f) ? gcfg.temperature : 1.0f,
                             enc, show_probs_topk);
        }

        if (gcfg.temperature <= 0.0f) {
            next_tok = safe_argmax(logits);
        } else {
            // Temperature + softmax (NaN-safe)
            std::vector<float> probs(logits.size(), 0.0f);
            float max_l = -1e38f;
            for (float v : logits) if (std::isfinite(v) && v > max_l) max_l = v;
            double sum = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                if (!std::isfinite(logits[i])) continue;
                float e = std::exp((logits[i] - max_l) / gcfg.temperature);
                if (std::isfinite(e)) { probs[i] = e; sum += e; }
            }
            if (!(sum > 1e-12) || !std::isfinite(sum)) {
                next_tok = safe_argmax(logits);
            } else {
                for (float& p : probs) p = (float)(p / sum);

                // Top-K
                if (gcfg.top_k > 0 && gcfg.top_k < (int)probs.size()) {
                    std::vector<int> idx(probs.size());
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + gcfg.top_k, idx.end(),
                                      [&](int a, int b){ return probs[a] > probs[b]; });
                    double s_topk = 0.0;
                    for (int i = 0; i < gcfg.top_k; ++i) s_topk += probs[idx[i]];
                    std::vector<float> topk_vals(gcfg.top_k);
                    for (int i = 0; i < gcfg.top_k; ++i) topk_vals[i] = probs[idx[i]];
                    std::fill(probs.begin(), probs.end(), 0.0f);
                    if (s_topk > 1e-12 && std::isfinite(s_topk)) {
                        for (int i = 0; i < gcfg.top_k; ++i)
                            probs[idx[i]] = (float)(topk_vals[i] / s_topk);
                    }
                }

                // Top-P (nucleus)
                if (gcfg.top_p < 1.0f) {
                    std::vector<std::pair<float,int>> sp;
                    sp.reserve(probs.size());
                    for (size_t i = 0; i < probs.size(); ++i)
                        if (probs[i] > 0.0f) sp.push_back({probs[i], (int)i});
                    std::sort(sp.begin(), sp.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                    double cum = 0.0;
                    for (auto& [p, idx] : sp) {
                        if (cum >= gcfg.top_p) probs[idx] = 0.0f;
                        cum += p;
                    }
                    double s = 0.0;
                    for (float p : probs) s += p;
                    if (s > 1e-12 && std::isfinite(s)) {
                        for (float& p : probs) p = (float)(p / s);
                    }
                }

                // Multinomial sample (NaN-safe)
                double total = 0.0;
                for (float p : probs) if (std::isfinite(p) && p > 0.0f) total += p;
                if (!(total > 1e-12) || !std::isfinite(total)) {
                    next_tok = safe_argmax(logits);
                } else {
                    std::uniform_real_distribution<double> u(0.0, 1.0);
                    double r = u(rng) * total, cum = 0.0;
                    next_tok = safe_argmax(logits);
                    for (size_t i = 0; i < probs.size(); ++i) {
                        if (probs[i] <= 0.0f) continue;
                        cum += probs[i];
                        if (r <= cum) { next_tok = (uint32_t)i; break; }
                    }
                }
            }
        }

        // Stop on EOS (feed EOS into KV cache in multi-turn mode so next turn sees <|end|>)
        if (next_tok == gcfg.eos_id) {
            if (keep_kv && kv_pos < max_ctx) {
                model.forward_one_token(logits, (int)next_tok, kv_pos++);
            }
            break;
        }

        generated.push_back(next_tok);

        // Update sliding repetition window
        recent.push_back(next_tok);
        if (rep_window > 0 && (int)recent.size() > rep_window)
            recent.erase(recent.begin());

        // Decode and stream this token (UTF-8 buffered so Kanji never splits).
        if (!show_probs) {
            pending_utf8 += enc.decode({next_tok}, false);
            size_t flush_len = utf8_complete_prefix_len(pending_utf8);
            if (flush_len > 0) {
                std::cout << pending_utf8.substr(0, flush_len) << std::flush;
                pending_utf8.erase(0, flush_len);
            }
        }

        if (kv_pos >= max_ctx) {
            std::cerr << "\n[infer] WARN: reached context limit (" << max_ctx << ")\n";
            break;
        }
        // Skip extra forward on the final token if not keeping KV cache
        if (step + 1 < gcfg.max_new_tokens || keep_kv) {
            model.forward_one_token(logits, (int)next_tok, kv_pos++);
        }
    }

    if (io_kv_pos) *io_kv_pos = kv_pos;

    if (show_probs) {
        std::string full = enc.decode(generated, false);
        size_t valid_len = utf8_complete_prefix_len(full);
        std::cout << full.substr(0, valid_len) << "\n" << std::flush;
    } else {
        if (!pending_utf8.empty()) {
            size_t valid_len = utf8_complete_prefix_len(pending_utf8);
            if (valid_len > 0) std::cout << pending_utf8.substr(0, valid_len);
        }
        std::cout << "\n" << std::flush;
    }
    if (g_eot_marker) std::cout << "<<<EOT>>>\n" << std::flush;

    // Timing
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    double tps = (elapsed > 0) ? generated.size() / elapsed : 0;
    std::cerr << "[infer] " << generated.size() << " tokens in "
              << std::fixed << std::setprecision(2) << elapsed << "s  ("
              << std::setprecision(1) << tps << " tok/s)\n";
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    // ---- Parse args --------------------------------------------------------
    std::string model_path, config_path, vocab_dir, bpe_path;
    std::string prompt_text, prompt_file, system_text;
    bool use_stdin     = false;
    bool score_stdin   = false;
    bool score_reuse_prefix = false;
    bool chat_format   = false;
    bool show_help     = false;
    bool has_seed      = false;
    uint64_t seed_val  = 0;
    uint32_t ctx_cap   = 0;
    float rep_penalty  = 1.3f;
    int   rep_window   = 64;
    bool  show_probs   = false;
    int   show_probs_topk = 5;

    Transformer::GenerateConfig gcfg;
    gcfg.max_new_tokens = 200;
    gcfg.temperature    = 0.0f;
    gcfg.top_p          = 0.9f;
    gcfg.top_k          = 50;
    gcfg.eos_id         = 4;   // <|end|>

    auto need_val = [&](const std::string& k, int& i) -> const char* {
        if (i + 1 >= argc) {
            std::cerr << "[infer] ERROR: missing value for " << k << "\n";
            std::exit(1);
        }
        return argv[++i];
    };

    try {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if      (key == "--help"  || key == "-h")  show_help = true;
            else if (key == "--model")                 model_path  = need_val(key, i);
            else if (key == "--config")                config_path = need_val(key, i);
            else if (key == "--vocab")                 vocab_dir   = need_val(key, i);
            else if (key == "--bpe")                   bpe_path    = need_val(key, i);
            else if (key == "--prompt")                prompt_text = need_val(key, i);
            else if (key == "--prompt_file")           prompt_file = need_val(key, i);
            else if (key == "--strict_context")        g_strict_context = true;
            else if (key == "--system")              { system_text = need_val(key, i); chat_format = true; }
            else if (key == "--ctx")                   ctx_cap = (uint32_t)std::stoul(need_val(key, i));
            else if (key == "--max_tokens")            gcfg.max_new_tokens = std::stoi(need_val(key, i));
            else if (key == "--temperature")           gcfg.temperature    = std::stof(need_val(key, i));
            else if (key == "--top_p")                 gcfg.top_p          = std::stof(need_val(key, i));
            else if (key == "--top_k")                 gcfg.top_k          = std::stoi(need_val(key, i));
            else if (key == "--seed")                { seed_val = std::stoull(need_val(key, i)); has_seed = true; }
            else if (key == "--rep_penalty")           rep_penalty         = std::stof(need_val(key, i));
            else if (key == "--rep_window")            rep_window          = std::stoi(need_val(key, i));
            else if (key == "--greedy")                gcfg.temperature = 0.0f;
            else if (key == "--show_probs")            show_probs = true;
            else if (key == "--show_probs_topk")       show_probs_topk = std::stoi(need_val(key, i));
            else if (key == "--chat_format")           chat_format = true;
            else if (key == "--stdin")                 use_stdin = true;
            else if (key == "--score_stdin")           score_stdin = true;
            else if (key == "--score_reuse_prefix")    score_reuse_prefix = true;
            else if (key == "--eot_marker")            g_eot_marker = true;
            else if (key == "--hard_block")            g_hard_block = std::stoi(need_val(key, i));
            else if (key == "--no_bos")                g_add_bos = false;
            else {
                std::cerr << "[infer] ERROR: unknown argument: " << key << "\n\n";
                print_usage(argv[0]);
                return 1;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[infer] ERROR: invalid CLI argument value: " << e.what() << "\n";
        return 1;
    }

    if (show_help) { print_usage(argv[0]); return 0; }

    // ---- Validate required args -------------------------------------------
    if (model_path.empty() || config_path.empty() || (vocab_dir.empty() && bpe_path.empty())) {
        std::cerr << "[infer] ERROR: --model, --config, and (--vocab or --bpe) are required\n\n";
        print_usage(argv[0]);
        return 1;
    }
    if (gcfg.max_new_tokens < 0) {
        std::cerr << "[infer] ERROR: --max_tokens must be >= 0\n";
        return 1;
    }
    // P5.03: Reject conflicting input mode combinations
    {
        int input_modes = (!prompt_text.empty() ? 1 : 0) + (!prompt_file.empty() ? 1 : 0) + (use_stdin ? 1 : 0) + (score_stdin ? 1 : 0);
        if (input_modes > 1) {
            std::cerr << "[infer] ERROR: --prompt, --prompt_file, --stdin, and --score_stdin are mutually exclusive\n";
            return 1;
        }
        if (!prompt_file.empty()) {
            std::ifstream pf(prompt_file, std::ios::binary);
            if (!pf) {
                std::cerr << "[infer] ERROR: cannot open --prompt_file: " << prompt_file << "\n";
                return 1;
            }
            std::ostringstream ss;
            ss << pf.rdbuf();
            prompt_text = ss.str();
        }
    }

    std::mt19937 rng(has_seed ? (uint32_t)seed_val : std::random_device{}());

    // ---- Load model --------------------------------------------------------
    std::cerr << "[infer] Loading config: " << config_path << "\n";
    ModelConfig cfg = ModelConfig::load(config_path);

    BPEEncoder enc;
    if (!bpe_path.empty()) {
        std::cerr << "[infer] Loading BPE binary: " << bpe_path << "\n";
        if (!enc.load_binary(bpe_path)) {
            std::cerr << "[infer] ERROR: failed to load BPE binary: " << bpe_path << "\n";
            return 1;
        }
    } else {
        std::cerr << "[infer] Loading vocab: " << vocab_dir << "\n";
        enc.load_text(vocab_dir + "/vocab.txt", vocab_dir + "/merges.txt");
    }

    if (enc.vocab_size() != cfg.vocab_size) {
        std::cerr << "[infer] ERROR: vocab_size mismatch: tokenizer=" << enc.vocab_size()
                  << " vs config=" << cfg.vocab_size << "\n";
        return 1;
    }

    // Look up special token IDs
    uint32_t sys_id  = enc.special_id("<|system|>");
    uint32_t usr_id  = enc.special_id("<|user|>");
    uint32_t ast_id  = enc.special_id("<|assistant|>");
    uint32_t end_id  = enc.special_id("<|end|>");
    gcfg.eos_id = (end_id != UINT32_MAX) ? end_id : 4u;

    std::cerr << "[infer] Loading model: " << model_path << "\n";
    Transformer model(cfg, ctx_cap);
    model.load_safetensors(model_path);
    std::cerr << "[infer] Model ready. (vocab=" << cfg.vocab_size
              << " d=" << cfg.d_model << " L=" << cfg.n_layers
              << " ctx=" << model.max_ctx() << ")\n\n";

    // ---- Helper: build prompt ids from text --------------------------------
    const uint32_t bos_id = enc.special_id("<|endoftext|>");
    auto with_bos = [&](std::vector<uint32_t> ids) {
        if (g_add_bos && bos_id != UINT32_MAX && (ids.empty() || ids.front() != bos_id))
            ids.insert(ids.begin(), bos_id);
        return ids;
    };
    auto build_prompt_ids = [&](const std::string& user_input, bool include_system_and_bos) -> std::vector<uint32_t> {
        if (!chat_format) {
            auto ids = enc.encode(user_input, false, false);
            return include_system_and_bos ? with_bos(std::move(ids)) : ids;
        }
        std::string full;
        if (include_system_and_bos && !system_text.empty() && sys_id != UINT32_MAX) {
            full += "<|system|>" + system_text;
        }
        if (usr_id != UINT32_MAX) full += "<|user|>";
        full += user_input;
        if (ast_id != UINT32_MAX) full += "<|assistant|>";
        auto ids = enc.encode(full, false, false);
        return include_system_and_bos ? with_bos(std::move(ids)) : ids;
    };

    // ---- Mode: single --prompt / --prompt_file -----------------------------
    if ((!prompt_text.empty() || !prompt_file.empty()) && !use_stdin) {
        auto ids = build_prompt_ids(prompt_text, true);
        if (!check_strict_context(ids.size(), gcfg.max_new_tokens, (int)model.max_ctx())) {
            return 2;
        }
        stream_generate(model, enc, ids, gcfg, rng, rep_penalty, rep_window, show_probs, show_probs_topk);
        return 0;
    }

    // ---- Mode: --score_stdin (candidate log-prob scoring) ------------------
    if (score_stdin) {
        auto log_prob_of = [](const std::vector<float>& lg, uint32_t tok) -> double {
            if (tok >= lg.size()) return -1e9;
            float mx = -1e38f;
            for (float v : lg) if (std::isfinite(v) && v > mx) mx = v;
            double sum = 0.0;
            for (float v : lg) if (std::isfinite(v)) sum += std::exp((double)(v - mx));
            if (!(sum > 0.0) || !std::isfinite(sum)) return -1e9;
            return (double)(lg[tok] - mx) - std::log(sum);
        };
        const int max_ctx = (int)model.max_ctx();
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            // Split by '\t': field 0 = prompt, fields 1..K = candidate continuations
            std::vector<std::string> fields;
            size_t start = 0;
            while (true) {
                size_t tab = line.find('\t', start);
                if (tab == std::string::npos) { fields.push_back(line.substr(start)); break; }
                fields.push_back(line.substr(start, tab - start));
                start = tab + 1;
            }
            if (fields.size() < 2) {
                std::cout << "\n";
                if (g_eot_marker) std::cout << "<<<EOT>>>\n";
                std::cout << std::flush;
                continue;
            }
            const std::string& prompt_s = fields[0];
            // Reject empty prefix upstream before encoding/scoring
            if (prompt_s.empty()) {
                for (size_t c = 1; c < fields.size(); ++c) {
                    if (c > 1) std::cout << "\t";
                    std::cout << "-1e9";
                }
                std::cout << "\n";
                if (g_eot_marker) std::cout << "<<<EOT>>>\n";
                std::cout << std::flush;
                continue;
            }
            auto prompt_ids = build_prompt_ids(prompt_s, true);
            if (prompt_ids.empty() || (int)prompt_ids.size() >= max_ctx - 2) {
                for (size_t c = 1; c < fields.size(); ++c) {
                    if (c > 1) std::cout << "\t";
                    std::cout << "-1e9";
                }
                std::cout << "\n";
                if (g_eot_marker) std::cout << "<<<EOT>>>\n";
                std::cout << std::flush;
                continue;
            }
            // Pre-encode all candidates and find their shared common prefix so all K candidates
            // condition on the EXACT same prefix tokens (zero BPE seam bias).
            std::vector<std::vector<uint32_t>> cand_full_ids;
            cand_full_ids.reserve(fields.size() - 1);
            size_t common_p = prompt_ids.size();
            for (size_t c = 1; c < fields.size(); ++c) {
                auto fids = build_prompt_ids(prompt_s + fields[c], true);
                size_t cp = 0;
                while (cp < common_p && cp < fids.size() && prompt_ids[cp] == fids[cp]) ++cp;
                common_p = cp;
                cand_full_ids.push_back(std::move(fids));
            }
            if (common_p == 0) {
                for (size_t c = 1; c < fields.size(); ++c) {
                    if (c > 1) std::cout << "\t";
                    std::cout << "-1e9";
                }
                std::cout << "\n";
                if (g_eot_marker) std::cout << "<<<EOT>>>\n";
                std::cout << std::flush;
                continue;
            }

            // PLAN_03 §4: Reference path resets KV cache and prefills independently per candidate
            // so local SWA ring buffers (pos % swa_window) can never leak across candidates.
            // Shared-prefix reuse is permitted ONLY when explicitly requested AND provably ring-safe
            // (no candidate writes a suffix token at pos >= swa_window).
            bool can_reuse_prefix = false;
            if (score_reuse_prefix) {
                bool ring_overwrite_possible = false;
                if (cfg.swa_window > 0) {
                    for (const auto& full_ids : cand_full_ids) {
                        if (full_ids.size() > common_p + 1 && (int)full_ids.size() < max_ctx) {
                            const size_t max_write_pos = full_ids.size() - 2;
                            if (max_write_pos >= (size_t)cfg.swa_window) {
                                ring_overwrite_possible = true;
                                break;
                            }
                        }
                    }
                }
                can_reuse_prefix = !ring_overwrite_possible;
            }

            std::vector<float> shared_base_logits;
            if (can_reuse_prefix) {
                model.reset_kv_cache();
                for (size_t i = 0; i < common_p; ++i) {
                    model.forward_one_token(shared_base_logits, (int)prompt_ids[i], (int)i);
                }
            }

            std::vector<float> step_logits;
            for (size_t ci = 0; ci < cand_full_ids.size(); ++ci) {
                const auto& full_ids = cand_full_ids[ci];
                double lp = -1e9;
                if (full_ids.size() > common_p && (int)full_ids.size() < max_ctx) {
                    if (can_reuse_prefix) {
                        lp = log_prob_of(shared_base_logits, full_ids[common_p]);
                    } else {
                        // Independent candidate prefill (reference path)
                        model.reset_kv_cache();
                        std::vector<float> base_logits;
                        for (size_t i = 0; i < common_p; ++i) {
                            model.forward_one_token(base_logits, (int)full_ids[i], (int)i);
                        }
                        lp = log_prob_of(base_logits, full_ids[common_p]);
                    }
                    int kv_pos = (int)common_p;
                    for (size_t t = common_p; t + 1 < full_ids.size(); ++t) {
                        model.forward_one_token(step_logits, (int)full_ids[t], kv_pos++);
                        lp += log_prob_of(step_logits, full_ids[t + 1]);
                    }
                }
                if (ci > 0) std::cout << "\t";
                std::cout << std::fixed << std::setprecision(6) << lp;
            }
            std::cout << "\n";
            if (g_eot_marker) std::cout << "<<<EOT>>>\n";
            std::cout << std::flush;
        }
        return 0;
    }

    // ---- Mode: --stdin -----------------------------------------------------
    if (use_stdin) {
        std::string line;
        int idx = 0;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::cerr << "[infer] Prompt " << ++idx << ": " << line.substr(0, 60)
                      << (line.size() > 60 ? "..." : "") << "\n";
            auto ids = build_prompt_ids(line, true);
            if (!check_strict_context(ids.size(), gcfg.max_new_tokens, (int)model.max_ctx())) {
                return 2;
            }
            stream_generate(model, enc, ids, gcfg, rng, rep_penalty, rep_window, show_probs, show_probs_topk);
        }
        return 0;
    }

    // ---- Mode: interactive multi-turn chat REPL ----------------------------
    chat_format = true;
    std::cerr << "============================================================\n";
    std::cerr << "  Tier A 1.37B 6-Lang LLM — Interactive Chat\n";
    std::cerr << "  Model: " << model_path << "\n";
    if (!system_text.empty())
        std::cerr << "  System: " << system_text << "\n";
    std::cerr << "  Commands: /quit  /reset  /greedy  /sample  /temp F\n";
    std::cerr << "============================================================\n\n";

    std::string line;
    int turn = 0;
    int repl_kv_pos = 0;
    while (true) {
        std::cerr << "User> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        // In-chat commands
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            model.reset_kv_cache();
            repl_kv_pos = 0;
            turn = 0;
            std::cerr << "[reset conversation]\n";
            continue;
        }
        if (line == "/greedy")  { gcfg.temperature = 0.0f;  std::cerr << "[greedy mode]\n"; continue; }
        if (line == "/sample")  { gcfg.temperature = 0.8f;  std::cerr << "[sampling mode]\n"; continue; }
        if (line.rfind("/temp ", 0) == 0) {
            try {
                float t = std::stof(line.substr(6));
                if (!std::isfinite(t) || t < 0.0f) {
                    std::cerr << "[invalid temperature; must be >= 0]\n";
                } else {
                    gcfg.temperature = t;
                    std::cerr << "[temperature = " << gcfg.temperature << "]\n";
                }
            } catch (const std::exception&) {
                std::cerr << "[invalid temperature value]\n";
            }
            continue;
        }

        auto ids = build_prompt_ids(line, /*include_system_and_bos=*/(repl_kv_pos == 0));
        std::cerr << "Assistant> ";
        stream_generate(model, enc, ids, gcfg, rng, rep_penalty, rep_window,
                        show_probs, show_probs_topk, /*keep_kv=*/true, &repl_kv_pos);
        ++turn;
    }

    std::cerr << "\n[bye]\n";
    return 0;
}
