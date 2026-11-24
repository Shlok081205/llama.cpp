#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

static std::vector<uint8_t> read_bin(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open input %s\n", path);
        std::exit(2);
    }
    f.seekg(0, std::ios::end);
    size_t sz = (size_t) f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        f.read(reinterpret_cast<char *>(buf.data()), sz);
    }
    return buf;
}

// MOSAIC_KV_TYPE_K / MOSAIC_KV_TYPE_V (e.g. f16, q8_0, q5_1): KV-cache type for cache-quantization tests.
// Unset keeps the default f16 cache, so existing scores do not change.
static void apply_kv_env(llama_context_params & c) {
    auto parse = [](const char * name, ggml_type & out) {
        const char * v = std::getenv(name);
        if (!v || !*v) {
            return;
        }
        for (int t = 0; t < GGML_TYPE_COUNT; t++) {
            const char * n = ggml_type_name((ggml_type) t);
            if (n && std::strcmp(n, v) == 0) {
                out = (ggml_type) t;
                return;
            }
        }
        std::fprintf(stderr, "unknown %s=%s\n", name, v);
        std::exit(2);
    };
    const bool set = std::getenv("MOSAIC_KV_TYPE_K") || std::getenv("MOSAIC_KV_TYPE_V");
    parse("MOSAIC_KV_TYPE_K", c.type_k);
    parse("MOSAIC_KV_TYPE_V", c.type_v);
    if (set) {
        // a quantized V cache needs flash attention; use it for f16 too so the runs compare like for like
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
}

static void write_bin(const char * path, const void * data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open output %s\n", path);
        std::exit(2);
    }
    if (nbytes > 0) {
        f.write(reinterpret_cast<const char *>(data), nbytes);
    }
}

static int run_backend_ops(
    ggml_backend_t backend,
    const char * label,
    enum ggml_type w_type,
    int64_t N,
    int64_t K,
    int64_t M,
    const std::vector<uint8_t> & w_raw,
    const std::vector<uint8_t> & x_raw,
    const std::vector<uint8_t> & ids_raw,
    int64_t n_ids,
    const std::string & prefix) {

    const size_t n_tensors = 8;
    struct ggml_init_params ip = {
        ggml_tensor_overhead() * n_tensors + ggml_graph_overhead(),
        nullptr,
        true
    };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * W   = ggml_new_tensor_2d(ctx, w_type, K, N);
    ggml_tensor * X   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * IDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);

    ggml_tensor * Y_mm = ggml_mul_mat(ctx, W, X);
    ggml_tensor * Y_gr = ggml_get_rows(ctx, W, IDS);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y_mm);
    ggml_build_forward_expand(gf, Y_gr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::fprintf(stderr, "[%s] Failed to allocate ctx tensors\n", label);
        return 3;
    }

    ggml_backend_tensor_set(W,   w_raw.data(),   0, w_raw.size());
    ggml_backend_tensor_set(X,   x_raw.data(),   0, x_raw.size());
    ggml_backend_tensor_set(IDS, ids_raw.data(), 0, ids_raw.size());

    enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[%s] ggml_backend_graph_compute failed (%d)\n", label, (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 4;
    }

    std::vector<float> y_mm(N * M);
    std::vector<float> y_gr(K * n_ids);
    ggml_backend_tensor_get(Y_mm, y_mm.data(), 0, y_mm.size() * sizeof(float));
    ggml_backend_tensor_get(Y_gr, y_gr.data(), 0, y_gr.size() * sizeof(float));

    write_bin((prefix + "_" + label + "_mm.bin").c_str(), y_mm.data(), y_mm.size() * sizeof(float));
    write_bin((prefix + "_" + label + "_gr.bin").c_str(), y_gr.data(), y_gr.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}

static int cmd_ggml_test(int argc, char ** argv) {
    if (argc < 10) {
        std::fprintf(stderr, "Usage: %s ggml-test <type_id> <N> <K> <M> <w.bin> <x.bin> <ids.bin> <out_prefix>\n", argv[0]);
        return 1;
    }
    enum ggml_type w_type = (enum ggml_type) std::atoi(argv[2]);
    int64_t N = std::atoll(argv[3]);
    int64_t K = std::atoll(argv[4]);
    int64_t M = std::atoll(argv[5]);
    auto w_raw   = read_bin(argv[6]);
    auto x_raw   = read_bin(argv[7]);
    auto ids_raw = read_bin(argv[8]);
    std::string prefix = argv[9];

    ggml_backend_load_all_from_path("/home/murasame/.local/lib");
    ggml_backend_t cpu  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t cuda = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!cpu || !cuda) {
        std::fprintf(stderr, "Missing backend cpu=%p cuda=%p\n", (void*)cpu, (void*)cuda);
        return 2;
    }

    const auto * traits = ggml_get_type_traits(w_type);
    if (!traits || !traits->to_float) {
        std::fprintf(stderr, "No to_float traits for type %d\n", (int) w_type);
        return 2;
    }
    std::vector<float> deq(N * K);
    traits->to_float(w_raw.data(), deq.data(), N * K);
    write_bin((prefix + "_deq.bin").c_str(), deq.data(), deq.size() * sizeof(float));

    int64_t n_ids = (int64_t)(ids_raw.size() / sizeof(int32_t));
    int rc = run_backend_ops(cpu,  "cpu",  w_type, N, K, M, w_raw, x_raw, ids_raw, n_ids, prefix);
    if (rc != 0) return rc;
    rc     = run_backend_ops(cuda, "cuda", w_type, N, K, M, w_raw, x_raw, ids_raw, n_ids, prefix);

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    return rc;
}

static int cmd_llama_logits(int argc, char ** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "Usage: %s llama-logits <gguf> <ngl> <tokens_csv> <mode:batch|seq> <out.bin>\n", argv[0]);
        return 1;
    }
    const char * gguf_path = argv[2];
    int32_t ngl            = std::atoi(argv[3]);
    std::string tok_csv    = argv[4];
    std::string mode       = argv[5];
    const char * out_path  = argv[6];

    std::vector<llama_token> tokens;
    std::stringstream ss(tok_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) tokens.push_back(std::atoi(item.c_str()));
    }

    ggml_backend_load_all_from_path("/home/murasame/.local/lib");
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model %s\n", gguf_path);
        return 2;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = std::max<uint32_t>(512, (uint32_t) tokens.size() + 64);
    cparams.n_batch  = std::max<uint32_t>(64,  (uint32_t) tokens.size());
    cparams.n_ubatch = cparams.n_batch;
    apply_kv_env(cparams);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    std::vector<float> all_logits;
    all_logits.reserve(tokens.size() * (size_t) n_vocab);

    if (mode == "seq") {
        // Feeds one token at a time (M=1 decode / mmvq path on every step).
        for (size_t i = 0; i < tokens.size(); ++i) {
            llama_batch batch = llama_batch_init(1, 0, 1);
            batch.n_tokens    = 1;
            batch.token[0]    = tokens[i];
            batch.pos[0]      = (llama_pos) i;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]   = 1;
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "llama_decode seq failed at step %zu\n", i);
                llama_batch_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 4;
            }
            const float * l = llama_get_logits_ith(ctx, 0);
            all_logits.insert(all_logits.end(), l, l + n_vocab);
            llama_batch_free(batch);
        }
    } else {
        llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
        batch.n_tokens = (int32_t) tokens.size();
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            batch.token[i]    = tokens[i];
            batch.pos[i]      = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode batch failed\n");
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 4;
        }
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            all_logits.insert(all_logits.end(), l, l + n_vocab);
        }
        llama_batch_free(batch);
    }

    write_bin(out_path, all_logits.data(), all_logits.size() * sizeof(float));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int cmd_llama_score(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s llama-score <gguf> <ngl> <in_reqs.bin> <out_scores.bin>\n", argv[0]);
        return 1;
    }
    const char * gguf_path = argv[2];
    int32_t ngl            = std::atoi(argv[3]);
    const char * in_path   = argv[4];
    const char * out_path  = argv[5];

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Failed to open %s\n", in_path);
        return 2;
    }
    int32_t n_reqs = 0, n_choices = 0;
    fin.read(reinterpret_cast<char *>(&n_reqs), sizeof(int32_t));
    fin.read(reinterpret_cast<char *>(&n_choices), sizeof(int32_t));
    std::vector<int32_t> choice_ids(n_choices);
    if (n_choices > 0) {
        fin.read(reinterpret_cast<char *>(choice_ids.data()), n_choices * sizeof(int32_t));
    }

    struct ScoreReq {
        int32_t seq_len;
        int32_t n_targets;
        int32_t target_pos_start;
        int32_t flags;
        std::vector<int32_t> tokens;
        std::vector<int32_t> targets;
    };
    std::vector<ScoreReq> reqs(n_reqs);
    int32_t max_seq_len = 1;
    for (int32_t r = 0; r < n_reqs; ++r) {
        auto & q = reqs[r];
        fin.read(reinterpret_cast<char *>(&q.seq_len), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.n_targets), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.target_pos_start), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.flags), sizeof(int32_t));
        q.tokens.resize(q.seq_len);
        q.targets.resize(q.n_targets);
        if (q.seq_len > 0) fin.read(reinterpret_cast<char *>(q.tokens.data()), q.seq_len * sizeof(int32_t));
        if (q.n_targets > 0) fin.read(reinterpret_cast<char *>(q.targets.data()), q.n_targets * sizeof(int32_t));
        if (q.seq_len > max_seq_len) max_seq_len = q.seq_len;
    }
    if (!fin) {
        std::fprintf(stderr, "Malformed input binary %s\n", in_path);
        return 2;
    }

    ggml_backend_load_all_from_path("/home/murasame/.local/lib");
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model %s\n", gguf_path);
        return 2;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t batch_cap = std::max<int32_t>(512, max_seq_len);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = (uint32_t) std::max<int32_t>(1024, max_seq_len + 64);
    cparams.n_batch       = (uint32_t) batch_cap;
    cparams.n_ubatch      = (uint32_t) batch_cap;
    apply_kv_env(cparams);
    cparams.n_outputs_max = (uint32_t) batch_cap;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) {
        std::fprintf(stderr, "Failed to open output %s\n", out_path);
        llama_free(ctx);
        llama_model_free(model);
        return 3;
    }

    llama_batch batch = llama_batch_init(batch_cap, 0, 1);
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t r = 0; r < n_reqs; ++r) {
        if (r > 0) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        const auto & q = reqs[r];
        batch.n_tokens = q.seq_len;
        for (int32_t i = 0; i < q.seq_len; ++i) {
            batch.token[i]     = q.tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 0;
        }
        for (int32_t k = 0; k < q.n_targets; ++k) {
            const int32_t p = q.target_pos_start + k;
            if (p < 0 || p >= q.seq_len) {
                std::fprintf(stderr, "Invalid target pos %d for seq_len %d at req %d\n", p, q.seq_len, r);
                llama_batch_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 4;
            }
            batch.logits[p] = 1;
        }
        if ((q.flags & 1) && q.seq_len > 0) {
            batch.logits[q.seq_len - 1] = 1;
        }

        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at req %d (seq_len=%d)\n", r, q.seq_len);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 4;
        }

        double sum_nll = 0.0;
        if (q.n_targets > 0) {
            #pragma omp parallel for reduction(+:sum_nll) schedule(static) if(q.n_targets >= 8)
            for (int32_t k = 0; k < q.n_targets; ++k) {
                const float * lg = llama_get_logits_ith(ctx, q.target_pos_start + k);
                float max_v = lg[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (lg[v] > max_v) max_v = lg[v];
                }
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    sum_exp += (double) std::exp(lg[v] - max_v);
                }
                const double log_z = (double) max_v + std::log(sum_exp);
                const int32_t tgt = q.targets[k];
                sum_nll += (log_z - (double) lg[tgt]);
            }
        }

        std::vector<float> ch_logits(n_choices, 0.0f);
        if ((q.flags & 1) && n_choices > 0 && q.seq_len > 0) {
            const float * last_lg = llama_get_logits_ith(ctx, q.seq_len - 1);
            for (int32_t c = 0; c < n_choices; ++c) {
                const int32_t cid = choice_ids[c];
                ch_logits[c] = (cid >= 0 && cid < n_vocab) ? last_lg[cid] : -1e9f;
            }
        }

        fout.write(reinterpret_cast<const char *>(&sum_nll), sizeof(double));
        if (n_choices > 0) {
            fout.write(reinterpret_cast<const char *>(ch_logits.data()), n_choices * sizeof(float));
        }
        if ((r + 1) % 200 == 0 || r + 1 == n_reqs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[llama-score] %d/%d done (%.2fs)\n", r + 1, n_reqs, sec);
        }
    }

    llama_batch_free(batch);
    fout.close();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// llama-topk: full-vocab log-probs of given candidate tokens at given positions, for a true
// KL(teacher || model) over the teacher's top-K (+ tail) instead of an NLL difference on samples.
//   in:  int32 n_reqs, int32 K; per request: int32 seq_len, int32 n_pos, int32 pos_start,
//        int32 tokens[seq_len], int32 cand[n_pos * K]
//   out: per request, per position: float logp[K], float max_logp (max over the whole vocab)
static int cmd_llama_topk(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s llama-topk <gguf> <ngl> <in.bin> <out.bin>\n", argv[0]);
        return 1;
    }
    const char * gguf_path = argv[2];
    int32_t ngl            = std::atoi(argv[3]);
    std::ifstream fin(argv[4], std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Failed to open %s\n", argv[4]);
        return 2;
    }
    int32_t n_reqs = 0, K = 0;
    fin.read(reinterpret_cast<char *>(&n_reqs), sizeof(int32_t));
    fin.read(reinterpret_cast<char *>(&K), sizeof(int32_t));
    struct Req {
        int32_t seq_len, n_pos, pos_start;
        std::vector<int32_t> tokens, cand;
    };
    std::vector<Req> reqs(n_reqs);
    int32_t max_seq_len = 1;
    for (auto & q : reqs) {
        fin.read(reinterpret_cast<char *>(&q.seq_len), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.n_pos), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.pos_start), sizeof(int32_t));
        q.tokens.resize(q.seq_len);
        q.cand.resize((size_t) q.n_pos * K);
        fin.read(reinterpret_cast<char *>(q.tokens.data()), q.seq_len * sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(q.cand.data()), q.cand.size() * sizeof(int32_t));
        if (q.pos_start < 0 || q.pos_start + q.n_pos > q.seq_len) {
            std::fprintf(stderr, "Invalid positions [%d, %d) for seq_len %d\n", q.pos_start, q.pos_start + q.n_pos, q.seq_len);
            return 2;
        }
        max_seq_len = std::max(max_seq_len, q.seq_len);
    }
    if (!fin) {
        std::fprintf(stderr, "Malformed input binary %s\n", argv[4]);
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model %s\n", gguf_path);
        return 2;
    }
    const int32_t n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t batch_cap = std::max<int32_t>(512, max_seq_len);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = (uint32_t) std::max<int32_t>(1024, max_seq_len + 64);
    cparams.n_batch       = (uint32_t) batch_cap;
    cparams.n_ubatch      = (uint32_t) batch_cap;
    apply_kv_env(cparams);
    cparams.n_outputs_max = (uint32_t) batch_cap;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 3;
    }
    std::ofstream fout(argv[5], std::ios::binary);
    llama_batch batch = llama_batch_init(batch_cap, 0, 1);
    auto t0 = std::chrono::steady_clock::now();
    int rc = 0;
    for (int32_t r = 0; r < n_reqs && rc == 0; ++r) {
        if (r > 0) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        const auto & q = reqs[r];
        batch.n_tokens = q.seq_len;
        for (int32_t i = 0; i < q.seq_len; ++i) {
            batch.token[i]     = q.tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i >= q.pos_start && i < q.pos_start + q.n_pos) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at req %d (seq_len=%d)\n", r, q.seq_len);
            rc = 4;
            break;
        }
        std::vector<float> out((size_t) q.n_pos * (K + 1));
        #pragma omp parallel for schedule(static) if(q.n_pos >= 8)
        for (int32_t k = 0; k < q.n_pos; ++k) {
            const float * lg = llama_get_logits_ith(ctx, q.pos_start + k);
            float max_v = lg[0];
            for (int32_t v = 1; v < n_vocab; ++v) max_v = std::max(max_v, lg[v]);
            double sum_exp = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) sum_exp += std::exp((double) lg[v] - max_v);
            const double log_z = (double) max_v + std::log(sum_exp);
            float * o = out.data() + (size_t) k * (K + 1);
            for (int32_t j = 0; j < K; ++j) {
                const int32_t c = q.cand[(size_t) k * K + j];
                o[j] = (c >= 0 && c < n_vocab) ? (float) (lg[c] - log_z) : -1e30f;
            }
            o[K] = (float) (max_v - log_z);
        }
        fout.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(float));
        if ((r + 1) % 50 == 0 || r + 1 == n_reqs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[llama-topk] %d/%d done (%.1fs)\n", r + 1, n_reqs, sec);
        }
    }
    llama_batch_free(batch);
    fout.close();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}

// llama-selftopk: the model's own top-K next-token distribution at given positions (a teacher
// cache built from a GGUF, e.g. to distill a draft model toward the quantized target).
//   in:  int32 n_reqs, int32 K; per request: int32 seq_len, int32 n_pos, int32 pos_start, int32 tokens[seq_len]
//   out: per request, per position: int32 ids[K] (most likely first), float logp[K] (full-vocab log-softmax)
static int cmd_llama_selftopk(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s llama-selftopk <gguf> <ngl> <in.bin> <out.bin>\n", argv[0]);
        return 1;
    }
    std::ifstream fin(argv[4], std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Failed to open %s\n", argv[4]);
        return 2;
    }
    int32_t n_reqs = 0, K = 0;
    fin.read(reinterpret_cast<char *>(&n_reqs), sizeof(int32_t));
    fin.read(reinterpret_cast<char *>(&K), sizeof(int32_t));
    struct Req { int32_t seq_len, n_pos, pos_start; std::vector<int32_t> tokens; };
    std::vector<Req> reqs(n_reqs);
    int32_t max_seq_len = 1;
    for (auto & q : reqs) {
        fin.read(reinterpret_cast<char *>(&q.seq_len), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.n_pos), sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(&q.pos_start), sizeof(int32_t));
        q.tokens.resize(q.seq_len);
        fin.read(reinterpret_cast<char *>(q.tokens.data()), q.seq_len * sizeof(int32_t));
        if (q.pos_start < 0 || q.pos_start + q.n_pos > q.seq_len) {
            std::fprintf(stderr, "Invalid positions [%d, %d) for seq_len %d\n", q.pos_start, q.pos_start + q.n_pos, q.seq_len);
            return 2;
        }
        max_seq_len = std::max(max_seq_len, q.seq_len);
    }
    if (!fin || K <= 0) {
        std::fprintf(stderr, "Malformed input binary %s\n", argv[4]);
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = std::atoi(argv[3]);
    llama_model * model = llama_model_load_from_file(argv[2], mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model %s\n", argv[2]);
        return 2;
    }
    const int32_t n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t batch_cap = std::max<int32_t>(512, max_seq_len);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = (uint32_t) std::max<int32_t>(1024, max_seq_len + 64);
    cparams.n_batch       = (uint32_t) batch_cap;
    cparams.n_ubatch      = (uint32_t) batch_cap;
    apply_kv_env(cparams);
    cparams.n_outputs_max = (uint32_t) batch_cap;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 3;
    }
    std::ofstream fout(argv[5], std::ios::binary);
    llama_batch batch = llama_batch_init(batch_cap, 0, 1);
    auto t0 = std::chrono::steady_clock::now();
    int rc = 0;
    for (int32_t r = 0; r < n_reqs && rc == 0; ++r) {
        if (r > 0) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        const auto & q = reqs[r];
        batch.n_tokens = q.seq_len;
        for (int32_t i = 0; i < q.seq_len; ++i) {
            batch.token[i]     = q.tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i >= q.pos_start && i < q.pos_start + q.n_pos) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at req %d (seq_len=%d)\n", r, q.seq_len);
            rc = 4;
            break;
        }
        std::vector<int32_t> ids((size_t) q.n_pos * K);
        std::vector<float>   lps((size_t) q.n_pos * K);
        #pragma omp parallel for schedule(dynamic, 4) if(q.n_pos >= 8)
        for (int32_t k = 0; k < q.n_pos; ++k) {
            const float * lg = llama_get_logits_ith(ctx, q.pos_start + k);
            float max_v = lg[0];
            for (int32_t v = 1; v < n_vocab; ++v) max_v = std::max(max_v, lg[v]);
            double sum_exp = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) sum_exp += std::exp((double) lg[v] - max_v);
            const double log_z = (double) max_v + std::log(sum_exp);
            std::vector<int32_t> idx(n_vocab);
            for (int32_t v = 0; v < n_vocab; ++v) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
            for (int32_t j = 0; j < K; ++j) {
                ids[(size_t) k * K + j] = idx[j];
                lps[(size_t) k * K + j] = (float) (lg[idx[j]] - log_z);
            }
        }
        for (int32_t k = 0; k < q.n_pos; ++k) {
            fout.write(reinterpret_cast<const char *>(&ids[(size_t) k * K]), K * sizeof(int32_t));
            fout.write(reinterpret_cast<const char *>(&lps[(size_t) k * K]), K * sizeof(float));
        }
        if ((r + 1) % 100 == 0 || r + 1 == n_reqs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[llama-selftopk] %d/%d done (%.1fs)\n", r + 1, n_reqs, sec);
        }
    }
    llama_batch_free(batch);
    fout.close();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <ggml-test|llama-logits|llama-score|llama-topk|llama-selftopk> ...\n", argv[0]);
        return 1;
    }
    if (std::string(argv[1]) == "llama-selftopk") return cmd_llama_selftopk(argc, argv);
    std::string cmd = argv[1];
    if (cmd == "ggml-test") return cmd_ggml_test(argc, argv);
    if (cmd == "llama-logits") return cmd_llama_logits(argc, argv);
    if (cmd == "llama-score") return cmd_llama_score(argc, argv);
    if (cmd == "llama-topk") return cmd_llama_topk(argc, argv);
    std::fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
    return 1;
}
