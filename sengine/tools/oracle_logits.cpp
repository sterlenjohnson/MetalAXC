// Dev oracle: per-position top-k logits from upstream llama.cpp.
// Not part of the engine; built against ~/Projects/llama-upstream.
//
//   oracle_logits MODEL.gguf "text" [k]
//
// Prints one line per position: pos, then k "id:logit" pairs.

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Dumps the RMS of every wide residual ADD (the hyper-connection combines are
// the only [8192] adds in the qwen4exp graph besides the PLE ones), in graph
// evaluation order.
static bool layer_of(const char *name, int *il) {
    const char *dash = nullptr;
    for (const char *p = name; *p; p++) {
        if (*p == '-' && p[1] >= '0' && p[1] <= '9') dash = p;
    }
    if (dash == nullptr) return false;
    *il = atoi(dash + 1);
    return true;
}

static bool wanted(const char *name, int max_layer) {
    static const char *const PREFIX[] = {
        "l_last", "model.input_embed", "hc_inject", "hc_mixed", "hc_gate", "hc_norm", "ffn_out",
        "linear_attn_qkv_mixed", "z", "conv_output_raw", "conv_output_silu",
        "kqv_out", "linear_attn_out", "Qcur", "Kcur", "Vcur", "attn_output",
        "ple_embd", "gate_sigmoid", "attn_pregate", "kqv", "attn_gated",
    };
    int il = -1;
    if (!layer_of(name, &il) || il > max_layer) return false;
    for (size_t i = 0; i < sizeof(PREFIX) / sizeof(PREFIX[0]); i++) {
        const size_t len = std::strlen(PREFIX[i]);
        if (std::strncmp(name, PREFIX[i], len) == 0 &&
            (name[len] == '-' || name[len] == '\0')) {
            return true;
        }
    }
    return false;
}
// Dumps RMS of selected named tensors in the qwen4exp graph. Node data is
// only readable after compute, so ask-time forces the node as an output.
static bool eval_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    int *counter = (int *) user_data;
    const char *name = t->name ? t->name : "";
    // the low-rank vector after silu is unnamed: pick it out by shape
    const bool want = wanted(name, 12) || (t->ne[0] == 256 && t->ne[1] == 1 && t->ne[2] == 1);
    if (ask) {
        return true;   // force it as a graph output so we can read it later
    }
    const float *d = (const float *) t->data;
    const size_t n = (size_t) t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        s += (double) d[i] * d[i];
    }
    fprintf(stderr, "ORACLE %-28s n=%-6zu rms=%.6g  v0=%.4g v1=%.4g v2=%.4g v3=%.4g\n",
            name, n, std::sqrt(s / n), (double) d[0], (double) d[1], (double) d[2], (double) d[3]);
    if (t->ne[0] == 256 && t->ne[1] == 1 && t->ne[2] == 1) {
        fprintf(stderr, "SMALL %s", name);
        for (size_t i = 0; i < n; i++) fprintf(stderr, " %.9g", (double) d[i]);
        fprintf(stderr, "\n");
    }
    if (std::strncmp(name, "l_last-", 7) == 0 ||
        std::strncmp(name, "ple_embd", 8) == 0 ||
        std::strncmp(name, "hc_mixed-0", 10) == 0 || std::strncmp(name, "hc_gate-0", 9) == 0 ||
        std::strncmp(name, "linear_attn_qkv_mixed-0", 22) == 0 ||
        std::strncmp(name, "Qcur-3", 6) == 0 || std::strncmp(name, "Kcur-3", 6) == 0 ||
        std::strncmp(name, "Vcur-3", 6) == 0 || std::strncmp(name, "attn_output-3", 13) == 0 ||
        std::strncmp(name, "kqv-3", 5) == 0 || std::strncmp(name, "attn_gated-3", 12) == 0 ||
        std::strncmp(name, "gate_sigmoid-3", 14) == 0 ||
        std::strncmp(name, "l_last-0", 8) == 0) {
        fprintf(stderr, "FULL %s", name);
        for (size_t i = 0; i < n; i++) fprintf(stderr, " %.9g", (double) d[i]);
        fprintf(stderr, "\n");
    }
    (*counter)++;
    return true;   // keep evaluating: returning false cancels the rest of the graph
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT [k]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *text       = argv[2];
    const int   k          = argc > 3 ? atoi(argv[3]) : 5;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "cannot load model\n");
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(std::strlen(text) + 8);
    const int n = llama_tokenize(vocab, text, (int) std::strlen(text),
                                tokens.data(), (int) tokens.size(), false, false);
    if (n <= 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    tokens.resize(n);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 4096;
    cparams.n_batch = 4096;
    int counter = 0;
    if (getenv("ORACLE_CB") != nullptr) {
        cparams.cb_eval = eval_cb;
        cparams.cb_eval_user_data = &counter;
    }
    llama_context *ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "cannot create context\n");
        return 1;
    }

    llama_batch batch = llama_batch_init((int) tokens.size(), 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;   // logits for every position
        batch.n_tokens++;
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    for (int i = 0; i < n; i++) {
        const float *logits = llama_get_logits_ith(ctx, i);

        // logprob of the actual next token, before the top-k print clobbers logits
        if (i + 1 < n) {
            const float *lg = logits;
            float mx = -1e30f;
            for (int v = 0; v < 248320; v++) if (lg[v] > mx) mx = lg[v];
            double sum = 0.0;
            for (int v = 0; v < 248320; v++) sum += exp((double) lg[v] - mx);
            const double lse = (double) mx + log(sum);
            fprintf(stderr, "LP %d %d %.6f\n", i, tokens[i + 1], lse - (double) lg[tokens[i + 1]]);
        }

        printf("%d", i);
        for (int r = 0; r < k; r++) {
            int best = 0;
            float best_v = -1e30f;
            for (int v = 0; v < 248320; v++) {
                bool used = false;
                for (int q = 0; q < r; q++) { (void) q; }
                if (logits[v] > best_v) { best_v = logits[v]; best = v; }
            }
            printf(" %d:%.6g", best, best_v);
            ((float *) logits)[best] = -1e30f;
        }
        printf("\n");
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
