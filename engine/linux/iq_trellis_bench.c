// iq_trellis_bench - the CPU expert path of the 35B, measured on its own.
//
// The 35B's experts are IQ2_S (gate/up) and IQ3_S (down).  Their CPU dot
// product is what the prefill of the 35B is bound by: the MoE cache bypasses
// batches of more than 32 tokens, so every prefill ubatch computes its experts
// on the CPU (llama-moe-cache.cpp, get_slot_map).  The record measured that
// path at 4.4 GB/s - seven times below the CPU's own DRAM read rate - and
// could not say why: the kernel or the traffic around it.
//
// This harness separates the two.  It calls the vec_dot of the type directly,
// on a weight buffer far larger than the L3, with the activation vector in L1,
// and reports the rate the KERNEL achieves.  The end-to-end number the record
// has is then either the kernel (a kernel problem) or the traffic around it
// (a plumbing problem).
//
//   cc -O3 -march=native -o iq_trellis_bench iq_trellis_bench.c \
//      -I ~/llama.cpp/ggml/src -I ~/llama.cpp/ggml/include \
//      -L ~/llama.cpp/build-vulkan/bin -lggml-cpu -lggml-base -lm
//
//   ./iq_trellis_bench --type iq2_s --mb 64
//   ./iq_trellis_bench --type iq3_s --mb 64 --generic

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// the CPU backend fills its half->float table in ggml_cpu_init(); without it every
// half conversion returns 0 and every dot product is 0
void ggml_cpu_init(void);

// the dispatched x86 kernels and the generic fallbacks, both exported by libggml-cpu
void ggml_vec_dot_iq2_s_q8_K      (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq3_s_q8_K      (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xxs_q8_K    (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9*ts.tv_nsec;
}

static uint64_t rng_state = 0x123456789abcdefULL;

static uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

int main(int argc, char ** argv) {
    const char * type = "iq2_s";
    int    mb    = 64;      // weight buffer in MiB
    int    n     = 2048;    // weights per row (a real expert row)
    int    iters = 5;
    int    generic = 0;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--type")   && i+1 < argc) type = argv[++i];
        else if (!strcmp(argv[i], "--mb")     && i+1 < argc) mb    = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n")      && i+1 < argc) n     = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters")  && i+1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--generic"))              generic = 1;
        else {
            printf("usage: %s [--type iq2_s|iq3_s|iq2_xxs] [--mb N] [--n N] [--iters N] [--generic]\n", argv[0]);
            return 1;
        }
    }

    size_t bs = 0;
    size_t bw = 0;
    if      (!strcmp(type, "iq2_s"))   { bs = sizeof(block_iq2_s);   bw = bs; }
    else if (!strcmp(type, "iq3_s"))   { bs = sizeof(block_iq3_s);   bw = bs; }
    else if (!strcmp(type, "iq2_xxs")) { bs = sizeof(block_iq2_xxs); bw = bs; }
    else { fprintf(stderr, "unknown type %s\n", type); return 1; }

    ggml_cpu_init();

    const int    nb_per_row = n / QK_K;
    const size_t rows       = ((size_t) mb << 20) / (bw * nb_per_row);
    const size_t n_blocks   = rows * nb_per_row;

    printf("type %s  block %zu B  row %d weights  rows %zu  weights %.1f MiB\n",
           type, bs, n, rows, (double) n_blocks*QK_K/1024.0/1024.0);

    // random weights: every byte random, the d field set to a sane value
    uint8_t * w = malloc(n_blocks*bs);
    if (!w) { fprintf(stderr, "out of memory\n"); return 1; }
    for (size_t i = 0; i < n_blocks*bs; ++i) {
        w[i] = (uint8_t) rng_next();
    }
    // the block scales (d) are halfs; 1.0 is 0x3C00
    {
        size_t off = 0;
        for (size_t i = 0; i < n_blocks; ++i) {
            if      (!strcmp(type, "iq2_s"))   ((block_iq2_s   *) (w + i*bs))->d = 0x3C00;
            else if (!strcmp(type, "iq3_s"))   ((block_iq3_s   *) (w + i*bs))->d = 0x3C00;
            else                               ((block_iq2_xxs *) (w + i*bs))->d = 0x3C00;
            off += bs;
        }
    }

    // the activations: one q8_K block per QK_K weights
    // (block_q8_K in this ggml is { float d; int8_t qs[QK_K]; int16_t bsums[QK_K/16]; })
    block_q8_K * y = malloc(nb_per_row*sizeof(block_q8_K));
    for (int i = 0; i < nb_per_row; ++i) {
        y[i].d = 1.0f;
        for (int j = 0; j < QK_K; ++j) {
            y[i].qs[j] = (int8_t) (rng_next() & 0xff);
        }
    }

    float s = 0;
    double best = 1e30;

    for (int it = 0; it < iters; ++it) {
        const double t0 = now_s();
        for (size_t r = 0; r < rows; ++r) {
            const void * vx = w + r*nb_per_row*bs;
            if      (!strcmp(type, "iq2_s")) {
                if (generic) ggml_vec_dot_iq2_s_q8_K_generic(n, &s, 0, vx, 0, y, 0, 1);
                else         ggml_vec_dot_iq2_s_q8_K      (n, &s, 0, vx, 0, y, 0, 1);
            } else if (!strcmp(type, "iq3_s")) {
                if (generic) ggml_vec_dot_iq3_s_q8_K_generic(n, &s, 0, vx, 0, y, 0, 1);
                else         ggml_vec_dot_iq3_s_q8_K      (n, &s, 0, vx, 0, y, 0, 1);
            } else {
                if (generic) ggml_vec_dot_iq2_xxs_q8_K_generic(n, &s, 0, vx, 0, y, 0, 1);
                else         ggml_vec_dot_iq2_xxs_q8_K      (n, &s, 0, vx, 0, y, 0, 1);
            }
        }
        const double dt = now_s() - t0;
        if (dt < best) {
            best = dt;
        }
    }

    const double bytes  = (double) n_blocks*bw;
    const double gbs    = bytes/best/1e9;
    const double gflops = 2.0*(double) n_blocks*QK_K/best/1e9;

    printf("%-8s %-8s  %7.3f s  %7.2f GB/s  %7.2f GFLOP/s   (s=%g)\n",
           type, generic ? "generic" : "avx2", best, gbs, gflops, s);

    free(w);
    free(y);
    return 0;
}
