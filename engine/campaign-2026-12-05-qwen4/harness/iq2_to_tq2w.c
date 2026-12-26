#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <stdint.h>
#include "ggml-quants.h"

// Weighted ternary quantizer for TQ2_0: per 256-block choose scale d and codes in {-1,0,1}
// minimizing sum_i w_i (x_i - d q_i)^2 (imatrix weights from llama-quantize's in_sum2/counts).
// ggml's quantize_row_tq2_0_ref ignores weights and uses d=max|x|; here we try several
// initial scales and alternate assignment / optimal-scale steps (like make_qp_quants).
static void quantize_block_tq2_weighted(const float * x, const float * w, block_tq2_0 * y) {
    float amax = 0.0f;
    for (int j = 0; j < QK_K; ++j) amax = fmaxf(amax, fabsf(x[j]));
    if (amax == 0.0f) { y->d = ggml_fp32_to_fp16(0.0f); memset(y->qs, 0, sizeof(y->qs)); return; }

    static const float fracs[] = {1.0f, 0.85f, 0.7f, 0.55f, 0.4f};
    float best_mse = INFINITY, best_d = amax;
    int8_t best_q[QK_K];
    int8_t q[QK_K];

    for (size_t f = 0; f < sizeof(fracs)/sizeof(fracs[0]); ++f) {
        float d = amax * fracs[f];
        for (int it = 0; it < 10; ++it) {
            for (int j = 0; j < QK_K; ++j) {
                int v = (int) lroundf(x[j] / d);
                q[j] = (int8_t) (v > 1 ? 1 : (v < -1 ? -1 : v));
            }
            double slx = 0, sl2 = 0;
            for (int j = 0; j < QK_K; ++j) { slx += (double) w[j] * x[j] * q[j]; sl2 += (double) w[j] * q[j] * q[j]; }
            if (sl2 == 0) break;
            float dn = (float) (slx / sl2);
            if (dn <= 0) break;
            if (fabsf(dn - d) <= 1e-6f * d) { d = dn; break; }
            d = dn;
        }
        // final assignment at this d, then exact weighted MSE
        for (int j = 0; j < QK_K; ++j) {
            int v = (int) lroundf(x[j] / d);
            q[j] = (int8_t) (v > 1 ? 1 : (v < -1 ? -1 : v));
        }
        double mse = 0;
        for (int j = 0; j < QK_K; ++j) { double diff = x[j] - d * q[j]; mse += (double) w[j] * diff * diff; }
        if (mse < best_mse) { best_mse = mse; best_d = d; memcpy(best_q, q, sizeof(q)); }
    }

    y->d = ggml_fp32_to_fp16(best_d);
    for (int c = 0; c < 2; ++c) {
        for (int m = 0; m < 32; ++m) {
            uint8_t byte = 0;
            for (int n = 0; n < 4; ++n) {
                byte |= (uint8_t) ((best_q[128*c + m + 32*n] + 1) & 3) << (2*n);
            }
            y->qs[32*c + m] = byte;
        }
    }
}

static void quantize_row_tq2_weighted(const float * x, block_tq2_0 * y, int k, const float * weights) {
    assert(k % QK_K == 0);
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) quantize_block_tq2_weighted(x + i*QK_K, weights + i*QK_K, y + i);
}

int main(int argc, char ** argv) {
    // usage: iq2_to_tq2w <iq2_xs|iq2_s> <k> <rows_per_expert> <weights.bin> <infile> <offset> <outfile>
    if (argc != 8) { fprintf(stderr, "usage: %s <iq2_xs|iq2_s> <k> <rows_per_expert> <weights.bin> <infile> <offset> <outfile>\n", argv[0]); return 1; }
    int is_xs = strcmp(argv[1], "iq2_xs") == 0;
    long k = atol(argv[2]); long rpe = atol(argv[3]);
    FILE * wf = fopen(argv[4], "rb"); if (!wf) { perror("weights"); return 1; }
    float * weights = malloc(256 * k * sizeof(float));
    if (fread(weights, sizeof(float), 256 * k, wf) != (size_t) 256 * k) { fprintf(stderr, "short weights\n"); return 1; }
    fclose(wf);
    FILE * fin = fopen(argv[5], "rb"); if (!fin) { perror("infile"); return 1; }
    if (fseek(fin, atol(argv[6]), SEEK_SET) != 0) { perror("seek"); return 1; }
    FILE * fout = fopen(argv[7], "wb"); if (!fout) { perror("outfile"); return 1; }
    long nb = k / 256;
    void * src = malloc(nb * (is_xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s)));
    float * row = malloc(k * sizeof(float));
    block_tq2_0 * dst = malloc(nb * sizeof(block_tq2_0));
    size_t inb = nb * (is_xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s));
    size_t outb = nb * sizeof(block_tq2_0);
    for (int e = 0; e < 256; e++) {
        for (long r = 0; r < rpe; r++) {
            if (fread(src, 1, inb, fin) != inb) { fprintf(stderr, "short input e=%d r=%ld\n", e, r); return 1; }
            if (is_xs) dequantize_row_iq2_xs(src, row, k); else dequantize_row_iq2_s(src, row, k);
            quantize_row_tq2_weighted(row, dst, (int) k, weights + (size_t) e * k);
            if (fwrite(dst, 1, outb, fout) != outb) { fprintf(stderr, "write failed e=%d r=%ld\n", e, r); return 1; }
        }
    }
    fclose(fin); fclose(fout);
    return 0;
}
