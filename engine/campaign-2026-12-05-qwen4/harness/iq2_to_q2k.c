// Convert IQ2_XS / IQ2_S rows to Q2_K rows using ggml's own exported row functions.
// usage: iq2_to_q2k <iq2_xs|iq2_s> <k>  (stdin bytes -> stdout bytes); k = row length (multiple of 256)
//        iq2_to_q2k selftest <iq2_xs|iq2_s> <file> <offset> <k>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ggml-quants.h"

int main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        // selftest <type> <file> <offset> <k>: dequant one row, requant Q2_K, dequant, compare
        const char * type = argv[2]; const char * path = argv[3];
        long off = atol(argv[4]); long k = atol(argv[5]);
        float * a = malloc(k * sizeof(float)), * b = malloc(k * sizeof(float));
        block_q2_K * q = malloc((k / 256) * sizeof(block_q2_K));
        FILE * f = fopen(path, "rb"); fseek(f, off, SEEK_SET);
        if (strcmp(type, "iq2_xs") == 0) {
            block_iq2_xs * src = malloc((k / 256) * sizeof(block_iq2_xs));
            if (fread(src, sizeof(block_iq2_xs), k / 256, f) != (size_t) k / 256) return 1;
            dequantize_row_iq2_xs(src, a, k);
        } else {
            block_iq2_s * src = malloc((k / 256) * sizeof(block_iq2_s));
            if (fread(src, sizeof(block_iq2_s), k / 256, f) != (size_t) k / 256) return 1;
            dequantize_row_iq2_s(src, a, k);
        }
        fclose(f);
        quantize_row_q2_K_ref(a, q, k);
        dequantize_row_q2_K(q, b, k);
        double num = 0, da = 0, db = 0, mx = 0;
        for (long i = 0; i < k; i++) {
            double d = (double) a[i] - b[i];
            num += d * d; da += (double) a[i] * a[i]; db += (double) b[i] * b[i];
            double r = da > 0 ? fabs(d) : 0; if (r > mx) mx = r;
        }
        printf("selftest %s k=%ld relL2=%.5f cos=%.6f maxabs=%.5f rms_a=%.5f\n", type, k,
               sqrt(num / da), (da > 0 && db > 0) ? (num / sqrt(da * db)) * 0 + (1 - num / (2 * sqrt(da * db))) : 0, mx, sqrt(da / k));
        // proper cosine:
        double dot = 0; for (long i = 0; i < k; i++) dot += (double) a[i] * b[i];
        printf("cosine=%.6f\n", dot / sqrt(da * db));
        return 0;
    }
    if (argc != 3) { fprintf(stderr, "usage: %s <iq2_xs|iq2_s> <k>\n", argv[0]); return 1; }
    int is_xs = strcmp(argv[1], "iq2_xs") == 0;
    long k = atol(argv[2]);
    long nb = k / 256;
    void * src = malloc(nb * (is_xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s)));
    float * row = malloc(k * sizeof(float));
    block_q2_K * dst = malloc(nb * sizeof(block_q2_K));
    size_t inb = nb * (is_xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s));
    size_t outb = nb * sizeof(block_q2_K);
    while (fread(src, 1, inb, stdin) == inb) {
        if (is_xs) dequantize_row_iq2_xs(src, row, k); else dequantize_row_iq2_s(src, row, k);
        quantize_row_q2_K_ref(row, dst, k);
        fwrite(dst, 1, outb, stdout);
    }
    return 0;
}
