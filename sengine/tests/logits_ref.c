// A saved reference of a model's output, and how far a run is from it.
//   logits_ref save N_VOCAB IDS LOGITS REF     LOGITS: f32 rows from `metalaxc ppl --single` with SG_DUMP_LOGITS
//   logits_ref check REF LOGITS [KL]           LOGITS: rows of a run that ends at the reference's last position
// check fails if the mean KL is over KL. REF is text: "n_vocab rows", the token
// ids, then a line per row: its KEEP best tokens as id:log-probability.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define KEEP 32

static FILE *open_or_die(const char *p, const char *mode) {
    FILE *f = fopen(p, mode);
    if (f == NULL) { fprintf(stderr, "logits_ref: cannot open %s\n", p); exit(2); }
    return f;
}
static uint32_t rows_of(FILE *f, uint32_t nv) {
    fseeko(f, 0, SEEK_END);
    const off_t n = ftello(f);
    rewind(f);
    if (n == 0 || n % ((off_t)nv * 4) != 0) { fprintf(stderr, "logits_ref: the file does not hold rows of %u logits\n", nv); exit(2); }
    return (uint32_t)(n / ((off_t)nv * 4));
}
static void log_softmax(float *x, uint32_t n) {
    float mx = -INFINITY;
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) { fprintf(stderr, "logits_ref: a logit is not a finite number\n"); exit(1); }
        if (x[i] > mx) mx = x[i];
    }
    for (uint32_t i = 0; i < n; i++) sum += exp((double)x[i] - mx);
    for (uint32_t i = 0; i < n; i++) x[i] = (float)(x[i] - mx - log(sum));
}

static int save(char **a) {
    const uint32_t nv = (uint32_t)atoi(a[0]);
    FILE *ids = open_or_die(a[1], "r"), *in = open_or_die(a[2], "rb");
    const uint32_t rows = rows_of(in, nv);
    FILE *out = open_or_die(a[3], "w");
    float *x = malloc((size_t)nv * 4);
    uint32_t n_ids = 0, id;
    fprintf(out, "%u %u\n", nv, rows);
    while (fscanf(ids, "%u", &id) == 1) fprintf(out, n_ids++ ? " %u" : "%u", id);
    if (n_ids != rows) { fprintf(stderr, "logits_ref: %u ids for %u rows\n", n_ids, rows); return 2; }
    for (uint32_t r = 0; r < rows; r++) {
        if (fread(x, 4, nv, in) != nv) return 2;
        log_softmax(x, nv);
        for (int k = 0; k < KEEP; k++) {
            uint32_t b = 0;
            for (uint32_t i = 1; i < nv; i++) if (x[i] > x[b]) b = i;
            fprintf(out, k ? " %u:%.4f" : "\n%u:%.4f", b, x[b]);
            x[b] = -INFINITY;
        }
    }
    fprintf(out, "\n");
    return fclose(out) != 0;
}

static int check(int n, char **a) {
    FILE *ref = open_or_die(a[0], "r"), *in = open_or_die(a[1], "rb");
    const double limit = n > 2 ? atof(a[2]) : INFINITY;
    uint32_t nv, all, id;
    if (fscanf(ref, "%u %u", &nv, &all) != 2) return 2;
    const uint32_t rows = rows_of(in, nv);
    if (rows > all) { fprintf(stderr, "logits_ref: %u rows, the reference has %u\n", rows, all); return 2; }
    for (uint32_t i = 0; i < all; i++) if (fscanf(ref, "%u", &id) != 1) return 2;
    float *x = malloc((size_t)nv * 4);
    double kl = 0, sq = 0, worst = 0, flip = 0;
    uint32_t same = 0, worst_at = 0;
    for (uint32_t r = 0; r < all; r++) {
        uint32_t top[KEEP];
        float lp[KEEP];
        for (int k = 0; k < KEEP; k++) if (fscanf(ref, "%u:%f", &top[k], &lp[k]) != 2 || top[k] >= nv) return 2;
        if (r < all - rows) continue;
        if (fread(x, 4, nv, in) != nv) return 2;
        log_softmax(x, nv);
        double d = 0, p_in = 0, q_in = 0, mean = 0, var = 0;
        for (int k = 0; k < KEEP; k++) {
            const double p = exp(lp[k]), e = lp[k] - x[top[k]];
            d += p * e; p_in += p; q_in += exp(x[top[k]]); mean += e / KEEP; var += e * e / KEEP;
        }
        const double p_out = 1 - p_in, q_out = 1 - q_in;   // all other tokens as one
        if (p_out > 1e-9 && q_out > 1e-9) d += p_out * log(p_out / q_out);
        uint32_t b = 0;
        for (uint32_t i = 1; i < nv; i++) if (x[i] > x[b]) b = i;
        if (b == top[0]) same++;
        else if (lp[0] - lp[1] > flip) flip = lp[0] - lp[1];
        kl += d; sq += var - mean * mean;
        if (d > worst) { worst = d; worst_at = r; }
    }
    kl /= rows;
    printf("%u rows: KL %.5f (worst %.4f at %u), rms %.4f, same top token %u", rows, kl, worst, worst_at, sqrt(sq / rows), same);
    if (same < rows) printf(" (largest lead lost %.3f)", flip);
    printf("\n");
    if (!(kl <= limit)) { printf("FAIL: KL over %.5f\n", limit); return 1; }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 6 && strcmp(argv[1], "save") == 0) return save(argv + 2);
    if (argc >= 4 && strcmp(argv[1], "check") == 0) return check(argc - 2, argv + 2);
    fprintf(stderr, "usage: logits_ref save N_VOCAB IDS LOGITS REF | check REF LOGITS [KL]\n");
    return 2;
}
