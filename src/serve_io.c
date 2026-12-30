#include "serve_io.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

bool sg_sv_fill(sg_sv_in *I, bool wait) {
    struct pollfd p = { .fd = 0, .events = POLLIN };
    if (I->eof || (!wait && poll(&p, 1, 0) <= 0)) return false;
    if (I->cap - I->n < 65536) {
        char *b = realloc(I->buf, I->cap * 2 + 131072);
        if (b == NULL) { I->eof = true; return false; }
        I->buf = b;
        I->cap = I->cap * 2 + 131072;
    }
    ssize_t r;
    do r = read(0, I->buf + I->n, I->cap - I->n); while (r < 0 && errno == EINTR);
    if (r <= 0) { I->eof = true; return false; }
    I->n += (size_t)r;
    return true;
}
void sg_sv_drop(sg_sv_in *I, size_t n) { memmove(I->buf, I->buf + n, I->n - n); I->n -= n; }
// A malloc'd line without its newline, or NULL at the end of the input.
char *sg_sv_line(sg_sv_in *I) {
    for (size_t at = 0;;) {
        char *nl = I->n > at ? memchr(I->buf + at, '\n', I->n - at) : NULL;
        if (nl != NULL) {
            const size_t len = (size_t)(nl - I->buf);
            char *s = malloc(len + 1);
            if (s == NULL) return NULL;
            memcpy(s, I->buf, len);
            s[len] = 0;
            sg_sv_drop(I, len + 1);
            return s;
        }
        at = I->n;
        if (!sg_sv_fill(I, true)) return NULL;
    }
}
bool sg_sv_cancelled(sg_sv_in *I) {
    while (sg_sv_fill(I, false)) {}
    if (I->eof) return true;
    if (I->n < 2 || I->buf[0] != 'X' || I->buf[1] != '\n') return false;
    sg_sv_drop(I, 2);
    return true;
}

static bool sv_error(char *err, size_t errlen, const char *what) {
    if (err != NULL && errlen > 0) snprintf(err, errlen, "invalid serve request: %s", what);
    return false;
}

static void sv_space(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\r') (*p)++;
}

static bool sv_separator(const char **p) {
    if (**p != ' ' && **p != '\t' && **p != '\r') return false;
    sv_space(p);
    return true;
}

static bool sv_u64(const char **p, uint64_t max, uint64_t *out) {
    const char *start = *p;
    if (!isdigit((unsigned char)*start)) return false;
    errno = 0;
    char *end = NULL;
    const unsigned long long v = strtoull(start, &end, 10);
    if (errno == ERANGE || end == start || (uint64_t)v > max) return false;
    *out = (uint64_t)v;
    *p = end;
    return true;
}

static bool sv_double(const char **p, double *out) {
    const char *start = *p;
    if (!isdigit((unsigned char)*start) && *start != '.' && *start != '+' && *start != '-' &&
        *start != 'n' && *start != 'N' && *start != 'i' && *start != 'I') return false;
    errno = 0;
    char *end = NULL;
    const double v = strtod(start, &end);
    if (end == start || errno == ERANGE || !isfinite(v)) return false;
    *out = v;
    *p = end;
    return true;
}

// Parses `G max temp top_p top_k seed n_prompt id...` without changing the
// backend-specific vocabulary checks. The caller supplies the ID array.
bool sg_sv_parse_g(const char *line, uint32_t *ids, uint32_t ids_cap,
                   sg_sv_request *out, char *err, size_t errlen) {
    if (out != NULL) *out = (sg_sv_request){ 0 };
    if (line == NULL || out == NULL) return sv_error(err, errlen, "missing request");
    const char *q = line;
    if (*q++ != 'G' || !sv_separator(&q)) return sv_error(err, errlen, "expected G fields");
    sg_sv_request r = { 0 };
    uint64_t v = 0;
    if (!sv_u64(&q, UINT32_MAX, &v)) return sv_error(err, errlen, "max_new");
    r.max_new = (uint32_t)v;
    if (!sv_separator(&q)) return sv_error(err, errlen, "max_new separator");
    if (!sv_double(&q, &r.temp) || r.temp < 0) return sv_error(err, errlen, "temperature");
    if (!sv_separator(&q)) return sv_error(err, errlen, "temperature separator");
    if (!sv_double(&q, &r.top_p) || r.top_p <= 0 || r.top_p > 1) return sv_error(err, errlen, "top_p");
    if (!sv_separator(&q)) return sv_error(err, errlen, "top_p separator");
    if (!sv_u64(&q, UINT32_MAX, &v)) return sv_error(err, errlen, "top_k");
    r.top_k = (uint32_t)v;
    if (!sv_separator(&q)) return sv_error(err, errlen, "top_k separator");
    if (!sv_u64(&q, UINT64_MAX, &r.seed)) return sv_error(err, errlen, "seed");
    if (!sv_separator(&q)) return sv_error(err, errlen, "seed separator");
    if (!sv_u64(&q, UINT32_MAX, &v)) return sv_error(err, errlen, "prompt length");
    r.n_prompt = (uint32_t)v;
    if (r.n_prompt > ids_cap) {
        out->n_prompt = r.n_prompt;
        return sv_error(err, errlen, "prompt capacity");
    }
    if (r.n_prompt > 0 && ids == NULL) return sv_error(err, errlen, "prompt capacity");
    if (r.n_prompt > 0) {
        if (!sv_separator(&q)) return sv_error(err, errlen, "prompt ids");
        for (uint32_t i = 0; i < r.n_prompt; i++) {
            if (!sv_u64(&q, UINT32_MAX, &v)) return sv_error(err, errlen, "token id");
            ids[i] = (uint32_t)v;
            if (i + 1 < r.n_prompt && !sv_separator(&q)) return sv_error(err, errlen, "token separator");
        }
    }
    sv_space(&q);
    if (*q != '\0') return sv_error(err, errlen, "trailing fields");
    *out = r;
    return true;
}

typedef struct {
    float    val;
    uint32_t id;
} sv_cand;

static int sv_cand_desc(const void *a, const void *b) {
    const float x = ((const sv_cand *)a)->val;
    const float y = ((const sv_cand *)b)->val;
    if (x > y) return -1;
    if (x < y) return 1;
    return 0;
}

static double sv_rand01(uint64_t *rng) {
    if (*rng == 0) *rng = 1;
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    return (double)(*rng >> 11) / 9007199254740992.0;
}

// Draws from m weights p, largest first: the shortest head that holds top_p of them.
static uint32_t sv_draw(const double *p, uint32_t m, double top_p, uint64_t *rng) {
    if (m == 0) return 0;
    double sum = 0, cum = 0;
    for (uint32_t i = 0; i < m; i++) sum += p[i];
    uint32_t keep = 0;
    while (keep < m && (keep == 0 || cum < top_p * sum)) cum += p[keep++];
    double r = sv_rand01(rng) * cum;
    for (uint32_t i = 0; i < keep; i++) if ((r -= p[i]) < 0) return i;
    return keep == 0 ? 0 : keep - 1;
}

static uint32_t sv_argmax_safe(const float *lg, uint32_t n) {
    if (lg == NULL) return 0;
    uint32_t best = 0;
    bool have = false;
    for (uint32_t v = 0; v < n; v++) {
        if (!isfinite(lg[v])) continue;
        if (!have || lg[v] > lg[best]) { best = v; have = true; }
    }
    return have ? best : 0;
}

// Temperature, top-k, top-p; temp <= 0: the most likely token.
uint32_t sg_sv_sample(const float *lg, uint32_t n, double temp, double top_p, uint32_t top_k, uint64_t *rng) {
    if (n == 0) return 0;
    if (lg == NULL || rng == NULL || !isfinite(temp) || temp < 0 ||
        !isfinite(top_p) || top_p <= 0 || top_p > 1) return sv_argmax_safe(lg, n);
    if (temp <= 0) return sv_argmax_safe(lg, n);
    for (uint32_t v = 0; v < n; v++) if (!isfinite(lg[v])) return sv_argmax_safe(lg, n);
    enum { KMAX = 64 };
    if (top_k > 0 && top_k <= KMAX) {
        const uint32_t k = top_k;
        uint32_t id[KMAX], m = 0;
        for (uint32_t v = 0; v < n; v++) {   // id[] stays sorted, best first
            if (m == k && lg[v] <= lg[id[m - 1]]) continue;
            uint32_t j = m < k ? m++ : m - 1;
            for (; j > 0 && lg[id[j - 1]] < lg[v]; j--) id[j] = id[j - 1];
            id[j] = v;
        }
        double p[KMAX];
        for (uint32_t i = 0; i < m; i++) p[i] = exp((lg[id[i]] - lg[id[0]]) / temp);
        return id[sv_draw(p, m, top_p, rng)];
    }

    // Arbitrary top_k (> KMAX) or full-vocab sampling (top_k == 0).
    // Anything more than 30 * temp below the max contributes < 1e-13 to softmax.
    float max_l = lg[0];
    for (uint32_t v = 1; v < n; v++) if (lg[v] > max_l) max_l = lg[v];
    const double cutoff = (double)max_l - 30.0 * temp;
    uint32_t cand_n = 0;
    for (uint32_t v = 0; v < n; v++) {
        if ((double)lg[v] >= cutoff) cand_n++;
    }
    if (cand_n == 0) cand_n = 1;
    // Growable scratch avoided across threads: stack for small sets, heap otherwise.
    sv_cand stack_c[256];
    double  stack_p[256];
    sv_cand *cands = cand_n <= 256 ? stack_c : malloc((size_t)cand_n * sizeof(sv_cand));
    double  *probs = cand_n <= 256 ? stack_p : malloc((size_t)cand_n * sizeof(double));
    if (cands == NULL || probs == NULL) {
        if (cands != stack_c) free(cands);
        if (probs != stack_p) free(probs);
        return sv_argmax_safe(lg, n);
    }
    uint32_t w = 0;
    for (uint32_t v = 0; v < n && w < cand_n; v++) {
        if ((double)lg[v] >= cutoff) {
            cands[w].val = lg[v];
            cands[w].id  = v;
            w++;
        }
    }
    if (w == 0) {
        const uint32_t best = sv_argmax_safe(lg, n);
        cands[0].val = lg[best];
        cands[0].id  = best;
        w = 1;
    }
    qsort(cands, w, sizeof(sv_cand), sv_cand_desc);
    const uint32_t m = (top_k > 0 && top_k < w) ? top_k : w;
    for (uint32_t i = 0; i < m; i++) probs[i] = exp(((double)cands[i].val - (double)max_l) / temp);
    const uint32_t chosen = cands[sv_draw(probs, m, top_p, rng)].id;
    if (cands != stack_c) free(cands);
    if (probs != stack_p) free(probs);
    return chosen;
}
