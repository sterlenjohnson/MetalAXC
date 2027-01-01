#include "serve_io.h"

#include <ctype.h>
#include <errno.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SG_SV_MAX_LINE (64ull << 20)   // 64 MiB cap prevents unbounded buffer growth on missing '\n'

bool sg_sv_fill(sg_sv_in *I, bool wait) {
    struct pollfd p = { .fd = 0, .events = POLLIN };
    if (I->eof || (!wait && poll(&p, 1, 0) <= 0)) return false;
    if (I->n >= SG_SV_MAX_LINE) { I->eof = true; return false; }
    if (I->off > 0 && I->cap - (I->off + I->n) < 65536) {
        if (I->n > 0) memmove(I->raw, I->raw + I->off, I->n);
        I->off = 0;
        I->buf = I->raw;
    }
    if (I->cap - (I->off + I->n) < 65536) {
        size_t ncap = I->cap * 2 + 131072;
        if (ncap > SG_SV_MAX_LINE + 65536) ncap = SG_SV_MAX_LINE + 65536;
        if (ncap <= I->off + I->n) { I->eof = true; return false; }
        char *b = realloc(I->raw, ncap);
        if (b == NULL) { I->eof = true; return false; }
        I->raw = b;
        I->buf = b + I->off;
        I->cap = ncap;
    }
    ssize_t r;
    do r = read(0, I->raw + I->off + I->n, I->cap - (I->off + I->n)); while (r < 0 && errno == EINTR);
    if (r <= 0) { I->eof = true; return false; }
    I->n += (size_t)r;
    return true;
}
void sg_sv_drop(sg_sv_in *I, size_t n) {
    if (n >= I->n) {
        I->off = 0;
        I->n = 0;
    } else {
        I->off += n;
        I->n -= n;
    }
    I->buf = I->raw ? I->raw + I->off : NULL;
}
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
    const char *s = *p;
    unsigned d = (unsigned)(unsigned char)*s - (unsigned)'0';
    if (d > 9u) return false;
    uint64_t v = d;
    s++;
    for (;;) {
        d = (unsigned)(unsigned char)*s - (unsigned)'0';
        if (d > 9u) break;
        if (v > (max - (uint64_t)d) / 10ull) return false;
        v = v * 10ull + (uint64_t)d;
        s++;
    }
    if (v > max) return false;
    *out = v;
    *p = s;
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

bool sg_sv_parse_e(const char *line, uint64_t max_len, uint64_t *len_out,
                   char *err, size_t errlen) {
    if (len_out != NULL) *len_out = 0;
    if (line == NULL || len_out == NULL) return sv_error(err, errlen, "missing encode request");
    const char *q = line;
    if (*q++ != 'E' || !sv_separator(&q)) return sv_error(err, errlen, "expected E length");
    uint64_t v = 0;
    if (!sv_u64(&q, max_len, &v)) return sv_error(err, errlen, "encode length");
    sv_space(&q);
    if (*q != '\0') return sv_error(err, errlen, "trailing encode fields");
    *len_out = v;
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

static uint32_t sv_float_key_desc(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    // IEEE-754 order-preserving map inverted for descending sort
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

// LSD radix sort (4x 8-bit passes) for large candidate sets; O(w) vs qsort O(w log w).
static bool sv_radix_sort_desc(sv_cand *cands, uint32_t w) {
    sv_cand *tmp = malloc((size_t)w * sizeof(sv_cand));
    if (tmp == NULL) return false;
    sv_cand *src = cands, *dst = tmp;
    for (int shift = 0; shift < 32; shift += 8) {
        uint32_t cnt[256] = { 0 };
        for (uint32_t i = 0; i < w; i++) cnt[(sv_float_key_desc(src[i].val) >> shift) & 0xFFu]++;
        uint32_t sum = 0;
        for (int b = 0; b < 256; b++) { const uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
        for (uint32_t i = 0; i < w; i++) dst[cnt[(sv_float_key_desc(src[i].val) >> shift) & 0xFFu]++] = src[i];
        sv_cand *sw = src; src = dst; dst = sw;
    }
    free(tmp);
    return true;
}

static double sv_rand01(uint64_t *rng) {
    if (*rng == 0) *rng = 1;
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    return (double)(*rng >> 11) / 9007199254740992.0;
}

// Draws from m weights p, largest first: the shortest head that holds top_p of them.
static uint32_t sv_draw_with_tail(const double *p, uint32_t m, double tail_sum, double top_p, uint64_t *rng) {
    if (m == 0) return 0;
    double sum = tail_sum, cum = 0;
    for (uint32_t i = 0; i < m; i++) sum += p[i];
    uint32_t keep = 0;
    while (keep < m && (keep == 0 || cum < top_p * sum)) cum += p[keep++];
    double r = sv_rand01(rng) * cum;
    for (uint32_t i = 0; i < keep; i++) if ((r -= p[i]) < 0) return i;
    return keep == 0 ? 0 : keep - 1;
}

static uint32_t sv_argmax_safe(const float *lg, uint32_t n) {
    if (lg == NULL || n == 0) return 0;
    uint32_t best = 0;
    float best_v = -INFINITY;
    bool have = false;
    for (uint32_t v = 0; v < n; v++) {
        const float x = lg[v];
        if (!isfinite(x)) continue;
        if (!have || x > best_v) { best = v; best_v = x; have = true; }
    }
    return have ? best : 0;
}

// Fast single-pass scan: checks all-finite and computes max_l + argmax in one pass.
static bool sv_scan_max(const float *lg, uint32_t n, float *max_out, uint32_t *arg_out) {
    uint32_t v = 0;
    float best_v = lg[0];
    uint32_t best_i = 0;
#ifdef __AVX2__
    if (n >= 32) {
        const __m256 zero = _mm256_setzero_ps();
        __m256 bad = zero;
        if (arg_out == NULL) {
            __m256 m0 = _mm256_set1_ps(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
            for (; v + 32 <= n; v += 32) {
                const __m256 x0 = _mm256_loadu_ps(lg + v);
                const __m256 x1 = _mm256_loadu_ps(lg + v + 8);
                const __m256 x2 = _mm256_loadu_ps(lg + v + 16);
                const __m256 x3 = _mm256_loadu_ps(lg + v + 24);
                const __m256 d = _mm256_or_ps(_mm256_or_ps(_mm256_sub_ps(x0, x0), _mm256_sub_ps(x1, x1)),
                                              _mm256_or_ps(_mm256_sub_ps(x2, x2), _mm256_sub_ps(x3, x3)));
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(d, zero, _CMP_NEQ_UQ));
                m0 = _mm256_max_ps(m0, x0);
                m1 = _mm256_max_ps(m1, x1);
                m2 = _mm256_max_ps(m2, x2);
                m3 = _mm256_max_ps(m3, x3);
            }
            __m256 vmax = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            for (; v + 8 <= n; v += 8) {
                const __m256 x = _mm256_loadu_ps(lg + v);
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_sub_ps(x, x), zero, _CMP_NEQ_UQ));
                vmax = _mm256_max_ps(vmax, x);
            }
            if (_mm256_movemask_ps(bad) != 0) return false;
            float lanes[8];
            _mm256_storeu_ps(lanes, vmax);
            best_v = lanes[0];
            for (int i = 1; i < 8; i++) if (lanes[i] > best_v) best_v = lanes[i];
        } else {
            best_v = -INFINITY;
            __m256 vbest = _mm256_set1_ps(-INFINITY);
            for (; v + 32 <= n; v += 32) {
                const __m256 x0 = _mm256_loadu_ps(lg + v);
                const __m256 x1 = _mm256_loadu_ps(lg + v + 8);
                const __m256 x2 = _mm256_loadu_ps(lg + v + 16);
                const __m256 x3 = _mm256_loadu_ps(lg + v + 24);
                const __m256 d = _mm256_or_ps(_mm256_or_ps(_mm256_sub_ps(x0, x0), _mm256_sub_ps(x1, x1)),
                                              _mm256_or_ps(_mm256_sub_ps(x2, x2), _mm256_sub_ps(x3, x3)));
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(d, zero, _CMP_NEQ_UQ));
                const __m256 m = _mm256_max_ps(_mm256_max_ps(x0, x1), _mm256_max_ps(x2, x3));
                if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(m, vbest, _CMP_GT_OQ)) != 0, 0)) {
                    for (uint32_t k = 0; k < 32; k++) {
                        if (lg[v + k] > best_v) { best_v = lg[v + k]; best_i = v + k; }
                    }
                    vbest = _mm256_set1_ps(best_v);
                }
            }
            for (; v + 8 <= n; v += 8) {
                const __m256 x = _mm256_loadu_ps(lg + v);
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_sub_ps(x, x), zero, _CMP_NEQ_UQ));
                if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(x, vbest, _CMP_GT_OQ)) != 0, 0)) {
                    for (uint32_t k = 0; k < 8; k++) {
                        if (lg[v + k] > best_v) { best_v = lg[v + k]; best_i = v + k; }
                    }
                    vbest = _mm256_set1_ps(best_v);
                }
            }
            if (_mm256_movemask_ps(bad) != 0) return false;
        }
        for (; v < n; v++) {
            const float x = lg[v];
            if (!isfinite(x)) return false;
            if (x > best_v) { best_v = x; best_i = v; }
        }
        *max_out = best_v;
        if (arg_out != NULL) *arg_out = best_i;
        return true;
    }
#endif
    if (!isfinite(best_v)) return false;
    for (v = 1; v < n; v++) {
        const float x = lg[v];
        if (!isfinite(x)) return false;
        if (x > best_v) { best_v = x; best_i = v; }
    }
    *max_out = best_v;
    if (arg_out != NULL) *arg_out = best_i;
    return true;
}

// Temperature, top-k, top-p; temp <= 0: the most likely token.
uint32_t sg_sv_sample(const float *lg, uint32_t n, double temp, double top_p, uint32_t top_k, uint64_t *rng) {
    if (n == 0) return 0;
    if (lg == NULL || rng == NULL || !isfinite(temp) || temp < 0 ||
        !isfinite(top_p) || top_p <= 0 || top_p > 1) return sv_argmax_safe(lg, n);

    float max_l = 0.0f;
    uint32_t best_id = 0;
    if (!sv_scan_max(lg, n, &max_l, temp <= 0 ? &best_id : NULL)) return sv_argmax_safe(lg, n);
    if (temp <= 0) return best_id;

    enum { KMAX = 64 };
    if (top_k > 0 && top_k <= KMAX) {
        const uint32_t k = top_k;
        uint32_t id[KMAX], m = 0;
        float val[KMAX];
        float thresh = -INFINITY;
        uint32_t v = 0;
#ifdef __AVX2__
        for (; v + 8 <= n; v += 8) {
            int mask;
            if (m < k) {
                mask = 0xFF;
            } else {
                const __m256 x = _mm256_loadu_ps(lg + v);
                mask = _mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(thresh), _CMP_GT_OQ));
                if (mask == 0) continue;
            }
            while (mask) {
                const uint32_t bit = (uint32_t)__builtin_ctz((unsigned)mask);
                mask &= mask - 1;
                const uint32_t idx = v + bit;
                const float x = lg[idx];
                if (m == k && x <= thresh) continue;
                uint32_t j = m < k ? m++ : m - 1;
                for (; j > 0 && val[j - 1] < x; j--) { id[j] = id[j - 1]; val[j] = val[j - 1]; }
                id[j] = idx;
                val[j] = x;
                if (m == k) thresh = val[k - 1];
            }
        }
#endif
        for (; v < n; v++) {
            const float x = lg[v];
            if (m == k && x <= thresh) continue;
            uint32_t j = m < k ? m++ : m - 1;
            for (; j > 0 && val[j - 1] < x; j--) { id[j] = id[j - 1]; val[j] = val[j - 1]; }
            id[j] = v;
            val[j] = x;
            if (m == k) thresh = val[k - 1];
        }
        double p[KMAX];
        for (uint32_t i = 0; i < m; i++) p[i] = exp(((double)val[i] - (double)val[0]) / temp);
        return id[sv_draw_with_tail(p, m, 0.0, top_p, rng)];
    }

    // Full-vocab pure temperature sampling (top_k == 0, top_p == 1.0): no sorting needed.
    const double inv_t = 1.0 / temp;
    const float cutoff30 = (float)((double)max_l - 30.0 * temp);
    if (top_k == 0 && top_p >= 1.0 - 1e-12) {
        double sum = 0.0;
        for (uint32_t v = 0; v < n; v++) {
            if (lg[v] >= cutoff30) sum += exp(((double)lg[v] - (double)max_l) * inv_t);
        }
        double r = sv_rand01(rng) * sum;
        uint32_t last = 0;
        for (uint32_t v = 0; v < n; v++) {
            if (lg[v] >= cutoff30) {
                last = v;
                r -= exp(((double)lg[v] - (double)max_l) * inv_t);
                if (r < 0.0) return v;
            }
        }
        return last;
    }

    // Arbitrary top_k (> KMAX) or top_p < 1.0:
    // Use a 120-bin histogram over d = (max_l - lg[v]) / temp in [0, 30) (bin width 0.25)
    // to find the narrow head cutoff that is guaranteed to contain the entire top_p/top_k set,
    // avoiding sorting hundreds of thousands of negligible tail tokens.
    enum { NBINS = 120 };
    static bool bin_ready = false;
    static double bin_hi[NBINS], bin_lo[NBINS], bin_mid[NBINS];
    if (__builtin_expect(!bin_ready, 0)) {
        for (uint32_t b = 0; b < NBINS; b++) {
            bin_hi[b]  = exp(-0.25 * (double)b);
            bin_lo[b]  = exp(-0.25 * (double)(b + 1));
            bin_mid[b] = exp(-0.25 * ((double)b + 0.5));
        }
        bin_ready = true;
    }
    uint32_t hist[NBINS] = { 0 };
    const double inv_bin = 4.0 * inv_t;
    uint32_t v = 0;
#ifdef __AVX2__
    const __m256 vcut30 = _mm256_set1_ps(cutoff30);
    for (; v + 8 <= n; v += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + v), vcut30, _CMP_GE_OQ));
        while (mask) {
            const uint32_t bit = (uint32_t)__builtin_ctz((unsigned)mask);
            mask &= mask - 1;
            const double d = ((double)max_l - (double)lg[v + bit]) * inv_bin;
            uint32_t b = d <= 0.0 ? 0u : (uint32_t)d;
            if (b >= NBINS) b = NBINS - 1;
            hist[b]++;
        }
    }
#endif
    for (; v < n; v++) {
        if (lg[v] >= cutoff30) {
            const double d = ((double)max_l - (double)lg[v]) * inv_bin;
            uint32_t b = d <= 0.0 ? 0u : (uint32_t)d;
            if (b >= NBINS) b = NBINS - 1;
            hist[b]++;
        }
    }

    double z_hi = 0.0;
    for (uint32_t b = 0; b < NBINS; b++) {
        z_hi += (double)hist[b] * bin_hi[b];
    }

    // Find smallest cutoff bin head_bin such that tokens in 0..head_bin cover >= top_p of total mass
    // (exact algebra: cum >= top_p * (cum + rem)  <=>  (1 - top_p) * cum >= top_p * rem, so
    // (1 - top_p) * cum_lo >= top_p * rem_hi guarantees coverage without a cum_hi/cum_lo gap).
    uint32_t head_bin = NBINS - 1, cand_n = 0;
    double cum_lo = 0.0, rem_hi = z_hi;
    for (uint32_t b = 0; b < NBINS; b++) {
        cand_n += hist[b];
        cum_lo += (double)hist[b] * bin_lo[b];
        rem_hi -= (double)hist[b] * bin_hi[b];
        if (rem_hi < 0.0) rem_hi = 0.0;
        const bool ok_k = (top_k == 0) || (cand_n >= top_k);
        const bool ok_p = (top_k > 0) ? true : ((1.0 - top_p) * cum_lo >= top_p * rem_hi);
        if (cand_n > 0 && ok_k && ok_p) {
            head_bin = b;
            break;
        }
    }
    if (cand_n == 0) return sv_argmax_safe(lg, n);

    // For top_k == 0, evaluate exact exp() only for near-tail bins (within 3*temp of head_cut,
    // capped to avoid calling exp() on hundreds of thousands of deep-background logits) and
    // integrate deeper bins directly from the 0.25-width histogram at bin midpoint (~0.2% error).
    uint32_t tail_bin = head_bin;
    double approx_tail = 0.0;
    if (top_k == 0) {
        const uint32_t exact_max = head_bin + 12 < NBINS ? head_bin + 12 : NBINS - 1;
        uint32_t exact_cnt = 0;
        for (uint32_t b = head_bin + 1; b < NBINS; b++) {
            if (b <= exact_max && exact_cnt + hist[b] <= 4096u) {
                tail_bin = b;
                exact_cnt += hist[b];
            } else {
                approx_tail += (double)hist[b] * bin_mid[b];
            }
        }
    }

    const float head_cut = head_bin == NBINS - 1 ? cutoff30
                                                 : (float)((double)max_l - 0.25 * (double)(head_bin + 1) * temp);
    const float tail_cut = tail_bin == NBINS - 1 ? cutoff30
                                                 : (float)((double)max_l - 0.25 * (double)(tail_bin + 1) * temp);

    sv_cand stack_c[256];
    double  stack_p[256];
    // Add small slack in case float rounding admits a boundary element into head_cut.
    uint32_t alloc_n = cand_n + (head_bin + 1 < NBINS ? hist[head_bin + 1] : 0u);
    if (alloc_n < cand_n) alloc_n = cand_n;
    if (alloc_n > n) alloc_n = n;
    sv_cand *cands = alloc_n <= 256 ? stack_c : malloc((size_t)alloc_n * sizeof(sv_cand));
    double  *probs = alloc_n <= 256 ? stack_p : malloc((size_t)alloc_n * sizeof(double));
    if (cands == NULL || probs == NULL) {
        if (cands != stack_c) free(cands);
        if (probs != stack_p) free(probs);
        return sv_argmax_safe(lg, n);
    }

    uint32_t w = 0;
    double tail_sum = approx_tail;
    const bool want_tail = (top_k == 0 && tail_bin > head_bin);
    const float pass2_cut = want_tail ? tail_cut : head_cut;
    v = 0;
#ifdef __AVX2__
    const __m256 vpass2 = _mm256_set1_ps(pass2_cut);
    for (; v + 8 <= n; v += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + v), vpass2, _CMP_GE_OQ));
        while (mask) {
            const uint32_t bit = (uint32_t)__builtin_ctz((unsigned)mask);
            mask &= mask - 1;
            const uint32_t idx = v + bit;
            const float x = lg[idx];
            if (x >= head_cut && w < alloc_n) {
                cands[w].val = x;
                cands[w].id  = idx;
                w++;
            } else if (want_tail) {
                tail_sum += exp(((double)x - (double)max_l) * inv_t);
            }
        }
    }
#endif
    for (; v < n; v++) {
        const float x = lg[v];
        if (x >= head_cut && w < alloc_n) {
            cands[w].val = x;
            cands[w].id  = v;
            w++;
        } else if (want_tail && x >= tail_cut) {
            tail_sum += exp(((double)x - (double)max_l) * inv_t);
        }
    }
    if (w == 0) {
        const uint32_t best = sv_argmax_safe(lg, n);
        cands[0].val = lg[best];
        cands[0].id  = best;
        w = 1;
    }
    if (w > 2048) {
        if (!sv_radix_sort_desc(cands, w)) qsort(cands, w, sizeof(sv_cand), sv_cand_desc);
    } else if (w > 1) {
        qsort(cands, w, sizeof(sv_cand), sv_cand_desc);
    }
    const uint32_t m = (top_k > 0 && top_k < w) ? top_k : w;
    for (uint32_t i = 0; i < m; i++) probs[i] = exp(((double)cands[i].val - (double)max_l) * inv_t);
    const uint32_t chosen = cands[sv_draw_with_tail(probs, m, top_k == 0 ? tail_sum : 0.0, top_p, rng)].id;
    if (cands != stack_c) free(cands);
    if (probs != stack_p) free(probs);
    return chosen;
}
