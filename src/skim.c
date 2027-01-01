#include "skim.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#define PIECE 32u   // tokens kept or left out together
#define HEAD 32u    // the chat's opening marks
#define TAIL 96u    // the question
#define NEAR 6u     // a token's score is the mean over this many on both sides too

void sg_skim_attend(const float *q, const uint16_t *keys, uint32_t stride, uint32_t hd, uint32_t n, float scale, uint32_t n_sum, float *tmp, float *sum) {
    float most = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        const uint16_t *k = keys + (size_t)i * stride;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        uint32_t e = 0;
        for (; e + 32 <= hd; e += 32) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + e),      _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + e))),      s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + e + 8),  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + e + 8))),  s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + e + 16), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + e + 16))), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + e + 24), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + e + 24))), s3);
        }
        for (; e + 8 <= hd; e += 8) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + e), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + e))), s0);
        }
        const __m256 s8 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_movehdup_ps(s4));
        float d = _mm_cvtss_f32(s4);
        for (; e < hd; e++) d += q[e] * _cvtsh_ss(k[e]);
        tmp[i] = d * scale;
        if (tmp[i] > most) most = tmp[i];
    }
    double z = 0;
    for (uint32_t i = 0; i < n; i++) z += tmp[i] = tmp[i] - most < -30.0f ? 0.0f : expf(tmp[i] - most);
    if (z > 0.0) {
        const float inv_z = (float)(1.0 / z);
        const uint32_t lim = n_sum < n ? n_sum : n;
        uint32_t i = 0;
        const __m256 viz = _mm256_set1_ps(inv_z);
        for (; i + 8 <= lim; i += 8) {
            _mm256_storeu_ps(sum + i, _mm256_fmadd_ps(_mm256_loadu_ps(tmp + i), viz, _mm256_loadu_ps(sum + i)));
        }
        for (; i < lim; i++) sum[i] += tmp[i] * inv_z;
    }
}

typedef struct { double score; uint32_t at; } piece;
static int by_score(const void *a, const void *b) {
    const piece *x = a, *y = b;
    const double xs = isnan(x->score) ? -INFINITY : x->score;
    const double ys = isnan(y->score) ? -INFINITY : y->score;
    return xs != ys ? (xs < ys ? 1 : -1) : (x->at > y->at) - (x->at < y->at);
}

uint32_t sg_skim_choose(const float *score, uint32_t n, uint32_t percent, uint32_t *out) {
    const uint32_t np = (n + PIECE - 1) / PIECE, want = (uint32_t)((uint64_t)n * percent / 100);
    double *sum = malloc((n + 1ul) * sizeof(double));
    piece *p = malloc((np + 1ul) * sizeof(piece));
    bool *keep = calloc(n + 1ul, 1);
    if (sum == NULL || p == NULL || keep == NULL) { free(sum); free(p); free(keep); return 0; }
    sum[0] = 0;
    for (uint32_t i = 0; i < n; i++) sum[i + 1] = sum[i] + (double)score[i];
    for (uint32_t c = 0; c < np; c++) {
        const uint32_t a = c * PIECE, b = a + PIECE < n ? a + PIECE : n;
        double s = 0;
        for (uint32_t i = a; i < b; i++) {
            const uint32_t lo = i > NEAR ? i - NEAR : 0, hi = i + NEAR + 1 < n ? i + NEAR + 1 : n;
            s += (sum[hi] - sum[lo]) / (hi - lo);
        }
        p[c] = (piece){ s / (b - a), a };
    }
    qsort(p, np, sizeof(piece), by_score);
    uint32_t have = 0, m = 0;
    for (uint32_t i = 0; i < n; i++) if (i < HEAD || i + TAIL >= n) { keep[i] = true; have++; }
    for (uint32_t c = 0; c < np && have < want; c++)
        for (uint32_t i = p[c].at; i < p[c].at + PIECE && i < n; i++) if (!keep[i]) { keep[i] = true; have++; }
    for (uint32_t i = 0; i < n; i++) if (keep[i]) out[m++] = i;
    free(sum); free(p); free(keep);
    return m;
}
