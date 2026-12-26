#include "serve_io.h"

#include <errno.h>
#include <math.h>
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

// Temperature, top-k, top-p; temp <= 0: the most likely token.
uint32_t sg_sv_sample(const float *lg, uint32_t n, double temp, double top_p, uint32_t top_k, uint64_t *rng) {
    if (temp <= 0) {
        uint32_t b = 0;
        for (uint32_t v = 1; v < n; v++) if (lg[v] > lg[b]) b = v;
        return b;
    }
    enum { KMAX = 64 };
    const uint32_t k = top_k == 0 || top_k > KMAX ? KMAX : top_k;
    uint32_t id[KMAX], m = 0;
    for (uint32_t v = 0; v < n; v++) {   // id[] stays sorted, best first
        if (m == k && lg[v] <= lg[id[m - 1]]) continue;
        uint32_t j = m < k ? m++ : m - 1;
        for (; j > 0 && lg[id[j - 1]] < lg[v]; j--) id[j] = id[j - 1];
        id[j] = v;
    }
    double p[KMAX], sum = 0, cum = 0;
    for (uint32_t i = 0; i < m; i++) sum += p[i] = exp((lg[id[i]] - lg[id[0]]) / temp);
    uint32_t keep = 0;
    while (keep < m && (keep == 0 || cum < top_p * sum)) cum += p[keep++];
    *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
    double r = (double)(*rng >> 11) / 9007199254740992.0 * cum;
    for (uint32_t i = 0; i < keep; i++) if ((r -= p[i]) < 0) return id[i];
    return id[keep - 1];
}
