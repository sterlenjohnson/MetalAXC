#include "lookup.h"
#include <stdlib.h>
#include <string.h>

static uint32_t hash(const uint32_t *t) {   // of the LK_MIN tokens that end at t
    uint32_t h = 0;
    for (int i = 0; i < LK_MIN; i++) h = (h ^ t[-i]) * 0x9E3779B1u;
    return h >> 18;
}
static int bucket(uint32_t len) { return len < 6 ? (int)len - 3 : len < 8 ? 3 : len < 12 ? 4 : len < 16 ? 5 : len < 24 ? 6 : 7; }

void lk_free(lk_text *l) { free(l->tok); free(l->prev); memset(l, 0, sizeof(*l)); }

bool lk_add(lk_text *l, const uint32_t *t, uint32_t n) {
    if (l->n + n > l->cap) {
        const uint32_t cap = (l->n + n) * 2 + 1024;
        uint32_t *a = realloc(l->tok, cap * 4ul);
        if (a != NULL) l->tok = a;
        uint32_t *b = realloc(l->prev, cap * 4ul);
        if (b != NULL) l->prev = b;
        if (a == NULL || b == NULL) { lk_free(l); return false; }
        l->cap = cap;
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t at = l->n++;
        l->tok[at] = t[i];
        l->prev[at] = 0;
        if (at + 1 < LK_MIN) continue;
        uint32_t *h = &l->head[hash(l->tok + at)];
        l->prev[at] = *h;
        *h = at + 1;
    }
    l->got = 0;
    return true;
}
void lk_cut(lk_text *l, uint32_t n) {
    while (l->n > n) {   // the newest is the head of its chain
        const uint32_t at = --l->n;
        if (at + 1 >= LK_MIN) l->head[hash(l->tok + at)] = l->prev[at];
    }
    l->got = 0;
}
bool lk_set(lk_text *l, const uint32_t *t, uint32_t n) {
    uint32_t same = 0;
    while (same < n && same < l->n && l->tok[same] == t[same]) same++;
    lk_cut(l, same);
    return lk_add(l, t + same, n - same);
}

uint32_t lk_find(lk_text *l, uint32_t most, uint32_t *out, float *p) {
    // what a run of 3, 4, 5, 6, 8, 12, 16, 24 tokens was worth in ordinary text (DESIGN.md, plan 3.3); counts as 8 drafts
    static const float prior[LK_BUCKETS] = { 0.35f, 0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.9f, 0.95f };
    l->got = 0;
    if (l->n <= LK_MIN || most == 0) return 0;
    const uint32_t end = l->n - 1;
    uint32_t best = 0, from = 0;
    int left = 64;
    for (uint32_t q = l->prev[end]; q > 0 && left-- > 0; q = l->prev[q - 1]) {   // from the latest on
        uint32_t len = 0;
        while (len < LK_LEN && len < q && l->tok[q - 1 - len] == l->tok[end - len]) len++;
        if (len > best) { best = len; from = q; }
        if (len == LK_LEN) break;
    }
    if (best < LK_MIN) return 0;
    for (uint32_t i = 0; i < most; i++) {
        out[i] = from + i <= end ? l->tok[from + i] : out[from + i - end - 1];   // a loop goes on with itself
        const int b = bucket(best + i < LK_LEN ? best + i : LK_LEN);
        p[i] = (l->right[b] + 8 * prior[b]) / (l->tried[b] + 8);
    }
    l->len = best; l->got = most;
    return most;
}
void lk_learn(lk_text *l, uint32_t tried, uint32_t kept) {
    if (tried > l->got) tried = l->got;
    for (uint32_t i = 0; i < tried && i <= kept; i++) {
        const int b = bucket(l->len + i < LK_LEN ? l->len + i : LK_LEN);
        l->tried[b] = 0.97f * l->tried[b] + 1;
        l->right[b] = 0.97f * l->right[b] + (i < kept);
    }
}
