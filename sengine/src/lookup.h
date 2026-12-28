#ifndef SENGINE_LOOKUP_H
#define SENGINE_LOOKUP_H
// Drafts from the text itself: when the last tokens stood in it before, what
// followed them there (prompt lookup). Costs microseconds and no drafter; good for
// text that repeats itself: code being edited, quotes, tables, JSON.
#include <stdbool.h>
#include <stdint.h>
#define LK_MIN 3       // tokens that must be equal
#define LK_LEN 32      // longest run compared
#define LK_BUCKETS 8
typedef struct {
    uint32_t *tok, *prev, n, cap;         // prev[i]: 1 + the position before i that ends with the same LK_MIN tokens, 0: none
    uint32_t head[1u << 14];
    float right[LK_BUCKETS], tried[LK_BUCKETS];   // drafts after a run of that length, fading
    uint32_t len, got;                    // of the last lk_find: length of the run, drafts given
} lk_text;
void lk_free(lk_text *l);
// n tokens at the end; false: out of memory, the text is then empty
bool lk_add(lk_text *l, const uint32_t *t, uint32_t n);
void lk_cut(lk_text *l, uint32_t n);      // the text ends after n tokens
// The text is t[0, n) from here on: keeps what it has in common with the old one.
bool lk_set(lk_text *l, const uint32_t *t, uint32_t n);
// Up to most tokens that may follow, p: the chance of each if those before it are right. Returns how many.
uint32_t lk_find(lk_text *l, uint32_t most, uint32_t *out, float *p);
// tried of the last lk_find's drafts were checked, the first kept of them were right.
void lk_learn(lk_text *l, uint32_t tried, uint32_t kept);
#endif
