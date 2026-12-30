// GPT-2-style byte-level BPE tokenizer. See tokenizer.h.

#include "tokenizer.h"
#include "unicode_tables.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HASH_SEED  0xcbf29ce484222325ull
#define HASH_PRIME 0x100000001b3ull

typedef struct {
    uint64_t key;      // (left_id << 32) | right_id; UINT64_MAX = empty
    uint32_t rank;
    uint32_t result;
} pair_entry;

struct sg_tokenizer {
    const sg_gguf *g;
    bool tekken, o200k, num3;   // splitter, see split_match
    bool whole;           // merges only cut what is no token
    bool plain;           // Gemma 4: tokens are plain UTF-8 with U+2581 for a space and <0xXX> for other bytes
    uint32_t       n_vocab;
    sg_str        *tokens;        // borrowed from the file mapping
    int32_t       *token_types;   // copied

    uint32_t       vocab_mask;
    uint32_t      *vocab_slots;   // id + 1; 0 = empty

    uint32_t       pair_mask;
    pair_entry    *pairs;

    struct special {
        uint32_t id;
        uint32_t type;
    } *specials;
    uint32_t       n_specials;
    uint8_t        special_first[256];   // by first byte: 1 = user-defined, 2 = any special

    uint32_t       b2u[256];
    int32_t        u2b[0x200];
};

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (p == NULL) {
        fprintf(stderr, "metalaxc: out of memory\n");
        abort();
    }
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (q == NULL) {
        fprintf(stderr, "metalaxc: out of memory\n");
        abort();
    }
    return q;
}

static uint64_t hash_bytes(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = HASH_SEED;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= HASH_PRIME;
    }
    return h;
}

// ---- unicode helpers ----------------------------------------------------

static bool range_has(const sg_uni_range *r, uint32_t count, uint32_t cp) {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (cp < r[mid].lo) {
            hi = mid;
        } else if (cp > r[mid].hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

// O(1) ASCII fast path for cp < 128; avoids repeated Unicode binary searches on ASCII text.
enum {
    ASC_L  = 1u << 0,
    ASC_N  = 1u << 1,
    ASC_LL = 1u << 2,
    ASC_LU = 1u << 3,
    ASC_SP = 1u << 4,
};

static inline uint8_t ascii_cls(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return ASC_L | ASC_LL;
    if (cp >= 'A' && cp <= 'Z') return ASC_L | ASC_LU;
    if (cp >= '0' && cp <= '9') return ASC_N;
    if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return ASC_SP;
    return 0;
}

static inline bool cp_is_letter(uint32_t cp) { return cp < 128 ? (ascii_cls(cp) & ASC_L) != 0 : range_has(SG_UNI_L, SG_UNI_L_COUNT, cp); }
static inline bool cp_is_mark(uint32_t cp)   { return cp < 128 ? false : range_has(SG_UNI_M, SG_UNI_M_COUNT, cp); }
static inline bool cp_is_number(uint32_t cp) { return cp < 128 ? (ascii_cls(cp) & ASC_N) != 0 : range_has(SG_UNI_N, SG_UNI_N_COUNT, cp); }
static inline bool cp_is_lower(uint32_t cp)  { return cp < 128 ? (ascii_cls(cp) & ASC_LL) != 0 : range_has(SG_UNI_LL, SG_UNI_LL_COUNT, cp); }
static inline bool cp_is_upper(uint32_t cp)  { return cp < 128 ? (ascii_cls(cp) & ASC_LU) != 0 : range_has(SG_UNI_LUT, SG_UNI_LUT_COUNT, cp); }   // and title case
static inline bool cp_is_space(uint32_t cp)  { return cp < 128 ? (ascii_cls(cp) & ASC_SP) != 0 : range_has(SG_UNI_SPACE, SG_UNI_SPACE_COUNT, cp); }

static size_t utf8_put(uint32_t cp, char *dst) {
    if (cp < 0x80) {
        dst[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        dst[0] = (char)(0xC0 | (cp >> 6));
        dst[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        dst[0] = (char)(0xE0 | (cp >> 12));
        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    dst[0] = (char)(0xF0 | (cp >> 18));
    dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

// Decodes UTF-8 into codepoints; off[k] is the byte offset of codepoint k and
// off[count] = n. Invalid bytes become U+FFFD and advance one byte.
static size_t utf8_decode(const char *s, size_t n, uint32_t *cps, uint32_t *off) {
    size_t i = 0, k = 0;
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = 0xFFFD;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
            const uint32_t x = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            if (x >= 0x80) { cp = x; len = 2; }
        } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n &&
                   ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
            const uint32_t x = ((uint32_t)(c & 0x0F) << 12) |
                               ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                               ((unsigned char)s[i + 2] & 0x3F);
            if (x >= 0x800 && (x < 0xD800 || x > 0xDFFF)) { cp = x; len = 3; }
        } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n &&
                   ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
                   ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
            const uint32_t x = ((uint32_t)(c & 0x07) << 18) |
                               ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                               ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) |
                               ((unsigned char)s[i + 3] & 0x3F);
            if (x >= 0x10000 && x <= 0x10FFFF) { cp = x; len = 4; }
        }
        off[k] = (uint32_t)i;
        cps[k] = cp;
        k++;
        i += len;
    }
    off[k] = (uint32_t)n;
    return k;
}

// Length in bytes of the UTF-8 sequence starting at s.
static size_t utf8_seq_len(const char *s) {
    const unsigned char c = (unsigned char)s[0];
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

// ---- the qwen-style pre-tokenizer splitter -------------------------------
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// | \p{N}
// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+

static bool is_punct_like(uint32_t cp) {
    return !cp_is_space(cp) && !cp_is_letter(cp) && !cp_is_mark(cp) && !cp_is_number(cp);
}

static uint32_t lower_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
}

// The tekken splitter ("tekken", "pixtral") cuts words where a capital follows
// a small letter. U: letters and marks but no small ones, l: but no capitals.
//   [^\r\n\p{L}\p{N}]?U*l+ | [^\r\n\p{L}\p{N}]?U+l*
// | \p{N} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | the whitespace rules above
static bool tek_u(uint32_t cp) { return (cp_is_letter(cp) && !cp_is_lower(cp)) || cp_is_mark(cp); }
static bool tek_l(uint32_t cp) { return (cp_is_letter(cp) && !cp_is_upper(cp)) || cp_is_mark(cp); }
static size_t tek_word(const uint32_t *cps, size_t n, size_t i) {
    const bool pre = cps[i] != '\r' && cps[i] != '\n' && !cp_is_letter(cps[i]) && !cp_is_number(cps[i]);
    for (int form = 0; form < 2; form++) for (int with = pre; with >= 0; with--) {
        const size_t s = i + (size_t)with;
        size_t j = s;
        while (j < n && tek_u(cps[j])) j++;
        if (form == 1) { if (j > s) return j - i; continue; }   // no small letter follows, or form 0 had matched
        while (j > s && !(j < n && tek_l(cps[j]))) j--;         // U* gives back until l+ has its first
        if (j >= n || !tek_l(cps[j])) continue;
        while (j < n && tek_l(cps[j])) j++;
        return j - i;
    }
    return 0;
}

// after an apostrophe: characters of 's 't 'm 'd 're 've 'll, else 0
static size_t contraction(const uint32_t *cps, size_t n, size_t i) {
    if (i + 1 >= n || cps[i] != '\'') return 0;
    const uint32_t d = lower_cp(cps[i + 1]), e = i + 2 < n ? lower_cp(cps[i + 2]) : 0;
    if (d == 's' || d == 't' || d == 'm' || d == 'd') return 2;
    return ((d == 'r' || d == 'v') && e == 'e') || (d == 'l' && e == 'l') ? 3 : 0;
}

// o200k ("gpt-4o", "inkling2"): as tekken, but a contraction stays with its word
// and up to 3 digits stay together.
static size_t split_match(const uint32_t *cps, size_t n, size_t i, bool tekken, bool o200k, bool num3) {
    const uint32_t c = cps[i];

    if (tekken) {
        size_t j = i + (c == ' ');
        const size_t w = tek_word(cps, n, i), s = j;
        if (w > 0) return w + (o200k ? contraction(cps, n, i + w) : 0);
        while (j < n && !cp_is_space(cps[j]) && !cp_is_letter(cps[j]) && !cp_is_number(cps[j])) j++;
        if (j > s) {
            while (j < n && (cps[j] == '\r' || cps[j] == '\n' || cps[j] == '/')) j++;
            return j - i;
        }
    }

    // 1. contractions
    if (!tekken) {
        const size_t w = contraction(cps, n, i);
        if (w > 0) return w;
    }

    // 2. optional prefix + letter/mark run
    if (cp_is_letter(c) || cp_is_mark(c)) {
        size_t j = i;
        while (j < n && (cp_is_letter(cps[j]) || cp_is_mark(cps[j]))) j++;
        return j - i;
    }
    if (c != '\r' && c != '\n' && !cp_is_number(c) && i + 1 < n &&
        (cp_is_letter(cps[i + 1]) || cp_is_mark(cps[i + 1]))) {
        size_t j = i + 1;
        while (j < n && (cp_is_letter(cps[j]) || cp_is_mark(cps[j]))) j++;
        return j - i;
    }

    // 3. digits
    if (cp_is_number(c)) {
        size_t j = i + 1;
        if (num3) {   // groups of 3 counted from the right
            while (j < n && cp_is_number(cps[j])) j++;
            return (j - i) % 3 ? (j - i) % 3 : 3;
        }
        while (o200k && j < n && j < i + 3 && cp_is_number(cps[j])) j++;
        return j - i;
    }

    // 4. optional space + punctuation run + trailing newlines
    if ((c == ' ' && i + 1 < n && is_punct_like(cps[i + 1])) || is_punct_like(c)) {
        size_t j = i;
        if (c == ' ') j++;
        while (j < n && is_punct_like(cps[j])) j++;
        while (j < n && (cps[j] == '\r' || cps[j] == '\n')) j++;
        return j - i;
    }

    // whitespace alternatives
    if (cp_is_space(c)) {
        size_t j = i;
        while (j < n && cp_is_space(cps[j])) j++;

        // 5. \s*[\r\n]+ : up to and including the last newline in the run
        size_t last_nl = SIZE_MAX;
        for (size_t k = i; k < j; k++) {
            if (cps[k] == '\r' || cps[k] == '\n') last_nl = k;
        }
        if (last_nl != SIZE_MAX) {
            return last_nl + 1 - i;
        }
        // 6. \s+(?!\S): the run reaches end of input
        if (j == n) {
            return j - i;
        }
        // 7. \s+ : greedy minus one when another whitespace char follows
        return j - i >= 2 ? j - i - 1 : 1;
    }

    // 8. fallback: one codepoint
    return 1;
}

// ---- vocab and merge tables ---------------------------------------------

static uint32_t vocab_find(const sg_tokenizer *t, const char *s, size_t n) {
    uint32_t i = (uint32_t)hash_bytes(s, n) & t->vocab_mask;
    for (;;) {
        const uint32_t slot = t->vocab_slots[i];
        if (slot == 0) {
            return UINT32_MAX;
        }
        const uint32_t id = slot - 1;
        if (t->tokens[id].len == n && memcmp(t->tokens[id].data, s, n) == 0) {
            return id;
        }
        i = (i + 1) & t->vocab_mask;
    }
}

static uint32_t pair_hash(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    key ^= key >> 33;
    return (uint32_t)key;
}

static uint32_t pair_find(const sg_tokenizer *t, uint32_t l, uint32_t r, uint32_t *result) {
    const uint64_t key = ((uint64_t)l << 32) | r;
    uint32_t i = pair_hash(key) & t->pair_mask;
    for (;;) {
        const pair_entry *e = &t->pairs[i];
        if (e->key == UINT64_MAX) {
            return UINT32_MAX;
        }
        if (e->key == key) {
            if (result != NULL) *result = e->result;
            return e->rank;
        }
        i = (i + 1) & t->pair_mask;
    }
}

static void pair_insert(sg_tokenizer *t, uint32_t l, uint32_t r, uint32_t rank, uint32_t result) {
    const uint64_t key = ((uint64_t)l << 32) | r;
    uint32_t i = pair_hash(key) & t->pair_mask;
    for (;;) {
        pair_entry *e = &t->pairs[i];
        if (e->key == UINT64_MAX) {
            e->key = key;
            e->rank = rank;
            e->result = result;
            return;
        }
        if (e->key == key) {
            return;   // duplicate pair keeps its first (lowest) rank
        }
        i = (i + 1) & t->pair_mask;
    }
}

// ---- BPE -----------------------------------------------------------------

// Long pieces: the same merges from a heap (lowest rank first, then the leftmost).
typedef struct { uint32_t rank, i, l, r; } bpe_cand;
static bool cand_less(const bpe_cand *a, const bpe_cand *b) { return a->rank != b->rank ? a->rank < b->rank : a->i < b->i; }
static void cand_push(const sg_tokenizer *t, bpe_cand *h, size_t *nh, const uint32_t *sym, const uint32_t *next, uint32_t i, uint32_t end) {
    if (i == end || next[i] == end) return;
    const uint32_t rank = pair_find(t, sym[i], sym[next[i]], NULL);
    if (rank == UINT32_MAX) return;
    const bpe_cand c = { rank, i, sym[i], sym[next[i]] };
    size_t k = (*nh)++;
    while (k > 0 && cand_less(&c, &h[(k - 1) / 2])) { h[k] = h[(k - 1) / 2]; k = (k - 1) / 2; }
    h[k] = c;
}
static void bpe_merge_heap(const sg_tokenizer *t, uint32_t *sym, size_t *n) {
    const uint32_t end = (uint32_t)*n, dead = UINT32_MAX;
    uint32_t *next = xmalloc((size_t)end * 4), *prev = xmalloc((size_t)end * 4);
    bpe_cand *h = xmalloc((size_t)end * 3 * sizeof(*h));   // a pair at the start, two for each merge
    size_t nh = 0;
    for (uint32_t i = 0; i < end; i++) { next[i] = i + 1; prev[i] = i ? i - 1 : end; }
    for (uint32_t i = 0; i < end; i++) cand_push(t, h, &nh, sym, next, i, end);
    while (nh > 0) {
        const bpe_cand c = h[0], last = h[--nh];
        size_t k = 0;
        for (size_t m; (m = 2 * k + 1) < nh; k = m) {
            if (m + 1 < nh && cand_less(&h[m + 1], &h[m])) m++;
            if (!cand_less(&h[m], &last)) break;
            h[k] = h[m];
        }
        if (nh > 0) h[k] = last;
        const uint32_t r = next[c.i];
        if (sym[c.i] != c.l || sym[c.i] == dead || r == end || sym[r] != c.r) continue;   // one of the two is gone
        pair_find(t, c.l, c.r, &sym[c.i]);
        sym[r] = dead;
        next[c.i] = next[r];
        if (next[r] != end) prev[next[r]] = c.i;
        cand_push(t, h, &nh, sym, next, prev[c.i], end);
        cand_push(t, h, &nh, sym, next, c.i, end);
    }
    size_t m = 0;
    for (uint32_t i = 0; i < end; i++) if (sym[i] != dead) sym[m++] = sym[i];
    *n = m;
    free(h); free(prev); free(next);
}
static void bpe_merge(const sg_tokenizer *t, uint32_t *sym, size_t *n) {
    if (*n > 48) { bpe_merge_heap(t, sym, n); return; }
    while (*n > 1) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_res  = 0;
        size_t   best_i    = 0;
        for (size_t i = 0; i + 1 < *n; i++) {
            uint32_t res = 0;
            const uint32_t rank = pair_find(t, sym[i], sym[i + 1], &res);
            if (rank != UINT32_MAX && rank < best_rank) {
                best_rank = rank;
                best_res  = res;
                best_i    = i;
            }
        }
        if (best_rank == UINT32_MAX) {
            break;
        }
        sym[best_i] = best_res;
        memmove(&sym[best_i + 1], &sym[best_i + 2], (*n - best_i - 2) * sizeof(uint32_t));
        (*n)--;
    }
}

static void out_push(uint32_t **a, size_t *n, size_t *cap, uint32_t v) {
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *a = xrealloc(*a, *cap * sizeof(uint32_t));
    }
    (*a)[(*n)++] = v;
}

// Byte-encodes one regex piece, then BPE-merges it.
static void encode_piece(const sg_tokenizer *t, const char *s, size_t n,
                         uint32_t **out, size_t *n_out, size_t *cap) {
    if (n == 0) {
        return;
    }
    char enc_stk[256];
    const size_t enc_cap = n * 3 + 1;
    char *enc = enc_cap <= sizeof(enc_stk) ? enc_stk : xmalloc(enc_cap);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (t->plain && s[i] != ' ') enc[m++] = s[i];
        else m += utf8_put(t->plain ? 0x2581 : t->b2u[(unsigned char)s[i]], enc + m);
    }

    const uint32_t whole = t->whole || (t->plain && s[0] == '\n') ? vocab_find(t, enc, m) : UINT32_MAX;
    if (whole != UINT32_MAX) {
        out_push(out, n_out, cap, whole);
        if (enc != enc_stk) free(enc);
        return;
    }
    uint32_t sym_stk[256];
    uint32_t *sym = (m + 1) <= 256 ? sym_stk : xmalloc((m + 1) * sizeof(uint32_t));
    size_t ns = 0;
    size_t i = 0;
    while (i < m) {
        size_t l = utf8_seq_len(enc + i);
        if (l > m - i) l = m - i;
        const uint32_t id = vocab_find(t, enc + i, l);
        if (id != UINT32_MAX) {
            sym[ns++] = id;
        } else if (t->plain) {   // no merge has a byte token
            for (size_t k = 0; k < l; k++) {
                char b[8];
                const uint32_t bi = vocab_find(t, b, (size_t)snprintf(b, sizeof(b), "<0x%02X>", (unsigned char)enc[i + k]));
                if (bi != UINT32_MAX) sym[ns++] = bi;
            }
        }
        i += l;
    }
    bpe_merge(t, sym, &ns);
    for (size_t k = 0; k < ns; k++) {
        out_push(out, n_out, cap, sym[k]);
    }
    if (sym != sym_stk) free(sym);
    if (enc != enc_stk) free(enc);
}

static void encode_raw(const sg_tokenizer *t, const char *s, size_t n,
                       uint32_t **out, size_t *n_out, size_t *cap) {
    if (t->plain) {   // lines and runs of line ends
        for (size_t i = 0, j; i < n; i = j) {
            for (j = i + 1; j < n && (s[j] == '\n') == (s[i] == '\n'); j++) {}
            encode_piece(t, s + i, j - i, out, n_out, cap);
        }
        return;
    }
    uint32_t *cps = xmalloc((n + 1) * sizeof(uint32_t));
    uint32_t *off = xmalloc((n + 2) * sizeof(uint32_t));
    const size_t nc = utf8_decode(s, n, cps, off);
    size_t i = 0;
    while (i < nc) {
        size_t m = split_match(cps, nc, i, t->tekken || t->o200k, t->o200k, t->num3);
        if (m == 0) m = 1;
        encode_piece(t, s + off[i], off[i + m] - off[i], out, n_out, cap);
        i += m;
    }
    free(off);
    free(cps);
}

// ---- init ----------------------------------------------------------------

sg_tokenizer *sg_tokenizer_init(const sg_gguf *g, char *err, size_t errlen) {
#define FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); goto fail; } while (0)

    const sg_gguf_value *tok_v = sg_gguf_find(g, "tokenizer.ggml.tokens");
    if (tok_v == NULL || tok_v->type != SG_GGUF_TYPE_ARRAY ||
        tok_v->v.arr.type != SG_GGUF_TYPE_STRING || tok_v->v.arr.n == 0) {
        snprintf(err, errlen, "tokenizer.ggml.tokens missing or not a string array");
        return NULL;
    }

    sg_tokenizer *t = calloc(1, sizeof(*t));
    if (t == NULL) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    t->g       = g;
    t->n_vocab = (uint32_t)tok_v->v.arr.n;
    t->tokens  = xmalloc(t->n_vocab * sizeof(sg_str));
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        t->tokens[i] = tok_v->v.arr.items[i].v.str;
    }

    const sg_gguf_value *pre = sg_gguf_find(g, "tokenizer.ggml.pre");
    if (pre != NULL && pre->type == SG_GGUF_TYPE_STRING) {
        const sg_str p = pre->v.str;
        t->tekken = (p.len == 6 && memcmp(p.data, "tekken", 6) == 0) || (p.len == 7 && memcmp(p.data, "pixtral", 7) == 0);
        t->num3 = p.len == 11 && memcmp(p.data, "tekken-num3", 11) == 0;   // Mistral 5
        t->tekken = t->tekken || t->num3;
        const bool ink = p.len == 8 && memcmp(p.data, "inkling2", 8) == 0;
        t->o200k = ink || (p.len == 6 && memcmp(p.data, "gpt-4o", 6) == 0);
        t->whole = t->tekken || ink;
    }

    const sg_gguf_value *mdl = sg_gguf_find(g, "tokenizer.ggml.model");
    if (mdl != NULL && mdl->type == SG_GGUF_TYPE_STRING) t->plain = mdl->v.str.len == 6 && memcmp(mdl->v.str.data, "gemma4", 6) == 0;

    // token types (optional)
    const sg_gguf_value *tt_v = sg_gguf_find(g, "tokenizer.ggml.token_type");
    if (tt_v != NULL && tt_v->type == SG_GGUF_TYPE_ARRAY &&
        tt_v->v.arr.type == SG_GGUF_TYPE_INT32 && tt_v->v.arr.n >= t->n_vocab) {
        t->token_types = xmalloc(t->n_vocab * sizeof(int32_t));
        for (uint32_t i = 0; i < t->n_vocab; i++) {
            t->token_types[i] = tt_v->v.arr.items[i].v.i32;
        }
    }

    // vocab hash
    uint32_t cap = 1;
    while (cap < t->n_vocab * 2) cap <<= 1;
    t->vocab_mask  = cap - 1;
    t->vocab_slots = calloc(cap, sizeof(uint32_t));
    if (t->vocab_slots == NULL) FAIL("out of memory");
    for (uint32_t id = 0; id < t->n_vocab; id++) {
        uint32_t i = (uint32_t)hash_bytes(t->tokens[id].data, t->tokens[id].len) & t->vocab_mask;
        while (t->vocab_slots[i] != 0) {
            i = (i + 1) & t->vocab_mask;
        }
        t->vocab_slots[i] = id + 1;
    }

    // merges
    const sg_gguf_value *mg_v = sg_gguf_find(g, "tokenizer.ggml.merges");
    uint64_t n_merges = 0;
    if (mg_v != NULL && mg_v->type == SG_GGUF_TYPE_ARRAY &&
        mg_v->v.arr.type == SG_GGUF_TYPE_STRING) {
        n_merges = mg_v->v.arr.n;
    }
    uint32_t pcap = 1;
    while (pcap < (n_merges ? n_merges * 2 : 1024)) pcap <<= 1;
    t->pair_mask = pcap - 1;
    t->pairs     = xmalloc((size_t)pcap * sizeof(pair_entry));
    memset(t->pairs, 0xFF, (size_t)pcap * sizeof(pair_entry));

    size_t cat_max = 1;
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        if (t->tokens[i].len > cat_max) cat_max = t->tokens[i].len;
    }
    char *cat = xmalloc(cat_max * 2 + 1);

    for (uint64_t i = 0; i < n_merges; i++) {
        const sg_str *mg = &mg_v->v.arr.items[i].v.str;
        // split at the first space after position 0
        size_t sp = 0;   // Gemma's tokens hold no space, but line ends
        for (size_t k = 1; k < mg->len; k++) {
            if (mg->data[k] == ' ') { sp = k; break; }
        }
        if (sp == 0) continue;
        const char *l = mg->data;
        const size_t ln = sp;
        const char *r = mg->data + sp + 1;
        const size_t rn = mg->len - sp - 1;
        const uint32_t li = vocab_find(t, l, ln);
        const uint32_t ri = vocab_find(t, r, rn);
        if (li == UINT32_MAX || ri == UINT32_MAX) continue;
        memcpy(cat, l, ln);
        memcpy(cat + ln, r, rn);
        const uint32_t res = vocab_find(t, cat, ln + rn);
        if (res == UINT32_MAX) continue;
        pair_insert(t, li, ri, (uint32_t)i, res);
    }
    free(cat);

    // special tokens: CONTROL (3), USER_DEFINED (4), UNKNOWN (2)
    if (t->token_types != NULL) {
        t->specials = xmalloc(64 * sizeof(*t->specials));
        uint32_t scap = 64;
        for (uint32_t id = 0; id < t->n_vocab; id++) {
            const int32_t ty = t->token_types[id];
            if (ty != 2 && ty != 3 && ty != 4) continue;
            if (t->n_specials == scap) {
                scap *= 2;
                t->specials = xrealloc(t->specials, scap * sizeof(*t->specials));
            }
            t->specials[t->n_specials].id   = id;
            t->specials[t->n_specials].type = (uint32_t)ty;
            if (t->tokens[id].len > 0) {
                t->special_first[(uint8_t)t->tokens[id].data[0]] |= ty == 4 ? 3u : 2u;
            }
            t->n_specials++;
        }
        // longest text first
        for (uint32_t i = 1; i < t->n_specials; i++) {
            struct special tmp = t->specials[i];
            uint32_t j = i;
            while (j > 0 && t->tokens[t->specials[j - 1].id].len < t->tokens[tmp.id].len) {
                t->specials[j] = t->specials[j - 1];
                j--;
            }
            t->specials[j] = tmp;
        }
    }

    // GPT-2 byte <-> unicode alphabet
    int next = 0;
    for (int b = 0; b < 256; b++) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        t->b2u[b] = printable ? (uint32_t)b : (uint32_t)(256 + next++);
    }
    for (int i = 0; i < 0x200; i++) {
        t->u2b[i] = -1;
    }
    for (int b = 0; b < 256; b++) {
        t->u2b[t->b2u[b]] = b;
    }

    return t;

fail:
    sg_tokenizer_free(t);
    return NULL;
#undef FAIL
}

void sg_tokenizer_free(sg_tokenizer *t) {
    if (t == NULL) return;
    free(t->tokens);
    free(t->token_types);
    free(t->vocab_slots);
    free(t->pairs);
    free(t->specials);
    free(t);
}

uint32_t sg_tokenizer_n_vocab(const sg_tokenizer *t) { return t->n_vocab; }

const char *sg_tokenizer_token_text(const sg_tokenizer *t, uint32_t id, size_t *len) {
    if (id >= t->n_vocab) {
        *len = 0;
        return NULL;
    }
    *len = t->tokens[id].len;
    return t->tokens[id].data;
}

// ---- encode / decode -----------------------------------------------------

static int special_at(const sg_tokenizer *t, const char *text, size_t len,
                      size_t pos, bool parse_special) {
    // called at every byte of the text: most bytes start no special token
    if ((t->special_first[(uint8_t)text[pos]] & (parse_special ? 2u : 1u)) == 0) return -1;
    for (uint32_t i = 0; i < t->n_specials; i++) {
        const uint32_t id = t->specials[i].id;
        const uint32_t ty = t->specials[i].type;
        const bool matchable = parse_special ? (ty == 2 || ty == 3 || ty == 4) : (ty == 4);
        if (!matchable) continue;
        const sg_str *tok = &t->tokens[id];
        if (tok->len > 0 && tok->len <= len - pos && memcmp(text + pos, tok->data, tok->len) == 0) {
            return (int)id;
        }
    }
    return -1;
}

uint32_t *sg_tokenizer_encode(const sg_tokenizer *t, const char *text, size_t len,
                              bool parse_special, size_t *n_out) {
    uint32_t *out = NULL;
    size_t n = 0, cap = 0;

    size_t pos = 0;
    while (pos < len) {
        const int sp = special_at(t, text, len, pos, parse_special);
        if (sp >= 0) {
            out_push(&out, &n, &cap, (uint32_t)sp);
            pos += t->tokens[sp].len;
            continue;
        }
        const size_t start = pos;
        pos++;
        while (pos < len && special_at(t, text, len, pos, parse_special) < 0) {
            pos++;
        }
        encode_raw(t, text + start, pos - start, &out, &n, &cap);
    }

    *n_out = n;
    return out;
}

static inline void char_reserve(char **a, size_t *cap, size_t need) {
    if (need <= *cap) return;
    size_t nc = *cap ? *cap * 2 : 64;
    while (nc < need) nc *= 2;
    *a = xrealloc(*a, nc);
    *cap = nc;
}

static inline void char_push(char **a, size_t *n, size_t *cap, char c) {
    if (*n == *cap) char_reserve(a, cap, *n + 1);
    (*a)[(*n)++] = c;
}

char *sg_tokenizer_decode(const sg_tokenizer *t, const uint32_t *ids, size_t n,
                          bool keep_special, size_t *len_out) {
    size_t cap = n * 4 + 64;
    char *out = xmalloc(cap);
    size_t len = 0;

    for (size_t i = 0; i < n; i++) {
        const uint32_t id = ids[i];
        if (id >= t->n_vocab) continue;
        const int32_t ty = t->token_types ? t->token_types[id] : 1;
        if (ty == 3 && !keep_special) continue;   // CONTROL
        const sg_str *tok = &t->tokens[id];
        char_reserve(&out, &cap, len + tok->len + 1);
        size_t j = 0;
        if (t->plain) {
            if (ty == 6 && tok->len == 6) { out[len++] = (char)strtol(tok->data + 1, NULL, 16); continue; }   // <0xXX>
            while (j < tok->len) {
                const bool sp = tok->len - j >= 3 && memcmp(tok->data + j, "\xE2\x96\x81", 3) == 0;
                out[len++] = sp ? ' ' : tok->data[j];
                j += sp ? 3 : 1;
            }
            continue;
        }
        while (j < tok->len) {
            const unsigned char c0 = (unsigned char)tok->data[j];
            // Fast path: printable ASCII byte maps directly via u2b[c0].
            if (c0 < 0x80) {
                out[len++] = t->u2b[c0] >= 0 ? (char)t->u2b[c0] : (char)c0;
                j++;
                continue;
            }
            // Fast path: 2-byte UTF-8 covering U+0080..U+01FF (all GPT-2 remapped bytes live in 0x100..0x143).
            if (c0 >= 0xC2 && c0 <= 0xC7 && j + 1 < tok->len && ((unsigned char)tok->data[j + 1] & 0xC0) == 0x80) {
                const uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | ((unsigned char)tok->data[j + 1] & 0x3F);
                if (cp < 0x200 && t->u2b[cp] >= 0) {
                    out[len++] = (char)t->u2b[cp];
                    j += 2;
                    continue;
                }
            }
            const char *p = tok->data + j;
            const size_t want = utf8_seq_len(p), left = tok->len - j;
            const size_t l = want < left ? want : left;
            uint32_t cps[4], off[5];   // broken UTF-8 decodes to one entry per byte
            const uint32_t cp = utf8_decode(p, l, cps, off) == 1 ? cps[0] : 0xFFFD;
            if (cp < 0x200 && t->u2b[cp] >= 0) {
                out[len++] = (char)t->u2b[cp];
            } else {
                memcpy(out + len, p, l);
                len += l;
            }
            j += l;
        }
    }

    char_push(&out, &len, &cap, '\0');
    *len_out = len - 1;
    return out;
}
