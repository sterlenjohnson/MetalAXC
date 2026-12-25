#include "ple_cache.h"

#include "dequant.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#define PLE_PAGE 4096u
#define PLE_MAX_ROW_BYTES 256u
#define PLE_MAX_READS (2 * SG_MAX_PLE_HEADS)
#define PLE_NONE UINT32_MAX

typedef struct {
    uint64_t key;    // page + 1, 0 = empty
    uint32_t slot;
} ple_ent;

typedef struct {
    uint64_t page;
    uint32_t slot;
} ple_read;

typedef struct {
    uint32_t first, count;
} ple_run;

struct sg_ple_cache {
    int      fd;
    int      fd_cached;
    uint64_t base_off;
    uint64_t row_bytes;
    uint32_t type;
    uint32_t n_pages;

    uint8_t  *pages;     // n_pages * PLE_PAGE, 4 KiB aligned
    uint64_t *key;       // per slot: page + 1, 0 = free
    uint32_t *lru_prev;  // doubly-linked LRU list (head = MRU, tail = LRU)
    uint32_t *lru_next;
    uint32_t  lru_head;
    uint32_t  lru_tail;
    uint32_t  n_valid;   // slots currently in the list

    ple_ent *tab;        // page -> slot, linear probing
    uint32_t tab_mask;

    // last request
    uint32_t token;
    int64_t  prev[8];
    uint32_t last_ctx[8];
    bool     has_key;
    uint64_t rows[SG_MAX_PLE_HEADS];
    uint32_t n_rows;
    uint32_t row_slot[SG_MAX_PLE_HEADS];
    uint32_t row_slot2[SG_MAX_PLE_HEADS];
    uint32_t row_off[SG_MAX_PLE_HEADS];
    bool     row_split[SG_MAX_PLE_HEADS];
    uint8_t  scratch[SG_MAX_PLE_HEADS][PLE_MAX_ROW_BYTES];

    ple_read reads[PLE_MAX_READS];
    uint32_t n_reads;
    ple_run  runs[PLE_MAX_READS];
    uint32_t n_runs;
    uint64_t req_pages[PLE_MAX_READS];
    uint32_t n_pages_req;

    uint64_t c_req, c_hit, c_read, c_bytes, c_calls, c_row_hit, c_row_miss;

    pthread_t       th;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    uint64_t        seq_req, seq_done;
    bool            quit;
    bool            io_error;
};

// ---- page table ------------------------------------------------------------

static uint64_t ple_hash(uint64_t key, uint32_t mask) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return key & mask;
}

static uint32_t ple_tab_find(const sg_ple_cache *pc, uint64_t key) {
    for (uint32_t i = (uint32_t)ple_hash(key, pc->tab_mask); pc->tab[i].key != 0;
         i = (i + 1) & pc->tab_mask) {
        if (pc->tab[i].key == key) {
            return pc->tab[i].slot;
        }
    }
    return UINT32_MAX;
}

static void ple_tab_insert(sg_ple_cache *pc, uint64_t key, uint32_t slot) {
    uint32_t i = (uint32_t)ple_hash(key, pc->tab_mask);
    while (pc->tab[i].key != 0) {
        i = (i + 1) & pc->tab_mask;
    }
    pc->tab[i].key = key;
    pc->tab[i].slot = slot;
}

// Backward-shift deletion keeps probe chains intact without tombstones.
static void ple_tab_remove(sg_ple_cache *pc, uint64_t key) {
    const uint32_t mask = pc->tab_mask;
    uint32_t i = (uint32_t)ple_hash(key, mask);
    while (pc->tab[i].key != key) {
        i = (i + 1) & mask;
    }
    pc->tab[i].key = 0;
    uint32_t j = i;
    for (;;) {
        j = (j + 1) & mask;
        if (pc->tab[j].key == 0) {
            break;
        }
        const uint32_t k = (uint32_t)ple_hash(pc->tab[j].key, mask);
        const bool movable = j > i ? (k <= i || k > j) : (k <= i && k > j);
        if (movable) {
            pc->tab[i] = pc->tab[j];
            pc->tab[j].key = 0;
            i = j;
        }
    }
}

// ---- O(1) LRU list ---------------------------------------------------------

static void ple_lru_unlink(sg_ple_cache *pc, uint32_t s) {
    const uint32_t p = pc->lru_prev[s];
    const uint32_t n = pc->lru_next[s];
    if (p != PLE_NONE) pc->lru_next[p] = n;
    else pc->lru_head = n;
    if (n != PLE_NONE) pc->lru_prev[n] = p;
    else pc->lru_tail = p;
    pc->lru_prev[s] = PLE_NONE;
    pc->lru_next[s] = PLE_NONE;
}

static void ple_lru_push_front(sg_ple_cache *pc, uint32_t s) {
    pc->lru_prev[s] = PLE_NONE;
    pc->lru_next[s] = pc->lru_head;
    if (pc->lru_head != PLE_NONE) pc->lru_prev[pc->lru_head] = s;
    else pc->lru_tail = s;
    pc->lru_head = s;
}

static void ple_lru_push_back(sg_ple_cache *pc, uint32_t s) {
    pc->lru_next[s] = PLE_NONE;
    pc->lru_prev[s] = pc->lru_tail;
    if (pc->lru_tail != PLE_NONE) pc->lru_next[pc->lru_tail] = s;
    else pc->lru_head = s;
    pc->lru_tail = s;
}

// Makes `page` resident and returns its slot, queueing a read if it missed.
static uint32_t ple_page_get(sg_ple_cache *pc, uint64_t page) {
    pc->c_req++;
    uint32_t s = ple_tab_find(pc, page + 1);
    if (s != UINT32_MAX) {
        pc->c_hit++;
        if (s != pc->lru_head) {
            ple_lru_unlink(pc, s);
            ple_lru_push_front(pc, s);
        }
        return s;
    }
    if (pc->n_valid == pc->n_pages) {
        const uint32_t v = pc->lru_tail;
        ple_lru_unlink(pc, v);
        if (pc->key[v] != 0) {   // 0: a slot dropped after a failed read
            ple_tab_remove(pc, pc->key[v]);
        }
        pc->key[v] = 0;
        s = v;
    } else {
        s = pc->n_valid++;
    }
    pc->key[s] = page + 1;
    ple_lru_push_front(pc, s);
    ple_tab_insert(pc, page + 1, s);
    pc->reads[pc->n_reads].page = page;
    pc->reads[pc->n_reads].slot = s;
    pc->n_reads++;
    return s;
}

// ---- SSD side --------------------------------------------------------------

// Fills every iovec completely, retrying short reads and EINTR.
static bool ple_preadv_full(int fd, struct iovec *iov, int n, uint64_t off) {
    while (n > 0) {
        const ssize_t r = preadv(fd, iov, n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        size_t left = (size_t)r;
        off += (uint64_t)r;
        while (n > 0 && left >= iov->iov_len) {
            left -= iov->iov_len;
            iov++;
            n--;
        }
        if (n > 0) {
            iov->iov_base = (uint8_t *)iov->iov_base + left;
            iov->iov_len -= left;
        }
    }
    return true;
}

static void *ple_io(void *arg) {
    sg_ple_cache *pc = arg;
    pthread_mutex_lock(&pc->mu);
    for (;;) {
        while (!pc->quit && pc->seq_done == pc->seq_req) {
            pthread_cond_wait(&pc->cv, &pc->mu);
        }
        if (pc->quit) {
            break;
        }
        pthread_mutex_unlock(&pc->mu);

        bool ok = true;
        uint64_t bytes = 0;
        uint64_t calls = 0;
        for (uint32_t r = 0; r < pc->n_runs && ok; r++) {
            struct iovec iov[PLE_MAX_READS];
            const ple_run *run = &pc->runs[r];
            for (uint32_t k = 0; k < run->count; k++) {
                iov[k].iov_base = pc->pages + (size_t)pc->reads[run->first + k].slot * PLE_PAGE;
                iov[k].iov_len = PLE_PAGE;
            }
            // A ubatch-sized gather can produce runs longer than IOV_MAX.
            const uint64_t off = pc->reads[run->first].page * PLE_PAGE;
            for (uint32_t done = 0; done < run->count && ok; done += IOV_MAX) {
                const uint32_t n = run->count - done > IOV_MAX ? IOV_MAX : run->count - done;
                calls++;
                ok = ple_preadv_full(pc->fd, iov + done, (int)n,
                                     off + (uint64_t)done * PLE_PAGE);
            }
            bytes += (uint64_t)run->count * PLE_PAGE;
        }

        pthread_mutex_lock(&pc->mu);
        pc->c_calls += calls;
        if (ok) {
            pc->c_read += pc->n_reads;
            pc->c_bytes += bytes;
        } else {
            // The request's pages were entered in the table when it was
            // planned. Their bytes are garbage now, so take them out again;
            // otherwise every later lookup would be a "hit" on bad data. The
            // main thread only touches the table after seeing seq_done move,
            // which happens below under the same mutex. Pushing to lru_tail
            // makes the dropped slots the first eviction victims.
            for (uint32_t i = 0; i < pc->n_reads; i++) {
                const uint32_t slot = pc->reads[i].slot;
                if (pc->key[slot] != 0) {
                    ple_tab_remove(pc, pc->key[slot]);
                    pc->key[slot] = 0;
                }
                ple_lru_unlink(pc, slot);
                ple_lru_push_back(pc, slot);
            }
            pc->io_error = true;
        }
        pc->seq_done = pc->seq_req;
        pthread_cond_broadcast(&pc->cv);
    }
    pthread_mutex_unlock(&pc->mu);
    return NULL;
}

// ---- requests --------------------------------------------------------------

static uint32_t ple_rows(const sg_hparams *h, uint32_t token, const int64_t *prev_tok,
                         uint32_t ctx_out[8], uint64_t *rows) {
    uint32_t ctx[8] = { 0 };
    ctx[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < h->ple_ngram; s++) {
        const int64_t prev = cut ? -1 : prev_tok[s - 1];
        cut = cut || prev < 0 || prev == (int64_t)h->ple_eos_token;
        ctx[s] = cut ? h->ple_eos_token : (uint32_t)prev;
    }
    uint32_t hi = 0;
    for (uint32_t ng = 2; ng <= h->ple_ngram; ng++) {
        uint64_t mix = (uint64_t)ctx[0] * h->ple_layer_multipliers[0];
        for (uint32_t j = 1; j < ng; j++) {
            mix ^= (uint64_t)ctx[j] * h->ple_layer_multipliers[j];
        }
        for (uint32_t g = 0; g < h->ple_heads_per_ngram; g++, hi++) {
            rows[hi] = mix % h->ple_head_vocab[hi] + h->ple_head_offsets[hi];
        }
    }
    if (ctx_out != NULL) {
        memcpy(ctx_out, ctx, sizeof(ctx));
    }
    return hi;
}

bool sg_ple_cache_fetch_rows(sg_ple_cache *pc, const uint64_t *rows, uint32_t n) {
    if (n > SG_MAX_PLE_HEADS) {
        return false;
    }
    pthread_mutex_lock(&pc->mu);
    while (pc->seq_done != pc->seq_req) {
        pthread_cond_wait(&pc->cv, &pc->mu);
    }
    pthread_mutex_unlock(&pc->mu);

    pc->n_rows = n;
    pc->n_reads = 0;
    pc->io_error = false;
    pc->has_key = false;   // explicit rows replace whatever the prefetch key named
    for (uint32_t i = 0; i < n; i++) {
        pc->rows[i] = rows[i];
        const uint64_t off = pc->base_off + rows[i] * pc->row_bytes;
        const uint64_t page = off / PLE_PAGE;
        pc->row_off[i] = (uint32_t)(off % PLE_PAGE);
        pc->row_split[i] = pc->row_off[i] + pc->row_bytes > PLE_PAGE;
        const uint64_t r0 = pc->c_req, h0 = pc->c_hit;
        pc->row_slot[i] = ple_page_get(pc, page);
        pc->row_slot2[i] = pc->row_split[i] ? ple_page_get(pc, page + 1) : 0;
        if (pc->c_req - r0 == pc->c_hit - h0) pc->c_row_hit++;
        else pc->c_row_miss++;
    }

    // sort the queued reads by page; insertion sort, at most 2 * heads entries
    for (uint32_t i = 1; i < pc->n_reads; i++) {
        const ple_read v = pc->reads[i];
        uint32_t j = i;
        while (j > 0 && pc->reads[j - 1].page > v.page) {
            pc->reads[j] = pc->reads[j - 1];
            j--;
        }
        pc->reads[j] = v;
    }
    // coalesce consecutive pages into runs
    pc->n_runs = 0;
    for (uint32_t i = 0; i < pc->n_reads;) {
        uint32_t j = i + 1;
        while (j < pc->n_reads && pc->reads[j].page == pc->reads[j - 1].page + 1) {
            j++;
        }
        pc->runs[pc->n_runs].first = i;
        pc->runs[pc->n_runs].count = j - i;
        pc->n_runs++;
        i = j;
    }
    pc->n_pages_req = 0;
    for (uint32_t i = 0; i < pc->n_reads; i++) {
        pc->req_pages[pc->n_pages_req++] = pc->reads[i].page;
    }

    // All pages already resident: avoid waking the background I/O thread.
    if (pc->n_reads == 0) {
        return true;
    }

    pthread_mutex_lock(&pc->mu);
    pc->seq_req++;
    pthread_cond_broadcast(&pc->cv);
    pthread_mutex_unlock(&pc->mu);
    return true;
}

bool sg_ple_prefetch(sg_ple_cache *pc, const sg_hparams *h, uint32_t token,
                     const int64_t *prev_tok) {
    bool same = pc->has_key && pc->token == token;
    for (uint32_t i = 0; i < 8 && same; i++) {
        same = pc->prev[i] == prev_tok[i];
    }
    if (same) {
        return true;
    }
    uint64_t rows[SG_MAX_PLE_HEADS];
    uint32_t ctx[8];
    const uint32_t n = ple_rows(h, token, prev_tok, ctx, rows);
    if (!sg_ple_cache_fetch_rows(pc, rows, n)) {
        return false;
    }
    pc->token = token;
    memcpy(pc->prev, prev_tok, sizeof(pc->prev));
    memcpy(pc->last_ctx, ctx, sizeof(pc->last_ctx));
    pc->has_key = true;
    return true;
}

bool sg_ple_wait(sg_ple_cache *pc, const uint8_t *rows[SG_MAX_PLE_HEADS]) {
    pthread_mutex_lock(&pc->mu);
    while (pc->seq_done != pc->seq_req) {
        pthread_cond_wait(&pc->cv, &pc->mu);
    }
    const bool ok = !pc->io_error;
    pthread_mutex_unlock(&pc->mu);
    if (!ok) {
        pc->has_key = false;   // a retry with the same token must read again
        return false;          // the row bytes are not valid
    }
    for (uint32_t i = 0; i < pc->n_rows; i++) {
        const uint8_t *p = pc->pages + (size_t)pc->row_slot[i] * PLE_PAGE + pc->row_off[i];
        if (!pc->row_split[i]) {
            rows[i] = p;
            continue;
        }
        const uint32_t n1 = (uint32_t)(PLE_PAGE - pc->row_off[i]);
        memcpy(pc->scratch[i], p, n1);
        memcpy(pc->scratch[i] + n1, pc->pages + (size_t)pc->row_slot2[i] * PLE_PAGE,
               (size_t)(pc->row_bytes - n1));
        rows[i] = pc->scratch[i];
    }
    return ok;
}

// ---- parallel batched prefill fetch --------------------------------------

typedef struct {
    uint32_t first;
    uint32_t len;
} ple_brun;

typedef struct {
    int               fd;
    const uint64_t   *uniq_pages;
    uint8_t          *tmp_pages;
    const ple_brun   *runs;
    uint32_t          n_runs;
    _Atomic uint32_t  next_run;
    _Atomic int       io_err;
} ple_bctx;

static int cmp_u64_ple(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a;
    const uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static bool ple_pread_full(int fd, uint8_t *buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = pread(fd, buf + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static void *ple_batch_worker(void *arg) {
    ple_bctx *ctx = (ple_bctx *)arg;
    for (;;) {
        const uint32_t ri = atomic_fetch_add_explicit(&ctx->next_run, 1u, memory_order_relaxed);
        if (ri >= ctx->n_runs) break;
        if (atomic_load_explicit(&ctx->io_err, memory_order_relaxed)) break;
        const ple_brun run = ctx->runs[ri];
        const uint64_t off = ctx->uniq_pages[run.first] * PLE_PAGE;
        uint8_t *dst = ctx->tmp_pages + (size_t)run.first * PLE_PAGE;
        const size_t len = (size_t)run.len * PLE_PAGE;
        if (!ple_pread_full(ctx->fd, dst, len, off)) {
            atomic_store_explicit(&ctx->io_err, 1, memory_order_relaxed);
            break;
        }
    }
    return NULL;
}

static uint32_t ple_bsearch_u64(const uint64_t *arr, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < key) lo = mid + 1;
        else if (arr[mid] > key) hi = mid;
        else return mid;
    }
    return UINT32_MAX;
}

// Inserts a freshly-read page into the LRU without waking ple_io.
static void ple_lru_insert_loaded(sg_ple_cache *pc, uint64_t page, const uint8_t *data) {
    uint32_t s = ple_tab_find(pc, page + 1);
    if (s != UINT32_MAX) {
        if (s != pc->lru_head) {
            ple_lru_unlink(pc, s);
            ple_lru_push_front(pc, s);
        }
        return;
    }
    if (pc->n_valid == pc->n_pages) {
        const uint32_t v = pc->lru_tail;
        ple_lru_unlink(pc, v);
        if (pc->key[v] != 0) ple_tab_remove(pc, pc->key[v]);
        pc->key[v] = 0;
        s = v;
    } else {
        s = pc->n_valid++;
    }
    memcpy(pc->pages + (size_t)s * PLE_PAGE, data, PLE_PAGE);
    pc->key[s] = page + 1;
    ple_lru_push_front(pc, s);
    ple_tab_insert(pc, page + 1, s);
}

bool sg_ple_fetch_batch(sg_ple_cache *pc, const sg_hparams *h,
                        const uint32_t *tokens, uint32_t T,
                        int64_t *prev_tok, float *out_rows) {
    if (pc == NULL || h == NULL || tokens == NULL || prev_tok == NULL || out_rows == NULL || T == 0) {
        return false;
    }
    const uint32_t nh = h->ple_n_heads;
    const uint32_t hd = h->ple_head_dim;
    if (nh == 0 || nh > SG_MAX_PLE_HEADS) return false;

    pthread_mutex_lock(&pc->mu);
    while (pc->seq_done != pc->seq_req) {
        pthread_cond_wait(&pc->cv, &pc->mu);
    }
    pthread_mutex_unlock(&pc->mu);

    const size_t total_rows = (size_t)T * nh;
    uint64_t *page1 = malloc(total_rows * sizeof(uint64_t));
    uint32_t *row_off = malloc(total_rows * sizeof(uint32_t));
    uint32_t *hit_slot1 = malloc(total_rows * sizeof(uint32_t));
    uint32_t *hit_slot2 = malloc(total_rows * sizeof(uint32_t));
    uint8_t  *is_split = malloc(total_rows * sizeof(uint8_t));
    uint64_t *miss_pages = malloc(total_rows * 2 * sizeof(uint64_t));
    if (!page1 || !row_off || !hit_slot1 || !hit_slot2 || !is_split || !miss_pages) {
        free(page1); free(row_off); free(hit_slot1); free(hit_slot2); free(is_split); free(miss_pages);
        return false;
    }

    uint32_t n_miss = 0;
    uint64_t row_buf[SG_MAX_PLE_HEADS];
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t got = ple_rows(h, tokens[t], prev_tok, NULL, row_buf);
        for (uint32_t s = 7; s > 0; s--) prev_tok[s] = prev_tok[s - 1];
        prev_tok[0] = (int64_t)tokens[t];
        if (got != nh) {
            free(page1); free(row_off); free(hit_slot1); free(hit_slot2); free(is_split); free(miss_pages);
            return false;
        }
        for (uint32_t hi = 0; hi < nh; hi++) {
            const size_t idx = (size_t)t * nh + hi;
            const uint64_t off = pc->base_off + row_buf[hi] * pc->row_bytes;
            const uint64_t p1 = off / PLE_PAGE;
            const uint32_t ro = (uint32_t)(off % PLE_PAGE);
            const bool sp = (ro + pc->row_bytes > PLE_PAGE);
            page1[idx] = p1;
            row_off[idx] = ro;
            is_split[idx] = sp ? 1u : 0u;

            uint64_t r0 = pc->c_req, h0 = pc->c_hit;
            pc->c_req++;
            uint32_t s1 = ple_tab_find(pc, p1 + 1);
            if (s1 != UINT32_MAX) {
                pc->c_hit++;
                if (s1 != pc->lru_head) { ple_lru_unlink(pc, s1); ple_lru_push_front(pc, s1); }
            } else {
                miss_pages[n_miss++] = p1;
            }
            hit_slot1[idx] = s1;

            uint32_t s2 = UINT32_MAX;
            if (sp) {
                pc->c_req++;
                s2 = ple_tab_find(pc, p1 + 2);
                if (s2 != UINT32_MAX) {
                    pc->c_hit++;
                    if (s2 != pc->lru_head) { ple_lru_unlink(pc, s2); ple_lru_push_front(pc, s2); }
                } else {
                    miss_pages[n_miss++] = p1 + 1;
                }
            }
            hit_slot2[idx] = s2;
            if (pc->c_req - r0 == pc->c_hit - h0) pc->c_row_hit++;
            else pc->c_row_miss++;
        }
    }

    uint64_t *uniq_pages = NULL;
    uint32_t n_uniq = 0;
    uint8_t *tmp_pages = NULL;
    ple_brun *runs = NULL;
    uint32_t n_runs = 0;
    bool ok = true;

    if (n_miss > 0) {
        qsort(miss_pages, n_miss, sizeof(uint64_t), cmp_u64_ple);
        uniq_pages = miss_pages;
        for (uint32_t i = 0; i < n_miss; i++) {
            if (n_uniq == 0 || uniq_pages[i] != uniq_pages[n_uniq - 1]) {
                uniq_pages[n_uniq++] = uniq_pages[i];
            }
        }
        tmp_pages = malloc((size_t)n_uniq * PLE_PAGE);
        runs = malloc((size_t)n_uniq * sizeof(ple_brun));
        if (!tmp_pages || !runs) {
            ok = false;
        } else {
            for (uint32_t i = 0; i < n_uniq;) {
                uint32_t j = i + 1;
                while (j < n_uniq && j - i < 64 && uniq_pages[j] == uniq_pages[j - 1] + 1) {
                    j++;
                }
                runs[n_runs].first = i;
                runs[n_runs].len = j - i;
                n_runs++;
                i = j;
            }
            ple_bctx ctx;
            ctx.fd = (getenv("SG_PLE_NOCACHE") == NULL && pc->fd_cached >= 0) ? pc->fd_cached : pc->fd;
            ctx.uniq_pages = uniq_pages;
            ctx.tmp_pages = tmp_pages;
            ctx.runs = runs;
            ctx.n_runs = n_runs;
            atomic_init(&ctx.next_run, 0u);
            atomic_init(&ctx.io_err, 0);

            const uint32_t n_workers = n_runs < 16 ? n_runs : 16;
            if (n_workers <= 1) {
                ple_batch_worker(&ctx);
            } else {
                pthread_t th[16];
                uint32_t started = 0;
                for (uint32_t w = 0; w < n_workers; w++) {
                    if (pthread_create(&th[w], NULL, ple_batch_worker, &ctx) == 0) {
                        started++;
                    } else {
                        ple_batch_worker(&ctx);
                        break;
                    }
                }
                for (uint32_t w = 0; w < started; w++) {
                    pthread_join(th[w], NULL);
                }
            }
            if (atomic_load(&ctx.io_err) != 0) ok = false;
        }
        if (ok) {
            pthread_mutex_lock(&pc->mu);
            pc->c_read += n_uniq;
            pc->c_bytes += (uint64_t)n_uniq * PLE_PAGE;
            pc->c_calls += n_runs;
            pthread_mutex_unlock(&pc->mu);
        }
    }

    uint8_t scratch[PLE_MAX_ROW_BYTES];
    for (size_t idx = 0; idx < total_rows && ok; idx++) {
        const uint8_t *p1_ptr = NULL;
        if (hit_slot1[idx] != UINT32_MAX) {
            p1_ptr = pc->pages + (size_t)hit_slot1[idx] * PLE_PAGE;
        } else {
            const uint32_t ui = ple_bsearch_u64(uniq_pages, n_uniq, page1[idx]);
            if (ui == UINT32_MAX) { ok = false; break; }
            p1_ptr = tmp_pages + (size_t)ui * PLE_PAGE;
        }
        const uint8_t *src = p1_ptr + row_off[idx];
        if (is_split[idx]) {
            const uint8_t *p2_ptr = NULL;
            if (hit_slot2[idx] != UINT32_MAX) {
                p2_ptr = pc->pages + (size_t)hit_slot2[idx] * PLE_PAGE;
            } else {
                const uint32_t ui = ple_bsearch_u64(uniq_pages, n_uniq, page1[idx] + 1);
                if (ui == UINT32_MAX) { ok = false; break; }
                p2_ptr = tmp_pages + (size_t)ui * PLE_PAGE;
            }
            const uint32_t n1 = PLE_PAGE - row_off[idx];
            memcpy(scratch, src, n1);
            memcpy(scratch + n1, p2_ptr, (size_t)(pc->row_bytes - n1));
            src = scratch;
        }
        if (!sg_dequant_row(pc->type, src, out_rows + idx * hd, hd)) {
            ok = false;
            break;
        }
    }

    // Populate the LRU with the tail min(n_uniq, n_pages) pages for warm reuse.
    if (ok && n_uniq > 0) {
        const uint32_t keep = n_uniq < pc->n_pages ? n_uniq : pc->n_pages;
        const uint32_t start = n_uniq - keep;
        for (uint32_t i = start; i < n_uniq; i++) {
            ple_lru_insert_loaded(pc, uniq_pages[i], tmp_pages + (size_t)i * PLE_PAGE);
        }
    }
    pc->n_reads = 0;
    pc->has_key = false;

    free(runs);
    free(tmp_pages);
    free(page1);
    free(row_off);
    free(hit_slot1);
    free(hit_slot2);
    free(is_split);
    free(miss_pages);
    return ok;
}

// ---- lifecycle -------------------------------------------------------------

sg_ple_cache *sg_ple_cache_init(const char *path, uint64_t base_off, uint64_t row_bytes,
                                uint32_t type, uint32_t n_pages, char *err, size_t errlen) {
    if (row_bytes == 0 || row_bytes > PLE_MAX_ROW_BYTES) {
        snprintf(err, errlen, "PLE row of %llu bytes unsupported", (unsigned long long)row_bytes);
        return NULL;
    }
    if (n_pages < 2 * SG_MAX_PLE_HEADS) {
        n_pages = 2 * SG_MAX_PLE_HEADS;
    }
    sg_ple_cache *pc = calloc(1, sizeof(*pc));
    if (pc == NULL) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    pc->fd = open(path, O_RDONLY);
    if (pc->fd < 0) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        free(pc);
        return NULL;
    }
    // Streaming the table must not evict the rest of the model's page cache.
    (void)fcntl(pc->fd, F_NOCACHE, 1);
    pc->fd_cached = open(path, O_RDONLY);
    if (pc->fd_cached < 0) pc->fd_cached = pc->fd;
    pc->base_off = base_off;
    pc->row_bytes = row_bytes;
    pc->type = type;
    pc->n_pages = n_pages;

    uint32_t cap = 1;
    while (cap < 4 * n_pages && cap <= (1u << 30)) {
        cap <<= 1;
    }
    pc->tab_mask = cap - 1;
    pc->lru_head = PLE_NONE;
    pc->lru_tail = PLE_NONE;
    const bool ok =
        posix_memalign((void **)&pc->pages, PLE_PAGE, (size_t)n_pages * PLE_PAGE) == 0 &&
        (pc->key = calloc(n_pages, sizeof(*pc->key))) != NULL &&
        (pc->lru_prev = malloc((size_t)n_pages * sizeof(*pc->lru_prev))) != NULL &&
        (pc->lru_next = malloc((size_t)n_pages * sizeof(*pc->lru_next))) != NULL &&
        (pc->tab = calloc(cap, sizeof(*pc->tab))) != NULL;
    if (!ok) {
        snprintf(err, errlen, "out of memory for %u PLE pages", n_pages);
        if (pc->fd_cached >= 0 && pc->fd_cached != pc->fd) close(pc->fd_cached);
        close(pc->fd);
        free(pc->pages);
        free(pc->key);
        free(pc->lru_prev);
        free(pc->lru_next);
        free(pc->tab);
        free(pc);
        return NULL;
    }
    for (uint32_t i = 0; i < n_pages; i++) {
        pc->lru_prev[i] = PLE_NONE;
        pc->lru_next[i] = PLE_NONE;
    }
    pthread_mutex_init(&pc->mu, NULL);
    pthread_cond_init(&pc->cv, NULL);
    if (pthread_create(&pc->th, NULL, ple_io, pc) != 0) {
        snprintf(err, errlen, "cannot start PLE io thread");
        pthread_mutex_destroy(&pc->mu);
        pthread_cond_destroy(&pc->cv);
        if (pc->fd_cached >= 0 && pc->fd_cached != pc->fd) close(pc->fd_cached);
        close(pc->fd);
        free(pc->pages);
        free(pc->key);
        free(pc->lru_prev);
        free(pc->lru_next);
        free(pc->tab);
        free(pc);
        return NULL;
    }
    return pc;
}

sg_ple_cache *sg_ple_cache_for_model(const sg_model *m, uint32_t n_pages,
                                     char *err, size_t errlen) {
    const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
    if (t == NULL || t->n_dims < 2) {
        snprintf(err, errlen, "no PLE table");
        return NULL;
    }
    const char *path = sg_gguf_shard_path(m->g, t->shard);
    const uint64_t off = sg_gguf_tensor_file_offset(m->g, t);
    if (path == NULL || off == UINT64_MAX) {
        snprintf(err, errlen, "cannot locate the PLE table file");
        return NULL;
    }
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(t) / t->dims[1];
    return sg_ple_cache_init(path, off, row_bytes, t->type, n_pages, err, errlen);
}

void sg_ple_cache_free(sg_ple_cache *pc) {
    if (pc == NULL) {
        return;
    }
    pthread_mutex_lock(&pc->mu);
    pc->quit = true;
    pthread_cond_broadcast(&pc->cv);
    pthread_mutex_unlock(&pc->mu);
    pthread_join(pc->th, NULL);
    pthread_mutex_destroy(&pc->mu);
    pthread_cond_destroy(&pc->cv);
    if (pc->fd_cached >= 0 && pc->fd_cached != pc->fd) close(pc->fd_cached);
    close(pc->fd);
    free(pc->pages);
    free(pc->key);
    free(pc->lru_prev);
    free(pc->lru_next);
    free(pc->tab);
    free(pc);
}

void sg_ple_cache_stats(const sg_ple_cache *pc, sg_ple_stats *st) {
    // c_read/c_bytes/c_calls are written by the io thread under mu
    pthread_mutex_lock((pthread_mutex_t *)&pc->mu);
    st->req = pc->c_req;
    st->hit = pc->c_hit;
    st->read = pc->c_read;
    st->bytes = pc->c_bytes;
    st->calls = pc->c_calls;
    st->row_hit = pc->c_row_hit;
    st->row_miss = pc->c_row_miss;
    pthread_mutex_unlock((pthread_mutex_t *)&pc->mu);
}

const uint64_t *sg_ple_cache_rows(const sg_ple_cache *pc, uint32_t *n) {
    *n = pc->n_rows;
    return pc->rows;
}

const uint32_t *sg_ple_cache_ctx(const sg_ple_cache *pc) {
    return pc->last_ctx;
}

const uint64_t *sg_ple_cache_pages(const sg_ple_cache *pc, uint32_t *n) {
    *n = pc->n_pages_req;
    return pc->req_pages;
}
