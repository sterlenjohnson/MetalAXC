#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include "ple_cache.h"
#include "cpu_budget.h"

#include "dequant.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define PLE_PAGE 4096u
#define PLE_MAX_ROW_BYTES 256u
#define PLE_MAX_READS (2 * SG_MAX_PLE_HEADS)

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

typedef struct {
    uint64_t key;    // page + 1, 0 = free
    uint32_t prev;   // intrusive doubly-linked LRU list (head = MRU, tail = LRU)
    uint32_t next;
} ple_slot;

struct sg_ple_cache {
    int      fd;
    uint64_t file_size;
    uint64_t base_off;
    uint64_t row_bytes;
    uint32_t type;
    uint32_t n_pages;

    uint8_t  *pages;     // n_pages * PLE_PAGE, 4 KiB aligned
    ple_slot *slots;     // per slot: key + LRU links packed into 16 B
    uint32_t  lru_head;
    uint32_t  lru_tail;
    uint32_t  n_valid;   // slots currently in the table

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

    uint64_t c_req, c_hit, c_read, c_bytes, c_calls, c_row_hit, c_row_miss, c_wait_ns;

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

static void ple_lru_unlink(sg_ple_cache *pc, uint32_t s) {
    const uint32_t p = pc->slots[s].prev, n = pc->slots[s].next;
    if (p != UINT32_MAX) pc->slots[p].next = n;
    else if (pc->lru_head == s) pc->lru_head = n;
    if (n != UINT32_MAX) pc->slots[n].prev = p;
    else if (pc->lru_tail == s) pc->lru_tail = p;
    pc->slots[s].prev = pc->slots[s].next = UINT32_MAX;
}

static void ple_lru_push_head(sg_ple_cache *pc, uint32_t s) {
    pc->slots[s].prev = UINT32_MAX;
    pc->slots[s].next = pc->lru_head;
    if (pc->lru_head != UINT32_MAX) pc->slots[pc->lru_head].prev = s;
    else pc->lru_tail = s;
    pc->lru_head = s;
}

static void ple_lru_push_tail(sg_ple_cache *pc, uint32_t s) {
    pc->slots[s].next = UINT32_MAX;
    pc->slots[s].prev = pc->lru_tail;
    if (pc->lru_tail != UINT32_MAX) pc->slots[pc->lru_tail].next = s;
    else pc->lru_head = s;
    pc->lru_tail = s;
}

// Forgets the page in slot s; the slot is the next one to be reused.
static void ple_drop(sg_ple_cache *pc, uint32_t s) {
    if (pc->slots[s].key != 0) {
        ple_tab_remove(pc, pc->slots[s].key);
        pc->slots[s].key = 0;
    }
    ple_lru_unlink(pc, s);
    ple_lru_push_tail(pc, s);
}

// Whether all rows lie inside the file, whose size is looked up again when one
// does not. Only while the I/O thread is idle.
static bool ple_rows_in_file(sg_ple_cache *pc, const uint64_t *rows, uint32_t n) {
    uint64_t end = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t r1 = 0, bytes = 0, e = 0;
        if (__builtin_add_overflow(rows[i], (uint64_t)1, &r1) ||
            __builtin_mul_overflow(r1, pc->row_bytes, &bytes) ||
            __builtin_add_overflow(pc->base_off, bytes, &e)) {
            return false;
        }
        if (e > end) end = e;
    }
    struct stat st;
    if (end > pc->file_size && fstat(pc->fd, &st) == 0 && (uint64_t)st.st_size > pc->file_size) {
        // the page the file ended in was read with zeros after the end
        const uint32_t s = ple_tab_find(pc, pc->file_size / PLE_PAGE + 1);
        if (s != UINT32_MAX) ple_drop(pc, s);
        pc->file_size = (uint64_t)st.st_size;
    }
    return end <= pc->file_size;
}

// Makes `page` resident and returns its slot, queueing a read if it missed.
static uint32_t ple_page_get(sg_ple_cache *pc, uint64_t page, uint64_t *d_req, uint64_t *d_hit) {
    (*d_req)++;
    uint32_t s = ple_tab_find(pc, page + 1);
    if (s != UINT32_MAX) {
        (*d_hit)++;
        if (s != pc->lru_head) {
            ple_lru_unlink(pc, s);
            ple_lru_push_head(pc, s);
        }
        return s;
    }
    if (pc->n_valid == pc->n_pages) {
        const uint32_t v = pc->lru_tail;
        ple_lru_unlink(pc, v);
        if (pc->slots[v].key != 0) {   // 0: a slot dropped after a failed read
            ple_tab_remove(pc, pc->slots[v].key);
        }
        pc->slots[v].key = 0;
        s = v;
    } else {
        s = pc->n_valid++;
        pc->slots[s].prev = pc->slots[s].next = UINT32_MAX;
    }
    pc->slots[s].key = page + 1;
    ple_lru_push_head(pc, s);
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

        // One token's rows are scattered single pages: read one after another
        // they cost ~0.1 ms each, so the runs go to the SSD side by side.
        __block atomic_bool failed = false;
        __block _Atomic uint64_t bytes = 0;
        const uint64_t file_size = pc->file_size;
        sg_cpu_apply_io(SG_CPU_PHASE_DECODE, pc->n_runs, ^(size_t r) {
            struct iovec iov[PLE_MAX_READS];
            const ple_run *run = &pc->runs[r];
            uint64_t run_bytes = 0;
            for (uint32_t k = 0; k < run->count; k++) {
                const uint64_t page_off = pc->reads[run->first + k].page * PLE_PAGE;
                uint8_t *dst = pc->pages + (size_t)pc->reads[run->first + k].slot * PLE_PAGE;
                // every row was checked to end inside the file, so its last page
                // starts there; what follows the end belongs to no row
                const uint64_t avail = file_size - page_off;
                const size_t len = avail >= PLE_PAGE ? PLE_PAGE : (size_t)avail;
                if (len < PLE_PAGE) {
                    memset(dst + len, 0, PLE_PAGE - len);
                }
                iov[k].iov_base = dst;
                iov[k].iov_len = len;
                run_bytes += len;
            }
            // A ubatch-sized gather can produce runs longer than IOV_MAX.
            const uint64_t off = pc->reads[run->first].page * PLE_PAGE;
            for (uint32_t done = 0; done < run->count; done += IOV_MAX) {
                const uint32_t n = run->count - done > IOV_MAX ? IOV_MAX : run->count - done;
                if (!ple_preadv_full(pc->fd, iov + done, (int)n, off + (uint64_t)done * PLE_PAGE)) {
                    atomic_store(&failed, true);
                    return;
                }
            }
            atomic_fetch_add(&bytes, run_bytes);
        });
        const bool ok = !atomic_load(&failed);

        pthread_mutex_lock(&pc->mu);
        pc->c_calls += pc->n_runs;
        if (ok) {
            pc->c_read += pc->n_reads;
            pc->c_bytes += atomic_load(&bytes);
        } else {
            // The request's pages were entered in the table when it was
            // planned. Their bytes are garbage now, so take them out again;
            // otherwise every later lookup would be a "hit" on bad data. The
            // main thread only touches the table after seeing seq_done move,
            // which happens below under the same mutex. Pushing to lru_tail
            // makes the slots the first eviction victims.
            for (uint32_t i = 0; i < pc->n_reads; i++) {
                ple_drop(pc, pc->reads[i].slot);
            }
            pc->io_error = true;
        }
        pc->seq_done = pc->seq_req;
        pthread_cond_signal(&pc->cv);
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
    if (!ple_rows_in_file(pc, rows, n)) {   // nothing is read, sg_ple_wait reports it
        pc->n_runs = pc->n_pages_req = 0;
        pc->io_error = true;
        return true;
    }
    uint64_t d_req = 0, d_hit = 0, d_rhit = 0, d_rmiss = 0;
    for (uint32_t i = 0; i < n; i++) {
        pc->rows[i] = rows[i];
        const uint64_t off = pc->base_off + rows[i] * pc->row_bytes;
        const uint64_t page = off / PLE_PAGE;
        pc->row_off[i] = (uint32_t)(off % PLE_PAGE);
        pc->row_split[i] = pc->row_off[i] + pc->row_bytes > PLE_PAGE;
        const uint64_t r0 = d_req, h0 = d_hit;
        pc->row_slot[i] = ple_page_get(pc, page, &d_req, &d_hit);
        pc->row_slot2[i] = pc->row_split[i] ? ple_page_get(pc, page + 1, &d_req, &d_hit) : 0;
        if (d_req - r0 == d_hit - h0) d_rhit++;
        else d_rmiss++;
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

    pthread_mutex_lock(&pc->mu);
    pc->c_req += d_req;
    pc->c_hit += d_hit;
    pc->c_row_hit += d_rhit;
    pc->c_row_miss += d_rmiss;
    if (pc->n_reads > 0) {
        pc->seq_req++;
        pthread_cond_signal(&pc->cv);
    }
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
    if (pc->seq_done != pc->seq_req) {
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        while (pc->seq_done != pc->seq_req) {
            pthread_cond_wait(&pc->cv, &pc->mu);
        }
        pc->c_wait_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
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
    struct stat st;
    if (fstat(pc->fd, &st) != 0 || st.st_size <= 0) {
        snprintf(err, errlen, "stat %s: %s", path, strerror(errno));
        close(pc->fd);
        free(pc);
        return NULL;
    }
    pc->file_size = (uint64_t)st.st_size;
    // Streaming the table must not evict the rest of the model's page cache.
    (void)fcntl(pc->fd, F_NOCACHE, 1);
    pc->base_off = base_off;
    pc->row_bytes = row_bytes;
    pc->type = type;
    pc->n_pages = n_pages;
    pc->lru_head = UINT32_MAX;
    pc->lru_tail = UINT32_MAX;

    uint64_t cap = 1;
    while (cap < 4ull * n_pages && cap <= (1ull << 31)) {
        cap <<= 1;
    }
    if (cap > (1ull << 31)) {
        snprintf(err, errlen, "PLE page count %u too large", n_pages);
        close(pc->fd);
        free(pc);
        return NULL;
    }
    pc->tab_mask = (uint32_t)(cap - 1);
    const bool ok =
        posix_memalign((void **)&pc->pages, PLE_PAGE, (size_t)n_pages * PLE_PAGE) == 0 &&
        (pc->slots = calloc(n_pages, sizeof(*pc->slots))) != NULL &&
        (pc->tab = calloc((size_t)cap, sizeof(*pc->tab))) != NULL;
    if (!ok) {
        snprintf(err, errlen, "out of memory for %u PLE pages", n_pages);
        close(pc->fd);
        free(pc->pages);
        free(pc->slots);
        free(pc->tab);
        free(pc);
        return NULL;
    }
    pthread_mutex_init(&pc->mu, NULL);
    pthread_cond_init(&pc->cv, NULL);
    if (pthread_create(&pc->th, NULL, ple_io, pc) != 0) {
        snprintf(err, errlen, "cannot start PLE io thread");
        pthread_mutex_destroy(&pc->mu);
        pthread_cond_destroy(&pc->cv);
        close(pc->fd);
        free(pc->pages);
        free(pc->slots);
        free(pc->tab);
        free(pc);
        return NULL;
    }
    return pc;
}

sg_ple_cache *sg_ple_cache_for_model(const sg_model *m, uint32_t n_pages,
                                     char *err, size_t errlen) {
    const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
    if (t == NULL || t->n_dims < 2 || t->dims[1] == 0) {
        snprintf(err, errlen, "no PLE table");
        return NULL;
    }
    const char *path = sg_gguf_shard_path(m->g, t->shard);
    const uint64_t off = sg_gguf_tensor_file_offset(m->g, t);
    const uint64_t nbytes = sg_gguf_tensor_nbytes(t);
    if (path == NULL || off == UINT64_MAX || nbytes == 0 || nbytes == UINT64_MAX) {
        snprintf(err, errlen, "cannot locate the PLE table file");
        return NULL;
    }
    const uint64_t row_bytes = nbytes / t->dims[1];
    return sg_ple_cache_init(path, off, row_bytes, t->type, n_pages, err, errlen);
}

// ---- a whole tile's rows ---------------------------------------------------

// Rows of the 38 GiB table, ms (mapped file / dispatch_apply / 48 threads):
// 64 rows 2.0 / 1.0 / 1.6, 1024: 23 / 9.3 / 8.3, 29,696: 450+ / - / 150.
#define PLE_GATHER_THREADS 48
#define PLE_GATHER_STEP 16
#define PLE_GATHER_FEW 512   // up to here (drafted steps) dispatch_apply

typedef struct {
    uint64_t page;
    uint32_t off;
    uint32_t idx;
} ple_gitem;

typedef struct {
    int fd;
    uint64_t base_off, row_bytes;
    uint32_t type, dim;
    const uint64_t *rows;
    size_t n;
    const ple_gitem *items;
    const uint32_t *grp_off;
    size_t n_grps;
    float *dst;
    atomic_size_t next;
    atomic_bool failed;
} ple_gather;

static int ple_gitem_cmp(const void *a, const void *b) {
    const uint64_t pa = ((const ple_gitem *)a)->page;
    const uint64_t pb = ((const ple_gitem *)b)->page;
    return (pa > pb) - (pa < pb);
}

// Row i, through buf: two pages, page aligned, as a row can end in the next one.
static void ple_gather_row(ple_gather *g, size_t i, uint8_t *buf) {
    uint64_t roff = 0, off = 0;
    if (__builtin_mul_overflow(g->rows[i], g->row_bytes, &roff) ||
        __builtin_add_overflow(g->base_off, roff, &off)) {
        atomic_store(&g->failed, true);
        return;
    }
    const uint64_t page = off - off % PLE_PAGE;
    const size_t need = (size_t)(off - page + g->row_bytes), len = need > PLE_PAGE ? 2 * PLE_PAGE : PLE_PAGE;
    if (need > 2 * PLE_PAGE) {
        atomic_store(&g->failed, true);
        return;
    }
    size_t got = 0;
    while (got < need) {   // the file can end after the row
        const ssize_t r = pread(g->fd, buf + got, len - got, (off_t)(page + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += (size_t)r;
    }
    if (got < need || !sg_dequant_row(g->type, buf + (off - page), g->dst + i * g->dim, g->dim)) {
        atomic_store(&g->failed, true);
    }
}

static void ple_gather_group(ple_gather *g, size_t grp, uint8_t *buf) {
    const uint32_t i0 = g->grp_off[grp], i1 = g->grp_off[grp + 1];
    const uint64_t page_off = g->items[i0].page * PLE_PAGE;
    size_t need = 0;
    for (uint32_t k = i0; k < i1; k++) {
        const size_t end = (size_t)g->items[k].off + (size_t)g->row_bytes;
        if (end > need) need = end;
    }
    if (need > 2 * PLE_PAGE) {
        atomic_store(&g->failed, true);
        return;
    }
    const size_t len = need > PLE_PAGE ? 2 * PLE_PAGE : PLE_PAGE;
    size_t got = 0;
    while (got < need) {
        const ssize_t r = pread(g->fd, buf + got, len - got, (off_t)(page_off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += (size_t)r;
    }
    if (got < need) {
        atomic_store(&g->failed, true);
        return;
    }
    for (uint32_t k = i0; k < i1; k++) {
        const ple_gitem it = g->items[k];
        if (!sg_dequant_row(g->type, buf + it.off, g->dst + (size_t)it.idx * g->dim, g->dim)) {
            atomic_store(&g->failed, true);
            return;
        }
    }
}

static void *ple_gather_work(void *arg) {
    ple_gather *g = arg;
    _Alignas(PLE_PAGE) uint8_t buf[2 * PLE_PAGE];
    if (g->items != NULL) {
        while (!atomic_load_explicit(&g->failed, memory_order_relaxed)) {
            const size_t from = atomic_fetch_add(&g->next, PLE_GATHER_STEP);
            if (from >= g->n_grps) break;
            for (size_t gi = from; gi < from + PLE_GATHER_STEP && gi < g->n_grps; gi++) {
                ple_gather_group(g, gi, buf);
            }
            sg_cpu_throttle_point(SG_CPU_PHASE_PREFILL);
        }
    } else {
        while (!atomic_load_explicit(&g->failed, memory_order_relaxed)) {
            const size_t from = atomic_fetch_add(&g->next, PLE_GATHER_STEP);
            if (from >= g->n) break;
            for (size_t i = from; i < from + PLE_GATHER_STEP && i < g->n; i++) ple_gather_row(g, i, buf);
            sg_cpu_throttle_point(SG_CPU_PHASE_PREFILL);
        }
    }
    return NULL;
}

bool sg_ple_gather_fd(int fd, uint64_t base_off, uint64_t row_bytes, uint32_t type,
                      const uint64_t *rows, size_t n, float *dst, uint32_t dim) {
    uint32_t bs = 0, bb = 0;
    if (row_bytes == 0 || row_bytes > PLE_MAX_ROW_BYTES || dim == 0 ||
        !sg_ggml_type_traits(type, &bs, &bb) || bs == 0 || (dim % bs) != 0 ||
        (uint64_t)(dim / bs) * bb > row_bytes) return false;
    ple_gather g = { .fd = fd, .base_off = base_off, .row_bytes = row_bytes, .type = type, .dim = dim,
                     .rows = rows, .n = n, .dst = dst };
    if (n <= PLE_GATHER_FEW) {
        ple_gather *const pg = &g;
        sg_cpu_apply_io(SG_CPU_PHASE_DECODE, n, ^(size_t i) {
            _Alignas(PLE_PAGE) uint8_t buf[2 * PLE_PAGE];
            ple_gather_row(pg, i, buf);
        });
        return !atomic_load(&g.failed);
    }
    // Sort and deduplicate by 4 KiB page so repeated tokens/adjacent rows read each page once.
    ple_gitem *items = n <= UINT32_MAX ? malloc(n * sizeof(*items)) : NULL;
    uint32_t *grp_off = items != NULL ? malloc((n + 1) * sizeof(*grp_off)) : NULL;
    if (items != NULL && grp_off != NULL) {
        for (size_t i = 0; i < n; i++) {
            uint64_t roff = 0, off = 0;
            if (__builtin_mul_overflow(rows[i], row_bytes, &roff) ||
                __builtin_add_overflow(base_off, roff, &off)) {
                free(items);
                free(grp_off);
                return false;
            }
            items[i].page = off / PLE_PAGE;
            items[i].off = (uint32_t)(off % PLE_PAGE);
            items[i].idx = (uint32_t)i;
        }
        qsort(items, n, sizeof(*items), ple_gitem_cmp);
        size_t ng = 0;
        for (size_t i = 0; i < n;) {
            grp_off[ng++] = (uint32_t)i;
            const uint64_t p = items[i].page;
            do { i++; } while (i < n && items[i].page == p);
        }
        grp_off[ng] = (uint32_t)n;
        g.items = items;
        g.grp_off = grp_off;
        g.n_grps = ng;
    } else {
        free(items);
        free(grp_off);
        items = NULL;
        grp_off = NULL;
    }
    uint32_t want_th = PLE_GATHER_THREADS;
    if (sg_cpu_enabled()) {
        const sg_cpu_target tgt = sg_cpu_current_target(SG_CPU_PHASE_PREFILL);
        if (tgt.active) {
            // Keep enough threads for NVMe I/O overlap without waking all 48 threads.
            const uint32_t cap = tgt.threads * 2u < 4u ? 4u : tgt.threads * 2u;
            if (cap < want_th) want_th = cap;
        }
    }
    pthread_t th[PLE_GATHER_THREADS];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    uint32_t n_th = 0;
    while (n_th + 1 < want_th && pthread_create(&th[n_th], &attr, ple_gather_work, &g) == 0) n_th++;
    pthread_attr_destroy(&attr);
    ple_gather_work(&g);   // also when no thread could be started
    for (uint32_t i = 0; i < n_th; i++) pthread_join(th[i], NULL);
    free(items);
    free(grp_off);
    return !atomic_load(&g.failed);
}

bool sg_ple_gather(const sg_model *m, const uint64_t *rows, size_t n, float *dst, uint32_t dim) {
    const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
    if (t == NULL || t->n_dims < 2 || t->dims[1] == 0) return false;
    const char *path = sg_gguf_shard_path(m->g, t->shard);
    const uint64_t off = sg_gguf_tensor_file_offset(m->g, t), nbytes = sg_gguf_tensor_nbytes(t);
    if (path == NULL || off == UINT64_MAX || nbytes == 0 || nbytes == UINT64_MAX) return false;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    (void)fcntl(fd, F_NOCACHE, 1);
    const bool ok = sg_ple_gather_fd(fd, off, nbytes / t->dims[1], t->type, rows, n, dst, dim);
    close(fd);
    return ok;
}

void sg_ple_cache_free(sg_ple_cache *pc) {
    if (pc == NULL) {
        return;
    }
    pthread_mutex_lock(&pc->mu);
    pc->quit = true;
    pthread_cond_signal(&pc->cv);
    pthread_mutex_unlock(&pc->mu);
    pthread_join(pc->th, NULL);
    pthread_mutex_destroy(&pc->mu);
    pthread_cond_destroy(&pc->cv);
    close(pc->fd);
    free(pc->pages);
    free(pc->slots);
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
    st->wait = (double)pc->c_wait_ns * 1e-9;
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
