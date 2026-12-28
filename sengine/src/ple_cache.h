#ifndef SENGINE_PLE_CACHE_H
#define SENGINE_PLE_CACHE_H

// Async row cache over the PLE n-gram table (half the model file, 10.7 GiB).
//
// The table is a sparse gather target: every token touches ple_n_heads rows of
// ~72 bytes, and a row can straddle a 4 KiB page boundary. The cache keeps a
// ring of file pages in pageable RAM, fills it from a dedicated F_NOCACHE
// descriptor on a background thread, and serves the row gather from memory.
// A prefetch is keyed by (token, n-gram context) so it can be issued before
// layer 0 and consumed at the PLE layer without redoing the work.
//
// Reads are sorted and coalesced: consecutive missing pages are fetched with
// one preadv (chunked at IOV_MAX). The page ring is LRU; pages of the request
// in flight are never evicted because only the next request evicts and it
// waits for this one. One request is in flight at a time - size the ring above
// one ubatch's unique pages (16 rows/token, ~68 MiB for 1024 tokens) before
// prefetching a whole ubatch ahead.

#include "model.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct sg_ple_cache sg_ple_cache;

typedef struct {
    uint64_t req;      // page lookups (a straddling row counts twice)
    uint64_t hit;      // lookups served from the ring
    uint64_t read;     // pages read from the SSD
    uint64_t bytes;    // bytes read
    uint64_t calls;    // preadv calls (coalesced runs)
    uint64_t row_hit;  // rows whose pages were all resident
    uint64_t row_miss; // rows that had to fetch at least one page
    double wait;       // seconds sg_ple_wait blocked
} sg_ple_stats;

// Opens `path` (the shard holding the table) and allocates `n_pages` 4 KiB
// slots. base_off is the table's absolute file offset, row_bytes one row's
// size. n_pages is rounded up to at least 2 * SG_MAX_PLE_HEADS.
sg_ple_cache *sg_ple_cache_init(const char *path, uint64_t base_off, uint64_t row_bytes,
                                uint32_t type, uint32_t n_pages, char *err, size_t errlen);
// Cache for the model's per_layer_token_embd.weight table.
sg_ple_cache *sg_ple_cache_for_model(const sg_model *m, uint32_t n_pages,
                                     char *err, size_t errlen);
void sg_ple_cache_free(sg_ple_cache *pc);

// Computes the rows for `token` given the pre-shift n-gram history and starts
// reading them. prev_tok is not modified. Calling it again with the same
// token and history is a no-op.
bool sg_ple_prefetch(sg_ple_cache *pc, const sg_hparams *h, uint32_t token,
                     const int64_t *prev_tok);

// Reads explicit rows (tests, and the PLE layer when no prefetch ran).
bool sg_ple_cache_fetch_rows(sg_ple_cache *pc, const uint64_t *rows, uint32_t n);

// Waits for the request and returns one pointer per row. Pointers stay valid
// until the next fetch.
bool sg_ple_wait(sg_ple_cache *pc, const uint8_t *rows[SG_MAX_PLE_HEADS]);

void sg_ple_cache_stats(const sg_ple_cache *pc, sg_ple_stats *st);

// Reads `n` rows of the model's table and writes each as `dim` floats to dst.
// For a whole prompt tile: many threads with a read each, past macOS's file cache.
// n / 16 is the number of tokens. A cached page would rarely be used again.
bool sg_ple_gather(const sg_model *m, const uint64_t *rows, size_t n, float *dst, uint32_t dim);
// The same on an open file (tests): the table starts at base_off.
bool sg_ple_gather_fd(int fd, uint64_t base_off, uint64_t row_bytes, uint32_t type,
                      const uint64_t *rows, size_t n, float *dst, uint32_t dim);

// Introspection of the last request: its rows, the n-gram context it used,
// and the sorted distinct pages it touched.
const uint64_t *sg_ple_cache_rows(const sg_ple_cache *pc, uint32_t *n);
const uint32_t *sg_ple_cache_ctx(const sg_ple_cache *pc);
const uint64_t *sg_ple_cache_pages(const sg_ple_cache *pc, uint32_t *n);

#endif
