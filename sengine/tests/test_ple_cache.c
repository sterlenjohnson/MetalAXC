// Host-only tests for the PLE row cache: no model, no GPU.
//
// A small temp file stands in for the n-gram table. The interesting case is a
// failed read: its pages must not stay in the page table, or every later
// lookup of them would be served as a hit on garbage bytes.

#include "ple_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PAGE 4096u
#define ROW  64u

static int failures;

#define CHECK(cond, ...) do {                                   \
    if (!(cond)) {                                              \
        failures++;                                             \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
        fprintf(stderr, __VA_ARGS__);                           \
        fprintf(stderr, "\n");                                  \
    }                                                           \
} while (0)

// Row r holds bytes (r * 7 + i) & 0xFF.
static void fill_row(uint8_t *dst, uint64_t r) {
    for (uint32_t i = 0; i < ROW; i++) dst[i] = (uint8_t)((r * 7 + i) & 0xFF);
}

static void write_rows(FILE *f, uint64_t first, uint64_t count) {
    uint8_t buf[ROW];
    for (uint64_t r = first; r < first + count; r++) {
        fill_row(buf, r);
        fwrite(buf, 1, ROW, f);
    }
    fflush(f);
}

static bool row_matches(const uint8_t *got, uint64_t r) {
    uint8_t want[ROW];
    fill_row(want, r);
    return memcmp(got, want, ROW) == 0;
}

int main(void) {
    char path[] = "/tmp/sg_ple_cache_test_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); return 1; }
    FILE *f = fdopen(fd, "wb");

    const uint64_t rows_per_page = PAGE / ROW;
    write_rows(f, 0, 2 * rows_per_page);   // pages 0 and 1 only

    char err[256];
    sg_ple_cache *pc = sg_ple_cache_init(path, 0, ROW, 0, 0, err, sizeof(err));
    if (pc == NULL) { fprintf(stderr, "init: %s\n", err); return 1; }

    const uint8_t *rows[SG_MAX_PLE_HEADS];
    sg_ple_stats st;

    // 1. a resident row reads back correctly, and a repeat is a hit
    uint64_t r1 = 3;
    CHECK(sg_ple_cache_fetch_rows(pc, &r1, 1), "fetch r1");
    CHECK(sg_ple_wait(pc, rows), "wait r1");
    CHECK(row_matches(rows[0], r1), "r1 bytes");
    CHECK(sg_ple_cache_fetch_rows(pc, &r1, 1) && sg_ple_wait(pc, rows), "refetch r1");
    sg_ple_cache_stats(pc, &st);
    CHECK(st.hit == 1 && st.read == 1, "r1 repeat should hit: hit=%llu read=%llu",
          (unsigned long long)st.hit, (unsigned long long)st.read);

    // 2. a row past EOF fails
    const uint64_t r_far = 5 * rows_per_page + 2;   // page 5
    CHECK(sg_ple_cache_fetch_rows(pc, &r_far, 1), "fetch far");
    CHECK(!sg_ple_wait(pc, rows), "read past EOF must fail");

    // 3. the file grows; the same row must now be read again, not served as a
    //    hit from the failed request's page
    write_rows(f, 2 * rows_per_page, 6 * rows_per_page);
    sg_ple_cache_stats(pc, &st);
    const uint64_t hit0 = st.hit, read0 = st.read;
    CHECK(sg_ple_cache_fetch_rows(pc, &r_far, 1), "refetch far");
    CHECK(sg_ple_wait(pc, rows), "refetch far after growth");
    CHECK(row_matches(rows[0], r_far), "far row bytes after a failed read");
    sg_ple_cache_stats(pc, &st);
    CHECK(st.hit == hit0 && st.read == read0 + 1,
          "failed page must miss and be re-read: hit %llu->%llu read %llu->%llu",
          (unsigned long long)hit0, (unsigned long long)st.hit,
          (unsigned long long)read0, (unsigned long long)st.read);

    // 4. a row straddling a page boundary is stitched together
    const uint64_t r_split_off = 3 * PAGE - ROW / 2;   // half in page 2, half in page 3
    sg_ple_cache_free(pc);
    pc = sg_ple_cache_init(path, ROW / 2, ROW, 0, 0, err, sizeof(err));
    if (pc == NULL) { fprintf(stderr, "init: %s\n", err); return 1; }
    const uint64_t r_split = (r_split_off - ROW / 2) / ROW;   // base_off shifts rows by ROW/2
    CHECK(sg_ple_cache_fetch_rows(pc, &r_split, 1) && sg_ple_wait(pc, rows), "split fetch");
    {
        uint8_t want[ROW];
        uint8_t a[ROW], b[ROW];
        // with base_off = ROW/2 the row is the second half of file row k and
        // the first half of file row k+1
        const uint64_t k = (ROW / 2 + r_split * ROW) / ROW;
        fill_row(a, k);
        fill_row(b, k + 1);
        memcpy(want, a + ROW / 2, ROW / 2);
        memcpy(want + ROW / 2, b, ROW / 2);
        CHECK(memcmp(rows[0], want, ROW) == 0, "split row bytes");
    }

    // 5. LRU eviction order: fill the ring, touch page 0 so page 1 becomes LRU,
    //    then fetch a new page and verify page 0 still hits while page 1 misses.
    {
        sg_ple_cache_free(pc);
        // minimum ring is 2 * SG_MAX_PLE_HEADS = 128 pages; grow file to 132 pages
        const uint64_t need_pages = 2 * SG_MAX_PLE_HEADS + 4;
        write_rows(f, 8 * rows_per_page, (need_pages - 8) * rows_per_page);
        pc = sg_ple_cache_init(path, 0, ROW, 0, 2 * SG_MAX_PLE_HEADS, err, sizeof(err));
        if (pc == NULL) { fprintf(stderr, "init lru: %s\n", err); return 1; }
        const uint32_t cap = 2 * SG_MAX_PLE_HEADS;
        // Fill all `cap` pages sequentially (pages 0 .. cap-1)
        for (uint32_t p = 0; p < cap; p++) {
            const uint64_t r = (uint64_t)p * rows_per_page;
            CHECK(sg_ple_cache_fetch_rows(pc, &r, 1) && sg_ple_wait(pc, rows), "fill p=%u", p);
            CHECK(row_matches(rows[0], r), "fill bytes p=%u", p);
        }
        // Touch page 0 so it moves to MRU; page 1 is now the LRU victim
        const uint64_t r_p0 = 0;
        sg_ple_cache_stats(pc, &st);
        const uint64_t h_before = st.hit, rd_before = st.read;
        CHECK(sg_ple_cache_fetch_rows(pc, &r_p0, 1) && sg_ple_wait(pc, rows), "touch p0");
        CHECK(row_matches(rows[0], r_p0), "p0 bytes on hit");
        sg_ple_cache_stats(pc, &st);
        CHECK(st.hit == h_before + 1 && st.read == rd_before, "p0 fast-path hit");

        // Fetch page `cap`: must evict page 1, keeping page 0 resident
        const uint64_t r_new = (uint64_t)cap * rows_per_page;
        CHECK(sg_ple_cache_fetch_rows(pc, &r_new, 1) && sg_ple_wait(pc, rows), "fetch new");
        CHECK(row_matches(rows[0], r_new), "new page bytes");

        // Page 0 must still hit; page 1 must miss
        sg_ple_cache_stats(pc, &st);
        const uint64_t rd1 = st.read;
        CHECK(sg_ple_cache_fetch_rows(pc, &r_p0, 1) && sg_ple_wait(pc, rows), "p0 after evict");
        sg_ple_cache_stats(pc, &st);
        CHECK(st.read == rd1, "p0 should remain resident after LRU eviction");

        const uint64_t r_p1 = rows_per_page;
        CHECK(sg_ple_cache_fetch_rows(pc, &r_p1, 1) && sg_ple_wait(pc, rows), "p1 after evict");
        CHECK(row_matches(rows[0], r_p1), "p1 re-read bytes");
        sg_ple_cache_stats(pc, &st);
        CHECK(st.read == rd1 + 1, "p1 should have been evicted as LRU");
    }

    sg_ple_cache_free(pc);
    fclose(f);
    unlink(path);
    if (failures == 0) printf("test_ple_cache: OK\n");
    return failures == 0 ? 0 : 1;
}
