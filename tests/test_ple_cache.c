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

    // 3b. a read that fails: the file loses pages after the cache saw them
    const uint64_t r_lost = 6 * rows_per_page + 1;   // page 6
    CHECK(ftruncate(fd, 2 * PAGE) == 0, "shrink");
    CHECK(sg_ple_cache_fetch_rows(pc, &r_lost, 1) && !sg_ple_wait(pc, rows), "a failed read must be reported");
    fseek(f, 2 * PAGE, SEEK_SET);
    write_rows(f, 2 * rows_per_page, 6 * rows_per_page);
    sg_ple_cache_stats(pc, &st);
    const uint64_t hit1 = st.hit, read1 = st.read;
    CHECK(sg_ple_cache_fetch_rows(pc, &r_lost, 1) && sg_ple_wait(pc, rows) && row_matches(rows[0], r_lost), "read again after a failed read");
    sg_ple_cache_stats(pc, &st);
    CHECK(st.hit == hit1 && st.read == read1 + 1, "the failed page must not be a hit");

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

    // 4b. the gather of a whole tile: every row, also those across two pages, in
    //     its place; a row past the end is reported
    {
        enum { N = 700 };
        const uint64_t in_file = 6 * rows_per_page - 1;
        uint64_t want_rows[N];
        float *got = malloc(N * ROW);
        for (uint32_t i = 0; i < N; i++) want_rows[i] = i * 131u % in_file;
        CHECK(sg_ple_gather_fd(fd, ROW / 2, ROW, 0, want_rows, N, got, ROW / 4), "gather");
        uint32_t bad = 0;
        for (uint32_t i = 0; i < N; i++) {
            uint8_t two[2 * ROW];
            fill_row(two, want_rows[i]);
            fill_row(two + ROW, want_rows[i] + 1);
            bad += memcmp((uint8_t *)got + i * ROW, two + ROW / 2, ROW) != 0;
        }
        CHECK(bad == 0, "%u gathered rows are wrong", bad);
        float few[5 * ROW / 4];
        CHECK(sg_ple_gather_fd(fd, ROW / 2, ROW, 0, want_rows + 60, 5, few, ROW / 4) &&
              memcmp(few, (uint8_t *)got + 60 * ROW, sizeof(few)) == 0, "a gather of a few rows");
        want_rows[N / 2] = 100 * rows_per_page;
        CHECK(!sg_ple_gather_fd(fd, ROW / 2, ROW, 0, want_rows, N, got, ROW / 4), "a gather past the end must fail");
        CHECK(!sg_ple_gather_fd(fd, ROW / 2, ROW, 0, want_rows + N / 2 - 2, 5, got, ROW / 4), "a few rows past the end must fail");
        free(got);
    }

    sg_ple_cache_free(pc);
    fclose(f);

    // 5. partial final page (< 4096 bytes): whole rows read cleanly, a cut one fails
    {
        char p2[] = "/tmp/sengine_ple_part_XXXXXX";
        const int pfd = mkstemp(p2);
        if (pfd < 0) { perror("mkstemp"); return 1; }
        FILE *pf = fdopen(pfd, "w+b");
        const uint64_t n_rows = rows_per_page + 3; // 1 full page + 3 rows in partial page
        write_rows(pf, 0, n_rows);
        fflush(pf);
        sg_ple_cache *ppc = sg_ple_cache_init(p2, 0, ROW, 0, 128, err, sizeof(err));
        if (ppc == NULL) { fprintf(stderr, "init partial: %s\n", err); return 1; }
        const uint64_t rlast = n_rows - 1;
        CHECK(sg_ple_cache_fetch_rows(ppc, &rlast, 1) && sg_ple_wait(ppc, rows), "partial final page fetch");
        CHECK(row_matches(rows[0], rlast), "partial final page bytes");

        // repeated 100% cache hit must not trigger additional preadv calls
        sg_ple_stats s0, s1;
        sg_ple_cache_stats(ppc, &s0);
        CHECK(sg_ple_cache_fetch_rows(ppc, &rlast, 1) && sg_ple_wait(ppc, rows), "repeat hit fetch");
        sg_ple_cache_stats(ppc, &s1);
        CHECK(s1.calls == s0.calls && s1.read == s0.read && s1.hit == s0.hit + 1,
              "zero-read fast path skips I/O: calls %llu->%llu hit %llu->%llu",
              (unsigned long long)s0.calls, (unsigned long long)s1.calls,
              (unsigned long long)s0.hit, (unsigned long long)s1.hit);

        // half a row at the end of the file, on the page that is cached now: an
        // error, not its bytes and zeros; and right once the file has all of it
        uint8_t cut[ROW];
        fill_row(cut, n_rows);
        fwrite(cut, 1, ROW / 2, pf);
        fflush(pf);
        CHECK(sg_ple_cache_fetch_rows(ppc, &n_rows, 1) && !sg_ple_wait(ppc, rows), "a row cut by the end of the file must fail");
        fwrite(cut + ROW / 2, 1, ROW / 2, pf);
        fflush(pf);
        CHECK(sg_ple_cache_fetch_rows(ppc, &n_rows, 1) && sg_ple_wait(ppc, rows) && row_matches(rows[0], n_rows), "the whole row after the file grew");
        CHECK(sg_ple_cache_fetch_rows(ppc, &rlast, 1) && sg_ple_wait(ppc, rows) && row_matches(rows[0], rlast), "its neighbour after the file grew");
        sg_ple_cache_free(ppc);
        fclose(pf);
        unlink(p2);
    }

    // 6. A full ring with one resident page and the maximum number of misses.
    // Every requested row must still contain its file bytes after planning.
    {
        char p3[] = "/tmp/sengine_ple_evict_XXXXXX";
        const int pfd = mkstemp(p3);
        if (pfd < 0) { perror("mkstemp eviction"); return 1; }
        FILE *pf = fdopen(pfd, "w+b");
        const uint64_t total_pages = 255;
        write_rows(pf, 0, total_pages * rows_per_page);
        fflush(pf);
        sg_ple_cache *epc = sg_ple_cache_init(p3, ROW / 2, ROW, 0, 128, err, sizeof(err));
        if (epc == NULL) { fprintf(stderr, "init eviction: %s\n", err); return 1; }
        uint64_t pre[64];
        for (uint32_t j = 0; j < 64; j++) pre[j] = (j == 0 ? 0 : j + 1) * rows_per_page;
        CHECK(sg_ple_cache_fetch_rows(epc, pre, 64) && sg_ple_wait(epc, rows), "fill first half of ring");
        for (uint32_t j = 0; j < 64; j++) pre[j] = (65 + j) * rows_per_page;
        CHECK(sg_ple_cache_fetch_rows(epc, pre, 64) && sg_ple_wait(epc, rows), "fill second half of ring");
        uint64_t req[64];
        req[0] = rows_per_page - 1;   // pages 0 (hit) and 1 (miss)
        for (uint32_t j = 1; j < 64; j++) {
            const uint64_t p = 130 + 2 * (j - 1);
            req[j] = p * rows_per_page - 1;   // two new pages per row
        }
        CHECK(sg_ple_cache_fetch_rows(epc, req, 64) && sg_ple_wait(epc, rows), "full-ring mixed hit/miss fetch");
        for (uint32_t i = 0; i < 64; i++) {
            uint8_t want[ROW];
            const ssize_t got = pread(pfd, want, ROW, ROW / 2 + req[i] * ROW);
            CHECK(got == ROW && memcmp(rows[i], want, ROW) == 0, "eviction changed row %u", i);
        }
        sg_ple_cache_free(epc);
        fclose(pf);
        unlink(p3);
    }

    unlink(path);
    if (failures == 0) printf("test_ple_cache: OK\n");
    return failures == 0 ? 0 : 1;
}
