#include "stream.h"
#include "cpu_budget.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

// 4 readers saturate the SSD; two more cover those busy in the sink.
#define READERS 6
#define CHUNK   (4ull << 20)
#define ALIGN   4096ull   // direct I/O needs page-aligned offsets and memory

struct sg_stream {
    const sg_gguf *g;
    uint32_t       n_fd;
    int           *fd;
    uint8_t       *buf;   // READERS chunks
};

sg_stream *sg_stream_open(const sg_gguf *g, bool cached) {
    sg_stream *s = calloc(1, sizeof(*s));
    if (s == NULL) return NULL;
    s->g = g;
    s->fd = calloc(sg_gguf_n_shards(g), sizeof(int));
    void *buf = NULL;
    if (s->fd == NULL || posix_memalign(&buf, ALIGN, READERS * CHUNK) != 0) {
        sg_stream_close(s);
        return NULL;
    }
    s->buf = buf;
    for (uint32_t i = 0; i < sg_gguf_n_shards(g); i++) {
        const int fd = open(sg_gguf_shard_path(g, i), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            sg_stream_close(s);
            return NULL;
        }
        s->fd[s->n_fd++] = fd;
        if (!cached) (void)fcntl(fd, F_NOCACHE, 1);   // only a hint: the reads work without it
    }
    return s;
}

void sg_stream_close(sg_stream *s) {
    if (s == NULL) return;
    for (uint32_t i = 0; i < s->n_fd; i++) close(s->fd[i]);
    free(s->fd);
    free(s->buf);
    free(s);
}

// Reads up to `want` bytes and fails below `need`: the last chunk of a file is
// rounded up past its end.
static bool read_at(int fd, uint8_t *p, uint64_t want, uint64_t need, uint64_t off) {
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = pread(fd, p + got, want - got, (off_t)(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += (uint64_t)r;
    }
    return true;
}

bool sg_stream_tensor(sg_stream *s, const sg_gguf_tensor_info *t,
                      void (^sink)(uint64_t off, const uint8_t *p, size_t n)) {
    if (sg_gguf_tensor_data(s->g, t) == NULL) return false;   // checks the file size
    const uint64_t a = sg_gguf_tensor_file_offset(s->g, t), b = a + sg_gguf_tensor_nbytes(t);
    const uint64_t start = a & ~(ALIGN - 1), n_chunks = (b - start + CHUNK - 1) / CHUNK;
    const int fd = s->fd[t->shard];
    uint8_t *const bufs = s->buf;
    __block _Atomic uint64_t next = 0;
    __block _Atomic bool ok = true;
    const size_t nw = n_chunks < READERS ? (size_t)n_chunks : READERS;
    sg_cpu_apply_io(SG_CPU_PHASE_LOAD, nw, ^(size_t w) {
        uint8_t *const buf = bufs + w * CHUNK;
        for (uint64_t c; atomic_load(&ok) && (c = atomic_fetch_add(&next, 1)) < n_chunks;) {
            const uint64_t at = start + c * CHUNK, end = at + CHUNK < b ? at + CHUNK : b;
            const uint64_t from = at > a ? at : a;
            if (!read_at(fd, buf, (end - at + ALIGN - 1) & ~(ALIGN - 1), end - at, at)) {
                atomic_store(&ok, false);
                break;
            }
            sink(from - a, buf + (from - at), (size_t)(end - from));
        }
    });
    return atomic_load(&ok);
}

bool sg_stream_read(const sg_stream *s, const sg_gguf_tensor_info *t, uint64_t off, uint8_t *dst, size_t n) {
    if (t == NULL || t->shard >= s->n_fd) return false;
    const uint64_t foff = sg_gguf_tensor_file_offset(s->g, t);
    const uint64_t nb = sg_gguf_tensor_nbytes(t);
    if (foff == UINT64_MAX || nb == UINT64_MAX || off > nb || n > nb - off) return false;
    return read_at(s->fd[t->shard], dst, n, n, foff + off);
}

bool sg_stream_warm(sg_stream *s, const sg_gguf_tensor_info *t) {
    return sg_stream_tensor(s, t, ^(uint64_t off, const uint8_t *p, size_t n) {
        (void)off; (void)p; (void)n;
    });
}
