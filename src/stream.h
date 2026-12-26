// Bulk tensor reads past the page cache.
//
// Copying from the mapping reads a cold file one page fault cluster at a time:
// 0.6-2.2 GB/s on the AP1024N however many cores fault, and the 10 GiB of
// experts pass through the page cache of a 16 GB machine on their way to wired
// memory. A few threads with large aligned F_NOCACHE reads get 3.3 GB/s and
// leave the cache alone. Pages that are cached already are copied from there.

#ifndef SG_STREAM_H
#define SG_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

typedef struct sg_stream sg_stream;

// With `cached` the reads fill the page cache, for code that goes on to read
// the mapping. NULL when a shard cannot be opened or the buffers do not fit.
sg_stream *sg_stream_open(const sg_gguf *g, bool cached);
void       sg_stream_close(sg_stream *s);

// Hands every byte of the tensor to `sink` exactly once: `n` bytes at `p` that
// lie `off` bytes into the tensor. Called from several threads, in any order,
// with disjoint ranges; `p` is valid during the call only. Returns after the
// last call. False on a read error or a tensor outside its file.
bool sg_stream_tensor(sg_stream *s, const sg_gguf_tensor_info *t,
                      void (^sink)(uint64_t off, const uint8_t *p, size_t n));

// Reads n bytes from `off` bytes into the tensor. Any number of threads at once.
bool sg_stream_read(const sg_stream *s, const sg_gguf_tensor_info *t, uint64_t off, uint8_t *dst, size_t n);

// Brings the tensor into the page cache; wants a `cached` stream.
bool sg_stream_warm(sg_stream *s, const sg_gguf_tensor_info *t);

#endif
