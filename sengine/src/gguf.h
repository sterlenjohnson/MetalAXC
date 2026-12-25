#ifndef SENGINE_GGUF_H
#define SENGINE_GGUF_H

// GGUF v2/v3 reader with split-file support.
//
// The whole file is mmap'd read-only and parsed in place: strings point into
// the mapping, tensor data is addressed through the mapping. No tensor data is
// copied. Shards (-00001-of-00002.gguf ...) are discovered from the first
// path and merged into one tensor list; each tensor remembers its shard.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SG_GGUF_MAX_SHARDS 16
#define SG_GGUF_MAX_DIMS   4

// On-disk GGUF metadata value ids.
typedef enum {
    SG_GGUF_TYPE_UINT8   = 0,
    SG_GGUF_TYPE_INT8    = 1,
    SG_GGUF_TYPE_UINT16  = 2,
    SG_GGUF_TYPE_INT16   = 3,
    SG_GGUF_TYPE_UINT32  = 4,
    SG_GGUF_TYPE_INT32   = 5,
    SG_GGUF_TYPE_FLOAT32 = 6,
    SG_GGUF_TYPE_BOOL    = 7,
    SG_GGUF_TYPE_STRING  = 8,
    SG_GGUF_TYPE_ARRAY   = 9,
    SG_GGUF_TYPE_UINT64  = 10,
    SG_GGUF_TYPE_INT64   = 11,
    SG_GGUF_TYPE_FLOAT64 = 12,
} sg_gguf_type;

typedef struct {
    const char *data;   // not NUL-terminated, points into the file mapping
    uint64_t    len;
} sg_str;

typedef struct sg_gguf_value sg_gguf_value;

struct sg_gguf_value {
    uint32_t type;      // sg_gguf_type
    union {
        uint8_t  u8;  int8_t  i8;
        uint16_t u16; int16_t i16;
        uint32_t u32; int32_t i32;
        uint64_t u64; int64_t i64;
        float    f32; double  f64;
        bool     b;
        sg_str   str;
        struct {
            uint32_t       type;    // element type
            uint64_t       n;
            sg_gguf_value *items;
        } arr;
    } v;
};

typedef struct {
    sg_str   name;
    uint32_t n_dims;
    uint64_t dims[SG_GGUF_MAX_DIMS];
    uint32_t type;          // ggml type id
    uint64_t offset;        // relative to the shard's data section
    uint32_t shard;
} sg_gguf_tensor_info;

typedef struct {
    sg_str        key;
    sg_gguf_value value;
} sg_gguf_kv;

typedef struct sg_shard   sg_shard;
typedef struct sg_gguf    sg_gguf;

// Opens the model, discovering and merging all shards.
// Returns NULL on failure and fills err.
sg_gguf *sg_gguf_open(const char *path, char *err, size_t errlen);
void     sg_gguf_close(sg_gguf *g);

uint32_t sg_gguf_version(const sg_gguf *g);
uint64_t sg_gguf_n_tensors(const sg_gguf *g);
uint64_t sg_gguf_n_kv(const sg_gguf *g);
uint32_t sg_gguf_n_shards(const sg_gguf *g);

const sg_gguf_kv          *sg_gguf_kv_at(const sg_gguf *g, uint64_t i);
const sg_gguf_value       *sg_gguf_find(const sg_gguf *g, const char *key);
const sg_gguf_tensor_info *sg_gguf_tensor_at(const sg_gguf *g, uint64_t i);
const sg_gguf_tensor_info *sg_gguf_find_tensor(const sg_gguf *g, const char *name);

// Pointer to tensor data inside the shard mapping, or NULL.
const void *sg_gguf_tensor_data(const sg_gguf *g, const sg_gguf_tensor_info *t);

// Path of one shard file, or NULL. Lets a streaming reader open its own
// F_NOCACHE descriptor without disturbing the mapping's page cache.
const char *sg_gguf_shard_path(const sg_gguf *g, uint32_t shard);

// Absolute file offset of a tensor's first byte (data section + tensor
// offset), for pread()-style readers.
uint64_t sg_gguf_tensor_file_offset(const sg_gguf *g, const sg_gguf_tensor_info *t);

// Advises the OS to drop clean file-backed pages of the GGUF shard mappings
// from the unified buffer cache (madvise MADV_DONTNEED + F_NOCACHE). Call after
// loading weights into VRAM / wired host memory to prevent macOS VM compressor
// pressure.
void sg_gguf_shed_cache(sg_gguf *g);

// ggml type helpers.
const char *sg_ggml_type_name(uint32_t type);
bool        sg_ggml_type_traits(uint32_t type, uint32_t *block, uint32_t *bytes);
uint64_t    sg_gguf_tensor_nbytes(const sg_gguf_tensor_info *t);
uint64_t    sg_gguf_tensor_nelements(const sg_gguf_tensor_info *t);

#endif
