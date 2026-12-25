// GGUF v2/v3 reader with split-file support. See gguf.h.

#include "gguf.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC       0x46554747u  // "GGUF" little-endian
#define GGUF_MAX_DEPTH   8
#define GGUF_MAX_ELEMS   (1ull << 26)

struct sg_shard {
    char            path[PATH_MAX];
    int             fd;
    const uint8_t  *map;
    size_t          size;
    uint64_t        data_offset;
};

struct sg_gguf {
    uint32_t              version;
    uint64_t              n_tensors;
    uint64_t              n_kv;
    sg_gguf_kv           *kv;
    sg_gguf_tensor_info  *tensors;
    uint32_t             *tensor_tab;   // tensor index + 1; 0 = empty
    uint32_t              tensor_mask;
    uint32_t              alignment;
    int                   n_shards;
    sg_shard             *shards;
};

static uint64_t hash_str(const char *s, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} reader;

static void set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (err == NULL || errlen == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static bool rd_bytes(reader *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) {
        return false;
    }
    if (dst != NULL) {
        memcpy(dst, r->p, n);
    }
    r->p += n;
    return true;
}

static bool rd_u32(reader *r, uint32_t *v) {
    uint8_t b[4];
    if (!rd_bytes(r, b, 4)) {
        return false;
    }
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return true;
}

static bool rd_u64(reader *r, uint64_t *v) {
    uint32_t lo, hi;
    if (!rd_u32(r, &lo) || !rd_u32(r, &hi)) {
        return false;
    }
    *v = (uint64_t)lo | (uint64_t)hi << 32;
    return true;
}

static bool rd_str(reader *r, sg_str *s) {
    uint64_t len;
    if (!rd_u64(r, &len)) {
        return false;
    }
    if (len > (uint64_t)(r->end - r->p)) {
        return false;
    }
    s->data = (const char *)r->p;
    s->len  = len;
    r->p += len;
    return true;
}

static void free_value(sg_gguf_value *v) {
    if (v->type == SG_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < v->v.arr.n; i++) {
            free_value(&v->v.arr.items[i]);
        }
        free(v->v.arr.items);
        v->v.arr.items = NULL;
        v->v.arr.n = 0;
    }
}

static bool read_value_body(reader *r, uint32_t type, sg_gguf_value *v, int depth);

static bool read_value(reader *r, sg_gguf_value *v, int depth) {
    uint32_t type;
    if (!rd_u32(r, &type)) {
        return false;
    }
    return read_value_body(r, type, v, depth);
}

static bool read_value_body(reader *r, uint32_t type, sg_gguf_value *v, int depth) {
    if (depth > GGUF_MAX_DEPTH) {
        return false;
    }
    v->type = type;

    switch (type) {
    case SG_GGUF_TYPE_UINT8:   return rd_bytes(r, &v->v.u8, 1);
    case SG_GGUF_TYPE_INT8:    return rd_bytes(r, &v->v.i8, 1);
    case SG_GGUF_TYPE_UINT16:  return rd_bytes(r, &v->v.u16, 2);
    case SG_GGUF_TYPE_INT16:   return rd_bytes(r, &v->v.i16, 2);
    case SG_GGUF_TYPE_UINT32:  return rd_bytes(r, &v->v.u32, 4);
    case SG_GGUF_TYPE_INT32:   return rd_bytes(r, &v->v.i32, 4);
    case SG_GGUF_TYPE_FLOAT32: return rd_bytes(r, &v->v.f32, 4);
    case SG_GGUF_TYPE_BOOL:    return rd_bytes(r, &v->v.b, 1);
    case SG_GGUF_TYPE_UINT64:  return rd_u64(r, &v->v.u64);
    case SG_GGUF_TYPE_INT64:   return rd_u64(r, (uint64_t *)&v->v.i64);
    case SG_GGUF_TYPE_FLOAT64: return rd_u64(r, (uint64_t *)&v->v.f64);
    case SG_GGUF_TYPE_STRING:
        return rd_str(r, &v->v.str);
    case SG_GGUF_TYPE_ARRAY: {
        uint32_t et;
        uint64_t n;
        if (!rd_u32(r, &et) || !rd_u64(r, &n)) {
            return false;
        }
        // every element occupies at least one byte; reject absurd counts
        // before allocating
        if (n > GGUF_MAX_ELEMS || n > (uint64_t)(r->end - r->p)) {
            return false;
        }
        v->v.arr.type  = et;
        v->v.arr.n     = n;
        v->v.arr.items = calloc(n ? n : 1, sizeof(sg_gguf_value));
        if (v->v.arr.items == NULL) {
            return false;
        }
        for (uint64_t i = 0; i < n; i++) {
            if (!read_value_body(r, et, &v->v.arr.items[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

// Rebuild every shard path from the first one: ...-00001-of-00002.gguf
static bool split_paths(const char *path, char paths[][PATH_MAX], int *n) {
    const char *of = strstr(path, "-of-");
    if (of == NULL) {
        *n = 1;
        snprintf(paths[0], PATH_MAX, "%s", path);
        return true;
    }

    const char *idx_end   = of;
    const char *idx_start = idx_end;
    while (idx_start > path && isdigit((unsigned char)idx_start[-1])) {
        idx_start--;
    }
    if (idx_start == idx_end) {
        return false;
    }

    char *endp = NULL;
    long total = strtol(of + 4, &endp, 10);
    if (endp == of + 4 || total <= 0 || total > SG_GGUF_MAX_SHARDS) {
        return false;
    }

    const size_t prefix_len = (size_t)(idx_start - path);
    for (long i = 1; i <= total; i++) {
        snprintf(paths[i - 1], PATH_MAX, "%.*s%05ld-of-%05ld.gguf", (int)prefix_len, path, i, total);
    }
    *n = (int)total;
    return true;
}

static bool shard_open(sg_shard *s, const char *path, char *err, size_t errlen) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
    snprintf(s->path, sizeof(s->path), "%s", path);

    s->fd = open(path, O_RDONLY);
    if (s->fd < 0) {
        set_err(err, errlen, "open %s: %s", path, strerror(errno));
        return false;
    }

    struct stat st;
    if (fstat(s->fd, &st) != 0 || st.st_size <= 0) {
        set_err(err, errlen, "stat %s: %s", path, strerror(errno));
        return false;
    }
    s->size = (size_t)st.st_size;

    void *m = mmap(NULL, s->size, PROT_READ, MAP_PRIVATE, s->fd, 0);
    if (m == MAP_FAILED) {
        set_err(err, errlen, "mmap %s: %s", path, strerror(errno));
        return false;
    }
    s->map = m;
    return true;
}

static void shard_close(sg_shard *s) {
    if (s->map != NULL) {
        munmap((void *)s->map, s->size);
        s->map = NULL;
    }
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
}

// Parses one shard header. Tensors are appended to g->tensors + *cursor.
// kv is kept only for the first shard.
static bool parse_shard(sg_gguf *g, sg_shard *s, uint32_t shard_idx,
                        uint64_t *cursor, bool keep_kv, char *err, size_t errlen) {
    reader r = { s->map, s->map + s->size };

    uint32_t magic, version;
    uint64_t n_tensors, n_kv;
    if (!rd_u32(&r, &magic) || magic != GGUF_MAGIC) {
        set_err(err, errlen, "%s: not a GGUF file", s->path);
        return false;
    }
    if (!rd_u32(&r, &version) || version < 2 || version > 3) {
        set_err(err, errlen, "%s: unsupported GGUF version %u", s->path, version);
        return false;
    }
    if (!rd_u64(&r, &n_tensors) || !rd_u64(&r, &n_kv)) {
        set_err(err, errlen, "%s: truncated header", s->path);
        return false;
    }

    if (shard_idx == 0) {
        g->version   = version;
        g->n_tensors = n_tensors;
        g->n_kv      = n_kv;
    }

    for (uint64_t i = 0; i < n_kv; i++) {
        sg_gguf_value key, val;
        memset(&key, 0, sizeof(key));
        memset(&val, 0, sizeof(val));
        if (!rd_str(&r, &key.v.str) || !read_value(&r, &val, 0)) {
            free_value(&val);
            set_err(err, errlen, "%s: bad metadata entry %llu", s->path, (unsigned long long)i);
            return false;
        }
        if (keep_kv) {
            g->kv[i].key   = key.v.str;
            g->kv[i].value = val;
        } else {
            free_value(&val);
        }
    }

    uint32_t alignment = 32;
    if (keep_kv) {
        for (uint64_t i = 0; i < n_kv; i++) {
            if (g->kv[i].key.len == strlen("general.alignment") &&
                memcmp(g->kv[i].key.data, "general.alignment", g->kv[i].key.len) == 0 &&
                g->kv[i].value.type == SG_GGUF_TYPE_UINT32) {
                alignment = g->kv[i].value.v.u32;
            }
        }
    }
    g->alignment = shard_idx == 0 ? alignment : g->alignment;

    for (uint64_t i = 0; i < n_tensors; i++) {
        sg_gguf_tensor_info *t = &g->tensors[*cursor];
        memset(t, 0, sizeof(*t));
        if (!rd_str(&r, &t->name)) {
            set_err(err, errlen, "%s: bad tensor name", s->path);
            return false;
        }
        if (!rd_u32(&r, &t->n_dims) || t->n_dims > SG_GGUF_MAX_DIMS) {
            set_err(err, errlen, "%s: bad tensor rank for %.*s", s->path,
                    (int)(t->name.len > INT_MAX ? INT_MAX : t->name.len), t->name.data);
            return false;
        }
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (!rd_u64(&r, &t->dims[d])) {
                set_err(err, errlen, "%s: truncated tensor dims", s->path);
                return false;
            }
        }
        if (!rd_u32(&r, &t->type) || !rd_u64(&r, &t->offset)) {
            set_err(err, errlen, "%s: truncated tensor info", s->path);
            return false;
        }
        t->shard = shard_idx;
        (*cursor)++;
    }

    const uint64_t header_len = (uint64_t)(r.p - s->map);
    const uint64_t align = g->alignment ? g->alignment : 32;
    s->data_offset = (header_len + align - 1) / align * align;
    if (s->data_offset > s->size) {
        set_err(err, errlen, "%s: data offset beyond file size", s->path);
        return false;
    }
    return true;
}

sg_gguf *sg_gguf_open(const char *path, char *err, size_t errlen) {
    char paths[SG_GGUF_MAX_SHARDS][PATH_MAX];
    int n = 0;
    if (!split_paths(path, paths, &n)) {
        set_err(err, errlen, "cannot derive shard names from %s", path);
        return NULL;
    }

    sg_gguf *g = calloc(1, sizeof(*g));
    if (g == NULL) {
        set_err(err, errlen, "out of memory");
        return NULL;
    }
    g->n_shards = n;
    g->shards   = calloc((size_t)n, sizeof(sg_shard));
    if (g->shards == NULL) {
        set_err(err, errlen, "out of memory");
        free(g);
        return NULL;
    }

    // first pass on shard 0 to learn the tensor count and kv count
    for (int i = 0; i < n; i++) {
        if (!shard_open(&g->shards[i], paths[i], err, errlen)) {
            sg_gguf_close(g);
            return NULL;
        }
    }
    {
        reader r = { g->shards[0].map, g->shards[0].map + g->shards[0].size };
        uint32_t magic, version;
        uint64_t nt = 0, nkv = 0;
        if (!rd_u32(&r, &magic) || magic != GGUF_MAGIC ||
            !rd_u32(&r, &version) || !rd_u64(&r, &nt) || !rd_u64(&r, &nkv)) {
            set_err(err, errlen, "%s: not a GGUF file", path);
            sg_gguf_close(g);
            return NULL;
        }
        if (nkv > GGUF_MAX_ELEMS || nkv > g->shards[0].size) {
            set_err(err, errlen, "%s: absurd kv count", path);
            sg_gguf_close(g);
            return NULL;
        }
        g->n_tensors = nt;
        g->n_kv      = nkv;
    }

    // the tensor list is the sum over shards; count them first
    uint64_t total_tensors = 0;
    for (int i = 0; i < n; i++) {
        reader r = { g->shards[i].map, g->shards[i].map + g->shards[i].size };
        uint32_t magic, version;
        uint64_t nt = 0, nkv = 0;
        if (!rd_u32(&r, &magic) || !rd_u32(&r, &version) || !rd_u64(&r, &nt) || !rd_u64(&r, &nkv)) {
            set_err(err, errlen, "%s: truncated header", g->shards[i].path);
            sg_gguf_close(g);
            return NULL;
        }
        if (nt > GGUF_MAX_ELEMS || total_tensors > GGUF_MAX_ELEMS - nt) {
            set_err(err, errlen, "%s: absurd tensor count", g->shards[i].path);
            sg_gguf_close(g);
            return NULL;
        }
        total_tensors += nt;
    }

    g->tensors = calloc(total_tensors ? total_tensors : 1, sizeof(sg_gguf_tensor_info));
    g->kv      = calloc(g->n_kv ? g->n_kv : 1, sizeof(sg_gguf_kv));
    if (g->tensors == NULL || g->kv == NULL) {
        set_err(err, errlen, "out of memory");
        sg_gguf_close(g);
        return NULL;
    }

    uint64_t cursor = 0;
    for (int i = 0; i < n; i++) {
        if (!parse_shard(g, &g->shards[i], (uint32_t)i, &cursor, i == 0, err, errlen)) {
            sg_gguf_close(g);
            return NULL;
        }
    }
    g->n_tensors = cursor;

    // Build an open-addressed index for O(1) tensor name lookup.
    if (g->n_tensors > 0) {
        uint64_t cap = 64;
        while (cap < g->n_tensors * 2) {
            cap <<= 1;
        }
        if (cap <= UINT32_MAX) {
            g->tensor_tab = calloc((size_t)cap, sizeof(uint32_t));
            if (g->tensor_tab != NULL) {
                g->tensor_mask = (uint32_t)(cap - 1);
                for (uint64_t i = 0; i < g->n_tensors; i++) {
                    const sg_str *nm = &g->tensors[i].name;
                    uint32_t slot = (uint32_t)hash_str(nm->data, (size_t)nm->len) & g->tensor_mask;
                    while (g->tensor_tab[slot] != 0) {
                        slot = (slot + 1) & g->tensor_mask;
                    }
                    g->tensor_tab[slot] = (uint32_t)(i + 1);
                }
            }
        }
    }
    return g;
}

void sg_gguf_close(sg_gguf *g) {
    if (g == NULL) {
        return;
    }
    for (uint64_t i = 0; i < g->n_kv; i++) {
        free_value(&g->kv[i].value);
    }
    free(g->kv);
    free(g->tensor_tab);
    free(g->tensors);
    if (g->shards != NULL) {
        for (int i = 0; i < g->n_shards; i++) {
            shard_close(&g->shards[i]);
        }
        free(g->shards);
    }
    free(g);
}

uint32_t sg_gguf_version(const sg_gguf *g)   { return g->version; }
uint64_t sg_gguf_n_tensors(const sg_gguf *g) { return g->n_tensors; }
uint64_t sg_gguf_n_kv(const sg_gguf *g)      { return g->n_kv; }
uint32_t sg_gguf_n_shards(const sg_gguf *g)  { return (uint32_t)g->n_shards; }

const sg_gguf_kv *sg_gguf_kv_at(const sg_gguf *g, uint64_t i) {
    return i < g->n_kv ? &g->kv[i] : NULL;
}

const sg_gguf_value *sg_gguf_find(const sg_gguf *g, const char *key) {
    const size_t len = strlen(key);
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (g->kv[i].key.len == len && memcmp(g->kv[i].key.data, key, len) == 0) {
            return &g->kv[i].value;
        }
    }
    return NULL;
}

const sg_gguf_tensor_info *sg_gguf_tensor_at(const sg_gguf *g, uint64_t i) {
    return i < g->n_tensors ? &g->tensors[i] : NULL;
}

const sg_gguf_tensor_info *sg_gguf_find_tensor(const sg_gguf *g, const char *name) {
    const size_t len = strlen(name);
    if (g->tensor_tab != NULL) {
        uint32_t slot = (uint32_t)hash_str(name, len) & g->tensor_mask;
        for (;;) {
            const uint32_t entry = g->tensor_tab[slot];
            if (entry == 0) {
                return NULL;
            }
            const sg_gguf_tensor_info *t = &g->tensors[entry - 1];
            if (t->name.len == len && memcmp(t->name.data, name, len) == 0) {
                return t;
            }
            slot = (slot + 1) & g->tensor_mask;
        }
    }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (g->tensors[i].name.len == len && memcmp(g->tensors[i].name.data, name, len) == 0) {
            return &g->tensors[i];
        }
    }
    return NULL;
}

void sg_gguf_shed_cache(sg_gguf *g) {
    if (g == NULL || g->shards == NULL) {
        return;
    }
    for (int i = 0; i < g->n_shards; i++) {
        sg_shard *s = &g->shards[i];
        if (s->fd >= 0) {
            (void)fcntl(s->fd, F_NOCACHE, 1);
        }
        if (s->map != NULL && s->size > 0) {
            (void)madvise((void *)s->map, s->size, MADV_DONTNEED);
        }
    }
}

const char *sg_gguf_shard_path(const sg_gguf *g, uint32_t shard) {
    return shard < (uint32_t)g->n_shards ? g->shards[shard].path : NULL;
}

uint64_t sg_gguf_tensor_file_offset(const sg_gguf *g, const sg_gguf_tensor_info *t) {
    if (t == NULL || t->shard >= (uint32_t)g->n_shards) {
        return UINT64_MAX;
    }
    return g->shards[t->shard].data_offset + t->offset;
}

const void *sg_gguf_tensor_data(const sg_gguf *g, const sg_gguf_tensor_info *t) {
    if (t == NULL || t->shard >= (uint32_t)g->n_shards) {
        return NULL;
    }
    const sg_shard *s = &g->shards[t->shard];
    const uint64_t nbytes = sg_gguf_tensor_nbytes(t);
    if (t->offset > s->size - s->data_offset || nbytes > s->size - s->data_offset - t->offset) {
        return NULL;
    }
    return s->map + s->data_offset + t->offset;
}

typedef struct {
    const char *name;
    uint32_t    block;
    uint32_t    bytes;
} type_traits;

// The ggml types the engine can meet. block = elements per block,
// bytes = stored bytes per block.
static const type_traits TYPES[] = {
    [0]  = { "F32",     1, 4 },
    [1]  = { "F16",     1, 2 },
    [2]  = { "Q4_0",   32, 18 },
    [3]  = { "Q4_1",   32, 20 },
    [6]  = { "Q5_0",   32, 22 },
    [7]  = { "Q5_1",   32, 24 },
    [8]  = { "Q8_0",   32, 34 },
    [9]  = { "Q8_1",   32, 36 },
    [10] = { "Q2_K",  256, 84 },
    [11] = { "Q3_K",  256, 110 },
    [12] = { "Q4_K",  256, 144 },
    [13] = { "Q5_K",  256, 176 },
    [14] = { "Q6_K",  256, 210 },
    [15] = { "Q8_K",  256, 292 },
    [16] = { "IQ2_XXS", 256, 66 },
    [17] = { "IQ2_XS",  256, 74 },
    [18] = { "IQ3_XXS", 256, 98 },
    [19] = { "IQ1_S",   256, 50 },
    [20] = { "IQ4_NL",   32, 18 },
    [21] = { "IQ3_S",   256, 110 },
    [22] = { "IQ2_S",   256, 82 },
    [23] = { "IQ4_XS",  256, 136 },
    [24] = { "I8",        1, 1 },
    [25] = { "I16",       1, 2 },
    [26] = { "I32",       1, 4 },
    [27] = { "I64",       1, 8 },
    [28] = { "F64",       1, 8 },
    [29] = { "IQ1_M",   256, 56 },
    [30] = { "BF16",      1, 2 },
    [34] = { "TQ1_0",   256, 54 },
    [35] = { "TQ2_0",   256, 66 },
    [39] = { "MXFP4",    32, 17 },
};

const char *sg_ggml_type_name(uint32_t type) {
    if (type < sizeof(TYPES) / sizeof(TYPES[0]) && TYPES[type].name != NULL) {
        return TYPES[type].name;
    }
    return "UNKNOWN";
}

bool sg_ggml_type_traits(uint32_t type, uint32_t *block, uint32_t *bytes) {
    if (type >= sizeof(TYPES) / sizeof(TYPES[0]) || TYPES[type].name == NULL) {
        return false;
    }
    if (block != NULL) *block = TYPES[type].block;
    if (bytes != NULL) *bytes = TYPES[type].bytes;
    return true;
}

uint64_t sg_gguf_tensor_nelements(const sg_gguf_tensor_info *t) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) {
        if (t->dims[d] != 0 && n > UINT64_MAX / t->dims[d]) {
            return 0;
        }
        n *= t->dims[d];
    }
    return n;
}

uint64_t sg_gguf_tensor_nbytes(const sg_gguf_tensor_info *t) {
    uint32_t block = 0, bytes = 0;
    if (!sg_ggml_type_traits(t->type, &block, &bytes)) {
        return 0;
    }
    const uint64_t n = sg_gguf_tensor_nelements(t);
    if (n % block != 0) {
        return 0;
    }
    const uint64_t nb = n / block;
    if (nb > UINT64_MAX / bytes) {
        return 0;
    }
    return nb * bytes;
}
