#include "see.h"
#include "unified.h"

#include <stdlib.h>
#include <string.h>

#define ROWS_KEPT 16384u   // tokens of pictures whose rows stay in memory
#define NUMBER(id) (((id) & (SG_SEE - 1)) >> 13)
#define PLACE(id) ((id) & 8191u)

typedef struct { char *key, *file; uint32_t w, h, most, used, pair; float *rows; bool sound; } picture;   // pair: 1 + the number of the two frames, 0: a still
static struct {
    sg_vision *v;      // either this
    sg_unified *u;     // or this
    bool places;       // the model wants time, row and column
    bool both;         // the tokens of a picture see each other in both directions
    uint32_t pad, pad_sound, tile, dim, n, room, clock;
    picture *p;
    uint32_t *id, np, id_room;    // the prompt
    bool on;
} G = { .pad = UINT32_MAX, .pad_sound = UINT32_MAX };

static void die(const char *why) { fprintf(stderr, "pictures: %s\n", why); exit(1); }

void sg_see_model(const sg_gguf *g, const char *arch, uint32_t n_embd, uint32_t tile) {
    static const int32_t want[3] = { 11, 11, 10 };
    const bool gemma = strcmp(arch, "gemma4") == 0;
    const bool ink = strncmp(arch, "inkling2", 8) == 0;
    const char *const name = gemma ? "<|image|>" : ink ? "<|unused_200054|>" : "<|image_pad|>";
    char key[128];
    snprintf(key, sizeof(key), "%s.rope.dimension_sections", arch);
    const sg_gguf_value *s = sg_gguf_find(g, key), *t = sg_gguf_find(g, "tokenizer.ggml.tokens");
    if (!gemma && !ink && (s == NULL || s->type != SG_GGUF_TYPE_ARRAY || s->v.arr.n < 3)) die("this model reads text only");
    for (int i = 0; i < 3 && !gemma && !ink; i++) if (s->v.arr.items[i].v.i32 != want[i]) die("unexpected position sections");
    if (t != NULL && t->type == SG_GGUF_TYPE_ARRAY && t->v.arr.type == SG_GGUF_TYPE_STRING)
        for (uint64_t i = 0; i < t->v.arr.n; i++) { const sg_str *x = &t->v.arr.items[i].v.str; if (x->len == strlen(name) && memcmp(x->data, name, x->len) == 0) G.pad = (uint32_t)i; if (gemma && x->len == 9 && memcmp(x->data, "<|audio|>", 9) == 0) G.pad_sound = (uint32_t)i; }
    if (G.pad == UINT32_MAX) die("the vocabulary has no token for pictures");
    G.dim = n_embd; G.places = !gemma && !ink; G.both = gemma; G.tile = tile;
}
void sg_see_encoder(const char *mmproj) { if ((G.u = sg_unified_open(mmproj)) == NULL) G.v = sg_vision_open(mmproj); }
void sg_see_close(void) {
    sg_vision_close(G.v); sg_unified_close(G.u); G.v = NULL; G.u = NULL;
    for (uint32_t i = 0; i < G.n; i++) {
        free(G.p[i].key); free(G.p[i].file); free(G.p[i].rows);
    }
    free(G.p); G.p = NULL; G.n = 0; G.room = 0;
    free(G.id); G.id = NULL; G.np = 0; G.id_room = 0;
    G.on = false;
}
bool sg_see_on(void) { return G.v != NULL || G.u != NULL; }
uint64_t sg_see_bytes(void) { return G.v == NULL ? 0 : sg_vision_bytes(G.v); }
uint32_t sg_see_pad(bool sound) { return sound ? G.pad_sound : G.pad; }
bool sg_see_file(const char *path, bool sound, uint32_t most, sg_picture *out) {
    if (G.both && most > G.tile) most = G.tile;
    return G.u != NULL ? sound ? sg_unified_sound(G.u, path, out) : sg_unified_image(G.u, path, most, out) : G.v != NULL && !sound && sg_vision_image(G.v, path, most, out);
}

static picture *slot(void) {
    if (G.n == 1u << 17) die("too many");
    if (G.n == G.room) { G.room = G.room ? 2 * G.room : 16; if ((G.p = realloc(G.p, G.room * sizeof(picture))) == NULL) die("out of memory"); }
    return memset(&G.p[G.n], 0, sizeof(picture));
}
static bool encode(picture *p) {
    sg_picture q;
    if (p->pair ? !(G.u != NULL ? sg_unified_frame(G.u, p->file, p->most, p->pair - 1, &q) : G.v != NULL && sg_vision_pair(G.v, p->file, p->most, p->pair - 1, &q)) : !sg_see_file(p->file, p->sound, p->most, &q)) return false;
    if (q.dim != G.dim) die("the projector file belongs to another model");
    if (q.n > PLACE(UINT32_MAX)) { free(q.rows); return false; }
    if (p->w != 0 && (p->w != q.w || p->h != q.h)) { free(q.rows); return false; }   // not the picture it was
    p->w = q.w; p->h = q.h; p->rows = q.rows;
    if (p->sound) printf("sound of %u tokens, %.0f ms\n", q.n, (q.prep_s + q.encode_s) * 1e3);
    else printf("vision: picture of %u x %u tokens, pixels %.0f ms, encoder %.0f ms\n", q.w, q.h, q.prep_s * 1e3, q.encode_s * 1e3);
    return true;
}
uint32_t sg_see_add(const sg_picture *q, bool sound) {
    if (q->dim != G.dim) die("the projector file belongs to another model");
    if (q->n == 0 || q->n > PLACE(UINT32_MAX) || q->w == 0 || (uint64_t)q->w * q->h != q->n) die("picture token count out of range");
    picture *p = slot();
    p->w = q->w; p->h = q->h; p->rows = q->rows; p->sound = sound; p->used = ++G.clock;
    return SG_SEE | G.n++ << 13;
}
void sg_see_request(char *line, FILE *out) {
    char *q = line + 1;
    const bool sound = line[0] == 'A';
    if (line[0] == 'M') {
        static double at[SG_VISION_FRAMES / 2];
        const uint32_t all = (uint32_t)strtoul(q, &q, 10);
        while (*q == ' ') q++;
        const uint32_t n = all < 64 ? 0 : G.u != NULL ? sg_unified_video(G.u, q, all, at, SG_VISION_FRAMES / 2) : G.v != NULL ? sg_vision_video(G.v, q, all, at, SG_VISION_FRAMES / 2) : 0;
        fprintf(out, "M");
        for (uint32_t i = 0; i < n; i++) fprintf(out, " %.3f", at[i]);
        fputc('\n', out); fflush(out);
        return;
    }
    const uint32_t most = (uint32_t)strtoul(q, &q, 10);
    while (*q == ' ') q++;
    char *file = strchr(q, ' ');
    uint32_t i = 0;
    bool ok = sg_see_on() && file != NULL && (sound || most >= 64);
    if (ok) {
        *file++ = 0;
        const char *pair = strchr(q, '@');
        while (i < G.n && (G.p[i].key == NULL || G.p[i].sound != sound || G.p[i].most != most || strcmp(G.p[i].key, q) != 0)) i++;
        if (i == G.n) {
            picture *p = slot();
            p->key = strdup(q); p->file = strdup(file); p->most = most; p->sound = sound; p->pair = pair == NULL ? 0 : 1 + (uint32_t)strtoul(pair + 1, NULL, 10); p->used = ++G.clock;
            if ((ok = encode(p))) G.n++; else { free(p->key); free(p->file); }
        } else if (G.p[i].file == NULL || strcmp(G.p[i].file, file) != 0) {
            free(G.p[i].file); G.p[i].file = strdup(file);
            free(G.p[i].rows); G.p[i].rows = NULL;
            ok = encode(&G.p[i]);
        }
    }
    if (ok) fprintf(out, "S %u %u %u\n", SG_SEE | i << 13, G.p[i].w, G.p[i].h); else fprintf(out, "S 0 0 0\n");
    fflush(out);
}
bool sg_see_known(uint32_t id) { return id >= SG_SEE && id < 2 * SG_SEE && NUMBER(id) < G.n && G.p[NUMBER(id)].w > 0 && PLACE(id) < G.p[NUMBER(id)].w * G.p[NUMBER(id)].h; }

int sg_see_prompt(const uint32_t *id, uint32_t np, uint32_t *words, uint32_t (*pos)[4], uint32_t n_pos) {
    G.on = false;
    for (uint32_t i = 0; i < np; i++) if (id[i] >= SG_SEE) G.on = true;
    if (np > G.id_room) { G.id_room = np + 4096; free(G.id); if ((G.id = malloc((size_t)G.id_room * 4)) == NULL) die("out of memory"); }
    G.np = np;
    if (np > 0) memcpy(G.id, id, (size_t)np * 4);
    uint32_t at = 0;
    for (uint32_t i = 0; i < np || i < n_pos; i++) {
        uint32_t p[3] = { at, at, at };
        if (i < np && sg_see_known(id[i])) {
            const picture *c = &G.p[NUMBER(id[i])];
            const uint32_t k = PLACE(id[i]);
            p[1] += k / c->w; p[2] += k % c->w;
            if (k + 1 == c->w * c->h || i + 1 == np || id[i + 1] != id[i] + 1) at += c->w > c->h ? c->w : c->h;
            words[i] = c->sound ? G.pad_sound : G.pad;
        } else { at++; if (i < np) words[i] = id[i]; }
        if (i < n_pos) { for (int k = 0; k < 3; k++) pos[i][k] = p[k]; pos[i][3] = 0; }
    }
    return !G.on ? 0 : G.places ? SG_SEE_ROWS | SG_SEE_PLACES : SG_SEE_ROWS;
}
uint32_t sg_see_step(uint32_t pos, uint32_t T, bool *both) {
    *both = false;
    if (!G.on || !G.both) return T;
#define STILL(i) (sg_see_known(G.id[i]) && !G.p[NUMBER(G.id[i])].sound)
    if (pos < G.np && STILL(pos)) {   // the whole rest of the picture, and nothing else
        uint32_t n = 1;
        while (pos + n < G.np && G.id[pos + n] == G.id[pos] + n) n++;
        *both = true;
        return n;
    }
    for (uint32_t i = 1; i < T && pos + i < G.np; i++) if (STILL(pos + i)) return i;
#undef STILL
    return T;
}
bool sg_see_ready(uint32_t from) {
    uint32_t mark = G.clock;   // used after this: needed now
    for (uint32_t i = from; G.on && i < G.np; i++) if (sg_see_known(G.id[i]) && (i == from || G.id[i] != G.id[i - 1] + 1)) {
        picture *p = &G.p[NUMBER(G.id[i])];
        p->used = ++G.clock;
        if (p->rows == NULL && (p->file == NULL || !sg_see_on() || !encode(p))) return false;
    }
    for (;;) {   // the rows longest not used go
        uint32_t n = 0, old = UINT32_MAX;
        for (uint32_t i = 0; i < G.n; i++) if (G.p[i].rows != NULL) { n += G.p[i].w * G.p[i].h; if (G.p[i].file != NULL && (old == UINT32_MAX || G.p[i].used < G.p[old].used)) old = i; }
        if (n <= ROWS_KEPT || old == UINT32_MAX || G.p[old].used > mark) return true;
        free(G.p[old].rows); G.p[old].rows = NULL;
    }
}
const float *sg_see_row(uint32_t i, uint32_t *more) {
    if (!G.on || i >= G.np || !sg_see_known(G.id[i])) return NULL;
    const uint32_t id = G.id[i];
    if (G.p[NUMBER(id)].rows == NULL) return NULL;
    uint32_t n = 1;
    while (i + n < G.np && G.id[i + n] == id + n) n++;
    if (more != NULL) *more = n;
    return G.p[NUMBER(id)].rows + (size_t)PLACE(id) * G.dim;
}
