#include "dotpatch.h"

#include <stdio.h>
#include <string.h>

#define BAD(...) do { snprintf(why, why_n, __VA_ARGS__); return false; } while (0)

static uint32_t rd(const uint8_t *b, size_t o) { uint32_t v; memcpy(&v, b + o, 4); return v; }
static uint64_t rd8(const uint8_t *b, size_t o) { uint64_t v; memcpy(&v, b + o, 8); return v; }
static uint32_t be(const uint8_t *b, size_t o) { return __builtin_bswap32(rd(b, o)); }
static void wr(uint8_t *b, size_t o, uint32_t v) { memcpy(b + o, &v, 4); }

// bytes of the GFX10 instruction w (w2: the next word); 0 when unknown
static uint32_t op_len(uint32_t w, uint32_t w2) {
    if (w >> 31 == 0) {   // VOP2, VOP1, VOPC: a literal or DPP/SDWA word may follow
        const uint32_t s = w & 0x1ff, op = w >> 25;
        const bool k = op == 0x20 || op == 0x21 || op == 0x2c || op == 0x2d || op == 0x37 || op == 0x38;
        return 4 + 4 * (s == 0xff || s == 0xf9 || s == 0xfa || s == 0xe9 || s == 0xea) + 4 * k;
    }
    if (w >> 30 == 2) {   // scalar
        if (w >> 23 == 0x17f) return 4;
        if (w >> 23 == 0x17d) return (w & 0xff) == 0xff ? 8 : 4;
        if (w >> 28 == 0xb && w >> 23 != 0x17e) return (w >> 23 & 31) == 0x15 ? 8 : 4;
        return (w & 0xff) == 0xff || (w >> 8 & 0xff) == 0xff ? 8 : 4;
    }
    switch (w >> 26) {
        case 0x33: case 0x35: return (w2 & 0x1ff) == 0xff || (w2 >> 9 & 0x1ff) == 0xff || (w2 >> 18 & 0x1ff) == 0xff ? 12 : 8;
        case 0x36: case 0x37: case 0x38: case 0x3a: case 0x3d: case 0x3e: return 8;
        default: return 0;
    }
}

// the __compute section of the one 64-bit Mach-O slice for this GPU
static bool find_code(const uint8_t *b, size_t n, size_t *off, size_t *len, char *why, size_t why_n) {
    if (n < 8 || be(b, 0) != 0xcbfebabe) BAD("not a Metal universal archive");
    const uint32_t ns = be(b, 4);
    if (ns > 16 || 8 + 20 * (size_t)ns > n) BAD("%u slices", ns);
    uint32_t found = 0;
    for (uint32_t i = 0; i < ns; i++) {
        const size_t so = be(b, 8 + 20 * i + 8), sz = be(b, 8 + 20 * i + 12);
        if (so > n || sz > n - so || sz < 32 || rd(b, so) != 0xfeedfacf) continue;
        size_t o = so + 32;
        for (uint32_t c = rd(b, so + 16); c > 0; c--) {
            if (o + 8 > so + sz) BAD("load commands");
            const uint32_t cmd = rd(b, o), cs = rd(b, o + 4);
            if (cs < 8 || cs > so + sz - o) BAD("load commands");
            if (cmd == 0x19 && cs >= 72)
                for (uint32_t k = 0; k < rd(b, o + 64) && 72 + 80 * (size_t)(k + 1) <= cs; k++) {
                    const size_t s = o + 72 + 80 * (size_t)k;
                    if (strncmp((const char *)b + s, "__compute", 16) != 0) continue;
                    const uint64_t l = rd8(b, s + 40), f = rd(b, s + 48);
                    if (f > sz || l > sz - f) BAD("section bounds");
                    *off = so + f; *len = l; found++;
                }
            o += cs;
        }
    }
    if (found != 1) BAD("%u code sections", found);
    return true;
}

bool sg_dot_patch(uint8_t *b, size_t n, uint32_t want, uint32_t perms, char *why, size_t why_n) {
    size_t off = 0, len = 0, start = 0;
    if (!find_code(b, n, &off, &len, why, why_n)) return false;
    uint32_t starts = 0;
    for (size_t o = off; o + 4 <= off + len; o += 4) if (rd(b, o) == 0xb0804004) { start = o; starts++; }   // s_version
    if (starts != 1) BAD("%u code starts", starts);
    for (int pass = 0; pass < 2; pass++) {   // count and check everything, then write
        uint32_t got = 0, moved = 0;
        bool ended = false;
        for (size_t o = start; !ended; ) {
            if (o + 4 > off + len) BAD("no end of program");
            const uint32_t w = rd(b, o), w2 = o + 8 <= off + len ? rd(b, o + 4) : 0, l = op_len(w, w2);
            if (l == 0) BAD("unknown instruction %08x", w);
            if (l > off + len - o) BAD("truncated instruction");
            if (w >> 25 == 0x2b) {   // v_fmac_f32 -> v_dot4c_i32_i8
                if (l != 4) BAD("multiply-add with a literal or lane shuffle");
                if (pass) wr(b, o, (w & 0x01ffffff) | 0x0du << 25);
                got++;
            } else if (w >> 16 == 0xd559) {   // v_med3_u32 a, b, c -> v_perm_b32: bytes c of b (0-3) and a (4-7)
                if ((w & 0xff00) || w2 >> 27) BAD("byte shuffle with modifiers");
                if (pass) wr(b, o, 0xd7440000u | (w & 0xff));
                moved++;
            } else if ((w >> 16 == 0xd54b || w >> 16 == 0xd52b) && w2 >> 29 == 0) {   // v_fma_f32 -> v_dot4_i32_i8
                if (w >> 16 == 0xd52b || (w & 0xff00) || w2 >> 27 || l != 8) BAD("multiply-add with modifiers");
                if (pass) { wr(b, o, 0xcc164000u | (w & 0xff)); wr(b, o + 4, w2 | 0x18000000u); }
                got++;
            }
            ended = w == 0xbf810000;   // s_endpgm
            o += l;
        }
        if (got != want || moved != perms) BAD("%u multiply-adds and %u byte shuffles, expected %u and %u", got, moved, want, perms);
    }
    return true;
}
