// expert_sim TRACE LAYERS EXPERTS TILES SLOTS [PROFILE]: which policy for moving experts to VRAM reads
// the fewest from RAM? For any mixture-of-experts model, without running it again.
//
//   clang -O2 -o build/expert_sim tools/expert_sim.c
//   GX_TRACE=t.bin build/metalaxc run MODEL.gguf --ids-file F --gen 256 --tile 512
//   build/expert_sim t.bin 30 128 3 1800        (Gemma 4 26B, a prompt of 3 tiles, 1,800 experts in VRAM)
//
// TRACE: the engine's use counts (uint32, layers x experts) after every prompt tile and every written
// token. PROFILE: a --hot file for the first placement, else every layer gets the same share. A layer
// keeps its number of slots, as in follow() of src/genx.m.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int nl, ne, nt, cap, n, N; static unsigned *a; static float *base, *h; static char *st, *V;
static int cmp(const void *x, const void *y) { int i = *(int *)x, j = *(int *)y; if (base[i] != base[j]) return base[i] < base[j] ? 1 : -1; int ei = i % ne, ej = j % ne; return ei != ej ? ei - ej : i - j; }
typedef struct { float g; int c, v; } sw;
static int cg(const void *x, const void *y) { float a = ((sw *)x)->g, b = ((sw *)y)->g; return a < b ? 1 : a > b ? -1 : 0; }
static double use(int t, int i) { return a[t * N + i] - (t ? a[(t - 1) * N + i] : 0); }
static int plan(float gain, int most) {
  static sw s[1 << 16]; int k = 0;
  for (int l = 0; l < nl; l++) { char u[512] = {0}; for (;;) { int c = -1, v = -1; for (int e = 0; e < ne; e++) if (!u[e]) { int i = l * ne + e; if (!V[i]) { if (c < 0 || h[i] > h[l * ne + c]) c = e; } else if (v < 0 || h[i] < h[l * ne + v]) v = e; }
    if (c < 0 || v < 0 || h[l * ne + c] - h[l * ne + v] < gain) break; u[c] = u[v] = 1; s[k++] = (sw){ h[l * ne + c] - h[l * ne + v], l * ne + c, l * ne + v }; } }
  qsort(s, k, sizeof(sw), cg); if (k > most) k = most; for (int i = 0; i < k; i++) { V[s[i].c] = 1; V[s[i].v] = 0; } return k; }
int main(int c, char **v) {
  nl = atoi(v[2]); ne = atoi(v[3]); nt = atoi(v[4]); cap = atoi(v[5]); N = nl * ne;
  FILE *f = fopen(v[1], "rb"); fseek(f, 0, 2); n = ftell(f) / 4 / N; rewind(f); a = malloc(4ul * n * N); fread(a, 4, (size_t)n * N, f); fclose(f);
  base = calloc(N, 4); h = calloc(N, 4); st = calloc(N, 1); V = calloc(N, 1);
  if (c > 6) { unsigned *p = malloc(4 * N); f = fopen(v[6], "rb"); fread(p, 4, N, f); for (int i = 0; i < N; i++) base[i] = p[i]; }
  int *o = malloc(4 * N), m = 0; for (int l = 0; l < nl; l++) { double s = 0; for (int e = 0; e < ne; e++) s += a[(n - 1) * N + l * ne + e]; if (s) for (int e = 0; e < ne; e++) o[m++] = l * ne + e; }
  qsort(o, m, 4, cmp); for (int i = 0; i < cap; i++) st[o[i]] = 1;
  double all = 0; for (int i = 0; i < N; i++) all += a[(n - 1) * N + i] - a[(nt - 1) * N + i]; double k = all / (n - nt);
  struct { int first, every; float keep, gain; int most; } P[] = { {0,0,0,3,0},{1,0,0,3,0},{1,32,.7,3,64},{1,16,.7,3,64},{1,16,.8,2,64},{1,8,.85,2,64},{1,8,.9,3,64},{1,32,.7,2,256},{1,16,.8,1.5,256},{1,64,.7,3,256},{1,4,.93,2,32},{1,4,.96,2,32},{0,16,.8,2,64} };
  printf("%s %s: %d tokens, %.0f reads a token, %d of %d in VRAM\n", v[1], c > 6 ? "profile" : "even", n - nt, k, cap, m);
  for (unsigned q = 0; q < sizeof(P) / sizeof(*P); q++) { memcpy(V, st, N); memset(h, 0, 4 * N); int pm = 0, mv = 0; double hot = 0;
    if (P[q].first) { double s = 0; for (int i = 0; i < N; i++) s += a[(nt - 1) * N + i]; for (int i = 0; i < N; i++) h[i] = a[(nt - 1) * N + i] * 64 * k / s; pm = plan(P[q].gain, 1 << 16); }
    for (int t = nt; t < n; t++) { int u = t - nt, E = P[q].every;
      if (E && u && u % E == 0) { for (int i = 0; i < N; i++) { h[i] *= P[q].keep; h[i] += a[(t - 1) * N + i] - a[(t - E - 1) * N + i]; } mv += plan(P[q].gain, P[q].most); }
      for (int i = 0; i < N; i++) if (V[i]) hot += use(t, i); }
    double miss = (all - hot) / (n - nt); printf("first %d every %2d keep %.2f gain %.1f most %3d: hit %.3f, %5.1f RAM reads/token, with swaps %.1f; prompt swaps %d\n", P[q].first, P[q].every, P[q].keep, P[q].gain, P[q].most, hot / all, miss, miss + 2.0 * mv / (n - nt), pm); }
}
