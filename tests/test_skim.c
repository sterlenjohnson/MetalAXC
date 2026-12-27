// The choice of prompt tokens (src/skim.c).
#include "../src/skim.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static int bad;
static void ok(bool c, const char *what) { printf("%s  %s\n", c ? "ok  " : "FAIL", what); bad += !c; }
int main(void) {
    enum { N = 4000 };
    static float s[N];
    static uint32_t out[N];
    for (int i = 0; i < N; i++) s[i] = 1e-5f;
    for (int i = 2050; i < 2060; i++) s[i] = 0.05f;
    uint32_t n = sg_skim_choose(s, N, 10, out), hit = 0, order = 1;
    for (uint32_t i = 0; i < n; i++) { hit += out[i] >= 2050 && out[i] < 2060; order &= i == 0 || out[i] > out[i - 1]; }
    ok(n >= 400 && n < 432, "about a tenth is kept");
    ok(hit == 10, "the tokens looked at are kept");
    ok(order && out[0] == 0 && out[31] == 31 && out[n - 96] == N - 96 && out[n - 1] == N - 1, "in order, with the beginning and the end");
    ok(sg_skim_choose(s, N, 100, out) == N, "all of it at 100 %");
    ok(sg_skim_choose(s, 50, 10, out) == 50 && out[49] == 49, "a short prompt stays whole");
    // attention against plain arithmetic: 3 heads' rows side by side, head width 20
    enum { K = 70, HD = 20, ROW = 60 };
    static uint16_t keys[K * ROW];
    float q[HD], tmp[K], sum[K] = { 0 }, x[K];
    unsigned r = 1;
    for (int i = 0; i < K * ROW; i++) { r = r * 1103515245u + 12345u; keys[i] = _cvtss_sh((float)(r >> 16 & 1023) / 512 - 1, 0); }
    for (int i = 0; i < HD; i++) { r = r * 1103515245u + 12345u; q[i] = (float)(r >> 16 & 1023) / 128 - 4; }
    sg_skim_attend(q, keys + HD, ROW, HD, K, 0.5f, K - 1, tmp, sum);
    double z = 0, err = 0;
    for (int i = 0; i < K; i++) { double d = 0; for (int e = 0; e < HD; e++) d += q[e] * _cvtsh_ss(keys[i * ROW + HD + e]); x[i] = (float)exp(d * 0.5); z += x[i]; }
    for (int i = 0; i < K - 1; i++) err = fmax(err, fabs(x[i] / z - sum[i]));
    ok(err < 1e-5 && sum[K - 1] == 0, "attention as in plain arithmetic");
    puts(bad ? "FAILED" : "all passed");
    return bad != 0;
}
