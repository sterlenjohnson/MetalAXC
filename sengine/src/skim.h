// Which tokens of a long prompt a larger model should read (--skim, off by default).
//
// A small model reads the whole prompt and writes a few tokens; the prompt tokens those look at
// most are kept, in pieces of 32 (Speculative Prefill, arXiv 2502.02789). What is left out is
// lost for the larger model, so this is for a question about a long text, not for every prompt.
#ifndef SG_SKIM_H
#define SG_SKIM_H
#include <stdbool.h>
#include <stdint.h>
// Adds one query's attention over n keys to sum[0 .. n_sum - 1]. keys: rows of `stride` fp16
// values, of which the first hd count. q is multiplied by scale. tmp: n floats.
void sg_skim_attend(const float *q, const uint16_t *keys, uint32_t stride, uint32_t hd, uint32_t n, float scale, uint32_t n_sum, float *tmp, float *sum);
// The positions to keep, in order, into out (n entries); returns how many: about n * percent / 100,
// with the first 32 and the last 96 always among them.
uint32_t sg_skim_choose(const float *score, uint32_t n, uint32_t percent, uint32_t *out);
#endif
