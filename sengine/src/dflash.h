#ifndef SENGINE_DFLASH_H
#define SENGINE_DFLASH_H
// DFlash 2 drafter on Metal: proposes up to 7 tokens in one pass over a block
// of [last token, mask, mask, ...]. It reads the trunk's activations at a few
// layers (the "tap") through its own K/V cache, and borrows the trunk's token
// embeddings and output matrix.
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>

#define DF_MAX_BLOCK 8
#define DF_MAX_TAPS  8
typedef struct df_model df_model;

// NULL and a message on stderr when the file does not fit this trunk.
df_model *df_open(id<MTLDevice> dev, id<MTLCommandQueue> q, const char *path, uint32_t n_embd, uint32_t n_vocab, uint32_t tap_rows);
uint32_t df_block(const df_model *d);          // tokens in a block, the first is not a draft
uint32_t df_mask(const df_model *d);           // mask token id
int      df_tap(const df_model *d, uint32_t il);   // column of trunk layer il in the tap, -1: not read
uint32_t df_window(const df_model *d);
uint64_t df_vram(const df_model *d);
// T rows of a layer's attention input (stride in floats) into tap rows 0..
void df_tap_rows(df_model *d, id<MTLComputeCommandEncoder> enc, int col, id<MTLBuffer> x, uint32_t stride, uint32_t T);
// Tap rows [row, row + T) are the trunk's positions [pos, pos + T). In order, once each.
void df_inject(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t row, uint32_t pos, uint32_t T);
void df_reset(df_model *d);
// Block of T rows at position pos (= tokens injected so far); their embeddings are in df_embd.
float *df_embd(df_model *d);
void df_draft(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t pos, uint32_t T);
id<MTLBuffer> df_hidden(const df_model *d);    // f32 [T][n_embd], input of the output matrix; row 0 is not used
id<MTLBuffer> df_logits(const df_model *d);    // f32 [T - 1][n_vocab], to be filled by the caller
// The output matrix on the hidden rows, for weights in the repacked row
// layout (type 200 + ggml type); false: nothing encoded, use another kernel.
bool df_head(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger off, uint32_t type, uint64_t row_bytes, uint32_t T);
void df_top(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t T);
// After the command buffer: the T - 1 drafts after token `last`, and their probabilities.
bool df_pick(df_model *d, uint32_t last, uint32_t T, uint32_t *out, float *prob);
#endif
