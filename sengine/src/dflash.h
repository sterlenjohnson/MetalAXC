#ifndef SENGINE_DFLASH_H
#define SENGINE_DFLASH_H
// DFlash and DFlash 2 drafters on Metal: propose tokens in one pass over a block
// of [last token, mask, mask, ...]. It reads the trunk's activations at a few
// layers (the "tap") through its own K/V cache, and borrows the trunk's token
// embeddings and output matrix.
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>

#define DF_MAX_BLOCK 16
#define DF_FEW       8    // most rows injected without the tile kernels
#define DF_MAX_TAPS  32
typedef struct df_model df_model;

// NULL and a message on stderr when the file does not fit this trunk.
df_model *df_open(id<MTLDevice> dev, id<MTLCommandQueue> q, const char *path, uint32_t n_embd, uint32_t n_vocab, uint32_t tap_rows);
uint32_t df_block(const df_model *d);          // tokens in a block, the first is not a draft
uint32_t df_mask(const df_model *d);           // mask token id
int      df_tap(const df_model *d, uint32_t il);   // column of trunk layer il in the tap, -1: not read
uint32_t df_window(const df_model *d);
bool     df_residual(const df_model *d);       // the tap is the input of a layer, not of its attention
bool     df_is_dspark(const df_model *d);      // DSpark Markov head (with or without RNN/context)
bool     df_sample_from_anchor(const df_model *d);
bool     df_has_mask_embd(const df_model *d);
uint64_t df_vram(const df_model *d);
// T rows of a layer's attention input (stride in floats) into tap rows 0..
void df_tap_rows(df_model *d, id<MTLComputeCommandEncoder> enc, int col, id<MTLBuffer> x, uint32_t stride, uint32_t T);
// Tap rows [row, row + T) are the trunk's positions [pos, pos + T). In order, once each.
void df_inject(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t row, uint32_t pos, uint32_t T);
void df_reset(df_model *d);
void df_rewind(df_model *d, uint32_t pos);     // the text goes on from pos, which was injected before
// Which positions the K/V cache holds. df_inject moves it on when it is
// encoded: a caller that encodes several versions and commits one of them puts
// back the mark before each, and sets the one that goes with its choice.
typedef struct { uint32_t first, first_full, next; } df_mark;
df_mark df_get(const df_model *d);
void df_set(df_model *d, df_mark m);
// The two largest of each run of 2048 logits, for T rows [n_vocab]: into out
// (host memory, df_best_bytes a row), then the row's first largest and its
// distance to the runner-up.
size_t df_best_bytes(uint32_t n_vocab);
void df_best(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> logits, id<MTLBuffer> out, uint32_t T);
uint32_t df_best_of(const df_model *d, id<MTLBuffer> out, uint32_t row, float *gap);
// Block of T rows at position pos (= tokens injected so far); their embeddings are in df_embd.
float *df_embd(df_model *d);
id<MTLBuffer> df_rows(df_model *d);            // or in this VRAM buffer: once asked for, df_embd is not read
void df_draft(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t pos, uint32_t T);
// df_head, df_top and df_pick may take fewer rows than the block had.
id<MTLBuffer> df_hidden(const df_model *d);    // f32 [T][n_embd], input of the output matrix; row 0 is not used
id<MTLBuffer> df_logits(const df_model *d);    // f32 [T - 1][n_vocab], to be filled by the caller
// The output matrix on the hidden rows, for weights in the repacked row
// layout (type 200 + ggml type); false: nothing encoded, use another kernel.
bool df_head(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger off, uint32_t type, uint64_t row_bytes, uint32_t T);
// Only the first n token ids are drafted (df_top, df_pick); the rows of df_logits stay n_vocab apart.
void df_limit(df_model *d, uint32_t n);
// The token the block starts with, where DSpark's Markov chain begins. The GPU overwrites it
// with the last draft: set it before the commit of every buffer that holds a df_top.
void df_anchor(df_model *d, uint32_t last);
// Matrix products of up to a block of rows by the caller's kernels: gx_mat arguments, the
// input in the caller's format as pack writes it. mv: nil: not for this format; C: rows a group.
typedef id<MTLComputePipelineState> (*df_fast_mv)(uint32_t type, uint32_t T, uint32_t *C);
typedef void (*df_fast_pack)(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> p, id<MTLBuffer> z, uint32_t n_in, uint32_t rows);
void df_fast(df_model *d, df_fast_mv mv, df_fast_pack pack);
// The same with kernels of the drafter's own, for up to 4 rows. head_type: format of the output matrix, or 64.
void df_fast8(df_model *d, uint32_t head_type);
uint64_t df_types(const df_model *d);          // bit t: weights of ggml type t (< 64)
void df_top(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t T);
// After the command buffer: the T - 1 drafts after token `last`, and their probabilities.
bool df_pick(df_model *d, uint32_t last, uint32_t T, uint32_t *out, float *prob);
#endif
