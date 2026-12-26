#ifndef SENGINE_TOKENIZER_H
#define SENGINE_TOKENIZER_H

// GPT-2-style byte-level BPE tokenizer, driven by GGUF metadata:
//   tokenizer.ggml.tokens / token_type / merges / model / pre
//
// The Qwen4 GGUF names a "qwen4" pre-tokenizer, which no llama.cpp on this
// machine implements; the splitter here is the Qwen35-family pattern
// (letters+marks, single digits, punctuation runs, whitespace rules), which is
// the nearest documented Qwen behavior. Correctness is validated by
// encode->decode round-trips.

#include "gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct sg_tokenizer sg_tokenizer;

sg_tokenizer *sg_tokenizer_init(const sg_gguf *g, char *err, size_t errlen);
void          sg_tokenizer_free(sg_tokenizer *t);

uint32_t sg_tokenizer_n_vocab(const sg_tokenizer *t);

// Token text in the byte-encoded alphabet, not NUL terminated.
const char *sg_tokenizer_token_text(const sg_tokenizer *t, uint32_t id, size_t *len);

// Encodes text. Returns a malloc'd array (NULL when n == 0) and sets *n_out.
uint32_t *sg_tokenizer_encode(const sg_tokenizer *t, const char *text, size_t len,
                              bool parse_special, size_t *n_out);

// Decodes ids to bytes. Returns a malloc'd NUL-terminated buffer and sets
// *len_out. Control tokens are skipped unless keep_special.
char *sg_tokenizer_decode(const sg_tokenizer *t, const uint32_t *ids, size_t n,
                          bool keep_special, size_t *len_out);

#endif
