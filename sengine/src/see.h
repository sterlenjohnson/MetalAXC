#ifndef SENGINE_SEE_H
#define SENGINE_SEE_H
// Pictures in a prompt, for both backends. A picture's tokens are ids no word has:
// SG_SEE | number of the picture << 13 | place in it. So two prompts agree where
// they show the same picture, and what is kept of a conversation stays right.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "gguf.h"
#include "vision.h"

#define SG_SEE 0x40000000u

void     sg_see_model(const sg_gguf *g, const char *arch, uint32_t n_embd, uint32_t tile);   // tile: most tokens at once, which limits Gemma's pictures; the language model; stops the program if it reads text only
void     sg_see_encoder(const char *mmproj);
void     sg_see_close(void);                                 // the encoder goes, the rows stay
bool     sg_see_on(void);                                    // there is an encoder
uint64_t sg_see_bytes(void);                                 // VRAM it needs while it runs
uint32_t sg_see_pad(bool sound);                             // the vocabulary's token for the place of a picture or a sound
bool     sg_see_file(const char *path, bool sound, uint32_t most, sg_picture *out);   // what the encoder makes of a file
uint32_t sg_see_add(const sg_picture *p, bool sound);        // takes the rows; returns the first id
// V <most tokens> <key> <file>  ->  S <first id> <width> <height>, S 0 0 0: not readable
// A 0 <key> <file>: the same for a sound
// M <most tokens> <video file>  ->  M <seconds> .. for every pair of frames; V <the same most> <key>@<number of the pair> <file> reads one
void     sg_see_request(char *line, FILE *out);
bool     sg_see_known(uint32_t id);
// A new prompt: words[] gets ids of the vocabulary, pos[] the places (time, row, column) of its
// tokens and of all that follow. 0: only words. SG_SEE_ROWS: some have rows (sg_see_row), and with
// SG_SEE_PLACES the places are not just 0, 1, 2, ..
#define SG_SEE_ROWS 1
#define SG_SEE_PLACES 2
int      sg_see_prompt(const uint32_t *id, uint32_t np, uint32_t *words, uint32_t (*pos)[4], uint32_t n_pos);
bool     sg_see_ready(uint32_t from);                        // encodes what tokens [from, np) of that prompt need and what is not there
const float *sg_see_row(uint32_t i, uint32_t *more);         // the row of its token i, NULL for a word; more: tokens whose rows follow in memory
uint32_t sg_see_step(uint32_t pos, uint32_t T, bool *both);  // how many of the next T tokens may run at once; both: they are a picture whose tokens see each other in both directions
#endif
