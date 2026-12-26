#ifndef SENGINE_VISION_H
#define SENGINE_VISION_H
// Pictures for models with a projector file (mmproj) of the types qwen3vl_merger, gemma4v and inkling2v.
#include <stdbool.h>
#include <stdint.h>

#define SG_VISION_MOST 2304u     // most tokens of a picture
#define SG_VISION_FRAMES 768u    // most frames of a video
typedef struct sg_vision sg_vision;
typedef struct {
    uint32_t w, h, n, dim;       // the grid of tokens, their count, numbers per token
    float   *rows;               // n x dim, owned by the caller
    double   prep_s, encode_s;
} sg_picture;

sg_vision *sg_vision_open(const char *mmproj);                                       // stops the program with a message on a bad file
bool sg_vision_image(sg_vision *v, const char *path, uint32_t max_tokens, sg_picture *out);   // false: not a readable picture
// A video (MP4, MOV) is read two frames at a time, up to 2 frames a second: at[] gets the middle of
// each pair in seconds. max_tokens is for all pairs together. Returns their number, 0: not readable.
// Gemma 4 gets 32 single frames instead, at[] is the time of each.
uint32_t sg_vision_video(sg_vision *v, const char *path, uint32_t max_tokens, double *at, uint32_t room);
bool sg_vision_pair(sg_vision *v, const char *path, uint32_t max_tokens, uint32_t k, sg_picture *out);
// the pixels of a picture file, RGB, resized to whole tokens of side x side pixels, least to most of them (least 0: as near to most as it goes); NULL: not readable
uint8_t *sg_vision_pixels(const char *path, uint32_t side, uint32_t least, uint32_t most, uint32_t *W, uint32_t *H);
uint32_t sg_film(const char *path, uint32_t max_tokens, uint32_t side, bool gemma, double *at, uint32_t room);   // the same without an encoder
uint8_t *sg_film_frame(const char *path, uint32_t max_tokens, uint32_t side, bool gemma, uint32_t i, uint32_t *W, uint32_t *H);
uint64_t sg_vision_bytes(const sg_vision *v);                                        // VRAM it needs, with room for one picture
void sg_vision_close(sg_vision *v);
int  sg_vision_main(int argc, char **argv);                                          // metalaxc see
#endif
