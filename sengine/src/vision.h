#ifndef SENGINE_VISION_H
#define SENGINE_VISION_H
// Pictures for models with a Qwen projector file (mmproj, "qwen3vl_merger").
#include <stdbool.h>
#include <stdint.h>

#define SG_VISION_MOST 2304u     // most tokens of a picture
typedef struct sg_vision sg_vision;
typedef struct {
    uint32_t w, h, n, dim;       // the grid of tokens, their count, numbers per token
    float   *rows;               // n x dim, owned by the caller
    double   prep_s, encode_s;
} sg_picture;

sg_vision *sg_vision_open(const char *mmproj);                                       // stops the program with a message on a bad file
bool sg_vision_image(sg_vision *v, const char *path, uint32_t max_tokens, sg_picture *out);   // false: not a readable picture
uint64_t sg_vision_bytes(const sg_vision *v);                                        // VRAM it needs, with room for one picture
void sg_vision_close(sg_vision *v);
int  sg_vision_main(int argc, char **argv);                                          // metalaxc see
#endif
