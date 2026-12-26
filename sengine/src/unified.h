#ifndef SENGINE_UNIFIED_H
#define SENGINE_UNIFIED_H
// Pictures and sound for Gemma 4 12B ("gemma4uv", "gemma4ua"): no encoder, a few matrices, on the processor.
#include "vision.h"

typedef struct sg_unified sg_unified;
sg_unified *sg_unified_open(const char *mmproj);                                        // NULL: a projector of another kind
bool sg_unified_image(sg_unified *u, const char *path, uint32_t max_tokens, sg_picture *out);
uint32_t sg_unified_video(const sg_unified *u, const char *path, uint32_t max_tokens, double *at, uint32_t room);   // as sg_vision_video
bool sg_unified_frame(sg_unified *u, const char *path, uint32_t max_tokens, uint32_t k, sg_picture *out);
bool sg_unified_sound(sg_unified *u, const char *path, sg_picture *out);                // any sound file macOS reads; 25 tokens a second
void sg_unified_close(sg_unified *u);
#endif
