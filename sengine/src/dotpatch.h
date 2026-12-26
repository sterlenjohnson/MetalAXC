#ifndef SG_DOTPATCH_H
#define SG_DOTPATCH_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
// Metal never emits the 5600M's 8-bit dot instruction. A kernel written with
// fma() on the raw bits of its operands and exported as a Metal binary archive
// is plain gfx1011 code, where v_fmac_f32 and v_dot4c_i32_i8 differ only in the
// opcode. This rewrites every float multiply-add without a sign bit (real float
// steps in such kernels carry one) and returns false, with the reason in why,
// unless the code decodes completely and holds exactly want of them.
bool sg_dot_patch(uint8_t *b, size_t n, uint32_t want, uint32_t perms, char *why, size_t why_n);
#endif
