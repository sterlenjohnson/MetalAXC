#ifndef SG_SERVE_IO_H
#define SG_SERVE_IO_H
// What the serve loops of both backends share: requests from stdin, sampling.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { char *buf, *raw; size_t off, n, cap; bool eof; } sg_sv_in;
typedef struct {
    uint32_t max_new, top_k, n_prompt;
    double temp, top_p;
    uint64_t seed;
} sg_sv_request;
bool     sg_sv_parse_g(const char *line, uint32_t *ids, uint32_t ids_cap,
                       sg_sv_request *out, char *err, size_t errlen);
bool     sg_sv_parse_e(const char *line, uint64_t max_len, uint64_t *len_out,
                       char *err, size_t errlen);
bool     sg_sv_fill(sg_sv_in *I, bool wait);     // reads more; false: nothing there, or the end
void     sg_sv_drop(sg_sv_in *I, size_t n);
char    *sg_sv_line(sg_sv_in *I);                // malloc'd, without its newline; NULL at the end
bool     sg_sv_cancelled(sg_sv_in *I);           // an X line came, or the end
uint32_t sg_sv_sample(const float *lg, uint32_t n, double temp, double top_p, uint32_t top_k, uint64_t *rng);
#endif
