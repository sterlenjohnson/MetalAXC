#ifndef SENGINE_GENX_H
#define SENGINE_GENX_H
// General graph backend: whole-model Metal inference for architectures other
// than qwen4exp. See src/genx.m.
int gx_main(int argc, char **argv);
int gx_serve(const char *path);   // SG_CTX tokens, GX_LOOPS; speaks what ml_serve speaks
#endif
