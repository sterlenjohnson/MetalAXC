// single-thread throughput of the CPU expert dot kernels: weights (k=2048 rows) x q8_K activation
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(){
  ggml_cpu_init();
  enum ggml_type types[]={GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_IQ4_XS,GGML_TYPE_Q4_K};
  const int k=2048, rows=8*1024;            // 8 experts x 1024 rows (gate+up) ~ one CPU layer's gate/up work
  float *x=malloc(k*4); for(int i=0;i<k;i++) x[i]=sinf(i*0.37f);
  float *w=malloc((size_t)k*256*4); for(size_t i=0;i<(size_t)k*256;i++) w[i]=cosf(i*0.011f)*0.02f;
  for(int ti=0;ti<6;ti++){
    enum ggml_type t=types[ti]; const struct ggml_type_traits_cpu *tc=ggml_get_type_traits_cpu(t);
    size_t rs=ggml_row_size(t,k); char *wq=malloc(rs*rows);
    float *imat=NULL;
    for(int r=0;r<rows;r+=256) ggml_quantize_chunk(t,w,wq+r*rs,0,256,k,imat);
    enum ggml_type vt=tc->vec_dot_type; size_t xs=ggml_row_size(vt,k); char *xq=malloc(xs);
    ggml_get_type_traits_cpu(vt)->from_float(x,xq,k);
    float s, acc=0; double best=1e9;
    for(int rep=0;rep<5;rep++){ double t0=now(); for(int r=0;r<rows;r++){ tc->vec_dot(k,&s,0,wq+r*rs,0,xq,0,1); acc+=s;} double dt=now()-t0; if(dt<best)best=dt; }
    printf("%-8s %5.2f bpw  1 thread: %6.2f ms for %d rows, %5.2f GB/s of weights (acc %g)\n", ggml_type_name(t), rs*8.0/k, best*1e3, rows, rs*(double)rows/best/1e9, acc);
  }
}
