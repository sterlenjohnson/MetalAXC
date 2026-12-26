// all-core throughput of ggml's IQ2_S / IQ3_XXS / Q2_K / Q3_K vec_dot on ~token-sized, cache-cold weights (OpenMP over rows)
#include "ggml.h"
#include "ggml-cpu.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
int main(){
  ggml_cpu_init();
  enum ggml_type types[]={GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K};
  const int k=2048; float *x=malloc(k*4); for(int i=0;i<k;i++) x[i]=sinf(i*0.37f);
  float *w=malloc((size_t)k*256*4); for(size_t i=0;i<(size_t)k*256;i++) w[i]=cosf(i*0.011f)*0.02f+0.01f*sinf(i*1.7f);
  for(int ti=0;ti<4;ti++){
    enum ggml_type t=types[ti]; const struct ggml_type_traits_cpu *tc=ggml_get_type_traits_cpu(t); size_t rs=ggml_row_size(t,k);
    const size_t bytes=(size_t)128<<20; const int rows=(int)(bytes/rs);      /* 128 MB of weights, 8x the L3 */
    char *wq=malloc(rs*rows); char *one=malloc(rs*256);
    for(int r=0;r<256;r+=256) ggml_quantize_chunk(t,w,one,0,256,k,NULL);
    for(int r=0;r<rows;r++) memcpy(wq+(size_t)r*rs, one+(size_t)(r%256)*rs, rs);
    enum ggml_type vt=tc->vec_dot_type; char *xq=malloc(ggml_row_size(vt,k)); ggml_get_type_traits_cpu(vt)->from_float(x,xq,k);
    float *out=malloc(rows*4);
    printf("%-8s", ggml_type_name(t));
    for(int th=1; th<=16; th*=2){ double best=1e9; omp_set_num_threads(th);
      for(int rep=0;rep<4;rep++){ double t0=omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for(int r=0;r<rows;r++) tc->vec_dot(k,out+r,0,wq+(size_t)r*rs,0,xq,0,1);
        double dt=omp_get_wtime()-t0; if(dt<best)best=dt; }
      printf("  %2dt %5.1f GB/s", th, bytes/best/1e9); }
    printf("\n"); free(wq); free(one); free(out); free(xq);
  }
}
