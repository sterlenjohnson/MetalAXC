#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include <omp.h>
int main(int c, char **v){ size_t n=(size_t)1<<28; /* 1 GiB of floats */ float *a=aligned_alloc(64,n*4); 
#pragma omp parallel for
for(size_t i=0;i<n;i++)a[i]=1.0f;
 for(int t=1;t<=16;t*=2){ omp_set_num_threads(t>8?8:t); if(t==16) omp_set_num_threads(16); double best=0; for(int r=0;r<4;r++){ double t0=omp_get_wtime(); __m256 s=_mm256_setzero_ps();
#pragma omp parallel
 { __m256 acc=_mm256_setzero_ps();
#pragma omp for
 for(size_t i=0;i<n;i+=8) acc=_mm256_add_ps(acc,_mm256_load_ps(a+i));
#pragma omp critical
 s=_mm256_add_ps(s,acc);}
 double dt=omp_get_wtime()-t0; double gb=n*4/dt/1e9; if(gb>best)best=gb; volatile float x=s[0]; (void)x;}
 printf("threads %2d: read %.1f GB/s\n", t, best);} return 0;}
