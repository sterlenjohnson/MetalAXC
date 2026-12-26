// IQ2_S x Q8_K dot: ggml's AVX2 kernel vs a gather variant (vector index build + VPGATHERDQ), single thread
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#define GGML_ALIGNED_TMP __attribute__((aligned(32)))
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static inline float hsum_float_8(const __m256 x){__m128 r=_mm256_extractf128_ps(x,1);r=_mm_add_ps(r,_mm256_castps256_ps128(x));r=_mm_add_ps(r,_mm_movehl_ps(r,r));r=_mm_add_ss(r,_mm_movehdup_ps(r));return _mm_cvtss_f32(r);}
static inline __m256i get_scale_shuffle_k4(int i){static const uint8_t k[256]={0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};return _mm256_loadu_si256((const __m256i*)k+i);}
static const uint8_t k_mask1[32]={0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3};
static const uint8_t k_mask2[32]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
static float dot_gather(int n, const block_iq2_s *x, const block_q8_K *y){
    const int nb=n/QK_K; const __m128i m4=_mm_set1_epi8(0xf), m1=_mm_set1_epi8(1);
    const __m256i mask1=_mm256_loadu_si256((const __m256i*)k_mask1), mask2=_mm256_loadu_si256((const __m256i*)k_mask2);
    const __m256i hshift=_mm256_setr_epi32(0,2,4,6,8,10,12,14), three=_mm256_set1_epi32(3);
    __m256 accumf=_mm256_setzero_ps(); uint64_t aux64;
    for(int i=0;i<nb;++i){
        const float d=_cvtsh_ss(x[i].d)*y[i].d;
        const uint8_t *qs=x[i].qs, *qh=x[i].qh; const uint16_t *signs=(const uint16_t*)(x[i].qs+QK_K/8); const int8_t *q8=y[i].qs;
        memcpy(&aux64,x[i].scales,8);
        const __m128i scales8=_mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64>>4,aux64),m4),1),m1);
        const __m256i scales16=_mm256_cvtepi8_epi16(scales8);
        __m256i sumi1=_mm256_setzero_si256(), sumi2=_mm256_setzero_si256();
        for(int ib32=0;ib32<QK_K/32;ib32+=2){
            const __m256i q8_1=_mm256_loadu_si256((const __m256i*)q8); q8+=32;
            const __m256i q8_2=_mm256_loadu_si256((const __m256i*)q8); q8+=32;
            GGML_ALIGNED_TMP uint64_t g[8];
            g[0]=iq2s_grid[qs[0]|((qh[ib32+0]<<8)&0x300)]; g[1]=iq2s_grid[qs[1]|((qh[ib32+0]<<6)&0x300)];
            g[2]=iq2s_grid[qs[2]|((qh[ib32+0]<<4)&0x300)]; g[3]=iq2s_grid[qs[3]|((qh[ib32+0]<<2)&0x300)];
            g[4]=iq2s_grid[qs[4]|((qh[ib32+1]<<8)&0x300)]; g[5]=iq2s_grid[qs[5]|((qh[ib32+1]<<6)&0x300)];
            g[6]=iq2s_grid[qs[6]|((qh[ib32+1]<<4)&0x300)]; g[7]=iq2s_grid[qs[7]|((qh[ib32+1]<<2)&0x300)];
            __asm__ volatile("" ::: "memory");   /* keep the stores + vector loads (no vpinsrq on port 5) */
            const __m256i q2_1=_mm256_load_si256((const __m256i*)g), q2_2=_mm256_load_si256((const __m256i*)(g+4));
            qs+=8;
            __m256i a=_mm256_set1_epi32(signs[0]|((uint32_t)signs[1]<<16)); a=_mm256_and_si256(_mm256_shuffle_epi8(a,mask1),mask2);
            const __m256i s2_1=_mm256_cmpeq_epi8(a,mask2); const __m256i q8s_1=_mm256_sub_epi8(_mm256_xor_si256(s2_1,q8_1),s2_1);
            a=_mm256_set1_epi32(signs[2]|((uint32_t)signs[3]<<16)); a=_mm256_and_si256(_mm256_shuffle_epi8(a,mask1),mask2);
            const __m256i s2_2=_mm256_cmpeq_epi8(a,mask2); const __m256i q8s_2=_mm256_sub_epi8(_mm256_xor_si256(s2_2,q8_2),s2_2);
            signs+=4;
            const __m256i dot1=_mm256_maddubs_epi16(q2_1,q8s_1), dot2=_mm256_maddubs_epi16(q2_2,q8s_2);
            sumi1=_mm256_add_epi32(sumi1,_mm256_madd_epi16(dot1,_mm256_shuffle_epi8(scales16,get_scale_shuffle_k4(ib32+0))));
            sumi2=_mm256_add_epi32(sumi2,_mm256_madd_epi16(dot2,_mm256_shuffle_epi8(scales16,get_scale_shuffle_k4(ib32+1))));
        }
        accumf=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(_mm256_add_epi32(sumi1,sumi2)),accumf);
    }
    return 0.125f*hsum_float_8(accumf);
}
int main(){
    ggml_cpu_init();
    const int k=2048, rows=8*1024; float *x=malloc(k*4); for(int i=0;i<k;i++) x[i]=sinf(i*0.37f);
    float *w=malloc((size_t)k*256*4); for(size_t i=0;i<(size_t)k*256;i++) w[i]=cosf(i*0.011f)*0.02f+0.01f*sinf(i*1.7f);
    const struct ggml_type_traits_cpu *tc=ggml_get_type_traits_cpu(GGML_TYPE_IQ2_S); size_t rs=ggml_row_size(GGML_TYPE_IQ2_S,k);
    char *wq=malloc(rs*rows); for(int r=0;r<rows;r+=256) ggml_quantize_chunk(GGML_TYPE_IQ2_S,w,wq+r*rs,0,256,k,NULL);
    char *xq=malloc(ggml_row_size(GGML_TYPE_Q8_K,k)); ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,xq,k);
    float *r0=malloc(rows*4), *r1=malloc(rows*4); double b0=1e9,b1=1e9;
    for(int rep=0;rep<7;rep++){
        double t0=now(); for(int r=0;r<rows;r++) tc->vec_dot(k,r0+r,0,wq+r*rs,0,xq,0,1); double t1=now();
        for(int r=0;r<rows;r++) r1[r]=dot_gather(k,(const block_iq2_s*)(wq+r*rs),(const block_q8_K*)xq); double t2=now();
        if(t1-t0<b0)b0=t1-t0; if(t2-t1<b1)b1=t2-t1;
    }
    int diff=0; for(int r=0;r<rows;r++) if(r0[r]!=r1[r]) diff++;
    printf("ggml  %.3f ms  %.2f GB/s\ngather %.3f ms  %.2f GB/s  (%.2fx), rows differing: %d of %d\n", b0*1e3, rs*(double)rows/b0/1e9, b1*1e3, rs*(double)rows/b1/1e9, b0/b1, diff, rows);
}
