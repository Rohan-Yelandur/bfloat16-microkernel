#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <immintrin.h>
#include <math.h>
#include <limits.h>

#include "blis.h"

#define max(x, y) (((x) > (y)) ? (x) : (y))

int get_args( int argc, char **argv, int *test_num, int *nrepeats, int *first, int *last, int *inc );

int test_gemm( int test_num, int nrepeats, int first, int last, int inc );

void microkernel_bf16( int kc, __bfloat16 *A, __bfloat16 *B, __bfloat16 *C, int rsC, int csC );

void gemm_bf16( int m, int n, int k,
                __bfloat16 *A, int rsA, int csA,
                __bfloat16 *B, int rsB, int csB,
                __bfloat16 *C, int rsC, int csC );

void gemm_naive( int m, int n, int k,
                 __bfloat16 *A, int rsA, int csA,
                 __bfloat16 *B, int rsB, int csB,
                 __bfloat16 *C, int rsC, int csC );

float bf16_to_f32( __bfloat16 val );

__bfloat16 f32_to_bf16( float val );

__m256 bf16_x8_to_f32( __m128i raw16 );

void rand_bf16( int m, int n, __bfloat16 *M, int rs, int cs );

double bf16_maxabsdiff( int m, int n,
                        __bfloat16 *A, int rsA, int csA,
                        __bfloat16 *B, int rsB, int csB );

void microkernel_fp32( int kc, float *A, float *B, float *C, int rsC, int csC );

void gemm_fp32( int m, int n, int k,
                float *A, int rsA, int csA,
                float *B, int rsB, int csB,
                float *C, int rsC, int csC );

void rand_fp32( int m, int n, float *M, int rs, int cs );

void ref_gemm_fp32( int m, int n, int k,
                    float *A, int rsA, int csA,
                    float *B, int rsB, int csB,
                    float *C, int rsC, int csC );

double fp32_maxabsdiff( int m, int n,
                        float *A, int rsA, int csA,
                        float *B, int rsB, int csB );

#ifndef MC
#define MC 224
#endif
#ifndef NC
#define NC 2304
#endif
#ifndef KC
#define KC 192
#endif
#define MR 16
#define NR 4
