#include "include.h"

__m256 bf16_x8_to_f32(__m128i raw16)
{
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
}

float bf16_to_f32(__bfloat16 val)
{
    uint32_t bits = ((uint32_t)(*(uint16_t *)&val)) << 16;
    return *(float *)&bits;
}

__bfloat16 f32_to_bf16(float val)
{
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));

    // Edge case: if val is NaN, return a quiet NaN
    if ((bits & 0x7fffffff) > 0x7f800000)
    {
        uint16_t conv = 0x7fff;
        return *(__bfloat16 *)&conv;
    }

    // Round to nearest-even before truncating the lower 16 bits
    bits += ((bits >> 16) & 1) + 0x7fff;

    uint16_t conv = (uint16_t)(bits >> 16);
    return *(__bfloat16 *)&conv;
}

void rand_bf16( int m, int n, __bfloat16 *M, int rs, int cs )
{
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            M[i * rs + j * cs] = f32_to_bf16( (float)rand() / RAND_MAX );
        }
    }
}

double bf16_maxabsdiff( int m, int n,
                        __bfloat16 *A, int rsA, int csA,
                        __bfloat16 *B, int rsB, int csB )
{
    double maxdiff = 0.0;
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            double a = (double)bf16_to_f32( A[i * rsA + j * csA] );
            double b = (double)bf16_to_f32( B[i * rsB + j * csB] );
            double d = fabs( a - b );
            if ( d > maxdiff )
            {
                maxdiff = d;
            }
        }
    }
    return maxdiff;
}

int get_args( int argc, char **argv, int *test_num, int *nrepeats, int *first,
              int *last, int *inc )
{
    if ( argc != 6 )
    {
        fprintf( stderr, "Usage: %s <test_num> <nrepeats> <first> <last> <inc>\n", argv[0] );
        return 1;
    }

    *test_num = atoi( argv[1] );
    *nrepeats  = atoi( argv[2] );
    *first     = atoi( argv[3] );
    *last      = atoi( argv[4] );
    *inc       = atoi( argv[5] );

    if ( *nrepeats <= 0 || *first <= 0 || *inc <= 0 || *last < *first || *test_num < 0 || *test_num > 4 )
    {
        fprintf( stderr, "Invalid arguments.\n" );
        fprintf( stderr, "Usage: %s <test_num (0=all,1..4)> <nrepeats> <first> <last> <inc>\n", argv[0] );
        return 1;
    }

    printf( "%% test_num = %d\n", *test_num );
    printf( "%% nrepeats = %d\n", *nrepeats );
    printf( "%% first = %d\n", *first );
    printf( "%% last = %d\n", *last );
    printf( "%% inc = %d\n", *inc );
    return 0;
}

void rand_fp32( int m, int n, float *M, int rs, int cs )
{
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            M[i * rs + j * cs] = (float)rand() / RAND_MAX;
        }
    }
}

void ref_gemm_fp32( int m, int n, int k,
                    float *A, int rsA, int csA,
                    float *B, int rsB, int csB,
                    float *C, int rsC, int csC )
{
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            float sum = C[i * rsC + j * csC];
            for ( int p = 0; p < k; p++ )
            {
                float a_val = A[i * rsA + p * csA];
                float b_val = B[p * rsB + j * csB];
                sum += a_val * b_val;
            }
            C[i * rsC + j * csC] = sum;
        }
    }
}

double fp32_maxabsdiff( int m, int n,
                        float *A, int rsA, int csA,
                        float *B, int rsB, int csB )
{
    double maxdiff = 0.0;
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            double d = fabs( (double)A[i * rsA + j * csA] -
                            (double)B[i * rsB + j * csB] );
            if ( d > maxdiff )
            {
                maxdiff = d;
            }
        }
    }
    return maxdiff;
}
