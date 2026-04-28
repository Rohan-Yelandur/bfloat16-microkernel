#include "include.h"

void gemm_naive( int m, int n, int k,
               __bfloat16 *A, int rsA, int csA,
               __bfloat16 *B, int rsB, int csB,
               __bfloat16 *C, int rsC, int csC )
{
    for ( int j = 0; j < n; j++ )
    {
        for ( int i = 0; i < m; i++ )
        {
            float sum = bf16_to_f32( C[i * rsC + j * csC] );
            for ( int p = 0; p < k; p++ )
            {
                float a_val = bf16_to_f32( A[i * rsA + p * csA] );
                float b_val = bf16_to_f32( B[p * rsB + j * csB] );
                sum += a_val * b_val;
            }
            C[i * rsC + j * csC] = f32_to_bf16( sum );
        }
    }
}