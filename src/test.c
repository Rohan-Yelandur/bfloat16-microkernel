#include "include.h"

int main( int argc, char *argv[] )
{
    int test_num, first, last, inc, nrepeats;

    int err = get_args( argc, argv, &test_num, &nrepeats, &first, &last, &inc );
    if ( err != 0 ) return 1;

    return test_gemm( test_num, nrepeats, first, last, inc );
}

int test_gemm( int test_num, int nrepeats, int first, int last, int inc )
{
    int size, irep;
    int m, n, k;
    int csA, csB, csC;
    int rsA, rsB, rsC;

    switch ( test_num )
    {
        case 1:
        {
            __bfloat16 *A_bf16, *B_bf16, *C_bf16, *Cref_bf16, *Cold_bf16;

            double t_ref_bf16, t_bf16;
            double t_start;
            double gflops_ref_bf16, gflops_bf16;
            double diff_bf16;

            printf( "%% --------- BF16 microkernel vs BF16 naive ---------\n" );
            printf( "%% columns:             [     m     k     n   bf16_naive     bf16_opt            diff ]\n" );

            for ( size = last; size >= first; size -= inc )
            {
                t_ref_bf16 = DBL_MAX;
                t_bf16     = DBL_MAX;

                m = n = k = size;
                csA = m; csB = k; csC = m;
                rsA = rsB = rsC = 1;

                A_bf16    = ( __bfloat16 * ) malloc( csA * k * sizeof( __bfloat16 ) );
                B_bf16    = ( __bfloat16 * ) malloc( csB * n * sizeof( __bfloat16 ) );
                C_bf16    = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );
                Cold_bf16 = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );
                Cref_bf16 = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );

                if ( !A_bf16 || !B_bf16 || !C_bf16 || !Cold_bf16 || !Cref_bf16 )
                {
                    fprintf( stderr, "Allocation failed for size %d\n", size );
                    free( A_bf16 ); free( B_bf16 ); free( C_bf16 );
                    free( Cold_bf16 ); free( Cref_bf16 );
                    return 1;
                }

                srand( 42 );
                rand_bf16( m, k, A_bf16, rsA, csA );
                rand_bf16( k, n, B_bf16, rsB, csB );
                rand_bf16( m, n, Cold_bf16, rsC, csC );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( Cref_bf16, Cold_bf16, csC * n * sizeof( __bfloat16 ) );
                    t_start = bli_clock();
                    gemm_naive( m, n, k,
                                A_bf16, rsA, csA,
                                B_bf16, rsB, csB,
                                Cref_bf16, rsC, csC );
                    t_ref_bf16 = bli_clock_min_diff( t_ref_bf16, t_start );
                }
                gflops_ref_bf16 = 2.0 * m * n * k / ( t_ref_bf16 * 1.0e9 );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( C_bf16, Cold_bf16, csC * n * sizeof( __bfloat16 ) );
                    t_start = bli_clock();
                    gemm_bf16( m, n, k,
                               A_bf16, rsA, csA,
                               B_bf16, rsB, csB,
                               C_bf16, rsC, csC );
                    t_bf16 = bli_clock_min_diff( t_bf16, t_start );
                }
                gflops_bf16 = 2.0 * m * n * k / ( t_bf16 * 1.0e9 );
                diff_bf16   = bf16_maxabsdiff( m, n, C_bf16, rsC, csC, Cref_bf16, rsC, csC );

                printf( "data_gemm" );
                printf( "(%4lu, 1:6) = [ %5lu %5lu %5lu %12.2f %12.2f %15.4e ];\n",
                        (unsigned long)( size - first ) / inc + 1,
                        (unsigned long)m, (unsigned long)k, (unsigned long)n,
                        gflops_ref_bf16, gflops_bf16, diff_bf16 );

                free( A_bf16 ); free( B_bf16 ); free( C_bf16 );
                free( Cold_bf16 ); free( Cref_bf16 );
            }
            break;
        }

        case 2:
        {
            __bfloat16 *A_bf16, *B_bf16, *C_bf16, *Cold_bf16;
            float *A_bf16_fp32, *B_bf16_fp32, *Cold_bf16_fp32, *C_fp32;

            double t_bf16, t_fp32;
            double t_start;
            double gflops_bf16, gflops_fp32;
            double diff_bf16_vs_goto;

            printf( "%% --------- BF16 microkernel vs Goto FP32 ---------\n" );
            printf( "%% columns:             [     m     k     n     bf16_opt    goto_fp32            diff ]\n" );

            for ( size = last; size >= first; size -= inc )
            {
                t_bf16 = DBL_MAX;
                t_fp32 = DBL_MAX;

                m = n = k = size;
                csA = m; csB = k; csC = m;
                rsA = rsB = rsC = 1;

                A_bf16    = ( __bfloat16 * ) malloc( csA * k * sizeof( __bfloat16 ) );
                B_bf16    = ( __bfloat16 * ) malloc( csB * n * sizeof( __bfloat16 ) );
                C_bf16    = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );
                Cold_bf16 = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );

                A_bf16_fp32    = ( float * ) malloc( csA * k * sizeof( float ) );
                B_bf16_fp32    = ( float * ) malloc( csB * n * sizeof( float ) );
                Cold_bf16_fp32 = ( float * ) malloc( csC * n * sizeof( float ) );
                C_fp32         = ( float * ) malloc( csC * n * sizeof( float ) );

                if ( !A_bf16 || !B_bf16 || !C_bf16 || !Cold_bf16 ||
                     !A_bf16_fp32 || !B_bf16_fp32 || !Cold_bf16_fp32 || !C_fp32 )
                {
                    fprintf( stderr, "Allocation failed for size %d\n", size );
                    free( A_bf16 ); free( B_bf16 ); free( C_bf16 ); free( Cold_bf16 );
                    free( A_bf16_fp32 ); free( B_bf16_fp32 );
                    free( Cold_bf16_fp32 ); free( C_fp32 );
                    return 1;
                }

                srand( 42 );
                rand_bf16( m, k, A_bf16, rsA, csA );
                rand_bf16( k, n, B_bf16, rsB, csB );
                rand_bf16( m, n, Cold_bf16, rsC, csC );

                for ( int j = 0; j < k; j++ )
                    for ( int i = 0; i < m; i++ )
                        A_bf16_fp32[i * rsA + j * csA] = bf16_to_f32( A_bf16[i * rsA + j * csA] );

                for ( int j = 0; j < n; j++ )
                    for ( int i = 0; i < k; i++ )
                        B_bf16_fp32[i * rsB + j * csB] = bf16_to_f32( B_bf16[i * rsB + j * csB] );

                for ( int j = 0; j < n; j++ )
                    for ( int i = 0; i < m; i++ )
                        Cold_bf16_fp32[i * rsC + j * csC] = bf16_to_f32( Cold_bf16[i * rsC + j * csC] );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( C_bf16, Cold_bf16, csC * n * sizeof( __bfloat16 ) );
                    t_start = bli_clock();
                    gemm_bf16( m, n, k,
                               A_bf16, rsA, csA,
                               B_bf16, rsB, csB,
                               C_bf16, rsC, csC );
                    t_bf16 = bli_clock_min_diff( t_bf16, t_start );
                }
                gflops_bf16 = 2.0 * m * n * k / ( t_bf16 * 1.0e9 );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( C_fp32, Cold_bf16_fp32, csC * n * sizeof( float ) );
                    t_start = bli_clock();
                    gemm_fp32( m, n, k,
                               A_bf16_fp32, rsA, csA,
                               B_bf16_fp32, rsB, csB,
                               C_fp32, rsC, csC );
                    t_fp32 = bli_clock_min_diff( t_fp32, t_start );
                }
                gflops_fp32 = 2.0 * m * n * k / ( t_fp32 * 1.0e9 );

                diff_bf16_vs_goto = 0.0;
                for ( int j = 0; j < n; j++ )
                {
                    for ( int i = 0; i < m; i++ )
                    {
                        double cb = (double)bf16_to_f32( C_bf16[i * rsC + j * csC] );
                        double cf = (double)C_fp32[i * rsC + j * csC];
                        double d  = fabs( cb - cf );
                        if ( d > diff_bf16_vs_goto )
                            diff_bf16_vs_goto = d;
                    }
                }

                printf( "data_gemm" );
                printf( "(%4lu, 1:6) = [ %5lu %5lu %5lu %12.2f %12.2f %15.4e ];\n",
                        (unsigned long)( size - first ) / inc + 1,
                        (unsigned long)m, (unsigned long)k, (unsigned long)n,
                        gflops_bf16, gflops_fp32, diff_bf16_vs_goto );

                free( A_bf16 ); free( B_bf16 ); free( C_bf16 ); free( Cold_bf16 );
                free( A_bf16_fp32 ); free( B_bf16_fp32 );
                free( Cold_bf16_fp32 ); free( C_fp32 );
            }
            break;
        }

        case 3:
        {
            __bfloat16 *A_bf16, *B_bf16, *C_bf16, *Cold_bf16;
            float *A_bf16_fp32, *B_bf16_fp32, *Cold_bf16_fp32, *Cref_bf16_fp32;

            double t_bf16, t_blis;
            double t_start;
            double gflops_bf16, gflops_blis;
            double diff_bf16_vs_fp32blis;

            float alpha_s = 1.0f;
            float beta_s  = 1.0f;

            printf( "%% --------- BF16 microkernel vs BLIS FP32 ---------\n" );
            printf( "%% columns:             [     m     k     n     bf16_opt    blis_fp32            diff ]\n" );

            for ( size = last; size >= first; size -= inc )
            {
                t_bf16 = DBL_MAX;
                t_blis = DBL_MAX;

                m = n = k = size;
                csA = m; csB = k; csC = m;
                rsA = rsB = rsC = 1;

                A_bf16    = ( __bfloat16 * ) malloc( csA * k * sizeof( __bfloat16 ) );
                B_bf16    = ( __bfloat16 * ) malloc( csB * n * sizeof( __bfloat16 ) );
                C_bf16    = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );
                Cold_bf16 = ( __bfloat16 * ) malloc( csC * n * sizeof( __bfloat16 ) );

                A_bf16_fp32    = ( float * ) malloc( csA * k * sizeof( float ) );
                B_bf16_fp32    = ( float * ) malloc( csB * n * sizeof( float ) );
                Cold_bf16_fp32 = ( float * ) malloc( csC * n * sizeof( float ) );
                Cref_bf16_fp32 = ( float * ) malloc( csC * n * sizeof( float ) );

                if ( !A_bf16 || !B_bf16 || !C_bf16 || !Cold_bf16 ||
                     !A_bf16_fp32 || !B_bf16_fp32 || !Cold_bf16_fp32 || !Cref_bf16_fp32 )
                {
                    fprintf( stderr, "Allocation failed for size %d\n", size );
                    free( A_bf16 ); free( B_bf16 ); free( C_bf16 ); free( Cold_bf16 );
                    free( A_bf16_fp32 ); free( B_bf16_fp32 );
                    free( Cold_bf16_fp32 ); free( Cref_bf16_fp32 );
                    return 1;
                }

                srand( 42 );
                rand_bf16( m, k, A_bf16, rsA, csA );
                rand_bf16( k, n, B_bf16, rsB, csB );
                rand_bf16( m, n, Cold_bf16, rsC, csC );

                for ( int j = 0; j < k; j++ )
                    for ( int i = 0; i < m; i++ )
                        A_bf16_fp32[i * rsA + j * csA] = bf16_to_f32( A_bf16[i * rsA + j * csA] );

                for ( int j = 0; j < n; j++ )
                    for ( int i = 0; i < k; i++ )
                        B_bf16_fp32[i * rsB + j * csB] = bf16_to_f32( B_bf16[i * rsB + j * csB] );

                for ( int j = 0; j < n; j++ )
                    for ( int i = 0; i < m; i++ )
                        Cold_bf16_fp32[i * rsC + j * csC] = bf16_to_f32( Cold_bf16[i * rsC + j * csC] );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( C_bf16, Cold_bf16, csC * n * sizeof( __bfloat16 ) );
                    t_start = bli_clock();
                    gemm_bf16( m, n, k,
                               A_bf16, rsA, csA,
                               B_bf16, rsB, csB,
                               C_bf16, rsC, csC );
                    t_bf16 = bli_clock_min_diff( t_bf16, t_start );
                }
                gflops_bf16 = 2.0 * m * n * k / ( t_bf16 * 1.0e9 );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( Cref_bf16_fp32, Cold_bf16_fp32, csC * n * sizeof( float ) );
                    t_start = bli_clock();
                    bli_sgemm( BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
                               m, n, k,
                               &alpha_s,
                               A_bf16_fp32, rsA, csA,
                               B_bf16_fp32, rsB, csB,
                               &beta_s,
                               Cref_bf16_fp32, rsC, csC );
                    t_blis = bli_clock_min_diff( t_blis, t_start );
                }
                gflops_blis = 2.0 * m * n * k / ( t_blis * 1.0e9 );

                diff_bf16_vs_fp32blis = 0.0;
                for ( int j = 0; j < n; j++ )
                {
                    for ( int i = 0; i < m; i++ )
                    {
                        double cb = (double)bf16_to_f32( C_bf16[i * rsC + j * csC] );
                        double cf = (double)Cref_bf16_fp32[i * rsC + j * csC];
                        double d  = fabs( cb - cf );
                        if ( d > diff_bf16_vs_fp32blis )
                            diff_bf16_vs_fp32blis = d;
                    }
                }

                printf( "data_gemm" );
                printf( "(%4lu, 1:6) = [ %5lu %5lu %5lu %12.2f %12.2f %15.4e ];\n",
                        (unsigned long)( size - first ) / inc + 1,
                        (unsigned long)m, (unsigned long)k, (unsigned long)n,
                        gflops_bf16, gflops_blis, diff_bf16_vs_fp32blis );

                free( A_bf16 ); free( B_bf16 ); free( C_bf16 ); free( Cold_bf16 );
                free( A_bf16_fp32 ); free( B_bf16_fp32 );
                free( Cold_bf16_fp32 ); free( Cref_bf16_fp32 );
            }
            break;
        }

        case 4:
        {
            float *A_fp32, *B_fp32, *C_fp32, *Cref_fp32, *Cold_fp32;

            double t_ref_fp32, t_fp32;
            double t_start;
            double gflops_ref_fp32, gflops_fp32;
            double diff_fp32;

            float alpha_s = 1.0f;
            float beta_s  = 1.0f;

            printf( "%% --------- Goto FP32 vs BLIS FP32 ---------\n" );
            printf( "%% columns:             [     m     k     n    blis_fp32    goto_fp32            diff ]\n" );

            for ( size = last; size >= first; size -= inc )
            {
                t_ref_fp32 = DBL_MAX;
                t_fp32     = DBL_MAX;

                m = n = k = size;
                csA = m; csB = k; csC = m;
                rsA = rsB = rsC = 1;

                A_fp32    = ( float * ) malloc( csA * k * sizeof( float ) );
                B_fp32    = ( float * ) malloc( csB * n * sizeof( float ) );
                C_fp32    = ( float * ) malloc( csC * n * sizeof( float ) );
                Cold_fp32 = ( float * ) malloc( csC * n * sizeof( float ) );
                Cref_fp32 = ( float * ) malloc( csC * n * sizeof( float ) );

                if ( !A_fp32 || !B_fp32 || !C_fp32 || !Cold_fp32 || !Cref_fp32 )
                {
                    fprintf( stderr, "Allocation failed for size %d\n", size );
                    free( A_fp32 ); free( B_fp32 ); free( C_fp32 );
                    free( Cold_fp32 ); free( Cref_fp32 );
                    return 1;
                }

                srand( 42 );
                rand_fp32( m, k, A_fp32, rsA, csA );
                rand_fp32( k, n, B_fp32, rsB, csB );
                rand_fp32( m, n, Cold_fp32, rsC, csC );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( Cref_fp32, Cold_fp32, csC * n * sizeof( float ) );
                    t_start = bli_clock();
                    bli_sgemm( BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
                               m, n, k,
                               &alpha_s,
                               A_fp32, rsA, csA,
                               B_fp32, rsB, csB,
                               &beta_s,
                               Cref_fp32, rsC, csC );
                    t_ref_fp32 = bli_clock_min_diff( t_ref_fp32, t_start );
                }
                gflops_ref_fp32 = 2.0 * m * n * k / ( t_ref_fp32 * 1.0e9 );

                for ( irep = 0; irep < nrepeats; irep++ )
                {
                    memcpy( C_fp32, Cold_fp32, csC * n * sizeof( float ) );
                    t_start = bli_clock();
                    gemm_fp32( m, n, k,
                               A_fp32, rsA, csA,
                               B_fp32, rsB, csB,
                               C_fp32, rsC, csC );
                    t_fp32 = bli_clock_min_diff( t_fp32, t_start );
                }
                gflops_fp32 = 2.0 * m * n * k / ( t_fp32 * 1.0e9 );
                diff_fp32   = fp32_maxabsdiff( m, n, C_fp32, rsC, csC, Cref_fp32, rsC, csC );

                printf( "data_gemm" );
                printf( "(%4lu, 1:6) = [ %5lu %5lu %5lu %12.2f %12.2f %15.4e ];\n",
                        (unsigned long)( size - first ) / inc + 1,
                        (unsigned long)m, (unsigned long)k, (unsigned long)n,
                        gflops_ref_fp32, gflops_fp32, diff_fp32 );

                free( A_fp32 ); free( B_fp32 ); free( C_fp32 );
                free( Cold_fp32 ); free( Cref_fp32 );
            }
            break;
        }

        default:
            fprintf( stderr, "Invalid test_num: %d\n", test_num );
            fprintf( stderr, "Valid tests:\n" );
            fprintf( stderr, "  1: bf16 microkernel vs bf16 naive\n" );
            fprintf( stderr, "  2: bf16 microkernel vs Goto fp32\n" );
            fprintf( stderr, "  3: bf16 microkernel vs Blis fp32\n" );
            fprintf( stderr, "  4: Goto fp32 vs Blis fp32\n" );
            return 1;
    }

    return 0;
}
