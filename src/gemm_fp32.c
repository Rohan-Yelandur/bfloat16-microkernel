#include "include.h"

void microkernel_fp32(int kc, float *A, float *B, float *C, int rsC, int csC)
{
    (void)rsC;

    // 16x4 microkernel (fma, same inner style as bf16 path)
    __m256 gamma0[NR], gamma1[NR];
    for (int j = 0; j < NR; j++)
    {
        gamma0[j] = _mm256_loadu_ps(&C[j * csC + 0]);
        gamma1[j] = _mm256_loadu_ps(&C[j * csC + 8]);
    }

    int p = 0;
    while (p + 1 < kc)
    {
        // Unroll p loop by 2
        __m256 alpha0_0 = _mm256_loadu_ps(&A[(p + 0) * MR + 0]);
        __m256 alpha1_0 = _mm256_loadu_ps(&A[(p + 0) * MR + 8]);
        __m256 alpha0_1 = _mm256_loadu_ps(&A[(p + 1) * MR + 0]);
        __m256 alpha1_1 = _mm256_loadu_ps(&A[(p + 1) * MR + 8]);

        for (int j = 0; j < NR; j++)
        {
            __m256 b0 = _mm256_broadcast_ss(&B[(p + 0) * NR + j]);
            __m256 b1 = _mm256_broadcast_ss(&B[(p + 1) * NR + j]);
            gamma0[j] = _mm256_fmadd_ps(alpha0_0, b0, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_0, b0, gamma1[j]);
            gamma0[j] = _mm256_fmadd_ps(alpha0_1, b1, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_1, b1, gamma1[j]);
        }
        p += 2;
    }

    // if k is odd
    while (p < kc)
    {
        __m256 alpha0 = _mm256_loadu_ps(&A[p * MR + 0]);
        __m256 alpha1 = _mm256_loadu_ps(&A[p * MR + 8]);
        for (int j = 0; j < NR; j++)
        {
            __m256 bvec = _mm256_broadcast_ss(&B[p * NR + j]);
            gamma0[j] = _mm256_fmadd_ps(alpha0, bvec, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1, bvec, gamma1[j]);
        }
        p++;
    }

    for (int j = 0; j < NR; j++)
    {
        _mm256_storeu_ps(&C[j * csC + 0], gamma0[j]);
        _mm256_storeu_ps(&C[j * csC + 8], gamma1[j]);
    }
}

void gemm_fp32(int m, int n, int k,
               float *A, int rsA, int csA,
               float *B, int rsB, int csB,
               float *C, int rsC, int csC)
{
    int MC_pad = ((MC + MR - 1) / MR) * MR;
    int NC_pad = ((NC + NR - 1) / NR) * NR;

    float *Apacked = NULL;
    float *Bpacked = NULL;
    int errA = posix_memalign((void **)&Apacked, 32, (size_t)MC_pad * KC * sizeof(float));
    int errB = posix_memalign((void **)&Bpacked, 32, (size_t)KC * NC_pad * sizeof(float));
    if (errA != 0 || errB != 0)
    {
        if (errA == 0) free(Apacked);
        if (errB == 0) free(Bpacked);
        fprintf(stderr, "gemm_fp32: packing buffer allocation failed\n");
        return;
    }


    for (int jc = 0; jc < n; jc += NC)
    {
        int nc = (n - jc < NC ? n - jc : NC);

        for (int pc = 0; pc < k; pc += KC)
        {
            int kc = (k - pc < KC ? k - pc : KC);

            // pack B
            int Bindex = 0;
            for (int jr = 0; jr < nc; jr += NR)
            {
                int nr = (nc - jr < NR ? nc - jr : NR);

                for (int p = 0; p < kc; p++)
                {
                    for (int j = 0; j < NR; j++)
                    {
                        if (j < nr)
                            Bpacked[Bindex] = B[(pc + p) * rsB + (jc + jr + j) * csB];
                        else
                            Bpacked[Bindex] = 0.0f;
                        Bindex++;
                    }
                }
            }

            for (int ic = 0; ic < m; ic += MC)
            {
                int mc = (m - ic < MC ? m - ic : MC);

                // pack A
                int Aindex = 0;
                for (int ir = 0; ir < mc; ir += MR)
                {
                    int mr = (mc - ir < MR ? mc - ir : MR);

                    for (int p = 0; p < kc; p++)
                    {
                        for (int i = 0; i < MR; i++)
                        {
                            if (i < mr)
                                Apacked[Aindex] = A[(ic + ir + i) * rsA + (pc + p) * csA];
                            else
                                Apacked[Aindex] = 0.0f;
                            Aindex++;
                        }
                    }
                }

                for (int jr = 0; jr < nc; jr += NR)
                {
                    int nr = (nc - jr < NR ? nc - jr : NR);

                    for (int ir = 0; ir < mc; ir += MR)
                    {
                        int mr = (mc - ir < MR ? mc - ir : MR);

                        float *Akernel = &Apacked[(ir / MR) * kc * MR];
                        float *Bkernel = &Bpacked[(jr / NR) * kc * NR];
                        float *Cpanel  = &C[(ic + ir) * rsC + (jc + jr) * csC];

                        if (mr == MR && nr == NR)
                        {
                            microkernel_fp32(kc, Akernel, Bkernel, Cpanel, rsC, csC);
                        }
                        else
                        {
                            float Ctile[MR * NR];
                            for (int jj = 0; jj < NR; jj++)
                            {
                                for (int ii = 0; ii < MR; ii++)
                                {
                                    Ctile[ii + jj * MR] = 0.0f;
                                }
                            }

                            for (int jj = 0; jj < nr; jj++)
                            {
                                for (int ii = 0; ii < mr; ii++)
                                {
                                    Ctile[ii + jj * MR] = Cpanel[ii * rsC + jj * csC];
                                }
                            }

                            microkernel_fp32(kc, Akernel, Bkernel, Ctile, 1, MR);

                            for (int jj = 0; jj < nr; jj++)
                            {
                                for (int ii = 0; ii < mr; ii++)
                                {
                                    Cpanel[ii * rsC + jj * csC] = Ctile[ii + jj * MR];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    free(Apacked);
    free(Bpacked);
}
