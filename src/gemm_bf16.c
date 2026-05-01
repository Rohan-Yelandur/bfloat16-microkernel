#include "include.h"

static inline __m256 vectorized_bf16_to_fp32(__m128i bf16_bits)
{
    __m256i fp32_bits = _mm256_cvtepu16_epi32(bf16_bits);
    fp32_bits = _mm256_slli_epi32(fp32_bits, 16);
    return _mm256_castsi256_ps(fp32_bits);
}

void microkernel_bf16(int k, __bfloat16 *A, __bfloat16 *B, float *C, int rsC, int csC)
{
    __m256 gamma0[NR], gamma1[NR];
    for (int j = 0; j < NR; j++)
    {
        gamma0[j] = _mm256_loadu_ps(&C[j * csC + 0]);
        gamma1[j] = _mm256_loadu_ps(&C[j * csC + 8]);
    }

    int p = 0;
    while (p + 1 < k)
    {
        // Unroll the p loop by 2
        __m128i a00 = _mm_loadu_si128((__m128i *)&A[(p + 0) * MR + 0]);
        __m128i a01 = _mm_loadu_si128((__m128i *)&A[(p + 0) * MR + 8]);
        __m256 alpha0_0 = vectorized_bf16_to_fp32(a00);
        __m256 alpha1_0 = vectorized_bf16_to_fp32(a01);

        __m128i a10 = _mm_loadu_si128((__m128i *)&A[(p + 1) * MR + 0]);
        __m128i a11 = _mm_loadu_si128((__m128i *)&A[(p + 1) * MR + 8]);
        __m256 alpha0_1 = vectorized_bf16_to_fp32(a10);
        __m256 alpha1_1 = vectorized_bf16_to_fp32(a11);

        for (int j = 0; j < NR; j++)
        {
            uint32_t bj0 = ((uint32_t)(*(uint16_t *)&B[(p + 0) * NR + j])) << 16;
            uint32_t bj1 = ((uint32_t)(*(uint16_t *)&B[(p + 1) * NR + j])) << 16;
            __m256 b0 = _mm256_broadcast_ss((float *)&bj0);
            __m256 b1 = _mm256_broadcast_ss((float *)&bj1);

            gamma0[j] = _mm256_fmadd_ps(alpha0_0, b0, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_0, b0, gamma1[j]);
            gamma0[j] = _mm256_fmadd_ps(alpha0_1, b1, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_1, b1, gamma1[j]);
        }
        p += 2;
    }

    // if p is odd
    while (p < k)
    {
        __m128i a0 = _mm_loadu_si128((__m128i *)&A[p * MR + 0]);
        __m128i a1 = _mm_loadu_si128((__m128i *)&A[p * MR + 8]);
        __m256 alpha0 = vectorized_bf16_to_fp32(a0);
        __m256 alpha1 = vectorized_bf16_to_fp32(a1);

        for (int j = 0; j < NR; j++)
        {
            uint32_t bj = ((uint32_t)(*(uint16_t *)&B[p * NR + j])) << 16;
            __m256 bvec = _mm256_broadcast_ss((float *)&bj);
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

void gemm_bf16(int m, int n, int k,
               __bfloat16 *A, int rsA, int csA,
               __bfloat16 *B, int rsB, int csB,
               __bfloat16 *C, int rsC, int csC)
{
    int MC_pad = ((MC + MR - 1) / MR) * MR;
    int NC_pad = ((NC + NR - 1) / NR) * NR;

    __bfloat16 *Apacked = (__bfloat16 *)malloc(MC_pad * KC * sizeof(__bfloat16));
    __bfloat16 *Bpacked = (__bfloat16 *)malloc(KC * NC_pad * sizeof(__bfloat16));
    float *Ctmp = (float *)malloc(m * NC * sizeof(float));

    for (int jc = 0; jc < n; jc += NC)
    {
        int nc = (n - jc < NC ? n - jc : NC);
        for (int j = 0; j < nc; j++)
        {
            for (int i = 0; i < m; i++)
            {
                Ctmp[i + j * m] = bf16_to_f32(C[i * rsC + (jc + j) * csC]);
            }
        }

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
                            Bpacked[Bindex] = (__bfloat16)0;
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
                                Apacked[Aindex] = (__bfloat16)0;
                            Aindex++;
                        }
                    }
                }

                #pragma omp parallel for
                for (int jr = 0; jr < nc; jr += NR)
                {
                    int nr = (nc - jr < NR ? nc - jr : NR);

                    for (int ir = 0; ir < mc; ir += MR)
                    {
                        int mr = (mc - ir < MR ? mc - ir : MR);

                        __bfloat16 *Akernel = &Apacked[(ir / MR) * kc * MR];
                        __bfloat16 *Bkernel = &Bpacked[(jr / NR) * kc * NR];
                        float *Cpanel = &Ctmp[(ic + ir) + jr * m];

                        if (mr == MR && nr == NR)
                        {
                            microkernel_bf16(kc, Akernel, Bkernel, Cpanel, 1, m);
                        }
                        else
                        {
                            float Ctile[MR * NR];
                            int ii, jj;
                            for (jj = 0; jj < NR; jj++)
                            {
                                for (ii = 0; ii < MR; ii++)
                                {
                                    Ctile[ii + jj * MR] = 0.0f;
                                }
                            }

                            for (jj = 0; jj < nr; jj++)
                            {
                                for (ii = 0; ii < mr; ii++)
                                {
                                    Ctile[ii + jj * MR] = Cpanel[ii + jj * m];
                                }
                            }

                            microkernel_bf16(kc, Akernel, Bkernel, Ctile, 1, MR);

                            for (jj = 0; jj < nr; jj++)
                            {
                                for (ii = 0; ii < mr; ii++)
                                {
                                    Cpanel[ii + jj * m] = Ctile[ii + jj * MR];
                                }
                            }
                        }
                    }
                }
            }
        }

        for (int j = 0; j < nc; j++)
        {
            for (int i = 0; i < m; i++)
            {
                C[i * rsC + (jc + j) * csC] = f32_to_bf16(Ctmp[i + j * m]);
            }
        }

    }

    free(Ctmp);
    free(Apacked);
    free(Bpacked);
}
