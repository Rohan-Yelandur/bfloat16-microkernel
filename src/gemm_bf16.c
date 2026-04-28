#include "include.h"

// Local scalar bf16<->fp32 conversions for the Ctmp packing loops.
// Keeping these in this translation unit avoids function call overhead in the
// O(m*nc) convert-in / convert-out phases without touching shared headers.
static inline float bf16_to_f32_local(__bfloat16 val)
{
    uint32_t bits = ((uint32_t)(*(uint16_t *)&val)) << 16;
    return *(float *)&bits;
}

static inline __bfloat16 f32_to_bf16_local(float val)
{
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));

    if ((bits & 0x7fffffff) > 0x7f800000) // NaN
    {
        uint16_t res = 0x7fff;
        return *(__bfloat16 *)&res;
    }

    bits += ((bits >> 16) & 1) + 0x7fff; // round-to-nearest-even
    uint16_t res = (uint16_t)(bits >> 16);
    return *(__bfloat16 *)&res;
}

void microkernel_bf16(int k, __bfloat16 *A, __bfloat16 *B, float *C, int rsC, int csC)
{
    // Computes a MRxNR (16x4) tile: C[0:MR,0:NR] += A[0:MR,0:k] * B[0:k,0:NR].
    // Assumes A and B are in packed micro-panels:
    // - A is laid out as k contiguous blocks of MR bf16s (row-major within the micro-panel)
    // - B is laid out as k contiguous blocks of NR bf16s
    // C is fp32 and column-strided by csC (with rsC ignored in the fast path).
    __m256 gamma0[NR], gamma1[NR];
    for (int j = 0; j < NR; j++)
    {
        // Accumulators for column j: rows 0..7 in gamma0, rows 8..15 in gamma1.
        gamma0[j] = _mm256_loadu_ps(&C[j * csC + 0]);
        gamma1[j] = _mm256_loadu_ps(&C[j * csC + 8]);
    }

    int p = 0;
    while (p + 1 < k)
    {
        // Unroll the k loop by 2 for better throughput.
        __m128i a00 = _mm_loadu_si128((__m128i *)&A[(p + 0) * MR + 0]);
        __m128i a01 = _mm_loadu_si128((__m128i *)&A[(p + 0) * MR + 8]);
        // bf16->fp32: widen u16->u32, then shift left by 16 to form fp32 bit patterns.
        __m256 alpha0_0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a00), 16));
        __m256 alpha1_0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a01), 16));

        __m128i a10 = _mm_loadu_si128((__m128i *)&A[(p + 1) * MR + 0]);
        __m128i a11 = _mm_loadu_si128((__m128i *)&A[(p + 1) * MR + 8]);
        __m256 alpha0_1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a10), 16));
        __m256 alpha1_1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a11), 16));

        for (int j = 0; j < NR; j++)
        {
            // Load 1 bf16 from each B column and broadcast to all lanes.
            uint32_t bj0 = ((uint32_t)(*(uint16_t *)&B[(p + 0) * NR + j])) << 16;
            uint32_t bj1 = ((uint32_t)(*(uint16_t *)&B[(p + 1) * NR + j])) << 16;
            __m256 b0 = _mm256_broadcast_ss((float *)&bj0);
            __m256 b1 = _mm256_broadcast_ss((float *)&bj1);

            // FMA update: Ccol_j += Arowblock * Bscalar for each unrolled k step.
            gamma0[j] = _mm256_fmadd_ps(alpha0_0, b0, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_0, b0, gamma1[j]);
            gamma0[j] = _mm256_fmadd_ps(alpha0_1, b1, gamma0[j]);
            gamma1[j] = _mm256_fmadd_ps(alpha1_1, b1, gamma1[j]);
        }
        p += 2;
    }

    // if k is odd
    while (p < k)
    {
        __m128i a0 = _mm_loadu_si128((__m128i *)&A[p * MR + 0]);
        __m128i a1 = _mm_loadu_si128((__m128i *)&A[p * MR + 8]);
        __m256 alpha0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a0), 16));
        __m256 alpha1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a1), 16));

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
        // Store the accumulated fp32 tile back to C.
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

    __bfloat16 *Apacked = NULL;
    __bfloat16 *Bpacked = NULL;
    int errA = posix_memalign((void **)&Apacked, 32, (size_t)MC_pad * KC * sizeof(__bfloat16));
    int errB = posix_memalign((void **)&Bpacked, 32, (size_t)KC * NC_pad * sizeof(__bfloat16));
    if (errA != 0 || errB != 0)
    {
        if (errA == 0) free(Apacked);
        if (errB == 0) free(Bpacked);
        fprintf(stderr, "gemm_bf16: packing buffer allocation failed\n");
        return;
    }

    for (int jc = 0; jc < n; jc += NC)
    {
        int nc = (n - jc < NC ? n - jc : NC);
        float *Ctmp = (float *)malloc(m * nc * sizeof(float));
        for (int j = 0; j < nc; j++)
        {
            for (int i = 0; i < m; i++)
            {
                Ctmp[i + j * m] = bf16_to_f32_local(C[i * rsC + (jc + j) * csC]);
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
                C[i * rsC + (jc + j) * csC] = f32_to_bf16_local(Ctmp[i + j * m]);
            }
        }

        free(Ctmp);
    }

    free(Apacked);
    free(Bpacked);
}
