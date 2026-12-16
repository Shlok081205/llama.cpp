#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            GGML_F32_VEC ax;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            const __m128i codes = _mm_loadu_si128((const __m128i *) (x + offset));
            ax = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(codes), ggml_table_f32_f8_e4m3, sizeof(float));
#elif defined(__AVX2__) && !defined(__AVX512F__)
            const __m128i codes = _mm_loadl_epi64((const __m128i *) (x + offset));
            ax = _mm256_i32gather_ps(ggml_table_f32_f8_e4m3, _mm256_cvtepu8_epi32(codes), sizeof(float));
#else
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            ax = GGML_F32_VEC_LOAD(values);
#endif
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}

// =============================================================================================
// Mosaic types (MOSAIC_Q2_G64, MOSAIC_Q2_G128, MOSAIC_Q3_A128) against Q8_K activations.
// Layouts (must match src/quantization/mosaic_gguf.py):
//   Q2_G64/G128: fp16 d + consecutive 2-bit codes, byte j = elements 4j..4j+3 at shifts 0,2,4,6;
//                w = d * L[u], L[u] = -1.5104176 + 1.0576376*b0 + 1.9631976*b1  (u = b0 + 2*b1)
//   Q3_A128:     fp16 d, fp16 m + LSB-first 3-bit stream, 3 bytes = 8 codes; w = d*(c-4) + m
// Q8_K: one float d per 256 activations, int8 q, int16 sum per 16. Every Mosaic block (64 or 128
// weights) lies inside one Q8_K block, so a weight block is one integer sum and one float step:
//   Q2: dx*dy*(c0*sum(u*q) + cb*sum(b1*q)) - 1.5104176*dx*dy*sum(q),  cb = c1 - 2*c0
//       (exact: sum(b0*q) = sum(u*q) - 2*sum(b1*q))
//   Q3: d*dy*sum(c*q) + (m - 4d)*dy*sum(q)
// =============================================================================================
#define MOSAIC_C0 1.0576376f
#define MOSAIC_CB (1.9631976f - 2.0f * 1.0576376f)
#define MOSAIC_L0 1.5104176f

static inline int mosaic_qk(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_MOSAIC_Q2_G64:  return QK_MOSAIC_Q2_G64;
        case GGML_TYPE_MOSAIC_Q2_G128: return QK_MOSAIC_Q2_G128;
        case GGML_TYPE_MOSAIC_Q3_A128: return QK_MOSAIC_Q3_A128;
        default:                       return 0;
    }
}

static inline size_t mosaic_block_bytes(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_MOSAIC_Q2_G64:  return sizeof(block_mosaic_q2_g64);
        case GGML_TYPE_MOSAIC_Q2_G128: return sizeof(block_mosaic_q2_g128);
        case GGML_TYPE_MOSAIC_Q3_A128: return sizeof(block_mosaic_q3_a128);
        default:                       return 0;
    }
}

// sum of the int8 quants in [off, off + len) of one Q8_K block (off, len multiples of 16)
static inline int32_t mosaic_q8k_sum(const block_q8_K * GGML_RESTRICT y, int off, int len) {
    int32_t s = 0;
    for (int g = off / 16; g < (off + len) / 16; ++g) {
        s += y->bsums[g];
    }
    return s;
}

// Scalar reference (any n that is a multiple of QK_K).
static float mosaic_dot_scalar(enum ggml_type t, int n, const void * GGML_RESTRICT vx, const block_q8_K * GGML_RESTRICT y) {
    const int qk = mosaic_qk(t);
    const size_t bb = mosaic_block_bytes(t);
    float sum = 0.0f;
    for (int i = 0; i < n / qk; ++i) {
        const uint8_t * blk = (const uint8_t *) vx + (size_t) i * bb;
        const int g = i * qk, S = g / QK_K, off = g % QK_K;
        const int8_t * q = y[S].qs + off;
        const float dy = y[S].d;
        const int32_t iq = mosaic_q8k_sum(&y[S], off, qk);
        if (t == GGML_TYPE_MOSAIC_Q3_A128) {
            const block_mosaic_q3_a128 * b = (const block_mosaic_q3_a128 *) blk;
            const float d = GGML_CPU_FP16_TO_FP32(b->d), m = GGML_CPU_FP16_TO_FP32(b->m);
            int32_t ic = 0;
            for (int e = 0; e < qk; ++e) {
                const int bp = 3 * e;
                uint32_t v = b->qs[bp / 8];
                if (bp / 8 + 1 < (QK_MOSAIC_Q3_A128 * 3) / 8) v |= (uint32_t) b->qs[bp / 8 + 1] << 8;
                ic += (int32_t) ((v >> (bp % 8)) & 7u) * q[e];
            }
            sum += d * dy * (float) ic + (m - 4.0f * d) * dy * (float) iq;
        } else {
            ggml_fp16_t dh;
            memcpy(&dh, blk, sizeof(dh));
            const float dx = GGML_CPU_FP16_TO_FP32(dh);
            const uint8_t * qs = blk + sizeof(ggml_fp16_t);
            int32_t iu = 0, ib = 0;
            for (int e = 0; e < qk; ++e) {
                const int code = (qs[e / 4] >> (2 * (e % 4))) & 3;
                iu += code * q[e];
                ib += (code >> 1) * q[e];
            }
            sum += dx * dy * (MOSAIC_C0 * (float) iu + MOSAIC_CB * (float) ib - MOSAIC_L0 * (float) iq);
        }
    }
    return sum;
}

#if defined(__AVX2__)
#include <immintrin.h>

// u (unsigned bytes) . s (signed bytes), added to acc: 8 int32 lanes
static inline __m256i mosaic_dot_acc(__m256i acc, __m256i u, __m256i s) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, u, s);
#elif defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

static inline float mosaic_hsum_ps(__m256 v) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// codes of one 32-element Q2 sub-block (8 bytes) -> u and b1 as bytes, in element order
static inline void mosaic_q2_unpack32(const uint8_t * GGML_RESTRICT q, __m256i * u, __m256i * b1) {
    int64_t q64;
    memcpy(&q64, q, 8);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi64x(q64), _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7));
    const __m256i m0  = _mm256_set1_epi32(0x40100401);         // bytes 1, 4, 16, 64  (bit 0 of each code)
    const __m256i m1  = _mm256_set1_epi32((int) 0x80200802u);  // bytes 2, 8, 32, 128 (bit 1 of each code)
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i b0  = _mm256_min_epu8(_mm256_and_si256(v, m0), one);
    *b1 = _mm256_min_epu8(_mm256_and_si256(v, m1), one);
    *u  = _mm256_add_epi8(b0, _mm256_add_epi8(*b1, *b1));
}

// 12 bytes = 32 3-bit codes -> bytes in element order
static inline __m256i mosaic_q3_unpack32(const uint8_t * GGML_RESTRICT q) {
    int64_t lo;
    int32_t hi;
    memcpy(&lo, q, 8);
    memcpy(&hi, q + 8, 4);
    const __m128i v128 = _mm_insert_epi32(_mm_cvtsi64_si128(lo), hi, 2);
    // dword j holds 24-bit group j/2 (bytes 3g..3g+2); odd dwords use its upper 12 bits
    const __m256i g = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v128), _mm256_setr_epi8(
        0,1,2,-1, 0,1,2,-1, 3,4,5,-1,  3,4,5,-1,
        6,7,8,-1, 6,7,8,-1, 9,10,11,-1, 9,10,11,-1));
    const __m256i x = _mm256_srlv_epi32(g, _mm256_setr_epi32(0, 12, 0, 12, 0, 12, 0, 12));
    // 4 codes at bits 0,3,6,9 -> bytes 0..3
    return _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32(0x7)),
                        _mm256_and_si256(_mm256_slli_epi32(x, 5),  _mm256_set1_epi32(0x700))),
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(x, 10), _mm256_set1_epi32(0x70000)),
                        _mm256_and_si256(_mm256_slli_epi32(x, 15), _mm256_set1_epi32(0x7000000))));
}

static float mosaic_q2_dot_avx2(const uint8_t * GGML_RESTRICT blocks, size_t bb, int qk, int nb, const block_q8_K * GGML_RESTRICT y) {
    __m256 acc_u = _mm256_setzero_ps(), acc_b = _mm256_setzero_ps();
    float acc_s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = blocks + (size_t) i * bb;
        const int g = i * qk, S = g / QK_K, off = g % QK_K;
        ggml_fp16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        const float sc = GGML_CPU_FP16_TO_FP32(dh) * y[S].d;
        const uint8_t * qs = blk + sizeof(ggml_fp16_t);
        const int8_t * q = y[S].qs + off;
        __m256i iu = _mm256_setzero_si256(), ib = _mm256_setzero_si256();
        for (int k = 0; k < qk / 32; ++k) {
            __m256i u, b1;
            mosaic_q2_unpack32(qs + k * 8, &u, &b1);
            const __m256i Q = _mm256_loadu_si256((const __m256i *) (q + k * 32));
            iu = mosaic_dot_acc(iu, u, Q);
            ib = mosaic_dot_acc(ib, b1, Q);
        }
        const __m256 s8 = _mm256_set1_ps(sc);
        acc_u = _mm256_fmadd_ps(s8, _mm256_cvtepi32_ps(iu), acc_u);
        acc_b = _mm256_fmadd_ps(s8, _mm256_cvtepi32_ps(ib), acc_b);
        acc_s += sc * (float) mosaic_q8k_sum(&y[S], off, qk);
    }
    return MOSAIC_C0 * mosaic_hsum_ps(acc_u) + MOSAIC_CB * mosaic_hsum_ps(acc_b) - MOSAIC_L0 * acc_s;
}

static float mosaic_q3_dot_avx2(const block_mosaic_q3_a128 * GGML_RESTRICT x, int nb, const block_q8_K * GGML_RESTRICT y) {
    const int qk = QK_MOSAIC_Q3_A128;
    __m256 acc = _mm256_setzero_ps();
    float acc_s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const int g = i * qk, S = g / QK_K, off = g % QK_K;
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d), m = GGML_CPU_FP16_TO_FP32(x[i].m);
        const int8_t * q = y[S].qs + off;
        __m256i ic = _mm256_setzero_si256();
        for (int k = 0; k < qk / 32; ++k) {
            ic = mosaic_dot_acc(ic, mosaic_q3_unpack32(x[i].qs + k * 12), _mm256_loadu_si256((const __m256i *) (q + k * 32)));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y[S].d), _mm256_cvtepi32_ps(ic), acc);
        acc_s += (m - 4.0f * d) * y[S].d * (float) mosaic_q8k_sum(&y[S], off, qk);
    }
    return mosaic_hsum_ps(acc) + acc_s;
}
#endif // __AVX2__

static void mosaic_vec_dot(enum ggml_type t, int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_q8_K * y = (const block_q8_K *) vy;
#if defined(__AVX2__)
    if (t == GGML_TYPE_MOSAIC_Q3_A128) {
        *s = mosaic_q3_dot_avx2((const block_mosaic_q3_a128 *) vx, n / QK_MOSAIC_Q3_A128, y);
    } else {
        *s = mosaic_q2_dot_avx2((const uint8_t *) vx, mosaic_block_bytes(t), mosaic_qk(t), n / mosaic_qk(t), y);
    }
#else
    *s = mosaic_dot_scalar(t, n, vx, y);
#endif
}

void ggml_vec_dot_mosaic_q2_g64_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    mosaic_vec_dot(GGML_TYPE_MOSAIC_Q2_G64, n, s, vx, vy);
}

void ggml_vec_dot_mosaic_q2_g128_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    mosaic_vec_dot(GGML_TYPE_MOSAIC_Q2_G128, n, s, vx, vy);
}

void ggml_vec_dot_mosaic_q3_a128_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    mosaic_vec_dot(GGML_TYPE_MOSAIC_Q3_A128, n, s, vx, vy);
}

// Mosaic Q1_V128 (1.625 bpw vector codebook) against Q8_K: integer dot of the int8 grid with the int8 activations,
// one weight block (128) = half a Q8_K block. Block: fp16 d, then 32 6-bit indices packed 4 per 3 bytes, LSB first.
// All paths form the same exact int32 sum per block; only the float summation order differs.
static float mosaic_q1_dot_scalar(int nb, const block_mosaic_q1_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q1_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q1_V128) % QK_K;
        int32_t isum = 0;
        for (int t = 0; t < 8; ++t) {
            const uint8_t * p = x[i].qs + 3 * t;
            const uint32_t w = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
            for (int j = 0; j < 4; ++j) {
                const int8_t * g = mosaic_q1_v128_grid + 4 * ((w >> (6 * j)) & 0x3F);
                const int8_t * qq = q + 16 * t + 4 * j;
                isum += g[0] * qq[0] + g[1] * qq[1] + g[2] * qq[2] + g[3] * qq[3];
            }
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d * (float) isum;
    }
    return sumf * (1.0f / 32.0f);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// 16 indices (4 triples of bytes starting at byte b of v) -> 16 dwords, then an in-register 64-entry
// dword lookup: two 32-entry permutes picked by index bit 5. 16 dwords = 64 grid weights in order.
static inline __m512i mosaic_q1_lookup16(__m128i v, __m512i ctrl, __m512i T0, __m512i T1, __m512i T2, __m512i T3) {
    const __m512i g = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(v), ctrl);
    const __m512i idx = _mm512_and_si512(_mm512_srlv_epi32(g, _mm512_set4_epi32(18, 12, 6, 0)), _mm512_set1_epi32(0x3F));
    const __m512i lo = _mm512_permutex2var_epi32(T0, idx, T1);
    const __m512i hi = _mm512_permutex2var_epi32(T2, idx, T3);
    return _mm512_mask_blend_epi32(_mm512_test_epi32_mask(idx, _mm512_set1_epi32(32)), lo, hi);
}

// 64 int8 x 64 int8 -> 16 int32 lanes (exact; via int16)
static inline __m512i mosaic_q1_dot64(__m512i acc, __m512i w, const int8_t * GGML_RESTRICT q) {
    const __m512i q0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *) q));
    const __m512i q1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *) (q + 32)));
    const __m512i w0 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(w));
    const __m512i w1 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(w, 1));
    return _mm512_add_epi32(acc, _mm512_add_epi32(_mm512_madd_epi16(w0, q0), _mm512_madd_epi16(w1, q1)));
}

static float mosaic_q1_dot_avx512(int nb, const block_mosaic_q1_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    const __m512i T0 = _mm512_loadu_si512((const void *) (mosaic_q1_v128_grid +   0));
    const __m512i T1 = _mm512_loadu_si512((const void *) (mosaic_q1_v128_grid +  64));
    const __m512i T2 = _mm512_loadu_si512((const void *) (mosaic_q1_v128_grid + 128));
    const __m512i T3 = _mm512_loadu_si512((const void *) (mosaic_q1_v128_grid + 192));
    // 128-bit lane L takes triple L: bytes b+3L .. b+3L+2 into each of its 4 dwords
    // (_mm512_set_epi8 lists bytes from the highest down)
#define MQ1_L(b) -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0
    const __m512i c0 = _mm512_set_epi8(MQ1_L(9), MQ1_L(6), MQ1_L(3), MQ1_L(0));
    const __m512i c1 = _mm512_set_epi8(MQ1_L(13), MQ1_L(10), MQ1_L(7), MQ1_L(4));
#undef MQ1_L
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q1_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q1_V128) % QK_K;
        const __m128i v0 = _mm_loadu_si128((const __m128i *) x[i].qs);         // bytes 0..15
        const __m128i v1 = _mm_loadu_si128((const __m128i *) (x[i].qs + 8));   // bytes 8..23
        __m512i isum = mosaic_q1_dot64(_mm512_setzero_si512(), mosaic_q1_lookup16(v0, c0, T0, T1, T2, T3), q);
        isum = mosaic_q1_dot64(isum, mosaic_q1_lookup16(v1, c1, T0, T1, T2, T3), q + 64);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm512_cvtepi32_ps(isum), acc);
    }
    return _mm512_reduce_add_ps(acc) * (1.0f / 32.0f);
}
#elif defined(__AVX2__)
// 8 indices (48 bits of x) -> 8 grid dwords = 32 weights in order. Plain table loads: AVX2 gathers are slow
// on AMD and on Intel parts with the gather (Downfall) microcode fix.
static inline __m256i mosaic_q1_lookup8(uint64_t x) {
    const int32_t * G = (const int32_t *) mosaic_q1_v128_grid;
    return _mm256_setr_epi32(G[x & 63], G[(x >> 6) & 63], G[(x >> 12) & 63], G[(x >> 18) & 63],
                             G[(x >> 24) & 63], G[(x >> 30) & 63], G[(x >> 36) & 63], G[(x >> 42) & 63]);
}

static inline __m256i mosaic_q1_dot32(__m256i acc, __m256i w, const int8_t * GGML_RESTRICT q) {
    const __m256i Q = _mm256_loadu_si256((const __m256i *) q);
    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(Q)));
    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(Q, 1)));
    return _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
}

static float mosaic_q1_dot_avx2(int nb, const block_mosaic_q1_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q1_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q1_V128) % QK_K;
        uint64_t a, b, c;   // index bits 0..63, 64..127, 128..191
        memcpy(&a, x[i].qs, 8);
        memcpy(&b, x[i].qs + 8, 8);
        memcpy(&c, x[i].qs + 16, 8);
        __m256i isum = mosaic_q1_dot32(_mm256_setzero_si256(), mosaic_q1_lookup8(a), q);
        isum = mosaic_q1_dot32(isum, mosaic_q1_lookup8((a >> 48) | (b << 16)), q + 32);
        isum = mosaic_q1_dot32(isum, mosaic_q1_lookup8((b >> 32) | (c << 32)), q + 64);
        isum = mosaic_q1_dot32(isum, mosaic_q1_lookup8(c >> 16), q + 96);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm256_cvtepi32_ps(isum), acc);
    }
    return mosaic_hsum_ps(acc) * (1.0f / 32.0f);
}
#endif

void ggml_vec_dot_mosaic_q1_v128_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    assert(n % QK_K == 0);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_mosaic_q1_v128 * GGML_RESTRICT x = (const block_mosaic_q1_v128 *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_MOSAIC_Q1_V128;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    *s = mosaic_q1_dot_avx512(nb, x, y);
#elif defined(__AVX2__)
    *s = mosaic_q1_dot_avx2(nb, x, y);
#else
    *s = mosaic_q1_dot_scalar(nb, x, y);
#endif
}

float ggml_mosaic_dot_scalar_ref(enum ggml_type type, int n, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    if (type == GGML_TYPE_MOSAIC_Q1_V128) {
        return mosaic_q1_dot_scalar(n / QK_MOSAIC_Q1_V128, (const block_mosaic_q1_v128 *) vx, (const block_q8_K *) vy);
    }
    return mosaic_dot_scalar(type, n, vx, (const block_q8_K *) vy);
}

// ---------------------------------------------------------------------------------------------
// Batched matmul (prompt processing, speculative verification): decode a weight row once, then
// dot it with many Q8_K activation rows, four at a time. Same integer sums as the kernels above;
// only the float summation order differs. Decoded row layout (nb = n/qk), floats first:
//   Q2: dx[nb] | u[n] | b1[n]            Q3: d[nb] | off[nb] = m - 4d | c[n]
// Per activation row (ggml_mosaic_col_prep): ydy[nb] = dy of the Q8_K block holding weight block
// i, ysum[nb] = dy * sum(q) over weight block i.
// ---------------------------------------------------------------------------------------------
size_t ggml_mosaic_decoded_size(enum ggml_type type, int64_t n) {
    const int qk = mosaic_qk(type);
    if (qk == 0) {
        return 0;
    }
    const size_t nb = (size_t) (n / qk);
    return type == GGML_TYPE_MOSAIC_Q3_A128 ? 2 * nb * sizeof(float) + (size_t) n
                                            : nb * sizeof(float) + 2 * (size_t) n;
}

void ggml_mosaic_decode_row(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, void * GGML_RESTRICT dec) {
    const int qk = mosaic_qk(type);
    const int64_t nb = n / qk;
    float * f = (float *) dec;
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        const block_mosaic_q3_a128 * x = (const block_mosaic_q3_a128 *) vx;
        float * off = f + nb;
        uint8_t * c = (uint8_t *) (f + 2 * nb);
        for (int64_t i = 0; i < nb; ++i) {
            const float d = GGML_CPU_FP16_TO_FP32(x[i].d), m = GGML_CPU_FP16_TO_FP32(x[i].m);
            f[i] = d;
            off[i] = m - 4.0f * d;
            for (int k = 0; k < qk / 32; ++k) {
                uint8_t * o = c + i * qk + k * 32;
#if defined(__AVX2__)
                _mm256_storeu_si256((__m256i *) o, mosaic_q3_unpack32(x[i].qs + k * 12));
#else
                for (int e = 0; e < 32; ++e) {
                    const int bp = 3 * (k * 32 + e);
                    uint32_t v = x[i].qs[bp / 8];
                    if (bp / 8 + 1 < (QK_MOSAIC_Q3_A128 * 3) / 8) v |= (uint32_t) x[i].qs[bp / 8 + 1] << 8;
                    o[e] = (uint8_t) ((v >> (bp % 8)) & 7u);
                }
#endif
            }
        }
        return;
    }
    const size_t bb = mosaic_block_bytes(type);
    uint8_t * u  = (uint8_t *) (f + nb);
    uint8_t * b1 = u + n;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * blk = (const uint8_t *) vx + (size_t) i * bb;
        ggml_fp16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        f[i] = GGML_CPU_FP16_TO_FP32(dh);
        const uint8_t * qs = blk + sizeof(ggml_fp16_t);
        for (int k = 0; k < qk / 32; ++k) {
            const int64_t e0 = i * qk + k * 32;
#if defined(__AVX2__)
            __m256i vu, vb;
            mosaic_q2_unpack32(qs + k * 8, &vu, &vb);
            _mm256_storeu_si256((__m256i *) (u + e0), vu);
            _mm256_storeu_si256((__m256i *) (b1 + e0), vb);
#else
            for (int e = 0; e < 32; ++e) {
                const int code = (qs[k * 8 + e / 4] >> (2 * (e % 4))) & 3;
                u[e0 + e]  = (uint8_t) code;
                b1[e0 + e] = (uint8_t) (code >> 1);
            }
#endif
        }
    }
}

void ggml_mosaic_col_prep(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT ydy, float * GGML_RESTRICT ysum) {
    const block_q8_K * y = (const block_q8_K *) vy;
    const int qk = mosaic_qk(type);
    for (int64_t i = 0; i < n / qk; ++i) {
        const int64_t g = i * qk;
        const block_q8_K * yb = &y[g / QK_K];
        ydy[i]  = yb->d;
        ysum[i] = yb->d * (float) mosaic_q8k_sum(yb, (int) (g % QK_K), qk);
    }
}

static inline float mosaic_fdot(const float * GGML_RESTRICT a, const float * GGML_RESTRICT b, int64_t n) {
    float r = 0.0f;
    int64_t s = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; s + 8 <= n; s += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + s), _mm256_loadu_ps(b + s), acc);
    }
    r = mosaic_hsum_ps(acc);
#endif
    for (; s < n; ++s) {
        r += a[s] * b[s];
    }
    return r;
}

static inline const int8_t * mosaic_q8k_ptr(const block_q8_K * GGML_RESTRICT y, int64_t e) {
    return y[e / QK_K].qs + (e % QK_K);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define MOSAIC_AVX512 1
static inline __m512i mosaic_dot_acc512(__m512i acc, __m512i u, __m512i s) {
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(acc, u, s);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1)));
#endif
}
static inline float mosaic_hsum_ps512(__m512 v) {
    return mosaic_hsum_ps(_mm256_add_ps(_mm512_castps512_ps256(v),
                                        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))));
}
#endif

float ggml_mosaic_dot_decoded(enum ggml_type type, int64_t n, const void * GGML_RESTRICT dec, const void * GGML_RESTRICT vy,
                              const float * GGML_RESTRICT ydy, const float * GGML_RESTRICT ysum) {
    const block_q8_K * y = (const block_q8_K *) vy;
    const int qk = mosaic_qk(type);
    const int64_t nb = n / qk;
    const float * f = (const float *) dec;
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        const float * off = f + nb;
        const uint8_t * c = (const uint8_t *) (f + 2 * nb);
        float acc_f = 0.0f;
#if defined(MOSAIC_AVX512)
        __m512 acc = _mm512_setzero_ps();
        for (int64_t i = 0; i < nb; ++i) {
            __m512i ic = _mm512_setzero_si512();
            for (int t = 0; t < qk / 64; ++t) {
                const int64_t e = i * qk + t * 64;
                ic = mosaic_dot_acc512(ic, _mm512_loadu_si512(c + e), _mm512_loadu_si512(mosaic_q8k_ptr(y, e)));
            }
            acc = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[i]), _mm512_cvtepi32_ps(ic), acc);
        }
        acc_f = mosaic_hsum_ps512(acc);
#elif defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (int64_t i = 0; i < nb; ++i) {
            __m256i ic = _mm256_setzero_si256();
            for (int t = 0; t < qk / 32; ++t) {
                const int64_t e = i * qk + t * 32;
                ic = mosaic_dot_acc(ic, _mm256_loadu_si256((const __m256i *) (c + e)), _mm256_loadu_si256((const __m256i *) mosaic_q8k_ptr(y, e)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f[i] * ydy[i]), _mm256_cvtepi32_ps(ic), acc);
        }
        acc_f = mosaic_hsum_ps(acc);
#else
        for (int64_t i = 0; i < nb; ++i) {
            int32_t ic = 0;
            for (int e = 0; e < qk; ++e) ic += c[i * qk + e] * mosaic_q8k_ptr(y, i * qk)[e];
            acc_f += f[i] * ydy[i] * (float) ic;
        }
#endif
        return acc_f + mosaic_fdot(off, ysum, nb);
    }
    const uint8_t * u  = (const uint8_t *) (f + nb);
    const uint8_t * b1 = u + n;
    float su = 0.0f, sb = 0.0f;
#if defined(MOSAIC_AVX512)
    __m512 au = _mm512_setzero_ps(), ab = _mm512_setzero_ps();
    for (int64_t i = 0; i < nb; ++i) {
        __m512i iu = _mm512_setzero_si512(), ib = _mm512_setzero_si512();
        for (int t = 0; t < qk / 64; ++t) {
            const int64_t e = i * qk + t * 64;
            const __m512i Q = _mm512_loadu_si512(mosaic_q8k_ptr(y, e));
            iu = mosaic_dot_acc512(iu, _mm512_loadu_si512(u + e), Q);
            ib = mosaic_dot_acc512(ib, _mm512_loadu_si512(b1 + e), Q);
        }
        const __m512 sc = _mm512_set1_ps(f[i] * ydy[i]);
        au = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(iu), au);
        ab = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(ib), ab);
    }
    su = mosaic_hsum_ps512(au);
    sb = mosaic_hsum_ps512(ab);
#elif defined(__AVX2__)
    __m256 au = _mm256_setzero_ps(), ab = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; ++i) {
        __m256i iu = _mm256_setzero_si256(), ib = _mm256_setzero_si256();
        for (int t = 0; t < qk / 32; ++t) {
            const int64_t e = i * qk + t * 32;
            const __m256i Q = _mm256_loadu_si256((const __m256i *) mosaic_q8k_ptr(y, e));
            iu = mosaic_dot_acc(iu, _mm256_loadu_si256((const __m256i *) (u + e)), Q);
            ib = mosaic_dot_acc(ib, _mm256_loadu_si256((const __m256i *) (b1 + e)), Q);
        }
        const __m256 sc = _mm256_set1_ps(f[i] * ydy[i]);
        au = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(iu), au);
        ab = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(ib), ab);
    }
    su = mosaic_hsum_ps(au);
    sb = mosaic_hsum_ps(ab);
#else
    for (int64_t i = 0; i < nb; ++i) {
        int32_t iu = 0, ib = 0;
        const int8_t * q = mosaic_q8k_ptr(y, i * qk);
        for (int e = 0; e < qk; ++e) {
            iu += u[i * qk + e] * q[e];
            ib += b1[i * qk + e] * q[e];
        }
        su += f[i] * ydy[i] * (float) iu;
        sb += f[i] * ydy[i] * (float) ib;
    }
#endif
    return MOSAIC_C0 * su + MOSAIC_CB * sb - MOSAIC_L0 * mosaic_fdot(f, ysum, nb);
}

// Four activation rows against one decoded weight row; each decoded vector is loaded once.
void ggml_mosaic_dot_decoded_x4(enum ggml_type type, int64_t n, const void * GGML_RESTRICT dec,
                                const void * const * vys, const float * const * ydy, const float * const * ysum, float * out) {
#if defined(MOSAIC_AVX512)
    const int qk = mosaic_qk(type);
    const int64_t nb = n / qk;
    const float * f = (const float *) dec;
    const block_q8_K * y0 = (const block_q8_K *) vys[0];
    const block_q8_K * y1 = (const block_q8_K *) vys[1];
    const block_q8_K * y2 = (const block_q8_K *) vys[2];
    const block_q8_K * y3 = (const block_q8_K *) vys[3];
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        const float * off = f + nb;
        const uint8_t * c = (const uint8_t *) (f + 2 * nb);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = 0; i < nb; ++i) {
            __m512i i0 = _mm512_setzero_si512(), i1 = i0, i2 = i0, i3 = i0;
            for (int t = 0; t < qk / 64; ++t) {
                const int64_t e = i * qk + t * 64;
                const __m512i C = _mm512_loadu_si512(c + e);
                i0 = mosaic_dot_acc512(i0, C, _mm512_loadu_si512(mosaic_q8k_ptr(y0, e)));
                i1 = mosaic_dot_acc512(i1, C, _mm512_loadu_si512(mosaic_q8k_ptr(y1, e)));
                i2 = mosaic_dot_acc512(i2, C, _mm512_loadu_si512(mosaic_q8k_ptr(y2, e)));
                i3 = mosaic_dot_acc512(i3, C, _mm512_loadu_si512(mosaic_q8k_ptr(y3, e)));
            }
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[0][i]), _mm512_cvtepi32_ps(i0), a0);
            a1 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[1][i]), _mm512_cvtepi32_ps(i1), a1);
            a2 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[2][i]), _mm512_cvtepi32_ps(i2), a2);
            a3 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[3][i]), _mm512_cvtepi32_ps(i3), a3);
        }
        out[0] = mosaic_hsum_ps512(a0) + mosaic_fdot(off, ysum[0], nb);
        out[1] = mosaic_hsum_ps512(a1) + mosaic_fdot(off, ysum[1], nb);
        out[2] = mosaic_hsum_ps512(a2) + mosaic_fdot(off, ysum[2], nb);
        out[3] = mosaic_hsum_ps512(a3) + mosaic_fdot(off, ysum[3], nb);
        return;
    }
    const uint8_t * u  = (const uint8_t *) (f + nb);
    const uint8_t * b1 = u + n;
    __m512 au0 = _mm512_setzero_ps(), au1 = au0, au2 = au0, au3 = au0;
    __m512 ab0 = au0, ab1 = au0, ab2 = au0, ab3 = au0;
    for (int64_t i = 0; i < nb; ++i) {
        __m512i iu0 = _mm512_setzero_si512(), iu1 = iu0, iu2 = iu0, iu3 = iu0;
        __m512i ib0 = iu0, ib1 = iu0, ib2 = iu0, ib3 = iu0;
        for (int t = 0; t < qk / 64; ++t) {
            const int64_t e = i * qk + t * 64;
            const __m512i U = _mm512_loadu_si512(u + e);
            const __m512i B = _mm512_loadu_si512(b1 + e);
            __m512i Q;
            Q = _mm512_loadu_si512(mosaic_q8k_ptr(y0, e)); iu0 = mosaic_dot_acc512(iu0, U, Q); ib0 = mosaic_dot_acc512(ib0, B, Q);
            Q = _mm512_loadu_si512(mosaic_q8k_ptr(y1, e)); iu1 = mosaic_dot_acc512(iu1, U, Q); ib1 = mosaic_dot_acc512(ib1, B, Q);
            Q = _mm512_loadu_si512(mosaic_q8k_ptr(y2, e)); iu2 = mosaic_dot_acc512(iu2, U, Q); ib2 = mosaic_dot_acc512(ib2, B, Q);
            Q = _mm512_loadu_si512(mosaic_q8k_ptr(y3, e)); iu3 = mosaic_dot_acc512(iu3, U, Q); ib3 = mosaic_dot_acc512(ib3, B, Q);
        }
        __m512 sc;
        sc = _mm512_set1_ps(f[i] * ydy[0][i]); au0 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(iu0), au0); ab0 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(ib0), ab0);
        sc = _mm512_set1_ps(f[i] * ydy[1][i]); au1 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(iu1), au1); ab1 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(ib1), ab1);
        sc = _mm512_set1_ps(f[i] * ydy[2][i]); au2 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(iu2), au2); ab2 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(ib2), ab2);
        sc = _mm512_set1_ps(f[i] * ydy[3][i]); au3 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(iu3), au3); ab3 = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(ib3), ab3);
    }
    out[0] = MOSAIC_C0 * mosaic_hsum_ps512(au0) + MOSAIC_CB * mosaic_hsum_ps512(ab0) - MOSAIC_L0 * mosaic_fdot(f, ysum[0], nb);
    out[1] = MOSAIC_C0 * mosaic_hsum_ps512(au1) + MOSAIC_CB * mosaic_hsum_ps512(ab1) - MOSAIC_L0 * mosaic_fdot(f, ysum[1], nb);
    out[2] = MOSAIC_C0 * mosaic_hsum_ps512(au2) + MOSAIC_CB * mosaic_hsum_ps512(ab2) - MOSAIC_L0 * mosaic_fdot(f, ysum[2], nb);
    out[3] = MOSAIC_C0 * mosaic_hsum_ps512(au3) + MOSAIC_CB * mosaic_hsum_ps512(ab3) - MOSAIC_L0 * mosaic_fdot(f, ysum[3], nb);
#else
    for (int j = 0; j < 4; ++j) {
        out[j] = ggml_mosaic_dot_decoded(type, n, dec, vys[j], ydy[j], ysum[j]);
    }
#endif
}

// Interleaved decode for prompt-sized batches (AVX-512, AVX2). Per 256-value super-block S the codes are stored as 4 vectors
// of 64 bytes; vector k holds bytes [k*U, k*U + U) of each block of S (U = qk / 4). So VNNI lane groups of one
// accumulator map to blocks, and one convert + one FMA scales a whole super-block. Same integer sums as vec_dot.
// Row layout: per-super-block scale vectors (16 floats each), per-block floats, then the code planes (64-byte aligned).
// Q3_A128: [d per lane x nS][off x nb][codes n]. Q2: [d*C0 per lane x nS][d*CB per lane x nS][d x nb][u n][b1 n].
// AVX2 uses the same layout: each 64-byte vector is two 32-byte halves (lanes 0..7 and 8..15 of the scale vector).
static inline size_t mosaic_il_fbytes(enum ggml_type t, int64_t n) {
    const int64_t nS = n / QK_K, nb = n / mosaic_qk(t);
    const int64_t nf = (t == GGML_TYPE_MOSAIC_Q3_A128 ? 16 : 32) * nS + nb;
    return ((size_t) nf * sizeof(float) + 63) & ~(size_t) 63;
}

size_t ggml_mosaic_il_size(enum ggml_type type, int64_t n) {
#if defined(__AVX2__)
    const int qk = mosaic_qk(type);
    if (qk == 0 || n % QK_K != 0) {
        return 0;
    }
    return mosaic_il_fbytes(type, n) + (type == GGML_TYPE_MOSAIC_Q3_A128 ? 1 : 2) * (size_t) n;
#else
    GGML_UNUSED(type);
    GGML_UNUSED(n);
    return 0;
#endif
}

// prepared src1 row: permuted Q8_K values (n bytes, padded to 64), then d * sum(q) per weight block
size_t ggml_mosaic_il_col_bytes(enum ggml_type type, int64_t n) {
    if (ggml_mosaic_il_size(type, n) == 0) {
        return 0;
    }
    return (((size_t) n + 63) & ~(size_t) 63) + (((size_t) (n / mosaic_qk(type)) * sizeof(float) + 63) & ~(size_t) 63);
}

#if defined(__AVX2__)
void ggml_mosaic_il_decode_row(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, void * GGML_RESTRICT dec) {
    const int qk = mosaic_qk(type);
    const int64_t nS = n / QK_K, nb = n / qk;
    const int bpS = QK_K / qk;   // blocks per super-block
    const int U   = qk / 4;      // bytes of one block in one 64-byte vector
    float * fv = (float *) dec;
    uint8_t * c = (uint8_t *) dec + mosaic_il_fbytes(type, n);
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        const block_mosaic_q3_a128 * x = (const block_mosaic_q3_a128 *) vx;
        float * off = fv + 16 * nS;
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t S = i / bpS;
            const int b = (int) (i % bpS);
            const float d = GGML_CPU_FP16_TO_FP32(x[i].d), m = GGML_CPU_FP16_TO_FP32(x[i].m);
            off[i] = m - 4.0f * d;
            for (int l = 0; l < 16 / bpS; ++l) fv[S * 16 + b * (16 / bpS) + l] = d;
            for (int k = 0; k < 4; ++k) {
                _mm256_storeu_si256((__m256i *) (c + S * QK_K + k * 64 + b * U), mosaic_q3_unpack32(x[i].qs + k * 12));
            }
        }
        return;
    }
    const size_t bb = mosaic_block_bytes(type);
    float * gb = fv + 16 * nS;
    float * f  = fv + 32 * nS;
    uint8_t * u  = c;
    uint8_t * b1 = c + n;
    for (int64_t i = 0; i < nb; ++i) {
        const int64_t S = i / bpS;
        const int b = (int) (i % bpS);
        const uint8_t * blk = (const uint8_t *) vx + (size_t) i * bb;
        ggml_fp16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        const float d = GGML_CPU_FP16_TO_FP32(dh);
        f[i] = d;
        for (int l = 0; l < 16 / bpS; ++l) {
            fv[S * 16 + b * (16 / bpS) + l] = d * MOSAIC_C0;
            gb[S * 16 + b * (16 / bpS) + l] = d * MOSAIC_CB;
        }
        const uint8_t * qs = blk + sizeof(ggml_fp16_t);
        for (int g = 0; g < qk / 32; ++g) {   // 32 codes = 32 / U units
            __m256i vu, vb;
            mosaic_q2_unpack32(qs + g * 8, &vu, &vb);
            if (U == 32) {
                _mm256_storeu_si256((__m256i *) (u  + S * QK_K + g * 64 + b * U), vu);
                _mm256_storeu_si256((__m256i *) (b1 + S * QK_K + g * 64 + b * U), vb);
            } else {
                _mm_storeu_si128((__m128i *) (u  + S * QK_K + (2 * g) * 64 + b * U),     _mm256_castsi256_si128(vu));
                _mm_storeu_si128((__m128i *) (u  + S * QK_K + (2 * g + 1) * 64 + b * U), _mm256_extracti128_si256(vu, 1));
                _mm_storeu_si128((__m128i *) (b1 + S * QK_K + (2 * g) * 64 + b * U),     _mm256_castsi256_si128(vb));
                _mm_storeu_si128((__m128i *) (b1 + S * QK_K + (2 * g + 1) * 64 + b * U), _mm256_extracti128_si256(vb, 1));
            }
        }
    }
}

// Q8_K values of one src1 row in the same order as ggml_mosaic_il_decode_row
static void mosaic_il_permute_q8k(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vy, int8_t * GGML_RESTRICT out) {
    const block_q8_K * y = (const block_q8_K *) vy;
    const int qk = mosaic_qk(type);
    const int bpS = QK_K / qk, U = qk / 4;
    for (int64_t S = 0; S < n / QK_K; ++S) {
        const int8_t * q = y[S].qs;
        int8_t * o = out + S * QK_K;
#if !defined(MOSAIC_AVX512)
        for (int k = 0; k < 4; ++k) {
            for (int b = 0; b < bpS; ++b) {
                memcpy(o + k * 64 + b * U, q + b * qk + k * U, (size_t) U);
            }
        }
#else
        for (int k = 0; k < 4; ++k) {
            __m512i v;
            if (bpS == 2) {
                v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (q + k * U))),
                                       _mm256_loadu_si256((const __m256i *) (q + qk + k * U)), 1);
            } else {
                v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *) (q + k * U)));
                v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *) (q + qk + k * U)), 1);
                v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *) (q + 2 * qk + k * U)), 2);
                v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *) (q + 3 * qk + k * U)), 3);
            }
            _mm512_store_si512((__m512i *) (o + k * 64), v);
        }
#endif
    }
}

void ggml_mosaic_il_prep_col(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vy, void * GGML_RESTRICT out) {
    const block_q8_K * y = (const block_q8_K *) vy;
    const int qk = mosaic_qk(type);
    float * ys = (float *) ((char *) out + (((size_t) n + 63) & ~(size_t) 63));
    mosaic_il_permute_q8k(type, n, vy, (int8_t *) out);
    for (int64_t i = 0; i < n / qk; ++i) {
        const int64_t g = i * qk;
        ys[i] = y[g / QK_K].d * (float) mosaic_q8k_sum(&y[g / QK_K], (int) (g % QK_K), qk);
    }
}

#if defined(MOSAIC_AVX512)
static inline float mosaic_fdot_inl(const float * GGML_RESTRICT a, const float * GGML_RESTRICT b, int64_t n) {
    __m512 acc = _mm512_setzero_ps();
    int64_t s = 0;
    for (; s + 16 <= n; s += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + s), _mm512_loadu_ps(b + s), acc);
    }
    float r = mosaic_hsum_ps512(acc);
    for (; s < n; ++s) {
        r += a[s] * b[s];
    }
    return r;
}

#define MOSAIC_IL_SCALE(acc, G, D, s) acc = _mm512_fmadd_ps(_mm512_mul_ps(G, D), _mm512_cvtepi32_ps(s), acc)

// 2 interleaved weight rows x 4 prepared src1 rows over super-blocks [s0, s1): out[r * 4 + j] += partial dot
void ggml_mosaic_il_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                            const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    const int64_t nS = n / QK_K, bpS = QK_K / mosaic_qk(type);
    const int64_t b0 = s0 * bpS, nbs = (s1 - s0) * bpS;   // weight blocks of this range
    const size_t qstr = ((size_t) n + 63) & ~(size_t) 63;
    const int8_t * qp[4];
    const float * ysum[4];
    for (int j = 0; j < 4; ++j) {
        qp[j]   = (const int8_t *) pre[j];
        ysum[j] = (const float *) ((const char *) pre[j] + qstr) + b0;
    }
    const size_t fb = mosaic_il_fbytes(type, n);
    const float * f0 = (const float *) dec0;
    const float * f1 = (const float *) dec1;
    const uint8_t * c0 = (const uint8_t *) dec0 + fb;
    const uint8_t * c1 = (const uint8_t *) dec1 + fb;
    const block_q8_K * y0 = (const block_q8_K *) vys[0];
    const block_q8_K * y1 = (const block_q8_K *) vys[1];
    const block_q8_K * y2 = (const block_q8_K *) vys[2];
    const block_q8_K * y3 = (const block_q8_K *) vys[3];
    __m512 a00 = _mm512_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
    __m512 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        for (int64_t S = s0; S < s1; ++S) {
            const int64_t o = S * QK_K;
            __m512i s00 = _mm512_setzero_si512(), s01 = s00, s02 = s00, s03 = s00;
            __m512i s10 = s00, s11 = s00, s12 = s00, s13 = s00;
            for (int t = 0; t < QK_K; t += 64) {
                const __m512i W0 = _mm512_load_si512(c0 + o + t);
                const __m512i W1 = _mm512_load_si512(c1 + o + t);
                __m512i Q;
                Q = _mm512_load_si512(qp[0] + o + t); s00 = mosaic_dot_acc512(s00, W0, Q); s10 = mosaic_dot_acc512(s10, W1, Q);
                Q = _mm512_load_si512(qp[1] + o + t); s01 = mosaic_dot_acc512(s01, W0, Q); s11 = mosaic_dot_acc512(s11, W1, Q);
                Q = _mm512_load_si512(qp[2] + o + t); s02 = mosaic_dot_acc512(s02, W0, Q); s12 = mosaic_dot_acc512(s12, W1, Q);
                Q = _mm512_load_si512(qp[3] + o + t); s03 = mosaic_dot_acc512(s03, W0, Q); s13 = mosaic_dot_acc512(s13, W1, Q);
            }
            const __m512 G0 = _mm512_loadu_ps(f0 + 16 * S), G1 = _mm512_loadu_ps(f1 + 16 * S);
            const __m512 D0 = _mm512_set1_ps(y0[S].d), D1 = _mm512_set1_ps(y1[S].d), D2 = _mm512_set1_ps(y2[S].d), D3 = _mm512_set1_ps(y3[S].d);
            MOSAIC_IL_SCALE(a00, G0, D0, s00); MOSAIC_IL_SCALE(a01, G0, D1, s01); MOSAIC_IL_SCALE(a02, G0, D2, s02); MOSAIC_IL_SCALE(a03, G0, D3, s03);
            MOSAIC_IL_SCALE(a10, G1, D0, s10); MOSAIC_IL_SCALE(a11, G1, D1, s11); MOSAIC_IL_SCALE(a12, G1, D2, s12); MOSAIC_IL_SCALE(a13, G1, D3, s13);
        }
        const float * off0 = f0 + 16 * nS + b0;
        const float * off1 = f1 + 16 * nS + b0;
        out[0] += mosaic_hsum_ps512(a00) + mosaic_fdot_inl(off0, ysum[0], nbs);
        out[1] += mosaic_hsum_ps512(a01) + mosaic_fdot_inl(off0, ysum[1], nbs);
        out[2] += mosaic_hsum_ps512(a02) + mosaic_fdot_inl(off0, ysum[2], nbs);
        out[3] += mosaic_hsum_ps512(a03) + mosaic_fdot_inl(off0, ysum[3], nbs);
        out[4] += mosaic_hsum_ps512(a10) + mosaic_fdot_inl(off1, ysum[0], nbs);
        out[5] += mosaic_hsum_ps512(a11) + mosaic_fdot_inl(off1, ysum[1], nbs);
        out[6] += mosaic_hsum_ps512(a12) + mosaic_fdot_inl(off1, ysum[2], nbs);
        out[7] += mosaic_hsum_ps512(a13) + mosaic_fdot_inl(off1, ysum[3], nbs);
        return;
    }
    const uint8_t * v0 = c0 + n;   // b1 planes
    const uint8_t * v1 = c1 + n;
    for (int64_t S = s0; S < s1; ++S) {
        const int64_t o = S * QK_K;
        __m512i u00 = _mm512_setzero_si512(), u01 = u00, u02 = u00, u03 = u00, u10 = u00, u11 = u00, u12 = u00, u13 = u00;
        __m512i b00 = u00, b01 = u00, b02 = u00, b03 = u00, b10 = u00, b11 = u00, b12 = u00, b13 = u00;
        for (int t = 0; t < QK_K; t += 64) {
            const __m512i U0 = _mm512_load_si512(c0 + o + t), B0 = _mm512_load_si512(v0 + o + t);
            const __m512i U1 = _mm512_load_si512(c1 + o + t), B1 = _mm512_load_si512(v1 + o + t);
            __m512i Q;
            Q = _mm512_load_si512(qp[0] + o + t);
            u00 = mosaic_dot_acc512(u00, U0, Q); b00 = mosaic_dot_acc512(b00, B0, Q); u10 = mosaic_dot_acc512(u10, U1, Q); b10 = mosaic_dot_acc512(b10, B1, Q);
            Q = _mm512_load_si512(qp[1] + o + t);
            u01 = mosaic_dot_acc512(u01, U0, Q); b01 = mosaic_dot_acc512(b01, B0, Q); u11 = mosaic_dot_acc512(u11, U1, Q); b11 = mosaic_dot_acc512(b11, B1, Q);
            Q = _mm512_load_si512(qp[2] + o + t);
            u02 = mosaic_dot_acc512(u02, U0, Q); b02 = mosaic_dot_acc512(b02, B0, Q); u12 = mosaic_dot_acc512(u12, U1, Q); b12 = mosaic_dot_acc512(b12, B1, Q);
            Q = _mm512_load_si512(qp[3] + o + t);
            u03 = mosaic_dot_acc512(u03, U0, Q); b03 = mosaic_dot_acc512(b03, B0, Q); u13 = mosaic_dot_acc512(u13, U1, Q); b13 = mosaic_dot_acc512(b13, B1, Q);
        }
        const __m512 GU0 = _mm512_loadu_ps(f0 + 16 * S), GB0 = _mm512_loadu_ps(f0 + 16 * (nS + S));
        const __m512 GU1 = _mm512_loadu_ps(f1 + 16 * S), GB1 = _mm512_loadu_ps(f1 + 16 * (nS + S));
        const __m512 D0 = _mm512_set1_ps(y0[S].d), D1 = _mm512_set1_ps(y1[S].d), D2 = _mm512_set1_ps(y2[S].d), D3 = _mm512_set1_ps(y3[S].d);
        MOSAIC_IL_SCALE(a00, GU0, D0, u00); MOSAIC_IL_SCALE(a00, GB0, D0, b00);
        MOSAIC_IL_SCALE(a01, GU0, D1, u01); MOSAIC_IL_SCALE(a01, GB0, D1, b01);
        MOSAIC_IL_SCALE(a02, GU0, D2, u02); MOSAIC_IL_SCALE(a02, GB0, D2, b02);
        MOSAIC_IL_SCALE(a03, GU0, D3, u03); MOSAIC_IL_SCALE(a03, GB0, D3, b03);
        MOSAIC_IL_SCALE(a10, GU1, D0, u10); MOSAIC_IL_SCALE(a10, GB1, D0, b10);
        MOSAIC_IL_SCALE(a11, GU1, D1, u11); MOSAIC_IL_SCALE(a11, GB1, D1, b11);
        MOSAIC_IL_SCALE(a12, GU1, D2, u12); MOSAIC_IL_SCALE(a12, GB1, D2, b12);
        MOSAIC_IL_SCALE(a13, GU1, D3, u13); MOSAIC_IL_SCALE(a13, GB1, D3, b13);
    }
    const float * g0 = f0 + 32 * nS + b0;
    const float * g1 = f1 + 32 * nS + b0;
    out[0] += mosaic_hsum_ps512(a00) - MOSAIC_L0 * mosaic_fdot_inl(g0, ysum[0], nbs);
    out[1] += mosaic_hsum_ps512(a01) - MOSAIC_L0 * mosaic_fdot_inl(g0, ysum[1], nbs);
    out[2] += mosaic_hsum_ps512(a02) - MOSAIC_L0 * mosaic_fdot_inl(g0, ysum[2], nbs);
    out[3] += mosaic_hsum_ps512(a03) - MOSAIC_L0 * mosaic_fdot_inl(g0, ysum[3], nbs);
    out[4] += mosaic_hsum_ps512(a10) - MOSAIC_L0 * mosaic_fdot_inl(g1, ysum[0], nbs);
    out[5] += mosaic_hsum_ps512(a11) - MOSAIC_L0 * mosaic_fdot_inl(g1, ysum[1], nbs);
    out[6] += mosaic_hsum_ps512(a12) - MOSAIC_L0 * mosaic_fdot_inl(g1, ysum[2], nbs);
    out[7] += mosaic_hsum_ps512(a13) - MOSAIC_L0 * mosaic_fdot_inl(g1, ysum[3], nbs);
}
#else
// AVX2 (Zen 2/3, Intel without AVX-512). Each 64-byte vector of the layout is two 32-byte halves h; half h of a
// super-block uses lanes [8h, 8h + 8) of its scale vector. Without VNNI the maddubs pairs are summed in int16 over one
// half (4 steps, |sum| <= 4 * 2 * 7 * 128 = 7168) and widened once, so the integer sums stay exact.
#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
#define MOSAIC_IL_ACC(acc, u, s) acc = mosaic_dot_acc(acc, u, s)
#define MOSAIC_IL_WIDEN(acc) (acc)
#else
#define MOSAIC_IL_ACC(acc, u, s) acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(u, s))
#define MOSAIC_IL_WIDEN(acc) _mm256_madd_epi16(acc, _mm256_set1_epi16(1))
#endif
#define MOSAIC_IL_SCALE(acc, G, D, s) acc = _mm256_fmadd_ps(_mm256_mul_ps(G, D), _mm256_cvtepi32_ps(MOSAIC_IL_WIDEN(s)), acc)
#define MOSAIC_IL_LD(p) _mm256_load_si256((const __m256i *) (p))

// one Q2 pass: 2 weight rows x 2 src1 rows (qa, qb) over half h of super-block at o, into a[r][j]
static inline void mosaic_il_q2_2x2(const uint8_t * GGML_RESTRICT c0, const uint8_t * GGML_RESTRICT v0,
                                    const uint8_t * GGML_RESTRICT c1, const uint8_t * GGML_RESTRICT v1,
                                    const int8_t * GGML_RESTRICT qa, const int8_t * GGML_RESTRICT qb, int h,
                                    __m256 GU0, __m256 GB0, __m256 GU1, __m256 GB1, __m256 Da, __m256 Db,
                                    __m256 * a0a, __m256 * a0b, __m256 * a1a, __m256 * a1b) {
    __m256i u0a = _mm256_setzero_si256(), b0a = u0a, u1a = u0a, b1a = u0a;
    __m256i u0b = u0a, b0b = u0a, u1b = u0a, b1b = u0a;
    for (int t = 32 * h; t < QK_K; t += 64) {
        const __m256i U0 = MOSAIC_IL_LD(c0 + t), B0 = MOSAIC_IL_LD(v0 + t);
        const __m256i U1 = MOSAIC_IL_LD(c1 + t), B1 = MOSAIC_IL_LD(v1 + t);
        __m256i Q = MOSAIC_IL_LD(qa + t);
        MOSAIC_IL_ACC(u0a, U0, Q); MOSAIC_IL_ACC(b0a, B0, Q); MOSAIC_IL_ACC(u1a, U1, Q); MOSAIC_IL_ACC(b1a, B1, Q);
        Q = MOSAIC_IL_LD(qb + t);
        MOSAIC_IL_ACC(u0b, U0, Q); MOSAIC_IL_ACC(b0b, B0, Q); MOSAIC_IL_ACC(u1b, U1, Q); MOSAIC_IL_ACC(b1b, B1, Q);
    }
    MOSAIC_IL_SCALE(*a0a, GU0, Da, u0a); MOSAIC_IL_SCALE(*a0a, GB0, Da, b0a);
    MOSAIC_IL_SCALE(*a0b, GU0, Db, u0b); MOSAIC_IL_SCALE(*a0b, GB0, Db, b0b);
    MOSAIC_IL_SCALE(*a1a, GU1, Da, u1a); MOSAIC_IL_SCALE(*a1a, GB1, Da, b1a);
    MOSAIC_IL_SCALE(*a1b, GU1, Db, u1b); MOSAIC_IL_SCALE(*a1b, GB1, Db, b1b);
}

// 2 interleaved weight rows x 4 prepared src1 rows over super-blocks [s0, s1): out[r * 4 + j] += partial dot
void ggml_mosaic_il_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                            const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    const int64_t nS = n / QK_K, bpS = QK_K / mosaic_qk(type);
    const int64_t b0 = s0 * bpS, nbs = (s1 - s0) * bpS;
    const size_t qstr = ((size_t) n + 63) & ~(size_t) 63;
    const int8_t * qp[4];
    const float * ysum[4];
    const block_q8_K * y[4];
    for (int j = 0; j < 4; ++j) {
        qp[j]   = (const int8_t *) pre[j];
        ysum[j] = (const float *) ((const char *) pre[j] + qstr) + b0;
        y[j]    = (const block_q8_K *) vys[j];
    }
    const size_t fb = mosaic_il_fbytes(type, n);
    const float * f0 = (const float *) dec0;
    const float * f1 = (const float *) dec1;
    const uint8_t * c0 = (const uint8_t *) dec0 + fb;
    const uint8_t * c1 = (const uint8_t *) dec1 + fb;
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
    __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
    if (type == GGML_TYPE_MOSAIC_Q3_A128) {
        for (int64_t S = s0; S < s1; ++S) {
            const int64_t o = S * QK_K;
            const __m256 D0 = _mm256_set1_ps(y[0][S].d), D1 = _mm256_set1_ps(y[1][S].d);
            const __m256 D2 = _mm256_set1_ps(y[2][S].d), D3 = _mm256_set1_ps(y[3][S].d);
            for (int h = 0; h < 2; ++h) {
                __m256i s00 = _mm256_setzero_si256(), s01 = s00, s02 = s00, s03 = s00;
                __m256i s10 = s00, s11 = s00, s12 = s00, s13 = s00;
                for (int t = 32 * h; t < QK_K; t += 64) {
                    const __m256i W0 = MOSAIC_IL_LD(c0 + o + t), W1 = MOSAIC_IL_LD(c1 + o + t);
                    __m256i Q;
                    Q = MOSAIC_IL_LD(qp[0] + o + t); MOSAIC_IL_ACC(s00, W0, Q); MOSAIC_IL_ACC(s10, W1, Q);
                    Q = MOSAIC_IL_LD(qp[1] + o + t); MOSAIC_IL_ACC(s01, W0, Q); MOSAIC_IL_ACC(s11, W1, Q);
                    Q = MOSAIC_IL_LD(qp[2] + o + t); MOSAIC_IL_ACC(s02, W0, Q); MOSAIC_IL_ACC(s12, W1, Q);
                    Q = MOSAIC_IL_LD(qp[3] + o + t); MOSAIC_IL_ACC(s03, W0, Q); MOSAIC_IL_ACC(s13, W1, Q);
                }
                const __m256 G0 = _mm256_loadu_ps(f0 + 16 * S + 8 * h), G1 = _mm256_loadu_ps(f1 + 16 * S + 8 * h);
                MOSAIC_IL_SCALE(a00, G0, D0, s00); MOSAIC_IL_SCALE(a01, G0, D1, s01); MOSAIC_IL_SCALE(a02, G0, D2, s02); MOSAIC_IL_SCALE(a03, G0, D3, s03);
                MOSAIC_IL_SCALE(a10, G1, D0, s10); MOSAIC_IL_SCALE(a11, G1, D1, s11); MOSAIC_IL_SCALE(a12, G1, D2, s12); MOSAIC_IL_SCALE(a13, G1, D3, s13);
            }
        }
        const float * off0 = f0 + 16 * nS + b0;
        const float * off1 = f1 + 16 * nS + b0;
        out[0] += mosaic_hsum_ps(a00) + mosaic_fdot(off0, ysum[0], nbs);
        out[1] += mosaic_hsum_ps(a01) + mosaic_fdot(off0, ysum[1], nbs);
        out[2] += mosaic_hsum_ps(a02) + mosaic_fdot(off0, ysum[2], nbs);
        out[3] += mosaic_hsum_ps(a03) + mosaic_fdot(off0, ysum[3], nbs);
        out[4] += mosaic_hsum_ps(a10) + mosaic_fdot(off1, ysum[0], nbs);
        out[5] += mosaic_hsum_ps(a11) + mosaic_fdot(off1, ysum[1], nbs);
        out[6] += mosaic_hsum_ps(a12) + mosaic_fdot(off1, ysum[2], nbs);
        out[7] += mosaic_hsum_ps(a13) + mosaic_fdot(off1, ysum[3], nbs);
        return;
    }
    const uint8_t * v0 = c0 + n;   // b1 planes
    const uint8_t * v1 = c1 + n;
    for (int64_t S = s0; S < s1; ++S) {
        const int64_t o = S * QK_K;
        const __m256 D0 = _mm256_set1_ps(y[0][S].d), D1 = _mm256_set1_ps(y[1][S].d);
        const __m256 D2 = _mm256_set1_ps(y[2][S].d), D3 = _mm256_set1_ps(y[3][S].d);
        for (int h = 0; h < 2; ++h) {
            const __m256 GU0 = _mm256_loadu_ps(f0 + 16 * S + 8 * h), GB0 = _mm256_loadu_ps(f0 + 16 * (nS + S) + 8 * h);
            const __m256 GU1 = _mm256_loadu_ps(f1 + 16 * S + 8 * h), GB1 = _mm256_loadu_ps(f1 + 16 * (nS + S) + 8 * h);
            mosaic_il_q2_2x2(c0 + o, v0 + o, c1 + o, v1 + o, qp[0] + o, qp[1] + o, h, GU0, GB0, GU1, GB1, D0, D1, &a00, &a01, &a10, &a11);
            mosaic_il_q2_2x2(c0 + o, v0 + o, c1 + o, v1 + o, qp[2] + o, qp[3] + o, h, GU0, GB0, GU1, GB1, D2, D3, &a02, &a03, &a12, &a13);
        }
    }
    const float * g0 = f0 + 32 * nS + b0;
    const float * g1 = f1 + 32 * nS + b0;
    out[0] += mosaic_hsum_ps(a00) - MOSAIC_L0 * mosaic_fdot(g0, ysum[0], nbs);
    out[1] += mosaic_hsum_ps(a01) - MOSAIC_L0 * mosaic_fdot(g0, ysum[1], nbs);
    out[2] += mosaic_hsum_ps(a02) - MOSAIC_L0 * mosaic_fdot(g0, ysum[2], nbs);
    out[3] += mosaic_hsum_ps(a03) - MOSAIC_L0 * mosaic_fdot(g0, ysum[3], nbs);
    out[4] += mosaic_hsum_ps(a10) - MOSAIC_L0 * mosaic_fdot(g1, ysum[0], nbs);
    out[5] += mosaic_hsum_ps(a11) - MOSAIC_L0 * mosaic_fdot(g1, ysum[1], nbs);
    out[6] += mosaic_hsum_ps(a12) - MOSAIC_L0 * mosaic_fdot(g1, ysum[2], nbs);
    out[7] += mosaic_hsum_ps(a13) - MOSAIC_L0 * mosaic_fdot(g1, ysum[3], nbs);
}
#endif // MOSAIC_AVX512
#else
void ggml_mosaic_il_decode_row(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, void * GGML_RESTRICT dec) {
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(dec);
    GGML_ABORT("ggml_mosaic_il_decode_row needs AVX2");
}
void ggml_mosaic_il_prep_col(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vy, void * GGML_RESTRICT out) {
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(vy); GGML_UNUSED(out);
    GGML_ABORT("ggml_mosaic_il_prep_col needs AVX2");
}
void ggml_mosaic_il_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                            const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(s0); GGML_UNUSED(s1); GGML_UNUSED(dec0); GGML_UNUSED(dec1); GGML_UNUSED(vys); GGML_UNUSED(pre); GGML_UNUSED(out);
    GGML_ABORT("ggml_mosaic_il_dot_2x4 needs AVX2");
}
#endif
