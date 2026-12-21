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
        case GGML_TYPE_MOSAIC_Q1_V128: return QK_MOSAIC_Q1_V128;
        case GGML_TYPE_MOSAIC_Q2_V128: return QK_MOSAIC_Q2_V128;
        case GGML_TYPE_MOSAIC_Q3_V128: return QK_MOSAIC_Q3_V128;
        default:                       return 0;
    }
}

static inline size_t mosaic_block_bytes(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_MOSAIC_Q2_G64:  return sizeof(block_mosaic_q2_g64);
        case GGML_TYPE_MOSAIC_Q2_G128: return sizeof(block_mosaic_q2_g128);
        case GGML_TYPE_MOSAIC_Q3_A128: return sizeof(block_mosaic_q3_a128);
        case GGML_TYPE_MOSAIC_Q1_V128: return sizeof(block_mosaic_q1_v128);
        case GGML_TYPE_MOSAIC_Q2_V128: return sizeof(block_mosaic_q2_v128);
        case GGML_TYPE_MOSAIC_Q3_V128: return sizeof(block_mosaic_q3_v128);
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

// Mosaic Q2_V128 (2.125 bpw, 4-dim 256-entry codebook) and Q3_V128 (3.125 bpw, 2-dim 64-entry codebook) against
// Q8_K. As for Q1_V128: one weight block (128) = half a Q8_K block, exact int32 sums per block, the paths differ
// only in float summation order.
static float mosaic_q2v_dot_scalar(int nb, const block_mosaic_q2_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q2_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q2_V128) % QK_K;
        int32_t isum = 0;
        for (int v = 0; v < 32; ++v) {
            const int8_t * g = mosaic_q2_v128_grid + 4 * x[i].qs[v];
            isum += g[0] * q[4 * v] + g[1] * q[4 * v + 1] + g[2] * q[4 * v + 2] + g[3] * q[4 * v + 3];
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d * (float) isum;
    }
    return sumf * (1.0f / MOSAIC_Q2_V128_GRID_SCALE);
}

static float mosaic_q3v_dot_scalar(int nb, const block_mosaic_q3_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q3_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q3_V128) % QK_K;
        int32_t isum = 0;
        for (int t = 0; t < 16; ++t) {
            const uint8_t * p = x[i].qs + 3 * t;
            const uint32_t w = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
            for (int j = 0; j < 4; ++j) {
                const int8_t * g = mosaic_q3_v128_grid + 2 * ((w >> (6 * j)) & 0x3F);
                isum += g[0] * q[8 * t + 2 * j] + g[1] * q[8 * t + 2 * j + 1];
            }
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d * (float) isum;
    }
    return sumf * (1.0f / MOSAIC_Q3_V128_GRID_SCALE);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// 16 eight-bit indices -> 16 grid dwords (64 weights in order), all in registers: eight 32-entry permutes,
// picked by index bits 5..7 (AVX-512 gathers are slow on Zen 4/5).
static inline __m512i mosaic_q2v_lookup16(__m512i idx, const __m512i * T) {
    const __m512i p0 = _mm512_permutex2var_epi32(T[0], idx, T[1]);
    const __m512i p1 = _mm512_permutex2var_epi32(T[2], idx, T[3]);
    const __m512i p2 = _mm512_permutex2var_epi32(T[4], idx, T[5]);
    const __m512i p3 = _mm512_permutex2var_epi32(T[6], idx, T[7]);
    const __m512i p4 = _mm512_permutex2var_epi32(T[8], idx, T[9]);
    const __m512i p5 = _mm512_permutex2var_epi32(T[10], idx, T[11]);
    const __m512i p6 = _mm512_permutex2var_epi32(T[12], idx, T[13]);
    const __m512i p7 = _mm512_permutex2var_epi32(T[14], idx, T[15]);
    const __mmask16 b5 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    const __mmask16 b6 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(64));
    const __mmask16 b7 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(128));
    const __m512i q01 = _mm512_mask_blend_epi32(b5, p0, p1), q23 = _mm512_mask_blend_epi32(b5, p2, p3);
    const __m512i q45 = _mm512_mask_blend_epi32(b5, p4, p5), q67 = _mm512_mask_blend_epi32(b5, p6, p7);
    const __m512i lo = _mm512_mask_blend_epi32(b6, q01, q23), hi = _mm512_mask_blend_epi32(b6, q45, q67);
    return _mm512_mask_blend_epi32(b7, lo, hi);
}

#if defined(__AVX512VNNI__)
// VNNI: grid values + 128 (unsigned) . q, starting from -128 * sum(q) of the block (8 bsums in lanes 0..7)
#define MOSAIC_VQ_BIAS(T) _mm512_xor_si512(T, _mm512_set1_epi8((char) 0x80))
#define MOSAIC_VQ_DOT_INIT(yb, i) _mm512_inserti64x4(_mm512_setzero_si512(), \
    _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *) ((yb)->bsums + 8 * ((i) & 1)))), 7)), 0)
#define MOSAIC_VQ_DOT64(acc, w, q) _mm512_dpbusd_epi32(acc, w, _mm512_loadu_si512(q))
#else
#define MOSAIC_VQ_BIAS(T) (T)
#define MOSAIC_VQ_DOT_INIT(yb, i) _mm512_setzero_si512()
#define MOSAIC_VQ_DOT64(acc, w, q) mosaic_q1_dot64(acc, w, q)
#endif

static float mosaic_q2v_dot_avx512(int nb, const block_mosaic_q2_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    __m512i T[16];
    for (int t = 0; t < 16; ++t) {
        T[t] = MOSAIC_VQ_BIAS(_mm512_loadu_si512((const void *) (mosaic_q2_v128_grid + 64 * t)));
    }
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q2_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q2_V128) % QK_K;
        const __m512i i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) x[i].qs));
        const __m512i i1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (x[i].qs + 16)));
        __m512i isum = MOSAIC_VQ_DOT64(MOSAIC_VQ_DOT_INIT(yb, i), mosaic_q2v_lookup16(i0, T), q);
        isum = MOSAIC_VQ_DOT64(isum, mosaic_q2v_lookup16(i1, T), q + 64);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm512_cvtepi32_ps(isum), acc);
    }
    return _mm512_reduce_add_ps(acc) * (1.0f / MOSAIC_Q2_V128_GRID_SCALE);
}

// 16 six-bit indices (4 triples from byte b of v) -> 16 dwords
static inline __m512i mosaic_v_idx16(__m128i v, __m512i ctrl) {
    const __m512i g = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(v), ctrl);
    return _mm512_and_si512(_mm512_srlv_epi32(g, _mm512_set4_epi32(18, 12, 6, 0)), _mm512_set1_epi32(0x3F));
}

// 32 indices -> 32 codebook pairs (64 weights in order): one 64-entry 16-bit permute
static inline __m512i mosaic_q3v_lookup32(__m512i ia, __m512i ib, __m512i T0, __m512i T1) {
    const __m512i iw = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(ia)), _mm512_cvtepi32_epi16(ib), 1);
    return _mm512_permutex2var_epi16(T0, iw, T1);
}

static float mosaic_q3v_dot_avx512(int nb, const block_mosaic_q3_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    const __m512i T0 = MOSAIC_VQ_BIAS(_mm512_loadu_si512((const void *) (mosaic_q3_v128_grid +  0)));   // entries  0..31
    const __m512i T1 = MOSAIC_VQ_BIAS(_mm512_loadu_si512((const void *) (mosaic_q3_v128_grid + 64)));   // entries 32..63
    // (_mm512_set_epi8 lists bytes from the highest down)
#define MQ3_L(b) -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0
    const __m512i c0 = _mm512_set_epi8(MQ3_L(9), MQ3_L(6), MQ3_L(3), MQ3_L(0));
    const __m512i c4 = _mm512_set_epi8(MQ3_L(13), MQ3_L(10), MQ3_L(7), MQ3_L(4));
#undef MQ3_L
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q3_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q3_V128) % QK_K;
        const uint8_t * qs = x[i].qs;
        // index bytes 0..11 | 12..23 | 24..35 | 36..47, loaded without reading past the block
        const __m512i a0 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs +  0)), c0);
        const __m512i a1 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs +  8)), c4);
        const __m512i a2 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs + 24)), c0);
        const __m512i a3 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs + 32)), c4);
        __m512i isum = MOSAIC_VQ_DOT64(MOSAIC_VQ_DOT_INIT(yb, i), mosaic_q3v_lookup32(a0, a1, T0, T1), q);
        isum = MOSAIC_VQ_DOT64(isum, mosaic_q3v_lookup32(a2, a3, T0, T1), q + 64);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm512_cvtepi32_ps(isum), acc);
    }
    return _mm512_reduce_add_ps(acc) * (1.0f / MOSAIC_Q3_V128_GRID_SCALE);
}
#elif defined(__AVX2__)
static float mosaic_q2v_dot_avx2(int nb, const block_mosaic_q2_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    const int32_t * G = (const int32_t *) mosaic_q2_v128_grid;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q2_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q2_V128) % QK_K;
        const uint8_t * s = x[i].qs;
        __m256i isum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k, s += 8) {
            const __m256i w = _mm256_setr_epi32(G[s[0]], G[s[1]], G[s[2]], G[s[3]], G[s[4]], G[s[5]], G[s[6]], G[s[7]]);
            isum = mosaic_q1_dot32(isum, w, q + 32 * k);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm256_cvtepi32_ps(isum), acc);
    }
    return mosaic_hsum_ps(acc) * (1.0f / MOSAIC_Q2_V128_GRID_SCALE);
}

// pair p = i_a | i_b << 6 of two consecutive Q3_V128 indices -> the 4 int8 weights they decode to (little-endian)
static const uint32_t mosaic_q3_v128_pairs[4096] = {
    0xdd85dd85, 0xdd85158a, 0xdd854b93, 0xdd85a5a6, 0xdd85f2a7, 0xdd85d0ad, 0xdd850fb0, 0xdd8531b2,
    0xdd8559c0, 0xdd85f3c3, 0xdd85d8c8, 0xdd8521c9, 0xdd85b9ca, 0xdd850acb, 0xdd8540d2, 0xdd858ed9,
    0xdd857ed9, 0xdd85e7dc, 0xdd85fddd, 0xdd852bdf, 0xdd85cde0, 0xdd8515e0, 0xdd85b1e8, 0xdd855bed,
    0xdd853ef0, 0xdd85f4f1, 0xdd850af1, 0xdd85def2, 0xdd8524f3, 0xdd85c6f9, 0xdd850102, 0xdd851802,
    0xdd85a804, 0xdd85ed05, 0xdd853008, 0xdd85d909, 0xdd854b09, 0xdd85850e, 0xdd857610, 0xdd85c412,
    0xdd850d13, 0xdd85fa17, 0xdd852119, 0xdd85e41a, 0xdd853822, 0xdd85b124, 0xdd855424, 0xdd850b27,
    0xdd85d328, 0xdd85f22c, 0xdd852132, 0xdd85053d, 0xdd85e53e, 0xdd85953f, 0xdd85c33f, 0xdd853e40,
    0xdd856a44, 0xdd851e4e, 0xdd85fb56, 0xdd85da58, 0xdd85b467, 0xdd854369, 0xdd851672, 0xdd85e87d,
    0x158add85, 0x158a158a, 0x158a4b93, 0x158aa5a6, 0x158af2a7, 0x158ad0ad, 0x158a0fb0, 0x158a31b2,
    0x158a59c0, 0x158af3c3, 0x158ad8c8, 0x158a21c9, 0x158ab9ca, 0x158a0acb, 0x158a40d2, 0x158a8ed9,
    0x158a7ed9, 0x158ae7dc, 0x158afddd, 0x158a2bdf, 0x158acde0, 0x158a15e0, 0x158ab1e8, 0x158a5bed,
    0x158a3ef0, 0x158af4f1, 0x158a0af1, 0x158adef2, 0x158a24f3, 0x158ac6f9, 0x158a0102, 0x158a1802,
    0x158aa804, 0x158aed05, 0x158a3008, 0x158ad909, 0x158a4b09, 0x158a850e, 0x158a7610, 0x158ac412,
    0x158a0d13, 0x158afa17, 0x158a2119, 0x158ae41a, 0x158a3822, 0x158ab124, 0x158a5424, 0x158a0b27,
    0x158ad328, 0x158af22c, 0x158a2132, 0x158a053d, 0x158ae53e, 0x158a953f, 0x158ac33f, 0x158a3e40,
    0x158a6a44, 0x158a1e4e, 0x158afb56, 0x158ada58, 0x158ab467, 0x158a4369, 0x158a1672, 0x158ae87d,
    0x4b93dd85, 0x4b93158a, 0x4b934b93, 0x4b93a5a6, 0x4b93f2a7, 0x4b93d0ad, 0x4b930fb0, 0x4b9331b2,
    0x4b9359c0, 0x4b93f3c3, 0x4b93d8c8, 0x4b9321c9, 0x4b93b9ca, 0x4b930acb, 0x4b9340d2, 0x4b938ed9,
    0x4b937ed9, 0x4b93e7dc, 0x4b93fddd, 0x4b932bdf, 0x4b93cde0, 0x4b9315e0, 0x4b93b1e8, 0x4b935bed,
    0x4b933ef0, 0x4b93f4f1, 0x4b930af1, 0x4b93def2, 0x4b9324f3, 0x4b93c6f9, 0x4b930102, 0x4b931802,
    0x4b93a804, 0x4b93ed05, 0x4b933008, 0x4b93d909, 0x4b934b09, 0x4b93850e, 0x4b937610, 0x4b93c412,
    0x4b930d13, 0x4b93fa17, 0x4b932119, 0x4b93e41a, 0x4b933822, 0x4b93b124, 0x4b935424, 0x4b930b27,
    0x4b93d328, 0x4b93f22c, 0x4b932132, 0x4b93053d, 0x4b93e53e, 0x4b93953f, 0x4b93c33f, 0x4b933e40,
    0x4b936a44, 0x4b931e4e, 0x4b93fb56, 0x4b93da58, 0x4b93b467, 0x4b934369, 0x4b931672, 0x4b93e87d,
    0xa5a6dd85, 0xa5a6158a, 0xa5a64b93, 0xa5a6a5a6, 0xa5a6f2a7, 0xa5a6d0ad, 0xa5a60fb0, 0xa5a631b2,
    0xa5a659c0, 0xa5a6f3c3, 0xa5a6d8c8, 0xa5a621c9, 0xa5a6b9ca, 0xa5a60acb, 0xa5a640d2, 0xa5a68ed9,
    0xa5a67ed9, 0xa5a6e7dc, 0xa5a6fddd, 0xa5a62bdf, 0xa5a6cde0, 0xa5a615e0, 0xa5a6b1e8, 0xa5a65bed,
    0xa5a63ef0, 0xa5a6f4f1, 0xa5a60af1, 0xa5a6def2, 0xa5a624f3, 0xa5a6c6f9, 0xa5a60102, 0xa5a61802,
    0xa5a6a804, 0xa5a6ed05, 0xa5a63008, 0xa5a6d909, 0xa5a64b09, 0xa5a6850e, 0xa5a67610, 0xa5a6c412,
    0xa5a60d13, 0xa5a6fa17, 0xa5a62119, 0xa5a6e41a, 0xa5a63822, 0xa5a6b124, 0xa5a65424, 0xa5a60b27,
    0xa5a6d328, 0xa5a6f22c, 0xa5a62132, 0xa5a6053d, 0xa5a6e53e, 0xa5a6953f, 0xa5a6c33f, 0xa5a63e40,
    0xa5a66a44, 0xa5a61e4e, 0xa5a6fb56, 0xa5a6da58, 0xa5a6b467, 0xa5a64369, 0xa5a61672, 0xa5a6e87d,
    0xf2a7dd85, 0xf2a7158a, 0xf2a74b93, 0xf2a7a5a6, 0xf2a7f2a7, 0xf2a7d0ad, 0xf2a70fb0, 0xf2a731b2,
    0xf2a759c0, 0xf2a7f3c3, 0xf2a7d8c8, 0xf2a721c9, 0xf2a7b9ca, 0xf2a70acb, 0xf2a740d2, 0xf2a78ed9,
    0xf2a77ed9, 0xf2a7e7dc, 0xf2a7fddd, 0xf2a72bdf, 0xf2a7cde0, 0xf2a715e0, 0xf2a7b1e8, 0xf2a75bed,
    0xf2a73ef0, 0xf2a7f4f1, 0xf2a70af1, 0xf2a7def2, 0xf2a724f3, 0xf2a7c6f9, 0xf2a70102, 0xf2a71802,
    0xf2a7a804, 0xf2a7ed05, 0xf2a73008, 0xf2a7d909, 0xf2a74b09, 0xf2a7850e, 0xf2a77610, 0xf2a7c412,
    0xf2a70d13, 0xf2a7fa17, 0xf2a72119, 0xf2a7e41a, 0xf2a73822, 0xf2a7b124, 0xf2a75424, 0xf2a70b27,
    0xf2a7d328, 0xf2a7f22c, 0xf2a72132, 0xf2a7053d, 0xf2a7e53e, 0xf2a7953f, 0xf2a7c33f, 0xf2a73e40,
    0xf2a76a44, 0xf2a71e4e, 0xf2a7fb56, 0xf2a7da58, 0xf2a7b467, 0xf2a74369, 0xf2a71672, 0xf2a7e87d,
    0xd0addd85, 0xd0ad158a, 0xd0ad4b93, 0xd0ada5a6, 0xd0adf2a7, 0xd0add0ad, 0xd0ad0fb0, 0xd0ad31b2,
    0xd0ad59c0, 0xd0adf3c3, 0xd0add8c8, 0xd0ad21c9, 0xd0adb9ca, 0xd0ad0acb, 0xd0ad40d2, 0xd0ad8ed9,
    0xd0ad7ed9, 0xd0ade7dc, 0xd0adfddd, 0xd0ad2bdf, 0xd0adcde0, 0xd0ad15e0, 0xd0adb1e8, 0xd0ad5bed,
    0xd0ad3ef0, 0xd0adf4f1, 0xd0ad0af1, 0xd0addef2, 0xd0ad24f3, 0xd0adc6f9, 0xd0ad0102, 0xd0ad1802,
    0xd0ada804, 0xd0aded05, 0xd0ad3008, 0xd0add909, 0xd0ad4b09, 0xd0ad850e, 0xd0ad7610, 0xd0adc412,
    0xd0ad0d13, 0xd0adfa17, 0xd0ad2119, 0xd0ade41a, 0xd0ad3822, 0xd0adb124, 0xd0ad5424, 0xd0ad0b27,
    0xd0add328, 0xd0adf22c, 0xd0ad2132, 0xd0ad053d, 0xd0ade53e, 0xd0ad953f, 0xd0adc33f, 0xd0ad3e40,
    0xd0ad6a44, 0xd0ad1e4e, 0xd0adfb56, 0xd0adda58, 0xd0adb467, 0xd0ad4369, 0xd0ad1672, 0xd0ade87d,
    0x0fb0dd85, 0x0fb0158a, 0x0fb04b93, 0x0fb0a5a6, 0x0fb0f2a7, 0x0fb0d0ad, 0x0fb00fb0, 0x0fb031b2,
    0x0fb059c0, 0x0fb0f3c3, 0x0fb0d8c8, 0x0fb021c9, 0x0fb0b9ca, 0x0fb00acb, 0x0fb040d2, 0x0fb08ed9,
    0x0fb07ed9, 0x0fb0e7dc, 0x0fb0fddd, 0x0fb02bdf, 0x0fb0cde0, 0x0fb015e0, 0x0fb0b1e8, 0x0fb05bed,
    0x0fb03ef0, 0x0fb0f4f1, 0x0fb00af1, 0x0fb0def2, 0x0fb024f3, 0x0fb0c6f9, 0x0fb00102, 0x0fb01802,
    0x0fb0a804, 0x0fb0ed05, 0x0fb03008, 0x0fb0d909, 0x0fb04b09, 0x0fb0850e, 0x0fb07610, 0x0fb0c412,
    0x0fb00d13, 0x0fb0fa17, 0x0fb02119, 0x0fb0e41a, 0x0fb03822, 0x0fb0b124, 0x0fb05424, 0x0fb00b27,
    0x0fb0d328, 0x0fb0f22c, 0x0fb02132, 0x0fb0053d, 0x0fb0e53e, 0x0fb0953f, 0x0fb0c33f, 0x0fb03e40,
    0x0fb06a44, 0x0fb01e4e, 0x0fb0fb56, 0x0fb0da58, 0x0fb0b467, 0x0fb04369, 0x0fb01672, 0x0fb0e87d,
    0x31b2dd85, 0x31b2158a, 0x31b24b93, 0x31b2a5a6, 0x31b2f2a7, 0x31b2d0ad, 0x31b20fb0, 0x31b231b2,
    0x31b259c0, 0x31b2f3c3, 0x31b2d8c8, 0x31b221c9, 0x31b2b9ca, 0x31b20acb, 0x31b240d2, 0x31b28ed9,
    0x31b27ed9, 0x31b2e7dc, 0x31b2fddd, 0x31b22bdf, 0x31b2cde0, 0x31b215e0, 0x31b2b1e8, 0x31b25bed,
    0x31b23ef0, 0x31b2f4f1, 0x31b20af1, 0x31b2def2, 0x31b224f3, 0x31b2c6f9, 0x31b20102, 0x31b21802,
    0x31b2a804, 0x31b2ed05, 0x31b23008, 0x31b2d909, 0x31b24b09, 0x31b2850e, 0x31b27610, 0x31b2c412,
    0x31b20d13, 0x31b2fa17, 0x31b22119, 0x31b2e41a, 0x31b23822, 0x31b2b124, 0x31b25424, 0x31b20b27,
    0x31b2d328, 0x31b2f22c, 0x31b22132, 0x31b2053d, 0x31b2e53e, 0x31b2953f, 0x31b2c33f, 0x31b23e40,
    0x31b26a44, 0x31b21e4e, 0x31b2fb56, 0x31b2da58, 0x31b2b467, 0x31b24369, 0x31b21672, 0x31b2e87d,
    0x59c0dd85, 0x59c0158a, 0x59c04b93, 0x59c0a5a6, 0x59c0f2a7, 0x59c0d0ad, 0x59c00fb0, 0x59c031b2,
    0x59c059c0, 0x59c0f3c3, 0x59c0d8c8, 0x59c021c9, 0x59c0b9ca, 0x59c00acb, 0x59c040d2, 0x59c08ed9,
    0x59c07ed9, 0x59c0e7dc, 0x59c0fddd, 0x59c02bdf, 0x59c0cde0, 0x59c015e0, 0x59c0b1e8, 0x59c05bed,
    0x59c03ef0, 0x59c0f4f1, 0x59c00af1, 0x59c0def2, 0x59c024f3, 0x59c0c6f9, 0x59c00102, 0x59c01802,
    0x59c0a804, 0x59c0ed05, 0x59c03008, 0x59c0d909, 0x59c04b09, 0x59c0850e, 0x59c07610, 0x59c0c412,
    0x59c00d13, 0x59c0fa17, 0x59c02119, 0x59c0e41a, 0x59c03822, 0x59c0b124, 0x59c05424, 0x59c00b27,
    0x59c0d328, 0x59c0f22c, 0x59c02132, 0x59c0053d, 0x59c0e53e, 0x59c0953f, 0x59c0c33f, 0x59c03e40,
    0x59c06a44, 0x59c01e4e, 0x59c0fb56, 0x59c0da58, 0x59c0b467, 0x59c04369, 0x59c01672, 0x59c0e87d,
    0xf3c3dd85, 0xf3c3158a, 0xf3c34b93, 0xf3c3a5a6, 0xf3c3f2a7, 0xf3c3d0ad, 0xf3c30fb0, 0xf3c331b2,
    0xf3c359c0, 0xf3c3f3c3, 0xf3c3d8c8, 0xf3c321c9, 0xf3c3b9ca, 0xf3c30acb, 0xf3c340d2, 0xf3c38ed9,
    0xf3c37ed9, 0xf3c3e7dc, 0xf3c3fddd, 0xf3c32bdf, 0xf3c3cde0, 0xf3c315e0, 0xf3c3b1e8, 0xf3c35bed,
    0xf3c33ef0, 0xf3c3f4f1, 0xf3c30af1, 0xf3c3def2, 0xf3c324f3, 0xf3c3c6f9, 0xf3c30102, 0xf3c31802,
    0xf3c3a804, 0xf3c3ed05, 0xf3c33008, 0xf3c3d909, 0xf3c34b09, 0xf3c3850e, 0xf3c37610, 0xf3c3c412,
    0xf3c30d13, 0xf3c3fa17, 0xf3c32119, 0xf3c3e41a, 0xf3c33822, 0xf3c3b124, 0xf3c35424, 0xf3c30b27,
    0xf3c3d328, 0xf3c3f22c, 0xf3c32132, 0xf3c3053d, 0xf3c3e53e, 0xf3c3953f, 0xf3c3c33f, 0xf3c33e40,
    0xf3c36a44, 0xf3c31e4e, 0xf3c3fb56, 0xf3c3da58, 0xf3c3b467, 0xf3c34369, 0xf3c31672, 0xf3c3e87d,
    0xd8c8dd85, 0xd8c8158a, 0xd8c84b93, 0xd8c8a5a6, 0xd8c8f2a7, 0xd8c8d0ad, 0xd8c80fb0, 0xd8c831b2,
    0xd8c859c0, 0xd8c8f3c3, 0xd8c8d8c8, 0xd8c821c9, 0xd8c8b9ca, 0xd8c80acb, 0xd8c840d2, 0xd8c88ed9,
    0xd8c87ed9, 0xd8c8e7dc, 0xd8c8fddd, 0xd8c82bdf, 0xd8c8cde0, 0xd8c815e0, 0xd8c8b1e8, 0xd8c85bed,
    0xd8c83ef0, 0xd8c8f4f1, 0xd8c80af1, 0xd8c8def2, 0xd8c824f3, 0xd8c8c6f9, 0xd8c80102, 0xd8c81802,
    0xd8c8a804, 0xd8c8ed05, 0xd8c83008, 0xd8c8d909, 0xd8c84b09, 0xd8c8850e, 0xd8c87610, 0xd8c8c412,
    0xd8c80d13, 0xd8c8fa17, 0xd8c82119, 0xd8c8e41a, 0xd8c83822, 0xd8c8b124, 0xd8c85424, 0xd8c80b27,
    0xd8c8d328, 0xd8c8f22c, 0xd8c82132, 0xd8c8053d, 0xd8c8e53e, 0xd8c8953f, 0xd8c8c33f, 0xd8c83e40,
    0xd8c86a44, 0xd8c81e4e, 0xd8c8fb56, 0xd8c8da58, 0xd8c8b467, 0xd8c84369, 0xd8c81672, 0xd8c8e87d,
    0x21c9dd85, 0x21c9158a, 0x21c94b93, 0x21c9a5a6, 0x21c9f2a7, 0x21c9d0ad, 0x21c90fb0, 0x21c931b2,
    0x21c959c0, 0x21c9f3c3, 0x21c9d8c8, 0x21c921c9, 0x21c9b9ca, 0x21c90acb, 0x21c940d2, 0x21c98ed9,
    0x21c97ed9, 0x21c9e7dc, 0x21c9fddd, 0x21c92bdf, 0x21c9cde0, 0x21c915e0, 0x21c9b1e8, 0x21c95bed,
    0x21c93ef0, 0x21c9f4f1, 0x21c90af1, 0x21c9def2, 0x21c924f3, 0x21c9c6f9, 0x21c90102, 0x21c91802,
    0x21c9a804, 0x21c9ed05, 0x21c93008, 0x21c9d909, 0x21c94b09, 0x21c9850e, 0x21c97610, 0x21c9c412,
    0x21c90d13, 0x21c9fa17, 0x21c92119, 0x21c9e41a, 0x21c93822, 0x21c9b124, 0x21c95424, 0x21c90b27,
    0x21c9d328, 0x21c9f22c, 0x21c92132, 0x21c9053d, 0x21c9e53e, 0x21c9953f, 0x21c9c33f, 0x21c93e40,
    0x21c96a44, 0x21c91e4e, 0x21c9fb56, 0x21c9da58, 0x21c9b467, 0x21c94369, 0x21c91672, 0x21c9e87d,
    0xb9cadd85, 0xb9ca158a, 0xb9ca4b93, 0xb9caa5a6, 0xb9caf2a7, 0xb9cad0ad, 0xb9ca0fb0, 0xb9ca31b2,
    0xb9ca59c0, 0xb9caf3c3, 0xb9cad8c8, 0xb9ca21c9, 0xb9cab9ca, 0xb9ca0acb, 0xb9ca40d2, 0xb9ca8ed9,
    0xb9ca7ed9, 0xb9cae7dc, 0xb9cafddd, 0xb9ca2bdf, 0xb9cacde0, 0xb9ca15e0, 0xb9cab1e8, 0xb9ca5bed,
    0xb9ca3ef0, 0xb9caf4f1, 0xb9ca0af1, 0xb9cadef2, 0xb9ca24f3, 0xb9cac6f9, 0xb9ca0102, 0xb9ca1802,
    0xb9caa804, 0xb9caed05, 0xb9ca3008, 0xb9cad909, 0xb9ca4b09, 0xb9ca850e, 0xb9ca7610, 0xb9cac412,
    0xb9ca0d13, 0xb9cafa17, 0xb9ca2119, 0xb9cae41a, 0xb9ca3822, 0xb9cab124, 0xb9ca5424, 0xb9ca0b27,
    0xb9cad328, 0xb9caf22c, 0xb9ca2132, 0xb9ca053d, 0xb9cae53e, 0xb9ca953f, 0xb9cac33f, 0xb9ca3e40,
    0xb9ca6a44, 0xb9ca1e4e, 0xb9cafb56, 0xb9cada58, 0xb9cab467, 0xb9ca4369, 0xb9ca1672, 0xb9cae87d,
    0x0acbdd85, 0x0acb158a, 0x0acb4b93, 0x0acba5a6, 0x0acbf2a7, 0x0acbd0ad, 0x0acb0fb0, 0x0acb31b2,
    0x0acb59c0, 0x0acbf3c3, 0x0acbd8c8, 0x0acb21c9, 0x0acbb9ca, 0x0acb0acb, 0x0acb40d2, 0x0acb8ed9,
    0x0acb7ed9, 0x0acbe7dc, 0x0acbfddd, 0x0acb2bdf, 0x0acbcde0, 0x0acb15e0, 0x0acbb1e8, 0x0acb5bed,
    0x0acb3ef0, 0x0acbf4f1, 0x0acb0af1, 0x0acbdef2, 0x0acb24f3, 0x0acbc6f9, 0x0acb0102, 0x0acb1802,
    0x0acba804, 0x0acbed05, 0x0acb3008, 0x0acbd909, 0x0acb4b09, 0x0acb850e, 0x0acb7610, 0x0acbc412,
    0x0acb0d13, 0x0acbfa17, 0x0acb2119, 0x0acbe41a, 0x0acb3822, 0x0acbb124, 0x0acb5424, 0x0acb0b27,
    0x0acbd328, 0x0acbf22c, 0x0acb2132, 0x0acb053d, 0x0acbe53e, 0x0acb953f, 0x0acbc33f, 0x0acb3e40,
    0x0acb6a44, 0x0acb1e4e, 0x0acbfb56, 0x0acbda58, 0x0acbb467, 0x0acb4369, 0x0acb1672, 0x0acbe87d,
    0x40d2dd85, 0x40d2158a, 0x40d24b93, 0x40d2a5a6, 0x40d2f2a7, 0x40d2d0ad, 0x40d20fb0, 0x40d231b2,
    0x40d259c0, 0x40d2f3c3, 0x40d2d8c8, 0x40d221c9, 0x40d2b9ca, 0x40d20acb, 0x40d240d2, 0x40d28ed9,
    0x40d27ed9, 0x40d2e7dc, 0x40d2fddd, 0x40d22bdf, 0x40d2cde0, 0x40d215e0, 0x40d2b1e8, 0x40d25bed,
    0x40d23ef0, 0x40d2f4f1, 0x40d20af1, 0x40d2def2, 0x40d224f3, 0x40d2c6f9, 0x40d20102, 0x40d21802,
    0x40d2a804, 0x40d2ed05, 0x40d23008, 0x40d2d909, 0x40d24b09, 0x40d2850e, 0x40d27610, 0x40d2c412,
    0x40d20d13, 0x40d2fa17, 0x40d22119, 0x40d2e41a, 0x40d23822, 0x40d2b124, 0x40d25424, 0x40d20b27,
    0x40d2d328, 0x40d2f22c, 0x40d22132, 0x40d2053d, 0x40d2e53e, 0x40d2953f, 0x40d2c33f, 0x40d23e40,
    0x40d26a44, 0x40d21e4e, 0x40d2fb56, 0x40d2da58, 0x40d2b467, 0x40d24369, 0x40d21672, 0x40d2e87d,
    0x8ed9dd85, 0x8ed9158a, 0x8ed94b93, 0x8ed9a5a6, 0x8ed9f2a7, 0x8ed9d0ad, 0x8ed90fb0, 0x8ed931b2,
    0x8ed959c0, 0x8ed9f3c3, 0x8ed9d8c8, 0x8ed921c9, 0x8ed9b9ca, 0x8ed90acb, 0x8ed940d2, 0x8ed98ed9,
    0x8ed97ed9, 0x8ed9e7dc, 0x8ed9fddd, 0x8ed92bdf, 0x8ed9cde0, 0x8ed915e0, 0x8ed9b1e8, 0x8ed95bed,
    0x8ed93ef0, 0x8ed9f4f1, 0x8ed90af1, 0x8ed9def2, 0x8ed924f3, 0x8ed9c6f9, 0x8ed90102, 0x8ed91802,
    0x8ed9a804, 0x8ed9ed05, 0x8ed93008, 0x8ed9d909, 0x8ed94b09, 0x8ed9850e, 0x8ed97610, 0x8ed9c412,
    0x8ed90d13, 0x8ed9fa17, 0x8ed92119, 0x8ed9e41a, 0x8ed93822, 0x8ed9b124, 0x8ed95424, 0x8ed90b27,
    0x8ed9d328, 0x8ed9f22c, 0x8ed92132, 0x8ed9053d, 0x8ed9e53e, 0x8ed9953f, 0x8ed9c33f, 0x8ed93e40,
    0x8ed96a44, 0x8ed91e4e, 0x8ed9fb56, 0x8ed9da58, 0x8ed9b467, 0x8ed94369, 0x8ed91672, 0x8ed9e87d,
    0x7ed9dd85, 0x7ed9158a, 0x7ed94b93, 0x7ed9a5a6, 0x7ed9f2a7, 0x7ed9d0ad, 0x7ed90fb0, 0x7ed931b2,
    0x7ed959c0, 0x7ed9f3c3, 0x7ed9d8c8, 0x7ed921c9, 0x7ed9b9ca, 0x7ed90acb, 0x7ed940d2, 0x7ed98ed9,
    0x7ed97ed9, 0x7ed9e7dc, 0x7ed9fddd, 0x7ed92bdf, 0x7ed9cde0, 0x7ed915e0, 0x7ed9b1e8, 0x7ed95bed,
    0x7ed93ef0, 0x7ed9f4f1, 0x7ed90af1, 0x7ed9def2, 0x7ed924f3, 0x7ed9c6f9, 0x7ed90102, 0x7ed91802,
    0x7ed9a804, 0x7ed9ed05, 0x7ed93008, 0x7ed9d909, 0x7ed94b09, 0x7ed9850e, 0x7ed97610, 0x7ed9c412,
    0x7ed90d13, 0x7ed9fa17, 0x7ed92119, 0x7ed9e41a, 0x7ed93822, 0x7ed9b124, 0x7ed95424, 0x7ed90b27,
    0x7ed9d328, 0x7ed9f22c, 0x7ed92132, 0x7ed9053d, 0x7ed9e53e, 0x7ed9953f, 0x7ed9c33f, 0x7ed93e40,
    0x7ed96a44, 0x7ed91e4e, 0x7ed9fb56, 0x7ed9da58, 0x7ed9b467, 0x7ed94369, 0x7ed91672, 0x7ed9e87d,
    0xe7dcdd85, 0xe7dc158a, 0xe7dc4b93, 0xe7dca5a6, 0xe7dcf2a7, 0xe7dcd0ad, 0xe7dc0fb0, 0xe7dc31b2,
    0xe7dc59c0, 0xe7dcf3c3, 0xe7dcd8c8, 0xe7dc21c9, 0xe7dcb9ca, 0xe7dc0acb, 0xe7dc40d2, 0xe7dc8ed9,
    0xe7dc7ed9, 0xe7dce7dc, 0xe7dcfddd, 0xe7dc2bdf, 0xe7dccde0, 0xe7dc15e0, 0xe7dcb1e8, 0xe7dc5bed,
    0xe7dc3ef0, 0xe7dcf4f1, 0xe7dc0af1, 0xe7dcdef2, 0xe7dc24f3, 0xe7dcc6f9, 0xe7dc0102, 0xe7dc1802,
    0xe7dca804, 0xe7dced05, 0xe7dc3008, 0xe7dcd909, 0xe7dc4b09, 0xe7dc850e, 0xe7dc7610, 0xe7dcc412,
    0xe7dc0d13, 0xe7dcfa17, 0xe7dc2119, 0xe7dce41a, 0xe7dc3822, 0xe7dcb124, 0xe7dc5424, 0xe7dc0b27,
    0xe7dcd328, 0xe7dcf22c, 0xe7dc2132, 0xe7dc053d, 0xe7dce53e, 0xe7dc953f, 0xe7dcc33f, 0xe7dc3e40,
    0xe7dc6a44, 0xe7dc1e4e, 0xe7dcfb56, 0xe7dcda58, 0xe7dcb467, 0xe7dc4369, 0xe7dc1672, 0xe7dce87d,
    0xfddddd85, 0xfddd158a, 0xfddd4b93, 0xfddda5a6, 0xfdddf2a7, 0xfdddd0ad, 0xfddd0fb0, 0xfddd31b2,
    0xfddd59c0, 0xfdddf3c3, 0xfdddd8c8, 0xfddd21c9, 0xfdddb9ca, 0xfddd0acb, 0xfddd40d2, 0xfddd8ed9,
    0xfddd7ed9, 0xfddde7dc, 0xfdddfddd, 0xfddd2bdf, 0xfdddcde0, 0xfddd15e0, 0xfdddb1e8, 0xfddd5bed,
    0xfddd3ef0, 0xfdddf4f1, 0xfddd0af1, 0xfddddef2, 0xfddd24f3, 0xfdddc6f9, 0xfddd0102, 0xfddd1802,
    0xfddda804, 0xfddded05, 0xfddd3008, 0xfdddd909, 0xfddd4b09, 0xfddd850e, 0xfddd7610, 0xfdddc412,
    0xfddd0d13, 0xfdddfa17, 0xfddd2119, 0xfddde41a, 0xfddd3822, 0xfdddb124, 0xfddd5424, 0xfddd0b27,
    0xfdddd328, 0xfdddf22c, 0xfddd2132, 0xfddd053d, 0xfddde53e, 0xfddd953f, 0xfdddc33f, 0xfddd3e40,
    0xfddd6a44, 0xfddd1e4e, 0xfdddfb56, 0xfdddda58, 0xfdddb467, 0xfddd4369, 0xfddd1672, 0xfddde87d,
    0x2bdfdd85, 0x2bdf158a, 0x2bdf4b93, 0x2bdfa5a6, 0x2bdff2a7, 0x2bdfd0ad, 0x2bdf0fb0, 0x2bdf31b2,
    0x2bdf59c0, 0x2bdff3c3, 0x2bdfd8c8, 0x2bdf21c9, 0x2bdfb9ca, 0x2bdf0acb, 0x2bdf40d2, 0x2bdf8ed9,
    0x2bdf7ed9, 0x2bdfe7dc, 0x2bdffddd, 0x2bdf2bdf, 0x2bdfcde0, 0x2bdf15e0, 0x2bdfb1e8, 0x2bdf5bed,
    0x2bdf3ef0, 0x2bdff4f1, 0x2bdf0af1, 0x2bdfdef2, 0x2bdf24f3, 0x2bdfc6f9, 0x2bdf0102, 0x2bdf1802,
    0x2bdfa804, 0x2bdfed05, 0x2bdf3008, 0x2bdfd909, 0x2bdf4b09, 0x2bdf850e, 0x2bdf7610, 0x2bdfc412,
    0x2bdf0d13, 0x2bdffa17, 0x2bdf2119, 0x2bdfe41a, 0x2bdf3822, 0x2bdfb124, 0x2bdf5424, 0x2bdf0b27,
    0x2bdfd328, 0x2bdff22c, 0x2bdf2132, 0x2bdf053d, 0x2bdfe53e, 0x2bdf953f, 0x2bdfc33f, 0x2bdf3e40,
    0x2bdf6a44, 0x2bdf1e4e, 0x2bdffb56, 0x2bdfda58, 0x2bdfb467, 0x2bdf4369, 0x2bdf1672, 0x2bdfe87d,
    0xcde0dd85, 0xcde0158a, 0xcde04b93, 0xcde0a5a6, 0xcde0f2a7, 0xcde0d0ad, 0xcde00fb0, 0xcde031b2,
    0xcde059c0, 0xcde0f3c3, 0xcde0d8c8, 0xcde021c9, 0xcde0b9ca, 0xcde00acb, 0xcde040d2, 0xcde08ed9,
    0xcde07ed9, 0xcde0e7dc, 0xcde0fddd, 0xcde02bdf, 0xcde0cde0, 0xcde015e0, 0xcde0b1e8, 0xcde05bed,
    0xcde03ef0, 0xcde0f4f1, 0xcde00af1, 0xcde0def2, 0xcde024f3, 0xcde0c6f9, 0xcde00102, 0xcde01802,
    0xcde0a804, 0xcde0ed05, 0xcde03008, 0xcde0d909, 0xcde04b09, 0xcde0850e, 0xcde07610, 0xcde0c412,
    0xcde00d13, 0xcde0fa17, 0xcde02119, 0xcde0e41a, 0xcde03822, 0xcde0b124, 0xcde05424, 0xcde00b27,
    0xcde0d328, 0xcde0f22c, 0xcde02132, 0xcde0053d, 0xcde0e53e, 0xcde0953f, 0xcde0c33f, 0xcde03e40,
    0xcde06a44, 0xcde01e4e, 0xcde0fb56, 0xcde0da58, 0xcde0b467, 0xcde04369, 0xcde01672, 0xcde0e87d,
    0x15e0dd85, 0x15e0158a, 0x15e04b93, 0x15e0a5a6, 0x15e0f2a7, 0x15e0d0ad, 0x15e00fb0, 0x15e031b2,
    0x15e059c0, 0x15e0f3c3, 0x15e0d8c8, 0x15e021c9, 0x15e0b9ca, 0x15e00acb, 0x15e040d2, 0x15e08ed9,
    0x15e07ed9, 0x15e0e7dc, 0x15e0fddd, 0x15e02bdf, 0x15e0cde0, 0x15e015e0, 0x15e0b1e8, 0x15e05bed,
    0x15e03ef0, 0x15e0f4f1, 0x15e00af1, 0x15e0def2, 0x15e024f3, 0x15e0c6f9, 0x15e00102, 0x15e01802,
    0x15e0a804, 0x15e0ed05, 0x15e03008, 0x15e0d909, 0x15e04b09, 0x15e0850e, 0x15e07610, 0x15e0c412,
    0x15e00d13, 0x15e0fa17, 0x15e02119, 0x15e0e41a, 0x15e03822, 0x15e0b124, 0x15e05424, 0x15e00b27,
    0x15e0d328, 0x15e0f22c, 0x15e02132, 0x15e0053d, 0x15e0e53e, 0x15e0953f, 0x15e0c33f, 0x15e03e40,
    0x15e06a44, 0x15e01e4e, 0x15e0fb56, 0x15e0da58, 0x15e0b467, 0x15e04369, 0x15e01672, 0x15e0e87d,
    0xb1e8dd85, 0xb1e8158a, 0xb1e84b93, 0xb1e8a5a6, 0xb1e8f2a7, 0xb1e8d0ad, 0xb1e80fb0, 0xb1e831b2,
    0xb1e859c0, 0xb1e8f3c3, 0xb1e8d8c8, 0xb1e821c9, 0xb1e8b9ca, 0xb1e80acb, 0xb1e840d2, 0xb1e88ed9,
    0xb1e87ed9, 0xb1e8e7dc, 0xb1e8fddd, 0xb1e82bdf, 0xb1e8cde0, 0xb1e815e0, 0xb1e8b1e8, 0xb1e85bed,
    0xb1e83ef0, 0xb1e8f4f1, 0xb1e80af1, 0xb1e8def2, 0xb1e824f3, 0xb1e8c6f9, 0xb1e80102, 0xb1e81802,
    0xb1e8a804, 0xb1e8ed05, 0xb1e83008, 0xb1e8d909, 0xb1e84b09, 0xb1e8850e, 0xb1e87610, 0xb1e8c412,
    0xb1e80d13, 0xb1e8fa17, 0xb1e82119, 0xb1e8e41a, 0xb1e83822, 0xb1e8b124, 0xb1e85424, 0xb1e80b27,
    0xb1e8d328, 0xb1e8f22c, 0xb1e82132, 0xb1e8053d, 0xb1e8e53e, 0xb1e8953f, 0xb1e8c33f, 0xb1e83e40,
    0xb1e86a44, 0xb1e81e4e, 0xb1e8fb56, 0xb1e8da58, 0xb1e8b467, 0xb1e84369, 0xb1e81672, 0xb1e8e87d,
    0x5beddd85, 0x5bed158a, 0x5bed4b93, 0x5beda5a6, 0x5bedf2a7, 0x5bedd0ad, 0x5bed0fb0, 0x5bed31b2,
    0x5bed59c0, 0x5bedf3c3, 0x5bedd8c8, 0x5bed21c9, 0x5bedb9ca, 0x5bed0acb, 0x5bed40d2, 0x5bed8ed9,
    0x5bed7ed9, 0x5bede7dc, 0x5bedfddd, 0x5bed2bdf, 0x5bedcde0, 0x5bed15e0, 0x5bedb1e8, 0x5bed5bed,
    0x5bed3ef0, 0x5bedf4f1, 0x5bed0af1, 0x5beddef2, 0x5bed24f3, 0x5bedc6f9, 0x5bed0102, 0x5bed1802,
    0x5beda804, 0x5beded05, 0x5bed3008, 0x5bedd909, 0x5bed4b09, 0x5bed850e, 0x5bed7610, 0x5bedc412,
    0x5bed0d13, 0x5bedfa17, 0x5bed2119, 0x5bede41a, 0x5bed3822, 0x5bedb124, 0x5bed5424, 0x5bed0b27,
    0x5bedd328, 0x5bedf22c, 0x5bed2132, 0x5bed053d, 0x5bede53e, 0x5bed953f, 0x5bedc33f, 0x5bed3e40,
    0x5bed6a44, 0x5bed1e4e, 0x5bedfb56, 0x5bedda58, 0x5bedb467, 0x5bed4369, 0x5bed1672, 0x5bede87d,
    0x3ef0dd85, 0x3ef0158a, 0x3ef04b93, 0x3ef0a5a6, 0x3ef0f2a7, 0x3ef0d0ad, 0x3ef00fb0, 0x3ef031b2,
    0x3ef059c0, 0x3ef0f3c3, 0x3ef0d8c8, 0x3ef021c9, 0x3ef0b9ca, 0x3ef00acb, 0x3ef040d2, 0x3ef08ed9,
    0x3ef07ed9, 0x3ef0e7dc, 0x3ef0fddd, 0x3ef02bdf, 0x3ef0cde0, 0x3ef015e0, 0x3ef0b1e8, 0x3ef05bed,
    0x3ef03ef0, 0x3ef0f4f1, 0x3ef00af1, 0x3ef0def2, 0x3ef024f3, 0x3ef0c6f9, 0x3ef00102, 0x3ef01802,
    0x3ef0a804, 0x3ef0ed05, 0x3ef03008, 0x3ef0d909, 0x3ef04b09, 0x3ef0850e, 0x3ef07610, 0x3ef0c412,
    0x3ef00d13, 0x3ef0fa17, 0x3ef02119, 0x3ef0e41a, 0x3ef03822, 0x3ef0b124, 0x3ef05424, 0x3ef00b27,
    0x3ef0d328, 0x3ef0f22c, 0x3ef02132, 0x3ef0053d, 0x3ef0e53e, 0x3ef0953f, 0x3ef0c33f, 0x3ef03e40,
    0x3ef06a44, 0x3ef01e4e, 0x3ef0fb56, 0x3ef0da58, 0x3ef0b467, 0x3ef04369, 0x3ef01672, 0x3ef0e87d,
    0xf4f1dd85, 0xf4f1158a, 0xf4f14b93, 0xf4f1a5a6, 0xf4f1f2a7, 0xf4f1d0ad, 0xf4f10fb0, 0xf4f131b2,
    0xf4f159c0, 0xf4f1f3c3, 0xf4f1d8c8, 0xf4f121c9, 0xf4f1b9ca, 0xf4f10acb, 0xf4f140d2, 0xf4f18ed9,
    0xf4f17ed9, 0xf4f1e7dc, 0xf4f1fddd, 0xf4f12bdf, 0xf4f1cde0, 0xf4f115e0, 0xf4f1b1e8, 0xf4f15bed,
    0xf4f13ef0, 0xf4f1f4f1, 0xf4f10af1, 0xf4f1def2, 0xf4f124f3, 0xf4f1c6f9, 0xf4f10102, 0xf4f11802,
    0xf4f1a804, 0xf4f1ed05, 0xf4f13008, 0xf4f1d909, 0xf4f14b09, 0xf4f1850e, 0xf4f17610, 0xf4f1c412,
    0xf4f10d13, 0xf4f1fa17, 0xf4f12119, 0xf4f1e41a, 0xf4f13822, 0xf4f1b124, 0xf4f15424, 0xf4f10b27,
    0xf4f1d328, 0xf4f1f22c, 0xf4f12132, 0xf4f1053d, 0xf4f1e53e, 0xf4f1953f, 0xf4f1c33f, 0xf4f13e40,
    0xf4f16a44, 0xf4f11e4e, 0xf4f1fb56, 0xf4f1da58, 0xf4f1b467, 0xf4f14369, 0xf4f11672, 0xf4f1e87d,
    0x0af1dd85, 0x0af1158a, 0x0af14b93, 0x0af1a5a6, 0x0af1f2a7, 0x0af1d0ad, 0x0af10fb0, 0x0af131b2,
    0x0af159c0, 0x0af1f3c3, 0x0af1d8c8, 0x0af121c9, 0x0af1b9ca, 0x0af10acb, 0x0af140d2, 0x0af18ed9,
    0x0af17ed9, 0x0af1e7dc, 0x0af1fddd, 0x0af12bdf, 0x0af1cde0, 0x0af115e0, 0x0af1b1e8, 0x0af15bed,
    0x0af13ef0, 0x0af1f4f1, 0x0af10af1, 0x0af1def2, 0x0af124f3, 0x0af1c6f9, 0x0af10102, 0x0af11802,
    0x0af1a804, 0x0af1ed05, 0x0af13008, 0x0af1d909, 0x0af14b09, 0x0af1850e, 0x0af17610, 0x0af1c412,
    0x0af10d13, 0x0af1fa17, 0x0af12119, 0x0af1e41a, 0x0af13822, 0x0af1b124, 0x0af15424, 0x0af10b27,
    0x0af1d328, 0x0af1f22c, 0x0af12132, 0x0af1053d, 0x0af1e53e, 0x0af1953f, 0x0af1c33f, 0x0af13e40,
    0x0af16a44, 0x0af11e4e, 0x0af1fb56, 0x0af1da58, 0x0af1b467, 0x0af14369, 0x0af11672, 0x0af1e87d,
    0xdef2dd85, 0xdef2158a, 0xdef24b93, 0xdef2a5a6, 0xdef2f2a7, 0xdef2d0ad, 0xdef20fb0, 0xdef231b2,
    0xdef259c0, 0xdef2f3c3, 0xdef2d8c8, 0xdef221c9, 0xdef2b9ca, 0xdef20acb, 0xdef240d2, 0xdef28ed9,
    0xdef27ed9, 0xdef2e7dc, 0xdef2fddd, 0xdef22bdf, 0xdef2cde0, 0xdef215e0, 0xdef2b1e8, 0xdef25bed,
    0xdef23ef0, 0xdef2f4f1, 0xdef20af1, 0xdef2def2, 0xdef224f3, 0xdef2c6f9, 0xdef20102, 0xdef21802,
    0xdef2a804, 0xdef2ed05, 0xdef23008, 0xdef2d909, 0xdef24b09, 0xdef2850e, 0xdef27610, 0xdef2c412,
    0xdef20d13, 0xdef2fa17, 0xdef22119, 0xdef2e41a, 0xdef23822, 0xdef2b124, 0xdef25424, 0xdef20b27,
    0xdef2d328, 0xdef2f22c, 0xdef22132, 0xdef2053d, 0xdef2e53e, 0xdef2953f, 0xdef2c33f, 0xdef23e40,
    0xdef26a44, 0xdef21e4e, 0xdef2fb56, 0xdef2da58, 0xdef2b467, 0xdef24369, 0xdef21672, 0xdef2e87d,
    0x24f3dd85, 0x24f3158a, 0x24f34b93, 0x24f3a5a6, 0x24f3f2a7, 0x24f3d0ad, 0x24f30fb0, 0x24f331b2,
    0x24f359c0, 0x24f3f3c3, 0x24f3d8c8, 0x24f321c9, 0x24f3b9ca, 0x24f30acb, 0x24f340d2, 0x24f38ed9,
    0x24f37ed9, 0x24f3e7dc, 0x24f3fddd, 0x24f32bdf, 0x24f3cde0, 0x24f315e0, 0x24f3b1e8, 0x24f35bed,
    0x24f33ef0, 0x24f3f4f1, 0x24f30af1, 0x24f3def2, 0x24f324f3, 0x24f3c6f9, 0x24f30102, 0x24f31802,
    0x24f3a804, 0x24f3ed05, 0x24f33008, 0x24f3d909, 0x24f34b09, 0x24f3850e, 0x24f37610, 0x24f3c412,
    0x24f30d13, 0x24f3fa17, 0x24f32119, 0x24f3e41a, 0x24f33822, 0x24f3b124, 0x24f35424, 0x24f30b27,
    0x24f3d328, 0x24f3f22c, 0x24f32132, 0x24f3053d, 0x24f3e53e, 0x24f3953f, 0x24f3c33f, 0x24f33e40,
    0x24f36a44, 0x24f31e4e, 0x24f3fb56, 0x24f3da58, 0x24f3b467, 0x24f34369, 0x24f31672, 0x24f3e87d,
    0xc6f9dd85, 0xc6f9158a, 0xc6f94b93, 0xc6f9a5a6, 0xc6f9f2a7, 0xc6f9d0ad, 0xc6f90fb0, 0xc6f931b2,
    0xc6f959c0, 0xc6f9f3c3, 0xc6f9d8c8, 0xc6f921c9, 0xc6f9b9ca, 0xc6f90acb, 0xc6f940d2, 0xc6f98ed9,
    0xc6f97ed9, 0xc6f9e7dc, 0xc6f9fddd, 0xc6f92bdf, 0xc6f9cde0, 0xc6f915e0, 0xc6f9b1e8, 0xc6f95bed,
    0xc6f93ef0, 0xc6f9f4f1, 0xc6f90af1, 0xc6f9def2, 0xc6f924f3, 0xc6f9c6f9, 0xc6f90102, 0xc6f91802,
    0xc6f9a804, 0xc6f9ed05, 0xc6f93008, 0xc6f9d909, 0xc6f94b09, 0xc6f9850e, 0xc6f97610, 0xc6f9c412,
    0xc6f90d13, 0xc6f9fa17, 0xc6f92119, 0xc6f9e41a, 0xc6f93822, 0xc6f9b124, 0xc6f95424, 0xc6f90b27,
    0xc6f9d328, 0xc6f9f22c, 0xc6f92132, 0xc6f9053d, 0xc6f9e53e, 0xc6f9953f, 0xc6f9c33f, 0xc6f93e40,
    0xc6f96a44, 0xc6f91e4e, 0xc6f9fb56, 0xc6f9da58, 0xc6f9b467, 0xc6f94369, 0xc6f91672, 0xc6f9e87d,
    0x0102dd85, 0x0102158a, 0x01024b93, 0x0102a5a6, 0x0102f2a7, 0x0102d0ad, 0x01020fb0, 0x010231b2,
    0x010259c0, 0x0102f3c3, 0x0102d8c8, 0x010221c9, 0x0102b9ca, 0x01020acb, 0x010240d2, 0x01028ed9,
    0x01027ed9, 0x0102e7dc, 0x0102fddd, 0x01022bdf, 0x0102cde0, 0x010215e0, 0x0102b1e8, 0x01025bed,
    0x01023ef0, 0x0102f4f1, 0x01020af1, 0x0102def2, 0x010224f3, 0x0102c6f9, 0x01020102, 0x01021802,
    0x0102a804, 0x0102ed05, 0x01023008, 0x0102d909, 0x01024b09, 0x0102850e, 0x01027610, 0x0102c412,
    0x01020d13, 0x0102fa17, 0x01022119, 0x0102e41a, 0x01023822, 0x0102b124, 0x01025424, 0x01020b27,
    0x0102d328, 0x0102f22c, 0x01022132, 0x0102053d, 0x0102e53e, 0x0102953f, 0x0102c33f, 0x01023e40,
    0x01026a44, 0x01021e4e, 0x0102fb56, 0x0102da58, 0x0102b467, 0x01024369, 0x01021672, 0x0102e87d,
    0x1802dd85, 0x1802158a, 0x18024b93, 0x1802a5a6, 0x1802f2a7, 0x1802d0ad, 0x18020fb0, 0x180231b2,
    0x180259c0, 0x1802f3c3, 0x1802d8c8, 0x180221c9, 0x1802b9ca, 0x18020acb, 0x180240d2, 0x18028ed9,
    0x18027ed9, 0x1802e7dc, 0x1802fddd, 0x18022bdf, 0x1802cde0, 0x180215e0, 0x1802b1e8, 0x18025bed,
    0x18023ef0, 0x1802f4f1, 0x18020af1, 0x1802def2, 0x180224f3, 0x1802c6f9, 0x18020102, 0x18021802,
    0x1802a804, 0x1802ed05, 0x18023008, 0x1802d909, 0x18024b09, 0x1802850e, 0x18027610, 0x1802c412,
    0x18020d13, 0x1802fa17, 0x18022119, 0x1802e41a, 0x18023822, 0x1802b124, 0x18025424, 0x18020b27,
    0x1802d328, 0x1802f22c, 0x18022132, 0x1802053d, 0x1802e53e, 0x1802953f, 0x1802c33f, 0x18023e40,
    0x18026a44, 0x18021e4e, 0x1802fb56, 0x1802da58, 0x1802b467, 0x18024369, 0x18021672, 0x1802e87d,
    0xa804dd85, 0xa804158a, 0xa8044b93, 0xa804a5a6, 0xa804f2a7, 0xa804d0ad, 0xa8040fb0, 0xa80431b2,
    0xa80459c0, 0xa804f3c3, 0xa804d8c8, 0xa80421c9, 0xa804b9ca, 0xa8040acb, 0xa80440d2, 0xa8048ed9,
    0xa8047ed9, 0xa804e7dc, 0xa804fddd, 0xa8042bdf, 0xa804cde0, 0xa80415e0, 0xa804b1e8, 0xa8045bed,
    0xa8043ef0, 0xa804f4f1, 0xa8040af1, 0xa804def2, 0xa80424f3, 0xa804c6f9, 0xa8040102, 0xa8041802,
    0xa804a804, 0xa804ed05, 0xa8043008, 0xa804d909, 0xa8044b09, 0xa804850e, 0xa8047610, 0xa804c412,
    0xa8040d13, 0xa804fa17, 0xa8042119, 0xa804e41a, 0xa8043822, 0xa804b124, 0xa8045424, 0xa8040b27,
    0xa804d328, 0xa804f22c, 0xa8042132, 0xa804053d, 0xa804e53e, 0xa804953f, 0xa804c33f, 0xa8043e40,
    0xa8046a44, 0xa8041e4e, 0xa804fb56, 0xa804da58, 0xa804b467, 0xa8044369, 0xa8041672, 0xa804e87d,
    0xed05dd85, 0xed05158a, 0xed054b93, 0xed05a5a6, 0xed05f2a7, 0xed05d0ad, 0xed050fb0, 0xed0531b2,
    0xed0559c0, 0xed05f3c3, 0xed05d8c8, 0xed0521c9, 0xed05b9ca, 0xed050acb, 0xed0540d2, 0xed058ed9,
    0xed057ed9, 0xed05e7dc, 0xed05fddd, 0xed052bdf, 0xed05cde0, 0xed0515e0, 0xed05b1e8, 0xed055bed,
    0xed053ef0, 0xed05f4f1, 0xed050af1, 0xed05def2, 0xed0524f3, 0xed05c6f9, 0xed050102, 0xed051802,
    0xed05a804, 0xed05ed05, 0xed053008, 0xed05d909, 0xed054b09, 0xed05850e, 0xed057610, 0xed05c412,
    0xed050d13, 0xed05fa17, 0xed052119, 0xed05e41a, 0xed053822, 0xed05b124, 0xed055424, 0xed050b27,
    0xed05d328, 0xed05f22c, 0xed052132, 0xed05053d, 0xed05e53e, 0xed05953f, 0xed05c33f, 0xed053e40,
    0xed056a44, 0xed051e4e, 0xed05fb56, 0xed05da58, 0xed05b467, 0xed054369, 0xed051672, 0xed05e87d,
    0x3008dd85, 0x3008158a, 0x30084b93, 0x3008a5a6, 0x3008f2a7, 0x3008d0ad, 0x30080fb0, 0x300831b2,
    0x300859c0, 0x3008f3c3, 0x3008d8c8, 0x300821c9, 0x3008b9ca, 0x30080acb, 0x300840d2, 0x30088ed9,
    0x30087ed9, 0x3008e7dc, 0x3008fddd, 0x30082bdf, 0x3008cde0, 0x300815e0, 0x3008b1e8, 0x30085bed,
    0x30083ef0, 0x3008f4f1, 0x30080af1, 0x3008def2, 0x300824f3, 0x3008c6f9, 0x30080102, 0x30081802,
    0x3008a804, 0x3008ed05, 0x30083008, 0x3008d909, 0x30084b09, 0x3008850e, 0x30087610, 0x3008c412,
    0x30080d13, 0x3008fa17, 0x30082119, 0x3008e41a, 0x30083822, 0x3008b124, 0x30085424, 0x30080b27,
    0x3008d328, 0x3008f22c, 0x30082132, 0x3008053d, 0x3008e53e, 0x3008953f, 0x3008c33f, 0x30083e40,
    0x30086a44, 0x30081e4e, 0x3008fb56, 0x3008da58, 0x3008b467, 0x30084369, 0x30081672, 0x3008e87d,
    0xd909dd85, 0xd909158a, 0xd9094b93, 0xd909a5a6, 0xd909f2a7, 0xd909d0ad, 0xd9090fb0, 0xd90931b2,
    0xd90959c0, 0xd909f3c3, 0xd909d8c8, 0xd90921c9, 0xd909b9ca, 0xd9090acb, 0xd90940d2, 0xd9098ed9,
    0xd9097ed9, 0xd909e7dc, 0xd909fddd, 0xd9092bdf, 0xd909cde0, 0xd90915e0, 0xd909b1e8, 0xd9095bed,
    0xd9093ef0, 0xd909f4f1, 0xd9090af1, 0xd909def2, 0xd90924f3, 0xd909c6f9, 0xd9090102, 0xd9091802,
    0xd909a804, 0xd909ed05, 0xd9093008, 0xd909d909, 0xd9094b09, 0xd909850e, 0xd9097610, 0xd909c412,
    0xd9090d13, 0xd909fa17, 0xd9092119, 0xd909e41a, 0xd9093822, 0xd909b124, 0xd9095424, 0xd9090b27,
    0xd909d328, 0xd909f22c, 0xd9092132, 0xd909053d, 0xd909e53e, 0xd909953f, 0xd909c33f, 0xd9093e40,
    0xd9096a44, 0xd9091e4e, 0xd909fb56, 0xd909da58, 0xd909b467, 0xd9094369, 0xd9091672, 0xd909e87d,
    0x4b09dd85, 0x4b09158a, 0x4b094b93, 0x4b09a5a6, 0x4b09f2a7, 0x4b09d0ad, 0x4b090fb0, 0x4b0931b2,
    0x4b0959c0, 0x4b09f3c3, 0x4b09d8c8, 0x4b0921c9, 0x4b09b9ca, 0x4b090acb, 0x4b0940d2, 0x4b098ed9,
    0x4b097ed9, 0x4b09e7dc, 0x4b09fddd, 0x4b092bdf, 0x4b09cde0, 0x4b0915e0, 0x4b09b1e8, 0x4b095bed,
    0x4b093ef0, 0x4b09f4f1, 0x4b090af1, 0x4b09def2, 0x4b0924f3, 0x4b09c6f9, 0x4b090102, 0x4b091802,
    0x4b09a804, 0x4b09ed05, 0x4b093008, 0x4b09d909, 0x4b094b09, 0x4b09850e, 0x4b097610, 0x4b09c412,
    0x4b090d13, 0x4b09fa17, 0x4b092119, 0x4b09e41a, 0x4b093822, 0x4b09b124, 0x4b095424, 0x4b090b27,
    0x4b09d328, 0x4b09f22c, 0x4b092132, 0x4b09053d, 0x4b09e53e, 0x4b09953f, 0x4b09c33f, 0x4b093e40,
    0x4b096a44, 0x4b091e4e, 0x4b09fb56, 0x4b09da58, 0x4b09b467, 0x4b094369, 0x4b091672, 0x4b09e87d,
    0x850edd85, 0x850e158a, 0x850e4b93, 0x850ea5a6, 0x850ef2a7, 0x850ed0ad, 0x850e0fb0, 0x850e31b2,
    0x850e59c0, 0x850ef3c3, 0x850ed8c8, 0x850e21c9, 0x850eb9ca, 0x850e0acb, 0x850e40d2, 0x850e8ed9,
    0x850e7ed9, 0x850ee7dc, 0x850efddd, 0x850e2bdf, 0x850ecde0, 0x850e15e0, 0x850eb1e8, 0x850e5bed,
    0x850e3ef0, 0x850ef4f1, 0x850e0af1, 0x850edef2, 0x850e24f3, 0x850ec6f9, 0x850e0102, 0x850e1802,
    0x850ea804, 0x850eed05, 0x850e3008, 0x850ed909, 0x850e4b09, 0x850e850e, 0x850e7610, 0x850ec412,
    0x850e0d13, 0x850efa17, 0x850e2119, 0x850ee41a, 0x850e3822, 0x850eb124, 0x850e5424, 0x850e0b27,
    0x850ed328, 0x850ef22c, 0x850e2132, 0x850e053d, 0x850ee53e, 0x850e953f, 0x850ec33f, 0x850e3e40,
    0x850e6a44, 0x850e1e4e, 0x850efb56, 0x850eda58, 0x850eb467, 0x850e4369, 0x850e1672, 0x850ee87d,
    0x7610dd85, 0x7610158a, 0x76104b93, 0x7610a5a6, 0x7610f2a7, 0x7610d0ad, 0x76100fb0, 0x761031b2,
    0x761059c0, 0x7610f3c3, 0x7610d8c8, 0x761021c9, 0x7610b9ca, 0x76100acb, 0x761040d2, 0x76108ed9,
    0x76107ed9, 0x7610e7dc, 0x7610fddd, 0x76102bdf, 0x7610cde0, 0x761015e0, 0x7610b1e8, 0x76105bed,
    0x76103ef0, 0x7610f4f1, 0x76100af1, 0x7610def2, 0x761024f3, 0x7610c6f9, 0x76100102, 0x76101802,
    0x7610a804, 0x7610ed05, 0x76103008, 0x7610d909, 0x76104b09, 0x7610850e, 0x76107610, 0x7610c412,
    0x76100d13, 0x7610fa17, 0x76102119, 0x7610e41a, 0x76103822, 0x7610b124, 0x76105424, 0x76100b27,
    0x7610d328, 0x7610f22c, 0x76102132, 0x7610053d, 0x7610e53e, 0x7610953f, 0x7610c33f, 0x76103e40,
    0x76106a44, 0x76101e4e, 0x7610fb56, 0x7610da58, 0x7610b467, 0x76104369, 0x76101672, 0x7610e87d,
    0xc412dd85, 0xc412158a, 0xc4124b93, 0xc412a5a6, 0xc412f2a7, 0xc412d0ad, 0xc4120fb0, 0xc41231b2,
    0xc41259c0, 0xc412f3c3, 0xc412d8c8, 0xc41221c9, 0xc412b9ca, 0xc4120acb, 0xc41240d2, 0xc4128ed9,
    0xc4127ed9, 0xc412e7dc, 0xc412fddd, 0xc4122bdf, 0xc412cde0, 0xc41215e0, 0xc412b1e8, 0xc4125bed,
    0xc4123ef0, 0xc412f4f1, 0xc4120af1, 0xc412def2, 0xc41224f3, 0xc412c6f9, 0xc4120102, 0xc4121802,
    0xc412a804, 0xc412ed05, 0xc4123008, 0xc412d909, 0xc4124b09, 0xc412850e, 0xc4127610, 0xc412c412,
    0xc4120d13, 0xc412fa17, 0xc4122119, 0xc412e41a, 0xc4123822, 0xc412b124, 0xc4125424, 0xc4120b27,
    0xc412d328, 0xc412f22c, 0xc4122132, 0xc412053d, 0xc412e53e, 0xc412953f, 0xc412c33f, 0xc4123e40,
    0xc4126a44, 0xc4121e4e, 0xc412fb56, 0xc412da58, 0xc412b467, 0xc4124369, 0xc4121672, 0xc412e87d,
    0x0d13dd85, 0x0d13158a, 0x0d134b93, 0x0d13a5a6, 0x0d13f2a7, 0x0d13d0ad, 0x0d130fb0, 0x0d1331b2,
    0x0d1359c0, 0x0d13f3c3, 0x0d13d8c8, 0x0d1321c9, 0x0d13b9ca, 0x0d130acb, 0x0d1340d2, 0x0d138ed9,
    0x0d137ed9, 0x0d13e7dc, 0x0d13fddd, 0x0d132bdf, 0x0d13cde0, 0x0d1315e0, 0x0d13b1e8, 0x0d135bed,
    0x0d133ef0, 0x0d13f4f1, 0x0d130af1, 0x0d13def2, 0x0d1324f3, 0x0d13c6f9, 0x0d130102, 0x0d131802,
    0x0d13a804, 0x0d13ed05, 0x0d133008, 0x0d13d909, 0x0d134b09, 0x0d13850e, 0x0d137610, 0x0d13c412,
    0x0d130d13, 0x0d13fa17, 0x0d132119, 0x0d13e41a, 0x0d133822, 0x0d13b124, 0x0d135424, 0x0d130b27,
    0x0d13d328, 0x0d13f22c, 0x0d132132, 0x0d13053d, 0x0d13e53e, 0x0d13953f, 0x0d13c33f, 0x0d133e40,
    0x0d136a44, 0x0d131e4e, 0x0d13fb56, 0x0d13da58, 0x0d13b467, 0x0d134369, 0x0d131672, 0x0d13e87d,
    0xfa17dd85, 0xfa17158a, 0xfa174b93, 0xfa17a5a6, 0xfa17f2a7, 0xfa17d0ad, 0xfa170fb0, 0xfa1731b2,
    0xfa1759c0, 0xfa17f3c3, 0xfa17d8c8, 0xfa1721c9, 0xfa17b9ca, 0xfa170acb, 0xfa1740d2, 0xfa178ed9,
    0xfa177ed9, 0xfa17e7dc, 0xfa17fddd, 0xfa172bdf, 0xfa17cde0, 0xfa1715e0, 0xfa17b1e8, 0xfa175bed,
    0xfa173ef0, 0xfa17f4f1, 0xfa170af1, 0xfa17def2, 0xfa1724f3, 0xfa17c6f9, 0xfa170102, 0xfa171802,
    0xfa17a804, 0xfa17ed05, 0xfa173008, 0xfa17d909, 0xfa174b09, 0xfa17850e, 0xfa177610, 0xfa17c412,
    0xfa170d13, 0xfa17fa17, 0xfa172119, 0xfa17e41a, 0xfa173822, 0xfa17b124, 0xfa175424, 0xfa170b27,
    0xfa17d328, 0xfa17f22c, 0xfa172132, 0xfa17053d, 0xfa17e53e, 0xfa17953f, 0xfa17c33f, 0xfa173e40,
    0xfa176a44, 0xfa171e4e, 0xfa17fb56, 0xfa17da58, 0xfa17b467, 0xfa174369, 0xfa171672, 0xfa17e87d,
    0x2119dd85, 0x2119158a, 0x21194b93, 0x2119a5a6, 0x2119f2a7, 0x2119d0ad, 0x21190fb0, 0x211931b2,
    0x211959c0, 0x2119f3c3, 0x2119d8c8, 0x211921c9, 0x2119b9ca, 0x21190acb, 0x211940d2, 0x21198ed9,
    0x21197ed9, 0x2119e7dc, 0x2119fddd, 0x21192bdf, 0x2119cde0, 0x211915e0, 0x2119b1e8, 0x21195bed,
    0x21193ef0, 0x2119f4f1, 0x21190af1, 0x2119def2, 0x211924f3, 0x2119c6f9, 0x21190102, 0x21191802,
    0x2119a804, 0x2119ed05, 0x21193008, 0x2119d909, 0x21194b09, 0x2119850e, 0x21197610, 0x2119c412,
    0x21190d13, 0x2119fa17, 0x21192119, 0x2119e41a, 0x21193822, 0x2119b124, 0x21195424, 0x21190b27,
    0x2119d328, 0x2119f22c, 0x21192132, 0x2119053d, 0x2119e53e, 0x2119953f, 0x2119c33f, 0x21193e40,
    0x21196a44, 0x21191e4e, 0x2119fb56, 0x2119da58, 0x2119b467, 0x21194369, 0x21191672, 0x2119e87d,
    0xe41add85, 0xe41a158a, 0xe41a4b93, 0xe41aa5a6, 0xe41af2a7, 0xe41ad0ad, 0xe41a0fb0, 0xe41a31b2,
    0xe41a59c0, 0xe41af3c3, 0xe41ad8c8, 0xe41a21c9, 0xe41ab9ca, 0xe41a0acb, 0xe41a40d2, 0xe41a8ed9,
    0xe41a7ed9, 0xe41ae7dc, 0xe41afddd, 0xe41a2bdf, 0xe41acde0, 0xe41a15e0, 0xe41ab1e8, 0xe41a5bed,
    0xe41a3ef0, 0xe41af4f1, 0xe41a0af1, 0xe41adef2, 0xe41a24f3, 0xe41ac6f9, 0xe41a0102, 0xe41a1802,
    0xe41aa804, 0xe41aed05, 0xe41a3008, 0xe41ad909, 0xe41a4b09, 0xe41a850e, 0xe41a7610, 0xe41ac412,
    0xe41a0d13, 0xe41afa17, 0xe41a2119, 0xe41ae41a, 0xe41a3822, 0xe41ab124, 0xe41a5424, 0xe41a0b27,
    0xe41ad328, 0xe41af22c, 0xe41a2132, 0xe41a053d, 0xe41ae53e, 0xe41a953f, 0xe41ac33f, 0xe41a3e40,
    0xe41a6a44, 0xe41a1e4e, 0xe41afb56, 0xe41ada58, 0xe41ab467, 0xe41a4369, 0xe41a1672, 0xe41ae87d,
    0x3822dd85, 0x3822158a, 0x38224b93, 0x3822a5a6, 0x3822f2a7, 0x3822d0ad, 0x38220fb0, 0x382231b2,
    0x382259c0, 0x3822f3c3, 0x3822d8c8, 0x382221c9, 0x3822b9ca, 0x38220acb, 0x382240d2, 0x38228ed9,
    0x38227ed9, 0x3822e7dc, 0x3822fddd, 0x38222bdf, 0x3822cde0, 0x382215e0, 0x3822b1e8, 0x38225bed,
    0x38223ef0, 0x3822f4f1, 0x38220af1, 0x3822def2, 0x382224f3, 0x3822c6f9, 0x38220102, 0x38221802,
    0x3822a804, 0x3822ed05, 0x38223008, 0x3822d909, 0x38224b09, 0x3822850e, 0x38227610, 0x3822c412,
    0x38220d13, 0x3822fa17, 0x38222119, 0x3822e41a, 0x38223822, 0x3822b124, 0x38225424, 0x38220b27,
    0x3822d328, 0x3822f22c, 0x38222132, 0x3822053d, 0x3822e53e, 0x3822953f, 0x3822c33f, 0x38223e40,
    0x38226a44, 0x38221e4e, 0x3822fb56, 0x3822da58, 0x3822b467, 0x38224369, 0x38221672, 0x3822e87d,
    0xb124dd85, 0xb124158a, 0xb1244b93, 0xb124a5a6, 0xb124f2a7, 0xb124d0ad, 0xb1240fb0, 0xb12431b2,
    0xb12459c0, 0xb124f3c3, 0xb124d8c8, 0xb12421c9, 0xb124b9ca, 0xb1240acb, 0xb12440d2, 0xb1248ed9,
    0xb1247ed9, 0xb124e7dc, 0xb124fddd, 0xb1242bdf, 0xb124cde0, 0xb12415e0, 0xb124b1e8, 0xb1245bed,
    0xb1243ef0, 0xb124f4f1, 0xb1240af1, 0xb124def2, 0xb12424f3, 0xb124c6f9, 0xb1240102, 0xb1241802,
    0xb124a804, 0xb124ed05, 0xb1243008, 0xb124d909, 0xb1244b09, 0xb124850e, 0xb1247610, 0xb124c412,
    0xb1240d13, 0xb124fa17, 0xb1242119, 0xb124e41a, 0xb1243822, 0xb124b124, 0xb1245424, 0xb1240b27,
    0xb124d328, 0xb124f22c, 0xb1242132, 0xb124053d, 0xb124e53e, 0xb124953f, 0xb124c33f, 0xb1243e40,
    0xb1246a44, 0xb1241e4e, 0xb124fb56, 0xb124da58, 0xb124b467, 0xb1244369, 0xb1241672, 0xb124e87d,
    0x5424dd85, 0x5424158a, 0x54244b93, 0x5424a5a6, 0x5424f2a7, 0x5424d0ad, 0x54240fb0, 0x542431b2,
    0x542459c0, 0x5424f3c3, 0x5424d8c8, 0x542421c9, 0x5424b9ca, 0x54240acb, 0x542440d2, 0x54248ed9,
    0x54247ed9, 0x5424e7dc, 0x5424fddd, 0x54242bdf, 0x5424cde0, 0x542415e0, 0x5424b1e8, 0x54245bed,
    0x54243ef0, 0x5424f4f1, 0x54240af1, 0x5424def2, 0x542424f3, 0x5424c6f9, 0x54240102, 0x54241802,
    0x5424a804, 0x5424ed05, 0x54243008, 0x5424d909, 0x54244b09, 0x5424850e, 0x54247610, 0x5424c412,
    0x54240d13, 0x5424fa17, 0x54242119, 0x5424e41a, 0x54243822, 0x5424b124, 0x54245424, 0x54240b27,
    0x5424d328, 0x5424f22c, 0x54242132, 0x5424053d, 0x5424e53e, 0x5424953f, 0x5424c33f, 0x54243e40,
    0x54246a44, 0x54241e4e, 0x5424fb56, 0x5424da58, 0x5424b467, 0x54244369, 0x54241672, 0x5424e87d,
    0x0b27dd85, 0x0b27158a, 0x0b274b93, 0x0b27a5a6, 0x0b27f2a7, 0x0b27d0ad, 0x0b270fb0, 0x0b2731b2,
    0x0b2759c0, 0x0b27f3c3, 0x0b27d8c8, 0x0b2721c9, 0x0b27b9ca, 0x0b270acb, 0x0b2740d2, 0x0b278ed9,
    0x0b277ed9, 0x0b27e7dc, 0x0b27fddd, 0x0b272bdf, 0x0b27cde0, 0x0b2715e0, 0x0b27b1e8, 0x0b275bed,
    0x0b273ef0, 0x0b27f4f1, 0x0b270af1, 0x0b27def2, 0x0b2724f3, 0x0b27c6f9, 0x0b270102, 0x0b271802,
    0x0b27a804, 0x0b27ed05, 0x0b273008, 0x0b27d909, 0x0b274b09, 0x0b27850e, 0x0b277610, 0x0b27c412,
    0x0b270d13, 0x0b27fa17, 0x0b272119, 0x0b27e41a, 0x0b273822, 0x0b27b124, 0x0b275424, 0x0b270b27,
    0x0b27d328, 0x0b27f22c, 0x0b272132, 0x0b27053d, 0x0b27e53e, 0x0b27953f, 0x0b27c33f, 0x0b273e40,
    0x0b276a44, 0x0b271e4e, 0x0b27fb56, 0x0b27da58, 0x0b27b467, 0x0b274369, 0x0b271672, 0x0b27e87d,
    0xd328dd85, 0xd328158a, 0xd3284b93, 0xd328a5a6, 0xd328f2a7, 0xd328d0ad, 0xd3280fb0, 0xd32831b2,
    0xd32859c0, 0xd328f3c3, 0xd328d8c8, 0xd32821c9, 0xd328b9ca, 0xd3280acb, 0xd32840d2, 0xd3288ed9,
    0xd3287ed9, 0xd328e7dc, 0xd328fddd, 0xd3282bdf, 0xd328cde0, 0xd32815e0, 0xd328b1e8, 0xd3285bed,
    0xd3283ef0, 0xd328f4f1, 0xd3280af1, 0xd328def2, 0xd32824f3, 0xd328c6f9, 0xd3280102, 0xd3281802,
    0xd328a804, 0xd328ed05, 0xd3283008, 0xd328d909, 0xd3284b09, 0xd328850e, 0xd3287610, 0xd328c412,
    0xd3280d13, 0xd328fa17, 0xd3282119, 0xd328e41a, 0xd3283822, 0xd328b124, 0xd3285424, 0xd3280b27,
    0xd328d328, 0xd328f22c, 0xd3282132, 0xd328053d, 0xd328e53e, 0xd328953f, 0xd328c33f, 0xd3283e40,
    0xd3286a44, 0xd3281e4e, 0xd328fb56, 0xd328da58, 0xd328b467, 0xd3284369, 0xd3281672, 0xd328e87d,
    0xf22cdd85, 0xf22c158a, 0xf22c4b93, 0xf22ca5a6, 0xf22cf2a7, 0xf22cd0ad, 0xf22c0fb0, 0xf22c31b2,
    0xf22c59c0, 0xf22cf3c3, 0xf22cd8c8, 0xf22c21c9, 0xf22cb9ca, 0xf22c0acb, 0xf22c40d2, 0xf22c8ed9,
    0xf22c7ed9, 0xf22ce7dc, 0xf22cfddd, 0xf22c2bdf, 0xf22ccde0, 0xf22c15e0, 0xf22cb1e8, 0xf22c5bed,
    0xf22c3ef0, 0xf22cf4f1, 0xf22c0af1, 0xf22cdef2, 0xf22c24f3, 0xf22cc6f9, 0xf22c0102, 0xf22c1802,
    0xf22ca804, 0xf22ced05, 0xf22c3008, 0xf22cd909, 0xf22c4b09, 0xf22c850e, 0xf22c7610, 0xf22cc412,
    0xf22c0d13, 0xf22cfa17, 0xf22c2119, 0xf22ce41a, 0xf22c3822, 0xf22cb124, 0xf22c5424, 0xf22c0b27,
    0xf22cd328, 0xf22cf22c, 0xf22c2132, 0xf22c053d, 0xf22ce53e, 0xf22c953f, 0xf22cc33f, 0xf22c3e40,
    0xf22c6a44, 0xf22c1e4e, 0xf22cfb56, 0xf22cda58, 0xf22cb467, 0xf22c4369, 0xf22c1672, 0xf22ce87d,
    0x2132dd85, 0x2132158a, 0x21324b93, 0x2132a5a6, 0x2132f2a7, 0x2132d0ad, 0x21320fb0, 0x213231b2,
    0x213259c0, 0x2132f3c3, 0x2132d8c8, 0x213221c9, 0x2132b9ca, 0x21320acb, 0x213240d2, 0x21328ed9,
    0x21327ed9, 0x2132e7dc, 0x2132fddd, 0x21322bdf, 0x2132cde0, 0x213215e0, 0x2132b1e8, 0x21325bed,
    0x21323ef0, 0x2132f4f1, 0x21320af1, 0x2132def2, 0x213224f3, 0x2132c6f9, 0x21320102, 0x21321802,
    0x2132a804, 0x2132ed05, 0x21323008, 0x2132d909, 0x21324b09, 0x2132850e, 0x21327610, 0x2132c412,
    0x21320d13, 0x2132fa17, 0x21322119, 0x2132e41a, 0x21323822, 0x2132b124, 0x21325424, 0x21320b27,
    0x2132d328, 0x2132f22c, 0x21322132, 0x2132053d, 0x2132e53e, 0x2132953f, 0x2132c33f, 0x21323e40,
    0x21326a44, 0x21321e4e, 0x2132fb56, 0x2132da58, 0x2132b467, 0x21324369, 0x21321672, 0x2132e87d,
    0x053ddd85, 0x053d158a, 0x053d4b93, 0x053da5a6, 0x053df2a7, 0x053dd0ad, 0x053d0fb0, 0x053d31b2,
    0x053d59c0, 0x053df3c3, 0x053dd8c8, 0x053d21c9, 0x053db9ca, 0x053d0acb, 0x053d40d2, 0x053d8ed9,
    0x053d7ed9, 0x053de7dc, 0x053dfddd, 0x053d2bdf, 0x053dcde0, 0x053d15e0, 0x053db1e8, 0x053d5bed,
    0x053d3ef0, 0x053df4f1, 0x053d0af1, 0x053ddef2, 0x053d24f3, 0x053dc6f9, 0x053d0102, 0x053d1802,
    0x053da804, 0x053ded05, 0x053d3008, 0x053dd909, 0x053d4b09, 0x053d850e, 0x053d7610, 0x053dc412,
    0x053d0d13, 0x053dfa17, 0x053d2119, 0x053de41a, 0x053d3822, 0x053db124, 0x053d5424, 0x053d0b27,
    0x053dd328, 0x053df22c, 0x053d2132, 0x053d053d, 0x053de53e, 0x053d953f, 0x053dc33f, 0x053d3e40,
    0x053d6a44, 0x053d1e4e, 0x053dfb56, 0x053dda58, 0x053db467, 0x053d4369, 0x053d1672, 0x053de87d,
    0xe53edd85, 0xe53e158a, 0xe53e4b93, 0xe53ea5a6, 0xe53ef2a7, 0xe53ed0ad, 0xe53e0fb0, 0xe53e31b2,
    0xe53e59c0, 0xe53ef3c3, 0xe53ed8c8, 0xe53e21c9, 0xe53eb9ca, 0xe53e0acb, 0xe53e40d2, 0xe53e8ed9,
    0xe53e7ed9, 0xe53ee7dc, 0xe53efddd, 0xe53e2bdf, 0xe53ecde0, 0xe53e15e0, 0xe53eb1e8, 0xe53e5bed,
    0xe53e3ef0, 0xe53ef4f1, 0xe53e0af1, 0xe53edef2, 0xe53e24f3, 0xe53ec6f9, 0xe53e0102, 0xe53e1802,
    0xe53ea804, 0xe53eed05, 0xe53e3008, 0xe53ed909, 0xe53e4b09, 0xe53e850e, 0xe53e7610, 0xe53ec412,
    0xe53e0d13, 0xe53efa17, 0xe53e2119, 0xe53ee41a, 0xe53e3822, 0xe53eb124, 0xe53e5424, 0xe53e0b27,
    0xe53ed328, 0xe53ef22c, 0xe53e2132, 0xe53e053d, 0xe53ee53e, 0xe53e953f, 0xe53ec33f, 0xe53e3e40,
    0xe53e6a44, 0xe53e1e4e, 0xe53efb56, 0xe53eda58, 0xe53eb467, 0xe53e4369, 0xe53e1672, 0xe53ee87d,
    0x953fdd85, 0x953f158a, 0x953f4b93, 0x953fa5a6, 0x953ff2a7, 0x953fd0ad, 0x953f0fb0, 0x953f31b2,
    0x953f59c0, 0x953ff3c3, 0x953fd8c8, 0x953f21c9, 0x953fb9ca, 0x953f0acb, 0x953f40d2, 0x953f8ed9,
    0x953f7ed9, 0x953fe7dc, 0x953ffddd, 0x953f2bdf, 0x953fcde0, 0x953f15e0, 0x953fb1e8, 0x953f5bed,
    0x953f3ef0, 0x953ff4f1, 0x953f0af1, 0x953fdef2, 0x953f24f3, 0x953fc6f9, 0x953f0102, 0x953f1802,
    0x953fa804, 0x953fed05, 0x953f3008, 0x953fd909, 0x953f4b09, 0x953f850e, 0x953f7610, 0x953fc412,
    0x953f0d13, 0x953ffa17, 0x953f2119, 0x953fe41a, 0x953f3822, 0x953fb124, 0x953f5424, 0x953f0b27,
    0x953fd328, 0x953ff22c, 0x953f2132, 0x953f053d, 0x953fe53e, 0x953f953f, 0x953fc33f, 0x953f3e40,
    0x953f6a44, 0x953f1e4e, 0x953ffb56, 0x953fda58, 0x953fb467, 0x953f4369, 0x953f1672, 0x953fe87d,
    0xc33fdd85, 0xc33f158a, 0xc33f4b93, 0xc33fa5a6, 0xc33ff2a7, 0xc33fd0ad, 0xc33f0fb0, 0xc33f31b2,
    0xc33f59c0, 0xc33ff3c3, 0xc33fd8c8, 0xc33f21c9, 0xc33fb9ca, 0xc33f0acb, 0xc33f40d2, 0xc33f8ed9,
    0xc33f7ed9, 0xc33fe7dc, 0xc33ffddd, 0xc33f2bdf, 0xc33fcde0, 0xc33f15e0, 0xc33fb1e8, 0xc33f5bed,
    0xc33f3ef0, 0xc33ff4f1, 0xc33f0af1, 0xc33fdef2, 0xc33f24f3, 0xc33fc6f9, 0xc33f0102, 0xc33f1802,
    0xc33fa804, 0xc33fed05, 0xc33f3008, 0xc33fd909, 0xc33f4b09, 0xc33f850e, 0xc33f7610, 0xc33fc412,
    0xc33f0d13, 0xc33ffa17, 0xc33f2119, 0xc33fe41a, 0xc33f3822, 0xc33fb124, 0xc33f5424, 0xc33f0b27,
    0xc33fd328, 0xc33ff22c, 0xc33f2132, 0xc33f053d, 0xc33fe53e, 0xc33f953f, 0xc33fc33f, 0xc33f3e40,
    0xc33f6a44, 0xc33f1e4e, 0xc33ffb56, 0xc33fda58, 0xc33fb467, 0xc33f4369, 0xc33f1672, 0xc33fe87d,
    0x3e40dd85, 0x3e40158a, 0x3e404b93, 0x3e40a5a6, 0x3e40f2a7, 0x3e40d0ad, 0x3e400fb0, 0x3e4031b2,
    0x3e4059c0, 0x3e40f3c3, 0x3e40d8c8, 0x3e4021c9, 0x3e40b9ca, 0x3e400acb, 0x3e4040d2, 0x3e408ed9,
    0x3e407ed9, 0x3e40e7dc, 0x3e40fddd, 0x3e402bdf, 0x3e40cde0, 0x3e4015e0, 0x3e40b1e8, 0x3e405bed,
    0x3e403ef0, 0x3e40f4f1, 0x3e400af1, 0x3e40def2, 0x3e4024f3, 0x3e40c6f9, 0x3e400102, 0x3e401802,
    0x3e40a804, 0x3e40ed05, 0x3e403008, 0x3e40d909, 0x3e404b09, 0x3e40850e, 0x3e407610, 0x3e40c412,
    0x3e400d13, 0x3e40fa17, 0x3e402119, 0x3e40e41a, 0x3e403822, 0x3e40b124, 0x3e405424, 0x3e400b27,
    0x3e40d328, 0x3e40f22c, 0x3e402132, 0x3e40053d, 0x3e40e53e, 0x3e40953f, 0x3e40c33f, 0x3e403e40,
    0x3e406a44, 0x3e401e4e, 0x3e40fb56, 0x3e40da58, 0x3e40b467, 0x3e404369, 0x3e401672, 0x3e40e87d,
    0x6a44dd85, 0x6a44158a, 0x6a444b93, 0x6a44a5a6, 0x6a44f2a7, 0x6a44d0ad, 0x6a440fb0, 0x6a4431b2,
    0x6a4459c0, 0x6a44f3c3, 0x6a44d8c8, 0x6a4421c9, 0x6a44b9ca, 0x6a440acb, 0x6a4440d2, 0x6a448ed9,
    0x6a447ed9, 0x6a44e7dc, 0x6a44fddd, 0x6a442bdf, 0x6a44cde0, 0x6a4415e0, 0x6a44b1e8, 0x6a445bed,
    0x6a443ef0, 0x6a44f4f1, 0x6a440af1, 0x6a44def2, 0x6a4424f3, 0x6a44c6f9, 0x6a440102, 0x6a441802,
    0x6a44a804, 0x6a44ed05, 0x6a443008, 0x6a44d909, 0x6a444b09, 0x6a44850e, 0x6a447610, 0x6a44c412,
    0x6a440d13, 0x6a44fa17, 0x6a442119, 0x6a44e41a, 0x6a443822, 0x6a44b124, 0x6a445424, 0x6a440b27,
    0x6a44d328, 0x6a44f22c, 0x6a442132, 0x6a44053d, 0x6a44e53e, 0x6a44953f, 0x6a44c33f, 0x6a443e40,
    0x6a446a44, 0x6a441e4e, 0x6a44fb56, 0x6a44da58, 0x6a44b467, 0x6a444369, 0x6a441672, 0x6a44e87d,
    0x1e4edd85, 0x1e4e158a, 0x1e4e4b93, 0x1e4ea5a6, 0x1e4ef2a7, 0x1e4ed0ad, 0x1e4e0fb0, 0x1e4e31b2,
    0x1e4e59c0, 0x1e4ef3c3, 0x1e4ed8c8, 0x1e4e21c9, 0x1e4eb9ca, 0x1e4e0acb, 0x1e4e40d2, 0x1e4e8ed9,
    0x1e4e7ed9, 0x1e4ee7dc, 0x1e4efddd, 0x1e4e2bdf, 0x1e4ecde0, 0x1e4e15e0, 0x1e4eb1e8, 0x1e4e5bed,
    0x1e4e3ef0, 0x1e4ef4f1, 0x1e4e0af1, 0x1e4edef2, 0x1e4e24f3, 0x1e4ec6f9, 0x1e4e0102, 0x1e4e1802,
    0x1e4ea804, 0x1e4eed05, 0x1e4e3008, 0x1e4ed909, 0x1e4e4b09, 0x1e4e850e, 0x1e4e7610, 0x1e4ec412,
    0x1e4e0d13, 0x1e4efa17, 0x1e4e2119, 0x1e4ee41a, 0x1e4e3822, 0x1e4eb124, 0x1e4e5424, 0x1e4e0b27,
    0x1e4ed328, 0x1e4ef22c, 0x1e4e2132, 0x1e4e053d, 0x1e4ee53e, 0x1e4e953f, 0x1e4ec33f, 0x1e4e3e40,
    0x1e4e6a44, 0x1e4e1e4e, 0x1e4efb56, 0x1e4eda58, 0x1e4eb467, 0x1e4e4369, 0x1e4e1672, 0x1e4ee87d,
    0xfb56dd85, 0xfb56158a, 0xfb564b93, 0xfb56a5a6, 0xfb56f2a7, 0xfb56d0ad, 0xfb560fb0, 0xfb5631b2,
    0xfb5659c0, 0xfb56f3c3, 0xfb56d8c8, 0xfb5621c9, 0xfb56b9ca, 0xfb560acb, 0xfb5640d2, 0xfb568ed9,
    0xfb567ed9, 0xfb56e7dc, 0xfb56fddd, 0xfb562bdf, 0xfb56cde0, 0xfb5615e0, 0xfb56b1e8, 0xfb565bed,
    0xfb563ef0, 0xfb56f4f1, 0xfb560af1, 0xfb56def2, 0xfb5624f3, 0xfb56c6f9, 0xfb560102, 0xfb561802,
    0xfb56a804, 0xfb56ed05, 0xfb563008, 0xfb56d909, 0xfb564b09, 0xfb56850e, 0xfb567610, 0xfb56c412,
    0xfb560d13, 0xfb56fa17, 0xfb562119, 0xfb56e41a, 0xfb563822, 0xfb56b124, 0xfb565424, 0xfb560b27,
    0xfb56d328, 0xfb56f22c, 0xfb562132, 0xfb56053d, 0xfb56e53e, 0xfb56953f, 0xfb56c33f, 0xfb563e40,
    0xfb566a44, 0xfb561e4e, 0xfb56fb56, 0xfb56da58, 0xfb56b467, 0xfb564369, 0xfb561672, 0xfb56e87d,
    0xda58dd85, 0xda58158a, 0xda584b93, 0xda58a5a6, 0xda58f2a7, 0xda58d0ad, 0xda580fb0, 0xda5831b2,
    0xda5859c0, 0xda58f3c3, 0xda58d8c8, 0xda5821c9, 0xda58b9ca, 0xda580acb, 0xda5840d2, 0xda588ed9,
    0xda587ed9, 0xda58e7dc, 0xda58fddd, 0xda582bdf, 0xda58cde0, 0xda5815e0, 0xda58b1e8, 0xda585bed,
    0xda583ef0, 0xda58f4f1, 0xda580af1, 0xda58def2, 0xda5824f3, 0xda58c6f9, 0xda580102, 0xda581802,
    0xda58a804, 0xda58ed05, 0xda583008, 0xda58d909, 0xda584b09, 0xda58850e, 0xda587610, 0xda58c412,
    0xda580d13, 0xda58fa17, 0xda582119, 0xda58e41a, 0xda583822, 0xda58b124, 0xda585424, 0xda580b27,
    0xda58d328, 0xda58f22c, 0xda582132, 0xda58053d, 0xda58e53e, 0xda58953f, 0xda58c33f, 0xda583e40,
    0xda586a44, 0xda581e4e, 0xda58fb56, 0xda58da58, 0xda58b467, 0xda584369, 0xda581672, 0xda58e87d,
    0xb467dd85, 0xb467158a, 0xb4674b93, 0xb467a5a6, 0xb467f2a7, 0xb467d0ad, 0xb4670fb0, 0xb46731b2,
    0xb46759c0, 0xb467f3c3, 0xb467d8c8, 0xb46721c9, 0xb467b9ca, 0xb4670acb, 0xb46740d2, 0xb4678ed9,
    0xb4677ed9, 0xb467e7dc, 0xb467fddd, 0xb4672bdf, 0xb467cde0, 0xb46715e0, 0xb467b1e8, 0xb4675bed,
    0xb4673ef0, 0xb467f4f1, 0xb4670af1, 0xb467def2, 0xb46724f3, 0xb467c6f9, 0xb4670102, 0xb4671802,
    0xb467a804, 0xb467ed05, 0xb4673008, 0xb467d909, 0xb4674b09, 0xb467850e, 0xb4677610, 0xb467c412,
    0xb4670d13, 0xb467fa17, 0xb4672119, 0xb467e41a, 0xb4673822, 0xb467b124, 0xb4675424, 0xb4670b27,
    0xb467d328, 0xb467f22c, 0xb4672132, 0xb467053d, 0xb467e53e, 0xb467953f, 0xb467c33f, 0xb4673e40,
    0xb4676a44, 0xb4671e4e, 0xb467fb56, 0xb467da58, 0xb467b467, 0xb4674369, 0xb4671672, 0xb467e87d,
    0x4369dd85, 0x4369158a, 0x43694b93, 0x4369a5a6, 0x4369f2a7, 0x4369d0ad, 0x43690fb0, 0x436931b2,
    0x436959c0, 0x4369f3c3, 0x4369d8c8, 0x436921c9, 0x4369b9ca, 0x43690acb, 0x436940d2, 0x43698ed9,
    0x43697ed9, 0x4369e7dc, 0x4369fddd, 0x43692bdf, 0x4369cde0, 0x436915e0, 0x4369b1e8, 0x43695bed,
    0x43693ef0, 0x4369f4f1, 0x43690af1, 0x4369def2, 0x436924f3, 0x4369c6f9, 0x43690102, 0x43691802,
    0x4369a804, 0x4369ed05, 0x43693008, 0x4369d909, 0x43694b09, 0x4369850e, 0x43697610, 0x4369c412,
    0x43690d13, 0x4369fa17, 0x43692119, 0x4369e41a, 0x43693822, 0x4369b124, 0x43695424, 0x43690b27,
    0x4369d328, 0x4369f22c, 0x43692132, 0x4369053d, 0x4369e53e, 0x4369953f, 0x4369c33f, 0x43693e40,
    0x43696a44, 0x43691e4e, 0x4369fb56, 0x4369da58, 0x4369b467, 0x43694369, 0x43691672, 0x4369e87d,
    0x1672dd85, 0x1672158a, 0x16724b93, 0x1672a5a6, 0x1672f2a7, 0x1672d0ad, 0x16720fb0, 0x167231b2,
    0x167259c0, 0x1672f3c3, 0x1672d8c8, 0x167221c9, 0x1672b9ca, 0x16720acb, 0x167240d2, 0x16728ed9,
    0x16727ed9, 0x1672e7dc, 0x1672fddd, 0x16722bdf, 0x1672cde0, 0x167215e0, 0x1672b1e8, 0x16725bed,
    0x16723ef0, 0x1672f4f1, 0x16720af1, 0x1672def2, 0x167224f3, 0x1672c6f9, 0x16720102, 0x16721802,
    0x1672a804, 0x1672ed05, 0x16723008, 0x1672d909, 0x16724b09, 0x1672850e, 0x16727610, 0x1672c412,
    0x16720d13, 0x1672fa17, 0x16722119, 0x1672e41a, 0x16723822, 0x1672b124, 0x16725424, 0x16720b27,
    0x1672d328, 0x1672f22c, 0x16722132, 0x1672053d, 0x1672e53e, 0x1672953f, 0x1672c33f, 0x16723e40,
    0x16726a44, 0x16721e4e, 0x1672fb56, 0x1672da58, 0x1672b467, 0x16724369, 0x16721672, 0x1672e87d,
    0xe87ddd85, 0xe87d158a, 0xe87d4b93, 0xe87da5a6, 0xe87df2a7, 0xe87dd0ad, 0xe87d0fb0, 0xe87d31b2,
    0xe87d59c0, 0xe87df3c3, 0xe87dd8c8, 0xe87d21c9, 0xe87db9ca, 0xe87d0acb, 0xe87d40d2, 0xe87d8ed9,
    0xe87d7ed9, 0xe87de7dc, 0xe87dfddd, 0xe87d2bdf, 0xe87dcde0, 0xe87d15e0, 0xe87db1e8, 0xe87d5bed,
    0xe87d3ef0, 0xe87df4f1, 0xe87d0af1, 0xe87ddef2, 0xe87d24f3, 0xe87dc6f9, 0xe87d0102, 0xe87d1802,
    0xe87da804, 0xe87ded05, 0xe87d3008, 0xe87dd909, 0xe87d4b09, 0xe87d850e, 0xe87d7610, 0xe87dc412,
    0xe87d0d13, 0xe87dfa17, 0xe87d2119, 0xe87de41a, 0xe87d3822, 0xe87db124, 0xe87d5424, 0xe87d0b27,
    0xe87dd328, 0xe87df22c, 0xe87d2132, 0xe87d053d, 0xe87de53e, 0xe87d953f, 0xe87dc33f, 0xe87d3e40,
    0xe87d6a44, 0xe87d1e4e, 0xe87dfb56, 0xe87dda58, 0xe87db467, 0xe87d4369, 0xe87d1672, 0xe87de87d
};

static float mosaic_q3v_dot_avx2(int nb, const block_mosaic_q3_v128 * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    const int32_t * P = (const int32_t *) mosaic_q3_v128_pairs;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q8_K * yb = &y[(i * QK_MOSAIC_Q3_V128) / QK_K];
        const int8_t * q = yb->qs + (i * QK_MOSAIC_Q3_V128) % QK_K;
        __m256i isum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {       // 12 index bytes = 8 pairs = 32 weights
            uint64_t a;
            uint32_t b;
            memcpy(&a, x[i].qs + 12 * k, 8);
            memcpy(&b, x[i].qs + 12 * k + 8, 4);
            const __m256i w = _mm256_setr_epi32(
                P[a & 0xFFF], P[(a >> 12) & 0xFFF], P[(a >> 24) & 0xFFF], P[(a >> 36) & 0xFFF], P[(a >> 48) & 0xFFF],
                P[((a >> 60) | ((uint64_t) b << 4)) & 0xFFF], P[(b >> 8) & 0xFFF], P[(b >> 20) & 0xFFF]);
            isum = mosaic_q1_dot32(isum, w, q + 32 * k);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d) * yb->d), _mm256_cvtepi32_ps(isum), acc);
    }
    return mosaic_hsum_ps(acc) * (1.0f / MOSAIC_Q3_V128_GRID_SCALE);
}
#endif

void ggml_vec_dot_mosaic_q2_v128_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    assert(n % QK_K == 0);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_mosaic_q2_v128 * GGML_RESTRICT x = (const block_mosaic_q2_v128 *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_MOSAIC_Q2_V128;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    *s = mosaic_q2v_dot_avx512(nb, x, y);
#elif defined(__AVX2__)
    *s = mosaic_q2v_dot_avx2(nb, x, y);
#else
    *s = mosaic_q2v_dot_scalar(nb, x, y);
#endif
}

void ggml_vec_dot_mosaic_q3_v128_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    assert(n % QK_K == 0);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_mosaic_q3_v128 * GGML_RESTRICT x = (const block_mosaic_q3_v128 *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_MOSAIC_Q3_V128;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    *s = mosaic_q3v_dot_avx512(nb, x, y);
#elif defined(__AVX2__)
    *s = mosaic_q3v_dot_avx2(nb, x, y);
#else
    *s = mosaic_q3v_dot_scalar(nb, x, y);
#endif
}

float ggml_mosaic_dot_scalar_ref(enum ggml_type type, int n, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    if (type == GGML_TYPE_MOSAIC_Q1_V128) {
        return mosaic_q1_dot_scalar(n / QK_MOSAIC_Q1_V128, (const block_mosaic_q1_v128 *) vx, (const block_q8_K *) vy);
    }
    if (type == GGML_TYPE_MOSAIC_Q2_V128) {
        return mosaic_q2v_dot_scalar(n / QK_MOSAIC_Q2_V128, (const block_mosaic_q2_v128 *) vx, (const block_q8_K *) vy);
    }
    if (type == GGML_TYPE_MOSAIC_Q3_V128) {
        return mosaic_q3v_dot_scalar(n / QK_MOSAIC_Q3_V128, (const block_mosaic_q3_v128 *) vx, (const block_q8_K *) vy);
    }
    return mosaic_dot_scalar(type, n, vx, (const block_q8_K *) vy);
}

// ---------------------------------------------------------------------------------------------
// Batched matmul (prompt processing, speculative verification): decode a weight row once, then
// dot it with many Q8_K activation rows, four at a time. Same integer sums as the kernels above;
// only the float summation order differs. Decoded row layout (nb = n/qk), floats first:
//   Q2: dx[nb] | u[n] | b1[n]            Q3: d[nb] | off[nb] = m - 4d | c[n]
//   V128 (Q1/Q2/Q3_V128): d[nb] | w[n] (signed int8 grid values; the 1/GRID_SCALE factor is applied at the end)
// Per activation row (ggml_mosaic_col_prep): ydy[nb] = dy of the Q8_K block holding weight block
// i, ysum[nb] = dy * sum(q) over weight block i (not used by V128).
// V128 grid values are signed (|w| <= 126), so the SIMD paths use |w| . (q with the sign of w): Q8_K values are in
// [-127, 127], a maddubs pair is at most 2 * 126 * 127 = 32004 and is widened to int32 at once (no int16 sums).
// ---------------------------------------------------------------------------------------------
#if defined(_MSC_VER)
#define MOSAIC_NOINLINE __declspec(noinline)
#else
#define MOSAIC_NOINLINE __attribute__((noinline))
#endif

static inline bool mosaic_is_vq(enum ggml_type t) {
    return t == GGML_TYPE_MOSAIC_Q1_V128 || t == GGML_TYPE_MOSAIC_Q2_V128 || t == GGML_TYPE_MOSAIC_Q3_V128;
}

static inline float mosaic_vq_inv_scale(enum ggml_type t) {
    return t == GGML_TYPE_MOSAIC_Q1_V128 ? 1.0f / 32.0f
         : t == GGML_TYPE_MOSAIC_Q2_V128 ? 1.0f / MOSAIC_Q2_V128_GRID_SCALE
                                         : 1.0f / MOSAIC_Q3_V128_GRID_SCALE;
}

// the 128 int8 grid values of one V128 block, in element order
static void mosaic_vq_decode_block(enum ggml_type t, const uint8_t * GGML_RESTRICT blk, int8_t * GGML_RESTRICT w) {
    const uint8_t * qs = blk + sizeof(ggml_fp16_t);
    if (t == GGML_TYPE_MOSAIC_Q2_V128) {
        for (int v = 0; v < 32; ++v) {
            memcpy(w + 4 * v, mosaic_q2_v128_grid + 4 * qs[v], 4);
        }
        return;
    }
    // 6-bit indices, 4 per 3 bytes LSB-first: Q1_V128 4-dim (8 triples), Q3_V128 2-dim (16 triples)
    for (int k = 0; k < (t == GGML_TYPE_MOSAIC_Q1_V128 ? 8 : 16); ++k) {
        const uint32_t x = (uint32_t) qs[3 * k] | ((uint32_t) qs[3 * k + 1] << 8) | ((uint32_t) qs[3 * k + 2] << 16);
        for (int j = 0; j < 4; ++j) {
            const uint32_t idx = (x >> (6 * j)) & 0x3F;
            if (t == GGML_TYPE_MOSAIC_Q1_V128) {
                memcpy(w + 16 * k + 4 * j, mosaic_q1_v128_grid + 4 * idx, 4);
            } else {
                memcpy(w + 8 * k + 2 * j, mosaic_q3_v128_grid + 2 * idx, 2);
            }
        }
    }
}

size_t ggml_mosaic_decoded_size(enum ggml_type type, int64_t n) {
    const int qk = mosaic_qk(type);
    if (qk == 0) {
        return 0;
    }
    const size_t nb = (size_t) (n / qk);
    if (mosaic_is_vq(type)) {
        return nb * sizeof(float) + (size_t) n;
    }
    return type == GGML_TYPE_MOSAIC_Q3_A128 ? 2 * nb * sizeof(float) + (size_t) n
                                            : nb * sizeof(float) + 2 * (size_t) n;
}

void ggml_mosaic_decode_row(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, void * GGML_RESTRICT dec) {
    const int qk = mosaic_qk(type);
    const int64_t nb = n / qk;
    float * f = (float *) dec;
    if (mosaic_is_vq(type)) {
        const size_t bb = mosaic_block_bytes(type);
        int8_t * w = (int8_t *) (f + nb);
        for (int64_t i = 0; i < nb; ++i) {
            const uint8_t * blk = (const uint8_t *) vx + (size_t) i * bb;
            ggml_fp16_t dh;
            memcpy(&dh, blk, sizeof(dh));
            f[i] = GGML_CPU_FP16_TO_FP32(dh);
            mosaic_vq_decode_block(type, blk, w + i * qk);
        }
        return;
    }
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
// V128: signed weights w . signed q, given aw = |w| and neg = (w < 0): |w| . (q negated where w < 0), exact int32
static inline __m512i mosaic_vq_dot512(__m512i acc, __m512i aw, __mmask64 neg, __m512i q) {
    return mosaic_dot_acc512(acc, aw, _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q));
}
#endif

float ggml_mosaic_dot_decoded(enum ggml_type type, int64_t n, const void * GGML_RESTRICT dec, const void * GGML_RESTRICT vy,
                              const float * GGML_RESTRICT ydy, const float * GGML_RESTRICT ysum) {
    const block_q8_K * y = (const block_q8_K *) vy;
    const int qk = mosaic_qk(type);
    const int64_t nb = n / qk;
    const float * f = (const float *) dec;
    if (mosaic_is_vq(type)) {
        GGML_UNUSED(ysum);
        const int8_t * w = (const int8_t *) (f + nb);
        float acc_f = 0.0f;
#if defined(MOSAIC_AVX512)
        __m512 acc = _mm512_setzero_ps();
        for (int64_t i = 0; i < nb; ++i) {
            __m512i is = _mm512_setzero_si512();
            for (int t = 0; t < qk / 64; ++t) {
                const int64_t e = i * qk + t * 64;
                const __m512i W = _mm512_loadu_si512(w + e);
                is = mosaic_vq_dot512(is, _mm512_abs_epi8(W), _mm512_movepi8_mask(W), _mm512_loadu_si512(mosaic_q8k_ptr(y, e)));
            }
            acc = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[i]), _mm512_cvtepi32_ps(is), acc);
        }
        acc_f = mosaic_hsum_ps512(acc);
#elif defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (int64_t i = 0; i < nb; ++i) {
            __m256i is = _mm256_setzero_si256();
            for (int t = 0; t < qk / 32; ++t) {
                const int64_t e = i * qk + t * 32;
                const __m256i W = _mm256_loadu_si256((const __m256i *) (w + e));
                const __m256i Q = _mm256_loadu_si256((const __m256i *) mosaic_q8k_ptr(y, e));
                is = mosaic_dot_acc(is, _mm256_abs_epi8(W), _mm256_sign_epi8(Q, W));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f[i] * ydy[i]), _mm256_cvtepi32_ps(is), acc);
        }
        acc_f = mosaic_hsum_ps(acc);
#else
        for (int64_t i = 0; i < nb; ++i) {
            const int8_t * q = mosaic_q8k_ptr(y, i * qk);
            int32_t is = 0;
            for (int e = 0; e < qk; ++e) is += w[i * qk + e] * q[e];
            acc_f += f[i] * ydy[i] * (float) is;
        }
#endif
        return acc_f * mosaic_vq_inv_scale(type);
    }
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
    if (mosaic_is_vq(type)) {
        const int8_t * w = (const int8_t *) (f + nb);
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = 0; i < nb; ++i) {
            __m512i i0 = _mm512_setzero_si512(), i1 = i0, i2 = i0, i3 = i0;
            for (int t = 0; t < qk / 64; ++t) {
                const int64_t e = i * qk + t * 64;
                const __m512i W = _mm512_loadu_si512(w + e);
                const __m512i A = _mm512_abs_epi8(W);
                const __mmask64 N = _mm512_movepi8_mask(W);
                i0 = mosaic_vq_dot512(i0, A, N, _mm512_loadu_si512(mosaic_q8k_ptr(y0, e)));
                i1 = mosaic_vq_dot512(i1, A, N, _mm512_loadu_si512(mosaic_q8k_ptr(y1, e)));
                i2 = mosaic_vq_dot512(i2, A, N, _mm512_loadu_si512(mosaic_q8k_ptr(y2, e)));
                i3 = mosaic_vq_dot512(i3, A, N, _mm512_loadu_si512(mosaic_q8k_ptr(y3, e)));
            }
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[0][i]), _mm512_cvtepi32_ps(i0), a0);
            a1 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[1][i]), _mm512_cvtepi32_ps(i1), a1);
            a2 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[2][i]), _mm512_cvtepi32_ps(i2), a2);
            a3 = _mm512_fmadd_ps(_mm512_set1_ps(f[i] * ydy[3][i]), _mm512_cvtepi32_ps(i3), a3);
        }
        const float inv = mosaic_vq_inv_scale(type);
        out[0] = mosaic_hsum_ps512(a0) * inv;
        out[1] = mosaic_hsum_ps512(a1) * inv;
        out[2] = mosaic_hsum_ps512(a2) * inv;
        out[3] = mosaic_hsum_ps512(a3) * inv;
        return;
    }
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
// V128: [d per lane x nS][signed grid values n] (2 blocks per super-block: lanes 0..7 and 8..15).
// AVX2 uses the same layout: each 64-byte vector is two 32-byte halves (lanes 0..7 and 8..15 of the scale vector).
static inline size_t mosaic_il_fbytes(enum ggml_type t, int64_t n) {
    const int64_t nS = n / QK_K, nb = n / mosaic_qk(t);
    const int64_t nf = mosaic_is_vq(t) ? 16 * nS : (t == GGML_TYPE_MOSAIC_Q3_A128 ? 16 : 32) * nS + nb;
    return ((size_t) nf * sizeof(float) + 63) & ~(size_t) 63;
}

// Q2/Q3_V128 with AVX-512 VNNI use the 16-row GEMM below instead of the interleaved rows (Q1_V128 keeps them)
#if defined(MOSAIC_AVX512) && defined(__AVX512VNNI__)
#define MOSAIC_VQ_GEMM 1
#endif
static inline bool mosaic_vq_gemm_ok(enum ggml_type t) {
#if defined(MOSAIC_VQ_GEMM)
    return t == GGML_TYPE_MOSAIC_Q2_V128 || t == GGML_TYPE_MOSAIC_Q3_V128;
#else
    GGML_UNUSED(t);
    return false;
#endif
}

size_t ggml_mosaic_il_size(enum ggml_type type, int64_t n) {
#if defined(__AVX2__)
    const int qk = mosaic_qk(type);
    if (qk == 0 || n % QK_K != 0) {
        return 0;
    }
    if (mosaic_vq_gemm_ok(type)) {
        return ggml_mosaic_vq_group_size(type, n) / 16;
    }
    return mosaic_il_fbytes(type, n) + (type == GGML_TYPE_MOSAIC_Q3_A128 || mosaic_is_vq(type) ? 1 : 2) * (size_t) n;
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
    if (mosaic_vq_gemm_ok(type)) {
        return ((size_t) (n / QK_MOSAIC_Q2_V128) * 8 + 63) & ~(size_t) 63;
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
    if (mosaic_is_vq(type)) {
        const size_t bb = mosaic_block_bytes(type);
        int8_t w[128];
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t S = i / bpS;
            const int b = (int) (i % bpS);
            const uint8_t * blk = (const uint8_t *) vx + (size_t) i * bb;
            ggml_fp16_t dh;
            memcpy(&dh, blk, sizeof(dh));
            const float d = GGML_CPU_FP16_TO_FP32(dh);
            for (int l = 0; l < 16 / bpS; ++l) fv[S * 16 + b * (16 / bpS) + l] = d;
            mosaic_vq_decode_block(type, blk, w);
            for (int k = 0; k < 4; ++k) {
                memcpy(c + S * QK_K + k * 64 + b * U, w + k * U, (size_t) U);
            }
        }
        return;
    }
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
    if (mosaic_vq_gemm_ok(type)) {
        // per weight block: -128 * sum(q) (undoes the +128 bias of the weights), then dy
        int32_t * o = (int32_t *) out;
        for (int64_t i = 0; i < n / qk; ++i) {
            const block_q8_K * yb = &y[(i * qk) / QK_K];
            o[2 * i] = -128 * mosaic_q8k_sum(yb, (int) ((i * qk) % QK_K), qk);
            memcpy(&o[2 * i + 1], &yb->d, sizeof(float));
        }
        return;
    }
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
// V128 kernel in its own (not inlined) function, so the Q2/Q3_A128 code of ggml_mosaic_il_dot_2x4 compiles as before
static MOSAIC_NOINLINE void mosaic_il_vq_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                                                 const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    const int8_t * qp[4];
    for (int j = 0; j < 4; ++j) {
        qp[j]   = (const int8_t *) pre[j];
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
    // |w| and the sign mask of each weight vector are shared by the 4 src1 rows
    for (int64_t S = s0; S < s1; ++S) {
        const int64_t o = S * QK_K;
        __m512i s00 = _mm512_setzero_si512(), s01 = s00, s02 = s00, s03 = s00;
        __m512i s10 = s00, s11 = s00, s12 = s00, s13 = s00;
        for (int t = 0; t < QK_K; t += 64) {
            const __m512i W0 = _mm512_load_si512(c0 + o + t), W1 = _mm512_load_si512(c1 + o + t);
            const __m512i A0 = _mm512_abs_epi8(W0), A1 = _mm512_abs_epi8(W1);
            const __mmask64 N0 = _mm512_movepi8_mask(W0), N1 = _mm512_movepi8_mask(W1);
            __m512i Q;
            Q = _mm512_load_si512(qp[0] + o + t); s00 = mosaic_vq_dot512(s00, A0, N0, Q); s10 = mosaic_vq_dot512(s10, A1, N1, Q);
            Q = _mm512_load_si512(qp[1] + o + t); s01 = mosaic_vq_dot512(s01, A0, N0, Q); s11 = mosaic_vq_dot512(s11, A1, N1, Q);
            Q = _mm512_load_si512(qp[2] + o + t); s02 = mosaic_vq_dot512(s02, A0, N0, Q); s12 = mosaic_vq_dot512(s12, A1, N1, Q);
            Q = _mm512_load_si512(qp[3] + o + t); s03 = mosaic_vq_dot512(s03, A0, N0, Q); s13 = mosaic_vq_dot512(s13, A1, N1, Q);
        }
        const __m512 G0 = _mm512_loadu_ps(f0 + 16 * S), G1 = _mm512_loadu_ps(f1 + 16 * S);
        const __m512 D0 = _mm512_set1_ps(y0[S].d), D1 = _mm512_set1_ps(y1[S].d), D2 = _mm512_set1_ps(y2[S].d), D3 = _mm512_set1_ps(y3[S].d);
        MOSAIC_IL_SCALE(a00, G0, D0, s00); MOSAIC_IL_SCALE(a01, G0, D1, s01); MOSAIC_IL_SCALE(a02, G0, D2, s02); MOSAIC_IL_SCALE(a03, G0, D3, s03);
        MOSAIC_IL_SCALE(a10, G1, D0, s10); MOSAIC_IL_SCALE(a11, G1, D1, s11); MOSAIC_IL_SCALE(a12, G1, D2, s12); MOSAIC_IL_SCALE(a13, G1, D3, s13);
    }
    const float inv = mosaic_vq_inv_scale(type);
    out[0] += mosaic_hsum_ps512(a00) * inv;
    out[1] += mosaic_hsum_ps512(a01) * inv;
    out[2] += mosaic_hsum_ps512(a02) * inv;
    out[3] += mosaic_hsum_ps512(a03) * inv;
    out[4] += mosaic_hsum_ps512(a10) * inv;
    out[5] += mosaic_hsum_ps512(a11) * inv;
    out[6] += mosaic_hsum_ps512(a12) * inv;
    out[7] += mosaic_hsum_ps512(a13) * inv;
}

void ggml_mosaic_il_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                            const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    if (mosaic_is_vq(type)) {
        mosaic_il_vq_dot_2x4(type, n, s0, s1, dec0, dec1, vys, pre, out);
        return;
    }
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

// one V128 pass: 2 weight rows x 2 src1 rows (qa, qb) over half h (= block h) of the super-block at c0/c1/qa/qb.
// Signed weights: |w| . sign(q, w), each maddubs pair (<= 32004) widened to int32 right away.
static inline void mosaic_il_vq_2x2(const uint8_t * GGML_RESTRICT c0, const uint8_t * GGML_RESTRICT c1,
                                    const int8_t * GGML_RESTRICT qa, const int8_t * GGML_RESTRICT qb, int h,
                                    __m256 G0, __m256 G1, __m256 Da, __m256 Db,
                                    __m256 * a0a, __m256 * a0b, __m256 * a1a, __m256 * a1b) {
    __m256i s0a = _mm256_setzero_si256(), s0b = s0a, s1a = s0a, s1b = s0a;
    for (int t = 32 * h; t < QK_K; t += 64) {
        const __m256i W0 = MOSAIC_IL_LD(c0 + t), W1 = MOSAIC_IL_LD(c1 + t);
        const __m256i A0 = _mm256_abs_epi8(W0), A1 = _mm256_abs_epi8(W1);
        __m256i Q = MOSAIC_IL_LD(qa + t);
        s0a = mosaic_dot_acc(s0a, A0, _mm256_sign_epi8(Q, W0)); s1a = mosaic_dot_acc(s1a, A1, _mm256_sign_epi8(Q, W1));
        Q = MOSAIC_IL_LD(qb + t);
        s0b = mosaic_dot_acc(s0b, A0, _mm256_sign_epi8(Q, W0)); s1b = mosaic_dot_acc(s1b, A1, _mm256_sign_epi8(Q, W1));
    }
    *a0a = _mm256_fmadd_ps(_mm256_mul_ps(G0, Da), _mm256_cvtepi32_ps(s0a), *a0a);
    *a0b = _mm256_fmadd_ps(_mm256_mul_ps(G0, Db), _mm256_cvtepi32_ps(s0b), *a0b);
    *a1a = _mm256_fmadd_ps(_mm256_mul_ps(G1, Da), _mm256_cvtepi32_ps(s1a), *a1a);
    *a1b = _mm256_fmadd_ps(_mm256_mul_ps(G1, Db), _mm256_cvtepi32_ps(s1b), *a1b);
}

// 2 interleaved weight rows x 4 prepared src1 rows over super-blocks [s0, s1): out[r * 4 + j] += partial dot
// V128 kernel in its own (not inlined) function, so the Q2/Q3_A128 code of ggml_mosaic_il_dot_2x4 compiles as before
static MOSAIC_NOINLINE void mosaic_il_vq_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                                                 const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    const int8_t * qp[4];
    const block_q8_K * y[4];
    for (int j = 0; j < 4; ++j) {
        qp[j]   = (const int8_t *) pre[j];
        y[j]    = (const block_q8_K *) vys[j];
    }
    const size_t fb = mosaic_il_fbytes(type, n);
    const float * f0 = (const float *) dec0;
    const float * f1 = (const float *) dec1;
    const uint8_t * c0 = (const uint8_t *) dec0 + fb;
    const uint8_t * c1 = (const uint8_t *) dec1 + fb;
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
    __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
    for (int64_t S = s0; S < s1; ++S) {
        const int64_t o = S * QK_K;
        const __m256 D0 = _mm256_set1_ps(y[0][S].d), D1 = _mm256_set1_ps(y[1][S].d);
        const __m256 D2 = _mm256_set1_ps(y[2][S].d), D3 = _mm256_set1_ps(y[3][S].d);
        for (int h = 0; h < 2; ++h) {
            const __m256 G0 = _mm256_loadu_ps(f0 + 16 * S + 8 * h), G1 = _mm256_loadu_ps(f1 + 16 * S + 8 * h);
            mosaic_il_vq_2x2(c0 + o, c1 + o, qp[0] + o, qp[1] + o, h, G0, G1, D0, D1, &a00, &a01, &a10, &a11);
            mosaic_il_vq_2x2(c0 + o, c1 + o, qp[2] + o, qp[3] + o, h, G0, G1, D2, D3, &a02, &a03, &a12, &a13);
        }
    }
    const float inv = mosaic_vq_inv_scale(type);
    out[0] += mosaic_hsum_ps(a00) * inv;
    out[1] += mosaic_hsum_ps(a01) * inv;
    out[2] += mosaic_hsum_ps(a02) * inv;
    out[3] += mosaic_hsum_ps(a03) * inv;
    out[4] += mosaic_hsum_ps(a10) * inv;
    out[5] += mosaic_hsum_ps(a11) * inv;
    out[6] += mosaic_hsum_ps(a12) * inv;
    out[7] += mosaic_hsum_ps(a13) * inv;
}

void ggml_mosaic_il_dot_2x4(enum ggml_type type, int64_t n, int64_t s0, int64_t s1, const void * GGML_RESTRICT dec0,
                            const void * GGML_RESTRICT dec1, const void * const * vys, const void * const * pre, float * out) {
    if (mosaic_is_vq(type)) {
        mosaic_il_vq_dot_2x4(type, n, s0, s1, dec0, dec1, vys, pre, out);
        return;
    }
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

// ---------------------------------------------------------------------------------------------
// Q2/Q3_V128 GEMM for prompt-sized batches (AVX-512 VNNI). A group holds 16 weight rows decoded to int8 + 128
// (unsigned, for VPDPBUSD). Per 128-value block: 32 vectors, vector k = dword k of the 16 rows (lane = row), then
// 16 floats d * inv_scale. The src1 side broadcasts 4 int8 quants of one row to all lanes, so one VPDPBUSD does
// 4 MACs for 16 rows, and one convert + FMA per 32 VPDPBUSD applies the block scales. The accumulator starts at
// -128 * sum(q) of the block (from ggml_mosaic_il_prep_col), so the int32 sums equal those of vec_dot.
// ---------------------------------------------------------------------------------------------
#define MOSAIC_VQ_BLK (32 * 64 + 64)

size_t ggml_mosaic_vq_group_size(enum ggml_type type, int64_t n) {
    if (!mosaic_vq_gemm_ok(type) || n % QK_K != 0) {
        return 0;
    }
    return (size_t) (n / QK_MOSAIC_Q2_V128) * MOSAIC_VQ_BLK;
}

#if defined(MOSAIC_VQ_GEMM)
// 16x16 dword transpose: out[c] lane r = in[r] lane c
static inline void mosaic_tr16(const __m512i * in, __m512i * out) {
    __m512i t[16], u[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm512_unpacklo_epi32(in[2 * i], in[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(in[2 * i], in[2 * i + 1]);
    }
    // u[4i + c]: rows 4i..4i+3 of column 4k + c in 128-bit lane k
    for (int i = 0; i < 4; ++i) {
        u[4 * i + 0] = _mm512_unpacklo_epi64(t[4 * i + 0], t[4 * i + 2]);
        u[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i + 0], t[4 * i + 2]);
        u[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        u[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int c = 0; c < 4; ++c) {
        const __m512i x = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88), y = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xdd);
        const __m512i z = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88), w = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xdd);
        out[c]      = _mm512_shuffle_i32x4(x, z, 0x88);
        out[4 + c]  = _mm512_shuffle_i32x4(y, w, 0x88);
        out[8 + c]  = _mm512_shuffle_i32x4(x, z, 0xdd);
        out[12 + c] = _mm512_shuffle_i32x4(y, w, 0xdd);
    }
}

void ggml_mosaic_vq_decode_group(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, size_t nb01, int64_t nrows, void * GGML_RESTRICT out) {
    const int64_t nb = n / QK_MOSAIC_Q2_V128;
    const size_t  bb = mosaic_block_bytes(type);
    const __m512i bias = _mm512_set1_epi8((char) 0x80);
    __m512i T[16];
    if (type == GGML_TYPE_MOSAIC_Q2_V128) {
        for (int t = 0; t < 16; ++t) {
            T[t] = _mm512_xor_si512(_mm512_loadu_si512((const void *) (mosaic_q2_v128_grid + 64 * t)), bias);
        }
    } else {
        T[0] = _mm512_xor_si512(_mm512_loadu_si512((const void *) (mosaic_q3_v128_grid +  0)), bias);
        T[1] = _mm512_xor_si512(_mm512_loadu_si512((const void *) (mosaic_q3_v128_grid + 64)), bias);
    }
#define MQ3_L(b) -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0, -1,(b)+2,(b)+1,(b)+0
    const __m512i c0 = _mm512_set_epi8(MQ3_L(9), MQ3_L(6), MQ3_L(3), MQ3_L(0));
    const __m512i c4 = _mm512_set_epi8(MQ3_L(13), MQ3_L(10), MQ3_L(7), MQ3_L(4));
#undef MQ3_L
    const float inv = mosaic_vq_inv_scale(type);
    __m512i rows[16], cols[16];
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * o = (uint8_t *) out + i * MOSAIC_VQ_BLK;
        float * dw = (float *) (o + 32 * 64);
        for (int h = 0; h < 2; ++h) {   // dwords 16h .. 16h + 15 of the block
            for (int r = 0; r < 16; ++r) {
                if (r >= nrows) {
                    rows[r] = bias;   // zero weights
                    continue;
                }
                const uint8_t * qs = (const uint8_t *) vx + r * nb01 + i * bb + sizeof(ggml_fp16_t);
                if (type == GGML_TYPE_MOSAIC_Q2_V128) {
                    rows[r] = mosaic_q2v_lookup16(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (qs + 16 * h))), T);
                } else {
                    const __m512i a0 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs + 24 * h)), c0);
                    const __m512i a1 = mosaic_v_idx16(_mm_loadu_si128((const __m128i *) (qs + 24 * h + 8)), c4);
                    rows[r] = mosaic_q3v_lookup32(a0, a1, T[0], T[1]);
                }
            }
            mosaic_tr16(rows, cols);
            for (int k = 0; k < 16; ++k) {
                _mm512_store_si512((__m512i *) (o + (16 * h + k) * 64), cols[k]);
            }
        }
        for (int r = 0; r < 16; ++r) {
            ggml_fp16_t dh = 0;
            if (r < nrows) {
                memcpy(&dh, (const uint8_t *) vx + r * nb01 + i * bb, sizeof(dh));
            }
            dw[r] = GGML_CPU_FP16_TO_FP32(dh) * inv;
        }
    }
}

// 4 bytes at p to all lanes, as a load (not via a general register)
#define MOSAIC_VQ_BCAST(p) _mm512_broadcastd_epi32(_mm_loadu_si32(p))
#define MOSAIC_VQ_SCALE(f, D, Y, s) f = _mm512_fmadd_ps(_mm512_mul_ps(D, Y), _mm512_cvtepi32_ps(s), f)

// 2 groups (32 weight rows) x 4 src1 rows (Q8_K + ggml_mosaic_il_prep_col data) over blocks [b0, b1): out[32 * j + r] +=
void ggml_mosaic_vq_gemm_2x4(int64_t b0, int64_t b1, const void * GGML_RESTRICT g0, const void * GGML_RESTRICT g1,
                             const void * const * vys, const void * const * pre, float * GGML_RESTRICT out) {
    const block_q8_K * y0 = (const block_q8_K *) vys[0];
    const block_q8_K * y1 = (const block_q8_K *) vys[1];
    const block_q8_K * y2 = (const block_q8_K *) vys[2];
    const block_q8_K * y3 = (const block_q8_K *) vys[3];
    const int32_t * p0 = (const int32_t *) pre[0];
    const int32_t * p1 = (const int32_t *) pre[1];
    const int32_t * p2 = (const int32_t *) pre[2];
    const int32_t * p3 = (const int32_t *) pre[3];
    __m512 f00 = _mm512_loadu_ps(out +  0), f10 = _mm512_loadu_ps(out + 16);
    __m512 f01 = _mm512_loadu_ps(out + 32), f11 = _mm512_loadu_ps(out + 48);
    __m512 f02 = _mm512_loadu_ps(out + 64), f12 = _mm512_loadu_ps(out + 80);
    __m512 f03 = _mm512_loadu_ps(out + 96), f13 = _mm512_loadu_ps(out + 112);
    for (int64_t i = b0; i < b1; ++i) {
        const uint8_t * w0 = (const uint8_t *) g0 + i * MOSAIC_VQ_BLK;
        const uint8_t * w1 = (const uint8_t *) g1 + i * MOSAIC_VQ_BLK;
        const int64_t e = (i & 1) * QK_MOSAIC_Q2_V128;
        const int32_t * q0 = (const int32_t *) (y0[i >> 1].qs + e);
        const int32_t * q1 = (const int32_t *) (y1[i >> 1].qs + e);
        const int32_t * q2 = (const int32_t *) (y2[i >> 1].qs + e);
        const int32_t * q3 = (const int32_t *) (y3[i >> 1].qs + e);
        __m512i s00 = _mm512_set1_epi32(p0[2 * i]), s01 = _mm512_set1_epi32(p1[2 * i]);
        __m512i s02 = _mm512_set1_epi32(p2[2 * i]), s03 = _mm512_set1_epi32(p3[2 * i]);
        __m512i s10 = s00, s11 = s01, s12 = s02, s13 = s03;
        for (int k = 0; k < 32; ++k) {
            const __m512i W0 = _mm512_load_si512((const __m512i *) (w0 + 64 * k));
            const __m512i W1 = _mm512_load_si512((const __m512i *) (w1 + 64 * k));
            __m512i Q;
            Q = MOSAIC_VQ_BCAST(q0 + k); s00 = _mm512_dpbusd_epi32(s00, W0, Q); s10 = _mm512_dpbusd_epi32(s10, W1, Q);
            Q = MOSAIC_VQ_BCAST(q1 + k); s01 = _mm512_dpbusd_epi32(s01, W0, Q); s11 = _mm512_dpbusd_epi32(s11, W1, Q);
            Q = MOSAIC_VQ_BCAST(q2 + k); s02 = _mm512_dpbusd_epi32(s02, W0, Q); s12 = _mm512_dpbusd_epi32(s12, W1, Q);
            Q = MOSAIC_VQ_BCAST(q3 + k); s03 = _mm512_dpbusd_epi32(s03, W0, Q); s13 = _mm512_dpbusd_epi32(s13, W1, Q);
        }
        const __m512 D0 = _mm512_load_ps((const float *) (w0 + 32 * 64));
        const __m512 D1 = _mm512_load_ps((const float *) (w1 + 32 * 64));
        __m512 Y;
        Y = _mm512_set1_ps(((const float *) p0)[2 * i + 1]); MOSAIC_VQ_SCALE(f00, D0, Y, s00); MOSAIC_VQ_SCALE(f10, D1, Y, s10);
        Y = _mm512_set1_ps(((const float *) p1)[2 * i + 1]); MOSAIC_VQ_SCALE(f01, D0, Y, s01); MOSAIC_VQ_SCALE(f11, D1, Y, s11);
        Y = _mm512_set1_ps(((const float *) p2)[2 * i + 1]); MOSAIC_VQ_SCALE(f02, D0, Y, s02); MOSAIC_VQ_SCALE(f12, D1, Y, s12);
        Y = _mm512_set1_ps(((const float *) p3)[2 * i + 1]); MOSAIC_VQ_SCALE(f03, D0, Y, s03); MOSAIC_VQ_SCALE(f13, D1, Y, s13);
    }
    _mm512_storeu_ps(out +  0, f00); _mm512_storeu_ps(out + 16, f10);
    _mm512_storeu_ps(out + 32, f01); _mm512_storeu_ps(out + 48, f11);
    _mm512_storeu_ps(out + 64, f02); _mm512_storeu_ps(out + 80, f12);
    _mm512_storeu_ps(out + 96, f03); _mm512_storeu_ps(out + 112, f13);
}

// 2 groups x 8 src1 rows at a fixed stride (Q8_K rows ys bytes apart, prepared rows ps bytes apart): out[32 * j + r] +=
// 16 int32 accumulators hide the VPDPBUSD latency; the float sums stay in out (one load + store per block)
#define MQ8_Q(j)  ((const int32_t *) (yb + (j) * ys))
#define MQ8_P(j)  ((const int32_t *) (pb + (j) * ps))
#define MQ8_DOT(j) Q = MOSAIC_VQ_BCAST(MQ8_Q(j) + k); s0##j = _mm512_dpbusd_epi32(s0##j, W0, Q); s1##j = _mm512_dpbusd_epi32(s1##j, W1, Q)
#define MQ8_INIT(j) __m512i s0##j = _mm512_set1_epi32(MQ8_P(j)[2 * i]), s1##j = s0##j
#define MQ8_OUT(j) do { \
        const __m512 Y = _mm512_set1_ps(((const float *) MQ8_P(j))[2 * i + 1]); \
        float * o = out + 32 * (j); \
        _mm512_storeu_ps(o,      _mm512_fmadd_ps(_mm512_mul_ps(D0, Y), _mm512_cvtepi32_ps(s0##j), _mm512_loadu_ps(o))); \
        _mm512_storeu_ps(o + 16, _mm512_fmadd_ps(_mm512_mul_ps(D1, Y), _mm512_cvtepi32_ps(s1##j), _mm512_loadu_ps(o + 16))); \
    } while (0)

void ggml_mosaic_vq_gemm_2x8(int64_t b0, int64_t b1, const void * GGML_RESTRICT g0, const void * GGML_RESTRICT g1,
                             const void * vy, size_t ys, const void * pre, size_t ps, float * GGML_RESTRICT out) {
    for (int64_t i = b0; i < b1; ++i) {
        const uint8_t * w0 = (const uint8_t *) g0 + i * MOSAIC_VQ_BLK;
        const uint8_t * w1 = (const uint8_t *) g1 + i * MOSAIC_VQ_BLK;
        const char * yb = (const char *) (((const block_q8_K *) vy)[i >> 1].qs + (i & 1) * QK_MOSAIC_Q2_V128);
        const char * pb = (const char *) pre;
        MQ8_INIT(0); MQ8_INIT(1); MQ8_INIT(2); MQ8_INIT(3); MQ8_INIT(4); MQ8_INIT(5); MQ8_INIT(6); MQ8_INIT(7);
        for (int k = 0; k < 32; ++k) {
            const __m512i W0 = _mm512_load_si512((const __m512i *) (w0 + 64 * k));
            const __m512i W1 = _mm512_load_si512((const __m512i *) (w1 + 64 * k));
            __m512i Q;
            MQ8_DOT(0); MQ8_DOT(1); MQ8_DOT(2); MQ8_DOT(3); MQ8_DOT(4); MQ8_DOT(5); MQ8_DOT(6); MQ8_DOT(7);
        }
        const __m512 D0 = _mm512_load_ps((const float *) (w0 + 32 * 64));
        const __m512 D1 = _mm512_load_ps((const float *) (w1 + 32 * 64));
        MQ8_OUT(0); MQ8_OUT(1); MQ8_OUT(2); MQ8_OUT(3); MQ8_OUT(4); MQ8_OUT(5); MQ8_OUT(6); MQ8_OUT(7);
    }
}
#undef MQ8_Q
#undef MQ8_P
#undef MQ8_DOT
#undef MQ8_INIT
#undef MQ8_OUT
#else
void ggml_mosaic_vq_decode_group(enum ggml_type type, int64_t n, const void * GGML_RESTRICT vx, size_t nb01, int64_t nrows, void * GGML_RESTRICT out) {
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(nb01); GGML_UNUSED(nrows); GGML_UNUSED(out);
    GGML_ABORT("ggml_mosaic_vq_decode_group needs AVX-512 VNNI");
}
void ggml_mosaic_vq_gemm_2x4(int64_t b0, int64_t b1, const void * GGML_RESTRICT g0, const void * GGML_RESTRICT g1,
                             const void * const * vys, const void * const * pre, float * GGML_RESTRICT out) {
    GGML_UNUSED(b0); GGML_UNUSED(b1); GGML_UNUSED(g0); GGML_UNUSED(g1); GGML_UNUSED(vys); GGML_UNUSED(pre); GGML_UNUSED(out);
    GGML_ABORT("ggml_mosaic_vq_gemm_2x4 needs AVX-512 VNNI");
}
void ggml_mosaic_vq_gemm_2x8(int64_t b0, int64_t b1, const void * GGML_RESTRICT g0, const void * GGML_RESTRICT g1,
                             const void * vy, size_t ys, const void * pre, size_t ps, float * GGML_RESTRICT out) {
    GGML_UNUSED(b0); GGML_UNUSED(b1); GGML_UNUSED(g0); GGML_UNUSED(g1); GGML_UNUSED(vy); GGML_UNUSED(ys); GGML_UNUSED(pre); GGML_UNUSED(ps); GGML_UNUSED(out);
    GGML_ABORT("ggml_mosaic_vq_gemm_2x8 needs AVX-512 VNNI");
}
#endif // MOSAIC_VQ_GEMM
