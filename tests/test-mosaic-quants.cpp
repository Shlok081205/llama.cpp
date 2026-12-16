// Mosaic types: CPU vec_dot (SIMD or scalar) vs float reference, and dequantize vs an independent decoder.
//
// Blocks are filled with random codes and scales (Mosaic supplies real codes; there is no quantizer).
// The reference dot is sum(dequant(w) * dequant(q8_K(x))), so the only allowed difference is float
// rounding in the accumulation order.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <random>
#include <vector>

static const float L2[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};

static uint16_t f32_to_f16(float f) { return ggml_fp32_to_fp16(f); }
static float    f16_to_f32(uint16_t h) { return ggml_fp16_to_fp32(h); }

// independent decoders, written from the format description (not from ggml-quants.c)
static void decode_q2(const uint8_t * blk, int qk, float * out) {
    uint16_t dh; memcpy(&dh, blk, 2);
    const float d = f16_to_f32(dh);
    for (int e = 0; e < qk; ++e) {
        const int u = (blk[2 + e / 4] >> (2 * (e % 4))) & 3;
        out[e] = d * L2[u];
    }
}

static void decode_q3(const uint8_t * blk, float * out) {
    uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
    const float d = f16_to_f32(dh), m = f16_to_f32(mh);
    const uint8_t * qs = blk + 4;
    for (int e = 0; e < 128; ++e) {
        int c = 0;
        for (int b = 0; b < 3; ++b) {
            const int bit = 3 * e + b;
            c |= ((qs[bit / 8] >> (bit % 8)) & 1) << b;
        }
        out[e] = d * (c - 4) + m;
    }
}

// Mosaic Q1_V128: independent copy of the 4 x 64 int8 grid (src/quantization/mosaic_q1_v128.py), w = d * grid / 32
static const int8_t Q1V_GRID[256] = {-62,1,-24,13,-61,-5,7,-25,-55,-30,22,14,-53,53,-3,0,-46,18,17,39,-45,18,46,-2,-44,3,-38,-38,-39,-43,-28,0,-39,-20,-17,55,-35,31,-48,6,-32,-52,7,-33,-31,20,-2,-2,-31,33,13,-46,-27,-11,42,-51,-23,36,-24,49,-21,-13,-1,19,-20,-9,18,-14,-19,-24,63,-5,-19,-7,-42,25,-18,-17,41,43,-18,-13,-3,-49,-16,-52,25,8,-13,-2,-25,-13,-13,54,31,-5,-11,47,-34,-29,-7,-8,-70,-9,-7,13,24,15,-6,-50,-3,44,-5,-38,-41,-37,-3,44,27,44,0,20,-12,20,2,-33,-7,-6,2,0,8,64,2,20,47,-26,2,23,-1,-20,2,63,-10,11,5,16,-21,-65,7,17,66,19,8,-42,-45,18,11,-14,31,2,11,34,-53,14,13,-4,-38,53,14,-42,38,-31,15,-14,2,25,18,-70,-6,-4,18,-8,2,-25,21,6,28,-57,22,-1,-23,3,22,53,11,-39,24,9,-45,-34,26,-36,-5,-55,26,18,14,1,27,-43,41,27,35,32,-11,43,37,4,33,41,41,43,-24,-9,41,50,32,7,44,-32,-34,-16,45,-32,-12,40,47,0,49,-15,48,1,-52,15,50,-33,13,-6,56,10,-4,-36,65,6,0,13};

static void decode_q1v(const uint8_t * blk, float * out) {
    uint16_t dh; memcpy(&dh, blk, 2);
    const float d = f16_to_f32(dh) * (1.0f / 32.0f);
    for (int e = 0; e < 32; ++e) {
        int idx = 0;
        for (int b = 0; b < 6; ++b) {
            const int bit = 6 * e + b;
            idx |= ((blk[2 + bit / 8] >> (bit % 8)) & 1) << b;
        }
        for (int j = 0; j < 4; ++j) out[4 * e + j] = d * Q1V_GRID[4 * idx + j];
    }
}

static int test_type(ggml_type type, int n, std::mt19937 & rng) {
    const auto * tt  = ggml_get_type_traits(type);
    const auto * ttc = ggml_get_type_traits_cpu(type);
    const int qk = (int) tt->blck_size;
    const size_t row_bytes = ggml_row_size(type, n);
    std::vector<uint8_t> w(row_bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.002f, 0.05f), offs(-0.02f, 0.02f), act(-3.0f, 3.0f);
    for (auto & b : w) b = (uint8_t) byte(rng);
    const size_t bsz = tt->type_size;
    for (int i = 0; i < n / qk; ++i) {
        const uint16_t d = f32_to_f16(scale(rng));
        memcpy(&w[i * bsz], &d, 2);
        if (type == GGML_TYPE_MOSAIC_Q3_A128) {
            const uint16_t m = f32_to_f16(offs(rng));
            memcpy(&w[i * bsz + 2], &m, 2);
        }
    }

    // 1) dequantize == independent decoder (bit-exact)
    std::vector<float> wf(n), wr(n);
    tt->to_float(w.data(), wf.data(), n);
    for (int i = 0; i < n / qk; ++i) {
        if (type == GGML_TYPE_MOSAIC_Q3_A128) decode_q3(&w[i * bsz], &wr[i * qk]);
        else if (type == GGML_TYPE_MOSAIC_Q1_V128) decode_q1v(&w[i * bsz], &wr[i * qk]);
        else                                  decode_q2(&w[i * bsz], qk, &wr[i * qk]);
    }
    for (int i = 0; i < n; ++i) {
        if (wf[i] != wr[i]) {
            printf("%s: dequant mismatch at %d: %g vs %g\n", tt->type_name, i, wf[i], wr[i]);
            return 1;
        }
    }

    // 2) vec_dot vs float reference on the same quantized activations
    std::vector<float> x(n);
    for (auto & v : x) v = act(rng);
    const ggml_type vt = ttc->vec_dot_type;
    if (vt != GGML_TYPE_Q8_K) { printf("%s: unexpected vec_dot_type\n", tt->type_name); return 1; }
    std::vector<uint8_t> xq(ggml_row_size(vt, n));
    ggml_get_type_traits_cpu(vt)->from_float(x.data(), xq.data(), n);
    std::vector<float> xd(n);
    const size_t q8k_bytes = ggml_type_size(vt);  // block_q8_K: float d, int8 qs[256], int16 bsums[16] (no to_float in ggml)
    for (int b = 0; b < n / 256; ++b) {
        const uint8_t * yb = &xq[b * q8k_bytes];
        float d; memcpy(&d, yb, 4);
        for (int j = 0; j < 256; ++j) xd[b * 256 + j] = d * (int8_t) yb[4 + j];
    }
    double ref = 0.0, mag = 0.0;
    for (int i = 0; i < n; ++i) { ref += (double) wf[i] * xd[i]; mag += std::fabs((double) wf[i] * xd[i]); }
    float got = 0.0f;
    ttc->vec_dot(n, &got, 0, w.data(), 0, xq.data(), 0, 1);
    // activations are Q8_K: allow fp32 accumulation error
    const double tol = 2e-3 * mag / std::sqrt((double) n) + 1e-4 * mag;
    const double err = std::fabs(got - ref);
    printf("%-15s n=%5d  got=%12.6f  ref=%12.6f  err=%.3g  tol=%.3g  %s\n",
           tt->type_name, n, got, ref, err, tol, err <= tol ? "ok" : "FAIL");
    return err <= tol ? 0 : 1;
}

// 3) ggml_mul_mat with several src1 rows (the batched decode-once path) == per-pair vec_dot
static int test_mul_mat(ggml_type type, int n, int rows, int batch, int threads, std::mt19937 & rng) {
    const auto * tt  = ggml_get_type_traits(type);
    const auto * ttc = ggml_get_type_traits_cpu(type);
    const int qk = (int) tt->blck_size;
    const size_t row_bytes = ggml_row_size(type, n);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.002f, 0.05f), offs(-0.02f, 0.02f), act(-3.0f, 3.0f);

    ggml_init_params ip = { (size_t) 64 * 1024 * 1024 + (size_t) n * batch * 12 + row_bytes * rows, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, type, n, rows);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, batch);
    uint8_t * wd = (uint8_t *) W->data;
    for (size_t i = 0; i < row_bytes * rows; ++i) wd[i] = (uint8_t) byte(rng);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n / qk; ++i) {
            uint8_t * blk = wd + r * row_bytes + i * tt->type_size;
            const uint16_t d = f32_to_f16(scale(rng));
            memcpy(blk, &d, 2);
            if (type == GGML_TYPE_MOSAIC_Q3_A128) { const uint16_t m = f32_to_f16(offs(rng)); memcpy(blk + 2, &m, 2); }
        }
    }
    float * xd = (float *) X->data;
    for (int i = 0; i < n * batch; ++i) xd[i] = act(rng);

    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, threads);

    // error relative to the RMS of the outputs: the two paths only differ in float summation order
    std::vector<uint8_t> xq(ggml_row_size(ttc->vec_dot_type, n));
    double max_abs = 0.0, sq = 0.0;
    for (int b = 0; b < batch; ++b) {
        ggml_get_type_traits_cpu(ttc->vec_dot_type)->from_float(xd + (size_t) b * n, xq.data(), n);
        for (int r = 0; r < rows; ++r) {
            float ref = 0.0f;
            ttc->vec_dot(n, &ref, 0, wd + r * row_bytes, 0, xq.data(), 0, 1);
            const float got = ((float *) Y->data)[(size_t) b * rows + r];
            max_abs = std::max(max_abs, (double) std::fabs(got - ref));
            sq += (double) ref * ref;
        }
    }
    ggml_free(ctx);
    const double worst = max_abs / std::sqrt(sq / ((double) rows * batch));
    const bool ok = worst <= 1e-5;
    printf("%-15s mul_mat n=%5d rows=%d batch=%d threads=%d  max err/rms=%.2e  %s\n",
           tt->type_name, n, rows, batch, threads, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// 4) speed: one vec_dot over a 4096-wide row (ns per call); informational, never fails
static void bench_vec_dot(ggml_type type, std::mt19937 & rng) {
    const auto * tt  = ggml_get_type_traits(type);
    const auto * ttc = ggml_get_type_traits_cpu(type);
    const int n = 4096, rows = 512;
    const size_t row_bytes = ggml_row_size(type, n);
    std::vector<uint8_t> w(row_bytes * rows);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto & b : w) b = (uint8_t) byte(rng);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n / (int) tt->blck_size; ++i) {
            const uint16_t d = f32_to_f16(0.01f);
            memcpy(&w[r * row_bytes + i * tt->type_size], &d, 2);
        }
    }
    std::vector<float> x(n);
    std::uniform_real_distribution<float> act(-3.0f, 3.0f);
    for (auto & v : x) v = act(rng);
    std::vector<uint8_t> xq(ggml_row_size(ttc->vec_dot_type, n));
    ggml_get_type_traits_cpu(ttc->vec_dot_type)->from_float(x.data(), xq.data(), n);
    float sink = 0.0f, s = 0.0f;
    const int reps = 40;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < reps; ++k) {
        for (int r = 0; r < rows; ++r) {
            ttc->vec_dot(n, &s, 0, &w[r * row_bytes], 0, xq.data(), 0, 1);
            sink += s;
        }
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / ((double) reps * rows);
    printf("%-15s speed  n=%d  %7.1f ns/row  %6.2f GB/s weights  (%g)\n", tt->type_name, n, ns, row_bytes / ns, (double) (sink != 0.0f));
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(1234);
    int fails = 0;
    for (ggml_type t : {GGML_TYPE_MOSAIC_Q2_G64, GGML_TYPE_MOSAIC_Q2_G128, GGML_TYPE_MOSAIC_Q3_A128, GGML_TYPE_MOSAIC_Q1_V128}) {
        for (int n : {256, 512, 3584, 4096, 12288, 18944}) {
            for (int rep = 0; rep < 3; ++rep) {
                fails += test_type(t, n, rng);
            }
        }
        for (int batch : {1, 5, 8}) {
            for (int threads : {1, 4}) {
                fails += test_mul_mat(t, 4096, 48, batch, threads, rng);
            }
        }
        // prompt-sized batches: many weight rows and src1 rows, wide rows (ffn_down), odd tails
        fails += test_mul_mat(t, 4096, 256, 512, 6, rng);
        fails += test_mul_mat(t, 12288, 128, 512, 6, rng);
        fails += test_mul_mat(t, 4096, 200, 37, 6, rng);
        fails += test_mul_mat(t, 18944, 64, 33, 6, rng);
    }
    for (ggml_type t : {GGML_TYPE_MOSAIC_Q2_G64, GGML_TYPE_MOSAIC_Q2_G128, GGML_TYPE_MOSAIC_Q3_A128, GGML_TYPE_MOSAIC_Q1_V128, GGML_TYPE_Q4_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
        bench_vec_dot(t, rng);
    }
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
