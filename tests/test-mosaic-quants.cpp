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
#include <cstdlib>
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

// Q2_V128 / Q3_V128: independent copies of the codebooks (Mosaic src/quantization/vq_grids), generic bit reader
static const int8_t Q2V_GRID[1024] = {-114,6,-28,-19,-103,-19,30,16,-101,5,-23,42,-99,-55,-36,16,-99,-35,19,-39,-96,15,59,-14,-93,58,12,11,-91,24,37,58,-87,34,-3,-50,-81,-49,12,49,-76,-19,-38,-72,-76,0,-76,-5,-76,71,-51,17,-73,-24,-26,-5,-73,12,14,-9,-73,62,48,-45,-72,7,-78,51,-69,-82,26,-7,-69,-3,36,-60,-68,-67,-21,-37,-67,37,-64,-59,-66,-57,71,26,-66,-39,-35,79,-66,4,92,25,-66,85,-12,-35,-64,29,-15,27,-64,58,-21,78,-63,-43,86,-35,-63,26,-36,-14,-62,-54,-79,-26,-60,-32,13,-4,-60,-7,10,32,-58,-98,-29,39,-58,7,2,84,-57,-57,19,-83,-57,67,62,20,-56,-29,50,84,-56,-11,-7,-41,-54,20,41,31,-52,-26,48,-13,-52,31,-2,-96,-50,-37,-66,21,-50,-15,-29,31,-48,93,10,37,-47,20,60,-21,-46,-56,-16,25,-45,34,18,2,-44,48,-82,-5,-41,32,-4,-38,-39,-39,31,26,-39,-26,-38,-25,-39,9,-34,61,-38,4,-14,-2,-36,42,56,78,-36,60,-10,-3,-35,17,78,-75,-34,-47,17,-35,-34,58,-25,34,-33,0,25,-24,-32,-79,28,58,-32,-1,-68,-21,-32,19,-50,16,-31,-84,-24,-11,-31,-34,-9,-1,-29,-1,26,53,-29,45,12,54,-29,54,33,-23,-28,-34,-1,61,-28,-32,57,-55,-28,0,50,8,-28,14,-37,-59,-28,21,32,-59,-28,46,-71,45,-28,50,96,-25,-28,69,19,-69,-27,-19,68,44,-26,-34,-67,-56,-26,-12,6,-71,-26,24,-6,28,-23,-50,-16,-58,-23,-3,14,12,-22,-54,-59,69,-22,3,-114,-36,-21,26,79,17,-21,45,-37,-22,-20,-20,-30,-106,-19,-91,-55,-64,-19,-82,53,-48,-19,-69,23,2,-19,99,14,-10,-18,-126,18,7,-18,-83,-85,26,-18,-18,40,-112,-18,-18,102,-16,-18,-11,-67,44,-18,-6,-111,22,-18,76,-31,-65,-17,-4,-7,-30,-17,47,36,14,-16,-80,74,17,-15,-19,-42,12,-15,1,29,108,-15,54,-78,-53,-14,-56,-54,-7,-14,8,-38,-20,-14,95,-47,-13,-13,-11,-9,30,-11,-36,61,0,-11,22,-77,89,-10,-28,21,-8,-10,29,2,-8,-8,-14,-29,107,-7,-49,-17,26,-6,15,41,39,-6,38,-27,82,-6,40,101,53,-6,94,-44,58,-5,-8,58,-32,-4,-62,2,93,-4,27,-3,-60,-3,-47,-13,-21,-3,-35,31,33,-3,5,2,67,-3,12,-72,-92,-3,86,67,14,-2,-90,-15,36,-2,56,-39,19,-1,-95,4,-47,-1,22,-32,44,1,-34,110,46,1,-20,16,-42,1,-19,-30,-55,2,3,29,-1,2,61,4,18,3,25,61,-12,3,94,57,-41,4,-39,50,73,4,-15,-35,54,4,17,-30,6,4,41,57,-50,4,51,50,45,4,61,0,-34,5,20,24,-34,5,38,-69,-8,6,-17,-13,-6,7,-18,38,-72,7,38,-22,-104,7,64,11,108,8,23,3,29,10,-59,-1,-93,10,-47,-55,32,10,70,-98,21,11,-49,40,-24,11,-48,-98,-23,11,45,37,-100,11,93,22,54,12,8,-66,-40,13,-22,-47,-20,13,-11,-74,4,13,14,-22,-32,16,-2,71,25,16,18,-65,30,17,-50,11,9,17,-14,6,21,18,-37,-1,55,19,6,70,79,19,41,-40,-54,20,-5,28,47,20,56,-24,-10,20,58,30,-13,21,-78,-11,-6,21,26,35,13,22,-58,88,-39,22,18,0,-9,22,55,-15,51,23,-60,-37,-46,23,-38,-68,-72,24,-2,-6,-78,24,6,91,-69,25,-82,36,48,26,-50,9,-47,26,-10,-29,16,26,33,22,71,27,105,-11,5,29,-101,-53,-10,29,-16,46,0,29,19,118,0,30,-52,76,16,31,-12,-89,64,31,-9,-2,-40,33,-15,16,-11,34,-94,38,-8,35,-50,-48,2,36,-43,-41,82,36,-1,41,-49,36,38,18,-59,37,92,1,-59,38,-59,51,-80,38,47,73,6,39,7,-10,57,40,-54,-18,30,41,-15,20,100,41,30,-30,20,42,-36,35,30,42,-11,80,-22,42,27,-51,-15,42,54,22,32,43,-37,-17,-15,44,18,7,19,44,75,-68,-36,45,40,-61,58,46,-94,-22,59,46,-10,-38,-47,46,75,-51,21,47,22,35,-19,47,31,-12,-37,48,25,-102,4,49,-11,-48,42,51,52,3,-5,52,10,41,37,53,3,-92,-50,54,16,-35,98,55,-50,-89,30,55,52,70,65,56,-19,-5,23,56,-1,29,-101,56,53,66,-48,57,-37,33,-35,57,-9,-55,-1,57,96,38,1,58,-31,-31,-93,59,-54,17,2,59,-34,65,62,60,38,-35,-83,62,5,-11,-13,66,-73,-3,-52,66,-39,5,66,73,-51,-66,-32,73,-6,29,-1,73,68,-9,53,74,2,77,19,78,-8,3,-59,79,-87,-11,7,80,18,-15,27,81,-61,62,-3,86,47,15,-50,86,66,-27,-11,87,19,20,68,88,46,42,8,91,-37,-38,35,92,16,-46,-35,93,-33,-15,-18,93,-7,56,-44,94,23,-65,29,104,-31,25,32,119,15,6,-5};
static const int8_t Q3V_GRID[128] = {-123,-35,-118,21,-109,75,-90,-91,-89,-14,-83,-48,-80,15,-78,49,-64,89,-61,-13,-56,-40,-55,33,-54,-71,-53,10,-46,64,-39,-114,-39,126,-36,-25,-35,-3,-33,43,-32,-51,-32,21,-24,-79,-19,91,-16,62,-15,-12,-15,10,-14,-34,-13,36,-7,-58,2,1,2,24,4,-88,5,-19,8,48,9,-39,9,75,14,-123,16,118,18,-60,19,13,23,-6,25,33,26,-28,34,56,36,-79,36,84,39,11,40,-45,44,-14,50,33,61,5,62,-27,63,-107,63,-61,64,62,68,106,78,30,86,-5,88,-38,103,-76,105,67,114,22,125,-24};

static void decode_vq(const uint8_t * blk, int dim, int bits, const int8_t * grid, float scale, float * out) {
    uint16_t dh; memcpy(&dh, blk, 2);
    const float d = f16_to_f32(dh) * (1.0f / scale);
    for (int e = 0; e < 128 / dim; ++e) {
        int idx = 0;
        for (int b = 0; b < bits; ++b) {
            const int bit = bits * e + b;
            idx |= ((blk[2 + bit / 8] >> (bit % 8)) & 1) << b;
        }
        for (int j = 0; j < dim; ++j) out[dim * e + j] = d * grid[dim * idx + j];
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
        else if (type == GGML_TYPE_MOSAIC_Q2_V128) decode_vq(&w[i * bsz], 4, 8, Q2V_GRID, 44.0f, &wr[i * qk]);
        else if (type == GGML_TYPE_MOSAIC_Q3_V128) decode_vq(&w[i * bsz], 2, 6, Q3V_GRID, 47.0f, &wr[i * qk]);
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

// 5) speed: batched mul_mat (prompt processing), rows x n weights times n x batch F32 activations (src1 -> Q8_K
// conversion included); best of a few runs. Mosaic weights are random codes, Q4_K is quantized from random floats.
// Informational, never fails. MOSAIC_BENCH_THREADS overrides the thread count (default 6).
static void bench_mul_mat(ggml_type type, int n, int rows, int batch, int threads, std::mt19937 & rng) {
    const auto * tt = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, n);
    ggml_init_params ip = { (size_t) 64 * 1024 * 1024 + (size_t) n * batch * 4 + (size_t) rows * batch * 4 + row_bytes * rows, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, type, n, rows);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, batch);
    std::uniform_real_distribution<float> act(-3.0f, 3.0f);
    uint8_t * wd = (uint8_t *) W->data;
    if (tt->from_float_ref == nullptr) {
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> scale(0.002f, 0.05f), offs(-0.02f, 0.02f);
        for (size_t i = 0; i < row_bytes * rows; ++i) wd[i] = (uint8_t) byte(rng);
        for (size_t i = 0; i < row_bytes * rows / tt->type_size; ++i) {
            uint8_t * blk = wd + i * tt->type_size;
            const uint16_t d = f32_to_f16(scale(rng));
            memcpy(blk, &d, 2);
            if (type == GGML_TYPE_MOSAIC_Q3_A128) { const uint16_t m = f32_to_f16(offs(rng)); memcpy(blk + 2, &m, 2); }
        }
    } else {
        std::vector<float> wf((size_t) n * rows);
        for (auto & v : wf) v = act(rng) * 0.02f;
        ggml_quantize_chunk(type, wf.data(), wd, 0, rows, n, nullptr);
    }
    float * xd = (float *) X->data;
    for (size_t i = 0; i < (size_t) n * batch; ++i) xd[i] = act(rng);

    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, threads);   // warm-up
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, threads);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    ggml_free(ctx);
    printf("%-15s mul_mat speed  %d x %d x batch %d, %d threads  %8.2f ms  %7.1f GFLOP/s\n",
           tt->type_name, rows, n, batch, threads, best, 2.0 * n * rows * batch / (best * 1e6));
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(1234);
    int fails = 0;
    for (ggml_type t : {GGML_TYPE_MOSAIC_Q2_G64, GGML_TYPE_MOSAIC_Q2_G128, GGML_TYPE_MOSAIC_Q3_A128, GGML_TYPE_MOSAIC_Q1_V128, GGML_TYPE_MOSAIC_Q2_V128, GGML_TYPE_MOSAIC_Q3_V128}) {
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
    for (ggml_type t : {GGML_TYPE_MOSAIC_Q2_G64, GGML_TYPE_MOSAIC_Q2_G128, GGML_TYPE_MOSAIC_Q3_A128, GGML_TYPE_MOSAIC_Q1_V128, GGML_TYPE_MOSAIC_Q2_V128, GGML_TYPE_MOSAIC_Q3_V128, GGML_TYPE_Q4_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
        bench_vec_dot(t, rng);
    }
    const char * bt = std::getenv("MOSAIC_BENCH_THREADS");
    const int bench_threads = bt != nullptr && std::atoi(bt) > 0 ? std::atoi(bt) : 6;
    for (ggml_type t : {GGML_TYPE_MOSAIC_Q2_G64, GGML_TYPE_MOSAIC_Q2_G128, GGML_TYPE_MOSAIC_Q3_A128, GGML_TYPE_MOSAIC_Q1_V128, GGML_TYPE_MOSAIC_Q2_V128, GGML_TYPE_MOSAIC_Q3_V128, GGML_TYPE_Q4_K}) {
        bench_mul_mat(t, 4096, 4096, 512, bench_threads, rng);
    }
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
