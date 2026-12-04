#include "fattn-rows.cuh"
#include "dequantize.cuh"

// convert only the rows named in kv_rows, each to the same row of the f16 buffer
// rows shared by several lists are written more than once with the same values, other rows are never read
// padding entries read row 0 under a -inf mask, so row 0 is always converted (block n_rows): stale f16 memory there can be NaN, and NaN*0 is NaN

#define FATTN_ROWS_BLOCK_SIZE 64

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static __global__ void k_fattn_rows_to_f16(
        const char * __restrict__ src, half * __restrict__ dst, const int32_t * __restrict__ rows, const int64_t n_rows,
        const int64_t ne0, const int64_t ne1, const size_t nb1, const size_t nb2) {
    const int32_t r = blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    if (r < 0 || r >= ne1) {
        return; // padding
    }
    const int64_t h = blockIdx.y;

    const char * src_row = src + r*nb1 + h*nb2;
    half       * dst_row = dst + (h*ne1 + r)*ne0;

    const int y_offset = qr == 1 ? 1 : qk/2;

    for (int64_t i0 = 2*threadIdx.x; i0 < ne0; i0 += 2*blockDim.x) {
        const int64_t ib   = i0/qk;
        const int     iqs  = (i0%qk)/qr;
        const int64_t iybs = i0 - i0%qk;

        float2 v;
        dequantize_kernel(src_row, ib, iqs, v);

        dst_row[iybs + iqs + 0]        = __float2half(v.x);
        dst_row[iybs + iqs + y_offset] = __float2half(v.y);
    }
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void fattn_rows_to_f16(
        const char * src, half * dst, const int32_t * rows, const int64_t n_rows,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const size_t nb1, const size_t nb2, cudaStream_t stream) {
    const dim3 blocks(n_rows + 1, ne2, 1);
    k_fattn_rows_to_f16<qk, qr, dequantize_kernel><<<blocks, FATTN_ROWS_BLOCK_SIZE, 0, stream>>>(src, dst, rows, n_rows, ne0, ne1, nb1, nb2);
}

bool ggml_cuda_fattn_rows_to_f16_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_fattn_rows_to_f16(
        const char * src, const ggml_type type, half * dst, const int32_t * rows, const int64_t n_rows,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const size_t nb1, const size_t nb2, cudaStream_t stream) {
    if (ne2 == 0) {
        return; // n_rows == 0 still runs one block per head: row 0 must be converted for the padding reads
    }
    switch (type) {
        case GGML_TYPE_Q4_0:
            fattn_rows_to_f16<QK4_0, QR4_0, dequantize_q4_0>(src, dst, rows, n_rows, ne0, ne1, ne2, nb1, nb2, stream);
            break;
        case GGML_TYPE_Q4_1:
            fattn_rows_to_f16<QK4_1, QR4_1, dequantize_q4_1>(src, dst, rows, n_rows, ne0, ne1, ne2, nb1, nb2, stream);
            break;
        case GGML_TYPE_Q5_0:
            fattn_rows_to_f16<QK5_0, QR5_0, dequantize_q5_0>(src, dst, rows, n_rows, ne0, ne1, ne2, nb1, nb2, stream);
            break;
        case GGML_TYPE_Q5_1:
            fattn_rows_to_f16<QK5_1, QR5_1, dequantize_q5_1>(src, dst, rows, n_rows, ne0, ne1, ne2, nb1, nb2, stream);
            break;
        case GGML_TYPE_Q8_0:
            fattn_rows_to_f16<QK8_0, QR8_0, dequantize_q8_0>(src, dst, rows, n_rows, ne0, ne1, ne2, nb1, nb2, stream);
            break;
        default:
            GGML_ABORT("unsupported type for fattn rows conversion: %s", ggml_type_name(type));
    }
}
