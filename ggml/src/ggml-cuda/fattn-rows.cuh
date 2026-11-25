#pragma once

#include "common.cuh"

// Converts the K or V rows named in a kv_rows list (n_rows entries, negative = padding) of a quantized
// [ne0, ne1, ne2] tensor with row stride nb1 and head stride nb2 into a contiguous f16 [ne0, ne1, ne2] buffer,
// each row at its own position. Only types for which ggml_cuda_fattn_rows_to_f16_supported() is true.
bool ggml_cuda_fattn_rows_to_f16_supported(ggml_type type);

void ggml_cuda_fattn_rows_to_f16(
        const char * src, ggml_type type, half * dst, const int32_t * rows, int64_t n_rows,
        int64_t ne0, int64_t ne1, int64_t ne2, size_t nb1, size_t nb2, cudaStream_t stream);
