#pragma once

#include <algorithm>
#include <cstdint>

// Chunked prefill: the batch already holds n_decode tokens of generating slots. While any slot is
// generating, prompt tokens are capped at n_decode + budget, so a long prompt is split over many
// steps instead of stalling every generating slot for a full n_batch of prompt work.
// budget <= 0 or no generating slots -> the plain n_batch limit.
inline int32_t prompt_token_limit(int32_t n_batch, int32_t n_decode, int32_t budget) {
    if (budget <= 0 || n_decode <= 0) {
        return n_batch;
    }
    return std::min(n_batch, n_decode + budget);
}
