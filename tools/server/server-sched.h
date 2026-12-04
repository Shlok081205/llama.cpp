#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

// Chunked prefill: the batch already holds n_decode tokens of generating slots. While any slot is
// generating, prompt tokens are capped at n_decode + budget, so a long prompt is split over many
// steps instead of stalling every generating slot for a full n_batch of prompt work.
// budget <= 0 or no generating slots -> the plain n_batch limit.
// Layers every active request allows skipping: the intersection of their skip lists.
// A request with an empty list (the default) disables skipping for the whole batch.
inline std::vector<int32_t> common_skip_layers(const std::vector<const std::vector<int32_t> *> & lists) {
    if (lists.empty()) {
        return {};
    }
    std::vector<int32_t> out(lists[0]->begin(), lists[0]->end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    for (size_t i = 1; i < lists.size() && !out.empty(); ++i) {
        std::vector<int32_t> cur(lists[i]->begin(), lists[i]->end());
        std::sort(cur.begin(), cur.end());
        std::vector<int32_t> both;
        std::set_intersection(out.begin(), out.end(), cur.begin(), cur.end(), std::back_inserter(both));
        out.swap(both);
    }
    return out;
}

inline int32_t prompt_token_limit(int32_t n_batch, int32_t n_decode, int32_t budget) {
    if (budget <= 0 || n_decode <= 0) {
        return n_batch;
    }
    return (int32_t) std::min<int64_t>(n_batch, (int64_t) n_decode + budget); // no int32 overflow for a huge budget
}
