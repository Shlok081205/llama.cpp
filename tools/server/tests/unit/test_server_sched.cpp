// Standalone check for server-sched.h: cl /EHsc /std:c++17 test_server_sched.cpp && test_server_sched
#include "../../server-sched.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
static void expect(int32_t got, int32_t want, const char * what) {
    if (got != want) {
        std::printf("FAIL %s: got %d, want %d\n", what, got, want);
        fails++;
    }
}

int main() {
    expect(prompt_token_limit(2048, 0, 256), 2048, "no generating slots -> full batch");
    expect(prompt_token_limit(2048, 3, 0), 2048, "budget disabled -> full batch");
    expect(prompt_token_limit(2048, 3, 256), 259, "3 decode tokens + 256 prompt tokens");
    expect(prompt_token_limit(200, 3, 256), 200, "never above n_batch");
    expect(prompt_token_limit(2048, 4, -1), 2048, "negative budget treated as disabled");
    expect(prompt_token_limit(2048, 4, 2147483647), 2048, "huge budget does not overflow");
    using V = std::vector<int32_t>;
    auto skip = [](std::vector<V> ls) {
        std::vector<const V *> ptrs;
        for (auto & l : ls) ptrs.push_back(&l);
        return common_skip_layers(ptrs);
    };
    expect((int32_t) skip({}).size(), 0, "no active requests -> no skipping");
    expect((int32_t) skip({{16, 5, 5}}).size(), 2, "single request: sorted, deduplicated");
    expect(skip({{5, 13, 16}, {16, 5}})[1], 16, "intersection keeps common layers");
    expect((int32_t) skip({{5, 13, 16}, {16, 5}}).size(), 2, "intersection size");
    expect((int32_t) skip({{5, 16}, {}}).size(), 0, "a request without skipping disables it");
    std::printf(fails ? "%d FAILED\n" : "OK\n", fails);
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
