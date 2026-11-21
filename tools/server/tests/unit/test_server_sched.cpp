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
    std::printf(fails ? "%d FAILED\n" : "OK\n", fails);
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
