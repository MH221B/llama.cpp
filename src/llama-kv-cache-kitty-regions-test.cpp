#include "llama-kv-cache-kitty-regions.h"

#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    const bool mutate = argc > 1 && std::strcmp(argv[1], "--skip-commit") == 0;
    llama_kitty_regions state;
    for (uint64_t n = 1; n <= 1024; ++n) {
        if (state.append_needs_pack()) {
            if (mutate) {
                std::fprintf(stderr, "missed required group commit at %llu\n", (unsigned long long) n);
                state.append_without_pack();
            }
            state.commit_and_append();
        } else {
            state.append_without_pack();
        }
        const uint64_t non_sink = n > 32 ? n - 32 : 0;
        const uint64_t expected_pages = non_sink >= 256 ? non_sink / 128 - 1 : 0;
        if (state.pages != expected_pages) {
            std::fprintf(stderr, "wrong committed page count at %llu\n", (unsigned long long) n);
            return 1;
        }
        for (uint64_t pos = 0; pos < n; ++pos) {
            const auto where = state.locate(pos);
            const auto expected = pos < 32 ? llama_kitty_regions::kind::sink :
                pos >= 32 + expected_pages * 128 ? llama_kitty_regions::kind::raw :
                llama_kitty_regions::kind::page;
            if (where.region != expected ||
                (expected == llama_kitty_regions::kind::raw && where.index != pos % 256) ||
                (expected == llama_kitty_regions::kind::page &&
                    (where.index != (pos - 32) / 128 || where.lane != (pos - 32) % 128))) {
                std::fprintf(stderr, "wrong position mapping at %llu/%llu\n",
                    (unsigned long long) pos, (unsigned long long) n);
                return 1;
            }
        }
    }
    std::puts("Kitty region boundaries: 1024 positions passed");
    return 0;
}
