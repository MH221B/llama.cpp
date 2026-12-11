#pragma once

#include <cstdint>
#include <cstdlib>

#define LLAMA_KITTY_ASSERT(condition) do { if (!(condition)) std::abort(); } while (false)

struct llama_kitty_regions {
    static constexpr uint64_t sink_end = 32;
    static constexpr uint64_t group_size = 128;
    static constexpr uint64_t ring_size = 256;

    enum class kind { sink, page, raw };
    struct location {
        kind region;
        uint64_t index;
        uint64_t lane;
    };

    uint64_t n_kv = 0;
    uint64_t pages = 0;

    uint64_t raw_begin() const {
        return sink_end + pages * group_size;
    }

    void check() const {
        LLAMA_KITTY_ASSERT(pages <= (UINT64_MAX - sink_end) / group_size);
        const uint64_t begin = raw_begin();
        if (n_kv <= sink_end) {
            LLAMA_KITTY_ASSERT(pages == 0);
            return;
        }
        LLAMA_KITTY_ASSERT(begin <= n_kv);
        const uint64_t raw_len = n_kv - begin;
        LLAMA_KITTY_ASSERT(raw_len <= ring_size);
        if (pages != 0) {
            LLAMA_KITTY_ASSERT(raw_len >= group_size && raw_len <= 255);
        }
    }

    location locate(uint64_t pos) const {
        check();
        LLAMA_KITTY_ASSERT(pos < n_kv);
        if (pos < sink_end) {
            return {kind::sink, pos, 0};
        }
        if (pos >= raw_begin()) {
            return {kind::raw, pos % ring_size, 0};
        }
        const uint64_t offset = pos - sink_end;
        LLAMA_KITTY_ASSERT(offset / group_size < pages);
        return {kind::page, offset / group_size, offset % group_size};
    }

    bool append_needs_pack() const {
        check();
        LLAMA_KITTY_ASSERT(n_kv < UINT64_MAX);
        return n_kv >= sink_end && n_kv - raw_begin() == ring_size - 1;
    }

    void append_without_pack() {
        LLAMA_KITTY_ASSERT(!append_needs_pack());
        ++n_kv;
        check();
    }

    void commit_and_append() {
        LLAMA_KITTY_ASSERT(append_needs_pack());
        LLAMA_KITTY_ASSERT(pages < (UINT64_MAX - sink_end) / group_size);
        ++pages;
        ++n_kv;
        check();
        LLAMA_KITTY_ASSERT(n_kv - raw_begin() == group_size);
    }
};

#undef LLAMA_KITTY_ASSERT
