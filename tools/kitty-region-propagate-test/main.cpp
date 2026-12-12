// Kitty region descriptor propagation test.
//
// The descriptor holds byte offsets into the buffer a Kitty K tensor points at.
// A view, reshape or permute over the same base must keep it; one that moves the
// base must drop it, not carry offsets that address bytes before the new base.
//
// Before propagation, every derived tensor started from zeroed op_params, so a
// missed manual copy silently read the wrong region layout.

#include "ggml.h"
#include "ggml-kitty/kitty_layout.h"

#include <cstdio>
#include <cstring>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++n_fail; \
    } \
} while (0)

static struct ggml_kitty_regions make_regions(void) {
    struct ggml_kitty_regions regions;
    std::memset(&regions, 0, sizeof(regions));
    regions.sink_off = 4096;
    regions.raw_off  = 8192;
    regions.raw_len  = 200;
    regions.valid    = true;
    return regions;
}

// Every result of an identity change that keeps the base must report the same
// triple, with no explicit copy.
static void check_carries(const char * what, const struct ggml_tensor * t,
        const struct ggml_kitty_regions & want) {
    struct ggml_kitty_regions got;
    std::memset(&got, 0, sizeof(got));

    const bool found = ggml_kitty_get_regions(t, &got);
    const bool same  = found && got.sink_off == want.sink_off &&
        got.raw_off == want.raw_off && got.raw_len == want.raw_len;

    std::printf("%-28s found=%d sink_off=%u raw_off=%u raw_len=%u\n",
            what, int(found), got.sink_off, got.raw_off, got.raw_len);
    CHECK(same);
}

int main() {
    ggml_init_params params = {
        /* .mem_size   = */ 16u*1024u*1024u,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        return 1;
    }

    // A Kitty block is one whole page: KITTY_GROUP_TOKENS tokens x
    // KITTY_CHANNELS channels. ne[0] is one page, so nb[1] is a page stride.
    ggml_tensor * k_pages = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY,
            KITTY_GROUP_TOKENS*KITTY_CHANNELS, 4, 2);

    const ggml_kitty_regions want = make_regions();

    // An unset descriptor is distinct from a real {0,0,0}.
    {
        struct ggml_kitty_regions zero;
        std::memset(&zero, 0, sizeof(zero));
        zero.valid = true;

        ggml_tensor * zeroed = ggml_new_tensor_1d(ctx, GGML_TYPE_KITTY,
                KITTY_GROUP_TOKENS*KITTY_CHANNELS);
        ggml_kitty_set_regions(zeroed, &zero);

        struct ggml_kitty_regions got;
        std::memset(&got, 0, sizeof(got));
        CHECK(!ggml_kitty_get_regions(ggml_new_tensor_1d(ctx, GGML_TYPE_KITTY,
                        KITTY_GROUP_TOKENS*KITTY_CHANNELS), &got));
        CHECK(ggml_kitty_get_regions(zeroed, &got) &&
              got.sink_off == 0 && got.raw_off == 0 && got.raw_len == 0);
    }

    ggml_kitty_set_regions(k_pages, &want);
    check_carries("source", k_pages, want);

    // The per-token view the cache hands out: same base, page strides. Two KV
    // heads keep the view shape distinct from the page shape.
    const size_t token_bytes = KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS;
    ggml_tensor * k = ggml_view_3d(ctx, k_pages, 2*KITTY_CHANNELS, 32, 2,
            2*token_bytes, 2*token_bytes*32, 0);
    check_carries("ggml_view_3d", k, want);

    // [D, H, KV] -> [D, KV, H], what the backend reads.
    ggml_tensor * kt = ggml_permute(ctx, k, 0, 2, 1, 3);
    check_carries("ggml_permute(view)", kt, want);

    // A reshape starts from a contiguous tensor, so it uses the page shape.
    ggml_tensor * kr = ggml_reshape_3d(ctx, k_pages, KITTY_GROUP_TOKENS*KITTY_CHANNELS, 8, 1);
    check_carries("ggml_reshape_3d", kr, want);

    ggml_tensor * kr2 = ggml_reshape_2d(ctx, k_pages, KITTY_GROUP_TOKENS*KITTY_CHANNELS*4, 2);
    check_carries("ggml_reshape_2d", kr2, want);

    // One page into the buffer: the same offsets would point at bytes of the
    // previous page, so the descriptor must be absent rather than wrong.
    ggml_tensor * moved = ggml_view_3d(ctx, k_pages, 2*KITTY_CHANNELS, 32, 2,
            2*token_bytes, 2*token_bytes*32, KITTY_PAGE_BYTES);
    {
        struct ggml_kitty_regions got;
        std::memset(&got, 0, sizeof(got));
        CHECK(!ggml_kitty_get_regions(moved, &got));
        CHECK(moved->view_offs == KITTY_PAGE_BYTES);
    }

    // A non-Kitty type is untouched: the builders stay inert there.
    {
        ggml_tensor * f32      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 8);
        ggml_tensor * f32_view = ggml_view_2d(ctx, f32, 8, 4, f32->nb[1], 0);
        ggml_tensor * f32_perm = ggml_permute(ctx, f32, 0, 1, 2, 3);

        struct ggml_kitty_regions got;
        std::memset(&got, 0, sizeof(got));
        CHECK(!ggml_kitty_get_regions(f32_view, &got));
        CHECK(!ggml_kitty_get_regions(f32_perm, &got));
    }

    ggml_free(ctx);

    if (n_fail != 0) {
        std::printf("%d check(s) failed\n", n_fail);
        return 1;
    }

    std::printf("all checks passed\n");
    return 0;
}
