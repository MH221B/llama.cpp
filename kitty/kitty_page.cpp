#include "kitty_format.h"
#include "kitty_internal.h"

#include <cstring>

namespace kitty {

Status encode_k_page(const float* x, KittyKPage* out, Error* err) {
    if (!x || !out) {
        internal::set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    Params p;
    Layout l;
    Status st = make_layout(p, &l, err);
    if (st != OK) return st;
    uint32_t dense[1024]{}, sparse[128]{}, indices[16]{};
    uint16_t params[256]{};
    Slice s{dense, sparse, indices, params};
    st = encode_group(l, 0, x, 128, s, err);
    if (st != OK) return st;
    KittyKPage result{};
    std::memset(result.index, 16, sizeof(result.index));
    for (uint32_t c = 0; c < 128; ++c) {
        result.scale[c] = params[2*c];
        result.zero[c] = params[2*c+1];
    }
    for (uint32_t slot = 0; slot < 16; ++slot)
        result.index[indices[slot]] = (uint8_t)slot;
    for (uint32_t i = 0; i < 4096; ++i)
        result.dense[i] = (uint8_t)(dense[i / 4] >> ((i % 4) * 8));
    for (uint32_t i = 0; i < 512; ++i)
        result.sparse[i] = (uint8_t)(sparse[i / 4] >> ((i % 4) * 8));
    *out = result;
    return OK;
}

Status decode_k_page(const KittyKPage& page, float* out, Error* err) {
    if (!out) {
        internal::set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    uint32_t dense[1024]{}, sparse[128]{}, indices[16]{};
    uint16_t params[256]{};
    bool seen[16]{};
    for (uint32_t c = 0; c < 128; ++c) {
        const uint32_t slot = page.index[c];
        if (slot < 16) {
            if (seen[slot]) {
                internal::set_error(err, ERR_BAD_INDEX, -1, (int32_t)c, (int32_t)slot);
                return ERR_BAD_INDEX;
            }
            seen[slot] = true;
            indices[slot] = c;
        }
        params[2*c] = page.scale[c];
        params[2*c+1] = page.zero[c];
    }
    for (uint32_t slot = 0; slot < 16; ++slot) {
        if (!seen[slot]) {
            internal::set_error(err, ERR_BAD_INDEX, -1, -1, (int32_t)slot);
            return ERR_BAD_INDEX;
        }
    }
    for (uint32_t i = 0; i < 4096; ++i)
        dense[i / 4] |= (uint32_t)page.dense[i] << ((i % 4) * 8);
    for (uint32_t i = 0; i < 512; ++i)
        sparse[i / 4] |= (uint32_t)page.sparse[i] << ((i % 4) * 8);
    Params p;
    Layout l;
    Status st = make_layout(p, &l, err);
    if (st != OK) return st;
    Slice s{dense, sparse, indices, params};
    return decode_group(l, s, 128, out, err);
}

} // namespace kitty
