#include "kitty_format.h"
#include "kitty_internal.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

namespace kitty {

Status encode_values(uint32_t head_dim, uint32_t tokens, const float* x,
                     uint32_t* words, uint16_t* params, Error* err) {
    if (!head_dim || head_dim > kMaxGroupTokens || !tokens || !x || !words || !params) {
        internal::set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    const Status env = internal::check_fp_env();
    if (env != OK) { internal::set_error(err, env); return env; }
    const size_t stride = (head_dim + 15u) / 16u;
    try {
        std::vector<uint32_t> packed((size_t)tokens * stride);
        std::vector<uint16_t> meta((size_t)tokens * 2);
        for (uint32_t t = 0; t < tokens; ++t) {
            const float* row = x + (size_t)t * head_dim;
            float mn = row[0], mx = row[0];
            for (uint32_t c = 0; c < head_dim; ++c) {
                if (!std::isfinite(row[c])) {
                    internal::set_error(err, ERR_NONFINITE_INPUT, (int32_t)t, (int32_t)c);
                    return ERR_NONFINITE_INPUT;
                }
                mn = std::min(mn, row[c]);
                mx = std::max(mx, row[c]);
            }
            const float raw_scale = mn == mx ? 0.0f : (mx - mn) / 3.0f;
            const float raw_zero = mn == mx ? mn : -mn / raw_scale;
            const uint16_t sb = f32_to_f16_bits(raw_scale), zb = f32_to_f16_bits(raw_zero);
            const float scale = f16_bits_to_f32(sb), zero = f16_bits_to_f32(zb);
            if (!std::isfinite(scale) || !std::isfinite(zero)) {
                internal::set_error(err, ERR_NONFINITE_PARAM, (int32_t)t);
                return ERR_NONFINITE_PARAM;
            }
            if (mn != mx && scale == 0.0f) {
                internal::set_error(err, ERR_ZERO_SCALE, (int32_t)t);
                return ERR_ZERO_SCALE;
            }
            meta[(size_t)t*2] = sb;
            meta[(size_t)t*2+1] = zb;
            if (mn == mx) continue;
            for (uint32_t c = 0; c < head_dim; ++c) {
                const float v = std::max(0.0f, std::min(3.0f, row[c] / scale + zero));
                const uint32_t q = (uint32_t)std::nearbyint(v);
                packed[(size_t)t*stride + c/16] |= q << ((c%16)*2);
            }
        }
        std::copy(packed.begin(), packed.end(), words);
        std::copy(meta.begin(), meta.end(), params);
        return OK;
    } catch (const std::bad_alloc&) {
        internal::set_error(err, ERR_ALLOC_FAILED);
        return ERR_ALLOC_FAILED;
    }
}

Status decode_values(uint32_t head_dim, uint32_t tokens, const uint32_t* words,
                     const uint16_t* params, float* out, Error* err) {
    if (!head_dim || head_dim > kMaxGroupTokens || !tokens || !words || !params || !out) {
        internal::set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    const Status env = internal::check_fp_env();
    if (env != OK) { internal::set_error(err, env); return env; }
    const size_t stride = (head_dim + 15u) / 16u;
    try {
        std::vector<float> values((size_t)tokens * head_dim);
        for (uint32_t t = 0; t < tokens; ++t) {
            const float scale = f16_bits_to_f32(params[(size_t)t*2]);
            const float zero = f16_bits_to_f32(params[(size_t)t*2+1]);
            if (!std::isfinite(scale) || !std::isfinite(zero)) {
                internal::set_error(err, ERR_NONFINITE_PARAM, (int32_t)t);
                return ERR_NONFINITE_PARAM;
            }
            for (uint32_t c = 0; c < head_dim; ++c) {
                const uint32_t q = (words[(size_t)t*stride + c/16] >> ((c%16)*2)) & 3u;
                values[(size_t)t*head_dim+c] = scale == 0.0f ? zero : ((float)q-zero)*scale;
            }
        }
        std::copy(values.begin(), values.end(), out);
        return OK;
    } catch (const std::bad_alloc&) {
        internal::set_error(err, ERR_ALLOC_FAILED);
        return ERR_ALLOC_FAILED;
    }
}

Status regions_after_commit(uint64_t tokens, const Params& p, Regions* out) {
    if (!out || !p.group_tokens) return ERR_INVALID_ARG;
    Regions r{};
    r.end = tokens;
    r.sink_end = std::min<uint64_t>(tokens, p.sink_tokens);
    const uint64_t after_sink = tokens - r.sink_end;
    r.k_pages_end = r.sink_end + (after_sink / p.group_tokens) * p.group_tokens;
    const uint64_t local = std::min<uint64_t>(after_sink, p.window_tokens);
    r.v_local_begin = tokens - local;
    const uint64_t evicted = after_sink - local;
    r.v_pages_end = r.sink_end + (evicted / p.group_tokens) * p.group_tokens;
    *out = r;
    return OK;
}

} // namespace kitty
