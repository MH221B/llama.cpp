/*
 * Kitty KV encoder and layout arithmetic.
 *
 * Determinism rules implemented here (see the block comment in kitty_format.h):
 *
 *  1. Every arithmetic operation is binary32, rounded to nearest with ties to
 *     even. Two operations are never fused into an FMA and never reassociated;
 *     build with -ffp-contract=off and without -ffast-math / -mfma.
 *  2. The 2-bit score sums d*d over valid tokens t = 0, 1, ... n-1, using the
 *     FP16-rounded (scale, zero) of the L=3 candidate: one rounded multiply
 *     (d * d) and one rounded add (acc + d*d) per token.
 *  3. Parameters are rounded to FP16 and read back before they are used to
 *     encode, so the rounding of (scale, zero) is part of the packed bits.
 *  4. The top-K ordering is a strict total order (descending score, ascending
 *     channel), so std::sort cannot introduce a compiler-dependent tie break.
 */

#include "kitty_format.h"
#include "kitty_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

namespace kitty {

namespace {

using internal::set_error;

bool mul_ok(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > (size_t)-1 / a) return false;
    *out = a * b;
    return true;
}

bool add_ok(size_t a, size_t b, size_t* out) {
    if (b > (size_t)-1 - a) return false;
    *out = a + b;
    return true;
}

/* Round to nearest, ties to even, without touching the FP environment.
 * Exact for |v| < 2^24, which covers every code position (0 .. L plus a
 * hair of FP slop) after clamping. */
float round_even(float v) {
    const float f = std::floor(v);
    const float frac = v - f;
    if (frac < 0.5f) return f;
    if (frac > 0.5f) return f + 1.0f;
    return (std::fmod(f, 2.0f) == 0.0f) ? f : f + 1.0f;
}

/* Clamps to [lo, hi]; NaN maps to lo so a poisoned measurement can never
 * produce an out-of-range code. */
float clampf(float v, float lo, float hi) {
    if (!(v > lo)) return lo;
    if (!(v < hi)) return hi;
    return v;
}

/* q = clamp(roundEven(x / s + z), 0, L) with the stored parameters. */
uint32_t encode_code(float x, float s, float z, uint32_t levels) {
    const float v = clampf(x / s + z, 0.0f, (float)levels);
    int32_t q = (int32_t)round_even(v);
    if (q < 0) q = 0;
    if (q > (int32_t)levels) q = (int32_t)levels;
    return (uint32_t)q;
}

} /* namespace */

/* -------------------------------------------------------------------------- */
/* Layout                                                                     */
/* -------------------------------------------------------------------------- */

Status make_layout(const Params& p, Layout* out, Error* err) {
    if (!out) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (p.group_tokens < 1 || p.group_tokens > kMaxGroupTokens) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (p.head_dim < 1 || p.head_dim > kMaxHeadDim) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (p.boost > p.head_dim) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }

    Layout l;
    l.p = p;
    l.words = (p.group_tokens + 15u) / 16u;

    const size_t words = l.words;
    if (!mul_ok(p.head_dim, words, &l.dense_words_slice) ||
        !mul_ok(p.boost, words, &l.sparse_words_slice) ||
        !mul_ok(p.head_dim, 2, &l.param_fields_slice)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    l.indices_slice = p.boost;

    if (!mul_ok(l.dense_words_slice, 4, &l.dense_bytes_slice) ||
        !mul_ok(l.sparse_words_slice, 4, &l.sparse_bytes_slice) ||
        !mul_ok(l.indices_slice, 4, &l.indices_bytes_slice) ||
        !mul_ok(l.param_fields_slice, 2, &l.param_bytes_slice)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }

    *out = l;
    return OK;
}

Status layout_sizes(const Layout& l, uint32_t groups, uint32_t heads, Sizes* out,
                    Error* err) {
    if (!out || heads < 1) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    size_t slices = 0;
    if (!mul_ok((size_t)groups, (size_t)heads, &slices)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    Sizes s;
    if (!mul_ok(l.dense_bytes_slice, slices, &s.dense_bytes) ||
        !mul_ok(l.sparse_bytes_slice, slices, &s.sparse_bytes) ||
        !mul_ok(l.indices_bytes_slice, slices, &s.indices_bytes) ||
        !mul_ok(l.param_bytes_slice, slices, &s.params_bytes)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    size_t total = 0;
    if (!add_ok(s.dense_bytes, s.sparse_bytes, &total) ||
        !add_ok(total, s.indices_bytes, &total) ||
        !add_ok(total, s.params_bytes, &total)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    s.total_bytes = total;
    *out = s;
    return OK;
}

Status group_count(uint32_t valid_tokens, uint32_t group_tokens, uint32_t* out,
                   Error* err) {
    if (!out || valid_tokens < 1 || group_tokens < 1) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    size_t total = 0;
    if (!add_ok((size_t)valid_tokens, (size_t)group_tokens - 1, &total)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    total /= group_tokens;
    if (total > 0xffffffffu) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
    *out = (uint32_t)total;
    return OK;
}

Status slice_planes(const Layout& l, const Planes& planes, uint32_t group,
                    uint32_t head, Slice* out, Error* err) {
    if (!out || group >= planes.groups || head >= planes.heads) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }

    size_t index = 0;
    size_t dense_off = 0;
    size_t sparse_off = 0;
    size_t index_off = 0;
    size_t param_off = 0;
    size_t bytes = 0;
    if (!mul_ok((size_t)group, (size_t)planes.heads, &index) ||
        !add_ok(index, head, &index) ||
        !mul_ok(index, l.dense_words_slice, &dense_off) ||
        !mul_ok(dense_off, sizeof(uint32_t), &bytes) ||
        !mul_ok(index, l.sparse_words_slice, &sparse_off) ||
        !mul_ok(sparse_off, sizeof(uint32_t), &bytes) ||
        !mul_ok(index, l.indices_slice, &index_off) ||
        !mul_ok(index_off, sizeof(uint32_t), &bytes) ||
        !mul_ok(index, l.param_fields_slice, &param_off) ||
        !mul_ok(param_off, sizeof(uint16_t), &bytes)) {
        set_error(err, ERR_OVERFLOW, (int32_t)group);
        return ERR_OVERFLOW;
    }

    if (!planes.dense || !planes.params) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    if ((l.sparse_words_slice != 0 && !planes.sparse) ||
        (l.indices_slice != 0 && !planes.indices)) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }

    Slice s;
    s.dense = planes.dense + dense_off;
    s.sparse = planes.sparse ? planes.sparse + sparse_off : nullptr;
    s.indices = planes.indices ? planes.indices + index_off : nullptr;
    s.params = planes.params + param_off;
    *out = s;
    return OK;
}

/* -------------------------------------------------------------------------- */
/* Checked element addressing                                                 */
/* -------------------------------------------------------------------------- */

namespace {

/* Element index of the (group, head) slice, overflow-checked. */
Status slice_index(const Planes& planes, uint32_t group, uint32_t head, size_t* out,
                   Error* err) {
    if (group >= planes.groups || head >= planes.heads) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    size_t i = 0;
    if (!mul_ok((size_t)group, (size_t)planes.heads, &i) ||
        !add_ok(i, (size_t)head, &i)) {
        set_error(err, ERR_OVERFLOW, (int32_t)group);
        return ERR_OVERFLOW;
    }
    *out = i;
    return OK;
}

/* base = slice * per_slice + major * minor_stride + minor, then * elem_bytes. */
Status element_bytes(size_t slice, size_t per_slice, size_t major,
                     size_t minor_stride, size_t minor, size_t elem_bytes,
                     size_t* out, Error* err, int32_t group) {
    size_t off = 0, idx = 0;
    if (!mul_ok(slice, per_slice, &off) ||
        !mul_ok(major, minor_stride, &idx) ||
        !add_ok(off, idx, &off) ||
        !add_ok(off, minor, &off) ||
        !mul_ok(off, elem_bytes, &off)) {
        set_error(err, ERR_OVERFLOW, group);
        return ERR_OVERFLOW;
    }
    *out = off;
    return OK;
}

} /* namespace */

Status dense_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t channel, uint32_t word,
                         size_t* out, Error* err) {
    if (!out) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    if (channel >= l.p.head_dim || word >= l.words) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group, (int32_t)channel);
        return ERR_INVALID_ARG;
    }
    size_t slice = 0;
    Status st = slice_index(planes, group, head, &slice, err);
    if (st != OK) return st;
    return element_bytes(slice, l.dense_words_slice, channel, l.words, word, 4,
                         out, err, (int32_t)group);
}

Status sparse_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                          uint32_t head, uint32_t slot, uint32_t word,
                          size_t* out, Error* err) {
    if (!out) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    if (slot >= l.p.boost || word >= l.words) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group, -1, (int32_t)slot);
        return ERR_INVALID_ARG;
    }
    size_t slice = 0;
    Status st = slice_index(planes, group, head, &slice, err);
    if (st != OK) return st;
    return element_bytes(slice, l.sparse_words_slice, slot, l.words, word, 4,
                         out, err, (int32_t)group);
}

Status index_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t slot, size_t* out, Error* err) {
    if (!out) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    if (slot >= l.p.boost) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group, -1, (int32_t)slot);
        return ERR_INVALID_ARG;
    }
    size_t slice = 0;
    Status st = slice_index(planes, group, head, &slice, err);
    if (st != OK) return st;
    return element_bytes(slice, l.indices_slice, slot, 1, 0, 4, out, err,
                         (int32_t)group);
}

Status param_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t channel, uint32_t field,
                         size_t* out, Error* err) {
    if (!out) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group);
        return ERR_INVALID_ARG;
    }
    if (channel >= l.p.head_dim || field > 1) {
        set_error(err, ERR_INVALID_ARG, (int32_t)group, (int32_t)channel);
        return ERR_INVALID_ARG;
    }
    size_t slice = 0;
    Status st = slice_index(planes, group, head, &slice, err);
    if (st != OK) return st;
    return element_bytes(slice, l.param_fields_slice, channel, 2, field, 2, out,
                         err, (int32_t)group);
}

/* -------------------------------------------------------------------------- */
/* Encode                                                                     */
/* -------------------------------------------------------------------------- */

namespace {

Status encode_group_impl(const Layout& l, int32_t group, const float* x,
                         uint32_t n_tokens, const Slice& out, Error* err) {
    const Params& p = l.p;
    const uint32_t D = p.head_dim;
    const uint32_t K = p.boost;
    const uint32_t W = l.words;

    if (!x || !out.dense || !out.params) {
        set_error(err, ERR_INVALID_ARG, group);
        return ERR_INVALID_ARG;
    }
    if (K != 0 && (!out.sparse || !out.indices)) {
        set_error(err, ERR_INVALID_ARG, group);
        return ERR_INVALID_ARG;
    }
    if (n_tokens < 1 || n_tokens > p.group_tokens) {
        set_error(err, ERR_INVALID_ARG, group);
        return ERR_INVALID_ARG;
    }

    /* Phase 1a: non-finite input. Nothing has been written yet. */
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* row = x + (size_t)t * D;
        for (uint32_t c = 0; c < D; ++c) {
            if (!std::isfinite(row[c])) {
                set_error(err, ERR_NONFINITE_INPUT, group, (int32_t)c);
                return ERR_NONFINITE_INPUT;
            }
        }
    }

    /* Phase 1b: per-channel statistics and 2-bit candidate score. */
    std::vector<float> cmin(D), cmax(D), score(D);
    std::vector<uint8_t> constant(D, 0);
    for (uint32_t c = 0; c < D; ++c) {
        float mn = x[c];
        float mx = x[c];
        for (uint32_t t = 1; t < n_tokens; ++t) {
            const float v = x[(size_t)t * D + c];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        cmin[c] = mn;
        cmax[c] = mx;

        if (mn == mx) { /* constant channel: reconstructs exactly by convention */
            constant[c] = 1;
            score[c] = p.boost_selection == BoostSelection::Magnitude ? std::fabs(mn) : 0.0f;
            continue;
        }

        if (p.boost_selection == BoostSelection::Magnitude) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < n_tokens; ++t)
                acc += std::fabs(x[(size_t)t * D + c]) / (float)n_tokens;
            score[c] = acc;
            continue;
        }

        const float s = (mx - mn) / 3.0f;
        if (s == 0.0f) {
            set_error(err, ERR_ZERO_SCALE, group, (int32_t)c);
            return ERR_ZERO_SCALE;
        }
        const float z = -mn / s;
        if (!std::isfinite(s) || !std::isfinite(z)) {
            set_error(err, ERR_NONFINITE_PARAM, group, (int32_t)c);
            return ERR_NONFINITE_PARAM;
        }

        /* Score the candidate quantizer exactly as it would be stored: round
         * (scale, zero) to FP16, read them back, then encode. This makes the
         * ranking a function of the published bytes only. */
        const uint16_t sb = f32_to_f16_bits(s);
        const uint16_t zb = f32_to_f16_bits(z);
        const float ss = f16_bits_to_f32(sb);
        const float zs = f16_bits_to_f32(zb);
        if (!std::isfinite(ss) || !std::isfinite(zs)) {
            set_error(err, ERR_NONFINITE_PARAM, group, (int32_t)c);
            return ERR_NONFINITE_PARAM;
        }
        if (ss == 0.0f) {
            set_error(err, ERR_ZERO_SCALE, group, (int32_t)c);
            return ERR_ZERO_SCALE;
        }

        /* Ascending token order, one rounded multiply and one rounded add. */
        float acc = 0.0f;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float v = x[(size_t)t * D + c];
            const float qv = clampf(v / ss + zs, 0.0f, 3.0f);
            const uint32_t q = (uint32_t)round_even(qv);
            const float r = ((float)q - zs) * ss;
            const float d = v - r;
            acc = acc + d * d;
        }
        score[c] = acc;
    }

    /* Phase 1c: strict total order, descending score then ascending channel. */
    std::vector<uint32_t> order(D);
    for (uint32_t c = 0; c < D; ++c) order[c] = c;
    std::sort(order.begin(), order.end(), [&score](uint32_t a, uint32_t b) {
        if (score[a] > score[b]) return true;
        if (score[a] < score[b]) return false;
        return a < b;
    });

    std::vector<int32_t> slot_of(D, -1);
    for (uint32_t k = 0; k < K; ++k) slot_of[order[k]] = (int32_t)k;

    /* Phase 1d: FP16 parameters, re-read as binary32, validated. */
    std::vector<uint16_t> sbits(D), zbits(D);
    std::vector<float> sst(D), zst(D);
    for (uint32_t c = 0; c < D; ++c) {
        if (constant[c]) {
            const uint16_t zb = f32_to_f16_bits(cmin[c]);
            if (!std::isfinite(f16_bits_to_f32(zb))) {
                set_error(err, ERR_NONFINITE_PARAM, group, (int32_t)c);
                return ERR_NONFINITE_PARAM;
            }
            sbits[c] = 0;
            zbits[c] = zb;
            sst[c] = 0.0f;
            zst[c] = f16_bits_to_f32(zb);
            continue;
        }

        const uint32_t levels = (slot_of[c] >= 0) ? 15u : 3u;
        const float s = (cmax[c] - cmin[c]) / (float)levels;
        const float z = -cmin[c] / s;
        const uint16_t sb = f32_to_f16_bits(s);
        const uint16_t zb = f32_to_f16_bits(z);
        const float ss = f16_bits_to_f32(sb);
        const float zs = f16_bits_to_f32(zb);

        if (!std::isfinite(ss) || !std::isfinite(zs)) {
            set_error(err, ERR_NONFINITE_PARAM, group, (int32_t)c);
            return ERR_NONFINITE_PARAM;
        }
        if (ss == 0.0f) {
            set_error(err, ERR_ZERO_SCALE, group, (int32_t)c);
            return ERR_ZERO_SCALE;
        }
        sbits[c] = sb;
        zbits[c] = zb;
        sst[c] = ss;
        zst[c] = zs;
    }

    /* Phase 2: publish. From here on there are no failure paths. */
    std::memset(out.dense, 0, l.dense_bytes_slice);
    if (K != 0) {
        std::memset(out.sparse, 0, l.sparse_bytes_slice);
        std::memset(out.indices, 0, l.indices_bytes_slice);
    }
    std::memset(out.params, 0, l.param_bytes_slice);

    for (uint32_t c = 0; c < D; ++c) {
        out.params[2u * c] = sbits[c];
        out.params[2u * c + 1u] = zbits[c];
    }
    for (uint32_t k = 0; k < K; ++k) out.indices[k] = order[k];

    for (uint32_t c = 0; c < D; ++c) {
        if (constant[c]) continue; /* every code is zero */
        const bool promoted = slot_of[c] >= 0;
        const uint32_t levels = promoted ? 15u : 3u;
        const float s = sst[c];
        const float z = zst[c];
        uint32_t* dw = out.dense + (size_t)c * W;
        uint32_t* sw = promoted ? (out.sparse + (size_t)slot_of[c] * W) : nullptr;

        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t q = encode_code(x[(size_t)t * D + c], s, z, levels);
            const uint32_t word = t >> 4;
            const uint32_t shift = (t & 15u) * 2u;
            dw[word] |= (q & 3u) << shift;
            if (promoted) sw[word] |= ((q >> 2) & 3u) << shift;
        }
    }

    return OK;
}

} /* namespace */

Status encode_group(const Layout& l, int32_t group, const float* x, uint32_t n_tokens,
                    const Slice& out, Error* err) {
    const Status env = internal::check_fp_env();
    if (env != OK) {
        set_error(err, env, group);
        return env;
    }
    try {
        return encode_group_impl(l, group, x, n_tokens, out, err);
    } catch (const std::bad_alloc&) {
        set_error(err, ERR_ALLOC_FAILED, group);
        return ERR_ALLOC_FAILED;
    }
}

} /* namespace kitty */
