/*
 * Kitty KV decoder.
 *
 * The reconstruction is
 *
 *     q = (uint32(sparse) << 2) | uint32(dense)        // sparse == 0 if unpromoted
 *     s == 0 ? second_stored_field : (float(q) - z) * s
 *
 * Both the dense and the sparse word are read with the same shift, so the two
 * two-bit planes overlay into one four-bit code for promoted channels and the
 * implicit zero of an unpromoted channel contributes nothing. The select on
 * `s == 0` is the constant-channel convention and cannot be folded into the
 * affine term.
 *
 * Only the stored FP16 parameters are used, so every value reproduces the
 * encoder's own reconstruction bit for bit.
 *
 * Validation is two-phase: the whole boost table and every parameter are
 * checked before the first output value is written, so a corrupted group never
 * leaves a partially written destination.
 */

#include "kitty_format.h"
#include "kitty_internal.h"

#include <cmath>
#include <new>
#include <vector>

namespace kitty {

namespace {

using internal::set_error;

Status decode_group_impl(const Layout& l, const Slice& in, uint32_t n_tokens,
                         float* out, Error* err) {
    const uint32_t D = l.p.head_dim;
    const uint32_t K = l.p.boost;
    const uint32_t W = l.words;

    if (!out || !in.dense || !in.params) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (K != 0 && (!in.sparse || !in.indices)) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (n_tokens < 1 || n_tokens > l.p.group_tokens) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }

    /* Phase 1: validate everything that can fail. Nothing is written yet. */

    /* Boost table: distinct channels in [0, D). */
    std::vector<int32_t> slot_of(D, -1);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t c = in.indices[k];
        if (c >= D) {
            set_error(err, ERR_BAD_INDEX, -1, -1, (int32_t)k);
            return ERR_BAD_INDEX;
        }
        if (slot_of[c] >= 0) {
            set_error(err, ERR_BAD_INDEX, -1, (int32_t)c, (int32_t)k);
            return ERR_BAD_INDEX;
        }
        slot_of[c] = (int32_t)k;
    }

    /* Parameters: every channel, before any output byte is touched. */
    std::vector<float> scale(D), zero(D);
    for (uint32_t c = 0; c < D; ++c) {
        const float s = f16_bits_to_f32(in.params[2u * c]);
        const float z = f16_bits_to_f32(in.params[2u * c + 1u]);
        if (!std::isfinite(s) || !std::isfinite(z)) {
            set_error(err, ERR_NONFINITE_PARAM, -1, (int32_t)c);
            return ERR_NONFINITE_PARAM;
        }
        scale[c] = s;
        zero[c] = z;
    }

    /* Phase 2: publish. Sparse words for unpromoted channels are logically
     * zero; point them at a zero row instead of branching per token. */
    const std::vector<uint32_t> zero_words(W, 0);

    for (uint32_t c = 0; c < D; ++c) {
        const float s = scale[c];
        const float z = zero[c];

        if (s == 0.0f) {
            /* Constant-channel path: the second stored field is the value. */
            for (uint32_t t = 0; t < n_tokens; ++t) out[(size_t)t * D + c] = z;
            continue;
        }

        const uint32_t* dw = in.dense + (size_t)c * W;
        const uint32_t* sw = (slot_of[c] >= 0) ? in.sparse + (size_t)slot_of[c] * W
                                               : zero_words.data();
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t shift = (t & 15u) * 2u;
            out[(size_t)t * D + c] =
                reconstruct(dw[t >> 4], sw[t >> 4], shift, s, z);
        }
    }

    return OK;
}

} /* namespace */

Status decode_group(const Layout& l, const Slice& in, uint32_t n_tokens, float* out,
                    Error* err) {
    const Status env = internal::check_fp_env();
    if (env != OK) {
        set_error(err, env);
        return env;
    }
    try {
        return decode_group_impl(l, in, n_tokens, out, err);
    } catch (const std::bad_alloc&) {
        set_error(err, ERR_ALLOC_FAILED);
        return ERR_ALLOC_FAILED;
    }
}

} /* namespace kitty */
