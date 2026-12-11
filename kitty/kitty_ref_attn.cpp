/*
 * Reference FP32 causal attention over reconstructed Kitty KV.
 *
 * Structure: for each KV head, for each group in order, decode that group's K
 * and V into a G-token scratch buffer (the only KV ever materialised), then
 * score every query at or after the group's first position and merge the
 * result into that query's running (m, l, o) state. Groups are merged with the
 * standard online-softmax update, so nothing depends on the sequence fitting in
 * one buffer.
 *
 * Only valid tokens are ever indexed: the decoder is asked for valid_g tokens
 * and the loops stop at valid_g, so a padded slot cannot be read as data.
 *
 * Numerics (see kitty_ref_attn.h): all products and sums are separate binary32
 * operations in a fixed order, RNE, no FMA contraction (the library is built
 * with -ffp-contract=off), exponentials are max-shifted.
 */

#include "kitty_ref_attn.h"
#include "kitty_internal.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace kitty {

namespace {

using internal::set_error;

bool mul_size(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    *out = a * b;
    return true;
}

Status ref_attention_impl(const Layout& layout, uint32_t n_heads_q, float scale,
                          const Planes& k_planes, const Planes& v_planes,
                          uint32_t n_tokens, const float* q, float* out,
                          size_t state_elems, size_t acc_elems,
                          size_t scratch_elems, Error* err) {
    const uint32_t G = layout.p.group_tokens;
    const uint32_t D = layout.p.head_dim;
    const uint32_t n_groups = k_planes.groups;
    const uint32_t n_heads_kv = k_planes.heads;
    const uint32_t ratio = n_heads_q / n_heads_kv;

    /* Running online-softmax state: [head][query] and [head][query][D]. */
    std::vector<float> m(state_elems, 0.0f);
    std::vector<float> l(state_elems, 0.0f);
    std::vector<float> acc(acc_elems, 0.0f);

    /* One group of one KV head, at most. */
    std::vector<float> kbuf(scratch_elems);
    std::vector<float> vbuf(scratch_elems);
    std::vector<float> score(G);

    for (uint32_t h = 0; h < n_heads_kv; ++h) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t base = g * G;
            const uint32_t remaining = n_tokens - base;
            const uint32_t valid = remaining < G ? remaining : G;

            Slice ks;
            Slice vs;
            Status st = slice_planes(layout, k_planes, g, h, &ks, err);
            if (st != OK) return st;
            st = slice_planes(layout, v_planes, g, h, &vs, err);
            if (st != OK) return st;

            st = decode_group(layout, ks, valid, kbuf.data(), err);
            if (st != OK) return st;
            st = decode_group(layout, vs, valid, vbuf.data(), err);
            if (st != OK) return st;

            /* Queries before the group cannot see it: a key's position is
             * base + j, so only p >= base can have p >= base + j. A query
             * beyond this group sees all of its valid keys, so the visible
             * prefix is clamped to valid - 1 rather than growing with p. */
            for (uint32_t p = base; p < n_tokens; ++p) {
                const uint32_t want = p - base;
                const uint32_t jmax = want < valid ? want : valid - 1;
                for (uint32_t hq = h * ratio; hq < (h + 1) * ratio; ++hq) {
                    const float* qrow = q + ((size_t)p * n_heads_q + hq) * D;

                    float block_max = -INFINITY;
                    for (uint32_t j = 0; j <= jmax; ++j) {
                        const float* krow = kbuf.data() + (size_t)j * D;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < D; ++d) dot = dot + qrow[d] * krow[d];
                        const float s = dot * scale;
                        score[j] = s;
                        if (s > block_max) block_max = s;
                    }

                    const size_t st_idx = (size_t)hq * n_tokens + p;
                    float* arow = acc.data() + st_idx * D;
                    const bool first = (l[st_idx] == 0.0f);
                    const float m_new = first ? block_max : (m[st_idx] > block_max
                                                                 ? m[st_idx]
                                                                 : block_max);
                    /* Rescale the previous partial onto the new maximum. On the
                     * first group there is nothing to rescale, and using 0
                     * avoids evaluating exp(-inf - -inf). */
                    const float corr = first ? 0.0f : std::exp(m[st_idx] - m_new);
                    float l_new = l[st_idx] * corr;
                    for (uint32_t d = 0; d < D; ++d) arow[d] = arow[d] * corr;

                    float sum = 0.0f;
                    for (uint32_t j = 0; j <= jmax; ++j) {
                        const float e = std::exp(score[j] - m_new);
                        sum = sum + e;
                        const float* vrow = vbuf.data() + (size_t)j * D;
                        for (uint32_t d = 0; d < D; ++d) arow[d] = arow[d] + e * vrow[d];
                    }

                    l[st_idx] = l_new + sum;
                    m[st_idx] = m_new;
                }
            }
        }
    }

    for (uint32_t hq = 0; hq < n_heads_q; ++hq) {
        for (uint32_t p = 0; p < n_tokens; ++p) {
            const size_t st_idx = (size_t)hq * n_tokens + p;
            const float denom = l[st_idx];
            const float* arow = acc.data() + st_idx * D;
            float* orow = out + ((size_t)p * n_heads_q + hq) * D;
            if (denom == 0.0f) {
                /* Cannot happen: every query sees at least itself. Kept so a
                 * future change cannot divide by zero silently. */
                for (uint32_t d = 0; d < D; ++d) orow[d] = 0.0f;
            } else {
                for (uint32_t d = 0; d < D; ++d) orow[d] = arow[d] / denom;
            }
        }
    }

    return OK;
}

} /* namespace */

Status ref_attention(const Layout& layout, uint32_t n_heads_q, float scale,
                     const Planes& k_planes, const Planes& v_planes,
                     uint32_t n_tokens, const float* q, float* out, Error* err) {
    const Status env = internal::check_fp_env();
    if (env != OK) {
        set_error(err, env);
        return env;
    }

    const uint32_t G = layout.p.group_tokens;
    const uint32_t H = k_planes.heads;

    if (!q || !out || !k_planes.dense || !k_planes.params || !v_planes.dense ||
        !v_planes.params) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (n_heads_q < 1 || H < 1 || k_planes.groups < 1) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (k_planes.groups != v_planes.groups || H != v_planes.heads) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (n_heads_q % H != 0) {
        set_error(err, ERR_GQA_RATIO);
        return ERR_GQA_RATIO;
    }
    if (!std::isfinite(scale)) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (n_tokens < 1 || n_tokens > (size_t)k_planes.groups * G) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    /* Every group except the last must be full; the format only ever has one
     * partial group, at the end. */
    if (n_tokens <= (size_t)(k_planes.groups - 1) * G) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }
    if (G == 0 || layout.p.head_dim == 0) {
        set_error(err, ERR_INVALID_ARG);
        return ERR_INVALID_ARG;
    }

    /* The scratch sizes below are runtime products of runtime geometry. Check
     * them once here so no intermediate (and every q/out index derived from
     * them) can overflow size_t before an allocation is attempted. */
    size_t state_elems = 0, acc_elems = 0, scratch_elems = 0;
    if (!mul_size(n_heads_q, n_tokens, &state_elems) ||
        !mul_size(state_elems, (size_t)layout.p.head_dim, &acc_elems) ||
        !mul_size((size_t)G, (size_t)layout.p.head_dim, &scratch_elems)) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }

    try {
        return ref_attention_impl(layout, n_heads_q, scale, k_planes, v_planes,
                                  n_tokens, q, out, state_elems, acc_elems,
                                  scratch_elems, err);
    } catch (const std::bad_alloc&) {
        set_error(err, ERR_ALLOC_FAILED);
        return ERR_ALLOC_FAILED;
    } catch (const std::length_error&) {
        set_error(err, ERR_OVERFLOW);
        return ERR_OVERFLOW;
    }
}

Status ref_attention_full(const FullAttentionLayout& a, uint32_t hq_count,
                          uint32_t nq, const int64_t* positions, float scale,
                          const float* q, float* out, Error* err) {
    const Status env = internal::check_fp_env();
    if (env != OK) { set_error(err, env); return env; }
    if (!a.n_tokens || !a.n_heads_kv || !hq_count || !nq || !positions || !q || !out ||
        !std::isfinite(scale) || a.sink_end > a.window_begin ||
        a.window_begin > a.n_tokens || a.v_quant_end < a.sink_end ||
        a.v_quant_end > a.window_begin || (a.window_begin-a.sink_end)%128 != 0 ||
        (a.sink_end && !a.k_sink) ||
        (a.window_begin > a.sink_end && !a.k_pages) ||
        (a.n_tokens > a.window_begin && !a.k_window) || !a.v_raw ||
        (a.v_quant_end > a.sink_end && (!a.v_words || !a.v_params))) {
        set_error(err, ERR_INVALID_ARG); return ERR_INVALID_ARG;
    }
    if (hq_count % a.n_heads_kv) {
        set_error(err, ERR_GQA_RATIO); return ERR_GQA_RATIO;
    }
    size_t kv_rows, kv_elems, q_rows, q_elems;
    if (!mul_size(a.n_tokens, a.n_heads_kv, &kv_rows) ||
        !mul_size(kv_rows, 128, &kv_elems) ||
        !mul_size(nq, hq_count, &q_rows) || !mul_size(q_rows, 128, &q_elems)) {
        set_error(err, ERR_OVERFLOW); return ERR_OVERFLOW;
    }
    try {
        std::vector<float> k(kv_elems), v(kv_elems), result(q_elems, 0.0f);
        std::vector<float> page(128u*128u);
        for (uint32_t t = 0; t < a.n_tokens; ++t) {
            for (uint32_t h = 0; h < a.n_heads_kv; ++h) {
                const size_t row = ((size_t)t*a.n_heads_kv+h)*128;
                if (t < a.sink_end || t >= a.window_begin) {
                    const uint16_t* base = t < a.sink_end ? a.k_sink : a.k_window;
                    const uint32_t local = t < a.sink_end ? t : t-a.window_begin;
                    const size_t off = ((size_t)local*a.n_heads_kv+h)*128;
                    for (uint32_t d = 0; d < 128; ++d) k[row+d] = f16_bits_to_f32(base[off+d]);
                }
                if (t >= a.sink_end && t < a.v_quant_end) {
                    const size_t i = (size_t)(t-a.sink_end)*a.n_heads_kv+h;
                    Status st = decode_values(128, 1, a.v_words+i*8, a.v_params+i*2,
                                              v.data()+row, err);
                    if (st != OK) return st;
                } else {
                    for (uint32_t d = 0; d < 128; ++d)
                        v[row+d] = f16_bits_to_f32(a.v_raw[row+d]);
                }
            }
        }
        const uint32_t groups = (a.window_begin-a.sink_end)/128;
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t h = 0; h < a.n_heads_kv; ++h) {
                Status st = decode_k_page(a.k_pages[(size_t)g*a.n_heads_kv+h], page.data(), err);
                if (st != OK) return st;
                for (uint32_t t = 0; t < 128; ++t) {
                    const size_t row = ((size_t)(a.sink_end+g*128+t)*a.n_heads_kv+h)*128;
                    for (uint32_t d = 0; d < 128; ++d) k[row+d] = page[(size_t)t*128+d];
                }
            }
        }
        for (uint32_t p = 0; p < nq; ++p) {
            for (uint32_t h = 0; h < hq_count; ++h) {
                const size_t qr = ((size_t)p*hq_count+h)*128;
                const uint32_t hk = h/(hq_count/a.n_heads_kv);
                float m = -INFINITY, sum = 0.0f;
                for (uint32_t t = 0; t < a.n_tokens && (int64_t)t <= positions[p]; ++t) {
                    const size_t row = ((size_t)t*a.n_heads_kv+hk)*128;
                    float dot = 0;
                    for (uint32_t d = 0; d < 128; ++d) dot += q[qr+d]*k[row+d];
                    const float score = dot*scale;
                    const float next = sum == 0 ? score : std::max(m, score);
                    const float old = sum == 0 ? 0.0f : std::exp(m-next);
                    const float weight = std::exp(score-next);
                    sum = sum*old + weight;
                    for (uint32_t d = 0; d < 128; ++d)
                        result[qr+d] = result[qr+d]*old + weight*v[row+d];
                    m = next;
                }
                if (sum != 0) for (uint32_t d = 0; d < 128; ++d) result[qr+d] /= sum;
            }
        }
        std::copy(result.begin(), result.end(), out);
        return OK;
    } catch (const std::bad_alloc&) {
        set_error(err, ERR_ALLOC_FAILED); return ERR_ALLOC_FAILED;
    } catch (const std::length_error&) {
        set_error(err, ERR_OVERFLOW); return ERR_OVERFLOW;
    }
}

} /* namespace kitty */
