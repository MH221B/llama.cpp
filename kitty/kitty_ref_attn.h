#ifndef KITTY_REF_ATTN_H
#define KITTY_REF_ATTN_H

/*
 * Reference FP32 causal attention over the reconstructed Kitty KV.
 *
 * This is the independent CPU oracle the Phase C adapter is validated against:
 * it reads only packed buffers and the existing decoder, and knows nothing about
 * any engine, graph or GPU.
 *
 * Geometry, all runtime:
 *
 *   n_heads_q     query heads
 *   k_planes.heads  KV heads (V must agree); containers carry the group/head
 *   layout.p.head_dim, layout.p.group_tokens
 *
 * Query head h reads KV head floor(h / r) with r = n_heads_q / n_heads_kv, which
 * is the engine's "chip(h / 6)" mapping with the ratio as a parameter. r must be
 * an exact integer: n_heads_q % n_heads_kv != 0 is rejected with
 * ERR_GQA_RATIO, never mis-mapped.
 *
 * Positions
 * ---------
 * The sequence is a contiguous prefix of n_tokens positions. Group g owns the
 * absolute positions [g*G, g*G + valid_g), where valid_g = min(G, n_tokens - g*G).
 * Position p therefore lives in group p / G at slot p % G. The causal mask is
 * absolute: query p sees every key with position <= p, in its own group and in
 * every earlier group.
 *
 * A padded slot (slot >= valid_g) is NOT a position. It is skipped because the
 * decoder is asked for only valid_g tokens, not because of anything in its id or
 * its packed bits. Padded slots are zero-filled by the encoder, which still
 * decodes to a perfectly valid KV vector; treating one as a token would silently
 * corrupt the result, so nothing here ever indexes past valid_g.
 *
 * Online softmax
 * --------------
 * Groups are consumed one at a time: each (group, KV head) pair is decoded into
 * a G-token scratch buffer, scored, and merged into a running
 * (max, denominator, weighted-V) state, so the whole sequence is never
 * materialised as KV. A state with denominator 0 (no key seen yet) is merged
 * without evaluating exp(-inf - -inf).
 *
 * Numerical contract
 * ------------------
 * Binary32, round-to-nearest-even, sequential accumulation (no reassociation,
 * no FMA contraction; the library is built with -ffp-contract=off), max-shifted
 * exponentials. exp() comes from the standard library, so results are
 * reproducible for a given toolchain but not bit-identical across libm
 * implementations; the acceptance criterion is 1e-5 against an FP64 oracle over
 * the same reconstructed KV.
 *
 * Buffers
 * -------
 *   q    [n_tokens][n_heads_q][head_dim], token-major
 *   out  same shape, written only on success
 *   scale model-supplied kq_scale, applied to the raw dot product
 */

#include "kitty_format.h"

namespace kitty {

/* Runs causal attention for one sequence and one layer/stream.
 *
 * Returns:
 *   ERR_INVALID_ARG       if the geometry or the token counts are inconsistent,
 *                         or a pointer is null, or scale is not finite
 *   ERR_GQA_RATIO         if n_heads_q is not a multiple of n_heads_kv
 *   ERR_UNSUPPORTED_FPENV if the FP rounding mode is not round-to-nearest
 *   ERR_OVERFLOW          if the runtime geometry makes a scratch size overflow
 *   ERR_ALLOC_FAILED      if a scratch allocation fails
 *   ERR_NONFINITE_PARAM / ERR_BAD_INDEX / other decode_group statuses if the
 *                         packed data it reads is corrupt
 *
 * n_groups = k_planes.groups = v_planes.groups, and every group must hold at
 * least one valid token, so 1 <= n_tokens <= n_groups * G and
 * n_tokens > (n_groups - 1) * G. Only the final group may be partial.
 */
Status ref_attention(const Layout& layout, uint32_t n_heads_q, float scale,
                     const Planes& k_planes, const Planes& v_planes,
                     uint32_t n_tokens, const float* q, float* out,
                     Error* err = nullptr);

/* One snapshot of the standard D=G=128 Kitty layout. K ranges are
 * [0,sink_end), [sink_end,window_begin), [window_begin,n_tokens).
 * The middle range contains whole K pages, indexed [page][KV head].
 * FP16 K buffers are token-major [token][KV head][128].
 *
 * V may lag K: [sink_end,v_quant_end) is quantized per token, with
 * v_words [token-sink_end][KV head][8] and v_params [...][2]. Other V
 * positions use v_raw [absolute token][KV head][128] as FP16. This includes
 * the V Q-buffer between v_quant_end and window_begin when it exists.
 * This is a snapshot, not a cache scheduler: callers must not use a page for a
 * query made before that page was committed. For such a query provide the
 * earlier snapshot with its incomplete K group in the FP16 window instead.
 *
 * Query positions are signed absolute positions; a negative position sees no
 * keys and produces an all-zero output. Queries and outputs are
 * [query][query head][128]. Validation and decoding complete before output is
 * published. A query sees only keys whose absolute position is <= its position.
 */
struct FullAttentionLayout {
    uint32_t n_tokens = 0, n_heads_kv = 0;
    uint32_t sink_end = 0, window_begin = 0, v_quant_end = 0;
    const uint16_t* k_sink = nullptr;
    const KittyKPage* k_pages = nullptr;
    const uint16_t* k_window = nullptr;
    const uint16_t* v_raw = nullptr;
    const uint32_t* v_words = nullptr;
    const uint16_t* v_params = nullptr;
};

Status ref_attention_full(const FullAttentionLayout& layout, uint32_t n_heads_q,
                          uint32_t n_queries, const int64_t* query_positions,
                          float scale, const float* q, float* out,
                          Error* err = nullptr);

} /* namespace kitty */

#endif /* KITTY_REF_ATTN_H */
