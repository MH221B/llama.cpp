#ifndef KITTY_TESTS_GOLDEN_KITTY_H
#define KITTY_TESTS_GOLDEN_KITTY_H

/*
 * Hand-computed golden vectors for the Kitty KV format.
 *
 * These were derived with pencil and paper from the spec, not by running the
 * library. The arithmetic is written out with each vector so it can be
 * re-checked; the expected bytes below are the result of that arithmetic.
 *
 * GOLDEN 1 - full group, 2 channels, K_boost = 1, tie at the selection cut
 * ------------------------------------------------------------------------
 * G = 128, D = 2, K = 1.  Channel 0 and channel 1 see the same values
 * x[t] = (t % 16) + 1, i.e. 1..16 four times over.
 *
 * Both channels are identical, so the 2-bit candidate score is identical bit
 * for bit: the ranking is a tie and the ascending-index rule promotes channel
 * 0 (slot 0 = channel 0, channel 1 unpromoted).
 *
 * Channel 0 (promoted, L = 15):
 *   min = 1, max = 16, s = 15/15 = 1     -> FP16 0x3C00
 *   z = -1/1 = -1                        -> FP16 0xBC00
 *   q = round(x/1 + (-1)) = x - 1 = t % 16, exact in FP32.
 *   dense field = q & 3 by t % 16 = 0,1,2,3,0,1,2,3,... :
 *     each byte = 0b11_10_01_00 = 0xE4, so every word is 0xE4E4E4E4.
 *   sparse field = q >> 2 by t % 16 = 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3 :
 *     bytes 0x00, 0x55, 0xAA, 0xFF, so every word is 0xFFAA5500.
 *
 * Channel 1 (unpromoted, L = 3):
 *   s = 15/3 = 5                         -> FP16 0x4500
 *   z = -1/5 = -0.2                      -> FP16 -0.199951171875 = 0xB266
 *   q = round(x/5 + (-0.199951171875)) for x = 1..16:
 *     x/5 - 0.199951171875 = 0.00005, 0.20005, 0.40005, 0.60005, 0.80005,
 *                            1.00005, 1.20005, 1.40005, 1.60005, 1.80005,
 *                            2.00005, 2.20005, 2.40005, 2.60005, 2.80005, 3.00005
 *     round (no value is near .5) -> 0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3
 *   As fields (all codes < 4, so dense only):
 *     byte0 = 0b01_00_00_00 = 0x40, byte1 = 0x55, byte2 = 0xAA,
 *     byte3 = 2 + 3*4 + 3*16 + 3*64 = 254 = 0xFE  ->  word 0xFEAA5540.
 *
 * Decoded: channel 0 = q + 1 = 1..16 exactly.
 *          channel 1 = (q + 0.199951171875) * 5, i.e.
 *          q=0 -> 0.999755859375, q=1 -> 5.999755859375,
 *          q=2 -> 10.999755859375, q=3 -> 15.999755859375.
 *
 * GOLDEN 2 - a one-token group
 * ----------------------------
 * G = 4, D = 2, K = 1, one valid token {3.5, 3.5}. Every channel is constant:
 *   scale = 0 (0x0000), constant field = FP16(3.5) = 0x4300, all codes zero.
 * Scores are 0 and 0 (a tie) -> slot 0 = channel 0 (ascending index).
 * Decoded: {3.5, 3.5}.
 *
 * GOLDEN 3 - constant channel next to a non-constant one
 * ------------------------------------------------------
 * G = 3, D = 2, K = 1.
 *   channel 0 = {5, 5, 5}: constant, score 0, scale 0x0000, constant 0x4500.
 *   channel 1 = {-1, 0, 1}: the L=3 candidate is scored with its stored
 *     parameters, s = 0.66650390625 (FP16 of 2/3), z = 1.5 (exact):
 *     q = 0, 2 (7.5 / 1.5 rounds to even), 3 and the reconstruction
 *     -0.999755859375, 0.333251953125, 0.999755859375 leaves a non-zero error.
 *     So this channel is promoted (slot 0) at L = 15 while channel 0 stays at
 *     score 0.
 *     Under Magnitude the order flips: |5| > (1+0+1)/3, so channel 0 wins.
 *     test_boost_modes_pick_different_channel pins both rules on this vector.
 *     s = 2/15 = 0.13333334 -> FP16 0.13330078125 = 0x3044
 *     z = 1/s            -> FP32 7.49999952 -> FP16 7.5 = 0x4780
 *     q(-1) = -7.50183 + 7.5 = -0.00183 -> 0
 *     q( 0) =  0        + 7.5 =  7.5     -> 8   (ties to even)
 *     q( 1) =  7.50183 + 7.5 = 15.00183  -> 15
 *   dense: channel 0 word = 0;
 *          channel 1 word = 0 | (8 & 3) << 2 | (15 & 3) << 4 = 0x30
 *   sparse: slot 0 word = 0 | (8 >> 2) << 2 | (15 >> 2) << 4 = 0x38
 *   indices = {1}
 *   Decoded: 5, 5, 5 and (0 - 7.5) * 0.13330078125 = -0.999755859375,
 *            (8 - 7.5) * 0.13330078125 = 0.066650390625,
 *            (15 - 7.5) * 0.13330078125 = 0.999755859375.
 *
 * GOLDEN 4 - the stored FP16 scale moves a code (genuine divergence)
 * ----------------------------------------------------------------
 * G = 3, D = 1, K = 1, x = {-1, 13.3984375, 15}; the single channel is promoted.
 *
 *   min = -1, max = 15   -> range 16, L = 15
 *   s = 16/15 in FP32    = 1.06666672   (produces 0x3F888889)
 *   stored FP16 s        = 1.06640625   (0x3C44)   <- rounds down
 *   z = 1/s in FP32      = 0.93749994
 *   stored FP16 z        = 0.9375       (0x3B80)   <- rounds up to an exact value,
 *                                                    so the scale alone decides
 *
 * The discriminating token is 13.3984375 = 1715/128, exactly representable, and
 * its code sits on the 13.5 boundary:
 *   stored:    13.3984375 / 1.06640625 + 0.9375 = 13.5016022  -> 14
 *   unrounded: 13.3984375 / 1.06666672 + 0.9375 = 13.4985342  -> 13
 * Both results are about 0.0015 away from the boundary, three orders of
 * magnitude wider than a binary32 ulp at 13.5, so this is not rounding noise:
 * only the stored scale decides the code. The test asserts that divergence
 * explicitly (q_stored != q_unrounded) so a future change that makes the two
 * paths agree fails loudly instead of passing vacuously.
 *
 *   x = -1  -> -0.0002289 -> 0
 *   x = 15  -> 15.0034342 -> 15
 *   dense  word 0 = 0 | 2<<2 | 3<<4 = 0x38
 *   sparse word 0 = 0 | 3<<2 | 3<<4 = 0x3C
 *   indices = {0}, params = {0x3C44, 0x3B80}
 *   Decoded: ( 0 - 0.9375) * 1.06640625 = -0.999755859375
 *            (14 - 0.9375) * 1.06640625 = 13.929931640625
 *            (15 - 0.9375) * 1.06640625 = 14.996337890625
 */

#include "kitty_format.h"

#include <cstdint>
#include <vector>

namespace golden {

struct Golden {
    kitty::Params p{};
    uint32_t n_tokens = 0;
    std::vector<float> input;    /* n_tokens * D, token-major */
    std::vector<uint32_t> dense; /* D * W */
    std::vector<uint32_t> sparse;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> params; /* 2 * D */
    std::vector<float> decoded;   /* n_tokens * D */
    const char* what = "";
};

inline Golden full_group_tie() {
    Golden g;
    g.what = "G128/D2/K1 full group, identical channels, tie at the cut";
    g.p.group_tokens = 128;
    g.p.head_dim = 2;
    g.p.boost = 1;
    g.n_tokens = 128;

    g.input.resize((size_t)g.n_tokens * g.p.head_dim);
    for (uint32_t t = 0; t < g.n_tokens; ++t) {
        const float v = (float)(t % 16u) + 1.0f;
        g.input[(size_t)t * 2 + 0] = v;
        g.input[(size_t)t * 2 + 1] = v;
    }

    static const uint32_t kDense0 = 0xE4E4E4E4u;
    static const uint32_t kDense1 = 0xFEAA5540u;
    static const uint32_t kSparse0 = 0xFFAA5500u;
    g.dense.assign(8, kDense0);
    g.dense.insert(g.dense.end(), 8, kDense1);
    g.sparse.assign(8, kSparse0);
    g.indices.assign(1, 0u);
    g.params = {0x3C00u, 0xBC00u, 0x4500u, 0xB266u};

    static const uint8_t kCodes1[16] = {0, 0, 0, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 3, 3, 3};
    static const float kDecoded1[4] = {0.999755859375f, 5.999755859375f,
                                       10.999755859375f, 15.999755859375f};
    g.decoded.resize((size_t)g.n_tokens * 2);
    for (uint32_t t = 0; t < g.n_tokens; ++t) {
        const uint32_t i = t % 16u;
        g.decoded[(size_t)t * 2 + 0] = (float)(i + 1u);
        g.decoded[(size_t)t * 2 + 1] = kDecoded1[kCodes1[i]];
    }
    return g;
}

inline Golden one_token() {
    Golden g;
    g.what = "G4/D2/K1 single valid token: every channel constant";
    g.p.group_tokens = 4;
    g.p.head_dim = 2;
    g.p.boost = 1;
    g.n_tokens = 1;
    g.input = {3.5f, 3.5f};
    g.dense.assign(2, 0u);
    g.sparse.assign(1, 0u);
    g.indices.assign(1, 0u);
    g.params = {0x0000u, 0x4300u, 0x0000u, 0x4300u};
    g.decoded = {3.5f, 3.5f};
    return g;
}

inline Golden constant_mixed() {
    Golden g;
    g.what = "G3/D2/K1 constant channel beside a non-constant one";
    g.p.group_tokens = 3;
    g.p.head_dim = 2;
    g.p.boost = 1;
    g.n_tokens = 3;
    g.input = {5.0f, -1.0f, 5.0f, 0.0f, 5.0f, 1.0f};
    g.dense = {0x00000000u, 0x00000030u};
    g.sparse = {0x00000038u};
    g.indices = {1u};
    g.params = {0x0000u, 0x4500u, 0x3044u, 0x4780u};
    g.decoded = {5.0f, -0.999755859375f, 5.0f, 0.066650390625f,
                 5.0f, 0.999755859375f};
    return g;
}

inline Golden fp16_parameter_moves_code() {
    Golden g;
    g.what = "G3/D1/K1 stored FP16 scale moves a code across the 13.5 boundary";
    g.p.group_tokens = 3;
    g.p.head_dim = 1;
    g.p.boost = 1;
    g.n_tokens = 3;
    g.input = {-1.0f, 13.3984375f, 15.0f};
    g.dense = {0x00000038u};
    g.sparse = {0x0000003Cu};
    g.indices = {0u};
    g.params = {0x3C44u, 0x3B80u};
    g.decoded = {-0.999755859375f, 13.929931640625f, 14.996337890625f};
    return g;
}

} /* namespace golden */

#endif /* KITTY_TESTS_GOLDEN_KITTY_H */
