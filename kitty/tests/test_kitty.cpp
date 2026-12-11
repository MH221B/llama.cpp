/*
 * Assert-based test runner for the Kitty KV core (Phase A, tasks A1-A5).
 *
 * Non-zero exit on failure. Deterministic by construction: no RNG library, no
 * time, no iteration over unordered containers.
 */

#include "kitty_format.h"
#include "kitty_ref_attn.h"
#include "golden_kitty.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(expr)) {                                                       \
            ++g_failures;                                                    \
            std::printf("       FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        }                                                                    \
    } while (0)

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

static bool same_bits(float a, float b) {
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    return x == y;
}

static uint32_t packed_q(const std::vector<uint32_t>& dense,
                         const std::vector<uint32_t>& sparse, uint32_t words,
                         uint32_t channel, int32_t slot, uint32_t t) {
    const uint32_t d = dense[(size_t)channel * words + (t >> 4)];
    const uint32_t s = (slot >= 0) ? sparse[(size_t)slot * words + (t >> 4)] : 0u;
    const uint32_t sh = (t & 15u) * 2u;
    return (((s >> sh) & 3u) << 2) | ((d >> sh) & 3u);
}

/* Independent re-statement of q = clamp(roundEven(x/s + z), 0, L). */
static uint32_t expect_code(float x, float s, float z, uint32_t levels) {
    float v = x / s + z;
    if (!(v > 0.0f)) v = 0.0f;
    if (v > (float)levels) v = (float)levels;
    long q = (long)std::nearbyint((double)v);
    if (q < 0) q = 0;
    if (q > (long)levels) q = (long)levels;
    return (uint32_t)q;
}

/* Independent 2-bit candidate score: same definition as the format, written
 * here so a test can rank without asking the encoder. */
static double score_2bit(const float* x, uint32_t n, float s, float z) {
    float acc = 0.0f;
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t q = expect_code(x[t], s, z, 3);
        const float r = ((float)q - z) * s;
        const float d = x[t] - r;
        acc = acc + d * d;
    }
    return (double)acc;
}

/* (scale, zero) for one channel exactly as the format derives them, in both the
 * unrounded FP32 and the stored FP16 forms. */
static void channel_params(const float* x, uint32_t n, uint32_t levels, float* s,
                           float* z, float* ss, float* zs) {
    float mn = x[0], mx = x[0];
    for (uint32_t t = 1; t < n; ++t) {
        if (x[t] < mn) mn = x[t];
        if (x[t] > mx) mx = x[t];
    }
    *s = (mx - mn) / (float)levels;
    *z = -mn / *s;
    *ss = kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(*s));
    *zs = kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(*z));
}

/* Deterministic integer hash -> float in [-2, 2]. */
static float pattern(uint32_t seed, uint32_t t, uint32_t c) {
    uint32_t x = seed * 2654435761u + t * 2246822519u + c * 3266489917u;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return (float)((int32_t)(x >> 8) % 4096) / 1024.0f - 2.0f;
}

struct Buf {
    std::vector<uint32_t> dense, sparse, indices;
    std::vector<uint16_t> params;

    kitty::Slice slice() {
        kitty::Slice s;
        s.dense = dense.data();
        s.sparse = sparse.empty() ? nullptr : sparse.data();
        s.indices = indices.empty() ? nullptr : indices.data();
        s.params = params.data();
        return s;
    }
};

static Buf make_buf(const kitty::Layout& l) {
    Buf b;
    b.dense.assign(l.dense_words_slice, 0u);
    b.sparse.assign(l.sparse_words_slice, 0u);
    b.indices.assign(l.indices_slice, 0u);
    b.params.assign(l.param_fields_slice, 0u);
    return b;
}

/* Checks every packed code and every decoded value of one group. */
static void verify_group(const kitty::Layout& l, const Buf& b,
                         const std::vector<float>& x, uint32_t n,
                         const std::vector<float>& got) {
    const uint32_t D = l.p.head_dim;
    const uint32_t K = l.p.boost;
    const uint32_t W = l.words;

    for (uint32_t c = 0; c < D; ++c) {
        const float s = kitty::f16_bits_to_f32(b.params[2u * c]);
        const float z = kitty::f16_bits_to_f32(b.params[2u * c + 1u]);
        CHECK(std::isfinite(s));
        CHECK(std::isfinite(z));
        const int32_t slot = kitty::find_slot(b.indices.data(), K, c);
        const uint32_t levels = (slot >= 0) ? 15u : 3u;

        for (uint32_t t = 0; t < n; ++t) {
            const float xv = x[(size_t)t * D + c];
            const uint32_t q = packed_q(b.dense, b.sparse, W, c, slot, t);
            float expect;
            if (s == 0.0f) {
                CHECK(q == 0u); /* constant channels encode zero */
                expect = z;
            } else {
                CHECK(q == expect_code(xv, s, z, levels));
                expect = ((float)q - z) * s;
            }
            CHECK(same_bits(got[(size_t)t * D + c], expect));
        }
    }
}

static void encode_decode_case(uint32_t G, uint32_t D, uint32_t K, uint32_t n,
                               uint32_t seed) {
    kitty::Params p;
    p.group_tokens = G;
    p.head_dim = D;
    p.boost = K;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)n * D);
    for (uint32_t t = 0; t < n; ++t)
        for (uint32_t c = 0; c < D; ++c) x[(size_t)t * D + c] = pattern(seed, t, c);

    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), n, s, &e) == kitty::OK);

    std::vector<float> got((size_t)n * D, 0.0f);
    CHECK(kitty::decode_group(l, s, n, got.data(), &e) == kitty::OK);
    verify_group(l, b, x, n, got);
}

static void run_golden(const golden::Golden& g) {
    kitty::Layout l;
    kitty::Error e;
    kitty::Params p = g.p;
    p.boost_selection = kitty::BoostSelection::ReconstructionError;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    CHECK(l.dense_words_slice == (size_t)g.dense.size());
    CHECK(l.sparse_words_slice == (size_t)g.sparse.size());
    CHECK(l.indices_slice == (size_t)g.indices.size());
    CHECK(l.param_fields_slice == (size_t)g.params.size());

    Buf b = make_buf(l);
    for (auto& w : b.dense) w = 0xA5A5A5A5u; /* sentinel: encoder must overwrite */
    for (auto& w : b.sparse) w = 0xA5A5A5A5u;
    for (auto& w : b.indices) w = 0xA5A5A5A5u;
    for (auto& w : b.params) w = 0xA5A5u;

    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, g.input.data(), g.n_tokens, s, &e) == kitty::OK);
    CHECK(b.dense == g.dense);
    CHECK(b.sparse == g.sparse);
    CHECK(b.indices == g.indices);
    CHECK(b.params == g.params);

    std::vector<float> got((size_t)g.n_tokens * g.p.head_dim, 0.0f);
    CHECK(kitty::decode_group(l, s, g.n_tokens, got.data(), &e) == kitty::OK);
    CHECK(got.size() == g.decoded.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (!same_bits(got[i], g.decoded[i])) {
            std::printf("       golden %s: decoded[%zu] %.17g != %.17g\n",
                        g.what, i, (double)got[i], (double)g.decoded[i]);
        }
        CHECK(same_bits(got[i], g.decoded[i]));
    }
}

/* -------------------------------------------------------------------------- */
/* A1 - format, FP16 and layout                                               */
/* -------------------------------------------------------------------------- */

static void test_fp16_bits() {
    CHECK(kitty::f32_to_f16_bits(0.0f) == 0x0000u);
    CHECK(kitty::f32_to_f16_bits(-0.0f) == 0x8000u);
    CHECK(kitty::f32_to_f16_bits(1.0f) == 0x3C00u);
    CHECK(kitty::f32_to_f16_bits(-2.0f) == 0xC000u);
    CHECK(kitty::f32_to_f16_bits(3.5f) == 0x4300u);
    CHECK(kitty::f32_to_f16_bits(5.0f) == 0x4500u);
    CHECK(kitty::f32_to_f16_bits(7.5f) == 0x4780u);
    CHECK(kitty::f32_to_f16_bits(-1.0f) == 0xBC00u);

    /* 0.1 is below the exact f16 value: RNE picks 0.0999755859375. */
    CHECK(kitty::f32_to_f16_bits(0.1f) == 0x2E66u);
    CHECK(kitty::f16_bits_to_f32(0x2E66u) == 0.0999755859375f);
    CHECK(kitty::f32_to_f16_bits(-0.2f) == 0xB266u);
    CHECK(kitty::f16_bits_to_f32(0xB266u) == -0.199951171875f);

    /* Round trips through every finite region. */
    CHECK(kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(1.0f / 3.0f)) ==
          0.333251953125f);
    CHECK(kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(65504.0f)) == 65504.0f);
    CHECK(kitty::f32_to_f16_bits(65504.0f) == 0x7BFFu);

    /* Overflow rounds to Inf (65520 is the exact midpoint, RNE -> 65536 -> Inf). */
    CHECK(kitty::f32_to_f16_bits(65520.0f) == 0x7C00u);
    CHECK(kitty::f32_to_f16_bits(1.0e30f) == 0x7C00u);

    /* Subnormals and underflow. */
    CHECK(kitty::f16_bits_to_f32(0x0001u) == 5.960464477539063e-08f); /* 2^-24 */
    CHECK(kitty::f32_to_f16_bits(5.960464477539063e-08f) == 0x0001u);
    CHECK(kitty::f32_to_f16_bits(2.9802322387695312e-08f) == 0x0000u); /* 2^-25 tie -> 0 */
    CHECK(kitty::f16_bits_to_f32(0x0400u) == 6.103515625e-05f);       /* 2^-14 normal */
    CHECK(kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(6.0e-08f)) ==
          5.960464477539063e-08f);

    /* NaN and Inf are preserved as non-finite. */
    CHECK(!std::isfinite(kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(INFINITY))));
    CHECK(!std::isfinite(kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(NAN))));
}

static void test_layout_spec_table() {
    kitty::Params p;
    p.boost = kitty::kKittyProBoost; /* legacy layout table is the Pro variant */
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    CHECK(l.words == 8u);
    CHECK(l.dense_bytes_slice == 4096u);  /* 128 ch * 8 words * 4 B */
    CHECK(l.sparse_bytes_slice == 1024u); /* 32 slots * 8 words * 4 B */
    CHECK(l.indices_bytes_slice == 128u); /* 32 * 4 B */
    CHECK(l.param_bytes_slice == 512u);   /* 128 ch * 2 * 2 B */

    /* 1024 groups per layer/head and 44 layers * 8 heads, as in the spec table. */
    kitty::Sizes s;
    CHECK(kitty::layout_sizes(l, 1024, 352, &s, &e) == kitty::OK);
    CHECK(s.dense_bytes == 1476395008u);  /* 1.3750 GiB */
    CHECK(s.sparse_bytes == 369098752u);  /* 0.3438 GiB */
    CHECK(s.indices_bytes == 46137344u);  /* 0.0430 GiB */
    CHECK(s.params_bytes == 184549376u);  /* 0.1719 GiB */
    CHECK(s.total_bytes == 2076180480u);  /* checked sum of the four planes */

    const double g = 1024.0 * 1024.0 * 1024.0;
    std::printf("       dense %.4f GiB, sparse %.4f GiB, indices %.4f GiB,"
                " params %.4f GiB\n",
                (double)s.dense_bytes / g, (double)s.sparse_bytes / g,
                (double)s.indices_bytes / g, (double)s.params_bytes / g);
}

static void test_layout_odd_group() {
    struct Case {
        uint32_t G, D, K, words, dense, sparse, index, param;
    };
    const Case cases[] = {
        {1, 1, 0, 1, 4, 0, 0, 4},
        {15, 3, 2, 1, 12, 8, 8, 12},
        {16, 4, 1, 1, 16, 4, 4, 16},
        {17, 3, 2, 2, 24, 16, 8, 12},
        {33, 2, 1, 3, 24, 12, 4, 8},
        {128, 8, 3, 8, 256, 96, 12, 32},
    };
    for (const Case& c : cases) {
        kitty::Params p;
        p.group_tokens = c.G;
        p.head_dim = c.D;
        p.boost = c.K;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        CHECK(l.words == c.words);
        CHECK(l.dense_bytes_slice == c.dense);
        CHECK(l.sparse_bytes_slice == c.sparse);
        CHECK(l.indices_bytes_slice == c.index);
        CHECK(l.param_bytes_slice == c.param);
    }
}

static void test_layout_slices_multi_group_head() {
    kitty::Params p;
    p.group_tokens = 16;
    p.head_dim = 4;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    const uint32_t groups = 3, heads = 5;
    kitty::Sizes sz;
    CHECK(kitty::layout_sizes(l, groups, heads, &sz, &e) == kitty::OK);
    CHECK(sz.dense_bytes == l.dense_bytes_slice * groups * heads);

    std::vector<uint32_t> dense(sz.dense_bytes / 4, 0u);
    std::vector<uint32_t> sparse(sz.sparse_bytes / 4, 0u);
    std::vector<uint32_t> idx(sz.indices_bytes / 4, 0u);
    std::vector<uint16_t> par(sz.params_bytes / 2, 0u);

    kitty::Planes planes;
    planes.dense = dense.data();
    planes.sparse = sparse.data();
    planes.indices = idx.data();
    planes.params = par.data();
    planes.groups = groups;
    planes.heads = heads;

    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t h = 0; h < heads; ++h) {
            kitty::Slice s;
            CHECK(kitty::slice_planes(l, planes, g, h, &s, &e) == kitty::OK);
            const size_t i = (size_t)g * heads + h;
            CHECK((size_t)(s.dense - dense.data()) == i * l.dense_words_slice);
            CHECK((size_t)(s.sparse - sparse.data()) == i * l.sparse_words_slice);
            CHECK((size_t)(s.indices - idx.data()) == i * l.indices_slice);
            CHECK((size_t)(s.params - par.data()) == i * l.param_fields_slice);
        }
    }

    kitty::Slice bad;
    CHECK(kitty::slice_planes(l, planes, groups, 0, &bad, &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::slice_planes(l, planes, 0, heads, &bad, &e) == kitty::ERR_INVALID_ARG);
}

static void test_layout_rejects() {
    kitty::Layout l;
    kitty::Error e;
    kitty::Params p;

    p.group_tokens = 0;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::ERR_INVALID_ARG);
    p = kitty::Params();
    p.head_dim = 0;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::ERR_INVALID_ARG);
    p = kitty::Params();
    p.boost = p.head_dim + 1;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::ERR_INVALID_ARG);
    p = kitty::Params();
    p.group_tokens = kitty::kMaxGroupTokens + 1;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::ERR_INVALID_ARG);
    p = kitty::Params();
    p.head_dim = kitty::kMaxHeadDim + 1;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::ERR_INVALID_ARG);

    /* K_boost = 0 and K_boost = D are both legal. */
    p = kitty::Params();
    p.boost = 0;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    CHECK(l.sparse_bytes_slice == 0u);
    p.boost = p.head_dim;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    CHECK(l.indices_slice == p.head_dim);
}

static void test_layout_overflow() {
    kitty::Params p;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    kitty::Sizes s;
    CHECK(kitty::layout_sizes(l, 0xffffffffu, 0xffffffffu, &s, &e) ==
          kitty::ERR_OVERFLOW);
    CHECK(kitty::layout_sizes(l, 1, 0, &s, &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::layout_sizes(l, 0, 1, &s, &e) == kitty::OK);
    CHECK(s.dense_bytes == 0u);
}

static void test_group_count() {
    uint32_t n = 0;
    kitty::Error e;
    CHECK(kitty::group_count(1, 128, &n, &e) == kitty::OK && n == 1u);
    CHECK(kitty::group_count(128, 128, &n, &e) == kitty::OK && n == 1u);
    CHECK(kitty::group_count(129, 128, &n, &e) == kitty::OK && n == 2u);
    CHECK(kitty::group_count(131040, 128, &n, &e) == kitty::OK && n == 1024u);
    CHECK(kitty::group_count(0, 128, &n, &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::group_count(1, 0, &n, &e) == kitty::ERR_INVALID_ARG);
}

/* -------------------------------------------------------------------------- */
/* A5 - golden vectors (independent of the encoder)                           */
/* -------------------------------------------------------------------------- */

static void test_golden_full_group() {
    run_golden(golden::full_group_tie());
}

static void test_golden_one_token() {
    run_golden(golden::one_token());
}

static void test_golden_constant_mixed() {
    run_golden(golden::constant_mixed());
}

static void test_golden_stored_params_move_code() {
    const golden::Golden g = golden::fp16_parameter_moves_code();
    run_golden(g);

    /* Independent re-derivation, so this test cannot pass vacuously: the code
     * for the middle token must differ between the stored FP16 parameters and
     * the pre-rounding FP32 ones. */
    float s = 0.0f, z = 0.0f, ss = 0.0f, zs = 0.0f;
    channel_params(g.input.data(), g.n_tokens, 15, &s, &z, &ss, &zs);
    CHECK(ss != s); /* the FP16 store is lossy for this scale */
    CHECK(kitty::f32_to_f16_bits(s) == g.params[0]);
    CHECK(kitty::f32_to_f16_bits(z) == g.params[1]);

    /* Use the vector's token: a substituted golden must test its own parameters. */
    const float x = g.input[1];
    const uint32_t q_stored = expect_code(x, ss, zs, 15);
    const uint32_t q_unrounded = expect_code(x, s, z, 15);
    CHECK(q_stored == 14u);
    CHECK(q_unrounded == 13u);
    CHECK(q_stored != q_unrounded); /* the point of this vector */

    /* And the packed bits follow the stored path. */
    CHECK(((g.dense[0] >> 2) & 3u) == (q_stored & 3u));
    CHECK(((g.sparse[0] >> 2) & 3u) == ((q_stored >> 2) & 3u));
}

/* -------------------------------------------------------------------------- */
/* A2/A3 - encode and decode behaviour                                        */
/* -------------------------------------------------------------------------- */

static void test_roundtrip_cases() {
    /* G, D, K, n, seed - includes G not divisible by 16, K = 0, 1 and D. */
    struct Case {
        uint32_t G, D, K, n, seed;
    };
    const Case cases[] = {
        {128, 128, 32, 128, 1}, {64, 16, 4, 64, 2},  {32, 7, 0, 32, 3},
        {32, 7, 7, 32, 4},      {17, 5, 3, 17, 5},   {16, 3, 1, 16, 6},
        {16, 3, 0, 16, 7},      {5, 9, 2, 5, 8},     {128, 1, 1, 128, 9},
        {1, 4, 1, 1, 10},       {9, 30, 6, 9, 11},   {33, 12, 12, 20, 12},
    };
    for (const Case& c : cases) {
        encode_decode_case(c.G, c.D, c.K, c.n, c.seed);
    }
}

static void test_partial_lengths() {
    /* Every valid length through G, checking packed codes and zero padding. */
    for (uint32_t n = 1; n <= 128; ++n) {
        encode_decode_case(128, 8, 2, n, 1000 + n);
    }
}

static void test_zero_padding_partial_word() {
    kitty::Params p;
    p.group_tokens = 128;
    p.head_dim = 2;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)17 * 2);
    for (uint32_t t = 0; t < 17; ++t) {
        x[(size_t)t * 2 + 0] = (float)t;
        x[(size_t)t * 2 + 1] = (float)(17 - t);
    }
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 1, x.data(), 17, s, &e) == kitty::OK);

    /* Word 1 holds only token 16; every higher word is zero. */
    for (uint32_t c = 0; c < 2; ++c) {
        CHECK(b.dense[(size_t)c * 8 + 1] < (1u << 2));
        for (uint32_t w = 2; w < 8; ++w) CHECK(b.dense[(size_t)c * 8 + w] == 0u);
    }
    CHECK(b.sparse[1] < (1u << 2));
    for (uint32_t w = 2; w < 8; ++w) CHECK(b.sparse[w] == 0u);
}

static void test_ties_at_selection_boundary() {
    kitty::Params p;
    p.group_tokens = 32;
    p.head_dim = 8;
    p.boost = 3;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)32 * 8);
    for (uint32_t t = 0; t < 32; ++t) {
        /* Channel 0 is the clear outlier; channels 1..7 are bit-identical, so
         * they tie and the cut at slot 3 falls inside the tie group. */
        x[(size_t)t * 8 + 0] = (float)(t % 100) - 50.0f;
        const float v = ((float)(t % 7) - 3.0f) * 0.5f;
        for (uint32_t c = 1; c < 8; ++c) x[(size_t)t * 8 + c] = v;
    }
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 32, s, &e) == kitty::OK);

    CHECK(b.indices[0] == 0u);
    CHECK(b.indices[1] == 1u); /* ties resolved by ascending channel */
    CHECK(b.indices[2] == 2u);

    /* All-constant group: all scores are zero, so the ascending prefix wins. */
    kitty::Params p2;
    p2.group_tokens = 8;
    p2.head_dim = 4;
    p2.boost = 2;
    kitty::Layout l2;
    CHECK(kitty::make_layout(p2, &l2, &e) == kitty::OK);
    Buf b2 = make_buf(l2);
    std::vector<float> k(x.size(), 2.5f);
    kitty::Slice s2 = b2.slice();
    CHECK(kitty::encode_group(l2, 0, k.data(), 8, s2, &e) == kitty::OK);
    CHECK(b2.indices[0] == 0u);
    CHECK(b2.indices[1] == 1u);
}

static void test_constants() {
    kitty::Params p;
    p.group_tokens = 16;
    p.head_dim = 5;
    p.boost = 2;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    const float consts[5] = {0.0f, -0.0f, -5.0f, 3.25f, 6.0e-08f};
    std::vector<float> x((size_t)16 * 5);
    for (uint32_t t = 0; t < 16; ++t)
        for (uint32_t c = 0; c < 5; ++c) x[(size_t)t * 5 + c] = consts[c];

    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 16, s, &e) == kitty::OK);

    for (uint32_t c = 0; c < 5; ++c) {
        CHECK(b.params[2u * c] == 0u);
        CHECK(kitty::f16_bits_to_f32(b.params[2u * c + 1u]) ==
              kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(consts[c])));
        for (uint32_t w = 0; w < l.words; ++w) CHECK(b.dense[(size_t)c * l.words + w] == 0u);
    }
    for (uint32_t w = 0; w < l.sparse_words_slice; ++w) CHECK(b.sparse[w] == 0u);

    std::vector<float> got((size_t)16 * 5, 0.0f);
    CHECK(kitty::decode_group(l, s, 16, got.data(), &e) == kitty::OK);
    for (uint32_t t = 0; t < 16; ++t) {
        CHECK(same_bits(got[(size_t)t * 5 + 0], 0.0f));
        CHECK(same_bits(got[(size_t)t * 5 + 1], -0.0f));
        CHECK(same_bits(got[(size_t)t * 5 + 2], -5.0f));
        CHECK(same_bits(got[(size_t)t * 5 + 3], 3.25f));
        CHECK(same_bits(got[(size_t)t * 5 + 4], 5.960464477539063e-08f));
    }
}

static void test_one_channel_outlier() {
    kitty::Params p;
    p.group_tokens = 64;
    p.head_dim = 16;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)64 * 16);
    for (uint32_t t = 0; t < 64; ++t) {
        for (uint32_t c = 0; c < 16; ++c) x[(size_t)t * 16 + c] = pattern(9, t, c) * 0.1f;
        x[(size_t)t * 16 + 5] = (float)t * 0.5f - 16.0f; /* channel 5 spans 32 */
    }
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 64, s, &e) == kitty::OK);
    CHECK(b.indices[0] == 5u);
}

static void test_constant_out_of_fp16_range() {
    const float values[2] = {1.0e5f, -1.0e5f};
    for (float v : values) {
        kitty::Params p;
        p.group_tokens = 4;
        p.head_dim = 1;
        p.boost = 1;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        Buf b = make_buf(l);
        std::vector<float> x(4, v);
        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 0, x.data(), 4, s, &e) ==
              kitty::ERR_NONFINITE_PARAM);
        CHECK(e.channel == 0);
    }
}

static void test_scale_underflow() {
    kitty::Params p;
    p.group_tokens = 8;
    p.head_dim = 1;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf b = make_buf(l);
    std::vector<float> x = {0.0f, 1.0e-8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) == kitty::ERR_ZERO_SCALE);
    CHECK(e.channel == 0);

    /* Same failure for a channel that stays unpromoted (L = 3). */
    p.boost = 0;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf b2 = make_buf(l);
    kitty::Slice s2 = b2.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 8, s2, &e) == kitty::ERR_ZERO_SCALE);
}

static void test_scale_overflow() {
    kitty::Params p;
    p.group_tokens = 2;
    p.head_dim = 1;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf b = make_buf(l);
    std::vector<float> x = {-3.0e38f, 3.0e38f};
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 2, s, &e) ==
          kitty::ERR_NONFINITE_PARAM);
    CHECK(e.channel == 0);
}

static void test_zero_point_overflow() {
    kitty::Params p;
    p.group_tokens = 2;
    p.head_dim = 1;
    p.boost = 0;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf b = make_buf(l);
    std::vector<float> x = {65000.0f, 65001.0f};
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 2, s, &e) ==
          kitty::ERR_NONFINITE_PARAM);
    CHECK(e.channel == 0);
}

static void test_nonfinite_input_no_publish() {
    struct Bad {
        float v;
        uint32_t t, c;
    };
    const Bad bads[3] = {
        {NAN, 3, 5},
        {INFINITY, 0, 0},
        {-INFINITY, 15, 7},
    };
    for (const Bad& bad : bads) {
        kitty::Params p;
        p.group_tokens = 32;
        p.head_dim = 8;
        p.boost = 2;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

        Buf b = make_buf(l);
        for (auto& w : b.dense) w = 0xA5A5A5A5u;
        for (auto& w : b.sparse) w = 0xA5A5A5A5u;
        for (auto& w : b.indices) w = 0xA5A5A5A5u;
        for (auto& w : b.params) w = 0xA5A5u;

        std::vector<float> x((size_t)32 * 8);
        for (uint32_t t = 0; t < 32; ++t)
            for (uint32_t c = 0; c < 8; ++c) x[(size_t)t * 8 + c] = pattern(4, t, c);
        x[(size_t)bad.t * 8 + bad.c] = bad.v;

        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 7, x.data(), 32, s, &e) ==
              kitty::ERR_NONFINITE_INPUT);
        CHECK(e.group == 7);
        CHECK(e.channel == (int32_t)bad.c);

        /* Nothing published: the sentinel is untouched in every plane. */
        for (uint32_t w : b.dense) CHECK(w == 0xA5A5A5A5u);
        for (uint32_t w : b.sparse) CHECK(w == 0xA5A5A5A5u);
        for (uint32_t w : b.indices) CHECK(w == 0xA5A5A5A5u);
        for (uint16_t w : b.params) CHECK(w == 0xA5A5u);
    }
}

static void test_decode_bad_indices() {
    kitty::Params p;
    p.group_tokens = 8;
    p.head_dim = 4;
    p.boost = 2;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf b = make_buf(l);
    std::vector<float> x((size_t)8 * 4);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float)i;
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) == kitty::OK);

    std::vector<float> got(x.size());
    b.indices[0] = 4u; /* out of range */
    CHECK(kitty::decode_group(l, s, 8, got.data(), &e) == kitty::ERR_BAD_INDEX);
    CHECK(e.slot == 0);

    b.indices[0] = b.indices[1]; /* duplicate of indices[1] */
    CHECK(kitty::decode_group(l, s, 8, got.data(), &e) == kitty::ERR_BAD_INDEX);

    CHECK(kitty::decode_group(l, s, 0, got.data(), &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::decode_group(l, s, 9, got.data(), &e) == kitty::ERR_INVALID_ARG);
}

static void test_determinism() {
    kitty::Params p;
    p.group_tokens = 128;
    p.head_dim = 16;
    p.boost = 4;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    std::vector<float> x((size_t)128 * 16);
    for (uint32_t t = 0; t < 128; ++t)
        for (uint32_t c = 0; c < 16; ++c) x[(size_t)t * 16 + c] = pattern(77, t, c);

    Buf a = make_buf(l);
    Buf b = make_buf(l);
    for (auto& w : b.dense) w = 0x5A5A5A5Au;
    for (auto& w : b.sparse) w = 0x5A5A5A5Au;
    for (auto& w : b.indices) w = 0x5A5A5A5Au;
    for (auto& w : b.params) w = 0x5A5Au;

    kitty::Slice sa = a.slice();
    kitty::Slice sb = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 128, sa, &e) == kitty::OK);
    CHECK(kitty::encode_group(l, 0, x.data(), 128, sb, &e) == kitty::OK);
    CHECK(a.dense == b.dense);
    CHECK(a.sparse == b.sparse);
    CHECK(a.indices == b.indices);
    CHECK(a.params == b.params);

    std::vector<float> d1((size_t)128 * 16), d2((size_t)128 * 16);
    CHECK(kitty::decode_group(l, sa, 128, d1.data(), &e) == kitty::OK);
    CHECK(kitty::decode_group(l, sb, 128, d2.data(), &e) == kitty::OK);
    CHECK(std::memcmp(d1.data(), d2.data(), d1.size() * sizeof(float)) == 0);
}

/* -------------------------------------------------------------------------- */
/* A1 - checked element addressing (D3)                                       */
/* -------------------------------------------------------------------------- */

static void test_element_offsets() {
    kitty::Params p;
    p.group_tokens = 17; /* not a multiple of 16 */
    p.head_dim = 4;
    p.boost = 2;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    const uint32_t groups = 3, heads = 2;
    kitty::Sizes sz;
    CHECK(kitty::layout_sizes(l, groups, heads, &sz, &e) == kitty::OK);
    CHECK(sz.total_bytes == sz.dense_bytes + sz.sparse_bytes + sz.indices_bytes +
                                sz.params_bytes);

    std::vector<uint32_t> dense(sz.dense_bytes / 4), sparse(sz.sparse_bytes / 4),
        idx(sz.indices_bytes / 4);
    std::vector<uint16_t> par(sz.params_bytes / 2);
    kitty::Planes planes;
    planes.dense = dense.data();
    planes.sparse = sparse.data();
    planes.indices = idx.data();
    planes.params = par.data();
    planes.groups = groups;
    planes.heads = heads;

    /* Every offset must agree with the pointer the slice API hands out, for
     * every plane, group, head, channel/slot and word/field. */
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t h = 0; h < heads; ++h) {
            kitty::Slice sl;
            CHECK(kitty::slice_planes(l, planes, g, h, &sl, &e) == kitty::OK);
            for (uint32_t c = 0; c < p.head_dim; ++c) {
                for (uint32_t w = 0; w < l.words; ++w) {
                    size_t off = 0;
                    CHECK(kitty::dense_byte_offset(l, planes, g, h, c, w, &off, &e) ==
                          kitty::OK);
                    CHECK(off == (size_t)((const uint8_t*)&sl.dense[(size_t)c * l.words + w] -
                                          (const uint8_t*)planes.dense));
                }
                for (uint32_t f = 0; f < 2; ++f) {
                    size_t off = 0;
                    CHECK(kitty::param_byte_offset(l, planes, g, h, c, f, &off, &e) ==
                          kitty::OK);
                    CHECK(off == (size_t)((const uint8_t*)&sl.params[(size_t)c * 2 + f] -
                                          (const uint8_t*)planes.params));
                }
            }
            for (uint32_t k = 0; k < p.boost; ++k) {
                size_t off = 0;
                CHECK(kitty::index_byte_offset(l, planes, g, h, k, &off, &e) == kitty::OK);
                CHECK(off == (size_t)((const uint8_t*)&sl.indices[k] -
                                      (const uint8_t*)planes.indices));
                for (uint32_t w = 0; w < l.words; ++w) {
                    CHECK(kitty::sparse_byte_offset(l, planes, g, h, k, w, &off, &e) ==
                          kitty::OK);
                    CHECK(off == (size_t)((const uint8_t*)&sl.sparse[(size_t)k * l.words + w] -
                                          (const uint8_t*)planes.sparse));
                }
            }
        }
    }

    /* The last element of each plane ends exactly at that plane's size. */
    size_t off = 0;
    CHECK(kitty::dense_byte_offset(l, planes, groups - 1, heads - 1, p.head_dim - 1,
                                   l.words - 1, &off, &e) == kitty::OK);
    CHECK(off + 4 == sz.dense_bytes);
    CHECK(kitty::param_byte_offset(l, planes, groups - 1, heads - 1, p.head_dim - 1, 1,
                                   &off, &e) == kitty::OK);
    CHECK(off + 2 == sz.params_bytes);
    CHECK(kitty::index_byte_offset(l, planes, groups - 1, heads - 1, p.boost - 1, &off,
                                   &e) == kitty::OK);
    CHECK(off + 4 == sz.indices_bytes);

    /* Out-of-range addressing is rejected, never wrapped. */
    CHECK(kitty::dense_byte_offset(l, planes, 0, 0, p.head_dim, 0, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::dense_byte_offset(l, planes, 0, 0, 0, l.words, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::dense_byte_offset(l, planes, groups, 0, 0, 0, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::dense_byte_offset(l, planes, 0, heads, 0, 0, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::sparse_byte_offset(l, planes, 0, 0, p.boost, 0, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::index_byte_offset(l, planes, 0, 0, p.boost, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::param_byte_offset(l, planes, 0, 0, 0, 2, &off, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::dense_byte_offset(l, planes, 0, 0, 0, 0, nullptr, &e) ==
          kitty::ERR_INVALID_ARG);

    /* Offset arithmetic is overflow-checked too, not just plane sizes. A plane
     * with maximal extents makes slice * bytes-per-slice wrap a 64-bit size_t. */
    {
        kitty::Planes huge;
        huge.groups = 0xffffffffu;
        huge.heads = 0xffffffffu;
        size_t off = 0;
        CHECK(kitty::dense_byte_offset(l, huge, 0xfffffffeu, 0xfffffffeu, 0, 0, &off,
                                       &e) == kitty::ERR_OVERFLOW);
        CHECK(kitty::param_byte_offset(l, huge, 0xfffffffeu, 0xfffffffeu, 0, 0, &off,
                                        &e) == kitty::ERR_OVERFLOW);
        uint32_t dummy = 0;
        uint16_t param = 0;
        huge.dense = &dummy;
        huge.sparse = &dummy;
        huge.indices = &dummy;
        huge.params = &param;
        kitty::Slice sl;
        CHECK(kitty::slice_planes(l, huge, 0xfffffffeu, 0xfffffffeu, &sl, &e) ==
              kitty::ERR_OVERFLOW);
        if (sizeof(size_t) == 4) {
            CHECK(kitty::slice_planes(l, huge, 2, 0, &sl, &e) ==
                  kitty::ERR_OVERFLOW);
        }
        /* The slice number fits size_t, but its dense byte offset does not. */
        huge.heads = sizeof(size_t) == 4 ? 1u : 0x10000000u;
        const uint32_t byte_overflow_group =
            sizeof(size_t) == 4 ? 0x10000000u : 0x80000000u;
        CHECK(kitty::slice_planes(l, huge, byte_overflow_group, 0, &sl, &e) ==
              kitty::ERR_OVERFLOW);
    }

    /* K_boost == 0: no slots exist, so no slot offset is valid. */
    p.boost = 0;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    CHECK(kitty::layout_sizes(l, 4, 4, &sz, &e) == kitty::OK);
    CHECK(sz.sparse_bytes == 0u && sz.indices_bytes == 0u);
    CHECK(kitty::sparse_byte_offset(l, planes, 0, 0, 0, 0, &off, &e) ==
          kitty::ERR_INVALID_ARG);
}

/* -------------------------------------------------------------------------- */
/* A2/A3 - runtime FP environment guard (D2)                                  */
/* -------------------------------------------------------------------------- */

static void test_fp_env_guard() {
    kitty::Params p;
    p.group_tokens = 8;
    p.head_dim = 4;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    std::vector<float> x((size_t)8 * 4);
    for (uint32_t t = 0; t < 8; ++t)
        for (uint32_t c = 0; c < 4; ++c) x[(size_t)t * 4 + c] = pattern(21, t, c);
    std::vector<float> out((size_t)8 * 4, 0.0f);

    const int saved = std::fegetround();
    CHECK(saved == FE_TONEAREST); /* the harness runs in the default mode */
    CHECK(kitty::f32_to_f16_bits(0.1f) == 0x2E66u); /* sanity: default mode */

    int exercised = 0;
    const int modes[3] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    const char* names[3] = {"FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
    for (int i = 0; i < 3; ++i) {
        const int m = modes[i];
        if (std::fesetround(m) != 0 || std::fegetround() != m) {
            std::printf("       %s: unavailable\n", names[i]);
            CHECK(std::fesetround(saved) == 0);
            continue;
        }
        std::printf("       %s: exercised\n", names[i]);
        ++exercised;

        Buf b = make_buf(l);
        for (auto& w : b.dense) w = 0xA5A5A5A5u;
        for (auto& w : b.sparse) w = 0xA5A5A5A5u;
        for (auto& w : b.indices) w = 0xA5A5A5A5u;
        for (auto& w : b.params) w = 0xA5A5u;
        kitty::Slice s = b.slice();

        CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) ==
              kitty::ERR_UNSUPPORTED_FPENV);
        CHECK(e.code == kitty::ERR_UNSUPPORTED_FPENV);
        CHECK(std::fegetround() == m); /* caller's mode left untouched */
        for (uint32_t w : b.dense) CHECK(w == 0xA5A5A5A5u);
        for (uint16_t w : b.params) CHECK(w == 0xA5A5u);

        CHECK(kitty::decode_group(l, s, 8, out.data(), &e) ==
              kitty::ERR_UNSUPPORTED_FPENV);
        CHECK(e.code == kitty::ERR_UNSUPPORTED_FPENV);
        CHECK(std::fegetround() == m);

        /* Round-to-nearest restores normal operation. */
        std::fesetround(FE_TONEAREST);
        CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) == kitty::OK);
        CHECK(kitty::decode_group(l, s, 8, out.data(), &e) == kitty::OK);
    }
    CHECK(exercised > 0);
    std::fesetround(saved);
    if (exercised == 0) std::printf("       note: platform accepted no non-RNE mode\n");
}

/* -------------------------------------------------------------------------- */
/* A2/A3 - subnormal inputs (D2: documented no-FTZ contract)                  */
/* -------------------------------------------------------------------------- */

static void test_subnormal_inputs() {
    /* These cases assume denormals are not flushed to zero; FTZ/DAZ is out of
     * contract per kitty_format.h. */
    const float tiny = 1.0e-40f; /* binary32 subnormal */
    CHECK(tiny > 0.0f);
    CHECK(tiny < 1.17549435e-38f); /* FLT_MIN */

    /* (a) A constant subnormal channel is not representable in FP16, so the
     * stored constant is +0 and that is what decodes. */
    {
        kitty::Params p;
        p.group_tokens = 4;
        p.head_dim = 1;
        p.boost = 1;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        Buf b = make_buf(l);
        std::vector<float> x(4, tiny);
        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 0, x.data(), 4, s, &e) == kitty::OK);
        CHECK(b.params[0] == 0u); /* scale */
        CHECK(b.params[1] == 0u); /* constant underflowed to +0 */
        std::vector<float> got(4, 1.0f);
        CHECK(kitty::decode_group(l, s, 4, got.data(), &e) == kitty::OK);
        for (float v : got) CHECK(same_bits(v, 0.0f));
    }

    /* (b) A subnormal range makes the stored scale underflow to zero, which is
     * refused instead of publishing a zero scale. */
    {
        kitty::Params p;
        p.group_tokens = 4;
        p.head_dim = 1;
        p.boost = 1;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        Buf b = make_buf(l);
        std::vector<float> x = {0.0f, tiny, 0.0f, 0.0f};
        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 0, x.data(), 4, s, &e) == kitty::ERR_ZERO_SCALE);
        CHECK(e.channel == 0);
    }
}

/* -------------------------------------------------------------------------- */
/* A2/A3 - behaviour of 1- and 2-token groups (D5)                            */
/* -------------------------------------------------------------------------- */

static void test_one_and_two_token_groups() {
    /* One valid token: every channel is constant (min == max), so every score is
     * exactly 0, the ranking is the ascending channel prefix, and the decoded
     * value is the FP16 rounding of that token. */
    {
        kitty::Params p;
        p.group_tokens = 8;
        p.head_dim = 4;
        p.boost = 2;
        p.boost_selection = kitty::BoostSelection::ReconstructionError;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        Buf b = make_buf(l);
        const float tok[4] = {1.1f, -2.3f, 0.0f, 7.0f};
        std::vector<float> x(tok, tok + 4);
        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 0, x.data(), 1, s, &e) == kitty::OK);
        CHECK(b.indices[0] == 0u);
        CHECK(b.indices[1] == 1u);
        std::vector<float> got(4);
        CHECK(kitty::decode_group(l, s, 1, got.data(), &e) == kitty::OK);
        for (uint32_t c = 0; c < 4; ++c) {
            CHECK(b.params[2u * c] == 0u); /* constant: scale 0 */
            CHECK(same_bits(got[c],
                            kitty::f16_bits_to_f32(kitty::f32_to_f16_bits(tok[c]))));
        }
    }

    /* Two valid tokens: the scores are NOT generally zero once the parameters
     * are FP16-rounded. With the unrounded parameters both endpoints land
     * exactly on codes 0 and 3 (score 0, a tie, ascending index); with the
     * stored parameters the residual endpoint error is positive and the wider
     * channel scores worse, so it takes slot 0 - the order inverts. */
    {
        const float ch0[2] = {-1.0f, 1.0f};
        const float ch1[2] = {-2.0f, 2.0f};
        float s0, z0, ss0, zs0, s1, z1, ss1, zs1;
        channel_params(ch0, 2, 3, &s0, &z0, &ss0, &zs0);
        channel_params(ch1, 2, 3, &s1, &z1, &ss1, &zs1);

        CHECK(score_2bit(ch0, 2, s0, z0) == 0.0);
        CHECK(score_2bit(ch1, 2, s1, z1) == 0.0);
        const double st0 = score_2bit(ch0, 2, ss0, zs0);
        const double st1 = score_2bit(ch1, 2, ss1, zs1);
        CHECK(st0 > 0.0);
        CHECK(st1 > st0);

        kitty::Params p;
        p.group_tokens = 8;
        p.head_dim = 2;
        p.boost = 1;
        p.boost_selection = kitty::BoostSelection::ReconstructionError;
        kitty::Layout l;
        kitty::Error e;
        CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
        Buf b = make_buf(l);
        std::vector<float> x = {ch0[0], ch1[0], ch0[1], ch1[1]};
        kitty::Slice s = b.slice();
        CHECK(kitty::encode_group(l, 0, x.data(), 2, s, &e) == kitty::OK);
        CHECK(b.indices[0] == 1u); /* NOT the ascending index */
    }
}

/* -------------------------------------------------------------------------- */
/* A2/A5 - ranking follows the stored parameters (D6)                         */
/* -------------------------------------------------------------------------- */

static void test_ranking_follows_stored_params() {
    /* Two channels whose stored-FP16 scores order the opposite way to their
     * unrounded-FP32 scores. Both contain 2.25, which sits on a code boundary:
     * under channel A's stored scale it encodes as 1 instead of 2, and under
     * channel B's it encodes as 2 instead of 1. The residual errors move by
     * ~1e-3 in opposite directions, so the K_boost = 1 promotion inverts:
     * unrounded scores would promote channel B (index 1), stored scores promote
     * channel A (index 0). Slot 0 is the channel with the *largest* error. */
    const float a[8] = {0.5f, 3.5f, 4.0f, 2.25f, 2.5f, 3.625f, 3.5f, 2.875f};
    const float b[8] = {1.5f, 3.875f, 2.5f, 2.25f, 2.375f, 1.125f, 3.375f, 0.625f};

    float sa, za, ssa, zsa, sb, zb, ssb, zsb;
    channel_params(a, 8, 3, &sa, &za, &ssa, &zsa);
    channel_params(b, 8, 3, &sb, &zb, &ssb, &zsb);

    /* The code of 2.25 really does flip under both stored parameter sets. */
    CHECK(expect_code(2.25f, ssa, zsa, 3) != expect_code(2.25f, sa, za, 3));
    CHECK(expect_code(2.25f, ssb, zsb, 3) != expect_code(2.25f, sb, zb, 3));

    const double ua = score_2bit(a, 8, sa, za);
    const double ub = score_2bit(b, 8, sb, zb);
    const double ta = score_2bit(a, 8, ssa, zsa);
    const double tb = score_2bit(b, 8, ssb, zsb);
    CHECK(ua < ub); /* unrounded: A has the smaller error, so B would get slot 0 */
    CHECK(tb < ta); /* stored:    B has the smaller error, so A gets slot 0 */

    kitty::Params p;
    p.group_tokens = 8;
    p.head_dim = 2;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);
    Buf buf = make_buf(l);
    std::vector<float> x(16);
    for (uint32_t t = 0; t < 8; ++t) {
        x[(size_t)t * 2 + 0] = a[t];
        x[(size_t)t * 2 + 1] = b[t];
    }
    kitty::Slice s = buf.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) == kitty::OK);
    CHECK(buf.indices[0] == 0u); /* the stored-parameter winner: A, index 0 */
}

/* -------------------------------------------------------------------------- */
/* A2/A3 - bounds and no-partial-write guarantees                             */
/* -------------------------------------------------------------------------- */

static void test_encode_bounds() {
    kitty::Params p;
    p.group_tokens = 16;
    p.head_dim = 4;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)16 * 4);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float)(i % 7);
    kitty::Slice s = b.slice();

    /* Zero tokens and more than G tokens are both rejected before any write. */
    for (auto& w : b.dense) w = 0xA5A5A5A5u;
    for (auto& w : b.params) w = 0xA5A5u;
    for (auto& w : b.indices) w = 0xA5A5A5A5u;
    CHECK(kitty::encode_group(l, 3, x.data(), 0, s, &e) == kitty::ERR_INVALID_ARG);
    CHECK(e.group == 3);
    CHECK(kitty::encode_group(l, 3, x.data(), p.group_tokens + 1, s, &e) ==
          kitty::ERR_INVALID_ARG);
    CHECK(kitty::encode_group(l, 3, nullptr, 4, s, &e) == kitty::ERR_INVALID_ARG);
    for (uint32_t w : b.dense) CHECK(w == 0xA5A5A5A5u);
    for (uint16_t w : b.params) CHECK(w == 0xA5A5u);

    /* The valid boundary lengths still work. */
    CHECK(kitty::encode_group(l, 3, x.data(), 1, s, &e) == kitty::OK);
    CHECK(kitty::encode_group(l, 3, x.data(), p.group_tokens, s, &e) == kitty::OK);
}

static void test_decode_no_partial_write() {
    /* D4: a bad parameter in a late channel must not leave earlier channels
     * written. Corrupt the *last* channel so a write-as-you-validate decoder
     * would have published channels 0..D-2 first. */
    kitty::Params p;
    p.group_tokens = 8;
    p.head_dim = 4;
    p.boost = 1;
    kitty::Layout l;
    kitty::Error e;
    CHECK(kitty::make_layout(p, &l, &e) == kitty::OK);

    Buf b = make_buf(l);
    std::vector<float> x((size_t)8 * 4);
    for (uint32_t t = 0; t < 8; ++t)
        for (uint32_t c = 0; c < 4; ++c) x[(size_t)t * 4 + c] = pattern(31, t, c);
    kitty::Slice s = b.slice();
    CHECK(kitty::encode_group(l, 0, x.data(), 8, s, &e) == kitty::OK);

    const uint16_t good_s = b.params[2u * 3u];
    const uint16_t good_z = b.params[2u * 3u + 1u];
    const float sentinel = -1234.5f;

    /* (a) non-finite scale in the last channel */
    b.params[2u * 3u] = 0x7C00u; /* +Inf */
    std::vector<float> out((size_t)8 * 4, sentinel);
    CHECK(kitty::decode_group(l, s, 8, out.data(), &e) == kitty::ERR_NONFINITE_PARAM);
    CHECK(e.channel == 3);
    for (float v : out) CHECK(same_bits(v, sentinel));

    /* (b) non-finite zero point in the last channel */
    b.params[2u * 3u] = good_s;
    b.params[2u * 3u + 1u] = 0xFC00u; /* -Inf */
    out.assign(out.size(), sentinel);
    CHECK(kitty::decode_group(l, s, 8, out.data(), &e) == kitty::ERR_NONFINITE_PARAM);
    CHECK(e.channel == 3);
    for (float v : out) CHECK(same_bits(v, sentinel));

    /* Restoring the parameter makes the same call succeed. */
    b.params[2u * 3u + 1u] = good_z;
    CHECK(kitty::decode_group(l, s, 8, out.data(), &e) == kitty::OK);
    for (float v : out) CHECK(!same_bits(v, sentinel));
}

/* -------------------------------------------------------------------------- */
/* A4 - reference causal attention over reconstructed KV                      */
/* -------------------------------------------------------------------------- */

static double g_max_abs_diff = 0.0;

/* A planewise [group][head] allocation, encoded one slice at a time. */
struct AttnBuf {
    kitty::Layout l;
    std::vector<uint32_t> dense, sparse, indices;
    std::vector<uint16_t> params;
    uint32_t groups = 0, heads = 0;

    bool init(uint32_t G, uint32_t D, uint32_t K, uint32_t n_groups,
              uint32_t n_heads) {
        kitty::Params p;
        p.group_tokens = G;
        p.head_dim = D;
        p.boost = K;
        kitty::Error e;
        if (kitty::make_layout(p, &l, &e) != kitty::OK) return false;
        groups = n_groups;
        heads = n_heads;
        dense.assign(l.dense_words_slice * groups * heads, 0u);
        sparse.assign(l.sparse_words_slice * groups * heads, 0u);
        indices.assign(l.indices_slice * groups * heads, 0u);
        params.assign(l.param_fields_slice * groups * heads, 0u);
        return true;
    }

    kitty::Planes planes() {
        kitty::Planes p;
        p.dense = dense.data();
        p.sparse = sparse.empty() ? nullptr : sparse.data();
        p.indices = indices.empty() ? nullptr : indices.data();
        p.params = params.data();
        p.groups = groups;
        p.heads = heads;
        return p;
    }
};

static std::vector<float> token_values(uint32_t seed, uint32_t base_t, uint32_t n,
                                       uint32_t D) {
    std::vector<float> x((size_t)n * D);
    for (uint32_t t = 0; t < n; ++t)
        for (uint32_t c = 0; c < D; ++c)
            x[(size_t)t * D + c] = pattern(seed, base_t + t, c);
    return x;
}

static void encode_group_into(AttnBuf& b, uint32_t g, uint32_t h, uint32_t n,
                              const std::vector<float>& x) {
    kitty::Slice s;
    kitty::Error e;
    CHECK(kitty::slice_planes(b.l, b.planes(), g, h, &s, &e) == kitty::OK);
    CHECK(kitty::encode_group(b.l, (int32_t)g, x.data(), n, s, &e) == kitty::OK);
}

static std::vector<float> decode_valid(AttnBuf& b, uint32_t g, uint32_t h,
                                       uint32_t n) {
    kitty::Slice s;
    kitty::Error e;
    CHECK(kitty::slice_planes(b.l, b.planes(), g, h, &s, &e) == kitty::OK);
    std::vector<float> out((size_t)n * b.l.p.head_dim);
    CHECK(kitty::decode_group(b.l, s, n, out.data(), &e) == kitty::OK);
    return out;
}

/* Naive FP64 oracle over the *same reconstructed* KV: full KV materialised,
 * full O(n^2) softmax per query, no blocking, no online update, and no code
 * shared with ref_attention other than the decoder. */
static std::vector<double> fp64_attention(AttnBuf& kb, AttnBuf& vb,
                                          uint32_t n_heads_q, double scale,
                                          uint32_t n_tokens,
                                          const std::vector<float>& q) {
    const uint32_t G = kb.l.p.group_tokens;
    const uint32_t D = kb.l.p.head_dim;
    const uint32_t HK = kb.heads;

    std::vector<double> k((size_t)HK * n_tokens * D, 0.0);
    std::vector<double> v((size_t)HK * n_tokens * D, 0.0);
    for (uint32_t h = 0; h < HK; ++h) {
        for (uint32_t g = 0; g * G < n_tokens; ++g) {
            const uint32_t base = g * G;
            const uint32_t valid =
                (n_tokens - base < G) ? n_tokens - base : G;
            const std::vector<float> kd = decode_valid(kb, g, h, valid);
            const std::vector<float> vd = decode_valid(vb, g, h, valid);
            for (uint32_t t = 0; t < valid; ++t) {
                for (uint32_t c = 0; c < D; ++c) {
                    const size_t i = ((size_t)h * n_tokens + base + t) * D + c;
                    k[i] = (double)kd[(size_t)t * D + c];
                    v[i] = (double)vd[(size_t)t * D + c];
                }
            }
        }
    }

    std::vector<double> out((size_t)n_tokens * n_heads_q * D, 0.0);
    for (uint32_t p = 0; p < n_tokens; ++p) {
        for (uint32_t hq = 0; hq < n_heads_q; ++hq) {
            const uint32_t hk = (uint32_t)((uint64_t)hq * HK / n_heads_q);
            const float* qrow = q.data() + ((size_t)p * n_heads_q + hq) * D;
            const double* kbase = k.data() + (size_t)hk * n_tokens * D;
            const double* vbase = v.data() + (size_t)hk * n_tokens * D;

            double mx = -INFINITY;
            std::vector<double> s((size_t)p + 1, 0.0);
            for (uint32_t j = 0; j <= p; ++j) {
                double dot = 0.0;
                for (uint32_t c = 0; c < D; ++c)
                    dot += (double)qrow[c] * kbase[(size_t)j * D + c];
                s[j] = dot * scale;
                if (s[j] > mx) mx = s[j];
            }

            std::vector<double> acc(D, 0.0);
            double denom = 0.0;
            for (uint32_t j = 0; j <= p; ++j) {
                const double e = std::exp(s[j] - mx);
                denom += e;
                for (uint32_t c = 0; c < D; ++c)
                    acc[c] += e * vbase[(size_t)j * D + c];
            }
            for (uint32_t c = 0; c < D; ++c)
                out[((size_t)p * n_heads_q + hq) * D + c] = acc[c] / denom;
        }
    }
    return out;
}

struct AttnCase {
    const char* what;
    uint32_t G, D, K, groups, heads_kv, heads_q, n_tokens, seed;
    float scale;
};

static void make_attn_case_bufs(const AttnCase& c, AttnBuf* kb, AttnBuf* vb) {
    CHECK(kb->init(c.G, c.D, c.K, c.groups, c.heads_kv));
    CHECK(vb->init(c.G, c.D, c.K, c.groups, c.heads_kv));
    for (uint32_t g = 0; g < c.groups; ++g) {
        const uint32_t base = g * c.G;
        if (base >= c.n_tokens) continue;
        const uint32_t valid =
            (c.n_tokens - base < c.G) ? c.n_tokens - base : c.G;
        for (uint32_t h = 0; h < c.heads_kv; ++h) {
            encode_group_into(*kb, g, h, valid,
                              token_values(c.seed + 13 * h, base, valid, c.D));
            encode_group_into(*vb, g, h, valid,
                              token_values(c.seed + 500 + 13 * h, base, valid,
                                           c.D));
        }
    }
}

static double run_attn_case(const AttnCase& c) {
    AttnBuf kb, vb;
    make_attn_case_bufs(c, &kb, &vb);

    std::vector<float> q((size_t)c.n_tokens * c.heads_q * c.D);
    for (uint32_t p = 0; p < c.n_tokens; ++p)
        for (uint32_t hq = 0; hq < c.heads_q; ++hq)
            for (uint32_t d = 0; d < c.D; ++d)
                q[((size_t)p * c.heads_q + hq) * c.D + d] =
                    pattern(c.seed + 900, p, hq * c.D + d);
    std::vector<float> out(q.size(), 0.0f);

    kitty::Error e;
    CHECK(kitty::ref_attention(kb.l, c.heads_q, c.scale, kb.planes(),
                               vb.planes(), c.n_tokens, q.data(), out.data(),
                               &e) == kitty::OK);

    const std::vector<double> ref =
        fp64_attention(kb, vb, c.heads_q, (double)c.scale, c.n_tokens, q);
    double maxd = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double d = std::fabs((double)out[i] - ref[i]);
        if (d > maxd) maxd = d;
    }
    CHECK(maxd <= 1e-5);
    if (maxd > g_max_abs_diff) g_max_abs_diff = maxd;
    std::printf("       A4 %-46s max abs diff %.3g\n", c.what, maxd);
    return maxd;
}

static void test_attn_gqa_mapping() {
    const AttnCase cases[] = {
        {"n_heads_q == n_heads_kv (2 = 2)", 4, 4, 1, 2, 2, 2, 6, 11, 0.125f},
        {"6:1 (2 KV heads, 12 query heads)", 4, 4, 2, 2, 2, 12, 5, 27, 0.125f},
        {"6:1 over three groups (1 KV, 6 query)", 5, 8, 2, 3, 1, 6, 12, 31,
         0.125f},
    };
    for (const AttnCase& c : cases) run_attn_case(c);
}

static void test_attn_sequence_shapes() {
    const AttnCase cases[] = {
        {"single token", 4, 4, 1, 1, 2, 2, 1, 41, 0.125f},
        {"shorter than one group (3 of 8)", 8, 4, 1, 1, 1, 1, 3, 43, 0.125f},
        {"two groups, boundary mid-sequence (7 of 5)", 5, 4, 2, 2, 1, 2, 7, 47,
         0.125f},
        {"causal boundary inside the second group (6 of 4)", 4, 4, 1, 2, 1, 1,
         6, 53, 0.125f},
        {"causal boundary inside the third group (9 of 4)", 4, 4, 1, 3, 1, 1, 9,
         59, 0.125f},
    };
    for (const AttnCase& c : cases) run_attn_case(c);
}

static void test_attn_every_partial_length() {
    /* Exactly one full group, then every valid count 1..G in the second. */
    const uint32_t G = 5;
    for (uint32_t valid = 1; valid <= G; ++valid) {
        AttnCase c{"partial final group", G, 4, 2, 2, 1, 3, G + valid, 61 + valid,
                   0.125f};
        run_attn_case(c);
    }
}

static void test_attn_rejects_bad_geometry() {
    const uint32_t G = 4, D = 4, K = 1, groups = 2, HK = 2;
    AttnBuf kb, vb;
    CHECK(kb.init(G, D, K, groups, HK));
    CHECK(vb.init(G, D, K, groups, HK));
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t h = 0; h < HK; ++h) {
            encode_group_into(kb, g, h, G, token_values(70 + h, g * G, G, D));
            encode_group_into(vb, g, h, G, token_values(170 + h, g * G, G, D));
        }
    }

    std::vector<float> q((size_t)6 * 12 * D, 0.5f);
    std::vector<float> out(q.size(), -1234.5f);
    kitty::Error e;

    /* n_heads_q not a multiple of n_heads_kv: 7 % 2 != 0. */
    CHECK(kitty::ref_attention(kb.l, 7, 0.125f, kb.planes(), vb.planes(), 6,
                               q.data(), out.data(), &e) == kitty::ERR_GQA_RATIO);
    CHECK(e.code == kitty::ERR_GQA_RATIO);
    for (float v : out) CHECK(same_bits(v, -1234.5f));

    /* Fewer query heads than KV heads is also not a multiple: 2 % 4 != 0. */
    kitty::Planes k4 = kb.planes();
    kitty::Planes v4 = vb.planes();
    k4.heads = 4;
    v4.heads = 4;
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, k4, v4, 6, q.data(),
                               out.data(), &e) == kitty::ERR_GQA_RATIO);

    /* n_heads_q == 0 is invalid rather than a division by zero. */
    CHECK(kitty::ref_attention(kb.l, 0, 0.125f, kb.planes(), vb.planes(), 6,
                               q.data(), out.data(), &e) == kitty::ERR_INVALID_ARG);

    /* Token counts outside [ (groups-1)*G+1, groups*G ]. */
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, kb.planes(), vb.planes(), 0,
                               q.data(), out.data(), &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, kb.planes(), vb.planes(), 4,
                               q.data(), out.data(), &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, kb.planes(), vb.planes(), 9,
                               q.data(), out.data(), &e) == kitty::ERR_INVALID_ARG);

    /* Mismatched K/V extents and null pointers. */
    kitty::Planes bad = vb.planes();
    bad.heads = 3;
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, kb.planes(), bad, 6, q.data(),
                               out.data(), &e) == kitty::ERR_INVALID_ARG);
    CHECK(kitty::ref_attention(kb.l, 2, 0.125f, kb.planes(), vb.planes(), 6,
                               nullptr, out.data(), &e) == kitty::ERR_INVALID_ARG);

    /* Non-finite scale. */
    CHECK(kitty::ref_attention(kb.l, 2, INFINITY, kb.planes(), vb.planes(), 6,
                               q.data(), out.data(), &e) == kitty::ERR_INVALID_ARG);
    for (float v : out) CHECK(same_bits(v, -1234.5f));
}

/* Sets every packed code of tokens [from, to) in one group to `code` (0..3 per
 * 2-bit field), leaving the stored parameters untouched. Used to prove that
 * padding bits are never read: a naturally zero-padded partial group and a copy
 * with garbage in the same padding slots must produce identical attention. */
static void set_padding_codes(AttnBuf& b, uint32_t g, uint32_t from, uint32_t to,
                              uint32_t code) {
    const uint32_t W = b.l.words;
    const uint32_t D = b.l.p.head_dim;
    const uint32_t K = b.l.p.boost;
    const uint32_t bits = (code & 3u) * 0x55u; /* 2-bit code in 4 fields */
    for (uint32_t h = 0; h < b.heads; ++h) {
        kitty::Slice s;
        kitty::Error e;
        CHECK(kitty::slice_planes(b.l, b.planes(), g, h, &s, &e) == kitty::OK);
        for (uint32_t w = 0; w < W; ++w) {
            uint32_t where = 0u;
            for (uint32_t t = from; t < to; ++t)
                if ((t >> 4) == w) where |= 3u << ((t & 15u) * 2u);
            if (where == 0u) continue;
            const uint32_t value = bits & where;
            for (uint32_t c = 0; c < D; ++c)
                s.dense[(size_t)c * W + w] =
                    (s.dense[(size_t)c * W + w] & ~where) | value;
            for (uint32_t k = 0; k < K; ++k)
                s.sparse[(size_t)k * W + w] =
                    (s.sparse[(size_t)k * W + w] & ~where) | value;
        }
    }
}

static void test_attn_padding_is_not_data() {
    const uint32_t G = 6, D = 4, K = 1, groups = 2, HK = 2, HQ = 2;
    const uint32_t n = G + 2;
    AttnBuf kb, vb;
    CHECK(kb.init(G, D, K, groups, HK));
    CHECK(vb.init(G, D, K, groups, HK));

    /* Group 0: a normal full group. */
    for (uint32_t h = 0; h < HK; ++h) {
        encode_group_into(kb, 0, h, G, token_values(80 + h, 0, G, D));
        encode_group_into(vb, 0, h, G, token_values(180 + h, 0, G, D));
    }

    /* Group 1: the encoder is given only the two real tokens, so slots 2..5
     * are exactly the zero padding a partial final group always carries. */
    for (uint32_t h = 0; h < HK; ++h) {
        encode_group_into(kb, 1, h, 2, token_values(80 + h, G, 2, D));
        encode_group_into(vb, 1, h, 2, token_values(180 + h, G, 2, D));
    }

    /* A copy whose padding slots carry the maximum code instead of zero. */
    AttnBuf bad_k = kb, bad_v = vb;
    for (uint32_t h = 0; h < HK; ++h) {
        set_padding_codes(bad_k, 1, 2, G, 3);
        set_padding_codes(bad_v, 1, 2, G, 3);
    }

    /* Sanity: full-group decoding really sees different padding, while the
     * valid prefix is bit-for-bit unchanged. */
    for (uint32_t h = 0; h < HK; ++h) {
        const std::vector<float> pad = decode_valid(kb, 1, h, G);
        const std::vector<float> real = decode_valid(kb, 1, h, 2);
        const std::vector<float> garbage = decode_valid(bad_k, 1, h, G);
        for (size_t i = 0; i < real.size(); ++i)
            CHECK(same_bits(pad[i], real[i]));
        int differing = 0;
        for (uint32_t t = 2; t < G; ++t)
            for (uint32_t c = 0; c < D; ++c)
                if (!same_bits(pad[(size_t)t * D + c],
                               garbage[(size_t)t * D + c])) ++differing;
        CHECK(differing > 0);
    }

    std::vector<float> q((size_t)n * HQ * D);
    for (uint32_t p = 0; p < n; ++p)
        for (uint32_t hq = 0; hq < HQ; ++hq)
            for (uint32_t d = 0; d < D; ++d)
                q[((size_t)p * HQ + hq) * D + d] = pattern(90, p, hq * D + d);

    std::vector<float> out_pad(q.size(), 0.0f);
    std::vector<float> out_garbage(q.size(), 0.0f);
    kitty::Error e;
    CHECK(kitty::ref_attention(kb.l, HQ, 0.125f, kb.planes(), vb.planes(), n,
                               q.data(), out_pad.data(), &e) == kitty::OK);
    CHECK(kitty::ref_attention(bad_k.l, HQ, 0.125f, bad_k.planes(),
                               bad_v.planes(), n, q.data(), out_garbage.data(),
                               &e) == kitty::OK);

    /* The same attention with the padded positions absent: padding bits are
     * never decoded or scored, so corrupting them changes nothing. */
    for (size_t i = 0; i < out_pad.size(); ++i)
        CHECK(same_bits(out_pad[i], out_garbage[i]));

    /* And the natural zero-padded run still matches the oracle over only the
     * valid tokens. */
    const std::vector<double> ref =
        fp64_attention(kb, vb, HQ, 0.125, n, q);
    double maxd = 0.0;
    for (size_t i = 0; i < out_pad.size(); ++i) {
        const double d = std::fabs((double)out_pad[i] - ref[i]);
        if (d > maxd) maxd = d;
    }
    CHECK(maxd <= 1e-5);
    if (maxd > g_max_abs_diff) g_max_abs_diff = maxd;
    std::printf("       A4 %-46s max abs diff %.3g\n",
                "zero padding vs corrupted padding bits", maxd);
}

static void test_attn_mask_spans_groups() {
    /* q = 0 makes every visible key equally weighted, so with V = 7 in group 0
     * and V = 0 in group 1 a group-1 query must average across both groups. A
     * per-group mask would return 0. */
    const uint32_t G = 4, D = 4, groups = 2, n = G + 2;
    AttnBuf kb, vb;
    CHECK(kb.init(G, D, 0, groups, 1));
    CHECK(vb.init(G, D, 0, groups, 1));

    encode_group_into(kb, 0, 0, G, token_values(100, 0, G, D));
    encode_group_into(kb, 1, 0, 2, token_values(101, G, 2, D));
    encode_group_into(vb, 0, 0, G,
                      std::vector<float>((size_t)G * D, 7.0f));
    encode_group_into(vb, 1, 0, 2,
                      std::vector<float>((size_t)2 * D, 0.0f));

    std::vector<float> q((size_t)n * D, 0.0f);
    std::vector<float> out((size_t)n * D, 0.0f);
    kitty::Error e;
    CHECK(kitty::ref_attention(kb.l, 1, 0.125f, kb.planes(), vb.planes(), n,
                               q.data(), out.data(), &e) == kitty::OK);

    /* Queries in group 0 see only 7s. */
    for (uint32_t p = 0; p < G; ++p)
        for (uint32_t d = 0; d < D; ++d)
            CHECK(std::fabs(out[(size_t)p * D + d] - 7.0f) <= 1e-5f);

    /* Group 1, position 4: four keys at 7 and one at 0. */
    for (uint32_t d = 0; d < D; ++d)
        CHECK(std::fabs(out[(size_t)4 * D + d] - 28.0f / 5.0f) <= 1e-5f);
    /* Group 1, position 5: four keys at 7 and two at 0. */
    for (uint32_t d = 0; d < D; ++d)
        CHECK(std::fabs(out[(size_t)5 * D + d] - 28.0f / 6.0f) <= 1e-5f);
}

/* -------------------------------------------------------------------------- */

static void test_full_layout_attention() {
    constexpr uint32_t N=416, H=2, HQ=4, D=128, S=32, W=288, VE=160, Q=6;
    const int64_t pos[Q] = {10, 160, 288, 415, 210, -1};
    const char* names[5] = {"sink", "first-page boundary", "window", "all three regions", "GQA 2:1"};
    std::vector<uint16_t> ks((size_t)S*H*D), kw((size_t)(N-W)*H*D), vr((size_t)N*H*D), kr((size_t)N*H*D);
    std::vector<kitty::KittyKPage> pages(2*H);
    std::vector<uint32_t> vw((size_t)(VE-S)*H*8);
    std::vector<uint16_t> vp((size_t)(VE-S)*H*2);
    std::vector<float> k((size_t)N*H*D), v(k.size()), tmp(128*D), decoded(128*D);
    for (uint32_t t=0; t<N; ++t) for (uint32_t h=0; h<H; ++h) for (uint32_t d=0; d<D; ++d) {
        const size_t i=((size_t)t*H+h)*D+d;
        const uint16_t kb=kitty::f32_to_f16_bits(pattern(11+h,t,d)*0.125f);
        const uint16_t vb=kitty::f32_to_f16_bits(pattern(44+h,t,d)*0.125f);
        kr[i]=kb; k[i]=kitty::f16_bits_to_f32(kb);
        vr[i]=vb; v[i]=kitty::f16_bits_to_f32(vb);
        if (t<S) ks[i]=kb;
        if (t>=W) kw[((size_t)(t-W)*H+h)*D+d]=kb;
    }
    for (uint32_t g=0; g<2; ++g) for (uint32_t h=0; h<H; ++h) {
        for (uint32_t t=0; t<128; ++t) for (uint32_t d=0; d<D; ++d)
            tmp[(size_t)t*D+d]=k[((size_t)(S+g*128+t)*H+h)*D+d];
        CHECK(kitty::encode_k_page(tmp.data(), &pages[g*H+h]) == kitty::OK);
        CHECK(kitty::decode_k_page(pages[g*H+h], decoded.data()) == kitty::OK);
        for (uint32_t t=0; t<128; ++t) for (uint32_t d=0; d<D; ++d)
            k[((size_t)(S+g*128+t)*H+h)*D+d]=decoded[(size_t)t*D+d];
    }
    for (uint32_t t=S; t<VE; ++t) for (uint32_t h=0; h<H; ++h) {
        const size_t i=(size_t)(t-S)*H+h, row=((size_t)t*H+h)*D;
        CHECK(kitty::encode_values(D,1,v.data()+row,vw.data()+i*8,vp.data()+i*2)==kitty::OK);
        CHECK(kitty::decode_values(D,1,vw.data()+i*8,vp.data()+i*2,v.data()+row)==kitty::OK);
    }
    kitty::FullAttentionLayout layout{N,H,S,W,VE,ks.data(),pages.data(),kw.data(),
                                       vr.data(),vw.data(),vp.data()};
    std::vector<float> q((size_t)Q*HQ*D), out(q.size(), 9.0f);
    for (uint32_t p=0; p<Q; ++p) for (uint32_t h=0; h<HQ; ++h)
        for (uint32_t d=0; d<D; ++d)
            q[((size_t)p*HQ+h)*D+d]=pattern(71+p,h,d)*0.125f;
    for (uint32_t p=0; p<Q; ++p) {
        // Build the snapshot immediately before packing the current token.
        kitty::FullAttentionLayout snapshot=layout;
        if (pos[p]>=0) {
            snapshot.n_tokens=(uint32_t)pos[p]+1;
            snapshot.sink_end=std::min(S,snapshot.n_tokens);
            snapshot.window_begin=snapshot.sink_end;
            snapshot.v_quant_end=snapshot.sink_end;
            if (snapshot.n_tokens>S) {
                const uint32_t previous=snapshot.n_tokens-1-S;
                snapshot.window_begin=S+(previous/128)*128;
                const uint32_t evicted=previous>128 ? previous-128 : 0;
                snapshot.v_quant_end=S+(evicted/128)*128;
            }
            snapshot.k_window=kr.data()+(size_t)snapshot.window_begin*H*D;
        }
        CHECK(kitty::ref_attention_full(snapshot,HQ,1,pos+p,0.125f,
                                        q.data()+(size_t)p*HQ*D,
                                        out.data()+(size_t)p*HQ*D)==kitty::OK);
    }
    // Naive FP64 oracle: full score vector, then one softmax and weighted sum.
    for (uint32_t p=0; p<Q; ++p) {
        double maxabs=0.0, diff2=0.0, ref2=0.0;
        for (uint32_t h=0; h<HQ; ++h) {
            const uint32_t hk=h/(HQ/H);
            const size_t qr=((size_t)p*HQ+h)*D;
            const uint32_t visible=pos[p]<0 ? 0u : (uint32_t)pos[p]+1;
            const uint32_t prev=visible>S ? visible-1-S : 0;
            const uint32_t kend=visible>S ? S+(prev/128)*128 : visible;
            const uint32_t evicted=prev>128 ? prev-128 : 0;
            const uint32_t vend=visible>S ? S+(evicted/128)*128 : visible;
            std::vector<double> scores(visible);
            double m=-INFINITY;
            for (uint32_t t=0; t<visible; ++t) {
                double dot=0;
                for (uint32_t d=0; d<D; ++d)
                    dot+=(double)q[qr+d]*(t>=kend ? kitty::f16_bits_to_f32(kr[((size_t)t*H+hk)*D+d])
                                                   : k[((size_t)t*H+hk)*D+d]);
                scores[t]=dot*0.125;
                m=std::max(m,scores[t]);
            }
            double denom=0;
            for (double& s : scores) { s=std::exp(s-m); denom+=s; }
            for (uint32_t d=0; d<D; ++d) {
                double expected=0;
                for (uint32_t t=0; t<visible; ++t)
                    expected+=scores[t]*(t>=vend ? kitty::f16_bits_to_f32(vr[((size_t)t*H+hk)*D+d])
                                                 : (double)v[((size_t)t*H+hk)*D+d]);
                if (visible) expected/=denom;
                const double delta=out[qr+d]-expected;
                maxabs=std::max(maxabs,std::fabs(delta));
                diff2+=delta*delta; ref2+=expected*expected;
            }
        }
        const double rel=ref2 ? std::sqrt(diff2/ref2) : std::sqrt(diff2);
        if (p<5) std::printf("       full %-21s max abs %.9g  rel L2 %.9g\n",names[p],maxabs,rel);
        CHECK(maxabs<=1e-5);
        CHECK(rel<=1e-5);
    }
    std::vector<float> untouched(128*3, 42.0f);
    CHECK(kitty::ref_attention_full(layout,3,1,pos,0.125f,q.data(),untouched.data())==kitty::ERR_GQA_RATIO);
    for (float x : untouched) CHECK(x==42.0f);
}

static void test_page_seam() {
    std::vector<float> x(128u * 128u, 0.0f), y(x.size(), -1.0f);
    // Channel 0 repeats 0,1,2,3. Scale 3/15 rounds to FP16 0x3266;
    // its codes are 0,5,10,15, so both low and high byte are 0xe4.
    // All other channels tie at magnitude zero and 1..15 occupy slots 1..15.
    for (unsigned t = 0; t < 128; ++t) x[t * 128] = float(t % 4);
    kitty::KittyKPage page{};
    CHECK(kitty::encode_k_page(x.data(), &page) == kitty::OK);
    CHECK(page.scale[0] == 0x3266u && page.zero[0] == 0x8000u);
    CHECK(page.index[0] == 0 && page.index[15] == 15 && page.index[16] == 16);
    CHECK(page.dense[0] == 0xe4u && page.sparse[0] == 0xe4u);
    CHECK(kitty::decode_k_page(page, y.data()) == kitty::OK);
    CHECK(std::fabs(y[128] - 0.999755859375f) < 1e-7f);
    page.index[16] = 0;
    CHECK(kitty::decode_k_page(page, y.data()) == kitty::ERR_BAD_INDEX);
    std::printf("       KittyKPage sizeof=%zu scale=%zu zero=%zu index=%zu dense=%zu sparse=%zu total=%zu\n",
                sizeof(page), sizeof(page.scale), sizeof(page.zero), sizeof(page.index),
                sizeof(page.dense), sizeof(page.sparse), sizeof(page));
}

static void test_value_golden() {
    // [0,1,2,3]: scale=(3-0)/3=1, zero=-0; codes 0,1,2,3
    // pack as 00|01<<2|10<<4|11<<6 = 0xe4. Reverse gives 0x1b.
    const float x[] = {0, 1, 2, 3, 3, 2, 1, 0};
    uint32_t words[] = {0, 0};
    uint16_t params[] = {0, 0, 0, 0};
    float y[8] = {};
    CHECK(kitty::encode_values(4, 2, x, words, params) == kitty::OK);
    CHECK(words[0] == 0xe4u && words[1] == 0x1bu);
    CHECK(params[0] == 0x3c00u && params[1] == 0x8000u);
    CHECK(params[2] == 0x3c00u && params[3] == 0x8000u);
    CHECK(kitty::decode_values(4, 2, words, params, y) == kitty::OK);
    for (int i = 0; i < 8; ++i) CHECK(y[i] == x[i]);
}

static void test_value_per_token() {
    // Token 0 scale=1, token 1 scale=10. Both encode 0,1,2,3 => 0xe4.
    // A shared scale 10 would encode token 0 as 0,0,0,0 => 0x00.
    const float x[] = {0,1,2,3, 0,10,20,30};
    uint32_t words[2]{};
    uint16_t params[4]{};
    float out[8]{};
    CHECK(kitty::encode_values(4, 2, x, words, params) == kitty::OK);
    CHECK(words[0] == 0xe4u && words[1] == 0xe4u);
    CHECK(params[0] == 0x3c00u && params[2] == 0x4900u);
    CHECK(kitty::decode_values(4, 2, words, params, out) == kitty::OK);
    CHECK(out[1] == 1.0f && out[5] == 10.0f);
    CHECK(words[0] != 0u);
}

static void test_value_constant() {
    // Four identical 2.0 values store scale=0, constant=0x4000, code byte=0.
    const float x[] = {2, 2, 2, 2};
    uint32_t word = 0xffffffffu;
    uint16_t params[2]{};
    float out[4]{};
    CHECK(kitty::encode_values(4, 1, x, &word, params) == kitty::OK);
    CHECK(word == 0 && params[0] == 0 && params[1] == 0x4000u);
    CHECK(kitty::decode_values(4, 1, &word, params, out) == kitty::OK);
    for (float value : out) CHECK(value == 2.0f);
}

static void region_roundtrip(uint32_t capacity, uint64_t begin) {
    kitty::Fp16Region r;
    CHECK(r.init(128, 2, capacity) == kitty::OK);
    CHECK(r.payload_bytes() == (size_t)128 * 2 * capacity * 2);
    CHECK(r.set_bounds(begin, begin + capacity) == kitty::OK);
    uint16_t input[128], output[128]{};
    for (uint32_t c = 0; c < 128; ++c) input[c] = (uint16_t)(0x3000u + c);
    CHECK(r.write(begin + capacity - 1, 1, input) == kitty::OK);
    CHECK(r.read(begin + capacity - 1, 1, output) == kitty::OK);
    for (uint32_t c = 0; c < 128; ++c) CHECK(input[c] == output[c]);
    CHECK(r.read(begin + capacity, 1, output) == kitty::ERR_INVALID_ARG);
    CHECK(r.read(begin + capacity - 1, 0, output) == kitty::ERR_INVALID_ARG);
    CHECK(r.set_bounds(begin, begin + capacity + 1) == kitty::ERR_INVALID_ARG);
}
static void test_k_sink_storage() { region_roundtrip(32, 0); }
static void test_v_sink_storage() { region_roundtrip(32, 0); }
static void test_k_window_storage() { region_roundtrip(128, 161); }
static void test_v_window_storage() { region_roundtrip(128, 161); }
static void test_k_staging_storage() { region_roundtrip(128, 32); }
static void test_v_staging_storage() { region_roundtrip(128, 32); }

static void test_regions_golden() {
    kitty::Params p;
    kitty::Regions r{};
    // 32 sinks, 128 K-page tokens, 128 V-local tokens; no V page yet.
    CHECK(kitty::regions_after_commit(160, p, &r) == kitty::OK);
    CHECK(r.sink_end == 32 && r.k_pages_end == 160);
    CHECK(r.v_pages_end == 32 && r.v_local_begin == 32 && r.end == 160);
    // At 288, K has two pages, V one page, and the last 128 stay local.
    CHECK(kitty::regions_after_commit(288, p, &r) == kitty::OK);
    CHECK(r.k_pages_end == 288 && r.v_pages_end == 160);
    CHECK(r.v_local_begin == 160 && r.end == 288);
}

static void test_magnitude_golden() {
    kitty::Params p;
    p.group_tokens = 4; p.head_dim = 3; p.boost = 1;
    kitty::Layout l;
    CHECK(kitty::make_layout(p, &l) == kitty::OK);
    Buf b = make_buf(l);
    // Constant magnitudes 1,3,3 give scores 1,3,3. Tie selects channel 1.
    const float x[] = {1,3,-3, 1,3,-3, 1,3,-3, 1,3,-3};
    CHECK(kitty::encode_group(l, 0, x, 4, b.slice()) == kitty::OK);
    CHECK(b.indices[0] == 1u);
    CHECK(b.dense[0] == 0 && b.dense[1] == 0 && b.dense[2] == 0);
    CHECK(b.params[2] == 0 && b.params[3] == 0x4200u);
}

struct TestCase {
    const char* name;
    void (*fn)();
};

int main() {
    const TestCase cases[] = {
        {"full layout attention vs FP64", test_full_layout_attention},
        {"M1 Vulkan page seam", test_page_seam},
        {"M1 V per-token golden", test_value_golden},
        {"M1 V independent token scales", test_value_per_token},
        {"M1 V constant token", test_value_constant},
        {"M1 K sink FP16 storage", test_k_sink_storage},
        {"M1 V sink FP16 storage", test_v_sink_storage},
        {"M1 K window FP16 storage", test_k_window_storage},
        {"M1 V window FP16 storage", test_v_window_storage},
        {"M1 K staging FP16 storage", test_k_staging_storage},
        {"M1 V staging FP16 storage", test_v_staging_storage},
        {"M1 sink and local regions", test_regions_golden},
        {"M1 magnitude tie golden", test_magnitude_golden},
        {"A1 fp16 bit patterns, RNE, subnormal, overflow", test_fp16_bits},
        {"A1 layout sizes match the spec table", test_layout_spec_table},
        {"A1 layout with G not divisible by 16", test_layout_odd_group},
        {"A1 slice offsets across groups and heads", test_layout_slices_multi_group_head},
        {"A1 parameter validation", test_layout_rejects},
        {"A1 overflow rejection", test_layout_overflow},
        {"A1 group count ceil(valid/G)", test_group_count},
        {"A1 checked element byte offsets", test_element_offsets},
        {"A5 golden: full group, tie at the cut", test_golden_full_group},
        {"A5 golden: single-token group", test_golden_one_token},
        {"A5 golden: constant beside non-constant", test_golden_constant_mixed},
        {"A5 golden: stored params move a code (divergence asserted)",
         test_golden_stored_params_move_code},
        {"A2/A3 round trip across G, D, K_boost = 0,1,D", test_roundtrip_cases},
        {"A2/A3 every partial length 1..G", test_partial_lengths},
        {"A2/A3 zero padding of a partial word", test_zero_padding_partial_word},
        {"A2 ties across the selection boundary", test_ties_at_selection_boundary},
        {"A2/A3 constant channels incl. -0 and subnormal", test_constants},
        {"A2 one-channel outlier is promoted first", test_one_channel_outlier},
        {"A2 constant outside the FP16 range is rejected", test_constant_out_of_fp16_range},
        {"A2 scale underflow is rejected", test_scale_underflow},
        {"A2 scale overflow is rejected", test_scale_overflow},
        {"A2 zero-point overflow is rejected", test_zero_point_overflow},
        {"A2 non-finite input rejected, nothing published", test_nonfinite_input_no_publish},
        {"A2 token-count bounds rejected, nothing published", test_encode_bounds},
        {"A2/A3 one- and two-token group behaviour", test_one_and_two_token_groups},
        {"A2 ranking follows the stored FP16 parameters", test_ranking_follows_stored_params},
        {"A2/A3 fp environment guard rejects non-RNE modes", test_fp_env_guard},
        {"A2/A3 subnormal inputs follow the documented contract", test_subnormal_inputs},
        {"A3 decode rejects a corrupt boost table", test_decode_bad_indices},
        {"A3 decode publishes nothing on a bad parameter", test_decode_no_partial_write},
        {"A2 determinism: identical input, identical bytes", test_determinism},
        {"A4 GQA mapping: 1:1 and 6:1 ratios", test_attn_gqa_mapping},
        {"A4 sequence shapes: 1 token through three groups",
         test_attn_sequence_shapes},
        {"A4 every valid count of a partial final group",
         test_attn_every_partial_length},
        {"A4 bad geometry and non-multiple GQA ratio rejected",
         test_attn_rejects_bad_geometry},
        {"A4 padding bits are never read as tokens", test_attn_padding_is_not_data},
        {"A4 causal mask spans groups, not per-group", test_attn_mask_spans_groups},
    };
    const int count = (int)(sizeof(cases) / sizeof(cases[0]));

    std::printf("kitty core tests (G=128 D=128 K=16 default)\n");
    for (int i = 0; i < count; ++i) {
        const int before = g_failures;
        cases[i].fn();
        const int failed = g_failures - before;
        std::printf("[%2d/%2d] %-58s %s\n", i + 1, count, cases[i].name,
                    failed == 0 ? "PASS" : (failed == 1 ? "FAIL (1)" : "FAIL"));
    }

    std::printf("\n%d tests, %d checks, %d failures\n", count, g_checks, g_failures);
    std::printf("A4 max abs diff vs FP64 oracle: %.3g\n", g_max_abs_diff);
    if (g_failures != 0) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
