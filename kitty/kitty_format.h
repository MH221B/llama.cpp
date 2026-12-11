#ifndef KITTY_FORMAT_H
#define KITTY_FORMAT_H

/*
 * Kitty KV cache format - standalone core (Phase A).
 *
 * No engine dependency: plain C++17, byte buffers and status codes. Every
 * model-dependent number is a runtime parameter.
 *
 * ---------------------------------------------------------------------------
 * Layout
 * ---------------------------------------------------------------------------
 *
 * For head dimension D, group length G tokens and K_boost promoted channels:
 *
 *   words per channel   W = ceil(G / 16)     (16 two-bit codes per uint32)
 *
 *   dense    uint32_t  [group][head][channel][word]   D * W words per slice
 *   sparse   uint32_t  [group][head][slot][word]      K_boost * W words per slice
 *   indices  uint32_t  [group][head][slot]            K_boost entries, each in [0,D)
 *   params   uint16_t  [group][head][channel][2]      2 * D FP16 bit patterns
 *
 * A "slice" is one (group, head) pair; the layer and the stream are separate
 * allocations owned by the caller (adapter), which is why they do not appear
 * in these strides.
 *
 * Word w holds tokens 16w .. 16w+15 of its channel; token (16w + i) lives in
 * bits [2i, 2i+1]. Dense stores (q & 3). Sparse stores ((q >> 2) & 3) for the
 * K_boost promoted channels and is logically zero for the others.
 *
 * params[2c] is the scale, params[2c + 1] is the zero point, both FP16. A
 * constant channel stores scale = 0 and carries the constant in params[2c+1].
 *
 * All fields are little-endian. dense/sparse/indices are arrays of uint32_t
 * (4-byte aligned), params an array of uint16_t (2-byte aligned). There is no
 * byte-swapping layer: a big-endian host is not supported in Phase A.
 *
 * A partial group still allocates the full G-token layout. The valid token
 * count (1..G) is supplied at encode/decode time; every slot outside it is
 * written as zero by the encoder.
 *
 * Very short groups (the last group of a sequence is often partial) behave as
 * follows, and callers must not assume anything else:
 *
 *  - 1 valid token: every channel has min == max, so it is constant. Magnitude
 *    ranking uses the absolute value; reconstruction-error ranking ties at
 *    zero. Stored scale is 0 and the stored constant is FP16-rounded.
 *  - 2 valid tokens: channels may or may not be constant. FP16-rounded
 *    parameters can give nonconstant channels nonzero endpoint error; distinct
 *    channels can tie, and ties are resolved by ascending channel index.
 *  - 3 or more valid tokens: the score is meaningful in the usual 2-bit sense.
 *
 * ---------------------------------------------------------------------------
 * Format limits
 * ---------------------------------------------------------------------------
 *
 *   1 <= G <= 2^20,  1 <= D <= 2^20,  0 <= K_boost <= D
 *
 * These are format limits, not implementation limits: they keep every size and
 * offset proof cheap (G and D fit in 21 bits, so one 64-bit product is always
 * enough). Anything outside them is rejected with ERR_INVALID_ARG. The same
 * numbers appear in specs/KITTY-IMPL-PLAN.md.
 *
 * ---------------------------------------------------------------------------
 * Conformance requirements
 * ---------------------------------------------------------------------------
 *
 * The packed bytes are defined only for hosts that provide all of:
 *
 *  - IEEE binary32 arithmetic with round-to-nearest-even in force. encode_group
 *    and decode_group verify this on entry and return ERR_UNSUPPORTED_FPENV if
 *    the caller's mode was not RNE; they do not silently repair or proceed.
 *  - contraction disabled. kitty_core exports -ffp-contract=off and
 *    -fno-fast-math as INTERFACE flags, so targets linking it inherit them.
 *    The library's own objects are built with them too.
 *  - flush-to-zero and denormals-are-zero disabled. This is *not* detectable
 *    from portable C++: a host with FTZ/DAZ enabled is OUT OF CONTRACT and the
 *    library cannot detect it. Subnormal inputs and subnormal FP16 parameters
 *    assume the default (no-FTZ) behaviour.
 *
 * Given those, the arithmetic is fully specified:
 *
 *  - Values are IEEE binary32; every named operation is rounded to nearest with
 *    ties to even, and no two operations are fused or reassociated.
 *  - For reconstruction-error ranking the candidate 2-bit score uses the *stored* FP16 parameters of
 *    the L=3 candidate (rounded, then read back), and accumulated over valid
 *    tokens in ascending token order: one rounded multiply for d*d and one
 *    rounded add per token.
 *  - Stored parameters are rounded to FP16 (also ties to even) and read back as
 *    binary32 before they are used to encode or decode anything.
 *  - Top-K ranking is a total order: descending score, then ascending channel
 *    index; ties are therefore never resolved by sort implementation details.
 *
 * No public function lets std::bad_alloc escape: allocation failure is reported
 * as ERR_ALLOC_FAILED. No other exception type is thrown. Allocation-failure
 * handling is reasoned from the pre-publication allocation order, but untested.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kitty {

/* -------------------------------------------------------------------------- */
/* Status and error context                                                   */
/* -------------------------------------------------------------------------- */

enum Status : int32_t {
    OK = 0,
    ERR_INVALID_ARG = 1,
    ERR_OVERFLOW = 2,
    ERR_NONFINITE_INPUT = 3,
    ERR_NONFINITE_PARAM = 4,
    ERR_ZERO_SCALE = 5,
    ERR_BAD_INDEX = 6,
    ERR_UNSUPPORTED_FPENV = 7,
    ERR_ALLOC_FAILED = 8,
    ERR_GQA_RATIO = 9,
};

inline const char* status_name(Status s) {
    switch (s) {
    case OK: return "ok";
    case ERR_INVALID_ARG: return "invalid argument";
    case ERR_OVERFLOW: return "size overflow";
    case ERR_NONFINITE_INPUT: return "non-finite input";
    case ERR_NONFINITE_PARAM: return "non-finite stored parameter";
    case ERR_ZERO_SCALE: return "zero stored scale";
    case ERR_BAD_INDEX: return "bad boost index";
    case ERR_UNSUPPORTED_FPENV: return "fp environment is not round-to-nearest";
    case ERR_ALLOC_FAILED: return "allocation failed";
    case ERR_GQA_RATIO: return "n_heads_q is not a multiple of n_heads_kv";
    }
    return "unknown";
}

/* Failure context. `group` is the group the caller asked about; `channel` and
 * `slot` locate the offending channel / boost slot and are -1 when they do not
 * apply. Layer and head are adapter-level and are not part of this struct. */
struct Error {
    Status code = OK;
    int32_t group = -1;
    int32_t channel = -1;
    int32_t slot = -1;

    bool ok() const { return code == OK; }
};

/* -------------------------------------------------------------------------- */
/* Parameters                                                                 */
/* -------------------------------------------------------------------------- */

/* Standard Kitty boosts 12.5%; 32 channels is the Kitty-Pro variant. */
constexpr uint32_t kDefaultGroupTokens = 128;
constexpr uint32_t kDefaultHeadDim = 128;
constexpr uint32_t kDefaultBoost = 16;
constexpr uint32_t kKittyProBoost = 32;
constexpr uint32_t kDefaultSinkTokens = 32;
constexpr uint32_t kDefaultWindowTokens = 128;

/* Format limits, not implementation limits: G and D fit in 21 bits, which makes
 * every size/offset product cheap to prove. Documented in kitty_format.h's
 * "Format limits" block and in specs/KITTY-IMPL-PLAN.md. */
constexpr uint32_t kMaxGroupTokens = 1u << 20;
constexpr uint32_t kMaxHeadDim = 1u << 20;

enum class BoostSelection { Magnitude, ReconstructionError };

struct Params {
    uint32_t group_tokens = kDefaultGroupTokens;   /* G, tokens per packed group */
    uint32_t head_dim = kDefaultHeadDim;           /* D, channels per group */
    uint32_t boost = kDefaultBoost;                /* K_boost, promoted channels */
    uint32_t sink_tokens = kDefaultSinkTokens;
    uint32_t window_tokens = kDefaultWindowTokens;
    BoostSelection boost_selection = BoostSelection::Magnitude;
};

/* -------------------------------------------------------------------------- */
/* Derived layout                                                             */
/* -------------------------------------------------------------------------- */

struct Layout {
    Params p{};
    uint32_t words = 0;          /* W = ceil(G/16) */

    /* Element counts for one (group, head) slice. */
    size_t dense_words_slice = 0;   /* D * W uint32 */
    size_t sparse_words_slice = 0;  /* K_boost * W uint32 */
    size_t indices_slice = 0;       /* K_boost uint32 */
    size_t param_fields_slice = 0;  /* 2 * D uint16 */

    /* Byte sizes for one (group, head) slice. */
    size_t dense_bytes_slice = 0;
    size_t sparse_bytes_slice = 0;
    size_t indices_bytes_slice = 0;
    size_t param_bytes_slice = 0;
};

/* Validates the parameters and derives the layout. Rejects 0 sizes, K_boost > D,
 * and any size product that overflows size_t. */
Status make_layout(const Params& p, Layout* out, Error* err = nullptr);

/* Plane sizes for a full [group][head] allocation. `groups` may be 0, `heads`
 * must be >= 1. `total_bytes` is the checked sum of the four planes (they are
 * separate allocations; the sum is what a caller must reserve in total). */
struct Sizes {
    size_t dense_bytes = 0;
    size_t sparse_bytes = 0;
    size_t indices_bytes = 0;
    size_t params_bytes = 0;
    size_t total_bytes = 0;
};

Status layout_sizes(const Layout& l, uint32_t groups, uint32_t heads, Sizes* out,
                    Error* err = nullptr);

/* Number of packed groups needed for a valid-token count: ceil(valid / G). */
Status group_count(uint32_t valid_tokens, uint32_t group_tokens, uint32_t* out,
                   Error* err = nullptr);

/* Base pointers of the four planes plus their group/head extents. A plane whose
 * slice size is zero may be null (K_boost == 0 for sparse and indices). */
struct Planes {
    uint32_t* dense = nullptr;
    uint32_t* sparse = nullptr;
    uint32_t* indices = nullptr;
    uint16_t* params = nullptr;
    uint32_t groups = 0;
    uint32_t heads = 0;
};

/* One (group, head) slice. `sparse` and `indices` are null when K_boost == 0. */
struct Slice {
    uint32_t* dense = nullptr;
    uint32_t* sparse = nullptr;
    uint32_t* indices = nullptr;
    uint16_t* params = nullptr;
};

Status slice_planes(const Layout& l, const Planes& planes, uint32_t group,
                    uint32_t head, Slice* out, Error* err = nullptr);

/* -------------------------------------------------------------------------- */
/* Checked element addressing                                                 */
/* -------------------------------------------------------------------------- */

/* Byte offsets of single elements inside the planewise allocation described by
 * `planes` (which carries the group/head counts). Every index is range-checked
 * and every product/sum is overflow-checked, so a caller can reach any element
 * of any plane without re-deriving layout arithmetic:
 *
 *     uint8_t* p = reinterpret_cast<uint8_t*>(planes.dense) + off;
 *
 *   dense_byte_offset  (group, head, channel, word)   requires channel < D, word < W
 *   sparse_byte_offset (group, head, slot, word)      requires slot < K_boost, word < W
 *   index_byte_offset  (group, head, slot)            requires slot < K_boost
 *   param_byte_offset  (group, head, channel, field)  requires channel < D, field < 2
 *
 * A slot offset with K_boost == 0 has no valid slot and is rejected. */
Status dense_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t channel, uint32_t word,
                         size_t* out, Error* err = nullptr);
Status sparse_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                          uint32_t head, uint32_t slot, uint32_t word,
                          size_t* out, Error* err = nullptr);
Status index_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t slot, size_t* out,
                         Error* err = nullptr);
Status param_byte_offset(const Layout& l, const Planes& planes, uint32_t group,
                         uint32_t head, uint32_t channel, uint32_t field,
                         size_t* out, Error* err = nullptr);

/* -------------------------------------------------------------------------- */
/* FP16 (IEEE binary16) conversion, no compiler extensions                   */
/* -------------------------------------------------------------------------- */

inline uint16_t f32_to_f16_bits(float value) {
    uint32_t f;
    std::memcpy(&f, &value, sizeof f);

    const uint16_t sign = (uint16_t)((f >> 16) & 0x8000u);
    const uint32_t abs = f & 0x7fffffffu;

    if (abs >= 0x7f800000u) { /* Inf or NaN */
        const uint16_t payload = (abs > 0x7f800000u) ? (uint16_t)0x0200u : (uint16_t)0;
        return (uint16_t)(sign | 0x7c00u | payload);
    }
    if (abs == 0) return sign;

    const int32_t e = (int32_t)((abs >> 23) & 0xffu) - 127; /* unbiased exponent */
    const uint32_t m = (abs & 0x007fffffu) | 0x00800000u;   /* 24-bit significand */

    if (e > 15) return (uint16_t)(sign | 0x7c00u); /* overflow -> Inf */
    if (e < -25) return sign;                      /* underflow -> +/-0 */

    if (e >= -14) {
        uint32_t q = m >> 13;
        const uint32_t rem = m & 0x1fffu;
        const uint32_t half = 0x1000u;
        uint32_t bits = ((uint32_t)(e + 15) << 10) + (q - 0x400u);
        if (rem > half || (rem == half && (q & 1u))) bits++;
        if (bits >= 0x7c00u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | bits);
    }

    /* Subnormal: value = m * 2^(e-23), granularity 2^-24. */
    const uint32_t shift = (uint32_t)(-e - 1); /* 14 .. 24 */
    uint32_t q = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u))) q++;
    /* q may reach 0x400, which is exactly the smallest normal encoding. */
    return (uint16_t)(sign | q);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;

    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t e = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                ++e;
            }
            mant &= 0x3ffu;
            f = sign | ((113u - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float r;
    std::memcpy(&r, &f, sizeof r);
    return r;
}

/* -------------------------------------------------------------------------- */
/* Per-element reconstruction (used by the reference attention path too)      */
/* -------------------------------------------------------------------------- */

/* q = (sparse << 2) | dense. `sparse_word` must be 0 for unpromoted channels,
 * which makes the boost bit implicit. Note the parentheses: in C and C++ the
 * subtraction would bind tighter than |, so the plain transcription
 * `(sparse << 2) | dense - z` is *not* this formula. */
inline uint32_t reconstruct_code(uint32_t dense_word, uint32_t sparse_word,
                                 uint32_t shift) {
    return (((sparse_word >> shift) & 3u) << 2) | ((dense_word >> shift) & 3u);
}

inline float reconstruct(uint32_t dense_word, uint32_t sparse_word, uint32_t shift,
                         float scale, float zero) {
    const uint32_t q = reconstruct_code(dense_word, sparse_word, shift);
    const float affine = ((float)q - zero) * scale;
    /* Constant channels carry the constant in the zero-point field with
     * scale == 0; the affine formula cannot produce it, so select. This select
     * is part of the format - do not "simplify" it back to the affine term. */
    return (scale == 0.0f) ? zero : affine;
}

/* Stored indices are uint32 channel numbers. An unsigned channel-to-slot map
 * uses 0xffffffff for an unpromoted channel; a private signed map may use -1.
 * Never reinterpret signed-map storage as a portable unsigned map.
 * Linear search for a channel's boost slot; -1 when the channel is unpromoted.
 * Callers that decode many tokens should build a channel -> slot map once per
 * group instead of calling this per token. */
inline int32_t find_slot(const uint32_t* indices, uint32_t boost, uint32_t channel) {
    for (uint32_t k = 0; k < boost; ++k)
        if (indices[k] == channel) return (int32_t)k;
    return -1;
}

/* -------------------------------------------------------------------------- */
/* Encode / decode                                                            */
/* -------------------------------------------------------------------------- */

/* Quantizes `n_tokens` (1..G) rows of `x`, token-major: x[t * D + c].
 *
 * Returns ERR_UNSUPPORTED_FPENV unless the caller's FP rounding mode is
 * round-to-nearest on entry (see "Conformance requirements"). Returns
 * ERR_ALLOC_FAILED instead of letting std::bad_alloc escape.
 *
 * All validation, including the per-channel FP16 parameter check, happens
 * before a single output byte is written, so a failure never publishes a
 * partially packed group.
 *
 * Phase 1: reject non-finite input; per channel min/max, constant detection,
 *          selected importance score; deterministic top-K; then
 *          FP16-round every parameter and re-read it.
 * Phase 2: zero the slice and write params, indices, dense and sparse bits.
 */
Status encode_group(const Layout& l, int32_t group, const float* x, uint32_t n_tokens,
                    const Slice& out, Error* err = nullptr);

/* Reconstructs `n_tokens` (1..G) rows of `out`, token-major: out[t * D + c].
 * Uses only the stored FP16 parameters, so it matches the encoder bit for bit.
 * A constant channel (stored scale == 0) yields the stored constant.
 *
 * Validates every parameter in the group, and every boost index, before writing
 * anything: on failure `out` is untouched. Returns ERR_UNSUPPORTED_FPENV unless
 * the caller's FP rounding mode is round-to-nearest on entry, and
 * ERR_ALLOC_FAILED instead of letting std::bad_alloc escape. */
Status decode_group(const Layout& l, const Slice& in, uint32_t n_tokens, float* out,
                     Error* err = nullptr);

/* V is quantized across channels independently for each token. Each row uses
 * ceil(D/16) words and two binary16 parameters, in token-major order. */
Status encode_values(uint32_t head_dim, uint32_t tokens, const float* x,
                     uint32_t* words, uint16_t* params, Error* err = nullptr);
Status decode_values(uint32_t head_dim, uint32_t tokens, const uint32_t* words,
                     const uint16_t* params, float* out, Error* err = nullptr);

/* State after attention and any completed Q-buffer commits. Endpoints are
 * exclusive absolute positions, shared between all heads of a sequence. */
struct Regions {
    uint64_t sink_end;
    uint64_t k_pages_end;
    uint64_t v_pages_end;
    uint64_t v_local_begin;
    uint64_t end;
};
Status regions_after_commit(uint64_t tokens, const Params& p, Regions* out);

/* Raw FP16 region, physically [channel][head][position % capacity].
 * Bounds are absolute, half-open and at most capacity tokens wide. Tags reject
 * unwritten or overwritten ring entries; each region owns its own tags.
 * Separate objects may overlap intentionally (e.g. recent K and K staging);
 * the attention caller must select non-overlapping logical ranges. */
class Fp16Region {
public:
    Status init(uint32_t channels, uint32_t heads, uint32_t capacity);
    Status set_bounds(uint64_t begin, uint64_t end);
    Status write(uint64_t position, uint32_t head, const uint16_t* values);
    Status read(uint64_t position, uint32_t head, uint16_t* values) const;
    size_t payload_bytes() const { return data_.size() * sizeof(uint16_t); }
private:
    uint32_t channels_ = 0, heads_ = 0, capacity_ = 0;
    uint64_t begin_ = 0, end_ = 0;
    std::vector<uint16_t> data_;
    std::vector<uint64_t> positions_;
    std::vector<uint8_t> valid_;
};

/* Vulkan seam: one self-contained standard Kitty K page. */
struct KittyKPage {
    uint16_t scale[128];
    uint16_t zero[128];
    uint8_t index[128];
    uint8_t dense[4096];
    uint8_t sparse[512];
};
static_assert(sizeof(KittyKPage) == 5248, "Kitty K page ABI");
static_assert(offsetof(KittyKPage, zero) == 256, "Kitty K zero offset");
static_assert(offsetof(KittyKPage, index) == 512, "Kitty K index offset");
static_assert(offsetof(KittyKPage, dense) == 640, "Kitty K dense offset");
static_assert(offsetof(KittyKPage, sparse) == 4736, "Kitty K sparse offset");

Status encode_k_page(const float* token_major, KittyKPage* out, Error* err = nullptr);
Status decode_k_page(const KittyKPage& page, float* token_major, Error* err = nullptr);

} /* namespace kitty */

#endif /* KITTY_FORMAT_H */
