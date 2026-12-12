// Kitty K accessor in the GQA-collapse / small-N flash-attention shape,
// extended to the packed-page branch.
//
// Layout under test (production Kitty K):
//
//   pages [128*128, n_pages, H_kv]  GGML_TYPE_KITTY, 5248 B per (page, head)
//   sink  [128*H_kv, 32]            F16, element (pos, h, c) = pos*128H + h*128 + c
//   raw   [128*H_kv, 256]           F16, same layout, slot = pos % 256
//
// The accessor has three address regimes, selected in this order:
//
//   pos < 32                        sink        (F16)
//   pos + raw_len >= KV             raw ring    (F16, slot = pos % 256)
//   otherwise                       packed page (2+2 bit, 5248 B per (page,head))
//
// Everything is built as the real cache builds it: one ggml context in production
// order (pages, K view, sink, ring) in one buffer; region offsets taken from the
// allocated pointers, never from ggml_nbytes(k); K permuted to [D, n_kv, H] with
// the descriptor attached to the permuted tensor; raw_len = kitty_raw_len(used) +
// (KV - used); queries and the causal mask in the model's layout.
//
// Oracles, both double precision and independent of the shader:
//   ref  : attention over the reference K/V. Includes the page quantisation loss,
//          so it is reported but is not the pass criterion.
//   self : attention over the K the GPU should read per region (F16 for sink and
//          ring, decoded pages for packed positions). This is the pass criterion.
//   gap  : max |self - ref| on the CPU, printed so ref is interpretable.
//
// Mutations (argv[1]) change only layout metadata, pack calls or uploaded bytes,
// never the oracle, and must fail: sink_off | raw_off | raw_len | sink_h4 |
// mask_keep | page_g1 | page_ng2 | page_data. Raising raw_len exposes unwritten
// ring slots; lowering it is undetectable by construction, so it is not a mutation.
//
// Negative controls must NOT change the result: none, stale (unwritten ring slots
// filled with large values), stale_pages (slots beyond the packed set filled with
// wrong pages), and carry_bad (self-test for the carry-assembly check).
//
// The carry check packs a group split across two ubatches the way
// src/llama-kv-cache-kitty.h does, and requires the page to match a whole-group pack.
//
// Usage: kitty-gqa-test [mode] [kv:used:nq ...]
//
// mode "cm1" pins GGML_VK_FA_PATH=cm1 and runs each case three ways: Kitty K
// with F16 V, F16 K with Kitty V, and both. The oracle is ref_attention_full,
// so the V side reads v_words/v_params/v_quant_end. A scalar fallback aborts.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "kitty_format.h"
#include "kitty_ref_attn.h"
#include "ggml-kitty/kitty_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t D     = 128;   // head_dim
static constexpr uint32_t HKV   = 8;     // KV heads
static constexpr uint32_t HQ    = 48;    // query heads
static constexpr uint32_t GQA   = HQ / HKV;
static constexpr uint32_t SINK  = 32;
static constexpr uint32_t RING  = 256;
static constexpr uint32_t GROUP = 128;
static constexpr size_t   PAGE_BYTES = 5248;
static constexpr size_t   PAGE_WORDS = PAGE_BYTES / 4;   // 1312

// Bar for the addressing-sensitive comparison (GPU vs the region-correct
// oracle). The measured floor is printed next to it: the mutations are one to
// two orders of magnitude above it, and the byte-level page check is exact.
static constexpr double TOL = 1e-2;

// cm1 runs the same accessor through a different tile/accumulation shape. The
// measured floor over the cases below is 9.9e-4, in the sink-only regime; 5e-3
// is 5x that and 28x below the observed one-channel slip (0.14).
static constexpr double TOL_CM1 = 5e-3;

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

// Position-uncorrelated data: with smooth data a one-position addressing error
// barely moves the result.
static uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
static float hash_pm1(uint32_t a, uint32_t b, uint32_t c) {
    return float(hash32(a, b, c) & 0xFFFFFFu) / float(0x7FFFFFu) - 1.0f;
}
static float k_ref(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 1, h + 3, c + 7) * ((c % 17 == 0) ? 7.0f : 1.0f);
}
static float v_ref(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 11, h + 5, c + 2);
}
static float q_ref(uint32_t i, uint32_t h, uint32_t c) {
    return std::sin(0.021f*i + 0.13f*h + 0.031f*c) + 0.4f*std::cos(0.009f*i - 0.07f*h + 0.11f*c);
}
static float f16(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

struct Case {
    uint32_t kv   = 512;   // padded cache capacity == K tensor extent == mask width
    uint32_t used = 352;   // cached tokens
    uint32_t nq   = 32;    // query tokens in the ubatch
};

struct Geom {
    uint32_t n_pages    = 0;   // page slots allocated
    uint32_t n_groups   = 0;   // complete groups, i.e. pages the pack writes
    uint32_t raw_len    = 0;   // pushed raw_len (llama-graph.cpp:3264)
    uint32_t raw_begin  = 0;   // KV - raw_len, i.e. the ring's first position
    uint32_t pages_read = 0;   // pages the accessor reads for pos < used
};

static Geom geom(const Case & c) {
    Geom g;
    g.n_pages    = std::max(1u, (c.kv + GROUP - 1) / GROUP);
    g.n_groups   = c.used > SINK ? (c.used - SINK) / GROUP : 0;
    g.raw_len    = kitty_raw_len(c.used) + (c.kv - c.used);
    g.raw_begin  = c.kv - g.raw_len;
    g.pages_read = g.raw_begin > SINK ? (g.raw_begin - SINK) / GROUP : 0;
    return g;
}

struct Layout {
    ggml_tensor * k_pages = nullptr;
    ggml_tensor * k_view  = nullptr;   // the cache's K view, as get_k returns it
    ggml_tensor * k_fa    = nullptr;   // permute(0,2,1,3) - what the backend reads
    ggml_tensor * k_sink  = nullptr;
    ggml_tensor * k_raw   = nullptr;
    ggml_tensor * k_stage = nullptr;   // [D, used+1, H_kv] F16 pack source
    ggml_tensor * k_carry = nullptr;   // [128*H_kv, 96] F16 position-major group head
    ggml_tensor * k_span  = nullptr;   // [128*H_kv, 32] F16 position-major ubatch tail
    ggml_tensor * pack_carry = nullptr; // a group packed through the carry path
    ggml_tensor * k16     = nullptr;   // F16 control: [D, H_kv, kv] cache view
    ggml_tensor * k16_fa  = nullptr;
    ggml_tensor * q_pre   = nullptr;   // [D, HQ, nq] contiguous
    ggml_tensor * q       = nullptr;
    ggml_tensor * v       = nullptr;   // [D, H_kv, kv] F16
    ggml_tensor * v_store = nullptr;   // [D*H_kv, kv, 1] GGML_TYPE_KITTY_V
    ggml_tensor * v_view  = nullptr;   // get_v(): [D, H_kv, kv, 1]
    ggml_tensor * v_stage = nullptr;   // [D, used, H_kv] F16 pack source
    ggml_tensor * v_pack  = nullptr;   // ggml_kitty_v_pack result
    ggml_tensor * v_fa    = nullptr;   // permute(0,2,1,3) - what the backend reads
    ggml_tensor * mask    = nullptr;
    ggml_tensor * out     = nullptr;
    std::vector<ggml_tensor *> pack;       // clean pack, one per complete group
    std::vector<ggml_tensor *> pack_alt;   // mutated pack calls, if this mode uses them
};

static Layout make_graph(ggml_context * ctx, const Case & c, const Geom & G,
                         bool kitty, bool kitty_v, const char * mutate) {
    Layout L;

    if (kitty) {
        // llama-kv-cache.cpp:256-259
        L.k_pages = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY, KITTY_GROUP_TOKENS*KITTY_CHANNELS, G.n_pages, HKV);
        L.k_view  = ggml_view_3d(ctx, L.k_pages, 128*HKV, c.kv, 1,
                                 size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*HKV,
                                 size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*HKV*c.kv, 0);
        L.k_sink  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*HKV, SINK);
        L.k_raw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*HKV, RING);
        // One spare row so a movement that shifts the source by one token stays
        // inside the tensor (page_data).
        L.k_stage = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, (int64_t) c.used + 1, HKV);

        // The carry path src/llama-kv-cache-kitty.h uses for a group that started
        // in an earlier ubatch: the group's head comes from the previous ubatch's
        // snapshot and its tail from the first `tail_len` rows of this ubatch,
        // joined position-major, then flipped to [c, pos, h] and packed. With
        // any ubatch size that divides 128 the first group completes 96+32.
        // This node packs group 0 that way into the spare page slot, and the
        // result is compared against the plain-stage page 0 below.
        {
            const uint32_t head_len = 96, tail_len = 32;
            L.k_carry = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*HKV, head_len);
            L.k_span  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*HKV, tail_len);
            if (G.n_groups >= 1) {
                const size_t nb_pos = 128*HKV*sizeof(ggml_fp16_t);
                const size_t nb_head = 128*sizeof(ggml_fp16_t);
                ggml_tensor * head = ggml_view_2d(ctx, L.k_carry, 128*HKV, head_len, nb_pos, 0);
                ggml_tensor * tail = ggml_view_2d(ctx, L.k_span,  128*HKV, tail_len, nb_pos, 0);
                ggml_tensor * gpos = std::strcmp(mutate, "carry_bad") == 0
                    ? ggml_concat(ctx, ggml_cont(ctx, tail), ggml_cont(ctx, head), 1)
                    : ggml_concat(ctx, ggml_cont(ctx, head), ggml_cont(ctx, tail), 1);
                ggml_tensor * gv3  = ggml_view_3d(ctx, gpos, 128, HKV, 128, nb_head, nb_pos, 0);
                ggml_tensor * ghm  = ggml_cont(ctx, ggml_permute(ctx, gv3, 0, 2, 1, 3));
                L.pack_carry = ggml_kitty_pack(ctx, ghm, L.k_pages, 0, (int32_t) G.n_groups, 1);
            }
        }

        // get_k(): [D, H_kv, n_kv, n_stream] over the cache tensor.
        ggml_tensor * kv4 = ggml_view_4d(ctx, L.k_view, D, HKV, c.kv, 1,
                                         size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS),
                                         size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*HKV,
                                         size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*HKV*c.kv, 0);
        L.k_fa = ggml_permute(ctx, kv4, 0, 2, 1, 3);

        // The pack nodes must exist before the context is allocated (their
        // result aliases `pages`, and a view created after allocation has no
        // backend buffer).
        const bool alt_dest = std::strcmp(mutate, "page_g1")  == 0;
        const bool alt_sub  = std::strcmp(mutate, "page_ng2") == 0;
        for (uint32_t g = 0; g < G.n_groups; ++g) {
            const int32_t first_token = (int32_t) (SINK + g*GROUP);
            L.pack.push_back(ggml_kitty_pack(ctx, L.k_stage, L.k_pages,
                                             first_token, (int32_t) g, 1));
        }
        if (alt_dest || alt_sub) {
            const uint32_t n = alt_sub ? std::min(1u, G.n_groups) : G.n_groups;
            for (uint32_t g = 0; g < n; ++g) {
                const int32_t first_token = (int32_t) (SINK + g*GROUP);
                const int32_t first_page  = alt_dest ? (int32_t) (g + 1) : (int32_t) g;
                L.pack_alt.push_back(ggml_kitty_pack(ctx, L.k_stage, L.k_pages,
                                                     first_token, first_page, 1));
            }
        }
    } else {
        L.k16    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, HKV, c.kv);
        L.k16_fa = ggml_permute(ctx, L.k16, 0, 2, 1, 3);
    }

    // q: the model's attention gets [D, n_q, H_q] after permute(0,2,1,3) of a
    // contiguous [D, H_q, n_q]. The query axis is therefore strided by H_q*D.
    L.q_pre = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, HQ, c.nq, 1);
    L.q     = ggml_permute(ctx, L.q_pre, 0, 2, 1, 3);

    if (kitty_v) {
        // Production V storage, built the way llama-kv-cache.cpp:316 and get_v()
        // build it: [D*H_kv, kv, 1] KITTY_V, viewed as [D, H_kv, kv, 1] with the
        // head row as the block stride, then permuted for attention.
        L.v_store = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY_V, D*HKV, c.kv, 1);
        L.v_stage = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.used, HKV);
        L.v_pack  = ggml_kitty_v_pack(ctx, L.v_stage, L.v_store, 0, (int32_t) c.used);
        L.v_view  = ggml_view_4d(ctx, L.v_pack, D, HKV, c.kv, 1,
                                 ggml_row_size(GGML_TYPE_KITTY_V, D),
                                 ggml_row_size(GGML_TYPE_KITTY_V, D*HKV),
                                 ggml_row_size(GGML_TYPE_KITTY_V, D*HKV*c.kv), 0);
        L.v_fa    = ggml_permute(ctx, L.v_view, 0, 2, 1, 3);
    } else {
        // v: same layout as the cache's V view + permute (F16, dense).
        L.v    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, HKV, c.kv);
        L.v_fa = ggml_permute(ctx, L.v, 0, 2, 1, 3);
    }

    L.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.kv, c.nq);

    L.out = ggml_flash_attn_ext(ctx, L.q, kitty ? L.k_fa : L.k16_fa, L.v_fa, L.mask,
                                1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
    // llama-graph.cpp:3312
    ggml_prec_set_acc(L.out, GGML_PREC_F32);
    return L;
}

static uint32_t off_bytes(const void * base, const void * p) {
    return uint32_t(uintptr_t(p) - uintptr_t(base));
}

// ---------------------------------------------------------------------------
// Page element decode, two independent implementations.
// ---------------------------------------------------------------------------

// Exactly FA_DEQUANT4_KITTY's page branch, word for word:
//   base = (page*H + h)*1312 u32; scales at +0, zeros at +64, slot bytes at
//   +128, dense at +160 + c*8 + lane/16, sparse at +1184 + slot*8 + lane/16.
static float page_from_shader(const uint32_t * W, uint32_t c, uint32_t lane) {
    auto h16 = [](uint32_t w, uint32_t hi) -> uint16_t {
        return uint16_t(hi ? (w >> 16) : (w & 0xffffu));
    };
    const float s = ggml_fp16_to_fp32(h16(W[(c >> 1)], c & 1u));
    const float z = ggml_fp16_to_fp32(h16(W[64u + (c >> 1)], c & 1u));
    const uint32_t slot = (W[128u + (c >> 2)] >> (8u * (c & 3u))) & 255u;
    const uint32_t dense = W[160u + c * 8u + (lane >> 4)];
    const uint32_t sprs  = slot < 16u ? W[1184u + slot * 8u + (lane >> 4)] : 0u;
    const uint32_t sh = 2u * (lane & 15u);
    const uint32_t q = ((dense >> sh) & 3u) | (((sprs >> sh) & 3u) << 2);
    return (s == 0.0f) ? z : (float(q) - z) * s;
}

// The same element from the published byte layout (kitty_format.h:454-465):
// scale[128] at 0, zero[128] at 256, index[128] at 512, dense[4096] at 640 as
// [channel][word], sparse[512] at 4736 as [slot][word].
static float page_from_layout(const uint8_t * page, uint32_t c, uint32_t lane) {
    uint16_t sb = 0, zb = 0;
    std::memcpy(&sb, page + 2u * c, 2);
    std::memcpy(&zb, page + 256u + 2u * c, 2);
    const uint8_t * index  = page + 512u;
    const uint8_t * dense  = page + 640u;
    const uint8_t * sparse = page + 4736u;
    const uint32_t w  = lane >> 4;
    const uint32_t sh = 2u * (lane & 15u);
    uint32_t dw = 0;
    std::memcpy(&dw, dense + (size_t) c * 32u + w * 4u, 4);
    uint32_t q = (dw >> sh) & 3u;
    const uint32_t slot = index[c];
    if (slot < 16u) {
        uint32_t sw = 0;
        std::memcpy(&sw, sparse + (size_t) slot * 32u + w * 4u, 4);
        q |= ((sw >> sh) & 3u) << 2;
    }
    const float s = ggml_fp16_to_fp32(sb), z = ggml_fp16_to_fp32(zb);
    return (s == 0.0f) ? z : (float(q) - z) * s;
}

// One packed V block (9 words) decoded with the published byte layout: word c/16
// holds channel c in bits 2*(c%16), word 8 holds scale | zero << 16.
static float v_from_layout(const uint32_t * w, uint32_t c) {
    const uint32_t sz = w[KITTY_V_WORDS - 1u];
    const float s = ggml_fp16_to_fp32(uint16_t(sz & 0xffffu));
    const float z = ggml_fp16_to_fp32(uint16_t(sz >> 16));
    const uint32_t q = (w[c / 16u] >> (2u * (c % 16u))) & 3u;
    return (s == 0.0f) ? z : (float(q) - z) * s;
}

// True when a page element sits exactly halfway between two codes: both
// roundings reconstruct equally well, so a GPU/core disagreement there is a
// tie-break difference, not a packing error.
static bool page_tie(const uint8_t * page, uint32_t c, float x) {
    uint16_t sb = 0, zb = 0;
    std::memcpy(&sb, page + 2u * c, 2);
    std::memcpy(&zb, page + 256u + 2u * c, 2);
    const float s = ggml_fp16_to_fp32(sb), z = ggml_fp16_to_fp32(zb);
    if (s == 0.0f) return false;
    const float levels = page[512u + c] < 16u ? 15.0f : 3.0f;
    float v = x / s + z;
    v = std::fmin(std::fmax(v, 0.0f), levels);
    return (v - std::floor(v)) == 0.5f;
}

// ---------------------------------------------------------------------------
// CPU reference attention.
// ---------------------------------------------------------------------------

static void ref_attention(const Case & c, const std::vector<int64_t> & qpos,
                          const std::vector<float> & q_host,  // [nq][HQ][D]
                          const std::vector<double> & k_dense, // [used][H_kv][D]
                          const std::vector<double> & v_dense, // [used][H_kv][D]
                          std::vector<double> & out) {
    out.assign(size_t(c.nq)*HQ*D, 0.0);
    const double scale = 1.0 / std::sqrt(double(D));
    std::vector<double> s(c.used);

    for (uint32_t i = 0; i < c.nq; ++i) {
        for (uint32_t h = 0; h < HQ; ++h) {
            const uint32_t hk = h / GQA;
            const int64_t n = qpos[i] + 1;
            double m = -INFINITY;
            for (int64_t t = 0; t < n; ++t) {
                const double * kp = &k_dense[(size_t(t)*HKV + hk)*D];
                const float  * qp = &q_host[(size_t(i)*HQ + h)*D];
                double acc = 0.0;
                for (uint32_t ch = 0; ch < D; ++ch) acc += double(qp[ch]) * kp[ch];
                s[size_t(t)] = acc * scale;
                m = std::fmax(m, s[size_t(t)]);
            }
            double z = 0.0;
            for (int64_t t = 0; t < n; ++t) { s[size_t(t)] = std::exp(s[size_t(t)] - m); z += s[size_t(t)]; }
            for (uint32_t ch = 0; ch < D; ++ch) {
                const double * vp = &v_dense[hk*D + ch];
                double acc = 0.0;
                for (int64_t t = 0; t < n; ++t) acc += s[size_t(t)] * vp[(size_t(t)*HKV)*D];
                out[(size_t(i)*HQ + h)*D + ch] = acc / z;
            }
        }
    }
}

struct Result {
    double maxabs     = 0.0;   // GPU vs region-decoded oracle (pass criterion)
    double maxabs_ref = 0.0;   // GPU vs reference-K oracle (includes page loss)
    double gap        = 0.0;   // decoded oracle vs reference oracle (CPU only)
    bool   full       = false; // oracle is kitty::ref_attention_full
    std::vector<double> per_head;
};

static Result run_case(ggml_backend_t backend, const Case & c, bool kitty, bool kitty_v,
                       const char * mutate, bool verbose, bool full_oracle) {
    Result R;
    R.full = full_oracle;
    R.per_head.assign(HQ, 0.0);

    const Geom G = geom(c);
    ggml_context * ctx = ggml_init({ 256u * 1024u * 1024u, nullptr, /* no_alloc */ true });
    Layout L = make_graph(ctx, c, G, kitty, kitty_v, mutate);

    if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        std::printf("FAIL: alloc_ctx_tensors kv=%u used=%u kitty=%d kitty_v=%d\n",
                    c.kv, c.used, int(kitty), int(kitty_v));
        ++failures;
        ggml_free(ctx);
        return R;
    }

    const bool clean = std::strcmp(mutate, "none") == 0 ||
                       std::strcmp(mutate, "stale") == 0 ||
                       std::strcmp(mutate, "stale_pages") == 0;

    uint32_t sink_off = 0, raw_off = 0, raw_len = 0, sink_reg = 0, raw_reg = 0, raw_len_reg = 0;

    if (kitty) {
        // Region offsets from the allocated pointers, exactly like
        // llama-kv-cache.cpp:352-354 (base = K, not ggml_nbytes(k)).
        sink_off = off_bytes(L.k_view->data, L.k_sink->data);
        raw_off  = off_bytes(L.k_view->data, L.k_raw->data);
        raw_len  = G.raw_len;

        sink_reg    = sink_off;
        raw_reg     = raw_off;
        raw_len_reg = raw_len;
        // The accessor tests the sink first, then pos + raw_len >= KV, then pages.
        if (std::strcmp(mutate, "sink_off") == 0) sink_reg    = sink_off - 512;
        if (std::strcmp(mutate, "raw_off")  == 0) raw_reg     = raw_off  - 512;
        if (std::strcmp(mutate, "raw_len")  == 0) raw_len_reg = raw_len  + 32;

        // Set on the tensor FA reads: the backend takes the offsets from that node.
        struct ggml_kitty_regions regions = { sink_reg, raw_reg, raw_len_reg, true };
        ggml_kitty_set_regions(L.k_fa, &regions);

        struct ggml_kitty_regions got = {};
        CHECK(ggml_kitty_get_regions(L.k_fa, &got) &&
              got.sink_off == sink_reg && got.raw_off == raw_reg && got.raw_len == raw_len_reg,
              "region metadata did not reach the permuted K tensor");

        CHECK(sink_off > 0 && raw_off > sink_off, "region offsets are not ordered");
        CHECK(size_t(raw_off) + size_t(RING)*128*HKV*2 <= ggml_backend_buffer_get_size(L.k_pages->buffer),
              "raw region is outside the buffer");
        CHECK(G.raw_begin == c.used - kitty_raw_len(c.used) && G.raw_begin >= SINK && G.raw_begin <= c.used,
              "pushed raw_len starts the ring at %u (used=%u)", G.raw_begin, c.used);
        CHECK(G.pages_read <= G.n_groups, "accessor would read %u pages but only %u are packed",
              G.pages_read, G.n_groups);

        if (verbose) {
            std::printf("  pages nbytes=%llu  %u page slots, %u packed group(s), %u read by FA\n",
                        (unsigned long long) ggml_nbytes(L.k_pages),
                        (unsigned) L.k_pages->ne[1], G.n_groups, G.pages_read);
            std::printf("  sink_off=%u raw_off=%u raw_len=%u raw_begin=%u\n",
                        sink_off, raw_off, raw_len, G.raw_begin);
        }
    }

    // ---- host data -------------------------------------------------------
    // sink: positions 0..31, layout (pos, h, c) = pos*128H + h*128 + c
    std::vector<uint16_t> sink_host(size_t(SINK) * HKV * D, 0);
    for (uint32_t pos = 0; pos < SINK; ++pos)
        for (uint32_t h = 0; h < HKV; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                sink_host[(size_t(pos)*HKV + h)*D + ch] = ggml_fp32_to_fp16(k_ref(pos, h, ch));

    if (std::strcmp(mutate, "sink_h4") == 0) {
        // The writer assumes 4 KV heads: rows are 4*128 elements wide.
        std::vector<uint16_t> bad(sink_host.size(), 0);
        for (uint32_t pos = 0; pos < SINK; ++pos)
            for (uint32_t h = 0; h < HKV/2; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    bad[(size_t(pos)*4 + h)*D + ch] = ggml_fp32_to_fp16(k_ref(pos, h, ch));
        sink_host.swap(bad);
    }

    // raw ring: the positions the accessor reads from it, slot = pos % 256
    std::vector<uint16_t> raw_host(size_t(RING) * HKV * D, 0);
    std::vector<char> slot_written(RING, 0);
    for (uint32_t t = G.raw_begin; t < c.used; ++t) {
        slot_written[t % RING] = 1;
        for (uint32_t h = 0; h < HKV; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                raw_host[(size_t(t % RING)*HKV + h)*D + ch] = ggml_fp32_to_fp16(k_ref(t, h, ch));
    }

    if (std::strcmp(mutate, "stale") == 0) {
        // Negative control: ring slots the valid window did not write hold an
        // earlier chunk's K in a real run. Fill them with huge finite values. A
        // correct accessor never lets them into the softmax: their mask columns
        // are -inf. Slots the window did write are left alone, or the control
        // would corrupt valid positions.
        uint32_t n = 0;
        for (uint32_t s = 0; s < RING; ++s) {
            if (slot_written[s]) continue;
            ++n;
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    raw_host[(size_t(s)*HKV + h)*D + ch] =
                        ggml_fp32_to_fp16(20000.0f * hash_pm1(s + 99, h + 17, ch + 3));
        }
        std::printf("  mode stale: %u never-written ring slot(s) filled with |x| <= 20000\n", n);
    }

    // pack source: the stage is [D, n_tokens, H_kv] contiguous (a permute+cont
    // of [D, H_kv, n_tokens]), so element (c, t, h) is at c + t*D + h*D*n_tokens.
    std::vector<uint16_t> stage_host(size_t(D) * (c.used + 1) * HKV, 0);
    auto fill_stage = [&](uint32_t shift) {
        for (uint32_t t = 0; t <= c.used; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    stage_host[size_t(ch) + size_t(t)*D + size_t(h)*D*(c.used + 1)] =
                        ggml_fp32_to_fp16(k_ref(t + shift, h, ch));
    };
    fill_stage(0);

    // position-major copies for the carry-path pack check: the group-0 head
    // (positions 32..127) and the first 32 rows of the completing ubatch
    // (positions 128..159), exactly the two pieces src/llama-kv-cache-kitty.h
    // concatenates for a group that started in an earlier ubatch.
    std::vector<uint16_t> carry_host(size_t(128)*HKV*96, 0);
    std::vector<uint16_t> span_host(size_t(128)*HKV*32, 0);
    for (uint32_t t = 0; t < 128; ++t) {
        const uint32_t pos = 32 + t;
        std::vector<uint16_t> & dst = t < 96 ? carry_host : span_host;
        const uint32_t row = t < 96 ? t : t - 96;
        for (uint32_t h = 0; h < HKV; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                dst[(size_t(h)*D + ch) + size_t(row)*128*HKV] = ggml_fp32_to_fp16(k_ref(pos, h, ch));
    }

    // v cache, [t][h][c]
    std::vector<uint16_t> v_host(size_t(c.kv) * HKV * D, 0);
    for (uint32_t t = 0; t < c.kv; ++t)
        for (uint32_t h = 0; h < HKV; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                v_host[(size_t(t)*HKV + h)*D + ch] = ggml_fp32_to_fp16(v_ref(t, h, ch));

    // KITTY_V pack source: [D, used, H_kv], element (c, t, h) at c + t*D + h*D*used.
    std::vector<uint16_t> v_stage_host(size_t(D) * c.used * HKV, 0);
    if (kitty_v) {
        for (uint32_t t = 0; t < c.used; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    v_stage_host[size_t(ch) + size_t(t)*D + size_t(h)*D*c.used] =
                        ggml_fp32_to_fp16(v_ref(t, h, ch));
    }

    // q: positions used-nq .. used-1 (a final prefill chunk or a decode step)
    std::vector<int64_t> qpos(c.nq);
    for (uint32_t i = 0; i < c.nq; ++i) qpos[i] = int64_t(c.used) - int64_t(c.nq) + int64_t(i);

    std::vector<float> q_host(size_t(c.nq)*HQ*D);
    for (uint32_t i = 0; i < c.nq; ++i)
        for (uint32_t h = 0; h < HQ; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                q_host[(size_t(i)*HQ + h)*D + ch] = q_ref(uint32_t(qpos[i]), h, ch);

    // mask, as llama_kv_cache::set_input_attn_mask writes it
    std::vector<uint16_t> mask_host(size_t(c.nq)*c.kv);
    for (uint32_t i = 0; i < c.nq; ++i)
        for (uint32_t t = 0; t < c.kv; ++t)
            mask_host[size_t(i)*c.kv + t] =
                (int64_t(t) <= qpos[i]) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);

    if (std::strcmp(mutate, "mask_keep") == 0) {
        // Mutation for the mask: keep every column instead of dropping the
        // future / uncached ones.
        std::fill(mask_host.begin(), mask_host.end(), ggml_fp32_to_fp16(0.0f));
        std::printf("  mode mask_keep: every mask column kept (no -inf)\n");
    }

    // F16 control K: same values, dense [t][h][c]
    std::vector<uint16_t> k16_host;
    if (!kitty) {
        k16_host.assign(size_t(c.kv)*HKV*D, 0);
        for (uint32_t t = 0; t < c.kv; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    k16_host[(size_t(t)*HKV + h)*D + ch] = ggml_fp32_to_fp16(k_ref(t, h, ch));
    }

    // ---- upload ----------------------------------------------------------
    ggml_backend_tensor_set(L.q_pre, q_host.data(), 0, q_host.size()*4);
    if (kitty_v) {
        ggml_backend_tensor_set(L.v_stage, v_stage_host.data(), 0, v_stage_host.size()*2);
        // Unwritten V blocks stay zero, so a stale read decodes as 0.
        const std::vector<uint8_t> zero_v(ggml_nbytes(L.v_store), 0);
        ggml_backend_tensor_set(L.v_store, zero_v.data(), 0, zero_v.size());
    } else {
        ggml_backend_tensor_set(L.v, v_host.data(), 0, v_host.size()*2);
    }
    ggml_backend_tensor_set(L.mask,  mask_host.data(), 0, mask_host.size()*2);
    if (kitty) {
        ggml_backend_tensor_set(L.k_sink,  sink_host.data(),  0, sink_host.size()*2);
        ggml_backend_tensor_set(L.k_raw,   raw_host.data(),   0, raw_host.size()*2);
        ggml_backend_tensor_set(L.k_stage, stage_host.data(), 0, stage_host.size()*2);
        if (L.k_carry) {
            ggml_backend_tensor_set(L.k_carry, carry_host.data(), 0, carry_host.size()*2);
            ggml_backend_tensor_set(L.k_span,  span_host.data(),  0, span_host.size()*2);
        }
        // Unwritten page slots are zero, so a stale-page read decodes as 0
        // instead of whatever was in the allocation.
        const std::vector<uint8_t> zero_pages(ggml_nbytes(L.k_pages), 0);
        ggml_backend_tensor_set(L.k_pages, zero_pages.data(), 0, zero_pages.size());
    } else {
        ggml_backend_tensor_set(L.k16, k16_host.data(), 0, k16_host.size()*2);
    }

    // ---- phase A: clean pack, read the pages back ------------------------
    std::vector<uint8_t> pages_back;
    if (kitty) {
        ggml_cgraph * gfA = ggml_new_graph(ctx);
        for (ggml_tensor * p : L.pack) ggml_build_forward_expand(gfA, p);
        const ggml_status stA = ggml_backend_graph_compute(backend, gfA);
        if (stA != GGML_STATUS_SUCCESS) {
            std::printf("FAIL: pack compute kv=%u used=%u status=%d\n", c.kv, c.used, int(stA));
            ++failures;
            ggml_backend_buffer_free(L.k_pages->buffer);
            ggml_free(ctx);
            return R;
        }

        pages_back.resize(ggml_nbytes(L.k_pages));
        ggml_backend_tensor_get(L.k_pages, pages_back.data(), 0, pages_back.size());

        // ---- page address check + reference encoder cross-check ----------
        std::vector<float> khead(size_t(GROUP)*D);
        for (uint32_t p = 0; p < G.n_groups; ++p) {
            size_t   n_diff = 0, n_shader = 0;
            double   max_scr = 0.0, max_ref = 0.0, rms_ref = 0.0;
            size_t   n_byte_diff = 0, n_ref_elems = 0;
            size_t   n_core_diff = 0, n_real = 0, n_tie = 0;
            double   max_core = 0.0;

            for (uint32_t h = 0; h < HKV; ++h) {
                const uint8_t  * page = pages_back.data() + (size_t(p)*HKV + h)*PAGE_BYTES;
                const uint32_t * W    = reinterpret_cast<const uint32_t *>(page);

                // The core's own encoder, fed the reference tokens of this page.
                // The GPU encodes from an F16 stage, so the comparison input has
                // to be F16-rounded too.
                for (uint32_t t = 0; t < GROUP; ++t)
                    for (uint32_t ch = 0; ch < D; ++ch)
                        khead[size_t(t)*D + ch] = f16(k_ref(SINK + p*GROUP + t, h, ch));
                kitty::KittyKPage ref_page;
                const kitty::Status st = kitty::encode_k_page(khead.data(), &ref_page);
                CHECK(st == kitty::OK, "reference page encoder failed on page %u head %u", p, h);
                const uint8_t * core = reinterpret_cast<const uint8_t *>(&ref_page);
                for (size_t b = 0; b < PAGE_BYTES; ++b) if (page[b] != core[b]) ++n_byte_diff;

                for (uint32_t ch = 0; ch < D; ++ch) {
                    for (uint32_t lane = 0; lane < GROUP; ++lane) {
                        const uint32_t pos = SINK + p*GROUP + lane;
                        const float a  = page_from_shader(W, ch, lane);
                        const float b  = page_from_layout(page, ch, lane);
                        const float bc = page_from_layout(core, ch, lane);
                        const float rr = k_ref(pos, h, ch);
                        const double d = std::fabs(double(a) - double(b));
                        if (d != 0.0) ++n_diff;
                        max_scr = std::fmax(max_scr, d);
                        const double dr = std::fabs(double(b) - double(rr));
                        max_ref = std::fmax(max_ref, dr);
                        rms_ref += dr*dr;
                        ++n_shader;
                        max_core = std::fmax(max_core, std::fabs(double(b) - double(bc)));
                        ++n_ref_elems;
                        if (b != bc) {
                            ++n_core_diff;
                            if (page_tie(core, ch, f16(rr))) ++n_tie;
                            else ++n_real;
                        }
                    }
                }
            }
            rms_ref = std::sqrt(rms_ref / double(std::max<size_t>(1, n_shader)));
            std::printf("  page %u (%u..%u): shader-vs-layout %zu/%zu differ (max %.3e) | "
                        "gpu-vs-core %zu/%zu bytes, %zu/%zu elements (%zu exact ties), max|dK| %.3e | "
                        "layout-vs-ref max|dK| %.3e rms %.3e\n",
                        p, SINK + p*GROUP, SINK + (p+1)*GROUP - 1,
                        n_diff, n_shader, max_scr,
                        n_byte_diff, PAGE_BYTES*size_t(HKV),
                        n_core_diff, n_ref_elems, n_tie, max_core,
                        max_ref, rms_ref);
            CHECK(n_diff == 0, "page %u: shader index expressions disagree with the page layout", p);
            CHECK(n_real == 0, "page %u: GPU pack disagrees with the Kitty core encoder "
                  "(%zu element(s) that are not ties)", p, n_real);
        }

        // ---- carry+stage assembly, the path every failing model config uses --
        // src/llama-kv-cache-kitty.h never packs a whole group in one ubatch
        // when ub <= 32: it keeps the group's head in a position-major carry
        // buffer, joins the completing ubatch's tail to it, flips to
        // [c, pos, h] and packs that. Pack the same 96+32 split into the spare
        // page slot and require it to be byte-identical to page 0, which came
        // from the whole-group stage. A layout slip in the concat/permute/cont
        // chain shows up here and nowhere else.
        if (L.pack_carry && G.n_groups < G.n_pages) {
            ggml_cgraph * gfC = ggml_new_graph(ctx);
            ggml_build_forward_expand(gfC, L.pack_carry);
            const ggml_status stC = ggml_backend_graph_compute(backend, gfC);
            CHECK(stC == GGML_STATUS_SUCCESS, "carry-path pack compute failed (%d)", int(stC));
            if (stC == GGML_STATUS_SUCCESS) {
                const size_t off = (size_t) G.n_groups * HKV * PAGE_BYTES;
                std::vector<uint8_t> spare(HKV * PAGE_BYTES, 0);
                ggml_backend_tensor_get(L.k_pages, spare.data(), off, spare.size());

                size_t n_byte = 0, n_el = 0, n_tie_c = 0;
                double max_el = 0.0;
                for (uint32_t h = 0; h < HKV; ++h) {
                    const uint8_t * a = spare.data() + (size_t) h * PAGE_BYTES;
                    const uint8_t * b = pages_back.data() + (size_t) h * PAGE_BYTES;
                    for (size_t i = 0; i < PAGE_BYTES; ++i) if (a[i] != b[i]) ++n_byte;
                    for (uint32_t ch = 0; ch < D; ++ch)
                        for (uint32_t lane = 0; lane < GROUP; ++lane) {
                            const float va = page_from_layout(a, ch, lane);
                            const float vb = page_from_layout(b, ch, lane);
                            if (va != vb) {
                                ++n_el;
                                max_el = std::fmax(max_el, std::fabs(double(va) - double(vb)));
                                if (page_tie(b, ch, f16(k_ref(SINK + lane, h, ch)))) ++n_tie_c;
                            }
                        }
                }
                std::printf("  carry-path pack (96+32 split) -> page %u vs page 0: %zu/%zu bytes, "
                            "%zu/%zu elements differ (%zu ties), max|dK| %.3e%s\n",
                            G.n_groups, n_byte, PAGE_BYTES*size_t(HKV), n_el,
                            size_t(D)*GROUP*HKV, n_tie_c, max_el,
                            std::strcmp(mutate, "carry_bad") == 0
                                ? "   [carry_bad: difference is the expected result]" : "");
                if (std::strcmp(mutate, "carry_bad") == 0) {
                    CHECK(n_el != 0, "carry_bad was not detected: the carry check accepts a wrong assembly");
                } else {
                    CHECK(n_el == 0, "carry-path assembly does not reproduce the whole-group page");
                }
            }
        }

        // ---- pack the offset source for the page_data mutation ----------
        if (std::strcmp(mutate, "page_data") == 0) {
            fill_stage(1);
            ggml_backend_tensor_set(L.k_stage, stage_host.data(), 0, stage_host.size()*2);
            std::printf("  mode page_data: stage carries k_ref(pos+1)\n");
        }

        // ---- stale pages: fill every slot the pack does not write ---------
        if (std::strcmp(mutate, "stale_pages") == 0 && G.n_groups < G.n_pages) {
            std::vector<uint8_t> junk(size_t(G.n_pages - G.n_groups)*HKV*PAGE_BYTES, 0);
            for (uint32_t p = G.n_groups; p < G.n_pages; ++p) {
                for (uint32_t h = 0; h < HKV; ++h) {
                    for (uint32_t t = 0; t < GROUP; ++t)
                        for (uint32_t ch = 0; ch < D; ++ch)
                            khead[size_t(t)*D + ch] = k_ref(SINK + p*GROUP + t + 1, h, ch);
                    kitty::KittyKPage junk_page;
                    kitty::encode_k_page(khead.data(), &junk_page);
                    std::memcpy(junk.data() + ((size_t(p - G.n_groups)*HKV + h))*PAGE_BYTES,
                                &junk_page, PAGE_BYTES);
                }
            }
            ggml_backend_tensor_set(L.k_pages, junk.data(),
                                    (size_t) G.n_groups*HKV*PAGE_BYTES, junk.size());
            std::printf("  mode stale_pages: %u unpacked page slot(s) filled with a wrong page\n",
                        (G.n_pages - G.n_groups)*HKV);
        }

        if (std::strcmp(mutate, "page_g1") == 0 || std::strcmp(mutate, "page_ng2") == 0) {
            const std::vector<uint8_t> zero_pages(ggml_nbytes(L.k_pages), 0);
            ggml_backend_tensor_set(L.k_pages, zero_pages.data(), 0, zero_pages.size());
        }
    }

    // ---- phase A2: pack V, read the blocks back --------------------------
    std::vector<uint8_t> v_back;
    if (kitty_v) {
        ggml_cgraph * gfV = ggml_new_graph(ctx);
        ggml_build_forward_expand(gfV, L.v_pack);
        const ggml_status stV = ggml_backend_graph_compute(backend, gfV);
        if (stV != GGML_STATUS_SUCCESS) {
            std::printf("FAIL: V pack compute kv=%u used=%u status=%d\n", c.kv, c.used, int(stV));
            ++failures;
            ggml_backend_buffer_free(kitty ? L.k_pages->buffer : L.k16->buffer);
            ggml_free(ctx);
            return R;
        }
        v_back.resize(ggml_nbytes(L.v_store));
        ggml_backend_tensor_get(L.v_store, v_back.data(), 0, v_back.size());
    }

    // ---- phase B: flash attention ---------------------------------------
    ggml_cgraph * gfB = ggml_new_graph(ctx);
    if (kitty) {
        const std::vector<ggml_tensor *> & pk = L.pack_alt.empty() ? L.pack : L.pack_alt;
        for (ggml_tensor * p : pk) ggml_build_forward_expand(gfB, p);
    }
    if (kitty_v) ggml_build_forward_expand(gfB, L.v_pack);
    ggml_build_forward_expand(gfB, L.out);
    const ggml_status st = ggml_backend_graph_compute(backend, gfB);
    if (st != GGML_STATUS_SUCCESS) {
        std::printf("FAIL: FA compute kv=%u used=%u nq=%u kitty=%d status=%d\n",
                    c.kv, c.used, c.nq, int(kitty), int(st));
        ++failures;
        ggml_backend_buffer_free(kitty ? L.k_pages->buffer : L.k16->buffer);
        ggml_free(ctx);
        return R;
    }

    std::vector<float> got(size_t(c.nq)*HQ*D);
    ggml_backend_tensor_get(L.out, got.data(), 0, got.size()*4);

    // ---- oracles ---------------------------------------------------------
    // Existing modes keep the two double-precision oracles. The cm1 mode uses
    // kitty::ref_attention_full, which reads the packed V through v_words,
    // v_params and v_quant_end instead of a new decoder.
    std::vector<double> oracle_out(got.size(), 0.0);

    if (!full_oracle) {
        std::vector<double> v_dense(size_t(c.used)*HKV*D);
        for (uint32_t t = 0; t < c.used; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    v_dense[(size_t(t)*HKV + h)*D + ch] = f16(v_ref(t, h, ch));

        // (a) reference K, F16-rounded the way the cache stores sink/ring
        std::vector<double> k_refd(size_t(c.used)*HKV*D);
        for (uint32_t t = 0; t < c.used; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    k_refd[(size_t(t)*HKV + h)*D + ch] = f16(k_ref(t, h, ch));

        // (b) what the GPU is supposed to read: F16 in sink/ring, page bytes decoded
        // with the published layout in the page range
        std::vector<double> k_dec = k_refd;
        if (kitty) {
            for (uint32_t p = 0; p < G.pages_read; ++p) {
                for (uint32_t h = 0; h < HKV; ++h) {
                    const uint8_t * page = pages_back.data() + (size_t(p)*HKV + h)*PAGE_BYTES;
                    for (uint32_t lane = 0; lane < GROUP; ++lane) {
                        const uint32_t pos = SINK + p*GROUP + lane;
                        if (pos >= c.used) continue;
                        for (uint32_t ch = 0; ch < D; ++ch)
                            k_dec[(size_t(pos)*HKV + h)*D + ch] = page_from_layout(page, ch, lane);
                    }
                }
            }
        }

        std::vector<double> ref_b, ref_a;
        ref_attention(c, qpos, q_host, k_dec,   v_dense, ref_b);
        ref_attention(c, qpos, q_host, k_refd,  v_dense, ref_a);
        oracle_out = ref_b;

        for (uint32_t i = 0; i < c.nq; ++i)
            for (uint32_t h = 0; h < HQ; ++h)
                for (uint32_t ch = 0; ch < D; ++ch) {
                    const size_t idx = (size_t(i)*HQ + h)*D + ch;
                    R.maxabs_ref = std::fmax(R.maxabs_ref, std::fabs(double(got[idx]) - ref_a[idx]));
                    R.gap        = std::fmax(R.gap,        std::fabs(ref_a[idx] - ref_b[idx]));
                }
    } else {
        kitty::FullAttentionLayout lay{};
        lay.n_tokens     = c.used;
        lay.n_heads_kv   = HKV;
        lay.sink_end     = kitty ? SINK : 0;
        lay.window_begin = kitty ? G.raw_begin : 0;
        // V is quantized exactly where K is paged. Without K pages there is no
        // page range, so the oracle takes V from v_raw (F16 of the packed row).
        lay.v_quant_end  = (kitty && kitty_v) ? lay.window_begin : lay.sink_end;

        std::vector<uint16_t> k_window;
        if (kitty) {
            lay.k_sink  = sink_host.data();
            lay.k_pages = reinterpret_cast<const kitty::KittyKPage *>(pages_back.data());
            k_window.resize(size_t(c.used - lay.window_begin)*HKV*D, 0);
            for (uint32_t t = lay.window_begin; t < c.used; ++t)
                for (uint32_t h = 0; h < HKV; ++h)
                    for (uint32_t ch = 0; ch < D; ++ch)
                        k_window[((size_t(t - lay.window_begin)*HKV + h))*D + ch] =
                            ggml_fp32_to_fp16(k_ref(t, h, ch));
            lay.k_window = k_window.data();
        } else {
            lay.k_window = k16_host.data();
        }

        const uint32_t * VW = v_back.empty() ? nullptr : reinterpret_cast<const uint32_t *>(v_back.data());
        auto vblk = [&](uint32_t t, uint32_t h) -> const uint32_t * {
            return VW + (size_t(t)*HKV + h)*KITTY_V_WORDS;
        };

        std::vector<uint32_t> v_words;
        std::vector<uint16_t> v_params;
        std::vector<uint16_t> v_raw(size_t(c.used)*HKV*D, 0);
        const uint32_t n_vq = lay.v_quant_end - lay.sink_end;
        if (n_vq > 0) {
            v_words.assign(size_t(n_vq)*HKV*8, 0);
            v_params.assign(size_t(n_vq)*HKV*2, 0);
            for (uint32_t t = lay.sink_end; t < lay.v_quant_end; ++t)
                for (uint32_t h = 0; h < HKV; ++h) {
                    const size_t i = size_t(t - lay.sink_end)*HKV + h;
                    std::memcpy(&v_words[i*8], vblk(t, h), 8*4);
                    v_params[i*2 + 0] = uint16_t(vblk(t, h)[KITTY_V_WORDS - 1u] & 0xffffu);
                    v_params[i*2 + 1] = uint16_t(vblk(t, h)[KITTY_V_WORDS - 1u] >> 16);
                }
            lay.v_words  = v_words.data();
            lay.v_params = v_params.data();
        }
        for (uint32_t t = 0; t < c.used; ++t)
            for (uint32_t h = 0; h < HKV; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    v_raw[(size_t(t)*HKV + h)*D + ch] = kitty_v
                        ? ggml_fp32_to_fp16(v_from_layout(vblk(t, h), ch))
                        : v_host[(size_t(t)*HKV + h)*D + ch];
        lay.v_raw = v_raw.data();

        std::vector<float> ref_full(got.size(), 0.0f);
        kitty::Error kerr{};
        const kitty::Status ost = kitty::ref_attention_full(lay, HQ, c.nq, qpos.data(),
                1.0f / std::sqrt(float(D)), q_host.data(), ref_full.data(), &kerr);
        CHECK(ost == kitty::OK, "ref_attention_full failed (%d) at kv=%u used=%u",
              int(ost), c.kv, c.used);
        for (size_t i = 0; i < oracle_out.size(); ++i) oracle_out[i] = double(ref_full[i]);
    }

    double l2 = 0.0, rl2 = 0.0;
    for (uint32_t i = 0; i < c.nq; ++i) {
        double qmax = 0.0;
        for (uint32_t h = 0; h < HQ; ++h) {
            for (uint32_t ch = 0; ch < D; ++ch) {
                const size_t idx = (size_t(i)*HQ + h)*D + ch;
                const double g = double(got[idx]);
                const double e = oracle_out[idx];
                const double d = std::fabs(g - e);
                R.per_head[h] = std::fmax(R.per_head[h], d);
                qmax = std::fmax(qmax, d);
                l2 += d*d;
                rl2 += e*e;
            }
        }
        if (verbose) std::printf("    qpos=%lld self max abs = %.9g\n", (long long) qpos[i], qmax);
    }
    R.maxabs = 0.0;
    for (uint32_t h = 0; h < HQ; ++h) R.maxabs = std::fmax(R.maxabs, R.per_head[h]);

    if (verbose) {
        for (uint32_t h = 0; h < HQ; ++h) {
            std::printf("    h%02u %.3e%s", h, R.per_head[h], (h % 4 == 3) ? "\n" : "  ");
        }
        std::printf("  self max abs = %.9g   rel L2 = %.9g   ref max abs = %.9g   cpu gap = %.9g\n",
                    R.maxabs, std::sqrt(l2/(rl2 + 1e-30)), R.maxabs_ref, R.gap);
    }

    ggml_backend_buffer_free(kitty ? L.k_pages->buffer : L.k16->buffer);
    ggml_free(ctx);
    (void) clean;
    return R;
}

// A mutation can only be detected where the region (or page, or mask column) it
// moves is actually read.
static bool mutation_relevant(const Case & c, const Geom & G, const char * mode) {
    if (std::strcmp(mode, "raw_off")   == 0) return c.used > SINK;
    if (std::strcmp(mode, "raw_len")   == 0) return G.raw_begin > SINK;   // ring would start early
    if (std::strcmp(mode, "mask_keep") == 0) return c.used < c.kv || c.nq > 1;
    if (std::strcmp(mode, "page_g1")   == 0 ||
        std::strcmp(mode, "page_data") == 0) return G.pages_read > 0;
    if (std::strcmp(mode, "page_ng2")  == 0) return G.pages_read > 1;
    return true;   // sink_off, sink_h4, controls
}

int main(int argc, char ** argv) {
    const char * mutate = (argc > 1) ? argv[1] : "none";
    const char * must_fail[] = { "sink_off", "raw_off", "raw_len", "sink_h4", "mask_keep",
                                 "page_g1", "page_ng2", "page_data" };
    const char * must_pass[] = { "none", "stale", "stale_pages", "carry_bad", "cm1" };
    bool known = false, expect_fail = false;
    for (const char * m : must_fail) { if (std::strcmp(m, mutate) == 0) { known = true; expect_fail = true; } }
    for (const char * m : must_pass) { if (std::strcmp(m, mutate) == 0) { known = true; } }
    if (!known) {
        std::printf("usage: %s [none|stale|stale_pages|carry_bad|cm1|sink_off|raw_off|raw_len|sink_h4|mask_keep|"
                    "page_g1|page_ng2|page_data] [kv:used:nq ...]\n", argv[0]);
        return 2;
    }
    const bool cm1_mode = std::strcmp(mutate, "cm1") == 0;

    // The cm1 mode pins the path, so a silent scalar fallback aborts instead of
    // passing. Set before any graph runs; the backend reads it once.
    if (cm1_mode) {
#ifdef _WIN32
        _putenv_s("GGML_VK_FA_PATH", "cm1");
#else
        setenv("GGML_VK_FA_PATH", "cm1", 1);
#endif
    }

    // The failing model runs: same cache capacities and ubatch sizes, with
    // used at the point where the accessor must read a packed page.
    std::vector<Case> cases = {
        { 512, 352, 32 }, { 512, 352, 1 },
        { 512, 512, 32 }, { 512, 512, 1 },
        { 288, 288, 32 },
        { 416, 416, 32 },
    };
    if (cm1_mode) {
        // Production prefill row count with every region live: sink, ring and
        // packed pages are all read. The small cases read no packed page: the
        // F16 sink covers 0..31 and the F16 ring covers the rest. nq cannot
        // exceed used, so 512 rows are impossible below kv=512.
        cases = {
            { 32, 32, 32 },
            { 64, 64, 32 }, { 64, 64, 64 },
            { 160, 160, 32 }, { 160, 160, 160 },
            { 512, 352, 32 }, { 512, 512, 32 },
            { 288, 288, 32 }, { 416, 416, 32 },
            { 2048, 2048, 32 }, { 2048, 2048, 512 },
        };
    }
    if (argc > 2) {
        cases.clear();
        for (int i = 2; i < argc; ++i) {
            Case c;
            if (std::sscanf(argv[i], "%u:%u:%u", &c.kv, &c.used, &c.nq) != 3) {
                std::printf("bad case '%s', expected kv:used:nq\n", argv[i]);
                return 2;
            }
            cases.push_back(c);
        }
    }

    ggml_backend_load_all();

    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(d);
        std::printf("device[%zu]: %s type=%d\n", i, nm, int(ggml_backend_dev_type(d)));
        if (!vk_dev && nm && std::strstr(nm, "Vulkan")) vk_dev = d;
    }
    // 77 is the CTest skip convention: no Vulkan device is an environment gap,
    // not a regression (see SKIP_RETURN_CODE in tools/CMakeLists.txt).
    if (!vk_dev) { std::printf("SKIP: no Vulkan device\n"); return 77; }

    ggml_backend_t vk = ggml_backend_dev_init(vk_dev, nullptr);
    if (!vk) { std::printf("FAIL: backend init\n"); return 1; }

    std::printf("\n=== Kitty K accessor incl. packed pages: mode=%s, device=%s ===\n",
                mutate, ggml_backend_dev_name(vk_dev));

    int n_expect_pass = 0, n_pass = 0;
    int n_relevant = 0, n_detected = 0;
    for (const Case & c : cases) {
        const Geom G = geom(c);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "kv=%u used=%u nq=%u", c.kv, c.used, c.nq);
        std::printf("-- %s: %u packed page(s), %u read, raw window [%u,%u)\n",
                    tag, G.n_groups, G.pages_read, G.raw_begin, c.used);

        if (cm1_mode) {
            // Same shape, three K/V splits. All must run the cm1 path (the hook
            // aborts otherwise) and all are compared against ref_attention_full.
            struct Variant { bool k; bool v; const char * name; };
            const Variant variants[] = {
                { true,  false, "K-only" },
                { false, true,  "V-only" },
                { true,  true,  "K+V"    },
            };
            for (const Variant & var : variants) {
                Result R = run_case(vk, c, var.k, var.v, "none", false, true);
                const bool pass = R.maxabs < TOL_CM1;
                std::printf("%-28s %-6s cm1 self max abs = %.9g  %s\n",
                            tag, var.name, R.maxabs, pass ? "PASS" : "FAIL");
                ++n_expect_pass;
                if (pass) ++n_pass;
                else ++failures;
            }
            std::printf("\n");
            continue;
        }
        // Control: identical shape, stock F16 K.
        {
            Result R = run_case(vk, c, /*kitty*/ false, /*kitty_v*/ false, "none", false, false);
            std::printf("%-28s F16   self max abs = %.9g  %s\n", tag, R.maxabs,
                        R.maxabs < TOL ? "PASS" : "FAIL");
            ++n_expect_pass;
            if (R.maxabs < TOL) ++n_pass;
            else ++failures;
        }
        // Under test.
        {
            const bool verbose = std::strcmp(mutate, "none") == 0 ||
                                 std::strcmp(mutate, "stale") == 0 ||
                                 std::strcmp(mutate, "stale_pages") == 0;
            Result R = run_case(vk, c, /*kitty*/ true, /*kitty_v*/ false, mutate, verbose, false);
            const bool pass = R.maxabs < TOL;
            const bool relevant = mutation_relevant(c, G, mutate);
            std::printf("%-28s KITTY self max abs = %.9g  %s   (vs reference-K: %.9g, cpu gap %.9g)%s\n",
                        tag, R.maxabs, pass ? "PASS" : "FAIL", R.maxabs_ref, R.gap,
                        relevant ? "" : "  (mutation not applicable to this case)");
            if (!expect_fail) {
                ++n_expect_pass;
                if (pass) ++n_pass;
                else ++failures;
            } else if (!relevant) {
                // nothing to detect here
            } else {
                ++n_relevant;
                if (pass) {
                    std::printf("FAIL: mutation '%s' was not detected at %s\n", mutate, tag);
                    ++failures;
                } else {
                    ++n_detected;
                }
            }
        }
        std::printf("\n");
    }

    if (expect_fail && n_detected == 0) {
        std::printf("FAIL: mutation '%s' was not detected by any case (%d applicable)\n",
                    mutate, n_relevant);
        ++failures;
    }

    std::printf("=== summary mode=%s: %d/%d comparisons pass as expected, %d failures ===\n",
                mutate, n_pass, n_expect_pass, failures);
    if (expect_fail) {
        std::printf("    mutation detected in %d of %d applicable cases\n", n_detected, n_relevant);
    }
    std::printf("RESULT: %s\n", failures == 0 ? "PASS" : "FAIL");

    ggml_backend_free(vk);
    return failures == 0 ? 0 : 1;
}
