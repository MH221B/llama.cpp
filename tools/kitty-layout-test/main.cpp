// Kitty K storage-contract test.
//
// Independent of tools/kitty-fa-test: this tool validates the exact allocation
// a real cache will hand to flash attention, in the order the cache creates it:
//
//   [ k_pages  GGML_TYPE_KITTY [128, H, page_slots] ][ k = view of k_pages ]
//   [ k_sink   F16 [128*H, 32] ][ k_raw F16 [128*H, 256] ]
//
// K is written the way the cache writes it: sink rows, raw-ring rows, and
// completed 128-token groups packed by ggml_kitty_pack from a contiguous
// [128, n_tokens, H] F16 stage built with ggml_cont(ggml_permute(k_cur,...)).
// Flash attention then runs through ggml and is compared with the independent
// CPU oracle (kitty::ref_attention_full) over the same stored bytes.
//
// The region offsets are taken from the *allocated pointers*, never derived
// from ggml_nbytes(k): the KV view is shorter than the page extent, so a
// derived offset lands inside the packed pages.
//
// Contract deviations found by this tool are printed as FINDING lines. They are
// measured, not worked around: the only shape the tool adds is a FA-shaped view
// (k_fa) painted over the identical byte range, because the literal view's
// dimensions cannot be handed to ggml_flash_attn_ext at all.
//
// Mutations (argv[1]) prove the test is sensitive to the addressing it names:
//   none | sink_off | raw_off | raw_slot | raw_slot_all
//     sink_off : sink_off - 512 bytes passed to the accessor
//     raw_off  : raw_off  - 512 bytes passed to the accessor
//     raw_slot : one raw position (raw_begin) written at slot+1
//     raw_slot_all : every raw position written at slot+1 (same class, whole
//                    ring; supplementary, because one key in ~300 moves the
//                    softmax output by less than the 2e-2 threshold)
// Mutations change only the bytes uploaded to the accessor; the oracle always
// reads the correct layout. The negative direction keeps every read inside the
// allocation, so a failure measures address decoding and not a device fault.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "kitty_format.h"
#include "kitty_ref_attn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint32_t D     = 128;
static constexpr uint32_t H     = 2;     // KV heads
static constexpr uint32_t SINK  = 32;
static constexpr uint32_t RING  = 256;
static constexpr uint32_t G     = 128;
static constexpr uint32_t NQ    = 4;
static constexpr uint32_t BOOST = 16;

static constexpr size_t PAGE_BYTES = 5248;
static constexpr size_t SINK_BYTES = size_t(SINK) * 128 * 2;   // one head
static constexpr size_t RAW_BYTES  = size_t(RING) * 128 * 2;   // one head

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

// Deterministic, position-uncorrelated input: with smooth data a one-position
// addressing error barely moves the result.
static uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
static float hash_pm1(uint32_t a, uint32_t b, uint32_t c) {
    return float(hash32(a, b, c) & 0xFFFFFFu) / float(0x7FFFFFu) - 1.0f;
}
static float k_value(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 1, h + 3, c + 7) * ((c % 17 == 0) ? 7.0f : 1.0f);
}
static float v_value(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 11, h + 5, c + 2);
}

struct Case {
    uint32_t kv         = 0;   // positions handed to attention
    uint32_t page_slots = 0;   // ne[2] of k_pages: packed token slots (multiple of 128)
    uint32_t n_groups   = 0;   // complete groups that are packed
    uint32_t raw_begin  = 0;
    uint32_t raw_len    = 0;
};

// Same rule as the existing FA tool: pack every complete group except the last,
// and serve that group (plus any partial tail) from the raw ring.
static Case make_case(uint32_t kv) {
    Case c;
    c.kv         = kv;
    c.page_slots = (kv + G - 1) / G * G;
    c.n_groups   = (kv - SINK) / G - 1;
    c.raw_begin  = SINK + c.n_groups * G;
    c.raw_len    = kv - c.raw_begin;
    return c;
}

struct Layout {
    ggml_tensor * k_pages = nullptr;
    ggml_tensor * k       = nullptr;   // literal contract view
    ggml_tensor * k_fa    = nullptr;   // FA-shaped view over the same bytes
    ggml_tensor * k_sink  = nullptr;
    ggml_tensor * k_raw   = nullptr;
    ggml_tensor * k_cur   = nullptr;
    ggml_tensor * stage   = nullptr;
    ggml_tensor * pack    = nullptr;
    ggml_tensor * v       = nullptr;
    ggml_tensor * q       = nullptr;
    ggml_tensor * mask    = nullptr;
    ggml_tensor * kt      = nullptr;
    ggml_tensor * out     = nullptr;
};

// The storage exactly as specified: one context, created in this order.
static Layout make_storage(ggml_context * ctx, const Case & c) {
    Layout L;
    L.k_pages = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY, 128, H, c.page_slots);
    L.k       = ggml_view_3d(ctx, L.k_pages, 128*H, c.kv, 1,
                             size_t(41)*H, size_t(41)*H*c.kv, 0);
    // Same bytes, stride and extent (41*H*n_kv), but the dimensions the FA
    // builder requires before its permute(0,2,1,3): [D, H, n_kv].
    L.k_fa    = ggml_view_3d(ctx, L.k_pages, 128, H, c.kv,
                             41, size_t(41)*H, 0);
    L.k_sink  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*H, SINK);
    L.k_raw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128*H, RING);
    return L;
}

static void add_pack(ggml_context * ctx, Layout & L, const Case & c) {
    if (c.n_groups == 0) {
        return;
    }
    const uint32_t n_pack = c.n_groups * G;
    L.k_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, H, n_pack);
    L.stage = ggml_cont(ctx, ggml_permute(ctx, L.k_cur, 0, 2, 1, 3));
    ggml_tensor * pages = ggml_reshape_3d(ctx, L.k_pages, 128, c.page_slots, H);
    L.pack  = ggml_kitty_pack(ctx, L.stage, pages, 0, 0, c.n_groups, BOOST);
}

static void add_attention(ggml_context * ctx, Layout & L, const Case & c) {
    L.v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, c.kv, H, 1);
    L.q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NQ, H, 1);
    L.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.kv, NQ, 1, 1);
    L.kt   = ggml_permute(ctx, L.k_fa, 0, 2, 1, 3);
    L.out  = ggml_flash_attn_ext(ctx, L.q, L.kt, L.v, L.mask,
                                 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
}

static uint32_t off_bytes(const void * base, const void * p) {
    return uint32_t(uintptr_t(p) - uintptr_t(base));
}

// The three assertions the contract makes about the allocator's placement.
static void check_regions(const Layout & L, const Case & c, uint32_t * sink_off, uint32_t * raw_off) {
    const size_t buf_size = ggml_backend_buffer_get_size(L.k_pages->buffer);
    const size_t page_extent = size_t(c.n_groups) * H * PAGE_BYTES;

    *sink_off = off_bytes(L.k->data, L.k_sink->data);
    *raw_off  = off_bytes(L.k->data, L.k_raw->data);

    std::printf("  pages nbytes=%llu (page extent used=%llu) buffer=%llu\n",
                (unsigned long long) ggml_nbytes(L.k_pages),
                (unsigned long long) page_extent,
                (unsigned long long) buf_size);
    std::printf("  nbytes(k)=%llu  sink_off=%u raw_off=%u  (sink gap after pages=%lld)\n",
                (unsigned long long) ggml_nbytes(L.k),
                *sink_off, *raw_off,
                (long long) (int64_t(*sink_off) - int64_t(ggml_nbytes(L.k))));

    CHECK(*sink_off > 0 && *sink_off < buf_size, "sink_off=%u out of buffer bounds", *sink_off);
    CHECK(*raw_off  > 0 && *raw_off  < buf_size, "raw_off=%u out of buffer bounds",  *raw_off);
    CHECK(*sink_off % 4 == 0, "sink_off=%u is not 4-byte aligned", *sink_off);
    CHECK(*raw_off  % 4 == 0, "raw_off=%u is not 4-byte aligned",  *raw_off);
    CHECK(*sink_off >= page_extent,
          "sink_off=%u overlaps the packed page extent %llu",
          *sink_off, (unsigned long long) page_extent);
    CHECK(*raw_off >= *sink_off + SINK_BYTES * H,
          "raw_off=%u overlaps the sink region", *raw_off);
    CHECK(size_t(*raw_off) + RAW_BYTES * H <= buf_size,
          "raw region end %llu exceeds the buffer",
          (unsigned long long) (size_t(*raw_off) + RAW_BYTES * H));
}

// Shape checks that do not abort: GGML_ASSERTs in the builders/compute path
// would kill the process, so the failing predicates are printed instead.
static void report_shape_findings(ggml_context * ctx, const Layout & L, const Case & c) {
    ggml_tensor * kt_lit = ggml_permute(ctx, L.k, 0, 2, 1, 3);

    std::printf("  literal k         ne=[%lld,%lld,%lld] nb=[%zu,%zu,%zu] nbytes=%llu\n",
                (long long) L.k->ne[0], (long long) L.k->ne[1], (long long) L.k->ne[2],
                L.k->nb[0], L.k->nb[1], L.k->nb[2],
                (unsigned long long) ggml_nbytes(L.k));
    std::printf("  literal k permuted ne=[%lld,%lld,%lld]  (FA needs [128,%u,%u])\n",
                (long long) kt_lit->ne[0], (long long) kt_lit->ne[1], (long long) kt_lit->ne[2],
                c.kv, H);
    std::printf("  fa view            ne=[%lld,%lld,%lld]  data delta vs literal k=%lld, nbytes=%llu\n",
                (long long) L.k_fa->ne[0], (long long) L.k_fa->ne[1], (long long) L.k_fa->ne[2],
                (long long) (int64_t(uintptr_t(L.k_fa->data)) - int64_t(uintptr_t(L.k->data))),
                (unsigned long long) ggml_nbytes(L.k_fa));

    const bool can_mul = kt_lit->ne[0] == L.q->ne[0] && kt_lit->ne[1] == L.q->ne[1] &&
                         L.q->ne[2] % kt_lit->ne[2] == 0 && L.q->ne[3] == kt_lit->ne[3];
    std::printf("  ggml_can_mul_mat(literal kt, q)=%d  nek0=%lld neq0=%lld  nek1=%lld neq1(v)=%lld\n",
                int(can_mul),
                (long long) kt_lit->ne[0], (long long) L.q->ne[0],
                (long long) kt_lit->ne[1], (long long) L.v->ne[1]);
    CHECK(!can_mul, "literal view unexpectedly usable as FA input");

    std::printf("  pack guards: k_pages ne[1]=%lld ne[2]=%lld | pack needs ne[1]%%128==0 and ne[2]==H(%u)\n",
                (long long) L.k_pages->ne[1], (long long) L.k_pages->ne[2], H);
    std::printf("  page stride of literal k nb[2]=%zu; one page is %zu bytes\n",
                L.k->nb[2], size_t(H) * PAGE_BYTES);
}

// ---------------------------------------------------------------------------
// CPU pass: the contract's allocation, host pointers, and the CPU FA verdict.
// ---------------------------------------------------------------------------
static bool cpu_fa_supported = false;

static void run_cpu_pass(ggml_backend_t cpu, uint32_t kv) {
    const Case c = make_case(kv);

    ggml_context * ctx = ggml_init({ 64u * 1024u * 1024u, nullptr, /* no_alloc */ true });
    Layout L = make_storage(ctx, c);
    add_attention(ctx, L, c);

    if (!ggml_backend_alloc_ctx_tensors(ctx, cpu)) {
        std::printf("FAIL: cpu alloc_ctx_tensors kv=%u\n", kv);
        ++failures;
        ggml_free(ctx);
        return;
    }

    std::printf("[cpu] kv=%u page_slots=%u groups=%u raw_begin=%u raw_len=%u\n",
                kv, c.page_slots, c.n_groups, c.raw_begin, c.raw_len);
    uint32_t sink_off = 0, raw_off = 0;
    check_regions(L, c, &sink_off, &raw_off);
    report_shape_findings(ctx, L, c);

    cpu_fa_supported = ggml_backend_supports_op(cpu, L.out);
    std::printf("[cpu] ggml_backend_supports_op(FLASH_ATTN_EXT with KITTY K)=%d\n",
                int(cpu_fa_supported));

    // Literal host writes with the contract's element formulas.
    uint16_t * sink_buf = reinterpret_cast<uint16_t *>(L.k_sink->data);
    uint16_t * raw_buf  = reinterpret_cast<uint16_t *>(L.k_raw->data);
    for (uint32_t pos = 0; pos < SINK; ++pos)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                sink_buf[pos*(128*H) + h*128 + ch] = ggml_fp32_to_fp16(k_value(pos, h, ch));
    for (uint32_t t = c.raw_begin; t < c.kv; ++t) {
        const uint32_t slot = t % RING;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                raw_buf[slot*(128*H) + h*128 + ch] = ggml_fp32_to_fp16(k_value(t, h, ch));
    }
    const uint32_t probe_pos = 7, probe_slot = c.raw_begin % RING;
    CHECK(ggml_fp16_to_fp32(sink_buf[probe_pos*(128*H) + 1*128 + 5]) ==
              ggml_fp16_to_fp32(ggml_fp32_to_fp16(k_value(probe_pos, 1, 5))),
          "cpu sink write at (pos*(128*H)+h*128+c) is not readable at the accessor's index");
    CHECK(ggml_fp16_to_fp32(raw_buf[probe_slot*(128*H) + 0*128 + 9]) ==
              ggml_fp16_to_fp32(ggml_fp32_to_fp16(k_value(c.raw_begin, 0, 9))),
          "cpu raw write at (slot*(128*H)+h*128+c) is not readable at the accessor's index");
    std::printf("[cpu] memcpy writes ok: %u sink elements, %u raw elements\n",
                SINK*H*D, (c.kv - c.raw_begin)*H*D);

    ggml_backend_buffer_free(L.k_pages->buffer);
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// Backend pass: pack, flash attention, oracle comparison.
// ---------------------------------------------------------------------------
static double run_backend_case(ggml_backend_t backend, uint32_t kv,
                               const char * mutate, bool * ok) {
    const Case c = make_case(kv);
    *ok = false;

    ggml_context * ctx = ggml_init({ 256u * 1024u * 1024u, nullptr, /* no_alloc */ true });
    Layout L = make_storage(ctx, c);
    add_pack(ctx, L, c);
    add_attention(ctx, L, c);

    if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        std::printf("FAIL: alloc_ctx_tensors kv=%u\n", kv);
        ++failures;
        ggml_free(ctx);
        return 0.0;
    }

    std::printf("kv=%u page_slots=%u groups=%u raw_begin=%u raw_len=%u\n",
                kv, c.page_slots, c.n_groups, c.raw_begin, c.raw_len);
    uint32_t sink_off = 0, raw_off = 0;
    check_regions(L, c, &sink_off, &raw_off);

    // Region offsets come from the pointers. Mutations move them by 512 B.
    uint32_t sink_reg = sink_off;
    uint32_t raw_reg  = raw_off;
    if (std::strcmp(mutate, "sink_off") == 0) sink_reg = sink_off - 512;
    if (std::strcmp(mutate, "raw_off")  == 0) raw_reg  = raw_off  - 512;
    ggml_kitty_set_regions(L.k_fa, sink_reg, raw_reg, c.raw_len);
    ggml_kitty_copy_regions(L.kt, L.k_fa);

    uint32_t so = 0, ro = 0, rl = 0;
    CHECK(ggml_kitty_get_regions(L.kt, &so, &ro, &rl) &&
              so == sink_reg && ro == raw_reg && rl == c.raw_len,
          "region metadata must reach the permuted tensor FA reads");

    // ---- host data -------------------------------------------------------
    const uint32_t n_pack = c.n_groups * G;

    std::vector<uint16_t> sink_host(size_t(SINK) * H * D);
    for (uint32_t pos = 0; pos < SINK; ++pos)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                sink_host[(size_t(pos)*H + h)*D + ch] =
                    ggml_fp32_to_fp16(k_value(pos, h, ch));

    std::vector<uint16_t> raw_host(size_t(RING) * H * D, 0);
    for (uint32_t t = c.raw_begin; t < c.kv; ++t) {
        const uint32_t slot = t % RING;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                raw_host[(size_t(slot)*H + h)*D + ch] =
                    ggml_fp32_to_fp16(k_value(t, h, ch));
    }
    // The ring bytes handed to the accessor. Mutations change only this copy:
    // the oracle always reads the correct layout, so a large error proves the
    // accessor's addressing was wrong, not that both sides moved together.
    std::vector<uint16_t> raw_up = raw_host;
    if (std::strcmp(mutate, "raw_slot") == 0) {
        // One raw position lands one slot late, in the uploaded bytes only. Its
        // own slot keeps the correct value, so exactly one other position
        // (raw_begin+1) reads wrong K while the oracle keeps the right data.
        const uint32_t p = c.raw_begin;
        const uint32_t src = p % RING;
        const uint32_t dst = (p + 1) % RING;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                raw_up[(size_t(dst)*H + h)*D + ch] = raw_host[(size_t(src)*H + h)*D + ch];
        std::printf("  mutation raw_slot: position %u written at slot %u (was %u)\n", p, dst, src);
    }
    if (std::strcmp(mutate, "raw_slot_all") == 0) {
        // The whole ring written one slot late: every raw position decodes to
        // its predecessor. Supplementary to raw_slot; same addressing class.
        raw_up.assign(raw_host.size(), 0);
        for (uint32_t t = c.raw_begin; t < c.kv; ++t) {
            const uint32_t src = t % RING;
            const uint32_t dst = (src + 1) % RING;
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    raw_up[(size_t(dst)*H + h)*D + ch] = raw_host[(size_t(src)*H + h)*D + ch];
        }
        std::printf("  mutation raw_slot_all: %u raw positions written one slot late\n", c.raw_len);
    }

    std::vector<uint16_t> v_host(size_t(c.kv) * H * D);
    for (uint32_t t = 0; t < c.kv; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                v_host[(size_t(t)*H + h)*D + ch] = ggml_fp32_to_fp16(v_value(t, h, ch));

    const int64_t qpos[NQ] = { 10, 100, int64_t(c.raw_begin) + 20, int64_t(c.kv) - 1 };
    std::vector<float> q_host(size_t(NQ) * H * D);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                q_host[(size_t(i)*H + h)*D + ch] =
                    std::sin(0.021f * float(qpos[i]) + 0.13f * float(h) + 0.09f * float(ch));

    // ggml tensors are [D, n, H]: contiguous index (h*n + i)*D + c.
    std::vector<float> q_dev(size_t(NQ) * H * D);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                q_dev[(size_t(h)*NQ + i)*D + ch] = q_host[(size_t(i)*H + h)*D + ch];

    std::vector<uint16_t> v_dev(size_t(c.kv) * H * D);
    for (uint32_t t = 0; t < c.kv; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                v_dev[(size_t(h)*c.kv + t)*D + ch] = v_host[(size_t(t)*H + h)*D + ch];

    std::vector<uint16_t> mask_host(size_t(c.kv) * NQ);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t t = 0; t < c.kv; ++t)
            mask_host[size_t(i)*c.kv + t] =
                (int64_t(t) <= qpos[i]) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-65504.0f);

    std::vector<uint16_t> stage_src;
    if (n_pack) {
        // [128, H, n_tokens] source the cache keeps, token-major: the graph's
        // cont(permute(...)) node is what makes it head-major for the pack op.
        stage_src.resize(size_t(128) * H * n_pack);
        for (uint32_t t = 0; t < n_pack; ++t)
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t ch = 0; ch < D; ++ch)
                    stage_src[(size_t(t)*H + h)*D + ch] =
                        ggml_fp32_to_fp16(k_value(SINK + t, h, ch));
    }

    // ---- upload ----------------------------------------------------------
    ggml_backend_tensor_set(L.k_sink, sink_host.data(), 0, sink_host.size() * 2);
    ggml_backend_tensor_set(L.k_raw,  raw_up.data(),    0, raw_up.size() * 2);
    ggml_backend_tensor_set(L.v,      v_dev.data(),     0, v_dev.size() * 2);
    ggml_backend_tensor_set(L.q,      q_dev.data(),     0, q_dev.size() * 4);
    ggml_backend_tensor_set(L.mask,   mask_host.data(), 0, mask_host.size() * 2);
    if (n_pack) {
        ggml_backend_tensor_set(L.k_cur, stage_src.data(), 0, stage_src.size() * 2);
    }

    // ---- pack (own graph: the FA node reads pages, not the pack node) ----
    if (L.pack) {
        ggml_cgraph * gp = ggml_new_graph(ctx);
        ggml_build_forward_expand(gp, L.pack);
        const ggml_status ps = ggml_backend_graph_compute(backend, gp);
        std::printf("  pack: %u page(s) status=%d\n", c.n_groups, int(ps));
        if (ps != GGML_STATUS_SUCCESS) {
            std::printf("FAIL: pack compute kv=%u\n", kv);
            ++failures;
        }

        // The graph's cont(permute(k_cur)) output must be the head-major
        // [128, n_pack, H] stage the pack shader indexes.
        std::vector<uint16_t> stage_got(size_t(128) * n_pack * H);
        ggml_backend_tensor_get(L.stage, stage_got.data(), 0, stage_got.size() * 2);
        size_t sdiff = 0, sfirst = 0;
        for (uint32_t t = 0; t < n_pack; ++t)
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t ch = 0; ch < D; ++ch) {
                    const size_t gi = (size_t(h)*n_pack + t)*D + ch;
                    if (stage_got[gi] != stage_src[(size_t(t)*H + h)*D + ch]) {
                        if (sdiff == 0) sfirst = gi;
                        ++sdiff;
                    }
                }
        std::printf("  stage: %zu/%zu elements differ from head-major [128,%u,%u] (first %zu)\n",
                    sdiff, stage_got.size(), n_pack, H, sfirst);
    } else {
        std::printf("  pack: skipped (0 complete groups)\n");
    }

    // Upload read-back: the data the accessor reads must be the data written.
    {
        std::vector<uint16_t> back(sink_host.size());
        ggml_backend_tensor_get(L.k_sink, back.data(), 0, back.size() * 2);
        CHECK(std::memcmp(back.data(), sink_host.data(), back.size() * 2) == 0,
              "sink upload read-back differs");
        back.assign(raw_up.size(), 0);
        ggml_backend_tensor_get(L.k_raw, back.data(), 0, back.size() * 2);
        CHECK(std::memcmp(back.data(), raw_up.data(), back.size() * 2) == 0,
              "raw upload read-back differs");
    }

    // ---- attention -------------------------------------------------------
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, L.out);
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::printf("FAIL: FA compute kv=%u status=%d\n", kv, int(st));
        ++failures;
        ggml_backend_buffer_free(L.k_pages->buffer);
        ggml_free(ctx);
        return 0.0;
    }

    std::vector<float> got(size_t(NQ) * H * D);
    ggml_backend_tensor_get(L.out, got.data(), 0, got.size() * 4);

    // ---- page bytes: each page must hold the group at its accessor address --
    // page_slots counts 128-token slots, so the page count is page_slots / G.
    const uint32_t n_pages_cap = c.page_slots / G;
    std::vector<uint8_t> pages_host(size_t(n_pages_cap) * H * PAGE_BYTES);
    ggml_backend_tensor_get(L.k_pages, pages_host.data(), 0, pages_host.size());
    for (uint32_t g = 0; g < c.n_groups; ++g) {
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<float> tok(size_t(G) * D);
            for (uint32_t t = 0; t < G; ++t)
                for (uint32_t ch = 0; ch < D; ++ch)
                    tok[size_t(t)*D + ch] = ggml_fp16_to_fp32(
                        stage_src[(size_t(g*G + t)*H + h)*D + ch]);
            kitty::KittyKPage ref{};
            kitty::Error err{};
            const kitty::Status rs = kitty::encode_k_page(tok.data(), &ref, &err);
            CHECK(rs == kitty::OK, "encode_k_page g=%u h=%u: %s", g, h, kitty::status_name(rs));
            if (rs != kitty::OK) continue;
            const uint8_t * refb = reinterpret_cast<const uint8_t *>(&ref);
            const uint8_t * gpub = pages_host.data() + (size_t(g) * H + h) * PAGE_BYTES;
            int diff = 0;
            for (size_t b = 0; b < PAGE_BYTES; ++b) {
                if (refb[b] != gpub[b]) {
                    if (diff == 0) {
                        std::printf("  page g=%u h=%u first diff at byte %llu: ref=0x%02x got=0x%02x\n",
                                    g, h, (unsigned long long) b, refb[b], gpub[b]);
                    }
                    ++diff;
                }
            }
            CHECK(diff == 0, "page g=%u h=%u differs from encode_k_page in %d bytes", g, h, diff);
        }
    }

    // ---- oracle ----------------------------------------------------------
    // window linear in local order, as the oracle expects.
    std::vector<uint16_t> win_linear(size_t(RING) * H * D, 0);
    for (uint32_t t = c.raw_begin; t < c.kv; ++t) {
        const uint32_t local = t - c.raw_begin;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t ch = 0; ch < D; ++ch)
                win_linear[(size_t(local)*H + h)*D + ch] = raw_host[(size_t(t % RING)*H + h)*D + ch];
    }

    kitty::FullAttentionLayout lay{};
    lay.n_tokens     = c.kv;
    lay.n_heads_kv   = H;
    lay.sink_end     = SINK;
    lay.window_begin = c.raw_begin;
    lay.v_quant_end  = SINK;                       // V stays raw F16 everywhere
    lay.k_sink       = sink_host.data();
    lay.k_pages      = reinterpret_cast<const kitty::KittyKPage *>(pages_host.data());
    lay.k_window     = win_linear.data();
    lay.v_raw        = v_host.data();
    lay.v_words      = nullptr;
    lay.v_params     = nullptr;

    std::vector<float> ref(size_t(NQ) * H * D, 0.0f);
    kitty::Error err{};
    const kitty::Status rs = kitty::ref_attention_full(lay, H, NQ, qpos,
                                                       1.0f / std::sqrt(float(D)),
                                                       q_host.data(), ref.data(), &err);
    if (rs != kitty::OK) {
        std::printf("FAIL: oracle kv=%u: %s (group=%d)\n", kv, kitty::status_name(rs), err.group);
        ++failures;
        ggml_backend_buffer_free(L.k_pages->buffer);
        ggml_free(ctx);
        return 0.0;
    }

    double maxabs = 0.0, l2 = 0.0, rl2 = 0.0;
    // FA writes [D, H, NQ], i.e. flat (query, head, channel) - the same order
    // the oracle uses for its [query][head][D] output.
    for (uint32_t i = 0; i < NQ; ++i) {
        double qmax = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t ch = 0; ch < D; ++ch) {
                const double d = std::fabs(double(got[(size_t(i)*H + h)*D + ch]) -
                                           double(ref[(size_t(i)*H + h)*D + ch]));
                qmax = std::fmax(qmax, d);
                maxabs = std::fmax(maxabs, d);
                l2 += d * d;
                rl2 += double(ref[(size_t(i)*H + h)*D + ch]) * double(ref[(size_t(i)*H + h)*D + ch]);
            }
        }
        std::printf("    qpos=%lld max abs = %.9g\n", (long long) qpos[i], qmax);
    }
    std::printf("  max abs = %.9g   rel L2 = %.9g\n", maxabs, std::sqrt(l2 / (rl2 + 1e-30)));
    std::printf("  RESULT kv=%u: %s\n", kv, maxabs < 2e-2 ? "PASS" : "FAIL");

    *ok = maxabs < 2e-2;
    ggml_backend_buffer_free(L.k_pages->buffer);
    ggml_free(ctx);
    return maxabs;
}

int main(int argc, char ** argv) {
    const char * mutate = (argc > 1) ? argv[1] : "none";
    if (std::strcmp(mutate, "none") != 0 && std::strcmp(mutate, "sink_off") != 0 &&
        std::strcmp(mutate, "raw_off") != 0 && std::strcmp(mutate, "raw_slot") != 0 &&
        std::strcmp(mutate, "raw_slot_all") != 0) {
        std::printf("usage: %s [none|sink_off|raw_off|raw_slot|raw_slot_all] [kv ...]\n", argv[0]);
        return 2;
    }

    std::vector<uint32_t> kvs = { 160, 288, 416, 511 };
    if (argc > 2) {
        kvs.clear();
        for (int i = 2; i < argc; ++i) kvs.push_back(uint32_t(std::atoi(argv[i])));
    }

    ggml_backend_load_all();

    ggml_backend_dev_t cpu_dev = nullptr, vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(d);
        std::printf("device[%zu]: %s type=%d\n", i, nm, int(ggml_backend_dev_type(d)));
        if (!cpu_dev && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_dev = d;
        if (!vk_dev && nm && std::strstr(nm, "Vulkan")) vk_dev = d;
    }
    if (!cpu_dev || !vk_dev) {
        std::printf("FAIL: need a CPU and a Vulkan device\n");
        return 1;
    }

    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    ggml_backend_t vk  = ggml_backend_dev_init(vk_dev, nullptr);
    if (!cpu || !vk) { std::printf("FAIL: backend init\n"); return 1; }

    std::printf("\n=== CPU contract pass (default CPU backend buffer) ===\n");
    for (uint32_t kv : kvs) run_cpu_pass(cpu, kv);

    if (!cpu_fa_supported) {
        std::printf("\nFINDING F0: the CPU backend refuses FLASH_ATTN_EXT with a KITTY source\n"
                    "  (ggml/src/ggml-cpu/ggml-cpu.cpp:433-442) and GGML_TYPE_KITTY has\n"
                    "  to_float = NULL (ggml/src/ggml.c:702-709). No CPU FA accessor exists in\n"
                    "  this tree, so the FA comparison runs on Vulkan, the only backend that\n"
                    "  implements the accessor.\n");
    } else {
        std::printf("\nNOTE: CPU backend reports FA support for KITTY; still running Vulkan\n"
                    "  because the region accessor under test is the Vulkan one.\n");
    }

    std::printf("\n=== backend FA pass (mutation=%s, device=%s) ===\n",
                mutate, ggml_backend_dev_name(vk_dev));

    int passed = 0;
    std::vector<double> errs;
    for (uint32_t kv : kvs) {
        bool ok = false;
        const double e = run_backend_case(vk, kv, mutate, &ok);
        errs.push_back(e);
        if (ok) ++passed;
        std::printf("\n");
    }

    std::printf("=== summary mutation=%s ===\n", mutate);
    for (size_t i = 0; i < kvs.size(); ++i) {
        std::printf("  kv=%u max abs = %.9g  %s\n", kvs[i], errs[i],
                    errs[i] < 2e-2 ? "PASS" : "FAIL");
    }
    std::printf("  %d/%zu cases pass, %d contract failures\n", passed, kvs.size(), failures);
    std::printf("RESULT: %s\n", (failures == 0 && passed == int(kvs.size())) ? "PASS" : "FAIL");

    ggml_backend_free(cpu);
    ggml_backend_free(vk);
    return (failures == 0 && passed == int(kvs.size())) ? 0 : 1;
}
