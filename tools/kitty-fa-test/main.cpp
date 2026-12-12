// Synthetic Kitty K attention test: executes the real Vulkan FA dispatch with a
// GGML_TYPE_KITTY K tensor and compares against the CPU reference oracle.
//
// Layout under test (per layer, one head group):
//   [ packed pages: 41 B * n_kv * H ][ sink F16 32*H*128 ][ raw ring F16 256*H*128 ]
// The GPU derives sink/raw offsets from ggml_nbytes(k) and the fixed region
// sizes, so this test asserts the allocator places the tensors exactly there.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "kitty_format.h"
#include "kitty_ref_attn.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint32_t D      = 128;
static constexpr uint32_t G      = 128;
static constexpr uint32_t H      = 2;
static constexpr uint32_t NKV    = 512;
static constexpr uint32_t NQ     = 4;
static constexpr uint32_t SINK   = 32;
static constexpr uint32_t RING   = 256;
static constexpr uint32_t DBOOST = 16;

static const uint32_t PAGE_BYTES  = 5248;
static const uint32_t SINK_BYTES  = SINK * D * 2;   // per head
static const uint32_t RAW_BYTES   = RING * D * 2;   // per head

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

// Deterministic input. Position-uncorrelated on purpose: with smooth data a
// one-position addressing error barely changes the value and the mutation test
// passes for the wrong reason.
static uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
static float hash_pm1(uint32_t a, uint32_t b, uint32_t c) {
    return float(hash32(a, b, c) & 0xFFFFFFu) / float(0x7FFFFFu) - 1.0f;
}
static float k_value(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 1, h + 3, c + 7) * ((c % 17 == 0) ? 7.0f : 1.0f);   // a few outliers
}
static float v_value(uint32_t t, uint32_t h, uint32_t c) {
    return hash_pm1(t + 11, h + 5, c + 2);
}

// Encode one page (channel-major, 2-bit + 2-bit boost) into 5248 bytes.
static void encode_page(const float * k, uint32_t t0, uint8_t * page) {
    uint16_t * scale = reinterpret_cast<uint16_t *>(page + 0);
    uint16_t * zero  = reinterpret_cast<uint16_t *>(page + 256);
    uint8_t  * index = page + 512;
    uint8_t  * dense = page + 640;
    uint8_t  * sparse = page + 4736;

    std::memset(page, 0, PAGE_BYTES);

    float score[D];
    float mn[D], mx[D];
    for (uint32_t c = 0; c < D; ++c) {
        float lo = k[(size_t)t0 * D + c], hi = lo, acc = 0.0f;
        for (uint32_t t = 0; t < G; ++t) {
            const float x = k[(size_t)(t0 + t) * D + c];
            lo = std::fmin(lo, x); hi = std::fmax(hi, x); acc += std::fabs(x) / float(G);
        }
        mn[c] = lo; mx[c] = hi; score[c] = (lo == hi) ? std::fabs(lo) : acc;
    }

    // rank by magnitude, descending, ties by ascending channel
    uint32_t slot_of[D];
    for (uint32_t c = 0; c < D; ++c) {
        uint32_t rank = 0;
        for (uint32_t i = 0; i < D; ++i) {
            if (score[i] > score[c] || (score[i] == score[c] && i < c)) ++rank;
        }
        slot_of[c] = rank < DBOOST ? rank : DBOOST;
        index[c] = uint8_t(slot_of[c]);
    }

    for (uint32_t c = 0; c < D; ++c) {
        if (mn[c] == mx[c]) { scale[c] = 0; zero[c] = ggml_fp32_to_fp16(mn[c]); continue; }
        const uint32_t levels = slot_of[c] < DBOOST ? 15u : 3u;
        const float s = (mx[c] - mn[c]) / float(levels);
        const float z = -mn[c] / s;
        const uint16_t sb = ggml_fp32_to_fp16(s);
        const uint16_t zb = ggml_fp32_to_fp16(z);
        scale[c] = sb; zero[c] = zb;
        const float ss = ggml_fp16_to_fp32(sb);
        const float zs = ggml_fp16_to_fp32(zb);

        for (uint32_t t = 0; t < G; ++t) {
            const float x = k[(size_t)(t0 + t) * D + c];
            float v = x / ss + zs;
            v = std::fmin(std::fmax(v, 0.0f), float(levels));
            const uint32_t q = uint32_t(std::nearbyint(v));
            const uint32_t wi = c * 8 + t / 16;
            const uint32_t sh = 2 * (t % 16);
            uint32_t w; std::memcpy(&w, dense + wi * 4, 4);
            w |= (q & 3u) << sh;
            std::memcpy(dense + wi * 4, &w, 4);
            if (slot_of[c] < DBOOST) {
                const uint32_t si = slot_of[c] * 8 + t / 16;
                uint32_t sw; std::memcpy(&sw, sparse + si * 4, 4);
                sw |= ((q >> 2) & 3u) << sh;
                std::memcpy(sparse + si * 4, &sw, 4);
            }
        }
    }
}

int main(int argc, char ** argv) {
    // Optional mutation, applied only to the buffers uploaded to the GPU. The
    // oracle always sees the correct data, so a passing result proves the test
    // is sensitive to the addressing decision named by the argument.
    //   page_base : page g is served from the host's page g+1
    //   raw_slot  : the ring is written at slot+1 instead of slot
    //   sink_pos  : sink positions are shifted by one
    const char * mutate = (argc > 1) ? argv[1] : nullptr;
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    const size_t ndev = ggml_backend_dev_count();
    for (size_t i = 0; i < ndev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(d);
        std::printf("device[%zu]: %s type=%d\n", i, nm, int(ggml_backend_dev_type(d)));
        if (!dev && nm && std::strstr(nm, "Vulkan") != nullptr) dev = d;
    }
    // 77 is the CTest skip convention: no Vulkan device is an environment gap,
    // not a regression (see SKIP_RETURN_CODE in tools/CMakeLists.txt).
    if (!dev) { std::printf("SKIP: no Vulkan device\n"); return 77; }
    std::printf("device: %s\n", ggml_backend_dev_name(dev));

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { std::printf("FAIL: backend init\n"); return 1; }

    ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(ip);

    // Creation order fixes the layout: pages, then sink, then raw.
    // The type's block is one whole page, so the storage is a page tensor
    // [D*G, n_pages, H]; `k` is the per-token view the cache hands out, with
    // the same shape and byte extent as before. The graph then permutes to FA's
    // [D, n_kv, H], so the region metadata has to survive a real permute node.
    ggml_tensor * k_pages = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY, D*G, NKV/G, H);
    ggml_tensor * k = ggml_view_4d(ctx, k_pages, D, H, NKV, 1,
                                   KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS,
                                   size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*H,
                                   size_t(KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS)*H*NKV, 0);
    ggml_tensor * sink = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, H, SINK);
    ggml_tensor * raw  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, H, RING);
    ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, H, 1);
    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NQ, H, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, NQ, 1, 1);

    const uint64_t k_bytes = ggml_nbytes(k);

    const uint32_t n_groups = (NKV - SINK) / G - 1;      // keep one group raw
    const uint32_t raw_begin = SINK + n_groups * G;
    const uint32_t raw_len = NKV - raw_begin;
    std::printf("groups=%u raw_begin=%u raw_len=%u\n", n_groups, raw_begin, raw_len);
    CHECK(raw_len >= 128 && raw_len <= 255, "raw_len out of range");
    CHECK(k_bytes == uint64_t(NKV) * H * (KITTY_PAGE_BYTES/KITTY_GROUP_TOKENS), "page extent must be 41 bytes per token per head");

    // Offsets the cache attaches to the KV tensor it hands to attention.
    const uint32_t true_sink_off = uint32_t(k_bytes);
    const uint32_t true_raw_off  = uint32_t(k_bytes + uint64_t(SINK_BYTES) * H);
    struct ggml_kitty_regions regions = { true_sink_off, true_raw_off, raw_len, true };
    ggml_kitty_set_regions(k, &regions);

    // No copy after this: the permute inherits the descriptor.
    ggml_tensor * kt = ggml_permute(ctx, k, 0, 2, 1, 3);

    const float scale = 1.0f / std::sqrt(float(D));
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, kt, v, mask, scale, 0.0f, 0.0f);
    if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        std::printf("FAIL: alloc_ctx_tensors\n"); return 1;
    }

    const uintptr_t kp = reinterpret_cast<uintptr_t>(k->data);
    const uintptr_t sp = reinterpret_cast<uintptr_t>(sink->data);
    const uintptr_t rp = reinterpret_cast<uintptr_t>(raw->data);
    std::printf("k_bytes=%llu sink_off=%lld raw_off=%lld\n",
                (unsigned long long) k_bytes,
                (long long)(sp - kp), (long long)(rp - kp));

    CHECK(sp - kp == k_bytes, "sink must start at nbytes(k)");
    CHECK(rp - kp == k_bytes + uint64_t(SINK_BYTES) * H, "raw must start after sink");
    if (failures) return 1;

    {
        struct ggml_kitty_regions got = {};
        std::printf("storage regions found=%d | permuted regions found=%d\n",
                    int(ggml_kitty_get_regions(k, &got)),
                    int(ggml_kitty_get_regions(kt, &got)));
        CHECK(ggml_kitty_get_regions(kt, &got) &&
              got.sink_off == true_sink_off && got.raw_off == true_raw_off && got.raw_len == raw_len,
              "region offsets must reach the permuted tensor FA reads");

        // The defect this replaces: a KV view of fewer than `capacity` tokens
        // makes ggml_nbytes(k) smaller than the page extent, so a derived
        // sink_off points into the middle of the packed pages.
        ggml_tensor * narrow = ggml_view_4d(ctx, k, D, H, 384, 1,
                                            k->nb[1], k->nb[2], k->nb[3], 0);
        std::printf("narrow view: nbytes=%llu derived sink_off=%llu true=%llu\n",
                    (unsigned long long) ggml_nbytes(narrow),
                    (unsigned long long) ggml_nbytes(narrow), (unsigned long long) k_bytes);
        CHECK(ggml_nbytes(narrow) != k_bytes, "the derived-offset bug must be reachable");
    }

    std::vector<float> kref(size_t(NKV) * H * D);
    for (uint32_t t = 0; t < NKV; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                kref[(size_t(t) * H + h) * D + c] = k_value(t, h, c);

    // pages: one per (group, head)
    std::vector<uint8_t> pages(size_t(n_groups) * H * PAGE_BYTES, 0);
    std::vector<float> k_head(size_t(NKV) * D);
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t t = 0; t < G; ++t)
                for (uint32_t c = 0; c < D; ++c)
                    k_head[t * D + c] = kref[(size_t(SINK + g * G + t) * H + h) * D + c];
            encode_page(k_head.data(), 0, pages.data() + (size_t(g) * H + h) * PAGE_BYTES);
        }
    }

    // sink and raw, position-major f16
    std::vector<uint16_t> sink_host(size_t(SINK) * H * D);
    for (uint32_t t = 0; t < SINK; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                sink_host[(size_t(t) * H + h) * D + c] = ggml_fp32_to_fp16(kref[(size_t(t) * H + h) * D + c]);

    std::vector<uint16_t> raw_host(size_t(RING) * H * D, 0);
    for (uint32_t t = raw_begin; t < NKV; ++t) {
        const uint32_t slot = t % RING;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                raw_host[(size_t(slot) * H + h) * D + c] = ggml_fp32_to_fp16(kref[(size_t(t) * H + h) * D + c]);
    }

    std::vector<uint16_t> v_host(size_t(NKV) * H * D);
    for (uint32_t t = 0; t < NKV; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                v_host[(size_t(t) * H + h) * D + c] = ggml_fp32_to_fp16(v_value(t, h, c));

    // queries at: sink, first page, raw region, last token
    const int64_t qpos[NQ] = { 10, 100, int64_t(raw_begin) + 20, int64_t(NKV) - 1 };
    std::vector<float> q_host(size_t(NQ) * H * D);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                q_host[(size_t(i) * H + h) * D + c] =
                    std::sin(0.021f * float(qpos[i]) + 0.13f * float(h) + 0.09f * float(c));

    // causal mask
    std::vector<uint16_t> mask_host(size_t(NKV) * NQ);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t t = 0; t < NKV; ++t)
            mask_host[size_t(i) * NKV + t] =
                (int64_t(t) <= qpos[i]) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-65504.0f);

    // The GGML tensors are [D, n, H], so their contiguous index is head-major:
    // (h*n + i)*D + c. The oracle wants token-major [query][head][D]. The two
    // orders are different, so the GPU inputs are transposed into separate
    // buffers rather than sharing the oracle's arrays.
    std::vector<float> q_gpu(size_t(NQ) * H * D);
    for (uint32_t i = 0; i < NQ; ++i)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                q_gpu[(size_t(h) * NQ + i) * D + c] = q_host[(size_t(i) * H + h) * D + c];

    std::vector<uint16_t> v_gpu(size_t(NKV) * H * D);
    for (uint32_t t = 0; t < NKV; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                v_gpu[(size_t(h) * NKV + t) * D + c] = v_host[(size_t(t) * H + h) * D + c];

    // GPU-side buffers. These start as copies of the correct data and are the
    // only thing the mutation below alters.
    std::vector<uint8_t>  pages_gpu  = pages;
    std::vector<uint16_t> sink_gpu   = sink_host;
    std::vector<uint16_t> raw_gpu    = raw_host;

    if (mutate) {
        std::printf("MUTATION: %s\n", mutate);
        if (std::strcmp(mutate, "page_base") == 0) {
            // Serve page g from the host's page g+1: every packed token decodes
            // to a different group's data.
            std::vector<uint8_t> shifted(pages.size(), 0);
            for (size_t g = 0; g + 1 < size_t(n_groups) * H; ++g) {
                std::memcpy(shifted.data() + (g + 1) * PAGE_BYTES,
                            pages.data() + g * PAGE_BYTES, PAGE_BYTES);
            }
            pages_gpu = shifted;
        } else if (std::strcmp(mutate, "raw_slot") == 0) {
            // Ring written one slot late: the shader's pos%256 lookup misses.
            raw_gpu.assign(raw_host.size(), 0);
            for (uint32_t t = raw_begin; t < NKV; ++t) {
                const uint32_t slot = (t + 1) % RING;
                for (uint32_t h = 0; h < H; ++h)
                    for (uint32_t c = 0; c < D; ++c)
                        raw_gpu[(size_t(slot) * H + h) * D + c] = raw_host[(size_t(t % RING) * H + h) * D + c];
            }
        } else if (std::strcmp(mutate, "sink_pos") == 0) {
            // Sink shifted by one position.
            sink_gpu.assign(sink_host.size(), 0);
            for (uint32_t t = 0; t + 1 < SINK; ++t)
                for (uint32_t h = 0; h < H; ++h)
                    for (uint32_t c = 0; c < D; ++c)
                        sink_gpu[(size_t(t + 1) * H + h) * D + c] = sink_host[(size_t(t) * H + h) * D + c];
        } else {
            std::printf("FAIL: unknown mutation %s\n", mutate);
            return 1;
        }
    }

    ggml_backend_tensor_set(k,    pages_gpu.data(), 0, pages_gpu.size());
    ggml_backend_tensor_set(sink, sink_gpu.data(), 0, sink_gpu.size() * 2);
    ggml_backend_tensor_set(raw,  raw_gpu.data(),  0, raw_gpu.size() * 2);
    ggml_backend_tensor_set(v,    v_gpu.data(),     0, v_gpu.size() * 2);
    ggml_backend_tensor_set(q,    q_gpu.data(),     0, q_gpu.size() * 4);
    ggml_backend_tensor_set(mask, mask_host.data(), 0, mask_host.size() * 2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::printf("compute status=%d\n", int(st));
    if (st != GGML_STATUS_SUCCESS) { std::printf("FAIL: graph compute\n"); return 1; }

    std::vector<float> got(size_t(NQ) * H * D);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * 4);

    // --- reference ----------------------------------------------------------
    kitty::FullAttentionLayout lay{};
    lay.n_tokens = NKV;
    lay.n_heads_kv = H;
    lay.sink_end = SINK;
    lay.window_begin = raw_begin;
    lay.v_quant_end = SINK;            // V stays raw f16 everywhere
    lay.k_sink = sink_host.data();
    lay.k_pages = reinterpret_cast<const kitty::KittyKPage *>(pages.data());
    lay.k_window = raw_host.data();
    lay.v_raw = v_host.data();
    lay.v_words = nullptr;
    lay.v_params = nullptr;

    // oracle wants the window linear in local order
    std::vector<uint16_t> win_linear(size_t(RING) * H * D, 0);
    for (uint32_t t = raw_begin; t < NKV; ++t) {
        const uint32_t local = t - raw_begin;
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                win_linear[(size_t(local) * H + h) * D + c] = raw_host[(size_t(t % RING) * H + h) * D + c];
    }
    lay.k_window = win_linear.data();

    std::vector<float> ref(size_t(NQ) * H * D, 0.0f);
    kitty::Error err{};
    const kitty::Status rs = kitty::ref_attention_full(lay, H, NQ, qpos, scale,
                                                       q_host.data(), ref.data(), &err);
    std::printf("oracle status=%d\n", int(rs));
    if (rs != kitty::OK) { std::printf("FAIL: oracle\n"); return 1; }

    double maxabs = 0.0, l2 = 0.0, rl2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        maxabs = std::fmax(maxabs, d);
        l2 += d * d;
        rl2 += double(ref[i]) * double(ref[i]);
    }
    std::printf("max abs = %.9g   rel L2 = %.9g\n", maxabs, std::sqrt(l2 / (rl2 + 1e-30)));
    std::printf("RESULT: %s\n", (failures == 0 && maxabs < 2e-2) ? "PASS" : "FAIL");

    ggml_free(ctx);
    ggml_backend_free(backend);
    return (failures == 0 && maxabs < 2e-2) ? 0 : 1;
}
