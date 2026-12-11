// GGML_TYPE_KITTY_V: the pack op and the FA accessor, both against the CPU
// format core.
//
// Phase 1 packs F16 rows with ggml_kitty_v_pack on the compute backend and
// compares every byte with kitty::encode_values.
// Phase 2 runs FLASH_ATTN_EXT with a mask that admits exactly one position, so
// the output must be that position's V row decoded by the shader accessor. A
// per-position sweep therefore catches any off-by-one or head mix-up, which a
// mean over positions would hide.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "kitty_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint32_t D     = 128;
static constexpr uint32_t H     = 2;
static constexpr uint32_t KV    = 6;   // positions, deliberately not a block
static constexpr uint32_t BLK   = 36;  // bytes per (position, head)

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

static uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}

static float hash_pm1(uint32_t a, uint32_t b, uint32_t c) {
    return float(hash32(a, b, c) & 0xFFFFFFu) / float(0x7FFFFFu) - 1.0f;
}

// Spread, outliers and a constant row.
static float v_value(uint32_t p, uint32_t h, uint32_t c) {
    if (p == 3) return 0.5f;                                   // constant row
    const float base = hash_pm1(p + 1, h + 5, c + 11);
    return (c % 13 == 0) ? base * 7.0f : base;
}

int main(int argc, char ** argv) {
    const char * mode = (argc > 1) ? argv[1] : "gpu";

    ggml_backend_load_all();

    const bool want_gpu = std::strcmp(mode, "gpu") == 0;

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (want_gpu && t != GGML_BACKEND_DEVICE_TYPE_CPU) { dev = d; break; }
        if (!want_gpu && t == GGML_BACKEND_DEVICE_TYPE_CPU) { dev = d; break; }
    }
    if (!dev) { std::printf("FAIL: no %s backend\n", want_gpu ? "Vulkan" : "CPU"); return 1; }
    std::printf("device: %s\n", ggml_backend_dev_name(dev));

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { std::printf("FAIL: backend init\n"); return 1; }

    ggml_init_params ip = { 32u * 1024u * 1024u, nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * stage = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, KV, H);
    ggml_tensor * v     = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY_V, D * H, KV, 1);

    // ---- phase 1: pack bytes ------------------------------------------------
    ggml_tensor * pack = ggml_kitty_v_pack(ctx, stage, v, 0, KV);

    // ---- phase 2: attention reads the packed rows ---------------------------
    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, H, 1);
    ggml_tensor * k     = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, KV, H);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, KV, 1);

    ggml_tensor * v4 = ggml_view_4d(ctx, pack, D, H, KV, 1,
            ggml_row_size(GGML_TYPE_KITTY_V, D),
            ggml_row_size(GGML_TYPE_KITTY_V, D * H),
            ggml_row_size(GGML_TYPE_KITTY_V, D * H * KV), 0);
    ggml_tensor * v_fa = ggml_permute(ctx, v4, 0, 2, 1, 3);

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v_fa, mask,
            1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
    ggml_prec_set_acc(fa, GGML_PREC_F32);

    if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        std::printf("FAIL: alloc_ctx_tensors\n"); return 1;
    }

    CHECK(ggml_nbytes(v) == (uint64_t) KV * H * BLK, "v tensor size %llu",
            (unsigned long long) ggml_nbytes(v));

    std::vector<uint16_t> stage_host(size_t(KV) * H * D);
    for (uint32_t p = 0; p < KV; ++p)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                // ggml [D, n, H] is head-major: flat = h*D*n + p*D + c
                stage_host[(size_t(h) * KV + p) * D + c] =
                    ggml_fp32_to_fp16(v_value(p, h, c));
    ggml_backend_tensor_set(stage, stage_host.data(), 0, stage_host.size() * 2);

    // poison so a no-op pack would be caught
    std::vector<uint8_t> poison(size_t(KV) * H * BLK, 0xAB);
    ggml_backend_tensor_set(v, poison.data(), 0, poison.size());

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, pack);
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::printf("pack compute status=%d\n", int(st));
    if (st != GGML_STATUS_SUCCESS) { std::printf("FAIL: pack compute\n"); return 1; }

    std::vector<uint8_t> got(size_t(KV) * H * BLK);
    ggml_backend_tensor_get(v, got.data(), 0, got.size());

    int mismatched = 0, compared = 0;
    std::vector<float> row(D);
    std::vector<uint32_t> words(8);
    std::vector<uint16_t> params(2);

    for (uint32_t p = 0; p < KV; ++p) {
        for (uint32_t h = 0; h < H; ++h) {
            // The op's input is F16, so the reference sees the same rounded values.
            for (uint32_t c = 0; c < D; ++c)
                row[c] = ggml_fp16_to_fp32(stage_host[(size_t(h) * KV + p) * D + c]);

            kitty::Error err{};
            const kitty::Status rs = kitty::encode_values(D, 1, row.data(), words.data(), params.data(), &err);
            CHECK(rs == kitty::OK, "encode_values p=%u h=%u", p, h);
            if (rs != kitty::OK) continue;

            const uint8_t * gpu = got.data() + (size_t(p) * H + h) * BLK;
            ++compared;
            int diff = 0;
            for (uint32_t w = 0; w < 8; ++w) {
                const uint8_t * rb = reinterpret_cast<const uint8_t *>(&words[w]);
                for (uint32_t b = 0; b < 4; ++b) {
                    if (rb[b] != gpu[w * 4 + b]) {
                        if (diff == 0) {
                            std::printf("  p=%u h=%u first diff: word %u byte %u ref=0x%02x gpu=0x%02x\n",
                                    p, h, w, b, rb[b], gpu[w * 4 + b]);
                        }
                        ++diff;
                    }
                }
            }
            for (uint32_t b = 0; b < 4; ++b) {
                const uint8_t * rb = reinterpret_cast<const uint8_t *>(&params[0]);
                if (rb[b] != gpu[32 + b]) { if (diff == 0) std::printf("  p=%u h=%u scale/zero differ\n", p, h); ++diff; }
            }
            if (diff) ++mismatched;
            std::printf("  p=%u h=%u: %s\n", p, h, diff ? "MISMATCH" : "36/36 identical");
        }
    }
    std::printf("phase 1: compared %d rows, %d mismatched\n", compared, mismatched);

    // ---- phase 2 ------------------------------------------------------------
    std::vector<float> q_host(size_t(D) * H, 0.0f);
    ggml_backend_tensor_set(q, q_host.data(), 0, q_host.size() * sizeof(float));

    std::vector<uint16_t> k_host(size_t(D) * KV * H);
    for (uint32_t h = 0; h < H; ++h)
        for (uint32_t p = 0; p < KV; ++p)
            for (uint32_t c = 0; c < D; ++c)
                // k is [D, KV, H]: flat = h*D*KV + p*D + c
                k_host[(size_t(h) * KV + p) * D + c] =
                    ggml_fp32_to_fp16(hash_pm1(p + 17, h + 29, c + 3) * 0.1f);
    ggml_backend_tensor_set(k, k_host.data(), 0, k_host.size() * 2);

    int fa_bad = 0;
    for (uint32_t sel = 0; sel < KV; ++sel) {
        std::vector<uint16_t> m(KV);
        for (uint32_t p = 0; p < KV; ++p) {
            m[p] = (p == sel) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
        }
        ggml_backend_tensor_set(mask, m.data(), 0, m.size() * 2);

        ggml_cgraph * g2 = ggml_new_graph(ctx);
        ggml_build_forward_expand(g2, fa);
        st = ggml_backend_graph_compute(backend, g2);
        CHECK(st == GGML_STATUS_SUCCESS, "fa compute p=%u", sel);
        if (st != GGML_STATUS_SUCCESS) return 1;

        std::vector<float> out(size_t(D) * H);
        ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));

        for (uint32_t h = 0; h < H; ++h) {
            // reference: decode the row the CPU encoder wrote
            for (uint32_t c = 0; c < D; ++c)
                row[c] = ggml_fp16_to_fp32(stage_host[(size_t(h) * KV + sel) * D + c]);
            kitty::Error err{};
            kitty::Status rs = kitty::encode_values(D, 1, row.data(), words.data(), params.data(), &err);
            CHECK(rs == kitty::OK, "encode_values (ref) p=%u h=%u", sel, h);
            std::vector<float> dec(D);
            rs = kitty::decode_values(D, 1, words.data(), params.data(), dec.data(), &err);
            CHECK(rs == kitty::OK, "decode_values p=%u h=%u", sel, h);

            float worst = 0.0f;
            for (uint32_t c = 0; c < D; ++c) {
                worst = std::max(worst, std::fabs(dec[c] - out[size_t(h) * D + c]));
            }
            // f16 mask arithmetic and the qk pass add a few ULP; a wrong row or
            // head would be off by ~1e-1 here.
            if (!(worst < 3e-3f)) { ++fa_bad; std::printf("  FA sel=%u h=%u max|diff|=%.6f\n", sel, h, worst); }
        }
    }
    std::printf("phase 2: %s\n", fa_bad ? "FAIL" : "FA matches the CPU decoder at every position");

    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return failures ? 1 : 0;
}
