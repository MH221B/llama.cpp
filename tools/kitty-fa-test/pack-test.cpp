// GGML_OP_KITTY_PACK verification: runs the new graph op through a real backend
// and compares every packed byte against kitty::encode_k_page, the CPU encoder
// that the Vulkan shader was already proven byte-identical to.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "kitty_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint32_t D      = 128;
static constexpr uint32_t G      = 128;
static constexpr uint32_t H      = 2;
static constexpr uint32_t NPAGE  = 4;     // total pages in the tensor
static constexpr uint32_t NSTAGE = 256;   // stage rows
static constexpr uint32_t BOOST  = 16;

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

// One case: min/max spread, outliers on a few channels, and a constant channel.
static float k_value(uint32_t t, uint32_t h, uint32_t c) {
    if (c == 5) return 0.25f;                                  // constant channel
    const float base = hash_pm1(t + 1, h + 3, c + 7);
    return (c % 19 == 0) ? base * 9.0f : base;                  // boosted outliers
}

int main(int argc, char ** argv) {
    const char * mode = (argc > 1) ? argv[1] : nullptr;

    if (mode && (std::strcmp(mode, "boost17") == 0 || std::strcmp(mode, "noncontig") == 0)) {
        // Rejection tests: each must abort in the builder. Exiting zero here
        // means the guard is missing, so the harness treats success as failure.
        ggml_init_params rip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * rctx = ggml_init(rip);
        ggml_tensor * rstage = ggml_new_tensor_3d(rctx, GGML_TYPE_F16, D, NSTAGE, H);
        ggml_tensor * rpages = ggml_new_tensor_3d(rctx, GGML_TYPE_KITTY, D, NPAGE * G, H);

        if (std::strcmp(mode, "boost17") == 0) {
            std::printf("boost17: building with boost=17 — must abort\n");
            ggml_kitty_pack(rctx, rstage, rpages, 0, 0, 1, /* boost */ 17);
        } else {
            std::printf("noncontig: building with a strided stage — must abort\n");
            // Half the rows with a doubled row stride: the view fits inside the
            // source, so the only failure available is the contiguity guard.
            ggml_tensor * view = ggml_view_3d(rctx, rstage, D, NSTAGE / 2, H,
                                              rstage->nb[1] * 2, rstage->nb[2], 0);
            ggml_kitty_pack(rctx, view, rpages, 0, 0, 1, BOOST);
        }

        std::printf("FAIL: %s was accepted, guard missing\n", mode);
        return 1;
    }

    ggml_backend_load_all();

    const bool want_gpu = mode && std::strcmp(mode, "gpu") == 0;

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

    ggml_tensor * stage = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, NSTAGE, H);
    ggml_tensor * pages = ggml_new_tensor_3d(ctx, GGML_TYPE_KITTY, D, NPAGE * G, H);

    // pages 1 and 2 come from stage rows 0..255
    const int32_t first_token = 0;
    const int32_t first_page  = 1;
    const int32_t n_pages     = 2;

    ggml_tensor * node = ggml_kitty_pack(ctx, stage, pages, first_token, first_page, n_pages, BOOST);

    if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        std::printf("FAIL: alloc_ctx_tensors\n"); return 1;
    }

    std::printf("pages nbytes=%llu (expect %u)\n",
                (unsigned long long) ggml_nbytes(pages), NPAGE * G * 41u * H);
    CHECK(ggml_nbytes(pages) == (uint64_t) NPAGE * G * 41u * H, "page tensor size");

    std::vector<uint16_t> stage_host(size_t(NSTAGE) * H * D);
    for (uint32_t t = 0; t < NSTAGE; ++t)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t c = 0; c < D; ++c)
                // ggml [D, n, H] is head-major: flat = h*D*n + t*D + c
                stage_host[(size_t(h) * NSTAGE + t) * D + c] =
                    ggml_fp32_to_fp16(k_value(t, h, c));
    ggml_backend_tensor_set(stage, stage_host.data(), 0, stage_host.size() * 2);

    // poison the pages so a no-op would be caught
    std::vector<uint8_t> poison(size_t(NPAGE) * H * 5248, 0xAB);
    ggml_backend_tensor_set(pages, poison.data(), 0, poison.size());

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, node);
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::printf("compute status=%d\n", int(st));
    if (st != GGML_STATUS_SUCCESS) { std::printf("FAIL: graph compute\n"); return 1; }

    std::vector<uint8_t> got(size_t(NPAGE) * H * 5248);
    ggml_backend_tensor_get(pages, got.data(), 0, got.size());

    // Reference: kitty::encode_k_page, token-major floats.
    std::vector<float> tok(size_t(G) * D);
    int mismatched_bytes = 0, compared_pages = 0;

    for (uint32_t p = 0; p < NPAGE; ++p) {
        for (uint32_t h = 0; h < H; ++h) {
            const bool written = (p >= uint32_t(first_page)) && (p < uint32_t(first_page + n_pages));
            uint8_t * gpu = got.data() + (size_t(p) * H + h) * 5248;

            if (!written) {
                // untouched region must still be the poison
                for (uint32_t b = 0; b < 5248; ++b) {
                    if (gpu[b] != 0xAB) { CHECK(false, "page %u head %u was written but should not be", p, h); break; }
                }
                continue;
            }

            const uint32_t row0 = first_token + (p - uint32_t(first_page)) * G;
            // The op's input is F16 by contract, so the reference must see the
            // same rounded values; feeding it raw float32 shifts the scale by
            // one fp16 rounding step and every scale byte then differs.
            for (uint32_t t = 0; t < G; ++t)
                for (uint32_t c = 0; c < D; ++c)
                    tok[size_t(t) * D + c] =
                        ggml_fp16_to_fp32(stage_host[(size_t(h) * NSTAGE + (row0 + t)) * D + c]);

            kitty::KittyKPage ref{};
            kitty::Error err{};
            const kitty::Status rs = kitty::encode_k_page(tok.data(), &ref, &err);
            CHECK(rs == kitty::OK, "encode_k_page page %u head %u", p, h);
            if (rs != kitty::OK) continue;

            ++compared_pages;
            int diff = 0;
            const uint8_t * rb = reinterpret_cast<const uint8_t *>(&ref);
            for (uint32_t b = 0; b < 5248; ++b) {
                if (rb[b] != gpu[b]) {
                    if (diff == 0) {
                        std::printf("  page %u head %u first diff at byte %u: ref=0x%02x gpu=0x%02x\n",
                                    p, h, b, rb[b], gpu[b]);
                    }
                    ++diff;
                }
            }
            if (diff) { ++mismatched_bytes; }
            std::printf("  page %u head %u: %s\n", p, h, diff ? "MISMATCH" : "5248/5248 identical");
        }
    }

    std::printf("compared %d pages, %d mismatched\n", compared_pages, mismatched_bytes);
    std::printf("RESULT: %s\n", (failures == 0 && mismatched_bytes == 0 && compared_pages == 4) ? "PASS" : "FAIL");

    ggml_free(ctx);
    ggml_backend_free(backend);
    return (failures == 0 && mismatched_bytes == 0 && compared_pages == 4) ? 0 : 1;
}
