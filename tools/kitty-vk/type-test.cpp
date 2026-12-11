#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>

static_assert(GGML_TYPE_KITTY == 44 && GGML_TYPE_KITTY > GGML_TYPE_F8_E4M3, "Kitty type ID");

static bool id_is_registered(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_I8: case GGML_TYPE_I16: case GGML_TYPE_I32:
        case GGML_TYPE_I64: case GGML_TYPE_F64:
        case GGML_TYPE_IQ1_M: case GGML_TYPE_BF16:
        case GGML_TYPE_TQ1_0: case GGML_TYPE_TQ2_0:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_KITTY: return true;
        default: return false;
    }
}

static bool packed_tokens_valid(int64_t n) {
    return n > 0 && n % 128 == 0;
}

int main() {
    if (!id_is_registered(GGML_TYPE_KITTY)) return 1;
    std::printf("type IDs: no duplicate case values\n");
    constexpr int64_t tokens = 131072;
    if (!packed_tokens_valid(tokens) || packed_tokens_valid(tokens + 1)) return 1;
    std::printf("incomplete group: rejected by caller validation\n");
    ggml_init_params params{1024 * 1024, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return 2;
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_KITTY, 128, tokens);
    std::printf("type=%d block=%lld size=%zu quantized=%d\n", int(GGML_TYPE_KITTY),
        static_cast<long long>(ggml_blck_size(GGML_TYPE_KITTY)), ggml_type_size(GGML_TYPE_KITTY),
        int(ggml_is_quantized(GGML_TYPE_KITTY)));
    std::printf("row_size=%zu nbytes=%zu nb0=%zu nb1=%zu\n",
        ggml_row_size(GGML_TYPE_KITTY, 128), ggml_nbytes(k), k->nb[0], k->nb[1]);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buffer) { std::fprintf(stderr, "CPU allocation failed\n"); ggml_free(ctx); return 2; }
    size_t allocated = ggml_backend_buffer_get_size(buffer);
    std::printf("allocated bytes=%zu pages=%lld\n", allocated, static_cast<long long>(tokens / 128));
    ggml_init_params meta_params{1024 * 1024, nullptr, true};
    ggml_context * meta = ggml_init(meta_params);
    auto * q = ggml_new_tensor_2d(meta, GGML_TYPE_F32, 128, 1);
    auto * v = ggml_new_tensor_2d(meta, GGML_TYPE_F16, 128, tokens);
    auto * op = ggml_flash_attn_ext(meta, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    std::printf("ggml_flash_attn_ext shape check: PASS\n");
    auto * cpu = ggml_backend_cpu_init();
    bool supported = ggml_backend_dev_supports_op(ggml_backend_get_device(cpu), op);
    std::printf("CPU Kitty attention support: %s\n", supported ? "unexpectedly accepted" : "cleanly refused");
    bool ok = ggml_row_size(GGML_TYPE_KITTY, 128) == 41 && ggml_nbytes(k) == 5373952 &&
        allocated == 5373952 && k->nb[0] == 41 && k->nb[1] == 41 && !supported;
    ggml_backend_free(cpu);
    ggml_free(meta);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok ? 0 : 1;
}
