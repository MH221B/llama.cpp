#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

void quantize_row_tq3_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_TQ3_0 == 0);
    block_tq3_0 * GGML_RESTRICT y = vy;
    quantize_row_tq3_0_ref(x, y, k);
}

// Optimized vec_dot: WHT is orthogonal, so dot(WHT_inv(a), b) == dot(a, WHT(b))
// Instead of dequantizing TQ3 (expensive WHT inverse), we WHT-forward the q8 side
// and dot directly with scaled centroids. This avoids the 80-op butterfly on the hot path.
//
// Actually even simpler: inline dequant + fuse dot. The WHT inverse on 32 floats
// followed by dot with 32 ints is equivalent to: dot the centroid-scaled rotated
// values with the WHT-forward of the q8 values. But the WHT of q8 is equally expensive.
//
// Best approach for CPU: just inline everything, avoid function call, unroll bit extract.

static const float tq3_centroids_dot[8] = {-2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f};
static const float tq3_signs_dot[32] = {1,-1,1,1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,-1,1,1,1,-1,-1,1,-1};

// Precomputed: signs * inv_sqrt_32 so we can fold into one multiply in the dot
static const float tq3_signs_scaled[32] = {
     0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f,  0.17677669529663688f,
    -0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f, -0.17677669529663688f,
     0.17677669529663688f,  0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f,
    -0.17677669529663688f,  0.17677669529663688f, -0.17677669529663688f, -0.17677669529663688f,
     0.17677669529663688f, -0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f,
     0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f, -0.17677669529663688f,
    -0.17677669529663688f,  0.17677669529663688f,  0.17677669529663688f,  0.17677669529663688f,
    -0.17677669529663688f, -0.17677669529663688f,  0.17677669529663688f, -0.17677669529663688f
};

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

void ggml_vec_dot_tq3_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_tq3_0 * GGML_RESTRICT x = vx;
    const block_q8_0  * GGML_RESTRICT y = vy;
    const int nb = n / QK_TQ3_0;

#if defined(__AVX2__)
    // AVX2 path: math identity dot(dequant(q), y*d8) = inv_sqrt_32┬╖d┬╖d8 ┬╖ dot(centroids, butterfly(signs┬╖y))
    //
    // We use a hybrid approach:
    //  1) int8 sign-mul via _mm256_sign_epi8 (fast)
    //  2) Widen int8 ΓåÆ 4x __m256 floats via cvtepi8_epi16 + cvtepi32_ps
    //  3) Scalar butterfly on floats (5 stages, 80 ops total) ΓÇö exactly matches
    //     the scalar reference ordering, so we're guaranteed correct positions.
    //  4) Vectorized centroid multiply + horizontal-accumulating FMA
    //
    // The scalar butterfly here is cheap compared to the int8 widening and the
    // FMA chain. Trying to vectorize the butterfly with permutes required
    // careful pair-ordering gymnastics; the scalar version is obviously correct
    // and the compiler should still auto-vectorize the simple add/sub pairs.
    static const int8_t tq3_signs_i8[32] __attribute__((aligned(32))) = {
        1,-1, 1, 1,-1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,
        1,-1,-1, 1, 1,-1, 1,-1,-1, 1, 1, 1,-1,-1, 1,-1
    };

    __m256 acc = _mm256_setzero_ps();
    const __m256i sg = _mm256_load_si256((const __m256i *)tq3_signs_i8);

    for (int i = 0; i < nb; ++i) {
        const float d  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float d8 = GGML_CPU_FP16_TO_FP32(y[i].d);

        // 1. Load q8 int8s, apply signs
        const __m256i y_i8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        const __m256i sy_i8 = _mm256_sign_epi8(y_i8, sg);

        // 2. Widen int8 ΓåÆ 4x __m256 floats (32 values)
        const __m256i lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sy_i8));
        const __m256i hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(sy_i8, 1));

        float sy[32] __attribute__((aligned(32)));
        _mm256_store_ps(sy +  0, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo16))));
        _mm256_store_ps(sy +  8, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo16, 1))));
        _mm256_store_ps(sy + 16, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi16))));
        _mm256_store_ps(sy + 24, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi16, 1))));

        // 3. Scalar butterfly ΓÇö 5 stages, exactly matches scalar reference
        for (int step = 1; step < 32; step <<= 1) {
            for (int ii = 0; ii < 32; ii += step * 2) {
                for (int j = ii; j < ii + step; ++j) {
                    const float a = sy[j];
                    const float b = sy[j + step];
                    sy[j] = a + b;
                    sy[j + step] = a - b;
                }
            }
        }

        // 4. Unpack centroids (no scale; d and d8 fold into final)
        const uint8_t * qs = x[i].qs;
        uint32_t w0, w1, w2;
        memcpy(&w0, qs + 0, 4);
        memcpy(&w1, qs + 4, 4);
        memcpy(&w2, qs + 8, 4);

        float r[32] __attribute__((aligned(32)));
        r[0]  = tq3_centroids_dot[ w0        & 7];
        r[1]  = tq3_centroids_dot[(w0 >>  3) & 7];
        r[2]  = tq3_centroids_dot[(w0 >>  6) & 7];
        r[3]  = tq3_centroids_dot[(w0 >>  9) & 7];
        r[4]  = tq3_centroids_dot[(w0 >> 12) & 7];
        r[5]  = tq3_centroids_dot[(w0 >> 15) & 7];
        r[6]  = tq3_centroids_dot[(w0 >> 18) & 7];
        r[7]  = tq3_centroids_dot[(w0 >> 21) & 7];
        r[8]  = tq3_centroids_dot[(w0 >> 24) & 7];
        r[9]  = tq3_centroids_dot[(w0 >> 27) & 7];
        r[10] = tq3_centroids_dot[((w0 >> 30) | ((w1 & 1) << 2)) & 7];
        r[11] = tq3_centroids_dot[(w1 >>  1) & 7];
        r[12] = tq3_centroids_dot[(w1 >>  4) & 7];
        r[13] = tq3_centroids_dot[(w1 >>  7) & 7];
        r[14] = tq3_centroids_dot[(w1 >> 10) & 7];
        r[15] = tq3_centroids_dot[(w1 >> 13) & 7];
        r[16] = tq3_centroids_dot[(w1 >> 16) & 7];
        r[17] = tq3_centroids_dot[(w1 >> 19) & 7];
        r[18] = tq3_centroids_dot[(w1 >> 22) & 7];
        r[19] = tq3_centroids_dot[(w1 >> 25) & 7];
        r[20] = tq3_centroids_dot[(w1 >> 28) & 7];
        r[21] = tq3_centroids_dot[((w1 >> 31) | ((w2 & 3) << 1)) & 7];
        r[22] = tq3_centroids_dot[(w2 >>  2) & 7];
        r[23] = tq3_centroids_dot[(w2 >>  5) & 7];
        r[24] = tq3_centroids_dot[(w2 >>  8) & 7];
        r[25] = tq3_centroids_dot[(w2 >> 11) & 7];
        r[26] = tq3_centroids_dot[(w2 >> 14) & 7];
        r[27] = tq3_centroids_dot[(w2 >> 17) & 7];
        r[28] = tq3_centroids_dot[(w2 >> 20) & 7];
        r[29] = tq3_centroids_dot[(w2 >> 23) & 7];
        r[30] = tq3_centroids_dot[(w2 >> 26) & 7];
        r[31] = tq3_centroids_dot[(w2 >> 29) & 7];

        // 5. Vectorized dot: 4├ù FMAs of 8-wide vectors
        const __m256 cv0 = _mm256_load_ps(r +  0);
        const __m256 cv1 = _mm256_load_ps(r +  8);
        const __m256 cv2 = _mm256_load_ps(r + 16);
        const __m256 cv3 = _mm256_load_ps(r + 24);
        const __m256 sv0 = _mm256_load_ps(sy +  0);
        const __m256 sv1 = _mm256_load_ps(sy +  8);
        const __m256 sv2 = _mm256_load_ps(sy + 16);
        const __m256 sv3 = _mm256_load_ps(sy + 24);

        __m256 dot = _mm256_mul_ps(cv0, sv0);
        dot = _mm256_fmadd_ps(cv1, sv1, dot);
        dot = _mm256_fmadd_ps(cv2, sv2, dot);
        dot = _mm256_fmadd_ps(cv3, sv3, dot);

        const float scale = 0.17677669529663688f * d * d8;
        const __m256 scv = _mm256_set1_ps(scale);
        acc = _mm256_fmadd_ps(dot, scv, acc);
    }

    // Horizontal sum
    __m128 hi4 = _mm256_extractf128_ps(acc, 1);
    __m128 lo4 = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo4, hi4);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    *s = _mm_cvtss_f32(s1);
#elif defined(__AVX2__) && 0  // disabled: WIP AVX2 path had a butterfly sign bug; falls through to scalar
    // Same math identity as NEON path:
    //   dot(dequant(q), y*d8) = inv_sqrt_32 * d * d8 * dot(centroids, butterfly(signs┬╖y))
    // Butterfly runs on q8 side (int8 sign-mul ΓåÆ widen to float ΓåÆ 5-stage butterfly).
    // Centroid side is just a scalar lookup per value + float FMA.
    static const int8_t tq3_signs_i8[32] __attribute__((aligned(32))) = {
        1,-1, 1, 1,-1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,
        1,-1,-1, 1, 1,-1, 1,-1,-1, 1, 1, 1,-1,-1, 1,-1
    };

    __m256 acc = _mm256_setzero_ps();
    const __m256i sg = _mm256_load_si256((const __m256i *)tq3_signs_i8);

    for (int i = 0; i < nb; ++i) {
        const float d  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float d8 = GGML_CPU_FP16_TO_FP32(y[i].d);

        // Load q8 (32 int8s), multiply by signs
        const __m256i y_i8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        const __m256i sy_i8 = _mm256_sign_epi8(y_i8, sg);

        // Widen to int16 halves, then to int32, then to float32
        // Low 16 bytes ΓåÆ int16 x 16
        const __m256i sy_lo_i16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sy_i8));
        const __m256i sy_hi_i16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(sy_i8, 1));

        // Each half: 16 int16s ΓåÆ split into 4x __m256 of 8 floats
        // Lower 8 int16s of sy_lo
        __m256 a0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sy_lo_i16)));
        __m256 a1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sy_lo_i16, 1)));
        __m256 a2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sy_hi_i16)));
        __m256 a3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sy_hi_i16, 1)));
        // a0..a3 each hold 8 floats; together 32 values = full block

        // WHT butterfly on 32 floats (5 stages)
        // Stage 1 (step=1): within each 8-lane vec, pairs of (even,odd) ΓåÆ (e+o, e-o)
        // Stage 2 (step=2): within each 8-lane vec, pairs of 2 (lo2+hi2, lo2-hi2)
        // Stage 3 (step=4): within each 8-lane vec, lo4+hi4, lo4-hi4
        // Stage 4 (step=8): between vectors (a0+a1, a2+a3, a0-a1, a2-a3)
        // Stage 5 (step=16): between pairs of vectors

        // Stage 1 (step=1): pairs (even,odd) ΓåÆ (e+o, e-o)
        // For even lanes: want v[even] + v[odd]. For odd lanes: want v[even] - v[odd].
        // v-perm at even lane = v[even]-v[odd] (wrong, we want +)
        // v-perm at odd lane  = v[odd]-v[even] (wrong, we want v[even]-v[odd])
        // So: at even lanes use add; at odd lanes use perm-v (= v[even]-v[odd]).
        #define WHT_ST1(v) { \
            __m256 perm = _mm256_permute_ps(v, 0xB1); \
            __m256 add_ = _mm256_add_ps(v, perm);     /* even lanes: a+b */ \
            __m256 sub_ = _mm256_sub_ps(perm, v);     /* odd lanes: a-b (perm=a, v=b at odd) */ \
            v = _mm256_blend_ps(add_, sub_, 0xAA); \
        }
        WHT_ST1(a0); WHT_ST1(a1); WHT_ST1(a2); WHT_ST1(a3);
        #undef WHT_ST1

        // Stage 2 (step=2): pairs of 2 elements, same sign logic
        // v at lanes 0,1 = (a,b); lanes 2,3 = (c,d). Want (a+c, b+d, a-c, b-d).
        // swp shuffles to (c,d,a,b,g,h,e,f). At lanes 0,1: add. At lanes 2,3: swp-v = a-c, b-d.
        #define WHT_ST2(v) { \
            __m256 swp = _mm256_permute_ps(v, 0x4E); \
            __m256 add_ = _mm256_add_ps(v, swp); \
            __m256 sub_ = _mm256_sub_ps(swp, v); \
            v = _mm256_blend_ps(add_, sub_, 0xCC); \
        }
        WHT_ST2(a0); WHT_ST2(a1); WHT_ST2(a2); WHT_ST2(a3);
        #undef WHT_ST2

        // Stage 3 (step=4): lo4 ┬▒ hi4 within each 8-lane vec
        // v = [lo4|hi4], swp = [hi4|lo4]. Lanes 0-3: want lo+hi (= v+swp). Lanes 4-7: want lo-hi (= swp-v at those lanes gives hi-lo which is wrong).
        // Lanes 4-7: want lo-hi; swp[4..7]=lo, v[4..7]=hi, so swp-v = lo-hi Γ£ô
        #define WHT_ST3(v) { \
            __m256 swp = _mm256_permute2f128_ps(v, v, 0x01); \
            __m256 add_ = _mm256_add_ps(v, swp); \
            __m256 sub_ = _mm256_sub_ps(swp, v); \
            v = _mm256_blend_ps(add_, sub_, 0xF0); \
        }
        WHT_ST3(a0); WHT_ST3(a1); WHT_ST3(a2); WHT_ST3(a3);
        #undef WHT_ST3

        // Stage 4 (step=8): pair (a0,a1) ΓÇö positions [0..7] with [8..15]; (a2,a3) with [16..23] [24..31]
        __m256 b0 = _mm256_add_ps(a0, a1); // positions 0..7
        __m256 b1 = _mm256_sub_ps(a0, a1); // positions 8..15
        __m256 b2 = _mm256_add_ps(a2, a3); // positions 16..23
        __m256 b3 = _mm256_sub_ps(a2, a3); // positions 24..31

        // Stage 5 (step=16): pair (b0,b2) and (b1,b3)
        __m256 yb0 = _mm256_add_ps(b0, b2); // positions 0..7
        __m256 yb1 = _mm256_add_ps(b1, b3); // positions 8..15
        __m256 yb2 = _mm256_sub_ps(b0, b2); // positions 16..23
        __m256 yb3 = _mm256_sub_ps(b1, b3); // positions 24..31

        // Unpack centroids (no scale; d folds into final)
        const uint8_t * qs = x[i].qs;
        uint32_t w0, w1, w2;
        memcpy(&w0, qs + 0, 4);
        memcpy(&w1, qs + 4, 4);
        memcpy(&w2, qs + 8, 4);

        float r[32];
        r[0]  = tq3_centroids_dot[ w0        & 7];
        r[1]  = tq3_centroids_dot[(w0 >>  3) & 7];
        r[2]  = tq3_centroids_dot[(w0 >>  6) & 7];
        r[3]  = tq3_centroids_dot[(w0 >>  9) & 7];
        r[4]  = tq3_centroids_dot[(w0 >> 12) & 7];
        r[5]  = tq3_centroids_dot[(w0 >> 15) & 7];
        r[6]  = tq3_centroids_dot[(w0 >> 18) & 7];
        r[7]  = tq3_centroids_dot[(w0 >> 21) & 7];
        r[8]  = tq3_centroids_dot[(w0 >> 24) & 7];
        r[9]  = tq3_centroids_dot[(w0 >> 27) & 7];
        r[10] = tq3_centroids_dot[((w0 >> 30) | ((w1 & 1) << 2)) & 7];
        r[11] = tq3_centroids_dot[(w1 >>  1) & 7];
        r[12] = tq3_centroids_dot[(w1 >>  4) & 7];
        r[13] = tq3_centroids_dot[(w1 >>  7) & 7];
        r[14] = tq3_centroids_dot[(w1 >> 10) & 7];
        r[15] = tq3_centroids_dot[(w1 >> 13) & 7];
        r[16] = tq3_centroids_dot[(w1 >> 16) & 7];
        r[17] = tq3_centroids_dot[(w1 >> 19) & 7];
        r[18] = tq3_centroids_dot[(w1 >> 22) & 7];
        r[19] = tq3_centroids_dot[(w1 >> 25) & 7];
        r[20] = tq3_centroids_dot[(w1 >> 28) & 7];
        r[21] = tq3_centroids_dot[((w1 >> 31) | ((w2 & 3) << 1)) & 7];
        r[22] = tq3_centroids_dot[(w2 >>  2) & 7];
        r[23] = tq3_centroids_dot[(w2 >>  5) & 7];
        r[24] = tq3_centroids_dot[(w2 >>  8) & 7];
        r[25] = tq3_centroids_dot[(w2 >> 11) & 7];
        r[26] = tq3_centroids_dot[(w2 >> 14) & 7];
        r[27] = tq3_centroids_dot[(w2 >> 17) & 7];
        r[28] = tq3_centroids_dot[(w2 >> 20) & 7];
        r[29] = tq3_centroids_dot[(w2 >> 23) & 7];
        r[30] = tq3_centroids_dot[(w2 >> 26) & 7];
        r[31] = tq3_centroids_dot[(w2 >> 29) & 7];

        __m256 cv0 = _mm256_loadu_ps(r +  0);
        __m256 cv1 = _mm256_loadu_ps(r +  8);
        __m256 cv2 = _mm256_loadu_ps(r + 16);
        __m256 cv3 = _mm256_loadu_ps(r + 24);

        const float scale = 0.17677669529663688f * d * d8;
        const __m256 scv = _mm256_set1_ps(scale);

        __m256 dot0 = _mm256_mul_ps(cv0, yb0);
        dot0 = _mm256_fmadd_ps(cv1, yb1, dot0);
        dot0 = _mm256_fmadd_ps(cv2, yb2, dot0);
        dot0 = _mm256_fmadd_ps(cv3, yb3, dot0);

        acc = _mm256_fmadd_ps(dot0, scv, acc);
    }

    // Horizontal sum of acc
    __m128 acc_hi = _mm256_extractf128_ps(acc, 1);
    __m128 acc_lo = _mm256_castps256_ps128(acc);
    __m128 sum128 = _mm_add_ps(acc_lo, acc_hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    *s = _mm_cvtss_f32(sum128);
#elif defined(__ARM_NEON)
    // Key math identity: dot(dequant(q), y*d8)
    //   = inv_sqrt_32 * d * d8 * dot(signs ┬╖ butterfly(centroids), y)
    //   = inv_sqrt_32 * d * d8 * dot(centroids, butterfly(signs ┬╖ y))
    // ΓåÆ butterfly runs on the q8 side (once per block), centroids just get
    // multiplied and summed. No butterfly on floats per dot.

    float32x4_t acc = vdupq_n_f32(0.0f);

    // Preload signs as int8 vectors for the preconditioning
    static const int8_t tq3_signs_i8[32] = {
        1,-1, 1, 1,-1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,
        1,-1,-1, 1, 1,-1, 1,-1,-1, 1, 1, 1,-1,-1, 1,-1
    };
    int8x16_t sg0 = vld1q_s8(tq3_signs_i8 + 0);
    int8x16_t sg1 = vld1q_s8(tq3_signs_i8 + 16);

    for (int i = 0; i < nb; ++i) {
        const float d  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float d8 = GGML_CPU_FP16_TO_FP32(y[i].d);

        // --- Step 1: load q8 and apply signs (int8 mul, cheap) ---
        const int8_t * yq = y[i].qs;
        int8x16_t y0i = vld1q_s8(yq + 0);
        int8x16_t y1i = vld1q_s8(yq + 16);
        int8x16_t sy0 = vmulq_s8(y0i, sg0);
        int8x16_t sy1 = vmulq_s8(y1i, sg1);

        // Widen to int32 then float for butterfly
        int16x8_t sy0_lo = vmovl_s8(vget_low_s8(sy0));
        int16x8_t sy0_hi = vmovl_s8(vget_high_s8(sy0));
        int16x8_t sy1_lo = vmovl_s8(vget_low_s8(sy1));
        int16x8_t sy1_hi = vmovl_s8(vget_high_s8(sy1));

        float32x4_t a0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16 (sy0_lo)));
        float32x4_t a1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sy0_lo)));
        float32x4_t a2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16 (sy0_hi)));
        float32x4_t a3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sy0_hi)));
        float32x4_t a4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16 (sy1_lo)));
        float32x4_t a5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sy1_lo)));
        float32x4_t a6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16 (sy1_hi)));
        float32x4_t a7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sy1_hi)));

        // --- Step 2: WHT butterfly on signed-q8 (float) ---
        #define WHT_STAGE1(va) { \
            float32x4x2_t t = vuzpq_f32(va, va); \
            float32x4_t e = t.val[0]; \
            float32x4_t o = t.val[1]; \
            float32x4_t sum = vaddq_f32(e, o); \
            float32x4_t dif = vsubq_f32(e, o); \
            float32x4x2_t zp = vzipq_f32(sum, dif); \
            va = zp.val[0]; \
        }
        WHT_STAGE1(a0); WHT_STAGE1(a1); WHT_STAGE1(a2); WHT_STAGE1(a3);
        WHT_STAGE1(a4); WHT_STAGE1(a5); WHT_STAGE1(a6); WHT_STAGE1(a7);
        #undef WHT_STAGE1

        #define WHT_STAGE2(va) { \
            float32x2_t lo = vget_low_f32(va); \
            float32x2_t hi = vget_high_f32(va); \
            float32x2_t s2 = vadd_f32(lo, hi); \
            float32x2_t d2 = vsub_f32(lo, hi); \
            va = vcombine_f32(s2, d2); \
        }
        WHT_STAGE2(a0); WHT_STAGE2(a1); WHT_STAGE2(a2); WHT_STAGE2(a3);
        WHT_STAGE2(a4); WHT_STAGE2(a5); WHT_STAGE2(a6); WHT_STAGE2(a7);
        #undef WHT_STAGE2

        float32x4_t b0 = vaddq_f32(a0, a1);
        float32x4_t b1 = vaddq_f32(a2, a3);
        float32x4_t b2 = vaddq_f32(a4, a5);
        float32x4_t b3 = vaddq_f32(a6, a7);
        float32x4_t b4 = vsubq_f32(a0, a1);
        float32x4_t b5 = vsubq_f32(a2, a3);
        float32x4_t b6 = vsubq_f32(a4, a5);
        float32x4_t b7 = vsubq_f32(a6, a7);

        float32x4_t c0 = vaddq_f32(b0, b1);
        float32x4_t c1 = vaddq_f32(b2, b3);
        float32x4_t c2 = vaddq_f32(b4, b5);
        float32x4_t c3 = vaddq_f32(b6, b7);
        float32x4_t c4 = vsubq_f32(b0, b1);
        float32x4_t c5 = vsubq_f32(b2, b3);
        float32x4_t c6 = vsubq_f32(b4, b5);
        float32x4_t c7 = vsubq_f32(b6, b7);

        float32x4_t yb0 = vaddq_f32(c0, c1);
        float32x4_t yb1 = vaddq_f32(c2, c3);
        float32x4_t yb2 = vaddq_f32(c4, c5);
        float32x4_t yb3 = vaddq_f32(c6, c7);
        float32x4_t yb4 = vsubq_f32(c0, c1);
        float32x4_t yb5 = vsubq_f32(c2, c3);
        float32x4_t yb6 = vsubq_f32(c4, c5);
        float32x4_t yb7 = vsubq_f32(c6, c7);

        // --- Step 3: unpack centroids (no scale ΓÇö fold d into final) ---
        const uint8_t * qs = x[i].qs;
        uint32_t w0, w1, w2;
        memcpy(&w0, qs + 0, 4);
        memcpy(&w1, qs + 4, 4);
        memcpy(&w2, qs + 8, 4);

        float r[32];
        r[0] = tq3_centroids_dot[ w0        & 7];
        r[1] = tq3_centroids_dot[(w0 >>  3) & 7];
        r[2] = tq3_centroids_dot[(w0 >>  6) & 7];
        r[3] = tq3_centroids_dot[(w0 >>  9) & 7];
        r[4] = tq3_centroids_dot[(w0 >> 12) & 7];
        r[5] = tq3_centroids_dot[(w0 >> 15) & 7];
        r[6] = tq3_centroids_dot[(w0 >> 18) & 7];
        r[7] = tq3_centroids_dot[(w0 >> 21) & 7];
        r[8] = tq3_centroids_dot[(w0 >> 24) & 7];
        r[9] = tq3_centroids_dot[(w0 >> 27) & 7];
        r[10] = tq3_centroids_dot[((w0 >> 30) | ((w1 & 1) << 2)) & 7];
        r[11] = tq3_centroids_dot[(w1 >>  1) & 7];
        r[12] = tq3_centroids_dot[(w1 >>  4) & 7];
        r[13] = tq3_centroids_dot[(w1 >>  7) & 7];
        r[14] = tq3_centroids_dot[(w1 >> 10) & 7];
        r[15] = tq3_centroids_dot[(w1 >> 13) & 7];
        r[16] = tq3_centroids_dot[(w1 >> 16) & 7];
        r[17] = tq3_centroids_dot[(w1 >> 19) & 7];
        r[18] = tq3_centroids_dot[(w1 >> 22) & 7];
        r[19] = tq3_centroids_dot[(w1 >> 25) & 7];
        r[20] = tq3_centroids_dot[(w1 >> 28) & 7];
        r[21] = tq3_centroids_dot[((w1 >> 31) | ((w2 & 3) << 1)) & 7];
        r[22] = tq3_centroids_dot[(w2 >>  2) & 7];
        r[23] = tq3_centroids_dot[(w2 >>  5) & 7];
        r[24] = tq3_centroids_dot[(w2 >>  8) & 7];
        r[25] = tq3_centroids_dot[(w2 >> 11) & 7];
        r[26] = tq3_centroids_dot[(w2 >> 14) & 7];
        r[27] = tq3_centroids_dot[(w2 >> 17) & 7];
        r[28] = tq3_centroids_dot[(w2 >> 20) & 7];
        r[29] = tq3_centroids_dot[(w2 >> 23) & 7];
        r[30] = tq3_centroids_dot[(w2 >> 26) & 7];
        r[31] = tq3_centroids_dot[(w2 >> 29) & 7];

        float32x4_t cv0 = vld1q_f32(r +  0);
        float32x4_t cv1 = vld1q_f32(r +  4);
        float32x4_t cv2 = vld1q_f32(r +  8);
        float32x4_t cv3 = vld1q_f32(r + 12);
        float32x4_t cv4 = vld1q_f32(r + 16);
        float32x4_t cv5 = vld1q_f32(r + 20);
        float32x4_t cv6 = vld1q_f32(r + 24);
        float32x4_t cv7 = vld1q_f32(r + 28);

        // --- Step 4: dot(centroids, WHT(signs┬╖y)) into acc ---
        // All scaling (inv_sqrt_32 * d * d8) folded into one final multiply
        const float scale = 0.17677669529663688f * d * d8;
        float32x4_t scv = vdupq_n_f32(scale);

        float32x4_t dot0 = vmulq_f32(cv0, yb0);
        float32x4_t dot1 = vfmaq_f32(dot0, cv1, yb1);
        float32x4_t dot2 = vfmaq_f32(dot1, cv2, yb2);
        float32x4_t dot3 = vfmaq_f32(dot2, cv3, yb3);
        float32x4_t dot4 = vfmaq_f32(dot3, cv4, yb4);
        float32x4_t dot5 = vfmaq_f32(dot4, cv5, yb5);
        float32x4_t dot6 = vfmaq_f32(dot5, cv6, yb6);
        float32x4_t dot7 = vfmaq_f32(dot6, cv7, yb7);

        acc = vfmaq_f32(acc, dot7, scv);
    }

    *s = vaddvq_f32(acc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float d8 = GGML_CPU_FP16_TO_FP32(y[i].d);

        float rotated[32];
        const uint8_t * qs = x[i].qs;
        for (int j = 0; j < 32; ++j) {
            const int bit = j * 3;
            const int byte = bit / 8;
            const int shift = bit % 8;
            uint8_t idx = (qs[byte] >> shift) & 0x7;
            if (shift > 5) {
                idx |= (qs[byte + 1] << (8 - shift)) & 0x7;
            }
            rotated[j] = tq3_centroids_dot[idx] * d;
        }

        for (int step = 1; step < 32; step <<= 1) {
            for (int ii = 0; ii < 32; ii += step * 2) {
                for (int j = ii; j < ii + step; ++j) {
                    const float a = rotated[j];
                    const float b = rotated[j + step];
                    rotated[j] = a + b;
                    rotated[j + step] = a - b;
                }
            }
        }

        const float scale = 0.17677669529663688f * d8;
        float sumi = 0.0f;
        for (int j = 0; j < 32; ++j) {
            sumi += rotated[j] * tq3_signs_dot[j] * (float)y[i].qs[j];
        }
        sumf += sumi * scale;
    }
    *s = sumf;
#endif
}

// ============================================================================
// TQ4_0: 4-bit Lloyd-Max + 1-bit QJL residual
// ============================================================================

void quantize_row_tq4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_TQ4_0 == 0);
    block_tq4_0 * GGML_RESTRICT y = vy;
    quantize_row_tq4_0_ref(x, y, k);
}

// Scalar vec_dot for TQ4_0 x_cache Γïà Q8_0 y.
// Path: fully dequantize TQ4_0 (including QJL residual reconstruction) then dot with q8 values.
// This is simple and correct for Stage 1; fused math-identity path is Stage 2.
static const float tq4_dot_centroids[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
static const float tq4_dot_signs_A[32] = {
    1,-1,1,1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,-1,1,1,1,-1,-1,1,-1
};
static const float tq4_dot_signs_B[32] = {
    -1, 1,-1, 1, 1,-1,-1, 1, 1, 1,-1,-1, 1,-1, 1,-1,
    -1,-1, 1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,-1, 1
};

static inline void tq4_dot_wht32(float * GGML_RESTRICT x, const float * GGML_RESTRICT signs, bool inverse) {
    if (!inverse) {
        for (int i = 0; i < 32; ++i) x[i] *= signs[i];
    }
    for (int i = 0; i < 32; i += 2) {
        const float a = x[i], b = x[i+1];
        x[i] = a + b; x[i+1] = a - b;
    }
    for (int i = 0; i < 32; i += 4) {
        const float a0 = x[i], b0 = x[i+2];
        const float a1 = x[i+1], b1 = x[i+3];
        x[i] = a0 + b0; x[i+2] = a0 - b0;
        x[i+1] = a1 + b1; x[i+3] = a1 - b1;
    }
    for (int i = 0; i < 32; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float a = x[i+j], b = x[i+j+4];
            x[i+j] = a + b; x[i+j+4] = a - b;
        }
    }
    for (int i = 0; i < 32; i += 16) {
        for (int j = 0; j < 8; ++j) {
            const float a = x[i+j], b = x[i+j+8];
            x[i+j] = a + b; x[i+j+8] = a - b;
        }
    }
    for (int j = 0; j < 16; ++j) {
        const float a = x[j], b = x[j+16];
        x[j] = a + b; x[j+16] = a - b;
    }
    const float scale = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) x[i] *= scale;
    if (inverse) {
        for (int i = 0; i < 32; ++i) x[i] *= signs[i];
    }
}

void ggml_vec_dot_tq4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQ4_0 == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_tq4_0 * GGML_RESTRICT x = vx;
    const block_q8_0  * GGML_RESTRICT y = vy;

    const int64_t nb = n / QK_TQ4_0;
    // WHT is orthonormal with 1/sqrt(32) factor; since we apply it to y,
    // reconstructing x_hat and dotting with y is equivalent to dotting
    // x_hat_rotated with y_rotated. Math-identity trick:
    //   <x_hat, y> = <d┬╖c_q + d┬╖dj┬╖ΓêÜ(╧Ç/2)┬╖WHT_BΓü╗┬╣(sign_p), WHT_AΓü╗┬╣(y_rot_A)>
    //              = <d┬╖c_q, y_rot_A> + d┬╖dj┬╖ΓêÜ(╧Ç/2)┬╖<sign_p, WHT_B(y_rot_A)┬╖signs_B>
    // where y_rot_A = WHT_A(y_scaled┬╖signs_AΓü╗┬╣┬╖signs_A) ┬╖ (factors absorb via signs).
    // We operate entirely on the y_rotated side (1 block), keeping x in raw form.
    //
    // Layout of fused dot per block:
    //   1. Load q8 y values (int8) ΓåÆ float, multiply by d8
    //   2. Apply WHT-A to get y_rot
    //   3. Main term: sum_j c_q[j] * y_rot[j]  ΓåÆ multiply by d
    //   4. Apply WHT-B to y_rot (additional rotation on top) ΓåÆ y_rot_B
    //   5. Residual term: sum_j sign_p[j] * signs_B[j] * y_rot_B[j] ΓåÆ multiply by d┬╖dj┬╖ΓêÜ(╧Ç/2)
    //   6. sum of 2 terms
    const float sqrt_pi_over_2 = 1.2533141373155001f;

    float sumf = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d  = GGML_FP16_TO_FP32(x[i].d);
        const float dj = GGML_FP16_TO_FP32(x[i].dj);
        const float d8 = GGML_FP16_TO_FP32(y[i].d);

        // Math-identity derivation:
        //   Let H = normalized symmetric Hadamard ((1/ΓêÜ32)┬╖H_raw), D_A = diag(signs_A), both symmetric.
        //   Reference dequant uses WHT_A_inverse on r╠é to get x╠é:
        //     x╠é = WHT_A_inv(r╠é) = D_A ┬╖ H ┬╖ r╠é
        //   So <x╠é, y> = (D_A┬╖H┬╖r╠é)^T ┬╖ y = r╠é^T ┬╖ H^T ┬╖ D_A^T ┬╖ y = r╠é^T ┬╖ H ┬╖ D_A ┬╖ y = <r╠é, WHT_A_forward(y, signs_A)>
        //   (H┬╖D_A┬╖y is the FORWARD transform: signs applied first, then butterfly, then normalize.)
        // So we apply WHT-A FORWARD to y.
        float y_rot[32] __attribute__((aligned(32)));
        for (int j = 0; j < 32; ++j) {
            y_rot[j] = (float)y[i].qs[j] * d8;
        }
        tq4_dot_wht32(y_rot, tq4_dot_signs_A, false);

        // Main term: <d┬╖c_q, y_rot>
        float sum_main = 0.0f;
        for (int j = 0; j < 32; j += 2) {
            const uint8_t packed = x[i].qs[j/2];
            sum_main += tq4_dot_centroids[packed & 0x0F] * y_rot[j];
            sum_main += tq4_dot_centroids[(packed >> 4) & 0x0F] * y_rot[j+1];
        }

        // Residual term: <sign_p, WHT_B_forward_unsigned_normalized(y_rot ΓèÖ signs_B)>
        //   ├¬ = d┬╖dj┬╖ΓêÜ(╧Ç/2) ┬╖ WHT_BΓü╗┬╣(sign_p) = d┬╖dj┬╖ΓêÜ(╧Ç/2) ┬╖ D_B ┬╖ H ┬╖ sign_p
        //   <├¬, r_rotated> where r_rotated was d┬╖c_q + ├¬_term, we want <├¬_term, y_rot>
        //   <D_B┬╖H┬╖sign_p, y_rot> = <sign_p, H^T┬╖D_B^T┬╖y_rot> = <sign_p, H┬╖D_B┬╖y_rot> = <sign_p, WHT_B_forward(y_rot, signs_B)>
        float yr_B[32] __attribute__((aligned(32)));
        memcpy(yr_B, y_rot, sizeof(yr_B));
        tq4_dot_wht32(yr_B, tq4_dot_signs_B, false);

        const uint32_t sign_bits = ((uint32_t)x[i].qjl[0])
                                 | ((uint32_t)x[i].qjl[1] << 8)
                                 | ((uint32_t)x[i].qjl[2] << 16)
                                 | ((uint32_t)x[i].qjl[3] << 24);
        // Branchless: flip sign bit of yr_B[j] when sign_p bit is 0 (so +1 contributes yr_B, -1 contributes -yr_B).
        float sum_res = 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint32_t bits;
            memcpy(&bits, &yr_B[j], 4);
            const uint32_t flip = (1u ^ ((sign_bits >> j) & 1u)) << 31;
            bits ^= flip;
            float v;
            memcpy(&v, &bits, 4);
            sum_res += v;
        }

        sumf += d * sum_main + d * dj * sqrt_pi_over_2 * sum_res;
    }
    *s = sumf;
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            const GGML_F32_VEC ax = GGML_F32_VEC_LOAD(values);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}
