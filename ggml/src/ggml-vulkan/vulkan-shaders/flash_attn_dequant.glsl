// Asymmetric K/V flash attention: aliased SSBO views of bindings 1 (K) and 2 (V)
// covering every supported FA element type, plus an uber dequantize4() that
// switches on FaTypeK / FaTypeV. After spec-constant specialization the driver
// folds away every path except the one matching the K/V type for this pipeline.
//
// Included by flash_attn.comp and flash_attn_cm1.comp. Not included by
// flash_attn_cm2.comp, which has its own buffer_reference-based decode path.
//
// We use macros (rather than per-quant decode functions taking a struct) on
// purpose: the FA shaders don't enable GL_EXT_shader_explicit_arithmetic_types_float16
// when FLOAT16 isn't defined, which makes float16-containing struct values
// illegal to return from / pass to functions. Macros expand inline where the
// float16 stays in storage and is converted to FLOAT_TYPE at use.

// F32 is fed as a vec4 "block" (4 floats), matching what dequant_funcs_cm2.glsl
// does for F32 in the cm2 shader. FaBlockBytesK/V == 16 for F32.
layout (binding = 1) readonly buffer K_PACKED_F32  { vec4 data[]; }                k_packed_f32;
layout (binding = 2) readonly buffer V_PACKED_F32  { vec4 data[]; }                v_packed_f32;

layout (binding = 1) readonly buffer K_PACKED_Q4_0 { block_q4_0_packed16 data[]; } k_packed_q4_0;
layout (binding = 2) readonly buffer V_PACKED_Q4_0 { block_q4_0_packed16 data[]; } v_packed_q4_0;
layout (binding = 1) readonly buffer K_PACKED_Q4_1 { block_q4_1_packed16 data[]; } k_packed_q4_1;
layout (binding = 2) readonly buffer V_PACKED_Q4_1 { block_q4_1_packed16 data[]; } v_packed_q4_1;
layout (binding = 1) readonly buffer K_PACKED_Q5_0 { block_q5_0_packed16 data[]; } k_packed_q5_0;
layout (binding = 2) readonly buffer V_PACKED_Q5_0 { block_q5_0_packed16 data[]; } v_packed_q5_0;
layout (binding = 1) readonly buffer K_PACKED_Q5_1 { block_q5_1_packed16 data[]; } k_packed_q5_1;
layout (binding = 2) readonly buffer V_PACKED_Q5_1 { block_q5_1_packed16 data[]; } v_packed_q5_1;
layout (binding = 1) readonly buffer K_PACKED_Q8_0 { block_q8_0_packed16 data[]; } k_packed_q8_0;
layout (binding = 2) readonly buffer V_PACKED_Q8_0 { block_q8_0_packed16 data[]; } v_packed_q8_0;
layout (binding = 1) readonly buffer K_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } k_packed_iq4_nl;
layout (binding = 2) readonly buffer V_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } v_packed_iq4_nl;

layout (binding = 1) readonly buffer K_PACKED_BF16 { u16vec4 data[]; } k_packed_bf16;
layout (binding = 2) readonly buffer V_PACKED_BF16 { u16vec4 data[]; } v_packed_bf16;

layout (binding = 1) readonly buffer K_PACKED_TQ { uint16_t data[]; } k_packed_tq;
layout (binding = 2) readonly buffer V_PACKED_TQ { uint16_t data[]; } v_packed_tq;

const float tq3_centroids[8] = float[8](-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519);
const float tq4_centroids[16] = float[16](-2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
                                           0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326);
const float tq_signs_a[32] = float[32](1,-1,1,1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,-1,1,1,1,-1,-1,1,-1);
const float tq_signs_b[32] = float[32](-1,1,-1,1,1,-1,-1,1,1,1,-1,-1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,1);

void tq_inverse(inout float x[32], bool signs_b) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        for (uint i = 0u; i < 32u; i += 2u * step) {
            for (uint j = i; j < i + step; ++j) {
                float a = x[j], b = x[j + step];
                x[j] = a + b;
                x[j + step] = a - b;
            }
        }
    }
    for (uint i = 0u; i < 32u; ++i) {
        x[i] *= 0.17677669529663688 * (signs_b ? tq_signs_b[i] : tq_signs_a[i]);
    }
}

#define FA_DEQUANT4_TQ3(BUF) { \
    uint base = (a_offset + ib) * 7u; \
    float d = unpackHalf2x16(uint(BUF.data[base + 6u])).x; \
    float r[32]; \
    for (uint j = 0u; j < 32u; ++j) { \
        uint bit = j * 3u, word = bit / 16u, shift = bit % 16u; \
        uint q = uint(BUF.data[base + word]) >> shift; \
        if (shift > 13u) q |= uint(BUF.data[base + word + 1u]) << (16u - shift); \
        r[j] = tq3_centroids[q & 7u] * d; \
    } \
    tq_inverse(r, false); \
    return FLOAT_TYPEV4(r[iqs], r[iqs + 1u], r[iqs + 2u], r[iqs + 3u]); \
}

#define FA_DEQUANT4_TQ4(BUF) { \
    uint base = (a_offset + ib) * 12u; \
    float d = unpackHalf2x16(uint(BUF.data[base + 10u])).x; \
    float dj = unpackHalf2x16(uint(BUF.data[base + 11u])).x; \
    uint bits = uint(BUF.data[base + 8u]) | (uint(BUF.data[base + 9u]) << 16u); \
    float r[32], rr[32]; \
    for (uint j = 0u; j < 32u; ++j) { \
        uint q = (uint(BUF.data[base + j / 4u]) >> (4u * (j % 4u))) & 15u; \
        r[j] = d * tq4_centroids[q]; \
        rr[j] = (((bits >> j) & 1u) != 0u ? 1.0 : -1.0) * d * dj * 1.2533141373155001; \
    } \
    tq_inverse(rr, true); \
    for (uint j = 0u; j < 32u; ++j) r[j] += rr[j]; \
    tq_inverse(r, false); \
    return FLOAT_TYPEV4(r[iqs], r[iqs + 1u], r[iqs + 2u], r[iqs + 3u]); \
}

layout (binding = 1) readonly buffer K_PACKED_KITTY { uint data[]; } k_packed_kitty;

#define FA_DEQUANT4_KITTY(BUF) {                                                         \
    uint kitty_pos = kv_pos;                                                              \
    uint kitty_c = iqs;                                                                   \
    uint kitty_h = kitty_head;                                                            \
    uint kitty_H = kitty_heads;                                                           \
    FLOAT_TYPEV4 kitty_out;                                                               \
    if (kitty_pos < KITTY_SINK_TOKENS) {                                                  \
        uint w = (kitty_nb11 >> 2) + ((kitty_pos * kitty_H + kitty_h) * KITTY_CHANNELS + kitty_c) / 2u; \
        vec2 lo = unpackHalf2x16(BUF.data[w]);                                            \
        vec2 hi = unpackHalf2x16(BUF.data[w + 1u]);                                       \
        kitty_out = FLOAT_TYPEV4(lo.x, lo.y, hi.x, hi.y);                                 \
    } else if (kitty_pos + kitty_nb13 >= kitty_n_kv) {                                    \
        uint slot = kitty_pos % KITTY_RING_SLOTS;                                         \
        uint w = (kitty_nb12 >> 2) + ((slot * kitty_H + kitty_h) * KITTY_CHANNELS + kitty_c) / 2u; \
        vec2 lo = unpackHalf2x16(BUF.data[w]);                                            \
        vec2 hi = unpackHalf2x16(BUF.data[w + 1u]);                                       \
        kitty_out = FLOAT_TYPEV4(lo.x, lo.y, hi.x, hi.y);                                 \
    } else {                                                                             \
        uint page = (kitty_pos - KITTY_SINK_TOKENS) / KITTY_GROUP_TOKENS;                 \
        uint lane = (kitty_pos - KITTY_SINK_TOKENS) % KITTY_GROUP_TOKENS;                 \
        uint base = (page * kitty_H + kitty_h) * KITTY_PAGE_WORDS;                        \
        for (uint j = 0u; j < 4u; ++j) {                                                 \
            uint c = kitty_c + j;                                                         \
            vec2 sp = unpackHalf2x16(BUF.data[base + c / 2u]);                            \
            vec2 zp = unpackHalf2x16(BUF.data[base + KITTY_W_ZERO + c / 2u]);             \
            float s = ((c & 1u) == 0u) ? sp.x : sp.y;                                    \
            float z = ((c & 1u) == 0u) ? zp.x : zp.y;                                    \
            uint slot = (BUF.data[base + KITTY_W_SLOT + c / 4u] >> (8u * (c & 3u))) & 255u; \
            uint dense = BUF.data[base + KITTY_W_DENSE + c * 8u + lane / 16u];            \
            uint sprs = slot < KITTY_BOOST ? BUF.data[base + KITTY_W_SPARSE + slot * 8u + lane / 16u] : 0u; \
            uint sh = 2u * (lane & 15u);                                                  \
            uint q = ((dense >> sh) & 3u) | (((sprs >> sh) & 3u) << 2u);                 \
            kitty_out[j] = FLOAT_TYPE((s == 0.0) ? z : (float(q) - z) * s);               \
        }                                                                                \
    }                                                                                    \
    return kitty_out;                                                                    \
}

// Kitty V: one 36-byte affine block per (position, head). The generic V
// coordinate path gives ib = pos*n_heads + head (BLOCK_SIZE_V is 128, so a
// 4-channel load never spills into the next block) and iqs = channel, which is
// exactly what the layout needs. Words 0..7 hold the 2-bit codes (channel c at
// word c/16, bits 2*(c%16)); word 8 holds scale | zero << 16.
layout (binding = 2) readonly buffer V_PACKED_KITTY_V { uint data[]; } v_packed_kitty_v;

#define FA_DEQUANT4_KITTY_V(BUF) {                                                \
    uint kitty_vb = a_offset + ib;                                                \
    uint kitty_vc = iqs;                                                          \
    uint kitty_vsz = BUF.data[kitty_vb * KITTY_V_WORDS + KITTY_V_WORDS - 1u];     \
    FLOAT_TYPE kitty_vs = FLOAT_TYPE(unpackHalf2x16(kitty_vsz).x);                \
    FLOAT_TYPE kitty_vz = FLOAT_TYPE(unpackHalf2x16(kitty_vsz).y);                \
    uint kitty_vw = BUF.data[kitty_vb * KITTY_V_WORDS + kitty_vc / 16u];          \
    uint kitty_vsh = 2u * (kitty_vc % 16u);                                       \
    if (kitty_vs == FLOAT_TYPE(0.0)) {                                            \
        return FLOAT_TYPEV4(kitty_vz);                                            \
    }                                                                             \
    return FLOAT_TYPEV4(                                                          \
        (FLOAT_TYPE((kitty_vw >> (kitty_vsh + 0u)) & 3u) - kitty_vz) * kitty_vs,  \
        (FLOAT_TYPE((kitty_vw >> (kitty_vsh + 2u)) & 3u) - kitty_vz) * kitty_vs,  \
        (FLOAT_TYPE((kitty_vw >> (kitty_vsh + 4u)) & 3u) - kitty_vz) * kitty_vs,  \
        (FLOAT_TYPE((kitty_vw >> (kitty_vsh + 6u)) & 3u) - kitty_vz) * kitty_vs); \
}

// Q4_1 and Q5_1 packed32 views: aliased to the same memory as the packed16
// views, used by the MMQ K-side hot path for fast 4-uint loads.
layout (binding = 1) readonly buffer K_PACKED_Q4_1_P32 { block_q4_1_packed32 data[]; } k_packed_q4_1_p32;
layout (binding = 1) readonly buffer K_PACKED_Q5_1_P32 { block_q5_1_packed32 data[]; } k_packed_q5_1_p32;

// Per-quant decode bodies are expanded once for the K view set and once for
// the V view set. The macros take the buffer name as a parameter.
#define FA_DEQUANT4_F32(BUF) \
    return FLOAT_TYPEV4(BUF.data[a_offset + ib]);

#define FA_DEQUANT4_Q4_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles - FLOAT_TYPE(8.0f));                  \
}

#define FA_DEQUANT4_Q4_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * nibbles                                        \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q5_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = uint(BUF.data[a_offset + ib].qh[0])                                                 \
            | (uint(BUF.data[a_offset + ib].qh[1]) << 16);                                        \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb - FLOAT_TYPE(16.0f));            \
}

#define FA_DEQUANT4_Q5_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = BUF.data[a_offset + ib].qh;                                                         \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb)                                 \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q8_0(BUF) {                                                                   \
    const i8vec2 v0 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2    ])).xy;               \
    const i8vec2 v1 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2 + 1])).xy;               \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * FLOAT_TYPEV4(v0.x, v0.y, v1.x, v1.y);          \
}

#define FA_DEQUANT4_IQ4_NL(BUF) {                                                                 \
    const uint shift = (iqs & 0x10) >> 2;                                                         \
    const uint qs_i = (iqs & 0xC) >> 1;                                                           \
    const uint qsw = uint(BUF.data[a_offset + ib].qs[qs_i])                                       \
                   | (uint(BUF.data[a_offset + ib].qs[qs_i + 1u]) << 16);                         \
    const FLOAT_TYPE d = FLOAT_TYPE(BUF.data[a_offset + ib].d);                                   \
    const u8vec4 q = unpack8((qsw >> shift) & 0x0F0F0F0Fu);                                       \
    return d * FLOAT_TYPEV4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],                               \
                            kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]);                              \
}

#define FA_DEQUANT4_BF16(BUF) \
    return FLOAT_TYPEV4(bf16_to_fp32(uvec4(BUF.data[(a_offset + ib) / 4])));

// Kitty fields are explicit arguments, so this file also compiles in shaders
// with a different push-constant layout (lightning_indexer).
FLOAT_TYPEV4 dequantize4_ctx(uint ib, uint iqs, uint a_offset, uint binding_idx, uint kv_pos,
                             uint kitty_nb11, uint kitty_nb12, uint kitty_nb13, uint kitty_n_kv,
                             uint kitty_heads, uint kitty_head) {
    if (binding_idx == BINDING_IDX_K) {
        switch (FaTypeK) {
            case GGML_TYPE_TQ3_0: FA_DEQUANT4_TQ3(k_packed_tq)
            case GGML_TYPE_TQ4_0: FA_DEQUANT4_TQ4(k_packed_tq)
            case GGML_TYPE_KITTY: FA_DEQUANT4_KITTY(k_packed_kitty)
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (k_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(k_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(k_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(k_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(k_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(k_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(k_packed_iq4_nl)
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(k_packed_bf16)
        }
    } else {
        switch (FaTypeV) {
            case GGML_TYPE_TQ3_0: FA_DEQUANT4_TQ3(v_packed_tq)
            case GGML_TYPE_TQ4_0: FA_DEQUANT4_TQ4(v_packed_tq)
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (v_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(v_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(v_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(v_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(v_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(v_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(v_packed_iq4_nl)
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(v_packed_bf16)
            case GGML_TYPE_KITTY_V: FA_DEQUANT4_KITTY_V(v_packed_kitty_v)
        }
    }
    // GLSL cannot reject a missing case, so the host admits only decodable types
    // and F16 never calls this. NaN, not zeros, so a broken decode cannot pass
    // as a valid value.
    return FLOAT_TYPEV4(uintBitsToFloat(0x7FC00000u));
}
