#pragma once

/*
 * Fixed layout of the Kitty KV cache, shared by the format core, the CPU
 * backend and the Vulkan shaders.
 *
 * One K page per (group, head), one V block per (position, head).
 *
 * K page, in words of 4 bytes, little-endian:
 *
 *   word    0  scale    128 x binary16
 *   word   64  zero     128 x binary16
 *   word  128  index    128 x uint8, one promoted slot per channel
 *   word  160  dense    128 channels x 8 words
 *   word 1184  sparse    16 slots x 8 words
 *
 * V block:
 *
 *   words 0..7  2-bit codes, channel c at word c/16, bits 2*(c%16)
 *   word  8     scale | zero << 16, both binary16
 */

#include <stdint.h>

#define KITTY_CHANNELS      128u
#define KITTY_GROUP_TOKENS  128u
#define KITTY_BOOST          16u

#define KITTY_PAGE_WORDS   1312u
#define KITTY_PAGE_BYTES   5248u

#define KITTY_W_SCALE         0u
#define KITTY_W_ZERO         64u
#define KITTY_W_SLOT        128u
#define KITTY_W_DENSE       160u
#define KITTY_W_SPARSE     1184u

#define KITTY_SINK_TOKENS    32u
#define KITTY_RING_SLOTS    256u

#define KITTY_V_BYTES        36u
#define KITTY_V_WORDS         9u

/* Raw window length. The cache keeps the trailing one or two groups unpacked,
 * so attention reads positions from kv - kitty_raw_len(kv) to kv - 1 from the
 * F16 ring instead of from packed pages. */
static inline uint32_t kitty_raw_len(uint32_t kv) {
    if (kv <= KITTY_SINK_TOKENS) {
        return 0;
    }
    if (kv < KITTY_SINK_TOKENS + 2u * KITTY_GROUP_TOKENS) {
        return kv - KITTY_SINK_TOKENS;
    }
    return KITTY_GROUP_TOKENS + (kv - KITTY_SINK_TOKENS) % KITTY_GROUP_TOKENS;
}
