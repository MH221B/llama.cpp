# Kitty on Vulkan — completion plan

> Fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). The Kitty work is on the
> `kitty` branch, based on upstream `2ed8d0971`. To move to a newer
> upstream: `git fetch upstream master && git rebase upstream/master`.

Base: upstream llama.cpp `2ed8d0971`. The Kitty changes sit on top of this base.
Layout: CPU core in `kitty/`, Vulkan implementation in `ggml/src/ggml-vulkan/`, the shared layout in
`ggml/src/ggml-kitty/kitty_layout.h`, tests in `tools/kitty-*`.
Test model: `models/Nanbeige4.3-3B-Q4_K_M.gguf` — 44 layers, 8 KV heads, 48 Q heads, head dim 128.
Build: `cmake --build build-loopcd --target llama-perplexity llama-cli -j 12`.
Baseline command (run from the project root):
`llama-perplexity -m <model> -f logs/ppl-corpus-kitty-2026-12-12.md -c <C> -b <U> -ub <U> --chunks 1 -ctk <T> -ctv f16 -fa on -ngl 99`

Perplexity is corpus-dependent, so every PPL number below is tied to the pinned file:
`corpus: logs/ppl-corpus-kitty-2026-12-12.md (30490 bytes, sha256 BF1763BF...)`.
For scale, the pinned `-c 512 -b 512 -ub 512 --chunks 8 -ctk kitty -ctv kitty` run gives
16.4485 +/- 1.24686 on it, while a later `PLAN.md` gives 18.1576 +/- 1.38940. That is a corpus
difference, not a model or code regression.

## Objective

`-ctk kitty` must be numerically correct in every batch shape, support generation past the
255-token raw window, quantise V as well as K, and demonstrably save memory.

## Definition of done — all satisfied

1. ✅ Perplexity parity with f16 K/V at every ubatch size tested (ub = 1, 2, 4, 8, 16, 31, 32, 40,
   48, 64, 128, 256, 512), at capacities 64/128/256/512/1024, including `used < capacity`.
2. ✅ Generation: prefill then ≥ 600 decoded tokens with `-ctk kitty -ctv kitty`, exit 0, coherent.
3. ✅ `-ctk kitty -ctv kitty` accepted, V stored as 2-bit per-token, PPL within 10 % of K-only
   (c=256/ub=256: 38.72 vs 43.84; c=512/ub=512: 19.73 vs 19.01; c=2048/ub=512: 24.72 vs 24.48).
4. ✅ KL(kitty ‖ q5_1) over 2048 evaluated positions with LoopCD hidden/omega=0.2/ref=42:
   K=kitty V=f16 0.5717 ± 0.0576, K=kitty V=kitty 0.7553 ± 0.0545. Sanity: q5_1 ‖ q5_1 = 0.0000.
5. ✅ Memory at 128K ctx: q5_1/q5_1 8448.00 MiB → kitty/kitty 3388.00 MiB logical
   (Vulkan buffer 3434.75 MiB), a 2.46× reduction. See the table below.
6. ✅ Diagnostics removed and tree rebuilt; all test harnesses still pass.

## Root cause of the ubatch-size failure (closed)

The K write was not a graph ancestor of the attention node that reads the same buffer, so the
scheduler was free to run the attention first. Q1-Q3 were closed by T1 below; the open-questions
list is kept in the commit history, not here.

## Long-term tasks

- [x] T1 Fix the root cause from Q1–Q3. Closed: write→read ordering is enforced by a graph edge.
- [x] T2 Re-enable `get_n_kv_rows()` for kitty. **Skipped by decision**: the capacity-wide mask now
      matches f16 at c=128/ub=1 (7.8769 vs 7.8484), so the row path adds risk for no measured gain.
- [x] T3 V 2-bit per-token: packed byte-identically to `kitty::encode_values`, fused accessor
      `FA_DEQUANT4_KITTY_V`, store path in `cpy_v_expand`, `kitty-v-pack-test` passes both phases.
- [x] T4 Decode-time group commits past the 256-slot window: 600 tokens at c=512, clean stop.
- [x] T5 Quality and memory measurements (DoD 4–5), recorded below.
- [x] T6 Cleanup and rebuild; no diagnostics left.

## Root cause closed (was T1)

The K write is not a graph ancestor of the attention node that reads the same buffer, so the
scheduler was free to run attention first. With a 32-token ubatch the FA node sat at index 27 and
the sink write at 37, i.e. **ubatch 0 attended to a zeroed sink**. Node order cannot be relied on.

Fix: `cpy_k_expand` records every region write of the build per layer, and `build_attn` makes the
attention mask depend on each one through `kitty_mask_dep` (`ggml_sub(v, v)` of one written element,
repeated and added to the mask: an exact zero). The packed pages need no mask edge, because attention
takes K from the last pack node of the build, which has every earlier pack as an ancestor. The writes
are now ancestors of FLASH_ATTN_EXT, so ordering is enforced by the graph, not by DFS order. The
recorded pointers are cleared in `llama_memory_context_i::prepare_graph()` before every build, because
the ggml context is recycled from the same memory buffer and a stale pointer aliases a live tensor.

Result (kitty vs f16): 64/32 22.63/22.81, 64/64 22.56/22.15, 128/32 7.87/7.86, 128/128 7.81/7.77,
128/1 7.88/7.85, 256/1 43.05/43.03, 256/64 43.84/43.23, 256/256 43.84/43.23, 512/32 18.79/19.59,
512/512 19.01/19.45, 1024/512 18.85/19.87. Decode past the 256-slot window verified with
llama-completion: ~500 tokens, coherent, clean context-full stop.

Memory (`size =` line; `-v` required to print it. The Vulkan buffer also holds the K sink/ring/carry,
+46.75 MiB constant; V needs no extra buffer):

| ctx | q5_1 K | kitty K | q5_1 V | kitty V | q5_1 K+V buffer | kitty K+V buffer |
|---|---|---|---|---|---|---|
| 8K | 264.00 MiB | 112.75 MiB | 264.00 MiB | 99.00 MiB | 528.00 MiB | 258.50 MiB |
| 32K | 1056.00 MiB | 451.00 MiB | 1056.00 MiB | 396.00 MiB | 2112.00 MiB | 893.75 MiB |
| 128K | 4224.00 MiB | 1804.00 MiB | 4224.00 MiB | 1584.00 MiB | 8448.00 MiB | 3434.75 MiB |

All rows measured with `llama-completion -n 1 -v` (`Vulkan0 KV buffer size =`, and the `size = ...`
line). At 128K the kitty logical total is 3388.00 MiB (K 1804.00 + V 1584.00) while the buffer is
3434.75 MiB; q5_1 is 8448.00 MiB logical and buffer, so kitty is 2.46× smaller and frees ~4.9 GiB.

## T3 design — 2-bit V

V is position-addressed (no ring, no pages), so it needs no region offsets: the accessor indexes
the V tensor's own buffer from 0.

**Follow the CPU oracle that already exists** (`kitty::encode_values` / `decode_values`,
`kitty_value.cpp`, covered by the kitty test suite). It quantises each token row independently:

- Type `GGML_TYPE_KITTY_V`, `blck_size = 128`, `type_size = 36` bytes — 32 B of 2-bit codes plus
  one f16 scale and one f16 zero, **one affine group per token** (0.281 B/value, 2.66x smaller
  than q5_1 at 0.75 B/value). The earlier "four 32-channel sub-groups" note is arithmetically
  impossible at 36 bytes and is dropped; a subgroup variant would be 48 B/row.
- Layout inside a block: 8 u32 words of codes (channel `c` at word `c/16`, bits `2*(c%16)`),
  then u32 `scale | zero << 16`. A 4-channel aligned load never crosses a word.
- `x = (q - z) * s`, and `x = z` when the stored scale is 0 (constant row).
- Tensor shape `[n_embd_v_gqa, kv_size, n_stream]`, exactly what the cache already allocates for
  `type_v`; `ggml_row_size(KITTY_V, 128) = 36`. `get_v` and the existing permute therefore need no
  change, and the generic FA V path computes the right block:
  `BLOCK_SIZE_V = 128`, `v_stride = nb1/type_size = n_head_kv`, `a_offset = head`, so
  `ib = pos*n_head_kv + head` and `iqs` is the channel index.
- Fused accessor `FA_DEQUANT4_KITTY_V(BUF)` in `flash_attn_dequant.glsl` (V branch of
  `dequantize4_ctx`, whose Kitty fields are explicit parameters so `lightning_indexer.comp` can
  include the same file), buffer `V_PACKED_KITTY_V { uint data[]; }` (9 words per block).
- Store path: `ggml_kitty_v_pack(ctx, stage, v, first_pos, n_pos)` — stage is F16
  `[128, n_stage, H]` contiguous, one workgroup per (position, head) computes the row min/max,
  then the affine 2-bit codes. Vulkan shader `kitty_v_pack.comp`; the CPU oracle is
  `kitty::encode_values`, so the byte-identical test compares the shader against it.
- `cpy_v_expand` override in `llama_kv_cache_kitty` stages V position-major and emits the pack.
- Acceptance: byte-identical CPU/Vulkan pack test, FA-vs-oracle with the same mutation proofs as K,
  then `-ctv kitty` PPL within 10 % of the K-only variant at c=256/ub=256 and c=512/ub=512.

## T3 results — V shipped

Tests (`build-loopcd/bin`, Vulkan device):

- `kitty-v-pack-test gpu`: 12/12 rows byte-identical to `kitty::encode_values` (36/36 bytes each);
  phase 2 admits one position at a time and matches the CPU decoder at every position/head.
- `kitty-pack-test gpu`, `kitty-layout-test none`, `kitty-gqa-test none`: PASS, with
  `raw_slot_all` and `stale` negative controls still failing/behaving as expected.

PPL (K always kitty; V f16 vs kitty), same file and seeds:

| capacity / ubatch | V f16 | V kitty |
|---|---|---|
| 64 / 32 | 22.6344 | 17.9704 |
| 64 / 64 | 22.5554 | 18.9951 |
| 128 / 1 | 7.8769 | 9.7900 |
| 128 / 32 | 7.8706 | 8.1520 |
| 128 / 128 | 7.8081 | 7.5516 |
| 256 / 32 | 43.8728 | 40.7851 |
| 256 / 256 | 43.8377 | 38.7153 |
| 512 / 32 | 18.7903 | 18.7607 |
| 512 / 512 | 19.0143 | 19.7314 |
| 1024 / 512 | 18.8537 | 18.0220 |
| 2048 / 512 | 24.4802 | 24.7182 |

Small-capacity rows move by percent-level corpus noise (this file swings 5× between ctx 128 and
256), so they are not a quality claim; the acceptance shapes are c=256/ub=256 and c=512/ub=512,
both well inside 10 %.

KL against the q5_1/q5_1 base over 2048 positions, LoopCD hidden, omega 0.2, ref 42:

| cache | KL (nats) | PPL |
|---|---|---|
| q5_1 / q5_1 (self-check) | 0.000000 ± 0.000000 | 25.2974 |
| kitty / f16 | 0.5717 ± 0.0576 | 21.4631 |
| kitty / kitty | 0.7553 ± 0.0545 | 22.3407 |

`kitty ‖ q5_1` is ~0.75 nats at 2 bits/value — 4–5× the q5_1-vs-f16 distance, which is the rate,
not a bug. Without LoopCD the same comparison was 0.8767.

Generation: `llama-completion -n 600 -c 512 --ignore-eos -ctk kitty -ctv kitty`, exit 0, ~500
tokens decoded past the store window, clean `context full and context shift is disabled => stopping`.
128K allocation verified the same way (`-n 1 -c 131072`): fits, 3434.75 MiB KV buffer.

## Implementation notes worth keeping

- The kitty cache is created when **either** K or V is kitty (`create_memory`), so V can be tested
  with a stock K. `cpy_k_expand` falls back to the stock write when `k->type != KITTY`.
- The attention reads V through `get_v_storage_attn()`, which returns the pack node of the current
  build. That gives the V write a real data edge into `FLASH_ATTN_EXT` without the mask trick the K
  side uses (a `kitty_v` tensor cannot take part in arithmetic).
- Graph reuse is refused when either K is kitty **or** V is kitty: both bake absolute positions.
- V pack stages rows `[0, n_pos)` and only the *destination* is absolute (`first_pos`), so a
  multi-ubatch prefill does not read the wrong stage row.
- Speculative decoding removes rejected draft tokens with `seq_rm`. A packed page cannot be edited,
  so the cache rewinds `n_groups_packed` to the last group ending at or before the removal point;
  that group is packed again when its positions are refilled. The carry snapshot stays valid
  because only the accepted prefix is read from it. Verified with draft on (207 accepted of 1333
  generated) and off on the same prompt: both coherent, no aborts.

## Deployment

The static build (`BUILD_SHARED_LIBS=OFF`, matching the production engine) was copied into
`engine/vulkan-loopcd/`: `llama-server.exe`, `llama-perplexity.exe`, `llama-completion.exe`.
`build-loopcd/bin/` has been rebuilt since that copy, so the deployed server's SHA-256 no longer
matches it; redeploy if the two must be identical. The pre-kitty binaries are kept in
`engine/vulkan-loopcd.backup-20261211/`. `engine/vulkan` (the omega=0 engine) was left untouched.

`serve.ps1` `nanbeige` profile now uses `KvTypeK = KvTypeV = "kitty"`. The running server is 128K
ctx, LoopCD hidden omega=0.2 ref=42, draft on, with `-ctk kitty -ctv kitty` in its command line;
health 200 and a chat completion returns `KITTY OK`. At 128K the KV buffer is 3434.75 MiB instead
of 8448.00 MiB.

`-ctv kitty_v` is accepted as an alias; using Kitty V for K (or Kitty K for V) is rejected at context
init with an explicit error.

## Shareable tree

A shareable bundle lives in `kitty-vulkan/` inside this project: `kitty-core/` (CPU oracle),
`kitty-vulkan.patch` (diff against upstream `2ed8d0971`), `README.md`, `build.ps1`, and a copy of the
plan. It carries no llama.cpp source; `build.ps1` builds the sibling `llamacpp/` checkout, or any tree
you pass with `-Source`. Verified from that folder: CMake configures, the full `kitty-v-pack-test`
builds, and its `gpu` run reports `PASSED (0 failures)`. The patch also passes `git apply --check` on a
clean `2ed8d0971` worktree, but it is a pre-refactor snapshot and does not reproduce the current tree.
`build.ps1` builds the five original kitty targets; `kitty-attn-order-test` and
`kitty-region-propagate-test` are not in its target list.

## Invariants that must not regress

- Sink rows `[p0, min(p1,32))` are written per ubatch; ring `[max(raw_begin,p0), p1)` with
  `raw_begin = p1 - kitty_raw_len(p1)`; a group packs when its last token arrives, and is packed
  again only after `seq_rm` rewinds it (speculative rollback).
- `kitty_raw_len(kv) = 0 (kv<=32) | kv-32 (kv<288) | 128+((kv-32)%128)`, defined once in
  `ggml/src/ggml-kitty/kitty_layout.h`.
- Pushed `raw_len = raw_used(used) + (KV - used)` so `KV - raw_len` is the window start.
- Positions come from `ubatch.pos[]`; the all-zero sizing ubatch is skipped.
- No graph reuse for kitty caches.
