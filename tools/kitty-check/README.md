# kitty-check — Phase C, task C-2

Prefill-only measurement harness for the Kitty KV format. Opt-in: it is only
built when `LLAMA_KITTY_DIR` points at the `kitty/` directory, so a normal
engine build is unaffected.

It is **not** an adapter and **not** a shippable path. It decodes a prompt in
`G`-token slices, replaces the committed K rows of each completed group with
their Kitty reconstruction inside the ordinary F32 cache tensor, and reports
three numbers: whether that write-back is bit-exact, whether the engine's
attention still agrees with an FP32 oracle over the same numbers, and what the
reconstruction costs in KL against a stock run.

## Build

```sh
cmake -S <llamacpp> -B <build> -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
      -DLLAMA_KITTY_DIR=<repo>/kitty
cmake --build <build> --target kitty-check
```

## Run

```sh
kitty-check -m model.gguf --n 2048 --g 128 --boost 16 --eval-stride 16 \
            --text-file <some text>
```

Options: `--gate2-layer L`, `--gate2-slice S`, `--no-pack`, `--ngl`,
`--threads`, `--cache-k T`, `--cache-v T`, `--probe-k T` (T one of the cache
types in `--help`; `--probe-k` rejects `f32`, which is the `--no-pack` control),
`--ref logits.bin`, `--save-logits logits.bin`, `--ref-only`.

Exit code: 0 when every gate passes, 1 when any gate fails. A gate that cannot
measure (no reference logits, no attention capture, geometry mismatch, an oracle
that does not reproduce `kitty_ref_attn` exactly) is a failure, not a skip.

## What it does, in order

1. Loads the model with stock Vulkan, single sequence, no draft, no server.
   K and V cache types default to `GGML_TYPE_F32` (`--cache-k` / `--cache-v`
   override them). A run that writes back reconstructions stops unless K is
   F32, because the F32 cache is what makes the bit-exact round trip possible.
2. Decodes the prompt as `n/G` separate `llama_decode` calls of exactly `G`
   tokens each, so a slice boundary is always a group boundary. `n_ubatch` is
   `G`, so the engine never splits a slice internally.
3. Before each write-back it asserts, from the live cell table, that cell `i`
   holds position `i`. If that ever fails it aborts rather than writing to the
   wrong rows.
4. After each slice it reads the `G` committed K rows per layer to the host,
   encodes and decodes one `(group, head)` slice per KV head, and writes the
   reconstruction back with `ggml_backend_tensor_set`. The tail of an
   incomplete final group (only possible if `n % G != 0`, which the CLI
   rejects) is never packed.
5. Gate 1 reads the same rows back off the device and compares bit patterns.
6. Gate 2 captures the live `GGML_OP_FLASH_ATTN_EXT` node of one layer through
   `llama_context_params.cb_eval`, at the last query token of a chosen slice,
   together with its `src[0..2]` (the Q, K and V the engine actually read), and
   compares the engine output against a single-query FP32 oracle over exactly
   those numbers. That oracle is transcribed from `kitty::ref_attention`; it
   is validated against `kitty_ref_attn` itself in the same run.
7. Gate 3 runs the identical slicing a second time with `--no-pack`
   semantics absent, i.e. with reconstructions written back, and reports the
   full-vocabulary KL of every evaluated position's logits against the first
   run.

## Caveats that matter when reading the numbers

* `kitty::ref_attention` takes packed planes for the whole sequence and cannot
  express a raw tail, which is exactly what a live decode has. Gate 2 therefore
  uses a one-query transcription of the same loop, over raw arrays. It is
  checked against `kitty_ref_attn` on an all-packed case and prints 0 error; if
  that check ever prints a non-zero number the gate-2 comparison is not
  trustworthy.
* The engine casts a F32 K/V cache to F16 inside the graph before flash
  attention. Gate 2 reads the post-cast tensors, so the comparison is over the
  numbers the kernel actually consumed.
* Gate 3's baseline is a stock F32 K cache, not q5_1. That is the strict
  control for "what does the format cost", but it is not the spec's
  "KL(q5_1 || candidate)" number, which would be smaller because q5_1 is
  itself lossy.
* A completed group is packed immediately on completion, as task C-2
  specifies. The shipped cache keeps the newest group raw (up to 255 tokens),
  so these numbers are if anything pessimistic.
* `--no-pack` is the control: with it, gate 3 must print exactly 0.000000 and
  gate 2 still measures the kernel. Any non-zero KL under `--no-pack` means the
  harness itself is introducing divergence.
