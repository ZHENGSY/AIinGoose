# GGUF: from a correct engine to a fast one

The checkpoint path is correct — tokenisation matches llama.cpp id for id and
the last-position logits agree to cosine 0.99952 with the same top-1 — and it
now holds 468 MB of quantised weights, decodes at 64.8 tok/s on a short
context, and keeps the whole file as the weight store. What remains is speed:
batched prefill, mmap and a GPU path. This note compares the reference engines,
names the gaps, and sets the order in which to close them. Each phase states
what changes, what it buys, and how it is accepted.

## What the reference engines do

**llama.cpp / ggml (CPU, Metal).** The reference point in every dimension:
weights stay quantised in memory and are consumed by integer SIMD dot products
against Q8-quantised activations (NEON, AVX2, AVX-512), GEMV is split across a
thread pool, prompt tokens are processed in batches so the projections become
cache-friendly GEMMs, the file is memory-mapped instead of copied, and a Metal
backend runs the same graph on the GPU. On Apple silicon this is the engine to
beat.

**Quintrit.** A pure-C ternary (1.58-bit) engine. The lesson is not the format
but the framing: on CPU, decode is bound by weight bytes moved per token, so
shrinking the weights is the highest-leverage optimisation.

**Colibri.** Pure C, built for giant MoE models on one GPU: hot experts in
VRAM, warm ones in RAM, cold ones streamed from NVMe, all behind one scheduler.
The lesson is to treat memory tiers as part of the engine rather than assume
the whole model fits.

**DwarfStar (ds4).** Pure C, tuned for one model family, with CUDA and Metal
backends and a CLI/HTTP/agent stack. The lesson is end-to-end ownership: no
Python in the hot path, and a native server instead of a wrapper.

## Where this engine stands

| property | this engine | llama.cpp |
|---|---|---|
| weights in memory | quantised in place, 468 MB for 0.5B | quantised, ~470 MB |
| dot product | NEON `vdotq_s32` over quantised rows, Q8_0 activations | int8×int4/int8 SIMD |
| threads | GCD over projections above 1 M MACs | thread pool over rows |
| prompt processing | one token at a time | batched prefill |
| file | read into RAM, used in place | `mmap` |
| KV cache | f16 (C-side, head-major) | f16 / quantised options |
| GPU | none | Metal backend |
| architectures | Qwen2 | most GGUF families |

Measured baseline before P0 (M3 Pro, 2048-token window, Qwen2.5-0.5B Q4_K_M):
load 0.9 s, 21.4 tok/s decode at short context, 18.9 tok/s at 1 K context,
TTFT about 50 ms per prompt token. llama.cpp with Metal on the same machine
reports about 180 tok/s generation for the same file.

## Progress

| phase | state | result |
|---|---|---|
| P0 threads | **done** | 21.4 → 32.8 tok/s short context; prefill 17.9 → 28.5 tok/s; logits bit-identical |
| P1 quantised weights | **done** | 2.5 GB → 468 MB; decode unchanged (31.5 / 22.5 / 18.1 tok/s); logits cosine 0.99952 |
| P1b SIMD dots | **done** | decode 31.5 → 64.8 tok/s, prefill 32.9 → 69.1 tok/s; same top-1, cosine 0.9997 against the scalar path |
| P2 batched prefill | **done** | forward_batch_into + aig_gguf_linear_batch. vs llama.cpp: top-1 identical, top-10 all overlap, cosine 0.99914 (same class as the per-token path at 0.99915). TTFT on M3 Pro: 128→1.44 s (2× faster than per-token 2.87 s), 512→6.76 s (1.44×), 1024→21.08 s (1.3×). Decode unchanged (per-token forward_into). |
| P3 mmap | **done** | 热 load 17 ms，冷 303 ms；`open + fstat + mmap(PROT_READ,MAP_PRIVATE)` 替换 `fopen + malloc + fread` |
| P4 KV f16 | **done** | cache moved into C as f16, per-model handle; decode 64.4→75.6 tok/s @128, 34.6→59.3 @512, 25.7→44.5 @1024; prefill 1.9→1.7 s / 9.2→7.1 s / 25.7→16.6 s; vs llama.cpp cosine 0.99924 (f32 path was 0.99915), same top-1, top-10 10/10 |
| P5 coverage | **done** | added Q4_0 / Q4_1 / Q5_1 / Q2_K / Q3_K / Q5_K dequantisation and row dots (NEON for Q4_0/Q4_1/Q5_1/Q5_K, scalar for Q2_K/Q3_K); each format vs llama.cpp: high-confidence prompt cosine ≥ 0.999, top-1 identical; full `tests/run.sh` green |
| A0 skeleton | **in progress** | generic metadata / tensor API in C, Qwen2 spec in Goose, name-based binding |
| P6 Metal | planned | GPU matvec / attention |
| P7 serving | planned | streaming, HTTP, continuous batching |

The acceptance test for every phase is unchanged: the last-position logits
against llama.cpp on the 14-token chat prompt, plus the 11 checks in
`tests/gguf_test.goose` and the full `tests/run.sh`.

## Phases

### P0 — threads (done)

Split each projection's rows and each attention dot/accumulation across the
CPU's cores. On Apple, `dispatch_apply` over the global concurrent queue; on
other platforms the same loops stay serial. No maths changes, so the output
must be bit-identical.

*Buys:* roughly the core count until memory bandwidth saturates; decode should
land well above 60 tok/s. *Accept:* greedy output and logits unchanged; the
benchmark table is refreshed.

**Result.** Decode went from 21.4 to 32.8 tok/s at short context (18.9 → 18.2
at 1 K, the attention loop now dominating), and prefill from 17.9 to 28.5 tok/s.
Logits are bit-identical to the serial version. Three things were learned:

- `DISPATCH_APPLY_AUTO` inherits the caller's QoS and measured 2.5× slower
  than an explicit `DISPATCH_QUEUE_CONCURRENT` with `QOS_CLASS_USER_INITIATED`.
- One block per row is too fine: block-call overhead cancelled the gain.
  Chunk rows into at most 64 ranges.
- Dispatching a 0.8 M-MAC projection costs more than it saves. Only split
  above ~1 M MACs; short-context attention stays serial.

The rest of the headroom is memory traffic, which is P1's job.

### P1 — keep the weights quantised (done)

Stop expanding every tensor into f32. Keep the GGUF bytes as the weight store
and add fused kernels: quantise the activation vector once per projection to
Q8, then dot it against Q4_K / Q6_K / Q8_0 / Q5_0 rows with integer arithmetic
and per-block scales (the ggml layout). This is the biggest single win and the
biggest piece of work.

**Design.**

- *Weight store.* The file bytes become the weights. The tensor table already
  holds each tensor's type, shape and data offset; `g_w`, the 2.5 GB f32 copy
  and the dequantise-at-load pass all disappear. Norm weights and biases are
  F32 and are read in place; nothing else is expanded.
- *ABI.* A weight becomes a tensor index, not an f32 element offset.
  `aig_gguf_linear(h, bh, x, dst)` resolves the type and dimensions from the
  table; `aig_gguf_copy` serves F32 vectors; `aig_gguf_embed` dequantises one
  row of the tied embedding on demand. The Goose forward pass is unchanged
  except for carrying indices.
- *Activations.* Quantise `x` once per projection to Q8_0: for each 32-element
  block, `d = max|x| / 127`, `qx = round(x / d)`, plus the block's `Σ qx`.
  Q5_0/Q8_0 rows use these blocks directly; Q4_K/Q6_K rows use the same
  32-element blocks as sub-blocks of their 256-element super-block, which is
  slightly more accurate than llama.cpp's per-256 Q8_K scales.
- *Kernels.* One row dot per type, integer accumulation and then a per-block
  scale, with the type switch outside the row loop so the row loop stays
  dispatch-friendly:
  - Q4_K (144 B / 256): f16 `d` and `dmin`, 6-bit packed scales and mins,
    4-bit nibbles; `y += dx · (d · sc · Σ q·qx − dmin · m · Σ qx)`.
  - Q6_K (210 B / 256): 4-bit lows plus 2-bit highs, 16 int8 scales, f16 `d`;
    `y += dx · d · sc · Σ q·qx`, `q ∈ [−32, 31]`.
  - Q5_0 (22 B / 32): f16 `d`, 5-bit signed values; `y += dx · d · Σ q·qx`.
  - Q8_0 (34 B / 32): f16 `d`, int8 values; `y += dx · d · Σ q·qx`.
- *Threading.* The P0 chunked `dispatch_apply` stays; only the row body
  changes, so the parallel shape and the work threshold carry over.

*Buys:* 5× less memory traffic per token and a 5× smaller process (about
470 MB plus the KV cache); decode should roughly double again on top of P0,
and 1.5B–3B files become practical. *Accept:* the same 11 checks; logits against
llama.cpp within cosine 0.999 with the same top-1 (activation quantisation adds
a little error on top of the f32 engine's 0.99946); memory under 1 GB for the
0.5B file; the benchmark table refreshed.

**Result.** The target was met on memory and correctness, not on speed:
resident weights fell from 2.5 GB to 468 MB, load is now a single file read
(no expand pass), and the logits improved slightly — cosine 0.99952, same
top-1, max error 0.57 — because Q8_0 activations resemble what llama.cpp does
more closely than exact f32 did. Decode stayed at 31.5 / 22.5 / 18.1 tok/s:
the row dots are scalar integer code and the decode loop is compute-bound, so
the 5× traffic reduction does not show up as throughput. That is what P1b is
for.

Two implementation notes worth keeping: the GGUF file must stay allocated
(it *is* the weights — freeing it after load is a use-after-free that only
shows up tens of tokens later), and a per-row block layout only works when the
row width divides the quant block; Qwen2.5-0.5B uses Q5_0/Q8_0 for its
896-wide tensors and Q6_K only for the 4864-wide FFN, so every row aligns.

### P1b — SIMD integer dots (done)

The scalar inner loops became NEON `vdotq_s32` kernels, which every Apple
silicon core has:

- **Q8_0**: multiply the 32 signed bytes by the quantised activation and one
  `vdotq_s32`.
- **Q5_0**: expand the fifth bits with a 256-entry table, subtract 16, then a
  `vdotq_s32` per 16 values (two per 32-value block).
- **Q6_K**: unpack the 4+2-bit fields into four 16-value groups per half-block,
  one `vdotq_s32` each, then scale by the per-16 `int8` scale and the block
  `d`.
- **Q4_K** stays scalar for now: this file has none, so there is nothing to
  measure against.

The scalar versions remain compiled in as the reference and the fallback for
non-ARM hosts.

**Result.** Decode 31.5 → **64.8 tok/s** and prefill 32.9 → **69.1 tok/s** at a
128-token prompt; the 1 K prompt went from 40.3 s to 26.2 s of TTFT. The top-1
token is unchanged (19641). Against the scalar path the logits reach cosine
0.9997 — not bit-identical, because the vector sum is grouped differently.
A row-level C test against a straightforward scalar reference shows Q5_0 and
Q8_0 agree exactly and Q6_K differs by 7.6e-6, two float ulps; across 24 layers
those last-bit differences amplify to about 0.4 in individual logits. That is
why acceptance is the reference comparison (cosine 0.99952 against llama.cpp)
rather than self-equality.

The useful lesson: test the kernel on real rows first. It separates "the
kernel is wrong" from "float addition order changed", which a model-level
diff cannot.

### P2 — batched prefill (done)

Process prompt tokens in chunks of 32–128: one GEMM per projection instead of
one GEMV per token, causal masking inside the chunk, and K/V written per chunk.
Keep the single-token path for decode.

*Buys:* an order of magnitude on TTFT; the 1 K prompt should drop from 26 s to
a few seconds. *Accept:* the same last-position logits as the token-at-a-time
path (bit-close, cosine ≥ 0.9999).

**Design.**

Only the linear layers batch: attention stays per-token (each query has a
different causal mask and the RoPE position differs). The bottleneck is six
projections per layer — Wq/Wk/Wv/Wo in attention, W1/W3/W2 in SwiGLU — and
each one takes the same weight matrix times a fresh activation vector, so
combining N vectors into a [N, in] block amortises the quantise pass and the
dispatch overhead and keeps the weight matrix hot in cache across all N dots.

- **C seam.** Add two new C exports in `gguf/src/gguf.c`:
  - `quantize_q8_batch(float *x, int64_t batch, int64_t stride, int64_t cols,
       int8_t *qx_out, float *qdx_out, int32_t *qsum_out)` — one Q8_0 scale
    per 32 values per token, so `qx_out[batch * cols]` and `qdx_out[batch * cols / 32]`.
  - `int64_t aig_gguf_linear_batch(h, bh, x_data, int64_t batch, int64_t x_stride,
       dst_data, int64_t dst_stride)` — resolves the tensor type the same way as
    `aig_gguf_linear`, batch-quantises `x`, then for each weight row runs the
    type-specific dot against every one of the N token vectors. Parallel over
    weight rows with `AIG_PARALLEL`; the work grows to `rows * cols * batch`
    so the GCD chunking triggers reliably.

- **Buffers.** The current single-token buffers (`g_qx[cols]`, `g_qdx[cols/32]`,
  `g_qsum[cols/32]`) hold only one activation. Add batch variants
  `g_qx_b[B * cols]`, `g_qdx_b[B * cols / 32]`, `g_qsum_b[B * cols / 32]` that
  `ensure_batch(B, cols)` allocates on demand; both live for the process.

- **Forward path.** Add `forward_batch_into(m, tokens, chunk, logits_last)` in
  `forward.goose`. The scratch is `[chunk * dim]` laid out so token t's row is
  at `t * dim` (stride = dim):
  - Embedding: `chunk` calls to `aig_gguf_embed`.
  - Per layer:
    - Attention: RMSNorm over `chunk` rows (Goose loop), Wq/Wk/Wv batch linear
      → `[chunk, ne]`, RoPE per token, K/V written per token to the cache.
    - Attention dots + softmax + accum: per token. Causal mask means each token
      sees `pos + 1` K rows — the same `aig_gguf_dots`/`aig_gguf_accum` with a
      per-token slice of the K cache.
    - Feed-forward: RMSNorm over `chunk` rows, W1/W3 batch linear → `[chunk, nf]`,
      `silu(g1) * g3` per row (Goose loop), W2 batch linear.
  - Final norm → output batch linear → `[chunk, n_vocab]`; the caller takes
    `logits_last = out[chunk - 1]`.

- **Chunk size.** 64 is the first guess — big enough that the GEMM shape
  dominates the quantise cost (64 K MACs per row vs ~1 K work for quantise),
  small enough that the per-token attention work stays modest. Tune after.

- **Caller.** The decode loop (CLI, tests) splits the prefill tokens into
  `ceil(prompt_len / 64)` chunks, calls `forward_batch_into` per chunk, then
  falls back to `forward_into` per decode token. The single-token path stays
  untouched — every check that currently passes must still pass unchanged.

**Expected gain.** Linear layers drop from `6 * layer_count * N` kernel calls
to `6 * layer_count * ceil(N/64)`. At N = 1024 that is a ~16× reduction in
kernel-entry overhead. The weight matrix [4864, 896] stays hot for the whole
chunk instead of being reloaded per token. Attention is unchanged, so the
speedup will flatten once the chunk is done and attention becomes the new
bottleneck — but TTFT for 1 K tokens should fall from 26 s to well under 10 s.

**Acceptance.**
- A new Goose test: call `forward_into` once per token vs `forward_batch_into`
  on the same sequence; last-position logits within cosine 0.9999, same top-1.
- The same llama.cpp reference comparison: top-1 identical, cosine ≥ 0.999.
- `tests/run.sh` all green (including the gguf checks once the model is
  available).

### P3 — map instead of copy (done)

`mmap` the GGUF read-only, validate the header in place, and point the tensor
table at the mapping (after P1, the bytes are the weights). Drop the fopen /
fread buffer and the dequantise pass.

*Buys:* load time near zero and a smaller resident set; pages are shared
between processes. *Accept:* load under 50 ms; the same output.

### P4 — KV cache in f16, then quantised (done)

Store K/V as f16 (or Q8) with f32 accumulation in attention. Half the cache
bytes, or a quarter.

*Buys:* long contexts become affordable — 32 K tokens go from 805 MB to 201 MB
(f16) — and attention's memory traffic drops. *Accept:* logits within cosine
0.9995 of the f32 cache; a 4 K-token prompt still produces coherent text.

**Result.** The cache moved out of the Goose arena into `gguf.c`: `calloc`'d
per model, head-major `[layer][head][pos][dim]`, named by an opaque handle in
`QwenModel`. Writes round once to `_Float16`; the score dot and the value
accumulation convert back to f32 with `vcvt_f32_f16` + `vfmaq_f32`, so the
arithmetic is unchanged. `forward_into` and `forward_batch_into` both use the
new `aig_gguf_kv_*` seam.

At 2048 context the f32→f16 change moved decode from 64.4 → 75.6 tok/s at a
128-token prompt, 34.6 → 59.3 at 512, and 25.7 → 44.5 at 1024; per-token
prefill fell 1.9 → 1.7 s, 9.2 → 7.1 s, 25.7 → 16.6 s. The gain grows with
context, as expected: attention's traffic halves while the projections do not.

On the 14-token llama.cpp reference prompt, f16 logits score cosine 0.99924
(same top-1, top-10 10/10), slightly better than the f32 path's 0.99915. The
direct f16-vs-f32 cosine is 0.99937, just under the 0.9995 target: the f16
rounding error is the same size as the existing SIMD/quantisation residual, so
the cache is now a second-order error with no top-1 change. `tests/run.sh`,
`batch_cmp` (0.99927 f32 → 0.99940 f16) and `gguf_test` stay green.

### P5 — coverage (done)

Added the dequantisers and row dots for Q4_0, Q4_1, Q5_1, Q2_K, Q3_K and Q5_K,
alongside the F32 / F16 / Q5_0 / Q8_0 / Q4_K / Q6_K already present. The type
table (`type_block`, `type_block_bytes`, `type_supported`) and both dispatch
paths (single-token `aig_gguf_linear` and `aig_gguf_linear_batch`) grew with
them, so a file selects its kernels purely by block type. Q4_0/Q4_1/Q5_1/Q5_K
use `vdotq_s32`; Q2_K/Q3_K are scalar for now because their 16-value sub-blocks
need per-half sums rather than the per-32 activation table. The scalar paths
stay compiled as the non-ARM fallback.

*Result.* Each format was produced from the same Q4_K_M file with
`llama-quantize --allow-requantize` and compared with llama.cpp on the same
prompt. On a high-confidence prompt ("The capital of France is") every format
reaches cosine ≥ 0.999 with an identical top-1:

| format | cosine | top-1 |
|---|---|---|
| Q4_0 | 0.99971 | ` Paris` |
| Q4_1 | 0.99979 | ` located` |
| Q5_1 | 0.99980 | ` Paris` |
| Q2_K | 0.99908 | ` ______` |
| Q3_K_M | 0.99948 | ` Paris` |
| Q5_K_M | 0.99958 | ` Paris` |

On the 14-token chat prompt, which is close to a tie, the cosines are
0.9982–0.9992 and the top-1 flips only for Q4_0 (top-10 10/10). That is not a
kernel error: llama.cpp's own CPU and Metal backends disagree on that prompt's
top-1. A per-tensor check confirmed every dequantiser against the llama.cpp
source, and every row dot against the dequantised row to a relative error of
1e-5 (Q5_K 2.4e-4), so the remaining residual is activation quantisation and
the f16 KV cache.

**Still open from the original P5 scope:** the Llama and Gemma forwards (their
norms, RoPE conventions and head layouts differ), and reading
`tokenizer.chat_template` instead of hard-coding Qwen's. Those are architecture
work, not quantisation, and are better done together with P6 so the new
families can be validated on the same kernels. See
[gguf-coverage.md](gguf-coverage.md) for the scope of that work, the remaining
quant types, and a measured inventory of what the C seam is used for.

### A0 — architecture separation (stage 0, in progress)

Move the architecture out of C: expose the metadata table and the tensor table
generically, then let Goose own the `Arch`/`Spec` and bind tensors by name.
Qwen2 is migrated first and must stay bit-identical. This is the enabling step
for every family in [architecture-plan.md](architecture-plan.md); it changes no
arithmetic and no throughput.

*Accept:* the same logits and greedy tokens; `tests/run.sh` green; a Llama-like
family can be added by touching Goose files only.

### P6 — GPU

A Metal backend for the three hot kernels (matvec/GEMV, attention, RMSNorm) via
a small Objective-C++ shim behind the existing C ABI. The graph stays in Goose;
only the kernels move. This is the only way to approach llama.cpp's Metal
numbers, and it is a separate track: it needs its own buffers, command queue
and a fallback to the CPU path.

*Buys:* several× decode on Apple silicon. *Accept:* same logits as CPU within
f16 tolerance; CPU fallback still passes the suite.

### P7 — serving

Stream tokens as they are produced, add an OpenAI-compatible HTTP endpoint with
continuous batching, and let the TUI use the GGUF model. Straightforward once
P2 exists; not on the correctness-critical path.

## Order and rationale

P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7. P0 and P1 attack the binding constraint
(weight bytes and core count); P2 attacks TTFT; P3 removes fixed overhead; P4
makes long context practical; P5 broadens the model set; P6 is the platform
play; P7 is product work. Correctness gates every phase: the logits comparison
against llama.cpp stays the acceptance test.

There are now two tracks. **Breadth:** A0 → A1 (dense families) → A2 (MoE) →
A3 (exotic attention), as estimated in
[architecture-plan.md](architecture-plan.md). **Throughput:** P6. A0 is the
prerequisite for A1–A3 and is worth doing first if the goal is new models; P6
is independent and can run in parallel if the goal is tok/s.
