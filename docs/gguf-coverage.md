# GGUF coverage and the C seam

A scope note, written after P5 (`acdf484`). It answers two questions:

1. What does it take for this engine to load the newer GGUF checkpoints?
2. The project is meant to be Goose-first — is the C file all necessary?

The effort labels below are estimates for *this* codebase, not measurements.
The line counts are measured; the section boundaries refer to `gguf/src/gguf.c`
at `acdf484`.

## 1. The container is not the problem

GGUF as a container is stable. A new model arrives with:

- a new `general.architecture` value,
- new `<arch>.*` configuration keys,
- different or extra tensors,
- a different tokenizer and chat template,
- sometimes new quant block types.

So the work is per family, not in the reader. The parser, the mmap store, the
tensor table and the vocabulary lookup are reusable as they are.

## 2. Architecture matrix

`gguf/forward.goose` is 120 lines of decoder block: RMSNorm, NeoX RoPE,
grouped-query attention, SwiGLU, residuals. The family delta is what matters.

| family | what differs from Qwen2 | size |
|---|---|---|
| **Llama 3.x** | no Q/K/V biases; `llama.*` config keys; Llama BPE pre-tokeniser; RoPE base | **S** |
| **Qwen3 dense** | Qwen2 + per-head `q_norm` / `k_norm`; no biases; YaRN on some sizes | **S–M** |
| **Phi-4** | close to Llama; partial RoPE (`partial_rotary_factor`) | **S–M** |
| **Gemma 3** | embedding scale `sqrt(hidden)`; QK-norm; 5:1 local/global sliding window; GeGLU; logit softcap; SentencePiece | **M** |
| **Mistral / Mixtral** | sliding window; MoE routing (Mixtral) | **M–L** |
| **gpt-oss** | MoE; sliding window; YaRN; MXFP4 | **L** |
| **DeepSeek V2/V3/R1** | MLA latent KV cache; shared-expert MoE; YaRN; FP8 | **L** |
| **Llama 4** | MoE; iRoPE; multimodal variants | **L** |
| **Multimodal** (Qwen2-VL, Gemma 3 vision) | vision tower + projector, image preprocessing | **out of scope** |

Rough scale: S ≈ 1–2 days, M ≈ 3–7 days, L ≈ 2–4 weeks.

Two observations:

- **Llama 3.x is small** because the forward body is already the same
  architecture. The loader does not require bias tensors, and
  `aig_gguf_linear` already treats a negative bias handle as "none", so the
  matrix path would work as written. The real work is the architecture gate,
  the config keys and the tokenizer.
- **The tokenizer is the hidden cost.** The C pre-tokeniser is Qwen2's regex
  (`gguf.c:402`), and `tokenizer.ggml.model` / `tokenizer.ggml.pre` are not
  consulted. Llama 3's BPE regex and Gemma's SentencePiece both need a second
  path. The chat template is also hard-coded in `cli/main.goose:150` instead
  of read from `tokenizer.chat_template` (a Jinja subset).

### What is measured, not estimated

| checkpoint | arch | result |
|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | `qwen2` | 14-token logits gate vs llama.cpp: cosine 0.999245, top-1 identical, top-10 10/10 |
| MiniCPM-o-4.5 Q4_K_S (8.2B, 36 layers) | `qwen3` | same 5-token prompt, greedy 6/6 tokens identical to llama.cpp (`12095 13 1084 374 7407 304`); prefill 5 tokens 15.8 s cold (4.8 GB from disk), decode 5.5 tok/s at 512 ctx. The forward is Qwen2 plus per-head `q_norm`/`k_norm`; RoPE base 1e6 from `qwen3.rope.freq_base`. |

The 8B run is the first checkpoint this engine has loaded whose architecture
is not Qwen2. It exercises the generic metadata reader, the `qwen3.*` spec
keys, name-bound tensors and the QK-norm path end to end.

## 3. Subsystem checklist

| # | change | where |
|---|---|---|
| 1 | accept more than `qwen2` | `gguf.c:2163` |
| 2 | read `<arch>.*` config keys | `gguf.c:2158`, `Config` in `capi.goose:18` |
| 3 | per-family tensor roles | `gguf.c:1019`, `model.goose:89` |
| 4 | optional tensors (bias, QK-norm, experts) | `model.goose:51` |
| 5 | forward deltas: RoPE scaling, sliding window, softcap, GeGLU, MoE | `forward.goose:20,32,97,109` |
| 6 | tokenizer variants (BPE regex, SentencePiece, byte fallback) | `gguf.c:269-653` |
| 7 | chat template from metadata (Jinja subset) | `cli/main.goose:150` |
| 8 | new quant types | `type_supported`, `gguf.c:985` |
| 9 | raise `MAX_LAYERS` / `MAX_HEAD_DIM` | `model.goose:15-16,63` |

Current hard limits: 64 layers (`MAX_LAYERS`), `head_dim ≤ 256`
(`MAX_HEAD_DIM` is half a head), `n_embd % n_head == 0`,
`n_head % n_head_kv == 0`, one open model at a time. Some current large models
exceed the layer limit (Qwen3-235B has 94); raising it is trivial, the
optional-tensor work is not.

## 4. Quantisation gap

The 14 supported block types cover most Q4/Q5/Q6/Q8 files plus the ternary
blocks. Missing types that appear in newer releases:

| type | notes | size |
|---|---|---|
| BF16 | common for norms/output in some conversions | S |
| Q8_K | mostly an intermediate in llama.cpp, occasionally stored | S |
| MXFP4 | gpt-oss and other recent releases | S |
| IQ4_NL / IQ4_XS | 4-bit non-linear; IQ4_NL needs a 16-entry table | S–M |
| IQ1/IQ2/IQ3 family | grid/codebook tables from ggml; careful validation | M–L |

**TQ1_0 / TQ2_0 (types 34/35) are implemented.** The dequantiser reproduces
the `dequantize_row_tq1_0` / `dequantize_row_tq2_0` emission order exactly
(48 qs bytes as one 32-byte 5-plane sweep and one 16-byte 5-plane sweep, then
four 4-value qh planes for TQ1_0; four 2-bit lanes per 32-byte group for
TQ2_0), and the row dot groups the activation by 32 values in that same order.
Verified at the tensor level: dequant matches the ggml reference byte-for-byte,
and the row dot matches the f32 dot of the dequantised row to 1e-7.

End-to-end logits on a requantised Qwen cannot gate these kernels: ternarising
`ffn_down` destroys the model, so its logits are chaotic — llama.cpp run on the
TQ1_0 file and on its own F16 dequantisation of that file agree only to cosine
0.71. Real validation needs a BitNet checkpoint (TQ weights are its native
weights), which also needs the BitNet forward (`attn_sub_norm` /`ffn_sub_norm`).

**I2_S (type 36) is implemented and validated end to end.** Its layout is
bitnet.cpp's: per row, 128 values per 32-byte block, four 2-bit codes per byte,
MSB first (byte *j* = weights *j*, *j*+32, *j*+64, *j*+96), code 0/1/2 = −1/0/+1,
no scale. On `microsoft/bitnet-b1.58-2B-4T` (`ggml-model-i2_s.gguf`) our logits
against llama.cpp on a Q8_0 recode of the same weights agree at **cosine
0.999997, max|d| 0.088, top-1 identical**, and the engine generates coherent
English. The recode shares the I2_S unpack, so it gates the forward and the
GEMV; the layout is gated by coherent output and by the reference source. See
[architecture-plan.md](architecture-plan.md) §5.

Adding a type is mechanical once the reference dequantiser is in hand: one
`deq_*`, one `dot_*_row`, and the three dispatch tables. IQ is the exception:
it carries lookup grids rather than a per-block scale only.

## 5. Staged plan

**M1 — mainstream text models (1–2 weeks as a spike; 10–14 EW production).**
Llama 3.x, Qwen3 dense, Gemma 3.
Add: optional bias handling (already tolerated), per-head QK-norm, RoPE
scaling metadata, sliding-window mask, GeGLU, SentencePiece, a Jinja subset,
and `tokenizer.ggml.pre`. *Accept:* a small model per family matches
llama.cpp's greedy output and logits cosine ≥ 0.999.
The 1–2 week figure is the patch-in-place spike: one small checkpoint per
family, the deltas wired into the existing Qwen2 paths, the chat template left
hard-coded. It is the right first move to find out which deltas are real. The
reusable version — skeleton split, tokenizer variants, template handling and
per-family validation — is stages 0–1 of
[architecture-plan.md](architecture-plan.md), 10–14 EW.

**M2 — MoE and modern quants (2–4 weeks).** Expert tensors and top-k routing,
shared experts, IQ4/IQ2/IQ3 and MXFP4, full sliding-window patterns.
Covers Mixtral, Qwen3-MoE and gpt-oss.

**M3 — separate projects.** DeepSeek MLA/FP8, Llama 4 iRoPE, multimodal.
These are not extensions of the Qwen2 forward; they are new attention or new
input pipelines.

"Any latest GGUF" is therefore not a small change: it is the model layer of
llama.cpp, family by family. "Most popular text GGUF" is a bounded M1.

## 6. The C seam

### 6.1 Inventory

There is one product C file, not many:

| part | file | lines |
|---|---|---|
| GGUF reader, tokenizer, quantised kernels, KV cache | `gguf/src/gguf.c` | 2364 |
| test host for the exported Goose kernels | `tests/ffi_main.c` | 62 |
| everything else | `gguf/`, `tensor/`, `engine/`, `facilities/`, `cli/` | ≈ 2964 Goose |

`gguf.build` names one source: `c_sources = ["src/gguf.c"]`, plus the compile
flags.

### 6.2 What is in the file

| section | lines | per-token hot? | could move to Goose |
|---|---|---|---|
| state, config, ABI, little-endian reader | 268 | no | yes |
| tokenizer + BPE hash tables | 385 | no | yes |
| dequantisers | 343 | mostly no (load-time, embedding row) | yes |
| tensor lookup | 44 | no | yes |
| quantised row dots | 571 | **yes** | no |
| single-token linear glue | 52 | **yes** | no |
| batched linear + activation quantisation | 145 | **yes** (prefill) | no |
| copy / embed | 33 | embed only | mostly |
| f16 KV cache + attention dots | 163 | **yes** | no |
| open / close / metadata | 360 | no | yes |

Totals: ≈ **950 lines of hot loops**, ≈ **1400 lines of one-time or cold
code**. The C file is not monolithic in purpose; 60% of it is setup.

### 6.3 Why the hot part is C

The hot loops do things the Goose kernel surface does not express today:

- read 4/5/6-bit blocks directly from the mapped file, without expanding a row
  to f32;
- quantise the activation to Q8_0 once per projection, then use
  `vdotq_s32` integer dot products;
- split rows over `dispatch_apply` on Apple;
- store the KV cache as `_Float16` and run attention dots over it.

`tensor/kernels.goose` is a pure-Goose reference plus `simd fn`, but every
signature there is `f32[:]`. Goose lowers `simd fn` to vectorised C for f32
element-wise and matmul loops; it has no integer dot-product or f16 pointer
surface. A pure-Goose quantised dot has to unpack the block into an f32 scratch
row first, which is the work the C path avoids.

Measured in this repo (Qwen2.5-0.5B Q4_K_M, M3 Pro, short context):

| implementation | decode |
|---|---|
| C scalar + GCD (P1) | 31.5 tok/s |
| C NEON (P1b) | 64.8 tok/s |
| C NEON + f16 KV (P4) | 75.6 tok/s |
| llama.cpp, CPU only | ≈ 60 tok/s |
| llama.cpp, Metal | ≈ 180 tok/s |

A pure-Goose version has not been benchmarked. The 2–3× is an extrapolation
from the measured steps in this repo, with one explicit assumption:

| measured step | decode @128 | source |
|---|---|---|
| scalar C, single thread, f32 weights, f32 KV | 21.4 tok/s | pre-P0 (not directly comparable) |
| + GCD threads, still f32 weights | 32.8 tok/s | P0 |
| quantised weights, scalar C + GCD, f32 KV | 31.5 / 22.5 / 18.1 @128/512/1024 | P1 |
| + NEON integer dots | 64.8 tok/s | P1b |
| + f16 KV | 75.6 / 59.3 / 44.5 @128/512/1024 | P4 |

The assumption is that pure Goose lands near the **scalar-C row**, not the
NEON row. The reasoning:

- Goose lowers to C and is compiled with the same `-O3 -ffast-math`, so it has
  the same optimiser, not a better one.
- `simd fn` emits a C loop per ISA and lets the C compiler vectorise it; it is
  not a hand-written intrinsic. The C hot path's advantage is `vdotq_s32` over
  4/5/6-bit blocks and a precomputed Q8 activation table, with no f32 row
  materialised.
- A Goose implementation either unpacks each block into an f32 scratch row and
  dots that (strictly more work), or writes the same scalar unpacking plus
  slice checks (same ceiling, no intrinsic). Autovectorising 4-bit extraction,
  variable shifts and a reduction into `vdotq_s32` is not reliable.

Against the current 75.6 / 59.3 / 44.5, the scalar-C row is
**2.4× / 2.6× / 2.5×** slower. Goose overhead (slice checks, the generated
code) pushes that toward 3×. Without equivalent threading it would be worse,
but the pre-P0 21.4 tok/s also ran f32 weights, so it is not a clean
single-threaded quantised baseline. So "2–3×" is the likely band — neither end
is a measured pure-Goose number. The GGUF path has had a C sidecar since its
first commit (`3a0561d`), so there is no historical pure-Goose baseline to
measure.

What would move the estimate:

- Goose gaining an integer dot-product, f16 storage or a thread pool would
  shrink the gap; the current kernel surface (`f32[:]` only) has none of them.
- For F32/F16 weights the quantised-block argument does not apply: plain f32
  loops are exactly what `simd fn` autovectorises, so a pure-Goose F32 path
  could be competitive.
- A version that dequantises all weights to f32 at load is not comparable: it
  breaks the "weights stay quantised" rule and moves 5× the bytes.

### 6.4 Options

**A. Keep the current seam.** One C file, all hot and cold code together.
Simplest boundary, best performance. This is the status quo.

**B. Goose-first, slim C.** Move parsing, metadata, tokenizer and dequantisers
(≈ 1400 lines) to Goose; keep only the dots, batched linear, embed and KV
(≈ 950 lines) in C. Same per-token performance. The caveat is `mmap`: if the
Goose standard library has no equivalent, either keep a ~20-line `mmap`
extern or accept copying the file into memory (469 MB, slower cold start).
This is the option that best matches "as much Goose as possible" without a
speed loss.

**C. Pure-Goose backend.** Keep C as the default, add a build/runtime switch
that uses the Goose reference kernels for dots and attention. Useful for
portability, teaching and cross-checking; 2–3× slower. It does not remove the
C file, it makes it optional.

### 6.5 Migration sketch for B

1. Add a small `mmap` extern (or a documented copy fallback).
2. Move the metadata reader and vocabulary tables into `gguf/parse.goose`.
3. Move the tokenizer behind the existing `gguf/tokenizer.goose` API; the
   Qwen2 pre-tokeniser becomes one implementation of several.
4. Leave `gguf/src/gguf.c` with `aig_gguf_linear`, `aig_gguf_linear_batch`,
   `aig_gguf_embed`, the dot kernels and the KV functions.
5. Gate it: same logits (bit-identical where the arithmetic order is
   preserved), same load time, same decode tok/s, full `tests/run.sh` green.

## 7. Recommendation

- **For model breadth:** do the M1 spike first. It is weeks, not months, and
  tells you which family deltas are real before the skeleton refactor buys the
  reusable version. Do not start with MoE or multimodal.
- **For Goose purity:** do B, but measure load time and decode before and
  after. Leave the hot loops where they are; the expected 2–3× cost is not
  worth the purity.
- **For throughput:** P6 (Metal) comes before either. The CPU path is already
  close to llama.cpp's CPU path; the remaining 2.4× is on the GPU.

The three tracks are independent. M1 changes `model.goose` / `forward.goose`
and the tokenizer; B changes where code lives; P6 changes the kernels' target.

For the implementation plan that follows from this note — skeleton split,
family matrix, BitNet, Metal and the effort estimates — see
[architecture-plan.md](architecture-plan.md).
