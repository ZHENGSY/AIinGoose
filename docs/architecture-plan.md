# Architecture support plan: skeleton, families, BitNet, Metal

An estimate, not a commitment. Baseline `be419d6` (P5 + coverage note). Effort
is in engineer-weeks (EW) for one engineer who knows this codebase and uses
llama.cpp as the reference implementation. Ranges are wide on purpose: the
unknown is the exact GGUF spec of the newest releases, not the code.

## 1. Split the skeleton from the architecture

Today the architecture is hard-coded in two places:

- **C** knows `qwen2.*` metadata keys (`gguf.c:2158`), 12 tensor role names
  (`aig_gguf_layer`, `gguf.c:1019`), and Qwen2's BPE regex (`gguf.c:402`).
- **Goose** has one `QwenModel` and one `forward_into` (`model.goose`,
  `forward.goose`).

The target split is five layers, with architecture knowledge only in Goose:

| layer | owns | language |
|---|---|---|
| **container** | GGUF parse, mmap, metadata iterator, name-indexed tensor table, dims/type | C |
| **vocabulary** | BPE / SentencePiece variants, byte fallback, chat template | Goose |
| **spec** | `Arch` enum, dimensions, norm/activation/RoPE/attention/MoE flags | Goose |
| **forward** | shared ops + per-family block; one dispatch at load | Goose |
| **kernels** | quantised dot, batched linear, attention, KV, ternary, MLA/linear | C |

That is the separation the question asks for: the **skeleton** is container +
vocabulary + kernels; the **architecture** is a small spec plus a forward.

### Why this shape, and not a plugin interface

Goose has **no function pointers, no `dyn`, and no dynamic dispatch beyond enum
tags** (language rule 14). A registry of vtables is not expressible. The
Goose-native equivalent is:

```goose
enum Arch { Qwen2, Llama, Qwen3, Gemma, Glm, DeepSeek, Minimax, Bitnet }

struct Spec {
    arch: Arch,
    n_layer: i64, n_embd: i64, n_head: i64, n_head_kv: i64,
    head_dim: i64, n_ff: i64, n_expert: i64, n_expert_used: i64,
    rope_kind: RopeKind, rope_dim: i64, rope_base: f32,
    norm_eps: f32, qkv_bias: bool, qk_norm: bool, tie_embeddings: bool,
    activation: Act, attn_kind: AttnKind, sliding_window: i64,
    embed_scale: f32, logit_softcap: f32,
}
```

`load` maps `general.architecture` to `Arch` with one `match`; `forward` does
one `match` at the top and calls `forward_qwen2` / `forward_llama` /
`forward_gemma` / `forward_deepseek` / `forward_minimax`. The branch is outside
the token loop, so it costs nothing. Shared ops (RMSNorm, RoPE, GQA attention,
SwiGLU/GeGLU, MoE routing) are ordinary functions called by each forward.

Do **not** build a universal graph IR. With no dynamic dispatch it would become
a large interpreted switch in the hot path, and it would not buy faster family
additions than a spec plus a 100-line forward.

### What moves where

| change | C | Goose |
|---|---|---|
| metadata: `aig_gguf_meta_key(i)`, `meta_kind`, `meta_u64`, `meta_f32`, `meta_str` | +150 lines | `Meta` reader |
| tensor lookup: expose `aig_gguf_find(name)`, `dims`, `type` | +20 lines | per-family `bind` |
| remove `qwen2.*` and 12 role names | −150 lines | +150 lines |
| tokenizer: BPE/SentencePiece variants | −385 lines | +500 lines |
| linear: add a row offset / expert index | +20 lines | — |
| KV: layer kind (kv vs recurrent state) | +100 lines | hybrid cache |
| quant kernels: IQ/BF16/MXFP4/TQ | +100–150 per type | — |
| attention kernels: MLA / linear | +150–300 | forward changes |

Two Goose constraints matter:

- **No heap, one resizable per struct** (unless `root struct`). A model with
  scratch buffers needs `root struct` or C-side allocation. The current KV
  cache already lives in C; keep that.
- **Threads need `goose build`**, not `goose run`. The GCD threading stays in
  the C kernel seam for now; moving it to Goose would force every test to build
  natively. That is a separate decision.

*Accept:* Qwen2 logits stay bit-identical, `tests/run.sh` stays green, and
adding a Llama-like family touches only Goose files.

**Estimate: 3–4 EW.**

## 2. Family matrix

The small, commonly run checkpoints are the priority; the huge MoE models are
correctness targets, not laptop workloads.

| family | checkpoints people run | deltas from Qwen2 | effort |
|---|---|---|---|
| **Llama 3.x** | 1B / 3B / 8B | no QKV bias, full RoPE, Llama BPE | **S** (0.5–1 EW) |
| **Qwen3 dense** | 0.6B / 1.7B / 4B / 8B / 14B / 32B | QK-norm, no bias, YaRN | **S** (0.5–1 EW) |
| **Gemma 3** | 1B / 4B / 12B / 27B | QK-norm, 5:1 sliding window, GeGLU, softcap, embedding scale, SentencePiece | **M** (1.5–2 EW) |
| **Gemma 4** | unknown yet | **spec spike required**; if it follows Gemma 3, S–M; if attention changed, M–L | **S–L** (0.5–3 EW) |
| **GLM (4.5/4.6, latest)** | Air / 355B-A32B | partial RoPE, QK-norm, MoE, BPE | **M–L** (1–2 EW dense, MoE separate) |
| **DeepSeek V3/R1 (V3.2)** | 671B-A37B | MLA compressed KV, shared-expert MoE, YaRN, FP8 | **L** (MLA 4–6 EW + MoE) |
| **MiniMax (Text-01 / M2 / latest)** | 456B-A46B, M2 | hybrid lightning (linear) + softmax attention, MoE, 1M context | **L** (4–6 EW attention) |
| **Qwen3-MoE / Qwen3-Next** | 30B-A3B, 235B-A22B, Next 80B-A3B | MoE; Next adds Gated DeltaNet | **M–L** (MoE 1–1.5 EW, Next +3–4) |
| **BitNet b1.58** | 2B4T | Llama-like forward; ternary weights (TQ1_0/TQ2_0 or bitnet.cpp I2_S) | **done** — I2_S + forward, cosine 0.999997 |

The "latest" qualifier matters: I cannot verify the 2026 Gemma 4 / GLM / MiniMax
specs from this offline environment. Each gets a **2–3 day discovery spike**:
load the GGUF, dump `general.architecture`, the metadata keys and the tensor
names, compare with llama.cpp's converter output. The estimate above is the
post-spike range.

## 3. Work breakdown

| stage | scope | EW |
|---|---|---|
| **0. Skeleton** | generic metadata/tensor APIs, `Arch`/`Spec`, Qwen2 migrated, tests | 3–4 |
| **1. Dense families** | shared ops (RoPE full/partial/YaRN, GQA, sliding mask, GeGLU, softcap, QK-norm), Llama 3.x, Qwen3 dense, Gemma 3, GLM dense, Gemma 4 spike; tokenizer variants + Jinja subset | 7–10 |
| **2. MoE** | expert tensor binding, top-k routing, shared experts, expert row offset; Qwen3-MoE, GLM-4.5/4.6, DeepSeek MoE | 5–7 |
| **3. Exotic attention** | DeepSeek MLA + compressed cache, MiniMax lightning/linear + hybrid cache, Qwen3-Next Gated DeltaNet, DSA indexer | 10–14 |
| **4. BitNet** | TQ1_0/TQ2_0 ternary GEMV; add I2_S/TL1/TL2 if the target files use bitnet.cpp's format | 2–3 |
| **5. Metal** | shim, buffers, quant GEMV, attention, prefill GEMM, fallback | 8–12 |
| **6. Validation/CI** | per-family golden logits, tokenizer/template checks, Metal-vs-CPU, perf | 3–4 |

The stages overlap; the totals below are the useful number.

| scope | EW | calendar (1 engineer) |
|---|---|---|
| **A. small/common** — skeleton + Llama 3.x + Qwen3 dense + Gemma 3 + BitNet + tokenizers | 15–20 | ~4–5 months |
| **B. + MoE** — Qwen3-MoE, GLM, DeepSeek MoE | 20–27 | ~5–6 months |
| **C. + Metal core** — quant GEMV, attention, prefill | 28–39 | ~7–9 months |
| **D. + exotic** — DeepSeek MLA, MiniMax lightning, Qwen3-Next, DSA, Gemma 4/GLM/MiniMax latest deltas | 38–52 | ~9–12 months |

The 1–2 week "M1" in [gguf-coverage.md](gguf-coverage.md) is the patch-in-place
spike; the 10–14 EW here is stages 0–1, the reusable version with the skeleton,
tokenizer variants, template handling and per-family validation.

**Smallest useful milestone:** stage 0 + Llama 3.x + Qwen3 dense + BitNet is
7–9 EW (~2 months) and covers the most common small checkpoints (Llama 3.2
1B/3B, Qwen3 0.6B–8B, BitNet 2B) without Gemma, SentencePiece/Jinja, MoE or
Metal. Gemma 3 plus the tokenizer/template work adds 5–7 EW.

A second engineer can cut the calendar substantially (not quite half, because
validation stays serial per family), by splitting kernels/Metal from family
forwards. For comparison, the full llama.cpp model layer is a multi-year,
multi-person effort; this plan is a deliberate subset.

**Important scope limit:** "support" here means load and run within memory.
Qwen3-235B, DeepSeek 671B and MiniMax 456B do not fit on a laptop even at 4 bit.
Validating those means a server or expert streaming/offload, which is a separate
project (Colibri-style memory tiers). The small variants (Qwen3 8B, GLM Air,
BitNet 2B, Gemma 12B) are the realistic targets for this engine.

## 4. Metal

The current CPU path is NEON + GCD; on Intel/AMD Macs it falls back to scalar.
Metal is worth doing for both, and the f16 KV layout is already GPU-friendly.
It raises throughput, not capacity: the checkpoint still has to fit in the
machine's memory, and a discrete GPU pays a blit per layer group.

### Own backend

- `gguf/src/gguf-metal.mm` (Objective-C++ shim) + `kernels.metal`.
- Buffers: `newBufferWithBytesNoCopy` over the mmap. The checkpoint's mapping
  is page-aligned; round the buffer length up if Metal requires it. On Apple
  Silicon the mapping can be shared with the GPU without a copy; discrete Macs
  need managed/private storage and a blit.
- Kernels, in order:
  1. f32/f16 GEMV + RMSNorm + RoPE + softmax + SiLU, to validate the plumbing.
  2. Quantised GEMV for Q4_K / Q5_K / Q6_K / Q8_0 / Q4_0 / Q5_0 (the common
     decode types), then the rest.
  3. Attention over the f16 KV cache (one query vector at decode).
  4. Batched GEMM for prefill, tiled/flash-style attention.
- One command buffer per token/layer group, no per-op synchronisation; CPU
  fallback behind an env flag.
- *Accept:* Metal logits vs the CPU path cosine ≥ 0.9999 (same arithmetic, f16
  differences only), vs llama.cpp ≥ 0.999; the full suite still passes with
  Metal disabled.

**Estimate: 8–12 EW** (3–4 for the plumbing + first kernels, 3–4 for quant
types, 2–4 for prefill/tuning).

### Shortcut: vendor ggml-metal

Link llama.cpp's `ggml`, `ggml-base`, `ggml-cpu` and `ggml-metal` (MIT) and feed
it tensors instead of writing shaders. It brings all quant types and a tuned
prefill for **2–4 EW** of integration, but it imports ggml's tensor layout and
backend as a dependency, and the C seam becomes a wrapper. That contradicts
the "own engine, one small C seam" goal; mention it as a fallback if time
matters more than ownership.

## 5. BitNet

BitNet b1.58 is ternary {-1, 0, +1} weights with int8 activations. It is
memory-bound and cheap to compute: no multiplies, only add/subtract and a
scale. The architecture is Llama-like, so the forward comes almost for free
once Llama 3.x exists; the work is the block format and the GEMV.

Two format families exist:

- **GGUF TQ1_0 / TQ2_0** (types 34/35): the native ggml ternary blocks. Start
  here; it fits the existing `type_block`/`dot_*_row` seam.
- **bitnet.cpp I2_S / TL1 / TL2**: Microsoft's format, used by some converted
  checkpoints. Add only if the target model ships that way; it is a second
  block layout and, for TL1/TL2, a different packing.

Plan: TQ1_0/TQ2_0 kernel + dequant (1–2 EW), Llama forward reuse + tokenizer
(already in stage 1), validation against bitnet.cpp/llama.cpp logits (1 EW).
If I2_S is needed, +1–2 EW.

*Done so far:* the TQ1_0 and TQ2_0 blocks are read and dot-multiplied in the C
seam (types 34/35, 54 and 66 bytes per 256 values). The dequantiser matches
`dequantize_row_tq1_0` / `dequantize_row_tq2_0` byte-for-byte and each row dot
matches the f32 dot of the dequantised row to 1e-7.

BitNet is now done end to end on the real checkpoint
`microsoft/bitnet-b1.58-2B-4T` (its `ggml-model-i2_s.gguf`, 1.1 GB):

- **I2_S (type 36)** is read as bitnet.cpp packs it: per row, 128 values in 32
  bytes, four 2-bit codes per byte, **MSB first** (byte *j* is weights
  *j*, *j*+32, *j*+64, *j*+96 in fields [7:6] [5:4] [3:2] [1:0]; code 0/1/2 =
  −1/0/+1, no scale). The layout comes from `ggml-bitnet-mad.cpp`
  (`ACT_PARALLEL`, which `gemm-config.h` defines unconditionally). Getting this
  wrong (an earlier guess used 256-value blocks, stride 64, LSB first) yields
  fluent-looking garbage; the correct one gives coherent English.
- **BitNet forward**: `attn_sub_norm` (RMS over the attention output, n_embd,
  before `wo`) and `ffn_sub_norm` (RMS over `silu(gate)·up`, n_ff, before
  `down`), per `src/models/bitnet.cpp` of llama.cpp.
- **Validation**: our logits on the original I2_S file against llama.cpp on a
  Q8_0 recode of the same weights give **cosine 0.999997, max|d| 0.088, top-1
  identical**. The recode bakes in the same I2_S unpack, so this gates the
  forward and the I2_S GEMV; the layout itself is gated by the coherent
  generation and by matching the reference source verbatim.
- Not batched yet: `forward_batch_into` falls back to per-token `forward_into`
  for BitNet (correct, slower prefill).

## 6. Recommended order

1. **Stage 0** — the skeleton split. It makes every later family cheaper and
   is the direct answer to "can architecture be separated?".
2. **Stage 1 + BitNet** — Llama 3.x, Qwen3 dense, Gemma 3, GLM dense, BitNet.
   This is the small/common tier that actually runs on a laptop.
3. **Stage 2** — MoE for Qwen3-MoE and GLM.
4. **Stage 5a–b** — Metal for the common quant GEMV + attention; this is where
   the 2–4× throughput headroom is.
5. **Stage 3** — DeepSeek MLA and MiniMax lightning, then Qwen3-Next/DSA.
6. **Gemma 4 / GLM latest / MiniMax latest** — run the discovery spike before
   committing; slot them into stage 1 or 3 based on what the spec shows.

The single highest-leverage change is stage 0: after it, a new Llama-like
family is a Goose spec + tensor binding + tokenizer, not a C change. The
highest-risk items are MiniMax's linear attention and DeepSeek's MLA: both are
new attention families, not flags.

## 7. Sources of uncertainty

- The 2026 specs of Gemma 4, GLM and MiniMax are not verifiable offline here.
- Tokenizer and chat-template correctness is easy to underestimate; a model
  that loads but tokenises wrongly is worse than one that fails to load.
- MoE memory: support is not the same as fitting; full-size models need
  streaming/offload.
- Metal performance depends on quant type coverage and prefill batching; a
  decode-only backend is much easier than a full one.
- The 2–3× pure-Goose gap from `gguf-coverage.md` still applies: keep the hot
  kernels in C; the architecture layer is where Goose should grow.
