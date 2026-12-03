# AIinGoose

An LLM inference engine written in [Goose](https://github.com/aardappel/goose) —
the memory-safe systems language with no heap, no GC and no lifetime annotations.
The repository is a stack of five layers:

| layer | directory | status |
|---|---|---|
| tensor library for computing | [`tensor/`](tensor) | **done** |
| inference engine | [`engine/`](engine) | **done** |
| facilities for using the engine (tokenizer, generation) | [`facilities/`](facilities) | **done** |
| GGUF checkpoint loader and Qwen2 forward | [`gguf/`](gguf) | **done** |
| CLI / TUI | [`cli/`](cli) | **done** |

## Status

All five layers are in place on Goose v2026.4:

- **Tensor** — 53 unit checks pass, and a C host drives the exported kernel API
  through zero-copy slices.
- **Engine** — a decoder-only transformer forward pass over a KV cache,
  deterministic weight initialisation, and greedy / temperature / top-k
  sampling; 32 unit checks pass.
- **Facilities** — a byte-level tokenizer and a prompt-to-bytes generation
  loop; 14 unit checks pass.
- **GGUF** — a real checkpoint runs end to end: GGUF v3 parsing, weights kept in
  their F32 / F16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q2_K / Q3_K / Q4_K /
  Q5_K / Q6_K blocks and expanded only inside the C dot kernels, the model's
  own byte-level BPE vocabulary, and a Qwen2 forward pass with grouped-query
  attention, NeoX RoPE and Q/K/V biases; 11 checks pass against
  `Qwen2.5-0.5B-Instruct` Q4_K_M.
- **CLI / TUI** — `cli/main.goose` is a prompt-in, tokens-out command with
  flags; `cli/chat.goose` is a terminal chat screen on
  [goose-tui](https://github.com/ZHENGSY/goose-tui) with a headless dump mode.

The engine's own `Model` still fabricates weights from a seed, which keeps every
decoding step testable without a download. The GGUF layer is the path to a real
checkpoint and runs behind the same CLI.

## Technical route

The stack is built bottom-up, and each layer is accepted before the next uses
it:

1. **A tensor library with a C seam.** Dense f32 buffers, destination-passing
   ops, and flat `simd` kernels that a C or assembly implementation can replace
   behind the same signatures. A C host drives the exported ABI.
2. **A transformer whose maths is verifiable.** A seed-initialised model makes
   every step deterministic, so the forward pass, KV cache and sampling are
   tested without a download.
3. **A byte tokenizer and a generation loop.** The engine becomes usable behind
   one call, and the same interface later hosts a checkpoint's BPE vocabulary.
4. **A real checkpoint, checked against a reference.** GGUF v3 is parsed in C;
   Goose holds the model, the KV cache and the Qwen2 forward. Acceptance is not
   "it prints words": tokenisation equals `llama-tokenize` id for id, and the
   last-position logits reach cosine 0.99952 with an identical top-1.
5. **Speed in measured steps.** [`docs/gguf-plan.md`](docs/gguf-plan.md)
   compares llama.cpp, Quintrit, Colibri and DwarfStar and orders the work:
   threads (done, 21.4 → 32.8 tok/s), quantised weights in place (done,
   2.5 GB → 470 MB), NEON integer dots (done, 32.8 → 64.8 tok/s), batched
   prefill (done, 2× TTFT), mmap (done, 17 ms hot load), f16 KV cache (done,
   long-context decode up to 1.7×), more architectures, Metal. Every step names
   its gain and its acceptance test; correctness stays the gate.

## Requirements

- [Goose](https://github.com/aardappel/goose/releases) v2026.4 or later on `PATH`.
- A C compiler (`cc`, `clang` or `gcc`) for `tests/ffi_test.sh` and `goose build`.
- Network access once, for the TUI: `goose` fetches
  [goose-tui](https://github.com/ZHENGSY/goose-tui) into `GOOSE_HOME`.

## Layout

```
tensor/core.goose     Tensor type, constructors, element access, reshape, printing
tensor/kernels.goose  flat-slice `simd` kernels: the C / assembly seam
tensor/ops.goose      arithmetic, matmul, matvec, linear, activations
tensor/reduce.goose   reductions, softmax, LayerNorm, RMSNorm
tensor/capi.goose     `export fn` wrappers for a C / NumPy host
tensor/tensor.goose   package entry point
engine/config.goose   ModelConfig and its validation
engine/layout.goose   where each weight and the KV cache live in one arena
engine/model.goose    Model value, deterministic weight init, reset
engine/forward.goose  single-token transformer forward pass
engine/sample.goose   greedy and temperature / top-k sampling
engine/engine.goose   package entry point
facilities/tokenizer.goose  byte-level text <-> token ids
facilities/generate.goose   prompt prefill and the sampling decode loop
facilities/facilities.goose package entry point
settings/settings.goose  model path and sampling from a config file (or the environment)
gguf/gguf.goose       package entry point
gguf/capi.goose       Config and the extern fns to the C seam
gguf/model.goose      QwenModel: load, norm copies, f16 KV handle, reset
gguf/forward.goose    one token through a Qwen2 checkpoint
gguf/tokenizer.goose  the checkpoint's byte-level BPE vocabulary
gguf/src/gguf.c       GGUF parsing, dequantisation, BPE, C matvec/attention
cli/main.goose        the text CLI: flags, generation, escaped output
cli/chat.goose        a terminal UI over the same engine (goose-tui)
tests/                tensor, engine and facilities checks + a C-host FFI test
examples/tensor_demo.goose
```

## Design

**Dense, contiguous, row-major f32, rank 1–4.** Shape and strides live in the
`Tensor`; the buffer is a growable (`f32[>..]`) declared as the struct's last
field, the one resizable Goose allows. There is no heap: the buffer lives on the
data stack and is freed by leaving scope.

**Destination-passing first.** Every operation has an `*_into(dst, ...)` form
that writes into a caller-owned `Tensor`. The allocating form is a wrapper:

```goose
fn add(a: const Tensor&, b: const Tensor&) -> Tensor {
    var out = zeros_like(a);
    add_into(out, a, b);
    return out;
}
```

`prepare` reshapes a destination and keeps its storage when the element count
already matches, so a layer loop can reuse one buffer per shape. A growable may
only be borrowed through a named variable, so a tensor argument must be a
`let`/`var` — an expression's temporary cannot be passed by reference.

**Layered kernels.** [`tensor/kernels.goose`](tensor/kernels.goose) works only on
flat `f32[:]` slices plus explicit sizes. It is marked `simd fn`, which asks the
Goose backend to build a version per instruction set and pick the widest at each
call, letting the C compiler vectorize the lowered loops. The same signatures
can be bound to a C or assembly implementation later with `extern fn` and a
`.build` sidecar, without changing the Tensor API. The pure Goose code is both
the reference and the fallback.

**C ABI, zero-copy.** [`tensor/capi.goose`](tensor/capi.goose) exports
`aig_matmul_f32`, `aig_softmax_rows_f32`, `aig_layer_norm_rows_f32` and
`aig_rms_norm_rows_f32`. An `f32[:]` crosses the ABI as
`{ float *data; int64_t len; }`, so a NumPy or C array is used in place. The
contract is `0` on success and `-1` on a size mismatch; nothing aborts.
[tests/ffi_main.c](tests/ffi_main.c) is a complete host.

## Engine

A decoder-only transformer: learned absolute position embeddings, RMSNorm,
multi-head self attention over a KV cache, SwiGLU feed-forward blocks, and a
separate output head. Decoding is autoregressive — `forward_into` consumes one
token at `m.pos`, appends its K/V to the cache, writes `n_vocab` logits and
advances the position.

**One arena.** All weights and the whole KV cache live in a single `f32[>..]`
inside `Model`. That is forced by the language (one resizable per struct) and is
also the right shape here: no pointers, no per-layer allocations, and a `Model`
is a plain value that can be copied and returned. `Layout` records every region
offset, with all parameters first and every K/V region last, so `reset` clears
from one boundary to the end and cannot touch a weight.

**Destination-passing forward.** The pass runs in one local scratch buffer
carved once into named slices (`x`, `h`, `q`, `attn`, `g1`, `g3`, `scores`),
reusing each as soon as its previous value is dead. Kernels are the tensor
layer's flat-slice functions, so the engine has no math of its own.

**Deterministic weights.** `init(cfg, seed)` fills the arena with splitmix64
Gaussian noise (norm scales start at 1, everything else at 0.02) and zeroes the
cache. The same seed gives a bit-identical model, which is what the tests rely
on. Reading real checkpoints is the facilities layer's job.

**Sampling.** `greedy` is argmax. `sample` applies temperature and an optional
top-k mask, exponentiates relative to the maximum logit so a large value cannot
overflow, and draws with the caller's `rng` — stateless apart from that seed.

## Facilities

The layer that makes the engine usable without hand-wiring buffers.

**Byte tokenizer.** `facilities::encode` maps each input byte to one id and
`facilities::decode` maps ids back, skipping ids above 255. It needs no
vocabulary file, round-trips any input, and matches the 256-byte vocabulary a
byte-level model uses. A learned BPE tokenizer replaces it behind the same
signatures once model files are loaded.

**One-call generation.** `facilities::generate(m, prompt, gc, rng, out)`
tokenizes the prompt, prefills it through the engine, then samples and feeds
back one token at a time until `max_tokens`, an `eos` id, or a full context
window. The output is appended to a caller-owned `u8[>..]`, so a UI can
regenerate into the same builder. A prompt longer than the window keeps its most
recent `n_ctx` bytes; a model already at the end of its window generates
nothing. The model is used from its current position, so `engine::reset` starts
a fresh response and leaving it alone continues a conversation.

## GGUF checkpoint

`gguf/` runs a real checkpoint. The checkpoint is Qwen2.5-0.5B-Instruct
(`qwen2.5-0.5b-instruct-q4_k_m.gguf`, 468 MB, from
`Qwen/Qwen2.5-0.5B-Instruct-GGUF`); the same architecture covers the larger
Qwen2.5 GGUFs.

**Where the weights go.** Put the file anywhere and name it with `--model`
or `AIGOOSE_MODEL`. The examples and tests use
`/Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf`,
falling back to `~/.cache/aigoose-models/`.

**The C seam.** `gguf/src/gguf.c` is one sidecar file, compiled into any
program that imports the package. It parses the GGUF header, metadata and
tensor table; keeps every tensor exactly where it sits in the file, quantised;
and implements the model's byte-level BPE vocabulary. Goose never holds a
pointer: a tensor is a small integer handle. The projection matvec and the two
attention dot loops are C for speed — the quantised row is expanded block by
block inside the dot, and a Q8_0 copy of the activation is made once per
projection — and the large projections are split over an explicit
`dispatch_apply` queue. The transformer itself (RMSNorm, RoPE, grouped-query
attention, residuals, sampling) is Goose code over the tensor layer's kernels.

**Memory.** The weights stay in the file's 468 MB (Q4_K_M), plus a 25 MB f16
KV cache at a 2048-token window. Loading maps the file rather than copying it —
about 17 ms once the pages are warm. Multiple models are opened one at a time:
the C state (tensor table and cache) belongs to the most recent `load`.

```sh
goose run cli/main.goose -- \
  --model /Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --prompt "Name three primary colors." --max-tokens 32 --temperature 0
```

The CLI wraps the prompt in the Qwen2.5 chat template
(`<|im_start|>user ... <|im_end|><|im_start|>assistant`) unless `--raw` is
given, prints the sampled text, and reports load, prefill, TTFT and decode
throughput with the hardware and compiler flags. `--ctx` caps the window;
the default is the checkpoint's own 32 K, which costs 402 MB of f16 KV cache.

**Correctness.** Tokenisation matches `llama-tokenize` id for id, both for
plain text and for the chat template:

```
675 -> 'Name'   2326 -> ' three'   6028 -> ' primary'   7987 -> ' colors'   13 -> '.'
```

For the 14-token chat prompt, the last-position logits were compared with
llama.cpp (CPU, same Q4_K_M file, reference dumped with the llama.cpp library):

| metric | value |
|---|---|
| cosine similarity | 0.99952 |
| top-1 id | identical (19641) |
| top-10 overlap | 10 / 10 |
| max absolute error | 0.57 (logits range about 20) |
| KL(reference ‖ ours) | 0.0060 |

The residual difference is expected: llama.cpp quantises activations to Q8_K
for its quantised dot products, while this engine quantises them to Q8_0 per
32 values. The two agree on the top token; near-ties (for example `blue` vs
`yellow` after "primary colors are red,") can order differently. The f16 KV
cache adds a second-order error of the same size: on the 14-token reference
prompt it still scores cosine 0.99924 against llama.cpp with an identical
top-1 and a 10/10 top-10 overlap.

**Format coverage.** The C kernels also expand Q4_0, Q4_1, Q5_1, Q2_K, Q3_K and
Q5_K rows. Each format was produced from the same Q4_K_M file with
`llama-quantize --allow-requantize` and compared with llama.cpp on a
high-confidence prompt ("The capital of France is"): every one lands at cosine
≥ 0.999 with the same top-1, and the row dots match a dequantised reference to
about 1e-5. On a near-tie chat prompt the cosines are 0.998–0.999; only Q4_0
flips its top-1 there, and llama.cpp's own CPU and Metal backends disagree on
that prompt too. A file picks its kernels purely by block type.

**Performance.** Qwen2.5-0.5B-Instruct Q4_K_M, Apple M3 Pro, weights quantised
in place, C matvec/attention compiled with `-O3 -ffast-math`, NEON `vdotq_s32`
integer dots, large projections split over a user-initiated GCD queue,
2048-token window:

| prompt | prefill (batch) | TTFT (batch) | prefill (1/token) | TTFT (1/token) | decode | TPOT |
|---|---|---|---|---|---|---|
| 128 | 89.0 tok/s | 1.44 s | 77.3 tok/s | 1.66 s | 75.6 tok/s | ~13 ms |
| 512 | 75.7 tok/s | 6.76 s | 72.4 tok/s | 7.08 s | 59.3 tok/s | ~17 ms |
| 1024 | 48.6 tok/s | 21.08 s | 61.5 tok/s | 16.64 s | 44.5 tok/s | ~22 ms |

M3 Pro, external volume, warm page cache after `mmap`. Batched prefill (P2)
runs one GEMM per linear layer over the whole prompt instead of one GEMV per
token: TTFT for a 128-token prompt drops from 2.9 s to 1.4 s (2×), and for 1024
from 27 s to 21 s (1.3×). The f16 KV cache (P4) halves attention's memory
traffic: on the same run the one-token-at-a-time path went from 64.4 to 75.6
tok/s at 128 tokens, 34.6 to 59.3 at 512, and 25.7 to 44.5 at 1024. The
speedup grows with context; the projections, not attention, bound short
contexts.

```sh
goose run tests/gguf_test.goose -- MODEL.gguf    # 11 correctness checks
goose run tests/gguf_bench.goose -- MODEL.gguf   # the table above
```

## CLI and TUI

`cli/main.goose` is the whole stack behind one command. It builds a tiny
byte-vocabulary model from `--seed`, generates from `--prompt`, and prints the
accounting with the bytes escaped:

```sh
goose run cli/main.goose -- --prompt "hello" --max-tokens 8 --seed 7
# model    tiny byte transformer  vocab=256 embd=32 head=4 layer=2 ctx=128
# weights  seed=7  sampling seed=42  temperature=0.80  top_k=40
# prompt   "hello"
# tokens   8  position=13/128
# output   "\xc3,JN\x06\xe4?\xf1"
```

`--ids` prints the sampled ids instead of the bytes, `--temperature 0` is
greedy, and `--sample-seed` pins the sampling as tightly as `--seed` pins the
weights: the same flags give a byte-identical run.

`cli/chat.goose` puts the same engine behind a terminal: a prompt field, a
scrolling transcript, and a status line with the context position. Enter sends
a turn, Esc quits, and the model keeps its context until the window fills. The
screen is built on [goose-tui](https://github.com/ZHENGSY/goose-tui); without a
terminal, or with `--dump`, it prints one frame as text instead, which is how
the suite tests it:

```sh
goose run cli/chat.goose                              # interactive
goose run cli/chat.goose -- --keys "hi\r" --dump      # the frame after one turn
```

The transcript escapes non-printable bytes for the same reason the CLI does:
the TUI still runs the seed model, so a reply is byte noise there; the GGUF
checkpoint path is in `cli/main.goose`.

## API at a glance

```goose
// construction and shape
tensor::zeros(dims)            tensor::ones(dims)         tensor::full(dims, v)
tensor::from_slice(dims, xs)   tensor::arange(n)          tensor::eye(n)
tensor::scalar(v)              tensor::empty()            tensor::clone(t)
tensor::reshape(t, dims)       tensor::flatten(t)         tensor::transpose2(t)

// access
tensor::get2(t, i, j)          tensor::set2(t, i, j, v)   tensor::numel(t)

// arithmetic and matrix ops (each also has an `_into` form)
tensor::add(a, b)              tensor::sub / mul / div    tensor::neg(t)
tensor::matmul(a, b)           tensor::matvec(w, x)       tensor::linear(x, w, b)
tensor::dot(a, b)

// activations
tensor::relu(t)                tensor::sigmoid(t)         tensor::gelu(t)
tensor::silu(t)

// reductions and normalization
tensor::sum_all(t)             tensor::mean_all(t)        tensor::max_all(t)
tensor::argmax_all(t)          tensor::sum_rows(t)        tensor::mean_rows(t)
tensor::max_rows(t)            tensor::softmax_rows(t)    tensor::layer_norm_rows(t, eps)
tensor::rms_norm_rows(t, eps)  tensor::rms_norm_weighted_rows(t, w, eps)

// comparison and display
tensor::allclose(a, b, eps)    tensor::show(t)            tensor::to_string(t)
```

Arithmetic broadcasts in two cases: `b` is a vector of the last dimension (a
bias), or `b` holds one element.

The engine:

```goose
engine::ModelConfig { n_vocab, n_embd, n_head, n_layer, n_ff, n_ctx, eps }
engine::default_config()          engine::MAX_LAYERS       engine::valid(cfg)
engine::build_layout(cfg)         engine::cache_start(lay, cfg)

engine::init(cfg, seed)           engine::reset(m)
engine::forward_into(m, token, logits)   engine::forward(m, token)
engine::greedy(logits)            engine::sample(logits, temperature, top_k, rng)
```

The facilities:

```goose
facilities::GenConfig { max_tokens, temperature, top_k, eos }
facilities::default_gen()
facilities::vocab_size()          facilities::encode(text, ids)
facilities::decode(ids, out)      facilities::append_token(id, out)
facilities::generate(m, prompt, gc, rng, out)
```

A complete generation call:

```goose
var cfg = engine::default_config();
var m   = engine::init(cfg, 1234);
var out: u8[>..] = [];
var r = rng { s: 42 };
let n = facilities::generate(m, "hello", facilities::default_gen(), r, out);
```

The GGUF layer:

```goose
gguf::Config { n_vocab, n_embd, n_head, n_head_kv, n_layer, n_ff, n_ctx,
               head_dim, kv_dim, eps, rope_base, eos, bos, add_bos }
gguf::load(path, ctx)             gguf::reset(m)
gguf::QwenModel                   gguf::encode(text)   gguf::decode(ids, out)
gguf::forward_into(m, token, logits)   gguf::append_token(id, out)
```

## Run it

```sh
goose check tensor/tensor.goose          # typecheck the tensor package
goose check engine/engine.goose          # typecheck the engine package
goose check facilities/facilities.goose  # typecheck the facilities package
goose check gguf/gguf.goose              # typecheck the GGUF package
goose check settings/settings.goose      # typecheck the settings package
goose run tests/tensor_test.goose        # 53 tensor checks
goose run tests/engine_test.goose        # 32 engine checks
goose run tests/facilities_test.goose    # 14 facilities checks
goose run tests/settings_test.goose      # 27 config parser checks
goose run tests/gguf_test.goose -- MODEL.gguf    # 11 checkpoint checks
goose run examples/tensor_demo.goose     # a miniature transformer step
goose run cli/main.goose -- --prompt hi  # one generation, escaped
goose run cli/main.goose -- --model MODEL.gguf --prompt hi --temperature 0
goose run cli/main.goose -- --config examples/aigoose.conf --prompt hi
goose run cli/chat.goose -- --dump       # one TUI frame, no terminal
sh tests/ffi_test.sh                     # C host -> zero-copy Goose kernels
sh tests/run.sh                          # all of the above

# the checkpoint tests run only when a model is present
AIGOOSE_MODEL=/path/to/model.gguf sh tests/run.sh
```

**Config file.** Anything a run needs can live in one text file instead of the
command line:

```ini
# examples/aigoose.conf
model = /Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf
ctx = 2048
max_tokens = 256
temperature = 0.7
top_k = 40
raw = false
```

`--config PATH` reads that file; without the flag the CLI searches
`$AIGOOSE_CONFIG`, `./aigoose.conf`, then `$HOME/.config/aigoose/config`.
Every key is optional and unknown keys are a startup error, so a typo fails
instead of silently doing nothing. Precedence is command-line flags, then
`AIGOOSE_MODEL` / the environment, then the file, then the built-in defaults.
[`examples/aigoose.conf`](examples/aigoose.conf) is a complete template; the
parser is [`settings/settings.goose`](settings/settings.goose).

Using the packages from a checkout:

```goose
import tensor from "../AIinGoose/tensor";
import engine from "../AIinGoose/engine";
import facilities from "../AIinGoose/facilities";
```

The same generation without the facilities layer, if you want the raw loop:

```goose
var cfg = engine::default_config();
var m   = engine::init(cfg, 1234);
var logits = tensor::zeros([cfg.n_vocab]);
var r = rng { s: 42 };
var token: i64 = 1;
while m.pos < cfg.n_ctx {
    engine::forward_into(m, token, logits.data[..]);
    token = engine::sample(logits.data[..], 0.8, 40, r);
}
```

## Roadmap

1. **Tensor** — done. Next: strided views, batched matmul, FP16 storage with
   FP32 accumulation, a C/NEON/AVX kernel backend behind the same seam.
2. **Engine** — done. Next: batched prefill and a checkpoint loader that
   replaces the seed weights in place.
3. **Facilities** — done (byte tokenizer, generation). Next: one tokenizer
   interface shared by the byte and BPE implementations.
4. **GGUF** — done for Qwen2 across F32 / F16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 /
   Q8_0 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K and the ternary TQ1_0 / TQ2_0.
   Next: more architectures (Llama, Gemma, BitNet) and a GPU (Metal) backend.
5. **CLI / TUI** — done. Next: streaming output and the GGUF path in the TUI.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
