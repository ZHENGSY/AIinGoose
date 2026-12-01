# AIinGoose

An LLM inference engine written in [Goose](https://github.com/aardappel/goose) —
the memory-safe systems language with no heap, no GC and no lifetime annotations.
The repository is a stack of four layers:

| layer | directory | status |
|---|---|---|
| tensor library for computing | [`tensor/`](tensor) | **done** |
| inference engine | [`engine/`](engine) | **done** |
| facilities for using the engine (tokenizer, generation) | [`facilities/`](facilities) | **done** |
| CLI / TUI | [`cli/`](cli) | **done** |

## Status

All four layers are in place on Goose v2026.4:

- **Tensor** — 53 unit checks pass, and a C host drives the exported kernel API
  through zero-copy slices.
- **Engine** — a decoder-only transformer forward pass over a KV cache,
  deterministic weight initialisation, and greedy / temperature / top-k
  sampling; 32 unit checks pass.
- **Facilities** — a byte-level tokenizer and a prompt-to-bytes generation
  loop; 14 unit checks pass.
- **CLI / TUI** — `cli/main.goose` is a prompt-in, tokens-out command with
  flags; `cli/chat.goose` is a terminal chat screen on
  [goose-tui](https://github.com/ZHENGSY/goose-tui) with a headless dump mode.

Weights are fabricated from a seed rather than read from a checkpoint: weight
file I/O is still ahead, and a deterministic synthetic model makes every
decoding step testable without a large download.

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
the weights come from a seed, so a reply is byte noise until a checkpoint
loader exists.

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

## Run it

```sh
goose check tensor/tensor.goose          # typecheck the tensor package
goose check engine/engine.goose          # typecheck the engine package
goose check facilities/facilities.goose  # typecheck the facilities package
goose run tests/tensor_test.goose        # 53 tensor checks
goose run tests/engine_test.goose        # 32 engine checks
goose run tests/facilities_test.goose    # 14 facilities checks
goose run examples/tensor_demo.goose     # a miniature transformer step
goose run cli/main.goose -- --prompt hi  # one generation, escaped
goose run cli/chat.goose -- --dump       # one TUI frame, no terminal
sh tests/ffi_test.sh                     # C host -> zero-copy Goose kernels
sh tests/run.sh                          # all of the above
```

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
2. **Engine** — done. Next: weight loading from a checkpoint, grouped-query
   attention, RoPE, batched prefill.
3. **Facilities** — done (byte tokenizer, generation). Next: a BPE tokenizer
   with a vocabulary file, chat templates, model files.
4. **CLI / TUI** — done. Next: a checkpoint loader behind the CLI flags,
   streaming output in the TUI, and a real vocabulary so the bytes are text.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
