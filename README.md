# AIinGoose

An LLM inference engine written in [Goose](https://github.com/aardappel/goose) —
the memory-safe systems language with no heap, no GC and no lifetime annotations.
The repository is a stack of four layers:

| layer | directory | status |
|---|---|---|
| tensor library for computing | [`tensor/`](tensor) | **this pass** |
| inference engine | `engine/` | planned |
| facilities for using the engine (tokenizer, sampling, model I/O) | `facilities/` | planned |
| CLI / TUI | `cli/` | planned |

## Status

First pass: the repository and the tensor foundation. On Goose v2026.4 the
package typechecks, 50 unit checks pass, and a C host drives the exported kernel
API through zero-copy slices.

## Requirements

- [Goose](https://github.com/aardappel/goose/releases) v2026.4 or later on `PATH`.
- A C compiler (`cc`, `clang` or `gcc`) for `tests/ffi_test.sh` and `goose build`.

## Layout

```
tensor/core.goose     Tensor type, constructors, element access, reshape, printing
tensor/kernels.goose  flat-slice `simd` kernels: the C / assembly seam
tensor/ops.goose      arithmetic, matmul, linear, activations
tensor/reduce.goose   reductions, softmax, LayerNorm, RMSNorm
tensor/capi.goose     `export fn` wrappers for a C / NumPy host
tensor/tensor.goose   package entry point
tests/                50 unit checks + a C-host FFI test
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
tensor::matmul(a, b)           tensor::linear(x, w, b)    tensor::dot(a, b)

// activations
tensor::relu(t)                tensor::sigmoid(t)         tensor::gelu(t)
tensor::silu(t)

// reductions and normalization
tensor::sum_all(t)             tensor::mean_all(t)        tensor::max_all(t)
tensor::argmax_all(t)          tensor::sum_rows(t)        tensor::mean_rows(t)
tensor::max_rows(t)            tensor::softmax_rows(t)    tensor::layer_norm_rows(t, eps)
tensor::rms_norm_rows(t, eps)

// comparison and display
tensor::allclose(a, b, eps)    tensor::show(t)            tensor::to_string(t)
```

Arithmetic broadcasts in two cases: `b` is a vector of the last dimension (a
bias), or `b` holds one element.

## Run it

```sh
goose check tensor/tensor.goose        # typecheck the package
goose run tests/tensor_test.goose      # 50 unit checks
goose run examples/tensor_demo.goose   # a miniature transformer step
sh tests/ffi_test.sh                   # C host -> zero-copy Goose kernels
sh tests/run.sh                        # all of the above
```

Using the package from a checkout:

```goose
import tensor from "../AIinGoose/tensor";
```

## Roadmap

1. **Tensor** — this pass. Next: strided views, batched matmul, FP16 storage
   with FP32 accumulation, a C/NEON/AVX kernel backend behind the same seam.
2. **Engine** — model config, weight loading, transformer block, KV cache,
   greedy and sampling decode.
3. **Facilities** — tokenizer, chat templates, sampling policies, model files.
4. **CLI / TUI** — a runnable CLI first, then a TUI built on
   [goose-tui](https://github.com/ZHENGSY/goose-tui).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
