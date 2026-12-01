// tensor/kernels.goose -- the raw kernel layer.
//
// These functions operate only on flat f32 slices plus explicit sizes. Nothing
// here knows about Tensor, rank or shape: that is the point. This is the seam
// where a hot loop can later be replaced without touching the public API --
//
//   * the pure Goose implementation below is the reference and the fallback;
//   * `simd fn` asks the Goose backend to build a version per instruction set
//     (AVX2 / AVX-512 on x86-64) and pick the widest one at each call, which
//     lets the C compiler vectorize the loops after lowering;
//   * a C or assembly implementation can be bound with `extern fn` using the
//     same `f32[:]` signatures -- a slice crosses the ABI as {data, len} -- and
//     enabled from the package sidecar without changing a single caller.
//
// Sizes are validated here rather than assumed, because this layer is called
// directly by the C API (capi.goose) as well as by the tensor wrappers.

namespace tensor;

import std;
import math;

fn kfail(what: u8[:]) {
    abort(str("tensor kernel: ", what));
}

// --- elementwise -------------------------------------------------------------

simd fn add_into_raw(dst: f32[:], a: const f32[:], b: const f32[:]) {
    if dst.len != a.len || a.len != b.len { kfail("add: length mismatch"); }
    for i in dst.len { dst[i] = a[i] + b[i]; }
}

simd fn sub_into_raw(dst: f32[:], a: const f32[:], b: const f32[:]) {
    if dst.len != a.len || a.len != b.len { kfail("sub: length mismatch"); }
    for i in dst.len { dst[i] = a[i] - b[i]; }
}

simd fn mul_into_raw(dst: f32[:], a: const f32[:], b: const f32[:]) {
    if dst.len != a.len || a.len != b.len { kfail("mul: length mismatch"); }
    for i in dst.len { dst[i] = a[i] * b[i]; }
}

simd fn div_into_raw(dst: f32[:], a: const f32[:], b: const f32[:]) {
    if dst.len != a.len || a.len != b.len { kfail("div: length mismatch"); }
    for i in dst.len { dst[i] = a[i] / b[i]; }
}

// Add a vector over the last axis: the bias case, `dst[r, j] += bias[j]`.
// dst may alias a; each element is read before it is written.
simd fn add_bias_into_raw(dst: f32[:], a: const f32[:], bias: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len || bias.len != cols {
        kfail("add_bias: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        for j in cols { dst[base + j] = a[base + j] + bias[j]; }
    }
}

// In-place form for `linear`: dst may be the accumulator itself.
simd fn add_bias_in_place_raw(dst: f32[:], bias: const f32[:], cols: i64) {
    if cols <= 0 || dst.len % cols != 0 || bias.len != cols {
        kfail("add_bias_in_place: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        for j in cols { dst[base + j] += bias[j]; }
    }
}

simd fn sub_bias_into_raw(dst: f32[:], a: const f32[:], bias: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len || bias.len != cols {
        kfail("sub_bias: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        for j in cols { dst[base + j] = a[base + j] - bias[j]; }
    }
}

simd fn mul_bias_into_raw(dst: f32[:], a: const f32[:], bias: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len || bias.len != cols {
        kfail("mul_bias: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        for j in cols { dst[base + j] = a[base + j] * bias[j]; }
    }
}

simd fn div_bias_into_raw(dst: f32[:], a: const f32[:], bias: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len || bias.len != cols {
        kfail("div_bias: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        for j in cols { dst[base + j] = a[base + j] / bias[j]; }
    }
}

simd fn add_scalar_into_raw(dst: f32[:], a: const f32[:], s: f32) {
    if dst.len != a.len { kfail("add_scalar: length mismatch"); }
    for i in dst.len { dst[i] = a[i] + s; }
}

simd fn sub_scalar_into_raw(dst: f32[:], a: const f32[:], s: f32) {
    if dst.len != a.len { kfail("sub_scalar: length mismatch"); }
    for i in dst.len { dst[i] = a[i] - s; }
}

simd fn mul_scalar_into_raw(dst: f32[:], a: const f32[:], s: f32) {
    if dst.len != a.len { kfail("mul_scalar: length mismatch"); }
    for i in dst.len { dst[i] = a[i] * s; }
}

simd fn div_scalar_into_raw(dst: f32[:], a: const f32[:], s: f32) {
    if dst.len != a.len { kfail("div_scalar: length mismatch"); }
    for i in dst.len { dst[i] = a[i] / s; }
}

simd fn neg_into_raw(dst: f32[:], a: const f32[:]) {
    if dst.len != a.len { kfail("neg: length mismatch"); }
    for i in dst.len { dst[i] = -a[i]; }
}

// --- matrix multiplication ---------------------------------------------------

// dst = a (m, k) @ b (k, n). dst must not alias a or b: it is zeroed first.
// The i-p-j order reads the right-hand row contiguously and keeps the
// accumulator in a register, which is the shape a C compiler vectorizes best.
simd fn matmul_into_raw(dst: f32[:], a: const f32[:], b: const f32[:], m: i64, k: i64, n: i64) {
    if m < 0 || k < 0 || n < 0 { kfail("matmul: negative dimension"); }
    if a.len != m * k || b.len != k * n || dst.len != m * n {
        kfail("matmul: length mismatch");
    }
    for i in m * n { dst[i] = 0.0; }
    for i in m {
        let drow = i * n;
        for p in k {
            let av = a[i * k + p];
            let brow = p * n;
            for j in n { dst[drow + j] += av * b[brow + j]; }
        }
    }
}

simd fn transpose2_into_raw(dst: f32[:], a: const f32[:], r: i64, c: i64) {
    if r < 0 || c < 0 { kfail("transpose2: negative dimension"); }
    if a.len != r * c || dst.len != r * c { kfail("transpose2: length mismatch"); }
    for i in r {
        for j in c { dst[j * r + i] = a[i * c + j]; }
    }
}

// --- activations -------------------------------------------------------------

simd fn relu_into_raw(dst: f32[:], a: const f32[:]) {
    if dst.len != a.len { kfail("relu: length mismatch"); }
    for i in dst.len {
        let v = a[i];
        dst[i] = if v > 0.0 { v } else { 0.0 };
    }
}

simd fn sigmoid_into_raw(dst: f32[:], a: const f32[:]) {
    if dst.len != a.len { kfail("sigmoid: length mismatch"); }
    for i in dst.len { dst[i] = 1.0 / (1.0 + exp(-a[i])); }
}

// The tanh approximation of GELU used by GPT-style models.
simd fn gelu_into_raw(dst: f32[:], a: const f32[:]) {
    if dst.len != a.len { kfail("gelu: length mismatch"); }
    let c: f32 = 0.7978845608;   // sqrt(2 / pi)
    for i in dst.len {
        let x = a[i];
        let u = c * (x + 0.044715 * x * x * x);
        dst[i] = 0.5 * x * (1.0 + tanh(u));
    }
}

// SiLU / swish, used by LLaMA-family models.
simd fn silu_into_raw(dst: f32[:], a: const f32[:]) {
    if dst.len != a.len { kfail("silu: length mismatch"); }
    for i in dst.len {
        let x = a[i];
        dst[i] = x / (1.0 + exp(-x));
    }
}

// --- scalar reductions -------------------------------------------------------

simd fn sum_all_raw(a: const f32[:]) -> f32 {
    var s: f32 = 0.0;
    for i in a.len { s += a[i]; }
    return s;
}

simd fn max_all_raw(a: const f32[:]) -> f32 {
    if a.len == 0 { kfail("max_all: empty tensor"); }
    var m = a[0];
    for i in 1..a.len {
        if a[i] > m { m = a[i]; }
    }
    return m;
}

fn argmax_all_raw(a: const f32[:]) -> i64 {
    if a.len == 0 { kfail("argmax_all: empty tensor"); }
    var best: i64 = 0;
    for i in 1..a.len {
        if a[i] > a[best] { best = i; }
    }
    return best;
}

simd fn dot_raw(a: const f32[:], b: const f32[:]) -> f32 {
    if a.len != b.len { kfail("dot: length mismatch"); }
    var s: f32 = 0.0;
    for i in a.len { s += a[i] * b[i]; }
    return s;
}

// --- row reductions (last axis) ---------------------------------------------

simd fn sum_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len / cols {
        kfail("sum_rows: shape mismatch");
    }
    for r in dst.len {
        let base = r * cols;
        var s: f32 = 0.0;
        for j in cols { s += a[base + j]; }
        dst[r] = s;
    }
}

simd fn mean_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len / cols {
        kfail("mean_rows: shape mismatch");
    }
    for r in dst.len {
        let base = r * cols;
        var s: f32 = 0.0;
        for j in cols { s += a[base + j]; }
        dst[r] = s / cols;
    }
}

simd fn max_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len / cols {
        kfail("max_rows: shape mismatch");
    }
    for r in dst.len {
        let base = r * cols;
        var m = a[base];
        for j in 1..cols {
            let v = a[base + j];
            if v > m { m = v; }
        }
        dst[r] = m;
    }
}

// Numerically stable softmax over the last axis: subtract the row maximum
// before exponentiating so a large logit cannot overflow. dst may alias a.
simd fn softmax_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len {
        kfail("softmax_rows: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        var m = a[base];
        for j in 1..cols {
            let v = a[base + j];
            if v > m { m = v; }
        }
        var s: f32 = 0.0;
        for j in cols {
            let e = exp(a[base + j] - m);
            dst[base + j] = e;
            s += e;
        }
        if s == 0.0 { kfail("softmax_rows: zero denominator"); }
        for j in cols { dst[base + j] = dst[base + j] / s; }
    }
}

// LayerNorm over the last axis with the biased variance an LLM uses.
// dst may alias a: writes happen only after both passes read a.
simd fn layer_norm_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64, eps: f32) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len {
        kfail("layer_norm_rows: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        var mean: f32 = 0.0;
        for j in cols { mean += a[base + j]; }
        mean = mean / cols;
        var variance: f32 = 0.0;
        for j in cols {
            let d = a[base + j] - mean;
            variance += d * d;
        }
        variance = variance / cols;
        let inv = 1.0 / sqrt(variance + eps);
        for j in cols { dst[base + j] = (a[base + j] - mean) * inv; }
    }
}

// RMSNorm over the last axis: no mean subtraction, no bias.
simd fn rms_norm_rows_into_raw(dst: f32[:], a: const f32[:], cols: i64, eps: f32) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len {
        kfail("rms_norm_rows: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        var ss: f32 = 0.0;
        for j in cols {
            let v = a[base + j];
            ss += v * v;
        }
        let inv = 1.0 / sqrt(ss / cols + eps);
        for j in cols { dst[base + j] = a[base + j] * inv; }
    }
}

// RMSNorm with a learned per-feature weight: `out = w * x / rms(x)`.
// dst may alias a. The weight is shared by every row.
simd fn rms_norm_weighted_rows_into_raw(dst: f32[:], a: const f32[:],
        weight: const f32[:], cols: i64, eps: f32) {
    if cols <= 0 || a.len % cols != 0 || dst.len != a.len || weight.len != cols {
        kfail("rms_norm_weighted: shape mismatch");
    }
    for r in dst.len / cols {
        let base = r * cols;
        var ss: f32 = 0.0;
        for j in cols {
            let v = a[base + j];
            ss += v * v;
        }
        let inv = 1.0 / sqrt(ss / cols + eps);
        for j in cols { dst[base + j] = a[base + j] * inv * weight[j]; }
    }
}

// --- transformers ------------------------------------------------------------

// dst (rows) = w (rows, cols) @ x (cols), with cols = x.len.
//
// This is `matmul` with a single right-hand vector: one token through a
// projection. Each output element is a contiguous dot product over a weight
// row, so the weights are stored (out_features, in_features) row-major and
// this loop reads memory exactly once in order.
simd fn matvec_into_raw(dst: f32[:], w: const f32[:], x: const f32[:], rows: i64) {
    let cols = x.len;
    if rows <= 0 || cols <= 0 || dst.len != rows || w.len != rows * cols {
        kfail("matvec: shape mismatch");
    }
    for r in rows {
        let base = r * cols;
        var s: f32 = 0.0;
        for j in cols { s += w[base + j] * x[j]; }
        dst[r] = s;
    }
}

// dot(a[ai .. ai+n], b[bi .. bi+n]) without slicing. Used to read one head's
// query and one cached key at different strides in the same buffer.
simd fn dot_strided_raw(a: const f32[:], ai: i64, b: const f32[:], bi: i64, n: i64) -> f32 {
    if ai < 0 || bi < 0 || n < 0 || ai + n > a.len || bi + n > b.len {
        kfail("dot_strided: out of range");
    }
    var s: f32 = 0.0;
    for j in n { s += a[ai + j] * b[bi + j]; }
    return s;
}

// dst[di .. di+n] += s * src[si .. si+n]. The attention value accumulation.
simd fn axpy_strided_into_raw(dst: f32[:], di: i64, s: f32,
        src: const f32[:], si: i64, n: i64) {
    if di < 0 || si < 0 || n < 0 || di + n > dst.len || si + n > src.len {
        kfail("axpy_strided: out of range");
    }
    for j in n { dst[di + j] += s * src[si + j]; }
}

// Softmax over one vector in place, numerically stable.
simd fn softmax_in_place_raw(x: f32[:]) {
    if x.len == 0 { kfail("softmax_in_place: empty vector"); }
    var m = x[0];
    for i in 1..x.len {
        if x[i] > m { m = x[i]; }
    }
    var s: f32 = 0.0;
    for i in x.len {
        let e = exp(x[i] - m);
        x[i] = e;
        s += e;
    }
    if s == 0.0 { kfail("softmax_in_place: zero denominator"); }
    for i in x.len { x[i] = x[i] / s; }
}

// dst += x, both the same length. The transformer residual.
simd fn add_in_place_raw(dst: f32[:], x: const f32[:]) {
    if dst.len != x.len { kfail("add_in_place: length mismatch"); }
    for i in dst.len { dst[i] += x[i]; }
}

// dst = silu(a) * b: the SwiGLU gate. dst may alias a; each element is read
// before it is written.
simd fn silu_mul_into_raw(dst: f32[:], a: const f32[:], b: const f32[:]) {
    if dst.len != a.len || a.len != b.len { kfail("silu_mul: length mismatch"); }
    for i in dst.len {
        let v = a[i];
        dst[i] = (v / (1.0 + exp(-v))) * b[i];
    }
}
