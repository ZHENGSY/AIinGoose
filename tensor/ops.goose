// tensor/ops.goose -- Tensor-level arithmetic over the raw kernels.
//
// Every operation has two forms:
//
//   op_into(dst, a, b)   writes into a caller-owned Tensor, no allocation
//   op(a, b)             builds a destination, calls op_into, returns it
//
// The `_into` form is the primitive; the allocating form exists for tests and
// readable call sites. An engine that runs a layer loop should keep one
// destination per shape and reuse it, which is why `prepare` keeps the buffer
// when the element count already matches.
//
// Shapes fall into three cases, in this order:
//   1. identical shapes              -- element by element
//   2. `b` is a vector of the last dimension of `a` (a bias)
//   3. `b` holds a single element    -- a scalar broadcast

namespace tensor;

import std;
import core;
import kernels;

fn same_shape(a: const Tensor&, b: const Tensor&) -> bool {
    if a.rank != b.rank { return false; }
    for i in a.rank {
        if a.shape[i] != b.shape[i] { return false; }
    }
    return true;
}

fn is_last_bias(a: const Tensor&, b: const Tensor&) -> bool {
    return b.rank == 1 && a.rank >= 1 && b.shape[0] == a.shape[a.rank - 1];
}

fn add_into(dst: Tensor&, a: const Tensor&, b: const Tensor&) {
    prepare(dst, a.shape[..a.rank]);
    if same_shape(a, b) {
        add_into_raw(dst.data[..], a.data[..], b.data[..]);
    } else if is_last_bias(a, b) {
        add_bias_into_raw(dst.data[..], a.data[..], b.data[..], last_dim(a));
    } else if b.data.len == 1 {
        add_scalar_into_raw(dst.data[..], a.data[..], b.data[0]);
    } else {
        fail("add: shapes are not compatible");
    }
}

fn add(a: const Tensor&, b: const Tensor&) -> Tensor {
    var out = zeros_like(a);
    add_into(out, a, b);
    return out;
}

fn sub_into(dst: Tensor&, a: const Tensor&, b: const Tensor&) {
    prepare(dst, a.shape[..a.rank]);
    if same_shape(a, b) {
        sub_into_raw(dst.data[..], a.data[..], b.data[..]);
    } else if is_last_bias(a, b) {
        sub_bias_into_raw(dst.data[..], a.data[..], b.data[..], last_dim(a));
    } else if b.data.len == 1 {
        sub_scalar_into_raw(dst.data[..], a.data[..], b.data[0]);
    } else {
        fail("sub: shapes are not compatible");
    }
}

fn sub(a: const Tensor&, b: const Tensor&) -> Tensor {
    var out = zeros_like(a);
    sub_into(out, a, b);
    return out;
}

fn mul_into(dst: Tensor&, a: const Tensor&, b: const Tensor&) {
    prepare(dst, a.shape[..a.rank]);
    if same_shape(a, b) {
        mul_into_raw(dst.data[..], a.data[..], b.data[..]);
    } else if is_last_bias(a, b) {
        mul_bias_into_raw(dst.data[..], a.data[..], b.data[..], last_dim(a));
    } else if b.data.len == 1 {
        mul_scalar_into_raw(dst.data[..], a.data[..], b.data[0]);
    } else {
        fail("mul: shapes are not compatible");
    }
}

fn mul(a: const Tensor&, b: const Tensor&) -> Tensor {
    var out = zeros_like(a);
    mul_into(out, a, b);
    return out;
}

fn div_into(dst: Tensor&, a: const Tensor&, b: const Tensor&) {
    prepare(dst, a.shape[..a.rank]);
    if same_shape(a, b) {
        div_into_raw(dst.data[..], a.data[..], b.data[..]);
    } else if is_last_bias(a, b) {
        div_bias_into_raw(dst.data[..], a.data[..], b.data[..], last_dim(a));
    } else if b.data.len == 1 {
        div_scalar_into_raw(dst.data[..], a.data[..], b.data[0]);
    } else {
        fail("div: shapes are not compatible");
    }
}

fn div(a: const Tensor&, b: const Tensor&) -> Tensor {
    var out = zeros_like(a);
    div_into(out, a, b);
    return out;
}

fn neg_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    neg_into_raw(dst.data[..], t.data[..]);
}

fn neg(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    neg_into(out, t);
    return out;
}

fn add_scalar_into(dst: Tensor&, t: const Tensor&, s: f32) {
    prepare(dst, t.shape[..t.rank]);
    add_scalar_into_raw(dst.data[..], t.data[..], s);
}

fn add_scalar(t: const Tensor&, s: f32) -> Tensor {
    var out = zeros_like(t);
    add_scalar_into(out, t, s);
    return out;
}

fn sub_scalar_into(dst: Tensor&, t: const Tensor&, s: f32) {
    prepare(dst, t.shape[..t.rank]);
    sub_scalar_into_raw(dst.data[..], t.data[..], s);
}

fn sub_scalar(t: const Tensor&, s: f32) -> Tensor {
    var out = zeros_like(t);
    sub_scalar_into(out, t, s);
    return out;
}

fn mul_scalar_into(dst: Tensor&, t: const Tensor&, s: f32) {
    prepare(dst, t.shape[..t.rank]);
    mul_scalar_into_raw(dst.data[..], t.data[..], s);
}

fn mul_scalar(t: const Tensor&, s: f32) -> Tensor {
    var out = zeros_like(t);
    mul_scalar_into(out, t, s);
    return out;
}

fn div_scalar_into(dst: Tensor&, t: const Tensor&, s: f32) {
    prepare(dst, t.shape[..t.rank]);
    div_scalar_into_raw(dst.data[..], t.data[..], s);
}

fn div_scalar(t: const Tensor&, s: f32) -> Tensor {
    var out = zeros_like(t);
    div_scalar_into(out, t, s);
    return out;
}

// --- matrix multiplication ---------------------------------------------------

// (m, k) @ (k, n) -> (m, n). dst must not alias an input; it is zeroed first.
fn matmul_into(dst: Tensor&, a: const Tensor&, b: const Tensor&) {
    if a.rank != 2 { fail("matmul: left operand must be rank 2"); }
    if b.rank != 2 { fail("matmul: right operand must be rank 2"); }
    if a.shape[1] != b.shape[0] { fail("matmul: inner dimensions differ"); }
    var dims: i64[2] = [a.shape[0], b.shape[1]];
    prepare(dst, dims);
    matmul_into_raw(dst.data[..], a.data[..], b.data[..],
        a.shape[0], a.shape[1], b.shape[1]);
}

fn matmul(a: const Tensor&, b: const Tensor&) -> Tensor {
    if a.rank != 2 { fail("matmul: left operand must be rank 2"); }
    if b.rank != 2 { fail("matmul: right operand must be rank 2"); }
    if a.shape[1] != b.shape[0] { fail("matmul: inner dimensions differ"); }
    var out = zeros([a.shape[0], b.shape[1]]);
    matmul_into(out, a, b);
    return out;
}

// A weight matrix times one vector: dst (rows) = w (rows, cols) @ x (cols).
// The one-token form of `linear`, without a bias.
fn matvec_into(dst: Tensor&, w: const Tensor&, x: const Tensor&) {
    if w.rank != 2 { fail("matvec: weight must be rank 2"); }
    if x.rank != 1 { fail("matvec: input must be rank 1"); }
    if w.shape[1] != x.shape[0] { fail("matvec: inner dimensions differ"); }
    var dims: i64[1] = [w.shape[0]];
    prepare(dst, dims);
    matvec_into_raw(dst.data[..], w.data[..], x.data[..], w.shape[0]);
}

fn matvec(w: const Tensor&, x: const Tensor&) -> Tensor {
    if w.rank != 2 { fail("matvec: weight must be rank 2"); }
    if x.rank != 1 { fail("matvec: input must be rank 1"); }
    if w.shape[1] != x.shape[0] { fail("matvec: inner dimensions differ"); }
    var out = zeros([w.shape[0]]);
    matvec_into(out, w, x);
    return out;
}

// y = x @ w + b: the projection at the heart of every transformer block.
fn linear_into(dst: Tensor&, x: const Tensor&, w: const Tensor&, b: const Tensor&) {
    matmul_into(dst, x, w);
    if b.rank != 1 || b.shape[0] != w.shape[1] {
        fail("linear: bias must match the output width");
    }
    add_bias_in_place_raw(dst.data[..], b.data[..], w.shape[1]);
}

fn linear(x: const Tensor&, w: const Tensor&, b: const Tensor&) -> Tensor {
    if x.rank != 2 { fail("linear: input must be rank 2"); }
    if w.rank != 2 { fail("linear: weight must be rank 2"); }
    var out = zeros([x.shape[0], w.shape[1]]);
    linear_into(out, x, w, b);
    return out;
}

fn dot(a: const Tensor&, b: const Tensor&) -> f32 {
    if a.data.len != b.data.len { fail("dot: lengths differ"); }
    return dot_raw(a.data[..], b.data[..]);
}

// --- activations -------------------------------------------------------------

fn relu_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    relu_into_raw(dst.data[..], t.data[..]);
}

fn relu(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    relu_into(out, t);
    return out;
}

fn sigmoid_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    sigmoid_into_raw(dst.data[..], t.data[..]);
}

fn sigmoid(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    sigmoid_into(out, t);
    return out;
}

fn gelu_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    gelu_into_raw(dst.data[..], t.data[..]);
}

fn gelu(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    gelu_into(out, t);
    return out;
}

fn silu_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    silu_into_raw(dst.data[..], t.data[..]);
}

fn silu(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    silu_into(out, t);
    return out;
}
