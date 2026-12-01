// tensor/reduce.goose -- reductions, softmax and normalization.
//
// The last axis is the feature axis: a tensor of shape (..., d) has
// `numel / d` rows, each of length `d`. Every reduction here works on that
// axis, which is exactly how an LLM applies softmax, LayerNorm and RMSNorm.
//
// As in ops.goose, `*_into` is the primitive and the allocating form is a
// wrapper. Row-wise kernels tolerate `dst` aliasing `a`; the tensor wrappers
// require distinct variables (Goose cannot borrow one value as both mutable
// and immutable).

namespace tensor;

import std;
import core;
import kernels;

fn sum_all(t: const Tensor&) -> f32 {
    return sum_all_raw(t.data[..]);
}

fn mean_all(t: const Tensor&) -> f32 {
    if t.data.len == 0 { fail("mean_all: empty tensor"); }
    return sum_all_raw(t.data[..]) / t.data.len;
}

fn max_all(t: const Tensor&) -> f32 {
    return max_all_raw(t.data[..]);
}

// Index of the largest element; ties resolve to the first.
fn argmax_all(t: const Tensor&) -> i64 {
    return argmax_all_raw(t.data[..]);
}

fn sum_rows_into(dst: Tensor&, t: const Tensor&) {
    let cols = last_dim(t);
    let rows = row_count(t);
    var dims: i64[1] = [rows];
    prepare(dst, dims);
    sum_rows_into_raw(dst.data[..], t.data[..], cols);
}

fn sum_rows(t: const Tensor&) -> Tensor {
    var out = zeros([row_count(t)]);
    sum_rows_into(out, t);
    return out;
}

fn mean_rows_into(dst: Tensor&, t: const Tensor&) {
    let cols = last_dim(t);
    let rows = row_count(t);
    var dims: i64[1] = [rows];
    prepare(dst, dims);
    mean_rows_into_raw(dst.data[..], t.data[..], cols);
}

fn mean_rows(t: const Tensor&) -> Tensor {
    var out = zeros([row_count(t)]);
    mean_rows_into(out, t);
    return out;
}

fn max_rows_into(dst: Tensor&, t: const Tensor&) {
    let cols = last_dim(t);
    let rows = row_count(t);
    var dims: i64[1] = [rows];
    prepare(dst, dims);
    max_rows_into_raw(dst.data[..], t.data[..], cols);
}

fn max_rows(t: const Tensor&) -> Tensor {
    var out = zeros([row_count(t)]);
    max_rows_into(out, t);
    return out;
}

// Numerically stable softmax over the last axis; rows sum to 1.
fn softmax_rows_into(dst: Tensor&, t: const Tensor&) {
    prepare(dst, t.shape[..t.rank]);
    softmax_rows_into_raw(dst.data[..], t.data[..], last_dim(t));
}

fn softmax_rows(t: const Tensor&) -> Tensor {
    var out = zeros_like(t);
    softmax_rows_into(out, t);
    return out;
}

// LayerNorm over the last axis, with the biased variance an LLM uses.
fn layer_norm_rows_into(dst: Tensor&, t: const Tensor&, eps: f32) {
    prepare(dst, t.shape[..t.rank]);
    layer_norm_rows_into_raw(dst.data[..], t.data[..], last_dim(t), eps);
}

fn layer_norm_rows(t: const Tensor&, eps: f32) -> Tensor {
    var out = zeros_like(t);
    layer_norm_rows_into(out, t, eps);
    return out;
}

// RMSNorm over the last axis: no mean subtraction, no bias.
fn rms_norm_rows_into(dst: Tensor&, t: const Tensor&, eps: f32) {
    prepare(dst, t.shape[..t.rank]);
    rms_norm_rows_into_raw(dst.data[..], t.data[..], last_dim(t), eps);
}

fn rms_norm_rows(t: const Tensor&, eps: f32) -> Tensor {
    var out = zeros_like(t);
    rms_norm_rows_into(out, t, eps);
    return out;
}

// RMSNorm with a learned per-feature weight: the normalization an LLM block
// applies before attention and before the feed-forward net.
fn rms_norm_weighted_rows_into(dst: Tensor&, t: const Tensor&, weight: const Tensor&, eps: f32) {
    let cols = last_dim(t);
    if weight.rank != 1 || weight.shape[0] != cols {
        fail("rms_norm_weighted: weight must match the last dimension");
    }
    prepare(dst, t.shape[..t.rank]);
    rms_norm_weighted_rows_into_raw(dst.data[..], t.data[..], weight.data[..], cols, eps);
}

fn rms_norm_weighted_rows(t: const Tensor&, weight: const Tensor&, eps: f32) -> Tensor {
    var out = zeros_like(t);
    rms_norm_weighted_rows_into(out, t, weight, eps);
    return out;
}
