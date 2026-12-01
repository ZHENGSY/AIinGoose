// tensor/core.goose -- the Tensor type, its constructors, element access,
// shape manipulation and printing.
//
// A Tensor is a dense, contiguous, row-major f32 buffer with up to four
// dimensions. That is the smallest shape that carries an LLM forward pass:
// embeddings are (tokens, dim), projections are (in, out), and reductions run
// along the last axis.
//
// Memory model, in Goose terms:
//
//   * The buffer is a growable (`f32[>..]`) declared as the last field of the
//     struct -- the one resizable a struct may hold. There is no heap: the
//     buffer lives on the data stack and dies with its scope.
//   * Every hot operation has a destination-passing form, `*_into(dst, ...)`,
//     that writes into a caller-owned Tensor. The allocating form
//     `add(a, b)` is a thin wrapper: build a destination, call `*_into`.
//   * A growable may only be borrowed through a named variable, so a Tensor
//     passed as `const Tensor&` must be a `let`/`var`, not a temporary.
//
// There are no views yet: a shape change copies. A strided view would sit on
// top of the same `strides` field without changing the kernels.

namespace tensor;

import std;

let MAX_RANK = 4;

struct Tensor {
    shape:   i64[MAX_RANK],
    strides: i64[MAX_RANK],   // in elements, last axis contiguous
    rank:    i64,
    data:    f32[>..],
}

// One failure path for the whole package: a shape bug in an inference engine is
// a programming error, not a recoverable condition, so it stops the program
// with a message that names the operation.
fn fail(what: u8[:]) {
    abort(str("tensor: ", what));
}

// --- construction -----------------------------------------------------------

// A Tensor with no storage. Pass one to any `*_into` function; it is shaped and
// sized on first use and reused afterwards.
fn empty() -> Tensor {
    return Tensor { shape: [0, 0, 0, 0], strides: [0, 0, 0, 0], rank: 0, data: [] };
}

// Sizes and reshapes a destination in place. The buffer is kept when it already
// holds the right number of elements, so a reused destination does not
// reallocate.
fn prepare(dst: Tensor&, dims: const i64[:]) {
    if dims.len < 1 || dims.len > MAX_RANK {
        fail("rank must be between 1 and 4");
    }
    var shape: i64[MAX_RANK] = [0, 0, 0, 0];
    var n:     i64           = 1;
    for i in dims.len {
        if dims[i] < 0 { fail("a dimension cannot be negative"); }
        shape[i] = dims[i];
        n *= dims[i];
    }
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var s:       i64           = 1;
    for i in dims.len {
        let k = dims.len - 1 - i;
        strides[k] = s;
        s *= dims[k];
    }
    if dst.data.len != n { dst.data.resize(n, 0.0); }
    dst.shape = shape;
    dst.strides = strides;
    dst.rank = dims.len;
}

// The one value constructor: every builder is a thin wrapper over this.
fn full(dims: const i64[:], v: f32) -> Tensor {
    var t = empty();
    prepare(t, dims);
    for i in t.data.len { t.data[i] = v; }
    return t;
}

fn zeros(dims: const i64[:]) -> Tensor { return full(dims, 0.0); }

fn ones(dims: const i64[:]) -> Tensor { return full(dims, 1.0); }

fn scalar(v: f32) -> Tensor { return from_slice([1], [v]); }

// Copies `values`; the caller keeps ownership of its slice.
fn from_slice(dims: const i64[:], values: const f32[:]) -> Tensor {
    var t = full(dims, 0.0);
    if values.len != t.data.len {
        fail("from_slice: value count does not match the shape");
    }
    for i in values.len { t.data[i] = values[i]; }
    return t;
}

fn arange(n: i64) -> Tensor {
    if n < 0 { fail("arange: negative length"); }
    var t = zeros([n]);
    for i in n { t.data[i] = i; }
    return t;
}

fn eye(n: i64) -> Tensor {
    if n < 0 { fail("eye: negative size"); }
    var t = zeros([n, n]);
    for i in n { t.data[i * n + i] = 1.0; }
    return t;
}

// --- metadata ---------------------------------------------------------------

fn numel(t: const Tensor&) -> i64 { return t.data.len; }

fn last_dim(t: const Tensor&) -> i64 {
    if t.rank < 1 { fail("last_dim: rank must be at least 1"); }
    return t.shape[t.rank - 1];
}

fn row_count(t: const Tensor&) -> i64 {
    let cols = last_dim(t);
    if cols < 1 { fail("row_count: empty last dimension"); }
    return t.data.len / cols;
}

// --- element access ---------------------------------------------------------

// Bounds checks every axis; the offset comes from the strides.
fn offset_of(t: const Tensor&, idx: const i64[:]) -> i64 {
    if idx.len != t.rank { fail("index rank does not match the tensor rank"); }
    var off: i64 = 0;
    for i in idx.len {
        if idx[i] < 0 || idx[i] >= t.shape[i] { fail("index out of bounds"); }
        off += idx[i] * t.strides[i];
    }
    return off;
}

fn get(t: const Tensor&, idx: const i64[:]) -> f32 {
    return t.data[offset_of(t, idx)];
}

fn set(t: Tensor&, idx: const i64[:], v: f32) {
    t.data[offset_of(t, idx)] = v;
}

fn get1(t: const Tensor&, i: i64) -> f32 {
    var idx: i64[1] = [i];
    return get(t, idx);
}

fn get2(t: const Tensor&, i: i64, j: i64) -> f32 {
    var idx: i64[2] = [i, j];
    return get(t, idx);
}

fn get3(t: const Tensor&, i: i64, j: i64, k: i64) -> f32 {
    var idx: i64[3] = [i, j, k];
    return get(t, idx);
}

fn set1(t: Tensor&, i: i64, v: f32) {
    var idx: i64[1] = [i];
    set(t, idx, v);
}

fn set2(t: Tensor&, i: i64, j: i64, v: f32) {
    var idx: i64[2] = [i, j];
    set(t, idx, v);
}

// --- copies and shape changes ------------------------------------------------

fn clone(t: const Tensor&) -> Tensor {
    var out = empty();
    prepare(out, t.shape[..t.rank]);
    for i in t.data.len { out.data[i] = t.data[i]; }
    return out;
}

fn zeros_like(t: const Tensor&) -> Tensor {
    return full(t.shape[..t.rank], 0.0);
}

fn flatten(t: const Tensor&) -> Tensor {
    return reshape(t, [t.data.len]);
}

// Same elements, new shape. Contiguous data makes this a copy of the buffer.
fn reshape(t: const Tensor&, dims: const i64[:]) -> Tensor {
    var out = empty();
    prepare(out, dims);
    if out.data.len != t.data.len {
        fail("reshape: the new shape changes the element count");
    }
    for i in t.data.len { out.data[i] = t.data[i]; }
    return out;
}

// (r, c) -> (c, r). Rank-2 is the only transpose the engine needs; a general
// permutation can be built from `reshape` later.
fn transpose2(t: const Tensor&) -> Tensor {
    if t.rank != 2 { fail("transpose2: a rank-2 tensor is required"); }
    let r = t.shape[0];
    let c = t.shape[1];
    var out = zeros([c, r]);
    for i in r {
        for j in c {
            out.data[j * r + i] = t.data[i * c + j];
        }
    }
    return out;
}

// --- comparison and printing ------------------------------------------------

// Element-wise closeness, used by the tests and by the engine's parity checks.
fn allclose(a: const Tensor&, b: const Tensor&, eps: f32) -> bool {
    if a.rank != b.rank { return false; }
    for i in a.rank {
        if a.shape[i] != b.shape[i] { return false; }
    }
    if a.data.len != b.data.len { return false; }
    for i in a.data.len {
        if abs(a.data[i] - b.data[i]) > eps { return false; }
    }
    return true;
}

// A compact, one-screen rendering: the shape, then up to 24 values.
fn format_tensor(out: u8[>..]&, t: const Tensor&) {
    format(out, "tensor[");
    for i in t.rank {
        if i > 0 { format(out, "x"); }
        format(out, t.shape[i]);
    }
    format(out, "](");
    var shown: i64 = 0;
    for i in t.data.len {
        if shown >= 24 {
            format(out, ", ...");
            break;
        }
        if shown > 0 { format(out, ", "); }
        format(out, t.data[i]);
        shown += 1;
    }
    format(out, ")");
}

fn to_string(t: const Tensor&) -> u8[>..] {
    var s: u8[>..] = [];
    format_tensor(s, t);
    return s;
}

fn show(t: const Tensor&) {
    var s: u8[>..] = [];
    format_tensor(s, t);
    print(s);
}
