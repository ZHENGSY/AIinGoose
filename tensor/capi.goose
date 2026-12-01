// tensor/capi.goose -- the C ABI of the kernel layer.
//
// These are `export fn`s: `goose -o prog.c --header prog.h` emits them, and a
// C host calls them after `goose_init`. A slice crosses the ABI as
// `{ float *data; int64_t len; }`, so the caller's NumPy / C array is used in
// place -- there is no copy and no intermediate tensor.
//
// The contract of every function: 0 on success, -1 when a length does not
// match the sizes passed. Nothing here aborts; a host is not crashed by bad
// arguments.

import std;
import kernels;

export fn aig_version() -> i32 {
    return 1;
}

// out (m, n) = a (m, k) @ b (k, n)
export fn aig_matmul_f32(a: const f32[:], b: const f32[:], out: f32[:],
        m: i64, k: i64, n: i64) -> i32 {
    if m < 0 || k < 0 || n < 0 { return -1; }
    if a.len != m * k || b.len != k * n || out.len != m * n { return -1; }
    tensor::matmul_into_raw(out, a, b, m, k, n);
    return 0;
}

// out[i, j] = softmax over each row of x (rows = x.len / cols)
export fn aig_softmax_rows_f32(x: const f32[:], out: f32[:], cols: i64) -> i32 {
    if cols <= 0 || x.len % cols != 0 || out.len != x.len { return -1; }
    tensor::softmax_rows_into_raw(out, x, cols);
    return 0;
}

// out = LayerNorm(x) over each row
export fn aig_layer_norm_rows_f32(x: const f32[:], out: f32[:], cols: i64, eps: f32) -> i32 {
    if cols <= 0 || x.len % cols != 0 || out.len != x.len { return -1; }
    tensor::layer_norm_rows_into_raw(out, x, cols, eps);
    return 0;
}

// out = RMSNorm(x) over each row
export fn aig_rms_norm_rows_f32(x: const f32[:], out: f32[:], cols: i64, eps: f32) -> i32 {
    if cols <= 0 || x.len % cols != 0 || out.len != x.len { return -1; }
    tensor::rms_norm_rows_into_raw(out, x, cols, eps);
    return 0;
}
