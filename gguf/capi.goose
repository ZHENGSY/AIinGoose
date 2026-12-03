// gguf/capi.goose -- the C seam of the GGUF layer.
//
// The C part (src/gguf.c) parses a GGUF file, keeps the quantised tensors
// where they are in the mapped bytes, and tokenises with the model's own BPE
// vocabulary. Goose never sees a pointer: a tensor is a small integer handle,
// and the container's metadata and tensor tables are exposed by name.

namespace gguf;

import std;

fn fail(what: u8[:]) {
    abort(str("gguf: ", what));
}

extern fn aig_gguf_open(path: const u8[:]) -> i64;
extern fn aig_gguf_open_raw(path: const u8[:]) -> i64;
extern fn aig_gguf_close() -> i64;
extern fn aig_gguf_linear(h: i64, bh: i64, x: const f32[:], dst: f32[:]) -> i64;
// Projections that share one activation: one submission on the GPU path.
extern fn aig_gguf_linear2(h0: i64, b0: i64, h1: i64, b1: i64, x: const f32[:], d0: f32[:], d1: f32[:]) -> i64;
extern fn aig_gguf_linear3(h0: i64, b0: i64, h1: i64, b1: i64, h2: i64, b2: i64, x: const f32[:], d0: f32[:], d1: f32[:], d2: f32[:]) -> i64;
extern fn aig_gguf_linear_batch(h: i64, bh: i64, x: const f32[:], batch: i64, x_stride: i64, dst: f32[:], dst_stride: i64) -> i64;
extern fn aig_gguf_copy(h: i64, dst: f32[:]) -> i64;
extern fn aig_gguf_embed(h: i64, token: i64, dst: f32[:]) -> i64;
// The f16 K/V cache: an opaque handle per model, head-major [layer][head][pos][dim].
extern fn aig_gguf_kv_new(n_layer: i64, ctx: i64, kv_dim: i64, n_kv: i64) -> i64;
extern fn aig_gguf_kv_reset(kv: i64) -> i64;
extern fn aig_gguf_kv_write(kv: i64, layer: i64, pos: i64, k: const f32[:], v: const f32[:]) -> i64;
extern fn aig_gguf_dots_kv(kv: i64, layer: i64, head: i64, q: const f32[:], rows: i64, dst: f32[:]) -> i64;
extern fn aig_gguf_accum_kv(kv: i64, layer: i64, head: i64, scores: const f32[:], rows: i64, dst: f32[:]) -> i64;
extern fn aig_gguf_tokenize(text: const u8[:], out: i64[:]) -> i64;
extern fn aig_gguf_piece(id: i64, out: u8[:]) -> i64;
extern fn aig_gguf_error(out: u8[:]) -> i64;
extern fn aig_gguf_save_f32(path: const u8[:], data: const f32[:]) -> i64;

// GPU-resident token: one command buffer, workspace handles (float offsets).
extern fn aig_gguf_gpu_available() -> i64;
extern fn aig_gguf_gpu_debug() -> i64;
extern fn aig_gguf_gpu_begin() -> i64;
extern fn aig_gguf_gpu_end() -> i64;
extern fn aig_gguf_gpu_ws(n_floats: i64) -> i64;
extern fn aig_gguf_gpu_write(dst: i64, src: const f32[:]) -> i64;
extern fn aig_gguf_gpu_read(src: i64, dst: f32[:]) -> i64;
extern fn aig_gguf_gpu_kv_new(n_layer: i64, ctx: i64, kv_dim: i64, n_kv: i64) -> i64;
extern fn aig_gguf_gpu_kv_reset(kv: i64) -> i64;
extern fn aig_gguf_gpu_norm(src: i64, w: i64, dst: i64, n: i64, eps: f64) -> i64;
extern fn aig_gguf_gpu_linear(w: i64, b: i64, src: i64, dst: i64) -> i64;
extern fn aig_gguf_gpu_linear_acc(w: i64, src: i64, dst: i64, res: i64) -> i64;
extern fn aig_gguf_gpu_linear2(w0: i64, b0: i64, w1: i64, b1: i64, src: i64, d0: i64, d1: i64) -> i64;
extern fn aig_gguf_gpu_linear3(w0: i64, b0: i64, w1: i64, b1: i64, w2: i64, b2: i64, src: i64, d0: i64, d1: i64, d2: i64) -> i64;
extern fn aig_gguf_gpu_rope(x: i64, heads: i64, hd: i64, cosh: i64, sinh: i64, scale: f64) -> i64;
extern fn aig_gguf_gpu_attn(kv: i64, layer: i64, q: i64, k: i64, v: i64, out: i64, scores: i64, pos: i64, nh: i64, nkv: i64, hd: i64) -> i64;
extern fn aig_gguf_gpu_silu_mul(g: i64, u: i64, n: i64) -> i64;
extern fn aig_gguf_gpu_add(a: i64, b: i64, n: i64) -> i64;
extern fn aig_gguf_gpu_embed(h: i64, token: i64, dst: i64) -> i64;

// The container, generically: every metadata entry and every tensor, by name.
// The Goose side owns the architecture spec; C only reports what the file says.
extern fn aig_gguf_meta_count() -> i64;
extern fn aig_gguf_meta_key(i: i64, out: u8[:]) -> i64;
extern fn aig_gguf_meta_type(i: i64) -> i64;
extern fn aig_gguf_meta_u64(i: i64) -> i64;
extern fn aig_gguf_meta_f64(i: i64) -> f64;
extern fn aig_gguf_meta_str(i: i64, out: u8[:]) -> i64;
extern fn aig_gguf_meta_array_type(i: i64) -> i64;
extern fn aig_gguf_meta_array_len(i: i64) -> i64;
extern fn aig_gguf_meta_find(key: const u8[:]) -> i64;
extern fn aig_gguf_tensor_count() -> i64;
extern fn aig_gguf_tensor_name(i: i64, out: u8[:]) -> i64;
extern fn aig_gguf_tensor_nd(i: i64) -> i64;
extern fn aig_gguf_tensor_dim(i: i64, d: i64) -> i64;
extern fn aig_gguf_tensor_type(i: i64) -> i64;
extern fn aig_gguf_tensor_find(name: const u8[:]) -> i64;

// Write a logits vector raw, for tests that compare against a reference.
fn save_f32(path: const u8[:], data: const f32[:]) -> i64 {
    return aig_gguf_save_f32(path, data);
}

// The last error message, as a string, for a failure report.
fn last_error() -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(512, 0);
    var n = aig_gguf_error(buf[..]);
    if n < 0 { n = 0; }
    buf.resize(n, 0);
    return buf;
}
