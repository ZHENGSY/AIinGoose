// gguf/capi.goose -- the C seam of the GGUF layer.
//
// The C part (src/gguf.c) parses a GGUF file, keeps the quantised tensors
// where they are in the mapped bytes, and tokenises with the model's own BPE
// vocabulary. Goose never sees a pointer: a tensor is a small integer handle,
// which is what the two lookup functions return.
//
// Roles:
//   global  0 token embedding, 1 final norm, 2 output head, 3 output bias
//   layer   0 attn norm, 1 wq, 2 bq, 3 wk, 4 bk, 5 wv, 6 bv,
//           7 wo, 8 ffn norm, 9 gate, 10 up, 11 down

namespace gguf;

import std;

// Field order is the C struct's; keep the two in step.
struct Config {
    n_vocab:   i64,
    n_embd:    i64,
    n_head:    i64,
    n_head_kv: i64,
    n_layer:   i64,
    n_ff:      i64,
    n_ctx:     i64,
    head_dim:  i64,
    kv_dim:    i64,
    eps:       f32,
    rope_base: f32,
    eos:       i64,
    bos:       i64,
    add_bos:   i64,
}

fn fail(what: u8[:]) {
    abort(str("gguf: ", what));
}

extern fn aig_gguf_open(path: const u8[:]) -> i64;
extern fn aig_gguf_close() -> i64;
extern fn aig_gguf_config(out: Config&) -> i64;
extern fn aig_gguf_global(role: i64) -> i64;
extern fn aig_gguf_layer(layer: i64, role: i64) -> i64;
extern fn aig_gguf_linear(h: i64, bh: i64, x: const f32[:], dst: f32[:]) -> i64;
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
