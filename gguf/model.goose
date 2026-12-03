// gguf/model.goose -- a Qwen2 checkpoint behind the engine.
//
// The weights stay in C, in the quantised form the file was written in: the C
// kernels expand a block only when a row is multiplied. The KV cache is C's
// too, in f16 and referred to by `kv` -- an opaque handle, so the model stays
// an ordinary value. Goose owns only the per-layer RMSNorm scales, in `mem`,
// the one growable this struct may hold.

namespace gguf;

import std;
import math;
import capi;
import meta;
import spec;

// One block's tensors, by role, as name lookup returns them.
struct LayerTensors {
    attn_norm: i64,
    wq:        i64, bq: i64,
    wk:        i64, bk: i64,
    wv:        i64, bv: i64,
    wo:        i64,
    q_norm:    i64, k_norm: i64,
    attn_sub:  i64,  // BitNet: norm over the attention output, before wo
    ff_norm:   i64,
    w1:        i64, w3: i64, w2: i64,
    ffn_sub:   i64,  // BitNet: norm over silu(gate)*up, before down
}

// GPU-resident scratch: every field is a float offset into the C workspace,
// plus the f16 K/V cache handle. `on` is false when the backend is absent.
struct GpuCtx {
    on:     bool,
    kv:     i64,
    x:      i64,
    h:      i64,
    q:      i64,
    attn:   i64,
    k:      i64,
    v:      i64,
    g1:     i64,
    g3:     i64,
    scores: i64,
    cosh:   i64,
    sinh:   i64,
    lg:     i64,
}

fn zero_gpu() -> GpuCtx {
    return GpuCtx {
        on: false, kv: -1,
        x: -1, h: -1, q: -1, attn: -1, k: -1, v: -1,
        g1: -1, g3: -1, scores: -1, cosh: -1, sinh: -1, lg: -1,
    };
}

struct QwenModel {
    cfg:      Spec,
    layers:   LayerTensors[MAX_LAYERS],
    tok_emb:  i64,
    out_norm: i64,
    out_w:    i64,
    ctx:      i64,  // the window this model was opened with
    pos:      i64,  // next cache position
    kv:       i64,  // C-side f16 K/V cache handle
    inv_freq: f32[MAX_HEAD_DIM],
    gpu:      GpuCtx,    // all-GPU token path when the backend is up
    mem:      f32[>..],  // the per-layer norm scales only
}

fn zero_layer() -> LayerTensors {
    return LayerTensors {
        attn_norm: 0, wq: 0, bq: 0, wk: 0, bk: 0, wv: 0, bv: 0, wo: 0,
        q_norm:    0, k_norm: 0,
        attn_sub:  0,
        ff_norm:   0, w1: 0, w3: 0, w2: 0,
        ffn_sub:   0,
    };
}

// Where the sub-norm scales live in `mem`. BitNet normalises the attention
// output and the SwiGLU product, and the latter is not n_embd wide, so they get
// their own regions after the QK-norm weights. Every model reserves them.
fn attn_sub_base(cfg: const Spec) -> i64 {
    return (2 * cfg.n_layer + 1) * cfg.n_embd + 2 * cfg.n_layer * cfg.head_dim;
}

fn ffn_sub_base(cfg: const Spec) -> i64 {
    return attn_sub_base(cfg) + cfg.n_layer * cfg.q_dim;
}

fn mem_size(cfg: const Spec) -> i64 {
    return ffn_sub_base(cfg) + cfg.n_layer * cfg.n_ff;
}

// Open the container alone, for probing. `load` adds the spec and bindings.
fn open(path: const u8[:]) -> i64 {
    return aig_gguf_open(path);
}

// Container and tensor tables only: no vocabulary, no architecture check.
// Use this on a file whose tokenizer or family is not implemented yet.
fn open_raw(path: const u8[:]) -> i64 {
    return aig_gguf_open_raw(path);
}

fn close() -> i64 {
    return aig_gguf_close();
}

// Open a GGUF checkpoint. `ctx` caps the window this engine keeps; 0 or a value
// beyond the model's own training context uses the model's context length.
fn load(path: const u8[:], ctx: i64) -> QwenModel {
    if aig_gguf_open(path) != 0 {
        var msg = last_error();
        fail(msg[..]);
    }

    let cfg = read_spec();

    var m = QwenModel {
        cfg:      cfg,
        layers:   [zero_layer(); MAX_LAYERS],
        tok_emb:  0, out_norm: 0, out_w: 0,
        ctx:      0, pos: 0, kv: -1,
        inv_freq: [0.0; MAX_HEAD_DIM],
        gpu:      zero_gpu(),
        mem:      [],
    };

    m.ctx = ctx;
    if m.ctx <= 0 || m.ctx > cfg.n_ctx { m.ctx = cfg.n_ctx; }

    // The container exposes names; the architecture owns the mapping. A tied
    // output head reuses the token embedding, as Qwen2's does.
    m.tok_emb = tensor_find("token_embd.weight");
    m.out_norm = tensor_find("output_norm.weight");
    m.out_w = tensor_find("output.weight");
    if m.out_w < 0 { m.out_w = m.tok_emb; }
    if m.tok_emb < 0 || m.out_norm < 0 || m.out_w < 0 {
        fail("the embedding or the output head is missing");
    }

    for l in cfg.n_layer {
        var lt = zero_layer();
        lt.attn_norm = tensor_find(str("blk.", l, ".attn_norm.weight")[..]);
        lt.wq = tensor_find(str("blk.", l, ".attn_q.weight")[..]);
        lt.bq = tensor_find(str("blk.", l, ".attn_q.bias")[..]);
        lt.wk = tensor_find(str("blk.", l, ".attn_k.weight")[..]);
        lt.bk = tensor_find(str("blk.", l, ".attn_k.bias")[..]);
        lt.wv = tensor_find(str("blk.", l, ".attn_v.weight")[..]);
        lt.bv = tensor_find(str("blk.", l, ".attn_v.bias")[..]);
        lt.wo = tensor_find(str("blk.", l, ".attn_output.weight")[..]);
        lt.q_norm = tensor_find(str("blk.", l, ".attn_q_norm.weight")[..]);
        lt.k_norm = tensor_find(str("blk.", l, ".attn_k_norm.weight")[..]);
        lt.attn_sub = tensor_find(str("blk.", l, ".attn_sub_norm.weight")[..]);
        lt.ff_norm = tensor_find(str("blk.", l, ".ffn_norm.weight")[..]);
        lt.w1 = tensor_find(str("blk.", l, ".ffn_gate.weight")[..]);
        lt.w3 = tensor_find(str("blk.", l, ".ffn_up.weight")[..]);
        lt.w2 = tensor_find(str("blk.", l, ".ffn_down.weight")[..]);
        lt.ffn_sub = tensor_find(str("blk.", l, ".ffn_sub_norm.weight")[..]);
        if lt.attn_norm < 0 || lt.wq < 0 || lt.wk < 0 || lt.wv < 0 ||
                lt.wo < 0 || lt.ff_norm < 0 || lt.w1 < 0 || lt.w3 < 0 ||
                lt.w2 < 0 {
            fail("a layer tensor is missing");
        }
        m.layers[l] = lt;
    }

    // The KV cache lives in C from here on; f16 halves the bytes the attention
    // pass reads at long context without touching the f32 arithmetic.
    let kv = aig_gguf_kv_new(cfg.n_layer, m.ctx, cfg.kv_dim, cfg.n_head_kv);
    if kv < 0 { fail("cannot allocate the KV cache"); }
    m.kv = kv;

    let ne = cfg.n_embd;
    let hd = cfg.head_dim;
    m.mem.resize(mem_size(cfg), 0.0);

    // Copies of the norm scales: they are read on every token, so keeping them
    // in Goose memory costs 176 KB and saves three C calls per layer.
    for l in cfg.n_layer {
        let base = l * 2 * ne;
        var wa = m.mem[base..base + ne];
        var wf = m.mem[base + ne..base + 2 * ne];
        aig_gguf_copy(m.layers[l].attn_norm, wa);
        aig_gguf_copy(m.layers[l].ff_norm, wf);
    }
    let ob = 2 * cfg.n_layer * ne;
    var wo = m.mem[ob..ob + ne];
    aig_gguf_copy(m.out_norm, wo);

    // QK-norm weights, one head-sized vector each, after the final norm.
    let qb = (2 * cfg.n_layer + 1) * ne;
    for l in cfg.n_layer {
        let base = qb + l * 2 * hd;
        if m.layers[l].q_norm >= 0 {
            var wq = m.mem[base..base + hd];
            var wk = m.mem[base + hd..base + 2 * hd];
            aig_gguf_copy(m.layers[l].q_norm, wq);
            aig_gguf_copy(m.layers[l].k_norm, wk);
        }
    }
    m.cfg.qk_norm = m.layers[0].q_norm >= 0 && m.layers[0].k_norm >= 0;

    // BitNet's two extra norms, copied like the others: one over Q, one over
    // the SwiGLU product.
    let asb = attn_sub_base(cfg);
    let fsb = ffn_sub_base(cfg);
    for l in cfg.n_layer {
        if m.layers[l].attn_sub >= 0 {
            var w = m.mem[asb + l * cfg.q_dim..asb + (l + 1) * cfg.q_dim];
            aig_gguf_copy(m.layers[l].attn_sub, w);
        }
        if m.layers[l].ffn_sub >= 0 {
            var w = m.mem[fsb + l * cfg.n_ff..fsb + (l + 1) * cfg.n_ff];
            aig_gguf_copy(m.layers[l].ffn_sub, w);
        }
    }

    // RoPE frequencies, computed once.
    let half = cfg.head_dim / 2;
    for i in half {
        let e = (2.0 * (i as f32)) / cfg.head_dim;
        m.inv_freq[i] = 1.0 / pow(cfg.rope_base, e);
    }
    gpu_setup(m);
    return m;
}

// Reserve the GPU workspace when the backend is on. All handles come from the
// same buffer, and the f16 K/V cache lives there too, so a token is one
// command buffer with no copies back to the CPU.
fn gpu_setup(m: QwenModel&) {
    if aig_gguf_gpu_available() == 0 { return; }
    if m.cfg.qk_norm { return; }   // Qwen3's per-head norms have no GPU kernel

    let cfg = m.cfg;
    let half = cfg.head_dim / 2;
    var g = zero_gpu();
    g.x      = aig_gguf_gpu_ws(cfg.n_embd);
    g.h      = aig_gguf_gpu_ws(cfg.n_embd);
    g.q      = aig_gguf_gpu_ws(cfg.q_dim);
    g.attn   = aig_gguf_gpu_ws(cfg.q_dim);
    g.k      = aig_gguf_gpu_ws(cfg.kv_dim);
    g.v      = aig_gguf_gpu_ws(cfg.kv_dim);
    g.g1     = aig_gguf_gpu_ws(cfg.n_ff);
    g.g3     = aig_gguf_gpu_ws(cfg.n_ff);
    g.scores = aig_gguf_gpu_ws(cfg.n_head * m.ctx);
    g.cosh   = aig_gguf_gpu_ws(half);
    g.sinh   = aig_gguf_gpu_ws(half);
    g.lg     = aig_gguf_gpu_ws(cfg.n_vocab);
    let kv = aig_gguf_gpu_kv_new(cfg.n_layer, m.ctx, cfg.kv_dim, cfg.n_head_kv);
    if g.x < 0 || g.h < 0 || g.q < 0 || g.attn < 0 || g.k < 0 || g.v < 0 ||
            g.g1 < 0 || g.g3 < 0 || g.scores < 0 || g.cosh < 0 ||
            g.sinh < 0 || g.lg < 0 || kv < 0 {
        return;
    }
    g.kv = kv;
    g.on = true;
    m.gpu = g;
}

// Back to an empty context. The weights and the norm copies stay.
fn reset(m: QwenModel&) {
    m.pos = 0;
    if m.gpu.on { aig_gguf_gpu_kv_reset(m.gpu.kv); }
    if aig_gguf_kv_reset(m.kv) != 0 { fail("cannot reset the KV cache"); }
}
