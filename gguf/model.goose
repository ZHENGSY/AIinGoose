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

let MAX_LAYERS = 64;
let MAX_HEAD_DIM = 128;   // half of the widest head this engine handles

// One block's tensors, by role, as capi's lookup returns them.
struct LayerTensors {
    attn_norm: i64,
    wq:        i64, bq: i64,
    wk:        i64, bk: i64,
    wv:        i64, bv: i64,
    wo:        i64,
    ff_norm:   i64,
    w1:        i64, w3: i64, w2: i64,
}

struct QwenModel {
    cfg:      Config,
    layers:   LayerTensors[MAX_LAYERS],
    tok_emb:  i64,
    out_norm: i64,
    out_w:    i64,
    ctx:      i64,  // the window this model was opened with
    pos:      i64,  // next cache position
    kv:       i64,  // C-side f16 K/V cache handle
    inv_freq: f32[MAX_HEAD_DIM],
    mem:      f32[>..],  // the per-layer norm scales only
}

fn zero_layer() -> LayerTensors {
    return LayerTensors {
        attn_norm: 0, wq: 0, bq: 0, wk: 0, bk: 0, wv: 0, bv: 0, wo: 0,
        ff_norm:   0, w1: 0, w3: 0, w2: 0,
    };
}

// Open a GGUF checkpoint. `ctx` caps the window this engine keeps; 0 or a value
// beyond the model's own training context uses the model's context length.
fn load(path: const u8[:], ctx: i64) -> QwenModel {
    if aig_gguf_open(path) != 0 {
        var msg = last_error();
        fail(msg[..]);
    }

    var cfg = Config {
        n_vocab: 0, n_embd: 0, n_head: 0, n_head_kv: 0, n_layer: 0, n_ff: 0,
        n_ctx:   0, head_dim: 0, kv_dim: 0, eps: 0.0, rope_base: 0.0,
        eos:     -1, bos: -1, add_bos: 0,
    };
    if aig_gguf_config(cfg) != 0 { fail("no configuration in the file"); }
    if cfg.n_layer < 1 || cfg.n_layer > MAX_LAYERS {
        fail("the model has more layers than this engine holds");
    }
    if cfg.head_dim < 2 || cfg.head_dim / 2 > MAX_HEAD_DIM {
        fail("the model's head size is out of range");
    }

    var m = QwenModel {
        cfg:      cfg,
        layers:   [zero_layer(); MAX_LAYERS],
        tok_emb:  0, out_norm: 0, out_w: 0,
        ctx:      0, pos: 0, kv: -1,
        inv_freq: [0.0; MAX_HEAD_DIM],
        mem:      [],
    };

    m.ctx = ctx;
    if m.ctx <= 0 || m.ctx > cfg.n_ctx { m.ctx = cfg.n_ctx; }

    m.tok_emb = aig_gguf_global(0);
    m.out_norm = aig_gguf_global(1);
    m.out_w = aig_gguf_global(2);
    if m.tok_emb < 0 || m.out_norm < 0 || m.out_w < 0 {
        fail("the embedding or the output head is missing");
    }

    for l in cfg.n_layer {
        var lt = zero_layer();
        lt.attn_norm = aig_gguf_layer(l, 0);
        lt.wq = aig_gguf_layer(l, 1);
        lt.bq = aig_gguf_layer(l, 2);
        lt.wk = aig_gguf_layer(l, 3);
        lt.bk = aig_gguf_layer(l, 4);
        lt.wv = aig_gguf_layer(l, 5);
        lt.bv = aig_gguf_layer(l, 6);
        lt.wo = aig_gguf_layer(l, 7);
        lt.ff_norm = aig_gguf_layer(l, 8);
        lt.w1 = aig_gguf_layer(l, 9);
        lt.w3 = aig_gguf_layer(l, 10);
        lt.w2 = aig_gguf_layer(l, 11);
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
    m.mem.resize((2 * cfg.n_layer + 1) * ne, 0.0);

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

    // RoPE frequencies, computed once.
    let half = cfg.head_dim / 2;
    for i in half {
        let e = (2.0 * (i as f32)) / cfg.head_dim;
        m.inv_freq[i] = 1.0 / pow(cfg.rope_base, e);
    }
    return m;
}

// Back to an empty context. The weights and the norm copies stay.
fn reset(m: QwenModel&) {
    m.pos = 0;
    if aig_gguf_kv_reset(m.kv) != 0 { fail("cannot reset the KV cache"); }
}
