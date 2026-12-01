// engine/forward.goose -- one token through the stack, one position at a time.
//
// The architecture is a decoder-only transformer: learned absolute position
// embeddings, RMSNorm, multi-head self attention over a KV cache, and SwiGLU
// feed-forward blocks. Decoding is autoregressive: each call consumes the token
// at `m.pos`, appends its K/V to the cache, and writes the next-token logits.
//
// Memory: the whole pass runs in one local f32 growable carved into named
// slices. Nothing is allocated per layer, and nothing is returned by reference.

namespace engine;

import std;
import math;
import config;
import layout;
import model;

// h = RMSNorm(x) * weight, one row.
fn norm_into(h: f32[:], x: const f32[:], weight: const f32[:], eps: f32) {
    tensor::rms_norm_weighted_rows_into_raw(h, x, weight, x.len, eps);
}

// Run the model for one token and write `n_vocab` logits into `logits`.
//
// The caller owns the logits buffer; reusing one across steps is the intended
// decoding loop. `m.pos` advances by one on return, so the next call sees the
// new position and the cache holds every earlier K/V.
fn forward_into(m: Model&, token: i64, logits: f32[:]) {
    let cfg = m.cfg;
    let lay = m.layout;
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;
    let nc = cfg.n_ctx;
    if token < 0 || token >= cfg.n_vocab { fail("token is outside the vocabulary"); }
    if m.pos < 0 || m.pos >= nc { fail("the context window is full"); }
    if logits.len != cfg.n_vocab { fail("logits must hold n_vocab values"); }

    let pos = m.pos;
    let head_dim = ne / cfg.n_head;
    let scale: f32 = 1.0 / sqrt(head_dim as f32);
    var arena = m.arena[..];

    // One scratch arena, carved once:
    //   x ne | h ne | q ne | attn ne | g1 nf | g3 nf | scores nc
    var scratch: f32[>..] = [];
    scratch.resize(4 * ne + 2 * nf + nc, 0.0);
    var x = scratch[0..ne];
    var h = scratch[ne..2 * ne];
    var q = scratch[2 * ne..3 * ne];
    var attn = scratch[3 * ne..4 * ne];
    var g1 = scratch[4 * ne..4 * ne + nf];
    var g3 = scratch[4 * ne + nf..4 * ne + 2 * nf];
    var scores = scratch[4 * ne + 2 * nf..4 * ne + 2 * nf + nc];

    // x = token_emb[token] + pos_emb[pos]
    let tok = lay.token_emb + token * ne;
    let pe = lay.pos_emb + pos * ne;
    for j in ne { x[j] = arena[tok + j] + arena[pe + j]; }

    for l in cfg.n_layer {
        let lo = lay.layers[l];
        let kbase = lo.k_cache + pos * ne;
        let vbase = lo.v_cache + pos * ne;

        // --- self attention ---
        norm_into(h, x, arena[lo.attn_norm..lo.attn_norm + ne], cfg.eps);
        tensor::matvec_into_raw(q, arena[lo.wq..lo.wq + ne * ne], h, ne);
        tensor::matvec_into_raw(arena[kbase..kbase + ne],
            arena[lo.wk..lo.wk + ne * ne], h, ne);
        tensor::matvec_into_raw(arena[vbase..vbase + ne],
            arena[lo.wv..lo.wv + ne * ne], h, ne);

        for head in cfg.n_head {
            let off = head * head_dim;
            // One score per cached position; this token attends to itself too.
            for t in pos + 1 {
                scores[t] = tensor::dot_strided_raw(q, off, arena,
                    lo.k_cache + t * ne + off, head_dim) * scale;
            }
            tensor::softmax_in_place_raw(scores[0..pos + 1]);
            for j in head_dim { attn[off + j] = 0.0; }
            for t in pos + 1 {
                tensor::axpy_strided_into_raw(attn, off, scores[t], arena,
                    lo.v_cache + t * ne + off, head_dim);
            }
        }
        tensor::matvec_into_raw(h, arena[lo.wo..lo.wo + ne * ne], attn, ne);
        tensor::add_in_place_raw(x, h);

        // --- SwiGLU feed-forward ---
        norm_into(h, x, arena[lo.ff_norm..lo.ff_norm + ne], cfg.eps);
        tensor::matvec_into_raw(g1, arena[lo.w1..lo.w1 + nf * ne], h, nf);
        tensor::matvec_into_raw(g3, arena[lo.w3..lo.w3 + nf * ne], h, nf);
        tensor::silu_mul_into_raw(g1, g1, g3);
        tensor::matvec_into_raw(h, arena[lo.w2..lo.w2 + ne * nf], g1, ne);
        tensor::add_in_place_raw(x, h);
    }

    // --- final norm and output head ---
    norm_into(h, x, arena[lay.out_norm..lay.out_norm + ne], cfg.eps);
    tensor::matvec_into_raw(logits, arena[lay.lm_head..lay.lm_head + cfg.n_vocab * ne],
        h, cfg.n_vocab);

    m.pos = pos + 1;
}

// Allocating convenience wrapper: one call, one (n_vocab) tensor.
fn forward(m: Model&, token: i64) -> tensor::Tensor {
    var out = tensor::empty();
    tensor::prepare(out, [m.cfg.n_vocab]);
    forward_into(m, token, out.data[..]);
    return out;
}
