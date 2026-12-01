// gguf/forward.goose -- one token through a Qwen2 checkpoint.
//
// Qwen2 differs from the engine's synthetic model in four ways, all here:
// grouped-query attention (fewer K/V heads than query heads), rotary position
// embeddings instead of a learned position table, biases on Q/K/V, and a
// checkpoint whose matrices live in C. Everything else -- RMSNorm, SwiGLU,
// residual adds, causal attention -- is the same decoder block, so the kernels
// are the tensor layer's and the layout is the engine's.
//
// The pass runs in one local scratch growable; no allocation happens per layer.

namespace gguf;

import std;
import math;
import capi;
import model;

// Rotary embedding of one head, NeoX style: dimension i pairs with i + half.
fn rope_head(xs: f32[:], base: i64, half: i64,
        c: const f32[:], s: const f32[:]) {
    for i in half {
        let x0 = xs[base + i];
        let x1 = xs[base + half + i];
        xs[base + i] = x0 * c[i] - x1 * s[i];
        xs[base + half + i] = x0 * s[i] + x1 * c[i];
    }
}

// One token at `m.pos`, writing `n_vocab` logits. Advances the position and
// appends K/V to the cache, exactly like engine::forward_into.
fn forward_into(m: QwenModel&, token: i64, logits: f32[:]) {
    let cfg = m.cfg;
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;
    let hd = cfg.head_dim;
    let half = hd / 2;
    let kv_dim = cfg.kv_dim;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let group = nh / nkv;
    let pos = m.pos;

    if token < 0 || token >= cfg.n_vocab { fail("token is outside the vocabulary"); }
    if pos < 0 || pos >= m.ctx { fail("the context window is full"); }
    if logits.len != cfg.n_vocab { fail("logits must hold n_vocab values"); }

    var mem = m.mem[..];

    // x ne | h ne | q ne | attn ne | k kv | v kv | g1 nf | g3 nf |
    // cos half | sin half | scores ctx
    var scratch: f32[>..] = [];
    scratch.resize(4 * ne + 2 * kv_dim + 2 * nf + 2 * half + m.ctx, 0.0);
    var off: i64 = 0;
    var x = scratch[off..off + ne];            off += ne;
    var h = scratch[off..off + ne];            off += ne;
    var q = scratch[off..off + ne];            off += ne;
    var attn = scratch[off..off + ne];         off += ne;
    var k = scratch[off..off + kv_dim];        off += kv_dim;
    var v = scratch[off..off + kv_dim];        off += kv_dim;
    var g1 = scratch[off..off + nf];           off += nf;
    var g3 = scratch[off..off + nf];           off += nf;
    var cos_t = scratch[off..off + half];      off += half;
    var sin_t = scratch[off..off + half];      off += half;
    var scores = scratch[off..off + m.ctx];

    // token embedding; there is no learned position table
    aig_gguf_embed(m.tok_emb, ne, token, x);

    // the rotation is the same for every head at this position
    for i in half {
        let a = m.inv_freq[i] * pos;
        cos_t[i] = cos(a);
        sin_t[i] = sin(a);
    }

    let scale: f32 = 1.0 / sqrt(hd as f32);

    for l in cfg.n_layer {
        let lt = m.layers[l];
        let kbase = m.kv_off + l * 2 * m.ctx * kv_dim;
        let vbase = kbase + m.ctx * kv_dim;

        // --- attention ---
        let nb = l * 2 * ne;
        tensor::rms_norm_weighted_rows_into_raw(h, x, mem[nb..nb + ne], ne, cfg.eps);
        aig_gguf_linear(lt.wq, lt.bq, ne, ne, h, q);
        aig_gguf_linear(lt.wk, lt.bk, kv_dim, ne, h, k);
        aig_gguf_linear(lt.wv, lt.bv, kv_dim, ne, h, v);

        for head in nh { rope_head(q, head * hd, half, cos_t, sin_t); }
        for head in nkv { rope_head(k, head * hd, half, cos_t, sin_t); }
        for j in ne { q[j] = q[j] * scale; }

        // Head-major cache: one head's rows are contiguous over positions, so
        // the score pass is a plain matvec instead of one strided dot per
        // cached position.
        for head in nkv {
            for d in hd {
                mem[kbase + head * m.ctx * hd + pos * hd + d] = k[head * hd + d];
                mem[vbase + head * m.ctx * hd + pos * hd + d] = v[head * hd + d];
            }
        }

        for head in nh {
            let kvh = head / group;
            aig_gguf_dots(q[head * hd..head * hd + hd],
                mem[kbase + kvh * m.ctx * hd..
                    kbase + (kvh * m.ctx + pos + 1) * hd],
                pos + 1, scores[0..pos + 1]);
            tensor::softmax_in_place_raw(scores[0..pos + 1]);
            aig_gguf_accum(scores[0..pos + 1],
                mem[vbase + kvh * m.ctx * hd..
                    vbase + (kvh * m.ctx + pos + 1) * hd],
                pos + 1, attn[head * hd..head * hd + hd]);
        }

        aig_gguf_linear(lt.wo, -1, ne, ne, attn, h);
        tensor::add_in_place_raw(x, h);

        // --- SwiGLU feed-forward ---
        let fb = nb + ne;
        tensor::rms_norm_weighted_rows_into_raw(h, x, mem[fb..fb + ne], ne, cfg.eps);
        aig_gguf_linear(lt.w1, -1, nf, ne, h, g1);
        aig_gguf_linear(lt.w3, -1, nf, ne, h, g3);
        tensor::silu_mul_into_raw(g1, g1, g3);
        aig_gguf_linear(lt.w2, -1, ne, nf, g1, h);
        tensor::add_in_place_raw(x, h);
    }

    let ob = 2 * cfg.n_layer * ne;
    tensor::rms_norm_weighted_rows_into_raw(h, x, mem[ob..ob + ne], ne, cfg.eps);
    aig_gguf_linear(m.out_w, -1, cfg.n_vocab, ne, h, logits);
    m.pos = pos + 1;
}
