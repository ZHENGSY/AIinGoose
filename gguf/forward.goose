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
    aig_gguf_embed(m.tok_emb, token, x);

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
        aig_gguf_linear(lt.wq, lt.bq, h, q);
        aig_gguf_linear(lt.wk, lt.bk, h, k);
        aig_gguf_linear(lt.wv, lt.bv, h, v);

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

        aig_gguf_linear(lt.wo, -1, attn, h);
        tensor::add_in_place_raw(x, h);

        // --- SwiGLU feed-forward ---
        let fb = nb + ne;
        tensor::rms_norm_weighted_rows_into_raw(h, x, mem[fb..fb + ne], ne, cfg.eps);
        aig_gguf_linear(lt.w1, -1, h, g1);
        aig_gguf_linear(lt.w3, -1, h, g3);
        tensor::silu_mul_into_raw(g1, g1, g3);
        aig_gguf_linear(lt.w2, -1, g1, h);
        tensor::add_in_place_raw(x, h);
    }

    let ob = 2 * cfg.n_layer * ne;
    tensor::rms_norm_weighted_rows_into_raw(h, x, mem[ob..ob + ne], ne, cfg.eps);
    aig_gguf_linear(m.out_w, -1, h, logits);
    m.pos = pos + 1;
}

// `chunk` tokens through the full Qwen2 forward. Same output token as if we
// had called forward_into once per token in order (floating-point grouping
// inside the batch linear differs slightly from the per-token linear, but the
// acceptance window cosine >= 0.9999 covers it).
//
// Linear layers run as one GEMM each instead of N GEMVs; everything else stays
// per-token because the RoPE position and the causal mask differ per row.
fn forward_batch_into(m: QwenModel&, tokens: const i64[:], chunk: i64,
        logits: f32[:]) {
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

    if chunk <= 0 || chunk > m.ctx - pos { fail("batch: bad chunk size"); }
    if logits.len != cfg.n_vocab { fail("batch: logits must hold n_vocab"); }
    if tokens.len != chunk { fail("batch: tokens length mismatch"); }

    var mem = m.mem[..];

    // Batch scratch: every activation is [chunk, dim] row-major, so token t
    // lives at offset t * dim. Layout:
    //   x_b, h_b, q_b, attn_b : chunk * ne   (4 blocks of ne each)
    //   k_b, v_b              : chunk * kv   (2 blocks of kv_dim)
    //   g1_b, g3_b            : chunk * nf   (2 blocks of nf)
    //   out_chunk             : chunk * vocab (one linear's output)
    //   cos_t, sin_t          : half          (per-token recalc)
    //   scores                : ctx           (per-token reuse)
    var scratch: f32[>..] = [];
    let total = chunk * (4 * ne + 2 * kv_dim + 2 * nf + cfg.n_vocab) + 2 * half + m.ctx;
    scratch.resize(total, 0.0);
    var off: i64 = 0;
    var x_b       = scratch[off..off + chunk * ne];           off += chunk * ne;
    var h_b       = scratch[off..off + chunk * ne];           off += chunk * ne;
    var q_b       = scratch[off..off + chunk * ne];           off += chunk * ne;
    var attn_b    = scratch[off..off + chunk * ne];          off += chunk * ne;
    var k_b       = scratch[off..off + chunk * kv_dim];       off += chunk * kv_dim;
    var v_b       = scratch[off..off + chunk * kv_dim];       off += chunk * kv_dim;
    var g1_b      = scratch[off..off + chunk * nf];           off += chunk * nf;
    var g3_b      = scratch[off..off + chunk * nf];           off += chunk * nf;
    var out_chunk = scratch[off..off + chunk * cfg.n_vocab];  off += chunk * cfg.n_vocab;
    var cos_t     = scratch[off..off + half];                 off += half;
    var sin_t     = scratch[off..off + half];                 off += half;
    var scores    = scratch[off..off + m.ctx];

    // token embedding, one call per token (lookup is O(ne), negligible)
    for t in chunk {
        aig_gguf_embed(m.tok_emb, tokens[t],
            x_b[t * ne..t * ne + ne]);
    }

    let scale: f32 = 1.0 / sqrt(hd as f32);

    for l in cfg.n_layer {
        let lt = m.layers[l];
        let kbase = m.kv_off + l * 2 * m.ctx * kv_dim;
        let vbase = kbase + m.ctx * kv_dim;

        // --- attention ---
        let nb = l * 2 * ne;
        tensor::rms_norm_weighted_rows_into_raw(h_b, x_b, mem[nb..nb + ne],
            ne, cfg.eps);

        // all three attention projections in one shot
        aig_gguf_linear_batch(lt.wq, lt.bq, h_b, chunk, ne,
            q_b, ne);
        aig_gguf_linear_batch(lt.wk, lt.bk, h_b, chunk, ne,
            k_b, kv_dim);
        aig_gguf_linear_batch(lt.wv, lt.bv, h_b, chunk, ne,
            v_b, kv_dim);

        // RoPE + scale + KV write + causal attention, per token in order
        for t in chunk {
            let tp = pos + t;

            // rotation for this position
            for i in half {
                let a = m.inv_freq[i] * tp;
                cos_t[i] = cos(a);
                sin_t[i] = sin(a);
            }

            var qt = q_b[t * ne..t * ne + ne];
            var kt = k_b[t * kv_dim..t * kv_dim + kv_dim];

            for head in nh { rope_head(qt, head * hd, half, cos_t, sin_t); }
            for head in nkv { rope_head(kt, head * hd, half, cos_t, sin_t); }
            for j in ne { qt[j] = qt[j] * scale; }

            // append K / V to the head-major cache at position tp
            for head in nkv {
                for d in hd {
                    mem[kbase + head * m.ctx * hd + tp * hd + d] =
                        kt[head * hd + d];
                    mem[vbase + head * m.ctx * hd + tp * hd + d] =
                        v_b[t * kv_dim + head * hd + d];
                }
            }

            // causal attention: token tp sees every cached position including
            // the ones just written by tokens 0..t
            for head in nh {
                let kvh = head / group;
                aig_gguf_dots(qt[head * hd..head * hd + hd],
                    mem[kbase + kvh * m.ctx * hd..
                        kbase + (kvh * m.ctx + tp + 1) * hd],
                    tp + 1, scores[0..tp + 1]);
                tensor::softmax_in_place_raw(scores[0..tp + 1]);
                aig_gguf_accum(scores[0..tp + 1],
                    mem[vbase + kvh * m.ctx * hd..
                        vbase + (kvh * m.ctx + tp + 1) * hd],
                    tp + 1,
                    attn_b[t * ne + head * hd..t * ne + head * hd + hd]);
            }
        }

        // attention output projection over the whole chunk
        aig_gguf_linear_batch(lt.wo, -1, attn_b, chunk, ne, h_b, ne);
        tensor::add_in_place_raw(x_b, h_b);

        // --- SwiGLU feed-forward ---
        let fb = nb + ne;
        tensor::rms_norm_weighted_rows_into_raw(h_b, x_b, mem[fb..fb + ne],
            ne, cfg.eps);
        aig_gguf_linear_batch(lt.w1, -1, h_b, chunk, ne, g1_b, nf);
        aig_gguf_linear_batch(lt.w3, -1, h_b, chunk, ne, g3_b, nf);
        tensor::silu_mul_into_raw(g1_b, g1_b, g3_b);
        aig_gguf_linear_batch(lt.w2, -1, g1_b, chunk, nf, h_b, ne);
        tensor::add_in_place_raw(x_b, h_b);
    }

    let ob = 2 * cfg.n_layer * ne;
    tensor::rms_norm_weighted_rows_into_raw(h_b, x_b, mem[ob..ob + ne],
        ne, cfg.eps);
    // output head writes the full chunk's logits into out_chunk ([chunk, vocab]).
    aig_gguf_linear_batch(m.out_w, -1, h_b, chunk, ne,
        out_chunk[..], cfg.n_vocab);
    // caller wants the last position's logits.
    var last = out_chunk[(chunk - 1) * cfg.n_vocab..chunk * cfg.n_vocab];
    for i in cfg.n_vocab { logits[i] = last[i]; }
    m.pos = pos + chunk;
}
