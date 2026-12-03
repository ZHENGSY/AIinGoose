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
import spec;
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

// Qwen3 normalises each head of Q and K over its own width, before RoPE.
fn qk_norm_heads(x: f32[:], heads: i64, hd: i64, weight: const f32[:],
        tmp: f32[:], eps: f32) {
    for head in heads {
        let base = head * hd;
        tensor::rms_norm_weighted_rows_into_raw(tmp, x[base..base + hd],
            weight, hd, eps);
        for j in hd { x[base + j] = tmp[j]; }
    }
}

// One token at `m.pos`, writing `n_vocab` logits. Advances the position and
// appends K/V to the cache, exactly like engine::forward_into.
fn forward_into(m: QwenModel&, token: i64, logits: f32[:]) {
    if m.gpu.on {
        forward_gpu_into(m, token, logits);
        return;
    }
    let cfg = m.cfg;
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;
    let hd = cfg.head_dim;
    let half = hd / 2;
    let qd = cfg.q_dim;
    let kv_dim = cfg.kv_dim;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let group = nh / nkv;
    let pos = m.pos;

    if token < 0 || token >= cfg.n_vocab { fail("token is outside the vocabulary"); }
    if pos < 0 || pos >= m.ctx { fail("the context window is full"); }
    if logits.len != cfg.n_vocab { fail("logits must hold n_vocab values"); }

    var mem = m.mem[..];

    // x ne | h ne | q qd | attn qd | k kv | v kv | g1 nf | g3 nf |
    // norm hd | cos half | sin half | scores ctx
    var scratch: f32[>..] = [];
    scratch.resize(2 * ne + 2 * qd + 2 * kv_dim + 2 * nf + hd + 2 * half +
        m.ctx, 0.0);
    var off: i64 = 0;
    var x = scratch[off..off + ne];            off += ne;
    var h = scratch[off..off + ne];            off += ne;
    var q = scratch[off..off + qd];            off += qd;
    var attn = scratch[off..off + qd];         off += qd;
    var k = scratch[off..off + kv_dim];        off += kv_dim;
    var v = scratch[off..off + kv_dim];        off += kv_dim;
    var g1 = scratch[off..off + nf];           off += nf;
    var g3 = scratch[off..off + nf];           off += nf;
    var norm1 = scratch[off..off + hd];        off += hd;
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

        // --- attention ---
        let nb = l * 2 * ne;
        tensor::rms_norm_weighted_rows_into_raw(h, x, mem[nb..nb + ne], ne, cfg.eps);
        if aig_gguf_gpu_debug() != 0 && l == 0 {
            print("cpu h0=", h[0], " h1=", h[1]);
        }
        aig_gguf_linear3(lt.wq, lt.bq, lt.wk, lt.bk, lt.wv, lt.bv, h, q, k, v);

        if cfg.qk_norm {
            let qb = (2 * cfg.n_layer + 1) * ne + l * 2 * hd;
            qk_norm_heads(q, nh, hd, mem[qb..qb + hd], norm1, cfg.eps);
            qk_norm_heads(k, nkv, hd, mem[qb + hd..qb + 2 * hd], norm1, cfg.eps);
        }

        for head in nh { rope_head(q, head * hd, half, cos_t, sin_t); }
        for head in nkv { rope_head(k, head * hd, half, cos_t, sin_t); }
        for j in qd { q[j] = q[j] * scale; }
        if aig_gguf_gpu_debug() != 0 && l == 0 {
            print("cpu q0=", q[0], " q1=", q[1]);
            print("cpu k0=", k[0], " k1=", k[1]);
            print("cpu v0=", v[0], " v1=", v[1]);
        }

        // Head-major cache in C, f16: one head's rows are contiguous over
        // positions, so the score pass is a plain matvec.
        aig_gguf_kv_write(m.kv, l, pos, k, v);

        for head in nh {
            let kvh = head / group;
            aig_gguf_dots_kv(m.kv, l, kvh, q[head * hd..head * hd + hd],
                pos + 1, scores[0..pos + 1]);
            tensor::softmax_in_place_raw(scores[0..pos + 1]);
            aig_gguf_accum_kv(m.kv, l, kvh, scores[0..pos + 1],
                pos + 1, attn[head * hd..head * hd + hd]);
        }

        if aig_gguf_gpu_debug() != 0 && l == 0 {
            print("cpu a0=", attn[0], " a1=", attn[1]);
        }

        // BitNet normalises the attention output before wo (n_embd wide).
        if cfg.arch == Arch.Bitnet {
            let ab = attn_sub_base(cfg) + l * qd;
            var ss: f32 = 0.0;
            for i in qd { ss += attn[i] * attn[i]; }
            let inv = 1.0 / sqrt(ss / qd + cfg.eps);
            for i in qd { attn[i] = attn[i] * inv * mem[ab + i]; }
        }

        aig_gguf_linear(lt.wo, -1, attn, h);
        tensor::add_in_place_raw(x, h);

        // --- SwiGLU feed-forward ---
        let fb = nb + ne;
        tensor::rms_norm_weighted_rows_into_raw(h, x, mem[fb..fb + ne], ne, cfg.eps);
        aig_gguf_linear2(lt.w1, -1, lt.w3, -1, h, g1, g3);
        tensor::silu_mul_into_raw(g1, g1, g3);

        // BitNet: one more RMSNorm over the SwiGLU product, before the down
        // projection. g1 is exactly n_ff wide, so this is in place.
        if cfg.arch == Arch.Bitnet {
            let fb2 = ffn_sub_base(cfg) + l * nf;
            var ss: f32 = 0.0;
            for i in nf { ss += g1[i] * g1[i]; }
            let inv = 1.0 / sqrt(ss / nf + cfg.eps);
            for i in nf { g1[i] = g1[i] * inv * mem[fb2 + i]; }
        }

        aig_gguf_linear(lt.w2, -1, g1, h);
        tensor::add_in_place_raw(x, h);

        if aig_gguf_gpu_debug() != 0 {
            var s: f32 = 0.0;
            for i in ne { s += x[i]; }
            print("cpu L", l, " sum=", s, " x0=", x[0], " x1=", x[1]);
        }
    }

    let ob = 2 * cfg.n_layer * ne;
    tensor::rms_norm_weighted_rows_into_raw(h, x, mem[ob..ob + ne], ne, cfg.eps);
    aig_gguf_linear(m.out_w, -1, h, logits);
    m.pos = pos + 1;
}

// One token with the whole decoder on the GPU. Same arithmetic as
// forward_into, but every step is encoded into a single command buffer and
// waited on once: the round trip, not the dots, dominates a per-projection
// submission. Activations live in the C workspace as float slices; only these
// ops touch them, so nothing is copied back until the logits.
fn forward_gpu_into(m: QwenModel&, token: i64, logits: f32[:]) {
    let cfg = m.cfg;
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;
    let hd = cfg.head_dim;
    let half = hd / 2;
    let qd = cfg.q_dim;
    let kv_dim = cfg.kv_dim;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let pos = m.pos;
    let g = m.gpu;

    if token < 0 || token >= cfg.n_vocab { fail("token is outside the vocabulary"); }
    if pos < 0 || pos >= m.ctx { fail("the context window is full"); }
    if logits.len != cfg.n_vocab { fail("logits must hold n_vocab values"); }

    // The rotation for this position; the GPU reads it from the workspace.
    var rot: f32[>..] = [];
    rot.resize(2 * half, 0.0);
    let cos_t = rot[0..half];
    let sin_t = rot[half..2 * half];
    for i in half {
        let a = m.inv_freq[i] * pos;
        cos_t[i] = cos(a);
        sin_t[i] = sin(a);
    }
    aig_gguf_gpu_write(g.cosh, cos_t);
    aig_gguf_gpu_write(g.sinh, sin_t);

    let dbg = aig_gguf_gpu_debug();
    var dbgx: f32[>..] = [];
    if dbg != 0 { dbgx.resize(ne + qd, 0.0); }

    if aig_gguf_gpu_begin() == 0 { fail("cannot open the GPU command buffer"); }
    aig_gguf_gpu_embed(m.tok_emb, token, g.x);

    let scale: f32 = 1.0 / sqrt(hd as f32);

    for l in cfg.n_layer {
        let lt = m.layers[l];

        aig_gguf_gpu_norm(g.x, lt.attn_norm, g.h, ne, cfg.eps);
        if dbg != 0 && l == 0 {
            aig_gguf_gpu_end();
            aig_gguf_gpu_read(g.h, dbgx[0..ne]);
            print("gpu h0=", dbgx[0], " h1=", dbgx[1]);
            aig_gguf_gpu_begin();
        }
        aig_gguf_gpu_linear3(lt.wq, lt.bq, lt.wk, lt.bk, lt.wv, lt.bv,
            g.h, g.q, g.k, g.v);
        aig_gguf_gpu_rope(g.q, nh, hd, g.cosh, g.sinh, scale);
        aig_gguf_gpu_rope(g.k, nkv, hd, g.cosh, g.sinh, 1.0);
        if dbg != 0 && l == 0 {
            aig_gguf_gpu_end();
            aig_gguf_gpu_read(g.q, dbgx[0..qd]);
            print("gpu q0=", dbgx[0], " q1=", dbgx[1]);
            aig_gguf_gpu_read(g.k, dbgx[0..kv_dim]);
            print("gpu k0=", dbgx[0], " k1=", dbgx[1]);
            aig_gguf_gpu_read(g.v, dbgx[0..kv_dim]);
            print("gpu v0=", dbgx[0], " v1=", dbgx[1]);
            aig_gguf_gpu_begin();
        }

        aig_gguf_gpu_attn(g.kv, l, g.q, g.k, g.v, g.attn, g.scores, pos,
            nh, nkv, hd);
        if dbg != 0 && l == 0 {
            aig_gguf_gpu_end();
            aig_gguf_gpu_read(g.attn, dbgx[0..qd]);
            print("gpu a0=", dbgx[0], " a1=", dbgx[1]);
            aig_gguf_gpu_begin();
        }

        if cfg.arch == Arch.Bitnet {
            aig_gguf_gpu_norm(g.attn, lt.attn_sub, g.attn, qd, cfg.eps);
        }

        aig_gguf_gpu_linear(lt.wo, -1, g.attn, g.h);
        aig_gguf_gpu_add(g.x, g.h, ne);

        aig_gguf_gpu_norm(g.x, lt.ff_norm, g.h, ne, cfg.eps);
        aig_gguf_gpu_linear2(lt.w1, -1, lt.w3, -1, g.h, g.g1, g.g3);
        aig_gguf_gpu_silu_mul(g.g1, g.g3, nf);

        if cfg.arch == Arch.Bitnet {
            aig_gguf_gpu_norm(g.g1, lt.ffn_sub, g.g1, nf, cfg.eps);
        }

        aig_gguf_gpu_linear(lt.w2, -1, g.g1, g.h);
        aig_gguf_gpu_add(g.x, g.h, ne);

        if dbg != 0 {
            aig_gguf_gpu_end();
            aig_gguf_gpu_read(g.x, dbgx[0..ne]);
            var s: f32 = 0.0;
            for i in ne { s += dbgx[i]; }
            print("gpu L", l, " sum=", s, " x0=", dbgx[0], " x1=", dbgx[1]);
            aig_gguf_gpu_begin();
        }
    }

    aig_gguf_gpu_norm(g.x, m.out_norm, g.h, ne, cfg.eps);
    aig_gguf_gpu_linear(m.out_w, -1, g.h, g.lg);

    if aig_gguf_gpu_end() == 0 { fail("the GPU pass failed"); }
    aig_gguf_gpu_read(g.lg, logits);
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
    let qd = cfg.q_dim;
    let kv_dim = cfg.kv_dim;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let group = nh / nkv;
    let pos = m.pos;

    if chunk <= 0 || chunk > m.ctx - pos { fail("batch: bad chunk size"); }
    if logits.len != cfg.n_vocab { fail("batch: logits must hold n_vocab"); }
    if tokens.len != chunk { fail("batch: tokens length mismatch"); }

    // BitNet's two extra norms are not folded into the batch path yet; running
    // the tokens through the per-token forward gives the same result.
    if cfg.arch == Arch.Bitnet {
        for t in chunk { forward_into(m, tokens[t], logits); }
        return;
    }

    var mem = m.mem[..];

    // Batch scratch: every activation is [chunk, dim] row-major, so token t
    // lives at offset t * dim. Layout:
    //   x_b, h_b              : chunk * ne   (2 blocks of ne each)
    //   q_b, attn_b           : chunk * qd   (2 blocks of qd each)
    //   k_b, v_b              : chunk * kv   (2 blocks of kv_dim)
    //   g1_b, g3_b            : chunk * nf   (2 blocks of nf)
    //   out_chunk             : chunk * vocab (one linear's output)
    //   norm1                 : hd            (per-head scratch)
    //   cos_t, sin_t          : half          (per-token recalc)
    //   scores                : ctx           (per-token reuse)
    var scratch: f32[>..] = [];
    let total = chunk * (2 * ne + 2 * qd + 2 * kv_dim + 2 * nf + cfg.n_vocab) +
        hd + 2 * half + m.ctx;
    scratch.resize(total, 0.0);
    var off: i64 = 0;
    var x_b       = scratch[off..off + chunk * ne];           off += chunk * ne;
    var h_b       = scratch[off..off + chunk * ne];           off += chunk * ne;
    var q_b       = scratch[off..off + chunk * qd];           off += chunk * qd;
    var attn_b    = scratch[off..off + chunk * qd];           off += chunk * qd;
    var k_b       = scratch[off..off + chunk * kv_dim];       off += chunk * kv_dim;
    var v_b       = scratch[off..off + chunk * kv_dim];       off += chunk * kv_dim;
    var g1_b      = scratch[off..off + chunk * nf];           off += chunk * nf;
    var g3_b      = scratch[off..off + chunk * nf];           off += chunk * nf;
    var out_chunk = scratch[off..off + chunk * cfg.n_vocab];  off += chunk * cfg.n_vocab;
    var norm1     = scratch[off..off + hd];                   off += hd;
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

        // --- attention ---
        let nb = l * 2 * ne;
        tensor::rms_norm_weighted_rows_into_raw(h_b, x_b, mem[nb..nb + ne],
            ne, cfg.eps);

        // all three attention projections in one shot
        aig_gguf_linear_batch(lt.wq, lt.bq, h_b, chunk, ne,
            q_b, qd);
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

            var qt = q_b[t * qd..t * qd + qd];
            var kt = k_b[t * kv_dim..t * kv_dim + kv_dim];

            if cfg.qk_norm {
                let qb = (2 * cfg.n_layer + 1) * ne + l * 2 * hd;
                qk_norm_heads(qt, nh, hd, mem[qb..qb + hd], norm1, cfg.eps);
                qk_norm_heads(kt, nkv, hd, mem[qb + hd..qb + 2 * hd], norm1, cfg.eps);
            }

            for head in nh { rope_head(qt, head * hd, half, cos_t, sin_t); }
            for head in nkv { rope_head(kt, head * hd, half, cos_t, sin_t); }
            for j in qd { qt[j] = qt[j] * scale; }

            // append K / V to the f16 head-major cache at position tp
            aig_gguf_kv_write(m.kv, l, tp, kt,
                v_b[t * kv_dim..t * kv_dim + kv_dim]);

            // causal attention: token tp sees every cached position including
            // the ones just written by tokens 0..t
            for head in nh {
                let kvh = head / group;
                aig_gguf_dots_kv(m.kv, l, kvh,
                    qt[head * hd..head * hd + hd],
                    tp + 1, scores[0..tp + 1]);
                tensor::softmax_in_place_raw(scores[0..tp + 1]);
                aig_gguf_accum_kv(m.kv, l, kvh, scores[0..tp + 1],
                    tp + 1,
                    attn_b[t * qd + head * hd..t * qd + head * hd + hd]);
            }
        }

        // attention output projection over the whole chunk
        aig_gguf_linear_batch(lt.wo, -1, attn_b, chunk, qd, h_b, ne);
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
