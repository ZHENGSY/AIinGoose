// engine/layout.goose -- where every weight and the KV cache sit in one arena.
//
// The engine keeps all parameters and the cache in a single f32 growable. A
// struct may hold exactly one resizable, so one arena is what lets Model stay
// a plain value with no pointers and no per-layer allocations. Layout is the
// offset table that turns that flat buffer into named regions.
//
// Weight regions are row-major (out_features, in_features): `matvec_into_raw`
// then computes one output row per weight row, which is how a projection is
// stored in the checkpoint format this engine mirrors.

namespace engine;

import std;
import config;

struct LayerOffsets {
    attn_norm: i64,   // RMSNorm weight before attention (n_embd)
    wq:        i64,   // query projection (n_embd, n_embd)
    wk:        i64,   // key projection   (n_embd, n_embd)
    wv:        i64,   // value projection (n_embd, n_embd)
    wo:        i64,   // output projection (n_embd, n_embd)
    ff_norm:   i64,   // RMSNorm weight before the MLP (n_embd)
    w1:        i64,   // gate projection (n_ff, n_embd)
    w3:        i64,   // up projection   (n_ff, n_embd)
    w2:        i64,   // down projection (n_embd, n_ff)
    k_cache:   i64,   // keys (n_ctx, n_embd)
    v_cache:   i64,   // values (n_ctx, n_embd)
}

struct Layout {
    token_emb: i64,                    // (n_vocab, n_embd)
    pos_emb:   i64,                    // (n_ctx, n_embd)
    layers:    LayerOffsets[MAX_LAYERS],
    out_norm:  i64,                    // final RMSNorm weight (n_embd)
    lm_head:   i64,                    // output head (n_vocab, n_embd)
    total:     i64,
}

fn zero_layer() -> LayerOffsets {
    return LayerOffsets {
        attn_norm: 0, wq: 0, wk: 0, wv: 0, wo: 0, ff_norm: 0,
        w1:        0, w3: 0, w2: 0, k_cache: 0, v_cache: 0,
    };
}

// Walk the arena once, recording start offsets. All parameters come first and
// every K/V region comes last, so `reset` can clear from the first k_cache
// offset to `total` and touch no weight. `cache_start` is that boundary.
fn build_layout(cfg: const ModelConfig&) -> Layout {
    var lay = Layout {
        token_emb: 0, pos_emb: 0, layers: [zero_layer(); MAX_LAYERS],
        out_norm:  0, lm_head: 0, total: 0,
    };
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;
    var off: i64 = 0;

    lay.token_emb = off;
    off += cfg.n_vocab * ne;
    lay.pos_emb = off;
    off += cfg.n_ctx * ne;

    // Parameters, layer by layer.
    for l in cfg.n_layer {
        var lo = zero_layer();
        lo.attn_norm = off;  off += ne;
        lo.wq = off;         off += ne * ne;
        lo.wk = off;         off += ne * ne;
        lo.wv = off;         off += ne * ne;
        lo.wo = off;         off += ne * ne;
        lo.ff_norm = off;    off += ne;
        lo.w1 = off;         off += nf * ne;
        lo.w3 = off;         off += nf * ne;
        lo.w2 = off;         off += ne * nf;
        lay.layers[l] = lo;
    }

    lay.out_norm = off;  off += ne;
    lay.lm_head = off;   off += cfg.n_vocab * ne;

    // The KV cache, all of it at the end.
    for l in cfg.n_layer {
        lay.layers[l].k_cache = off;  off += cfg.n_ctx * ne;
        lay.layers[l].v_cache = off;  off += cfg.n_ctx * ne;
    }

    lay.total = off;
    return lay;
}

// The first KV-cache offset. Everything from here to `total` is cache.
fn cache_start(lay: const Layout&, cfg: const ModelConfig&) -> i64 {
    if cfg.n_layer < 1 { return lay.total; }
    return lay.layers[0].k_cache;
}
