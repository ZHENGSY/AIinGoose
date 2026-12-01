// engine/model.goose -- the model value and its one-time setup.
//
// Model owns a single f32 arena that holds every weight and the KV cache. The
// arena is the struct's one resizable and its final field; config, layout and
// position are fixed-size, so a Model can be copied and returned like a value.
//
// `init` fabricates weights from a seed rather than reading a checkpoint. That
// is deliberate for this layer: the engine's job is the forward pass, and a
// deterministic synthetic model makes every step testable without a 100 MB
// download. Weight I/O belongs to the facilities layer.

namespace engine;

import std;
import config;
import layout;

struct Model {
    cfg:    ModelConfig,
    layout: Layout,
    pos:    i64,        // next cache position to write
    arena:  f32[>..],   // all weights followed by the KV cache
}

// Zero-mean Gaussian noise scaled by `sd`, the usual small initialisation for
// a transformer. The caller passes the exact region, so one helper seeds the
// embeddings, every projection and the output head.
fn fill_gaussian(region: f32[:], r: rng&, sd: f32) {
    for i in region.len {
        region[i] = (rand_gaussian(r) as f32) * sd;
    }
}

fn fill_const(region: f32[:], v: f32) {
    for i in region.len { region[i] = v; }
}

// Allocate the arena, fill every weight, and leave the KV cache zeroed.
//
// A seed fixes the whole model: two `init` calls with the same config and seed
// produce bit-identical arenas, which is what the tests rely on.
fn init(cfg: const ModelConfig&, seed: u64) -> Model {
    check(cfg);
    let lay = build_layout(cfg);
    var m = Model { cfg: cfg, layout: lay, pos: 0, arena: [] };
    m.arena.resize(lay.total, 0.0);

    var r = rng { s: seed };
    let ne = cfg.n_embd;
    let nf = cfg.n_ff;

    fill_gaussian(m.arena[lay.token_emb..lay.token_emb + cfg.n_vocab * ne], r, 0.02);
    fill_gaussian(m.arena[lay.pos_emb..lay.pos_emb + cfg.n_ctx * ne], r, 0.02);

    for l in cfg.n_layer {
        let lo = lay.layers[l];
        // Norm scales start at 1: a random scale would distort the signal
        // before any training signal could correct it.
        fill_const(m.arena[lo.attn_norm..lo.attn_norm + ne], 1.0);
        fill_gaussian(m.arena[lo.wq..lo.wq + ne * ne], r, 0.02);
        fill_gaussian(m.arena[lo.wk..lo.wk + ne * ne], r, 0.02);
        fill_gaussian(m.arena[lo.wv..lo.wv + ne * ne], r, 0.02);
        fill_gaussian(m.arena[lo.wo..lo.wo + ne * ne], r, 0.02);
        fill_const(m.arena[lo.ff_norm..lo.ff_norm + ne], 1.0);
        fill_gaussian(m.arena[lo.w1..lo.w1 + nf * ne], r, 0.02);
        fill_gaussian(m.arena[lo.w3..lo.w3 + nf * ne], r, 0.02);
        fill_gaussian(m.arena[lo.w2..lo.w2 + ne * nf], r, 0.02);
        // k_cache and v_cache keep the arena's initial 0.0.
    }

    fill_const(m.arena[lay.out_norm..lay.out_norm + ne], 1.0);
    fill_gaussian(m.arena[lay.lm_head..lay.lm_head + cfg.n_vocab * ne], r, 0.02);
    return m;
}

// Back to an empty context: rewind the position and clear every K/V row.
// Weights are untouched, so the same model can answer a new prompt.
fn reset(m: Model&) {
    m.pos = 0;
    let start = cache_start(m.layout, m.cfg);
    for i in start..m.layout.total { m.arena[i] = 0.0; }
}
