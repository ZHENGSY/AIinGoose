// tests/engine_test.goose -- the engine package's unit tests.
//
//   goose run tests/engine_test.goose
//
// Every check prints `ok` or `FAIL`; the process exits non-zero if any failed.
//
// The model is tiny (vocabulary 16, width 8, 2 layers, 8 positions) so a full
// pass is instant and every dimension is visible in a failure.

import std;
import math;
import tensor from "../tensor";
import engine from "../engine";

var passed: i64 = 0;
var failed: i64 = 0;

fn check(name: u8[:], ok: bool) {
    if ok {
        passed += 1;
        print("ok   ", name);
    } else {
        failed += 1;
        print("FAIL ", name);
    }
}

fn tiny() -> engine::ModelConfig {
    return engine::ModelConfig {
        n_vocab: 16, n_embd: 8, n_head: 2, n_layer: 2, n_ff: 16, n_ctx: 8,
        eps:     0.00001,
    };
}

fn same_arena(a: const engine::Model&, b: const engine::Model&) -> bool {
    if a.arena.len != b.arena.len { return false; }
    for i in a.arena.len {
        if a.arena[i] != b.arena[i] { return false; }
    }
    return true;
}

fn all_finite(xs: const f32[:]) -> bool {
    for i in xs.len {
        if !is_finite(xs[i]) { return false; }
    }
    return true;
}

fn main() {
    let cfg = tiny();

    // --- config validation ---------------------------------------------------
    check("tiny config is valid", engine::valid(cfg));

    var bad_head = cfg;
    bad_head.n_embd = 7;   // 7 does not divide by 2 heads
    check("reject indivisible heads", !engine::valid(bad_head));

    var bad_layers = cfg;
    bad_layers.n_layer = engine::MAX_LAYERS + 1;
    check("reject too many layers", !engine::valid(bad_layers));

    var bad_vocab = cfg;
    bad_vocab.n_vocab = 0;
    check("reject empty vocabulary", !engine::valid(bad_vocab));

    var bad_eps = cfg;
    bad_eps.eps = 0.0;
    check("reject zero eps", !engine::valid(bad_eps));

    // --- layout --------------------------------------------------------------
    let lay = engine::build_layout(cfg);
    // 128 token_emb + 64 pos_emb + 2 * 784 per layer + 8 out_norm + 128 head
    check("layout total", lay.total == 1896);
    check("cache starts before total", engine::cache_start(lay, cfg) < lay.total);
    check("cache is the last n_layer * 2 * n_ctx * n_embd",
        lay.total - engine::cache_start(lay, cfg) == 2 * cfg.n_layer * cfg.n_ctx * cfg.n_embd);
    check("layer zero is after the embeddings",
        lay.layers[0].attn_norm == 128 + 64);
    check("layer one follows layer zero", lay.layers[1].attn_norm > lay.layers[0].w2);

    // --- deterministic initialisation ---------------------------------------
    var m1 = engine::init(cfg, 2026);
    var m2 = engine::init(cfg, 2026);
    var m3 = engine::init(cfg, 2027);
    check("arena holds every region", m1.arena.len == lay.total);
    check("same seed, same weights", same_arena(m1, m2));
    check("different seed, different weights", !same_arena(m1, m3));
    check("initial position is zero", m1.pos == 0);

    // --- forward -------------------------------------------------------------
    var logits = tensor::zeros([cfg.n_vocab]);
    engine::forward_into(m1, 3, logits.data[..]);
    check("forward writes n_vocab logits", logits.data.len == cfg.n_vocab);
    check("logits are finite", all_finite(logits.data[..]));
    check("forward advances the position", m1.pos == 1);

    let first = tensor::clone(logits);
    engine::forward_into(m1, 5, logits.data[..]);
    var changed = false;
    for i in cfg.n_vocab {
        if abs(tensor::get1(logits, i) - tensor::get1(first, i)) > 0.0000001 {
            changed = true;
        }
    }
    check("a second token changes the logits", changed);
    check("position counts tokens", m1.pos == 2);

    // The allocating wrapper mirrors forward_into.
    var m4 = engine::init(cfg, 2026);
    let wrapped = engine::forward(m4, 3);
    check("forward returns a (n_vocab) tensor",
        wrapped.rank == 1 && wrapped.shape[0] == cfg.n_vocab);
    check("wrapped forward matches the slice form",
        tensor::get1(wrapped, 0) == tensor::get1(first, 0));

    // --- sampling ------------------------------------------------------------
    let greedy = engine::greedy(logits.data[..]);
    check("greedy is the argmax", greedy == tensor::argmax_all(logits));

    var r0 = rng { s: 11 };
    check("temperature 0 is greedy",
        engine::sample(logits.data[..], 0.0, 40, r0) == greedy);

    var r1 = rng { s: 11 };
    check("top_k 1 is greedy",
        engine::sample(logits.data[..], 0.8, 1, r1) == greedy);

    var ra = rng { s: 77 };
    var rb = rng { s: 77 };
    let a = engine::sample(logits.data[..], 0.9, 4, ra);
    let b = engine::sample(logits.data[..], 0.9, 4, rb);
    check("same rng, same token", a == b);
    check("sample is inside the vocabulary", a >= 0 && a < cfg.n_vocab);

    var rc = rng { s: 5 };
    var in_range = true;
    for _ in 64 {
        let t = engine::sample(logits.data[..], 1.5, 8, rc);
        if t < 0 || t >= cfg.n_vocab { in_range = false; }
    }
    check("repeated sampling stays in range", in_range);

    // --- reset ---------------------------------------------------------------
    engine::reset(m1);
    check("reset rewinds the position", m1.pos == 0);
    var cache_zero = true;
    for i in engine::cache_start(m1.layout, cfg)..m1.layout.total {
        if m1.arena[i] != 0.0 { cache_zero = false; }
    }
    check("reset clears the KV cache", cache_zero);
    check("reset keeps the weights", same_arena(m1, m2));

    // --- context window ------------------------------------------------------
    var m5 = engine::init(cfg, 1);
    var lg = tensor::zeros([cfg.n_vocab]);
    for _ in cfg.n_ctx {
        engine::forward_into(m5, 1, lg.data[..]);
    }
    check("a full window ends at n_ctx", m5.pos == cfg.n_ctx);

    // --- the decoding loop the README documents ------------------------------
    var m6 = engine::init(cfg, 9);
    var gen_logits = tensor::zeros([cfg.n_vocab]);
    var gen_rng = rng { s: 42 };
    var next:  i64 = 1;
    var steps: i64 = 0;
    while m6.pos < cfg.n_ctx {
        engine::forward_into(m6, next, gen_logits.data[..]);
        next = engine::sample(gen_logits.data[..], 0.8, 4, gen_rng);
        if next < 0 || next >= cfg.n_vocab { steps = -1; }
        steps += 1;
    }
    check("decoding loop fills the window", steps == cfg.n_ctx);

    print(passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
