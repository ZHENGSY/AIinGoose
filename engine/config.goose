// engine/config.goose -- the dimensions a forward pass is shaped by.
//
// A config is fixed-size data (no growables), so it sits inline in Model and
// copies freely. `check` is the single place a bad shape is rejected: a wrong
// n_embd/n_head ratio or an oversized layer count is a configuration error,
// not something the forward pass can recover from at run time.

namespace engine;

import std;

// `Layout` holds one fixed entry per layer, so the layer count needs a
// compile-time ceiling. 64 covers the models this engine targets and keeps
// Layout a flat, copyable value with no pointer indirection.
let MAX_LAYERS = 64;

struct ModelConfig {
    n_vocab: i64,   // vocabulary size (rows of the embedding and output head)
    n_embd:  i64,   // hidden width
    n_head:  i64,   // attention heads; n_embd must divide by it
    n_layer: i64,   // transformer blocks, 1..MAX_LAYERS
    n_ff:    i64,   // SwiGLU hidden width
    n_ctx:   i64,   // context window and KV-cache capacity
    eps:     f32,   // RMSNorm epsilon
}

// The one failure path of the package.
fn fail(what: u8[:]) {
    abort(str("engine: ", what));
}

// A small default: enough to exercise every path in a test, small enough to
// initialise instantly.
fn default_config() -> ModelConfig {
    return ModelConfig {
        n_vocab: 32000, n_embd: 256, n_head: 8, n_layer: 4, n_ff: 1024,
        n_ctx:   256, eps: 0.00001,
    };
}

// True when every dimension is usable. Separate from `check` so tests and
// callers can ask the question without aborting.
fn valid(cfg: const ModelConfig&) -> bool {
    if cfg.n_vocab < 1 { return false; }
    if cfg.n_embd < 1 || cfg.n_head < 1 || cfg.n_ff < 1 || cfg.n_ctx < 1 { return false; }
    if cfg.n_layer < 1 || cfg.n_layer > MAX_LAYERS { return false; }
    if cfg.n_embd % cfg.n_head != 0 { return false; }
    if cfg.eps <= 0.0 { return false; }
    return true;
}

// Abort with the first violated rule, named. Called by `init`.
fn check(cfg: const ModelConfig&) {
    if cfg.n_vocab < 1 { fail("n_vocab must be positive"); }
    if cfg.n_embd < 1 { fail("n_embd must be positive"); }
    if cfg.n_head < 1 { fail("n_head must be positive"); }
    if cfg.n_ff < 1 { fail("n_ff must be positive"); }
    if cfg.n_ctx < 1 { fail("n_ctx must be positive"); }
    if cfg.n_layer < 1 || cfg.n_layer > MAX_LAYERS {
        fail("n_layer must be between 1 and MAX_LAYERS");
    }
    if cfg.n_embd % cfg.n_head != 0 { fail("n_embd must be divisible by n_head"); }
    if cfg.eps <= 0.0 { fail("eps must be positive"); }
}
