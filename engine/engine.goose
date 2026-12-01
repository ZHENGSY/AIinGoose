// engine/engine.goose -- package entry point.
//
// A minimal decoding loop:
//
//   import tensor from "../tensor";
//   import engine from "../engine";
//
//   var cfg = engine::default_config();
//   var m   = engine::init(cfg, 1234);
//   var logits = tensor::zeros([cfg.n_vocab]);
//   var r = rng { s: 42 };
//   var token: i64 = 1;
//   while m.pos < cfg.n_ctx {
//       engine::forward_into(m, token, logits.data[..]);
//       token = engine::sample(logits.data[..], 0.8, 40, r);
//   }
//
// Files:
//   config.goose   ModelConfig and its validation
//   layout.goose   where each weight and the KV cache live in one arena
//   model.goose    Model value, weight init, reset
//   forward.goose  a single-token transformer forward pass
//   sample.goose   greedy and temperature/top-k sampling

namespace engine;

import std;
import tensor from "../tensor";
import config;
import layout;
import model;
import forward;
import sample;
