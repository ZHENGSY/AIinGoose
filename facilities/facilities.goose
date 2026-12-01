// facilities/facilities.goose -- package entry point.
//
//   import facilities from "../facilities";
//
//   var m = engine::init(cfg, 7);
//   var out: u8[>..] = [];
//   var r = rng { s: 3 };
//   facilities::generate(m, "hello", facilities::default_gen(), r, out);
//
// Files:
//   tokenizer.goose  byte-level text <-> token ids
//   generate.goose   prompt prefill and the sampling decode loop

namespace facilities;

import std;
import tensor from "../tensor";
import engine from "../engine";
import tokenizer;
import generate;
