// tests/facilities_test.goose -- tokenizer and generation facilities.
//
//   goose run tests/facilities_test.goose
//
// The model is a byte-vocabulary transformer (16 ids are enough for the engine
// tests, but generation needs all 256 byte ids), small enough to run instantly.

import std;
import tensor from "../tensor";
import engine from "../engine";
import facilities from "../facilities";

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

fn same_bytes(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len {
        if a[i] != b[i] { return false; }
    }
    return true;
}

fn byte_config() -> engine::ModelConfig {
    return engine::ModelConfig {
        n_vocab: 256, n_embd: 8, n_head: 2, n_layer: 1, n_ff: 16, n_ctx: 16,
        eps:     0.00001,
    };
}

fn main() {
    // --- tokenizer -----------------------------------------------------------
    var ids: i64[>..] = [];
    facilities::encode("hello", ids);
    check("encode yields one id per byte", ids.len == 5);
    check("encode keeps the byte value", ids[0] == 104 && ids[4] == 111);

    var text: u8[>..] = [];
    facilities::decode(ids[..], text);
    check("decode round-trips", same_bytes(text[..], "hello"));

    var high:   i64[>..] = [300, 65];
    var only_a: u8[>..]  = [];
    facilities::decode(high[..], only_a);
    check("decode skips non-byte ids", only_a.len == 1 && only_a[0] == 'A');
    check("the byte vocabulary has 256 ids", facilities::vocab_size() == 256);

    // --- generation ----------------------------------------------------------
    let cfg = byte_config();
    var gc = facilities::default_gen();
    gc.max_tokens = 5;

    var m = engine::init(cfg, 7);
    var r = rng { s: 3 };
    var out: u8[>..] = [];
    let n = facilities::generate(m, "hi", gc, r, out);
    check("generates the requested number of tokens", n == 5 && out.len == 5);
    check("the cache holds prompt plus output", m.pos == 2 + 5);

    var m2 = engine::init(cfg, 7);
    var r2 = rng { s: 3 };
    var out2: u8[>..] = [];
    let n2 = facilities::generate(m2, "hi", gc, r2, out2);
    check("same seed, same bytes", n2 == n && same_bytes(out2[..], out[..]));

    // --- end of sequence -----------------------------------------------------
    // Find the greedy token after "h", then make it the stop id: generation
    // must stop before appending anything.
    var h_ids: i64[>..] = [];
    facilities::encode("h", h_ids);
    var probe: f32[>..] = [];
    probe.resize(cfg.n_vocab, 0.0);
    var meos = engine::init(cfg, 7);
    engine::forward_into(meos, h_ids[0], probe[..]);
    let first = engine::greedy(probe[..]);
    engine::reset(meos);

    var eos_cfg = facilities::GenConfig { max_tokens: 8, temperature: 0.0, top_k: 0, eos: first };
    var er = rng { s: 1 };
    var eos_out: u8[>..] = [];
    let eos_n = facilities::generate(meos, "h", eos_cfg, er, eos_out);
    check("eos stops before appending", eos_n == 0 && eos_out.len == 0);

    // --- a prompt longer than the window -------------------------------------
    var mlong = engine::init(cfg, 7);
    var long_cfg = facilities::default_gen();
    long_cfg.max_tokens = 5;
    var lr = rng { s: 2 };
    var lout: u8[>..] = [];
    let ln = facilities::generate(mlong, "abcdefghijklmnopqrst", long_cfg, lr, lout);
    check("a long prompt fills the window", mlong.pos == cfg.n_ctx);
    check("one token is predicted past a full window", ln == 1 && lout.len == 1);

    var lout2: u8[>..] = [];
    let ln2 = facilities::generate(mlong, "x", long_cfg, lr, lout2);
    check("a full model generates nothing", ln2 == 0 && lout2.len == 0);

    // --- empty prompt and zero budget ----------------------------------------
    var mz = engine::init(cfg, 7);
    var zc = facilities::default_gen();
    zc.max_tokens = 0;
    var zout: u8[>..] = [];
    let zn = facilities::generate(mz, "hi", zc, r, zout);
    check("a zero budget leaves the model untouched", zn == 0 && mz.pos == 0);

    let en = facilities::generate(mz, "", long_cfg, r, zout);
    check("an empty prompt generates nothing", en == 0 && mz.pos == 0);

    print(passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
