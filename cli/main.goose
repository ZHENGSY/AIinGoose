// cli/main.goose -- the AIinGoose command line: a prompt in, tokens out.
//
//   goose run cli/main.goose -- --prompt "hello" --max-tokens 16 --seed 7
//   goose run cli/main.goose -- --prompt "hi" --ids
//
// Weights are synthesised from --seed (there is no checkpoint yet), so the
// bytes are not language. The output is printed escaped, and --ids prints the
// sampled ids instead, so a run is readable and byte-exact rather than a burst
// of control characters in the terminal.
//
// The model uses a 256-id byte vocabulary and is deliberately tiny: it is the
// whole stack (tensor -> engine -> facilities) wired together, not a chat bot.

import std;
import os;
import tensor from "../tensor";
import engine from "../engine";
import facilities from "../facilities";

struct Options {
    max_tokens:  i64,
    temperature: f32,
    top_k:       i64,
    seed:        u64,   // weights
    sample_seed: u64,   // sampling
    ids:         bool,
    help:        bool,
    prompt:      u8[>..],   // the one resizable, so it goes last
}

// The demo model: a byte vocabulary and dimensions small enough to initialise
// and decode instantly.
fn demo_config() -> engine::ModelConfig {
    return engine::ModelConfig {
        n_vocab: 256, n_embd: 32, n_head: 4, n_layer: 2, n_ff: 64, n_ctx: 128,
        eps:     0.00001,
    };
}

fn usage() {
    print("AIinGoose -- an LLM inference engine in Goose");
    print("");
    print("usage: goose run cli/main.goose -- [options]");
    print("");
    print("  --prompt TEXT       text to feed the model (default \"hello goose\")");
    print("  --max-tokens N      tokens to generate (default 16)");
    print("  --temperature T     sampling temperature, 0 is greedy (default 0.8)");
    print("  --top-k N           keep the N most likely ids, 0 disables (default 40)");
    print("  --seed N            weight seed; the same seed is the same model (default 7)");
    print("  --sample-seed N     sampling seed; the same value repeats a run (default 42)");
    print("  --ids               print sampled ids instead of escaped bytes");
    print("  --help              this text");
}

fn bad(what: u8[:]) -> i64 {
    print("error: ", what);
    print("");
    usage();
    return 2;
}

fn main() {
    var o = options();
    if o.help { usage(); return; }

    let cfg = demo_config();
    var m = engine::init(cfg, o.seed);

    var gc = facilities::default_gen();
    gc.max_tokens = o.max_tokens;
    gc.temperature = o.temperature;
    gc.top_k = o.top_k;
    gc.eos = -1;

    var r = rng { s: o.sample_seed };
    var out: u8[>..] = [];
    let n = facilities::generate(m, o.prompt[..], gc, r, out);

    var tbuf: u8[>..] = [];
    format_flt(tbuf, o.temperature, 2);

    print("model    tiny byte transformer  vocab=", cfg.n_vocab,
        " embd=", cfg.n_embd, " head=", cfg.n_head,
        " layer=", cfg.n_layer, " ctx=", cfg.n_ctx);
    print("weights  seed=", o.seed as i64, "  sampling seed=", o.sample_seed as i64,
        "  temperature=", tbuf[..], "  top_k=", o.top_k);

    var pe: u8[>..] = [];
    append_escaped(pe, o.prompt[..]);
    print("prompt   \"", pe[..], "\"");
    print("tokens   ", n, "  position=", m.pos, "/", cfg.n_ctx);

    if o.ids {
        // The vocabulary is exactly the 256 byte values, so an id and a byte
        // are the same number here; this prints what the sampler picked.
        var line: u8[>..] = [];
        for i in out.len {
            if i > 0 { line.push(' '); }
            format_int(line, out[i], 10, 0, ' ');
        }
        print("ids      ", line[..]);
    } else {
        var oe: u8[>..] = [];
        append_escaped(oe, out[..]);
        print("output   \"", oe[..], "\"");
    }
}

// --- options ----------------------------------------------------------------

fn options() -> Options {
    var o = Options {
        max_tokens: 16, temperature: 0.8, top_k: 40, seed: 7, sample_seed: 42,
        ids:        false, help: false, prompt: [],
    };
    o.prompt.append("hello goose");

    let argv = args();
    var i: i64 = 1;
    while i < argv.len {
        let a = argv[i];
        let has_next = i + 1 < argv.len;
        if a == "--prompt" && has_next {
            i += 1;
            o.prompt.clear();
            o.prompt.append(argv[i]);
        } else if a == "--max-tokens" && has_next {
            i += 1;
            let v, ok = parse_int(argv[i]);
            if !ok || v < 0 { exit(bad("--max-tokens needs a non-negative integer")); }
            o.max_tokens = v;
        } else if a == "--temperature" && has_next {
            i += 1;
            let v, ok = parse_flt(argv[i]);
            if !ok || v < 0.0 { exit(bad("--temperature needs a non-negative number")); }
            o.temperature = v as f32;
        } else if a == "--top-k" && has_next {
            i += 1;
            let v, ok = parse_int(argv[i]);
            if !ok || v < 0 { exit(bad("--top-k needs a non-negative integer")); }
            o.top_k = v;
        } else if a == "--seed" && has_next {
            i += 1;
            let v, ok = parse_uint(argv[i]);
            if !ok { exit(bad("--seed needs a non-negative integer")); }
            o.seed = v;
        } else if a == "--sample-seed" && has_next {
            i += 1;
            let v, ok = parse_uint(argv[i]);
            if !ok { exit(bad("--sample-seed needs a non-negative integer")); }
            o.sample_seed = v;
        } else if a == "--ids" {
            o.ids = true;
        } else if a == "--help" || a == "-h" {
            o.help = true;
        } else {
            exit(bad(str("unknown option: ", a)));
        }
        i += 1;
    }
    return o;
}

// --- display ----------------------------------------------------------------

// Bytes are not guaranteed to be text, so print the shape instead: escapes for
// the control characters, a literal for the printable ones.
fn append_escaped(out: u8[>..]&, xs: const u8[:]) {
    for i in xs.len {
        let b = xs[i];
        if b == '\n' { out.append("\\n"); }
        else if b == '\r' { out.append("\\r"); }
        else if b == '\t' { out.append("\\t"); }
        else if b == '\\' { out.append("\\\\"); }
        else if b >= 32 && b < 127 { out.push(b); }
        else {
            out.append("\\x");
            out.push(hex_digit(b >> 4));
            out.push(hex_digit(b & 15));
        }
    }
}

fn hex_digit(v: u8) -> u8 {
    if v < 10 { return '0' + v; }
    return 'a' + (v - 10);
}
