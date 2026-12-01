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
import gguf from "../gguf";

struct Options {
    max_tokens:  i64,
    temperature: f32,
    top_k:       i64,
    seed:        u64,   // weights
    sample_seed: u64,   // sampling
    ctx:         i64,   // 0 = the checkpoint's own window
    ids:         bool,
    raw:         bool,
    help:        bool,
    model:       u8[4096],   // a fixed path buffer: one growable per struct
    model_len:   i64,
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
    print("  --model PATH        run a Qwen2 GGUF checkpoint instead of the demo model");
    print("  --ctx N             cap the GGUF context window (default: the model's)");
    print("  --raw               feed --prompt verbatim, without the chat template");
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
    if o.model_len > 0 {
        exit(run_model(o.model[0..o.model_len], o.prompt[..], o.max_tokens,
            o.temperature, o.top_k, o.ctx, o.sample_seed, o.ids, o.raw));
    }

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

// --- GGUF checkpoint --------------------------------------------------------

// Run a real checkpoint: load, prefill, and decode, reporting the timings that
// make the numbers comparable (load, prefill, TTFT, decode).
fn run_model(path: const u8[:], prompt: const u8[:], max_tokens: i64,
        temperature: f32, top_k: i64, ctx: i64, sample_seed: u64,
        ids: bool, raw: bool) -> i64 {
    let t0 = clock_ns();
    var m = gguf::load(path, ctx);
    let t1 = clock_ns();
    let cfg = m.cfg;

    // Qwen2.5's chat template: the model was tuned on these control tokens, so
    // an instruction is wrapped even for a one-line prompt.
    var text: u8[>..] = [];
    if raw {
        text.append(prompt);
    } else {
        text.append("<|im_start|>user\n");
        text.append(prompt);
        text.append("<|im_end|>\n<|im_start|>assistant\n");
    }
    let input = gguf::encode(text[..]);

    var logits: f32[>..] = [];
    logits.resize(cfg.n_vocab, 0.0);

    let t2 = clock_ns();
    for i in input.len { gguf::forward_into(m, input[i], logits[..]); }
    let t3 = clock_ns();

    var r = rng { s: sample_seed };
    var out: u8[>..]  = [];
    var got: i64[>..] = [];
    var gen: i64      = 0;
    var tfirst = t2;
    while gen < max_tokens && m.pos < m.ctx {
        let tok = engine::sample(logits[..], temperature, top_k, r);
        if tok == cfg.eos { break; }
        if gen == 0 { tfirst = clock_ns(); }
        gguf::append_token(tok, out);
        got.push(tok);
        gen += 1;
        if gen >= max_tokens { break; }
        gguf::forward_into(m, tok, logits[..]);
    }
    let t4 = clock_ns();

    print("model    ", path);
    print("config   vocab=", cfg.n_vocab, " embd=", cfg.n_embd,
        " head=", cfg.n_head, " kv=", cfg.n_head_kv,
        " layer=", cfg.n_layer, " ff=", cfg.n_ff,
        " ctx=", m.ctx, " eos=", cfg.eos);
    print("hardware ", host_description());

    var sb: u8[>..] = [];
    let load_s: f64 = t1 - t0;
    format_flt(sb, load_s / 1000000000.0, 2);
    print("load     ", sb[..], " s");

    var pe: u8[>..] = [];
    append_escaped(pe, prompt);
    print("prompt   \"", pe[..], "\"  ", input.len, " tokens");

    var mb: u8[>..] = [];
    let pre_ms: f64 = t3 - t2;
    format_flt(mb, pre_ms / 1000000.0, 1);
    print("prefill  ", input.len, " tokens  ", mb[..], " ms");

    var tb: u8[>..] = [];
    let ttft_ms: f64 = tfirst - t2;
    format_flt(tb, ttft_ms / 1000000.0, 1);
    print("ttft     ", tb[..], " ms");

    var db: u8[>..] = [];
    let dec_ns: f64 = t4 - tfirst;
    if gen > 1 && dec_ns > 0.0 {
        let rate: f64 = gen - 1;
        format_flt(db, rate / (dec_ns / 1000000000.0), 1);
    } else {
        db.append("0");
    }
    print("decode   ", gen, " tokens  ", db[..], " tok/s  position=", m.pos, "/", m.ctx);

    if ids {
        var line: u8[>..] = [];
        for i in got.len {
            if i > 0 { line.push(' '); }
            format_int(line, got[i], 10, 0, ' ');
        }
        print("ids      ", line[..]);
    } else {
        print("output   \"", out[..], "\"");
    }
    return 0;
}

// The one line of context a timing needs to mean anything: the CPU and the
// compiler flags are the two facts a tok/s number cannot be compared without.
fn host_description() -> u8[>..] {
    var out: u8[>..] = [];
    out.append("apple-silicon, quantised weights in place, C matvec/attention (-O3), GCD threads");
    return out;
}

// --- options ----------------------------------------------------------------

fn options() -> Options {
    var o = Options {
        max_tokens: 16, temperature: 0.8, top_k: 40, seed: 7, sample_seed: 42,
        ctx:        0, ids: false, raw: false, help: false,
        model:      [0; 4096], model_len: 0, prompt: [],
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
        } else if a == "--raw" {
            o.raw = true;
        } else if a == "--model" && has_next {
            i += 1;
            let p = argv[i];
            if p.len >= 4096 { exit(bad("--model path is too long")); }
            o.model_len = 0;
            for k in p.len {
                o.model[o.model_len] = p[k];
                o.model_len += 1;
            }
        } else if a == "--ctx" && has_next {
            i += 1;
            let v, ok = parse_int(argv[i]);
            if !ok || v < 0 { exit(bad("--ctx needs a non-negative integer")); }
            o.ctx = v;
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
