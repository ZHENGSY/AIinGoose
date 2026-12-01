// tests/gguf_bench.goose -- the numbers the README quotes.
//
//   goose run tests/gguf_bench.goose -- MODEL.gguf [--ctx N]
//
// One model, three prompt lengths, greedy decoding: prefill throughput, TTFT,
// decode throughput and TPOT. Batched prompt processing is not implemented --
// this engine prefills one token at a time -- so TTFT grows linearly with the
// prompt, which is exactly what the 128 / 512 / 1024 columns show.
//
// Weights are f32 in memory (a quantised file is dequantised once at load), so
// the decode loop is bound by reading the whole model per token. Quote these
// numbers with the hardware line the CLI prints.

import std;
import math;
import os;
import tensor from "../tensor";
import gguf from "../gguf";

fn argmax(xs: const f32[:]) -> i64 {
    var best: f32 = xs[0];
    var bi:   i64 = 0;
    for i in 1..xs.len {
        if xs[i] > best { best = xs[i]; bi = i; }
    }
    return bi;
}

fn append_num(out: u8[>..]&, v: f64, d: i64) {
    var b: u8[>..] = [];
    format_flt(b, v, d);
    out.append(b[..]);
}

fn bench(m: gguf::QwenModel&, ids: const i64[:], gen: i64, label: u8[:],
        logits: f32[>..]&) {
    gguf::reset(m);
    let t0 = clock_ns();
    for i in ids.len { gguf::forward_into(m, ids[i], logits[..]); }
    let t1 = clock_ns();

    var tok = argmax(logits[..]);
    var made: i64 = 1;
    while made < gen {
        gguf::forward_into(m, tok, logits[..]);
        tok = argmax(logits[..]);
        made += 1;
    }
    let t2 = clock_ns();

    let pre_ns: f64 = t1 - t0;
    let dec_ns: f64 = t2 - t1;
    let pre_n:  f64 = ids.len;
    let dec_n:  f64 = gen - 1;
    var line: u8[>..] = [];
    line.append(label);
    line.append("  prompt=");
    format_int(line, ids.len, 10, 0, ' ');
    line.append("  prefill=");
    append_num(line, pre_ns / 1000000.0, 1);
    line.append("ms (");
    append_num(line, pre_n / (pre_ns / 1000000000.0), 1);
    line.append(" tok/s)  ttft=");
    append_num(line, pre_ns / 1000000.0, 1);
    line.append("ms  decode=");
    if dec_n > 0.0 && dec_ns > 0.0 {
        append_num(line, dec_n / (dec_ns / 1000000000.0), 1);
        line.append(" tok/s  tpot=");
        append_num(line, dec_ns / 1000000.0 / dec_n, 2);
        line.append("ms");
    } else {
        line.append("n/a");
    }
    print(line[..]);
}

fn main() {
    let argv = args();
    if argv.len < 2 {
        print("usage: goose run tests/gguf_bench.goose -- MODEL.gguf");
        exit(2);
    }
    var ctx: i64 = 2048;
    if argv.len >= 4 {
        let a = argv[2];
        if a == "--ctx" {
            let v, ok = parse_int(argv[3]);
            if ok { ctx = v; }
        }
    }

    let t0 = clock_ns();
    var m = gguf::load(argv[1], ctx);
    let t1 = clock_ns();
    print("model    ", argv[1]);
    print("config   layer=", m.cfg.n_layer, " embd=", m.cfg.n_embd,
        " head=", m.cfg.n_head, " kv=", m.cfg.n_head_kv, " ff=", m.cfg.n_ff,
        " ctx=", m.ctx);
    var lb: u8[>..] = [];
    let load_s: f64 = t1 - t0;
    append_num(lb, load_s / 1000000000.0, 2);
    print("load     ", lb[..], " s");
    print("weights  f32 after dequantisation, matvec/attention in C (-O3), GCD threads");

    // A long, ordinary English prompt, tokenised once and sliced.
    var text: u8[>..] = [];
    let sentence = "The quick brown fox jumps over the lazy dog. ";
    for _ in 160 { text.append(sentence); }
    let all = gguf::encode(text[..]);
    if all.len < 1024 {
        print("prompt is too short: ", all.len, " tokens");
        exit(1);
    }

    var logits: f32[>..] = [];
    logits.resize(m.cfg.n_vocab, 0.0);

    let p128 = all[0..128];
    let p512 = all[0..512];
    let p1024 = all[0..1024];

    bench(m, p128, 33, "short ", logits);
    bench(m, p512, 257, "medium", logits);
    bench(m, p1024, 9, "long  ", logits);

    print("");
    print("note: prefill is one token at a time (no batched prompt processing), so TTFT grows linearly with the prompt");
}
