// tests/linear_cmp.goose -- isolate linear-only diff:
// per-token (forward_into loop) vs forward_batch_into with chunk=prompt.len
// also vs forward_batch_into called chunk=1 per token.
//
//   goose run tests/linear_cmp.goose -- MODEL.gguf

import std;
import math;
import os;
import tensor from "../tensor";
import gguf from "../gguf";

fn main() {
    let argv = args();
    if argv.len < 2 { print("usage: goose run tests/linear_cmp.goose -- MODEL.gguf"); return; }
    let path = argv[1];
    let ctx: i64 = 256;

    let prompt_text: u8[] = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
    var m0 = gguf::load(path, ctx);
    var prompt = gguf::encode(prompt_text);
    print("prompt len = ", prompt.len);

    // --- GOLD ONE: per-token forward, ONLY first token ---
    var m1 = gguf::load(path, ctx);
    let nv = m1.cfg.n_vocab;
    var gold_one: f32[>..] = [];
    gold_one.resize(nv, 0.0);
    gguf::forward_into(m1, prompt[0], gold_one[..]);
    print("gold_one pos = ", m1.pos);

    // --- BATCH ONE: batch forward, ONLY first token with chunk=1 ---
    var m2 = gguf::load(path, ctx);
    var batch_one: f32[>..] = [];
    batch_one.resize(nv, 0.0);
    gguf::forward_batch_into(m2, prompt[..1], 1, batch_one[..]);
    print("batch_one pos = ", m2.pos);

    cmp("gold_one vs batch_one", gold_one[..], batch_one[..]);
}

fn cmp(label: u8[:], a: const f32[:], b: const f32[:]) {
    var dot: f32 = 0.0;
    var n1: f32 = 0.0;
    var n2: f32 = 0.0;
    var maxd: f32 = 0.0;
    var i1: i64 = 0;
    var i2: i64 = 0;
    var t1: f32 = a[0];
    var t2: f32 = b[0];
    for i in a.len {
        dot += a[i] * b[i];
        n1 += a[i] * a[i];
        n2 += b[i] * b[i];
        var d = a[i] - b[i];
        if d < 0 { d = -d; }
        if d > maxd { maxd = d; }
        if a[i] > t1 { t1 = a[i]; i1 = i; }
        if b[i] > t2 { t2 = b[i]; i2 = i; }
    }
    let sn1 = sqrt(n1);
    let sn2 = sqrt(n2);
    var cos: f32 = 0.0;
    if sn1 * sn2 > 0.0 { cos = dot / (sn1 * sn2); }
    print(label);
    print("  top-1 a=", i1, " b=", i2, " same=", i1 == i2);
    print("  cosine = ", cos, "  max|d| = ", maxd);
    print("  gate cos>=0.9999 -> ", cos >= 0.9999);
}
