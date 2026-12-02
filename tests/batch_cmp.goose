// tests/batch_cmp.goose -- per-token vs batch forward, same last-position logits.
//
//   goose run tests/batch_cmp.goose -- MODEL.gguf
//
// Gate: cosine >= 0.9999 and top-1 identical.

import std;
import math;
import os;
import tensor from "../tensor";
import gguf from "../gguf";

fn main() {
    let argv = args();
    if argv.len < 2 { print("usage: goose run tests/batch_cmp.goose -- MODEL.gguf"); return; }
    let path = argv[1];
    let ctx: i64 = 256;

    let prompt_text: u8[] = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
    // tokenizer is loaded as a side effect of gguf::load; call encode after.
    var m0 = gguf::load(path, ctx);
    var prompt = gguf::encode(prompt_text);
    print("prompt len = ", prompt.len);

    var m1 = gguf::load(path, ctx);
    let nv = m1.cfg.n_vocab;
    var logits1: f32[>..] = [];
    logits1.resize(nv, 0.0);
    for t in prompt.len {
        gguf::forward_into(m1, prompt[t], logits1[..]);
    }
    print("per-token done, pos = ", m1.pos);
    var gold: f32[>..] = [];
    gold.resize(nv, 0.0);
    for i in nv { gold[i] = logits1[i]; }

    var m2 = gguf::load(path, ctx);
    var logits2: f32[>..] = [];
    logits2.resize(nv, 0.0);
    gguf::forward_batch_into(m2, prompt[..], prompt.len, logits2[..]);
    print("batch done, pos = ", m2.pos);

    var dot: f32 = 0.0;
    var n1: f32 = 0.0;
    var n2: f32 = 0.0;
    var maxd: f32 = 0.0;
    var i1: i64 = 0;
    var i2: i64 = 0;
    var t1: f32 = gold[0];
    var t2: f32 = logits2[0];
    for i in nv {
        dot += gold[i] * logits2[i];
        n1 += gold[i] * gold[i];
        n2 += logits2[i] * logits2[i];
        var d = gold[i] - logits2[i];
        if d < 0 { d = -d; }
        if d > maxd { maxd = d; }
        if gold[i] > t1 { t1 = gold[i]; i1 = i; }
        if logits2[i] > t2 { t2 = logits2[i]; i2 = i; }
    }
    let sn1 = sqrt(n1);
    let sn2 = sqrt(n2);
    var cos: f32 = 0.0;
    if sn1 * sn2 > 0.0 { cos = dot / (sn1 * sn2); }

    print("per-token top-1 = ", i1, " val = ", t1);
    print("batch    top-1 = ", i2, " val = ", t2);
    print("cosine         = ", cos);
    print("max |delta|    = ", maxd);
    print("gate cos>=0.9999 -> ", cos >= 0.9999);
    print("gate top-1 same  -> ", i1 == i2);

    if cos < 0.9999 || i1 != i2 { exit(1); }
    print("PASS");
}
