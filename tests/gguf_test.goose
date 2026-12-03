// tests/gguf_test.goose -- the GGUF / Qwen2 path against a real checkpoint.
//
//   goose run tests/gguf_test.goose -- /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
//
// These checks need a model file, so tests/run.sh runs them only when one is
// named (AIGOOSE_MODEL) or found in the usual cache. They cover what a unit
// test can decide without a reference implementation: the tokenizer round-trips
// text and control tokens, the forward pass produces finite logits, and greedy
// decoding is deterministic across a reset.

import std;
import math;
import os;
import tensor from "../tensor";
import gguf from "../gguf";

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

fn eq_bytes(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn eq_ids(a: const i64[:], b: const i64[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn all_finite(xs: const f32[:]) -> bool {
    for i in xs.len { if !is_finite(xs[i]) { return false; } }
    return true;
}

fn argmax(xs: const f32[:]) -> i64 {
    var best: f32 = xs[0];
    var bi:   i64 = 0;
    for i in 1..xs.len {
        if xs[i] > best { best = xs[i]; bi = i; }
    }
    return bi;
}

// Greedy decode from the model's current position, up to `n` tokens.
fn greedy_tokens(m: gguf::QwenModel&, logits: f32[:], n: i64, out: i64[>..]&) {
    var gen: i64 = 0;
    while gen < n && m.pos < m.ctx {
        let t = argmax(logits);
        if t == m.cfg.eos { break; }
        out.push(t);
        gen += 1;
        if gen >= n { break; }
        gguf::forward_into(m, t, logits);
    }
}

fn main() {
    let argv = args();
    if argv.len < 2 {
        print("usage: goose run tests/gguf_test.goose -- MODEL.gguf");
        exit(2);
    }

    // --- load ---------------------------------------------------------------
    var m = gguf::load(argv[1], 256);
    check("model opened", m.cfg.n_layer > 0 && m.cfg.n_vocab > 1000);
    check("head dim divides the width",
        m.cfg.head_dim > 0 && m.cfg.n_embd == m.cfg.n_head * m.cfg.head_dim);

    // --- container metadata -------------------------------------------------
    let arch = gguf::meta_str_of("general.architecture");
    check("metadata exposes the architecture", eq_bytes(arch[..], "qwen2"));
    check("metadata lookup misses cleanly",
        gguf::meta_find("aigoose.no.such.key") < 0);
    check("metadata exposes the block count",
        gguf::meta_u64_of("qwen2.block_count") == m.cfg.n_layer);
    check("metadata exposes the context length",
        gguf::meta_u64_of("qwen2.context_length") == m.cfg.n_ctx);

    let emb = gguf::tensor_find("token_embd.weight");
    check("tensor table finds the embedding", emb >= 0);
    check("tensor table exposes the embedding shape",
        emb >= 0 && gguf::tensor_dim(emb, 0) == m.cfg.n_embd &&
        gguf::tensor_dim(emb, 1) == m.cfg.n_vocab);
    check("tensor table exposes a known type",
        emb >= 0 && gguf::tensor_type(emb) >= 0 && gguf::tensor_type(emb) <= 14);
    check("tensor count is plausible",
        gguf::tensor_count() > m.cfg.n_layer * 9);

    // --- tokenizer ----------------------------------------------------------
    let plain = "Name three primary colors.";
    let ids = gguf::encode(plain);
    check("plain text tokenizes", ids.len > 0 && ids.len < plain.len);

    var back: u8[>..] = [];
    gguf::decode(ids[..], back);
    check("plain text round-trips", eq_bytes(back[..], plain));

    let chat = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    let chat_ids = gguf::encode(chat);
    var chat_back: u8[>..] = [];
    gguf::decode(chat_ids[..], chat_back);
    check("control tokens round-trip", eq_bytes(chat_back[..], chat));

    var uni: u8[>..] = [];
    let uni_text = "héllo, 世界! 123";
    let uni_ids = gguf::encode(uni_text);
    gguf::decode(uni_ids[..], uni);
    check("unicode round-trips", eq_bytes(uni[..], uni_text));

    // --- forward ------------------------------------------------------------
    var logits: f32[>..] = [];
    logits.resize(m.cfg.n_vocab, 0.0);
    for i in ids.len { gguf::forward_into(m, ids[i], logits[..]); }
    check("logits are finite", all_finite(logits[..]));

    let top = argmax(logits);
    check("argmax is a real id", top >= 0 && top < m.cfg.n_vocab);

    var maxv: f32 = logits[0];
    var minv: f32 = logits[0];
    for i in 1..logits.len {
        if logits[i] > maxv { maxv = logits[i]; }
        if logits[i] < minv { minv = logits[i]; }
    }
    check("logits are not constant", maxv > minv);

    // --- determinism --------------------------------------------------------
    let prompt = "<|im_start|>user\nName three primary colors.<|im_end|>\n<|im_start|>assistant\n";
    let pids = gguf::encode(prompt);

    gguf::reset(m);
    for i in pids.len { gguf::forward_into(m, pids[i], logits[..]); }
    var first: i64[>..] = [];
    greedy_tokens(m, logits[..], 8, first);

    gguf::reset(m);
    for i in pids.len { gguf::forward_into(m, pids[i], logits[..]); }
    var second: i64[>..] = [];
    greedy_tokens(m, logits[..], 8, second);

    check("greedy decoding is deterministic", first.len == second.len && eq_ids(first[..], second[..]));
    check("greedy decoding produces tokens", first.len > 0);

    print("");
    print("gguf: ", passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
