// gguf/spec.goose -- the architecture, read from metadata.
//
// This is the layer the C container does not have: it knows that a Qwen2 file
// stores its width under `qwen2.embedding_length`, validates the dimensions,
// and computes the derived head and KV widths. A new family adds an `Arch`
// variant and its key prefix here, not a branch in the parser.

namespace gguf;

import std;
import capi;
import meta;

let MAX_LAYERS = 64;
let MAX_HEAD_DIM = 128;   // half of the widest head this engine handles

enum Arch {
    Unknown,
    Qwen2,
    Llama,
    Qwen3,
    Gemma,
    Glm,
    DeepSeek,
    Minimax,
    Bitnet,
}

struct Spec {
    arch:      Arch,
    n_vocab:   i64,
    n_embd:    i64,
    n_head:    i64,
    n_head_kv: i64,
    n_layer:   i64,
    n_ff:      i64,
    n_ctx:     i64,
    head_dim:  i64,
    q_dim:     i64,
    kv_dim:    i64,
    eps:       f32,
    rope_base: f32,
    eos:       i64,
    bos:       i64,
    add_bos:   i64,
    qk_norm:   bool,
}

fn same(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn parse_arch(name: const u8[:]) -> Arch {
    if same(name, "qwen2") { return Arch.Qwen2; }
    if same(name, "llama") { return Arch.Llama; }
    if same(name, "qwen3") { return Arch.Qwen3; }
    if same(name, "gemma") || same(name, "gemma2") || same(name, "gemma3") {
        return Arch.Gemma;
    }
    if same(name, "glm") || same(name, "glm4") { return Arch.Glm; }
    if same(name, "deepseek") || same(name, "deepseek2") ||
            same(name, "deepseek_v3") { return Arch.DeepSeek; }
    if same(name, "minimax") || same(name, "minimax-m2") { return Arch.Minimax; }
    if same(name, "bitnet") || same(name, "bitnet-b1.58") { return Arch.Bitnet; }
    return Arch.Unknown;
}

// The metadata key prefix for a family. Only the families with a key layout
// this engine can read today return a prefix; the rest fail by name.
fn prefix(arch: Arch) -> u8[>..] {
    match arch {
        Qwen2 => { return str("qwen2."); },
        Llama => { return str("llama."); },
        Qwen3 => { return str("qwen3."); },
        Gemma => { return str("gemma3."); },
        Bitnet => { return str("bitnet-b1.58."); },
        _ => { return str(""); },
    }
}

fn meta_int(key: const u8[:]) -> i64 {
    let i = meta_find(key);
    if i < 0 { return -1; }
    let t = meta_type(i);
    if t == META_U8 || t == META_U16 || t == META_U32 || t == META_U64 ||
            t == META_I8 || t == META_I16 || t == META_I32 || t == META_I64 ||
            t == META_BOOL {
        return meta_u64(i);
    }
    return -1;
}

fn meta_int_pref(p: const u8[:], name: const u8[:]) -> i64 {
    let key = str(p, name);
    return meta_int(key[..]);
}

fn meta_float_pref(p: const u8[:], name: const u8[:]) -> f32 {
    let key = str(p, name);
    let i = meta_find(key[..]);
    if i < 0 { return 0.0; }
    if meta_type(i) != META_F32 && meta_type(i) != META_F64 { return 0.0; }
    return meta_f64(i) as f32;
}

// Read and validate the spec of the open file. Raises on a family this build
// cannot run yet, and on dimensions the decoder would index out of bounds.
fn read_spec() -> Spec {
    let name = meta_str_of("general.architecture");
    let arch = parse_arch(name[..]);
    if arch == Arch.Unknown {
        fail(str("gguf: architecture \"", name[..], "\" is not supported"));
    }

    var p = prefix(arch);
    // The BitNet family ships under two arch strings: `bitnet-b1.58` (the
    // Microsoft conversion) and `bitnet` (what llama.cpp calls it).
    if arch == Arch.Bitnet && meta_int_pref(p[..], "embedding_length") < 0 {
        p = str("bitnet.");
    }
    var s = Spec {
        arch: arch,
        n_vocab:   meta_array_len(meta_find("tokenizer.ggml.tokens")),
        n_embd:    meta_int_pref(p[..], "embedding_length"),
        n_head:    meta_int_pref(p[..], "attention.head_count"),
        n_head_kv: meta_int_pref(p[..], "attention.head_count_kv"),
        n_layer:   meta_int_pref(p[..], "block_count"),
        n_ff:      meta_int_pref(p[..], "feed_forward_length"),
        n_ctx:     meta_int_pref(p[..], "context_length"),
        head_dim:  meta_int_pref(p[..], "attention.key_length"),
        q_dim:     0,
        kv_dim:    0,
        eps:       meta_float_pref(p[..], "attention.layer_norm_rms_epsilon"),
        rope_base: meta_float_pref(p[..], "rope.freq_base"),
        eos:       meta_int("tokenizer.ggml.eos_token_id"),
        bos:       meta_int("tokenizer.ggml.bos_token_id"),
        add_bos:   meta_int("tokenizer.ggml.add_bos_token"),
        qk_norm:   false,
    };
    if s.add_bos < 0 { s.add_bos = 0; }

    if s.n_layer < 1 || s.n_layer > MAX_LAYERS {
        fail(str("gguf: the model has ", s.n_layer, " layers; this engine holds ",
            MAX_LAYERS));
    }
    if s.n_embd < 1 || s.n_head < 1 || s.n_head_kv < 1 || s.n_ff < 1 ||
            s.n_ctx < 1 || s.n_vocab < 1 {
        fail("gguf: the file is missing model dimensions");
    }
    if s.n_head % s.n_head_kv != 0 {
        fail("gguf: inconsistent attention dimensions");
    }
    if s.head_dim <= 0 {
        if s.n_embd % s.n_head != 0 {
            fail("gguf: the head size is not in the file and does not divide");
        }
        s.head_dim = s.n_embd / s.n_head;
    }
    s.q_dim = s.n_head * s.head_dim;
    s.kv_dim = s.n_head_kv * s.head_dim;
    if s.head_dim < 2 || s.head_dim / 2 > MAX_HEAD_DIM {
        fail("gguf: the model's head size is out of range");
    }
    if s.eps <= 0.0 { s.eps = 0.00001; }
    if s.rope_base <= 0.0 { s.rope_base = 10000.0; }
    return s;
}
