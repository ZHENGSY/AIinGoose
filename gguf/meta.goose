// gguf/meta.goose -- the container, generically.
//
// C parses the GGUF header once and keeps every metadata entry and tensor
// name. This file is the Goose view of that table: it can answer "what does
// the file say?" without knowing which architecture it is. `spec.goose` is the
// layer that turns those answers into a decoder configuration.

namespace gguf;

import std;
import capi;

// The GGUF value types this engine distinguishes. The numbers are the file
// format's, not an enum of ours.
let META_U8 = 0;
let META_I8 = 1;
let META_U16 = 2;
let META_I16 = 3;
let META_U32 = 4;
let META_I32 = 5;
let META_F32 = 6;
let META_BOOL = 7;
let META_STR = 8;
let META_ARRAY = 9;
let META_U64 = 10;
let META_I64 = 11;
let META_F64 = 12;

fn meta_count() -> i64 {
    return aig_gguf_meta_count();
}

fn meta_key(i: i64) -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(128, 0);
    var n = aig_gguf_meta_key(i, buf[..]);
    if n < 0 {
        buf.resize(0, 0);
        return buf;
    }
    if n > buf.len {
        buf.resize(n, 0);
        n = aig_gguf_meta_key(i, buf[..]);
        if n < 0 { n = 0; }
    }
    buf.resize(n, 0);
    return buf;
}

fn meta_type(i: i64) -> i64 {
    return aig_gguf_meta_type(i);
}

fn meta_u64(i: i64) -> i64 {
    return aig_gguf_meta_u64(i);
}

fn meta_f64(i: i64) -> f64 {
    return aig_gguf_meta_f64(i);
}

// A string value. The first call asks for the length; the second fills the
// buffer when the value (a chat template, say) is longer than the guess.
fn meta_str(i: i64) -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(256, 0);
    var n = aig_gguf_meta_str(i, buf[..]);
    if n < 0 {
        buf.resize(0, 0);
        return buf;
    }
    if n > buf.len {
        buf.resize(n, 0);
        n = aig_gguf_meta_str(i, buf[..]);
        if n < 0 { n = 0; }
    }
    buf.resize(n, 0);
    return buf;
}

fn meta_array_type(i: i64) -> i64 {
    return aig_gguf_meta_array_type(i);
}

fn meta_array_len(i: i64) -> i64 {
    return aig_gguf_meta_array_len(i);
}

fn meta_find(key: const u8[:]) -> i64 {
    return aig_gguf_meta_find(key);
}

fn has_meta(key: const u8[:]) -> bool {
    return meta_find(key) >= 0;
}

// Convenience by key. Missing keys return -1 for integers, 0 for floats.
fn meta_u64_of(key: const u8[:]) -> i64 {
    let i = meta_find(key);
    if i < 0 { return -1; }
    return meta_u64(i);
}

fn meta_f64_of(key: const u8[:]) -> f64 {
    let i = meta_find(key);
    if i < 0 { return 0.0; }
    return meta_f64(i);
}

fn meta_str_of(key: const u8[:]) -> u8[>..] {
    var empty: u8[>..] = [];
    let i = meta_find(key);
    if i < 0 { return empty; }
    return meta_str(i);
}

// ---- tensors ------------------------------------------------------------

fn tensor_count() -> i64 {
    return aig_gguf_tensor_count();
}

fn tensor_name(i: i64) -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(128, 0);
    var n = aig_gguf_tensor_name(i, buf[..]);
    if n < 0 {
        buf.resize(0, 0);
        return buf;
    }
    if n > buf.len {
        buf.resize(n, 0);
        n = aig_gguf_tensor_name(i, buf[..]);
        if n < 0 { n = 0; }
    }
    buf.resize(n, 0);
    return buf;
}

fn tensor_find(name: const u8[:]) -> i64 {
    return aig_gguf_tensor_find(name);
}

fn tensor_nd(i: i64) -> i64 {
    return aig_gguf_tensor_nd(i);
}

fn tensor_dim(i: i64, d: i64) -> i64 {
    return aig_gguf_tensor_dim(i, d);
}

fn tensor_type(i: i64) -> i64 {
    return aig_gguf_tensor_type(i);
}
