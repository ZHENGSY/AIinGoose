// settings/settings.goose -- where a run gets its model path and its knobs.
//
// One text file, one key per line: `key = value`, `#` or `;` starts a comment,
// and a value may be quoted. Every key is optional, so a file can be as small
// as a model path. The command-line flags win over the environment, which wins
// over the file, which wins over the built-in defaults.
//
//   model = /Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf
//   ctx = 2048
//   max_tokens = 256
//   temperature = 0.7
//   top_k = 40
//
// The file is deliberately not JSON or TOML: it needs no dependency, no
// nesting and no escapes, and a path with spaces works when quoted.

namespace settings;

import std;
import os;

struct Settings {
    model:       u8[4096],   // GGUF path; empty means the synthetic demo model
    model_len:   i64,
    ctx:         i64,        // 0 = the checkpoint's own window
    max_tokens:  i64,
    temperature: f32,
    top_k:       i64,
    seed:        u64,        // weights of the demo model
    sample_seed: u64,
    raw:         bool,       // feed the prompt verbatim, without a chat template
}

fn defaults() -> Settings {
    return Settings {
        model:      [0; 4096], model_len: 0, ctx: 0,
        max_tokens: 16, temperature: 0.8, top_k: 40,
        seed:       7, sample_seed: 42, raw: false,
    };
}

fn is_space(b: u8) -> bool {
    return b == ' ' || b == '\t' || b == '\r';
}

// Shrink [lo, hi) past surrounding spaces. Offsets rather than a returned
// slice keep the caller's `const` view intact.
fn trim(xs: const u8[:], lo: i64&, hi: i64&) {
    while lo < hi && is_space(xs[lo]) { lo += 1; }
    while hi > lo && is_space(xs[hi - 1]) { hi -= 1; }
}

fn copy_model(s: Settings&, p: const u8[:]) -> bool {
    if p.len >= 4096 { return false; }
    s.model_len = 0;
    for i in p.len {
        s.model[s.model_len] = p[i];
        s.model_len += 1;
    }
    return true;
}

fn bool_value(v: const u8[:], out: bool&) -> bool {
    if v == "true" || v == "1" || v == "yes" || v == "on" { out = true; return true; }
    if v == "false" || v == "0" || v == "no" || v == "off" { out = false; return true; }
    return false;
}

fn bad(path: const u8[:], line: i64, key: const u8[:]) {
    print("settings: ", path, ":", line, ": bad or unknown key \"", key, "\"");
}

// Parse `text` into `s`. Returns 1 on success, -1 on the first bad line.
// Unknown keys are an error on purpose: a typo should not silently do nothing.
fn parse(text: const u8[:], path: const u8[:], s: Settings&) -> i64 {
    var i:    i64 = 0;
    var line: i64 = 0;
    while i < text.len {
        let start = i;
        while i < text.len && text[i] != '\n' { i += 1; }
        var ln = text[start..i];
        if i < text.len { i += 1; }
        line += 1;

        var lo: i64 = 0;
        var hi: i64 = ln.len;
        trim(ln, lo, hi);
        if lo >= hi || ln[lo] == '#' || ln[lo] == ';' { continue; }

        var eq: i64 = -1;
        for k in lo..hi {
            if ln[k] == '=' { eq = k; break; }
        }
        if eq < 0 { bad(path, line, ln[lo..hi]); return -1; }

        var klo = lo;
        var khi = eq;
        trim(ln, klo, khi);
        let key = ln[klo..khi];

        var vlo = eq + 1;
        var vhi = hi;
        trim(ln, vlo, vhi);
        if vhi - vlo >= 1 && ln[vlo] == '"' {
            var q = vlo + 1;
            while q < vhi && ln[q] != '"' { q += 1; }
            if q >= vhi { bad(path, line, key); return -1; }
            vlo += 1;
            vhi = q;
        } else {
            // An unquoted value ends at a comment marker that starts a word.
            var k = vlo;
            while k < vhi {
                if (ln[k] == '#' || ln[k] == ';') && (k == vlo || is_space(ln[k - 1])) {
                    vhi = k;
                    break;
                }
                k += 1;
            }
            trim(ln, vlo, vhi);
        }
        let val = ln[vlo..vhi];

        if key == "model" {
            if !copy_model(s, val) { bad(path, line, key); return -1; }
        } else if key == "ctx" {
            let v, ok = parse_int(val);
            if !ok || v < 0 { bad(path, line, key); return -1; }
            s.ctx = v;
        } else if key == "max_tokens" {
            let v, ok = parse_int(val);
            if !ok || v < 0 { bad(path, line, key); return -1; }
            s.max_tokens = v;
        } else if key == "temperature" {
            let v, ok = parse_flt(val);
            if !ok || v < 0.0 { bad(path, line, key); return -1; }
            s.temperature = v as f32;
        } else if key == "top_k" {
            let v, ok = parse_int(val);
            if !ok || v < 0 { bad(path, line, key); return -1; }
            s.top_k = v;
        } else if key == "seed" {
            let v, ok = parse_uint(val);
            if !ok { bad(path, line, key); return -1; }
            s.seed = v;
        } else if key == "sample_seed" {
            let v, ok = parse_uint(val);
            if !ok { bad(path, line, key); return -1; }
            s.sample_seed = v;
        } else if key == "raw" {
            var b = false;
            if !bool_value(val, b) { bad(path, line, key); return -1; }
            s.raw = b;
        } else if key == "eos" {
            let v, ok = parse_int(val);
            if !ok { bad(path, line, key); return -1; }
            // Reserved: a caller may stop on an id of its own.
            if v < -1 { bad(path, line, key); return -1; }
        } else {
            bad(path, line, key);
            return -1;
        }
    }
    return 1;
}

// 1 loaded, 0 no such file (or unreadable), -1 a bad line.
fn load(path: const u8[:], s: Settings&) -> i64 {
    var text: u8[>..] = [];
    if !read_file(path, text) { return 0; }
    return parse(text[..], path, s);
}

// Search order: $AIGOOSE_CONFIG, ./aigoose.conf, $HOME/.config/aigoose/config.
// On a hit `used` receives the path, so the caller can print where values came
// from. 1 loaded, 0 nothing found, -1 a bad line.
fn auto_load(s: Settings&, used: u8[>..]&) -> i64 {
    var p: u8[>..] = [];
    if env("AIGOOSE_CONFIG", p) && p.len > 0 {
        let r = load(p[..], s);
        if r != 0 { used.append(p[..]); return r; }
    }

    let r = load("aigoose.conf", s);
    if r != 0 {
        used.append("aigoose.conf");
        return r;
    }

    var home: u8[>..] = [];
    if env("HOME", home) && home.len > 0 {
        p.clear();
        p.append(str(home[..], "/.config/aigoose/config"));
        let r2 = load(p[..], s);
        if r2 != 0 { used.append(p[..]); return r2; }
    }
    return 0;
}

// AIGOOSE_MODEL names a checkpoint without editing any file.
fn apply_env(s: Settings&) {
    var p: u8[>..] = [];
    if env("AIGOOSE_MODEL", p) && p.len > 0 {
        copy_model(s, p[..]);
    }
}
