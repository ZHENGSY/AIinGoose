// tests/settings_test.goose -- the config-file parser, with no model loaded.
//
// Each case writes a small file into $TMPDIR and reads it back through the
// same settings::load the CLI uses, so the search order, quoting and error
// paths are exercised without a checkpoint. Failures exit non-zero.

import std;
import os;
import settings from "../settings";

var passed: i64 = 0;
var failed: i64 = 0;

fn check(name: const u8[:], ok: bool) {
    if ok {
        print("ok   ", name);
        passed += 1;
    } else {
        print("FAIL ", name);
        failed += 1;
    }
}

fn eq(name: const u8[:], got: i64, want: i64) {
    check(name, got == want);
    if got != want { print("     got ", got, " want ", want); }
}

fn main() {
    var dir: u8[>..] = [];
    if !env("TMPDIR", dir) || dir.len == 0 { dir.append("/tmp"); }
    if dir[dir.len - 1] != '/' { dir.push('/'); }

    let p = str(dir[..], "aigoose_settings_test.conf");
    let missing = str(dir[..], "aigoose_settings_missing.conf");

    // Defaults: the demo model with the documented sampling.
    var d = settings::defaults();
    eq("default max_tokens", d.max_tokens, 16);
    eq("default ctx", d.ctx, 0);
    eq("default top_k", d.top_k, 40);
    eq("default model is empty", d.model_len, 0);
    check("default temperature", d.temperature > 0.79 && d.temperature < 0.81);
    check("default raw is off", !d.raw);

    // A full file: comments, a quoted path with a space, and every key.
    var body: u8[>..] = [];
    body.append("# a comment\n\n");
    body.append("model = \"/Volumes/My Disk/qwen.gguf\"   # trailing note\n");
    body.append("ctx = 2048\n");
    body.append("max_tokens = 64\n");
    body.append("temperature = 0.25\n");
    body.append("top_k = 0\n");
    body.append("seed = 11\n");
    body.append("sample_seed = 99\n");
    body.append("raw = true\n");
    check("write the sample config", write_file(p, body[..]));
    var s = settings::defaults();
    eq("a full file loads", settings::load(p, s), 1);
    check("model path keeps the space", s.model[0..s.model_len] == "/Volumes/My Disk/qwen.gguf");
    eq("ctx", s.ctx, 2048);
    eq("max_tokens", s.max_tokens, 64);
    check("temperature", s.temperature > 0.24 && s.temperature < 0.26);
    eq("top_k", s.top_k, 0);
    check("seed", s.seed == 11);
    check("sample_seed", s.sample_seed == 99);
    check("raw", s.raw);

    // An unquoted value stops at a comment marker.
    check("write an unquoted path", write_file(p, "model = /a/b.gguf  # note\n"));
    var u = settings::defaults();
    eq("unquoted file loads", settings::load(p, u), 1);
    check("unquoted path", u.model[0..u.model_len] == "/a/b.gguf");

    // A typo must fail loudly rather than silently do nothing.
    check("write a typo", write_file(p, "modle = qwen.gguf\n"));
    var t = settings::defaults();
    eq("unknown key is rejected", settings::load(p, t), -1);

    check("write a bad integer", write_file(p, "ctx = two\n"));
    var b = settings::defaults();
    eq("bad integer is rejected", settings::load(p, b), -1);

    check("write a missing equals", write_file(p, "ctx 2048\n"));
    var m = settings::defaults();
    eq("line without = is rejected", settings::load(p, m), -1);

    var none = settings::defaults();
    eq("missing file is not an error", settings::load(missing, none), 0);
    check("missing file leaves defaults", none.max_tokens == 16 && none.model_len == 0);

    print("");
    print("settings: ", passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
