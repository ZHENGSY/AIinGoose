// gguf/tokenizer.goose -- the model's own vocabulary.
//
// Qwen2 uses a byte-level BPE vocabulary with added control tokens, so the
// package's tokenizer is the checkpoint's, not the byte tokenizer facilities
// uses for the synthetic model. `encode` returns a fresh array; `decode`
// appends to a caller-owned builder, so a UI can stream tokens.

namespace gguf;

import std;
import capi;

fn encode(text: const u8[:]) -> i64[>..] {
    var out: i64[>..] = [];
    out.resize(text.len + 16, 0);
    let n = aig_gguf_tokenize(text, out[..]);
    if n < 0 {
        var msg = last_error();
        fail(msg[..]);
    }
    out.resize(n, 0);
    return out;
}

// Append the bytes of one token. Ids outside the vocabulary add nothing.
fn append_token(id: i64, out: u8[>..]&) {
    var buf: u8[>..] = [];
    buf.resize(64, 0);
    var n = aig_gguf_piece(id, buf[..]);
    if n < 0 { return; }
    if n > buf.len {
        buf.resize(n, 0);
        n = aig_gguf_piece(id, buf[..]);
        if n < 0 { return; }
    }
    for i in n { out.push(buf[i]); }
}

fn decode(ids: const i64[:], out: u8[>..]&) {
    for i in ids.len { append_token(ids[i], out); }
}
