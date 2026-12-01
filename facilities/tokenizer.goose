// facilities/tokenizer.goose -- text to token ids and back.
//
// This is the first tokenizer in the stack and deliberately the simplest one
// that is still a real tokenizer: every byte is its own token. It needs no
// vocabulary file, it round-trips any input, and it matches a model whose
// vocabulary covers the 256 byte values. A learned BPE tokenizer replaces this
// module behind the same encode/decode signatures once model files are loaded.
//
// Ids at or above 256 have no byte representation and are skipped on decode,
// which keeps a model with special tokens or padding printable without a table.

namespace facilities;

import std;

let BYTES = 256;

// The number of ids this tokenizer produces.
fn vocab_size() -> i64 {
    return BYTES;
}

// One id per byte, appended to `out`.
fn encode(text: const u8[:], out: i64[>..]&) {
    for i in text.len { out.push(text[i]); }
}

// Append one token's bytes to `out`. Ids outside 0..255 have none.
fn append_token(id: i64, out: u8[>..]&) {
    if id >= 0 && id < BYTES { out.push(id as u8); }
}

// Decode a whole id sequence, skipping ids with no byte representation.
fn decode(ids: const i64[:], out: u8[>..]&) {
    for i in ids.len { append_token(ids[i], out); }
}
