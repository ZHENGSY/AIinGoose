// tests/ffi_host.goose -- the Goose side of the C-host smoke test.
//
// `goose -o ffi.c --header ffi.h --standalone tests/ffi_host.goose` emits C
// with no main; tests/ffi_main.c calls goose_init and then the exports below
// and in tensor/capi.goose.

import std;
import tensor from "../tensor";

fn main() {}

export fn aig_probe_add(a: const f32[:], b: const f32[:], out: f32[:]) -> i32 {
    if a.len != b.len || out.len != a.len { return -1; }
    tensor::add_into_raw(out, a, b);
    return 0;
}
