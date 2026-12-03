// tests/gguf_probe.goose -- dump what a GGUF file says, without running it.
//
//   goose run tests/gguf_probe.goose -- MODEL.gguf
//
// Discovery tool for a new family: the architecture, every metadata key and
// its type, and every tensor name with its shape. It opens the container
// directly, so it works on a file whose quant types or architecture this
// engine cannot run yet.

import std;
import os;
import tensor from "../tensor";
import gguf from "../gguf";

fn type_name(t: i64) -> const u8[:] {
    if t == 0 { return "u8"; }
    if t == 1 { return "i8"; }
    if t == 2 { return "u16"; }
    if t == 3 { return "i16"; }
    if t == 4 { return "u32"; }
    if t == 5 { return "i32"; }
    if t == 6 { return "f32"; }
    if t == 7 { return "bool"; }
    if t == 8 { return "str"; }
    if t == 9 { return "array"; }
    if t == 10 { return "u64"; }
    if t == 11 { return "i64"; }
    if t == 12 { return "f64"; }
    return "?";
}

fn tensor_type_name(t: i64) -> const u8[:] {
    if t == 0 { return "F32"; }
    if t == 1 { return "F16"; }
    if t == 2 { return "Q4_0"; }
    if t == 3 { return "Q4_1"; }
    if t == 6 { return "Q5_0"; }
    if t == 7 { return "Q5_1"; }
    if t == 8 { return "Q8_0"; }
    if t == 10 { return "Q2_K"; }
    if t == 11 { return "Q3_K"; }
    if t == 12 { return "Q4_K"; }
    if t == 13 { return "Q5_K"; }
    if t == 14 { return "Q6_K"; }
    if t == 15 { return "IQ2_XXS"; }
    if t == 16 { return "IQ2_XS"; }
    if t == 17 { return "IQ3_XXS"; }
    if t == 18 { return "IQ1_S"; }
    if t == 19 { return "IQ4_NL"; }
    if t == 20 { return "IQ3_S"; }
    if t == 21 { return "IQ2_S"; }
    if t == 22 { return "IQ4_XS"; }
    if t == 23 { return "I8"; }
    if t == 24 { return "I16"; }
    if t == 25 { return "I32"; }
    if t == 26 { return "I64"; }
    if t == 27 { return "F64"; }
    if t == 28 { return "IQ1_M"; }
    if t == 29 { return "BF16"; }
    if t == 34 { return "TQ1_0"; }
    if t == 35 { return "TQ2_0"; }
    if t == 36 { return "MXFP4"; }
    return "?";
}

fn scalar(i: i64, t: i64) -> u8[>..] {
    if t == 6 || t == 12 { return str(gguf::meta_f64(i)); }
    if t == 8 { return gguf::meta_str(i); }
    return str(gguf::meta_u64(i));
}

fn main() {
    let argv = args();
    if argv.len < 2 {
        print("usage: goose run tests/gguf_probe.goose -- MODEL.gguf");
        return;
    }
    if gguf::open_raw(argv[1]) != 0 {
        let msg = gguf::last_error();
        print("probe: ", msg[..]);
        exit(1);
    }

    let nmeta = gguf::meta_count();
    let ntens = gguf::tensor_count();
    print("file      ", argv[1]);
    print("metadata  ", nmeta);
    print("tensors   ", ntens);

    for i in nmeta {
        let key = gguf::meta_key(i);
        let t = gguf::meta_type(i);
        if t == 9 {
            let et = gguf::meta_array_type(i);
            let n = gguf::meta_array_len(i);
            print("  ", key[..], " = [", n, "] ", type_name(et));
        } else {
            let v = scalar(i, t);
            print("  ", key[..], " = ", v[..], "  (", type_name(t), ")");
        }
    }

    print("--- tensors ---");
    for i in ntens {
        let name = gguf::tensor_name(i);
        let nd = gguf::tensor_nd(i);
        var shape = str("");
        for d in nd {
            var sep = str("");
            if d > 0 { sep = str(", "); }
            var piece = str(shape[..], sep[..], gguf::tensor_dim(i, d));
            shape = copy(piece);
        }
        print("  ", name[..], "  [", shape[..], "]  ", tensor_type_name(gguf::tensor_type(i)));
    }
    gguf::close();
}
