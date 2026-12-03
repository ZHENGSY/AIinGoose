// gguf/gguf.goose -- package entry point.
//
// The GGUF layer turns a Qwen2 checkpoint into something the engine's kernels
// can drive:
//
//   import gguf from "../gguf";
//
//   var m = gguf::load(path, 0);      // 0 = the model's own context length
//   let ids = gguf::encode("hello");
//   var logits: f32[>..] = [];
//   logits.resize(m.cfg.n_vocab, 0.0);
//   for i in ids.len { gguf::forward_into(m, ids[i], logits[..]); }
//
// Files:
//   capi.goose       the C seam: extern fns
//   meta.goose       generic metadata and tensor tables
//   spec.goose       Arch/Spec: the architecture read from metadata
//   model.goose      QwenModel, loading, reset
//   forward.goose    one token through a Qwen2 checkpoint
//   tokenizer.goose  the checkpoint's byte-level BPE vocabulary
//
// The C part (src/gguf.c) is the file system and the quantised tensors; the
// transformer arithmetic is Goose code over the tensor layer's kernels.

namespace gguf;

import std;
import tensor from "../tensor";
import capi;
import meta;
import spec;
import model;
import forward;
import tokenizer;
