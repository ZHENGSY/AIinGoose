// tensor/tensor.goose -- package entry point.
//
// `import tensor from "…"` loads this file, which pulls in every module of the
// package. All modules share `namespace tensor`, so the API is:
//
//   let w = tensor::from_slice([3, 2], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
//   let x = tensor::from_slice([1, 3], [1.0, 2.0, 3.0]);
//   let b = tensor::from_slice([2], [0.5, -0.5]);
//   var y = tensor::empty();
//   tensor::linear_into(y, x, w, b);        // destination-passing
//   tensor::show(y);
//
// Files:
//   core.goose     the Tensor type, constructors, access, reshape, printing
//   kernels.goose  flat-slice `simd` kernels: the C/assembly seam
//   ops.goose      Tensor-level arithmetic and activations
//   reduce.goose   reductions, softmax, LayerNorm, RMSNorm
//   capi.goose     `export fn` wrappers for a C/NumPy host (zero-copy slices)

namespace tensor;

import std;
import core;
import kernels;
import ops;
import reduce;
import capi;
