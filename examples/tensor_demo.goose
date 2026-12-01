// examples/tensor_demo.goose -- a miniature transformer step.
//
//   goose run examples/tensor_demo.goose
//
// Shows both API forms: the allocating one for a first draft, and the
// destination-passing one an engine uses to reuse buffers across layers.

import std;
import tensor from "../tensor";

fn main() {
    // A one-token projection: x (1, 3) @ w (3, 2) + b.
    let x = tensor::from_slice([1, 3], [1.0, 2.0, 3.0]);
    let w = tensor::from_slice([3, 2], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let b = tensor::from_slice([2], [0.5, -0.5]);
    let w2 = tensor::from_slice([2, 2], [1.0, 2.0, 3.0, 4.0]);
    let b2 = tensor::from_slice([2], [0.0, 0.0]);

    print("--- allocating form ---");
    let y = tensor::linear(x, w, b);
    tensor::show(y);

    // The same projection into a caller-owned buffer. The buffer keeps its
    // storage across the whole pass; only its shape metadata changes.
    var h = tensor::empty();
    tensor::linear_into(h, x, w, b);
    tensor::show(h);

    // A transformer sub-block, written the way a layer loop would: each step
    // writes into a buffer it is handed.
    var normed = tensor::empty();
    var projected = tensor::empty();
    var activated = tensor::empty();
    var probs = tensor::empty();

    tensor::layer_norm_rows_into(normed, h, 0.00001);
    tensor::linear_into(projected, normed, w2, b2);
    tensor::gelu_into(activated, projected);
    tensor::softmax_rows_into(probs, activated);

    print("--- destination-passing block ---");
    tensor::show(normed);
    tensor::show(projected);
    tensor::show(activated);
    tensor::show(probs);

    let total: f32 = tensor::sum_all(probs);
    print("probabilities sum to ", total);

    // Shape changes reuse the same buffer too.
    let m = tensor::from_slice([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let n = tensor::from_slice([3, 2], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    tensor::matmul_into(projected, m, n);
    tensor::show(projected);
    let transposed = tensor::transpose2(projected);
    tensor::show(transposed);
}
