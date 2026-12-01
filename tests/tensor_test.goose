// tests/tensor_test.goose -- the tensor package's unit tests.
//
//   goose run tests/tensor_test.goose
//
// Every check prints `ok` or `FAIL`; the process exits non-zero if any failed,
// so CI and tests/run.sh can use the exit status alone.
//
// Goose note: a Tensor owns a growable buffer, and a growable may only be
// referenced through a named variable. That is why results are bound with
// `let` before being passed to another tensor function -- an expression's
// temporary cannot be borrowed.

import std;
import tensor from "../tensor";

var passed: i64 = 0;
var failed: i64 = 0;

fn check(name: u8[:], ok: bool) {
    if ok {
        passed += 1;
        print("ok   ", name);
    } else {
        failed += 1;
        print("FAIL ", name);
    }
}

fn near(a: f32, b: f32) -> bool {
    return abs(a - b) < 0.0001;
}

fn main() {
    // --- shape, strides, element access -------------------------------------
    var a = tensor::from_slice([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    check("numel", tensor::numel(a) == 6);
    check("rank", a.rank == 2);
    check("shape", a.shape[0] == 2 && a.shape[1] == 3);
    check("strides", a.strides[0] == 3 && a.strides[1] == 1);
    check("get2", tensor::get2(a, 1, 2) == 6.0);
    tensor::set2(a, 1, 2, 9.0);
    check("set2", tensor::get2(a, 1, 2) == 9.0);
    tensor::set2(a, 1, 2, 6.0);

    // --- constructors --------------------------------------------------------
    let ar = tensor::arange(4);
    let ar_expected = tensor::from_slice([4], [0.0, 1.0, 2.0, 3.0]);
    check("arange", tensor::allclose(ar, ar_expected, 0.0001));

    let e = tensor::eye(3);
    check("eye", tensor::get2(e, 0, 0) == 1.0 && tensor::get2(e, 0, 1) == 0.0
        && tensor::get2(e, 2, 2) == 1.0);

    let sc = tensor::scalar(3.5);
    check("scalar", tensor::numel(sc) == 1);

    // --- elementwise ---------------------------------------------------------
    let x = tensor::from_slice([2, 2], [1.0, 2.0, 3.0, 4.0]);
    let y = tensor::from_slice([2, 2], [10.0, 20.0, 30.0, 40.0]);

    let sum_xy = tensor::add(x, y);
    let sum_xy_expected = tensor::from_slice([2, 2], [11.0, 22.0, 33.0, 44.0]);
    check("add", tensor::allclose(sum_xy, sum_xy_expected, 0.0001));

    let sub_yx = tensor::sub(y, x);
    let sub_yx_expected = tensor::from_slice([2, 2], [9.0, 18.0, 27.0, 36.0]);
    check("sub", tensor::allclose(sub_yx, sub_yx_expected, 0.0001));

    let mul_xy = tensor::mul(x, y);
    let mul_xy_expected = tensor::from_slice([2, 2], [10.0, 40.0, 90.0, 160.0]);
    check("mul", tensor::allclose(mul_xy, mul_xy_expected, 0.0001));

    let div_yx = tensor::div(y, x);
    let div_yx_expected = tensor::from_slice([2, 2], [10.0, 10.0, 10.0, 10.0]);
    check("div", tensor::allclose(div_yx, div_yx_expected, 0.0001));

    let neg_x = tensor::neg(x);
    let neg_x_expected = tensor::from_slice([2, 2], [-1.0, -2.0, -3.0, -4.0]);
    check("neg", tensor::allclose(neg_x, neg_x_expected, 0.0001));

    let bias = tensor::from_slice([2], [100.0, 200.0]);
    let biased = tensor::add(x, bias);
    let biased_expected = tensor::from_slice([2, 2], [101.0, 202.0, 103.0, 204.0]);
    check("add bias broadcast", tensor::allclose(biased, biased_expected, 0.0001));

    let half = tensor::scalar(0.5);
    let shifted = tensor::add(x, half);
    let shifted_expected = tensor::from_slice([2, 2], [1.5, 2.5, 3.5, 4.5]);
    check("add scalar tensor", tensor::allclose(shifted, shifted_expected, 0.0001));

    let doubled = tensor::mul_scalar(x, 2.0);
    let doubled_expected = tensor::from_slice([2, 2], [2.0, 4.0, 6.0, 8.0]);
    check("mul_scalar", tensor::allclose(doubled, doubled_expected, 0.0001));

    // --- matmul --------------------------------------------------------------
    let m = tensor::from_slice([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let n = tensor::from_slice([3, 2], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let mm = tensor::matmul(m, n);
    let mm_expected = tensor::from_slice([2, 2], [58.0, 64.0, 139.0, 154.0]);
    check("matmul shape", mm.shape[0] == 2 && mm.shape[1] == 2);
    check("matmul values", tensor::allclose(mm, mm_expected, 0.0001));

    let row = tensor::from_slice([1, 3], [1.0, 1.0, 1.0]);
    let proj_bias = tensor::from_slice([2], [0.5, -0.5]);
    let proj = tensor::linear(row, n, proj_bias);
    let proj_expected = tensor::from_slice([1, 2], [27.5, 29.5]);
    check("linear", tensor::allclose(proj, proj_expected, 0.0001));

    let d1 = tensor::from_slice([3], [1.0, 2.0, 3.0]);
    let d2 = tensor::from_slice([3], [4.0, 5.0, 6.0]);
    check("dot", tensor::dot(d1, d2) == 32.0);

    // --- shape changes -------------------------------------------------------
    let tr = tensor::transpose2(m);
    check("transpose2 shape", tr.shape[0] == 3 && tr.shape[1] == 2);
    check("transpose2 values", tensor::get2(tr, 2, 1) == 6.0);

    let reshaped = tensor::reshape(m, [3, 2]);
    check("reshape", tensor::get2(reshaped, 1, 0) == 3.0);

    let flat = tensor::flatten(m);
    check("flatten", flat.rank == 1 && tensor::numel(flat) == 6);

    // --- reductions ----------------------------------------------------------
    let g = tensor::from_slice([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    check("sum_all", tensor::sum_all(g) == 21.0);
    check("mean_all", tensor::mean_all(g) == 3.5);
    check("max_all", tensor::max_all(g) == 6.0);
    check("argmax_all", tensor::argmax_all(g) == 5);

    let sums = tensor::sum_rows(g);
    let sums_expected = tensor::from_slice([2], [6.0, 15.0]);
    check("sum_rows", tensor::allclose(sums, sums_expected, 0.0001));

    let means = tensor::mean_rows(g);
    let means_expected = tensor::from_slice([2], [2.0, 5.0]);
    check("mean_rows", tensor::allclose(means, means_expected, 0.0001));

    let maxes = tensor::max_rows(g);
    let maxes_expected = tensor::from_slice([2], [3.0, 6.0]);
    check("max_rows", tensor::allclose(maxes, maxes_expected, 0.0001));

    // --- softmax and normalization -------------------------------------------
    let sm = tensor::softmax_rows(g);
    let sm_sums = tensor::sum_rows(sm);
    let ones2 = tensor::ones([2]);
    check("softmax rows sum to 1", tensor::allclose(sm_sums, ones2, 0.0001));
    check("softmax is monotonic", tensor::get2(sm, 0, 2) > tensor::get2(sm, 0, 0));

    let ln = tensor::layer_norm_rows(g, 0.00001);
    let ln_means = tensor::mean_rows(ln);
    let zeros2 = tensor::zeros([2]);
    check("layernorm mean is 0", tensor::allclose(ln_means, zeros2, 0.0001));
    let ln_sq = tensor::mul(ln, ln);
    let ln_var = tensor::mean_rows(ln_sq);
    check("layernorm variance is 1", tensor::allclose(ln_var, ones2, 0.0001));

    let rn = tensor::rms_norm_rows(g, 0.00001);
    let rn_sq = tensor::mul(rn, rn);
    let rn_ms = tensor::mean_rows(rn_sq);
    check("rmsnorm mean square is 1", tensor::allclose(rn_ms, ones2, 0.0001));

    let unit_w = tensor::ones([3]);
    let weighted_rn = tensor::rms_norm_weighted_rows(g, unit_w, 0.00001);
    check("rmsnorm weighted by ones matches plain", tensor::allclose(weighted_rn, rn, 0.0001));

    let twice_w = tensor::from_slice([3], [2.0, 2.0, 2.0]);
    let doubled_rn = tensor::rms_norm_weighted_rows(g, twice_w, 0.00001);
    let doubled_rn_expected = tensor::mul_scalar(rn, 2.0);
    check("rmsnorm weighted doubles", tensor::allclose(doubled_rn, doubled_rn_expected, 0.0001));

    // matvec: one vector through a weight matrix
    let mv_w = tensor::from_slice([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mv_x = tensor::from_slice([3], [1.0, 1.0, 1.0]);
    let mv = tensor::matvec(mv_w, mv_x);
    let mv_expected = tensor::from_slice([2], [6.0, 15.0]);
    check("matvec", tensor::allclose(mv, mv_expected, 0.0001));

    // --- activations ---------------------------------------------------------
    let z = tensor::from_slice([3], [-1.0, 0.0, 2.0]);
    let relu_z = tensor::relu(z);
    let relu_expected = tensor::from_slice([3], [0.0, 0.0, 2.0]);
    check("relu", tensor::allclose(relu_z, relu_expected, 0.0001));

    let sig = tensor::sigmoid(z);
    check("sigmoid(0)", near(tensor::get1(sig, 1), 0.5));

    let gelu_z = tensor::gelu(z);
    check("gelu(0)", near(tensor::get1(gelu_z, 1), 0.0));
    check("gelu(-1) is small", tensor::get1(gelu_z, 0) < 0.0);

    let silu_z = tensor::silu(z);
    check("silu(0)", near(tensor::get1(silu_z, 1), 0.0));
    check("silu(2) ~ 1.7616", near(tensor::get1(silu_z, 2), 1.7615942));

    // --- destination-passing and the raw kernel seam -------------------------
    var buf = tensor::empty();
    tensor::add_into(buf, x, y);
    let add_into_expected = tensor::from_slice([2, 2], [11.0, 22.0, 33.0, 44.0]);
    check("add_into reuses an empty destination", tensor::allclose(buf, add_into_expected, 0.0001));

    // The same buffer takes a different shape without a new allocation.
    tensor::matmul_into(buf, m, n);
    check("matmul_into reshapes a reused destination", buf.shape[0] == 2
        && buf.shape[1] == 2 && tensor::get2(buf, 1, 1) == 154.0);

    tensor::linear_into(buf, row, n, proj_bias);
    let linear_into_expected = tensor::from_slice([1, 2], [27.5, 29.5]);
    check("linear_into", tensor::allclose(buf, linear_into_expected, 0.0001));

    var raw = tensor::zeros([4]);
    tensor::matmul_into_raw(raw.data[..], m.data[..], n.data[..], 2, 3, 2);
    check("matmul_into_raw", tensor::get1(raw, 3) == 154.0);

    var sm_buf = tensor::empty();
    tensor::softmax_rows_into(sm_buf, g);
    let sm_buf_sums = tensor::sum_rows(sm_buf);
    check("softmax_rows_into", tensor::allclose(sm_buf_sums, ones2, 0.0001));

    // --- comparison ----------------------------------------------------------
    let almost_x = tensor::from_slice([2, 2], [1.0, 2.0, 3.0, 4.1]);
    check("allclose detects mismatch", !tensor::allclose(x, almost_x, 0.0001));
    check("allclose detects rank mismatch", !tensor::allclose(x, flat, 0.0001));

    print(passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
