/* tests/ffi_main.c -- a C host that calls the tensor package's exports.
 *
 * The point of the test is zero-copy: the arrays below are ordinary C/NumPy
 * memory, and the Goose side receives a {data, len} view of them. No Tensor is
 * constructed and nothing is copied.
 *
 *   sh tests/ffi_test.sh
 */

#include <math.h>
#include <stdio.h>
#include "ffi.h"

static int failures = 0;

static void check(const char *name, int ok) {
    if (ok) {
        printf("ok   %s\n", name);
    } else {
        printf("FAIL %s\n", name);
        failures++;
    }
}

int main(void) {
    goose_init(0, NULL);

    check("version", aig_version() == 1);

    float a[6] = {1, 2, 3, 4, 5, 6};
    float b[6] = {7, 8, 9, 10, 11, 12};
    float out[4] = {0, 0, 0, 0};
    int rc = aig_matmul_f32((sl_f32){a, 6}, (sl_f32){b, 6}, (sl_f32){out, 4}, 2, 3, 2);
    check("matmul rc", rc == 0);
    check("matmul [0,0] = 58", fabsf(out[0] - 58.0f) < 1e-4f);
    check("matmul [1,1] = 154", fabsf(out[3] - 154.0f) < 1e-4f);
    check("matmul rejects a short out", aig_matmul_f32((sl_f32){a, 6}, (sl_f32){b, 6},
        (sl_f32){out, 3}, 2, 3, 2) == -1);

    float x[4] = {1, 2, 3, 4};
    float normed[4] = {0, 0, 0, 0};
    check("layernorm rc", aig_layer_norm_rows_f32((sl_f32){x, 4},
        (sl_f32){normed, 4}, 4, 1e-5f) == 0);
    float mean = (normed[0] + normed[1] + normed[2] + normed[3]) / 4.0f;
    float ms = (normed[0] * normed[0] + normed[1] * normed[1]
        + normed[2] * normed[2] + normed[3] * normed[3]) / 4.0f;
    check("layernorm mean 0", fabsf(mean) < 1e-4f);
    check("layernorm mean square 1", fabsf(ms - 1.0f) < 1e-3f);

    float probs[2] = {0, 0};
    check("softmax rc", aig_softmax_rows_f32((sl_f32){x, 2},
        (sl_f32){probs, 2}, 2) == 0);
    check("softmax sums to 1", fabsf(probs[0] + probs[1] - 1.0f) < 1e-5f);

    float sum2[2] = {0, 0};
    check("root-file export", aig_probe_add((sl_f32){x, 2}, (sl_f32){x + 2, 2},
        (sl_f32){sum2, 2}) == 0 && fabsf(sum2[0] - 4.0f) < 1e-6f);

    printf("%d failed\n", failures);
    goose_exit();
    return failures ? 1 : 0;
}
