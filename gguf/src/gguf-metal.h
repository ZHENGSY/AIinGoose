/* The Metal backend for the quantised GEMV, used by aig_gguf_linear.
 *
 * Compiled only on Apple (see CMakeLists.txt). Every function is safe to call
 * when Metal is unavailable: aig_metal_ready() returns 0 and aig_metal_linear()
 * returns 0, so the caller keeps the CPU kernel as the reference path.
 */
#ifndef AIG_GGUF_METAL_H
#define AIG_GGUF_METAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 once a Metal device, queue and the GEMV pipelines are ready. */
int aig_metal_ready(void);

/* GPU GEMV of one projection: dst[r] = dot(w_row_r, x) for r in [0, rows).
 * w       first byte of the weight tensor (row-major, row_bytes per row)
 * type    ggml type id (F32 = 0, Q8_0 = 8 for now)
 * cols    x length; rows  dst length; row_bytes  bytes per weight row
 * Returns 1 when the GPU produced dst, 0 to fall back to the CPU kernel. */
int aig_metal_linear(const void *w, uint32_t type, int64_t row_bytes,
                     int64_t cols, int64_t rows, const float *x, float *dst);

/* Release the cached weight buffers and pipelines. */
void aig_metal_reset(void);

#ifdef __cplusplus
}
#endif

#endif
