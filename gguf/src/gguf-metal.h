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

/* Several projections of the same activation in one command buffer, which is
 * one round trip instead of n. The caller keeps the bias adds. Returns 1 when
 * every projection ran on the GPU; on 0 nothing is valid and the caller must
 * redo the whole group on the CPU. */
int aig_metal_linear_multi(int n, const void *const *w, const uint32_t *type,
                           const int64_t *row_bytes, const int64_t *rows,
                           int64_t cols, const float *x, float *const *dst);

/* Release the cached weight buffers and pipelines. */
void aig_metal_reset(void);

/* ---- GPU-resident token ------------------------------------------------ *
 * The per-projection calls above pay one command-buffer round trip each,
 * which on this machine costs more than the dot it submits. This group keeps
 * the whole token on the GPU instead: a workspace the CPU can also see
 * (shared memory), one command buffer per token, and attention included.
 * A "handle" is a float offset into that workspace. */
int   aig_metal_gpu_begin(void);
int   aig_metal_gpu_end(void);
int64_t aig_metal_ws_alloc(int64_t n_floats);   /* -1 when the GPU is off */
void *aig_metal_ws_ptr(int64_t handle);
int64_t aig_metal_gpu_kv_new(int64_t n_layer, int64_t ctx, int64_t kv_dim,
                             int64_t n_kv);
int   aig_metal_gpu_kv_reset(int64_t kv);
int   aig_metal_gpu_linear(const void *w, uint32_t type, int64_t row_bytes,
                           int64_t cols, int64_t rows, const float *bias,
                           int64_t src, int64_t dst);
int   aig_metal_gpu_linear_acc(const void *w, uint32_t type,
                               int64_t row_bytes, int64_t cols, int64_t rows,
                               int64_t src, int64_t dst, int64_t res);
int   aig_metal_gpu_norm(const float *w, int64_t src, int64_t dst, int64_t n,
                         float eps);
int   aig_metal_gpu_rope(int64_t x, int64_t heads, int64_t hd, int64_t cosh,
                         int64_t sinh, float scale);
int   aig_metal_gpu_attn(int64_t kv, int64_t layer, int64_t q, int64_t k,
                         int64_t v, int64_t out, int64_t scores, int64_t pos,
                         int64_t nh, int64_t nkv, int64_t hd);
int   aig_metal_gpu_silu_mul(int64_t g, int64_t u, int64_t n);
int   aig_metal_gpu_add(int64_t a, int64_t b, int64_t n);

#ifdef __cplusplus
}
#endif

#endif
