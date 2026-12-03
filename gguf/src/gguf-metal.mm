/* Metal backend: quantised GEMV. See gguf-metal.h for the contract.
 *
 * This file is Objective-C++ so it can hold MTLDevice / MTLBuffer handles and
 * compile the MSL kernels at runtime with newLibraryWithSource:. That keeps the
 * build free of an offline metal compiler while still running on the GPU.
 *
 * One simdgroup (32 lanes) reduces one output row: lane l owns column l of
 * every 32-wide group inside the row, so the weight bytes it reads are
 * contiguous and the dequantised value multiplies the activation at the same
 * index. The 32 partial sums collapse with simd_sum. That is the shape the
 * quantised layouts want -- Q4_K's nibble pairs, Q6_K's four 32-value strips
 * and Q8_0's 32-byte blocks all line up with the lanes.
 *
 * Memory model: weights are copied into a MTLBuffer once (cached by pointer);
 * the activation and output use one reusable shared buffer each. Each call is a
 * command buffer that is waited on, so results are ready when we return.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gguf-metal.h"

#define GGUF_F32_  0u
#define GGUF_F16_  1u
#define GGUF_Q4_0_ 2u
#define GGUF_Q5_0_ 6u
#define GGUF_Q8_0_ 8u
#define GGUF_Q4_K_ 12u
#define GGUF_Q6_K_ 14u

#define LANES 32
/* 4 simdgroups per threadgroup, one row each. */
#define ROWS_PER_TG 4
#define TG_THREADS 128

static const char *kMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"#define LANES 32\n"
"#define RPT 4\n"
"\n"
"static inline float h2f(ushort u) { return float(as_type<half>(u)); }\n"
"\n"
"// lane stride over a row of 32-value blocks: byte b is column b of the block\n"
"kernel void gemv_q8_0(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      constant int &rows [[buffer(5)]],\n"
"                      device const float *bias [[buffer(6)]],\n"
"                      constant int &has_bias [[buffer(7)]],\n"
"                      device const float *res [[buffer(8)]],\n"
"                      constant int &has_res [[buffer(9)]],\n"
"                      uint tg [[threadgroup_position_in_grid]],\n"
"                      uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nb = cols / 32;\n"
"    float acc = 0.0f;\n"
"    for (int b = lane; b < nb; b += LANES) {\n"
"        device const uchar *blk = row + b * 34;\n"
"        float d = h2f(ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        device const char *q = (device const char *)(blk + 2);\n"
"        device const float *xb = x + b * 32;\n"
"        float a = 0.0f;\n"
"        for (int i = 0; i < 32; i++) { a += float(q[i]) * xb[i]; }\n"
"        acc += d * a;\n"
"    }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"kernel void gemv_q4_0(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      constant int &rows [[buffer(5)]],\n"
"                      device const float *bias [[buffer(6)]],\n"
"                      constant int &has_bias [[buffer(7)]],\n"
"                      device const float *res [[buffer(8)]],\n"
"                      constant int &has_res [[buffer(9)]],\n"
"                      uint tg [[threadgroup_position_in_grid]],\n"
"                      uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nb = cols / 32;\n"
"    float acc = 0.0f;\n"
"    for (int b = lane; b < nb; b += LANES) {\n"
"        device const uchar *blk = row + b * 18;\n"
"        float d = h2f(ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        device const uchar *qs = blk + 2;\n"
"        device const float *xb = x + b * 32;\n"
"        float a = 0.0f;\n"
"        for (int i = 0; i < 16; i++) {\n"
"            uchar byte = qs[i];\n"
"            a += float((byte & 0x0F) - 8) * xb[i] +\n"
"                 float((byte >> 4) - 8) * xb[i + 16];\n"
"        }\n"
"        acc += d * a;\n"
"    }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"// 5-bit values: 4 low bits in qs, the fifth in the 4 qh bytes, biased by 16.\n"
"kernel void gemv_q5_0(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      constant int &rows [[buffer(5)]],\n"
"                      device const float *bias [[buffer(6)]],\n"
"                      constant int &has_bias [[buffer(7)]],\n"
"                      device const float *res [[buffer(8)]],\n"
"                      constant int &has_res [[buffer(9)]],\n"
"                      uint tg [[threadgroup_position_in_grid]],\n"
"                      uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nb = cols / 32;\n"
"    // One lane per 32-value block, not one value per lane: each lane reads\n"
"    // its block once (contiguous bytes, no redundant header loads), and the\n"
"    // 32 lane partials collapse with simd_sum.\n"
"    float acc = 0.0f;\n"
"    for (int b = lane; b < nb; b += LANES) {\n"
"        device const uchar *blk = row + b * 22;\n"
"        float d = h2f(ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        uint qh = uint(blk[2]) | (uint(blk[3]) << 8) |\n"
"                  (uint(blk[4]) << 16) | (uint(blk[5]) << 24);\n"
"        device const uchar *qs = blk + 6;\n"
"        device const float *xb = x + b * 32;\n"
"        float a = 0.0f;\n"
"        for (int v = 0; v < 16; v++) {\n"
"            uchar byte = qs[v];\n"
"            int lo = int(byte & 0x0F) | (int((qh >> v) & 1) << 4);\n"
"            int hi = int(byte >> 4) | (int((qh >> (v + 16)) & 1) << 4);\n"
"            a += float(lo - 16) * xb[v] + float(hi - 16) * xb[v + 16];\n"
"        }\n"
"        acc += d * a;\n"
"    }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"// 8 sub-blocks of 32 values share 4 pairs of 6-bit scale/min in 12 bytes.\n"
"static inline void scale_min_k4(int j, device const uchar *sc,\n"
"                                thread uint &d, thread uint &m) {\n"
"    if (j < 4) {\n"
"        d = uint(sc[j]) & 63u;\n"
"        m = uint(sc[j + 4]) & 63u;\n"
"    } else {\n"
"        d = (uint(sc[j + 4]) & 15u) | ((uint(sc[j - 4]) >> 6) << 4);\n"
"        m = (uint(sc[j + 4]) >> 4) | ((uint(sc[j]) >> 6) << 4);\n"
"    }\n"
"}\n"
"\n"
"kernel void gemv_q4_k(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      constant int &rows [[buffer(5)]],\n"
"                      device const float *bias [[buffer(6)]],\n"
"                      constant int &has_bias [[buffer(7)]],\n"
"                      device const float *res [[buffer(8)]],\n"
"                      constant int &has_res [[buffer(9)]],\n"
"                      uint tg [[threadgroup_position_in_grid]],\n"
"                      uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nblk = cols / 256;\n"
"    float acc = 0.0f;\n"
"    for (int b = lane; b < nblk; b += LANES) {\n"
"        device const uchar *blk = row + b * 144;\n"
"        float d = h2f(ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        float dmin = h2f(ushort(blk[2]) | (ushort(blk[3]) << 8));\n"
"        device const uchar *sc = blk + 4;\n"
"        device const uchar *qs = blk + 16;\n"
"        device const float *xb = x + b * 256;\n"
"        float a = 0.0f;\n"
"        for (int p = 0; p < 4; p++) {\n"
"            uint s0, m0, s1, m1;\n"
"            scale_min_k4(2 * p, sc, s0, m0);\n"
"            scale_min_k4(2 * p + 1, sc, s1, m1);\n"
"            float ds0 = d * float(s0), ds1 = d * float(s1);\n"
"            float dm0 = dmin * float(m0), dm1 = dmin * float(m1);\n"
"            for (int i = 0; i < 32; i++) {\n"
"                uchar byte = qs[p * 32 + i];\n"
"                float v0 = ds0 * float(byte & 0x0F) - dm0;\n"
"                float v1 = ds1 * float(byte >> 4) - dm1;\n"
"                a += v0 * xb[p * 64 + i] + v1 * xb[p * 64 + 32 + i];\n"
"            }\n"
"        }\n"
"        acc += a;\n"
"    }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"// 256 values: ql[128], qh[64], int8 scales[16], f16 d at 208. Each 128-value\n"
"// half is four 32-value strips of 6-bit values, biased by 32.\n"
"kernel void gemv_q6_k(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      constant int &rows [[buffer(5)]],\n"
"                      device const float *bias [[buffer(6)]],\n"
"                      constant int &has_bias [[buffer(7)]],\n"
"                      device const float *res [[buffer(8)]],\n"
"                      constant int &has_res [[buffer(9)]],\n"
"                      uint tg [[threadgroup_position_in_grid]],\n"
"                      uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nblk = cols / 256;\n"
"    float acc = 0.0f;\n"
"    for (int b = lane; b < nblk; b += LANES) {\n"
"        device const uchar *blk = row + b * 210;\n"
"        float d = h2f(ushort(blk[208]) | (ushort(blk[209]) << 8));\n"
"        device const uchar *ql = blk;\n"
"        device const uchar *qh = blk + 128;\n"
"        device const char *sc = (device const char *)(blk + 192);\n"
"        device const float *xb = x + b * 256;\n"
"        float a = 0.0f;\n"
"        for (int hh = 0; hh < 2; hh++) {\n"
"            device const uchar *qlh = ql + hh * 64;\n"
"            device const uchar *qhh = qh + hh * 32;\n"
"            device const float *xh = xb + hh * 128;\n"
"            for (int i = 0; i < 32; i++) {\n"
"                int is = i / 16;\n"
"                uchar b0 = qlh[i];\n"
"                uchar b1 = qlh[i + 32];\n"
"                uchar hb = qhh[i];\n"
"                int q1 = int((b0 & 0x0F) | (((hb >> 0) & 3) << 4)) - 32;\n"
"                int q2 = int((b1 & 0x0F) | (((hb >> 2) & 3) << 4)) - 32;\n"
"                int q3 = int((b0 >> 4) | (((hb >> 4) & 3) << 4)) - 32;\n"
"                int q4 = int((b1 >> 4) | (((hb >> 6) & 3) << 4)) - 32;\n"
"                float dsc1 = d * float(sc[hh * 8 + is]);\n"
"                float dsc2 = d * float(sc[hh * 8 + is + 2]);\n"
"                float dsc3 = d * float(sc[hh * 8 + is + 4]);\n"
"                float dsc4 = d * float(sc[hh * 8 + is + 6]);\n"
"                a += dsc1 * float(q1) * xh[i];\n"
"                a += dsc2 * float(q2) * xh[i + 32];\n"
"                a += dsc3 * float(q3) * xh[i + 64];\n"
"                a += dsc4 * float(q4) * xh[i + 96];\n"
"            }\n"
"        }\n"
"        acc += a;\n"
"    }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"kernel void gemv_f32(device const float *w [[buffer(0)]],\n"
"                     device const float *x [[buffer(1)]],\n"
"                     device float *out [[buffer(2)]],\n"
"                     constant int &cols [[buffer(3)]],\n"
"                     constant int &row_bytes [[buffer(4)]],\n"
"                     constant int &rows [[buffer(5)]],\n"
"                     device const float *bias [[buffer(6)]],\n"
"                     constant int &has_bias [[buffer(7)]],\n"
"                     device const float *res [[buffer(8)]],\n"
"                     constant int &has_res [[buffer(9)]],\n"
"                     uint tg [[threadgroup_position_in_grid]],\n"
"                     uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const float *row =\n"
"        (device const float *)((device const uchar *)w +\n"
"                               (ulong)r * (ulong)row_bytes);\n"
"    float acc = 0.0f;\n"
"    for (int i = lane; i < cols; i += LANES) { acc += row[i] * x[i]; }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"kernel void gemv_f16(device const uchar *w [[buffer(0)]],\n"
"                     device const float *x [[buffer(1)]],\n"
"                     device float *out [[buffer(2)]],\n"
"                     constant int &cols [[buffer(3)]],\n"
"                     constant int &row_bytes [[buffer(4)]],\n"
"                     constant int &rows [[buffer(5)]],\n"
"                     device const float *bias [[buffer(6)]],\n"
"                     constant int &has_bias [[buffer(7)]],\n"
"                     device const float *res [[buffer(8)]],\n"
"                     constant int &has_res [[buffer(9)]],\n"
"                     uint tg [[threadgroup_position_in_grid]],\n"
"                     uint ti [[thread_index_in_threadgroup]]) {\n"
"    int r = int(tg) * RPT + int(ti) / LANES;\n"
"    int lane = int(ti) & (LANES - 1);\n"
"    if (r >= rows) { return; }\n"
"    device const half *row =\n"
"        (device const half *)((device const uchar *)w +\n"
"                              (ulong)r * (ulong)row_bytes);\n"
"    float acc = 0.0f;\n"
"    for (int i = lane; i < cols; i += LANES) { acc += float(row[i]) * x[i]; }\n"
"    float s = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = s;\n"
"        if (has_bias) { v += bias[r]; }\n"
"        if (has_res) { v += res[r]; }\n"
"        out[r] = v;\n"
"    }\n"
"}\n"
;

/* Kernels for the GPU-resident token. The activations are float4-aligned
 * offsets into one shared workspace buffer, so the CPU can read the logits and
 * write cos/sin without a copy. */
static const char *kGPUKernels =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"static inline float h2f(ushort u) { return float(as_type<half>(u)); }\n"
"\n"
"kernel void rmsnorm(device const float *x [[buffer(0)]],\n"
"                    device const float *w [[buffer(1)]],\n"
"                    device float *y [[buffer(2)]],\n"
"                    constant int &n [[buffer(3)]],\n"
"                    constant float &eps [[buffer(4)]],\n"
"                    uint tid [[thread_index_in_threadgroup]],\n"
"                    uint tpg [[threads_per_threadgroup]]) {\n"
"    uint lane = tid & 31;\n"
"    uint sid = tid >> 5;\n"
"    uint nsg = tpg >> 5;\n"
"    float ss = 0.0f;\n"
"    for (int i = int(tid); i < n; i += int(tpg)) { ss += x[i] * x[i]; }\n"
"    ss = simd_sum(ss);\n"
"    threadgroup float red[8];\n"
"    if (lane == 0) { red[sid] = ss; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sid == 0) {\n"
"        float v = (lane < nsg) ? red[lane] : 0.0f;\n"
"        v = simd_sum(v);\n"
"        if (lane == 0) { red[0] = v; }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = 1.0f / sqrt(red[0] / float(n) + eps);\n"
"    for (int i = int(tid); i < n; i += int(tpg)) { y[i] = x[i] * inv * w[i]; }\n"
"}\n"
"\n"
"kernel void rope(device float *x [[buffer(0)]],\n"
"                 device const float *cs [[buffer(1)]],\n"
"                 device const float *sn [[buffer(2)]],\n"
"                 constant int &heads [[buffer(3)]],\n"
"                 constant int &hd [[buffer(4)]],\n"
"                 constant float &scale [[buffer(5)]],\n"
"                 uint gid [[thread_position_in_grid]]) {\n"
"    int hh = hd >> 1;\n"
"    if (gid >= uint(heads * hh)) { return; }\n"
"    int h = int(gid) / hh, i = int(gid) % hh;\n"
"    int b = h * hd + i;\n"
"    float x0 = x[b], x1 = x[b + hh];\n"
"    float c = cs[i], s = sn[i];\n"
"    x[b] = (x0 * c - x1 * s) * scale;\n"
"    x[b + hh] = (x0 * s + x1 * c) * scale;\n"
"}\n"
"\n"
"kernel void add_vec(device float *y [[buffer(0)]],\n"
"                    device const float *b [[buffer(1)]],\n"
"                    constant int &n [[buffer(2)]],\n"
"                    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < uint(n)) { y[gid] += b[gid]; }\n"
"}\n"
"\n"
"kernel void silu_mul(device float *g [[buffer(0)]],\n"
"                     device const float *u [[buffer(1)]],\n"
"                     constant int &n [[buffer(2)]],\n"
"                     uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < uint(n)) {\n"
"        float v = g[gid];\n"
"        g[gid] = v / (1.0f + exp(-v)) * u[gid];\n"
"    }\n"
"}\n"
"\n"
"// K/V live head-major: [layer][kv head][pos][dim], f16.\n"
"kernel void kv_write(device half *kc [[buffer(0)]],\n"
"                     device half *vc [[buffer(1)]],\n"
"                     device const float *ks [[buffer(2)]],\n"
"                     device const float *vs [[buffer(3)]],\n"
"                     constant int &kv_dim [[buffer(4)]],\n"
"                     constant int &hd [[buffer(5)]],\n"
"                     constant int &ctx [[buffer(6)]],\n"
"                     constant int &nkv [[buffer(7)]],\n"
"                     constant int &layer [[buffer(8)]],\n"
"                     constant int &pos [[buffer(9)]],\n"
"                     uint gid [[thread_position_in_grid]]) {\n"
"    if (gid >= uint(kv_dim)) { return; }\n"
"    int h = int(gid) / hd, d = int(gid) % hd;\n"
"    ulong o = ((ulong)layer * ulong(nkv) + ulong(h)) * ulong(ctx) * ulong(hd)\n"
"            + ulong(pos) * ulong(hd) + ulong(d);\n"
"    kc[o] = half(ks[gid]);\n"
"    vc[o] = half(vs[gid]);\n"
"}\n"
"\n"
"// One thread per (query head, position): nh*(pos+1) threads, not nh\n"
"// threadgroups. The whole grid would otherwise sit on 14 cores and expose\n"
"// the per-score latency.\n"
"kernel void attn_dots(device const float *q [[buffer(0)]],\n"
"                      device const half *kc [[buffer(1)]],\n"
"                      device float *sc [[buffer(2)]],\n"
"                      constant int &hd [[buffer(3)]],\n"
"                      constant int &ctx [[buffer(4)]],\n"
"                      constant int &nkv [[buffer(5)]],\n"
"                      constant int &layer [[buffer(6)]],\n"
"                      constant int &pos [[buffer(7)]],\n"
"                      constant int &group [[buffer(8)]],\n"
"                      constant int &total [[buffer(9)]],\n"
"                      uint gid [[thread_position_in_grid]]) {\n"
"    if (int(gid) >= total) { return; }\n"
"    int n = pos + 1;\n"
"    int h = int(gid) / n;\n"
"    int j = int(gid) - h * n;\n"
"    int kvh = h / group;\n"
"    device const float *qh = q + h * hd;\n"
"    device const half *kb = kc +\n"
"        ((ulong)layer * ulong(nkv) + ulong(kvh)) * ulong(ctx) * ulong(hd)\n"
"        + ulong(j) * ulong(hd);\n"
"    float s = 0.0f;\n"
"    for (int d = 0; d < hd; d++) { s += qh[d] * float(kb[d]); }\n"
"    sc[(ulong)h * ulong(ctx) + ulong(j)] = s;\n"
"}\n"
"\n"
"kernel void attn_softmax(device float *sc [[buffer(0)]],\n"
"                         constant int &ctx [[buffer(1)]],\n"
"                         constant int &pos [[buffer(2)]],\n"
"                         uint tg [[threadgroup_position_in_grid]],\n"
"                         uint lane [[thread_index_in_threadgroup]]) {\n"
"    device float *s = sc + (ulong)tg * ulong(ctx);\n"
"    int n = pos + 1;\n"
"    float m = -1e30f;\n"
"    for (int j = int(lane); j < n; j += 32) { m = max(m, s[j]); }\n"
"    m = simd_max(m);\n"
"    float sum = 0.0f;\n"
"    for (int j = int(lane); j < n; j += 32) {\n"
"        float e = exp(s[j] - m);\n"
"        s[j] = e;\n"
"        sum += e;\n"
"    }\n"
"    sum = simd_sum(sum);\n"
"    float inv = 1.0f / sum;\n"
"    for (int j = int(lane); j < n; j += 32) { s[j] *= inv; }\n"
"}\n"
"\n"
"// Split the position loop across rsplit threads per output dim so the 14\n"
"// heads do not leave the GPU idle; the partial sums reduce in shared memory.\n"
"kernel void attn_accum(device const float *sc [[buffer(0)]],\n"
"                       device const half *vc [[buffer(1)]],\n"
"                       device float *out [[buffer(2)]],\n"
"                       constant int &hd [[buffer(3)]],\n"
"                       constant int &ctx [[buffer(4)]],\n"
"                       constant int &nkv [[buffer(5)]],\n"
"                       constant int &layer [[buffer(6)]],\n"
"                       constant int &pos [[buffer(7)]],\n"
"                       constant int &group [[buffer(8)]],\n"
"                       constant int &rsplit [[buffer(9)]],\n"
"                       uint tg [[threadgroup_position_in_grid]],\n"
"                       uint tid [[thread_index_in_threadgroup]]) {\n"
"    int h = int(tg);\n"
"    int kvh = h / group;\n"
"    int n = pos + 1;\n"
"    device const float *s = sc + (ulong)h * ulong(ctx);\n"
"    device const half *vb = vc +\n"
"        ((ulong)layer * ulong(nkv) + ulong(kvh)) * ulong(ctx) * ulong(hd);\n"
"    int d = int(tid) % hd;\n"
"    int r = int(tid) / hd;\n"
"    int chunk = (n + rsplit - 1) / rsplit;\n"
"    int lo = r * chunk;\n"
"    int hi = min(n, lo + chunk);\n"
"    float a = 0.0f;\n"
"    for (int j = lo; j < hi; j++) {\n"
"        a += s[j] * float(vb[ulong(j) * ulong(hd) + ulong(d)]);\n"
"    }\n"
"    threadgroup float part[1024];\n"
"    part[int(tid)] = a;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (r == 0) {\n"
"        float sum = a;\n"
"        for (int rr = 1; rr < rsplit; rr++) { sum += part[d + rr * hd]; }\n"
"        out[h * hd + d] = sum;\n"
"    }\n"
"}\n";

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipe_f32, g_pipe_f16, g_pipe_q4_0,
    g_pipe_q5_0, g_pipe_q4_k, g_pipe_q6_k, g_pipe_q8;
/* GPU-resident token kernels. */
static id<MTLComputePipelineState> g_pi_norm, g_pi_rope, g_pi_add, g_pi_silu,
    g_pi_kv, g_pi_dots, g_pi_soft, g_pi_accum;

/* Workspace and the one command buffer a token is encoded into. */
static id<MTLBuffer> g_ws;
static int64_t g_ws_cap_floats, g_ws_used;
static id<MTLCommandBuffer> g_cb;
static id<MTLComputeCommandEncoder> g_enc;
static int g_in_frame;

typedef struct {
    int64_t n_layer, ctx, kv_dim, n_kv, hd;
    int64_t k_off, v_off;   /* float offsets into the workspace */
} GpuKv;
static GpuKv g_gkv[4];
static int g_n_gkv;
static int g_state; /* 0 = untried, 1 = ready, -1 = unavailable */
/* AIG_METAL_TYPES=8,14 restricts the GPU to those ggml types (diagnostics). */
static unsigned long long g_type_mask = ~0ull;

/* Weight buffers, cached by tensor data pointer so each is uploaded once. */
typedef struct {
    const void *key;
    id<MTLBuffer> buf;
} weight_entry;
static weight_entry g_wcache[2048];
static int g_nwcache;

/* Reused activation / output buffers. */
static id<MTLBuffer> g_xbuf;
static id<MTLBuffer> g_obuf;
static size_t g_xcap;
static size_t g_ocap;

/* Diagnostics: AIG_METAL_STATS=1 prints the split between kernel time and the
 * commit/wait round trip, which is what decides whether fusing calls pays. */
static double g_stat_gpu_ns, g_stat_wall_ns;
static long   g_stat_calls;

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib,
        const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:
        [NSString stringWithUTF8String:name]];
    if (fn == nil) { return nil; }
    return [g_dev newComputePipelineStateWithFunction:fn error:&err];
}

int aig_metal_ready(void) {
    if (g_state != 0) { return g_state > 0; }
    /* Opt-in for now: the per-call sync still costs more than the CPU saves on
     * small checkpoints. Enable with AIG_METAL=1; AIG_NO_METAL wins. */
    if (getenv("AIG_METAL") == NULL || getenv("AIG_NO_METAL") != NULL) {
        g_state = -1; return 0;
    }

    g_dev = MTLCreateSystemDefaultDevice();
    if (g_dev == nil) { g_state = -1; return 0; }
    g_queue = [g_dev newCommandQueue];
    if (g_queue == nil) { g_state = -1; return 0; }

    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev
        newLibraryWithSource:[NSString stringWithUTF8String:kMSL]
                     options:nil
                       error:&err];
    if (lib == nil) {
        fprintf(stderr, "gguf metal: library: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        g_state = -1; return 0;
    }
    g_pipe_f32  = make_pipe(lib, "gemv_f32");
    g_pipe_f16  = make_pipe(lib, "gemv_f16");
    g_pipe_q4_0 = make_pipe(lib, "gemv_q4_0");
    g_pipe_q5_0 = make_pipe(lib, "gemv_q5_0");
    g_pipe_q4_k = make_pipe(lib, "gemv_q4_k");
    g_pipe_q6_k = make_pipe(lib, "gemv_q6_k");
    g_pipe_q8   = make_pipe(lib, "gemv_q8_0");
    if (g_pipe_f32 == nil || g_pipe_f16 == nil || g_pipe_q4_0 == nil ||
            g_pipe_q5_0 == nil || g_pipe_q4_k == nil || g_pipe_q6_k == nil ||
            g_pipe_q8 == nil) {
        fprintf(stderr, "gguf metal: pipeline: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        g_state = -1; return 0;
    }

    id<MTLLibrary> lib2 = [g_dev
        newLibraryWithSource:[NSString stringWithUTF8String:kGPUKernels]
                     options:nil
                       error:&err];
    if (lib2 == nil) {
        fprintf(stderr, "gguf metal: token library: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        g_state = -1; return 0;
    }
    g_pi_norm  = make_pipe(lib2, "rmsnorm");
    g_pi_rope  = make_pipe(lib2, "rope");
    g_pi_add   = make_pipe(lib2, "add_vec");
    g_pi_silu  = make_pipe(lib2, "silu_mul");
    g_pi_kv    = make_pipe(lib2, "kv_write");
    g_pi_dots  = make_pipe(lib2, "attn_dots");
    g_pi_soft  = make_pipe(lib2, "attn_softmax");
    g_pi_accum = make_pipe(lib2, "attn_accum");
    if (g_pi_norm == nil || g_pi_rope == nil || g_pi_add == nil ||
            g_pi_silu == nil || g_pi_kv == nil || g_pi_dots == nil ||
            g_pi_soft == nil || g_pi_accum == nil) {
        fprintf(stderr, "gguf metal: token pipeline: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        g_state = -1; return 0;
    }
    g_state = 1;
    if (getenv("AIG_METAL_TYPES") != NULL) {
        g_type_mask = 0;
        const char *p = getenv("AIG_METAL_TYPES");
        while (*p) {
            int t = atoi(p);
            if (t >= 0 && t < 64) { g_type_mask |= 1ull << t; }
            while (*p && *p != ',') { p++; }
            if (*p == ',') { p++; }
        }
    }
    fprintf(stderr, "gguf metal: ready on %s\n",
            [[g_dev name] UTF8String]);
    return 1;
}

static id<MTLBuffer> weight_buffer(const void *w, size_t len) {
    for (int i = 0; i < g_nwcache; i++) {
        if (g_wcache[i].key == w) { return g_wcache[i].buf; }
    }
    id<MTLBuffer> b = [g_dev newBufferWithBytes:w
                                         length:len
                                        options:MTLResourceStorageModeShared];
    if (b == nil) { return nil; }
    if (g_nwcache < 2048) {
        g_wcache[g_nwcache].key = w;
        g_wcache[g_nwcache].buf = b;
        g_nwcache++;
    }
    return b;
}

static id<MTLBuffer> grow_buffer(id<MTLBuffer> *slot, size_t *cap, size_t need) {
    if (*slot != nil && *cap >= need) { return *slot; }
    *cap = need;
    *slot = [g_dev newBufferWithLength:need
                               options:MTLResourceStorageModeShared];
    return *slot;
}

/* The pipeline for a type, or nil when this GEMV stays on the CPU. */
static id<MTLComputePipelineState> pipe_for(uint32_t type) {
    if (type < 64 && !(g_type_mask & (1ull << type))) { return nil; }
    switch (type) {
        case GGUF_F32_:  return g_pipe_f32;
        case GGUF_F16_:  return g_pipe_f16;
        case GGUF_Q4_0_: return g_pipe_q4_0;
        case GGUF_Q5_0_: return g_pipe_q5_0;
        case GGUF_Q4_K_: return g_pipe_q4_k;
        case GGUF_Q6_K_: return g_pipe_q6_k;
        case GGUF_Q8_0_: return g_pipe_q8;
        default:         return nil;
    }
}

/* One projection: dst[r] = dot(W row r, x). Rows of the group share x, so the
 * group is encoded back to back into one command buffer and read back once. */
typedef struct {
    const void     *w;
    uint32_t        type;
    int64_t         row_bytes;
    int64_t         rows;
    id<MTLBuffer>   wbuf;
    float          *dst;
} gemv_job;

static int run_jobs(gemv_job *jobs, int n, int64_t cols, const float *x) {
    if (!aig_metal_ready() || n <= 0 || cols <= 0) { return 0; }

    size_t total = 0;
    for (int i = 0; i < n; i++) {
        gemv_job *j = &jobs[i];
        if (j->rows <= 0 || pipe_for(j->type) == nil) { return 0; }
        j->wbuf = weight_buffer(j->w, (size_t)j->row_bytes * (size_t)j->rows);
        if (j->wbuf == nil) { return 0; }
        total += (size_t)j->rows;
    }

    id<MTLBuffer> xbuf = grow_buffer(&g_xbuf, &g_xcap, (size_t)cols * 4);
    id<MTLBuffer> obuf = grow_buffer(&g_obuf, &g_ocap, total * 4);
    if (xbuf == nil || obuf == nil) { return 0; }
    memcpy(xbuf.contents, x, (size_t)cols * 4);

    int cols_i = (int)cols;
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:xbuf offset:0 atIndex:1];
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        gemv_job *j = &jobs[i];
        int rb_i = (int)j->row_bytes;
        int rows_i = (int)j->rows;
        [enc setComputePipelineState:pipe_for(j->type)];
        [enc setBuffer:j->wbuf offset:0 atIndex:0];
        [enc setBuffer:obuf offset:off atIndex:2];
        [enc setBytes:&cols_i length:sizeof(cols_i) atIndex:3];
        [enc setBytes:&rb_i length:sizeof(rb_i) atIndex:4];
        [enc setBytes:&rows_i length:sizeof(rows_i) atIndex:5];
        [enc setBuffer:xbuf offset:0 atIndex:6];   // no bias on this path
        int hb0 = 0;
        [enc setBytes:&hb0 length:sizeof(hb0) atIndex:7];
        [enc setBuffer:xbuf offset:0 atIndex:8];   // no residual either
        [enc setBytes:&hb0 length:sizeof(hb0) atIndex:9];
        NSUInteger groups = ((NSUInteger)j->rows + ROWS_PER_TG - 1) / ROWS_PER_TG;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(TG_THREADS, 1, 1)];
        off += (size_t)j->rows * 4;
    }
    [enc endEncoding];
    double t0 = now_ns();
    [cb commit];
    [cb waitUntilCompleted];
    double t1 = now_ns();
    g_stat_calls++;
    g_stat_wall_ns += t1 - t0;
    g_stat_gpu_ns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;

    off = 0;
    for (int i = 0; i < n; i++) {
        gemv_job *j = &jobs[i];
        memcpy(j->dst, (const char *)obuf.contents + off, (size_t)j->rows * 4);
        off += (size_t)j->rows * 4;
    }
    return 1;
}

int aig_metal_linear(const void *w, uint32_t type, int64_t row_bytes,
                     int64_t cols, int64_t rows, const float *x, float *dst) {
    gemv_job j = { w, type, row_bytes, rows, nil, dst };
    return run_jobs(&j, 1, cols, x);
}

int aig_metal_linear_multi(int n, const void *const *w, const uint32_t *type,
                           const int64_t *row_bytes, const int64_t *rows,
                           int64_t cols, const float *x, float *const *dst) {
    if (!aig_metal_ready() || n <= 0 || n > 8) { return 0; }
    gemv_job jobs[8];
    for (int i = 0; i < n; i++) {
        jobs[i].w = w[i];
        jobs[i].type = type[i];
        jobs[i].row_bytes = row_bytes[i];
        jobs[i].rows = rows[i];
        jobs[i].wbuf = nil;
        jobs[i].dst = dst[i];
    }
    return run_jobs(jobs, n, cols, x);
}

/* ---- GPU-resident token ------------------------------------------------- */

static void enc_barrier(void) {
    [g_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void enc_groups(id<MTLComputePipelineState> p, NSUInteger groups,
                       NSUInteger tpg) {
    [g_enc setComputePipelineState:p];
    [g_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    enc_barrier();
}

static void enc_threads(id<MTLComputePipelineState> p, NSUInteger n,
                        NSUInteger tpg) {
    [g_enc setComputePipelineState:p];
    [g_enc dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    enc_barrier();
}

int aig_metal_gpu_begin(void) {
    if (!aig_metal_ready() || g_ws == nil || g_in_frame) { return 0; }
    g_cb = [g_queue commandBuffer];
    if (g_cb == nil) { return 0; }
    g_enc = [g_cb computeCommandEncoder];
    if (g_enc == nil) { return 0; }
    g_in_frame = 1;
    return 1;
}

int aig_metal_gpu_end(void) {
    if (!g_in_frame) { return 0; }
    [g_enc endEncoding];
    double t0 = now_ns();
    [g_cb commit];
    [g_cb waitUntilCompleted];
    double t1 = now_ns();
    g_stat_calls++;
    g_stat_wall_ns += t1 - t0;
    g_stat_gpu_ns += (g_cb.GPUEndTime - g_cb.GPUStartTime) * 1e9;
    int ok = g_cb.status == MTLCommandBufferStatusCompleted;
    if (getenv("AIG_METAL_STATS") != NULL && g_stat_calls > 0 &&
            (g_stat_calls % 16) == 0) {
        fprintf(stderr, "gguf metal: gpu %.2f ms, wall %.2f ms per token\n",
                g_stat_gpu_ns / g_stat_calls / 1e6,
                g_stat_wall_ns / g_stat_calls / 1e6);
    }
    g_in_frame = 0;
    g_cb = nil;
    g_enc = nil;
    return ok;
}

int64_t aig_metal_ws_alloc(int64_t n_floats) {
    if (!aig_metal_ready() || n_floats < 0) { return -1; }
    int64_t need = (n_floats + 15) & ~15LL;
    if (g_ws == nil || g_ws_used + need > g_ws_cap_floats) {
        int64_t cap = g_ws_cap_floats > 0 ? g_ws_cap_floats : (1 << 16);
        while (cap < g_ws_used + need) { cap *= 2; }
        id<MTLBuffer> nb = [g_dev newBufferWithLength:(NSUInteger)(cap * 4)
                                              options:MTLResourceStorageModeShared];
        if (nb == nil) { return -1; }
        if (g_ws != nil) {
            memcpy(nb.contents, g_ws.contents, (size_t)g_ws_used * 4);
        }
        g_ws = nb;
        g_ws_cap_floats = cap;
    }
    int64_t off = g_ws_used;
    g_ws_used += need;
    return off;
}

void *aig_metal_ws_ptr(int64_t handle) {
    if (g_ws == nil || handle < 0 || handle >= g_ws_used) { return NULL; }
    return (char *)g_ws.contents + handle * 4;
}

int64_t aig_metal_gpu_kv_new(int64_t n_layer, int64_t ctx, int64_t kv_dim,
                             int64_t n_kv) {
    if (!aig_metal_ready() || g_n_gkv >= 4) { return -1; }
    int64_t hd = kv_dim / n_kv;
    int64_t elems = n_layer * n_kv * ctx * hd;
    int64_t k = aig_metal_ws_alloc((elems + 1) / 2);
    int64_t v = aig_metal_ws_alloc((elems + 1) / 2);
    if (k < 0 || v < 0) { return -1; }
    GpuKv *g = &g_gkv[g_n_gkv];
    g->n_layer = n_layer; g->ctx = ctx; g->kv_dim = kv_dim;
    g->n_kv = n_kv; g->hd = hd; g->k_off = k; g->v_off = v;
    return g_n_gkv++;
}

int aig_metal_gpu_kv_reset(int64_t kv) {
    if (kv < 0 || kv >= g_n_gkv) { return 0; }
    GpuKv *g = &g_gkv[kv];
    size_t bytes = (size_t)g->n_layer * g->n_kv * g->ctx * g->hd * 2;
    memset((char *)g_ws.contents + g->k_off * 4, 0, bytes);
    memset((char *)g_ws.contents + g->v_off * 4, 0, bytes);
    return 0;
}

static int gpu_linear_run(const void *w, uint32_t type, int64_t row_bytes,
                          int64_t cols, int64_t rows, const float *bias,
                          int64_t src, int64_t dst, int64_t res) {
    if (!g_in_frame || src < 0 || dst < 0 || rows <= 0 || cols <= 0) { return 0; }
    id<MTLComputePipelineState> pipe = pipe_for(type);
    if (pipe == nil) { return 0; }
    id<MTLBuffer> wbuf = weight_buffer(w, (size_t)row_bytes * (size_t)rows);
    if (wbuf == nil) { return 0; }

    int c = (int)cols, r = (int)rows, rb = (int)row_bytes;
    [g_enc setBuffer:wbuf offset:0 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)src * 4 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)dst * 4 atIndex:2];
    [g_enc setBytes:&c length:sizeof(c) atIndex:3];
    [g_enc setBytes:&rb length:sizeof(rb) atIndex:4];
    [g_enc setBytes:&r length:sizeof(r) atIndex:5];

    int hb = 0;
    if (bias != NULL) {
        id<MTLBuffer> bbuf = weight_buffer(bias, (size_t)rows * 4);
        if (bbuf == nil) { return 0; }
        [g_enc setBuffer:bbuf offset:0 atIndex:6];
        hb = 1;
    } else {
        [g_enc setBuffer:wbuf offset:0 atIndex:6];
    }
    [g_enc setBytes:&hb length:sizeof(hb) atIndex:7];

    int hr = (res >= 0) ? 1 : 0;
    [g_enc setBuffer:g_ws offset:(NSUInteger)(hr ? res : dst) * 4 atIndex:8];
    [g_enc setBytes:&hr length:sizeof(hr) atIndex:9];

    enc_groups(pipe, (NSUInteger)((rows + ROWS_PER_TG - 1) / ROWS_PER_TG),
               TG_THREADS);
    return 1;
}

int aig_metal_gpu_linear(const void *w, uint32_t type, int64_t row_bytes,
                         int64_t cols, int64_t rows, const float *bias,
                         int64_t src, int64_t dst) {
    return gpu_linear_run(w, type, row_bytes, cols, rows, bias, src, dst, -1);
}

/* dst = dst + w*x, fused into the GEMV so the residual add is not a second
 * dispatch. `dst` doubles as the residual buffer. */
int aig_metal_gpu_linear_acc(const void *w, uint32_t type, int64_t row_bytes,
                             int64_t cols, int64_t rows, int64_t src,
                             int64_t dst, int64_t res) {
    return gpu_linear_run(w, type, row_bytes, cols, rows, NULL, src, dst, res);
}

int aig_metal_gpu_norm(const float *w, int64_t src, int64_t dst, int64_t n,
                       float eps) {
    if (!g_in_frame || w == NULL || src < 0 || dst < 0 || n <= 0) { return 0; }
    id<MTLBuffer> wbuf = weight_buffer(w, (size_t)n * 4);
    if (wbuf == nil) { return 0; }
    int ni = (int)n;
    [g_enc setBuffer:g_ws offset:(NSUInteger)src * 4 atIndex:0];
    [g_enc setBuffer:wbuf offset:0 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)dst * 4 atIndex:2];
    [g_enc setBytes:&ni length:sizeof(ni) atIndex:3];
    [g_enc setBytes:&eps length:sizeof(eps) atIndex:4];
    enc_groups(g_pi_norm, 1, 128);
    return 1;
}

int aig_metal_gpu_rope(int64_t x, int64_t heads, int64_t hd, int64_t cosh,
                       int64_t sinh, float scale) {
    if (!g_in_frame || x < 0 || cosh < 0 || sinh < 0) { return 0; }
    int nh = (int)heads, hdi = (int)hd;
    [g_enc setBuffer:g_ws offset:(NSUInteger)x * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)cosh * 4 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)sinh * 4 atIndex:2];
    [g_enc setBytes:&nh length:sizeof(nh) atIndex:3];
    [g_enc setBytes:&hdi length:sizeof(hdi) atIndex:4];
    [g_enc setBytes:&scale length:sizeof(scale) atIndex:5];
    enc_threads(g_pi_rope, (NSUInteger)(heads * (hd / 2)), 64);
    return 1;
}

int aig_metal_gpu_attn(int64_t kv, int64_t layer, int64_t q, int64_t k,
                       int64_t v, int64_t out, int64_t scores, int64_t pos,
                       int64_t nh, int64_t nkv, int64_t hd) {
    if (!g_in_frame || kv < 0 || kv >= g_n_gkv) { return 0; }
    GpuKv *g = &g_gkv[kv];
    if (layer >= g->n_layer || hd != g->hd || nkv != g->n_kv) { return 0; }

    int kv_dim = (int)g->kv_dim, hdi = (int)hd, ctx = (int)g->ctx;
    int nkvi = (int)nkv, lay = (int)layer, p = (int)pos;
    int group = (int)(nh / nkv);

    [g_enc setBuffer:g_ws offset:(NSUInteger)g->k_off * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)g->v_off * 4 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)k * 4 atIndex:2];
    [g_enc setBuffer:g_ws offset:(NSUInteger)v * 4 atIndex:3];
    [g_enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:4];
    [g_enc setBytes:&hdi length:sizeof(hdi) atIndex:5];
    [g_enc setBytes:&ctx length:sizeof(ctx) atIndex:6];
    [g_enc setBytes:&nkvi length:sizeof(nkvi) atIndex:7];
    [g_enc setBytes:&lay length:sizeof(lay) atIndex:8];
    [g_enc setBytes:&p length:sizeof(p) atIndex:9];
    enc_threads(g_pi_kv, (NSUInteger)kv_dim, 64);

    [g_enc setBuffer:g_ws offset:(NSUInteger)q * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)g->k_off * 4 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)scores * 4 atIndex:2];
    [g_enc setBytes:&hdi length:sizeof(hdi) atIndex:3];
    [g_enc setBytes:&ctx length:sizeof(ctx) atIndex:4];
    [g_enc setBytes:&nkvi length:sizeof(nkvi) atIndex:5];
    [g_enc setBytes:&lay length:sizeof(lay) atIndex:6];
    [g_enc setBytes:&p length:sizeof(p) atIndex:7];
    [g_enc setBytes:&group length:sizeof(group) atIndex:8];
    int total = (int)(nh * (p + 1));
    [g_enc setBytes:&total length:sizeof(total) atIndex:9];
    enc_threads(g_pi_dots, (NSUInteger)total, 128);

    [g_enc setBuffer:g_ws offset:(NSUInteger)scores * 4 atIndex:0];
    [g_enc setBytes:&ctx length:sizeof(ctx) atIndex:1];
    [g_enc setBytes:&p length:sizeof(p) atIndex:2];
    enc_groups(g_pi_soft, (NSUInteger)nh, 32);

    [g_enc setBuffer:g_ws offset:(NSUInteger)scores * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)g->v_off * 4 atIndex:1];
    [g_enc setBuffer:g_ws offset:(NSUInteger)out * 4 atIndex:2];
    [g_enc setBytes:&hdi length:sizeof(hdi) atIndex:3];
    [g_enc setBytes:&ctx length:sizeof(ctx) atIndex:4];
    [g_enc setBytes:&nkvi length:sizeof(nkvi) atIndex:5];
    [g_enc setBytes:&lay length:sizeof(lay) atIndex:6];
    [g_enc setBytes:&p length:sizeof(p) atIndex:7];
    [g_enc setBytes:&group length:sizeof(group) atIndex:8];
    int rsplit = 4;
    while (hdi * rsplit > 256 && rsplit > 1) { rsplit--; }
    while (hdi * (rsplit + 1) <= 256) { rsplit++; }
    [g_enc setBytes:&rsplit length:sizeof(rsplit) atIndex:9];
    enc_groups(g_pi_accum, (NSUInteger)nh, (NSUInteger)(hdi * rsplit));
    return 1;
}

int aig_metal_gpu_silu_mul(int64_t g, int64_t u, int64_t n) {
    if (!g_in_frame || g < 0 || u < 0 || n <= 0) { return 0; }
    int ni = (int)n;
    [g_enc setBuffer:g_ws offset:(NSUInteger)g * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)u * 4 atIndex:1];
    [g_enc setBytes:&ni length:sizeof(ni) atIndex:2];
    enc_threads(g_pi_silu, (NSUInteger)n, 256);
    return 1;
}

int aig_metal_gpu_add(int64_t a, int64_t b, int64_t n) {
    if (!g_in_frame || a < 0 || b < 0 || n <= 0) { return 0; }
    int ni = (int)n;
    [g_enc setBuffer:g_ws offset:(NSUInteger)a * 4 atIndex:0];
    [g_enc setBuffer:g_ws offset:(NSUInteger)b * 4 atIndex:1];
    [g_enc setBytes:&ni length:sizeof(ni) atIndex:2];
    enc_threads(g_pi_add, (NSUInteger)n, 256);
    return 1;
}

void aig_metal_reset(void) {
    if (g_stat_calls > 0 && getenv("AIG_METAL_STATS") != NULL) {
        fprintf(stderr,
            "gguf metal: %ld calls, gpu %.1f us, wall %.1f us per call\n",
            g_stat_calls, g_stat_gpu_ns / g_stat_calls / 1e3,
            g_stat_wall_ns / g_stat_calls / 1e3);
    }
    g_stat_calls = 0; g_stat_gpu_ns = 0.0; g_stat_wall_ns = 0.0;
    for (int i = 0; i < g_nwcache; i++) { g_wcache[i].buf = nil; }
    g_nwcache = 0;
    g_xbuf = nil; g_obuf = nil; g_xcap = 0; g_ocap = 0;
    g_pipe_f32 = nil; g_pipe_f16 = nil; g_pipe_q4_0 = nil;
    g_pipe_q5_0 = nil; g_pipe_q4_k = nil; g_pipe_q6_k = nil; g_pipe_q8 = nil;
    g_pi_norm = nil; g_pi_rope = nil; g_pi_add = nil; g_pi_silu = nil;
    g_pi_kv = nil; g_pi_dots = nil; g_pi_soft = nil; g_pi_accum = nil;
    g_ws = nil; g_ws_cap_floats = 0; g_ws_used = 0; g_n_gkv = 0;
    g_cb = nil; g_enc = nil; g_in_frame = 0;
    g_queue = nil; g_dev = nil;
    g_state = 0;
}
