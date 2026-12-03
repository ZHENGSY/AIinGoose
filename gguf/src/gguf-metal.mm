/* Metal backend: quantised GEMV. See gguf-metal.h for the contract.
 *
 * This file is Objective-C++ so it can hold MTLDevice / MTLBuffer handles and
 * compile the MSL kernels at runtime with newLibraryWithSource:. That keeps the
 * build free of an offline metal compiler while still running on the GPU.
 *
 * First slice: F32 and Q8_0. Other quant types return 0 and stay on the CPU.
 * Memory model: weights are copied into a MTLBuffer once (cached by pointer);
 * the activation and output use one reusable shared buffer each. Each call is a
 * command buffer that is waited on, so results are ready when we return.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf-metal.h"

#define GGUF_F32_ 0u
#define GGUF_Q8_0_ 8u

static const char *kMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"kernel void gemv_q8_0(device const uchar *w [[buffer(0)]],\n"
"                      device const float *x [[buffer(1)]],\n"
"                      device float *out [[buffer(2)]],\n"
"                      constant int &cols [[buffer(3)]],\n"
"                      constant int &row_bytes [[buffer(4)]],\n"
"                      uint r [[thread_position_in_grid]]) {\n"
"    device const uchar *row = w + (ulong)r * (ulong)row_bytes;\n"
"    int nb = cols / 32;\n"
"    float acc = 0.0f;\n"
"    for (int b = 0; b < nb; b++) {\n"
"        device const uchar *blk = row + b * 34;\n"
"        ushort dbits = (ushort)((ushort)blk[0] | ((ushort)blk[1] << 8));\n"
"        half d = as_type<half>(dbits);\n"
"        device const char *q = (device const char *)(blk + 2);\n"
"        float s = 0.0f;\n"
"        for (int i = 0; i < 32; i++) { s += float(q[i]) * x[b * 32 + i]; }\n"
"        acc += float(d) * s;\n"
"    }\n"
"    out[r] = acc;\n"
"}\n"
"\n"
"kernel void gemv_f32(device const float *w [[buffer(0)]],\n"
"                     device const float *x [[buffer(1)]],\n"
"                     device float *out [[buffer(2)]],\n"
"                     constant int &cols [[buffer(3)]],\n"
"                     constant int &row_bytes [[buffer(4)]],\n"
"                     uint r [[thread_position_in_grid]]) {\n"
"    device const float *row =\n"
"        (device const float *)((device const uchar *)w +\n"
"                               (ulong)r * (ulong)row_bytes);\n"
"    float acc = 0.0f;\n"
"    for (int i = 0; i < cols; i++) { acc += row[i] * x[i]; }\n"
"    out[r] = acc;\n"
"}\n";

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipe_q8;
static id<MTLComputePipelineState> g_pipe_f32;
static int g_state; /* 0 = untried, 1 = ready, -1 = unavailable */

/* Weight buffers, cached by tensor data pointer so each is uploaded once. */
typedef struct {
    const void *key;
    id<MTLBuffer> buf;
} weight_entry;
static weight_entry g_wcache[512];
static int g_nwcache;

/* Reused activation / output buffers. */
static id<MTLBuffer> g_xbuf;
static id<MTLBuffer> g_obuf;
static size_t g_xcap;
static size_t g_ocap;

int aig_metal_ready(void) {
    if (g_state != 0) { return g_state > 0; }
    /* Opt-in for now: the per-call sync makes this slower than the CPU on the
     * small checkpoints, so it must not change the default path. Enable with
     * AIG_METAL=1; AIG_NO_METAL wins if both are set. */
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
    g_pipe_q8 = [g_dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"gemv_q8_0"] error:&err];
    g_pipe_f32 = [g_dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"gemv_f32"] error:&err];
    if (g_pipe_q8 == nil || g_pipe_f32 == nil) {
        fprintf(stderr, "gguf metal: pipeline: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        g_state = -1; return 0;
    }
    g_state = 1;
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
    if (g_nwcache < 512) {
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

int aig_metal_linear(const void *w, uint32_t type, int64_t row_bytes,
                     int64_t cols, int64_t rows, const float *x, float *dst) {
    if (!aig_metal_ready()) { return 0; }
    if (rows <= 0 || cols <= 0) { return 0; }

    id<MTLComputePipelineState> pipe;
    if (type == GGUF_Q8_0_) {
        if (cols % 32 != 0) { return 0; }
        pipe = g_pipe_q8;
    } else if (type == GGUF_F32_) {
        pipe = g_pipe_f32;
    } else {
        return 0;
    }

    size_t wlen = (size_t)row_bytes * (size_t)rows;
    id<MTLBuffer> wbuf = weight_buffer(w, wlen);
    if (wbuf == nil) { return 0; }
    id<MTLBuffer> xbuf = grow_buffer(&g_xbuf, &g_xcap, (size_t)cols * 4);
    id<MTLBuffer> obuf = grow_buffer(&g_obuf, &g_ocap, (size_t)rows * 4);
    if (xbuf == nil || obuf == nil) { return 0; }
    memcpy(xbuf.contents, x, (size_t)cols * 4);

    int cols_i = (int)cols;
    int rb_i = (int)row_bytes;

    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:wbuf offset:0 atIndex:0];
    [enc setBuffer:xbuf offset:0 atIndex:1];
    [enc setBuffer:obuf offset:0 atIndex:2];
    [enc setBytes:&cols_i length:sizeof(cols_i) atIndex:3];
    [enc setBytes:&rb_i length:sizeof(rb_i) atIndex:4];

    NSUInteger tg = 64;
    if ((NSUInteger)rows < tg) { tg = (NSUInteger)rows; }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    memcpy(dst, obuf.contents, (size_t)rows * 4);
    return 1;
}

void aig_metal_reset(void) {
    for (int i = 0; i < g_nwcache; i++) { g_wcache[i].buf = nil; }
    g_nwcache = 0;
    g_xbuf = nil; g_obuf = nil; g_xcap = 0; g_ocap = 0;
    g_pipe_q8 = nil; g_pipe_f32 = nil;
    g_queue = nil; g_dev = nil;
    g_state = 0;
}
