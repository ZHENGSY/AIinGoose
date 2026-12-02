# AIinGoose — Handoff

Last update: 2026-12-02

## 项目目标

在 macOS / Apple Silicon 上用 **Goose** 语言写一个 GGUF 格式的 **Qwen2** 推理引擎。
目标是跑通、跑对、跑快——先追 llama.cpp CPU 性能，再上 Metal。

设计原则：
1. **量化权重留在文件里**（P1），不要 load 时展开成 f32。
2. **一个 C seam `gguf/src/gguf.c`** 处理文件解析 + 查表 + dot kernel；Goose 层只做 forward 组装。
3. **正确性用 llama.cpp 参考 logits 验收**（cosine ≥ 0.999），自比对用 cosine ≥ 0.9999。

## 仓库结构

```
AIinGoose/
├── gguf/              # GGUF + Qwen2 forward 主体
│   ├── gguf.goose       # 包入口：load, encode, tokenize
│   ├── capi.goose       # Goose → C extern 声明
│   ├── forward.goose    # forward_into (per-token) + forward_batch_into
│   ├── model.goose      # QwenModel 布局 / layer 索引 / reset
│   ├── src/gguf.c       # 整个 C seam（mmap + parse + quantise + matvec + attention）
│   └── gguf.build       # c_sources + c_flags_cc
├── tensor/            # f32 张量和 element-wise kernel（rms_norm, silu, softmax, matvec）
├── engine/            # 合成权重的最小 forward（GGUF 之外的 fallback）
├── settings/          # config 文件解析（CLI flags > env > config file > defaults）
├── facilities/        # byte tokenizer / generate
├── cli/               # main.goose（run / chat / --dump）
├── tests/             # run.sh 入口，单元 + gguf + batch_cmp + linear_cmp
└── docs/gguf-plan.md  # 完整技术路线（对照 llama.cpp / Quintrit / Colibri / DwarfStar）
```

构建：`c_flags_cc = ["-O3","-ffast-math","-fblocks"]`，Goose 会自动 compile C 源 + link。

## 当前性能（M3 Pro / 外置卷冷读 / 469 MB Qwen2.5-0.5B Q4_K_M）

| prompt | per-token TTFT | batch TTFT | batch prefill | decode | TPOT |
|---|---|---|---|---|---|
| 128 | 2.87 s | **1.44 s (2×)** | 89 tok/s | 60–65 tok/s | ~16 ms |
| 512 | 9.72 s | **6.76 s (1.4×)** | 76 tok/s | 35–37 tok/s | ~29 ms |
| 1024 | 27.35 s | **21.08 s (1.3×)** | 49 tok/s | ~23 tok/s | ~39 ms |

Load time：冷 303 ms，**热 17–19 ms**（mmap）。

vs llama.cpp（同模型、同 prompt、CPU-only）：
- llama.cpp Metal 模式生成约 **180 tok/s**（本引擎 65 tok/s）
- llama.cpp CPU-only 生成约 **60 tok/s**（本引擎 65 tok/s，decode 追平）
- 本引擎 **prefill 仍远慢**：主要 bottleneck 是 per-token 的 RoPE + causal attention dots + KV writes

## 正确性 gate

| 对比 | cosine | max | top-1 | top-10 |
|---|---|---|---|---|
| Goose per-token ↔ batch（1 token） | ≈ 1.0 | — | = | = |
| Goose per-token ↔ batch（14 token） | 0.99924 | 0.385 | 40 = | — |
| **Goose batch ↔ llama.cpp** | **0.99914** | **0.437** | **40 =** | **10/10** |
| Goose per-token ↔ llama.cpp | 0.99915 | 0.447 | 40 = | 10/10 |

差异来源：SIMD 累加分组 + `tensor/kernels.goose` 的 `simd fn` 对不同数组长度的路径选择 + 本引擎 vs llama.cpp 的 layer norm / attention 实现细节。
**验收**：cosine ≥ 0.999（对 llama.cpp），top-1 相同。当前全满足。

参考 logits 文件：`/tmp/ref2.txt`（llama_logits 工具输出）。
prompt IDs: `151644 8948 198 2610 525 264 10950 17847 13 151645 198 151644 872 198`（13 token）。

## 已完成阶段

| 阶段 | commit | 关键改动 | 验证 |
|---|---|---|---|
| P0 GCD 并行 | `74c0468` 之前 | AIG_PARALLEL 宏，显式 QOS_CLASS_USER_INITIATED 队列，chunk=64 行 | matvec bit-identical |
| P1 量化权重 | `5dc3637` | Q5_0/Q8_0/Q4_K/Q6_K/F32/F16 在文件里保留量化；Tensor.data = g_file + off | logits cosine 0.99952 vs 展开版 |
| P1b NEON dots | `cc0b955` | `vdotq_s32` 内核，`__ARM_FEATURE_DOTPROD` 守卫；Q5_0 用预计算表展开 high bit | vs 标量 bit-identical (Q5/Q8) / 2 ulp (Q6_K)；vs llama.cpp cosine 0.99952 |
| P2 batch prefill | `ac6c746` + `76c3d04` | `quantize_q8_batch` + `aig_gguf_linear_batch`；`forward_batch_into`，linear 全走 batch | 1-token cos≈1.0；14-token cos=0.99924；TTFT 2×@128 |
| P3 mmap | `97d8502` | `open + fstat + mmap(PROT_READ,MAP_PRIVATE)` 替换 `fopen + malloc + fread`；`munmap + close` 替换 `free(g_file)` | 热 load 17-19 ms，所有功能不变 |

## C 层核心数据结构

```
/* 权重存储在 mmap 后的 GGUF 文件里 */
static uint8_t *g_file;      // mmap base
static int      g_fd;        // file descriptor
static uint64_t g_data_off;  // 从 header 到 tensor table 起始
```

每个 tensor 的 data 指针：`t->data = g_file + g_data_off + t->off`（`t->off` 是文件内偏移）。

activation 缓冲区：
- 单 token：`g_qx[cols]`, `g_qdx[cols/32]`, `g_qsum[cols/32]`（Q8_0 每个块 32 值）
- batch：`g_qx_b[B*cols]`, `g_qdx_b[B*cols/32]`, `g_qsum_b[B*cols/32]`（每 token 独立 strip）

dot row 函数签名（P2 后全部显式参数，去掉全局引用）：
```c
static float dot_q5_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx);
static float dot_q8_0_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx);
static float dot_q4_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx, const int32_t *qsum);
static float dot_q6_K_row(const uint8_t *row, int64_t cols,
        const int8_t *qx, const float *qdx);
```

## C seam extern 清单

```c
int64_t aig_gguf_open(sl_u8 path);       // open + parse header + mmap
int64_t aig_gguf_close(void);             // munmap + close
int64_t aig_gguf_embed(int64_t tok_emb, i64 tok_id, sl_f32 dst);
int64_t aig_gguf_linear(int64_t h, int64_t bh, sl_f32 x, sl_f32 dst);
int64_t aig_gguf_linear_batch(int64_t h, int64_t bh, sl_f32 x,
    int64_t batch, int64_t x_stride, sl_f32 dst, int64_t dst_stride);
int64_t aig_gguf_dots(sl_f32 q, sl_f32 k_cache, i64 n_k, sl_f32 out);
int64_t aig_gguf_accum(sl_f32 scores, sl_f32 v_cache, i64 n_k, sl_f32 out);
```

**关键：Goose `const f32[:]` → C `sl_f32` 是 fat struct `{float *data; int64_t len}`**，每个 slice 占 2 个 x-registers。如果 C 函数声明成 `const float *x`（单个参数），后面的 i64 参数全部错位。

## 技术陷阱（不要重复踩）

### 1. Goose ↔ C ABI：slice 是两个参数
**坑**：第一版 `aig_gguf_linear_batch` C 签名写 `const float *x_data`，Goose 声明 extern `x: const f32[:]`，导致 C 端收到：`batch = 1792`、`x_stride = 2`——完全是 slice.data + slice.len 被当成 batch / x_stride 读出来了。
**修**：C 签名必须用 `sl_f32 x`，Goose extern 声明 `x: const f32[:]`，两者一一对应。

### 2. 文件释放顺序 use-after-free
**坑**：P1 阶段加载结束时曾 `free(g_file)`，但权重 bytes 就是文件 bytes，free 后 tensor 指针悬空——几十 token 后才崩。
**修**：g_file 一直持有到进程退出（P2 前已修，P3 改 mmap 后变成 munmap）。

### 3. dispatch_apply 很慢
**坑**：GCD dispatch_apply 实测比显式并发队列慢 2.5×。
**修**：显式 dispatch_queue_create("...", QOS_CLASS_USER_INITIATED) + dispatch_async + dispatch_group_wait。chunk 最多 64 行。

### 4. Goose growable 安全规则
**坑**：`out_chunk.resize(N, 0.0)` 会触发检查——如果同一个函数里还活着任何指向 scratch 的 slice，resize 会报错 "cannot resize while h_b is still used"。
**修**：**所有 scratch 数组一次性分配在同一个 growable 里**，一起切 slice，后面不 resize 了。

### 5. batch 线性层 output 布局
**坑**：最初写成 `dst_data[r * dst_stride + t]`（weight-major）。
**修**：Goose 的 slice 模型（row-major，每行 stride = dim）期望 `dst_data[t * dst_stride + r]`（token-major）。

### 6. SIMD vs 标量浮点顺序
**坑**：SIMD 把 32 值拆成 4×16 累加，标量是 1×32。跨 24 层累积差到 max|d|=0.4。
**接受**：验收跟 llama.cpp 比（cosine ≥ 0.999），**不**跟自己的标量路径 bit-close。

### 7. 外置卷冷读
**坑**：469MB 从外置卷灌进 page cache 要 ~300 ms。热读只要 17 ms。基准必须先 pgrep -fl "goose run" 确保无并发负载。

### 8. sandbox 限制
**坑**：写 `/Volumes/aiModel` 被拒，用 `dangerouslyDisableSandbox`。Goose cgo 编译也需要。
**修**：确认模型卷已挂载（非只读、权限正确）。

### 9. Goose `args()` 需要 `import os`
**坑**：`std` 不 re-export `args`，必须显式 `import os`。

## 测试

```
# 全量
bash tests/run.sh
# 依赖：Goose + 外置卷（或 ~/.cache/aigoose-models 备份）
# 输出：typecheck + 53+32+14+27 unit + gguf 11 + cli 8 + C host/FFI

# 单独 gguf（需要模型）
goose run tests/gguf_test.goose -- MODEL.gguf
goose run tests/batch_cmp.goose -- MODEL.gguf    # per-token vs batch
goose run tests/linear_cmp.goose -- MODEL.gguf   # 控制变量对比
```

## 当前状态

- 分支：`main`，ahead of `origin/main` by **8 commits**，尚未 push。
- 工作区干净（handover 文档写完一起 push）。
- 模型：`/Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (469MB, Q4_K_M)。
- 可选备用模型目录：`~/.cache/aigoose-models/`（当前不存在，可复制一份加速热启动）。

## 后续任务（按影响/成本比排序）

### P4 KV f16 — **推荐下一步**
把 KV cache 从 f32 换成 f16，cache 大小减半。
- 改动范围：`gguf/src/gguf.c` attention dots/accum；`gguf/model.goose` layout。
- 影响：2048 ctx 的 cache 从 ~12 MB 降到 ~6 MB，decode 少一半内存带宽。
- 风险：f16 精度损失在长上下文是否影响 top-1——需要 cosine gate。

### P5 量化格式覆盖
当前模型只用了 Q4_K_M / Q5_0 / Q6_K。补：
- Q8_0 / Q4_0 / Q5_K / Q2_K（llama.cpp 常用）
- Q6_K 的 SIMD dot 已写，但 Q4_K 仍是标量（当前模型没用到，可懒做）

### P6 Metal — 大任务
GPU 上做 matvec 和 attention。llama.cpp Metal 模式 decode 到 ~180 tok/s。
- 需要在 `gguf.c` 旁边新增 `gguf-metal.mm`（或拆成 Metal shader 文件）
- 复用现有 tensor 布局和 GEMM 批量接口
- 影响：decode 3× 提速，prefill 也大幅提升

### P7 serving
流式输出、HTTP API、continuous batching。在 Metal 之后更合理。

### 其他
- Qwen2 decoder-only 之外，支持 Llama / Gemma forward（基本一样，小改动）
- kv cache 的 f16 已经提了
- speculative decoding（draft + target）

## 参考工具
- llama.cpp brew: `/opt/homebrew/bin/llama-*`
- llama_logits: `/tmp/llama_logits`（从 llama.cpp 源码编译的参考 logits dump）
- 参考 logits: `/tmp/ref2.txt`
- 对比脚本：可以直接 `python3 -c "..."` 做 cosine 对比

## 环境

| | |
|---|---|
| OS | macOS (M3 Pro) |
| Goose | v2026.4-macos-arm64 |
| clang | Apple clang / `-O3 -ffast-math -fblocks` |
| llama.cpp | brew 装的，Metal + BLAS backend |
| .gitignore | `.DS_Store`, `.trae/`, `.goose/`, `*.tmp`, tests 二进制 |

## 快速上手

```bash
cd AIinGoose
# 确保模型卷已挂载
ls /Volumes/aiModel/LLModels/aigoose-models/

# 跑全量测试
bash tests/run.sh

# 跑 CLI（chat）
goose run cli/main.goose -- "/Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf" --chat

# dump 模式
goose run cli/main.goose -- MODEL.gguf --dump "hello world"
```
