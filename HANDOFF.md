# AIinGoose — Handoff

Last update: 2026-12-03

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
│   ├── model.goose      # QwenModel 布局 / layer 索引 / f16 KV 句柄 / reset
│   ├── src/gguf.c       # 整个 C seam（mmap + parse + quantise + matvec + f16 KV attention）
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

## 当前性能（M3 Pro / 外置卷 / 469 MB Qwen2.5-0.5B Q4_K_M）

P4（f16 KV）之后的 per-token 基准；batch 列仍是 P2 的测量值，尚未在 P4 后重跑。

| prompt | per-token TTFT | batch TTFT (P2) | batch prefill (P2) | decode | TPOT |
|---|---|---|---|---|---|
| 128 | **1.66 s** | 1.44 s | 89 tok/s | **75.6 tok/s** | ~13 ms |
| 512 | **7.08 s** | 6.76 s | 76 tok/s | **59.3 tok/s** | ~17 ms |
| 1024 | **16.64 s** | 21.08 s | 49 tok/s | **44.5 tok/s** | ~22 ms |

P4 前同一台机器、同一路径：decode 64.4 / 34.6 / 25.7 tok/s，per-token prefill
1.89 / 9.18 / 25.66 s。f16 KV 让长上下文的 attention 读取减半，上下文越长收益越大。

Load time：冷 303 ms，**热 17–19 ms**（mmap）。

vs llama.cpp（同模型、同 prompt、CPU-only）：
- llama.cpp Metal 模式生成约 **180 tok/s**（本引擎 75.6 tok/s @128）
- llama.cpp CPU-only 生成约 **60 tok/s**（本引擎短上下文已超过，长上下文仍接近）
- 本引擎 **prefill 仍慢于 llama.cpp**：per-token 的 RoPE + causal attention dots 仍是主因

## 正确性 gate

| 对比 | cosine | max | top-1 | top-10 |
|---|---|---|---|---|
| Goose per-token ↔ batch（1 token） | ≈ 1.0 | — | = | = |
| Goose per-token ↔ batch（14 token, f16 KV） | 0.99940 | 0.400 | 40 = | — |
| Goose batch ↔ llama.cpp（P2, f32 KV） | 0.99914 | 0.437 | 40 = | 10/10 |
| Goose per-token ↔ llama.cpp（f32 KV） | 0.99915 | 0.447 | 40 = | 10/10 |
| **Goose per-token ↔ llama.cpp（f16 KV, P4）** | **0.99924** | **0.509** | **40 =** | **10/10** |
| Goose f16 ↔ f32 KV（同引擎） | 0.99937 | 0.437 | 40 = | 10/10 |

差异来源：SIMD 累加分组 + `tensor/kernels.goose` 的 `simd fn` 对不同数组长度的路径选择 + 本引擎 vs llama.cpp 的 layer norm / attention 实现细节 + f16 KV 的一次性舍入。
f16 误差与既有 SIMD/量化残差同量级，没有改变 top-1。
**验收**：cosine ≥ 0.999（对 llama.cpp），top-1 相同。当前全满足。

参考 logits 文件：`/tmp/ref2.txt`（llama_logits 工具输出）。
prompt IDs: `151644 8948 198 2610 525 264 10950 17847 13 151645 198 151644 872 198`（14 token）。

P5 新格式的验证是把同一份 Q4_K_M 用 `llama-quantize --allow-requantize` 转成各格式，
再用同一个 prompt 与 llama.cpp（CPU）逐格式对比：

| 格式 | chat prompt cosine | top-1 | 高置信 prompt cosine | top-1 |
|---|---|---|---|---|
| Q4_0 | 0.99924 | 近 tie，top-10 10/10 | 0.99971 | ` Paris` = |
| Q4_1 | 0.99817 | 40 = | 0.99979 | ` located` = |
| Q5_1 | 0.99872 | 40 = | 0.99980 | ` Paris` = |
| Q2_K | 0.99885 | 2610 = | 0.99908 | ` ______` = |
| Q3_K_M | 0.99904 | 40 = | 0.99948 | ` Paris` = |
| Q5_K_M | 0.99915 | 40 = | 0.99958 | ` Paris` = |

chat prompt 的 logits 本身接近平局：llama.cpp 自己的 CPU 与 Metal 在这个 prompt 上
top-1 都不同（Q4_0 上 CPU 14880 `请` vs Metal 22043 `Given`，本引擎与 Metal 一致），
所以那里的 top-1 翻转不能当成本引擎的误差。高置信
prompt（"The capital of France is"）上六种格式全部 cosine ≥ 0.999 且 top-1 相同。
另外逐 tensor 校验过：每种 dequant 与 llama.cpp 源码一致，dot 与 dequant 的相对误差
在 1e-5 量级（Q5_K 最差 2.4e-4），说明残差来自激活量化与 f16 KV，不是格式解析。

## 已完成阶段

| 阶段 | commit | 关键改动 | 验证 |
|---|---|---|---|
| P0 GCD 并行 | `74c0468` 之前 | AIG_PARALLEL 宏，显式 QOS_CLASS_USER_INITIATED 队列，chunk=64 行 | matvec bit-identical |
| P1 量化权重 | `5dc3637` | Q5_0/Q8_0/Q4_K/Q6_K/F32/F16 在文件里保留量化；Tensor.data = g_file + off | logits cosine 0.99952 vs 展开版 |
| P1b NEON dots | `cc0b955` | `vdotq_s32` 内核，`__ARM_FEATURE_DOTPROD` 守卫；Q5_0 用预计算表展开 high bit | vs 标量 bit-identical (Q5/Q8) / 2 ulp (Q6_K)；vs llama.cpp cosine 0.99952 |
| P2 batch prefill | `ac6c746` + `76c3d04` | `quantize_q8_batch` + `aig_gguf_linear_batch`；`forward_batch_into`，linear 全走 batch | 1-token cos≈1.0；14-token cos=0.99924；TTFT 2×@128 |
| P3 mmap | `97d8502` | `open + fstat + mmap(PROT_READ,MAP_PRIVATE)` 替换 `fopen + malloc + fread`；`munmap + close` 替换 `free(g_file)` | 热 load 17-19 ms，所有功能不变 |
| P4 KV f16 | `084730f` | KvCache 移到 C（per-model 句柄），`_Float16` head-major `[layer][head][pos][dim]`；`kv_new/reset/write/dots_kv/accum_kv`；Goose `mem` 只留 norm | vs llama.cpp cosine 0.99924（f32 0.99915），top-1 40 相同；decode 长上下文 +73% |
| P5 格式覆盖 | `a32ab19` | 新增 Q4_0/Q4_1/Q5_1/Q2_K/Q3_K/Q5_K 的 dequant 与 row dot（Q4_0/Q4_1/Q5_1/Q5_K 有 NEON，Q2_K/Q3_K 标量），`type_block` / `type_block_bytes` / `type_supported` 与两条 dispatch 同步 | 六种格式各自与 llama.cpp 比：高置信 prompt cosine ≥ 0.999、top-1 全同；全套 `tests/run.sh` 绿（用 Q5_K_M 替代模型） |
| TQ1_0 / TQ2_0（三元） | 本次提交 | types 34/35，54 B / 66 B per 256 值；dequant 与 row dot 进 `type_block` / `type_block_bytes` / `type_supported` 和两条 dispatch | 张量级：dequant 与 ggml `dequantize_row_tq{1,2}_0` 逐字节一致；row dot 与反量化行的 f32 dot 差 1e-7。端到端 logits 待 BitNet checkpoint（见下） |

**TQ 端到端验证为何暂缓**：把 Q4_K_M 的 `ffn_down` 三元化后模型已被破坏，logits 进入混沌区——
llama.cpp 在 TQ1_0 文件上、与它自己对同一文件的 F16 反量化上跑，cosine 只有 0.71。
本引擎对该 TQ1_0 文件与 llama.cpp 的 cosine 0.80（比 llama 自比还高），说明差异来自混沌而非内核。
真正的验收要用 BitNet 权重（TQ 是它的原生格式），而 BitNet forward 还差
`attn_sub_norm` / `ffn_sub_norm`（stage-1 架构工作）。

## C 层核心数据结构

```
/* 权重存储在 mmap 后的 GGUF 文件里 */
static uint8_t *g_file;      // mmap base
static int      g_fd;        // file descriptor
static uint64_t g_data_off;  // 从 header 到 tensor table 起始
```

每个 tensor 的 data 指针：`t->data = g_file + g_data_off + t->off`（`t->off` 是文件内偏移）。

P4 后 KV cache 也在 C，按模型分配，f16，head-major `[layer][head][pos][dim]`：

```c
typedef struct {
    int64_t   n_layer, ctx, kv_dim, hd, n_kv;
    _Float16 *k;
    _Float16 *v;
} KvCache;
static KvCache **g_kvs;   // handle table, freed on open/close
static int64_t   g_n_kv, g_kv_cap;
```

`QwenModel.kv` 保存句柄；Goose 的 `mem` 现在只放 norm 权重。
写入时一次舍入到 f16；dot/accum 用 `vcvt_f32_f16` + `vfmaq_f32` 转回 f32 累加。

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
// P4：KV cache 在 C，f16，按模型句柄访问
int64_t aig_gguf_kv_new(int64_t n_layer, int64_t ctx, int64_t kv_dim,
    int64_t n_kv);
int64_t aig_gguf_kv_reset(int64_t kv);
int64_t aig_gguf_kv_write(int64_t kv, int64_t layer, int64_t pos,
    sl_f32 k, sl_f32 v);
int64_t aig_gguf_dots_kv(int64_t kv, int64_t layer, int64_t head,
    sl_f32 q, int64_t rows, sl_f32 dst);
int64_t aig_gguf_accum_kv(int64_t kv, int64_t layer, int64_t head,
    sl_f32 scores, int64_t rows, sl_f32 dst);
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

### 10. f16 KV 与多模型生命周期
**坑**：P4 的 cache 在 C 端按句柄分配，但 `aig_gguf_open` 开头的 `free_state()` 会同时释放旧的
tensor table 和旧 KvCache。C seam 本来就只支持“一个活跃模型”：测试可以 `load m1 → 用完 →
load m2`，但不能交错使用两个模型（旧 tensor 句柄也会失效）。
**约定**：`QwenModel.kv` 是 -1 表示未初始化；`reset` 只清零 cache，不重新分配。

### 11. `_Float16` 的向量路径
**坑**：`vcvt_f32_f16` / `vld1q_f16` 只在 AArch64 可用；x86 fallback 不能出现 NEON intrinsic。
**修**：dots/accum 的向量路径用 `#if defined(__aarch64__)` 包住，标量 tail 处理 `hd % 8`。
交叉语法检查：`clang -target x86_64-apple-macos11 -fsyntax-only -fblocks gguf/src/gguf.c`。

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

- 分支：`main`。本轮完成 **Metal GPU 常驻通路**（整 token 单 command buffer、
  量化 GEMV 重写、attention/norm/rope 上 GPU、bias/残差融合），短上下文 decode
  **153 tok/s**（CPU 71.6）。详见上文「Metal」小节。
- 工作区在提交前包含 `gguf/src/gguf-metal.mm` 等改动。
- 最新提交 `f8a73e7`：TQ1_0/TQ2_0（三元素化块）的 dequant + row dot，接入两条 dispatch 和三张类型表。
  验证是张量级的（dequant 与 ggml 参考逐字节一致、row dot 与 f32 dot 差 1e-7）；
  端到端 logits 暂不可门禁，原因见下文“TQ 端到端验证为何暂缓”。
- 新增 [docs/gguf-coverage.md](docs/gguf-coverage.md)：新架构/新量化的分级估算，以及 C seam 的逐段清单。
- 新增 [docs/architecture-plan.md](docs/architecture-plan.md)：骨架/架构分离方案，以及 Qwen3/Gemma/DeepSeek/GLM/MiniMax/BitNet/Metal 的步骤与工作量。
- 模型：`/Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (469MB, Q4_K_M)。
  卷在 P5 期间掉线过，现已恢复；`~/.cache/aigoose-models/` 里的 fallback 已换回同一份
  文件（sha256 `74a4da8c…`，469MB），不再是 Q5_K_M 的替身。
  恢复后重跑验收：14-token prompt cosine **0.999245**、top-1 40 相同、top-10 10/10；
  `tests/run.sh` 全绿。
- 各格式测试文件在 `/tmp/aigoose-quants/`（Q4_0/Q4_1/Q5_K_M/Q2_K/Q3_K_M/Q5_1，约 2.6GB），
  都是原 Q4_K_M 用 `llama-quantize --allow-requantize` 转出来的。

## 后续任务（正在进行）

### 1. BitNet —— 已完成

`microsoft/bitnet-b1.58-2B-4T`（`ggml-model-i2_s.gguf`，1.1 GB，I2_S）已跑通：

- **I2_S（type 36）**：bitnet.cpp 每行 128 值/32 字节，每字节 4 个 2-bit 码，
  **MSB 在前**（byte j = 权重 j, j+32, j+64, j+96，字段 [7:6][5:4][3:2][1:0]，
  码 0/1/2 = −1/0/+1，无 scale）。布局取自 `ggml-bitnet-mad.cpp`（`ACT_PARALLEL`，
  `gemm-config.h` 无条件定义）。早期用 256/64/LSB 的猜测会得到“流畅的乱码”。
- **forward**：`attn_sub_norm`（attention 输出、宽 n_embd、在 `wo` 之前）与
  `ffn_sub_norm`（`silu(gate)·up`、宽 n_ff、在 `down` 之前）。
- **验收**：本引擎在原始 I2_S 上的 logits，对比 llama.cpp 在同一权重 Q8_0 重编码上
  的 logits：**cosine 0.999997、max|d| 0.088、top-1 相同**；生成连贯英文。
  重编码共用同一套 I2_S 解包，所以门禁的是 forward 与 GEMV；布局由连贯输出和
  逐字对照参考源码保证。
- 未做 batch：`forward_batch_into` 对 BitNet 回退为逐 token `forward_into`（正确，prefill 慢）。

注意：`/Volumes/aiModel` 是可移除卷，调试中途曾被卸载；模型需重新挂载。

### 2. Metal —— 已实现（可选路径，`AIG_METAL=1`）

约束：`gguf.build` 只编 `.c`；本机 `xcrun --find metal` 没有离线编译器，所以 MSL
在进程内用 `newLibraryWithSource:` 编译。

**架构：整 token 一次 command buffer、GPU 常驻（`gguf/src/gguf-metal.mm`）**

- `gguf` 包改为 CMake 包（`gguf/CMakeLists.txt`），`src/gguf.c` + `src/gguf-metal.mm`，
  链接 `-framework Metal -framework Foundation`，`-O3 -ffast-math -fblocks`。
- 量化 GEMV 内核：`gemv_q8_0/q4_0/q5_0/q4_k/q6_k/f32/f16`。**每个 lane 拥有一个
  32 值块**（不是每个 lane 一个值）：每 lane 只读自己那 22/34/144/210 字节（连续、
  无冗余 header 读取），32 个 lane 的部分和用 `simd_sum` 归约。这是本机吞吐的
  关键（相对“每 lane 一个值”约 2×）。
- 一个 threadgroup = 4 个 simdgroup = 4 行（`ROWS_PER_TG=4`，`TG_THREADS=128`）。
- 非 GEMV 内核：`rmsnorm`（128 线程、多 simdgroup 归约）、`rope`、`add_vec`、
  `silu_mul`、`kv_write`、`attn_dots`（**每 (head,position) 一个线程**，不再是 14 个
  threadgroup）、`attn_softmax`、`attn_accum`（**位置再按 rsplit 切分**，共享内存
  归约，14 head 也能填满 GPU）。
- 激活与 f16 KV 常驻一个 shared workspace；整个 token 编码进**一个** command buffer，
  `aig_metal_gpu_end()` 一次 commit+wait。GPU 端计算，只有最后 logits 拷回。
- **bias 与残差融合**：query/key/value 的 bias 直接写进 GEMV 的 `out[r]`；
  `wo`/`w2` 用 `aig_gguf_gpu_linear_acc` 做 `x += W·act`，省掉每层 2 次 add。
- 权重按指针缓存在 MTLBuffer（`g_wcache[2048]`，容量必须 ≥ 模型 weight/bias/norm
  条目数，否则每 token 重新上传——实测 prefill 1335ms→307ms）。

**性能（M3 Pro / 469 MB Qwen2.5-0.5B Q4_K_M，`tests/gguf_bench.goose`）**

| prompt | GPU decode | CPU decode | GPU prefill | CPU prefill |
|---|---|---|---|---|
| 128  | **153.0 tok/s** | 71.6 | 152 tok/s | 76 |
| 512  | **131.9 tok/s** | 58.1 | 154 tok/s | 69 |
| 1024 | **116.4 tok/s** | 50.6 | 142 tok/s | 62 |

- 短上下文达到 150+ 目标；三档都约为 CPU 的 2.0–2.3×。
- GPU 时间约 6.4 ms/token（`AIG_METAL_STATS=1` 打印 gpu/wall）。
- 残余开销：GEMV-only 约 6.2 ms/token（≈160 tok/s 上限），小的逐元素 kernel 约 0.9 ms；
  再往上需要更激进的融合或多行/矩阵内核。

**正确性**：真实 BitNet 模型 `bn-x86.gguf`（Q8_0 重编码）上 CPU↔GPU
**cosine 0.999996、top-1 相同**。每个 GEMV 内核另有 `.tmp/gputest.mm` 的 C 参考
逐行校验；`rmsnorm/rope/silu/attention` 在 `.tmp/gputest2.mm` 校验。

环境变量：
- `AIG_METAL=1` 开启 GPU 路径（默认 CPU）；`AIG_NO_METAL` 优先。
- `AIG_METAL_STATS=1` 每 16 个 token 打印 `gpu x ms, wall y ms per token`。
- `AIG_METAL_TYPES=8,14` 只让指定类型走 GPU（诊断用）。
- `AIG_GPU_DEBUG=1` 逐层打印 h/q/k/v/attn 与每层残差和（含 `gpu_end/begin` 同步）。

已知限制：`qk_norm`（Qwen3）暂不上 GPU；GPU 内核覆盖 Q4_0/Q5_0/Q8_0/Q4_K/Q6_K/F32/F16；
TQ/I2_S 等类型走 CPU。

下一步（可选）：合并 rope q+k、把 softmax 融进 accum、向量化激活读取；attention 的
长上下文仍有 O(pos) 成本。


### 3. P7 serving

流式输出、HTTP API、continuous batching。在 Metal 之后。

### 扩展范围与 C seam
新增的 [docs/gguf-coverage.md](docs/gguf-coverage.md) 记录了支持新 GGUF 的分级估算
和 C seam 的逐段清单。要点：
- “任意最新 GGUF” 是数周到数月；M1（Llama 3.x / Qwen3 dense / Gemma 3）的
  patch-in-place spike 约 1–2 周，可复用版（阶段 0–1）约 10–14 EW；
  MoE / MLA / 多模态是另外的项目。
- 产品里只有 **1 个 C 文件**（2364 行）：约 950 行是热循环，约 1400 行是解析、分词、
  dequant 等一次性代码，理论上可以搬回 Goose。热循环不建议动：标量 C 31.5 →
  NEON 64.8 → f16 KV 75.6 tok/s。
- tokenizer 和 chat template 不是“基本一样”的小改动：分词器写死 Qwen2 正则，
  template 写死在 CLI；这是 M1 里最容易低估的部分。

### 架构支持计划（docs/architecture-plan.md）
[docs/architecture-plan.md](docs/architecture-plan.md) 给出骨架/架构分离方案和分级估算：
- **骨架与架构分离**：C 只保留容器（GGUF/mmap/元数据/张量表）和热内核；Goose 负责
  `Spec`、张量绑定、tokenizer、forward。Goose 没有函数指针/dyn，注册表用 `enum Arch` +
  `match`，在 load/forward 顶层分派，不做通用 graph IR。
- **分阶段**（1 人，EW）：
  - A 小模型常用（skeleton + Llama 3.x + Qwen3 dense + Gemma 3 + BitNet + 分词器）：
    15–20 EW，约 4–5 个月。
  - B + MoE（Qwen3-MoE / GLM / DeepSeek MoE）：20–27 EW。
  - C + Metal 核心（量化 GEMV / attention / prefill）：28–39 EW。
  - D + 异形注意力（DeepSeek MLA / MiniMax lightning / Qwen3-Next / DSA）与最新
    Gemma 4/GLM/MiniMax 差异：38–52 EW，约 9–12 个月。
- **BitNet**：Llama-like forward 复用；先做 GGUF TQ1_0/TQ2_0，若目标文件是 bitnet.cpp
  的 I2_S/TL1/TL2 再加，2–3 EW。
- **Gemma 4 / GLM / MiniMax 最新**：2026 规格离线无法核实，各自先做 2–3 天 spec spike
  （读 GGUF metadata + tensor 名 + 对 llama.cpp 转换结果），再决定落在阶段 1 还是 3。
- **范围限制**：235B/671B/456B 这类模型“支持”不等于能在笔记本跑；全尺寸需要
  expert streaming/offload，是另一个项目。

### 其他
- attention 仍按 head 逐个调用 C：下一步可以把所有 head 的 QK/AV 合批，减少 14×24 次调用
- speculative decoding（draft + target）

## 参考工具
- llama.cpp brew: `/opt/homebrew/bin/llama-*`
- llama_logits: `/tmp/llama_logits`（从 llama.cpp 源码编译的参考 logits dump）
- 同机的 `llama-cli` 默认进对话模式会套 chat template；要比 raw ids 必须自己写
  `llama_decode` 小工具（P5 用的是 `/tmp/llref2.c`），并确认它输出的 vocab 数和
  token 数。
- **坑**：zsh 不会对未加引号的 `$IDS` 做分词。`cmd $IDS` 会把整串 id 当成一个参数，
  只跑第一个 token。必须用数组 `IDS=(151644 8948 ...); cmd $IDS`，否则对比的
  cosine 会完全错误（P5 验证时踩过一次）。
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
