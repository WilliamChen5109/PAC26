# indexer_mqa_logits_best 优化说明

本文对比：

- 参考实现：`赛题二/ref_mqa_logits.h`
- 优化实现：`赛题二/experiments/versions/indexer_mqa_logits_best_8.627_7.691.h`

优化版基于目标处理器的能力展开：aarch64、SVE、SME、BF16、`smebf16f32`。因此当前版本已经清理掉预编译分支，只保留 SME BF16 路径。

## 1. 计算目标

两份代码计算的是同一个 MQA logits 逻辑。对每个 batch、每个 `next_n`、每个有效 token：

```text
output[n, t] = sum_h max(dot(q[n, h, :], k[t, :]), 0) * weights[n, h]
```

其中：

- `q` 布局是 `[batch_size, next_n, num_heads, dim]`
- `kv_cache` 布局是 `[num_blocks, block_size, 1, dim]`
- 固定参数为 `num_heads = 64`、`dim = 128`、`block_size = 64`
- 无效 token 位置输出 `-INFINITY`

参考实现强调代码直观和正确性；优化实现强调减少内存分配、减少中间结果写回、提高 SIMD/SME 利用率。

## 2. 参考实现的主要开销

参考实现流程在 `ref_mqa_logits.h` 中：

1. 全量初始化 output：

```cpp
std::fill(output.data_ptr(), output.data_ptr() + logits_size, -INFINITY);
```

2. 每个 batch 构造完整 `k_buffer`：

```cpp
std::vector<float> k_buffer(total_tokens * dim, -INFINITY);
```

然后把 paged `kv_cache` 解引用并转换成连续 float。

3. 每个 `(n, h)` 构造一个 `q_vec`：

```cpp
std::vector<float> q_vec(dim);
```

4. 每个 `(n, h)` 构造完整 `scores`：

```cpp
std::vector<AccumType> scores(total_tokens, -INFINITY);
```

5. 循环顺序为：

```text
batch -> n -> head -> token -> dim
```

这个顺序简单，但会产生几个问题：

- `k_buffer` 是整段 context 的 float 拷贝，case2 中每个 batch 约为 `4096 * 128 * sizeof(float) = 2MB`。
- `q_vec` 和 `scores` 在每个 head 上重复分配和初始化。
- `scores` 先写中间数组，再做 ReLU/weight，再累加到 output，内存流量较大。
- `next_n = 2` 时，同一批 K 会被两个 n 重复访问，复用不足。
- 内层 `dim` 是标量循环，没有利用目标 CPU 的 SME BF16 矩阵外积能力。

## 3. 优化版的总体结构

优化版主循环在 `indexer_mqa_logits_best_8.627_7.691.h` 中：

```text
batch -> pack all Q/weights -> block -> pack K block -> n -> SME kernel
```

核心变化是把计算重组为小块矩阵计算：

```text
K_tile[token, dim] x Q_pack[dim, head] -> score[token, head]
```

然后立即对 head 维做：

```text
sum[token] += max(score[token, head], 0) * weight[head]
```

优化版不再保存完整 `scores[token, head]`，而是在 SME kernel 内边算边规约。

## 4. 优化一：删除动态分配和大中间 buffer

参考实现使用 `std::vector` 动态分配：

- `k_buffer(total_tokens * dim)`
- `q_vec(dim)`
- `scores(total_tokens)`

优化版改为线程私有的栈上小 buffer：

```cpp
alignas(64) bfloat16_t q_pair[kMaxNextN][kDimPairs][kHeads * 2];
alignas(64) uint32_t k_pairs[kDimPairs][kBlockSize];
alignas(64) float w_tile[kMaxNextN][kHeads];
int64_t valid_lens[kMaxNextN];
```

收益：

- 避免 `std::vector` 的频繁分配和释放。
- 不再为整个 context 构造 float K buffer。
- 工作集缩小到一个 block：`k_pairs[64][64]`，即每次只处理 64 token。
- 栈上 buffer 64 字节对齐，利于 SVE/SME load/store。

## 5. 优化二：按 block 处理 KV，避免完整 context 搬运

参考实现先把所有 block 的 K 都转成连续 float：

```text
for b in num_blocks:
  for t in block_size:
    for d in dim:
      k_buffer[global_t, d] = to_float(kv_cache[block_idx, t, d])
```

优化版只处理当前 block：

```cpp
const bfloat16_t *__restrict kv_block =
    kv_data + block_idx * kBlockSize * kDim;
```

然后把当前 block 打包成 SME 友好的布局：

```text
k_pairs[p][t] = kv_cache[t][2p : 2p+2]
```

这里 `p = dim / 2`，用 `uint32_t` 一次保存两个 BF16。

收益：

- K 的搬运量从“整个 context”降到“当前 block”。
- 当前 block 的 K 可以被所有 `next_n` 复用。
- `k_pairs[p][t]` 的布局适合 SME outer product：内层按 `p` 累加，token 维由 SVE predicate 控制。

## 6. 优化三：Q 预打包，适配 SME outer product

参考实现对每个 `(n, h)` 都构造 `q_vec`，并在标量 dot 中读取。

优化版在每个 batch 开始时，为所有 `next_n` 打包 Q：

```text
q_pair[n][p][h * 2] = q[n, h, 2p : 2p+2]
```

对应代码使用 SVE gather：

```cpp
const uint32_t *__restrict q_pair_base =
    reinterpret_cast<const uint32_t *>(q_data + q_base + h * kDim + p * 2);
const svuint32_t pairs = svld1_gather_s32offset_u32(
    pg_h, q_pair_base, q_gather_offsets);
svst1_u32(pg_h,
    reinterpret_cast<uint32_t *>(&q_pair[n][p][h * 2]),
    pairs);
```

收益：

- Q 从原始 `[head][dim]` 布局转换为 `[dim_pair][head]` 方向。
- SME kernel 里可以直接按 head tile 读取连续的 Q pair。
- Q pack 只做一次，后续所有 block 复用。

## 7. 优化四：循环顺序改成 K block 复用优先

参考实现核心顺序是：

```text
batch -> n -> head -> token -> dim
```

优化版核心顺序是：

```text
batch -> block -> n
```

其中 Q 和 weight 在 batch 内提前准备好，K 在 block 内准备好。

这对 `next_n = 2` 的 case 很重要。两个 n 使用同一个 paged KV cache，只是有效长度不同：

```text
n = 0: valid_len = context_len - 1
n = 1: valid_len = context_len
```

优化版每个 block 只 pack 一次 K：

```cpp
for (int64_t b = 0; b < num_blocks; ++b) {
    pack K block once;
    for (int64_t n = 0; n < next_n; ++n) {
        sme_bf16_block_reduce(...);
    }
}
```

收益：

- `next_n = 2` 时减少重复 K pack。
- K block 仍在 cache 中时立即用于多个 n。
- 比 `n -> block` 更符合数据复用。

## 8. 优化五：用 SME BF16 outer product 替代标量 dot

参考实现的 dot 是标量循环：

```cpp
for (int64_t d_idx = 0; d_idx < dim; ++d_idx) {
    dot += q_vec[d_idx] * k_buffer[t * dim + d_idx];
}
```

优化版使用 SME BF16 外积：

```cpp
svmopa_za32_bf16_m(0, pg_h0, pg_tokens_bf16, q0, kv);
svmopa_za32_bf16_m(1, pg_h1, pg_tokens_bf16, q1, kv);
svmopa_za32_bf16_m(2, pg_h2, pg_tokens_bf16, q2, kv);
svmopa_za32_bf16_m(3, pg_h3, pg_tokens_bf16, q3, kv);
```

实现方式：

1. `k_pairs[p][token]` 提供 token tile 上的 BF16 K。
2. `q_pair[p][head]` 提供 head tile 上的 BF16 Q。
3. 对 `p = 0..63` 循环做 BF16 outer product。
4. SME ZA accumulator 里得到 `score[token, head]` 的 FP32 累加结果。

收益：

- 一条 SME outer product 同时覆盖 token tile 和 head tile。
- BF16 输入、FP32 累加，匹配硬件能力 `smebf16f32`。
- 充分利用 ZA tile，避免手写标量 dot 的指令吞吐瓶颈。

## 9. 优化六：scores 不落内存，直接 ReLU、加权、规约

参考实现会为每个 head 生成完整 `scores`，再遍历 scores 做 ReLU/weight，最后再遍历 scores 累加到 output。

优化版在 SME kernel 中直接从 ZA 读出一行 score：

```cpp
svfloat32_t score0 = svread_hor_za32_f32_m(zero, pg_tokens_f32, 0, r);
score0 = svmax_n_f32_m(pg_tokens_f32, score0, 0.0f);
acc0 = svmla_n_f32_m(pg_tokens_f32, acc0, score0, weights[h0 + r]);
```

最后只写一次 output：

```cpp
svst1_f32(pg_tokens_f32, output + token_base, acc);
```

收益：

- 删除 `scores` 中间数组。
- ReLU、weight、head reduce 融合到一个 kernel 中。
- output 每个 token 只写最终结果，不做多次读改写。

## 10. 优化七：更精确的 mask 和 output 初始化

参考实现先把整个 output 全部填成 `-INFINITY`：

```cpp
std::fill(output.data_ptr(), output.data_ptr() + logits_size, -INFINITY);
```

然后计算时再跳过非法 token，最后又遍历 `max_model_len` 修正 mask。

优化版提前计算每个 n 的有效长度：

```cpp
valid_lens[n] = context_len - next_n + n + 1;
```

只填无效尾部：

```cpp
std::fill(out_row + valid_lens[n], out_row + max_model_len, -INFINITY);
```

有效部分由每个 block 的计算结果直接覆盖。

收益：

- 避免对有效输出区域做无意义的 `-INFINITY` 初始化。
- 避免最后再次遍历整行 output 做 mask。
- 减少 `batch_size * next_n * max_model_len` 级别的写流量。

## 11. 优化八：固定参数常量化

参考实现使用运行时参数：

```cpp
num_heads
dim
block_size
```

优化版固定为：

```cpp
constexpr int64_t kHeads = 64;
constexpr int64_t kDim = 128;
constexpr int64_t kBlockSize = 64;
constexpr int64_t kDimPairs = kDim / 2;
```

收益：

- 编译器更容易展开循环和消除不必要分支。
- SME kernel 可以围绕固定 tile 组织。
- 减少内层循环里的运行时参数依赖。

## 12. 优化九：针对目标 CPU 清理预编译分支

目标 CPU flags 包含：

```text
aarch64, sve, sme, sme2, bf16, smebf16f32
```

因此当前优化版只保留 SME BF16 路径：

- 保留 `<arm_bf16.h>`
- 保留 `<arm_sve.h>`
- 保留 `<arm_sme.h>`
- 删除 NEON fallback
- 删除非 aarch64 fallback
- 删除 `INDEXER_HAS_SME_BF16` 判断

收益：

- 编译单元更小。
- 不会因为编译宏缺失误走慢路径。
- 代码更贴合比赛运行平台。

代价是这个文件不再是通用 portable 实现，只适用于支持 SME BF16 的 aarch64 平台，并且编译参数需要启用对应 ISA。

## 13. 两份实现的核心差异总结

| 维度 | 参考实现 | 优化实现 |
|---|---|---|
| K 处理 | 整个 context 转 float 到 `k_buffer` | 每次只 pack 当前 block 到 `k_pairs` |
| Q 处理 | 每个 `(n,h)` 创建 `q_vec` | 每个 batch 预打包所有 `q_pair` |
| 中间分数 | 每个 head 创建 `scores` | 不保存 scores，ZA 中直接规约 |
| 计算方式 | 标量 `dim` 循环 | SME BF16 outer product |
| 循环顺序 | `batch -> n -> head -> token -> dim` | `batch -> block -> n -> SME tile` |
| output 初始化 | 全量填 `-INFINITY`，最后再 mask | 只填无效尾部，有效区域直接写结果 |
| 内存分配 | 多个 `std::vector` | 栈上对齐小 buffer |
| 平台适配 | 通用参考代码 | 针对 SME/BF16 aarch64 |

## 14. 优化本质

参考实现把问题当作很多独立 dot product：

```text
for n:
  for h:
    for t:
      dot(q[n,h], k[t])
```

优化实现把问题改写成小 GEMM 加 fused reduce：

```text
for block:
  pack K_tile
  for n:
    scores[token, head] = K_tile[token, dim] x Q[n, dim, head]
    output[token] = reduce_head(max(scores, 0) * weight)
```

这就是主要加速来源：减少内存流量、减少中间结果、提升数据复用，并把最重的 `token * head * dim` 计算交给 SME BF16 硬件执行。
