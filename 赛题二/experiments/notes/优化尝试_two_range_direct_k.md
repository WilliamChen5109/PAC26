# two-range 优化尝试（direct-K 已回退）

## 1. 基线

本次以 `indexer_mqa_logits_best_8.627_7.691.h` 为基线，基线成绩为：

```text
case1: 8.627 TFLOPS
case2: 7.691 TFLOPS
```

修改后的参赛文件为 `赛题二/indexer_mqa_logits.h`。

## 2. 修改一：case1 每个 batch 拆成两个 block range

case1 只有 32 个 batch，恰好等于 32 个 OpenMP 线程。原实现每个线程只获得一个 batch，`context_len` 的差异会直接形成尾部负载不均，调整 schedule 无法增加任务数。

新实现在 `next_n == 2` 时把每个 batch 的 block 区间等分为两段：

```text
part 0: [0, num_blocks / 2)
part 1: [num_blocks / 2, num_blocks)
```

因此 case1 从 32 个任务增加到 64 个粗粒度任务。每个任务仍连续处理约 5 到 11 个 block，没有改成开销较大的“每 block 一个 OpenMP 任务”。

`part 1` 的 batch 顺序旋转了 `batch_size / 2`，目的是在 32 线程和 `schedule(static,1)` 下，让同一线程拿到两个不同 batch 的半段，而不是重新拼成原来的一个完整 batch。

### 代价

两个 range 使用线程私有的 Q/weight buffer，因此 case1 的 Q pack 会执行两次。这是有意的权衡：避免全局 workspace、额外 barrier 以及跨线程读 Q pack 带来的缓存局部性下降。

## 3. 已回退尝试：case2 直接 gather 原始 K

基线在每个 block 上执行：

```text
gather kv_cache -> store k_pairs -> load k_pairs -> SME MOPA
```

case1 中 `next_n == 2`，`k_pairs` 会被两个 query 共享，所以继续保留 K pack。

case2 中 `next_n == 1`，打包后的 K 只读一次。曾尝试为 SME kernel 增加 `kPackedK=false` 特化，在 dim-pair 循环内直接从 `kv_block[token][dim]` gather K。

目标 BiSheng Enterprise 5.2.0 / clang 19.1.7 对 locally-streaming function 内的 `svld1_gather_s32offset_u32` 给出 `-Wundefined-arm-streaming`，随后在 AArch64 instruction selection 阶段以 `Cannot select: G_LD1` 崩溃。这不是可忽略的 warning，而是工具链/指令模式不支持该生成路径。

direct-K 已从参赛头文件中完全回退。当前 case1 和 case2 都在非 streaming 的外层完成 K gather/pack，SME kernel 内只使用连续 `svld1_u32`。

## 4. 保持不变的部分

- OpenMP 调度保持 `schedule(static,1)`。
- case1 仍每个 block 只 pack 一次 K，然后依次计算两个 `next_n`。case2 也恢复为基线 K pack 路径。
- SME 的 4 个 ZA tile、4 路 reduce accumulator 和 FP32 累加顺序保持不变。
- 两个 block range 写入不相交的 output 区间。只最后一个 range 写 `-INFINITY` mask 尾部。
- case2 的有效长度仍是 `context_len`，每个 block 只处理其中的有效 token。

## 5. 建议的验证步骤

1. 在目标 ARM 工具链上重新编译，确认已不再出现 `undefined-arm-streaming` 和 `Cannot select: G_LD1`。
2. 运行完整正确性检查，确认 `cos_diff < 5e-6` 且 mask 一致。
3. 至少重复 5 次，分别记录 case1 和 case2，使用中位数比较。
4. 同时记录最佳值 8.627/7.691，不要只与当次首次运行比较。

运行：

```bash
cd 赛题二
bash test.sh
```

## 6. 结果判读与回退顺序

- case1 上升、case2 基本不变：说明 two-range 有效，下一步尝试合并两个 `next_n` 的 streaming/ZA 进入。
- case1 下降：先回退 two-range，表明重复 Q pack 和额外 SME 任务超过了尾部均衡收益。
- case2 理论上应接近基线，因为 `next_n == 1` 时 `parts_per_batch == 1`，只剩 `static,1` 的差异。

## 7. 当前验证限制

当前工作机是 `x86_64`，没有 ARM SME 头文件和目标 HPCKit 编译器，因此本地只完成了源码结构、索引范围、并发写区间和 `git diff --check` 检查，尚未执行 ARM 编译、正确性和性能测试。
