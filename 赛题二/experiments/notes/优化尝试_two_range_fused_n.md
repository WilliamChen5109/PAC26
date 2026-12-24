# two-range + fused-next_n 优化尝试

## 基线

本次直接以已确认 FLOPS 更高的 `赛题二/indexer_mqa_logits.h` 为基线，不覆盖该文件。

新实验文件：

```text
赛题二/indexer_mqa_logits_two_range_fused_n.h
```

## 修改内容

case1 中 `next_n == 2`。基线对每个 K block 执行两次：

```text
enter locally-streaming/ZA -> compute n=0 -> leave
enter locally-streaming/ZA -> compute n=1 -> leave
```

新文件增加了非模板函数 `sme_bf16_block_reduce_two`，流程改为：

```text
enter locally-streaming/ZA
  compute n=0
  compute n=1
leave
```

这使 case1 每个 block 的 locally-streaming/ZA 函数调用数从 2 降到 1。

## 保持不变的内容

- 继续使用已有增益的 two-range OpenMP 分块。
- 继续使用 `schedule(static,1)` 和 batch 旋转映射。
- K gather/pack 仍在非 streaming 外层执行，新 SME 函数内只有连续 `svld1_u32`。
- K 仍每个 block 只 pack 一次，两个 `next_n` 共享。
- 每个 `next_n` 内部的 MOPA、ReLU、weight reduce 和 FP32 累加顺序不变。
- case2 `next_n == 1` 继续调用原来的 `sme_bf16_block_reduce`，不走新双路函数。

## 边界处理

case1 的最后一个 block 中：

```text
n=0 valid_len = context_len - 1
n=1 valid_len = context_len
```

双路函数分别接收 `tokens_first` 和 `tokens_second`，因此 context 长度恰好是 64 的倍数时，最后一个 block 正确处理 63/64 个 token。当 `context_len = 64k+1` 时两路分别是 0/1 个 token，第一路循环会直接跳过。

## 验证顺序

1. 把新文件作为目标机的 `indexer_mqa_logits.h`。
2. 编译时确认没有 `undefined-arm-streaming` 警告。
3. 运行正确性检查，确认 mask 一致且 `cos_diff < 5e-6`。
4. 分别比较 case1/case2，至少重复 5 次并取中位数。

预期 case1 可能受益于减少 streaming/ZA 进出；case2 应与当前高分版接近。如果 case1 下降，需要检查 BiSheng 是否将固定两次的外层 `n` 循环展开，导致指令缓存或寄存器压力增加。

## 本地限制

当前工作机为 `x86_64`，无法执行 ARM SME 编译和性能测试。已完成源码 diff、宏配对、输出步长和 63/64 token 边界的静态检查。
