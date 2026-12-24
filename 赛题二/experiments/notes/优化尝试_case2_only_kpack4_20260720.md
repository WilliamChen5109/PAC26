# case2-only K-pack4 优化尝试

## 背景

case2-only K-pack2 在目标机上实测性能下降，因此不合入基线。当前没有保存的目标机汇编或 spill 记录，不能确认下降是由 SVE 寄存器溢出造成。

本轮从已验证的基线逻辑出发，只对 case2 满块 K pack 做更保守的 4-vector 交错实验。

## 候选文件

```text
赛题二/indexer_mqa_logits_two_range_case2_only_kpack4.h
```

基线 `赛题二/indexer_mqa_logits.h` 未改动。

## 改动

新路径仅在以下条件中启用：

```cpp
next_n == 1 && context_tokens == kBlockSize && gather_vlw == 16
```

对每个 dim-pair，先发出 token 0/16/32/48 的 4 个独立 gather，再连续执行 4 个 store。相比失败的 K-pack2：

- 同时存活的 gather 结果从 8 个降到 4 个。
- 不再同时处理两个 dim-pair。
- 仍保留比基线“gather 后立即 store”更多的 load-level parallelism。

case1（`next_n == 2`）、case2 尾块、SME kernel、Q/weight pack、mask fill 和 OpenMP 任务划分均保持基线逻辑。

## 测试与判定

1. 在 Arm SME 目标机上编译，先确认 mask 一致且 `cos_diff < 5e-6`。
2. case1/case2 各至少重复 5 次，比较 FLOPS 中位数。
3. case1 应与基线持平；只有 case2 的提升超过运行波动时才保留。
4. 若 K-pack4 仍下降，则停止手工 K-pack 交错方向，说明编译器/处理器对基线的逐 gather/store 调度更好。
5. 若 K-pack4 提升，再保存两版汇编，确认是否消除 spill，并用 28/7 datasets 复测。

## 本机限制

当前工作机为 `x86_64`，无法编译或运行 Arm SME/SVE 候选，因此本轮只完成源码差异和索引布局的静态核查。
