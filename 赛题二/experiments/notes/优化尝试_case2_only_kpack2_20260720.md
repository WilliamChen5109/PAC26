# case2-only K-pack2 下一步尝试

> 目标机实测结果：性能下降，已放弃该候选并回到基线。原候选代码已收窄为新的 case2-only K-pack4 实验。

## 本轮候选

候选头文件：

```text
赛题二/indexer_mqa_logits_two_range_case2_only_kpack2.h
```

基线仍为：

```text
赛题二/indexer_mqa_logits.h
```

本轮没有改动基线文件。

## 实现内容

只在下列条件同时成立时使用 K-pack2：

```cpp
next_n == 1 && context_tokens == kBlockSize && gather_vlw == 16
```

该路径每次处理相邻的两个 dim-pair，先发出 8 个独立 SVE gather，再执行 8 个 store。目的是增加 gather 之间的指令级并行，尝试降低 case2 full-block K pack 的等待时间。

## 静态核查结果

- case1 的 `next_n == 2`，不进入新路径，继续使用基线的逐 dim-pair gather/store。
- case2 只有 64-token 满块进入 K-pack2，尾块仍使用基线的 predicated pack。
- `kDimPairs == 64`，以 `p += 2` 遍历不会越界。
- 新路径写入的布局仍是 `k_pairs[dim_pair][token]`，与 `sme_bf16_block_reduce` 的输入约定一致。
- SME 计算、Q pack、weight pack、mask fill、two-range 任务划分均未改动。

因此，与基线相比，唯一预期的行为差异是 case2 满块 K pack 的指令排序。

## 本机验证限制

当前机器是 `x86_64`，项目使用 Arm SVE/SME intrinsic 和 `-march=armv9-a+sme+sve2`，因此本机不能完成有效的编译、数值正确性或性能测试。候选版本必须在比赛 Arm 目标机上验证，本文不宣称已获得性能提升。

## 目标机 A/B 步骤

1. 分别使用基线和候选头文件编译，每次编译前记录 `sha256sum indexer_mqa_logits.h`。
2. 先跑正确性，确认 mask 一致且 `cos_diff < 5e-6`。
3. case1/case2 各至少重复 5 次，记录 FLOPS 中位数，不使用单次最佳值。
4. case1 应与基线处于波动范围内；只在 case2 中位数稳定提升时保留候选。
5. 小工作集通过后，再用 case1/case2 = 28/7 datasets 复测。

## 结果判定与后续

| 结果 | 处理 |
|---|---|
| case2 稳定上升，case1 持平 | 保留 case2-only K-pack2 |
| case2 持平 | 视为无稳定收益，不合入基线 |
| case2 下降，汇编有 SVE spill | 改为 case2-only K-pack4，每次只保留一个 dim-pair 的 4 个 gather 结果 |
| case2 下降，汇编无 spill | 说明显式交错未优于编译器/处理器调度，回到基线 |
| case1 明显下降 | 检查生成汇编；新分支或函数布局可能扰动了共享 wrapper |

### K-pack4 的具体形态

如果确认 K-pack2 有 spill，下一版不再两个 dim-pair 交错，而是对单个 `p` 先执行 token 0/16/32/48 的 4 个 gather，再连续写入 4 段 `k_pairs[p]`。这保留了比基线更多的 load-level parallelism，同时将同时存活的 SVE 结果从 8 个降为 4 个。
