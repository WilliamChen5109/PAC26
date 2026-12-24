# two-range + K-pack2 优化尝试

## fused-next_n 下降原因

`indexer_mqa_logits_two_range_fused_n.h` 只减少了 case1 每个 block 的一次 locally-streaming/ZA 函数进出，没有减少下列主要工作：

- MOPA 指令数。
- Q/K load 数。
- `svzero_za` 数。
- ZA 读出、ReLU 和 weight reduce 数。
- K pack 数。

因此可节省的成本很小。双路函数同时引入了固定两次的外层循环、Q/weight/output 指针选择和 token 数选择。BiSheng 如果展开外层循环，还可能增加指令缓存和寄存器压力。这些开销超过了 streaming 进出的节省。

所以新实验回到已提速的 `赛题二/indexer_mqa_logits.h`，不包含 fused-next_n。

## 新实验文件

```text
赛题二/indexer_mqa_logits_two_range_kpack2.h
```

## 新修改：两个 dim-pair 交错 K pack

原 full-block K pack 每次只处理一个 dim-pair：

```text
gather t=0  -> store
gather t=16 -> store
gather t=32 -> store
gather t=48 -> store
```

新路径每次处理相邻两个 dim-pair，先发出 8 个独立 gather，再执行 8 个连续 store：

```text
gather pair p:   t=0,16,32,48
gather pair p+1: t=0,16,32,48
store  pair p and p+1
```

目的是增加 gather 之间的独立性，让目标 CPU 的乱序执行能够更好地隐藏 paged KV 访存延迟。同时，`svcntw`、`svptrue_b32` 和 gather offset 从“每 block 构造”改为“每 OpenMP 任务构造一次”，并与 Q pack 共用。

## 不变的部分

- two-range 并行和 `schedule(static,1)` 不变。
- SME kernel 逐行不变。
- case1 的两个 `next_n` 仍分别调用原单路 SME kernel。
- K pack 输出布局仍是 `k_pairs[dim_pair][token]`。
- 只修改 `context_tokens == 64 && svcntw() == 16` 的主路径。每个 batch 的尾 block 仍使用原 pack 循环。
- 没有在 locally-streaming function 中加 gather，不会再触发上次 BiSheng `G_LD1` 后端错误。

## 风险和结果判读

8 个同时存活的 SVE vector 会增加寄存器压力。如果 BiSheng 原本已能自动软件流水，显式改写可能无收益，甚至因 spill 而下降。

测试时应分别记录 case1 和 case2：

- case2 提升更明显：符合预期，因为它的 block 数更多，K pack 占比更高。
- 两个 case 都下降：优先检查汇编是否出现 SVE spill，然后尝试降为只保留 4 个同时存活的 gather 结果。
- case1 下降、case2 上升：可在 `next_n == 1` 时才启用 K-pack2。

## 验证

1. 将新文件作为目标机 `indexer_mqa_logits.h`。
2. 编译并确认无 streaming warning、无 SVE spill warning。
3. 运行 mask 检查和 `cos_diff < 5e-6`。
4. 至少重复 5 次，分别取 case1/case2 中位数。

当前机器为 `x86_64`，未执行 ARM SME 编译和性能测试。
