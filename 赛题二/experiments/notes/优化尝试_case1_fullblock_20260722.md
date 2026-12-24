# case1 full-block SME 专用化优化尝试

> 目标机结果：case1 为负收益，已放弃该方向。候选头文件已回退为基线兼容入口，以下内容仅保留原实验设计和回退依据。

## 1. 实验对象

基线文件：

```text
赛题二/indexer_mqa_logits_best_8.911_8.370.h
```

候选文件：

```text
赛题二/indexer_mqa_logits_case1_fullblock.h
```

基线文件未修改。原候选已在目标机确认负收益；当前候选文件只包含基线 `indexer_mqa_logits_best_8.911_8.370.h`，不再包含 full-block 专用 reducer。

## 2. 选择该方向的依据

`perf分析与下一步优化方向_20260720.md` 给出的 case1 数据为：

| 指标 | case1 |
|---|---:|
| `sme_bf16_block_reduce` 占比 | 52.00% |
| wrapper 占比 | 24.02% |
| IPC | 1.94 |
| L1D load miss | 9.85% |

SME reducer 是 case1 最大的单一热点。已有实验还表明：

- 把 output mask 移到 Q pack 前或 SME 计算后都会下降，因此本次不再调整 mask 顺序。
- fused-next_n 只减少 streaming 函数进出，没有减少 MOPA、ZA 清零、K/Q load 和 reduce，已实测下降，因此本次不再合并两个 `next_n`。
- case1 已有 64 个 two-range 任务，本次保留原来的 OpenMP 任务划分、`schedule(static, 1)` 和 batch rotation。

基于这些结果，本次只专用化 case1 中占绝大多数的 64-token 完整 block，避免同时改变调度、pack 和 mask，便于单独判断 SME 固定形状内核是否有效。

## 3. 实现内容

候选文件保留原 `sme_bf16_block_reduce` 作为通用路径，并新增：

```cpp
sme_bf16_case1_full_block_reduce(...)
```

专用函数固定目标机的完整 block 形状：

```text
streaming FP32 lanes = 16
token tiles          = 4 x 16
head tiles           = 0/16/32/48
dim pairs            = 64
tokens               = 64
```

相对通用函数，它将以下运行时控制变成固定边界或全真 predicate：

- token tile 数固定为 4。
- 64 heads 固定映射到 4 个 ZA tile，不再执行 head tile 的 `min` 和 `svwhilelt`。
- 完整 token tile 使用 `svptrue_b32()`/`svptrue_b16()`。
- 不再进入通用 reducer 的 `vlw == 16` 分支判断。

wrapper 只有在以下条件全部满足时才尝试专用函数：

```cpp
next_n == 2 &&
context_tokens == 64 &&
tokens_this_n == 64 &&
svcntw() == 16
```

专用函数内部再次检查 `svcntsw() == 16`。如果 streaming VL 不为 16，它在写 output 前返回 `false`，wrapper 随即调用原通用 reducer。

## 4. 正确性边界

专用函数保持通用 VL=16 完整块路径的计算顺序：

1. 每个 token tile 先 `svzero_za()`。
2. 按 `p = 0..63` 顺序加载同一份 Q/K BF16 pair。
3. 依次对 ZA tile 0/1/2/3 执行 MOPA。
4. 每个 tile 按 `r = 0..15` 顺序执行 ReLU 和 weight FMA。
5. 仍按 `(acc0 + acc1) + (acc2 + acc3)` 的顺序规约并写 output。

以下路径完全沿用基线：

- case2（`next_n == 1`）。
- 不完整 block。
- `n=0` 在最后一个 block 只有 63 个 token 的边界。
- non-512-bit streaming VL。
- 负 `block_idx` 的清零逻辑。
- Q/weight/K pack、two-range 分块和 output mask。

因此两个 range 的 output 写区间和 mask 写入线程没有变化，也没有新增共享 workspace 或并发写入。

## 5. 预期收益与风险

预期收益来自减少完整块 SME 调用中的 predicate 构造、边界计算和通用循环控制。case1 平均 context 约为 1024，大部分 block 都是 64-token 完整块，因此该路径覆盖率较高。

该收益可能很小，因为 MOPA 和 ZA reduce 仍占绝大多数指令；新增函数也可能增加代码体积或改变指令布局。只有 case1 多次运行的中位数提升超过波动、同时 case2 不回退时，才应保留候选。

目标机结果确认上述固定形状专用化为负收益。最可能的原因是被删除的 predicate/循环控制只占很小比例，而额外函数体、dispatch、streaming VL 检查和代码布局变化抵消了收益。因此后续候选不再修改 SME reducer，而从 two-range 任务负载均衡方向继续。

## 6. 目标机验证

先为基线和候选分别生成测试源，避免覆盖任一头文件：

```bash
cd 赛题二
sed 's/#include "indexer_mqa_logits.h"/#include "indexer_mqa_logits_best_8.911_8.370.h"/' \
  main.cpp > /tmp/main_case1_baseline.cpp
sed 's/#include "indexer_mqa_logits.h"/#include "indexer_mqa_logits_case1_fullblock.h"/' \
  main.cpp > /tmp/main_case1_fullblock.cpp
```

使用比赛工具链分别编译：

```bash
source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh --use-gcc
g++ -O3 -march=armv9-a+sme+sve2 -fopenmp -I. \
  /tmp/main_case1_baseline.cpp -lnuma -o /tmp/main_case1_baseline
g++ -O3 -march=armv9-a+sme+sve2 -fopenmp -I. \
  /tmp/main_case1_fullblock.cpp -lnuma -o /tmp/main_case1_fullblock
```

每个二进制至少运行 5 次：

```bash
env -u OMP_PLACES OMP_NUM_THREADS=32 OMP_PROC_BIND=close \
  taskset -c 1-32 /tmp/main_case1_baseline
env -u OMP_PLACES OMP_NUM_THREADS=32 OMP_PROC_BIND=close \
  taskset -c 1-32 /tmp/main_case1_fullblock
```

判定顺序：

1. 两个 case 都必须通过 mask 检查，且 `cos_diff < 5e-6`。
2. 分别比较 case1/case2 的 TFLOPS 中位数，不使用单次最佳值。
3. case1 提升未超过运行波动时，视为无稳定收益。
4. case2 理论上未进入新函数；若仍明显下降，应检查函数布局和生成汇编。
5. 小工作集通过后，再按 perf 文档建议用 28/7 datasets 复测，并确保源码、目标文件时间戳一致。

建议在 profile 时分别统计通用和专用 reducer 的周期，确认完整块调用确实迁移到 `sme_bf16_case1_full_block_reduce`，并比较总周期而不是只比较热点百分比。

## 7. 当前验证状态

目标机已确认该候选为负收益，但本次反馈没有附具体重复次数和原始 TFLOPS，因此这里只记录定性结论，不补造数值。当前工作机为 `x86_64`，没有可用的 Arm SME 头文件和比赛目标工具链。

回退前原候选已完成的本地检查：

- 原候选相对基线只有版本标记、专用 reducer 和 case1 dispatch 三处差异，`git diff --no-index --check` 通过。
- 花括号、圆括号和方括号平衡检查通过。
- 使用最小 Arm intrinsic stub 执行 `g++ -std=c++17 -fsyntax-only` 通过；该检查只能发现通用 C++ 语法问题，不能替代目标工具链对 SME intrinsic 和函数属性的检查。
- 枚举 `context_len = 2..8192` 的两个 `next_n` 和所有 block，确认专用路径只在 `tokens_this_n == 64` 时命中，未出现负数或大于 64 的 token 范围。

当前头文件已经回退到基线实现；原专用化代码不再参与编译。
