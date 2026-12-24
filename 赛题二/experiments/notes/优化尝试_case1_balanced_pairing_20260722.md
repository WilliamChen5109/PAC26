# case1 two-range 长短任务配对优化尝试

## 1. 实验对象

基线文件：

```text
赛题二/indexer_mqa_logits_best_8.911_8.370.h
```

新候选：

```text
赛题二/indexer_mqa_logits_case1_balanced_pairing.h
```

上一个 `case1_fullblock` 候选已由目标机确认是负收益，并已回退为基线兼容入口。本候选从 `8.911/8.370` 基线重新创建，不包含 full-block SME 专用化代码。

## 2. 新方向依据

perf 文档显示 case1 的 SME reducer 占 52.00%，但固定形状 reducer 已实测负收益，说明继续删除少量 SME 循环控制不是当前有效方向。

case1 当前使用 64 个 two-range 任务和 32 线程：

```text
task 0..31  : 每个 batch 的前半 block range
task 32..63 : 每个 batch 的后半 block range
```

在 `schedule(static, 1)` 和 32 线程下，每个线程通常获得一个前半任务和一个后半任务。基线仅用固定 `batch_size / 2` rotation 配对，未使用本次输入的 `context_lens`。当两个被固定配对的 batch 都较长时，该线程更晚到达 OpenMP barrier。

本次不增加任务数，也不改为 dynamic/guided schedule，而是只改变 64 个既有任务的 batch 映射。

## 3. 实现内容

仅在官方 case1 形状启用：

```cpp
next_n == 2 && batch_size == 32
```

进入 OpenMP parallel-for 前：

1. 生成 batch 索引 `0..31`。
2. 按 `context_len` 从长到短排序；长度相同时按 batch 索引排序，保证映射确定。
3. part 0 使用 `order[batch_slot]`。
4. part 1 使用 `order[31 - batch_slot]`。

因此 32 线程的典型静态映射为：

```text
slot 0  : 最长 batch 的前半 + 最短 batch 的后半
slot 1  : 次长 batch 的前半 + 次短 batch 的后半
...
slot 31 : 最短 batch 的前半 + 最长 batch 的后半
```

case2 仍优先使用原 `case2_batch_order` 和物理 block 排序路径；其他 shape 仍使用基线 rotation。

## 4. 静态负载模型

使用 `profile_kernel.cpp` 的 case1 context 生成公式，对每个 half-range 统计实际会进入 SME reducer 的 16-token tile 数，结果为：

| 映射 | 每线程最小 | 每线程最大 | 跨度 | 平均 |
|---|---:|---:|---:|---:|
| 基线固定 rotation | 114 | 144 | 30 | 128.56 |
| 长短反向配对 | 122 | 136 | 14 | 128.56 |

总 SME 工作量没有改变，模型只显示工作量在 32 个静态 slot 间更均匀。该模型没有计入 Q/weight pack、K gather/pack、output mask、cache/NUMA 行为和排序开销，因此不能当作性能结果。

## 5. 正确性与并发边界

- `order[0..31]` 是 batch 的一个排列，part 0 恰好处理每个 batch 一次。
- 反向的 `order[31..0]` 仍是同一排列，part 1 也恰好处理每个 batch 一次。
- 同一 batch 的两个 part 仍使用基线公式 `[0, num_blocks/2)` 和 `[num_blocks/2, num_blocks)`，写入区间不重叠且没有缺块。
- 仍只有 part 1 写该 batch 的 `-INFINITY` mask tail。
- Q/weight pack、K pack、负 block 清零、SME reducer 和浮点运算顺序逐行保持基线。
- 即使实际线程数不是 32，所有 64 个任务仍只执行一次，数值正确性不依赖线程数；只有负载均衡假设依赖比赛配置的 32 线程。

## 6. 风险

- 每次调用增加一次 32 元素排序，属于 OpenMP 并行区前的串行开销。
- part 1 还负责 mask tail；短 context 的 mask 更长，可能抵消一部分“短计算任务”的配对收益。
- 新顺序会改变 KV/Q 的跨线程访问次序，cache 和 NUMA 效果必须实测。
- case2 不进入新排序，但共享 wrapper 的代码布局发生了小幅变化，仍需检查 case2 是否处于基线波动范围。
- 如果 OpenMP 运行时没有使用 32 线程，静态 slot 的长短配对效果会与模型不同。

## 7. 目标机 A/B

生成不覆盖头文件的两个测试源：

```bash
cd 赛题二
sed 's/#include "indexer_mqa_logits.h"/#include "indexer_mqa_logits_best_8.911_8.370.h"/' \
  main.cpp > /tmp/main_case1_pair_baseline.cpp
sed 's/#include "indexer_mqa_logits.h"/#include "indexer_mqa_logits_case1_balanced_pairing.h"/' \
  main.cpp > /tmp/main_case1_pair_candidate.cpp
```

使用比赛工具链分别编译：

```bash
source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh --use-gcc
g++ -O3 -march=armv9-a+sme+sve2 -fopenmp -I. \
  /tmp/main_case1_pair_baseline.cpp -lnuma -o /tmp/main_case1_pair_baseline
g++ -O3 -march=armv9-a+sme+sve2 -fopenmp -I. \
  /tmp/main_case1_pair_candidate.cpp -lnuma -o /tmp/main_case1_pair_candidate
```

运行：

```bash
env -u OMP_PLACES OMP_NUM_THREADS=32 OMP_PROC_BIND=close \
  taskset -c 1-32 /tmp/main_case1_pair_baseline
env -u OMP_PLACES OMP_NUM_THREADS=32 OMP_PROC_BIND=close \
  taskset -c 1-32 /tmp/main_case1_pair_candidate
```

保留标准：

1. mask 一致且两个 case 的 `cos_diff < 5e-6`。
2. 基线和候选交替运行，各至少 5 次，比较中位数。
3. case1 提升必须超过运行波动，case2 必须与基线持平。
4. 若 case1 下降，直接回退本候选，不与其他优化叠加。
5. 小工作集通过后再使用 perf 文档建议的 28/7 datasets 复测。

## 8. 当前验证状态

当前工作机是 `x86_64`，不能执行 Arm SME 编译、精度测试和性能测试。

已完成的本地检查：

- 候选相对基线只增加 case1 排序和 batch 映射，SME、pack、mask 和 case2 block 路径无差异，`git diff --no-index --check` 通过。
- 使用最小 Arm intrinsic stub 执行 C++17 `-fsyntax-only` 通过；该检查不能替代目标 Arm 工具链。
- 全等、升序、降序、最短/最长交替和 `64k-1/64k/64k+1` 五组 context 模式下，每个 `(batch, part)` 都恰好出现一次，所有 block 覆盖无重叠和遗漏。
- profile context 模型中的 SME token-tile 总量不变，每线程负载跨度从 30 降至 14。

候选是否有收益必须由目标机 A/B 决定。
