# 初赛赛题二 · 分页 Indexer 融合算子

主入口是 [indexer_bf16_paged_mqa_logits](indexer_mqa_logits.h)。输入 Q 和分页 KV 使用 BF16。内核按相邻维度成对打包，用 SME BFMOPA 进行 FP32 累加，随后完成 ReLU、加权求和及无效区掩码。每个 KV 块包含 64 个 token，所有测试使用 64 个 head，每个 head 的维度为 128。

| 用例 | Batch | next_n | 平均 KV 长度 |
| --- | ---: | ---: | ---: |
| Case 1 | 32 | 2 | 1,024 |
| Case 2 | 128 | 1 | 4,096 |

在本目录加载毕昇环境，准备 libnuma 开发文件与 numactl。以下命令构建 KUPL 和 OpenMP 两个版本。若只使用 OpenMP，设置 `BUILD_BACKEND=omp`。

```bash
export HPCKIT_ROOT=/path/to/HPCKit/latest
source "$HPCKIT_ROOT/setvars.sh"
BUILD_BACKEND=both bash make.sh
```

在获得计算资源的节点上运行以下命令。脚本按 32 个工作线程配置，默认绑定 CPU 0–31。可用 `CPU_RANGE`、`CPU_NODE` 和 `MEM_NODE` 指定分配到的资源。[分配器](allocator.h)按 CPU 节点号加 16 选择配对内存，迁移平台时需要核对节点拓扑。

```bash
BIN=./main_kupl bash test.sh
BIN=./main_omp bash test.sh
```

[驱动程序](main.cpp)运行 100 次，首轮预热，其余 99 次用于计算平均算子耗时与 TFLOPS。正确性检查对照[双精度参考](ref_mqa_logits.h)，要求掩码一致且 `cos_diff < 5e-6`。本地版驱动额外打印微秒耗时，辅助头文件 `utils.h` 沿用主分支可正常调用的 BF16 转换函数。

- [实验笔记](experiments/notes/)和[历史头文件](experiments/versions/)记录不同阶段，笔记中的文件名对应当时的工作目录。
- [性能分析驱动](profile_kernel.cpp)、[perf 脚本](profile_kernel_perf.sh)与 [PGO 脚本](pgo.sh)用于开发实验。PGO 脚本会通过多瑙提交作业。
- [原题包](../赛题二.zip)保留原始框架。[初赛截图](../文档/indexer.png)来自队伍答辩材料。
