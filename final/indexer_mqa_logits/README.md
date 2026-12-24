# 决赛赛题二 · 区间 Indexer 融合算子

[indexer_bf16_mqa_logits](indexer_mqa_logits.h) 对每个查询给出的有效区间做 QK 点积，将 ReLU 后的分数按 head 加权求和。实现按 32 和 64 个 head 分派，用 BF16 数据重排、SME 外积、K 面板复用及动态任务分配减少数据搬运。测试驱动在内存中生成输入。

| 用例 | 查询长度 | KV 长度 | Head 数 | Head 维度 |
| --- | ---: | ---: | ---: | ---: |
| Case 1 | 30 | 16,384 | 64 | 128 |
| Case 2 | 128 | 12,288 | 32 | 128 |

在本目录使用支持 Arm SME、SVE2 和 BF16 的 HPCKit。默认使用多瑙队列 `q_pacopt`，如需更改设置 `PAC_QUEUE`。

```bash
export HPCKIT_SET_VARS=/path/to/HPCKit/latest/setvars.sh
bash make.sh bisheng
bash sub.sh
```

[make.sh](make.sh) 也接受 `gcc`，该编译选项链接 KUPL。已获得资源的计算节点可执行 `bash test.sh`。默认使用 38 个线程、CPU 0–37、内存节点 16，分别由 `NUM_THREADS`、`CPU_LIST`、`MEM_NODE` 配置。

作业日志位于 `log/out/out_<作业号>.log` 和 `log/err/err_<作业号>.log`。[驱动](main.cpp)运行 100 次，跳过首轮计时，对其余 99 次统计 TFLOPS。精度要求为 `cos_diff < 5e-6`。参见[答辩截图](../evidence/indexer.png)、[四份开发记录](../evidence/indexer/)和[题面说明](../baseline/indexer_mqa_logits/README.md)。
