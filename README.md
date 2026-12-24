# PAC26 · 2026 第十三届并行应用挑战赛

**梦溪湖3队 · 优化组**　陈昆、况越、徐伊曼、张涵熙　指导教师 张全

本仓库记录在鲲鹏平台上优化双精度张量缩并和 BF16 Indexer 融合算子的工作。初赛从两个张量的分布式缩并、分页 KV 缓存出发。决赛的张量题增加到三张量连续缩并，Indexer 改为按每个查询的有效区间计算。

[初赛答辩 PPT](文档/PAC2026-梦溪湖3队-初赛.pptx) · [初赛讲稿](文档/PAC2026赛题优化讲解稿_五分钟版.md) · [决赛目录](final/) · [决赛答辩 PPT](final/梦溪湖3队.pptx)

| 阶段 | 赛题一 · 张量缩并 | 赛题二 · Indexer | 优化过程 |
| --- | --- | --- | --- |
| 初赛 | [MPI 与 OpenMP](赛题一/) · [分块和通信版本](赛题一/versions/) | [分页 MQA](赛题二/) · [实验记录](赛题二/experiments/notes/) | [20 条记录](文档/progress.csv) |
| 决赛 | [三张量缩并](final/tensor_contraction_3way/) | [区间 MQA](final/indexer_mqa_logits/) | [20 条记录](final/evidence/progress.csv) · [原始输出](final/evidence/) |

## 初赛

初赛源码和题包在仓库根目录。张量题把工作沿 q 维分配给 8 个 MPI 进程，比较分块打包、非阻塞广播和矩阵指令对吞吐量的影响。Indexer 将 Q 与分散的 KV 块重排成 BF16 数对，使用 SME 做矩阵外积，在输出前完成 ReLU、加权和多头归约。

| 赛题与单位 | Case 1 基线 | Case 1 优化后 | Case 2 基线 | Case 2 优化后 |
| --- | ---: | ---: | ---: | ---: |
| [FP64 张量缩并](文档/tensor.png)（GFLOPS） | 70.3333 | 17,065.6 | 13.3215 | 13,033.5 |
| [分页 Indexer](文档/indexer.png)（TFLOPS） | 0.039544 | 12.358810 | 0.043919 | 13.962110 |

表中数字来自初赛答辩第 2、17、18 页。赛题一保留了原 `main` 的基线和 12 个开发版本，本地材料中没有可与答辩峰值一一对应的最终张量实现。赛题二使用 8 月 9 日的 [test33 源码](赛题二/indexer_mqa_logits.h)。最初发布的[赛题一题包](赛题一.zip)和[赛题二题包](赛题二.zip)也一并保留。

## 决赛

[final/](final/) 收录提交包中的计算源码、编译与提交脚本、题面参考实现和运行日志。下表采用答辩第 17、18 页的**运行截图**。张量题测量 MPI 通信和计算的总秒数，越低越好。Indexer 统计有效点积的吞吐量，越高越好。

| 赛题 | Case 1 | Case 2 |
| --- | ---: | ---: |
| [三张量缩并](final/evidence/tensor.png) | 0.229459 s | 0.186480 s |
| [区间 Indexer](final/evidence/indexer.png) | 14.461446 TFLOPS | 14.424649 TFLOPS |

**校验口径。** 决赛张量题的随包校验器使用绝对容差 `1e-8`。截图中两组最大绝对误差为 `1.382432e-10`、`1.264198e-10`，均超过原题包的 `1e-10`。仓库[保留两份校验器](final/tensor_contraction_3way/)，复现脚本默认按原题包检查。图表、截图及日志分别保留各自记录的精度与数值，详见[数据说明](final/evidence/README.md)。

## 使用环境

目标平台为支持 Arm SME、SVE2 与 BF16 的鲲鹏处理器，使用 [HPCKit](https://www.hikunpeng.com/developer/hpc/hpckit-download)、毕昇、MPI 和 OpenMP。部分实现依赖 KUPL、HBM、SDMA 和赛场的 CPU 绑定方式。每道题的 README 给出了工作目录、构建命令与结果入口。

决赛张量数据共 4,352,000,000 字节，仓库提供[校验清单](final/tensor_contraction_3way/tensor_data.sha256)和[输入生成脚本](final/tensor_contraction_3way/prepare_inputs.sh)。六个输入可从源码重建，两个标准答案从决赛原题包取得。两场答辩中的个人账号、报名编号和本地文件链接已移除。

赛题框架及参考代码保留原文件的版权声明。成绩数字均为队伍归档材料中的测试记录。
