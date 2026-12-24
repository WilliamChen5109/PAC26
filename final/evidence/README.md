# 决赛实测记录

[答辩 PPT](../梦溪湖3队.pptx) 第 17、18 页同时包含曲线与截图。[progress.csv](progress.csv) 按图表缓存逐行导出 11 个张量版本和 9 个 Indexer 版本，保留图表中的数值精度。初赛对应的 [CSV](../../文档/progress.csv) 结构相同。

| 来源 | 张量 Case 1 / Case 2（s） | Indexer Case 1 / Case 2（TFLOPS） |
| --- | --- | --- |
| 图表起点 | 20.8991 / 13.6636 | 0.01868 / 0.024033 |
| 图表终点 | 0.22 / 0.18 | 14.461446 / 14.424649 |
| 终端截图 | [0.229459 / 0.186480](tensor.png) | [14.461446 / 14.424649](indexer.png) |

原 PPT 第 2 页张量题的基线列填写了 6.24 s 与 4.68 s。在第 17 页图表中，这对数值对应 MMA 初版。README 直接引用终端截图，便于读者逐项核对。

**决赛提交包内的独立实验日志**记录了不同实现的测试。以下每行来自同一次运行。整理时对张量日志中的本机目录做了缩写。

| 张量缩并 | Case 1（s） | Case 2（s） |
| --- | ---: | ---: |
| [direct=full](tensor/out_1914105.log) | 0.231171 | 0.180407 |
| [direct=sdma 第一次](tensor/out_1917474.log) | 0.233740 | 0.183047 |
| [direct=sdma 第二次](tensor/out_1917480.log) | 0.229572 | 0.178032 |
| [mixed46=parent](tensor/out_1920703.log) | 0.233843 | 0.183636 |

四份日志的 `PASS` 均来自绝对容差 `1e-8` 的随包校验器。两组最大绝对误差分别为 `1.382432e-10` 和 `1.264198e-10`，超过原题包校验器的 `1e-10`。

| Indexer | Case 1（TFLOPS） | Case 2（TFLOPS） |
| --- | ---: | ---: |
| [clean_context](indexer/out1.log) | 14.127680 | 14.041285 |
| [clean_baseline](indexer/out2.log) | 14.039549 | 14.211382 |
| [clean_hip11](indexer/out3.log) | 14.004483 | 14.142348 |
| [case_hybrid_dist](indexer/out4.log) | 14.727901 | 14.231369 |

四份 Indexer 日志中两个用例的 `cos_diff` 分别为 `2.842171e-14` 和 `2.642331e-14`。
