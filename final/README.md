# PAC 2026 决赛 · 梦溪湖3队

[答辩 PPT](梦溪湖3队.pptx) · [实测记录和曲线数据](evidence/README.md) · [初赛首页](../README.md)

| 赛题 | 提交实现 | 题面参考 | 编译和运行 |
| --- | --- | --- | --- |
| FP64 三张量缩并 | [MPI、SME、KUPL 和 SDMA](tensor_contraction_3way/tensor_contraction_3way_mpi.cpp) | [原始实现](baseline/tensor_contraction_3way/tensor_contraction_3way_mpi.cpp) | [说明](tensor_contraction_3way/) |
| BF16 Indexer | [区间融合算子](indexer_mqa_logits/indexer_mqa_logits.h) | [参考入口](baseline/indexer_mqa_logits/indexer_mqa_logits.h) | [说明](indexer_mqa_logits/) |

两道题的实现均取自队伍提交的 `梦溪湖3队.zip`。仓库展开源码，省去编译产物与重复压缩包。运行脚本沿用赛场的资源配置，调整路径以便从当前目录构建。将 `HPCKIT_SET_VARS` 设为所在平台的 HPCKit 环境脚本绝对路径，队列名可通过 `PAC_QUEUE` 指定，默认值为 `q_pacopt`。

[baseline/](baseline/) 包含从原题包选出的参考实现、说明与原始校验器。两道题共享的头文件和测试驱动放在各自的提交实现目录。若要重新编译 Indexer 基线，可在单独副本中以参考头文件替换同名优化头文件。

决赛张量题两份校验器的容差不同。[随包记录](evidence/README.md)中的 `PASS` 对应 `1e-8`，仓库默认按原题包的 `1e-10` 进行校验。
