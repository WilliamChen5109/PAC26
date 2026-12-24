# 初赛赛题一 · 双精度张量缩并

[基线程序](tensor_contraction.cpp)在内存中生成 FP64 数据，将 q 维分给 8 个 MPI 进程，按进程输出误差检查结果。Case 1 把 `(p,q,r) × (p,s,r)` 缩并为 `(q,s)`，Case 2 把 `(p,q,r) × (t,p,s,r)` 缩并为 `(q,t,s)`。

在已分配的单节点计算资源内从本目录执行。将路径换成实际安装位置，先核对 [rankfile](rankfile_8x36.txt) 的 CPU 编号。默认每个进程 36 个线程。

```bash
export HPCKIT_SET_VARS=/path/to/HPCKit/latest/setvars.sh
source "$HPCKIT_SET_VARS"
mpic++ -O3 -std=c++17 -fopenmp tensor_contraction.cpp -o tensor_contraction
bash run.sh
```

查看每个用例的 `time`、`GFlops` 和 8 个进程的 `PASS` 或 `FAIL`，绝对误差阈值为 `1e-10`。原始文件见[题包](../赛题一.zip)。

[versions/](versions/) 保留此前主分支的 12 个实现。每个文件是独立程序，选一个编译。例如，下面的版本通过两组缓冲区交替发起 `MPI_Ibcast`，按面板重排数据。使用 KUPL 路径时需加载含 `kupl_mma.h` 和 `libkupl` 的工具链。

```bash
mpic++ -O3 -std=c++17 -fopenmp -march=armv9-a+sme+sve2 \
  -DUSE_KUPL_MMA versions/tensor_contraction_no_tail_baseline_gen_check.cpp \
  -lkupl -o tensor_contraction
bash run.sh
```

[答辩中的运行截图](../文档/tensor.png)与[阶段数据](../文档/progress.csv)用于回顾历史实测。不同源文件使用的分块尺寸和内存策略各异。
