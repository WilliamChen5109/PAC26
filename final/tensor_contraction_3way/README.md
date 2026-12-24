# 决赛赛题一 · 三张量连续缩并

两个 FP64 用例都将结果按 p 维分布到 8 个 MPI 进程。实现先缩并 A 和 C，在局部生成中间结果，再与 B 缩并。主路径以 36 个固定绑核线程处理打包和分块计算，使用 SME、KUPL、HBM 及 SDMA。驱动在数据读取后开始计时，覆盖通信和计算，停止计时后汇集结果。

| 用例 | 输入布局 | 输出形状 |
| --- | --- | --- |
| Case 1 | `(s,t,p) × (s,u,q) × (t,u,r)` | 4000 × 4000 × 4 |
| Case 2 | `(s,p,t) × (t,q,u) × (u,r,s)` | 8000 × 4000 × 2 |

**1. 准备数据。** 从本目录执行。若有原题包，指定其解压后的 `tensor_data` 绝对路径。六份输入和两份标准答案共 4,352,000,000 字节。文件名与摘要见 [tensor_data.sha256](tensor_data.sha256)。

```bash
export PAC_DATA_DIR=/path/to/tensor_contraction_3way/tensor_data
manifest="$PWD/tensor_data.sha256"
(cd "$PAC_DATA_DIR" && sha256sum -c "$manifest")
```

若缺少输入，使用有 MPI 和 GCC 的 Linux 环境，在**空目录**重建。下面是另一种准备方式。生成器单进程运行，参数 `1` 对应原规模。脚本整理文件名，并在发布到目标目录前逐项核验 SHA-256。

```bash
export PAC_DATA_DIR="$PWD/tensor_data"
bash prepare_inputs.sh
```

六个输入可用于执行计算。校验还需要从原题包复制 `result_tc1_check.bin`、`result_tc2_check.bin` 至同一目录。生成器使用 libstdc++ 的随机数实现，其他标准库可能产生不同的序列。六个生成文件在 Linux x86_64、GCC 9.4 下已与题包逐一核对。

**2. 编译和提交。** 目标环境需要支持 SME 的鲲鹏处理器、毕昇、MPI、KUPL、SDMA 头文件 `mdk_sdma.h` 和库 `libsdma_dk`。按实际安装位置设置变量。若 KUPL 和 SDMA 不在环境默认搜索路径，可设置 `KUPL_ROOT` 和 `SDMA_ROOT`。请先核对 [rankfile_8x36.txt](rankfile_8x36.txt)，默认 CPU 编号覆盖 305–606 中的 8 组核心，允许通过 `PAC_RANKFILE` 指定替代文件。

```bash
export HPCKIT_SET_VARS=/path/to/HPCKit/latest/setvars.sh
bash build.sh
bash submit.sh
```

`submit.sh` 通过多瑙申请单节点 8 个进程。已分配资源时可以直接执行 `bash run.sh`。运行时在 `runs/run.XXXXXXXX/` 建立独立输出目录，链接六份输入，成功后记录到 `.last-run`。每次运行需要约 1.024 GB 输出空间。查看 `out_<作业号>.log` 内的 `rank 0 time` 和 `RUN_DONE`。

**3. 核对两个结果。** 两条命令可分别执行，均检查两个用例。可在模式之后附上日志中 `RUN_DONE` 给出的目录，省略时使用最近成功生成的结果。

```bash
bash verify.sh problem
bash verify.sh submission
```

| 模式 | 校验程序 | 绝对误差容差 |
| --- | --- | ---: |
| `problem`（默认） | [原题包校验器](../baseline/tensor_contraction_3way/verify_result.cpp) | `1e-10` |
| `submission` | [提交包校验器](verify_result.cpp) | `1e-8` |

[答辩截图](../evidence/tensor.png)中两题最大绝对误差分别为 `1.382432e-10` 和 `1.264198e-10`，均可以通过提交包校验，按原题包容差会失败。

归档时补齐了 [env.sh](env.sh)，让 [build.sh](build.sh) 编译实际文件名 `tensor_contraction_3way_mpi.cpp`，并将运行和校验脚本的固定个人路径换成可配置路径。计算源码与两个校验器各自保留归档版本。
