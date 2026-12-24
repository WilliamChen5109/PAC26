# PAC 并行应用挑战赛——Indexer融合算子赛题

基于鲲鹏芯片实现`indexer_bf16_mqa_logits`函数（见`indexer_mqa_logits.h`）。

## 编译
采用HPCKit的gcc或bisheng编译器进行编译，HPCKit安装流程参考https://www.hikunpeng.com/developer/hpc/hpckit-download。

指定HPCKit安装目录/path-to-HPCKit，按如下流程加载环境并编译：
### 用GCC编译
```shell
source /path-to-HPCKit/latest/setvars.sh --use-gcc
g++ -O3 -march=armv9-a+sme+sve2 -fopenmp main.cpp -o main
```
### 用Bisheng编译
``` shell
source /path-to-HPCKit/latest/setvars.sh
clang++ -O3 -march=armv9-a+sme+sve2 -fopenmp -rtlib=compiler-rt -unwindlib=libunwind main.cpp -o main
```

## 运行
### 执行命令
在当前目录下配置`test.sh`测试脚本（线程数和绑核配置供参考）：
```shell
NUM_THREADS=32
OMP_NUM_THREADS=$NUM_THREADS OMP_PROC_BIND=close taskset -c 1-$NUM_THREADS numactl -m 16 ./main
```
在当前目录下使用多瑙提交测试任务到指定队列queuename：
```shell
dsub -q queuename -o `pwd`/out_%J.log -e `pwd`/err_%J.log bash test.sh
```
测试任务执行时间一般在`120s`以内。

### 输出示例
```
Total Number of Testcases: 2
================================================================================
Running on Testcase 1:
Parameters: seq_len = 30, seq_len_kv = 16384, num_heads = 64, dim = 128
cos_diff: 2.453593e-14
Performance: 0.018680 TFLOPS
================================================================================
Running on Testcase 2:
Parameters: seq_len = 128, seq_len_kv = 12288, num_heads = 32, dim = 128
cos_diff: 2.253753e-14
Performance: 0.024033 TFLOPS
================================================================================
All Tests Ends
```

精度要求`cos_diff < 5e-6`, 根据测试输出的性能结果`TFLOPS`进行评分。
