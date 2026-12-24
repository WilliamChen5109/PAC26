# PAC 并行应用挑战赛(决赛)——张量缩并赛题
## 简介
本版本实现3-张量连续缩并，包含两个测试用例：
- **testcase1**: `(s,t,p) × (s,u,q) × (t,u,r) → (p,q,r)`
- **testcase2**: `(s,p,t) × (t,q,u) × (u,r,s) → (p,q,r)`


## 算法说明
样例程序实现如下，不得改变数据规模和精度类型；收缩顺序、通信方式以及缩并算法可以修改。
### testcase1: `(s,t,p) × (s,u,q) × (t,u,r) → (p,q,r)`
- 张量A: `(s,t,p)` = `(4,4000,4000)`，按p维分布
- 张量B: `(s,u,q)` = `(4,4000,4000)`，按q维分布
- 张量C: `(t,u,r)` = `(4000,4000,4)`，全局广播
- **收缩顺序**: B×C over u → D(s,q,t,r)，然后 D×A over s,t

### testcase2: `(s,p,t) × (t,q,u) × (u,r,s) → (p,q,r)`
- 张量A: `(s,p,t)` = `(8000,8000,2)`，按p维分布
- 张量B: `(t,q,u)` = `(2,4000,4000)`，按q维分布
- 张量C: `(u,r,s)` = `(4000,2,8000)`，全局广播
- **收缩顺序**: B×C over u → E(t,q,r,s)，然后 E×A over s,t



### 计时区间
**不可修改计时范围**，计时区间包括 MPI通信+张量缩并计算；文件数据读取和最后多进程数据合并不计入耗时

## 编译
### 用GCC编译
``` shell
source /path-to-HPCKit/latest/setvars.sh --use-gcc
# 以实际HPCKit安装路径为准
mpic++ -O2 -march=armv9-a+sme+sve2 -std=c++17 -fopenmp tensor_contraction_3way_mpi.cpp -o tensor_contraction_3way_mpi

# 如果要查看DEBUG信息，编译时使用宏 -DDEBUG
```
### 用Bisheng编译
``` shell
source /path-to-HPCKit/latest/setvars.sh
# 以实际HPCKit安装路径为准
mpic++ -O2 -march=armv9-a+sme+sve2 -std=c++17 -fopenmp tensor_contraction_3way_mpi.cpp -o tensor_contraction_3way_mpi
```

## 运行
### 运行前准备
创建rankfile_8x36.txt文件，用于MPI任务绑定
```
# 要求8个进程绑分别绑到8个NUMA，这里用的是NUMA ID为8~15的NUMA上的CPU核心ID，每个进程可设置36个线程，每个线程对应一个CPU核心
# 跳过每个NUMA节点的前1个和后1个核心（保留中间36个）
rank 0=localhost slot=305-340
rank 1=localhost slot=343-378
rank 2=localhost slot=381-416
rank 3=localhost slot=419-454
rank 4=localhost slot=457-492
rank 5=localhost slot=495-530
rank 6=localhost slot=533-568
rank 7=localhost slot=571-606
```

检查tensor_data目录下是否有以下输入文件。
```bash
A_tc1.bin  A_tc2.bin  B_tc1.bin  B_tc2.bin  C_tc1.bin  C_tc2.bin
# tc1表示testcase1，tc2表示testcase2；A，B，C对应输入的ABC矩阵
```

### 执行命令
#### 本地执行
``` shell
mpirun -np 8 --rankfile rankfile_8x36.txt --allow-run-as-root -x OMP_NUM_THREADS=36 -x OMP_PLACES=cores -x OMP_PROC_BIND=close ./tensor_contraction_3way_mpi
```

#### 通过多瑙提交作业
编写run.sh脚本
``` shell
source /path-to-HPCKit/latest/setvars.sh --use-gcc;
# 以实际HPCKit安装路径为准
export UCX_TLS=sm,self;
export OMPI_MCA_btl=vader,self;
mpirun -np 8 --rankfile rankfile_8x36.txt -x UCX_TLS -x OMPI_MCA_btl -x OMP_NUM_THREADS=36 -x OMP_PLACES=cores -x OMP_PROC_BIND=close ./tensor_contraction_3way_mpi
```

dsub命令提交作业
``` shell
dsub -q q_pacopt -x job -o `pwd`/out_%J.log -e `pwd`/err_%J.log -rpn 8 "sh ./run.sh"
```

### 输出示例
```
Test Case 1: (s,t,p) x (s,u,q) x (t,u,r) -> (p,q,r), shapes: (4,4000,4000) x (4,4000,4000) x (4000,4000,4) -> (4000,4000,4)
Optimization: Reorder layouts for contiguous inner loops
rank 0 time: 78.6256 s
Result written to tensor_data/result_tc1.bin

Test Case 2: (s,p,t) x (t,q,u) x (u,r,s) -> (p,q,r), shapes: (8000,8000,2) x (2,4000,4000) x (4000,2,8000) -> (8000,4000,2)
Optimization: Reorder layouts for contiguous inner loops
rank 0 time: 39.3483 s
Result written to tensor_data/result_tc2.bin
```

所用时间越短表示性能越好。


### 结果校验
使用verify_result.cpp做结果校验
```bash
clang++ verify_result.cpp -o verify_result      # 编译校验程序
./verify_result tensor_data/result_tc1_check.bin tensor_data/result_tc1.bin 4000 4000 4     #检查testcase1
./verify_result tensor_data/result_tc2_check.bin tensor_data/result_tc2.bin 8000 4000 2     #检查testcase2
```

显示 结果: PASS 即表示检查通过
```
校验配置:
  标准答案: tensor_data/result_tc1.bin
  结果: tensor_data/result_tc1_check.bin
  维度: p=4000, q=4000, r=4
  元素数: 64000000

========================================
结果: PASS
  误差元素数: 0 / 64000000
  最大绝对误差: 0.000000e+00
  最大相对误差: 0.000000e+00
  容差: 1.000000e-10
```
