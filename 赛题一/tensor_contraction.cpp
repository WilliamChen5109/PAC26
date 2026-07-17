//tensor_contraction.cpp

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>

using namespace std;

//误差校验函数
double check_relative_error(const vector<double>& result, const vector<double>& reference, double tol, int num_report)
{
    double max_error = 0.0;
    int error_count = 0;

    for (size_t i = 0; i < result.size(); ++i) {
        double diff = result[i] - reference[i];
        double err = fabs(diff);

        if (err > tol || isnan(diff)) {
            if ((++error_count) <= num_report) {
                printf("Error at [%ld]: got %.6e, expected %.6e, diff = %.6e\n",
                       i, result[i], reference[i], err);
            }

            max_error = (max_error < err || isnan(err)) ? err : max_error;
        }
    }
    return max_error;
}

// 生成随机张量数据（确定性种子）
vector<double> generate_tensor(size_t n, int seed = 12345)
{
    vector<double> data(n);
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1.0, 1.0);

    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        data[i] = dist(rng);
    }
    return data;
}

void print_tensor(vector<double> &tensor, int p, int q, int r)
{
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < q; ++j) {
            for (int k = 0; k < r; ++k) {
                cout << tensor[i * q * r + j * r + k] << " ";
            }
            cout << endl;
        }
        cout << endl;
    }
}

/* Implementation of the distributed operator */

void tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                       vector<double>& C_local, MPI_Comm comm,
                       int p, int q, int r, int s)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    vector<double> B_buff;
    double *B_local;
    size_t b_local_size = p * s * r;

    if (rank == 0) {
        B_local = B_rank0.data();
    } else {
        B_buff.resize(b_local_size);
        B_local = B_buff.data();
    }

    MPI_Bcast(B_local, b_local_size, MPI_DOUBLE, 0, comm);

    #pragma omp parallel for
    for (int ql = 0; ql < q; ++ql) {
        for (int sl = 0; sl < s; ++sl) {
            double sum = 0.0;
            for (int pi = 0; pi < p; ++pi) {
                const double *a_ptr = A_local.data() + pi * q * r + ql * r;
                const double *b_ptr = B_local + pi * s * r + sl * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
            }
            C_local[ql * s + sl] = sum;
        }
    }
}

// ====================
// Test Case 1: (p,q,r) x (p,s,r) -> (q,s)
// 输入: A[p][q][r], B[p][s][r]
// 输出: C[q][s]
// 划分: 在q维度上划分到8个进程
// ====================
void testcase1(MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const int q = 10000, s = 10000, r = 5000, p = 4;
    const int q_per_proc = q / size; // 5000

    if (rank == 0) {
        cout << "\nTest Case 1: (" << p << "," << q << "," << r << ") x (" 
             << p << "," << s << "," << r << ") -> (" << q << "," << s << ")" << endl;
    }

    // Rank 0 生成完整B数据
    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(p * s * r, 67890);
    }

    // 每个进程需要的数据大小，A和C分布式存储
    size_t a_local_size = p * q_per_proc * r;
    vector<double> A_local;
    A_local = generate_tensor(a_local_size, 12345);

    //计时区开始
    MPI_Barrier(comm);

    double start_time = MPI_Wtime();

    // 使用MPI_Bcast广播B矩阵
    size_t c_local_size = q_per_proc * s;
    vector<double> C_local(c_local_size, 0.0);

    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s);

    MPI_Barrier(comm);

    double end_time = MPI_Wtime();

    //计时区结束

    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s\tGFlops: " << gflops << endl;
    }

    // 验证结果
    vector<double> B_local;
    size_t b_local_size = p * s * r;
    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }
    

    MPI_Bcast(B_local.data(), b_local_size, MPI_DOUBLE, 0, comm);

    vector<double> C_ref(q_per_proc * s, 0.0);
    for (int pi = 0; pi < p; ++pi) {
        #pragma omp parallel for collapse(2)
        for (int qi = 0; qi < q_per_proc; ++qi) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int ri = 0; ri < r; ++ri) {
                    sum += A_local[pi * q_per_proc * r + qi * r + ri] 
                         * B_local[pi * s * r + si * r + ri];
                }
                C_ref[qi * s + si] += sum;
            }
        }
    }

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);

    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL: " : " PASS") << endl;
    cout << defaultfloat;
}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    vector<double> B_buffer;
    double *B_local;
    size_t b_local_size = t * p * s * r;

    if (rank == 0) {
        B_local = B_rank0.data();
    } else {
        B_buffer.resize(b_local_size);
        B_local = B_buffer.data();
    }

    MPI_Bcast(B_local, b_local_size, MPI_DOUBLE, 0, comm);

    #pragma omp parallel for
    for (int ql = 0; ql < q; ++ql) {
        for (int ti = 0; ti < t; ++ti) {
            for (int sl = 0; sl < s; ++sl) {
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    const double *a_ptr = A_local.data() + pi * q * r + ql * r;
                    const double *b_ptr = B_local + ti * p * r * s + pi * r * s + sl;
                    for (int ri = 0; ri < r; ++ri) {
                        sum += a_ptr[ri] * b_ptr[ri * s];
                    }
                }
                C_local[(ql * t + ti) * s + sl] = sum;
            }
        }
    }
}

// ====================
// Test Case 2: (p,q,r) x (t,p,s,r) -> (q,t,s)
// 输入: A[p][q][r], B[t][p][s][r]
// 输出: C[q][t][s]
// 划分: 在q维度上划分到8个进程
// ====================
void testcase2(MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const int q = 5000, s = 4000, r = 5000, p = 4, t = 4;
    const int q_per_proc = q / size; // 1250

    if (rank == 0) {
        cout << "\nTest Case 2: (" << p << "," << q << "," << r << ") x (" 
             << t << "," << p << "," << r << "," << s << ") -> (" 
             << q_per_proc << "," << t << "," << s << ")" << endl;
    }

    // Rank 0 生成完整B数据
    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(t * p * r * s, 67890);
    }

    // 每个进程需要的数据大小
    size_t a_local_size = p * q_per_proc * r;
    vector<double> A_local;
    A_local = generate_tensor(a_local_size, 12345);

    // 计时区开始
    MPI_Barrier(comm);

    double start_time = MPI_Wtime();

    // 本地计算 c_local[q_local][t][s]
    size_t c_local_size = q_per_proc * t * s;
    vector<double> C_local(c_local_size, 0.0);

    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t);

    MPI_Barrier(comm);

    double end_time = MPI_Wtime();
    // 计时区结束

    if (rank == 0) {
        long long total_flops = 2LL * q * t * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s \tGFlops: " << gflops << endl;
    }

    // 验证结果
    vector<double> B_local;
    size_t b_local_size = t * p * s * r;

    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }

    MPI_Bcast(B_local.data(), b_local_size, MPI_DOUBLE, 0, comm);

    vector<double> C_ref(c_local_size, 0.0);
    #pragma omp parallel for
    for (int qi = 0; qi < q_per_proc; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        sum += A_local[pi * q_per_proc * r + qi * r + ri] *
                               B_local[ti * p * r * s + pi * r * s + ri * s + si];
                    }
                }
                C_ref[qi * t * s + ti * s + si] = sum;
            }
        }
    }

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);

    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 8) {
        if (rank == 0) {
            cerr << "Error: This test requires exactly 8 MPI processes (got " << size << ")\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    testcase1(MPI_COMM_WORLD);

    testcase2(MPI_COMM_WORLD);

    MPI_Finalize();
    return 0;
}