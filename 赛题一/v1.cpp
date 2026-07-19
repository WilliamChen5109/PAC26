//tensor_contraction.cpp
//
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

    // B original layout is B[p][s][r]. Pack each s tile to B_pack[p][r][s_tile]
    // so the inner s loop is contiguous and easy for the compiler/SIMD to use.
    const int S_TILE = 128;
    vector<double> B_pack0(static_cast<size_t>(p) * r * S_TILE);
    vector<double> B_pack1(static_cast<size_t>(p) * r * S_TILE);
    vector<double> *B_packs[2] = {&B_pack0, &B_pack1};
    const int num_tiles = (s + S_TILE - 1) / S_TILE;

    auto tile_size = [&](int tile) {
        const int s0 = tile * S_TILE;
        return min(S_TILE, s - s0);
    };

    auto pack_tile = [&](int tile, vector<double> &B_pack) {
        const int s0 = tile * S_TILE;
        const int sb = min(S_TILE, s - s0);

        if (rank == 0) {
            for (int pi = 0; pi < p; ++pi) {
                for (int ri = 0; ri < r; ++ri) {
                    double *dst = B_pack.data() + (static_cast<size_t>(pi) * r + ri) * sb;
                    for (int sj = 0; sj < sb; ++sj) {
                        dst[sj] = B_rank0[static_cast<size_t>(pi) * s * r
                                          + static_cast<size_t>(s0 + sj) * r + ri];
                    }
                }
            }
        }
    };

    auto compute_tile = [&](int tile, vector<double> &B_pack) {
        const int s0 = tile * S_TILE;
        const int sb = min(S_TILE, s - s0);

        #pragma omp parallel
        {
            vector<double> acc(S_TILE);

            #pragma omp for schedule(static)
            for (int ql = 0; ql < q; ++ql) {
                fill(acc.begin(), acc.begin() + sb, 0.0);

                for (int pi = 0; pi < p; ++pi) {
                    const double *a_ptr = A_local.data() + static_cast<size_t>(pi) * q * r
                                          + static_cast<size_t>(ql) * r;
                    const double *b_base = B_pack.data() + static_cast<size_t>(pi) * r * sb;

                    for (int ri = 0; ri < r; ++ri) {
                        const double a = a_ptr[ri];
                        const double *b_ptr = b_base + static_cast<size_t>(ri) * sb;

                        #pragma omp simd
                        for (int sj = 0; sj < sb; ++sj) {
                            acc[sj] += a * b_ptr[sj];
                        }
                    }
                }

                double *c_ptr = C_local.data() + static_cast<size_t>(ql) * s + s0;
                memcpy(c_ptr, acc.data(), static_cast<size_t>(sb) * sizeof(double));
            }
        }
    };

    if (num_tiles == 0) {
        return;
    }

    pack_tile(0, *B_packs[0]);
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Ibcast(B_packs[0]->data(),
               static_cast<int>(static_cast<size_t>(p) * r * tile_size(0)),
               MPI_DOUBLE, 0, comm, &req);
    MPI_Wait(&req, MPI_STATUS_IGNORE);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int next = tile + 1;
        MPI_Request next_req = MPI_REQUEST_NULL;

        if (next < num_tiles) {
            const int next_buf = next & 1;
            pack_tile(next, *B_packs[next_buf]);
            MPI_Ibcast(B_packs[next_buf]->data(),
                       static_cast<int>(static_cast<size_t>(p) * r * tile_size(next)),
                       MPI_DOUBLE, 0, comm, &next_req);
        }

        compute_tile(tile, *B_packs[cur]);

        if (next < num_tiles) {
            MPI_Wait(&next_req, MPI_STATUS_IGNORE);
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

    vector<double> B_local;
    size_t b_local_size = p * s * r;
    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s\tGFlops: " << gflops << endl;
    }

    // 验证结果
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

    for (int pr = 0; pr < size; ++pr) {
        MPI_Barrier(comm);
        if (rank == pr) {
            cout << "rank " << rank;
            if (max_err > 1e-10 || isnan(max_err)) {
                cout << " Max error: " << scientific << max_err;
            }
            cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL: " : " PASS") << endl;
            cout << defaultfloat;
        }
    }
    MPI_Barrier(comm);
}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    // B is consumed as B[t][p][r][s]. Pack/broadcast one s tile at a time.
    // The packed tile keeps s contiguous for vector updates of C[q][t][s].
    const int S_TILE = 64;
    vector<double> B_pack0(static_cast<size_t>(t) * p * r * S_TILE);
    vector<double> B_pack1(static_cast<size_t>(t) * p * r * S_TILE);
    vector<double> *B_packs[2] = {&B_pack0, &B_pack1};
    const int num_tiles = (s + S_TILE - 1) / S_TILE;

    auto tile_size = [&](int tile) {
        const int s0 = tile * S_TILE;
        return min(S_TILE, s - s0);
    };

    auto pack_tile = [&](int tile, vector<double> &B_pack) {
        const int s0 = tile * S_TILE;
        const int sb = min(S_TILE, s - s0);

        if (rank == 0) {
            for (int ti = 0; ti < t; ++ti) {
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        double *dst = B_pack.data()
                                      + (((static_cast<size_t>(ti) * p + pi) * r + ri) * sb);
                        const double *src = B_rank0.data()
                                            + static_cast<size_t>(ti) * p * r * s
                                            + static_cast<size_t>(pi) * r * s
                                            + static_cast<size_t>(ri) * s + s0;
                        memcpy(dst, src, static_cast<size_t>(sb) * sizeof(double));
                    }
                }
            }
        }
    };

    auto compute_tile = [&](int tile, vector<double> &B_pack) {
        const int s0 = tile * S_TILE;
        const int sb = min(S_TILE, s - s0);

        #pragma omp parallel
        {
            vector<double> acc(S_TILE);

            #pragma omp for collapse(2) schedule(static)
            for (int ql = 0; ql < q; ++ql) {
                for (int ti = 0; ti < t; ++ti) {
                    fill(acc.begin(), acc.begin() + sb, 0.0);

                    for (int pi = 0; pi < p; ++pi) {
                        const double *a_ptr = A_local.data() + static_cast<size_t>(pi) * q * r
                                              + static_cast<size_t>(ql) * r;
                        const double *b_base = B_pack.data()
                                               + (static_cast<size_t>(ti) * p + pi) * r * sb;

                        for (int ri = 0; ri < r; ++ri) {
                            const double a = a_ptr[ri];
                            const double *b_ptr = b_base + static_cast<size_t>(ri) * sb;

                            #pragma omp simd
                            for (int sj = 0; sj < sb; ++sj) {
                                acc[sj] += a * b_ptr[sj];
                            }
                        }
                    }

                    double *c_ptr = C_local.data()
                                    + (static_cast<size_t>(ql) * t + ti) * s + s0;
                    memcpy(c_ptr, acc.data(), static_cast<size_t>(sb) * sizeof(double));
                }
            }
        }
    };

    if (num_tiles == 0) {
        return;
    }

    pack_tile(0, *B_packs[0]);
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Ibcast(B_packs[0]->data(),
               static_cast<int>(static_cast<size_t>(t) * p * r * tile_size(0)),
               MPI_DOUBLE, 0, comm, &req);
    MPI_Wait(&req, MPI_STATUS_IGNORE);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int next = tile + 1;
        MPI_Request next_req = MPI_REQUEST_NULL;

        if (next < num_tiles) {
            const int next_buf = next & 1;
            pack_tile(next, *B_packs[next_buf]);
            MPI_Ibcast(B_packs[next_buf]->data(),
                       static_cast<int>(static_cast<size_t>(t) * p * r * tile_size(next)),
                       MPI_DOUBLE, 0, comm, &next_req);
        }

        compute_tile(tile, *B_packs[cur]);

        if (next < num_tiles) {
            MPI_Wait(&next_req, MPI_STATUS_IGNORE);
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
    const int q_per_proc = q / size; // 625

    if (rank == 0) {
        cout << "\nTest Case 2: (" << p << "," << q << "," << r << ") x (" 
             << t << "," << p << "," << r << "," << s << ") -> (" 
             << q << "," << t << "," << s << ")" << endl;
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

    for (int pr = 0; pr < size; ++pr) {
        MPI_Barrier(comm);
        if (rank == pr) {
            cout << "rank " << rank;
            if (max_err > 1e-10 || isnan(max_err)) {
                cout << " Max error: " << scientific << max_err;
            }
            cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
            cout << defaultfloat;
        }
    }
    MPI_Barrier(comm);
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
