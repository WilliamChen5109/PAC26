//tensor_contraction.cpp

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>

#if !defined(__ARM_FEATURE_SME)
#error "SME is required: compile with an SME-enabled target such as -march=armv9-a+sme"
#endif

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#endif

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

namespace {

#if defined(__ARM_FEATURE_SME)

__arm_new("za") void sme_gemm_fp64(
    const int M,
    const int N,
    const int K,
    const double *__restrict A,
    const int lda,
    const double *__restrict B,
    const int ldb,
    double *__restrict C,
    const int ldc) __arm_streaming
{
    const int svl = svcntd();
    constexpr int SME_MAX_FP64_LANES = 32;
    alignas(64) double temp_b[SME_MAX_FP64_LANES];

    for (int i = 0; i < M; i += svl) {
        const int i_limit = min(svl, M - i);
        svbool_t pg_i = svwhilelt_b64(0, i_limit);

        for (int j = 0; j < N; j += svl) {
            const int j_limit = min(svl, N - j);
            svbool_t pg_j = svwhilelt_b64(0, j_limit);
            svzero_za();

            int k = 0;

            for (; k + 3 < K; k += 4) {
                svfloat64_t vec_a0 = svld1_f64(pg_i, A + i + (k + 0) * lda);
                svfloat64_t vec_a1 = svld1_f64(pg_i, A + i + (k + 1) * lda);
                svfloat64_t vec_a2 = svld1_f64(pg_i, A + i + (k + 2) * lda);
                svfloat64_t vec_a3 = svld1_f64(pg_i, A + i + (k + 3) * lda);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 0) + (j + idx) * ldb];
                }
                svfloat64_t vec_b0 = svld1_f64(pg_j, temp_b);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 1) + (j + idx) * ldb];
                }
                svfloat64_t vec_b1 = svld1_f64(pg_j, temp_b);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 2) + (j + idx) * ldb];
                }
                svfloat64_t vec_b2 = svld1_f64(pg_j, temp_b);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 3) + (j + idx) * ldb];
                }
                svfloat64_t vec_b3 = svld1_f64(pg_j, temp_b);

                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a0, vec_b0);
                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a1, vec_b1);
                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a2, vec_b2);
                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a3, vec_b3);
            }

            for (; k + 1 < K; k += 2) {
                svfloat64_t vec_a0 = svld1_f64(pg_i, A + i + (k + 0) * lda);
                svfloat64_t vec_a1 = svld1_f64(pg_i, A + i + (k + 1) * lda);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 0) + (j + idx) * ldb];
                }
                svfloat64_t vec_b0 = svld1_f64(pg_j, temp_b);

                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 1) + (j + idx) * ldb];
                }
                svfloat64_t vec_b1 = svld1_f64(pg_j, temp_b);

                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a0, vec_b0);
                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a1, vec_b1);
            }

            for (; k < K; ++k) {
                svfloat64_t vec_a = svld1_f64(pg_i, A + i + k * lda);
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[k + (j + idx) * ldb];
                }
                svfloat64_t vec_b = svld1_f64(pg_j, temp_b);
                svmopa_za64_f64_m(0, pg_i, pg_j, vec_a, vec_b);
            }

            for (int col = 0; col < j_limit; ++col) {
                svfloat64_t col_data =
                    svread_ver_za64_f64_m(svundef_f64(), pg_i, 0, col);
                svst1_f64(pg_i, C + i + (j + col) * ldc, col_data);
            }
        }
    }
}

#else

void sme_gemm_fp64(const int M, const int N, const int K,
                   const double *A, const int lda,
                   const double *B, const int ldb,
                   double *C, const int ldc)
{
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += A[i + k * lda] * B[k + j * ldb];
            }
            C[i + j * ldc] = sum;
        }
    }
}

#endif

void sme_gemm_parallel(const int M, const int N, const int K,
                       const double *A, const int lda,
                       const double *B, const int ldb,
                       double *C, const int ldc)
{
    constexpr int M_BLOCK = 256;
    constexpr int N_BLOCK = 32;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int ib = 0; ib < M; ib += M_BLOCK) {
        for (int jb = 0; jb < N; jb += N_BLOCK) {
            const int mb = min(M_BLOCK, M - ib);
            const int nb = min(N_BLOCK, N - jb);
            sme_gemm_fp64(mb, nb, K,
                          A + ib, lda,
                          B + static_cast<size_t>(jb) * ldb, ldb,
                          C + ib + static_cast<size_t>(jb) * ldc, ldc);
        }
    }
}

void pack_case1_b_for_sme(const double *B, double *B_packed, int s, int r)
{
    constexpr int TILE = 32;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int sb = 0; sb < s; sb += TILE) {
        for (int kb = 0; kb < r; kb += TILE) {
            alignas(64) double tile[TILE][TILE];
            const int sn = min(TILE, s - sb);
            const int kn = min(TILE, r - kb);

            for (int si = 0; si < sn; ++si) {
                const double *src = B + static_cast<size_t>(sb + si) * r + kb;
                memcpy(tile[si], src, sizeof(double) * kn);
            }

            for (int ki = 0; ki < kn; ++ki) {
                double *dst = B_packed + static_cast<size_t>(kb + ki) * s + sb;
                for (int si = 0; si < sn; ++si) {
                    dst[si] = tile[si][ki];
                }
            }
        }
    }
}

void add_case1_partial(double *C, const double *partial, size_t count)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        C[i] += partial[i];
    }
}

void add_case2_partial(double *C, const double *partial,
                       int q, int s, int t, int ti)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int qi = 0; qi < q; ++qi) {
        for (int si = 0; si < s; ++si) {
            C[(static_cast<size_t>(qi) * t + ti) * s + si] +=
                partial[static_cast<size_t>(qi) * s + si];
        }
    }
}

} // namespace

// A[p][q][r] x B[p][s][r] -> C[q][s]
//C[q, s] = sum_{p, r} A[p, q, r] * B[p, s, r]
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

    vector<double> B_packed(static_cast<size_t>(s) * r);
    vector<double> C_partial(static_cast<size_t>(q) * s);

    for (int pi = 0; pi < p; ++pi) {
        const double *B_p = B_local + static_cast<size_t>(pi) * s * r;
        const double *A_p = A_local.data() + static_cast<size_t>(pi) * q * r;
        pack_case1_b_for_sme(B_p, B_packed.data(), s, r);

        double *C_out = (pi == 0) ? C_local.data() : C_partial.data();
        sme_gemm_parallel(s, q, r,
                          B_packed.data(), s,
                          A_p, r,
                          C_out, s);

        if (pi != 0) {
            add_case1_partial(C_local.data(), C_partial.data(),
                              static_cast<size_t>(q) * s);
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
//A[p][q][r] x B[t][p][s][r] -> C[q][t][s]
//C[q, t, s] = sum_{p, r} A[p, q, r] * B[t, p, s, r]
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

    vector<double> C_partial(static_cast<size_t>(q) * s);

    for (int ti = 0; ti < t; ++ti) {
        for (int pi = 0; pi < p; ++pi) {
            const double *B_tp =
                B_local + (static_cast<size_t>(ti) * p + pi) * r * s;
            const double *A_p =
                A_local.data() + static_cast<size_t>(pi) * q * r;

            double *C_out;
            int ldc;
            if (pi == 0) {
                C_out = C_local.data() + static_cast<size_t>(ti) * s;
                ldc = t * s;
            } else {
                C_out = C_partial.data();
                ldc = s;
            }

            sme_gemm_parallel(s, q, r,
                              B_tp, s,
                              A_p, r,
                              C_out, ldc);

            if (pi != 0) {
                add_case2_partial(C_local.data(), C_partial.data(),
                                  q, s, t, ti);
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
