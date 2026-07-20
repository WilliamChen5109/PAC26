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

#ifndef USE_KUPL_MMA
#error "KUPL MMA is required for Case1: compile with -DUSE_KUPL_MMA"
#endif

#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
using namespace kupl::tensor;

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

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
constexpr int MMA_K_MAIN = 512;

template<int KC>
inline void mma_32x16_k_accum(double *c_tile,
                              const double *a_tile,
                              const double *b_tile)
{
    auto shape_a = make_shape(Int<MMA_M>{}, Int<KC>{});
    auto shape_b = make_shape(Int<KC>{}, Int<MMA_N>{});
    auto shape_c = make_shape(Int<MMA_M>{}, Int<MMA_N>{});

    auto stride_a = make_stride(Int<1>{}, Int<MMA_M>{});
    auto stride_b = make_stride(Int<MMA_N>{}, Int<1>{});
    auto stride_c = make_stride(Int<MMA_N>{}, Int<1>{});

    auto tensor_a = make_tensor(const_cast<double *>(a_tile),
                                make_layout(shape_a, stride_a));
    auto tensor_b = make_tensor(const_cast<double *>(b_tile),
                                make_layout(shape_b, stride_b));
    auto tensor_c = make_tensor(c_tile, make_layout(shape_c, stride_c));

    auto mma_atom_shape = make_shape(Int<1>{}, Int<1>{}, Int<KC>{});
    auto tiled_mma =
        make_tiled_mma(Ops<KP36_32x16x1_F64F64F64>{}, mma_atom_shape);
    auto store_atom_shape = make_shape(Int<1>{}, Int<1>{});
    auto tile_store =
        make_tiled_store(Ops<KP36_32x16_F64_STORE>{}, store_atom_shape);

    mma(tiled_mma, tensor_c, tensor_a, tensor_b, tensor_c);
    store(tile_store, tensor_c);
}

inline void mma_32x16_runtime_k_accum(double *c_tile,
                                      const double *a_tile,
                                      const double *b_tile,
                                      int kc)
{
    if (kc == 512) {
        mma_32x16_k_accum<512>(c_tile, a_tile, b_tile);
    } else if (kc == 392) {
        mma_32x16_k_accum<392>(c_tile, a_tile, b_tile);
    } else {
        for (int k = 0; k < kc; ++k) {
            const double *a_col = a_tile + k * MMA_M;
            const double *b_row = b_tile + k * MMA_N;
            for (int m = 0; m < MMA_M; ++m) {
                const double a = a_col[m];
                for (int n = 0; n < MMA_N; ++n) {
                    c_tile[m * MMA_N + n] += a * b_row[n];
                }
            }
        }
    }
}

inline void pack_a_qr_colmajor(const double *A, double *a_tile,
                               int r_ld, int qb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int m = 0; m < MMA_M; ++m) {
            a_tile[k * MMA_M + m] =
                A[static_cast<size_t>(qb + m) * r_ld + kb + k];
        }
    }
}

inline void pack_b_case1_rowmajor(const double *B, double *b_tile,
                                  int r_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int n = 0; n < MMA_N; ++n) {
            b_tile[k * MMA_N + n] =
                B[static_cast<size_t>(sb + n) * r_ld + kb + k];
        }
    }
}

inline size_t packed_a_case1_offset(int pi, int kb_idx, int qb_idx,
                                    int num_k_blocks, int num_q_blocks)
{
    return (((static_cast<size_t>(pi) * num_k_blocks + kb_idx) *
             num_q_blocks + qb_idx) *
            MMA_K_MAIN * MMA_M);
}

void prepack_a_case1(const double *A_local, vector<double> &A_packed,
                     int p, int q, int r, int q_mma)
{
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    A_packed.assign(static_cast<size_t>(p) * num_k_blocks *
                    num_q_blocks * MMA_K_MAIN * MMA_M, 0.0);

    #pragma omp parallel for collapse(3) schedule(static)
    for (int pi = 0; pi < p; ++pi) {
        for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
            for (int qb_idx = 0; qb_idx < num_q_blocks; ++qb_idx) {
                const int kb = kb_idx * MMA_K_MAIN;
                const int qb = qb_idx * MMA_M;
                const int kc = min(MMA_K_MAIN, r - kb);
                const double *A_p =
                    A_local + static_cast<size_t>(pi) * q * r;
                double *dst = A_packed.data() +
                    packed_a_case1_offset(pi, kb_idx, qb_idx,
                                          num_k_blocks, num_q_blocks);
                pack_a_qr_colmajor(A_p, dst, r, qb, kb, kc);
            }
        }
    }
}

void tail_case1(const double *A_local, const double *B_local, double *C_local,
                int p, int q, int r, int s, int q_begin, int s_begin)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int qi = 0; qi < q; ++qi) {
        for (int si = 0; si < s; ++si) {
            if (qi < q_begin && si < s_begin) {
                continue;
            }
            double sum = 0.0;
            for (int pi = 0; pi < p; ++pi) {
                const double *a_ptr =
                    A_local + (static_cast<size_t>(pi) * q + qi) * r;
                const double *b_ptr =
                    B_local + (static_cast<size_t>(pi) * s + si) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
            }
            C_local[static_cast<size_t>(qi) * s + si] = sum;
        }
    }
}

#if defined(__ARM_FEATURE_SME)

__arm_new("za") void sme_gemm_gather_fp64(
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

#define CASE2_ZA4_MOPA4(TILE, PG, BASE)                                      \
    do {                                                                      \
        svfloat64_t vec_a##TILE##0 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 0) * lda);                     \
        svfloat64_t vec_a##TILE##1 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 1) * lda);                     \
        svfloat64_t vec_a##TILE##2 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 2) * lda);                     \
        svfloat64_t vec_a##TILE##3 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 3) * lda);                     \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##0, vec_b0);       \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##1, vec_b1);       \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##2, vec_b2);       \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##3, vec_b3);       \
    } while (0)

#define CASE2_ZA4_MOPA2(TILE, PG, BASE)                                      \
    do {                                                                      \
        svfloat64_t vec_a##TILE##0 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 0) * lda);                     \
        svfloat64_t vec_a##TILE##1 =                                          \
            svld1_f64((PG), A + (BASE) + (k + 1) * lda);                     \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##0, vec_b0);       \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE##1, vec_b1);       \
    } while (0)

#define CASE2_ZA4_MOPA1(TILE, PG, BASE)                                      \
    do {                                                                      \
        svfloat64_t vec_a##TILE = svld1_f64((PG), A + (BASE) + k * lda);     \
        svmopa_za64_f64_m((TILE), (PG), pg_j, vec_a##TILE, vec_b);           \
    } while (0)

#define CASE2_ZA4_STORE(TILE, PG, BASE)                                      \
    do {                                                                      \
        svfloat64_t col_data##TILE =                                          \
            svread_ver_za64_f64_m(svundef_f64(), (PG), (TILE), col);         \
        double *c_ptr##TILE = C + (BASE) + static_cast<size_t>(j + col) * ldc;\
        svst1_f64((PG), c_ptr##TILE, col_data##TILE);                        \
    } while (0)

    for (int i = 0; i < M; i += 4 * svl) {
        const int i0_limit = min(svl, M - i);
        const int i1 = i + svl;
        const int i2 = i + 2 * svl;
        const int i3 = i + 3 * svl;
        const int i1_limit = (i1 < M) ? min(svl, M - i1) : 0;
        const int i2_limit = (i2 < M) ? min(svl, M - i2) : 0;
        const int i3_limit = (i3 < M) ? min(svl, M - i3) : 0;
        const bool has_i1 = (i1_limit > 0);
        const bool has_i2 = (i2_limit > 0);
        const bool has_i3 = (i3_limit > 0);
        svbool_t pg_i0 = svwhilelt_b64(0, i0_limit);
        svbool_t pg_i1 = svwhilelt_b64(0, i1_limit);
        svbool_t pg_i2 = svwhilelt_b64(0, i2_limit);
        svbool_t pg_i3 = svwhilelt_b64(0, i3_limit);

        for (int j = 0; j < N; j += svl) {
            const int j_limit = min(svl, N - j);
            svbool_t pg_j = svwhilelt_b64(0, j_limit);
            svzero_za();

            int k = 0;
            for (; k + 3 < K; k += 4) {
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 0) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b0 = svld1_f64(pg_j, temp_b);
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 1) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b1 = svld1_f64(pg_j, temp_b);
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 2) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b2 = svld1_f64(pg_j, temp_b);
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 3) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b3 = svld1_f64(pg_j, temp_b);

                CASE2_ZA4_MOPA4(0, pg_i0, i);
                if (has_i1) {
                    CASE2_ZA4_MOPA4(1, pg_i1, i1);
                }
                if (has_i2) {
                    CASE2_ZA4_MOPA4(2, pg_i2, i2);
                }
                if (has_i3) {
                    CASE2_ZA4_MOPA4(3, pg_i3, i3);
                }
            }

            for (; k + 1 < K; k += 2) {
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 0) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b0 = svld1_f64(pg_j, temp_b);
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[(k + 1) +
                                    static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b1 = svld1_f64(pg_j, temp_b);

                CASE2_ZA4_MOPA2(0, pg_i0, i);
                if (has_i1) {
                    CASE2_ZA4_MOPA2(1, pg_i1, i1);
                }
                if (has_i2) {
                    CASE2_ZA4_MOPA2(2, pg_i2, i2);
                }
                if (has_i3) {
                    CASE2_ZA4_MOPA2(3, pg_i3, i3);
                }
            }

            for (; k < K; ++k) {
                for (int idx = 0; idx < j_limit; ++idx) {
                    temp_b[idx] = B[k + static_cast<size_t>(j + idx) * ldb];
                }
                svfloat64_t vec_b = svld1_f64(pg_j, temp_b);
                CASE2_ZA4_MOPA1(0, pg_i0, i);
                if (has_i1) {
                    CASE2_ZA4_MOPA1(1, pg_i1, i1);
                }
                if (has_i2) {
                    CASE2_ZA4_MOPA1(2, pg_i2, i2);
                }
                if (has_i3) {
                    CASE2_ZA4_MOPA1(3, pg_i3, i3);
                }
            }

            for (int col = 0; col < j_limit; ++col) {
                CASE2_ZA4_STORE(0, pg_i0, i);
                if (has_i1) {
                    CASE2_ZA4_STORE(1, pg_i1, i1);
                }
                if (has_i2) {
                    CASE2_ZA4_STORE(2, pg_i2, i2);
                }
                if (has_i3) {
                    CASE2_ZA4_STORE(3, pg_i3, i3);
                }
            }
        }
    }

#undef CASE2_ZA4_MOPA4
#undef CASE2_ZA4_MOPA2
#undef CASE2_ZA4_MOPA1
#undef CASE2_ZA4_STORE
}

#else

void sme_gemm_gather_fp64(const int M, const int N, const int K,
                          const double *A, const int lda,
                          const double *B, const int ldb,
                          double *C, const int ldc)
{
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += A[i + k * lda] * B[k + static_cast<size_t>(j) * ldb];
            }
            C[i + static_cast<size_t>(j) * ldc] = sum;
        }
    }
}

#endif

void sme_gemm_gather_parallel(const int M, const int N, const int K,
                              const double *A, const int lda,
                              const double *B, const int ldb,
                              double *C, const int ldc)
{
    constexpr int M_BLOCK = 512;
    constexpr int N_BLOCK = 32;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int ib = 0; ib < M; ib += M_BLOCK) {
        for (int jb = 0; jb < N; jb += N_BLOCK) {
            const int mb = min(M_BLOCK, M - ib);
            const int nb = min(N_BLOCK, N - jb);
            sme_gemm_gather_fp64(mb, nb, K,
                                 A + ib, lda,
                                 B + static_cast<size_t>(jb) * ldb, ldb,
                                 C + ib + static_cast<size_t>(jb) * ldc, ldc);
        }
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

    vector<double> B_buffer;
    double *B_local = nullptr;
    size_t b_local_size = static_cast<size_t>(p) * s * r;

    if (rank == 0) {
        B_local = B_rank0.data();
    } else {
        B_buffer.resize(b_local_size);
        B_local = B_buffer.data();
    }

    MPI_Bcast(B_local, b_local_size, MPI_DOUBLE, 0, comm);

    const int q_mma = (q / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    constexpr int Q_GROUP = 13;
    constexpr int S_GROUP = 2;
    const int q_group_step = MMA_M * Q_GROUP;
    const int s_group_step = MMA_N * S_GROUP;

    vector<double> A_packed;
    prepack_a_case1(A_local.data(), A_packed, p, q, r, q_mma);

    #pragma omp parallel
    {
        vector<double> b_tiles(S_GROUP * MMA_K_MAIN * MMA_N);
        vector<double> c_tiles(Q_GROUP * S_GROUP * MMA_M * MMA_N);

        #pragma omp for collapse(2) schedule(static)
        for (int qb_group = 0; qb_group < q_mma; qb_group += q_group_step) {
            for (int sb_group = 0; sb_group < s_mma; sb_group += s_group_step) {
                fill(c_tiles.begin(), c_tiles.end(), 0.0);

                for (int pi = 0; pi < p; ++pi) {
                    const double *B_p =
                        B_local + static_cast<size_t>(pi) * s * r;

                    for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                        const int kb = kb_idx * MMA_K_MAIN;
                        const int kc = min(MMA_K_MAIN, r - kb);

                        for (int sg = 0; sg < S_GROUP; ++sg) {
                            const int sb = sb_group + sg * MMA_N;
                            if (sb >= s_mma) {
                                continue;
                            }
                            pack_b_case1_rowmajor(
                                B_p,
                                b_tiles.data() + sg * MMA_K_MAIN * MMA_N,
                                r, sb, kb, kc);
                        }

                        for (int qg = 0; qg < Q_GROUP; ++qg) {
                            const int qb = qb_group + qg * MMA_M;
                            if (qb >= q_mma) {
                                continue;
                            }
                            const int qb_idx = qb / MMA_M;
                            const double *a_tile = A_packed.data() +
                                packed_a_case1_offset(pi, kb_idx, qb_idx,
                                                      num_k_blocks,
                                                      num_q_blocks);

                            for (int sg = 0; sg < S_GROUP; ++sg) {
                                const int sb = sb_group + sg * MMA_N;
                                if (sb >= s_mma) {
                                    continue;
                                }
                                double *c_tile = c_tiles.data() +
                                    (qg * S_GROUP + sg) * MMA_M * MMA_N;
                                const double *b_tile = b_tiles.data() +
                                    sg * MMA_K_MAIN * MMA_N;
                                mma_32x16_runtime_k_accum(
                                    c_tile, a_tile, b_tile, kc);
                            }
                        }
                    }
                }

                for (int qg = 0; qg < Q_GROUP; ++qg) {
                    const int qb = qb_group + qg * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    for (int sg = 0; sg < S_GROUP; ++sg) {
                        const int sb = sb_group + sg * MMA_N;
                        if (sb >= s_mma) {
                            continue;
                        }
                        const double *c_tile = c_tiles.data() +
                            (qg * S_GROUP + sg) * MMA_M * MMA_N;
                        for (int m = 0; m < MMA_M; ++m) {
                            memcpy(C_local.data() +
                                       static_cast<size_t>(qb + m) * s + sb,
                                   c_tile + m * MMA_N,
                                   sizeof(double) * MMA_N);
                        }
                    }
                }
            }
        }
    }

    tail_case1(A_local.data(), B_local, C_local.data(),
               p, q, r, s, q_mma, s_mma);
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
// A[p][q][r] x B[t][p][r][s] -> C[q][t][s]
// C[q, t, s] = sum_{p, r} A[p, q, r] * B[t, p, r, s]
void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;
    vector<double> B_panels[2];

    if (rank != 0) {
        B_panels[0].resize(panel_size);
        B_panels[1].resize(panel_size);
    }

    vector<double> C_partial(static_cast<size_t>(q) * s);

    MPI_Request panel_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    auto panel_buffer = [&](int panel, int slot) -> double * {
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_panels[slot].data();
    };

    auto post_panel = [&](int panel, int slot) {
        double *buf = panel_buffer(panel, slot);
        MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm, &panel_req[slot]);
    };

    post_panel(0, 0);

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        const int next_panel = panel + 1;

        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);

        if (next_panel < panel_count) {
            post_panel(next_panel, slot ^ 1);
        }

        const int ti = panel / p;
        const int pi = panel - ti * p;
        const double *B_tp = panel_buffer(panel, slot);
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

        sme_gemm_gather_parallel(s, q, r,
                                 B_tp, s,
                                 A_p, r,
                                 C_out, ldc);

        if (pi != 0) {
            add_case2_partial(C_local.data(), C_partial.data(),
                              q, s, t, ti);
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
