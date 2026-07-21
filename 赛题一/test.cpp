// tensor_contraction_mma_ibcast.cpp
//
// 纯 KUPL MMA 版本（两个 case 都不再用 SME），核心优化：
//   把 B 的广播拆成 panel，用 MPI_Ibcast 双缓冲与 MMA 计算重叠。
//   性能分析显示 Case2 的 MPI_Bcast(≈1.98s) 远大于 MMA 计算(≈0.8s)，
//   通信是瓶颈；panel Ibcast 重叠后总时间受广播带宽约束（Case2≈2.0-2.1s）。
//
// 数据流（两个 case 统一为 per-panel 累加，C 作为跨 pi 累加器）：
//   Case1: B[p][s][r]，按 p 拆成 4 个 panel（每个 s*r）。
//   Case2: B[t][p][r][s]，按 (t,p) 拆成 16 个 panel（每个 r*s）。
//   每个 panel 只计算该 pi 的贡献：pi==0 覆盖写 C，pi>0 读回 C 累加再写。
//   q 维统一 padding 到 32 的倍数（pack_a 补零 + valid_m 存回），无独立 q 尾。
//   s 尾（s 不是 16 的倍数时）按 panel 标量累加；样例 s=10000/4000 均整除 16，尾为空。
//
// 编译（Case1 KUPL MMA + SME ABI runtime；KUPL MMA 需要 SME ABI）：
//   source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh
//   RESOURCE_DIR=$(clang++ --print-resource-dir)
//   SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
//   KUPL_LIB="/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1/kupl/bisheng/release/lib"
//   mpic++ -O3 -std=c++17 -fopenmp -march=armv9-a+sme+sme-f64f64 \
//       -DUSE_KUPL_MMA tensor_contraction_mma_ibcast.cpp \
//       -L"$KUPL_LIB" -lkupl "$SME_RUNTIME" -o tensor_contraction

#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

#ifndef USE_KUPL_MMA
#error "KUPL MMA is required: compile with -DUSE_KUPL_MMA"
#endif

#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
using namespace kupl::tensor;

using namespace std;

//误差校验函数
double check_relative_error(const vector<double>& result, const vector<double>& reference,
                            double tol, int num_report)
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

// 生成随机张量数据（确定性、可并行的 hash 生成器）
vector<double> generate_tensor(size_t n, int seed = 12345)
{
    vector<double> data(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(i) ^
                     (static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ULL);
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        data[i] = static_cast<double>(static_cast<int>(x % 2001) - 1000) / 1000.0;
    }
    return data;
}

namespace {

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
constexpr int MMA_K_MAIN = 512;
constexpr int QB_GROUP = 4;   // 每个 tile 迭代复用 b_tile 的 q 块数

template<int KC>
inline void mma_32x16_k_accum(double *c_tile, const double *a_tile, const double *b_tile)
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

// 累加语义：c_tile += a_tile * b_tile（c_tile 既是输入累加器也是输出）
inline void mma_32x16_runtime_k_accum(double *c_tile, const double *a_tile,
                                      const double *b_tile, int kc)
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

// A[q][r] -> a_tile[kc][32] 列主序，q 越界补零
inline void pack_a_qr_colmajor_padded(const double *A, double *a_tile,
                                      int q_ld, int r_ld, int qb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int m = 0; m < MMA_M; ++m) {
            const int qi = qb + m;
            a_tile[k * MMA_M + m] =
                (qi < q_ld) ? A[static_cast<size_t>(qi) * r_ld + (kb + k)] : 0.0;
        }
    }
}

// Case1 的 B[s][r] -> b_tile[kc][16]（行主序，s 为 N 方向）
inline void pack_b_case1_rowmajor(const double *B, double *b_tile,
                                  int r_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int n = 0; n < MMA_N; ++n) {
            b_tile[k * MMA_N + n] =
                B[static_cast<size_t>(sb + n) * r_ld + (kb + k)];
        }
    }
}

// Case2 的 B[r][s] -> b_tile[kc][16]（s 连续，逐 k 行 memcpy 16 个）
inline void pack_b_case2_rowmajor(const double *B, double *b_tile,
                                  int s_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        memcpy(b_tile + k * MMA_N,
               B + static_cast<size_t>(kb + k) * s_ld + sb,
               sizeof(double) * MMA_N);
    }
}

inline size_t packed_a_offset(int pi, int kb_idx, int qb_idx,
                              int num_k_blocks, int num_q_blocks)
{
    return (((static_cast<size_t>(pi) * num_k_blocks + kb_idx) *
             num_q_blocks + qb_idx) *
            MMA_K_MAIN * MMA_M);
}

// A[p][q][r] 预打包为 [pi][kb][qb][512*32]，q padding 到 q_mma（补零）
void prepack_a_padded(const double *A_local, vector<double> &A_packed,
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
                const double *A_p = A_local + static_cast<size_t>(pi) * q * r;
                double *dst = A_packed.data() +
                    packed_a_offset(pi, kb_idx, qb_idx,
                                    num_k_blocks, num_q_blocks);
                pack_a_qr_colmajor_padded(A_p, dst, q, r, qb, kb, kc);
            }
        }
    }
}

} // namespace

// ============================================================================
// Case1: A[p][q][r] x B[p][s][r] -> C[q][s]
//   C[q,s] = sum_{p,r} A[p,q,r] * B[p,s,r]
//   per-p panel MPI_Ibcast 双缓冲重叠；C 跨 pi 累加。
// ============================================================================
void tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                       vector<double>& C_local, MPI_Comm comm,
                       int p, int q, int r, int s)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = p;
    const size_t panel_size = static_cast<size_t>(s) * r;

    std::unique_ptr<double[]> B_recv_owner[2];
    double *B_recv[2] = {nullptr, nullptr};
    if (rank != 0) {
        B_recv_owner[0].reset(new double[panel_size]);
        B_recv_owner[1].reset(new double[panel_size]);
        B_recv[0] = B_recv_owner[0].get();
        B_recv[1] = B_recv_owner[1].get();
    }

    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;

    MPI_Request panel_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
    auto panel_buffer = [&](int panel, int slot) -> double * {
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_recv[slot];
    };
    auto post_panel = [&](int panel, int slot) {
        MPI_Ibcast(panel_buffer(panel, slot), panel_size, MPI_DOUBLE, 0, comm,
                   &panel_req[slot]);
    };

    post_panel(0, 0);

    vector<double> A_packed;
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);

    const int num_sb = s_mma / MMA_N;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const int num_tiles = num_qbg * num_sb;

    // 每个 panel 复用同一块预打包 B：[sb_idx][kb_idx][kc*MMA_N]（行主序），
    // 只打包一次，避免原来每个 qb_group 重复打包 B（约 num_qbg 倍冗余）。
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;
    vector<double> B_packed(static_cast<size_t>(num_sb) * num_k_blocks * b_block_stride);

    for (int pi = 0; pi < panel_count; ++pi) {
        const int slot = pi & 1;
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        const bool has_next = (pi + 1 < panel_count);
        const int nslot = slot ^ 1;
        if (has_next) post_panel(pi + 1, nslot);

        const double *B_p = panel_buffer(pi, slot); // [s][r]
        const bool first = (pi == 0);

        // panel 级 B 预打包（一次），后续所有 qb_group 直接读。
        #pragma omp parallel for collapse(2) schedule(static)
        for (int sb_idx = 0; sb_idx < num_sb; ++sb_idx) {
            for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                const int kb = kb_idx * MMA_K_MAIN;
                const int kc = min(MMA_K_MAIN, r - kb);
                pack_b_case1_rowmajor(
                    B_p,
                    B_packed.data() +
                        (static_cast<size_t>(sb_idx) * num_k_blocks + kb_idx) *
                            b_block_stride,
                    r, sb_idx * MMA_N, kb, kc);
            }
        }

        // 计算当前 panel；master 线程(tid 0)在算 tile 的间隙驱动下一 panel 广播的
        // MPI 进展以重叠通信，同时它也参与计算（不再空转烧核）。
        int shared_next = 0;
        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            int progress_done = has_next ? 0 : 1;
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);

            while (true) {
                int idx;
                #pragma omp atomic capture
                idx = shared_next++;
                if (idx >= num_tiles) break;

                if (is_master && !progress_done) {
                    MPI_Test(&panel_req[nslot], &progress_done, MPI_STATUS_IGNORE);
                }

                const int qb_group = (idx / num_sb) * q_group_step;
                const int sb_idx = idx % num_sb;
                const int sb = sb_idx * MMA_N;

                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) continue;
                    double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    memset(ct, 0, sizeof(double) * MMA_M * MMA_N);
                    if (!first) {
                        const int valid_m = min(MMA_M, q - qb);
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       static_cast<size_t>(qb + m) * s + sb,
                                   sizeof(double) * MMA_N);
                        }
                    }
                }

                for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                    const int kb = kb_idx * MMA_K_MAIN;
                    const int kc = min(MMA_K_MAIN, r - kb);
                    const double *b_tile =
                        B_packed.data() +
                        (static_cast<size_t>(sb_idx) * num_k_blocks + kb_idx) *
                            b_block_stride;
                    for (int g = 0; g < QB_GROUP; ++g) {
                        const int qb = qb_group + g * MMA_M;
                        if (qb >= q_mma) continue;
                        const int qb_idx = qb / MMA_M;
                        const double *a_tile = A_packed.data() +
                            packed_a_offset(pi, kb_idx, qb_idx,
                                            num_k_blocks, num_q_blocks);
                        mma_32x16_runtime_k_accum(
                            c_tiles.data() + g * MMA_M * MMA_N,
                            a_tile, b_tile, kc);
                    }
                }

                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) continue;
                    const int valid_m = min(MMA_M, q - qb);
                    const double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   static_cast<size_t>(qb + m) * s + sb,
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }

            // master 收尾：确保下一 panel 广播完成（其余线程可能已算完）。
            if (is_master) {
                while (!progress_done) {
                    MPI_Test(&panel_req[nslot], &progress_done, MPI_STATUS_IGNORE);
                }
            }
        }

        // s 尾列 [s_mma, s)（样例 s%16==0 时为空）
        if (s_mma < s) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (int qi = 0; qi < q; ++qi) {
                for (int si = s_mma; si < s; ++si) {
                    double sum = 0.0;
                    const double *a_ptr =
                        A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                    const double *b_ptr =
                        B_p + static_cast<size_t>(si) * r;
                    for (int ri = 0; ri < r; ++ri) {
                        sum += a_ptr[ri] * b_ptr[ri];
                    }
                    const size_t idx = static_cast<size_t>(qi) * s + si;
                    if (first) C_local[idx] = sum; else C_local[idx] += sum;
                }
            }
        }
    }
}

// ============================================================================
// Case2: A[p][q][r] x B[t][p][r][s] -> C[q][t][s]
//   C[q,t,s] = sum_{p,r} A[p,q,r] * B[t,p,r,s]
//   per-(t,p) panel MPI_Ibcast 双缓冲重叠；同一 ti 内跨 pi 用 C 累加。
// ============================================================================
void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;

    std::unique_ptr<double[]> B_recv_owner[2];
    double *B_recv[2] = {nullptr, nullptr};
    if (rank != 0) {
        B_recv_owner[0].reset(new double[panel_size]);
        B_recv_owner[1].reset(new double[panel_size]);
        B_recv[0] = B_recv_owner[0].get();
        B_recv[1] = B_recv_owner[1].get();
    }

    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;

    MPI_Request panel_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
    auto panel_buffer = [&](int panel, int slot) -> double * {
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_recv[slot];
    };
    auto post_panel = [&](int panel, int slot) {
        MPI_Ibcast(panel_buffer(panel, slot), panel_size, MPI_DOUBLE, 0, comm,
                   &panel_req[slot]);
    };

    post_panel(0, 0);

    vector<double> A_packed;
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);

    const int num_sb = s_mma / MMA_N;
    const int num_sbg = (num_sb + SB_GROUP - 1) / SB_GROUP;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const int num_tiles = num_qbg * num_sbg;

    // 每个 panel 复用同一块预打包 B：[sb_idx][kb_idx][kc*MMA_N]（行主序），
    // 只打包一次，避免原来每个 qb_group 重复打包 B（约 num_qbg 倍冗余）。
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;
    vector<double> B_packed(static_cast<size_t>(num_sb) * num_k_blocks * b_block_stride);

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        const bool has_next = (panel + 1 < panel_count);
        const int nslot = slot ^ 1;
        if (has_next) post_panel(panel + 1, nslot);

        const int ti = panel / p;
        const int pi = panel - ti * p;
        const double *B_tp = panel_buffer(panel, slot); // [r][s]
        const bool first = (pi == 0);

        // panel 级 B 预打包（一次），后续所有 qb_group 直接读。
        #pragma omp parallel for collapse(2) schedule(static)
        for (int sb_idx = 0; sb_idx < num_sb; ++sb_idx) {
            for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                const int kb = kb_idx * MMA_K_MAIN;
                const int kc = min(MMA_K_MAIN, r - kb);
                pack_b_case2_rowmajor(
                    B_tp,
                    B_packed.data() +
                        (static_cast<size_t>(sb_idx) * num_k_blocks + kb_idx) *
                            b_block_stride,
                    s, sb_idx * MMA_N, kb, kc);
            }
        }

        // 计算当前 panel；master 线程(tid 0)在算 tile 的间隙驱动下一 panel 广播的
        // MPI 进展以重叠通信，同时它也参与计算（不再空转烧核）。
        int shared_next = 0;
        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            int progress_done = has_next ? 0 : 1;
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);

            while (true) {
                int idx;
                #pragma omp atomic capture
                idx = shared_next++;
                if (idx >= num_tiles) break;

                if (is_master && !progress_done) {
                    MPI_Test(&panel_req[nslot], &progress_done, MPI_STATUS_IGNORE);
                }

                const int qb_group = (idx / num_sb) * q_group_step;
                const int sb_idx = idx % num_sb;
                const int sb = sb_idx * MMA_N;

                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) continue;
                    double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    memset(ct, 0, sizeof(double) * MMA_M * MMA_N);
                    if (!first) {
                        const int valid_m = min(MMA_M, q - qb);
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       ((static_cast<size_t>(qb + m) * t + ti) * s + sb),
                                   sizeof(double) * MMA_N);
                        }
                    }
                }

                for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                    const int kb = kb_idx * MMA_K_MAIN;
                    const int kc = min(MMA_K_MAIN, r - kb);
                    const double *b_tile =
                        B_packed.data() +
                        (static_cast<size_t>(sb_idx) * num_k_blocks + kb_idx) *
                            b_block_stride;
                    for (int g = 0; g < QB_GROUP; ++g) {
                        const int qb = qb_group + g * MMA_M;
                        if (qb >= q_mma) continue;
                        const int qb_idx = qb / MMA_M;
                        const double *a_tile = A_packed.data() +
                            packed_a_offset(pi, kb_idx, qb_idx,
                                            num_k_blocks, num_q_blocks);
                        mma_32x16_runtime_k_accum(
                            c_tiles.data() + g * MMA_M * MMA_N,
                            a_tile, b_tile, kc);
                    }
                }

                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) continue;
                    const int valid_m = min(MMA_M, q - qb);
                    const double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   ((static_cast<size_t>(qb + m) * t + ti) * s + sb),
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }

            // master 收尾：确保下一 panel 广播完成（其余线程可能已算完）。
            if (is_master) {
                while (!progress_done) {
                    MPI_Test(&panel_req[nslot], &progress_done, MPI_STATUS_IGNORE);
                }
            }
        }

        // s 尾列 [s_mma, s)（样例 s%16==0 时为空）
        if (s_mma < s) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (int qi = 0; qi < q; ++qi) {
                for (int si = s_mma; si < s; ++si) {
                    double sum = 0.0;
                    const double *a_ptr =
                        A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                    for (int ri = 0; ri < r; ++ri) {
                        sum += a_ptr[ri] * B_tp[static_cast<size_t>(ri) * s + si];
                    }
                    const size_t idx =
                        (static_cast<size_t>(qi) * t + ti) * s + si;
                    if (first) C_local[idx] = sum; else C_local[idx] += sum;
                }
            }
        }
    }
}

// ====================
// Test Case 1
// ====================
void testcase1(MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const int q = 10000, s = 10000, r = 5000, p = 4;
    const int q_per_proc = q / size; // 1250

    if (rank == 0) {
        cout << "\nTest Case 1: (" << p << "," << q << "," << r << ") x ("
             << p << "," << s << "," << r << ") -> (" << q << "," << s << ")"
             << endl;
        cout << "Case1 path: KUPL MMA + panel Ibcast, master-thread progress overlap" << endl;
    }

    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(static_cast<size_t>(p) * s * r, 67890);
    }

    size_t a_local_size = static_cast<size_t>(p) * q_per_proc * r;
    vector<double> A_local = generate_tensor(a_local_size, 12345);

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    size_t c_local_size = static_cast<size_t>(q_per_proc) * s;
    vector<double> C_local(c_local_size, 0.0);

    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();

    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s\tGFlops: " << gflops << endl;
    }

#ifndef SKIP_VERIFY
    // 验证（朴素参考实现，独立于 MMA）
    vector<double> B_local;
    size_t b_local_size = static_cast<size_t>(p) * s * r;
    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }
    MPI_Bcast(B_local.data(), b_local_size, MPI_DOUBLE, 0, comm);

    vector<double> C_ref(c_local_size, 0.0);
    for (int pi = 0; pi < p; ++pi) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int qi = 0; qi < q_per_proc; ++qi) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                const double *a_ptr =
                    A_local.data() + (static_cast<size_t>(pi) * q_per_proc + qi) * r;
                const double *b_ptr =
                    B_local.data() + (static_cast<size_t>(pi) * s + si) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
                C_ref[static_cast<size_t>(qi) * s + si] += sum;
            }
        }
    }

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
    cout << defaultfloat;
#endif // SKIP_VERIFY
}

// ====================
// Test Case 2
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
             << q_per_proc << "," << t << "," << s << ")" << endl;
        cout << "Case2 path: KUPL MMA + panel Ibcast, master-thread progress overlap" << endl;
    }

    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(static_cast<size_t>(t) * p * r * s, 67890);
    }

    size_t a_local_size = static_cast<size_t>(p) * q_per_proc * r;
    vector<double> A_local = generate_tensor(a_local_size, 12345);

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    size_t c_local_size = static_cast<size_t>(q_per_proc) * t * s;
    vector<double> C_local(c_local_size, 0.0);

    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();

    if (rank == 0) {
        long long total_flops = 2LL * q * t * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s \tGFlops: " << gflops << endl;
    }

#ifndef SKIP_VERIFY
    // 验证（朴素参考实现，独立于 MMA）
    vector<double> B_local;
    size_t b_local_size = static_cast<size_t>(t) * p * s * r;
    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }
    MPI_Bcast(B_local.data(), b_local_size, MPI_DOUBLE, 0, comm);

    vector<double> C_ref(c_local_size, 0.0);
    #pragma omp parallel for schedule(static)
    for (int qi = 0; qi < q_per_proc; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        sum += A_local[static_cast<size_t>(pi) * q_per_proc * r + static_cast<size_t>(qi) * r + ri] *
                               B_local[static_cast<size_t>(ti) * p * r * s + static_cast<size_t>(pi) * r * s + static_cast<size_t>(ri) * s + si];
                    }
                }
                C_ref[static_cast<size_t>(qi) * t * s + static_cast<size_t>(ti) * s + si] = sum;
            }
        }
    }

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
    cout << defaultfloat;
#endif // SKIP_VERIFY
}

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 8) {
        if (rank == 0) {
            cerr << "Error: This test requires exactly 8 MPI processes (got "
                 << size << ")\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    testcase1(MPI_COMM_WORLD);
    testcase2(MPI_COMM_WORLD);

    MPI_Finalize();
    return 0;
}
