// tensor_contraction_mma_backup.cpp
// Backup of the MMA-only version before adding the optional HBM data path.

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#ifdef USE_KUPL_MMA
#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
using namespace kupl::tensor;
#endif

using namespace std;

namespace {

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
constexpr int MMA_K_MAIN = 512;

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

template<int KC>
inline void mma_32x16_k_accum(double *c_tile, const double *a_tile, const double *b_tile)
{
#ifdef USE_KUPL_MMA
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
#else
    for (int k = 0; k < KC; ++k) {
        const double *a_col = a_tile + k * MMA_M;
        const double *b_row = b_tile + k * MMA_N;
        for (int m = 0; m < MMA_M; ++m) {
            double a = a_col[m];
            for (int n = 0; n < MMA_N; ++n) {
                c_tile[m * MMA_N + n] += a * b_row[n];
            }
        }
    }
#endif
}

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
                double a = a_col[m];
                for (int n = 0; n < MMA_N; ++n) {
                    c_tile[m * MMA_N + n] += a * b_row[n];
                }
            }
        }
    }
}

inline void pack_a_qr_colmajor(const double *A, double *a_tile,
                               int q_ld, int r_ld, int qb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int m = 0; m < MMA_M; ++m) {
            a_tile[k * MMA_M + m] = A[(qb + m) * r_ld + (kb + k)];
        }
    }
}

inline void pack_a_qr_colmajor_padded(const double *A, double *a_tile,
                                      int q_ld, int r_ld, int qb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int m = 0; m < MMA_M; ++m) {
            int qi = qb + m;
            a_tile[k * MMA_M + m] =
                (qi < q_ld) ? A[qi * r_ld + (kb + k)] : 0.0;
        }
    }
}

inline void pack_b_case1_rowmajor(const double *B, double *b_tile,
                                  int s_ld, int r_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        for (int n = 0; n < MMA_N; ++n) {
            b_tile[k * MMA_N + n] = B[(sb + n) * r_ld + (kb + k)];
        }
    }
}

inline void pack_b_case2_rowmajor(const double *B, double *b_tile,
                                  int s_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        memcpy(b_tile + k * MMA_N, B + (kb + k) * s_ld + sb,
               sizeof(double) * MMA_N);
    }
}

inline size_t packed_a_case1_offset(int pi, int kb_idx, int qb_idx,
                                    int num_k_blocks, int num_q_blocks)
{
    return (((static_cast<size_t>(pi) * num_k_blocks + kb_idx) *
             num_q_blocks + qb_idx) *
            MMA_K_MAIN * MMA_M);
}

inline size_t packed_a_case2_offset(int pi, int kb_idx, int qb_idx,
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
                int kb = kb_idx * MMA_K_MAIN;
                int qb = qb_idx * MMA_M;
                int kc = min(MMA_K_MAIN, r - kb);
                const double *A_p = A_local + pi * q * r;
                double *dst = A_packed.data() +
                    packed_a_case1_offset(pi, kb_idx, qb_idx,
                                          num_k_blocks, num_q_blocks);
                pack_a_qr_colmajor_padded(A_p, dst, q, r, qb, kb, kc);
            }
        }
    }
}

void prepack_a_case2(const double *A_local, vector<double> &A_packed,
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
                int kb = kb_idx * MMA_K_MAIN;
                int qb = qb_idx * MMA_M;
                int kc = min(MMA_K_MAIN, r - kb);
                const double *A_p = A_local + pi * q * r;
                double *dst = A_packed.data() +
                    packed_a_case2_offset(pi, kb_idx, qb_idx,
                                          num_k_blocks, num_q_blocks);
                pack_a_qr_colmajor_padded(A_p, dst, q, r, qb, kb, kc);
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
                const double *a_ptr = A_local + pi * q * r + qi * r;
                const double *b_ptr = B_local + pi * s * r + si * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
            }
            C_local[qi * s + si] = sum;
        }
    }
}

void tail_case1_panel_add(const double *A_local, const double *B_panel,
                          double *C_local, int pi, int q, int r, int s,
                          int q_begin, int s_begin)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int qi = 0; qi < q; ++qi) {
        for (int si = 0; si < s; ++si) {
            if (qi < q_begin && si < s_begin) {
                continue;
            }
            const double *a_ptr = A_local + pi * q * r + qi * r;
            const double *b_ptr = B_panel + si * r;
            double sum = 0.0;
            for (int ri = 0; ri < r; ++ri) {
                sum += a_ptr[ri] * b_ptr[ri];
            }
            if (pi == 0) {
                C_local[qi * s + si] = sum;
            } else {
                C_local[qi * s + si] += sum;
            }
        }
    }
}

void tail_case2(const double *A_local, const double *B_local, double *C_local,
                int p, int q, int r, int s, int t, int q_begin, int s_begin)
{
    #pragma omp parallel for collapse(3) schedule(static)
    for (int qi = 0; qi < q; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                if (qi < q_begin && si < s_begin) {
                    continue;
                }
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        sum += A_local[pi * q * r + qi * r + ri] *
                               B_local[ti * p * r * s + pi * r * s + ri * s + si];
                    }
                }
                C_local[(qi * t + ti) * s + si] = sum;
            }
        }
    }
}

void add_case2_partial(double *C_local, const double *C_partial,
                       int q, int s, int t, int ti)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int qi = 0; qi < q; ++qi) {
        for (int si = 0; si < s; ++si) {
            C_local[(static_cast<size_t>(qi) * t + ti) * s + si] +=
                C_partial[static_cast<size_t>(qi) * s + si];
        }
    }
}

} // namespace

void tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                       vector<double>& C_local, MPI_Comm comm,
                       int p, int q, int r, int s)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    constexpr int PI_GROUP = 1;
    const int panel_count = (p + PI_GROUP - 1) / PI_GROUP;
    const size_t single_pi_panel_size = static_cast<size_t>(s) * r;
    const size_t panel_buffer_size = static_cast<size_t>(PI_GROUP) *
                                     single_pi_panel_size;

    vector<double> B_panels[2];
    if (rank != 0) {
        B_panels[0].resize(panel_buffer_size);
        B_panels[1].resize(panel_buffer_size);
    }

    vector<double> A_packed;
    MPI_Request panel_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    auto panel_buffer = [&](int panel, int slot) -> double * {
        int pi_begin = panel * PI_GROUP;
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(pi_begin) *
                                    single_pi_panel_size;
        }
        return B_panels[slot].data();
    };

    auto post_panel = [&](int panel, int slot) {
        double *buf = panel_buffer(panel, slot);
        int pi_begin = panel * PI_GROUP;
        int pi_count = min(PI_GROUP, p - pi_begin);
        size_t panel_size = static_cast<size_t>(pi_count) *
                            single_pi_panel_size;
        MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm, &panel_req[slot]);
    };

    if (panel_count > 0) {
        post_panel(0, 0);
    }

    prepack_a_case1(A_local.data(), A_packed, p, q, r, q_mma);

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        const int next_panel = panel + 1;

        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);

        if (next_panel < panel_count) {
            post_panel(next_panel, slot ^ 1);
        }

        const double *B_panel = panel_buffer(panel, slot);
        const int pi_begin = panel * PI_GROUP;
        const int pi_count = min(PI_GROUP, p - pi_begin);

        for (int local_pi = 0; local_pi < pi_count; ++local_pi) {
            const int pi = pi_begin + local_pi;
            const double *B_p = B_panel + static_cast<size_t>(local_pi) *
                                single_pi_panel_size;

            #pragma omp parallel
            {
                vector<double> b_tile(MMA_K_MAIN * MMA_N);
                vector<double> c_tile(MMA_M * MMA_N);

                #pragma omp for schedule(static)
                for (int sb = 0; sb < s_mma; sb += MMA_N) {
                    if (pi == 0) {
                        for (int qb = 0; qb < q_mma; qb += MMA_M) {
                            int valid_m = min(MMA_M, q - qb);
                            for (int m = 0; m < valid_m; ++m) {
                                memset(C_local.data() + (qb + m) * s + sb, 0,
                                       sizeof(double) * MMA_N);
                            }
                        }
                    }

                    for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                        int kb = kb_idx * MMA_K_MAIN;
                        int kc = min(MMA_K_MAIN, r - kb);
                        pack_b_case1_rowmajor(B_p, b_tile.data(), s, r, sb,
                                              kb, kc);

                        for (int qb = 0; qb < q_mma; qb += MMA_M) {
                            int qb_idx = qb / MMA_M;
                            int valid_m = min(MMA_M, q - qb);
                            const double *a_tile = A_packed.data() +
                                packed_a_case1_offset(pi, kb_idx, qb_idx,
                                                      num_k_blocks,
                                                      num_q_blocks);

                            if (valid_m < MMA_M) {
                                fill(c_tile.begin(), c_tile.end(), 0.0);
                            }
                            for (int m = 0; m < valid_m; ++m) {
                                memcpy(c_tile.data() + m * MMA_N,
                                       C_local.data() + (qb + m) * s + sb,
                                       sizeof(double) * MMA_N);
                            }

                            mma_32x16_runtime_k_accum(c_tile.data(), a_tile,
                                                      b_tile.data(), kc);

                            for (int m = 0; m < valid_m; ++m) {
                                memcpy(C_local.data() + (qb + m) * s + sb,
                                       c_tile.data() + m * MMA_N,
                                       sizeof(double) * MMA_N);
                            }
                        }
                    }
                }
            }

            if (q_mma < q || s_mma < s) {
                tail_case1_panel_add(A_local.data(), B_p, C_local.data(), pi,
                                     q, r, s, q_mma, s_mma);
            }
        }
    }
}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    constexpr int QB_GROUP = 4;
    const int q_group_step = MMA_M * QB_GROUP;
    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;

    vector<double> A_packed;
    prepack_a_case2(A_local.data(), A_packed, p, q, r, q_mma);

    vector<double> B_panels[2];
    if (rank != 0) {
        B_panels[0].resize(panel_size);
        B_panels[1].resize(panel_size);
    }
    vector<double> C_partial(static_cast<size_t>(q) * s);

    MPI_Request panel_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    auto physical_panel_index = [&](int panel) {
        int pi = panel / t;
        int ti = panel - pi * t;
        return ti * p + pi;
    };

    auto panel_buffer = [&](int panel, int slot) -> double * {
        if (rank == 0) {
            return B_rank0.data() +
                   static_cast<size_t>(physical_panel_index(panel)) *
                       panel_size;
        }
        return B_panels[slot].data();
    };

    auto post_panel = [&](int panel, int slot) {
        double *buf = panel_buffer(panel, slot);
        MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm, &panel_req[slot]);
    };

    if (panel_count > 0) {
        post_panel(0, 0);
    }

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        const int next_panel = panel + 1;

        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);

        if (next_panel < panel_count) {
            post_panel(next_panel, slot ^ 1);
        }

        const int pi = panel / t;
        const int ti = panel - pi * t;
        const double *B_tp = panel_buffer(panel, slot);
        double *C_out = nullptr;
        const int c_stride = (pi == 0) ? (t * s) : s;

        if (pi == 0) {
            C_out = C_local.data() + static_cast<size_t>(ti) * s;
        } else {
            C_out = C_partial.data();
        }

        #pragma omp parallel
        {

            vector<double> b_tile(MMA_K_MAIN * MMA_N);
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);

            #pragma omp for collapse(2) schedule(static)
            for (int qb_group = 0; qb_group < q_mma; qb_group += q_group_step) {
                for (int sb = 0; sb < s_mma; sb += MMA_N) {
                    fill(c_tiles.begin(), c_tiles.end(), 0.0);

                    for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                        int kb = kb_idx * MMA_K_MAIN;
                        int kc = min(MMA_K_MAIN, r - kb);
                        pack_b_case2_rowmajor(B_tp, b_tile.data(), s, sb, kb, kc);

                        for (int g = 0; g < QB_GROUP; ++g) {
                            int qb = qb_group + g * MMA_M;
                            if (qb >= q_mma) {
                                continue;
                            }
                            int qb_idx = qb / MMA_M;
                            const double *a_tile = A_packed.data() +
                                packed_a_case2_offset(pi, kb_idx, qb_idx,
                                                      num_k_blocks,
                                                      num_q_blocks);
                            mma_32x16_runtime_k_accum(
                                c_tiles.data() + g * MMA_M * MMA_N,
                                a_tile, b_tile.data(), kc);
                        }
                    }

                    for (int g = 0; g < QB_GROUP; ++g) {
                        int qb = qb_group + g * MMA_M;
                        if (qb >= q_mma) {
                            continue;
                        }
                        int valid_m = min(MMA_M, q - qb);
                        const double *c_tile =
                            c_tiles.data() + g * MMA_M * MMA_N;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(C_out + static_cast<size_t>(qb + m) *
                                               c_stride + sb,
                                   c_tile + m * MMA_N,
                                   sizeof(double) * MMA_N);
                        }
                    }
                }
            }

        }


        if (pi != 0) {
            add_case2_partial(C_local.data(), C_partial.data(), q, s, t, ti);
        }
    }

}

void reference_tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                                 vector<double>& C_ref, MPI_Comm comm,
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

    fill(C_ref.begin(), C_ref.end(), 0.0);
    for (int pi = 0; pi < p; ++pi) {
        #pragma omp parallel for collapse(2)
        for (int qi = 0; qi < q; ++qi) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int ri = 0; ri < r; ++ri) {
                    sum += A_local[pi * q * r + qi * r + ri] *
                           B_local[pi * s * r + si * r + ri];
                }
                C_ref[qi * s + si] += sum;
            }
        }
    }
}

void reference_tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                                 vector<double> &C_ref, MPI_Comm comm,
                                 int p, int q, int r, int s, int t)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    vector<double> B_buffer;
    double *B_local = nullptr;
    size_t b_local_size = static_cast<size_t>(t) * p * r * s;

    if (rank == 0) {
        B_local = B_rank0.data();
    } else {
        B_buffer.resize(b_local_size);
        B_local = B_buffer.data();
    }

    MPI_Bcast(B_local, b_local_size, MPI_DOUBLE, 0, comm);

    fill(C_ref.begin(), C_ref.end(), 0.0);
    #pragma omp parallel for
    for (int qi = 0; qi < q; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        sum += A_local[pi * q * r + qi * r + ri] *
                               B_local[ti * p * r * s + pi * r * s +
                                       ri * s + si];
                    }
                }
                C_ref[qi * t * s + ti * s + si] = sum;
            }
        }
    }
}

void testcase1(MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const int q = 10000, s = 10000, r = 5000, p = 4;
    const int q_per_proc = q / size;

    if (rank == 0) {
        cout << "\nTest Case 1: (" << p << "," << q << "," << r << ") x ("
             << p << "," << s << "," << r << ") -> (" << q << "," << s << ")"
             << endl;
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

    vector<double> C_ref(c_local_size, 0.0);
    reference_tensor_contract_1(A_local, B_full, C_ref, comm, p, q_per_proc, r, s);

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
    cout << defaultfloat;
}

void testcase2(MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const int q = 5000, s = 4000, r = 5000, p = 4, t = 4;
    const int q_per_proc = q / size;

    if (rank == 0) {
        cout << "\nTest Case 2: (" << p << "," << q << "," << r << ") x ("
             << t << "," << p << "," << r << "," << s << ") -> ("
             << q << "," << t << "," << s << ")" << endl;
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

    vector<double> C_ref(c_local_size, 0.0);
    reference_tensor_contract_2(A_local, B_full, C_ref, comm, p, q_per_proc, r, s, t);

    double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
    cout << "rank " << rank;
    if (max_err > 1e-10 || isnan(max_err)) {
        cout << " Max error: " << scientific << max_err;
    }
    cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
    cout << defaultfloat;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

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
