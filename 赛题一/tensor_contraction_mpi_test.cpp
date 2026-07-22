// tensor_contraction_mma_backup.cpp
// Backup of the MMA-only version before adding the optional HBM data path.

#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
#include <omp.h>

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

#ifndef TC_PROFILE
#define TC_PROFILE 1
#endif

enum ProfilePhase {
    PROFILE_C_LOCAL_ALLOC_ZERO = 0,
    PROFILE_B_BUFFER_ALLOC,
    PROFILE_MPI_BCAST,
    PROFILE_A_PREPACK,
    PROFILE_THREAD_SCRATCH_ALLOC,
    PROFILE_C_BLOCK_ZERO,
    PROFILE_C_TILE_ZERO,
    PROFILE_B_PACK,
    PROFILE_C_LOAD,
    PROFILE_MMA,
    PROFILE_C_STORE,
    PROFILE_TAIL,
    PROFILE_COMPUTE_REGION,
    PROFILE_TENSOR_CONTRACT,
    PROFILE_FINAL_BARRIER_WAIT,
    PROFILE_COUNT
};

struct ProfileStats {
    double value[PROFILE_COUNT] = {};
};

inline double profile_seconds()
{
    using clock = chrono::steady_clock;
    return chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double profile_mark(ProfileStats *profile)
{
    return (profile != nullptr) ? profile_seconds() : 0.0;
}

inline double profile_elapsed(ProfileStats *profile, double start)
{
    return (profile != nullptr) ? (profile_seconds() - start) : 0.0;
}

inline void profile_add(ProfileStats *profile, ProfilePhase phase, double seconds)
{
    if (profile != nullptr) {
        profile->value[phase] += seconds;
    }
}

inline void profile_max(ProfileStats *profile, ProfilePhase phase, double seconds)
{
    if (profile != nullptr && profile->value[phase] < seconds) {
        profile->value[phase] = seconds;
    }
}

void print_profile(const char *case_name, const char *contract_name,
                   const ProfileStats &local_profile, double local_timed_total,
                   MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    ProfileStats max_profile;
    double max_timed_total = 0.0;
    MPI_Reduce(local_profile.value, max_profile.value, PROFILE_COUNT, MPI_DOUBLE,
               MPI_MAX, 0, comm);
    MPI_Reduce(&local_timed_total, &max_timed_total, 1, MPI_DOUBLE,
               MPI_MAX, 0, comm);

    if (rank != 0) {
        return;
    }

    ios::fmtflags old_flags = cout.flags();
    streamsize old_precision = cout.precision();
    cout << fixed << setprecision(6);

    double critical_path =
        max_profile.value[PROFILE_C_LOCAL_ALLOC_ZERO] +
        max_profile.value[PROFILE_TENSOR_CONTRACT] +
        max_profile.value[PROFILE_FINAL_BARRIER_WAIT];

    double inner_max_thread_sum =
        max_profile.value[PROFILE_THREAD_SCRATCH_ALLOC] +
        max_profile.value[PROFILE_C_BLOCK_ZERO] +
        max_profile.value[PROFILE_C_TILE_ZERO] +
        max_profile.value[PROFILE_B_PACK] +
        max_profile.value[PROFILE_C_LOAD] +
        max_profile.value[PROFILE_MMA] +
        max_profile.value[PROFILE_C_STORE];

    cout << case_name << " profile max seconds:" << endl;
    cout << "  C_local alloc+zero: "
         << max_profile.value[PROFILE_C_LOCAL_ALLOC_ZERO] << endl;
    cout << "  " << contract_name << " total: "
         << max_profile.value[PROFILE_TENSOR_CONTRACT] << endl;
    cout << "  B_buffer alloc: "
         << max_profile.value[PROFILE_B_BUFFER_ALLOC] << endl;
    cout << "  MPI_Bcast: "
         << max_profile.value[PROFILE_MPI_BCAST] << endl;
    cout << "  A prepack: "
         << max_profile.value[PROFILE_A_PREPACK] << endl;
    cout << "  compute region wall: "
         << max_profile.value[PROFILE_COMPUTE_REGION] << endl;
    cout << "  tail: "
         << max_profile.value[PROFILE_TAIL] << endl;
    cout << "  thread scratch alloc max-thread: "
         << max_profile.value[PROFILE_THREAD_SCRATCH_ALLOC] << endl;
    cout << "  C block zero max-thread: "
         << max_profile.value[PROFILE_C_BLOCK_ZERO] << endl;
    cout << "  C tile zero max-thread: "
         << max_profile.value[PROFILE_C_TILE_ZERO] << endl;
    cout << "  B pack max-thread: "
         << max_profile.value[PROFILE_B_PACK] << endl;
    cout << "  C load max-thread: "
         << max_profile.value[PROFILE_C_LOAD] << endl;
    cout << "  MMA max-thread: "
         << max_profile.value[PROFILE_MMA] << endl;
    cout << "  C store max-thread: "
         << max_profile.value[PROFILE_C_STORE] << endl;
    cout << "  final barrier wait: "
         << max_profile.value[PROFILE_FINAL_BARRIER_WAIT] << endl;
    cout << "  timed total max: " << max_timed_total << endl;
    cout << "  critical path approx: " << critical_path << endl;
    cout << "  inner max-thread sum: " << inner_max_thread_sum << endl;

    cout.flags(old_flags);
    cout.precision(old_precision);
}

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
                       int p, int q, int r, int s,
                       ProfileStats *profile = nullptr)
{
    double contract_start = profile_mark(profile);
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
    double phase_start = profile_mark(profile);
    if (rank != 0) {
        B_panels[0].resize(panel_buffer_size);
        B_panels[1].resize(panel_buffer_size);
    }
    profile_add(profile, PROFILE_B_BUFFER_ALLOC,
                profile_elapsed(profile, phase_start));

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
        double post_start = profile_mark(profile);
        MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm, &panel_req[slot]);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    };

    if (panel_count > 0) {
        post_panel(0, 0);
    }

    phase_start = profile_mark(profile);
    prepack_a_case1(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK,
                profile_elapsed(profile, phase_start));

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        const int next_panel = panel + 1;
        const bool has_next_panel = next_panel < panel_count;
        const int next_slot = slot ^ 1;

        phase_start = profile_mark(profile);
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, phase_start));

        if (has_next_panel) {
            post_panel(next_panel, next_slot);
        }

        const double *B_panel = panel_buffer(panel, slot);
        const int pi_begin = panel * PI_GROUP;
        const int pi_count = min(PI_GROUP, p - pi_begin);

        for (int local_pi = 0; local_pi < pi_count; ++local_pi) {
            const int pi = pi_begin + local_pi;
            const double *B_p = B_panel + static_cast<size_t>(local_pi) *
                                single_pi_panel_size;

        phase_start = profile_mark(profile);
        double region_scratch_alloc = 0.0;
        double region_c_tile_zero = 0.0;
        double region_b_pack = 0.0;
        double region_c_load = 0.0;
        double region_mma = 0.0;
        double region_c_store = 0.0;

        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            int progress_done = has_next_panel ? 0 : 1;
            double local_scratch_alloc = 0.0;
            double local_c_tile_zero = 0.0;
            double local_b_pack = 0.0;
            double local_c_load = 0.0;
            double local_mma = 0.0;
            double local_c_store = 0.0;

            double scratch_start = profile_mark(profile);
            vector<double> b_tile(MMA_K_MAIN * MMA_N);
            vector<double> c_tiles(num_q_blocks * MMA_M * MMA_N);
            local_scratch_alloc += profile_elapsed(profile, scratch_start);

            #pragma omp for schedule(static)
            for (int sb = 0; sb < s_mma; sb += MMA_N) {
                if (is_master && !progress_done) {
                    MPI_Test(&panel_req[next_slot], &progress_done,
                             MPI_STATUS_IGNORE);
                }

                double inner_start = profile_mark(profile);
                fill(c_tiles.begin(), c_tiles.end(), 0.0);
                local_c_tile_zero += profile_elapsed(profile, inner_start);

                if (pi != 0) {
                    inner_start = profile_mark(profile);
                    for (int qb_idx = 0; qb_idx < num_q_blocks; ++qb_idx) {
                        int qb = qb_idx * MMA_M;
                        int valid_m = min(MMA_M, q - qb);
                        double *c_tile =
                            c_tiles.data() + qb_idx * MMA_M * MMA_N;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(c_tile + m * MMA_N,
                                   C_local.data() + (qb + m) * s + sb,
                                   sizeof(double) * MMA_N);
                        }
                    }
                    local_c_load += profile_elapsed(profile, inner_start);
                }

                for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                    int kb = kb_idx * MMA_K_MAIN;
                    int kc = min(MMA_K_MAIN, r - kb);
                    inner_start = profile_mark(profile);
                    pack_b_case1_rowmajor(B_p, b_tile.data(), s, r, sb, kb, kc);
                    local_b_pack += profile_elapsed(profile, inner_start);

                    for (int qb_idx = 0; qb_idx < num_q_blocks; ++qb_idx) {
                        const double *a_tile = A_packed.data() +
                            packed_a_case1_offset(pi, kb_idx, qb_idx,
                                                  num_k_blocks, num_q_blocks);
                        double *c_tile =
                            c_tiles.data() + qb_idx * MMA_M * MMA_N;

                        inner_start = profile_mark(profile);
                        mma_32x16_runtime_k_accum(c_tile, a_tile,
                                                  b_tile.data(), kc);
                        local_mma += profile_elapsed(profile, inner_start);
                    }
                }

                inner_start = profile_mark(profile);
                for (int qb_idx = 0; qb_idx < num_q_blocks; ++qb_idx) {
                    int qb = qb_idx * MMA_M;
                    int valid_m = min(MMA_M, q - qb);
                    const double *c_tile =
                        c_tiles.data() + qb_idx * MMA_M * MMA_N;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() + (qb + m) * s + sb,
                               c_tile + m * MMA_N,
                               sizeof(double) * MMA_N);
                    }
                }
                local_c_store += profile_elapsed(profile, inner_start);
            }

            if (is_master) {
                while (!progress_done) {
                    MPI_Test(&panel_req[next_slot], &progress_done,
                             MPI_STATUS_IGNORE);
                }
            }

            #pragma omp critical(profile_case1_ibcast)
            {
                region_scratch_alloc = max(region_scratch_alloc,
                                           local_scratch_alloc);
                region_c_tile_zero = max(region_c_tile_zero,
                                         local_c_tile_zero);
                region_b_pack = max(region_b_pack, local_b_pack);
                region_c_load = max(region_c_load, local_c_load);
                region_mma = max(region_mma, local_mma);
                region_c_store = max(region_c_store, local_c_store);
            }
        }

        profile_add(profile, PROFILE_COMPUTE_REGION,
                    profile_elapsed(profile, phase_start));
        profile_add(profile, PROFILE_THREAD_SCRATCH_ALLOC,
                    region_scratch_alloc);
        profile_add(profile, PROFILE_C_TILE_ZERO, region_c_tile_zero);
        profile_add(profile, PROFILE_B_PACK, region_b_pack);
        profile_add(profile, PROFILE_C_LOAD, region_c_load);
        profile_add(profile, PROFILE_MMA, region_mma);
        profile_add(profile, PROFILE_C_STORE, region_c_store);

        if (q_mma < q || s_mma < s) {
            phase_start = profile_mark(profile);
            tail_case1_panel_add(A_local.data(), B_p, C_local.data(), pi, q, r,
                                 s, q_mma, s_mma);
            profile_add(profile, PROFILE_TAIL,
                        profile_elapsed(profile, phase_start));
        }
            }
    }

    profile_add(profile, PROFILE_TENSOR_CONTRACT,
                profile_elapsed(profile, contract_start));
}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t,
                       ProfileStats *profile = nullptr)
{
    double contract_start = profile_mark(profile);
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
    double phase_start = profile_mark(profile);
    prepack_a_case2(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK,
                profile_elapsed(profile, phase_start));

    vector<double> B_panels[2];
    phase_start = profile_mark(profile);
    if (rank != 0) {
        B_panels[0].resize(panel_size);
        B_panels[1].resize(panel_size);
    }
    vector<double> C_partial(static_cast<size_t>(q) * s);
    profile_add(profile, PROFILE_B_BUFFER_ALLOC,
                profile_elapsed(profile, phase_start));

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
        double post_start = profile_mark(profile);
        MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm, &panel_req[slot]);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    };

    if (panel_count > 0) {
        post_panel(0, 0);
    }

    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel & 1;
        const int next_panel = panel + 1;
        const bool has_next_panel = next_panel < panel_count;
        const int next_slot = slot ^ 1;

        phase_start = profile_mark(profile);
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, phase_start));

        if (has_next_panel) {
            post_panel(next_panel, next_slot);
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

        phase_start = profile_mark(profile);
        double region_scratch_alloc = 0.0;
        double region_c_tile_zero = 0.0;
        double region_b_pack = 0.0;
        double region_mma = 0.0;
        double region_c_store = 0.0;

        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            int progress_done = has_next_panel ? 0 : 1;
            double local_scratch_alloc = 0.0;
            double local_c_tile_zero = 0.0;
            double local_b_pack = 0.0;
            double local_mma = 0.0;
            double local_c_store = 0.0;

            double scratch_start = profile_mark(profile);
            vector<double> b_tile(MMA_K_MAIN * MMA_N);
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);
            local_scratch_alloc += profile_elapsed(profile, scratch_start);

            #pragma omp for collapse(2) schedule(static)
            for (int qb_group = 0; qb_group < q_mma; qb_group += q_group_step) {
                for (int sb = 0; sb < s_mma; sb += MMA_N) {
                    if (is_master && !progress_done) {
                        MPI_Test(&panel_req[next_slot], &progress_done,
                                 MPI_STATUS_IGNORE);
                    }

                    double inner_start = profile_mark(profile);
                    fill(c_tiles.begin(), c_tiles.end(), 0.0);
                    local_c_tile_zero += profile_elapsed(profile, inner_start);

                    for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                        int kb = kb_idx * MMA_K_MAIN;
                        int kc = min(MMA_K_MAIN, r - kb);
                        inner_start = profile_mark(profile);
                        pack_b_case2_rowmajor(B_tp, b_tile.data(), s, sb, kb, kc);
                        local_b_pack += profile_elapsed(profile, inner_start);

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
                            inner_start = profile_mark(profile);
                            mma_32x16_runtime_k_accum(
                                c_tiles.data() + g * MMA_M * MMA_N,
                                a_tile, b_tile.data(), kc);
                            local_mma += profile_elapsed(profile, inner_start);
                        }
                    }

                    inner_start = profile_mark(profile);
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
                    local_c_store += profile_elapsed(profile, inner_start);
                }
            }

            if (is_master) {
                while (!progress_done) {
                    MPI_Test(&panel_req[next_slot], &progress_done,
                             MPI_STATUS_IGNORE);
                }
            }

            #pragma omp critical(profile_case2_ibcast)
            {
                region_scratch_alloc = max(region_scratch_alloc,
                                           local_scratch_alloc);
                region_c_tile_zero = max(region_c_tile_zero,
                                         local_c_tile_zero);
                region_b_pack = max(region_b_pack, local_b_pack);
                region_mma = max(region_mma, local_mma);
                region_c_store = max(region_c_store, local_c_store);
            }
        }

        profile_add(profile, PROFILE_COMPUTE_REGION,
                    profile_elapsed(profile, phase_start));
        profile_add(profile, PROFILE_THREAD_SCRATCH_ALLOC,
                    region_scratch_alloc);
        profile_add(profile, PROFILE_C_TILE_ZERO, region_c_tile_zero);
        profile_add(profile, PROFILE_B_PACK, region_b_pack);
        profile_add(profile, PROFILE_MMA, region_mma);
        profile_add(profile, PROFILE_C_STORE, region_c_store);

        if (pi != 0) {
            phase_start = profile_mark(profile);
            add_case2_partial(C_local.data(), C_partial.data(), q, s, t, ti);
            profile_add(profile, PROFILE_C_STORE,
                        profile_elapsed(profile, phase_start));
        }
    }

    profile_add(profile, PROFILE_TENSOR_CONTRACT,
                profile_elapsed(profile, contract_start));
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

    const int q_mma = (q / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;

    #pragma omp parallel
    {
        vector<double> a_tile(MMA_M * MMA_K_MAIN);
        vector<double> b_tile(MMA_K_MAIN * MMA_N);
        vector<double> c_tile(MMA_M * MMA_N);

        #pragma omp for collapse(2) schedule(static)
        for (int qb = 0; qb < q_mma; qb += MMA_M) {
            for (int sb = 0; sb < s_mma; sb += MMA_N) {
                fill(c_tile.begin(), c_tile.end(), 0.0);

                for (int pi = 0; pi < p; ++pi) {
                    const double *A_p = A_local.data() + pi * q * r;
                    const double *B_p = B_local + pi * s * r;

                    for (int kb = 0; kb < r; kb += MMA_K_MAIN) {
                        int kc = min(MMA_K_MAIN, r - kb);
                        pack_a_qr_colmajor(A_p, a_tile.data(), q, r, qb, kb, kc);
                        pack_b_case1_rowmajor(B_p, b_tile.data(), s, r, sb, kb, kc);
                        mma_32x16_runtime_k_accum(c_tile.data(), a_tile.data(),
                                                  b_tile.data(), kc);
                    }
                }

                for (int m = 0; m < MMA_M; ++m) {
                    memcpy(C_ref.data() + (qb + m) * s + sb,
                           c_tile.data() + m * MMA_N,
                           sizeof(double) * MMA_N);
                }
            }
        }
    }

    tail_case1(A_local.data(), B_local, C_ref.data(), p, q, r, s, q_mma, s_mma);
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

    const int q_mma = (q / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;

    #pragma omp parallel
    {
        vector<double> a_tile(MMA_M * MMA_K_MAIN);
        vector<double> b_tile(MMA_K_MAIN * MMA_N);
        vector<double> c_tile(MMA_M * MMA_N);

        #pragma omp for collapse(3) schedule(static)
        for (int ti = 0; ti < t; ++ti) {
            for (int qb = 0; qb < q_mma; qb += MMA_M) {
                for (int sb = 0; sb < s_mma; sb += MMA_N) {
                    fill(c_tile.begin(), c_tile.end(), 0.0);

                    for (int pi = 0; pi < p; ++pi) {
                        const double *A_p = A_local.data() + pi * q * r;
                        const double *B_tp =
                            B_local + ti * p * r * s + pi * r * s;

                        for (int kb = 0; kb < r; kb += MMA_K_MAIN) {
                            int kc = min(MMA_K_MAIN, r - kb);
                            pack_a_qr_colmajor(A_p, a_tile.data(), q, r, qb, kb, kc);
                            pack_b_case2_rowmajor(B_tp, b_tile.data(), s, sb, kb, kc);
                            mma_32x16_runtime_k_accum(c_tile.data(), a_tile.data(),
                                                      b_tile.data(), kc);
                        }
                    }

                    for (int m = 0; m < MMA_M; ++m) {
                        memcpy(C_ref.data() + ((qb + m) * t + ti) * s + sb,
                               c_tile.data() + m * MMA_N,
                               sizeof(double) * MMA_N);
                    }
                }
            }
        }
    }

    tail_case2(A_local.data(), B_local, C_ref.data(), p, q, r, s, t, q_mma, s_mma);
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

    ProfileStats profile;
    ProfileStats *profile_ptr = nullptr;
#if TC_PROFILE
    profile_ptr = &profile;
#endif

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    size_t c_local_size = static_cast<size_t>(q_per_proc) * s;
    double profile_phase_start = profile_mark(profile_ptr);
    vector<double> C_local(c_local_size, 0.0);
    profile_add(profile_ptr, PROFILE_C_LOCAL_ALLOC_ZERO,
                profile_elapsed(profile_ptr, profile_phase_start));

    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s,
                      profile_ptr);

    profile_phase_start = profile_mark(profile_ptr);
    MPI_Barrier(comm);
    profile_add(profile_ptr, PROFILE_FINAL_BARRIER_WAIT,
                profile_elapsed(profile_ptr, profile_phase_start));
    double end_time = MPI_Wtime();

    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s\tGFlops: " << gflops << endl;
    }

#if TC_PROFILE
    print_profile("Case1", "tensor_contract_1", profile,
                  end_time - start_time, comm);
#endif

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

    ProfileStats profile;
    ProfileStats *profile_ptr = nullptr;
#if TC_PROFILE
    profile_ptr = &profile;
#endif

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    size_t c_local_size = static_cast<size_t>(q_per_proc) * t * s;
    double profile_phase_start = profile_mark(profile_ptr);
    vector<double> C_local(c_local_size, 0.0);
    profile_add(profile_ptr, PROFILE_C_LOCAL_ALLOC_ZERO,
                profile_elapsed(profile_ptr, profile_phase_start));

    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t,
                      profile_ptr);

    profile_phase_start = profile_mark(profile_ptr);
    MPI_Barrier(comm);
    profile_add(profile_ptr, PROFILE_FINAL_BARRIER_WAIT,
                profile_elapsed(profile_ptr, profile_phase_start));
    double end_time = MPI_Wtime();

    if (rank == 0) {
        long long total_flops = 2LL * q * t * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s \tGFlops: " << gflops << endl;
    }

#if TC_PROFILE
    print_profile("Case2", "tensor_contract_2", profile,
                  end_time - start_time, comm);
#endif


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
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) {
            cerr << "Error: MPI_THREAD_FUNNELED is required for progress test\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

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
