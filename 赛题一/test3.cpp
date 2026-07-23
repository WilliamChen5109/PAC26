// tensor_contraction_mma (test3.cpp)
// Merged path:
//   - From test2: profiling, A-prepack overlapped with first-panel Ibcast
//   - From test: panel-level B_packed, QB_GROUP reuse, atomic tile schedule
//                with master MPI_Test progress, case2 direct C accumulation
//
// Bcast modes (-DBCAST_MODE=0|1|2), see macros below. Goal: cut exposed Bcast.
// HBM: -DUSE_HBM -DHBM_OFFSET=16 -lnuma; local HBM = cpu_numa + HBM_OFFSET.

#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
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

// ---------------------------------------------------------------------------
// High-Bandwidth Memory allocator (opt-in via -DUSE_HBM).
// Places the bandwidth-critical buffers on the *local* HBM NUMA node using
// libnuma. On Kunpeng, DDR nodes are typically 0..N-1 and HBM (memory-only)
// nodes are N..2N-1, so the HBM paired with CPU NUMA c is (c + HBM_OFFSET).
//
// Do NOT hardcode one HBM_NODE for all ranks: your rankfile binds ranks to
// CPU NUMA 8..15; pinning everyone to HBM 16 OOMs that single bank and aborts.
//
// Build: -DUSE_HBM -DHBM_OFFSET=16  (and link -lnuma)
// Verify mapping with: numactl -H   (empty "cpus:" => HBM)
// ---------------------------------------------------------------------------
#ifdef USE_HBM
#include <numa.h>
#include <sched.h>
#include <cstdio>

// HBM node for CPU NUMA c is (c + HBM_OFFSET). If DDR is 0..15 and HBM is
// 16..31, use 16. Override with -DHBM_OFFSET=<n> if your machine differs.
#ifndef HBM_OFFSET
#define HBM_OFFSET 16
#endif

inline int hbm_node_for_current_cpu()
{
    int cpu = sched_getcpu();
    int cpu_node = (cpu >= 0) ? numa_node_of_cpu(cpu) : -1;
    if (cpu_node < 0) {
        cpu_node = numa_preferred();
    }
    if (cpu_node < 0) {
        cpu_node = 0;
    }
    const int hbm = cpu_node + HBM_OFFSET;
    const int max_node = numa_max_node();
    if (hbm < 0 || hbm > max_node) {
        return cpu_node; // fall back to the CPU's own DDR node
    }
    return hbm;
}

template <class T>
struct HbmAllocator {
    using value_type = T;
    HbmAllocator() noexcept = default;
    template <class U>
    HbmAllocator(const HbmAllocator<U> &) noexcept {}

    T *allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes == 0) {
            return nullptr;
        }
        const int hbm = hbm_node_for_current_cpu();
        void *p = numa_alloc_onnode(bytes, hbm);
        if (p == nullptr) {
            // Prefer local DDR over aborting the whole MPI job.
            p = numa_alloc_local(bytes);
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                    "[USE_HBM] numa_alloc_onnode(%zu bytes, node=%d) failed; "
                    "fell back to local DDR. Check HBM_OFFSET / capacity.\n",
                    bytes, hbm);
            }
        }
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        return static_cast<T *>(p);
    }

    void deallocate(T *p, size_t n) noexcept {
        if (p != nullptr) {
            numa_free(p, n * sizeof(T));
        }
    }
};

template <class T, class U>
bool operator==(const HbmAllocator<T> &, const HbmAllocator<U> &) noexcept {
    return true;
}
template <class T, class U>
bool operator!=(const HbmAllocator<T> &, const HbmAllocator<U> &) noexcept {
    return false;
}

using DVec = std::vector<double, HbmAllocator<double>>;
#else
using DVec = std::vector<double>;
#endif

namespace {

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
constexpr int MMA_K_MAIN = 512;
constexpr int QB_GROUP = 4; // reuse packed B across this many q tiles

// Broadcast prefetch depth: number of B panel buffers kept in flight.
// The profile shows both cases are bound by the exposed B broadcast
// (compute region wall >> per-thread MMA). Double buffering (=2) only keeps
// one Ibcast in flight during a panel's compute, which cannot hide the
// broadcast when compute is small (esp. Case2). A deeper pipeline posts
// several Ibcasts concurrently so the collective bandwidth stays saturated
// and more of the broadcast overlaps compute. Tune per memory budget:
//   non-root buffer memory = PREFETCH_DEPTH * panel_size
//   Case1 panel = s*r*8 = 400 MB;  Case2 panel = r*s*8 = 160 MB.
// PREFETCH_DEPTH remains a compatibility default; sweep scripts can override
// PREFETCH_DEPTH_CASE1 / PREFETCH_DEPTH_CASE2 independently.
#ifndef PREFETCH_DEPTH
#define PREFETCH_DEPTH 4
#endif
#ifndef PREFETCH_DEPTH_CASE1
#define PREFETCH_DEPTH_CASE1 PREFETCH_DEPTH
#endif
#ifndef PREFETCH_DEPTH_CASE2
#define PREFETCH_DEPTH_CASE2 PREFETCH_DEPTH
#endif

// Case2 logical panel traversal order:
//   0: ti-major old baseline: (t0,p0),(t0,p1),...
//   1: pi-major current best: (p0,t0),(p0,t1),...
#ifndef CASE2_PANEL_ORDER
#define CASE2_PANEL_ORDER 1
#endif
#if CASE2_PANEL_ORDER != 0 && CASE2_PANEL_ORDER != 1
#error "CASE2_PANEL_ORDER must be 0 (ti-major) or 1 (pi-major)"
#endif

// Broadcast strategy (single-node 8-rank; tune with run_hmpi.sh MODE=):
//   0: panel MPI_Ibcast pipeline (default; deep prefetch)
//   1: one full-B MPI_Ibcast into local HBM, then pure compute (no panel Wait)
//   2: MPI_Win_allocate_shared holds one B; MPI_Bcast on SHM ptr; each panel
//      omp-copied into local HBM before pack (no remote-NUMA MMA)
#ifndef BCAST_MODE
#define BCAST_MODE 0
#endif
#if BCAST_MODE < 0 || BCAST_MODE > 2
#error "BCAST_MODE must be 0, 1, or 2"
#endif

// Mode 0 only: split each panel into N contiguous Ibcasts (Waitall). 1 = off.
#ifndef BCAST_CHUNKS
#define BCAST_CHUNKS 1
#endif
#if BCAST_CHUNKS < 1
#error "BCAST_CHUNKS must be >= 1"
#endif

// First-touch B receive buffers before Ibcast (avoids page faults in UCG/CMA).
#ifndef TOUCH_B_PANELS
#define TOUCH_B_PANELS 1
#endif

#ifndef TC_PROFILE
#define TC_PROFILE 1
#endif

// Touch every page so CMA/UCG does not fault during the first Bcast.
inline void touch_doubles(double *p, size_t n)
{
    if (p == nullptr || n == 0) {
        return;
    }
    constexpr size_t kStride = 4096 / sizeof(double);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); i += kStride) {
        p[static_cast<size_t>(i)] = 0.0;
    }
    p[n - 1] = 0.0;
}

// Node-shared B window (BCAST_MODE==2). Rank 0 of the shared comm owns memory.
struct SharedBWindow {
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Win win = MPI_WIN_NULL;
    double *base = nullptr;
    int node_rank = -1;

    void init(MPI_Comm comm, size_t nelems)
    {
        MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                            &node_comm);
        MPI_Comm_rank(node_comm, &node_rank);
        const MPI_Aint bytes =
            (node_rank == 0) ? static_cast<MPI_Aint>(nelems * sizeof(double))
                             : static_cast<MPI_Aint>(0);
        double *local = nullptr;
        MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, node_comm, &local, &win);
        MPI_Aint qbytes = 0;
        int qdisp = 0;
        void *qbase = nullptr;
        MPI_Win_shared_query(win, 0, &qbytes, &qdisp, &qbase);
        base = static_cast<double *>(qbase);
    }

    void destroy()
    {
        if (win != MPI_WIN_NULL) {
            MPI_Win_free(&win);
            win = MPI_WIN_NULL;
        }
        if (node_comm != MPI_COMM_NULL) {
            MPI_Comm_free(&node_comm);
            node_comm = MPI_COMM_NULL;
        }
        base = nullptr;
    }
};

inline void omp_copy_doubles(double *dst, const double *src, size_t n)
{
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        dst[static_cast<size_t>(i)] = src[static_cast<size_t>(i)];
    }
}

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

double check_relative_error(const double *result, const double *reference,
                            size_t n, double tol, int num_report)
{
    double max_error = 0.0;
    int error_count = 0;

    for (size_t i = 0; i < n; ++i) {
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

template <typename VecA, typename VecB>
double check_relative_error(const VecA &result, const VecB &reference,
                            double tol, int num_report)
{
    return check_relative_error(result.data(), reference.data(),
                                result.size(), tol, num_report);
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
            a_tile[k * MMA_M + m] =
                A[static_cast<size_t>(qb + m) * r_ld + (kb + k)];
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
                (qi < q_ld) ? A[static_cast<size_t>(qi) * r_ld + (kb + k)]
                            : 0.0;
        }
    }
}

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

inline void case2_panel_indices(int panel_seq, int p, int t, int &ti, int &pi)
{
    if (CASE2_PANEL_ORDER == 1) {
        pi = panel_seq / t;
        ti = panel_seq - pi * t;
    } else {
        ti = panel_seq / p;
        pi = panel_seq - ti * p;
    }
}

inline int case2_physical_panel_index(int panel_seq, int p, int t)
{
    int ti = 0;
    int pi = 0;
    case2_panel_indices(panel_seq, p, t, ti, pi);
    return ti * p + pi;
}

// Templated on the buffer type so either std::vector<double> or DVec (HBM)
// can be passed without an allocator-type mismatch.
template <typename PackedVec>
void prepack_a_padded(const double *A_local, PackedVec &A_packed, int p, int q, int r, int q_mma)
{
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const size_t required = static_cast<size_t>(p) * num_k_blocks *
                            num_q_blocks * MMA_K_MAIN * MMA_M;
    if (A_packed.size() != required) {
        A_packed.resize(required);
    }

    #pragma omp parallel for collapse(3) schedule(static)
    for (int pi = 0; pi < p; ++pi) {
        for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
            for (int qb_idx = 0; qb_idx < num_q_blocks; ++qb_idx) {
                int kb = kb_idx * MMA_K_MAIN;
                int qb = qb_idx * MMA_M;
                int kc = min(MMA_K_MAIN, r - kb);
                const double *A_p =
                    A_local + static_cast<size_t>(pi) * q * r;
                double *dst = A_packed.data() +
                    packed_a_offset(pi, kb_idx, qb_idx,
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
                        sum += A_local[static_cast<size_t>(pi) * q * r +
                                       static_cast<size_t>(qi) * r + ri] *
                               B_local[static_cast<size_t>(ti) * p * r * s +
                                       static_cast<size_t>(pi) * r * s +
                                       static_cast<size_t>(ri) * s + si];
                    }
                }
                C_local[(static_cast<size_t>(qi) * t + ti) * s + si] = sum;
            }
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

    const int panel_count = p;
    const size_t panel_size = static_cast<size_t>(s) * r;
    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;
    const int num_sb = s_mma / MMA_N;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const int num_tiles = num_qbg * num_sb;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;

    const int nbuf = min(PREFETCH_DEPTH_CASE1, max(panel_count, 1));
    const size_t b_full_nelems =
        static_cast<size_t>(panel_count) * panel_size;
    const int nchunks = (BCAST_MODE == 0) ? BCAST_CHUNKS : 1;

    // Alloc inside timed region (official timer includes B buffer alloc).
    double phase_start = profile_mark(profile);
    DVec A_packed;
    DVec B_packed(static_cast<size_t>(num_sb) * num_k_blocks *
                  b_block_stride);
    vector<DVec> B_panels;
    DVec B_full_local;
    DVec B_shm_local; // mode 2: HBM panel scratch (avoid remote-NUMA pack/MMA)
    SharedBWindow shm_b;
    double *B_full_ptr = nullptr; // mode 1: contiguous local/full B

#if BCAST_MODE == 0
    if (rank != 0) {
        B_panels.resize(nbuf);
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(panel_size);
#if TOUCH_B_PANELS
            touch_doubles(B_panels[j].data(), panel_size);
#endif
        }
    }
#elif BCAST_MODE == 1
    if (rank == 0) {
        B_full_ptr = B_rank0.data();
    } else {
        B_full_local.resize(b_full_nelems);
#if TOUCH_B_PANELS
        touch_doubles(B_full_local.data(), b_full_nelems);
#endif
        B_full_ptr = B_full_local.data();
    }
#elif BCAST_MODE == 2
    shm_b.init(comm, b_full_nelems);
    B_shm_local.resize(panel_size);
#if TOUCH_B_PANELS
    touch_doubles(B_shm_local.data(), panel_size);
#endif
    if (rank == 0) {
        omp_copy_doubles(shm_b.base, B_rank0.data(), b_full_nelems);
    }
#endif
    profile_add(profile, PROFILE_B_BUFFER_ALLOC,
                profile_elapsed(profile, phase_start));

    vector<MPI_Request> panel_req(
        static_cast<size_t>(nbuf) * static_cast<size_t>(nchunks),
        MPI_REQUEST_NULL);
    MPI_Request full_req = MPI_REQUEST_NULL;

    auto panel_buffer = [&](int panel) -> double * {
#if BCAST_MODE == 1
        return B_full_ptr + static_cast<size_t>(panel) * panel_size;
#elif BCAST_MODE == 2
        (void)panel;
        return B_shm_local.data();
#else
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_panels[panel % nbuf].data();
#endif
    };

    auto post_panel = [&](int panel) {
#if BCAST_MODE != 0
        (void)panel;
#else
        double post_start = profile_mark(profile);
        double *buf = panel_buffer(panel);
        const int slot = panel % nbuf;
        if (nchunks == 1) {
            MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm,
                       &panel_req[slot]);
        } else {
            const size_t chunk =
                (panel_size + static_cast<size_t>(nchunks) - 1) /
                static_cast<size_t>(nchunks);
            for (int c = 0; c < nchunks; ++c) {
                const size_t off = static_cast<size_t>(c) * chunk;
                MPI_Request *rq = &panel_req[slot * nchunks + c];
                if (off >= panel_size) {
                    *rq = MPI_REQUEST_NULL;
                    continue;
                }
                const size_t n = min(chunk, panel_size - off);
                MPI_Ibcast(buf + off, static_cast<int>(n), MPI_DOUBLE, 0,
                           comm, rq);
            }
        }
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
#endif
    };

    auto wait_panel_slot = [&](int slot) {
#if BCAST_MODE != 0
        (void)slot;
#else
        if (nchunks == 1) {
            MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        } else {
            MPI_Waitall(nchunks, &panel_req[static_cast<size_t>(slot) * nchunks],
                        MPI_STATUSES_IGNORE);
        }
#endif
    };

    auto progress_ibcasts = [&]() {
#if BCAST_MODE == 0
        int fl;
        for (size_t j = 0; j < panel_req.size(); ++j) {
            if (panel_req[j] != MPI_REQUEST_NULL) {
                MPI_Test(&panel_req[j], &fl, MPI_STATUS_IGNORE);
            }
        }
#elif BCAST_MODE == 1
        if (full_req != MPI_REQUEST_NULL) {
            int fl;
            MPI_Test(&full_req, &fl, MPI_STATUS_IGNORE);
        }
#else
        // mode 2: no in-flight panel requests during compute
#endif
    };

#if BCAST_MODE == 0
    for (int j = 0; j < nbuf && j < panel_count; ++j) {
        post_panel(j);
    }
#elif BCAST_MODE == 1
    {
        double post_start = profile_mark(profile);
        MPI_Ibcast(B_full_ptr, static_cast<int>(b_full_nelems), MPI_DOUBLE, 0,
                   comm, &full_req);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    }
#elif BCAST_MODE == 2
    {
        // All ranks pass the shared mapping; HMPI/UCG may turn this into a
        // visibility sync when data is already in SHM after rank0 publish.
        double post_start = profile_mark(profile);
        MPI_Ibcast(shm_b.base, static_cast<int>(b_full_nelems), MPI_DOUBLE, 0,
                   comm, &full_req);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    }
#endif

    // Overlap primed Ibcast(s) with A prepack.
    phase_start = profile_mark(profile);
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK,
                profile_elapsed(profile, phase_start));

#if BCAST_MODE == 1 || BCAST_MODE == 2
    phase_start = profile_mark(profile);
    MPI_Wait(&full_req, MPI_STATUS_IGNORE);
    full_req = MPI_REQUEST_NULL;
    profile_add(profile, PROFILE_MPI_BCAST,
                profile_elapsed(profile, phase_start));
#if BCAST_MODE == 2
    MPI_Win_sync(shm_b.win);
#endif
#endif

    for (int pi = 0; pi < panel_count; ++pi) {
        const int slot = pi % nbuf;

#if BCAST_MODE == 0
        phase_start = profile_mark(profile);
        wait_panel_slot(slot);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, phase_start));
#endif

#if BCAST_MODE == 2
        phase_start = profile_mark(profile);
        omp_copy_doubles(B_shm_local.data(),
                         shm_b.base + static_cast<size_t>(pi) * panel_size,
                         panel_size);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, phase_start));
#endif

        const double *B_p = panel_buffer(pi);
        const bool first = (pi == 0);

        // Panel-level B prepack once (from test.cpp): avoid re-packing B
        // for every qb_group (~num_qbg× redundancy removed).
        phase_start = profile_mark(profile);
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
        profile_add(profile, PROFILE_B_PACK,
                    profile_elapsed(profile, phase_start));

        phase_start = profile_mark(profile);
        double region_scratch_alloc = 0.0;
        double region_c_tile_zero = 0.0;
        double region_c_load = 0.0;
        double region_mma = 0.0;
        double region_c_store = 0.0;

        int shared_next = 0;
        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            double local_scratch_alloc = 0.0;
            double local_c_tile_zero = 0.0;
            double local_c_load = 0.0;
            double local_mma = 0.0;
            double local_c_store = 0.0;

            double scratch_start = profile_mark(profile);
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);
            local_scratch_alloc += profile_elapsed(profile, scratch_start);

            while (true) {
                int idx;
                #pragma omp atomic capture
                idx = shared_next++;
                if (idx >= num_tiles) {
                    break;
                }

                // Master drives progress on in-flight Bcasts during MMA.
                if (is_master) {
                    progress_ibcasts();
                }

                const int qb_group = (idx / num_sb) * q_group_step;
                const int sb_idx = idx % num_sb;
                const int sb = sb_idx * MMA_N;

                double inner_start = profile_mark(profile);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    memset(c_tiles.data() + g * MMA_M * MMA_N, 0,
                           sizeof(double) * MMA_M * MMA_N);
                }
                local_c_tile_zero += profile_elapsed(profile, inner_start);

                if (!first) {
                    inner_start = profile_mark(profile);
                    for (int g = 0; g < QB_GROUP; ++g) {
                        const int qb = qb_group + g * MMA_M;
                        if (qb >= q_mma) {
                            continue;
                        }
                        double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                        const int valid_m = min(MMA_M, q - qb);
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       static_cast<size_t>(qb + m) * s + sb,
                                   sizeof(double) * MMA_N);
                        }
                    }
                    local_c_load += profile_elapsed(profile, inner_start);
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
                        if (qb >= q_mma) {
                            continue;
                        }
                        const int qb_idx = qb / MMA_M;
                        const double *a_tile = A_packed.data() +
                            packed_a_offset(pi, kb_idx, qb_idx,
                                            num_k_blocks, num_q_blocks);
                        inner_start = profile_mark(profile);
                        mma_32x16_runtime_k_accum(
                            c_tiles.data() + g * MMA_M * MMA_N,
                            a_tile, b_tile, kc);
                        local_mma += profile_elapsed(profile, inner_start);
                    }
                }

                inner_start = profile_mark(profile);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    const int valid_m = min(MMA_M, q - qb);
                    const double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   static_cast<size_t>(qb + m) * s + sb,
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
                local_c_store += profile_elapsed(profile, inner_start);
            }

            #pragma omp critical(profile_case1_ibcast)
            {
                region_scratch_alloc =
                    max(region_scratch_alloc, local_scratch_alloc);
                region_c_tile_zero =
                    max(region_c_tile_zero, local_c_tile_zero);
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
        profile_add(profile, PROFILE_C_LOAD, region_c_load);
        profile_add(profile, PROFILE_MMA, region_mma);
        profile_add(profile, PROFILE_C_STORE, region_c_store);

#if BCAST_MODE == 0
        // Refill this slot with panel pi+nbuf (buffer free) to keep pipeline full.
        if (pi + nbuf < panel_count) {
            post_panel(pi + nbuf);
        }
#endif

        if (s_mma < s) {
            phase_start = profile_mark(profile);
            #pragma omp parallel for collapse(2) schedule(static)
            for (int qi = 0; qi < q; ++qi) {
                for (int si = s_mma; si < s; ++si) {
                    double sum = 0.0;
                    const double *a_ptr =
                        A_local.data() +
                        (static_cast<size_t>(pi) * q + qi) * r;
                    const double *b_ptr =
                        B_p + static_cast<size_t>(si) * r;
                    for (int ri = 0; ri < r; ++ri) {
                        sum += a_ptr[ri] * b_ptr[ri];
                    }
                    const size_t cidx = static_cast<size_t>(qi) * s + si;
                    if (first) {
                        C_local[cidx] = sum;
                    } else {
                        C_local[cidx] += sum;
                    }
                }
            }
            profile_add(profile, PROFILE_TAIL,
                        profile_elapsed(profile, phase_start));
        }
    }

#if BCAST_MODE == 2
    shm_b.destroy();
#endif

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

    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;
    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N) * MMA_N;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;
    const int num_sb = s_mma / MMA_N;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const int num_tiles = num_qbg * num_sb;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;

    const int nbuf = min(PREFETCH_DEPTH_CASE2, max(panel_count, 1));
    const size_t b_full_nelems =
        static_cast<size_t>(panel_count) * panel_size;
    const int nchunks = (BCAST_MODE == 0) ? BCAST_CHUNKS : 1;

    // Alloc inside timed region (official timer includes B buffer alloc).
    double phase_start = profile_mark(profile);
    DVec A_packed;
    DVec B_packed(static_cast<size_t>(num_sb) * num_k_blocks *
                  b_block_stride);
    vector<DVec> B_panels;
    DVec B_full_local;
    DVec B_shm_local;
    SharedBWindow shm_b;
    double *B_full_ptr = nullptr;

#if BCAST_MODE == 0
    if (rank != 0) {
        B_panels.resize(nbuf);
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(panel_size);
#if TOUCH_B_PANELS
            touch_doubles(B_panels[j].data(), panel_size);
#endif
        }
    }
#elif BCAST_MODE == 1
    if (rank == 0) {
        B_full_ptr = B_rank0.data();
    } else {
        B_full_local.resize(b_full_nelems);
#if TOUCH_B_PANELS
        touch_doubles(B_full_local.data(), b_full_nelems);
#endif
        B_full_ptr = B_full_local.data();
    }
#elif BCAST_MODE == 2
    shm_b.init(comm, b_full_nelems);
    B_shm_local.resize(panel_size);
#if TOUCH_B_PANELS
    touch_doubles(B_shm_local.data(), panel_size);
#endif
    if (rank == 0) {
        omp_copy_doubles(shm_b.base, B_rank0.data(), b_full_nelems);
    }
#endif
    profile_add(profile, PROFILE_B_BUFFER_ALLOC,
                profile_elapsed(profile, phase_start));

    vector<MPI_Request> panel_req(
        static_cast<size_t>(nbuf) * static_cast<size_t>(nchunks),
        MPI_REQUEST_NULL);
    MPI_Request full_req = MPI_REQUEST_NULL;

    auto panel_buffer = [&](int panel_seq) -> double * {
#if BCAST_MODE == 1
        const int physical_panel =
            case2_physical_panel_index(panel_seq, p, t);
        return B_full_ptr +
               static_cast<size_t>(physical_panel) * panel_size;
#elif BCAST_MODE == 2
        (void)panel_seq;
        return B_shm_local.data();
#else
        if (rank == 0) {
            const int physical_panel =
                case2_physical_panel_index(panel_seq, p, t);
            return B_rank0.data() +
                   static_cast<size_t>(physical_panel) * panel_size;
        }
        return B_panels[panel_seq % nbuf].data();
#endif
    };

    auto post_panel = [&](int panel_seq) {
#if BCAST_MODE != 0
        (void)panel_seq;
#else
        double post_start = profile_mark(profile);
        double *buf = panel_buffer(panel_seq);
        const int slot = panel_seq % nbuf;
        if (nchunks == 1) {
            MPI_Ibcast(buf, panel_size, MPI_DOUBLE, 0, comm,
                       &panel_req[slot]);
        } else {
            const size_t chunk =
                (panel_size + static_cast<size_t>(nchunks) - 1) /
                static_cast<size_t>(nchunks);
            for (int c = 0; c < nchunks; ++c) {
                const size_t off = static_cast<size_t>(c) * chunk;
                MPI_Request *rq = &panel_req[slot * nchunks + c];
                if (off >= panel_size) {
                    *rq = MPI_REQUEST_NULL;
                    continue;
                }
                const size_t n = min(chunk, panel_size - off);
                MPI_Ibcast(buf + off, static_cast<int>(n), MPI_DOUBLE, 0,
                           comm, rq);
            }
        }
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
#endif
    };

    auto wait_panel_slot = [&](int slot) {
#if BCAST_MODE != 0
        (void)slot;
#else
        if (nchunks == 1) {
            MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        } else {
            MPI_Waitall(nchunks, &panel_req[static_cast<size_t>(slot) * nchunks],
                        MPI_STATUSES_IGNORE);
        }
#endif
    };

    auto progress_ibcasts = [&]() {
#if BCAST_MODE == 0
        int fl;
        for (size_t j = 0; j < panel_req.size(); ++j) {
            if (panel_req[j] != MPI_REQUEST_NULL) {
                MPI_Test(&panel_req[j], &fl, MPI_STATUS_IGNORE);
            }
        }
#elif BCAST_MODE == 1
        if (full_req != MPI_REQUEST_NULL) {
            int fl;
            MPI_Test(&full_req, &fl, MPI_STATUS_IGNORE);
        }
#endif
    };

#if BCAST_MODE == 0
    for (int j = 0; j < nbuf && j < panel_count; ++j) {
        post_panel(j);
    }
#elif BCAST_MODE == 1
    {
        double post_start = profile_mark(profile);
        MPI_Ibcast(B_full_ptr, static_cast<int>(b_full_nelems), MPI_DOUBLE, 0,
                   comm, &full_req);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    }
#elif BCAST_MODE == 2
    {
        double post_start = profile_mark(profile);
        MPI_Ibcast(shm_b.base, static_cast<int>(b_full_nelems), MPI_DOUBLE, 0,
                   comm, &full_req);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, post_start));
    }
#endif

    phase_start = profile_mark(profile);
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK,
                profile_elapsed(profile, phase_start));

#if BCAST_MODE == 1 || BCAST_MODE == 2
    phase_start = profile_mark(profile);
    MPI_Wait(&full_req, MPI_STATUS_IGNORE);
    full_req = MPI_REQUEST_NULL;
    profile_add(profile, PROFILE_MPI_BCAST,
                profile_elapsed(profile, phase_start));
#if BCAST_MODE == 2
    MPI_Win_sync(shm_b.win);
#endif
#endif

    for (int panel_seq = 0; panel_seq < panel_count; ++panel_seq) {
        const int slot = panel_seq % nbuf;

#if BCAST_MODE == 0
        phase_start = profile_mark(profile);
        wait_panel_slot(slot);
        profile_add(profile, PROFILE_MPI_BCAST,
                    profile_elapsed(profile, phase_start));
#endif

#if BCAST_MODE == 2
        {
            const int physical_panel =
                case2_physical_panel_index(panel_seq, p, t);
            phase_start = profile_mark(profile);
            omp_copy_doubles(
                B_shm_local.data(),
                shm_b.base + static_cast<size_t>(physical_panel) * panel_size,
                panel_size);
            profile_add(profile, PROFILE_MPI_BCAST,
                        profile_elapsed(profile, phase_start));
        }
#endif

        int ti = 0;
        int pi = 0;
        case2_panel_indices(panel_seq, p, t, ti, pi);
        const double *B_tp = panel_buffer(panel_seq);
        const bool first = (pi == 0);

        phase_start = profile_mark(profile);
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
        profile_add(profile, PROFILE_B_PACK,
                    profile_elapsed(profile, phase_start));

        phase_start = profile_mark(profile);
        double region_scratch_alloc = 0.0;
        double region_c_tile_zero = 0.0;
        double region_c_load = 0.0;
        double region_mma = 0.0;
        double region_c_store = 0.0;

        int shared_next = 0;
        #pragma omp parallel
        {
            const bool is_master = (omp_get_thread_num() == 0);
            double local_scratch_alloc = 0.0;
            double local_c_tile_zero = 0.0;
            double local_c_load = 0.0;
            double local_mma = 0.0;
            double local_c_store = 0.0;

            double scratch_start = profile_mark(profile);
            vector<double> c_tiles(QB_GROUP * MMA_M * MMA_N);
            local_scratch_alloc += profile_elapsed(profile, scratch_start);

            while (true) {
                int idx;
                #pragma omp atomic capture
                idx = shared_next++;
                if (idx >= num_tiles) {
                    break;
                }

                // Master drives progress on in-flight Bcasts during MMA.
                if (is_master) {
                    progress_ibcasts();
                }

                const int qb_group = (idx / num_sb) * q_group_step;
                const int sb_idx = idx % num_sb;
                const int sb = sb_idx * MMA_N;

                double inner_start = profile_mark(profile);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    memset(c_tiles.data() + g * MMA_M * MMA_N, 0,
                           sizeof(double) * MMA_M * MMA_N);
                }
                local_c_tile_zero += profile_elapsed(profile, inner_start);

                if (!first) {
                    inner_start = profile_mark(profile);
                    for (int g = 0; g < QB_GROUP; ++g) {
                        const int qb = qb_group + g * MMA_M;
                        if (qb >= q_mma) {
                            continue;
                        }
                        double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                        const int valid_m = min(MMA_M, q - qb);
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       ((static_cast<size_t>(qb + m) * t + ti) *
                                            s +
                                        sb),
                                   sizeof(double) * MMA_N);
                        }
                    }
                    local_c_load += profile_elapsed(profile, inner_start);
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
                        if (qb >= q_mma) {
                            continue;
                        }
                        const int qb_idx = qb / MMA_M;
                        const double *a_tile = A_packed.data() +
                            packed_a_offset(pi, kb_idx, qb_idx,
                                            num_k_blocks, num_q_blocks);
                        inner_start = profile_mark(profile);
                        mma_32x16_runtime_k_accum(
                            c_tiles.data() + g * MMA_M * MMA_N,
                            a_tile, b_tile, kc);
                        local_mma += profile_elapsed(profile, inner_start);
                    }
                }

                inner_start = profile_mark(profile);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    const int valid_m = min(MMA_M, q - qb);
                    const double *ct = c_tiles.data() + g * MMA_M * MMA_N;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   ((static_cast<size_t>(qb + m) * t + ti) * s +
                                    sb),
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
                local_c_store += profile_elapsed(profile, inner_start);
            }

            #pragma omp critical(profile_case2_ibcast)
            {
                region_scratch_alloc =
                    max(region_scratch_alloc, local_scratch_alloc);
                region_c_tile_zero =
                    max(region_c_tile_zero, local_c_tile_zero);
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
        profile_add(profile, PROFILE_C_LOAD, region_c_load);
        profile_add(profile, PROFILE_MMA, region_mma);
        profile_add(profile, PROFILE_C_STORE, region_c_store);

#if BCAST_MODE == 0
        if (panel_seq + nbuf < panel_count) {
            post_panel(panel_seq + nbuf);
        }
#endif

        if (s_mma < s) {
            phase_start = profile_mark(profile);
            #pragma omp parallel for collapse(2) schedule(static)
            for (int qi = 0; qi < q; ++qi) {
                for (int si = s_mma; si < s; ++si) {
                    double sum = 0.0;
                    const double *a_ptr =
                        A_local.data() +
                        (static_cast<size_t>(pi) * q + qi) * r;
                    for (int ri = 0; ri < r; ++ri) {
                        sum += a_ptr[ri] *
                               B_tp[static_cast<size_t>(ri) * s + si];
                    }
                    const size_t cidx =
                        (static_cast<size_t>(qi) * t + ti) * s + si;
                    if (first) {
                        C_local[cidx] = sum;
                    } else {
                        C_local[cidx] += sum;
                    }
                }
            }
            profile_add(profile, PROFILE_TAIL,
                        profile_elapsed(profile, phase_start));
        }
    }

#if BCAST_MODE == 2
    shm_b.destroy();
#endif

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
                        pack_b_case1_rowmajor(B_p, b_tile.data(), r, sb, kb, kc);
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
#if TC_PROFILE
        cout << "Case1 PREFETCH_DEPTH: " << PREFETCH_DEPTH_CASE1 << endl;
        cout << "BCAST_MODE: " << BCAST_MODE
             << " (0=panel Ibcast, 1=full-B Ibcast, 2=SHM+local copy)"
             << "  BCAST_CHUNKS: " << BCAST_CHUNKS
             << "  TOUCH_B_PANELS: " << TOUCH_B_PANELS << endl;
#endif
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
#if TC_PROFILE
        cout << "Case2 PREFETCH_DEPTH: " << PREFETCH_DEPTH_CASE2 << endl;
        cout << "BCAST_MODE: " << BCAST_MODE
             << "  BCAST_CHUNKS: " << BCAST_CHUNKS
             << "  TOUCH_B_PANELS: " << TOUCH_B_PANELS << endl;
        cout << "Case2 panel order: "
             << (CASE2_PANEL_ORDER == 1 ? "pi-major" : "ti-major") << endl;
#endif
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