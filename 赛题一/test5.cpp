// test4.cpp — KUPL MMA + kupl_shm_bcast panel pipeline (fallback: MPI_Ibcast).
// Official timing: Barrier -> MPI_Wtime -> C alloc/zero + contract +
// Barrier -> MPI_Wtime -> GFLOPS.
//
// Compile with -DPERF=1 to skip ALL verification (no reference, no PASS/FAIL);
// only data gen + timed compute/comm remain.
// HBM: -DUSE_HBM -DHBM_OFFSET=16 -lnuma
// SHM bcast: default on (-DUSE_KUPL_SHM_BCAST=0 to use MPI_Ibcast).
// Tune: KUPL_SHM_BCAST_ALGORITHM=0..6 (0=auto).

#include <mpi.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <numeric>
#include <vector>

#ifdef USE_KUPL_MMA
#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
#include "kupl.h"
using namespace kupl::tensor;
#endif

using namespace std;

// -DPERF=1 at compile time: strip reference check and error reporting.
#ifndef PERF
#define PERF 0
#endif
#if PERF != 0 && PERF != 1
#error "PERF must be 0 or 1"
#endif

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
constexpr int QB_GROUP = 4; // A tiles kept resident while sweeping an sb chunk

// How many N-tiles (each MMA_N wide) to cover while one A tile stays hot.
// Case1: A tile = 128 KiB, B tile = 64 KiB; sweeping SB_CHUNK B's reuses A.
// Empirically best with MMA_K_MAIN=512: SB_CHUNK=8.
// Tune: -DSB_CHUNK=8/16/32. Per-thread C buffer = QB_GROUP*SB_CHUNK*32*16*8.
#ifndef SB_CHUNK
#define SB_CHUNK 8
#endif

// Broadcast prefetch depth: number of B panel buffers kept in flight.
// Tune per memory budget:
//   non-root buffer memory = PREFETCH_DEPTH * panel_size
//   Case1 panel = s*r*8 = 400 MB;  Case2 panel = r*s*8 = 160 MB.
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

// 1: replace MPI_Ibcast panels with kupl_shm_bcast (win_alloc buffers).
#ifndef USE_KUPL_SHM_BCAST
#define USE_KUPL_SHM_BCAST 1
#endif

// KUPL parallel_for helper (optional; MMA path still dominates).
inline int kupl_nthreads()
{
    static int n = []() {
        if (const char *e = std::getenv("OMP_NUM_THREADS")) {
            return std::max(1, std::atoi(e));
        }
        if (const char *e = std::getenv("KUPL_NUM_THREADS")) {
            return std::max(1, std::atoi(e));
        }
        return std::max(1, kupl_get_num_executors());
    }();
    return n;
}

template <class F>
inline void kupl_for_1d(int64_t begin, int64_t end, F &&fn)
{
    if (end <= begin) {
        return;
    }
    kupl_nd_range_t range;
    KUPL_1D_RANGE_INIT(range, begin, end);
    kupl_parallel_for_desc_t desc{};
    desc.field_mask = KUPL_PARALLEL_FOR_DESC_FIELD_DEFAULT;
    desc.range = &range;
    desc.egroup = nullptr;
    desc.concurrency = kupl_nthreads();
    desc.policy = KUPL_LOOP_POLICY_STATIC;
    (void)kupl::parallel_for(
        &desc, [&](const kupl_nd_range_t *nd, int tid, int tnum) {
            const auto &r = nd->nd_range[0];
            for (int64_t i = r.lower; i < r.upper; i += r.step) {
                fn(static_cast<int>(i), tid, tnum);
            }
        });
}

#if USE_KUPL_SHM_BCAST
// OOB callbacks required by kupl_shm_comm_create (official sample).
static int kupl_oob_barrier(void *group)
{
    // Open MPI: MPI_Comm is ompi_communicator_t*; pass through as void*.
    return MPI_Barrier(reinterpret_cast<MPI_Comm>(group));
}

static int kupl_oob_allgather(const void *sendbuf, void *recvbuf, int size,
                              void *group, kupl_shm_datatype_t datatype)
{
    MPI_Comm mpic = reinterpret_cast<MPI_Comm>(group);
    switch (datatype) {
    case KUPL_SHM_DATATYPE_CHAR:
        return MPI_Allgather(sendbuf, size, MPI_CHAR, recvbuf, size, MPI_CHAR,
                             mpic);
    case KUPL_SHM_DATATYPE_INT:
        return MPI_Allgather(sendbuf, size, MPI_INT, recvbuf, size, MPI_INT,
                             mpic);
    case KUPL_SHM_DATATYPE_LONG:
        return MPI_Allgather(sendbuf, size, MPI_LONG, recvbuf, size, MPI_LONG,
                             mpic);
    case KUPL_SHM_DATATYPE_FLOAT:
        return MPI_Allgather(sendbuf, size, MPI_FLOAT, recvbuf, size, MPI_FLOAT,
                             mpic);
    case KUPL_SHM_DATATYPE_DOUBLE:
        return MPI_Allgather(sendbuf, size, MPI_DOUBLE, recvbuf, size,
                             MPI_DOUBLE, mpic);
    default:
        std::fprintf(stderr, "kupl oob_allgather: unsupported datatype\n");
        return KUPL_ERROR;
    }
}

// Deep-prefetch panel bcast over KUPL shared memory.
// Each slot: win_alloc buffer + persistent bcast request (init once).
struct KuplShmPanelBcast {
    kupl_shm_comm_h kcomm = nullptr;
    int rank = 0;
    int nbuf = 0;
    int count = 0; // doubles per panel
    std::vector<kupl_shm_win_h> wins;
    std::vector<void *> bufs;
    std::vector<kupl_shm_request_h> reqs;
    std::vector<char> in_flight;

    bool create(MPI_Comm mpi, int nslots, size_t panel_elems)
    {
        int size = 0;
        MPI_Comm_rank(mpi, &rank);
        MPI_Comm_size(mpi, &size);
        if (panel_elems > static_cast<size_t>(INT32_MAX)) {
            return false;
        }
        nbuf = nslots;
        count = static_cast<int>(panel_elems);

        kupl_shm_oob_cb_t oob{};
        oob.oob_barrier = kupl_oob_barrier;
        oob.oob_allgather = kupl_oob_allgather;
        const int pid = static_cast<int>(getpid());
        void *group = static_cast<void *>(mpi);
        if (kupl_shm_comm_create(size, rank, pid, &oob, group, &kcomm) !=
                KUPL_OK ||
            kcomm == nullptr) {
            return false;
        }

        wins.assign(static_cast<size_t>(nbuf), nullptr);
        bufs.assign(static_cast<size_t>(nbuf), nullptr);
        reqs.assign(static_cast<size_t>(nbuf), nullptr);
        in_flight.assign(static_cast<size_t>(nbuf), 0);

        const size_t bytes = panel_elems * sizeof(double);
        for (int i = 0; i < nbuf; ++i) {
            if (kupl_shm_win_alloc(bytes, kcomm, &bufs[static_cast<size_t>(i)],
                                   &wins[static_cast<size_t>(i)]) != KUPL_OK) {
                cleanup();
                return false;
            }
            if (kupl_shm_bcast_init(bufs[static_cast<size_t>(i)], count,
                                    KUPL_SHM_DATATYPE_DOUBLE, 0, kcomm,
                                    &reqs[static_cast<size_t>(i)]) != KUPL_OK) {
                cleanup();
                return false;
            }
        }
        return true;
    }

    double *buf(int slot) const
    {
        return static_cast<double *>(bufs[static_cast<size_t>(slot)]);
    }

    // Root must pass src panel; non-root passes nullptr.
    void post(int slot, const double *root_src)
    {
        if (rank == 0 && root_src != nullptr) {
            std::memcpy(buf(slot), root_src,
                        static_cast<size_t>(count) * sizeof(double));
        }
        if (kupl_shm_request_start(reqs[static_cast<size_t>(slot)]) !=
            KUPL_OK) {
            std::fprintf(stderr, "kupl_shm_request_start failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        in_flight[static_cast<size_t>(slot)] = 1;
    }

    void wait(int slot)
    {
        if (!in_flight[static_cast<size_t>(slot)]) {
            return;
        }
        if (kupl_shm_request_wait(reqs[static_cast<size_t>(slot)]) !=
            KUPL_OK) {
            std::fprintf(stderr, "kupl_shm_request_wait failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        in_flight[static_cast<size_t>(slot)] = 0;
    }

    // Named cleanup (not destroy): avoids clash with std::destroy under
    // `using namespace std`.
    void cleanup()
    {
        for (int i = 0; i < nbuf; ++i) {
            if (in_flight[static_cast<size_t>(i)]) {
                (void)kupl_shm_request_wait(reqs[static_cast<size_t>(i)]);
                in_flight[static_cast<size_t>(i)] = 0;
            }
            if (reqs[static_cast<size_t>(i)] != nullptr) {
                (void)kupl_shm_request_free(reqs[static_cast<size_t>(i)]);
                reqs[static_cast<size_t>(i)] = nullptr;
            }
            if (wins[static_cast<size_t>(i)] != nullptr) {
                (void)kupl_shm_win_free(wins[static_cast<size_t>(i)]);
                wins[static_cast<size_t>(i)] = nullptr;
                bufs[static_cast<size_t>(i)] = nullptr;
            }
        }
        if (kcomm != nullptr) {
            (void)kupl_shm_comm_destroy(kcomm);
            kcomm = nullptr;
        }
        nbuf = 0;
    }

    ~KuplShmPanelBcast() { cleanup(); }
};
#endif // USE_KUPL_SHM_BCAST

#if !PERF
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

#endif // !PERF

vector<double> generate_tensor(size_t n, int seed = 12345)
{
    vector<double> data(n);
    kupl_for_1d(0, static_cast<int64_t>(n), [&](int i, int, int) {
        uint64_t x = static_cast<uint64_t>(i) ^
                     (static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ULL);
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        data[static_cast<size_t>(i)] =
            static_cast<double>(static_cast<int>(x % 2001) - 1000) / 1000.0;
    });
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
    if (kc == 1024) {
        mma_32x16_k_accum<1024>(c_tile, a_tile, b_tile);
    } else if (kc == 768) {
        mma_32x16_k_accum<768>(c_tile, a_tile, b_tile);
    } else if (kc == 512) {
        mma_32x16_k_accum<512>(c_tile, a_tile, b_tile);
    } else if (kc == 392) {
        mma_32x16_k_accum<392>(c_tile, a_tile, b_tile);
    } else if (kc == 256) {
        mma_32x16_k_accum<256>(c_tile, a_tile, b_tile);
    } else if (kc == 136) {
        mma_32x16_k_accum<136>(c_tile, a_tile, b_tile);
    } else if (kc == 128) {
        mma_32x16_k_accum<128>(c_tile, a_tile, b_tile);
    } else if (kc == 8) {
        mma_32x16_k_accum<8>(c_tile, a_tile, b_tile);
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

    const int nflat = p * num_k_blocks * num_q_blocks;
    kupl_for_1d(0, nflat, [&](int flat, int, int) {
        const int pi = flat / (num_k_blocks * num_q_blocks);
        const int rem = flat - pi * num_k_blocks * num_q_blocks;
        const int kb_idx = rem / num_q_blocks;
        const int qb_idx = rem - kb_idx * num_q_blocks;
        const int kb = kb_idx * MMA_K_MAIN;
        const int qb = qb_idx * MMA_M;
        const int kc = min(MMA_K_MAIN, r - kb);
        const double *A_p = A_local + static_cast<size_t>(pi) * q * r;
        double *dst = A_packed.data() +
            packed_a_offset(pi, kb_idx, qb_idx, num_k_blocks, num_q_blocks);
        pack_a_qr_colmajor_padded(A_p, dst, q, r, qb, kb, kc);
    });
}

void tail_case1(const double *A_local, const double *B_local, double *C_local,
                int p, int q, int r, int s, int q_begin, int s_begin)
{
    kupl_for_1d(0, q * s, [&](int flat, int, int) {
        const int qi = flat / s;
        const int si = flat - qi * s;
        if (qi < q_begin && si < s_begin) {
            return;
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
    });
}

void tail_case2(const double *A_local, const double *B_local, double *C_local,
                int p, int q, int r, int s, int t, int q_begin, int s_begin)
{
    const int nflat = q * t * s;
    kupl_for_1d(0, nflat, [&](int flat, int, int) {
        const int qi = flat / (t * s);
        const int rem = flat - qi * t * s;
        const int ti = rem / s;
        const int si = rem - ti * s;
        if (qi < q_begin && si < s_begin) {
            return;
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
    });
}

} // namespace

void tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                       vector<double>& C_local, MPI_Comm comm,
                       int p, int q, int r, int s)
{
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
    const int num_sb_chunks = (num_sb + SB_CHUNK - 1) / SB_CHUNK;
    const int num_tiles = num_qbg * num_sb_chunks;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;
    const size_t c_tile_stride = static_cast<size_t>(MMA_M) * MMA_N;

    const int nbuf = min(PREFETCH_DEPTH_CASE1, max(panel_count, 1));
    DVec A_packed;
    DVec B_packed(static_cast<size_t>(num_sb) * num_k_blocks *
                            b_block_stride);

#if USE_KUPL_SHM_BCAST
    KuplShmPanelBcast shm;
    if (!shm.create(comm, nbuf, panel_size)) {
        std::fprintf(stderr, "kupl_shm panel bcast create failed\n");
        MPI_Abort(comm, 1);
    }
    auto root_panel = [&](int panel) -> const double * {
        return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
    };
    auto post_panel = [&](int panel) {
        const int slot = panel % nbuf;
        shm.post(slot, rank == 0 ? root_panel(panel) : nullptr);
    };
#else
    vector<DVec> B_panels(rank != 0 ? nbuf : 0);
    if (rank != 0) {
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(panel_size);
        }
    }
    vector<MPI_Request> panel_req(nbuf, MPI_REQUEST_NULL);
    auto panel_buffer = [&](int panel) -> double * {
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_panels[panel % nbuf].data();
    };
    auto post_panel = [&](int panel) {
        MPI_Ibcast(panel_buffer(panel), panel_size, MPI_DOUBLE, 0, comm,
                   &panel_req[panel % nbuf]);
    };
#endif

    for (int j = 0; j < nbuf && j < panel_count; ++j) {
        post_panel(j);
    }

    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);

    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_c(
        static_cast<size_t>(nthr),
        vector<double>(static_cast<size_t>(QB_GROUP) * SB_CHUNK * c_tile_stride));
    const int pack_n = num_sb * num_k_blocks;

    for (int pi = 0; pi < panel_count; ++pi) {
        const int slot = pi % nbuf;
#if USE_KUPL_SHM_BCAST
        shm.wait(slot);
        const double *B_p = shm.buf(slot);
#else
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        const double *B_p = panel_buffer(pi);
#endif
        const bool first = (pi == 0);

        kupl_for_1d(0, pack_n, [&](int flat, int, int) {
            const int sb_idx = flat / num_k_blocks;
            const int kb_idx = flat - sb_idx * num_k_blocks;
            const int kb = kb_idx * MMA_K_MAIN;
            const int kc = min(MMA_K_MAIN, r - kb);
            pack_b_case1_rowmajor(
                B_p,
                B_packed.data() +
                    (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                        b_block_stride,
                r, sb_idx * MMA_N, kb, kc);
        });

        kupl_for_1d(0, num_tiles, [&](int idx, int tid, int) {
#if !USE_KUPL_SHM_BCAST
            if (tid == 0) {
                int fl;
                for (int j = 0; j < nbuf; ++j) {
                    if (panel_req[j] != MPI_REQUEST_NULL) {
                        MPI_Test(&panel_req[j], &fl, MPI_STATUS_IGNORE);
                    }
                }
            }
#else
            (void)tid;
#endif

            double *c_tiles = thr_c[static_cast<size_t>(tid)].data();
            const int qbg_idx = idx / num_sb_chunks;
            const int sb_chunk = idx - qbg_idx * num_sb_chunks;
            const int qb_group = qbg_idx * q_group_step;
            const int sb_begin = sb_chunk * SB_CHUNK;
            const int sb_end = min(sb_begin + SB_CHUNK, num_sb);
            const int chunk_len = sb_end - sb_begin;

            for (int g = 0; g < QB_GROUP; ++g) {
                const int qb = qb_group + g * MMA_M;
                if (qb >= q_mma) {
                    continue;
                }
                double *ct_base =
                    c_tiles + static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                if (first) {
                    memset(ct_base, 0,
                           sizeof(double) * chunk_len * c_tile_stride);
                } else {
                    const int valid_m = min(MMA_M, q - qb);
                    for (int li = 0; li < chunk_len; ++li) {
                        const int sb = (sb_begin + li) * MMA_N;
                        double *ct =
                            ct_base + static_cast<size_t>(li) * c_tile_stride;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       static_cast<size_t>(qb + m) * s + sb,
                                   sizeof(double) * MMA_N);
                        }
                        if (valid_m < MMA_M) {
                            memset(ct + valid_m * MMA_N, 0,
                                   sizeof(double) * (MMA_M - valid_m) * MMA_N);
                        }
                    }
                }
            }

            for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                const int kc = min(MMA_K_MAIN, r - kb_idx * MMA_K_MAIN);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    const int qb_idx = qb / MMA_M;
                    const double *a_tile = A_packed.data() +
                        packed_a_offset(pi, kb_idx, qb_idx, num_k_blocks,
                                        num_q_blocks);
                    double *ct_base =
                        c_tiles +
                        static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                    for (int li = 0; li < chunk_len; ++li) {
                        const int sb_idx = sb_begin + li;
                        const double *b_tile =
                            B_packed.data() +
                            (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                                b_block_stride;
                        mma_32x16_runtime_k_accum(
                            ct_base + static_cast<size_t>(li) * c_tile_stride,
                            a_tile, b_tile, kc);
                    }
                }
            }

            for (int g = 0; g < QB_GROUP; ++g) {
                const int qb = qb_group + g * MMA_M;
                if (qb >= q_mma) {
                    continue;
                }
                const int valid_m = min(MMA_M, q - qb);
                const double *ct_base =
                    c_tiles + static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                for (int li = 0; li < chunk_len; ++li) {
                    const int sb = (sb_begin + li) * MMA_N;
                    const double *ct =
                        ct_base + static_cast<size_t>(li) * c_tile_stride;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   static_cast<size_t>(qb + m) * s + sb,
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }
        });

        if (s_mma < s) {
            const int tail_n = q * (s - s_mma);
            kupl_for_1d(0, tail_n, [&](int flat, int, int) {
                const int qi = flat / (s - s_mma);
                const int si = s_mma + (flat - qi * (s - s_mma));
                double sum = 0.0;
                const double *a_ptr =
                    A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                const double *b_ptr = B_p + static_cast<size_t>(si) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
                const size_t cidx = static_cast<size_t>(qi) * s + si;
                if (first) {
                    C_local[cidx] = sum;
                } else {
                    C_local[cidx] += sum;
                }
            });
        }

        if (pi + nbuf < panel_count) {
            post_panel(pi + nbuf);
        }
    }

}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t)
{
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
    const int num_sb_chunks = (num_sb + SB_CHUNK - 1) / SB_CHUNK;
    const int num_tiles = num_qbg * num_sb_chunks;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N;
    const size_t c_tile_stride = static_cast<size_t>(MMA_M) * MMA_N;

    const int nbuf = min(PREFETCH_DEPTH_CASE2, max(panel_count, 1));
    DVec A_packed;
    DVec B_packed(static_cast<size_t>(num_sb) * num_k_blocks *
                            b_block_stride);

#if USE_KUPL_SHM_BCAST
    KuplShmPanelBcast shm;
    if (!shm.create(comm, nbuf, panel_size)) {
        std::fprintf(stderr, "kupl_shm panel bcast create failed (case2)\n");
        MPI_Abort(comm, 1);
    }
    auto root_panel = [&](int panel_seq) -> const double * {
        const int physical_panel =
            case2_physical_panel_index(panel_seq, p, t);
        return B_rank0.data() +
               static_cast<size_t>(physical_panel) * panel_size;
    };
    auto post_panel = [&](int panel_seq) {
        const int slot = panel_seq % nbuf;
        shm.post(slot, rank == 0 ? root_panel(panel_seq) : nullptr);
    };
#else
    vector<DVec> B_panels(rank != 0 ? nbuf : 0);
    if (rank != 0) {
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(panel_size);
        }
    }
    vector<MPI_Request> panel_req(nbuf, MPI_REQUEST_NULL);
    auto panel_buffer = [&](int panel_seq) -> double * {
        if (rank == 0) {
            const int physical_panel =
                case2_physical_panel_index(panel_seq, p, t);
            return B_rank0.data() +
                   static_cast<size_t>(physical_panel) * panel_size;
        }
        return B_panels[panel_seq % nbuf].data();
    };
    auto post_panel = [&](int panel_seq) {
        MPI_Ibcast(panel_buffer(panel_seq), panel_size, MPI_DOUBLE, 0, comm,
                   &panel_req[panel_seq % nbuf]);
    };
#endif

    for (int j = 0; j < nbuf && j < panel_count; ++j) {
        post_panel(j);
    }

    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);

    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_c(
        static_cast<size_t>(nthr),
        vector<double>(static_cast<size_t>(QB_GROUP) * SB_CHUNK * c_tile_stride));
    const int pack_n = num_sb * num_k_blocks;

    for (int panel_seq = 0; panel_seq < panel_count; ++panel_seq) {
        const int slot = panel_seq % nbuf;
#if USE_KUPL_SHM_BCAST
        shm.wait(slot);
#else
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
#endif

        int ti = 0;
        int pi = 0;
        case2_panel_indices(panel_seq, p, t, ti, pi);
#if USE_KUPL_SHM_BCAST
        const double *B_tp = shm.buf(slot);
#else
        const double *B_tp = panel_buffer(panel_seq);
#endif
        const bool first = (pi == 0);

        kupl_for_1d(0, pack_n, [&](int flat, int, int) {
            const int sb_idx = flat / num_k_blocks;
            const int kb_idx = flat - sb_idx * num_k_blocks;
            const int kb = kb_idx * MMA_K_MAIN;
            const int kc = min(MMA_K_MAIN, r - kb);
            pack_b_case2_rowmajor(
                B_tp,
                B_packed.data() +
                    (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                        b_block_stride,
                s, sb_idx * MMA_N, kb, kc);
        });

        kupl_for_1d(0, num_tiles, [&](int idx, int tid, int) {
#if !USE_KUPL_SHM_BCAST
            if (tid == 0) {
                int fl;
                for (int j = 0; j < nbuf; ++j) {
                    if (panel_req[j] != MPI_REQUEST_NULL) {
                        MPI_Test(&panel_req[j], &fl, MPI_STATUS_IGNORE);
                    }
                }
            }
#else
            (void)tid;
#endif

            double *c_tiles = thr_c[static_cast<size_t>(tid)].data();
            const int qbg_idx = idx / num_sb_chunks;
            const int sb_chunk = idx - qbg_idx * num_sb_chunks;
            const int qb_group = qbg_idx * q_group_step;
            const int sb_begin = sb_chunk * SB_CHUNK;
            const int sb_end = min(sb_begin + SB_CHUNK, num_sb);
            const int chunk_len = sb_end - sb_begin;

            for (int g = 0; g < QB_GROUP; ++g) {
                const int qb = qb_group + g * MMA_M;
                if (qb >= q_mma) {
                    continue;
                }
                double *ct_base =
                    c_tiles + static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                if (first) {
                    memset(ct_base, 0,
                           sizeof(double) * chunk_len * c_tile_stride);
                } else {
                    const int valid_m = min(MMA_M, q - qb);
                    for (int li = 0; li < chunk_len; ++li) {
                        const int sb = (sb_begin + li) * MMA_N;
                        double *ct =
                            ct_base + static_cast<size_t>(li) * c_tile_stride;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N,
                                   C_local.data() +
                                       ((static_cast<size_t>(qb + m) * t + ti) *
                                            s +
                                        sb),
                                   sizeof(double) * MMA_N);
                        }
                        if (valid_m < MMA_M) {
                            memset(ct + valid_m * MMA_N, 0,
                                   sizeof(double) * (MMA_M - valid_m) * MMA_N);
                        }
                    }
                }
            }

            for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                const int kc = min(MMA_K_MAIN, r - kb_idx * MMA_K_MAIN);
                for (int g = 0; g < QB_GROUP; ++g) {
                    const int qb = qb_group + g * MMA_M;
                    if (qb >= q_mma) {
                        continue;
                    }
                    const int qb_idx = qb / MMA_M;
                    const double *a_tile = A_packed.data() +
                        packed_a_offset(pi, kb_idx, qb_idx, num_k_blocks,
                                        num_q_blocks);
                    double *ct_base =
                        c_tiles +
                        static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                    for (int li = 0; li < chunk_len; ++li) {
                        const int sb_idx = sb_begin + li;
                        const double *b_tile =
                            B_packed.data() +
                            (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                                b_block_stride;
                        mma_32x16_runtime_k_accum(
                            ct_base + static_cast<size_t>(li) * c_tile_stride,
                            a_tile, b_tile, kc);
                    }
                }
            }

            for (int g = 0; g < QB_GROUP; ++g) {
                const int qb = qb_group + g * MMA_M;
                if (qb >= q_mma) {
                    continue;
                }
                const int valid_m = min(MMA_M, q - qb);
                const double *ct_base =
                    c_tiles + static_cast<size_t>(g) * SB_CHUNK * c_tile_stride;
                for (int li = 0; li < chunk_len; ++li) {
                    const int sb = (sb_begin + li) * MMA_N;
                    const double *ct =
                        ct_base + static_cast<size_t>(li) * c_tile_stride;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   ((static_cast<size_t>(qb + m) * t + ti) * s +
                                    sb),
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }
        });

        if (s_mma < s) {
            const int tail_n = q * (s - s_mma);
            kupl_for_1d(0, tail_n, [&](int flat, int, int) {
                const int qi = flat / (s - s_mma);
                const int si = s_mma + (flat - qi * (s - s_mma));
                double sum = 0.0;
                const double *a_ptr =
                    A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * B_tp[static_cast<size_t>(ri) * s + si];
                }
                const size_t cidx =
                    (static_cast<size_t>(qi) * t + ti) * s + si;
                if (first) {
                    C_local[cidx] = sum;
                } else {
                    C_local[cidx] += sum;
                }
            });
        }

        if (panel_seq + nbuf < panel_count) {
            post_panel(panel_seq + nbuf);
        }
    }

}

#if !PERF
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
    const int num_qb = q_mma / MMA_M;
    const int num_sb = s_mma / MMA_N;
    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_a(nthr, vector<double>(MMA_M * MMA_K_MAIN));
    vector<vector<double>> thr_b(nthr, vector<double>(MMA_K_MAIN * MMA_N));
    vector<vector<double>> thr_c(nthr, vector<double>(MMA_M * MMA_N));

    kupl_for_1d(0, num_qb * num_sb, [&](int flat, int tid, int) {
        const int qb_idx = flat / num_sb;
        const int sb_idx = flat - qb_idx * num_sb;
        const int qb = qb_idx * MMA_M;
        const int sb = sb_idx * MMA_N;
        double *a_tile = thr_a[tid].data();
        double *b_tile = thr_b[tid].data();
        double *c_tile = thr_c[tid].data();
        fill(c_tile, c_tile + MMA_M * MMA_N, 0.0);

        for (int pi = 0; pi < p; ++pi) {
            const double *A_p = A_local.data() + pi * q * r;
            const double *B_p = B_local + pi * s * r;
            for (int kb = 0; kb < r; kb += MMA_K_MAIN) {
                int kc = min(MMA_K_MAIN, r - kb);
                pack_a_qr_colmajor(A_p, a_tile, q, r, qb, kb, kc);
                pack_b_case1_rowmajor(B_p, b_tile, r, sb, kb, kc);
                mma_32x16_runtime_k_accum(c_tile, a_tile, b_tile, kc);
            }
        }

        for (int m = 0; m < MMA_M; ++m) {
            memcpy(C_ref.data() + (qb + m) * s + sb, c_tile + m * MMA_N,
                   sizeof(double) * MMA_N);
        }
    });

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
    const int num_qb = q_mma / MMA_M;
    const int num_sb = s_mma / MMA_N;
    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_a(nthr, vector<double>(MMA_M * MMA_K_MAIN));
    vector<vector<double>> thr_b(nthr, vector<double>(MMA_K_MAIN * MMA_N));
    vector<vector<double>> thr_c(nthr, vector<double>(MMA_M * MMA_N));

    kupl_for_1d(0, t * num_qb * num_sb, [&](int flat, int tid, int) {
        const int ti = flat / (num_qb * num_sb);
        const int rem = flat - ti * num_qb * num_sb;
        const int qb_idx = rem / num_sb;
        const int sb_idx = rem - qb_idx * num_sb;
        const int qb = qb_idx * MMA_M;
        const int sb = sb_idx * MMA_N;
        double *a_tile = thr_a[tid].data();
        double *b_tile = thr_b[tid].data();
        double *c_tile = thr_c[tid].data();
        fill(c_tile, c_tile + MMA_M * MMA_N, 0.0);

        for (int pi = 0; pi < p; ++pi) {
            const double *A_p = A_local.data() + pi * q * r;
            const double *B_tp = B_local + ti * p * r * s + pi * r * s;
            for (int kb = 0; kb < r; kb += MMA_K_MAIN) {
                int kc = min(MMA_K_MAIN, r - kb);
                pack_a_qr_colmajor(A_p, a_tile, q, r, qb, kb, kc);
                pack_b_case2_rowmajor(B_tp, b_tile, s, sb, kb, kc);
                mma_32x16_runtime_k_accum(c_tile, a_tile, b_tile, kc);
            }
        }

        for (int m = 0; m < MMA_M; ++m) {
            memcpy(C_ref.data() + ((qb + m) * t + ti) * s + sb,
                   c_tile + m * MMA_N, sizeof(double) * MMA_N);
        }
    });

    tail_case2(A_local.data(), B_local, C_ref.data(), p, q, r, s, t, q_mma, s_mma);
}

#endif // !PERF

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
#if PERF
        cout << "PERF=1 (verification stripped at compile time)" << endl;
#endif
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

#if !PERF
    {
        vector<double> C_ref(c_local_size, 0.0);
        reference_tensor_contract_1(A_local, B_full, C_ref, comm, p, q_per_proc,
                                    r, s);
        double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
        cout << "rank " << rank;
        if (max_err > 1e-10 || isnan(max_err)) {
            cout << " Max error: " << scientific << max_err;
        }
        cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
        cout << defaultfloat;
    }
#endif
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
#if PERF
        cout << "PERF=1 (verification stripped at compile time)" << endl;
#endif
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

#if !PERF
    {
        vector<double> C_ref(c_local_size, 0.0);
        reference_tensor_contract_2(A_local, B_full, C_ref, comm, p, q_per_proc,
                                    r, s, t);
        double max_err = check_relative_error(C_local, C_ref, 1e-10, 10);
        cout << "rank " << rank;
        if (max_err > 1e-10 || isnan(max_err)) {
            cout << " Max error: " << scientific << max_err;
        }
        cout << (max_err > 1e-10 || isnan(max_err) ? " FAIL" : " PASS") << endl;
        cout << defaultfloat;
    }
#endif
}

int main(int argc, char **argv)
{
    (void)argv;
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

#if PERF
    if (rank == 0) {
        cout << "Built with -DPERF=1: verification disabled\n";
    }
#endif

    testcase1(MPI_COMM_WORLD);
    testcase2(MPI_COMM_WORLD);

    MPI_Finalize();
    return 0;
}