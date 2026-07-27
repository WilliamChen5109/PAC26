// test13.cpp — measured hybrid under UCX posix+SDMA and explicit UCX PML.
// Case 1 is the test12 four-deep s-block MPI_Ibcast path with tid0 progress.
// Case 2 is the test11 two-slot coarse segmented MPI_Isend/Irecv pipe-ring.
// Both paths remain FP64 and preserve one monolithic MMA launch per work unit.
// Official timing: Barrier -> MPI_Wtime -> C alloc/zero + contract +
// Barrier -> MPI_Wtime -> GFLOPS.
//
// Compile with -DPERF=1 to skip ALL verification.
// HBM: -DUSE_HBM -DHBM_OFFSET=16 -lnuma

#include <mpi.h>
#include <climits>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <numeric>
#include <utility>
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

#ifndef PERF
#define PERF 0
#endif

// Runtime override: --perf / PERF=1 sets g_perf=1 (skips reference check).
static int g_perf = PERF;

static bool want_perf_mode(int argc, char **argv)
{
    const char *env = getenv("PERF");
    if (env != nullptr && strcmp(env, "1") == 0) {
        return true;
    }
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--perf") == 0 || strcmp(argv[i], "PERF=1") == 0) {
            return true;
        }
    }
    return PERF != 0;
}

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

template <class T>
struct AlignedAllocator64 {
    using value_type = T;

    AlignedAllocator64() noexcept = default;
    template <class U>
    AlignedAllocator64(const AlignedAllocator64<U> &) noexcept {}

    T *allocate(size_t n)
    {
        return static_cast<T *>(
            ::operator new(n * sizeof(T), std::align_val_t(64)));
    }

    void deallocate(T *ptr, size_t) noexcept
    {
        ::operator delete(ptr, std::align_val_t(64));
    }
};

template <class T, class U>
bool operator==(const AlignedAllocator64<T> &,
                const AlignedAllocator64<U> &) noexcept
{
    return true;
}

template <class T, class U>
bool operator!=(const AlignedAllocator64<T> &,
                const AlignedAllocator64<U> &) noexcept
{
    return false;
}

using AlignedDVec64 = std::vector<double, AlignedAllocator64<double>>;

class RawDVec {
public:
    RawDVec() = default;
    RawDVec(const RawDVec &) = delete;
    RawDVec &operator=(const RawDVec &) = delete;
    ~RawDVec() { release(); }

    void resize(size_t n)
    {
        if (n == size_) {
            return;
        }
        release();
        if (n == 0) {
            return;
        }
#ifdef USE_HBM
        HbmAllocator<double> allocator;
        ptr_ = allocator.allocate(n);
#else
        ptr_ = static_cast<double *>(::operator new(n * sizeof(double)));
#endif
        size_ = n;
    }

    size_t size() const noexcept { return size_; }
    double *data() noexcept { return ptr_; }
    const double *data() const noexcept { return ptr_; }

private:
    void release() noexcept
    {
        if (ptr_ == nullptr) {
            return;
        }
#ifdef USE_HBM
        HbmAllocator<double> allocator;
        allocator.deallocate(ptr_, size_);
#else
        ::operator delete(ptr_);
#endif
        ptr_ = nullptr;
        size_ = 0;
    }

    double *ptr_ = nullptr;
    size_t size_ = 0;
};

namespace {

enum ProfilePhase {
    PROFILE_C_LOCAL_ALLOC_ZERO = 0,
    PROFILE_B_BUFFER_ALLOC,
    PROFILE_MPI_IBCAST_POST,
    PROFILE_MPI_WAIT,
    PROFILE_MPI_PROGRESS,
    PROFILE_A_PREPACK,
    PROFILE_B_PACK,
    PROFILE_COMPUTE_REGION,
    PROFILE_TAIL,
    PROFILE_FINAL_BARRIER,
    PROFILE_COUNT
};

struct ProfileStats {
    double value[PROFILE_COUNT]{};
};

inline void profile_add(ProfileStats *profile, ProfilePhase phase, double seconds)
{
    if (profile != nullptr) {
        profile->value[phase] += seconds;
    }
}

void print_profile_summary(const char *case_name, const ProfileStats &local_profile,
                           double local_timed_total, MPI_Comm comm)
{
    int rank = 0;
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

    const char *names[PROFILE_COUNT] = {
        "C alloc+zero",
        "B buffer alloc",
        "communication post",
        "communication wait",
        "communication progress",
        "A prepack",
        "B pack",
        "compute region",
        "tail",
        "final barrier wait"
    };

    cout << case_name << " profile MPI_MAX seconds [case1-Ibcast-case2-coarsePipe]:"
         << endl;
    cout << "  timed total max: " << max_timed_total << endl;
    for (int i = 0; i < PROFILE_COUNT; ++i) {
        const double pct = (max_timed_total > 0.0)
                               ? 100.0 * max_profile.value[i] / max_timed_total
                               : 0.0;
        cout << "  " << names[i] << ": " << max_profile.value[i]
             << " s (" << pct << "%)" << endl;
    }
}

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
#ifndef MMA_K_MAIN
#define MMA_K_MAIN 128
#endif
static_assert(MMA_K_MAIN > 0, "MMA_K_MAIN must be positive");
static_assert(MMA_K_MAIN == 128,
              "Current tuned path keeps only MMA_K_MAIN=128");
constexpr int QB_GROUP = 4; // A tiles kept resident while sweeping an sb chunk

// Current KUPL F64 library only provides 32x16 for M/N. Keep N unextended.
#ifndef MMA_N_GROUP
#define MMA_N_GROUP 1
#endif
static_assert(MMA_N_GROUP == 1,
              "F64 MMA_N_GROUP > 1 is unsupported by the current KUPL library");
constexpr int MMA_N_TILE = MMA_N * MMA_N_GROUP;

// Keep the known-good x1-expanded K path.
#ifndef SB_CHUNK
#define SB_CHUNK 8
#endif

// Broadcast B in smaller s-direction blocks. MPI still splits work only by q;
// this is a communication/computation tile size inside each rank.
constexpr int BCAST_SB_TILES = 64;

// Measured-best Case1 keeps four s-block broadcasts in flight. With SDMA this
// produced useful progress and reduced exposed wait to about 23 ms.
#ifndef PREFETCH_DEPTH_CASE1
#define PREFETCH_DEPTH_CASE1 4
#endif
static_assert(PREFETCH_DEPTH_CASE1 >= 1,
              "PREFETCH_DEPTH_CASE1 must be at least one");

// Case2 pipe-ring segment size in doubles.
#ifndef CASE2_PIPE_RING_SEGMENT_DOUBLES
#define CASE2_PIPE_RING_SEGMENT_DOUBLES 1048576
#endif
static_assert(CASE2_PIPE_RING_SEGMENT_DOUBLES > 0,
              "CASE2_PIPE_RING_SEGMENT_DOUBLES must be positive");

// test11's 16-tile polling batches multiplied KUPL launch cost by 2-3x.
// Keep only a two-panel, whole-MMA pipeline; no MPI call occurs in workers.
#ifndef CASE2_PIPE_RING_SLOTS
#define CASE2_PIPE_RING_SLOTS 2
#endif
static_assert(CASE2_PIPE_RING_SLOTS >= 1,
              "CASE2_PIPE_RING_SLOTS must be at least one");

#ifndef USE_KUPL_MMA
#error "The current measured-best Case 1 path requires KUPL MMA/SHM support"
#endif

// KUPL SHM start is effectively synchronous in the supplied profile and wait
// is nearly zero, so a second slot adds setup/cleanup without useful overlap.
constexpr int CASE1_SHM_SLOTS = 1;

// kupl::parallel_for — concurrency from OMP_NUM_THREADS (rankfile affinity).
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

template <class Policy, class F>
inline void kupl_for_1d_policy(int64_t begin, int64_t end, Policy policy, F &&fn)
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
    desc.policy = policy;
    (void)kupl::parallel_for(
        &desc, [&](const kupl_nd_range_t *nd, int tid, int tnum) {
            const auto &r = nd->nd_range[0];
            for (int64_t i = r.lower; i < r.upper; i += r.step) {
                fn(static_cast<int>(i), tid, tnum);
            }
        });
}

template <class F>
inline void kupl_for_1d(int64_t begin, int64_t end, F &&fn)
{
    kupl_for_1d_policy(begin, end, KUPL_LOOP_POLICY_STATIC, std::forward<F>(fn));
}

// OOB callbacks required by the HPCKit KUPL shared-memory communicator.
// They run on the caller/main thread and remain compatible with the stronger
// MPI_THREAD_SERIALIZED level required by the Case1 tid0 progress path.
static int kupl_oob_barrier(void *group)
{
    return MPI_Barrier(reinterpret_cast<MPI_Comm>(group));
}

static int kupl_oob_allgather(const void *sendbuf, void *recvbuf, int count,
                              void *group, kupl_shm_datatype_t datatype)
{
    MPI_Comm mpi = reinterpret_cast<MPI_Comm>(group);
    switch (datatype) {
    case KUPL_SHM_DATATYPE_CHAR:
        return MPI_Allgather(sendbuf, count, MPI_CHAR, recvbuf, count,
                             MPI_CHAR, mpi);
    case KUPL_SHM_DATATYPE_INT:
        return MPI_Allgather(sendbuf, count, MPI_INT, recvbuf, count,
                             MPI_INT, mpi);
    case KUPL_SHM_DATATYPE_LONG:
        return MPI_Allgather(sendbuf, count, MPI_LONG, recvbuf, count,
                             MPI_LONG, mpi);
    case KUPL_SHM_DATATYPE_FLOAT:
        return MPI_Allgather(sendbuf, count, MPI_FLOAT, recvbuf, count,
                             MPI_FLOAT, mpi);
    case KUPL_SHM_DATATYPE_DOUBLE:
        return MPI_Allgather(sendbuf, count, MPI_DOUBLE, recvbuf, count,
                             MPI_DOUBLE, mpi);
    default:
        return KUPL_ERROR;
    }
}

// Persistent on-node broadcast. The current measured path uses one slot,
// reposted only after its previous request has completed. actual_count permits
// a short final s-block; the request keeps a fixed maximum size.
struct KuplShmPanelBcast {
    kupl_shm_comm_h kcomm = nullptr;
    int rank = 0;
    int nbuf = 0;
    int max_count = 0;
    vector<kupl_shm_win_h> wins;
    vector<void *> bufs;
    vector<kupl_shm_request_h> reqs;
    vector<unsigned char> in_flight;

    bool create(MPI_Comm mpi, int slots, size_t max_elems)
    {
        int size = 0;
        MPI_Comm_rank(mpi, &rank);
        MPI_Comm_size(mpi, &size);
        if (slots <= 0 || max_elems > static_cast<size_t>(INT_MAX)) {
            return false;
        }

        nbuf = slots;
        max_count = static_cast<int>(max_elems);
        kupl_shm_oob_cb_t oob{};
        oob.oob_barrier = kupl_oob_barrier;
        oob.oob_allgather = kupl_oob_allgather;
        void *group = reinterpret_cast<void *>(mpi);
        if (kupl_shm_comm_create(size, rank, static_cast<int>(getpid()), &oob,
                                 group, &kcomm) != KUPL_OK ||
             kcomm == nullptr) {
            nbuf = 0;
            return false;
        }

        wins.assign(static_cast<size_t>(nbuf), nullptr);
        bufs.assign(static_cast<size_t>(nbuf), nullptr);
        reqs.assign(static_cast<size_t>(nbuf), nullptr);
        in_flight.assign(static_cast<size_t>(nbuf), 0);
        const size_t bytes = max_elems * sizeof(double);
        for (int slot = 0; slot < nbuf; ++slot) {
            if (kupl_shm_win_alloc(bytes, kcomm,
                                   &bufs[static_cast<size_t>(slot)],
                                   &wins[static_cast<size_t>(slot)]) != KUPL_OK ||
                kupl_shm_bcast_init(bufs[static_cast<size_t>(slot)], max_count,
                                    KUPL_SHM_DATATYPE_DOUBLE, 0, kcomm,
                                    &reqs[static_cast<size_t>(slot)]) !=
                    KUPL_OK) {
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

    void post(int slot, const double *root_src, size_t actual_count)
    {
        if (actual_count > static_cast<size_t>(max_count)) {
            std::fprintf(stderr, "KUPL SHM bcast count exceeds slot capacity\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (rank == 0) {
            std::memcpy(buf(slot), root_src, actual_count * sizeof(double));
            if (actual_count < static_cast<size_t>(max_count)) {
                std::memset(buf(slot) + actual_count, 0,
                            (static_cast<size_t>(max_count) - actual_count) *
                                sizeof(double));
            }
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
        if (kupl_shm_request_wait(reqs[static_cast<size_t>(slot)]) != KUPL_OK) {
            std::fprintf(stderr, "kupl_shm_request_wait failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        in_flight[static_cast<size_t>(slot)] = 0;
    }

    void cleanup()
    {
        for (int slot = 0; slot < nbuf; ++slot) {
            if (in_flight[static_cast<size_t>(slot)]) {
                (void)kupl_shm_request_wait(reqs[static_cast<size_t>(slot)]);
            }
            if (reqs[static_cast<size_t>(slot)] != nullptr) {
                (void)kupl_shm_request_free(reqs[static_cast<size_t>(slot)]);
            }
            if (wins[static_cast<size_t>(slot)] != nullptr) {
                (void)kupl_shm_win_free(wins[static_cast<size_t>(slot)]);
            }
        }
        if (kcomm != nullptr) {
            (void)kupl_shm_comm_destroy(kcomm);
        }
        kcomm = nullptr;
        nbuf = 0;
    }

    ~KuplShmPanelBcast() { cleanup(); }
};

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

template<int KC, int NG>
inline void mma_32x16_k_accum(double *c_tile, const double *a_tile, const double *b_tile)
{
#ifdef USE_KUPL_MMA
    auto shape_a = make_shape(Int<MMA_M>{}, Int<KC>{});
    auto shape_b = make_shape(Int<KC>{}, Int<MMA_N * NG>{});
    auto shape_c = make_shape(Int<MMA_M>{}, Int<MMA_N * NG>{});

    auto stride_a = make_stride(Int<1>{}, Int<MMA_M>{});
    auto stride_b = make_stride(Int<MMA_N * NG>{}, Int<1>{});
    auto stride_c = make_stride(Int<MMA_N * NG>{}, Int<1>{});

    auto tensor_a = make_tensor(const_cast<double *>(a_tile),
                                make_layout(shape_a, stride_a));
    auto tensor_b = make_tensor(const_cast<double *>(b_tile),
                                make_layout(shape_b, stride_b));
    auto tensor_c = make_tensor(c_tile, make_layout(shape_c, stride_c));

    auto store_atom_shape = make_shape(Int<1>{}, Int<NG>{});
    auto tile_store =
        make_tiled_store(Ops<KP36_32x16_F64_STORE>{}, store_atom_shape);

    auto mma_atom_shape = make_shape(Int<1>{}, Int<NG>{}, Int<KC>{});
    auto tiled_mma =
        make_tiled_mma(Ops<KP36_32x16x1_F64F64F64>{}, mma_atom_shape);
    mma(tiled_mma, tensor_c, tensor_a, tensor_b, tensor_c);
    store(tile_store, tensor_c);
#else
    for (int k = 0; k < KC; ++k) {
        const double *a_col = a_tile + k * MMA_M;
        const double *b_row = b_tile + k * MMA_N * NG;
        for (int m = 0; m < MMA_M; ++m) {
            double a = a_col[m];
            for (int n = 0; n < MMA_N * NG; ++n) {
                c_tile[m * MMA_N * NG + n] += a * b_row[n];
            }
        }
    }
#endif
}

inline void mma_32x16_runtime_k_accum(double *c_tile, const double *a_tile,
                                      const double *b_tile, int kc)
{
    if (kc == 128) {
        mma_32x16_k_accum<128, MMA_N_GROUP>(c_tile, a_tile, b_tile);
    } else if (kc == 8) {
        mma_32x16_k_accum<8, MMA_N_GROUP>(c_tile, a_tile, b_tile);
    } else {
        for (int k = 0; k < kc; ++k) {
            const double *a_col = a_tile + k * MMA_M;
            const double *b_row = b_tile + k * MMA_N_TILE;
            for (int m = 0; m < MMA_M; ++m) {
                double a = a_col[m];
                for (int n = 0; n < MMA_N_TILE; ++n) {
                    c_tile[m * MMA_N_TILE + n] += a * b_row[n];
                }
            }
        }
    }
}

inline void mma_32x16_runtime_k_accum_case1(double *c_tile,
                                            const double *a_tile,
                                            const double *b_tile, int kc)
{
    mma_32x16_runtime_k_accum(c_tile, a_tile, b_tile, kc);
}

inline void mma_32x16_runtime_k_accum_case2(double *c_tile,
                                            const double *a_tile,
                                            const double *b_tile, int kc)
{
    mma_32x16_runtime_k_accum(c_tile, a_tile, b_tile, kc);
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
        for (int n = 0; n < MMA_N_TILE; ++n) {
            b_tile[k * MMA_N_TILE + n] =
                B[static_cast<size_t>(sb + n) * r_ld + (kb + k)];
        }
    }
}

inline void pack_b_case2_rowmajor(const double *B, double *b_tile,
                                  int s_ld, int sb, int kb, int kc)
{
    for (int k = 0; k < kc; ++k) {
        memcpy(b_tile + k * MMA_N_TILE,
               B + static_cast<size_t>(kb + k) * s_ld + sb,
               sizeof(double) * MMA_N_TILE);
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
    (void)p;
    pi = panel_seq / t;
    ti = panel_seq - pi * t;
}

inline int case2_physical_panel_index(int panel_seq, int p, int t)
{
    int ti = 0;
    int pi = 0;
    case2_panel_indices(panel_seq, p, t, ti, pi);
    return ti * p + pi;
}

// Caller-thread-only segmented pipe-ring slot. Request/status storage is sized
// once and reused for every panel assigned to this slot. post() preposts the
// next panel; progress() is called only at panel boundaries; wait() completes
// all receive/forward/send requests before the raw receive buffer is consumed.
struct Case2PipeRingSlot {
    MPI_Comm comm = MPI_COMM_NULL;
    int rank = 0;
    int size = 1;
    int prev = -1;
    int next = -1;
    int tag_base = 0;
    double *buffer = nullptr;
    size_t count = 0;
    int nseg = 0;
    bool active = false;
    vector<MPI_Request> recv_req;
    vector<MPI_Request> send_req;
    vector<int> completed_indices;
    vector<MPI_Status> completed_statuses;

    static constexpr size_t segment_elems =
        static_cast<size_t>(CASE2_PIPE_RING_SEGMENT_DOUBLES);

    void init(MPI_Comm mpi, int slot, size_t max_count)
    {
        comm = mpi;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        prev = rank - 1;
        next = rank + 1;
        tag_base = 7500 + slot * 1024;
        const size_t max_segments =
            (max_count + segment_elems - 1) / segment_elems;
        if (max_segments > static_cast<size_t>(INT_MAX)) {
            std::fprintf(stderr, "Case2 pipe-ring segment count overflow\n");
            MPI_Abort(comm, 1);
        }
        recv_req.resize(max_segments, MPI_REQUEST_NULL);
        send_req.resize(max_segments, MPI_REQUEST_NULL);
        completed_indices.resize(max_segments);
        completed_statuses.resize(max_segments);
    }

    int segment_len(int seg) const
    {
        const size_t off = static_cast<size_t>(seg) * segment_elems;
        return static_cast<int>(min(segment_elems, count - off));
    }

    double *segment_ptr(int seg) const
    {
        return buffer + static_cast<size_t>(seg) * segment_elems;
    }

    void post(double *new_buffer, size_t new_count)
    {
        if (active) {
            std::fprintf(stderr, "Case2 pipe-ring slot reused while active\n");
            MPI_Abort(comm, 1);
        }
        buffer = new_buffer;
        count = new_count;
        nseg = static_cast<int>((count + segment_elems - 1) / segment_elems);
        if (static_cast<size_t>(nseg) > recv_req.size()) {
            std::fprintf(stderr, "Case2 pipe-ring panel exceeds slot capacity\n");
            MPI_Abort(comm, 1);
        }
        std::fill(recv_req.begin(), recv_req.begin() + nseg,
                  MPI_REQUEST_NULL);
        std::fill(send_req.begin(), send_req.begin() + nseg,
                  MPI_REQUEST_NULL);
        active = size > 1 && nseg > 0;
        if (!active) {
            return;
        }

        if (rank == 0) {
            for (int seg = 0; seg < nseg; ++seg) {
                MPI_Isend(segment_ptr(seg), segment_len(seg), MPI_DOUBLE, next,
                          tag_base + seg, comm, &send_req[seg]);
            }
        } else {
            for (int seg = 0; seg < nseg; ++seg) {
                MPI_Irecv(segment_ptr(seg), segment_len(seg), MPI_DOUBLE, prev,
                          tag_base + seg, comm, &recv_req[seg]);
            }
        }
    }

    void forward_completed(int outcount)
    {
        if (outcount == MPI_UNDEFINED || outcount <= 0 || next >= size) {
            return;
        }
        for (int i = 0; i < outcount; ++i) {
            const int seg = completed_indices[static_cast<size_t>(i)];
            MPI_Isend(segment_ptr(seg), segment_len(seg), MPI_DOUBLE, next,
                      tag_base + seg, comm, &send_req[seg]);
        }
    }

    void progress()
    {
        if (!active) {
            return;
        }
        if (rank != 0) {
            int outcount = 0;
            MPI_Testsome(nseg, recv_req.data(), &outcount,
                         completed_indices.data(), completed_statuses.data());
            forward_completed(outcount);
        }
        if (rank == 0 || next < size) {
            int outcount = 0;
            MPI_Testsome(nseg, send_req.data(), &outcount,
                         completed_indices.data(), completed_statuses.data());
        }
    }

    void wait()
    {
        if (!active) {
            return;
        }
        if (rank == 0) {
            MPI_Waitall(nseg, send_req.data(), MPI_STATUSES_IGNORE);
        } else {
            for (;;) {
                int seg = MPI_UNDEFINED;
                MPI_Waitany(nseg, recv_req.data(), &seg, MPI_STATUS_IGNORE);
                if (seg == MPI_UNDEFINED) {
                    break;
                }
                if (next < size) {
                    MPI_Isend(segment_ptr(seg), segment_len(seg), MPI_DOUBLE,
                              next, tag_base + seg, comm, &send_req[seg]);
                }
            }
            if (next < size) {
                MPI_Waitall(nseg, send_req.data(), MPI_STATUSES_IGNORE);
            }
        }
        active = false;
    }
};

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
    kupl_for_1d(0, q * t * s, [&](int flat, int, int) {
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
                       int p, int q, int r, int s,
                       ProfileStats *profile = nullptr)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = p;
    const size_t panel_size = static_cast<size_t>(s) * r;
    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N_TILE) * MMA_N_TILE;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;
    const int num_sb = s_mma / MMA_N_TILE;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N_TILE;
    const size_t c_tile_stride = static_cast<size_t>(MMA_M) * MMA_N_TILE;

    if (s_mma < s) {
        if (rank == 0) {
            cerr << "Error: tiled Ibcast path requires s to be divisible by "
                 << MMA_N_TILE << endl;
        }
        MPI_Abort(comm, 1);
    }

    const int sb_block_tiles = min(BCAST_SB_TILES, max(num_sb, 1));
    const int block_count = (num_sb + sb_block_tiles - 1) / sb_block_tiles;
    const int unit_count = panel_count * block_count;
    const int max_block_cols = sb_block_tiles * MMA_N_TILE;
    const size_t max_raw_block_size = static_cast<size_t>(max_block_cols) * r;
    const size_t max_packed_block_size =
        static_cast<size_t>(sb_block_tiles) * num_k_blocks * b_block_stride;

    double phase_start = MPI_Wtime();
    const int nbuf = min(PREFETCH_DEPTH_CASE1, max(unit_count, 1));
    // B buffer alloc stays inside timed region (permanent rules).
    vector<DVec> B_panels(rank != 0 ? nbuf : 0);
    if (rank != 0) {
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(max_raw_block_size);
        }
    }
    DVec A_packed;
    DVec B_packed(max_packed_block_size);
    profile_add(profile, PROFILE_B_BUFFER_ALLOC, MPI_Wtime() - phase_start);

    vector<MPI_Request> panel_req(nbuf, MPI_REQUEST_NULL);

    auto unit_panel = [&](int unit) {
        return unit / block_count;
    };
    auto unit_block = [&](int unit) {
        return unit - unit_panel(unit) * block_count;
    };
    auto block_sb_begin = [&](int block) {
        return block * sb_block_tiles;
    };
    auto block_sb_len = [&](int block) {
        return min(sb_block_tiles, num_sb - block_sb_begin(block));
    };
    auto block_cols = [&](int block) {
        return block_sb_len(block) * MMA_N_TILE;
    };
    auto block_elems = [&](int block) -> size_t {
        return static_cast<size_t>(block_cols(block)) * r;
    };

    auto panel_buffer = [&](int unit) -> double * {
        if (rank == 0) {
            const int pi = unit_panel(unit);
            const int s0 = block_sb_begin(unit_block(unit)) * MMA_N_TILE;
            return B_rank0.data() + static_cast<size_t>(pi) * panel_size +
                   static_cast<size_t>(s0) * r;
        }
        return B_panels[unit % nbuf].data();
    };

    auto post_panel = [&](int unit) {
        const int block = unit_block(unit);
        const double t0 = MPI_Wtime();
        MPI_Ibcast(panel_buffer(unit), static_cast<int>(block_elems(block)),
                   MPI_DOUBLE, 0, comm, &panel_req[unit % nbuf]);
        profile_add(profile, PROFILE_MPI_IBCAST_POST, MPI_Wtime() - t0);
    };

    for (int j = 0; j < nbuf && j < unit_count; ++j) {
        post_panel(j);
    }

    phase_start = MPI_Wtime();
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK, MPI_Wtime() - phase_start);

    const int nthr = kupl_nthreads();
    vector<AlignedDVec64> thr_c(
        static_cast<size_t>(nthr),
        AlignedDVec64(static_cast<size_t>(QB_GROUP) * SB_CHUNK *
                      c_tile_stride));

    for (int unit = 0; unit < unit_count; ++unit) {
        const int slot = unit % nbuf;

        phase_start = MPI_Wtime();
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
        profile_add(profile, PROFILE_MPI_WAIT, MPI_Wtime() - phase_start);

        const int pi = unit_panel(unit);
        const int block = unit_block(unit);
        const int sb_begin_idx = block_sb_begin(block);
        const int sb_len = block_sb_len(block);
        const int local_num_sb_chunks = (sb_len + SB_CHUNK - 1) / SB_CHUNK;
        const int local_num_tiles = num_qbg * local_num_sb_chunks;
        const int pack_n = sb_len * num_k_blocks;
        const double *B_p = panel_buffer(unit);
        const bool first = (pi == 0);

        phase_start = MPI_Wtime();
        kupl_for_1d(0, pack_n, [&](int flat, int, int) {
            const int local_sb_idx = flat / num_k_blocks;
            const int kb_idx = flat - local_sb_idx * num_k_blocks;
            const int kb = kb_idx * MMA_K_MAIN;
            const int kc = min(MMA_K_MAIN, r - kb);
            pack_b_case1_rowmajor(
                B_p,
                B_packed.data() +
                    (static_cast<size_t>(kb_idx) * sb_len + local_sb_idx) *
                        b_block_stride,
                r, local_sb_idx * MMA_N_TILE, kb, kc);
        });
        profile_add(profile, PROFILE_B_PACK, MPI_Wtime() - phase_start);

        if (unit + nbuf < unit_count) {
            post_panel(unit + nbuf);
        }

        phase_start = MPI_Wtime();
        kupl_for_1d(0, local_num_tiles, [&](int idx, int tid, int) {
            // Exactly one KUPL executor drives MPI at a time. test13
            // requests MPI_THREAD_SERIALIZED so this progress call is legal.
            if (tid == 0) {
                int fl;
                const double mpi_t0 = MPI_Wtime();
                for (int j = 0; j < nbuf; ++j) {
                    if (panel_req[j] != MPI_REQUEST_NULL) {
                        MPI_Test(&panel_req[j], &fl, MPI_STATUS_IGNORE);
                    }
                }
                profile_add(profile, PROFILE_MPI_PROGRESS, MPI_Wtime() - mpi_t0);
            }

            double *c_tiles = thr_c[static_cast<size_t>(tid)].data();
            const int qbg_idx = idx / local_num_sb_chunks;
            const int sb_chunk = idx - qbg_idx * local_num_sb_chunks;
            const int qb_group = qbg_idx * q_group_step;
            const int sb_begin = sb_chunk * SB_CHUNK;
            const int sb_end = min(sb_begin + SB_CHUNK, sb_len);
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
                        const int sb =
                            (sb_begin_idx + sb_begin + li) * MMA_N_TILE;
                        double *ct =
                            ct_base + static_cast<size_t>(li) * c_tile_stride;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N_TILE,
                                   C_local.data() +
                                       static_cast<size_t>(qb + m) * s + sb,
                                   sizeof(double) * MMA_N_TILE);
                        }
                        if (valid_m < MMA_M) {
                            memset(ct + valid_m * MMA_N_TILE, 0,
                                   sizeof(double) * (MMA_M - valid_m) * MMA_N_TILE);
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
                        const int local_sb_idx = sb_begin + li;
                        const double *b_tile =
                            B_packed.data() +
                            (static_cast<size_t>(kb_idx) * sb_len +
                             local_sb_idx) *
                                b_block_stride;
                        mma_32x16_runtime_k_accum_case1(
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
                    const int sb =
                        (sb_begin_idx + sb_begin + li) * MMA_N_TILE;
                    const double *ct =
                        ct_base + static_cast<size_t>(li) * c_tile_stride;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   static_cast<size_t>(qb + m) * s + sb,
                               ct + m * MMA_N_TILE, sizeof(double) * MMA_N_TILE);
                    }
                }
            }
        });
        profile_add(profile, PROFILE_COMPUTE_REGION, MPI_Wtime() - phase_start);
    }

}

void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t,
                       ProfileStats *profile = nullptr)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;
    const int q_mma = ((q + MMA_M - 1) / MMA_M) * MMA_M;
    const int s_mma = (s / MMA_N_TILE) * MMA_N_TILE;
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int q_group_step = MMA_M * QB_GROUP;
    const int num_sb = s_mma / MMA_N_TILE;
    const int num_qbg = (q_mma + q_group_step - 1) / q_group_step;
    const int num_sb_chunks = (num_sb + SB_CHUNK - 1) / SB_CHUNK;
    const int num_tiles = num_qbg * num_sb_chunks;
    const size_t b_block_stride = static_cast<size_t>(MMA_K_MAIN) * MMA_N_TILE;
    const size_t c_tile_stride = static_cast<size_t>(MMA_M) * MMA_N_TILE;

    double phase_start = MPI_Wtime();
    // Two raw receive slots permit coarse panel overlap without splitting a
    // KUPL MMA launch. Request/status arrays are allocated once per slot.
    const int nbuf = min(CASE2_PIPE_RING_SLOTS, max(panel_count, 1));
    RawDVec A_packed;
    vector<RawDVec> B_panels(rank != 0 ? nbuf : 0);
    if (rank != 0) {
        for (int j = 0; j < nbuf; ++j) {
            B_panels[j].resize(panel_size);
        }
    }
    RawDVec B_packed;
    B_packed.resize(static_cast<size_t>(num_k_blocks) * num_sb *
                    b_block_stride);
    vector<Case2PipeRingSlot> ring(static_cast<size_t>(nbuf));
    for (int slot = 0; slot < nbuf; ++slot) {
        ring[static_cast<size_t>(slot)].init(comm, slot, panel_size);
    }
    profile_add(profile, PROFILE_B_BUFFER_ALLOC, MPI_Wtime() - phase_start);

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
        const int slot = panel_seq % nbuf;
        const double t0 = MPI_Wtime();
        ring[static_cast<size_t>(slot)].post(panel_buffer(panel_seq),
                                             panel_size);
        profile_add(profile, PROFILE_MPI_IBCAST_POST, MPI_Wtime() - t0);
    };

    for (int panel_seq = 0;
         panel_seq < nbuf && panel_seq < panel_count; ++panel_seq) {
        post_panel(panel_seq);
    }

    phase_start = MPI_Wtime();
    prepack_a_padded(A_local.data(), A_packed, p, q, r, q_mma);
    profile_add(profile, PROFILE_A_PREPACK, MPI_Wtime() - phase_start);

    phase_start = MPI_Wtime();
    for (int slot = 0; slot < nbuf; ++slot) {
        ring[static_cast<size_t>(slot)].progress();
    }
    profile_add(profile, PROFILE_MPI_PROGRESS, MPI_Wtime() - phase_start);

    const int nthr = kupl_nthreads();
    vector<AlignedDVec64> thr_c(
        static_cast<size_t>(nthr),
        AlignedDVec64(static_cast<size_t>(QB_GROUP) * SB_CHUNK *
                      c_tile_stride));
    const int pack_n = num_sb * num_k_blocks;

    for (int panel_seq = 0; panel_seq < panel_count; ++panel_seq) {
        const int slot = panel_seq % nbuf;
        phase_start = MPI_Wtime();
        ring[static_cast<size_t>(slot)].wait();
        profile_add(profile, PROFILE_MPI_WAIT, MPI_Wtime() - phase_start);

        int ti = 0;
        int pi = 0;
        case2_panel_indices(panel_seq, p, t, ti, pi);
        const double *B_tp = panel_buffer(panel_seq);
        const bool first = (pi == 0);

        phase_start = MPI_Wtime();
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
                s, sb_idx * MMA_N_TILE, kb, kc);
        });
        profile_add(profile, PROFILE_B_PACK, MPI_Wtime() - phase_start);

        // Once raw B has been packed, this receive slot is independent of the
        // current MMA and can carry the panel nbuf positions ahead.
        if (panel_seq + nbuf < panel_count) {
            post_panel(panel_seq + nbuf);
        }

        phase_start = MPI_Wtime();
        kupl_for_1d(0, num_tiles, [&](int idx, int tid, int) {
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
                        const int sb = (sb_begin + li) * MMA_N_TILE;
                        double *ct =
                            ct_base + static_cast<size_t>(li) * c_tile_stride;
                        for (int m = 0; m < valid_m; ++m) {
                            memcpy(ct + m * MMA_N_TILE,
                                   C_local.data() +
                                       ((static_cast<size_t>(qb + m) * t + ti) *
                                            s +
                                        sb),
                                   sizeof(double) * MMA_N_TILE);
                        }
                        if (valid_m < MMA_M) {
                            memset(ct + valid_m * MMA_N_TILE, 0,
                                   sizeof(double) * (MMA_M - valid_m) * MMA_N_TILE);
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
                        mma_32x16_runtime_k_accum_case2(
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
                    const int sb = (sb_begin + li) * MMA_N_TILE;
                    const double *ct =
                        ct_base + static_cast<size_t>(li) * c_tile_stride;
                    for (int m = 0; m < valid_m; ++m) {
                        memcpy(C_local.data() +
                                   ((static_cast<size_t>(qb + m) * t + ti) * s +
                                    sb),
                               ct + m * MMA_N_TILE, sizeof(double) * MMA_N_TILE);
                    }
                }
            }
        });
        profile_add(profile, PROFILE_COMPUTE_REGION, MPI_Wtime() - phase_start);

        // One caller-thread progress point per whole panel. This is deliberately
        // outside KUPL workers and never fragments the monolithic MMA launch.
        phase_start = MPI_Wtime();
        for (int progress_slot = 0; progress_slot < nbuf; ++progress_slot) {
            ring[static_cast<size_t>(progress_slot)].progress();
        }
        profile_add(profile, PROFILE_MPI_PROGRESS, MPI_Wtime() - phase_start);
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
    const int s_mma = (s / MMA_N_TILE) * MMA_N_TILE;
    const int num_qb = q_mma / MMA_M;
    const int num_sb = s_mma / MMA_N_TILE;
    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_a(nthr, vector<double>(MMA_M * MMA_K_MAIN));
    vector<vector<double>> thr_b(nthr, vector<double>(MMA_K_MAIN * MMA_N_TILE));
    vector<vector<double>> thr_c(nthr, vector<double>(MMA_M * MMA_N_TILE));

    kupl_for_1d(0, num_qb * num_sb, [&](int flat, int tid, int) {
        const int qb_idx = flat / num_sb;
        const int sb_idx = flat - qb_idx * num_sb;
        const int qb = qb_idx * MMA_M;
        const int sb = sb_idx * MMA_N_TILE;
        double *a_tile = thr_a[tid].data();
        double *b_tile = thr_b[tid].data();
        double *c_tile = thr_c[tid].data();
        fill(c_tile, c_tile + MMA_M * MMA_N_TILE, 0.0);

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
            memcpy(C_ref.data() + (qb + m) * s + sb, c_tile + m * MMA_N_TILE,
                   sizeof(double) * MMA_N_TILE);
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
    const int s_mma = (s / MMA_N_TILE) * MMA_N_TILE;
    const int num_qb = q_mma / MMA_M;
    const int num_sb = s_mma / MMA_N_TILE;
    const int nthr = kupl_nthreads();
    vector<vector<double>> thr_a(nthr, vector<double>(MMA_M * MMA_K_MAIN));
    vector<vector<double>> thr_b(nthr, vector<double>(MMA_K_MAIN * MMA_N_TILE));
    vector<vector<double>> thr_c(nthr, vector<double>(MMA_M * MMA_N_TILE));

    kupl_for_1d(0, t * num_qb * num_sb, [&](int flat, int tid, int) {
        const int ti = flat / (num_qb * num_sb);
        const int rem = flat - ti * num_qb * num_sb;
        const int qb_idx = rem / num_sb;
        const int sb_idx = rem - qb_idx * num_sb;
        const int qb = qb_idx * MMA_M;
        const int sb = sb_idx * MMA_N_TILE;
        double *a_tile = thr_a[tid].data();
        double *b_tile = thr_b[tid].data();
        double *c_tile = thr_c[tid].data();
        fill(c_tile, c_tile + MMA_M * MMA_N_TILE, 0.0);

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
                   c_tile + m * MMA_N_TILE, sizeof(double) * MMA_N_TILE);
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
        cout << "Case1 comm: MPI_Ibcast depth " << PREFETCH_DEPTH_CASE1
             << "; KUPL tid0 MPI_Test progress" << endl;
        if (g_perf) {
            cout << "PERF=1 (skip reference check)" << endl;
        }
    }

    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(static_cast<size_t>(p) * s * r, 67890);
    }

    size_t a_local_size = static_cast<size_t>(p) * q_per_proc * r;
    vector<double> A_local = generate_tensor(a_local_size, 12345);

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    ProfileStats profile;
    double phase_start = MPI_Wtime();
    size_t c_local_size = static_cast<size_t>(q_per_proc) * s;
    vector<double> C_local(c_local_size, 0.0);
    profile_add(&profile, PROFILE_C_LOCAL_ALLOC_ZERO, MPI_Wtime() - phase_start);

    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s,
                      &profile);

    const double final_barrier_start = MPI_Wtime();
    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    profile_add(&profile, PROFILE_FINAL_BARRIER,
                end_time - final_barrier_start);

    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s\tGFlops: " << gflops << endl;
    }
    print_profile_summary("Case1", profile, end_time - start_time, comm);

#if !PERF
    if (!g_perf) {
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
        cout << "Case2 comm: coarse MPI_Isend/Irecv pipe-ring, slots "
             << CASE2_PIPE_RING_SLOTS << ", segment "
             << CASE2_PIPE_RING_SEGMENT_DOUBLES << " doubles" << endl;
        if (g_perf) {
            cout << "PERF=1 (skip reference check)" << endl;
        }
    }

    vector<double> B_full;
    if (rank == 0) {
        B_full = generate_tensor(static_cast<size_t>(t) * p * r * s, 67890);
    }

    size_t a_local_size = static_cast<size_t>(p) * q_per_proc * r;
    vector<double> A_local = generate_tensor(a_local_size, 12345);

    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    ProfileStats profile;
    double phase_start = MPI_Wtime();
    size_t c_local_size = static_cast<size_t>(q_per_proc) * t * s;
    vector<double> C_local(c_local_size, 0.0);
    profile_add(&profile, PROFILE_C_LOCAL_ALLOC_ZERO, MPI_Wtime() - phase_start);

    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t,
                      &profile);

    const double final_barrier_start = MPI_Wtime();
    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    profile_add(&profile, PROFILE_FINAL_BARRIER,
                end_time - final_barrier_start);

    if (rank == 0) {
        long long total_flops = 2LL * q * t * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s \tGFlops: " << gflops << endl;
    }
    print_profile_summary("Case2", profile, end_time - start_time, comm);

#if !PERF
    if (!g_perf) {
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
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (want_perf_mode(argc, argv)) {
        g_perf = 1;
    }

    if (provided < MPI_THREAD_SERIALIZED) {
        if (rank == 0) {
            cerr << "Error: MPI_THREAD_SERIALIZED is required for Case1 "
                    "tid0 MPI progress\n";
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
