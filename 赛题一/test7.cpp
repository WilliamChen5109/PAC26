// test7.cpp
// MPI_Ibcast 多缓冲流水 + KUPL MMA (全程 FP64) + HotBuf + SB_CHUNK。
// 针对 TC_PROFILE 瓶颈优化：
//   1) 去掉 progress_drain；MMA 分批后由 MPI 主线程安全推进通信
//   2) SB_CHUNK=8 + kb-major B_packed；C in-place；无 root mirror
//   3) Case2 CASE2_PANEL_ORDER=1 (pi-major)
//   4) 每个线程的 FP64 C tile 起始地址至少 64 字节对齐
//
// Compile:
//   mpic++ -O3 -std=c++17 -fopenmp -mcpu=hip11 -foptimize-loops \
//       -DUSE_KUPL_MMA -DUSE_HBM [-DPREFETCH_DEPTH=4] [-DSB_CHUNK=8] \
//       [-DCASE2_PANEL_ORDER=1] [-DTC_PROFILE=1] test7.cpp \
//       -L"$KUPL_LIB" -lkupl "$SME_RUNTIME" -o tensor_contraction
//
// -DTC_PROFILE=1: 分相 + MPI fine diagnosis（per-rank wait、lifetime、BW、panel 表）

#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <numeric>
#include <random>
#include <vector>

#ifndef USE_KUPL_MMA
#error "KUPL MMA is required: compile with -DUSE_KUPL_MMA"
#endif

#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
#include "kupl.h"
using namespace kupl::tensor;

using namespace std;

// Ibcast 在途 panel 深度（多缓冲）。Case1 p=4 / Case2 t*p=16。
#ifndef PREFETCH_DEPTH
#define PREFETCH_DEPTH 4
#endif
#if PREFETCH_DEPTH < 2
#error "PREFETCH_DEPTH must be >= 2"
#endif
#if PREFETCH_DEPTH > 8
#error "PREFETCH_DEPTH must be <= 8"
#endif

// A 复用：扫 SB_CHUNK 个 N-tile 保持同一 A tile 热。
#ifndef SB_CHUNK
#define SB_CHUNK 8
#endif

// Case2: 0=ti-major, 1=pi-major（实测更快）
#ifndef CASE2_PANEL_ORDER
#define CASE2_PANEL_ORDER 1
#endif
#if CASE2_PANEL_ORDER != 0 && CASE2_PANEL_ORDER != 1
#error "CASE2_PANEL_ORDER must be 0 (ti-major) or 1 (pi-major)"
#endif

// 指南：MT 阈值默认 512KB；大块走 kupl_memcpy（可 SDMA / 多线程）
#ifndef KUPL_MEMCPY_MIN_BYTES
#define KUPL_MEMCPY_MIN_BYTES (512u * 1024u)
#endif

// 细粒度计时：-DTC_PROFILE=1。关闭时所有 PROF_* 编译为空，不影响正式成绩。
#ifndef TC_PROFILE
#define TC_PROFILE 0
#endif
#if TC_PROFILE != 0 && TC_PROFILE != 1
#error "TC_PROFILE must be 0 or 1"
#endif

// ---------------------------------------------------------------------------
// HotBuf：OPM / HIGH_BW / DDR
// ---------------------------------------------------------------------------
struct HotBuf {
    enum class Kind : unsigned char { Ddr = 0, HbwOpM = 1, HighBw = 2 };

    double *ptr = nullptr;
    size_t n = 0;
    Kind kind = Kind::Ddr;

    HotBuf() = default;
    HotBuf(const HotBuf &) = delete;
    HotBuf &operator=(const HotBuf &) = delete;
    HotBuf(HotBuf &&o) noexcept : ptr(o.ptr), n(o.n), kind(o.kind)
    {
        o.ptr = nullptr;
        o.n = 0;
        o.kind = Kind::Ddr;
    }
    HotBuf &operator=(HotBuf &&o) noexcept
    {
        if (this != &o) {
            free();
            ptr = o.ptr;
            n = o.n;
            kind = o.kind;
            o.ptr = nullptr;
            o.n = 0;
            o.kind = Kind::Ddr;
        }
        return *this;
    }
    ~HotBuf() { free(); }

    void free()
    {
        if (ptr == nullptr) {
            return;
        }
#ifdef USE_HBM
        if (kind == Kind::HbwOpM) {
            kupl_hbw_free(ptr);
        } else if (kind == Kind::HighBw) {
            kupl_free(KUPL_MEM_HIGH_BW, ptr);
        } else {
            delete[] ptr;
        }
#else
        delete[] ptr;
#endif
        ptr = nullptr;
        n = 0;
        kind = Kind::Ddr;
    }

    void alloc(size_t count)
    {
        free();
        n = count;
        if (count == 0) {
            return;
        }
        const size_t bytes = count * sizeof(double);
#ifdef USE_HBM
        static bool policy_ready = false;
        if (!policy_ready) {
            if (kupl_hbw_check_available()) {
                (void)kupl_hbw_set_policy(KUPL_HBW_POLICY_BIND);
            }
            policy_ready = true;
        }
        ptr = static_cast<double *>(kupl_hbw_malloc(bytes));
        if (ptr != nullptr) {
            kind = Kind::HbwOpM;
            return;
        }
        ptr = static_cast<double *>(kupl_malloc(KUPL_MEM_HIGH_BW, bytes));
        if (ptr != nullptr) {
            kind = Kind::HighBw;
            return;
        }
        ptr = new double[count];
        kind = Kind::Ddr;
#else
        (void)bytes;
        ptr = new double[count];
        kind = Kind::Ddr;
#endif
    }

    void zero()
    {
        if (ptr != nullptr && n > 0) {
            memset(ptr, 0, n * sizeof(double));
        }
    }

    double *data() { return ptr; }
    const double *data() const { return ptr; }
    size_t size() const { return n; }
};

inline void fast_copy(void *dst, const void *src, size_t bytes)
{
    if (bytes == 0 || dst == nullptr || src == nullptr) {
        return;
    }
    if (bytes >= KUPL_MEMCPY_MIN_BYTES &&
        kupl_memcpy(dst, src, bytes) == KUPL_OK) {
        return;
    }
    memcpy(dst, src, bytes);
}

// One allocation keeps every thread-private tile 64-byte aligned.  The tile
// stride is checked below, so alignment is preserved for every thread slice.
struct AlignedTileStorage {
    static constexpr size_t kAlignment = 64;

    double *ptr = nullptr;
    size_t n = 0;

    AlignedTileStorage() = default;
    explicit AlignedTileStorage(size_t count) { alloc(count); }
    AlignedTileStorage(const AlignedTileStorage &) = delete;
    AlignedTileStorage &operator=(const AlignedTileStorage &) = delete;
    AlignedTileStorage(AlignedTileStorage &&o) noexcept : ptr(o.ptr), n(o.n)
    {
        o.ptr = nullptr;
        o.n = 0;
    }
    AlignedTileStorage &operator=(AlignedTileStorage &&o) noexcept
    {
        if (this != &o) {
            release();
            ptr = o.ptr;
            n = o.n;
            o.ptr = nullptr;
            o.n = 0;
        }
        return *this;
    }
    ~AlignedTileStorage() { release(); }

    void alloc(size_t count)
    {
        release();
        if (count == 0) {
            return;
        }
        const size_t bytes = count * sizeof(double);
        const size_t alloc_bytes =
            (bytes + kAlignment - 1) & ~(kAlignment - 1);
        ptr = static_cast<double *>(
            std::aligned_alloc(kAlignment, alloc_bytes));
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        n = count;
    }

    void release()
    {
        std::free(ptr);
        ptr = nullptr;
        n = 0;
    }

    double *data() { return ptr; }
    const double *data() const { return ptr; }
};

// 指南 kupl_memcpy_async：queue + event；无 SDMA 时可能退化为同步并打 warning
struct AsyncCopyEngine {
    kupl_queue_h queue = nullptr;
    kupl_event_h event = nullptr;
    bool ready = false;

    AsyncCopyEngine()
    {
        queue = kupl_queue_create();
        event = kupl_event_create();
        ready = (queue != nullptr && event != nullptr);
        if (!ready) {
            if (event) {
                kupl_event_destroy(event);
                event = nullptr;
            }
            if (queue) {
                kupl_queue_destroy(queue);
                queue = nullptr;
            }
        }
    }

    ~AsyncCopyEngine()
    {
        if (event) {
            kupl_event_destroy(event);
        }
        if (queue) {
            kupl_queue_destroy(queue);
        }
    }

    AsyncCopyEngine(const AsyncCopyEngine &) = delete;
    AsyncCopyEngine &operator=(const AsyncCopyEngine &) = delete;

    bool launch(void *dst, const void *src, size_t bytes)
    {
        if (!ready || bytes == 0) {
            return false;
        }
        return kupl_memcpy_async(dst, src, bytes, queue, event) == KUPL_OK;
    }

    void wait()
    {
        if (ready && event != nullptr) {
            kupl_event_wait(event);
        }
    }
};

// ---------------------------------------------------------------------------
// KUPL parallel_for（指南 §5.3.2.3 kupl::parallel_for）
// 并发度跟随 OMP_NUM_THREADS，便于与 run.sh 一致
// ---------------------------------------------------------------------------
inline int kupl_nthreads()
{
    static int n = []() {
        if (const char *e = std::getenv("OMP_NUM_THREADS")) {
            const int v = std::atoi(e);
            if (v > 0) {
                return v;
            }
        }
        const int ne = kupl_get_num_executors();
        return ne > 0 ? ne : 1;
    }();
    return n;
}

template <class Policy, class Fn>
inline void kupl_for_1d_policy(int64_t begin, int64_t end, Policy policy,
                               Fn &&fn)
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
        &desc, [&](const kupl_nd_range_t *nd_range, int tid, int tnum) {
            const auto &r0 = nd_range->nd_range[0];
            for (int64_t i = r0.lower; i < r0.upper; i += r0.step) {
                fn(i, tid, tnum);
            }
        });
}

template <class Fn>
inline void kupl_for_1d(int64_t begin, int64_t end, Fn &&fn)
{
    kupl_for_1d_policy(begin, end, KUPL_LOOP_POLICY_STATIC,
                       std::forward<Fn>(fn));
}

// ---------------------------------------------------------------------------
// TC_PROFILE：计时区内分相 + MPI 细粒度诊断
// ---------------------------------------------------------------------------
#if TC_PROFILE
enum ProfilePhase {
    PROF_C_LOCAL_ALLOC = 0,   // 计时区内 C_local 分配清零
    PROF_SETUP_ALLOC,         // HotBuf B_recv / req
    PROF_INIT_POST,           // 首批 depth 个 Ibcast post
    PROF_A_PREPACK,           // A_packed alloc+zero+prepack
    PROF_C_WORK_ALLOC,        // C_work（已移除，应≈0）
    PROF_B_PACKED_ALLOC,      // B_packed HotBuf
    PROF_MPI_WAIT,            // panel MPI_Wait 暴露等待
    PROF_ROOT_MIRROR,         // root DDR→HBM（已移除，应≈0）
    PROF_EARLY_POST,          // pack 后 post next
    PROF_B_PACK,              // pack B wall
    PROF_MMA_WALL,            // 整个 MMA parallel_for wall
    PROF_C_LOAD,              // tile 内 C→scratch（max-thread）
    PROF_MMA,                 // mma+store（max-thread）
    PROF_C_STORE,             // scratch→C（max-thread）
    PROF_PROGRESS_DRAIN,      // 已移除，应≈0
    PROF_TAIL,                // s 尾列标量
    PROF_FINAL_C_COPY,        // 已移除，应≈0
    PROF_CONTRACT,            // tensor_contract_* 总墙钟
    PROF_FINAL_BARRIER,       // contract 后到计时结束 Barrier
    PROF_COUNT
};

#ifndef TC_PROFILE_MAX_PANELS
#define TC_PROFILE_MAX_PANELS 32
#endif

struct ProfileStats {
    double value[PROF_COUNT] = {};
    int panel_count = 0;
    int num_sb = 0;
    int num_qbg = 0;
    int num_tiles = 0;
    int num_k_blocks = 0;
    int depth = 0;
    int mma_k_main = 0;
    int case_id = 0;
    int hotbuf_kind = -1;
    int local_rank = -1;
    size_t panel_bytes = 0;

    // 每 panel：Wait 暴露 / pack / MMA；以及 post→WaitDone 的 Ibcast 寿命
    double wait_panel[TC_PROFILE_MAX_PANELS] = {};
    double pack_panel[TC_PROFILE_MAX_PANELS] = {};
    double mma_panel[TC_PROFILE_MAX_PANELS] = {};
    double post_stamp[TC_PROFILE_MAX_PANELS] = {};     // MPI_Wtime at Ibcast post
    double wait_done_stamp[TC_PROFILE_MAX_PANELS] = {}; // MPI_Wtime after Wait
    int panels_recorded = 0;

    // MMA 内 MPI_Test：calls / 已完成次数（估重叠）
    long long mpi_test_calls = 0;
    long long mpi_test_ready = 0;
};

inline double prof_now() { return MPI_Wtime(); }

inline void prof_add(ProfileStats *p, ProfilePhase ph, double sec)
{
    if (p != nullptr) {
        p->value[ph] += sec;
    }
}

inline void prof_max_into(ProfileStats *p, ProfilePhase ph, double sec)
{
    if (p != nullptr && p->value[ph] < sec) {
        p->value[ph] = sec;
    }
}

inline double thr_max(const vector<double> &v)
{
    double m = 0.0;
    for (double x : v) {
        m = max(m, x);
    }
    return m;
}

inline void prof_mark_post(ProfileStats *p, int panel)
{
    if (p == nullptr || panel < 0 || panel >= TC_PROFILE_MAX_PANELS) {
        return;
    }
    p->post_stamp[panel] = prof_now();
}

inline void prof_mark_wait(ProfileStats *p, int panel, double wait_sec)
{
    if (p == nullptr || panel < 0 || panel >= TC_PROFILE_MAX_PANELS) {
        return;
    }
    p->wait_panel[panel] = wait_sec;
    if (p->wait_done_stamp[panel] == 0.0) {
        p->wait_done_stamp[panel] = prof_now();
    }
    p->panels_recorded = max(p->panels_recorded, panel + 1);
    p->value[PROF_MPI_WAIT] += wait_sec;
}

inline void prof_mark_ready(ProfileStats *p, int panel)
{
    if (p == nullptr || panel < 0 || panel >= TC_PROFILE_MAX_PANELS) {
        return;
    }
    if (p->wait_done_stamp[panel] == 0.0) {
        p->wait_done_stamp[panel] = prof_now();
    }
}

inline void prof_mark_test(ProfileStats *p, int panel, bool ready)
{
    if (p == nullptr) {
        return;
    }
    ++p->mpi_test_calls;
    if (ready) {
        ++p->mpi_test_ready;
        prof_mark_ready(p, panel);
    }
}

inline void prof_mark_pack_mma(ProfileStats *p, int panel, double pack_sec,
                               double mma_sec)
{
    if (p == nullptr || panel < 0 || panel >= TC_PROFILE_MAX_PANELS) {
        return;
    }
    p->pack_panel[panel] = pack_sec;
    p->mma_panel[panel] = mma_sec;
    p->value[PROF_B_PACK] += pack_sec;
    p->value[PROF_MMA_WALL] += mma_sec;
}

void print_profile(const char *case_name, const ProfileStats &local,
                   double timed_total, MPI_Comm comm)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    ProfileStats mx;
    double max_total = 0.0;
    double min_total = 0.0;
    double sum_total = 0.0;
    MPI_Reduce(local.value, mx.value, PROF_COUNT, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&timed_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&timed_total, &min_total, 1, MPI_DOUBLE, MPI_MIN, 0, comm);
    MPI_Reduce(&timed_total, &sum_total, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

    // Per-rank scalars for imbalance diagnosis
    double local_wait = local.value[PROF_MPI_WAIT];
    double local_mma = local.value[PROF_MMA_WALL];
    double local_pack = local.value[PROF_B_PACK];
    double local_contract = local.value[PROF_CONTRACT];
    vector<double> all_wait(static_cast<size_t>(size));
    vector<double> all_mma(static_cast<size_t>(size));
    vector<double> all_pack(static_cast<size_t>(size));
    vector<double> all_contract(static_cast<size_t>(size));
    vector<double> all_timed(static_cast<size_t>(size));
    MPI_Gather(&local_wait, 1, MPI_DOUBLE, all_wait.data(), 1, MPI_DOUBLE, 0,
               comm);
    MPI_Gather(&local_mma, 1, MPI_DOUBLE, all_mma.data(), 1, MPI_DOUBLE, 0, comm);
    MPI_Gather(&local_pack, 1, MPI_DOUBLE, all_pack.data(), 1, MPI_DOUBLE, 0,
               comm);
    MPI_Gather(&local_contract, 1, MPI_DOUBLE, all_contract.data(), 1, MPI_DOUBLE,
               0, comm);
    MPI_Gather(&timed_total, 1, MPI_DOUBLE, all_timed.data(), 1, MPI_DOUBLE, 0,
               comm);

    long long test_calls = local.mpi_test_calls;
    long long test_ready = local.mpi_test_ready;
    long long sum_calls = 0;
    long long sum_ready = 0;
    MPI_Reduce(&test_calls, &sum_calls, 1, MPI_LONG_LONG, MPI_SUM, 0, comm);
    MPI_Reduce(&test_ready, &sum_ready, 1, MPI_LONG_LONG, MPI_SUM, 0, comm);

    // Per-panel wait: gather all ranks' wait_panel into rank0
    const int np = min(local.panel_count, TC_PROFILE_MAX_PANELS);
    vector<double> gather_wait(static_cast<size_t>(size * max(np, 1)));
    vector<double> gather_life(static_cast<size_t>(size * max(np, 1)));
    vector<double> local_life(static_cast<size_t>(max(np, 1)), 0.0);
    for (int i = 0; i < np; ++i) {
        if (local.post_stamp[i] > 0.0 && local.wait_done_stamp[i] > 0.0) {
            local_life[static_cast<size_t>(i)] =
                local.wait_done_stamp[i] - local.post_stamp[i];
        }
    }
    if (np > 0) {
        MPI_Gather(local.wait_panel, np, MPI_DOUBLE, gather_wait.data(), np,
                   MPI_DOUBLE, 0, comm);
        MPI_Gather(local_life.data(), np, MPI_DOUBLE, gather_life.data(), np,
                   MPI_DOUBLE, 0, comm);
    }

    if (rank != 0) {
        return;
    }

    mx.panel_count = local.panel_count;
    mx.num_sb = local.num_sb;
    mx.num_qbg = local.num_qbg;
    mx.num_tiles = local.num_tiles;
    mx.num_k_blocks = local.num_k_blocks;
    mx.depth = local.depth;
    mx.mma_k_main = local.mma_k_main;
    mx.case_id = local.case_id;
    mx.hotbuf_kind = local.hotbuf_kind;
    mx.panel_bytes = local.panel_bytes;

    const char *kind_name = "Ddr";
    if (mx.hotbuf_kind == 1) {
        kind_name = "HbwOpM";
    } else if (mx.hotbuf_kind == 2) {
        kind_name = "HighBw";
    }

    ios::fmtflags of = cout.flags();
    streamsize op = cout.precision();
    cout << fixed << setprecision(6);

    const double panel_loop =
        mx.value[PROF_MPI_WAIT] + mx.value[PROF_ROOT_MIRROR] +
        mx.value[PROF_EARLY_POST] + mx.value[PROF_B_PACK] +
        mx.value[PROF_MMA_WALL] + mx.value[PROF_PROGRESS_DRAIN] +
        mx.value[PROF_TAIL];
    const double setup =
        mx.value[PROF_SETUP_ALLOC] + mx.value[PROF_INIT_POST] +
        mx.value[PROF_A_PREPACK] + mx.value[PROF_C_WORK_ALLOC] +
        mx.value[PROF_B_PACKED_ALLOC];
    const double inner_tile =
        mx.value[PROF_C_LOAD] + mx.value[PROF_MMA] + mx.value[PROF_C_STORE];

    cout << "\n===== " << case_name
         << " TC_PROFILE (MPI_MAX across ranks) =====\n";
    cout << "  structure (optimized test7):\n";
    cout << "    SB_CHUNK:           " << SB_CHUNK << "\n";
    cout << "    B_packed index:     kb-major; C in-place; no root mirror\n";
    if (mx.case_id == 2) {
        cout << "    Case2 panel order:  "
             << (CASE2_PANEL_ORDER == 1 ? "pi-major" : "ti-major") << "\n";
    }
    cout << "    pipeline:           Wait→pack(+tail)→post→MMA(+MPI_Test)\n";
    cout << "    SHM bcast:          NO (Ibcast only)\n";
    cout << "    MMA_K_MAIN:         " << mx.mma_k_main
         << "  HotBuf=" << kind_name << "\n";
    cout << "    panels=" << mx.panel_count << " depth=" << mx.depth
         << " num_tiles=" << mx.num_tiles
         << " panel_bytes=" << mx.panel_bytes << " ("
         << (mx.panel_bytes / (1024.0 * 1024.0)) << " MiB)\n";

    auto pct = [&](double x) {
        return (max_total > 0.0) ? (100.0 * x / max_total) : 0.0;
    };
    auto line = [&](const char *name, ProfilePhase ph) {
        cout << "  " << left << setw(22) << name << right << setw(12)
             << mx.value[ph] << " s  (" << setw(5) << setprecision(1)
             << pct(mx.value[ph]) << "%)\n"
             << setprecision(6);
    };

    cout << "  --- timed-zone breakdown ---\n";
    line("C_local alloc+zero", PROF_C_LOCAL_ALLOC);
    line("contract total", PROF_CONTRACT);
    line("  setup alloc", PROF_SETUP_ALLOC);
    line("  init Ibcast post", PROF_INIT_POST);
    line("  A prepack", PROF_A_PREPACK);
    line("  C_work alloc+zero", PROF_C_WORK_ALLOC);
    line("  B_packed alloc", PROF_B_PACKED_ALLOC);
    line("  MPI_Wait exposed", PROF_MPI_WAIT);
    line("  root DDR->HBM", PROF_ROOT_MIRROR);
    line("  early next post", PROF_EARLY_POST);
    line("  B pack wall", PROF_B_PACK);
    line("  MMA parallel wall", PROF_MMA_WALL);
    line("    C load (max-thr)", PROF_C_LOAD);
    line("    MMA+store (max-thr)", PROF_MMA);
    line("    C store (max-thr)", PROF_C_STORE);
    line("  progress drain", PROF_PROGRESS_DRAIN);
    line("  s-tail", PROF_TAIL);
    line("  final C_work copy", PROF_FINAL_C_COPY);
    line("final barrier wait", PROF_FINAL_BARRIER);

    cout << "  --- aggregates ---\n";
    cout << "  timed total max/min/avg: " << max_total << " / " << min_total
         << " / " << (sum_total / size) << " s\n";
    cout << "  setup sum:            " << setup << " s\n";
    cout << "  panel-loop sum:       " << panel_loop << " s\n";
    cout << "  tile inner max-thr:   " << inner_tile << " s\n";

    // ----- MPI fine diagnosis -----
    cout << "  --- MPI fine diagnosis ---\n";
    const double total_payload =
        static_cast<double>(mx.panel_bytes) * mx.panel_count;
    cout << "  payload total:        " << (total_payload / 1e9) << " GB  ("
         << mx.panel_count << " panels × "
         << (mx.panel_bytes / (1024.0 * 1024.0)) << " MiB)\n";

    // Per-rank table
    cout << "  per-rank (wait / mma / pack / contract / timed):\n";
    double wait_min = all_wait[0], wait_max = all_wait[0], wait_sum = 0.0;
    double mma_min = all_mma[0], mma_max = all_mma[0];
    int wait_max_rank = 0, wait_min_rank = 0;
    for (int r = 0; r < size; ++r) {
        cout << "    rank " << setw(2) << r << ":  "
             << all_wait[static_cast<size_t>(r)] << "  "
             << all_mma[static_cast<size_t>(r)] << "  "
             << all_pack[static_cast<size_t>(r)] << "  "
             << all_contract[static_cast<size_t>(r)] << "  "
             << all_timed[static_cast<size_t>(r)];
        if (r == 0) {
            cout << "  [root]";
        }
        cout << "\n";
        wait_sum += all_wait[static_cast<size_t>(r)];
        if (all_wait[static_cast<size_t>(r)] > wait_max) {
            wait_max = all_wait[static_cast<size_t>(r)];
            wait_max_rank = r;
        }
        if (all_wait[static_cast<size_t>(r)] < wait_min) {
            wait_min = all_wait[static_cast<size_t>(r)];
            wait_min_rank = r;
        }
        mma_min = min(mma_min, all_mma[static_cast<size_t>(r)]);
        mma_max = max(mma_max, all_mma[static_cast<size_t>(r)]);
    }
    const double wait_avg = wait_sum / size;
    const double wait_imbalance =
        (wait_avg > 1e-9) ? (wait_max / wait_avg) : 0.0;
    const double wait_spread = wait_max - wait_min;
    cout << "  wait min/avg/max:     " << wait_min << " / " << wait_avg << " / "
         << wait_max << " s   (min@rank" << wait_min_rank << " max@rank"
         << wait_max_rank << ")\n";
    cout << "  wait imbalance:       max/avg=" << setprecision(3)
         << wait_imbalance << "  spread(max-min)=" << setprecision(6)
         << wait_spread << " s\n";
    cout << "  mma  min/max:         " << mma_min << " / " << mma_max << " s\n";

    // Diagnose imbalance vs bandwidth
    cout << "  imbalance verdict:    ";
    if (wait_spread < 0.05 * max(wait_max, 1e-6) || wait_spread < 0.02) {
        cout << "BALANCED ranks (wait similar) → not 'fast/slow process'; "
                "likely payload/bandwidth or message count\n";
    } else if (wait_imbalance > 1.5) {
        cout << "IMBALANCED (max/avg>1.5) → some ranks wait much more "
                "(slow recv path / NUMA / contention)\n";
    } else {
        cout << "MILD spread → check per-rank table; root often lower wait\n";
    }

    // Lifetime vs exposed wait → overlap quality
    double life_sum_max = 0.0; // max across ranks of sum(lifetime)
    double wait_sum_for_life = 0.0;
    if (np > 0) {
        for (int r = 0; r < size; ++r) {
            double life_sum = 0.0;
            double wsum = 0.0;
            for (int i = 0; i < np; ++i) {
                life_sum +=
                    gather_life[static_cast<size_t>(r * np + i)];
                wsum += gather_wait[static_cast<size_t>(r * np + i)];
            }
            life_sum_max = max(life_sum_max, life_sum);
            wait_sum_for_life = max(wait_sum_for_life, wsum);
        }
    }
    const double overlap_hide =
        (life_sum_max > 1e-9)
            ? max(0.0, 1.0 - wait_sum_for_life / life_sum_max)
            : 0.0;
    const double eff_GBps =
        (life_sum_max > 1e-9) ? (total_payload / 1e9) / life_sum_max : 0.0;
    const double exposed_GBps =
        (wait_sum_for_life > 1e-9) ? (total_payload / 1e9) / wait_sum_for_life
                                   : 0.0;

    cout << "  Ibcast lifetime sum:  " << life_sum_max
         << " s  (post→WaitDone, max-rank; = full message time)\n";
    cout << "  Wait exposed sum:     " << wait_sum_for_life
         << " s  (only the un-hidden part)\n";
    cout << "  overlap hide ratio:   " << setprecision(3) << overlap_hide
         << "  (1=fully hidden by pack/MMA, 0=no overlap)\n"
         << setprecision(6);
    cout << "  eff BW (by lifetime): " << eff_GBps << " GB/s\n";
    cout << "  exposed BW (by wait): " << exposed_GBps
         << " GB/s  (higher ⇒ wait shorter relative to payload)\n";

    cout << "  size-vs-count hint:   ";
    if (mx.panel_bytes >= 100u * 1024u * 1024u && mx.panel_count <= 8) {
        cout << "FEW LARGE panels (" << (mx.panel_bytes / (1024.0 * 1024.0))
             << " MiB × " << mx.panel_count
             << ") → bottleneck likely BANDWIDTH / single-message time\n";
    } else if (mx.panel_count >= 12 &&
               mx.panel_bytes < 200u * 1024u * 1024u) {
        cout << "MANY panels (" << mx.panel_count << " × "
             << (mx.panel_bytes / (1024.0 * 1024.0))
             << " MiB) → bottleneck likely MESSAGE COUNT / pipeline depth\n";
    } else {
        cout << "mixed (" << mx.panel_count << " × "
             << (mx.panel_bytes / (1024.0 * 1024.0)) << " MiB)\n";
    }

    cout << "  MPI_Test during MMA:  calls_sum=" << sum_calls
         << "  ready_sum=" << sum_ready;
    if (sum_calls > 0) {
        cout << "  ready_rate=" << setprecision(3)
             << (100.0 * static_cast<double>(sum_ready) /
                 static_cast<double>(sum_calls))
             << "%\n"
             << setprecision(6);
    } else {
        cout << "\n";
    }

    // Per-panel table (max wait / max lifetime across ranks)
    if (np > 0) {
        cout << "  per-panel (max across ranks): idx  wait  lifetime  "
                "pack@r0  mma@r0\n";
        for (int i = 0; i < np; ++i) {
            double wmax = gather_wait[static_cast<size_t>(i)];
            double lmax = gather_life[static_cast<size_t>(i)];
            for (int r = 1; r < size; ++r) {
                wmax = max(wmax,
                           gather_wait[static_cast<size_t>(r * np + i)]);
                lmax = max(lmax,
                           gather_life[static_cast<size_t>(r * np + i)]);
            }
            cout << "    p[" << setw(2) << i << "]  " << wmax << "  " << lmax
                 << "  " << local.pack_panel[i] << "  " << local.mma_panel[i]
                 << "\n";
        }
    }

    cout << "===== end " << case_name << " profile =====\n\n";
    cout.flags(of);
    cout.precision(op);
}
#else
struct ProfileStats {};
inline void print_profile(const char *, const ProfileStats &, double, MPI_Comm) {}
inline void prof_mark_post(ProfileStats *, int) {}
inline void prof_mark_wait(ProfileStats *, int, double) {}
inline void prof_mark_pack_mma(ProfileStats *, int, double, double) {}
inline void prof_mark_ready(ProfileStats *, int) {}
inline void prof_mark_test(ProfileStats *, int, bool) {}
#endif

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

// 生成随机张量数据（确定性种子）——与 v1 一致，计时区外不得改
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

namespace {

constexpr int MMA_M = 32;
constexpr int MMA_N = 16;
constexpr int MMA_K_MAIN = 128; // r=5000 时 L1 更友好；尾块 kc=8
constexpr int QB_GROUP = 4;
constexpr int MMA_PROGRESS_TILES = 64;
constexpr size_t THREAD_TILE_ELEMS =
    static_cast<size_t>(QB_GROUP) * SB_CHUNK * MMA_M * MMA_N;
static_assert(THREAD_TILE_ELEMS % 8u == 0);

inline void progress_panel_requests(MPI_Request *requests,
                                    const int *panels_in_slot, int depth,
                                    ProfileStats *prof)
{
    // Only the MPI-initializing thread calls this helper. Calling MPI from a
    // KUPL executor would violate the MPI_THREAD_FUNNELED contract.
    for (int slot = 0; slot < depth; ++slot) {
        if (requests[slot] == MPI_REQUEST_NULL) {
            continue;
        }
        int ready = 0;
        MPI_Test(&requests[slot], &ready, MPI_STATUS_IGNORE);
        prof_mark_test(prof, panels_in_slot[slot], ready != 0);
    }
}

// F64 32x16：A 列主 Stride<1,32>，B/C 行主 Stride<16,1>
// K=128/8 用 x1 + atom_shape.k；若改 MMA_K_MAIN=512 可换 KP36_32x16x512_F64F64F64
template <int KC>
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

    auto tiled_mma =
        make_tiled_mma(Ops<KP36_32x16x1_F64F64F64>{},
                       make_shape(Int<1>{}, Int<1>{}, Int<KC>{}));
    auto tile_store =
        make_tiled_store(Ops<KP36_32x16_F64_STORE>{},
                         make_shape(Int<1>{}, Int<1>{}));

    mma(tiled_mma, tensor_c, tensor_a, tensor_b, tensor_c);
    store(tile_store, tensor_c);
}

inline void mma_32x16_runtime_k_accum(double *c_tile, const double *a_tile,
                                      const double *b_tile, int kc)
{
    if (kc == 128) {
        mma_32x16_k_accum<128>(c_tile, a_tile, b_tile);
    } else if (kc == 8) {
        mma_32x16_k_accum<8>(c_tile, a_tile, b_tile);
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

// A[q][r] -> a_tile[kc][32] 列主序，q 越界补零（仅写 kc；块缓冲已整体清零）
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

// Case1 B[s][r] -> b_tile[kc][16]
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

// Case2 B[r][s] -> b_tile[kc][16]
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

void prepack_a_padded(const double *A_local, double *A_packed,
                      int p, int q, int r, int q_mma)
{
    const int num_q_blocks = q_mma / MMA_M;
    const int num_k_blocks = (r + MMA_K_MAIN - 1) / MMA_K_MAIN;
    const int64_t njob =
        static_cast<int64_t>(p) * num_k_blocks * num_q_blocks;

    kupl_for_1d(0, njob, [&](int64_t job, int, int) {
        const int qb_idx = static_cast<int>(job % num_q_blocks);
        int64_t tt = job / num_q_blocks;
        const int kb_idx = static_cast<int>(tt % num_k_blocks);
        const int pi = static_cast<int>(tt / num_k_blocks);
        const int kb = kb_idx * MMA_K_MAIN;
        const int qb = qb_idx * MMA_M;
        const int kc = min(MMA_K_MAIN, r - kb);
        const double *A_p = A_local + static_cast<size_t>(pi) * q * r;
        double *dst = A_packed +
            packed_a_offset(pi, kb_idx, qb_idx, num_k_blocks, num_q_blocks);
        pack_a_qr_colmajor_padded(A_p, dst, q, r, qb, kb, kc);
    });
}

} // namespace

// ============================================================================
// Case1: A[p][q][r] x B[p][s][r] -> C[q][s]
//   Ibcast depth pipeline; early post; SB_CHUNK; C in-place; no root mirror / no drain
// ============================================================================
void tensor_contract_1(vector<double>& A_local, vector<double>& B_rank0,
                       vector<double>& C_local, MPI_Comm comm,
                       int p, int q, int r, int s,
                       ProfileStats *prof = nullptr)
{
#if TC_PROFILE
    const double t_contract0 = prof_now();
#else
    (void)prof;
#endif
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = p;
    const size_t panel_size = static_cast<size_t>(s) * r;
    const int depth = min(PREFETCH_DEPTH, max(panel_count, 1));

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

#if TC_PROFILE
    double t0 = prof_now();
#endif
    HotBuf B_recv_owner[PREFETCH_DEPTH];
    double *B_recv[PREFETCH_DEPTH] = {};
    if (rank != 0) {
        for (int d = 0; d < depth; ++d) {
            B_recv_owner[d].alloc(panel_size);
            B_recv[d] = B_recv_owner[d].data();
        }
    }

    MPI_Request panel_req[PREFETCH_DEPTH];
    int panel_in_slot[PREFETCH_DEPTH];
    for (int d = 0; d < PREFETCH_DEPTH; ++d) {
        panel_req[d] = MPI_REQUEST_NULL;
        panel_in_slot[d] = -1;
    }
#if TC_PROFILE
    prof_add(prof, PROF_SETUP_ALLOC, prof_now() - t0);
#endif

    auto ibcast_buf = [&](int panel, int slot) -> double * {
        if (rank == 0) {
            return B_rank0.data() + static_cast<size_t>(panel) * panel_size;
        }
        return B_recv[slot];
    };
    auto post_panel = [&](int panel, int slot) {
        panel_in_slot[slot] = panel;
        MPI_Ibcast(ibcast_buf(panel, slot),
                   static_cast<int>(panel_size), MPI_DOUBLE, 0, comm,
                   &panel_req[slot]);
#if TC_PROFILE
        prof_mark_post(prof, panel);
#endif
    };

#if TC_PROFILE
    t0 = prof_now();
#endif
    for (int d = 0; d < depth && d < panel_count; ++d) {
        post_panel(d, d);
    }
#if TC_PROFILE
    prof_add(prof, PROF_INIT_POST, prof_now() - t0);
    t0 = prof_now();
#endif

    HotBuf A_packed;
    A_packed.alloc(static_cast<size_t>(p) * num_k_blocks * num_q_blocks *
                   MMA_K_MAIN * MMA_M);
    A_packed.zero();
    prepack_a_padded(A_local.data(), A_packed.data(), p, q, r, q_mma);
#if TC_PROFILE
    prof_add(prof, PROF_A_PREPACK, prof_now() - t0);
    t0 = prof_now();
#endif

    HotBuf B_packed;
    B_packed.alloc(static_cast<size_t>(num_sb) * num_k_blocks * b_block_stride);
#if TC_PROFILE
    prof_add(prof, PROF_B_PACKED_ALLOC, prof_now() - t0);
    if (prof != nullptr) {
        prof->panel_count = panel_count;
        prof->num_sb = num_sb;
        prof->num_qbg = num_qbg;
        prof->num_tiles = num_tiles;
        prof->num_k_blocks = num_k_blocks;
        prof->depth = depth;
        prof->mma_k_main = MMA_K_MAIN;
        prof->case_id = 1;
        prof->hotbuf_kind = static_cast<int>(A_packed.kind);
        prof->panel_bytes = panel_size * sizeof(double);
        prof->local_rank = rank;
    }
#endif

    const int nthr = kupl_nthreads();
    AlignedTileStorage thr_c(static_cast<size_t>(nthr) * THREAD_TILE_ELEMS);
#if TC_PROFILE
    vector<double> thr_cload(static_cast<size_t>(nthr), 0.0);
    vector<double> thr_mma(static_cast<size_t>(nthr), 0.0);
    vector<double> thr_cstore(static_cast<size_t>(nthr), 0.0);
#endif
    const int pack_n = num_sb * num_k_blocks;
    double *C_ptr = C_local.data();

    for (int pi = 0; pi < panel_count; ++pi) {
        const int slot = pi % depth;
#if TC_PROFILE
        t0 = prof_now();
#endif
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
#if TC_PROFILE
        prof_mark_wait(prof, pi, prof_now() - t0);
#endif

        const double *B_p = ibcast_buf(pi, slot);
        const bool first = (pi == 0);

#if TC_PROFILE
        const double t_pack0 = prof_now();
#endif
        kupl_for_1d(0, pack_n, [&](int64_t flat, int, int) {
            const int sb_idx = static_cast<int>(flat / num_k_blocks);
            const int kb_idx = static_cast<int>(flat - sb_idx * num_k_blocks);
            const int kb = kb_idx * MMA_K_MAIN;
            const int kc = min(MMA_K_MAIN, r - kb);
            pack_b_case1_rowmajor(
                B_p,
                B_packed.data() +
                    (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                        b_block_stride,
                r, sb_idx * MMA_N, kb, kc);
        });
#if TC_PROFILE
        const double pack_sec = prof_now() - t_pack0;
#endif

        if (s_mma < s) {
#if TC_PROFILE
            t0 = prof_now();
#endif
            const int64_t ntail =
                static_cast<int64_t>(q) * (s - s_mma);
            kupl_for_1d(0, ntail, [&](int64_t job, int, int) {
                const int si = s_mma + static_cast<int>(job % (s - s_mma));
                const int qi = static_cast<int>(job / (s - s_mma));
                double sum = 0.0;
                const double *a_ptr =
                    A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                const double *b_ptr = B_p + static_cast<size_t>(si) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * b_ptr[ri];
                }
                const size_t cidx = static_cast<size_t>(qi) * s + si;
                if (first) {
                    C_ptr[cidx] = sum;
                } else {
                    C_ptr[cidx] += sum;
                }
            });
#if TC_PROFILE
            prof_add(prof, PROF_TAIL, prof_now() - t0);
#endif
        }

#if TC_PROFILE
        t0 = prof_now();
#endif
        if (pi + depth < panel_count) {
            post_panel(pi + depth, (pi + depth) % depth);
        }
#if TC_PROFILE
        prof_add(prof, PROF_EARLY_POST, prof_now() - t0);
        const double t_mma0 = prof_now();
#endif

        for (int tile_begin = 0; tile_begin < num_tiles;
             tile_begin += MMA_PROGRESS_TILES) {
            const int tile_end = min(tile_begin + MMA_PROGRESS_TILES, num_tiles);
            kupl_for_1d(tile_begin, tile_end, [&](int64_t idx, int tid, int) {
            double *c_tiles =
                thr_c.data() + static_cast<size_t>(tid) * THREAD_TILE_ELEMS;
            const int qbg_idx = static_cast<int>(idx) / num_sb_chunks;
            const int sb_chunk = static_cast<int>(idx) - qbg_idx * num_sb_chunks;
            const int qb_group = qbg_idx * q_group_step;
            const int sb_begin = sb_chunk * SB_CHUNK;
            const int sb_end = min(sb_begin + SB_CHUNK, num_sb);
            const int chunk_len = sb_end - sb_begin;

#if TC_PROFILE
            const double tl0 = prof_now();
#endif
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
                                   C_ptr + static_cast<size_t>(qb + m) * s + sb,
                                   sizeof(double) * MMA_N);
                        }
                        if (valid_m < MMA_M) {
                            memset(ct + valid_m * MMA_N, 0,
                                   sizeof(double) * (MMA_M - valid_m) * MMA_N);
                        }
                    }
                }
            }
#if TC_PROFILE
            thr_cload[static_cast<size_t>(tid)] += prof_now() - tl0;
            const double tm0 = prof_now();
#endif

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
#if TC_PROFILE
            thr_mma[static_cast<size_t>(tid)] += prof_now() - tm0;
            const double ts0 = prof_now();
#endif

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
                        memcpy(C_ptr + static_cast<size_t>(qb + m) * s + sb,
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }
#if TC_PROFILE
            thr_cstore[static_cast<size_t>(tid)] += prof_now() - ts0;
#endif
            });
            progress_panel_requests(panel_req, panel_in_slot, depth, prof);
        }
#if TC_PROFILE
        prof_mark_pack_mma(prof, pi, pack_sec, prof_now() - t_mma0);
#endif
    }

#if TC_PROFILE
    prof_max_into(prof, PROF_C_LOAD, thr_max(thr_cload));
    prof_max_into(prof, PROF_MMA, thr_max(thr_mma));
    prof_max_into(prof, PROF_C_STORE, thr_max(thr_cstore));
    prof_add(prof, PROF_CONTRACT, prof_now() - t_contract0);
#endif
}

// ============================================================================
// Case2: A[p][q][r] x B[t][p][r][s] -> C[q][t][s]
// ============================================================================
void tensor_contract_2(vector<double> &A_local, vector<double> &B_rank0,
                       vector<double> &C_local, MPI_Comm comm,
                       int p, int q, int r, int s, int t,
                       ProfileStats *prof = nullptr)
{
#if TC_PROFILE
    const double t_contract0 = prof_now();
#else
    (void)prof;
#endif
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int panel_count = t * p;
    const size_t panel_size = static_cast<size_t>(r) * s;
    const int depth = min(PREFETCH_DEPTH, max(panel_count, 1));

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

#if TC_PROFILE
    double t0 = prof_now();
#endif
    HotBuf B_recv_owner[PREFETCH_DEPTH];
    double *B_recv[PREFETCH_DEPTH] = {};
    if (rank != 0) {
        for (int d = 0; d < depth; ++d) {
            B_recv_owner[d].alloc(panel_size);
            B_recv[d] = B_recv_owner[d].data();
        }
    }

    MPI_Request panel_req[PREFETCH_DEPTH];
    int panel_in_slot[PREFETCH_DEPTH];
    for (int d = 0; d < PREFETCH_DEPTH; ++d) {
        panel_req[d] = MPI_REQUEST_NULL;
        panel_in_slot[d] = -1;
    }
#if TC_PROFILE
    prof_add(prof, PROF_SETUP_ALLOC, prof_now() - t0);
#endif

    auto ibcast_buf = [&](int panel_seq, int slot) -> double * {
        if (rank == 0) {
            const int physical =
                case2_physical_panel_index(panel_seq, p, t);
            return B_rank0.data() +
                   static_cast<size_t>(physical) * panel_size;
        }
        return B_recv[slot];
    };
    auto post_panel = [&](int panel_seq, int slot) {
        panel_in_slot[slot] = panel_seq;
        MPI_Ibcast(ibcast_buf(panel_seq, slot),
                   static_cast<int>(panel_size), MPI_DOUBLE, 0, comm,
                   &panel_req[slot]);
#if TC_PROFILE
        prof_mark_post(prof, panel_seq);
#endif
    };

#if TC_PROFILE
    t0 = prof_now();
#endif
    for (int d = 0; d < depth && d < panel_count; ++d) {
        post_panel(d, d);
    }
#if TC_PROFILE
    prof_add(prof, PROF_INIT_POST, prof_now() - t0);
    t0 = prof_now();
#endif

    HotBuf A_packed;
    A_packed.alloc(static_cast<size_t>(p) * num_k_blocks * num_q_blocks *
                   MMA_K_MAIN * MMA_M);
    A_packed.zero();
    prepack_a_padded(A_local.data(), A_packed.data(), p, q, r, q_mma);
#if TC_PROFILE
    prof_add(prof, PROF_A_PREPACK, prof_now() - t0);
    t0 = prof_now();
#endif

    HotBuf B_packed;
    B_packed.alloc(static_cast<size_t>(num_sb) * num_k_blocks * b_block_stride);
#if TC_PROFILE
    prof_add(prof, PROF_B_PACKED_ALLOC, prof_now() - t0);
    if (prof != nullptr) {
        prof->panel_count = panel_count;
        prof->num_sb = num_sb;
        prof->num_qbg = num_qbg;
        prof->num_tiles = num_tiles;
        prof->num_k_blocks = num_k_blocks;
        prof->depth = depth;
        prof->mma_k_main = MMA_K_MAIN;
        prof->case_id = 2;
        prof->hotbuf_kind = static_cast<int>(A_packed.kind);
        prof->panel_bytes = panel_size * sizeof(double);
        prof->local_rank = rank;
    }
#endif

    const int nthr = kupl_nthreads();
    AlignedTileStorage thr_c(static_cast<size_t>(nthr) * THREAD_TILE_ELEMS);
#if TC_PROFILE
    vector<double> thr_cload(static_cast<size_t>(nthr), 0.0);
    vector<double> thr_mma(static_cast<size_t>(nthr), 0.0);
    vector<double> thr_cstore(static_cast<size_t>(nthr), 0.0);
#endif
    const int pack_n = num_sb * num_k_blocks;
    double *C_ptr = C_local.data();

    for (int panel_seq = 0; panel_seq < panel_count; ++panel_seq) {
        const int slot = panel_seq % depth;
#if TC_PROFILE
        t0 = prof_now();
#endif
        MPI_Wait(&panel_req[slot], MPI_STATUS_IGNORE);
#if TC_PROFILE
        prof_mark_wait(prof, panel_seq, prof_now() - t0);
#endif

        const double *B_tp = ibcast_buf(panel_seq, slot);
        int ti = 0;
        int pi = 0;
        case2_panel_indices(panel_seq, p, t, ti, pi);
        const bool first = (pi == 0);

#if TC_PROFILE
        const double t_pack0 = prof_now();
#endif
        kupl_for_1d(0, pack_n, [&](int64_t flat, int, int) {
            const int sb_idx = static_cast<int>(flat / num_k_blocks);
            const int kb_idx = static_cast<int>(flat - sb_idx * num_k_blocks);
            const int kb = kb_idx * MMA_K_MAIN;
            const int kc = min(MMA_K_MAIN, r - kb);
            pack_b_case2_rowmajor(
                B_tp,
                B_packed.data() +
                    (static_cast<size_t>(kb_idx) * num_sb + sb_idx) *
                        b_block_stride,
                s, sb_idx * MMA_N, kb, kc);
        });
#if TC_PROFILE
        const double pack_sec = prof_now() - t_pack0;
#endif

        if (s_mma < s) {
#if TC_PROFILE
            t0 = prof_now();
#endif
            const int64_t ntail =
                static_cast<int64_t>(q) * (s - s_mma);
            kupl_for_1d(0, ntail, [&](int64_t job, int, int) {
                const int si = s_mma + static_cast<int>(job % (s - s_mma));
                const int qi = static_cast<int>(job / (s - s_mma));
                double sum = 0.0;
                const double *a_ptr =
                    A_local.data() + (static_cast<size_t>(pi) * q + qi) * r;
                for (int ri = 0; ri < r; ++ri) {
                    sum += a_ptr[ri] * B_tp[static_cast<size_t>(ri) * s + si];
                }
                const size_t cidx =
                    (static_cast<size_t>(qi) * t + ti) * s + si;
                if (first) {
                    C_ptr[cidx] = sum;
                } else {
                    C_ptr[cidx] += sum;
                }
            });
#if TC_PROFILE
            prof_add(prof, PROF_TAIL, prof_now() - t0);
#endif
        }

#if TC_PROFILE
        t0 = prof_now();
#endif
        if (panel_seq + depth < panel_count) {
            post_panel(panel_seq + depth, (panel_seq + depth) % depth);
        }
#if TC_PROFILE
        prof_add(prof, PROF_EARLY_POST, prof_now() - t0);
        const double t_mma0 = prof_now();
#endif

        for (int tile_begin = 0; tile_begin < num_tiles;
             tile_begin += MMA_PROGRESS_TILES) {
            const int tile_end = min(tile_begin + MMA_PROGRESS_TILES, num_tiles);
            kupl_for_1d(tile_begin, tile_end, [&](int64_t idx, int tid, int) {
            double *c_tiles =
                thr_c.data() + static_cast<size_t>(tid) * THREAD_TILE_ELEMS;
            const int qbg_idx = static_cast<int>(idx) / num_sb_chunks;
            const int sb_chunk = static_cast<int>(idx) - qbg_idx * num_sb_chunks;
            const int qb_group = qbg_idx * q_group_step;
            const int sb_begin = sb_chunk * SB_CHUNK;
            const int sb_end = min(sb_begin + SB_CHUNK, num_sb);
            const int chunk_len = sb_end - sb_begin;

#if TC_PROFILE
            const double tl0 = prof_now();
#endif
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
                                   C_ptr + ((static_cast<size_t>(qb + m) * t + ti) *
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
#if TC_PROFILE
            thr_cload[static_cast<size_t>(tid)] += prof_now() - tl0;
            const double tm0 = prof_now();
#endif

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
#if TC_PROFILE
            thr_mma[static_cast<size_t>(tid)] += prof_now() - tm0;
            const double ts0 = prof_now();
#endif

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
                        memcpy(C_ptr +
                                   ((static_cast<size_t>(qb + m) * t + ti) * s +
                                    sb),
                               ct + m * MMA_N, sizeof(double) * MMA_N);
                    }
                }
            }
#if TC_PROFILE
            thr_cstore[static_cast<size_t>(tid)] += prof_now() - ts0;
#endif
            });
            progress_panel_requests(panel_req, panel_in_slot, depth, prof);
        }
#if TC_PROFILE
        prof_mark_pack_mma(prof, panel_seq, pack_sec, prof_now() - t_mma0);
#endif
    }

#if TC_PROFILE
    prof_max_into(prof, PROF_C_LOAD, thr_max(thr_cload));
    prof_max_into(prof, PROF_MMA, thr_max(thr_mma));
    prof_max_into(prof, PROF_C_STORE, thr_max(thr_cstore));
    prof_add(prof, PROF_CONTRACT, prof_now() - t_contract0);
#endif
}

// ====================
// Test Case 1: (p,q,r) x (p,s,r) -> (q,s)
// ====================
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

    // 计时区开始
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

#if TC_PROFILE
    ProfileStats prof;
    double t_phase = prof_now();
#endif
    size_t c_local_size = static_cast<size_t>(q_per_proc) * s;
    vector<double> C_local(c_local_size, 0.0);
#if TC_PROFILE
    prof_add(&prof, PROF_C_LOCAL_ALLOC, prof_now() - t_phase);
    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s,
                      &prof);
    t_phase = prof_now();
#else
    tensor_contract_1(A_local, B_full, C_local, comm, p, q_per_proc, r, s);
#endif

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    // 计时区结束
#if TC_PROFILE
    prof_add(&prof, PROF_FINAL_BARRIER, end_time - t_phase);
    print_profile("Case1", prof, end_time - start_time, comm);
#endif

    if (rank == 0) {
        long long total_flops = 2LL * q * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s\tGFlops: " << gflops << endl;
    }

    vector<double> B_local;
    size_t b_local_size = static_cast<size_t>(p) * s * r;
    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }
    MPI_Bcast(B_local.data(), static_cast<int>(b_local_size), MPI_DOUBLE, 0, comm);

    vector<double> C_ref(c_local_size, 0.0);
    for (int pi = 0; pi < p; ++pi) {
        #pragma omp parallel for collapse(2)
        for (int qi = 0; qi < q_per_proc; ++qi) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int ri = 0; ri < r; ++ri) {
                    sum += A_local[static_cast<size_t>(pi) * q_per_proc * r +
                                   static_cast<size_t>(qi) * r + ri] *
                           B_local[static_cast<size_t>(pi) * s * r +
                                   static_cast<size_t>(si) * r + ri];
                }
                C_ref[static_cast<size_t>(qi) * s + si] += sum;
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

// ====================
// Test Case 2: (p,q,r) x (t,p,r,s) -> (q,t,s)
// ====================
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

    // 计时区开始
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

#if TC_PROFILE
    ProfileStats prof;
    double t_phase = prof_now();
#endif
    size_t c_local_size = static_cast<size_t>(q_per_proc) * t * s;
    vector<double> C_local(c_local_size, 0.0);
#if TC_PROFILE
    prof_add(&prof, PROF_C_LOCAL_ALLOC, prof_now() - t_phase);
    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t,
                      &prof);
    t_phase = prof_now();
#else
    tensor_contract_2(A_local, B_full, C_local, comm, p, q_per_proc, r, s, t);
#endif

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    // 计时区结束
#if TC_PROFILE
    prof_add(&prof, PROF_FINAL_BARRIER, end_time - t_phase);
    print_profile("Case2", prof, end_time - start_time, comm);
#endif

    if (rank == 0) {
        long long total_flops = 2LL * q * t * s * p * r;
        double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time)
             << " s \tGFlops: " << gflops << endl;
    }

    vector<double> B_local;
    size_t b_local_size = static_cast<size_t>(t) * p * s * r;
    if (rank == 0) {
        B_local = B_full;
    } else {
        B_local.resize(b_local_size);
    }
    MPI_Bcast(B_local.data(), static_cast<int>(b_local_size), MPI_DOUBLE, 0, comm);

    vector<double> C_ref(c_local_size, 0.0);
    #pragma omp parallel for
    for (int qi = 0; qi < q_per_proc; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                double sum = 0.0;
                for (int pi = 0; pi < p; ++pi) {
                    for (int ri = 0; ri < r; ++ri) {
                        sum += A_local[static_cast<size_t>(pi) * q_per_proc * r +
                                       static_cast<size_t>(qi) * r + ri] *
                               B_local[static_cast<size_t>(ti) * p * r * s +
                                       static_cast<size_t>(pi) * r * s +
                                       static_cast<size_t>(ri) * s + si];
                    }
                }
                C_ref[static_cast<size_t>(qi) * t * s +
                      static_cast<size_t>(ti) * s + si] = sum;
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

#if TC_PROFILE
    if (rank == 0) {
        cout << "TC_PROFILE=1: fine-grained timers ON "
                "(MMA max-thr slightly inflated by MPI_Wtime)\n";
    }
#endif

    testcase1(MPI_COMM_WORLD);
    testcase2(MPI_COMM_WORLD);

    MPI_Finalize();
    return 0;
}
