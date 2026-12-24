// Final FP64 implementation: v56 optimized kernels + original timed driver.

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <new>
#include <fstream>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef USE_HBM
#include <sched.h>
#include <cstdio>
#include <new>
#include <cerrno>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef HBM_OFFSET
#define HBM_OFFSET 16
#endif
#endif

#ifdef USE_KUPL_MMA
#ifndef KUPL_MMA_HEADER
#define KUPL_MMA_HEADER "kupl_mma.h"
#endif
#include KUPL_MMA_HEADER
#include "kupl.h"
using namespace kupl::tensor;
#endif

using namespace std;

#include <pthread.h>
#include <atomic>
#include <linux/futex.h>
#include <climits>
#include <cstdlib>
static thread_local int pac_team_tid = 0;
// 36 fixed-affinity threads; owned by each timed optimized contraction.
class PacTeam {
    static constexpr int NT = 36;
    struct Worker {
        PacTeam *team;
        int id;
    } args[NT - 1];
    pthread_t workers[NT - 1];
    cpu_set_t initial_affinity;
    alignas(64) std::atomic<int> epoch{0};
    alignas(64) std::atomic<int> pending{0};
    bool stop = false;
    bool hierarchical = false;
    void (*callback)(void *, size_t, size_t) = nullptr;
    void *context = nullptr;
    size_t count = 0;
    bool dynamic = false;
    alignas(64) std::atomic<size_t> next_task{0};
    int cpus[NT]{};
    static void wait_value(std::atomic<int> &a, int expected) {
        syscall(SYS_futex, reinterpret_cast<int *>(&a), FUTEX_WAIT_PRIVATE, expected, nullptr,
                nullptr, 0);
    }
    static void wake_all(std::atomic<int> &a) {
        syscall(SYS_futex, reinterpret_cast<int *>(&a), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr,
                nullptr, 0);
    }
    void execute(int id) {
        if (dynamic) {
            for (;;) {
                const size_t task = next_task.fetch_add(1, std::memory_order_relaxed);
                if (task >= count)
                    break;
                callback(context, task, task + 1);
            }
            return;
        }
        const size_t base = count / NT, rem = count % NT;
        const size_t first = id * base + std::min(static_cast<size_t>(id), rem);
        const size_t last = first + base + (static_cast<size_t>(id) < rem);
        callback(context, first, last);
    }
    void create_children(int parent) {
        for(int id=parent*2+1;id<=parent*2+2 && id<NT;++id){
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpus[id],&set);
            int error=pthread_attr_setaffinity_np(&attr,sizeof(set),&set);
            if(!error)error=pthread_create(&workers[id-1],&attr,worker_entry,&args[id-1]);
            pthread_attr_destroy(&attr);
            if(error){char msg[160];int n=snprintf(msg,sizeof(msg),"[tree create] id=%d parent=%d error=%d\n",id,parent,error);write(2,msg,n);_exit(192);}
        }
    }
    static void *worker_entry(void *p) {
        auto &arg = *static_cast<Worker *>(p);
        PacTeam &self = *arg.team;
        pac_team_tid = arg.id;
        if(self.hierarchical)self.create_children(arg.id);
        int seen = 0;
        for (;;) {
            int next = self.epoch.load(std::memory_order_acquire);
            while (next == seen) {
                wait_value(self.epoch, seen);
                next = self.epoch.load(std::memory_order_acquire);
            }
            seen = next;
            if (self.stop)
                break;
            self.execute(arg.id);
            if (self.pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
                wake_all(self.pending);
        }
        return nullptr;
    }

  public:
    explicit PacTeam(bool use_tree=false):hierarchical(use_tree) {
        if (sched_getaffinity(0, sizeof(initial_affinity), &initial_affinity) != 0)
            std::abort();
        int nc = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &initial_affinity)) {
                if (nc < NT)
                    cpus[nc] = c;
                ++nc;
            }
        if (nc != NT) {
            fprintf(stderr, "[worker team] requires rank affinity of 36 CPUs, got %d\n", nc);
            MPI_Abort(MPI_COMM_WORLD, 91);
        }
        for(int id=1;id<NT;++id)args[id-1]={this,id};
        if(hierarchical)create_children(0);
        else for(int id=1;id<NT;++id){
            pthread_attr_t attr;pthread_attr_init(&attr);cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpus[id],&set);
            int error=pthread_attr_setaffinity_np(&attr,sizeof(set),&set);
            if(!error)error=pthread_create(&workers[id-1],&attr,worker_entry,&args[id-1]);
            pthread_attr_destroy(&attr);if(error)MPI_Abort(MPI_COMM_WORLD,92);
        }
        cpu_set_t primary;
        CPU_ZERO(&primary);
        CPU_SET(cpus[0], &primary);
        if (sched_setaffinity(0, sizeof(primary), &primary) != 0)
            MPI_Abort(MPI_COMM_WORLD, 93);
    }
    ~PacTeam() {
        stop = true;
        epoch.fetch_add(1, std::memory_order_release);
        wake_all(epoch);
        for (auto thread : workers)
            pthread_join(thread, nullptr);
        sched_setaffinity(0, sizeof(initial_affinity), &initial_affinity);
    }
    template <class F> void run(size_t n, F &&fn, bool steal = false) {
        if (n == 0)
            return;
        context = &fn;
        count = n;
        dynamic = steal;
        next_task.store(0, std::memory_order_relaxed);
        callback = [](void *p, size_t first, size_t last) {
            (*static_cast<typename std::remove_reference<F>::type *>(p))(first, last);
        };
        pending.store(NT - 1, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        wake_all(epoch);
        execute(0);
        int remaining = pending.load(std::memory_order_acquire);
        while (remaining) {
            wait_value(pending, remaining);
            remaining = pending.load(std::memory_order_acquire);
        }
    }
};
// Helpers borrow the current function-owned team; no persistent worker pool.
static thread_local PacTeam *pac_active_team = nullptr;
class PacTeamScope {
    PacTeam *previous;
  public:
    explicit PacTeamScope(PacTeam &team) : previous(pac_active_team) {
        pac_active_team = &team;
    }
    ~PacTeamScope() { pac_active_team = previous; }
    PacTeamScope(const PacTeamScope &) = delete;
    PacTeamScope &operator=(const PacTeamScope &) = delete;
};
static PacTeam &pac_team() {
    if (pac_active_team == nullptr)
        std::abort();
    return *pac_active_team;
}
template <class F> static void pac_parallel(size_t n, F &&fn) {
    if (n)
        pac_team().run(n, std::forward<F>(fn));
}
template <class F> static void pac_dynamic(size_t n, F &&fn) {
    if (n)
        pac_team().run(n, std::forward<F>(fn), true);
}

// Computation workspaces use the HBM node corresponding to each rank.
#ifdef USE_HBM
constexpr int PAC26_MPOL_BIND = 2;
constexpr int PAC26_MAX_NUMA_NODES = 256;

inline bool numa_node_exists(int node) {
    if (node < 0 || node >= PAC26_MAX_NUMA_NODES)
        return false;
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d", node);
    return access(path, F_OK) == 0;
}

inline int numa_node_for_cpu(int cpu) {
    if (cpu < 0)
        return -1;
    char path[160];
    for (int node = 0; node < PAC26_MAX_NUMA_NODES; ++node) {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/node%d", cpu, node);
        if (access(path, F_OK) == 0)
            return node;
    }
    return -1;
}

inline int hbm_node_for_current_cpu() {
    const int cpu = sched_getcpu();
    const int cpu_node = numa_node_for_cpu(cpu);
    if (cpu_node < 0)
        return -1;
    const int candidate = cpu_node + HBM_OFFSET;
    return numa_node_exists(candidate) ? candidate : -1;
}

inline bool bind_mapping_to_node(void *address, size_t bytes, int node) {
#if defined(SYS_mbind)
    constexpr int BITS_PER_WORD = static_cast<int>(8 * sizeof(unsigned long));
    unsigned long mask[(PAC26_MAX_NUMA_NODES + BITS_PER_WORD - 1) / BITS_PER_WORD] = {};
    if (node < 0 || node >= PAC26_MAX_NUMA_NODES)
        return false;
    mask[node / BITS_PER_WORD] |= 1UL << (node % BITS_PER_WORD);
    return syscall(SYS_mbind, address, bytes, PAC26_MPOL_BIND, mask, PAC26_MAX_NUMA_NODES, 0UL) ==
           0;
#else
    (void)address;
    (void)bytes;
    (void)node;
    errno = ENOSYS;
    return false;
#endif
}

template <class T> struct HbmAllocator {
    using value_type = T;
    HbmAllocator() noexcept = default;
    template <class U> HbmAllocator(const HbmAllocator<U> &) noexcept {}
    T *allocate(size_t n) {
        if (n == 0)
            return nullptr;
        const size_t bytes = n * sizeof(T);
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            throw std::bad_alloc();
        const int node = hbm_node_for_current_cpu();
        bool bound = false;
        if (node >= 0)
            bound = bind_mapping_to_node(p, bytes, node);
        else
            errno = ENODEV;
        if (!bound) {
            const int bind_errno = errno;
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[USE_HBM] mbind failed for node %d (errno=%d: %s); "
                             "using default/local NUMA policy. Check HBM_OFFSET/topology.\n",
                             node, bind_errno, std::strerror(bind_errno));
            }
        }
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t n) noexcept {
        if (!p)
            return;
        munmap(p, n * sizeof(T));
    }
};
#endif

class RawDVec {
  public:
    RawDVec() = default;
    RawDVec(const RawDVec &) = delete;
    RawDVec &operator=(const RawDVec &) = delete;
    ~RawDVec() { release(); }

    void resize(size_t n) {
        if (n == size_)
            return;
        release();
        if (n == 0)
            return;
#ifdef USE_HBM
        HbmAllocator<double> allocator;
        ptr_ = allocator.allocate(n);
#else
        ptr_ = static_cast<double *>(::operator new(n * sizeof(double), std::align_val_t(64)));
#endif
        size_ = n;
    }

    size_t size() const noexcept { return size_; }
    double *data() noexcept { return ptr_; }
    const double *data() const noexcept { return ptr_; }

  private:
    void release() noexcept {
        if (ptr_ == nullptr)
            return;
#ifdef USE_HBM
        HbmAllocator<double> allocator;
        allocator.deallocate(ptr_, size_);
#else
        ::operator delete(ptr_, std::align_val_t(64));
#endif
        ptr_ = nullptr;
        size_ = 0;
    }
    double *ptr_ = nullptr;
    size_t size_ = 0;
};

constexpr int MMA_M = 32, MMA_N = 16, MMA_K = 128;
constexpr int TC1_AC_C_U_PANEL = 512, TC1_AC_C_PANEL_DEPTH = 2;
constexpr int TC2_C_U_PANEL = 512, TC2_C_PANEL_DEPTH = 2;

// FP64 SME kernels retained from v56; packed operands and accumulator layouts are unchanged.
extern "C" void pac26_za_slice_pipeline_ntc(double *, const double *, const double *, int);
__asm__(R"SME(
.text
.p2align 4
.arch_extension sme-f64f64
.global pac26_za_slice_pipeline_ntc
.type pac26_za_slice_pipeline_ntc, %function
pac26_za_slice_pipeline_ntc:
stp d8, d9, [sp, #-64]!
stp d10, d11, [sp, #16]
stp d12, d13, [sp, #32]
stp d14, d15, [sp, #48]
smstart
isb
mov w8, #8
whilelt p0.d, wzr, w8
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
1:
ld1d {za0h.d[w12, 0]}, p0/z, [x4]
add x9, x4, #64
ld1d {za4h.d[w12, 0]}, p0/z, [x9]
add x4, x4, #128
ld1d {za1h.d[w12, 0]}, p0/z, [x5]
add x9, x5, #64
ld1d {za5h.d[w12, 0]}, p0/z, [x9]
add x5, x5, #128
ld1d {za2h.d[w12, 0]}, p0/z, [x6]
add x9, x6, #64
ld1d {za6h.d[w12, 0]}, p0/z, [x9]
add x6, x6, #128
ld1d {za3h.d[w12, 0]}, p0/z, [x7]
add x9, x7, #64
ld1d {za7h.d[w12, 0]}, p0/z, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 1b
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
2:
cmp w3, #6
b.lt 5f
prfm pldl1keep, [x1, #1024]
prfm pldl1keep, [x1, #1088]
prfm pldl1keep, [x1, #1152]
prfm pldl1keep, [x1, #1216]
prfm pldl2keep, [x2, #512]
prfm pldl2keep, [x2, #576]
5:
fmopa za0.d, p0/m, p0/m, z0.d, z4.d
ld1d {z16.d}, p0/z, [x1, #4, mul vl]
fmopa za1.d, p0/m, p0/m, z1.d, z4.d
ld1d {z17.d}, p0/z, [x1, #5, mul vl]
fmopa za2.d, p0/m, p0/m, z2.d, z4.d
ld1d {z18.d}, p0/z, [x1, #6, mul vl]
fmopa za3.d, p0/m, p0/m, z3.d, z4.d
ld1d {z19.d}, p0/z, [x1, #7, mul vl]
fmopa za4.d, p0/m, p0/m, z0.d, z5.d
ldnt1d {z20.d}, p0/z, [x2, #2, mul vl]
fmopa za5.d, p0/m, p0/m, z1.d, z5.d
ldnt1d {z21.d}, p0/z, [x2, #3, mul vl]
fmopa za6.d, p0/m, p0/m, z2.d, z5.d
fmopa za7.d, p0/m, p0/m, z3.d, z5.d
add x1, x1, #512
add x2, x2, #256
subs w3, w3, #2
b.eq 4f
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
b 2b
4:
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
3:
st1d {za0h.d[w12, 0]}, p0, [x4]
add x9, x4, #64
st1d {za4h.d[w12, 0]}, p0, [x9]
add x4, x4, #128
st1d {za1h.d[w12, 0]}, p0, [x5]
add x9, x5, #64
st1d {za5h.d[w12, 0]}, p0, [x9]
add x5, x5, #128
st1d {za2h.d[w12, 0]}, p0, [x6]
add x9, x6, #64
st1d {za6h.d[w12, 0]}, p0, [x9]
add x6, x6, #128
st1d {za3h.d[w12, 0]}, p0, [x7]
add x9, x7, #64
st1d {za7h.d[w12, 0]}, p0, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 3b
smstop
ldp d10, d11, [sp, #16]
ldp d12, d13, [sp, #32]
ldp d14, d15, [sp, #48]
ldp d8, d9, [sp], #64
ret
.size pac26_za_slice_pipeline_ntc, .-pac26_za_slice_pipeline_ntc
.arch_extension nosme-f64f64
)SME");

extern "C" void pac48_ntc_group_gpf8(double *, const double *, const double *, int, int, int);
__asm__(R"SME(
.text
.p2align 4
.arch_extension sme-f64f64
.global pac48_ntc_group_gpf8
.type pac48_ntc_group_gpf8, %function
pac48_ntc_group_gpf8:
stp x29, x30, [sp, #-160]!
stp x19, x20, [sp, #16]
stp x21, x22, [sp, #32]
stp x23, x24, [sp, #48]
stp x25, x26, [sp, #64]
stp x27, x28, [sp, #80]
stp d8, d9, [sp, #96]
stp d10, d11, [sp, #112]
stp d12, d13, [sp, #128]
stp d14, d15, [sp, #144]
mov x19, x0
mov x20, x1
mov x21, x2
mov w22, w3
mov w23, w4
mov w24, w5
smstart
isb
mov w8, #8
whilelt p0.d, wzr, w8
mov w8, #8
whilelt p1.d, wzr, w8
index z28.d, #0, #1
lsl z28.d, z28.d, #3
.Lpac48p26_next_n:
mov x25, x19
mov x26, x20
mov w27, w23
.Lpac48p26_next_m:
mov x0, x25
mov x1, x26
mov x2, x21
mov w3, w22
bl .Lpac48p26_ntc_body
add x25, x25, #8, lsl #12
add x26, x26, #8, lsl #12
subs w27, w27, #1
b.ne .Lpac48p26_next_m
add x19, x19, #1, lsl #12
add x21, x21, #4, lsl #12
subs w24, w24, #1
b.ne .Lpac48p26_next_n
smstop
ldp d8, d9, [sp, #96]
ldp d10, d11, [sp, #112]
ldp d12, d13, [sp, #128]
ldp d14, d15, [sp, #144]
ldp x19, x20, [sp, #16]
ldp x21, x22, [sp, #32]
ldp x23, x24, [sp, #48]
ldp x25, x26, [sp, #64]
ldp x27, x28, [sp, #80]
ldp x29, x30, [sp], #160
ret
.Lpac48p26_ntc_body:
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
1:
ld1d {za0h.d[w12, 0]}, p0/z, [x4]
add x9, x4, #64
ld1d {za4h.d[w12, 0]}, p0/z, [x9]
add x4, x4, #128
ld1d {za1h.d[w12, 0]}, p0/z, [x5]
add x9, x5, #64
ld1d {za5h.d[w12, 0]}, p0/z, [x9]
add x5, x5, #128
ld1d {za2h.d[w12, 0]}, p0/z, [x6]
add x9, x6, #64
ld1d {za6h.d[w12, 0]}, p0/z, [x9]
add x6, x6, #128
ld1d {za3h.d[w12, 0]}, p0/z, [x7]
add x9, x7, #64
ld1d {za7h.d[w12, 0]}, p0/z, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 1b
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
2:
cmp w3, #6
b.lt 5f
add x11, x1, #1024
prfd pldl1keep, p1, [x11, z28.d, lsl #3]
prfm pldl2keep, [x2, #512]
prfm pldl2keep, [x2, #576]
5:
fmopa za0.d, p0/m, p0/m, z0.d, z4.d
ld1d {z16.d}, p0/z, [x1, #4, mul vl]
fmopa za1.d, p0/m, p0/m, z1.d, z4.d
ld1d {z17.d}, p0/z, [x1, #5, mul vl]
fmopa za2.d, p0/m, p0/m, z2.d, z4.d
ld1d {z18.d}, p0/z, [x1, #6, mul vl]
fmopa za3.d, p0/m, p0/m, z3.d, z4.d
ld1d {z19.d}, p0/z, [x1, #7, mul vl]
fmopa za4.d, p0/m, p0/m, z0.d, z5.d
ldnt1d {z20.d}, p0/z, [x2, #2, mul vl]
fmopa za5.d, p0/m, p0/m, z1.d, z5.d
ldnt1d {z21.d}, p0/z, [x2, #3, mul vl]
fmopa za6.d, p0/m, p0/m, z2.d, z5.d
fmopa za7.d, p0/m, p0/m, z3.d, z5.d
add x1, x1, #512
add x2, x2, #256
subs w3, w3, #2
b.eq 4f
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
b 2b
4:
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
3:
st1d {za0h.d[w12, 0]}, p0, [x4]
add x9, x4, #64
st1d {za4h.d[w12, 0]}, p0, [x9]
add x4, x4, #128
st1d {za1h.d[w12, 0]}, p0, [x5]
add x9, x5, #64
st1d {za5h.d[w12, 0]}, p0, [x9]
add x5, x5, #128
st1d {za2h.d[w12, 0]}, p0, [x6]
add x9, x6, #64
st1d {za6h.d[w12, 0]}, p0, [x9]
add x6, x6, #128
st1d {za3h.d[w12, 0]}, p0, [x7]
add x9, x7, #64
st1d {za7h.d[w12, 0]}, p0, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 3b
ret
.size pac48_ntc_group_gpf8, .-pac48_ntc_group_gpf8
.arch_extension nosme-f64f64
)SME");

extern "C" void pac19_fb_task(double *, const double *, const double *, int, int, int, long, int);
__asm__(R"SME(
.text
.p2align 4
.arch_extension sme-f64f64
.global pac19_fb_task
.type pac19_fb_task, %function
pac19_fb_task:
stp x29, x30, [sp, #-224]!
stp x19, x20, [sp, #16]
stp x21, x22, [sp, #32]
stp x23, x24, [sp, #48]
stp x25, x26, [sp, #64]
stp x27, x28, [sp, #80]
stp d8, d9, [sp, #96]
stp d10, d11, [sp, #112]
stp d12, d13, [sp, #128]
stp d14, d15, [sp, #144]
mov x19, x0
mov x20, x1
mov x21, x2
mov w22, w3
mov w23, w4
mov w24, w5
mov x28, x6
str x0, [sp, #160]
str x2, [sp, #168]
str w3, [sp, #176]
str w7, [sp, #184]
str w5, [sp, #192]
smstart
isb
mov w8, #8
whilelt p0.d, wzr, w8
mov w8, #8
whilelt p1.d, wzr, w8
index z28.d, #0, #1
lsl z28.d, z28.d, #3
.Lpac19task_next_k:
ldr x19, [sp, #160]
ldr x21, [sp, #168]
ldr w24, [sp, #192]
ldr w9, [sp, #176]
ldr w22, [sp, #184]
mov w10, #128
cmp w9, #1
csel w22, w22, w10, eq
.Lpac19task_next_n:
mov x25, x19
mov x26, x20
mov w27, w23
.Lpac19task_next_m:
mov x0, x25
mov x1, x26
mov x2, x21
mov w3, w22
bl .Lpac19task_ntc_body
add x25, x25, #8, lsl #12
add x26, x26, #8, lsl #12
subs w27, w27, #1
b.ne .Lpac19task_next_m
add x19, x19, #1, lsl #12
add x21, x21, x28
subs w24, w24, #1
b.ne .Lpac19task_next_n
ldr w9, [sp, #176]
subs w9, w9, #1
str w9, [sp, #176]
b.eq .Lpac19task_finish
add x20, x20, x23, lsl #15
ldr x10, [sp, #168]
ldr w11, [sp, #192]
add x10, x10, x11, lsl #14
str x10, [sp, #168]
b .Lpac19task_next_k
.Lpac19task_finish:
smstop
ldp d8, d9, [sp, #96]
ldp d10, d11, [sp, #112]
ldp d12, d13, [sp, #128]
ldp d14, d15, [sp, #144]
ldp x19, x20, [sp, #16]
ldp x21, x22, [sp, #32]
ldp x23, x24, [sp, #48]
ldp x25, x26, [sp, #64]
ldp x27, x28, [sp, #80]
ldp x29, x30, [sp], #224
ret
.Lpac19task_ntc_body:
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
1:
ld1d {za0h.d[w12, 0]}, p0/z, [x4]
add x9, x4, #64
ld1d {za4h.d[w12, 0]}, p0/z, [x9]
add x4, x4, #128
ld1d {za1h.d[w12, 0]}, p0/z, [x5]
add x9, x5, #64
ld1d {za5h.d[w12, 0]}, p0/z, [x9]
add x5, x5, #128
ld1d {za2h.d[w12, 0]}, p0/z, [x6]
add x9, x6, #64
ld1d {za6h.d[w12, 0]}, p0/z, [x9]
add x6, x6, #128
ld1d {za3h.d[w12, 0]}, p0/z, [x7]
add x9, x7, #64
ld1d {za7h.d[w12, 0]}, p0/z, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 1b
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
ld1d {z4.d}, p0/z, [x2, #0, mul vl]
ld1d {z5.d}, p0/z, [x2, #1, mul vl]
2:
cmp w3, #6
b.lt 5f
add x11, x1, #1024
prfd pldl1keep, p1, [x11, z28.d, lsl #3]
prfm pldl2keep, [x2, #512]
prfm pldl2keep, [x2, #576]
5:
fmopa za0.d, p0/m, p0/m, z0.d, z4.d
ld1d {z16.d}, p0/z, [x1, #4, mul vl]
fmopa za1.d, p0/m, p0/m, z1.d, z4.d
ld1d {z17.d}, p0/z, [x1, #5, mul vl]
fmopa za2.d, p0/m, p0/m, z2.d, z4.d
ld1d {z18.d}, p0/z, [x1, #6, mul vl]
fmopa za3.d, p0/m, p0/m, z3.d, z4.d
ld1d {z19.d}, p0/z, [x1, #7, mul vl]
fmopa za4.d, p0/m, p0/m, z0.d, z5.d
ld1d {z20.d}, p0/z, [x2, #2, mul vl]
fmopa za5.d, p0/m, p0/m, z1.d, z5.d
ld1d {z21.d}, p0/z, [x2, #3, mul vl]
fmopa za6.d, p0/m, p0/m, z2.d, z5.d
fmopa za7.d, p0/m, p0/m, z3.d, z5.d
add x1, x1, #512
add x2, x2, #256
subs w3, w3, #2
b.eq 4f
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
ld1d {z4.d}, p0/z, [x2, #0, mul vl]
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
ld1d {z5.d}, p0/z, [x2, #1, mul vl]
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
b 2b
4:
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
3:
st1d {za0h.d[w12, 0]}, p0, [x4]
add x9, x4, #64
st1d {za4h.d[w12, 0]}, p0, [x9]
add x4, x4, #128
st1d {za1h.d[w12, 0]}, p0, [x5]
add x9, x5, #64
st1d {za5h.d[w12, 0]}, p0, [x9]
add x5, x5, #128
st1d {za2h.d[w12, 0]}, p0, [x6]
add x9, x6, #64
st1d {za6h.d[w12, 0]}, p0, [x9]
add x6, x6, #128
st1d {za3h.d[w12, 0]}, p0, [x7]
add x9, x7, #64
st1d {za7h.d[w12, 0]}, p0, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 3b
ret
.size pac19_fb_task, .-pac19_fb_task
.arch_extension nosme-f64f64
)SME");

extern "C" void pac48_ntc_group_stride(double *, const double *, const double *, int, int, int,
                                       long);
__asm__(R"SME(
.text
.p2align 4
.arch_extension sme-f64f64
.global pac48_ntc_group_stride
.type pac48_ntc_group_stride, %function
pac48_ntc_group_stride:
stp x29, x30, [sp, #-160]!
stp x19, x20, [sp, #16]
stp x21, x22, [sp, #32]
stp x23, x24, [sp, #48]
stp x25, x26, [sp, #64]
stp x27, x28, [sp, #80]
stp d8, d9, [sp, #96]
stp d10, d11, [sp, #112]
stp d12, d13, [sp, #128]
stp d14, d15, [sp, #144]
mov x19, x0
mov x20, x1
mov x21, x2
mov w22, w3
mov w23, w4
mov w24, w5
mov x28, x6
smstart
isb
mov w8, #8
whilelt p0.d, wzr, w8
.Lpac48s_next_n:
mov x25, x19
mov x26, x20
mov w27, w23
.Lpac48s_next_m:
mov x0, x25
mov x1, x26
mov x2, x21
mov w3, w22
bl .Lpac48s_ntc_body
add x25, x25, #8, lsl #12
add x26, x26, #8, lsl #12
subs w27, w27, #1
b.ne .Lpac48s_next_m
add x19, x19, #1, lsl #12
add x21, x21, x28
subs w24, w24, #1
b.ne .Lpac48s_next_n
smstop
ldp d8, d9, [sp, #96]
ldp d10, d11, [sp, #112]
ldp d12, d13, [sp, #128]
ldp d14, d15, [sp, #144]
ldp x19, x20, [sp, #16]
ldp x21, x22, [sp, #32]
ldp x23, x24, [sp, #48]
ldp x25, x26, [sp, #64]
ldp x27, x28, [sp, #80]
ldp x29, x30, [sp], #160
ret
.Lpac48s_ntc_body:
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
1:
ld1d {za0h.d[w12, 0]}, p0/z, [x4]
add x9, x4, #64
ld1d {za4h.d[w12, 0]}, p0/z, [x9]
add x4, x4, #128
ld1d {za1h.d[w12, 0]}, p0/z, [x5]
add x9, x5, #64
ld1d {za5h.d[w12, 0]}, p0/z, [x9]
add x5, x5, #128
ld1d {za2h.d[w12, 0]}, p0/z, [x6]
add x9, x6, #64
ld1d {za6h.d[w12, 0]}, p0/z, [x9]
add x6, x6, #128
ld1d {za3h.d[w12, 0]}, p0/z, [x7]
add x9, x7, #64
ld1d {za7h.d[w12, 0]}, p0/z, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 1b
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
2:
cmp w3, #6
b.lt 5f
prfm pldl1keep, [x1, #1024]
prfm pldl1keep, [x1, #1088]
prfm pldl1keep, [x1, #1152]
prfm pldl1keep, [x1, #1216]
prfm pldl2keep, [x2, #512]
prfm pldl2keep, [x2, #576]
5:
fmopa za0.d, p0/m, p0/m, z0.d, z4.d
ld1d {z16.d}, p0/z, [x1, #4, mul vl]
fmopa za1.d, p0/m, p0/m, z1.d, z4.d
ld1d {z17.d}, p0/z, [x1, #5, mul vl]
fmopa za2.d, p0/m, p0/m, z2.d, z4.d
ld1d {z18.d}, p0/z, [x1, #6, mul vl]
fmopa za3.d, p0/m, p0/m, z3.d, z4.d
ld1d {z19.d}, p0/z, [x1, #7, mul vl]
fmopa za4.d, p0/m, p0/m, z0.d, z5.d
ldnt1d {z20.d}, p0/z, [x2, #2, mul vl]
fmopa za5.d, p0/m, p0/m, z1.d, z5.d
ldnt1d {z21.d}, p0/z, [x2, #3, mul vl]
fmopa za6.d, p0/m, p0/m, z2.d, z5.d
fmopa za7.d, p0/m, p0/m, z3.d, z5.d
add x1, x1, #512
add x2, x2, #256
subs w3, w3, #2
b.eq 4f
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
ld1d {z0.d}, p0/z, [x1, #0, mul vl]
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
ld1d {z1.d}, p0/z, [x1, #1, mul vl]
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
ld1d {z2.d}, p0/z, [x1, #2, mul vl]
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
ld1d {z3.d}, p0/z, [x1, #3, mul vl]
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
ldnt1d {z4.d}, p0/z, [x2, #0, mul vl]
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
ldnt1d {z5.d}, p0/z, [x2, #1, mul vl]
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
b 2b
4:
fmopa za0.d, p0/m, p0/m, z16.d, z20.d
fmopa za1.d, p0/m, p0/m, z17.d, z20.d
fmopa za2.d, p0/m, p0/m, z18.d, z20.d
fmopa za3.d, p0/m, p0/m, z19.d, z20.d
fmopa za4.d, p0/m, p0/m, z16.d, z21.d
fmopa za5.d, p0/m, p0/m, z17.d, z21.d
fmopa za6.d, p0/m, p0/m, z18.d, z21.d
fmopa za7.d, p0/m, p0/m, z19.d, z21.d
mov x4, x0
add x5, x0, #1024
add x6, x0, #2048
add x7, x0, #3072
mov w12, #0
3:
st1d {za0h.d[w12, 0]}, p0, [x4]
add x9, x4, #64
st1d {za4h.d[w12, 0]}, p0, [x9]
add x4, x4, #128
st1d {za1h.d[w12, 0]}, p0, [x5]
add x9, x5, #64
st1d {za5h.d[w12, 0]}, p0, [x9]
add x5, x5, #128
st1d {za2h.d[w12, 0]}, p0, [x6]
add x9, x6, #64
st1d {za6h.d[w12, 0]}, p0, [x9]
add x6, x6, #128
st1d {za3h.d[w12, 0]}, p0, [x7]
add x9, x7, #64
st1d {za7h.d[w12, 0]}, p0, [x9]
add x7, x7, #128
add w12, w12, #1
cmp w12, #8
b.ne 3b
ret
.size pac48_ntc_group_stride, .-pac48_ntc_group_stride
.arch_extension nosme-f64f64
)SME");

template <int KC> inline void mma_32x16_accumulate(double *c, const double *a, const double *b) {
#ifdef USE_KUPL_MMA
    auto shape_a = make_shape(Int<MMA_M>{}, Int<KC>{});
    auto shape_b = make_shape(Int<KC>{}, Int<MMA_N>{});
    auto shape_c = make_shape(Int<MMA_M>{}, Int<MMA_N>{});
    auto tensor_a = make_tensor(const_cast<double *>(a),
                                make_layout(shape_a, make_stride(Int<1>{}, Int<MMA_M>{})));
    auto tensor_b = make_tensor(const_cast<double *>(b),
                                make_layout(shape_b, make_stride(Int<MMA_N>{}, Int<1>{})));
    auto tensor_c = make_tensor(c, make_layout(shape_c, make_stride(Int<MMA_N>{}, Int<1>{})));
    auto tile_store = make_tiled_store(Ops<KP36_32x16_F64_STORE>{}, make_shape(Int<1>{}, Int<1>{}));
    auto tiled_mma =
        make_tiled_mma(Ops<KP36_32x16x1_F64F64F64>{}, make_shape(Int<1>{}, Int<1>{}, Int<KC>{}));
    mma(tiled_mma, tensor_c, tensor_a, tensor_b, tensor_c);
    store(tile_store, tensor_c);
#else
    for (int k = 0; k < KC; ++k) {
        const double *arow = a + static_cast<size_t>(k) * MMA_M;
        const double *brow = b + static_cast<size_t>(k) * MMA_N;
        for (int m = 0; m < MMA_M; ++m)
            for (int n = 0; n < MMA_N; ++n)
                c[m * MMA_N + n] += arow[m] * brow[n];
    }
#endif
}

__attribute__((noinline)) static void mma_32x16_accumulate_k_tail(double *c, const double *a,
                                                                  const double *b, int kc) {
    alignas(64) double a_padded[MMA_K * MMA_M];
    alignas(64) double b_padded[MMA_K * MMA_N];
    std::memcpy(a_padded, a, static_cast<size_t>(kc) * MMA_M * sizeof(double));
    std::memcpy(b_padded, b, static_cast<size_t>(kc) * MMA_N * sizeof(double));
    std::fill(a_padded + kc * MMA_M, a_padded + MMA_K * MMA_M, 0.0);
    std::fill(b_padded + kc * MMA_N, b_padded + MMA_K * MMA_N, 0.0);
    mma_32x16_accumulate<MMA_K>(c, a_padded, b_padded);
}

inline void mma_32x16_accumulate_runtime(double *c, const double *a, const double *b, int kc) {
    if (kc == MMA_K) {
        mma_32x16_accumulate<MMA_K>(c, a, b);
        return;
    }
#ifdef USE_KUPL_MMA
    if (kc > 0 && kc < MMA_K) {
        mma_32x16_accumulate_k_tail(c, a, b, kc);
        return;
    }
#endif
    for (int k = 0; k < kc; ++k) {
        const double *arow = a + static_cast<size_t>(k) * MMA_M;
        const double *brow = b + static_cast<size_t>(k) * MMA_N;
        for (int m = 0; m < MMA_M; ++m)
            for (int n = 0; n < MMA_N; ++n)
                c[m * MMA_N + n] += arow[m] * brow[n];
    }
}

inline size_t second_lhs_tile_offset(int ib_idx, int kb_idx, int num_k_blocks) {
    return (static_cast<size_t>(ib_idx) * num_k_blocks + kb_idx) * MMA_K * MMA_M;
}

inline size_t fused_second_lhs_packed_size(int M, int K) {
    const int num_m_blocks = (M + MMA_M - 1) / MMA_M;
    const int num_k_blocks = (K + MMA_K - 1) / MMA_K;
    return static_cast<size_t>(num_m_blocks) * num_k_blocks * MMA_K * MMA_M;
}

inline size_t fused_second_lhs_element_offset(int row, int k, int num_k_blocks) {
    const int ib_idx = row / MMA_M;
    const int m = row % MMA_M;
    const int kb_idx = k / MMA_K;
    const int kk = k % MMA_K;
    return second_lhs_tile_offset(ib_idx, kb_idx, num_k_blocks) + static_cast<size_t>(kk) * MMA_M +
           m;
}

inline size_t grouped_f_element_offset(int row, int k, int num_m_blocks, int num_k_blocks) {
    const int row_tile = row / MMA_M;
    const int group_begin = row_tile / 4 * 4;
    const int group_width = std::min(4, num_m_blocks - group_begin);
    return (static_cast<size_t>(group_begin) * num_k_blocks + (k / MMA_K) * group_width +
            row_tile % 4) *
               MMA_K * MMA_M +
           static_cast<size_t>(k % MMA_K) * MMA_M + row % MMA_M;
}

inline size_t tc1_first_lhs_packed_size(int M, int K) {
    const int num_m_blocks = (M + MMA_M - 1) / MMA_M;
    const int num_k_blocks = (K + MMA_K - 1) / MMA_K;
    return static_cast<size_t>(num_m_blocks) * num_k_blocks * MMA_K * MMA_M;
}

template <bool CASE2, bool GROUPED_A = false>
static void pack_original_a(const double *src, double *dst, int p_local, int small, int K) {
    const int M = p_local * small;
    const int mb = (M + MMA_M - 1) / MMA_M;
    const int kb = (K + MMA_K - 1) / MMA_K;
    pac_parallel(
        static_cast<size_t>(((mb) - (0) + (1) - 1) / (1)) * (((kb) - (0) + (1) - 1) / (1)),
        [&](size_t first, size_t last) {
            for (size_t task = first; task < last; ++task) {
                constexpr int row_group = 4;
                const int physical_group_begin =
                    static_cast<int>(task / (row_group * kb)) * row_group;
                const int physical_group_width = std::min(row_group, mb - physical_group_begin);
                const size_t within_group = task - static_cast<size_t>(physical_group_begin) * kb;
                const int i = GROUPED_A ? physical_group_begin +
                                              static_cast<int>(within_group % physical_group_width)
                                        : static_cast<int>(task / kb);
                const int j = GROUPED_A ? static_cast<int>(within_group / physical_group_width)
                                        : static_cast<int>(task % kb);

                const int rows = std::min(MMA_M, M - i * MMA_M);
                const int ks = std::min(MMA_K, K - j * MMA_K);
                const int group_begin = i / row_group * row_group;
                const int group_width = std::min(row_group, mb - group_begin);
                const size_t tile_offset = GROUPED_A ? (static_cast<size_t>(group_begin) * kb +
                                                        j * group_width + i % row_group) *
                                                           MMA_K * MMA_M
                                                     : second_lhs_tile_offset(i, j, kb);
                double *tile = dst + tile_offset;
                if (rows != MMA_M || ks != MMA_K)
                    std::fill(tile, tile + MMA_M * MMA_K, 0.0);
                for (int k = 0; k < ks; ++k) {
                    if constexpr (CASE2) {
                        const int si = j * MMA_K + k;

                        const double *input = src + static_cast<size_t>(si) * M + i * MMA_M;
                        if (rows == MMA_M)
                            std::memcpy(tile + k * MMA_M, input, MMA_M * sizeof(double));
                        else
                            std::memcpy(tile + k * MMA_M, input,
                                        static_cast<size_t>(rows) * sizeof(double));
                    } else {
                        for (int m = 0; m < rows; ++m) {
                            const int row = i * MMA_M + m;
                            tile[k * MMA_M + m] =
                                src[(static_cast<size_t>(row % small) * K + j * MMA_K + k) *
                                        p_local +
                                    row / small];
                        }
                    }
                }
            }
        });
}

inline size_t tc1_first_rhs_tile_offset(int jb_idx, int kb_idx, int num_k_blocks) {
    return (static_cast<size_t>(jb_idx) * num_k_blocks + kb_idx) * MMA_K * MMA_N;
}

static inline size_t pac19_rhs_offset(int n, int k, int blocks, int columns) {
    const int begin = (n / 8) * 8;
    const int width = std::min(8, columns - begin);
    return (static_cast<size_t>(begin) * blocks + static_cast<size_t>(k) * width + n % 8) * MMA_K *
           MMA_N;
}

static void pac46_pack_c_panel(const double *C, double *C_packed, int u_begin, int u_count) {
    constexpr int N = 16000;
    const int NB = u_count * 4 / MMA_N;
    constexpr int KB = 32;
    pac_parallel(
        static_cast<size_t>(((KB) - (0) + (1) - 1) / (1)) * (((NB) - (0) + (8) - 1) / (8)),
        [&](size_t first, size_t last) {
            for (size_t task = first; task < last; ++task) {
                const int kb_idx = (0) + (task / (((NB) - (0) + (8) - 1) / (8))) * (1);
                const int jb_group = (0) + (task % (((NB) - (0) + (8) - 1) / (8))) * (8);

                const int kc = (kb_idx == KB - 1) ? 32 : MMA_K;
                for (int k = 0; k < kc; ++k) {
                    const double *src = C + static_cast<size_t>(kb_idx * MMA_K + k) * N +
                                        static_cast<size_t>(u_begin) * 4 +
                                        static_cast<size_t>(jb_group * MMA_N);
                    for (int g = 0; g < 8; ++g) {
                        double *dst =
                            C_packed +
                            (static_cast<size_t>(jb_group * KB + kb_idx * 8 + g) * MMA_K * MMA_N) +
                            static_cast<size_t>(k) * MMA_N;
                        std::memcpy(dst, src + g * MMA_N, MMA_N * sizeof(double));
                    }
                }
                if (kc != MMA_K) {
                    for (int g = 0; g < 8; ++g) {
                        double *dst =
                            C_packed +
                            (static_cast<size_t>(jb_group * KB + kb_idx * 8 + g) * MMA_K * MMA_N) +
                            static_cast<size_t>(kc) * MMA_N;
                        std::memset(dst, 0,
                                    static_cast<size_t>(MMA_K - kc) * MMA_N * sizeof(double));
                    }
                }
            }
        });
}

static bool pac34_fast_scatter=false;
// Case2 reshape is a 2x2 exchange: contiguous r-pairs can be copied together.
// Avoid scalar grouped_f_element_offset divisions for every output element.
static void pac_scatter_case2(const double*c,double*f,int im,int nm,int ng,int jg,int ub){
    constexpr int KB=63;
    for(int h=0;h<nm;++h){
        const int pcount=im+h==62?8:16;
        for(int ti=0;ti<2;++ti)for(int g=0;g<ng;++g)for(int ui=0;ui<8;++ui){
            const int k=ti*4000+ub+jg/2+g*8+ui;
            double*dst=f+(static_cast<size_t>(im)*KB+(k/128)*nm+h)*4096+(k%128)*32;
            const double*src=c+(h*8+g)*512+ti*16+ui*2;
            for(int pi=0;pi<pcount;++pi){
#if defined(__aarch64__) && defined(__ARM_NEON)
                vst1q_f64(dst+pi*2,vld1q_f64(src+pi*32));
#else
                std::memcpy(dst+pi*2,src+pi*32,2*sizeof(double));
#endif
            }
        }
    }
}
template <int N_GROUP, int M_REUSE = 2, int FIXED_SMALL = 0, int FIXED_R = 0,
          bool GROUPED_C = false, bool GROUPED_F = false, bool GROUPED_A = false,
          bool NTC_CASE2 = false>
static void
tc1_contract_ac_panel_fully_prepacked(const double *A_packed, int p_local, int runtime_s, int t,
                                      const double *C_packed, int u_begin, int u_count, int u,
                                      int runtime_r, double *F_second_packed,
                                      MPI_Request *progress_requests, int progress_request_count) {
    const int s = FIXED_SMALL ? FIXED_SMALL : runtime_s;
    const int r = FIXED_R ? FIXED_R : runtime_r;

    static_assert(N_GROUP == 2 || N_GROUP == 4 || N_GROUP == 8,
                  "software N group must be 2, 4 or 8");

    constexpr int M_GROUP = M_REUSE;
    constexpr int GROUP_N = N_GROUP * MMA_N;
    const int M = p_local * s;
    const int N = u_count * r;
    const int num_m_blocks = (M + MMA_M - 1) / MMA_M;
    const int num_n_blocks = (N + MMA_N - 1) / MMA_N;
    const int num_k_blocks = (t + MMA_K - 1) / MMA_K;
    const int second_num_k_blocks = (s * u + MMA_K - 1) / MMA_K;

    pac_dynamic(
        static_cast<size_t>(((num_m_blocks) - (0) + (M_GROUP)-1) / (M_GROUP)) *
            (((N) - (0) + (GROUP_N)-1) / (GROUP_N)),
        [&](size_t first, size_t last) {
            for (size_t task = first; task < last; ++task) {
                const int ib_idx =
                    (0) + (task / (((N) - (0) + (GROUP_N)-1) / (GROUP_N))) * (M_GROUP);
                const int jg = (0) + (task % (((N) - (0) + (GROUP_N)-1) / (GROUP_N))) * (GROUP_N);

                const int m_blocks = std::min(M_GROUP, num_m_blocks - ib_idx);
                const int group_tiles = std::min(N_GROUP, (N - jg + MMA_N - 1) / MMA_N);
                alignas(64) double c_tiles_grouped[M_GROUP][N_GROUP][MMA_M * MMA_N] = {};

                for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                    const int kb = kb_idx * MMA_K;
                    const int kc = std::min(MMA_K, t - kb);
                    const double *a_tiles[M_GROUP];
                    for (int h = 0; h < m_blocks; ++h) {
                        const size_t lhs_offset =
                            GROUPED_A ? (static_cast<size_t>(ib_idx) * num_k_blocks +
                                         kb_idx * m_blocks + h) *
                                            MMA_K * MMA_M
                                      : second_lhs_tile_offset(ib_idx + h, kb_idx, num_k_blocks);
                        a_tiles[h] = A_packed + lhs_offset;
                    }

                    if constexpr (N_GROUP == 8 && M_REUSE == 4 && FIXED_SMALL == 4 &&
                                  FIXED_R == 4 && GROUPED_C && GROUPED_A) {
                        if (kc >= 2 && kc % 2 == 0) {
                            const size_t rhs_group =
                                static_cast<size_t>(jg / MMA_N / 8) * num_k_blocks * 8 + kb_idx * 8;
                            pac48_ntc_group_gpf8(&c_tiles_grouped[0][0][0], a_tiles[0],
                                                 C_packed + rhs_group * MMA_K * MMA_N, kc, m_blocks,
                                                 group_tiles);
                            continue;
                        }
                    }

                    if constexpr (N_GROUP == 8 && M_REUSE == 4 && GROUPED_A && NTC_CASE2) {
                        if (kc >= 2 && kc % 2 == 0) {
                            const size_t rhs_offset =
                                pac19_rhs_offset(jg / MMA_N, kb_idx, num_k_blocks, num_n_blocks);
                            pac48_ntc_group_stride(&c_tiles_grouped[0][0][0], a_tiles[0],
                                                   C_packed + rhs_offset, kc, m_blocks, group_tiles,
                                                   static_cast<long>(MMA_K) * MMA_N *
                                                       sizeof(double));
                            continue;
                        }
                    }
                    for (int g = 0; g < group_tiles; ++g) {
                        const int jb_idx = jg / MMA_N + g;
                        if (jb_idx >= num_n_blocks)
                            break;
                        const size_t rhs_offset =
                            GROUPED_C ? (static_cast<size_t>(jb_idx / 8) * num_k_blocks * 8 +
                                         kb_idx * 8 + jb_idx % 8) *
                                            MMA_K * MMA_N
                                      : tc1_first_rhs_tile_offset(jb_idx, kb_idx, num_k_blocks);
                        const double *b_tile = C_packed + rhs_offset;
                        for (int h = 0; h < m_blocks; ++h) {
                            if constexpr (FIXED_SMALL == 4 && FIXED_R == 4) {
                                if (kc >= 2 && kc % 2 == 0)
                                    pac26_za_slice_pipeline_ntc(c_tiles_grouped[h][g], a_tiles[h],
                                                                b_tile, kc);
                                else
                                    mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                                 b_tile, kc);
                            } else if constexpr (NTC_CASE2) {
                                if (kc >= 2 && kc % 2 == 0)
                                    pac26_za_slice_pipeline_ntc(c_tiles_grouped[h][g], a_tiles[h],
                                                                b_tile, kc);
                                else
                                    mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                                 b_tile, kc);
                            } else
                                mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                             b_tile, kc);
                        }
                    }
                }

                bool scatter_done=false;
                if constexpr(N_GROUP==8 && M_REUSE==4 && FIXED_SMALL==2 && FIXED_R==2 && GROUPED_F && GROUPED_A && NTC_CASE2){
                    if(pac34_fast_scatter){pac_scatter_case2(&c_tiles_grouped[0][0][0],F_second_packed,ib_idx,m_blocks,group_tiles,jg,u_begin);scatter_done=true;}
                }
                if(!scatter_done){
                    for (int h = 0; h < m_blocks; ++h) {
                        const int ib = (ib_idx + h) * MMA_M;
                        const int mb = std::min(MMA_M, M - ib);
                        for (int g = 0; g < group_tiles; ++g) {
                            const int jb = jg + g * MMA_N;
                            const int nb = std::min(MMA_N, N - jb);
                            for (int m = 0; m < mb; ++m) {
                                const int first_row = ib + m;
                                const int pi = first_row / s;
                                const int si = first_row % s;
                                for (int n = 0; n < nb; ++n) {
                                    const int panel_col = jb + n;
                                    const int ui = u_begin + panel_col / r;
                                    const int ri = panel_col % r;
                                    const int second_row = pi * r + ri;
                                    const int second_col = si * u + ui;
                                    const size_t f_offset =
                                        GROUPED_F
                                            ? grouped_f_element_offset(second_row, second_col,
                                                                       (p_local * r + MMA_M - 1) /
                                                                           MMA_M,
                                                                       second_num_k_blocks)
                                            : fused_second_lhs_element_offset(
                                                  second_row, second_col, second_num_k_blocks);
                                    F_second_packed[f_offset] =
                                        c_tiles_grouped[h][g][static_cast<size_t>(m) * MMA_N + n];
                                }
                            }
                        }
                    }
                }

                if (progress_requests != nullptr && pac_team_tid == 0) {
                    int complete = 0;
                    for (int req = 0; req < progress_request_count; ++req) {
                        if (progress_requests[req] != MPI_REQUEST_NULL)
                            MPI_Test(&progress_requests[req], &complete, MPI_STATUS_IGNORE);
                    }
                }
            }
        });
}

static void (*pac56_b_progress)(void *) = nullptr;
static void *pac56_b_context = nullptr;

// Two-slot segmented tree broadcast: publish received chunks to compute workers,
// and drain all sends before slot reuse. MPI progress stays on the calling thread.
class Pac49ReadyBcast {
    static constexpr int chunk_elems = 524288, max_chunks = 32;
    struct Chunk {
        MPI_Request recv = MPI_REQUEST_NULL,
                    send[3] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        bool forwarded = false, done = false;
    };
    struct Slot {
        double *buffer = nullptr;
        int panel = -1, count = 0, chunks = 0, pending = 0;
        Chunk chunk[max_chunks];
    } slots[2];
    std::atomic<unsigned> ready_bits[2]{};
    MPI_Comm comm;
    int rank, parent = -1, children[3]{}, nchildren = 0;
    void forward(Slot &s, int index) {
        auto &c = s.chunk[index];
        if (c.forwarded)
            MPI_Abort(comm, 101);
        const int off = index * chunk_elems, n = std::min(chunk_elems, s.count - off);
        for (int i = 0; i < nchildren; ++i)
            MPI_Isend(s.buffer + off, n, MPI_DOUBLE, children[i],
                      4000 + s.panel * max_chunks + index, comm, &c.send[i]);
        c.forwarded = true;
        ready_bits[s.panel % 2].fetch_or(1u << index, std::memory_order_release);
    }

  public:
    Pac49ReadyBcast(MPI_Comm c, int r) : comm(c), rank(r) {
        int high = -1;
        for (int i = 0; i < 3; ++i)
            if (rank & (1 << i))
                high = i;
        if (rank)
            parent = rank - (1 << high);
        for (int i = high + 1; i < 3; ++i)
            children[nchildren++] = rank + (1 << i);
    }
    void post(int panel, double *buffer, int count) {
        auto &s = slots[panel % 2];
        if (s.pending || panel < 0 || panel >= 64 || count <= 0 || count > max_chunks * chunk_elems)
            MPI_Abort(comm, 102);
        ready_bits[panel % 2].store(0, std::memory_order_relaxed);
        s = Slot{};
        s.panel = panel;
        s.buffer = buffer;
        s.count = count;
        s.chunks = (count + chunk_elems - 1) / chunk_elems;
        s.pending = s.chunks;
        for (int i = 0; i < s.chunks; ++i) {
            if (rank == 0)
                forward(s, i);
            else
                MPI_Irecv(buffer + i * chunk_elems, std::min(chunk_elems, count - i * chunk_elems),
                          MPI_DOUBLE, parent, 4000 + panel * max_chunks + i, comm,
                          &s.chunk[i].recv);
        }
    }
    void progress() {
        if (pac_team_tid != 0)
            MPI_Abort(comm, 103);
        if (pac56_b_progress)
            pac56_b_progress(pac56_b_context);
        for (auto &s : slots)
            if (s.pending)
                for (int i = 0; i < s.chunks; ++i) {
                    auto &c = s.chunk[i];
                    if (c.done)
                        continue;
                    if (!c.forwarded) {
                        int ready = 0;
                        MPI_Test(&c.recv, &ready, MPI_STATUS_IGNORE);
                        if (!ready)
                            continue;
                        forward(s, i);
                    }
                    int complete = 0;
                    MPI_Testall(nchildren, c.send, &complete, MPI_STATUSES_IGNORE);
                    if (complete) {
                        c.done = true;
                        --s.pending;
                    }
                }
    }
    unsigned ready(int panel) const {
        return ready_bits[panel % 2].load(std::memory_order_acquire);
    }
    void wait(int panel) {
        auto &s = slots[panel % 2];
        if (s.panel != panel)
            MPI_Abort(comm, 104);
        while (s.pending)
            progress();
    }
};

static Pac49ReadyBcast *pac49_ready_active = nullptr;
static int pac49_ready_panel = 0;
template <class F> static void pac49_ready_dynamic(int mgroups, int ngroups, F &&fn) {
    if (!pac49_ready_active || ngroups > 32)
        std::abort();
    struct alignas(64) Cursor {
        std::atomic<int> next{0};
    } cursors[32];
    std::atomic<int> remaining{mgroups * ngroups};
    pac_parallel(36, [&](size_t first, size_t last) {
        for (size_t worker = first; worker < last; ++worker) {
            int turn = worker % ngroups;
            while (remaining.load(std::memory_order_acquire) > 0) {
                if (worker == 0)
                    pac49_ready_active->progress();
                const unsigned ready = pac49_ready_active->ready(pac49_ready_panel);
                bool claimed = false;
                for (int scan = 0; scan < ngroups; ++scan) {
                    const int ng = (turn + scan) % ngroups;
                    if (!(ready & (1u << ng)) ||
                        cursors[ng].next.load(std::memory_order_relaxed) >= mgroups)
                        continue;
                    const int mg = cursors[ng].next.fetch_add(1, std::memory_order_relaxed);
                    if (mg >= mgroups)
                        continue;
                    remaining.fetch_sub(1, std::memory_order_acq_rel);
                    fn(static_cast<size_t>(mg) * ngroups + ng,
                       static_cast<size_t>(mg) * ngroups + ng + 1);
                    turn = (ng + 1) % ngroups;
                    claimed = true;
                    break;
                }
                if (!claimed) {
                    asm volatile("yield" ::: "memory");
                }
            }
        }
    });
}

static inline void pac47_scatter_c1_panel(const double *c, double *f, int ib_idx, int m_blocks,
                                          int group_tiles, int jg, int u_begin, int panel_u) {
    const int num_k_blocks = 4 * panel_u / 128;
    for (int h = 0; h < m_blocks; ++h) {
        const int pi_count = (ib_idx + h == 62) ? 4 : 8;
        for (int si = 0; si < 4; ++si) {
            for (int g = 0; g < group_tiles; ++g) {
                const double *src = c + (h * 8 + g) * 512 + si * 16;
                const int k_begin = si * panel_u + u_begin + jg / 4 + g * 4;
                for (int ui = 0; ui < 4; ++ui) {
                    const int k = k_begin + ui;
                    double *dst =
                        f +
                        (static_cast<size_t>(ib_idx) * num_k_blocks + (k / 128) * m_blocks + h) *
                            4096 +
                        (k % 128) * 32;
                    for (int pi = 0; pi < pi_count; ++pi) {
                        const double *in = src + pi * 64 + ui * 4;
                        std::memcpy(dst + pi * 4, in, 4 * sizeof(double));
                    }
                }
            }
        }
    }
}

template <int N_GROUP, int M_REUSE = 2, int FIXED_SMALL = 0, int FIXED_R = 0,
          bool GROUPED_C = false, bool GROUPED_F = false, bool GROUPED_A = false,
          bool NTC_CASE2 = false>
static void pac47_ac_ready_panel(const double *A_packed, int p_local, int runtime_s, int t,
                                 const double *C_packed, int u_begin, int u_count, int u,
                                 int runtime_r, double *F_second_packed,
                                 MPI_Request *progress_requests, int progress_request_count) {
    const int s = FIXED_SMALL ? FIXED_SMALL : runtime_s;
    const int r = FIXED_R ? FIXED_R : runtime_r;

    static_assert(N_GROUP == 2 || N_GROUP == 4 || N_GROUP == 8,
                  "software N group must be 2, 4 or 8");

    constexpr int M_GROUP = M_REUSE;
    constexpr int GROUP_N = N_GROUP * MMA_N;
    const int M = p_local * s;
    const int N = u_count * r;
    const int num_m_blocks = (M + MMA_M - 1) / MMA_M;
    const int num_n_blocks = (N + MMA_N - 1) / MMA_N;
    const int num_k_blocks = (t + MMA_K - 1) / MMA_K;
    const int second_num_k_blocks = (s * u + MMA_K - 1) / MMA_K;

    pac49_ready_dynamic(
        (num_m_blocks + M_GROUP - 1) / M_GROUP, (N + GROUP_N - 1) / GROUP_N,
        [&](size_t first, size_t last) {
            for (size_t task = first; task < last; ++task) {
                const int ib_idx =
                    (0) + (task / (((N) - (0) + (GROUP_N)-1) / (GROUP_N))) * (M_GROUP);
                const int jg = (0) + (task % (((N) - (0) + (GROUP_N)-1) / (GROUP_N))) * (GROUP_N);

                const int m_blocks = std::min(M_GROUP, num_m_blocks - ib_idx);
                const int group_tiles = std::min(N_GROUP, (N - jg + MMA_N - 1) / MMA_N);
                alignas(64) double c_tiles_grouped[M_GROUP][N_GROUP][MMA_M * MMA_N] = {};

                for (int kb_idx = 0; kb_idx < num_k_blocks; ++kb_idx) {
                    const int kb = kb_idx * MMA_K;
                    const int kc = std::min(MMA_K, t - kb);
                    const double *a_tiles[M_GROUP];
                    for (int h = 0; h < m_blocks; ++h) {
                        const size_t lhs_offset =
                            GROUPED_A ? (static_cast<size_t>(ib_idx) * num_k_blocks +
                                         kb_idx * m_blocks + h) *
                                            MMA_K * MMA_M
                                      : second_lhs_tile_offset(ib_idx + h, kb_idx, num_k_blocks);
                        a_tiles[h] = A_packed + lhs_offset;
                    }

                    if constexpr (N_GROUP == 8 && M_REUSE == 4 && FIXED_SMALL == 4 &&
                                  FIXED_R == 4 && GROUPED_C && GROUPED_A) {
                        if (kc >= 2 && kc % 2 == 0) {
                            const size_t rhs_group =
                                static_cast<size_t>(jg / MMA_N / 8) * num_k_blocks * 8 + kb_idx * 8;
                            pac48_ntc_group_gpf8(&c_tiles_grouped[0][0][0], a_tiles[0],
                                                 C_packed + rhs_group * MMA_K * MMA_N, kc, m_blocks,
                                                 group_tiles);
                            continue;
                        }
                    }

                    if constexpr (N_GROUP == 8 && M_REUSE == 4 && GROUPED_A && NTC_CASE2) {
                        if (kc >= 2 && kc % 2 == 0) {
                            const size_t rhs_offset =
                                tc1_first_rhs_tile_offset(jg / MMA_N, kb_idx, num_k_blocks);
                            pac48_ntc_group_stride(&c_tiles_grouped[0][0][0], a_tiles[0],
                                                   C_packed + rhs_offset, kc, m_blocks, group_tiles,
                                                   static_cast<long>(num_k_blocks) * MMA_K * MMA_N *
                                                       sizeof(double));
                            continue;
                        }
                    }
                    for (int g = 0; g < group_tiles; ++g) {
                        const int jb_idx = jg / MMA_N + g;
                        if (jb_idx >= num_n_blocks)
                            break;
                        const size_t rhs_offset =
                            GROUPED_C ? (static_cast<size_t>(jb_idx / 8) * num_k_blocks * 8 +
                                         kb_idx * 8 + jb_idx % 8) *
                                            MMA_K * MMA_N
                                      : tc1_first_rhs_tile_offset(jb_idx, kb_idx, num_k_blocks);
                        const double *b_tile = C_packed + rhs_offset;
                        for (int h = 0; h < m_blocks; ++h) {
                            if constexpr (FIXED_SMALL == 4 && FIXED_R == 4) {
                                if (kc >= 2 && kc % 2 == 0)
                                    pac26_za_slice_pipeline_ntc(c_tiles_grouped[h][g], a_tiles[h],
                                                                b_tile, kc);
                                else
                                    mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                                 b_tile, kc);
                            } else if constexpr (NTC_CASE2) {
                                if (kc >= 2 && kc % 2 == 0)
                                    pac26_za_slice_pipeline_ntc(c_tiles_grouped[h][g], a_tiles[h],
                                                                b_tile, kc);
                                else
                                    mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                                 b_tile, kc);
                            } else
                                mma_32x16_accumulate_runtime(c_tiles_grouped[h][g], a_tiles[h],
                                                             b_tile, kc);
                        }
                    }
                }

                bool scatter_done = false;
                if constexpr (N_GROUP == 8 && M_REUSE == 4 && FIXED_SMALL == 4 && FIXED_R == 4 &&
                              GROUPED_C && GROUPED_F && GROUPED_A) {
                    if (p_local == 500 && t == 4000 && u == u_count && u % 32 == 0 &&
                        u_begin % 4 == 0 && u_count % 4 == 0) {
                        pac47_scatter_c1_panel(&c_tiles_grouped[0][0][0], F_second_packed, ib_idx,
                                               m_blocks, group_tiles, jg, u_begin, u);
                        scatter_done = true;
                    }
                }
                if (!scatter_done) {
                    for (int h = 0; h < m_blocks; ++h) {
                        const int ib = (ib_idx + h) * MMA_M;
                        const int mb = std::min(MMA_M, M - ib);
                        for (int g = 0; g < group_tiles; ++g) {
                            const int jb = jg + g * MMA_N;
                            const int nb = std::min(MMA_N, N - jb);
                            for (int m = 0; m < mb; ++m) {
                                const int first_row = ib + m;
                                const int pi = first_row / s;
                                const int si = first_row % s;
                                for (int n = 0; n < nb; ++n) {
                                    const int panel_col = jb + n;
                                    const int ui = u_begin + panel_col / r;
                                    const int ri = panel_col % r;
                                    const int second_row = pi * r + ri;
                                    const int second_col = si * u + ui;
                                    const size_t f_offset =
                                        GROUPED_F
                                            ? grouped_f_element_offset(second_row, second_col,
                                                                       (p_local * r + MMA_M - 1) /
                                                                           MMA_M,
                                                                       second_num_k_blocks)
                                            : fused_second_lhs_element_offset(
                                                  second_row, second_col, second_num_k_blocks);
                                    F_second_packed[f_offset] =
                                        c_tiles_grouped[h][g][static_cast<size_t>(m) * MMA_N + n];
                                }
                            }
                        }
                    }
                }

                if (progress_requests != nullptr && pac_team_tid == 0) {
                    int complete = 0;
                    for (int req = 0; req < progress_request_count; ++req) {
                        if (progress_requests[req] != MPI_REQUEST_NULL)
                            MPI_Test(&progress_requests[req], &complete, MPI_STATUS_IGNORE);
                    }
                }
            }
        });
}

static inline void pack_rhs_16_neon(const double *src, int row_stride, int kc, double *dst) {
    static_assert(MMA_N == 16, "RHS packer requires N=16");
#if defined(__aarch64__) && defined(__ARM_NEON)
    int k = 0;
    for (; k + 1 < kc; k += 2) {
        double *dst0 = dst + static_cast<size_t>(k) * MMA_N;
        double *dst1 = dst0 + MMA_N;
        for (int n = 0; n < MMA_N; n += 2) {
            const double *src0 = src + static_cast<size_t>(n) * row_stride + k;
            const float64x2_t row0 = vld1q_f64(src0);
            const float64x2_t row1 = vld1q_f64(src0 + row_stride);
            vst1q_f64(dst0 + n, vtrn1q_f64(row0, row1));
            vst1q_f64(dst1 + n, vtrn2q_f64(row0, row1));
        }
    }

    if (k < kc) {
        for (int n = 0; n < MMA_N; ++n)
            dst[static_cast<size_t>(k) * MMA_N + n] = src[static_cast<size_t>(n) * row_stride + k];
    }
#else
    for (int k = 0; k < kc; ++k)
        for (int n = 0; n < MMA_N; ++n)
            dst[static_cast<size_t>(k) * MMA_N + n] = src[static_cast<size_t>(n) * row_stride + k];
#endif
}

static void pac20_pack_tc2_native_panel(const double *src, double *dst, int N, int K) {
    const int nb = (N + MMA_N - 1) / MMA_N;
    const int kb = (K + MMA_K - 1) / MMA_K;
    pac_parallel(static_cast<size_t>(((nb) - (0) + (1) - 1) / (1)) * (((kb) - (0) + (1) - 1) / (1)),
                 [&](size_t first, size_t last) {
                     for (size_t task = first; task < last; ++task) {
                         const int n = (0) + (task / (((kb) - (0) + (1) - 1) / (1))) * (1);
                         const int k = (0) + (task % (((kb) - (0) + (1) - 1) / (1))) * (1);

                         const int nc = std::min(MMA_N, N - n * MMA_N);
                         const int kc = std::min(MMA_K, K - k * MMA_K);
                         double *tile = dst + pac19_rhs_offset(n, k, kb, nb);
                         if (nc != MMA_N || kc != MMA_K)
                             std::fill(tile, tile + MMA_N * MMA_K, 0.0);
                         const double *input = src + static_cast<size_t>(n * MMA_N) * K + k * MMA_K;
                         if (nc == MMA_N)
                             pack_rhs_16_neon(input, K, kc, tile);
                         else
                             for (int ki = 0; ki < kc; ++ki)
                                 for (int ni = 0; ni < nc; ++ni)
                                     tile[ki * MMA_N + ni] =
                                         input[static_cast<size_t>(ni) * K + ki];
                     }
                 });
}

static inline void store_fb_tile_r4_interleaved(const double *tile, int row_begin, int mb, int q,
                                                int r, int jb, double *output) {
    if (r == 4 && row_begin % 4 == 0 && mb % 4 == 0) {
        for (int m = 0; m < mb; m += 4) {
            double *dst = output + (static_cast<size_t>((row_begin + m) / 4) * q + jb) * 4;
            for (int n = 0; n < MMA_N; n += 2) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float64x2x4_t values = {
                    {vld1q_f64(tile + (m + 0) * MMA_N + n), vld1q_f64(tile + (m + 1) * MMA_N + n),
                     vld1q_f64(tile + (m + 2) * MMA_N + n), vld1q_f64(tile + (m + 3) * MMA_N + n)}};
                vst4q_f64(dst + n * 4, values);
#else
                for (int lane = 0; lane < 2; ++lane)
                    for (int ri = 0; ri < 4; ++ri)
                        std::memcpy(dst + (n + lane) * 4 + ri, tile + (m + ri) * MMA_N + n + lane,
                                    sizeof(double));
#endif
            }
        }
    } else {
        for (int m = 0; m < mb; ++m) {
            const int row = row_begin + m;
            const int pi = row / r, ri = row % r;
            for (int n = 0; n < MMA_N; ++n)
                output[(static_cast<size_t>(pi) * q + jb + n) * r + ri] =
                    tile[static_cast<size_t>(m) * MMA_N + n];
        }
    }
}

template <bool CASE2>
static void pac43_pack_local_b(const double *src, double *dst, int small, int u) {
    const int K = small * u, KB = (K + 127) / 128;
    pac_parallel(static_cast<size_t>(32) * KB, [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const int n = task / KB, kb = task % KB, begin = n * 16;
            const int kc = std::min(128, K - kb * 128), nc = std::min(16, 500 - begin);
            double *out = dst + pac19_rhs_offset(n, kb, KB, 32);
            if (kc != 128 || nc != 16)
                std::fill(out, out + 128 * 16, 0.0);
            if constexpr (!CASE2) {
                for (int ki = 0; ki < kc; ++ki)
                    std::memcpy(out + ki * 16,
                                src + static_cast<size_t>(kb * 128 + ki) * 500 + begin,
                                nc * sizeof(double));
            } else {
                int done = 0;
                while (done < kc) {
                    const int k = kb * 128 + done, si = k / u, ui = k % u;
                    const int len = std::min(kc - done, u - ui);
                    const double *input = src + (static_cast<size_t>(si) * 500 + begin) * u + ui;
                    if (nc == 16)
                        pack_rhs_16_neon(input, u, len, out + done * 16);
                    else
                        for (int ki = 0; ki < len; ++ki)
                            for (int ni = 0; ni < nc; ++ni)
                                out[(done + ki) * 16 + ni] =
                                    input[static_cast<size_t>(ni) * u + ki];
                    done += len;
                }
            }
        }
    });
}

class Pac43NativeB {
    RawDVec storage;
    MPI_Request requests[14];
    int nrequests = 0;

  public:
    double *owners[8]{};
    template <bool CASE2>
    void start(const double *input, int small, int u, int rank, MPI_Comm comm) {
        const size_t count = static_cast<size_t>((small * u + 127) / 128) * 128 * 512;
        storage.resize(count * 8);
        pac_parallel(storage.size(), [&](size_t first, size_t last) {
            std::fill(storage.data() + first, storage.data() + last, 0.0);
        });
        for (int owner = 0; owner < 8; ++owner)
            owners[owner] = storage.data() + owner * count;
        pac43_pack_local_b<CASE2>(input, owners[rank], small, u);
        for (int step = 1; step < 8; ++step) {
            const int peer = (rank + step) % 8;
            MPI_Irecv(owners[peer], static_cast<int>(count), MPI_DOUBLE, peer, CASE2 ? 5943 : 5942,
                      comm, &requests[nrequests++]);
        }
        for (int step = 1; step < 8; ++step) {
            const int peer = (rank + step) % 8;
            MPI_Isend(owners[rank], static_cast<int>(count), MPI_DOUBLE, peer, CASE2 ? 5943 : 5942,
                      comm, &requests[nrequests++]);
        }
    }
    void wait() {
        MPI_Waitall(nrequests, requests, MPI_STATUSES_IGNORE);
        nrequests = 0;
    }
};
static void pac43_local_fb(const double *F, double *const *owners, int p_local, int q, int r,
                           int small, int u, double *output) {
    const int M = p_local * r, K = small * u, mb = (M + 31) / 32, kb = (K + 127) / 128;
    const int mg = (mb + 3) / 4;
    pac_dynamic(static_cast<size_t>(mg) * 32, [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const int im = (task / 32) * 4, ng = task % 32, owner = ng / 4, local_group = ng % 4;
            const int nm = std::min(4, mb - im);
            alignas(64) double c[4][8][512] = {};
            pac19_fb_task(&c[0][0][0], F + grouped_f_element_offset(im * 32, 0, mb, kb),
                          owners[owner] + pac19_rhs_offset(local_group * 8, 0, kb, 32), kb, nm, 8,
                          static_cast<long>(128) * 16 * sizeof(double), K % 128 ? K % 128 : 128);
            for (int h = 0; h < nm; ++h)
                for (int g = 0; g < 8; ++g) {
                    const int row_begin = (im + h) * 32, nrows = std::min(32, M - row_begin);
                    const int local_q = local_group * 128 + g * 16;
                    const int ncols = std::min(16, 500 - local_q);
                    if (ncols == 16 && r == 4) {
                        store_fb_tile_r4_interleaved(c[h][g], row_begin, nrows, q, r,
                                                     owner * 500 + local_q, output);
                    } else {
                        for (int m = 0; m < nrows; ++m) {
                            const int row = row_begin + m;
                            for (int n = 0; n < ncols; ++n)
                                output[(static_cast<size_t>(row / r) * q + owner * 500 + local_q +
                                        n) *
                                           r +
                                       row % r] = c[h][g][m * 16 + n];
                        }
                    }
                }
        }
    });
}

// Case1 exchanges B in the same u-panel order as F; two slots bound its lifetime.
#include <mdk_sdma.h>
#include <fcntl.h>
class Pac47NativeB {
    RawDVec storage;
    MPI_Request requests[2][14];
    int nrequests[2]{};
    int panel_index[2]={-1,-1};
    static constexpr size_t max_count=static_cast<size_t>(4)*512*512;
    const double*source=nullptr;
    int rank=0;
    MPI_Comm comm=MPI_COMM_NULL;
    bool enabled=false;
    int fd=-1;
    uint32_t pid=0;
    void*handles[2]{};
    int initial_errors[2]{};
    sdma_sqe_task_t tasks[2][512]{};
    sdma_request_t dma_requests[2]{};
    bool active[2]{};
    static void check(int rc,const char*op){
        if(rc){fprintf(stderr,"[B SDMA43] %s rc=%d errno=%d\n",op,rc,errno);MPI_Abort(MPI_COMM_WORLD,243);}
    }
    void check_errors(int slot){int now=sdma_err_sqe_cnt(handles[slot],false);if(now<0||now!=initial_errors[slot])check(-1,"new hardware error");}
    double*slot_owner(int slot,int owner)const{
        return const_cast<double*>(storage.data())+(static_cast<size_t>(slot)*8+owner)*max_count;
    }
    void send_local(int slot){
        const int index=panel_index[slot],uc=std::min(512,4000-index*512);
        const int count=4*uc*512;
        for(int step=1;step<8;++step){int peer=(rank+step)%8;
            MPI_Isend(slot_owner(slot,rank),count,MPI_DOUBLE,peer,6000+index,comm,&requests[slot][nrequests[slot]++]);
        }
    }
    void pack_cpu(int slot,int index){
        const int ub=index*512,uc=std::min(512,4000-ub),kb=4*uc/128;
        double*local=slot_owner(slot,rank);
        pac_parallel(static_cast<size_t>(32)*kb,[&](size_t first,size_t last){
            for(size_t item=first;item<last;++item){
                const int n=item/kb,block=item%kb,nc=std::min(16,500-n*16);
                double*dst=local+pac19_rhs_offset(n,block,kb,32);
                if(nc!=16)std::fill(dst,dst+128*16,0.0);
                for(int ki=0;ki<128;++ki){const int k=block*128+ki,si=k/uc,ui=ub+k%uc;
                    std::memcpy(dst+ki*16,source+(static_cast<size_t>(si)*4000+ui)*500+n*16,nc*sizeof(double));
                }
            }
        });
    }
    void pack_dma(int slot,int index){
        const int ub=index*512,uc=std::min(512,4000-ub),kb=4*uc/128;
        double*local=slot_owner(slot,rank);int count=0;
        for(int n=0;n<32;++n)for(int block=0;block<kb;++block){
            const int nc=std::min(16,500-n*16);int done=0;
            double*dst=local+pac19_rhs_offset(n,block,kb,32);
            while(done<128){
                const int k=block*128+done,si=k/uc,ui=k%uc;
                const int rows=std::min(128-done,uc-ui);
                if(count>=512)check(-1,"descriptor count overflow");
                auto&t=tasks[slot][count++];t={};
                t.src_addr=reinterpret_cast<uintptr_t>(source+(static_cast<size_t>(si)*4000+ub+ui)*500+n*16);
                t.dst_addr=reinterpret_cast<uintptr_t>(dst+done*16);
                t.src_process_id=t.dst_process_id=pid;
                t.length=nc*sizeof(double);t.stride_num=rows;
                t.src_stride_len=(500-nc)*sizeof(double);
                t.dst_stride_len=(16-nc)*sizeof(double);
                done+=rows;
            }
        }
        if(count!=512)check(-1,"unexpected descriptor count");
        for(int i=0;i<count;++i)tasks[slot][i].next_sqe=i+1<count?&tasks[slot][i+1]:nullptr;
        asm volatile("dsb sy" ::: "memory");
        check(sdma_icopy_data(handles[slot],tasks[slot],count,&dma_requests[slot]),"submit B packing");
        active[slot]=true;
    }
  public:
    void post(int index){
        const int slot=index%2;
        if(nrequests[slot]||active[slot])MPI_Abort(comm,151);
        panel_index[slot]=index;
        const int uc=std::min(512,4000-index*512),count=4*uc*512;
        if(!enabled){pack_cpu(slot,index);}
        for(int step=1;step<8;++step){const int peer=(rank+step)%8;
            MPI_Irecv(slot_owner(slot,peer),count,MPI_DOUBLE,peer,6000+index,comm,&requests[slot][nrequests[slot]++]);
        }
        if(enabled)pack_dma(slot,index);else send_local(slot);
    }
    void start(const double*input,int world_rank,MPI_Comm world){
        source=input;rank=world_rank;comm=world;
        enabled=getenv("PAC_C1_B_SDMA")&&atoi(getenv("PAC_C1_B_SDMA"));
        storage.resize(2*8*max_count);
        pac_parallel(storage.size(),[&](size_t first,size_t last){std::fill(storage.data()+first,storage.data()+last,0.0);});
        if(enabled){
            const int device=sdma_nearest_id();if(device<0)check(-1,"nearest device");
            char path[64];snprintf(path,sizeof(path),"/dev/sdma%d",device);
            fd=open(path,O_RDWR|O_CLOEXEC);if(fd<0)check(-1,"open device");
            check(sdma_get_process_id(fd,&pid),"bind PASID");
            for(int slot=0;slot<2;++slot){
                handles[slot]=sdma_init_chn(fd,112+2*rank+slot);if(!handles[slot])check(-1,"initialize channel");
                initial_errors[slot]=sdma_err_sqe_cnt(handles[slot],false);
                if(initial_errors[slot]<0)check(-1,"initial error counter");
            }
        }
        post(0);post(1);
    }
    void progress(){
        for(int slot=0;slot<2;++slot){
            if(active[slot]){
                const int rc=sdma_iquery_chn(handles[slot],&dma_requests[slot]);
                if(rc==SDMA_RNDCNT_ERR||rc==SDMA_TASK_UNFINISH)continue;
                check(rc,"query B packing");check_errors(slot);
                asm volatile("dsb sy" ::: "memory");active[slot]=false;send_local(slot);
            }
            if(nrequests[slot]){int complete=0;MPI_Testall(nrequests[slot],requests[slot],&complete,MPI_STATUSES_IGNORE);if(complete)nrequests[slot]=0;}
        }
    }
    void wait(int index){
        const int slot=index%2;if(panel_index[slot]!=index)MPI_Abort(comm,152);
        if(active[slot]){const double deadline=MPI_Wtime()+8.;size_t polls=0;while(active[slot]){
            progress();if((++polls&1023)==0&&MPI_Wtime()>deadline)check(-1,"B packing timeout");
        }}
        MPI_Waitall(nrequests[slot],requests[slot],MPI_STATUSES_IGNORE);nrequests[slot]=0;
    }
    void wait(){for(int slot=0;slot<2;++slot)if(panel_index[slot]>=0)wait(panel_index[slot]);}
    const double*panel(int owner,int index)const{return slot_owner(index%2,owner);}
    ~Pac47NativeB(){
        wait();if(fd>=0){for(int slot=0;slot<2;++slot){check_errors(slot);check(sdma_deinit_chn(handles[slot]),"deinit channel");}close(fd);}
    }
};

static void pac47_fb_panel(const double *f, Pac47NativeB &b, int panel, int uc, double *accum,
                           double *output, Pac49ReadyBcast &progress) {
    constexpr int M = 2000, mb = 63, mg = 16;
    const int kb = 4 * uc / 128;
    pac_dynamic(mg * 32, [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const int im = (task / 32) * 4, ng = task % 32, owner = ng / 4, local_group = ng % 4;
            const int nm = std::min(4, mb - im);
            double *c = accum + task * 4 * 8 * 512;
            pac19_fb_task(c, f + grouped_f_element_offset(im * 32, 0, mb, kb),
                          b.panel(owner, panel) + pac19_rhs_offset(local_group * 8, 0, kb, 32), kb,
                          nm, 8, static_cast<long>(128) * 16 * sizeof(double), 128);
            if (panel == 7)
                for (int h = 0; h < nm; ++h)
                    for (int g = 0; g < 8; ++g) {
                        const int row_begin = (im + h) * 32, nrows = std::min(32, M - row_begin);
                        const int local_q = local_group * 128 + g * 16,
                                  ncols = std::min(16, 500 - local_q);
                        const double *tile = c + (h * 8 + g) * 512;
                        if (ncols == 16)
                            store_fb_tile_r4_interleaved(tile, row_begin, nrows, 4000, 4,
                                                         owner * 500 + local_q, output);
                        else
                            for (int m = 0; m < nrows; ++m) {
                                const int row = row_begin + m;
                                for (int n = 0; n < ncols; ++n)
                                    output[(static_cast<size_t>(row / 4) * 4000 + owner * 500 +
                                            local_q + n) *
                                               4 +
                                           row % 4] = tile[m * 16 + n];
                            }
                    }
            if (pac_team_tid == 0)
                progress.progress();
        }
    });
}

// Case1: F[p,r,s,u] = sum_t A[s,t,p] C[t,u,r], then sum_(s,u) F B.
// All packing, HBM allocation, communication, and computation remain timed.
void tensor_contract_3way_tc1_opt(vector<double> &A_local, vector<double> &B_local,
                                  vector<double> &C_full, vector<double> &unused_send,
                                  vector<double> &C_local_out, vector<double> &unused_receive,
                                  MPI_Comm comm, int s, int t, int u, int p, int q, int r,
                                  int p_local, int q_local, int rank, int size) {
    if (!(size == 8 && q == 4000 && q_local == 500 && s == 4 && r == 4 && t == 4000 && u == 4000 &&
          p_local == 500)) {
        MPI_Abort(comm, 90);
    }
    // Construction and stop/wake/join on return are inside the timed call.
    PacTeam team;
    PacTeamScope team_scope(team);
    Pac47NativeB native_b;

    (void)p;
    (void)unused_send;
    (void)unused_receive;

    const int c_panel_count = (u + TC1_AC_C_U_PANEL - 1) / TC1_AC_C_U_PANEL;
    const int c_panel_depth = std::min(TC1_AC_C_PANEL_DEPTH, c_panel_count);
    const int c_panel_k_blocks = (t + MMA_K - 1) / MMA_K;
    const int c_panel_max_n = TC1_AC_C_U_PANEL * r;
    const int c_panel_max_n_blocks = (c_panel_max_n + MMA_N - 1) / MMA_N;
    const size_t c_panel_max_elems =
        static_cast<size_t>(c_panel_max_n_blocks) * c_panel_k_blocks * MMA_K * MMA_N;
    if (c_panel_max_elems > static_cast<size_t>(std::numeric_limits<int>::max())) {
        MPI_Abort(comm, 1);
    }

    const int first_m = p_local * s;
    const int second_m = p_local * r;
    RawDVec F_second_packed;
    F_second_packed.resize(fused_second_lhs_packed_size(second_m, 4 * 512));
    RawDVec output_accum;
    output_accum.resize(static_cast<size_t>(16) * 32 * 4 * 8 * 512);
    pac_parallel(output_accum.size(), [&](size_t first, size_t last) {
        std::fill(output_accum.data() + first, output_accum.data() + last, 0.0);
    });

    {

        RawDVec C_panel_ring;
        C_panel_ring.resize(static_cast<size_t>(c_panel_depth) * c_panel_max_elems);
        {

            pac_parallel(C_panel_ring.size(), [&](size_t first, size_t last) {
                std::fill(C_panel_ring.data() + first, C_panel_ring.data() + last, 0.0);
            });
        }

        Pac49ReadyBcast ready_bcast(comm, rank);
        auto c_panel_u_begin = [&](int panel) { return panel * TC1_AC_C_U_PANEL; };
        auto c_panel_u_count = [&](int panel) {
            return std::min(TC1_AC_C_U_PANEL, u - c_panel_u_begin(panel));
        };
        auto c_panel_packed_elems = [&](int panel) {
            const int panel_n = c_panel_u_count(panel) * r;
            const int panel_n_blocks = (panel_n + MMA_N - 1) / MMA_N;
            return static_cast<size_t>(panel_n_blocks) * c_panel_k_blocks * MMA_K * MMA_N;
        };
        auto c_panel_buffer = [&](int panel) -> double * {
            return C_panel_ring.data() +
                   static_cast<size_t>(panel % c_panel_depth) * c_panel_max_elems;
        };
        auto pack_and_post_c_panel = [&](int panel) {
            const int ub = c_panel_u_begin(panel);
            const size_t elems = c_panel_packed_elems(panel);
            const int uc = c_panel_u_count(panel);
            double *buffer = c_panel_buffer(panel);
            if (rank == 0) {
                pac46_pack_c_panel(C_full.data(), buffer, ub, uc);
            }

            ready_bcast.post(panel, buffer, static_cast<int>(elems));
        };

        for (int panel = 0; panel < c_panel_depth; ++panel)
            pack_and_post_c_panel(panel);

        RawDVec A_first_packed;
        A_first_packed.resize(tc1_first_lhs_packed_size(first_m, t));
        pack_original_a<false, true>(A_local.data(), A_first_packed.data(), p_local, s, t);
        native_b.start(B_local.data(), rank, comm);
        pac56_b_context = &native_b;
        pac56_b_progress = [](void *p) { static_cast<Pac47NativeB *>(p)->progress(); };

        for (int panel = 0; panel < c_panel_count; ++panel) {

            const int uc = c_panel_u_count(panel);
            const size_t f_elems = fused_second_lhs_packed_size(second_m, 4 * uc);
            pac_parallel(f_elems, [&](size_t first, size_t last) {
                std::fill(F_second_packed.data() + first, F_second_packed.data() + last, 0.0);
            });
            const double *raw = c_panel_buffer(panel);
            const double *compute_c = raw;

            pac49_ready_active = &ready_bcast;
            pac49_ready_panel = panel;
            pac47_ac_ready_panel<8, 4, 4, 4, true, true, true>(A_first_packed.data(), p_local, s, t,
                                                               compute_c, 0, uc, uc, r,
                                                               F_second_packed.data(), nullptr, 0);
            pac49_ready_active = nullptr;
            ready_bcast.wait(panel);

            if (panel + c_panel_depth < c_panel_count)
                pack_and_post_c_panel(panel + c_panel_depth);
            native_b.wait(panel);
            pac47_fb_panel(F_second_packed.data(), native_b, panel, uc, output_accum.data(),
                           C_local_out.data(), ready_bcast);
            if (panel + 2 < c_panel_count)
                native_b.post(panel + 2);
        }
        pac56_b_progress = nullptr;
        pac56_b_context = nullptr;
    }

    native_b.wait();
}

// Case2: F[p,r,t,u] = sum_s A[s,p,t] C[u,r,s], then sum_(t,u) F B.
void tensor_contract_3way_tc2_opt(vector<double> &A_local, vector<double> &B_local,
                                  vector<double> &C_full, vector<double> &unused_send,
                                  vector<double> &C_local_out, vector<double> &unused_receive,
                                  MPI_Comm comm, int s, int p, int t, int q, int u, int r,
                                  int p_local, int q_local, int rank, int size) {
    if (!(size == 8 && q == 4000 && q_local == 500 && t == 2 && r == 2 && s == 8000 && u == 4000)) {
        MPI_Abort(comm, 90);
    }
    // Construction and stop/wake/join on return are inside the timed call.
    const bool tree=(!getenv("PAC_C2_TREE") || atoi(getenv("PAC_C2_TREE")));
    pac34_fast_scatter=(!getenv("PAC_C2_SCATTER") || atoi(getenv("PAC_C2_SCATTER")));
    PacTeam team(tree);
    PacTeamScope team_scope(team);
    Pac43NativeB native_b;

    (void)p;
    (void)unused_send;
    (void)unused_receive;

    const int c_panel_count = (u + TC2_C_U_PANEL - 1) / TC2_C_U_PANEL;
    const int c_panel_depth = std::min(TC2_C_PANEL_DEPTH, c_panel_count);
    const int c_k_blocks = (s + MMA_K - 1) / MMA_K;
    const size_t c_panel_max_elems =
        static_cast<size_t>((TC2_C_U_PANEL * r + MMA_N - 1) / MMA_N) * c_k_blocks * MMA_K * MMA_N;
    if (c_panel_max_elems > static_cast<size_t>(std::numeric_limits<int>::max())) {
        MPI_Abort(comm, 1);
    }

    vector<MPI_Request> c_panel_requests(static_cast<size_t>(c_panel_depth), MPI_REQUEST_NULL);

    RawDVec c_panel_receive;
    c_panel_receive.resize(static_cast<size_t>(c_panel_depth) * c_panel_max_elems);
    pac_parallel(((c_panel_receive.size()) - (0) + (1) - 1) / (1), [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const size_t i = (0) + task * (1);
            c_panel_receive.data()[i] = 0.0;
        }
    });

    auto c_panel_u_begin = [&](int panel) { return panel * TC2_C_U_PANEL; };
    auto c_panel_u_count = [&](int panel) {
        return std::min(TC2_C_U_PANEL, u - c_panel_u_begin(panel));
    };
    auto c_panel_buffer = [&](int panel) -> double * {
        return c_panel_receive.data() +
               static_cast<size_t>(panel % c_panel_depth) * c_panel_max_elems;
    };
    auto post_c_panel = [&](int panel) {
        const int N = c_panel_u_count(panel) * r;
        const size_t elems =
            static_cast<size_t>((N + MMA_N - 1) / MMA_N) * c_k_blocks * MMA_K * MMA_N;
        if (rank == 0) {
            pac20_pack_tc2_native_panel(C_full.data() +
                                            static_cast<size_t>(c_panel_u_begin(panel)) * r * s,
                                        c_panel_buffer(panel), N, s);
        }
        MPI_Ibcast(c_panel_buffer(panel), static_cast<int>(elems), MPI_DOUBLE, 0, comm,
                   &c_panel_requests[static_cast<size_t>(panel % c_panel_depth)]);
    };
    for (int panel = 0; panel < c_panel_depth; ++panel)
        post_c_panel(panel);

    const int first_m = p_local * t;
    RawDVec A_first_packed;
    A_first_packed.resize(tc1_first_lhs_packed_size(first_m, s));
    pac_parallel(((A_first_packed.size()) - (0) + (1) - 1) / (1), [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const size_t i = (0) + task * (1);
            A_first_packed.data()[i] = 0.0;
        }
    });
    pack_original_a<true, true>(A_local.data(), A_first_packed.data(), p_local, t, s);
    native_b.start<true>(B_local.data(), t, u, rank, comm);

    const int second_m = p_local * r;
    const int second_k = t * u;
    RawDVec F_second_packed;
    F_second_packed.resize(fused_second_lhs_packed_size(second_m, second_k));
    pac_parallel(((F_second_packed.size()) - (0) + (1) - 1) / (1), [&](size_t first, size_t last) {
        for (size_t task = first; task < last; ++task) {
            const size_t i = (0) + task * (1);
            F_second_packed.data()[i] = 0.0;
        }
    });
    for (int panel = 0; panel < c_panel_count; ++panel) {
        const int slot = panel % c_panel_depth;
        MPI_Wait(&c_panel_requests[static_cast<size_t>(slot)], MPI_STATUS_IGNORE);

        const int ub = c_panel_u_begin(panel);
        const int uc = c_panel_u_count(panel);
        const double *raw = c_panel_buffer(panel);
        tc1_contract_ac_panel_fully_prepacked<8, 4, 2, 2, false, true, true, true>(
            A_first_packed.data(), p_local, t, s, raw, ub, uc, u, r, F_second_packed.data(),
            c_panel_requests.data(), c_panel_depth);

        if (panel + c_panel_depth < c_panel_count)
            post_c_panel(panel + c_panel_depth);
    }
    MPI_Waitall(c_panel_depth, c_panel_requests.data(), MPI_STATUSES_IGNORE);

    native_b.wait();
    pac43_local_fb(F_second_packed.data(), native_b.owners, p_local, q, r, t, u,
                   C_local_out.data());
}
#ifdef DEBUG
#define DEBUG_PRINT(x) x
#else
#define DEBUG_PRINT(x)
#endif

// 写入张量数据到文件
void write_tensor_to_file(const string& filename, const vector<double>& data)
{
    ofstream file(filename, ios::binary);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file " << filename << " for writing" << endl;
        return;
    }
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
    file.close();
}

// ========================
// Test Case 1: (s,t,p) x (s,u,q) x (t,u,r) -> (p,q,r)
// A[s,t,p], B[s,u,q], C[t,u,r] -> output[p,q,r]
// p=q=t=u=4000, s=r=4
// Distribution: A along p, B along q, C replicated
// Algorithm: B*C over u, then D*A over s,t with Alltoallv exchange
// ========================
void testcase1(MPI_Comm comm, const string& data_dir)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int p = 4000, q = 4000, t = 4000, u = 4000, s = 4, r = 4;

    const int p_local = p / size;
    const int q_local = q / size;

    if (rank == 0) {
        cout << "\nTest Case 1: (s,t,p) x (s,u,q) x (t,u,r) -> (p,q,r)"
             << ", shapes: (" << s << "," << t << "," << p << ") x (" << s << "," << u << "," << q << ") x (" << t
             << "," << u << "," << r << ") -> (" << p << "," << q << "," << r << ")\n";
        cout << "Optimization: Reorder layouts for contiguous inner loops\n";
    }

    vector<double> A_local(s * t * p_local);
    vector<double> B_local(s * u * q_local);
    vector<double> C_full(t * u * r);
    vector<double> D_buff, D_full;
    vector<double> C_local_out(p_local * q * r);

    // Read tensor data using MPI Subarray
    MPI_File fh;
    MPI_Datatype filetype_A, filetype_B, filetype_C;
    MPI_Status status;

    // A[s,t,p] - read p_local slice
    int A_sizes[3] = {s, t, p};
    int A_subsizes[3] = {s, t, p_local};
    int A_starts[3] = {0, 0, rank * p_local};
    MPI_Type_create_subarray(3, A_sizes, A_subsizes, A_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_A);
    MPI_Type_commit(&filetype_A);

    // B[s,u,q] - read q_local slice
    int B_sizes[3] = {s, u, q};
    int B_subsizes[3] = {s, u, q_local};
    int B_starts[3] = {0, 0, rank * q_local};
    MPI_Type_create_subarray(3, B_sizes, B_subsizes, B_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_B);
    MPI_Type_commit(&filetype_B);

    // C(p,q,r) - read ALL data
    int C_sizes[3] = {t, u, r};
    int C_subsizes[3] = {t, u, r};
    int C_starts[3] = {0, 0, 0};
    MPI_Type_create_subarray(3, C_sizes, C_subsizes, C_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_C);
    MPI_Type_commit(&filetype_C);

    // Read A
    string a_file = data_dir + "/A_tc1.bin";
    MPI_File_open(comm, a_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_A, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, A_local.data(), s * t * p_local, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: A_local read from " << a_file << endl);

    // Read B
    string b_file = data_dir + "/B_tc1.bin";
    MPI_File_open(comm, b_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_B, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, B_local.data(), s * u * q_local, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: B_local read from " << b_file << endl);

    // Read C full
    int count = 0;
    if (rank == 0) {
        count = t * u * r;
    }
    string c_file = data_dir + "/C_tc1.bin";
    MPI_File_open(comm, c_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_C, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, C_full.data(), count, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: C_full read from " << c_file << endl);
    MPI_Type_free(&filetype_C);

    MPI_Type_free(&filetype_A);
    MPI_Type_free(&filetype_B);

    /*****************************************************************************/
    /********************************* 计时区间开始 *******************************/
    /*****************************************************************************/
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    tensor_contract_3way_tc1_opt(A_local, B_local, C_full, D_buff, C_local_out, D_full, comm, s, t, u, p, q, r, p_local,
                                 q_local, rank, size);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    /*****************************************************************************/
    /********************************* 计时区间结束 *******************************/
    /*****************************************************************************/

    if (rank == 0) {
        // long long total_flops = 2LL * s * t * u * p * q * r;
        // double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s" << endl;
    }

    // Gather and output
    vector<double> C_out_full;
    if (rank == 0) {
        C_out_full.resize(p * q * r);
    }

    vector<double> recv_buf;
    if (rank == 0) {
        recv_buf.resize(p_local * q * r * size);
    }

    MPI_Gather(C_local_out.data(), p_local * q * r, MPI_DOUBLE, recv_buf.data(), p_local * q * r, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        string out_file = data_dir + "/result_tc1.bin";
        write_tensor_to_file(out_file, recv_buf);
        cout << "Result written to " << out_file << endl;
    }
}

// ========================
// Test Case 2: (s,p,t) x (t,q,u) x (u,r,s) -> (p,q,r)
// A[s,p,t], B[t,q,u], C[u,r,s] -> output[p,q,r]
// p=s=8000, q=u=4000, r=t=2
// Distribution: A along p, B along q, C replicated
// Algorithm: B*C over u, then E*A over s,t with Alltoallv exchange
// ========================
void testcase2(MPI_Comm comm, const string& data_dir)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int p = 8000, q = 4000, u = 4000, s = 8000, t = 2, r = 2;

    const int p_local = p / size;
    const int q_local = q / size;

    if (rank == 0) {
        cout << "\nTest Case 2: (s,p,t) x (t,q,u) x (u,r,s) -> (p,q,r)"
             << ", shapes: (" << s << "," << p << "," << t << ") x (" << t << "," << q << "," << u << ") x (" << u
             << "," << r << "," << s << ") -> (" << p << "," << q << "," << r << ")\n";
        cout << "Optimization: Reorder layouts for contiguous inner loops\n";
    }

    vector<double> A_local(s * p_local * t);
    vector<double> B_local(t * q_local * u);
    vector<double> C_full(u * r * s);
    vector<double> E_buff, E_full;
    vector<double> C_local_out(p_local * q * r);

    // Read tensor data using MPI Subarray
    MPI_File fh;
    MPI_Datatype filetype_A, filetype_B, filetype_C;
    MPI_Status status;

    // A[s,p,t] - read p_local slice
    int A_sizes[3] = {s, p, t};
    int A_subsizes[3] = {s, p_local, t};
    int A_starts[3] = {0, rank * p_local, 0};
    MPI_Type_create_subarray(3, A_sizes, A_subsizes, A_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_A);
    MPI_Type_commit(&filetype_A);

    // B[t,q,u] - read q_local slice
    int B_sizes[3] = {t, q, u};
    int B_subsizes[3] = {t, q_local, u};
    int B_starts[3] = {0, rank * q_local, 0};
    MPI_Type_create_subarray(3, B_sizes, B_subsizes, B_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_B);
    MPI_Type_commit(&filetype_B);

    // C(p,q,r) - read ALL data
    int C_sizes[3] = {u, r, s};
    int C_subsizes[3] = {u, r, s};
    int C_starts[3] = {0, 0, 0};
    MPI_Type_create_subarray(3, C_sizes, C_subsizes, C_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_C);
    MPI_Type_commit(&filetype_C);

    // Read A
    string a_file = data_dir + "/A_tc2.bin";
    MPI_File_open(comm, a_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_A, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, A_local.data(), s * p_local * t, MPI_DOUBLE, &status);
    MPI_File_close(&fh);

    // Read B
    string b_file = data_dir + "/B_tc2.bin";
    MPI_File_open(comm, b_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_B, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, B_local.data(), t * q_local * u, MPI_DOUBLE, &status);
    MPI_File_close(&fh);

    // Read C full
    int count = 0;
    if (rank == 0) {
        count = u * s * r;
    }
    string c_file = data_dir + "/C_tc2.bin";
    MPI_File_open(comm, c_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_C, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, C_full.data(), count, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc2: C_full read from " << c_file << endl);

    MPI_Type_free(&filetype_A);
    MPI_Type_free(&filetype_B);
    MPI_Type_free(&filetype_C);

    /*****************************************************************************/
    /********************************* 计时区间开始 *******************************/
    /*****************************************************************************/
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    tensor_contract_3way_tc2_opt(A_local, B_local, C_full, E_buff, C_local_out, E_full, comm, s, p, t, q, u, r, p_local,
                                 q_local, rank, size);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    /*****************************************************************************/
    /********************************* 计时区间结束 *******************************/
    /*****************************************************************************/

    if (rank == 0) {
        // long long total_flops = 2LL * s * p * t * q * u * r;
        // double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s" << endl;
    }

    // Gather and output
    vector<double> C_out_full;
    if (rank == 0) {
        C_out_full.resize(p * q * r);
    }

    vector<double> recv_buf;
    if (rank == 0) {
        recv_buf.resize(p_local * q * r * size);
    }

    MPI_Gather(C_local_out.data(), p_local * q * r, MPI_DOUBLE, recv_buf.data(), p_local * q * r, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        for (int rk = 0; rk < size; ++rk) {
            for (int pi = 0; pi < p_local; ++pi) {
                for (int qi = 0; qi < q; ++qi) {
                    for (int ri = 0; ri < r; ++ri) {
                        int src_idx = ((rk * p_local + pi) * q + qi) * r + ri;
                        int dst_p = rk * p_local + pi;
                        C_out_full[(dst_p * q + qi) * r + ri] = recv_buf[src_idx];
                    }
                }
            }
        }
        string out_file = data_dir + "/result_tc2.bin";
        write_tensor_to_file(out_file, C_out_full);
        cout << "Result written to " << out_file << endl;
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    string data_dir = "tensor_data";
    if (argc > 1) {
        data_dir = argv[1];
    }

    testcase1(MPI_COMM_WORLD, data_dir);
    testcase2(MPI_COMM_WORLD, data_dir);

    MPI_Finalize();
    return 0;
}
