---
name: kupl-mma-hpckit
description: >-
  Implements and tunes KUPL matrix programming (MMA/Copy/prefetch/OPM) from
  Kunpeng HPCKit 26.1.RC1. Use when editing PAC tensor contraction MMA kernels,
  choosing KP36 F64 Ops, layouts, atom_shape, store, HBM/OPM/SHM, 
---

# KUPL MMA (HPCKit 26.1.RC1)

Source: `Kunpeng HPCKit 26.1.RC1 开发指南` §5.3.2.8 矩阵编程 / §5.3.2.6 内存管理 /
§5.3.2.3 `kupl::parallel_for` / SHM bcast APIs.

## Hard constraints (contest)

- FP64 only (no BF16/INT8 Ops on the scored path).
- Always pair `mma(...)` with `store(...)` (missing store → zeros).
- Compile: `-DUSE_KUPL_MMA -lkupl` (+ SME runtime as required by toolchain).
- Timing zone only; 8 ranks; q-split; Ibcast/Bcast semantics; 1e-10 verify.

## F64 Ops (pick by K tile; both valid)

| Ops | Atom | Typical `atom_shape` | Notes |
|-----|------|----------------------|--------|
| `KP36_32x16x1_F64F64F64` | 32×16×1 | `make_shape(Int<1>{},Int<1>{},Int<K>{})` | **m/n 只能为 1；k 任意** |
| `KP36_32x16x512_F64F64F64` | 32×16×512 | `make_shape(Int<1>{},Int<1>{},Int<1>{})` | Guide 示例默认；适合 K 块=512 |
| Store | `KP36_32x16_F64_STORE` | `make_shape(Int<1>{},Int<1>{})` | 与上两者配套 |

### Required layouts (F64 32×16 path)

- **A**: col-major `Stride<1, 32>`，shape `(32, K)`
- **B**: row-major `Stride<16, 1>`，shape `(K, 16)`
- **C**: row-major `Stride<16, 1>`，shape `(32, 16)`

## Minimal kernel template

```cpp
#include "kupl_mma.h"
using namespace kupl::tensor;

auto tiled_mma = make_tiled_mma(
    Ops<KP36_32x16x1_F64F64F64>{},
    make_shape(Int<1>{}, Int<1>{}, Int<128>{}));
auto tile_store = make_tiled_store(
    Ops<KP36_32x16_F64_STORE>{},
    make_shape(Int<1>{}, Int<1>{}));
mma(tiled_mma, tensor_c, tensor_a, tensor_b, tensor_c);
store(tile_store, tensor_c);
```

## Measured baselines (test5 vs test7 → test8)

| Build | Role | Notes |
|-------|------|-------|
| **test5** | Structure / SHM API reference | SB_CHUNK, SHM, pi-major, in-place C, `HbmAllocator` |
| **test6** | **Strong Ibcast baseline (~1.10/1.00s)** | No SHM; SB_CHUNK/pi-major/HBM |
| **test7** | Ibcast default (~1.22/1.35s profiletest7) | SHM optional but **regresses** on Case1 panels（setup+cleanup≫收益） |
| **test8** | target synthesis | Prefer test6 Ibcast + test5 compute; SHM only if measured win |

### What made test5 fast (preserve)

1. **`SB_CHUNK=8` + `QB_GROUP=4`**: jobs `(qbg, sb_chunk)`; reuse one A tile across `SB_CHUNK` B N-tiles.
2. **`B_packed` index `(kb_idx * num_sb + sb_idx)`**: matches that sweep.
3. **C accumulates in `C_local` in-place** — no end-of-kernel full-C copy.
4. **`CASE2_PANEL_ORDER=1` (pi-major)** — A/`pi` locality across all `t`.
5. Panel transport: **measure** Ibcast vs SHM — Case1 381MiB 上 SHM 常因 win_alloc/free 更慢。
6. **`-DUSE_HBM -DHBM_OFFSET=16 -lnuma`**: local HBM via `HbmAllocator` (not one shared bank).
7. **`kupl::parallel_for`** ≈ OpenMP for this workload.

### What test7 tried / what hurt

| Idea | Result |
|------|--------|
| HotBuf (`kupl_hbw` → HIGH_BW → DDR) | Useful if **no** extra copies |
| Post next panel **before** pack/MMA | Useful overlap — **keep in test8** |
| `kupl_memcpy` / async | OK for large moves; launch+immediate wait is tax |
| Flat tile = one `sb` (no SB_CHUNK) | **Regress** |
| Root sync DDR→HBM every panel | **Regress** (esp. Case2) |
| Separate `C_work` + final `fast_copy` | **Regress** |
| Case2 ti-major | **Regress** vs pi-major |
| Full-tile `KP36_PREFETCH_L1` storms | **Regress** |
| Default `KuplShmPanelBcast` on Case1 | **Regress**（setup+cleanup ≫ Wait 节省） |

### test7 Case2 TC_PROFILE (measured)

Source: `test7.cpp` `-DTC_PROFILE=1`，Case2 `(4,5000,5000)×(4,4,5000,4000)→(5000,4,4000)`，
`panels=16 depth=4 num_sb=250 num_tiles=1250 MMA_K_MAIN=128 HotBuf=HbwOpM`，
timed total **≈2.07s**（MPI_MAX）。

| Phase | Time | % of timed | Role |
|-------|------|------------|------|
| **progress drain** | **1.335s** | **64.6%** | **#1 瓶颈**：MMA 后 `while(!MPI_Test)` 排空下一 panel Ibcast；通信盖不住计算 |
| **MMA parallel wall** | **0.732s** | **35.4%** | **#2**；内层 max-thr：MMA+store **0.441s**，C load/store ≈0.01s 可忽略 |
| MPI_Wait exposed | 0.153s | 7.4% | panel 开头等当前 slot |
| root DDR→HBM | 0.119s | 5.7% | 仅 root；每 panel mirror |
| final barrier | 0.105s | 5.1% | rank 不均衡 |
| setup（alloc/prepack/…） | ≈0.084s | 4.1% | |
| B pack | 0.030s | 1.4% | |
| regress suspects（mirror+C_work+final_copy） | **0.133s** | **6.4%** | **不是** Case2 主因 |

**读数注意**：`panel-loop sum` 可 >100%——各相是跨 rank 的 `MPI_MAX`，不是同一条临界路径相加。

**瓶颈结论（Case2）**

1. **主因 = Ibcast 暴露**：`progress_drain + MPI_Wait ≈ 1.49s`。early post 有，但 MMA（≈0.73s）盖不住下一 panel 广播；drain 把异步变成 panel 末同步。
2. **次因 = 无 SB_CHUNK 的 MMA 墙**：`num_tiles=1250`（flat 1 sb）；A 复用差。C 搬迁几乎不是问题（load+store <1%）。
3. **结构税（相对 test5，次要）**：无 SHM、ti-major、root mirror、`C_work` 回写；mirror+C_work 合计仅 ~0.13s。
4. **对 test8 的含义**：优先 **SHM bcast（或更深重叠）+ SB_CHUNK + pi-major + in-place C**；不要指望只砍 HotBuf/mirror 就能追上 Case2。

### test7 fix applied (post-profile)

`test7.cpp` 已按上述瓶颈改过（Case1/Case2 同构）：

1. **删除** MMA 后 `while(!MPI_Test)` drain → 剩余等待并入下轮 `MPI_Wait`。
2. 流水改为 **`Wait → pack(+tail) → post next → MMA`**（pack 完再 post，避免覆盖 recv；Ibcast 与 MMA 重叠；MMA 内 tid0 `MPI_Test` 所有 slot）。
3. **`SB_CHUNK=8` + kb-major `B_packed` + per-thread C scratch**。
4. **C in-place**；去掉 root DDR→HBM mirror / `C_work`。
5. Case2 **`CASE2_PANEL_ORDER=1` (pi-major)**。

仍无 SHM（纯 Ibcast）；若 `MPI_Wait` 仍高，下一步才是接 test5/test8 的 `KuplShmPanelBcast`。

### SHM verdict (measured regress — do not default on)

Case1 panel ≈381 MiB × depth。`kupl_shm_win_alloc` + root memcpy + `win_free` **全部在计时区内**，
无法外移。实测（profilenew / profile SHM）：

| | Ibcast (profiletest7) | SHM (depth≤2) |
|--|--|--|
| Case1 timed | **~1.22s** | **~3.1s+** |
| Wait | 0.88s (72%) | ≈0 |
| setup+init+cleanup | ~0.2s | **~2.5s+** |

结论：**本题规模下 SHM 总时间远差于 Ibcast**。`test7` 默认 **`USE_KUPL_SHM_BCAST=0`**；
仅 `-DUSE_KUPL_SHM_BCAST=1` 做对照。下一步优化走 **Ibcast / test6 路线**，不是硬接 SHM。

### profiletest7 — accurate bottleneck (Ibcast)

Source: `PAC26/赛题一/profiletest7`（`-DTC_PROFILE=1`，SB_CHUNK=8，Ibcast only，无 SHM）。

| | Case1 | Case2 |
|--|-------|-------|
| timed total | **1.215s** | **1.348s** |
| **MPI_Wait exposed** | **0.880s (72.4%)** | **0.915s (67.9%)** |
| MMA wall (max) | 0.401s (33%) | 0.432s (32%) |
| MMA+store max-thr | 0.228s | 0.184s |
| overlap hide | 0.733 | 0.805 |
| Ibcast lifetime sum | 3.29s | 4.68s |
| eff BW (lifetime) | **0.49 GB/s** | **0.55 GB/s** |
| MPI_Test ready_rate | **0%** | **0%** |
| wait imbalance | mild (1.35) | mild (1.19) |
| payload | 4×381 MiB = 1.6 GB | 16×153 MiB = 2.56 GB |

**准确结论（不是进程快慢，也不是消息条数本身）：**

1. **主因 = 大块 panel 节点内 Ibcast 带宽/拷贝太慢**  
   - Case1 hint: FEW LARGE；Case2: MANY mid-large。  
   - lifetime ≫ MMA：单条 Ibcast 仍要 ~0.3–1.1s，算力盖不住。  
   - `ready_rate=0%`：MMA 期间几乎从未 Test 到完成 → Wait 必然暴露。  
2. **次因 = MMA 墙 ~30%**（已有 SB_CHUNK；再抠有限）。  
3. **非主因**：rank 不均 mild；drain/mirror/C_work=0；C load/store 可忽略。  
4. **final barrier** Case2 18.7%：慢 rank 的 Wait/MMA 尾巴，根因仍是通信。

**优化方案（Ibcast 路线，对齐 test6）：**

| 优先级 | 手段 | 依据 |
|--------|------|------|
| **P0** | **默认 Ibcast**；SHM 仅对照 | 实测 SHM setup/cleanup 把 Case1 打到 ~3s |
| **P1** | 首 panel：**slot0 alloc → 立刻 Ibcast**，再叠其余 recv/A_prepack/B_packed | 砍 p[0] 暴露 wait（曾 0.41s） |
| P2 | `B_recv` 用 `vector`（非 HotBuf）；HotBuf 仅 A/B_packed | 大 panel 不适合 OPM；靠拢 test6 |
| P3 | `Wait→pack→post→MMA` + SB_CHUNK + pi-major + in-place C | 已验证 |
| P4 | 一次一个旋钮试 `PREFETCH_DEPTH=2`（减并发争用）或 HbmAllocator | test6 ~1.10s |
| 禁止 | BF16；改计时区外；砍 FLOPs；无 store；把 SHM create 挪出计时区 | 永久规则 |

### profilenew — SHM regress（归档，勿再默认开启）

SHM=YES 时 Wait≈0，但 setup/init/cleanup/barrier 合计远超 Ibcast 总时间。  
合法减负（`SHM_DEPTH=2`/`SHM_PRIME=1`/显式 cleanup）仍无法打进 ~1.2s。

### test8 synthesis rule

**test8 ≈ test6 Ibcast+HBM + test7 HotBuf(A/B_packed)/early-first-post/TC_PROFILE；SHM 仅在实测净收益时打开。**

```text
-DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 -DPREFETCH_DEPTH=4
-DCASE2_PANEL_ORDER=1 -DSB_CHUNK=8 -lnuma
# optional: -DUSE_KUPL_HBW  -DTC_PROFILE=1
# SHM off by default; try: -DUSE_KUPL_SHM_BCAST=1
```

## Perf rules (measured / guide)

1. Prefer lean MMA: pack → mma+store. Avoid full-tile Prefetch storms.
2. K tile: `r=5000` often best at **K=128**; tail `kc=8` still MMA.
3. Reuse A across `SB_CHUNK`; pack B once per panel.
4. One knob at a time.
5. Do **not** add timed root panel mirrors or full-C round-trips.
6. OMP vs KUPL parallel ≈ same; `KMP_*` memkind/blocktime irrelevant unless using `omp_high_bw_*` on the timed path.

## OPM / HBM / SHM

```cpp
// test5 default: numactl --preferred=<local HBM> at launch
// test7/test8 optional: HotBuf
kupl_hbw_set_policy(KUPL_HBW_POLICY_BIND);
void *p = kupl_hbw_malloc(bytes);  // else HIGH_BW else DDR

// Ibcast panels (test6/test7 default). SHM only if measured win:
// kupl_shm_win_alloc / kupl_shm_bcast_*   // KuplShmPanelBcast
```

Prefer on HBM/OPM: **A_packed / B_packed** only. Large `B_recv` panels → plain/`HbmAllocator` vector. Keep C in-place.

## memcpy

| API | Use |
|-----|-----|
| `kupl_memcpy` | Large contiguous (≥512KB) |
| `kupl_memcpy_async` | Only if overlapped with compute |
| Tiny C-tile copies | Stay `memcpy` |

## MPI / SHM panel pipeline

- Depth `PREFETCH_DEPTH` (default 4; ≤8 with HotBuf Ibcast arrays).
- After wait on slot: **post `panel+nbuf` immediately**, then pack + MMA.
- Ibcast path: tid==0 `MPI_Test` in-flight slots during MMA.
- **Do not** busy-drain next Ibcast after MMA if that serializes the pipeline
  (test7 Case2: `progress_drain` 64% — MMA 盖不住 Ibcast).
- Case2: **pi-major**. After drain-removal, bottleneck = 

## Checklist

- [ ] FP64 Ops; `mma` + `store`
- [ ] `SB_CHUNK` A-reuse + kb-major `B_packed`
- [ ] Case2 pi-major; in-place C
- [ ] Early first-panel Ibcast; no root mirror / no `C_work`
- [ ] Default Ibcast; SHM only if measured win
- [ ] Timing / q-split / Bcast unchanged
- [ ] 1e-10 PASS
