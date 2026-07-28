---
name: fp64-mpi-kunpeng-optimizer
description: Profile and optimize FP64-only MPI tensor contractions on Kunpeng HPCKit while preserving the mathematical definition, input/output layouts, dimensions, and C[q][t][s] indexing. Use when a profile, C/C++ kernel, MPI_Ibcast pipeline, KUPL/MMA code, HBM/NUMA placement, or Kunpeng HPCKit manual must be analyzed; only change code inside the MPI timed region or necessary operator helpers, and never introduce BF16/BF16-like arithmetic.
---

# FP64 MPI Kunpeng optimizer

Use this skill to turn a timed profile plus the official baseline source `F:\code\PAC\赛题一\v1.cpp` into an evidence-backed diagnosis and a safe optimization plan. Treat `v1.cpp` as the source of truth for the mathematical definition, data layout, initial MPI decomposition, and timed-region boundary. Preserve FP64 arithmetic, tensor equations, dimensions, input/output layout, and the exact `C[q][t][s]` index expression. The target machine may be offline: perform static file/profile analysis and requested edits only; never probe, compile, launch, or benchmark an environment unless explicitly authorized.

## Competition partition invariant

- The contest fixes the initial distributed-data decomposition to **`q` only**. Each rank owns the `q_per_proc` slice created by the official `v1.cpp` outside the timed region and computes that slice for the complete `s` dimension.
- Never change the initial data split or introduce an MPI ownership decomposition along `s`. Do not add `s_per_proc`, rank-dependent `s` ownership, an `s`-scatter, or a result redistribution caused by splitting `s`; such changes add communication and invalidate the judging contract.
- Code outside the measured interval is immutable. In particular, do not change dimensions, `q_per_proc`, generation/allocation of `A_local` and `B_full`, the initial per-rank data layout, the barriers and `MPI_Wtime` boundaries, reference calculation, validation, or output logic.
- Optimizations are allowed only inside the interval from the existing `start_time = MPI_Wtime()` to the existing `end_time = MPI_Wtime()`, including `C_local` allocation, the contraction implementation and necessary helpers executed there, and communication performed there.
- The B broadcast is inside the timed region and may be optimized or replaced with an equivalent communication scheme. Communication blocking or local packing/compute tiling along `s` is permitted only as an internal Bcast/kernel implementation detail: it must not change rank ownership, the fixed outside-timing input split, or the requirement that every rank produces all `s` columns for its local `q` slice.
- When reviewing a candidate against `v1.cpp`, verify: Case 1 output remains `q_per_proc * s`; Case 2 output remains `q_per_proc * t * s`; helpers receive local `q` and full global `s`; and no required setup or communication cost is moved outside the official timed interval.

## Workflow

1. Read the profile first. Rank bottlenecks by MPI-max wall time, not by local rank averages. Compute the exposed-wait fraction, progress-completion ratio, effective logical bandwidth, and the fraction spent in compute, packing, allocation, and barriers.
2. Map every profile bucket to the timed source region: `MPI_Ibcast` post, `MPI_Wait`, progress polling, pack, KUPL/MMA compute, and final barrier. Check whether a purported overlap mechanism actually makes progress.
3. Inspect thread semantics. `MPI_THREAD_SERIALIZED` allows one MPI-calling thread at a time; it is not a background progress engine. Look for callbacks that call MPI from KUPL workers, shared flags such as `worker_progress_done`, and any possibility of two threads entering MPI concurrently.
4. Check communication geometry. Relate message size, number of units, prefetch depth, panel order, root-side copies, and tile batches. A smaller BCAST block can increase request count without improving transport progress.
5. Use the supplied HPCKit references only for supported knobs and APIs. Prefer runtime algorithm/transport sweeps before source changes. Keep all experiments FP64 and validate numerical output with the existing reference check.
6. Propose changes in priority order, with an expected mechanism, a measurement, and a rollback condition. Report attempted changes explicitly, including changes that had no effect.

## Current case facts and prior attempt

The supplied `profiletest8` reports:

- Case 1: 0.907887 s MPI-max; `MPI_Wait` 0.565536 s (62.29%), compute 0.327711 s (36.10%); 80 units, 19.53125 MiB each, depth 4.
- Case 2: 1.299477 s MPI-max; `MPI_Wait` 0.945186 s (72.74%), compute 0.364767 s (28.07%); 128 units, 19.53125 MiB each, depth 4.
- `MPI_Testsome` calls/completions/empty are 632/0/632 and 1016/0/1016. The ready-before-Wait ratio is 0, so the apparent KUPL tid0 progress path did not complete a request before the next wait.
- Effective logical broadcast bandwidth is only 0.434 GB/s (Case 1) and 0.494 GB/s (Case 2), while pack and allocation are small secondary costs.
- Already tried: reducing `BCAST_SB_TILES` from 64 to 32. It did not improve runtime; treat this as evidence that message granularity alone is not fixing progress/transport.
- Confirmed ineffective: `UCG_PLANC_UCX_NPOLLS=3,8,16,32`; `MPI_Testsome` completions and ready-before-Wait did not improve enough to reduce total time.
- Confirmed ineffective: `UCG_PLANC_UCX_IBCAST_ATTR` IDs 4, 9, 10, and 11–14; `UCX_TLS=sm,rc_x`; and the `--mca coll ^ucg` comparison. Treat broad UCG/UCX algorithm selection as exhausted for this case.
- Confirmed ineffective: `MPI_PROGRESS_BATCH_TILES=16,32,64`. Increasing polling frequency did not produce a useful completion/total-time improvement.
- Confirmed ineffective: `BCAST_SB_TILES=32,64,128` and prefetch depth 2, 4, 8. Restore 64/depth 4 as the neutral baseline unless a later structural communication change creates real overlap.
- The source uses FP64 `MPI_DOUBLE` and FP64 MMA (`KP36_32x16x1_F64F64F64`), and writes Case 2 output as `C_local[((q)*t+ti)*s+sb]`. Never replace this with BF16 or alter that index/layout.

The supplied `profilenew` is an HBM placement trace, not a new wall-time profile. Every observed allocation returned `HBM(1)`, including approximately 19.53 MiB, 20 MiB, 100 MiB, and 200 MiB buffers. CPU 305/343/381/419/457/495/533/571 mapped consistently to expected HBM nodes 24/25/26/27/28/29/30/31. There were no `NOT_HBM` or verification errors. HBM fallback, remote-node placement, and HBM capacity failure are ruled out for this run.

## Safe optimization order

### A. Runtime-only communication sweep

Do not repeat the following sweep unless the MPI implementation, topology, or source overlap mechanism changes materially. It has already been tested without useful improvement:

- `UCG_PLANC_UCX_NPOLLS=3,8,16,32`.
- `UCG_PLANC_UCX_IBCAST_ATTR=I:4,9,10,11,12,13,14`.
- `UCX_TLS=sm,rc_x` and default UCG versus `--mca coll ^ucg`.
- `MPI_PROGRESS_BATCH_TILES=16,32,64`.
- `BCAST_SB_TILES=32,64,128` and prefetch depth 2,4,8.

Classify these as negative evidence: the bottleneck is not removable by polling frequency, collective algorithm selection, block granularity, shallow request-window tuning, or HBM placement changes. Continue with structural overlap/progress ownership instead of a larger parameter sweep or allocator rewrite.

### B. Timed-region/helper source fixes

- Under the old transport/source, worker-side `MPI_Test`/`MPI_Testsome` produced no useful completions and must not be restored with `MPI_THREAD_FUNNELED`. The measured `test12` SDMA exception below is valid only with one designated KUPL `tid0`, no concurrent caller MPI, and `MPI_THREAD_SERIALIZED`.
- Keep all MPI and KUPL SHM collective calls on the caller thread. Never reuse a Case 1 SHM slot or Case 2 MPI receive slot before its request completes and its raw B data has been packed locally.
- Reduce lifecycle cost rather than adding progress machinery: one persistent Case 1 SHM slot and four Case 2 MPI panels are the current fixed policies.
- Preserve the existing FP64 MMA tile shapes and packing contracts. Optimize loop order, copy placement, alignment, and helper implementation only when the source and destination indexing remain byte-for-byte layout compatible.

### C. HBM/NUMA validation

HBM placement has been verified by `kupl_hbw_verify(ptr, bytes, KUPL_HBW_TOUCH_PAGES)`: all observed buffers were HBM-resident on the rank-local paired nodes. Do not recommend changing `HBM_OFFSET`, replacing the allocator, or moving buffers to `KUPL_MEM_HIGH_BW`/`kupl_hbw_malloc` as a performance fix for this case. Keep the diagnostic macro disabled for scored timing because page touching perturbs allocation time.

## Why this case is slow

1. The dominant cost is exposed communication wait, not FP64 arithmetic. Case 1 exposes 0.565536 s in `MPI_Wait` (62.29%); Case 2 exposes 0.945186 s (72.74%). Compute is only 0.327711/0.364767 s, so improving MMA alone cannot recover the wall time.
2. The intended overlap is not happening. All `MPI_Testsome` calls returned with zero completions and the ready-before-Wait ratio stayed zero. The KUPL `tid0` callback is a serialized polling point, not a continuously running MPI progress engine; requests remain unfinished until the next blocking wait.
3. Runtime parameter scans did not alter this behavior. NPOLLS, IBCAST algorithms, transport selection, UCG bypass, polling batch, block size, and prefetch depth all failed to produce useful completion or lower time. This rules out simple algorithm selection and message-size tuning.
4. Case 2 is slower because it carries 2.56 GB of logical broadcast payload in 128 units versus 1.60 GB in 80 units for Case 1. It exposes more wait and has additional root s-block copy/packing work, while compute time changes little.
5. HBM is exonerated by `profilenew`: every checked allocation is on the expected local HBM node. Do not attribute the 62–73% wait to DDR fallback, remote HBM, or HBM capacity.

The concise diagnosis is: communication progress is serialized/under-driven, so computation repeatedly reaches `MPI_Wait`; the transfer cannot be hidden behind the FP64 kernel. Change ownership/timing of MPI progress inside the allowed timed-region/helper scope, not FP64 math, HBM placement, or tensor layout.

## Prior persistent SHM attempt

An earlier `test8.cpp` revision used `USE_KUPL_SHM_BCAST=1` for both cases on the known single-node eight-rank placement:

- Use two persistent slots (`KUPL_SHM_PREFETCH_DEPTH=2`) to post the next B block/panel while packing and computing the current one.
- Use the SHM path for both Case 1 s-blocks and Case 2 whole panels.
- Initialize each slot once with `kupl_shm_bcast_init`; reuse it with start/wait instead of constructing hundreds of MPI collective requests.
- Keep the final short Case 1 block safe by zero-padding the fixed-capacity persistent slot while computing only the real element count.
- Keep MPI calls on the caller thread under `MPI_THREAD_FUNNELED`; remove worker-thread `MPI_Test` from the active SHM path.
- It also retained `MPI_Ibcast`, tree, ring, and pipe-ring compile-time fallbacks; the current source has deleted those failed alternatives.

The earlier pipe-ring helper was not a true compute pipeline: it completed all segment receives/forwards with `MPI_Waitall` before B packing and MMA began. Do not call that implementation overlapped. Prefer the persistent SHM double buffer on this single-node topology. This change does not alter FP64 arithmetic, dimensions, tensor layouts, or `C[q][t][s]` indexing.

This implementation is a static source edit for the user's offline target. Do not claim measured speedup until the user supplies a new target profile.

The old `profilenew` HBM result covers the previous `DVec` allocations, not the new `kupl_shm_win_alloc` buffers. Do not claim that the SHM windows are HBM-resident. In the next supplied profile, check whether lower communication wait outweighs any increase in B-pack time from reading the shared window. The candidate succeeds only when MPI-max total time falls.

## Measured result of the persistent SHM replacement

The supplied before/after profiles are `profiletest8` and `profile8new`.

### Case 1

- Timed total changed from 0.951285 s to 0.908756 s: only about 4.5% faster.
- Communication wait fell from 0.638589 s to 0.000090 s, but communication post rose from 0.002029 s to 0.398334 s.
- B-buffer setup rose from 0.020310 s to 0.089784 s; B pack rose from 0.038034 s to 0.045357 s.
- The previous compute bucket included 0.394207 s of nested MPI progress polling, so its fall from 0.614077 s to 0.234729 s is not an equivalent pure-MMA speedup.

Conclusion: persistent SHM removes exposed wait but mostly moves the same critical-path work into synchronous `post`; retain this only as evidence of a small Case 1 benefit, not as the final design.

### Case 2

- Timed total changed from 0.909047 s to 1.841560 s: about 2.03x slower.
- Communication wait fell from 0.706887 s to 0.000030 s, but communication post became 0.669309 s.
- B-buffer setup rose from 0.000208 s to 0.291157 s, B pack from 0.045275 s to 0.123817 s, and final barrier wait from 0.039305 s to 0.271706 s.
- Case 2 has sixteen 160 MiB panels. `KuplShmPanelBcast::post` copies each root panel into a SHM slot before starting the request, placing about 2.56 GB of root memcpy on the critical path. The request start is not usefully asynchronous in this profile, so double buffering does not hide that copy/distribution.
- The large setup cost comes from creating two 160 MiB persistent windows plus communicator/request initialization. Cleanup (`request_free`, `win_free`, `comm_destroy`) occurs inside the timed contract but outside the named profile buckets, explaining part of the remaining unclassified time.
- The B-pack increase shows that reading KUPL SHM windows is materially slower than reading the previously verified local-HBM buffers. The barrier increase shows substantial rank imbalance, consistent with root copy/SHM distribution and nonuniform shared-memory locality.

Conclusion: reject whole-panel persistent SHM broadcast for Case 2. It transfers the bottleneck from wait to post and adds setup, cleanup, remote/shared-memory reads, and imbalance.

### Revised rule

Do not judge an asynchronous design by wait time alone. Treat `post + wait + setup + cleanup + induced pack/barrier increase` as the communication critical-path cost. A wait-to-post shift is not an optimization unless MPI-max timed total decreases materially.

Do not repeat the current `kupl_shm_bcast_init/start/wait` whole-panel Case 2 design. A better design must eliminate the per-panel root memcpy instead of merely moving it earlier.

## Measured result of the one-copy shared B candidate

Reject the MPI-3 whole-image shared-window design and do not retry it.

### Case 1

- Timed total reached 2.4213 s, versus 0.951285 s for the MPI baseline and 0.908756 s for persistent KUPL SHM.
- `shared B copy+sync` was 1.35032 s (55.77%) and cleanup was 0.765128 s (31.60%). Together they consumed about 87.37% of MPI-max total.
- B pack was only 0.042140 s and compute 0.254634 s. The shared-window lifecycle, not FP64 work, caused the regression.

### Case 2

- Timed total reached 3.52975 s, versus 0.909047 s for the MPI baseline and 1.841560 s for whole-panel persistent KUPL SHM.
- `shared B copy+sync` was 2.17674 s (61.67%) and cleanup was 0.924297 s (26.19%). Together they consumed about 87.85% of MPI-max total.
- B pack rose to 0.226667 s and final barrier wait to 0.712413 s, confirming poor shared-image locality and severe rank imbalance in addition to window lifecycle cost.

Near-zero communication wait is irrelevant here: `MPI_Win_allocate_shared/query/sync/free`, the root copy, synchronization, and induced imbalance dominate the timed contract. Do not propose one global shared B image, per-socket shared replicas, or another MPI shared-window variant without new evidence that removes both publication and teardown cost.

## Current source policy

Keep only the best measured case-specific paths in `test8.cpp`:

- Case 1: persistent KUPL SHM s-block broadcast. Use one fixed-capacity slot, because the supplied profile shows synchronous `post` and nearly zero `wait`; extra slots add window/request setup and cleanup without useful overlap. Preserve zero-padding for the short final block and never reuse the slot before wait completes.
- Case 2: use a four-deep manual flat fan-out instead of `MPI_Ibcast`. Rank 0 posts one `MPI_Isend` per peer; each non-root rank preposts one `MPI_Irecv` and waits only when consuming that panel. After packing, non-root ranks immediately repost their freed receive slot; rank 0 keeps its sends active across local compute and reclaims the slot only after MMA before sending the replacement panel.
- Delete failed implementations instead of retaining compile-time fallbacks: whole-image MPI shared windows, Case 2 persistent KUPL SHM, blocking/tree/ring/pipe-ring collectives, and worker progress polling.
- Keep the pi-major Case 2 panel order and the 64-tile Case 1 s-block geometry as fixed baselines. Preserve FP64 MMA, dimensions, physical offsets, and `C[((q)*t+ti)*s+sb]` exactly.

The latest supplied `profile8new` reports Case 1 at 0.89936 s and Case 2 at 1.04108 s. Case 2 still spends 0.836270 s, or 80.33%, in communication wait while post is only 0.000576 s. This justifies replacing collective progress with explicit point-to-point ownership. The manual flat fan-out is a static candidate; report no speedup until the user supplies a new profile.

Do not call the manual path a tree or ring: intermediate ranks never forward data. This deliberately avoids the previously failed store-and-forward helpers and their extra 160 MiB copies. Keep all point-to-point calls on the caller thread under `MPI_THREAD_FUNNELED`.

## Historical failure of the fine-grained two-slot async ring (old `profiletest11`)

This record refers to an earlier `profiletest11`/`test11.cpp` revision that replaced both cases with a two-slot segmented `MPI_Isend`/`MPI_Irecv` pipe-ring and split every KUPL compute region into 16-tile batches for caller-driven `MPI_Testsome` progress. Those old numbers remain negative evidence, but the workspace files named `profiletest11` and `test11.cpp` have since been replaced. Always match the printed communication label and helper symbols before attributing them.

`profiletest10` prints the stale text `Case2 panel comm: MPI_Ibcast depth 4`, but the supplied `test10.cpp` actually calls `case2_pipe_ring_bcast_panel` with segmented `MPI_Isend`/`MPI_Irecv`. Treat the helper symbol and request calls as the provenance authority, not that old label.

### Case 1 regression versus `profiletest10`

- MPI-max timed total rose from 0.734855 s to 0.946337 s.
- The measured-fast one-slot SHM path cost 0.363000 s post plus 0.000083 s wait. The async ring instead cost 0.430551 s wait plus 0.247328 s progress, or 0.677879 s before counting induced compute/barrier changes.
- Compute rose from 0.230962 s to 0.469461 s, about 2.03x, and final barrier wait rose from 0.056841 s to 0.072920 s.

Conclusion: do not replace Case 1's one-slot persistent KUPL SHM with the old two-slot point-to-point ring. The lower post bucket did not lower the communication critical path. Retain SHM unless a documented API removes the synchronous publication/root-copy cost without adding setup, progress, cleanup, or locality penalties.

### Case 2 regression versus `profiletest10`

- MPI-max timed total rose from 0.900314 s to 1.192510 s.
- Wait fell from 0.702469 s to 0.627319 s, but 0.183000 s of explicit progress made wait plus progress 0.810319 s.
- Compute rose from 0.159558 s to 0.484709 s, about 3.04x; B pack rose from 0.044854 s to 0.058409 s; final barrier wait rose from 0.039231 s to 0.143058 s.

Conclusion: reject tile-batch polling as an overlap mechanism. Do not split a Case 1 or Case 2 KUPL region into 16-tile launches, and do not restore worker-side MPI progress. If Case 2 is pipelined again, keep one monolithic `kupl_for_1d` MMA launch per panel, keep MPI on the caller thread, progress only at whole-panel boundaries, and allocate request/status arrays once for reuse.

### Rollback gates after `profiletest11`

- Case 1 must beat or at least remain within noise of 0.734855 s MPI-max; reject a candidate if compute rises materially above 0.230962 s or if SHM post plus wait exceeds the 0.363083 s baseline without a lower total.
- Case 2 must beat or at least remain within noise of 0.900314 s MPI-max; reject a candidate if compute rises materially above 0.159558 s or if wait plus progress exceeds the 0.702469 s baseline without compensating reductions elsewhere.
- Always compare `post + wait + progress + setup/cleanup + induced pack/barrier` and MPI-max total. Separately reduced MPI-max buckets are diagnostic maxima and are not an additive exact wall-time decomposition.

The formerly unmeasured replacement is now represented by the current `profiletest11`: under UCX `posix,sdma,self`, explicit UCX PML, and OpenMP `spread/active`, Case 1 measured 0.771016 s and Case 2 measured 0.336959 s. Accept its Case 2 path and reject its Case 1 path relative to `profiletest12`.

## SDMA split winner and `test13.cpp` hybrid

The following profiles were produced with `UCX_TLS=posix,sdma,self`, `--mca pml ucx`, UCG enabled only for `barrier`, 8 ranks bound by `rankfile_8x36.txt`, and 36 OpenMP threads per rank using `OMP_PROC_BIND=spread`, `OMP_DYNAMIC=false`, `OMP_WAIT_POLICY=active`, and `OMP_MAX_ACTIVE_LEVELS=1`. This transport/source combination is materially different from the earlier ineffective `sm,rc_x` and no-completion experiments.

### Case 1 winner: `test12.cpp`

- `profiletest12` Case 1 MPI-max total is 0.330201 s, versus 0.771016 s for current `profiletest11`: about 2.34x faster and a 57.2% wall-time reduction.
- The winning path keeps four s-block `MPI_Ibcast` requests in flight. Its post/wait/tid0-progress buckets are 0.007338/0.022775/0.034718 s, versus the one-slot SHM path's 0.348469 s synchronous post and 0.000097 s wait.
- Local-HBM receive blocks also reduce B pack from 0.045058 s to 0.017161 s. Compute is 0.255691 s and all eight ranks report PASS.
- The original `test12.cpp` requested `MPI_THREAD_FUNNELED` while calling `MPI_Test` from KUPL `tid0`, and its `vector<vector<double>>` private C tiles did not guarantee 64-byte alignment. The merged `test13.cpp` therefore requests `MPI_THREAD_SERIALIZED` and uses `AlignedDVec64`; this is required correctness/alignment hardening, so remeasure rather than assuming bit-identical timing.

### Case 2 winner: `test11.cpp`

- Current `profiletest11` Case 2 MPI-max total is 0.336959 s with two coarse slots and 1,048,576 doubles per segment.
- Post/wait/progress are 0.005647/0.132597/0.032044 s; B pack is 0.051976 s; one monolithic MMA launch per panel keeps compute at 0.157277 s; final barrier wait is 0.020618 s.
- `profiletest12` contains no Case 2 section, so do not invent a numeric comparison from that file. The selection of `test11` Case 2 is based on the user's measured winner and its complete current profile. Run the merged file once with verification enabled because current `profiletest11` does not print PASS lines.

### Current merge policy

- `test13.cpp` must use the `test12` four-deep s-block `MPI_Ibcast` Case 1 and the current `test11` two-slot coarse segmented pipe-ring Case 2.
- Only the designated Case 1 KUPL `tid0` may call `MPI_Test`; request at least `MPI_THREAD_SERIALIZED`, and never overlap that call with caller-thread MPI.
- Preserve FP64 MMA, all dimensions/layouts, Case 2 `C[((q)*t+ti)*s+sb]`, and at least 64-byte alignment for timed private tiles.
- Under the same run environment, rollback if merged Case 1 materially exceeds 0.330201 s or merged Case 2 materially exceeds 0.336959 s. Compare MPI-max total first, then post+wait+progress, compute, pack, and barrier.

## Measured Case2 result of `test14.cpp` whole-panel Ibcast

This comparison uses the same SDMA run policy as `test13`: `UCX_TLS=posix,sdma,self`, explicit UCX PML, UCG enabled only for `barrier`, 8 ranks from `rankfile_8x36.txt`, and 36 OpenMP threads per rank with `OMP_PROC_BIND=spread`, `OMP_DYNAMIC=false`, `OMP_WAIT_POLICY=active`, and `OMP_MAX_ACTIVE_LEVELS=1`. `test14.cpp` keeps Case 1 unchanged and changes only Case 2 from the two-slot coarse segmented pipe-ring to four whole-panel `MPI_Ibcast` requests with one designated KUPL `tid0` performing serialized `MPI_Test` progress.

### Measured change from `profiletest13` to `profiletest14`

- Case 2 MPI-max timed total fell from 0.341109 s to 0.333071 s: 0.008038 s faster, or 2.36%. Accept `test14` as the current measured Case 2 baseline.
- Exposed communication wait fell from 0.136849 s to 0.132885 s: 0.003964 s. Communication progress fell from 0.032111 s to 0.021734 s. The diagnostic `wait + progress` sum therefore fell from 0.168960 s to 0.154619 s: 0.014341 s, or 8.49%.
- Communication post rose slightly from 0.006072 s to 0.006603 s.
- B pack rose from 0.062255 s to 0.070081 s: 0.007827 s, or 12.57%.
- Compute-region MPI_MAX rose from 0.164264 s to 0.178802 s: 0.014538 s, or 8.85%. This bucket includes the nested KUPL-tid0 MPI progress time, so it is not pure MMA time; subtracting the separately instrumented progress maximum is only an approximate diagnostic because independently reduced maxima can come from different ranks.
- Final barrier wait rose from 0.038949 s to 0.058123 s: 0.019174 s, or 49.23%. Treat this primarily as evidence of unequal rank arrival times, not proof that the barrier algorithm itself became slow.

Conclusion: the four-deep whole-panel Ibcast path produces a real but small total-time win. Its communication-side gain is larger than the exposed-wait reduction alone, but most of that gain is consumed by increased B-pack, compute/progress interaction, and end-of-case rank imbalance. Each panel is 160 MB (152.588 MiB), so depth 4 means about 640 MB (610.352 MiB) of raw receive-slot capacity per non-root rank. Depth 4 is near a memory-pressure and balance limit rather than evidence that still greater depth will help.

### New rollback gates and next experiments

- At the depth-4 stage, a Case 2 candidate had to beat 0.333071 s MPI-max total. This gate is superseded by the measured depth-2 result below. Do not accept a lower wait bucket by itself. Compare total first, then `wait + progress`, B pack, compute region, and final barrier.
- Without a lower total, reject changes that materially exceed the `test14` reference values: `wait + progress` 0.154619 s, B pack 0.070081 s, compute region 0.178802 s, or final barrier 0.058123 s.
- On the new whole-panel Ibcast/SDMA path only, depth 2 and 3 have now both been reported as the best range; retain depth 4 only as historical comparison. Do not test depth above 4 without new evidence.
- Before another structural rewrite, add per-rank total/wait/progress/pack/compute/barrier diagnostics or gather those values to rank 0. The printed MPI_MAX buckets are independently reduced and may be produced by different ranks; the rank that causes the 0.058123 s barrier must be identified before attributing it to root, receiver order, or collective algorithm.
- Keep one monolithic KUPL MMA launch per panel. A low-risk polling experiment may make tid0 test the active requests every 2 or 4 tid0-owned tiles instead of every tile. This changes polling frequency only and must not restore the failed 16-tile multi-launch MMA batching. Roll back if the reduced polling raises exposed wait enough to lose total time.
- A later, higher-risk experiment may broadcast s-column blocks using a committed `MPI_Type_vector` at the root and contiguous receive buffers, reducing each communication unit below a 160 MiB whole panel without a separate root staging copy. Attempt this only after per-rank diagnosis and the depth/poll-interval sweep, because noncontiguous datatype packing may add its own critical-path cost.
- The earlier depth-4 `profiletest14` snapshot contained no visible numerical PASS lines. The file has since been replaced by the depth-2 run described below; preserve profile/source provenance when comparing them.

## Measured Case2 depth-2/3 follow-up

The current `profiletest14` is a depth-2 whole-panel `MPI_Ibcast` run, not the earlier depth-4 run. The user reports that depth 2 and depth 3 are both in the best-performing range. Only depth 2 has exact counters in the supplied file, so record depth 3 qualitatively until its full profile is retained; do not invent depth-3 bucket values.

### Exact depth-2 result

- MPI-max timed total is 0.304657 s, versus 0.333071 s at depth 4: 0.028414 s faster, or 8.53%. This supersedes 0.333071 s as the current measured Case 2 rollback gate.
- Communication wait is 0.098227 s and progress is 0.014169 s. Their diagnostic sum is 0.112397 s, versus 0.154619 s at depth 4: 0.042222 s lower, or 27.31%.
- B pack fell from 0.070081 s to 0.063175 s. Compute region changed only slightly from 0.178802 s to 0.181068 s.
- Final barrier wait fell from 0.058123 s to 0.012339 s, a 78.77% reduction. This confirms that depth 4 was inducing substantial rank-arrival imbalance and/or memory/transport contention; the prior barrier regression was not evidence that the barrier collective itself needed tuning.
- Post rose slightly from 0.006603 s to 0.006934 s, which is negligible relative to the reductions in wait/progress and barrier.
- The file visibly prints PASS for ranks 0, 4, 5, and 7. It does not contain visible PASS lines for every rank, so require one retained all-rank verification log before final scored acceptance.

Conclusion: more in-flight whole panels are harmful on this SDMA path. Depth 2 uses about 320 MB (305.176 MiB) of raw receive-slot capacity per non-root rank, versus 640 MB (610.352 MiB) at depth 4, and produces better communication progress, B-pack behavior, and rank balance. Use depth 2 as the reproducible default; keep depth 3 as a reported co-winner to retest for run-to-run stability.

### Completed build/run parameter sweep

- The user completed the proposed `make.sh`/`run.sh` experiments. The original measured parameter combination remains the best overall baseline: `UCX_TLS=posix,sdma,self`, explicit UCX PML, UCG enabled only for `barrier`, 8 ranks from `rankfile_8x36.txt`, 36 OpenMP threads per rank, `OMP_PLACES=cores`, `OMP_PROC_BIND=spread`, `OMP_DYNAMIC=false`, `OMP_WAIT_POLICY=active`, and `OMP_MAX_ACTIVE_LEVELS=1`.
- `-O2` and `-O3` produced no meaningful performance difference. Keep `-O2` as the reproducible build baseline and do not spend further tuning time on optimization-level sweeps unless the source structure or compiler version changes materially.
- Treat the other tested compiler/runtime/binding variants as negative evidence for the current `test14` source and platform. Change one source mechanism at a time from the original baseline rather than combining it with another environment sweep.

### Measured compute geometry, failed polling candidate, and current `test15.cpp`

The current `profiletest14` makes computation the next justified target: Case 2 MPI-max total is 0.304657 s and `compute region` is 0.181068 s (59.43%). That bucket includes 0.014169 s of nested MPI progress, but the remaining approximately 0.167 s is still the largest single component.

- Measured fixed baseline: `QB_GROUP=5` is better than the tested alternatives. Keep it fixed unless a materially different KUPL kernel changes the register/cache geometry.
- Measured fixed baseline: `MMA_K_MAIN=128` is better than the tested K=512 candidate. Reject K=512 for this source/platform and restore K=128; do not repeat the larger-K experiment without a materially different KUPL API or source structure.
- Preserve `MMA_N_GROUP=1`, `SB_CHUNK=8`, the Case 2 panel order, depth 2 whole-panel `MPI_Ibcast`, FP64 buffers, and `C[((q)*t+ti)*s+sb]`.
- **Confirmed ineffective by the user:** the former `test15.cpp` interval-4 polling candidate did not provide a useful improvement. It made KUPL `tid0` call `MPI_Test` once every four tid0-owned tiles instead of every tile. Do not restore interval 4, try interval 2, or begin a broader polling-frequency sweep for the unchanged depth-2 whole-panel source. Reducing progress calls can trade a smaller progress bucket for later request completion and does not directly remove the dominant FP64 tile work.
- The measured `test15.cpp` was regenerated from the unmodified `test14.cpp` baseline and instead uses **persistent tile-major C accumulation** for Case 2. For each `(ti,qb,sb)` tile, it keeps the `32 x 16` FP64 accumulator in an aligned/HBM `C_accum` buffer across all four `pi` panels, preserving the original `pi` accumulation order. It converts that tile layout to the official `C[((q)*t+ti)*s+sb]` row layout once after all panels finish.
- This removes the baseline's repeated row-layout traffic inside every panel: after `pi==0`, tiles are no longer copied back from `C_local` before MMA, and tiles are no longer copied to `C_local` after each of the sixteen panels. The final materialization is included in `PROFILE_COMPUTE_REGION`; it must not be hidden outside the timed interval or charged as zero-cost setup.
- The candidate preserves depth-2 whole-panel `MPI_Ibcast`, per-tile serialized tid0 progress, one monolithic KUPL launch per panel, FP64 MMA, panel order, dimensions, rank ownership, and the exact output index. `test14.cpp` remains the immutable rollback source.
- Cost/risk: with the current local Case 2 dimensions (`q=625`, `t=4`, `s=4000`), `C_accum` contains 10,240,000 doubles, approximately 78.125 MiB per rank. Its allocation, initialization, and deallocation remain inside the timed contract; setup is charged to `B buffer alloc`, while total time captures teardown. The extra capacity and tile-major accesses can increase HBM traffic, setup time, or rank imbalance.
- Validate without `PERF=1` and retain PASS from all eight ranks before final acceptance. Compare `compute region` first, but also reject a revision if the saved C-copy work is offset by higher buffer setup/cleanup, communication wait/progress, or final-barrier imbalance. Do not infer success merely from one reduced bucket because MPI-max buckets may come from different ranks.

### Measured `profiletest15` win and reported tail-latency risk

The supplied `profiletest15` confirms that persistent tile-major Case 2 accumulation is a real performance win, not merely a static candidate. Relative to the current depth-2 `profiletest14` rollback baseline:

- MPI-max timed total fell from 0.304657 s to 0.287421 s: 0.017236 s lower, or 5.66%. Rank 0 printed 0.287396 s and 11134.5 GFlop/s, versus 10503.6 GFlop/s for `profiletest14`, an increase of about 6.01%.
- Compute region fell from 0.181068 s to 0.168550 s: 0.012518 s lower, or 6.91%. This is the primary expected evidence that removing repeated C row-layout load/store traffic worked.
- B pack fell from 0.063175 s to 0.056017 s: 0.007158 s lower, or 11.33%. Wait fell by 0.001518 s, communication post by 0.001237 s, and final barrier by 0.003274 s. These secondary changes may reflect better rank/traffic interaction rather than direct effects of the C layout.
- Communication progress rose from 0.014169 s to 0.018552 s: 0.004383 s higher. Therefore the win did not come from reducing polling; it is consistent with the structural C-traffic optimization despite retaining the original per-tile progress policy.
- The profile prints `PERF=1 (skip reference check)`. It proves performance but is **not** a numerical-validation PASS log. Retain one non-PERF run showing PASS on all eight ranks before treating the revision as scored-safe.

The user also reports a low-probability large slowdown. Treat typical speed and tail stability as separate acceptance dimensions: one 0.287421 s sample cannot characterize the distribution. The profiled revision allocated raw `C_accum` storage but first-touched it lazily during the four `pi==0` panels using one 4096-byte `memset` per `32 x 16` tile. Those page-sized faults/clears were interleaved with KUPL scheduling and MPI/SDMA progress, making this new allocation pattern a plausible source of occasional jitter; system noise and rank-specific transport imbalance remain alternative causes.

The current stability candidate keeps the measured persistent-C mechanism but moves initialization into one dedicated parallel first-touch pass immediately after `C_accum` allocation. KUPL workers clear contiguous 4096-double (32 KiB) chunks, and the old panel-local 4 KiB tile clears are removed. This work remains inside the official timed interval and is included in `B buffer alloc`; it is not free setup. The expected tradeoff is a possibly larger setup bucket in exchange for lower compute/communication tail variance. Do not claim that this stabilization works until it is measured.

Run at least 10 repetitions under the established binding/SDMA environment and retain min/median/p90/max for MPI-max total. Also retain each run's MPI-max buffer setup, wait, progress, compute, and final barrier values; per-rank values are preferable because independently reduced bucket maxima may come from different ranks. Keep the pre-zero revision only if median remains near the measured winner and p90/max improve. Roll it back if setup raises normal-path total materially, or if median/p90 do not improve. The 0.304657 s `test14` total remains the structural rollback reference, while the pre-stabilization 0.287421 s result is the typical-performance target.

Do not combine the stability experiment with a Case 1 rewrite. Extending persistent tile-major accumulation to Case 1 would require 12,800,000 doubles, approximately 97.656 MiB per rank, and would alter a second mature compute/communication path. If Case 2 stability is confirmed, evaluate Case 1 persistent C as a separate candidate and profile so any gain, memory pressure, or new variance can be attributed cleanly.

### Concrete `MPI_Type_vector` s-block experiment

This experiment is mathematically and MPI-type-signature compatible with the Case 2 layout. Each physical B panel is an `r x s` FP64 row-major matrix. For an s-column block beginning at `s0`, rank 0 can broadcast directly from `B_panel + s0` with one committed root datatype created by `MPI_Type_vector(r, block_cols, s, MPI_DOUBLE, ...)`, while every non-root rank receives `r * block_cols` contiguous `MPI_DOUBLE` values. The root and receiver type maps differ, but their type signatures contain the same ordered number of FP64 elements, which is valid for `MPI_Ibcast`.

Use the following guarded design:

- Preserve the depth-2 whole-panel source as the rollback baseline. First test `block_cols=2048`: two blocks per 4000-column panel, approximately 78.125 MiB and 74.463 MiB. Test `block_cols=1024` second: four blocks, approximately 39.0625 MiB for full blocks and 35.400 MiB for the 928-column tail. All block widths remain multiples of the 16-column MMA tile.
- Commit only the required full-block and tail datatypes once inside the timed contract, before posting requests. Keep them committed until every nonblocking collective using them has completed, then free them inside the same timed contract. Include datatype commit/free cost in the profile rather than hiding it.
- At rank 0, pack directly from the original panel with `s_ld=s` and `sb=s0`. At non-root ranks, pack from the contiguous receive slot with `s_ld=block_cols` and `sb=0`. Using the same stride on both sides is incorrect and would change the data mapping.
- Keep logical order `pi -> ti -> s-block`, so every output element accumulates the four `pi` contributions in the existing FP64 order. Preserve `C[((q)*t+ti)*s+sb]` and use the global `s0` only when loading/storing C.
- Reuse a receive slot only after its `MPI_Ibcast` is complete and its raw block has been packed locally. Keep one monolithic KUPL launch per received s-block and retain the single serialized tid0 MPI-progress owner.
- This removes explicit root staging memcpy, but it cannot eliminate MPI's internal packing of the noncontiguous root datatype. UCX/Open MPI may pack the vector synchronously in `MPI_Ibcast` or during `MPI_Test`, increasing root post/progress time. Add per-rank post/progress counters so that an internal root-pack bottleneck is visible.

Rollback unless the candidate beats 0.304657 s MPI-max total. In particular, reject it if the smaller units merely move time from wait into root post/progress, if the increased 32 or 64 collective units raise startup cost, or if final barrier imbalance returns. Prefer the 2048-column/roughly-80-MiB candidate first because it halves the communication unit while adding only one extra collective per panel; the 1024-column/roughly-40-MiB candidate is the more aggressive fallback.

## Validation contract

For every candidate, report: command-line knobs, rank binding, block/depth geometry, MPI-max timed total, wait/progress/compute buckets, progress completions, ready-before-Wait ratio, effective bandwidth, and numerical check result. Reject any candidate that changes FP64 results, `C[q][t][s]` indexing, dimensions, input/output layout, or the timed-region boundary. Disable `TC_PROFILE` only for the final scored run, never while diagnosing overlap.

## References

Load [case-evidence.md](references/case-evidence.md) for the captured profile, source mapping, prior attempt, and the HPCKit/manual page anchors used for the recommendations.
