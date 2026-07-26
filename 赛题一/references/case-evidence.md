# Case evidence and validation record

## Completed communication experiments

The following were run with the same rank placement and FP64 input/output contract and produced no useful runtime/progress improvement:

- `UCG_PLANC_UCX_NPOLLS=3,8,16,32`.
- `UCG_PLANC_UCX_IBCAST_ATTR=I:4,9,10,11,12,13,14`.
- `UCX_TLS=sm,rc_x` and the `--mca coll ^ucg` comparison.
- `MPI_PROGRESS_BATCH_TILES=16,32,64`.
- `BCAST_SB_TILES=32,64,128` and prefetch depth 2,4,8.

The profile remained characterized by zero useful `MPI_Testsome` completions and a zero ready-before-Wait ratio. These are negative results, not recommended defaults. Restore `BCAST_SB_TILES=64` and depth 4 as the neutral baseline until structural progress ownership changes.

## HBM verification procedure

The target-only diagnostic build defines `VERIFY_HBM_PLACEMENT=1`. In the HBM allocator helper it calls:

```cpp
kupl_hbw_verify(ptr, bytes, KUPL_HBW_TOUCH_PAGES)
```

Interpret `KUPL_IS_HBW_MEMORY` as verified HBM, `KUPL_IS_NOT_HBW_MEMORY` as DDR/mixed placement, and `KUPL_HBW_VERIFY_ERROR` as an unavailable or invalid verification. Record rank, CPU, expected HBM node, allocation size, and result. The page-touch flag deliberately perturbs allocation timing; rebuild with `VERIFY_HBM_PLACEMENT=0` for scored runs.

This verification could not be executed in the current Windows workspace because `mpirun`, `numactl`, `kupl.h`, and `libkupl` are not installed here. The target build/run paths are documented in `make.sh` and `run.sh`; the actual HBM result remains pending execution on Kunpeng HPCKit.

## HBM result received from the offline target

`profilenew` confirms that the verification completed successfully on the target machine. Every printed allocation returned `HBM(1)`. CPU IDs 305/343/381/419/457/495/533/571 paired with expected HBM nodes 24/25/26/27/28/29/30/31. Checked sizes include roughly 19.53 MiB, 20 MiB, 100 MiB, and 200 MiB. No DDR/mixed placement or verification error appears.

This supersedes the earlier pending status: HBM locality is confirmed and must not be treated as the cause of the exposed MPI wait.
