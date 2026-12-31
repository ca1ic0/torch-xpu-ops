# Register `_cholesky_solve_helper` for XPU to stop order-dependent warning-count failures

**Issue:** https://github.com/intel/torch-xpu-ops/issues/7033 (also explains the fp32 flap in #7014)
**Branch:** `fix/cholesky-solve-helper-xpu` (based on upstream `main` @ c0e09a4a8)
**Hardware verified:** Intel Arc B580 Graphics (BMG)

## Summary

`test_cholesky_solve_out_errors_and_warnings_xpu_complex64` asserts that
`torch.cholesky_solve(b, a, out=out)` with a wrongly-shaped `out=` emits
**exactly one** warning (the out-resize). On XPU it fails whenever the test
is the **first** `cholesky_solve` caller in the process, because the extra
warning

```
UserWarning: The operator 'aten::_cholesky_solve_helper on the XPU backend
is falling back to run on the CPU.
```

is emitted **once per process** by the generic XPU→CPU fallback
(`XPUFallback.cpp`). Subsequent calls in the same process emit only the
resize warning, so the test outcome depends on test order/shard
composition — which is why the [Bug Skip] window attributed it to a
pytorch-only change while torch-xpu-ops stayed at `9313f5029`, and why the
fp32 sibling (#7014) flapped between 12-29 and 12-30.

## Root cause chain

1. `cholesky_solve` decomposes into `aten::_cholesky_solve_helper`
   (potrf+potrs in one LAPACK call). XPU has no native kernel for it —
   oneMKL potrs is not wired up yet (same TODO family as
   `cholesky_kernel_xpu`'s "Use oneMKL potrf once XPU cholesky support is
   added") — so the op sits in the generic fallback list
   (`XPUFallback.cpp:349`).
2. The generic fallback warns once-per-process on the first call
   (`xpu_fallback_impl`).
3. The upstream test counts warnings in `warnings.catch_warnings(record=True)`
   → 2 in a fresh process, 1 after any earlier cholesky_solve call.

Probe (fresh process, complex64 on B580):

| call | warnings |
|---|---|
| 1st `cholesky_solve` | 2 (fallback + resize) |
| 2nd / 3rd | 1 (resize) |

`linalg_cholesky` complex64 itself does **not** trigger the generic fallback
(it goes through the registered `cholesky_stub` → CPU roundtrip with its own
`TORCH_WARN_ONCE` "(temporary)" hint), which is why only `_cholesky_solve_helper`
is involved.

## Fix

- Remove `_cholesky_solve_helper` from the generic fallback list.
- Register a native XPU dispatch that runs on CPU exactly like the generic
  fallback did (silent CPU roundtrip), mirroring the existing
  `cholesky_kernel_xpu` pattern.

Behavior is unchanged (the composite `cholesky_solve` stays CPU-backed until
oneMKL potrs lands); only the process-lifetime warning is removed, making the
upstream warning-count assertion deterministic in any test order.
`PYTORCH_DEBUG_XPU_FALLBACK=1` still reports the remaining generic fallbacks.

## Verification (B580)

- Fresh-process probe: 1st `cholesky_solve` now emits **1** warning (resize
  only), 2nd/3rd also 1.
- `pytest test/test_linalg.py -k
  test_cholesky_solve_out_errors_and_warnings_xpu_complex64` in a fresh
  process: **passes** (was failing before the fix).
- Functional check: `cholesky_solve` complex64 results still match CPU.
