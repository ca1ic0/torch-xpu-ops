# Bump version counter in XPU foreach in-place fastpath kernels

**Issue:** https://github.com/intel/torch-xpu-ops/issues/7011
**Branch:** `fix/foreach-inplace-version-bump` (based on upstream `main` @ c0e09a4a8)
**Hardware verified:** Intel Arc B580 Graphics (BMG)

## Summary

Every XPU foreach in-place fastpath launcher wrote results directly without
incrementing the version counter of the tensors it mutates. Consequences:

- autograd cannot detect that a tensor saved for backward was modified by an
  in-place `_foreach_*` op → silently wrong gradients instead of a RuntimeError;
- upstream `test/test_foreach.py` tightened `InplaceForeachVersionBumpCheck`
  from `assertGreaterEqual` to `assertGreater` (pytorch #211075, the same PR
  that fixed the CUDA fast paths for `_foreach_zero_`/`_foreach_lerp_`) and
  the strengthened check now fails on XPU: **264 `test_parity__foreach_*_fastpath_inplace`
  cases** in CI (#7011).

## Root cause

Probe on B580 (before the fix), version counter before → after the in-place call:

| op | version bump |
|---|---|
| 29 unary `_foreach_*_` (abs, sigmoid, expm1, floor, sign, acos, frac, …) | 0 → 0 ✗ |
| `_foreach_zero_` | 0 → 0 ✗ |
| `_foreach_{add,sub,mul,div,clamp_max,clamp_min,maximum,minimum}_.Scalar/.ScalarList` | 0 → 0 ✗ |
| same ops `_.ScalarTensor` (CPU 0-dim tensor → redirected to scalar kernel via `scalar.item()`) | 0 → 0 ✗ |
| `_foreach_addcdiv_/_addcmul_` with `.ScalarList` | 0 → 0 ✗ |
| `_foreach_lerp_` with `.Scalar` / `.ScalarList` | 0 → 0 ✗ |
| `.Tensor` overloads, `_foreach_copy_`, `_foreach_addcdiv_/_addcmul_` `.Scalar`, `_foreach_lerp_` `.Tensor` | 0 → 1 ✓ |

The OK paths already bump in
`ForeachBinaryOpListKernels.cpp` / `ForeachBinaryOpScalarTensorKernels.cpp` /
`ForeachPointwiseKernels.cpp` (scalar template) / the `_foreach_lerp_`-tensorlist
dispatch; the rest use launchers that never bump. Upstream CUDA bumps in every
in-place launcher (`ForeachUnaryOp.cu:94`, `ForeachBinaryOpScalar.cu:64`,
`ForeachBinaryOpScalarList.cu:65`, `ForeachBinaryOpScalarTensor.cu:92`,
`ForeachPointwiseOp.cu:71/175/204`, `ForeachTernaryOp.cu:89` + #211075 for
zero/lerp) — the XPU launchers were missing exactly those calls.

## Fix

Add `increment_version(...)` (helper already in `ForeachFunctors.h`) at the end
of every in-place fastpath launcher that lacked it, mirroring the CUDA layout:

| file | launcher(s) | ops covered |
|---|---|---|
| `sycl/ForeachUnaryKernels.cpp` | `foreach_unary_op_`, `foreach_tensor_zero_kernel` | 29 unaries, `_foreach_zero_` |
| `sycl/ForeachBinaryOpScalarKernels.cpp` | `foreach_binary_op_` | `.Scalar` + `.ScalarTensor`(CPU) overloads |
| `sycl/ForeachBinaryOpScalarListKernels.cpp` | `foreach_binary_op_` | `.ScalarList` overloads |
| `sycl/ForeachPointwiseKernels.cpp` | scalar-list pointwise template | `_foreach_addcdiv_/_addcmul_` `.ScalarList` |
| `sycl/ForeachTernaryKernels.cpp` | `foreach_lerp_scalar_kernel_`, `foreach_lerp_scalarlist_kernel_` | `_foreach_lerp_` `.Scalar`/`.ScalarList` |

Already-correct paths are untouched (no double-bump).

## Verification (B580)

- All 17 probed op/overload combos: version bump 0 → 1 after the fix.
- Autograd guard restored: in-place `_foreach_abs_` on a leaf saved for
  backward now raises `RuntimeError` on backward.
- `pytest test_foreach.py -k "fastpath"`: **2501 passed, 1 xfailed** on the
  fixed build.
