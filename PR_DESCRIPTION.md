# Fix `_foreach_pow_` scalarlist fastpath to match `Tensor.pow_` semantics

Fixes https://github.com/intel/torch-xpu-ops/issues/6997

## Summary

`_foreach_pow_`/`_foreach_pow_` with a TensorList + ScalarList input (the foreach
"fastpath") produced results that disagree with per-tensor `Tensor.pow_(scalar)`
for `complex64` tensors, failing the upstream parity test
`TestForeachDeviceXPU::test_parity__foreach_pow_fastpath_inplace_xpu_complex64`
(3/89401 elements mismatched, greatest relative diff 1.4e-6 vs 1.3e-6 allowed).

## Root cause

The per-tensor reference `Tensor.pow_(scalar)` (`pow_tensor_scalar_kernel`) special-cases
particular exponents, while the foreach scalarlist fastpath routed *every* element through
the generic log/exp-based `pow_`:

| exponent | per-tensor `Tensor.pow_(scalar)`                | foreach fastpath (before)   |
|----------|--------------------------------------------------|-----------------------------|
| `2`      | `base * base` (`PowImplUnaryFunctor1`)          | `c10_complex_math::pow`     |
| `3`      | `base * base * base` (`PowImplUnaryFunctor2`)   | `c10_complex_math::pow`     |
| `-2`     | `1.0 / (base * base)` (`PowImplUnaryFunctor3`)  | `c10_complex_math::pow`     |
| `0.5 / -0.5 / -1` | `sqrt_kernel` / `rsqrt_kernel` / `reciprocal_kernel` | `c10_complex_math::pow` |
| other    | generic `pow_` (polar form)                      | generic `pow_` (same)       |

For complex tensors with large magnitude (|x| up to ~1.6e5 in the test), the polar-form
`exp(b * log(x))` accumulates float32 rounding drift that exceeds the parity tolerance,
while direct multiplication is bitwise stable. Integer exponents 1..10 and the mixed
scalar list `[1, 2.0, 3.0+4.5j, 3.0, ...]` used by the test's sample generator hit the
`2`/`3` special cases, so the fastpath diverged from the slowpath reference.

The tensor-list fastpath (`pow(TensorList, TensorList)`) is intentionally left untouched:
per-tensor `pow(Tensor, Tensor)` has no special-casing, so the plain generic `pow_` there
is already the matching semantics.

## Fix

* `ForeachFunctors.h`: add `power_scalarlist_functor` mirroring the per-tensor
  special-cased exponents with bitwise-identical expressions (including the
  `1.0 / (a * a)` double promotion of `PowImplUnaryFunctor3`, and the floating-point-only
  sqrt/rsqrt/reciprocal cases that `pow_tensor_scalar_kernel` routes to dedicated kernels).
* `UnaryFractionKernels.h`: expose `reciprocal_wrapper` (numpy-compatibility extreme-case
  handling) so the foreach path reuses the exact same reciprocal semantics as
  `reciprocal_kernel`; the local definition in `UnaryFractionKernels.cpp` is removed.

## Verification (Arc B580, torch 2.17.0a0+git812f119, txo main 9313f5029 + this fix)

* Issue reproducer: before `max abs diff = 2289.7`, after **0.0 (bitwise equal)**.
* Upstream tests on XPU: `test/test_foreach.py -k pow`: **135 passed** (previously failing
  `test_parity__foreach_pow_fastpath_inplace_xpu_complex64` included).
* Full `test/test_foreach.py` on XPU: **3853 passed, 37 skipped, 0 failed** (no regression
  from the shared `reciprocal_wrapper` move).
