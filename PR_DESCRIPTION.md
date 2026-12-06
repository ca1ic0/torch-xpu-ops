# Preserve the -0.0 mantissa sign in `torch.frexp` on XPU

Fixes #6008 (eager part)

## Summary

`FrexpFunctor` in `src/ATen/native/xpu/sycl/UnaryKernels.cpp` calls `sycl::frexp`,
which returns a **+0.0 mantissa for a -0.0 input**. C99 (and the CUDA libm used
by the CUDA kernel) define `frexp(±0) = (±0, 0)`, so the eager XPU kernel lost
the sign bit of the mantissa output.

This surfaced in upstream `test/inductor/test_cuda_repro.py::test_frexp_subnormal`
when enabled on XPU: the test compares eager vs. inductor-compiled frexp over the
`±0.0 / subnormals / smallest normal` bit patterns, and the **eager** side is the
defective one — `expected_mantissa.view(int32)` is `0x0` where the Triton side
(correctly) produces `0x80000000` at the `-0.0` element, i.e. the reported
`Greatest absolute difference: 2147483648 at index (7,)` (index 7 is `-0.0`).

## Root cause

```cpp
opmath_t mantissa = sycl::frexp(static_cast<opmath_t>(a), &exponent);
return {static_cast<scalar_t>(mantissa), exponent};
```

The Intel GPU implementation of `sycl::frexp` normalizes `-0.0` to `+0.0` in the
mantissa. Exponents are unaffected (verified: the eager exponent output matches
CPU over the whole special-value sweep), so the defect is exactly the lost sign
bit.

## Evidence

Wheel `2.17.0.dev20261205+xpu` on Arc B580 (identical on A770 with `dev20261201`),
eager `torch.frexp` vs CPU over `±0.0, subnormals, smallest normal`:

```
cpu mantissa bits: ... index(-0.0) = 0x80000000
xpu mantissa bits: ... index(-0.0) = 0x0            # sign lost
exp diff xpu-cpu: all 0
```

Upstream test essence reproduced on B580 (torch.compile, fullgraph):

```
fp32: eager m[-0.0]=0x0  compiled m[-0.0]=0x80000000          (bit diff 2**31, 1/14 mismatch)
fp64: eager m[-0.0]=0x0  compiled m[-0.0]=0x8000000000000000
exponent diff: 0 for both dtypes
```

Self-built torch (d0f2af8 + this patch) on Arc A770, before → after:

```
mantissa bitdiff vs CPU: [..., -2147483648 at -0.0, ...]  →  all zeros
exponent diff: all 0 (unchanged)
```

Reduced dtypes are affected identically (B580 wheel): `frexp(-0.0)` mantissa is
`0x0` on XPU vs `0x8000` on CPU for Half and BFloat16; the fix is generic
through `at::opmath_type`.

The second failing subtest of #6008, `test_emulate_precision_casts_promoted_lowp_cuda`,
does **not** reproduce on the current stack (B580, torch `2.17.0.dev20261205`,
triton-xpu 3.9.1: eager `inf` == compiled `inf`), so it is an inductor/triton-side
matter, not addressed here.

## Fix

Short-circuit zero inputs in the functor, returning the input itself (preserving
its sign bit) and an exponent of 0 — exactly the C99/CUDA contract:

```cpp
if (C10_UNLIKELY(static_cast<opmath_t>(a) == opmath_t(0))) {
  return {a, 0};
}
```

Non-zero inputs keep the existing `sycl::frexp` path, which matched CPU
bit-for-bit over the whole sweep (subnormals included).

## Testing

- `test/regressions/test_frexp_negative_zero.py` (new): the upstream test's
  bit-pattern sweep (`±0.0`, subnormals, smallest normal, both signs) for fp32
  and fp64, comparing mantissa **bit patterns** and exponents against CPU.
  Patched A770 build: `Ran 2 tests — OK (skipped=1)`; fp32 passes, fp64 skips
  on the fp64-aspect-less device. Unpatched B580 wheel: 2/2 fail (negative
  control).
- Official tests on the patched A770 build: `test_unary_ufuncs.py -k frexp`
  100/100 OK (16 skips); `test_ops.py -k frexp` errors are pre-existing
  environment failures (fp64 aspect + a dtypes-probe error that fails
  identically on stock wheels).
