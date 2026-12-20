# [XPU] tanh_backward: use explicit fma so every code path produces identical bits

Fixes intel/torch-xpu-ops#6779 (`test_tanh_backward_layout_invariance_xpu_float32` / `_float64`, labels: new_case_failure, skipped_bmg).

## Problem

pytorch#210175 added `test_tanh_backward_layout_invariance` (TestUnaryUfuncsXPU), which
compares `torch.ops.aten.tanh_backward` on an unaligned 1D slice against the aligned
result with `atol=0, rtol=0`. On XPU the test fails (first seen in the 2.17.0a0+git7aac8ba
nightly / torch-xpu-ops 5d302060, CI hw BMG):

- float32: 654/8223 elements differ, max abs diff 2.38e-07, max rel 5.37e-06
- float64: fails the same way (CI log)

Only the alignment assertion fails; the non-contiguous vs contiguous and single-row
assertions in the same test pass.

## Root cause

`TanhBackwardFunctor` computed `a0 * (opmath_t{1} - b0 * b0)` with plain mul/sub.
For a contiguous iterator the XPU binary loop calls `launch_vectorized_kernel` with
`vec_size = memory::can_vectorize_up_to(...)` (`src/ATen/native/xpu/sycl/Loops.h`,
`gpu_kernel_impl_nocast`), and `can_vectorize_up_to` (`MemoryAccess.h`) picks the width
purely from pointer alignment, taking the minimum over output and inputs:

- all pointers 16/8/4B-aligned (freshly allocated 1D tensors) -> 8-wide (fp32) / 2-wide
  (fp64) vectorized instantiation
- contiguous but 4-byte-aligned pointers (`grad_1d[1:]`) -> vec_size = 1 instantiation of
  the same kernel template

The functor body is the same source in both instantiations, but the device compiler
contracts `1 - b0*b0` plus the outer multiply into an FMA in the wide instantiation and
not (uniformly) in the vec_size=1 one, so the same logical input rounds differently
depending on alignment: ~7-8% of elements differ by 1-2 ulp. The strided/non-contiguous
paths already matched the wide path bitwise, which is why the other assertions in the
test pass.

## Fix

Mirror the upstream CUDA change from pytorch#210175 — compute `1 - out²` with an explicit
`std::fma(-b0, b0, opmath_t{1})`. The explicitly fused operation has a single, defined
rounding sequence that every instantiation shares, which restores bitwise layout
invariance without a performance cost (one FMA replaces one mul+sub pair).

```cpp
// Use explicit fma so vectorized and non-vectorized kernels match
// (mirrors pytorch#210175).
return static_cast<scalar_t>(a0 * std::fma(-b0, b0, opmath_t{1}));
```

Complex dtype is untouched (matches upstream, which only changed the real-type path).

## Verification (BMG B580, pytorch 8887a55 tree + this fix)

- Repro of the official test criteria (verbatim shapes from pytorch@7aac8ba):
  before — fp32 594/8223 mismatch, max abs 1.19e-07; fp64 657/8223, max abs 4.4e-16.
  after — **0/8223 for both dtypes**, all four assertions bitwise-equal.
- 20 seeds x {fp32, fp64} on the official geometry: 0 failures.
- Sizes 7..4097, aligned vs unaligned vs strided(offset-calculator) vs non-contiguous:
  bitwise identical everywhere.
- fp16/bf16 unchanged: still exact vs the float-opmath eager formula `g*(1-y*y)` (atol=0).
- Determinism: 10 repeated calls bitwise identical.
- Perf (median of 300, warmup 30):

| shape / dtype        | before (mul+sub) | after (fma) |
|----------------------|------------------|-------------|
| (4096,4096) float32  | 512.70 us        | 512.62 us   |
| (4096,4096) float64  | 1016.84 us       | 1017.64 us  |
| (8223,) float32      | 7.16 us          | 7.20 us     |

No regression within noise.

## Reproducer

`issue-6779/repro_6779.py` in the processing repo (mirrors the four official assertions
and prints per-path mismatch counts).
