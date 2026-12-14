# PR: Accumulate segment_reduce forward in opmath type

Fixes intel/torch-xpu-ops#6127
Also the same root cause as intel/torch-xpu-ops#6181/#6182
(fork branch refresh; those issues are assigned elsewhere)
Upstream reference: pytorch/pytorch#204079 (open, CPU+CUDA), pytorch/pytorch#204045 (CPU twin, open)

Note: this refreshes the November fork branch of the same name (based on
main from 2026-11-16, never merged upstream — which is why the bug is
still present); rebased onto current main (65e10d6f) and re-verified on
device (see Verification).

## Problem

`torch.segment_reduce` on XPU keeps its running reduction value in the input
dtype. For float16/bfloat16 `sum`/`mean`, once the partial sum passes the
dtype's integer-resolution limit (2^11 for fp16, 2^8 for bf16), adding 1.0
rounds back to the same value and the sum silently stops growing:

```
fp16  sum(4096 ones) = 2048.0   (expected 4096.0)
fp16  mean(4096 ones) = 0.5     (expected 1.0)
bf16  sum(4096 ones) = 256.0    (expected 4096.0)
bf16  mean(4096 ones) = 0.0625  (expected 1.0)
```

The defect is silent (no warning/error); max/min/prod are unaffected.
Reproduced on both Intel Arc B580 (source build) and Arc A770
(2.17.0.dev20261210+xpu wheel).

## Root cause

`segment_reduce_forward_kernel` (src/ATen/native/xpu/sycl/SegmentReduceKernels.cpp)
deduces the accumulator from the `scalar_t` initial value and never widens:
every partial sum is rounded back to Half/BFloat16 inside the loop, and the
mean division also happens in `scalar_t`. XPU has a single forward path behind
both `_segment_reduce_lengths_kernel` and `_segment_reduce_offsets_kernel`, so
one accumulator change covers both call forms.

## Fix

Mirror the upstream pytorch#204079 CUDA change: accumulate and divide in
`at::opmath_type<scalar_t>` and cast back once at the store.

- Kernel: new `accscalar_t` template parameter (a dependent alias such as
  `at::opmath_type<scalar_t>` must not appear in a SYCL free-function kernel
  signature; naming the type as an explicit template parameter is the
  established workaround). Data is widened via `static_cast<accscalar_t>`
  before the reduction branches; `std::max/min` now operate on the wider type;
  the final store is `static_cast<scalar_t>(initial_value)`.
- Host: `opmath_t initial_value` (`.to<opmath_t>()` for the user-supplied
  initial), passed to `segment_reduce_forward_kernel_impl<scalar_t, opmath_t>()`.
- Backward kernel untouched (the max/min tie-splitting defect is the separate,
  upstream-wide pytorch#201633; XPU stays aligned with CUDA/CPU there).

## Verification (B580 + A770)

Before (both devices: A770 wheel 2.17.0.dev20261210+xpu and B580 source
build): sum=2048/256, mean=0.5/0.0625 as above.

After fix (B580 source build, pytorch main 2026-12-07 +
torch-xpu-ops 65e10d6f + this patch):

- Reproducer: fp16/bf16 sum=4096.0, mean=1.0 exactly; max/min/prod
  unchanged.
- Battery: 30 seeds x {fp16, bf16} multi-segment random-length 2-D sum
  and the offsets form all bit-exact vs the fp32-computed reference;
  int32-lengths path and user-supplied initial (e.g. initial=1.0 over
  8192 ones -> fp16 8192, the correctly rounded value of 8193, identical
  to the fp32->fp16 reference) bit-exact.
- Official tests: test/test_segment_reductions.py — Ran 152 tests, OK
  (skipped=4), including all TestSegmentReductionsXPU cases.

## Reproducer

```python
import torch
lengths = torch.tensor([4096], device="xpu")
for dtype in (torch.float16, torch.bfloat16):
    data = torch.ones(4096, dtype=dtype, device="xpu")
    for reduction in ("sum", "mean"):
        print(dtype, reduction, torch.segment_reduce(data, reduction, lengths=lengths).item())
```
