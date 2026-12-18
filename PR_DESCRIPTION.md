# PR: Accumulate histogram in fp32 for half/bfloat16 outputs

Fixes intel/torch-xpu-ops#6741

## Summary

`torch.histogram`, `torch.histogramdd` and `torch.histc` accumulated counts and
weighted sums directly into the half/bfloat16 output tensor with per-accumulation
`atomicAdd` rounding. Each atomic add rounds to the 8-bit-mantissa output dtype,
so hardware-dependent atomic orderings shift bin values run-to-run and far beyond
test tolerances. Both histogram SYCL kernels (`histogramdd_kernel`, PARALLEL_SEARCH
and `histogramdd_linear_kernel`) now accumulate into an fp32 scratch buffer and
round once when copying back into the reduced-precision output.

## Root cause

`src/ATen/native/xpu/sycl/HistogramddKernels.cpp` ends both kernels with a global
`atomicAdd((sycl_global_ptr<scalar_t>)(hist + hist_idx), value)` where `scalar_t`
is the output dtype (== weight dtype when weights are given). For bfloat16/fp16
every accumulation is rounded to the reduced dtype:

- bf16 has 8 mantissa bits, so the sum of a bin's weights carries a relative error
  of order `sqrt(N) * 2^-8`, and the value depends on the non-deterministic atomic
  ordering (unlike a fixed sequential order, at least the error is reproducible).
- The same per-add rounding applies to unweighted counts: bf16 counts stop being
  exact past 256 (a bf16 atomicAdd of 4096 elements reported ~256).

The issue's diagnosis (unordered `atomicAdd` over weights) is confirmed; the
additional observation here is that the ordering itself is only half the problem —
per-accumulation reduced-dtype rounding is what turns ~fp32-level jitter
(1e-6 relative) into >1% errors.

## Before/after (BMG B580, torch 2.17.0a0+git8887a55 + txo patch, 8 reruns each)

| Case | before: run-to-run mismatches | before: worst abs diff / err vs fp64 ref | after: run-to-run mismatches | after: worst abs diff / err vs fp64 ref |
|---|---|---|---|---|
| bf16, N=125, bins=1 (official test_redispatch sample shape) | 8/8 | 0.156 abs / 1.0% | **0/8 (bit-identical)** | 0 / 0.096% |
| fp16, N=125, bins=1 | 8/8 | 0.043 abs / 0.076% | **0/8** | 0 / 0.018% |
| bf16, N=4096, bins=1 | 8/8 | 13.5 abs / 3.6% | **0/8** | 0 / 0.046% |
| fp16, N=4096, bins=1 | 8/8 | 1.44 abs / 0.77% | **0/8** | 0 / 0.028% |
| bf16, N=4096, bins=16 | 8/8 | 1.25 abs | **0/8** | 0 |
| histogramdd bf16, N=125, bins=1 | 6/8 | - | **0/8** | - |
| bf16, N=4096, bins=1, unweighted counts | ~256 instead of 4096 | - | exact 4096 | - |
| float32 / float64 | unchanged (fp-level jitter, CUDA parity, within official tolerances) | | unchanged | |

## Test

- New `test/regressions/test_histogram_weighted_reduced_dtype.py` (5 tests): the
  official `test_redispatch` sample shape for bf16/fp16, 4096-collision stress,
  histogramdd PARALLEL_SEARCH path, unweighted bf16 count exactness. All PASS on
  B580.
- Official `test/test_reductions.py -k "histc or histogramdd"`: 33+1 tests PASS
  on XPU (float32/float64 paths unchanged).
- The upstream test enablement for the failing cases
  (`test_overrides.test_redispatch_histogram_xpu_{bfloat16,float16}`) is still in
  flight (pytorch/pytorch#206855 / #206852, open); the regression test replicates
  its criterion (two runs compared with `assertEqual`) plus fp64-reference
  accuracy.

## Notes

- `alertNotDeterministic("histogramdd_xpu_kernel_template")` is kept: fp32
  atomic accumulation remains order-dependent (run-to-run bit-equality is not
  guaranteed in general, though it was observed on all reduced-precision cases
  above); matching CUDA, `torch.use_deterministic_algorithms(True)` still alerts.
- float/double outputs intentionally keep direct accumulation (no behavioral
  change, CUDA parity).

By submitting this PR I confirm the FM-related aspects have been considered:
the change only affects kernel-side accumulation precision/dtype, no ABI or
API change.
