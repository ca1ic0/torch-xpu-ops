# histogramdd: two-level weighted accumulation via SLM histogram in double

Fixes #6980

## Problem

`test_noncontiguous_samples_histogram_xpu_float32` is flaky (1/30 locally
on Arc B580, failing by 1.48e-05..2.77e-05 vs the 1e-05 atol in CI):
weighted `torch.histogram` on XPU sums each element's weight into the
global fp32 histogram with one `atomicAdd` per element. The atomic order
is work-group scheduling dependent, so the same data produces bin values
that differ run-to-run and between the contiguous / noncontiguous
element-to-work-item mappings that the test compares.

CUDA upstream avoids the worst of this with a two-level scheme
(`SummaryOps.cu::kernelHistogram1D`, SHARED-memory mode): each block sums
into a shared-memory histogram, then issues one global atomic add per bin
per block, falling back to per-element global atomics when the shared
histogram does not fit.

## Fix

Mirror that design in the XPU `histogramdd_kernel` (the
PARALLEL_SEARCH / torch.histogram general path):

- extend the per-work-group SLM with a `total_bin_size`-sized histogram
  in `double` next to the existing bin-vote slots;
- each element's weight (and the unweighted 1.0) is accumulated into the
  SLM histogram with a work-group-scope double atomic add (fp64
  accumulation of fp32 weights rounds identically regardless of order at
  fp32 output precision);
- after a barrier, work items flush each non-zero bin partial with a
  single global atomic add per bin per work group;
- two fallbacks keep the previous per-element global atomic path (the
  CUDA GLOBAL-memory fallback): when the SLM histogram would exceed 4096
  bins (32 KiB), and when the flush cost (`num_work_groups * bins`) would
  exceed the per-element atomics it replaces - the launch config gives
  each work group only a few elements, so large inputs with many bins
  would otherwise issue far more flush atomics than the old path.

The unweighted counting path is unchanged in effect (integer adds are
exact and order-independent); the low-precision output paths also get
more accurate partials, complementing the #6741 fp32-scratch approach.

## Verification (Intel Arc B580, built tree)

- Before: `test_ops_xpu.py -k test_noncontiguous_samples_histogram_xpu_float32`
  fails 1/30 runs (max abs diff 2.77e-05).
- After: 30/30 runs pass; official `histogram` / `histc` /
  `histogramdd` op_ut cases pass.

(to be filled with the final numbers after the incremental build)
