# Skip fp64 test cases that cannot run on devices without the fp64 aspect

For #6888 (bucket 3 of 3: the 176 "Required aspect fp64 is not supported" failures)

## Problem

Recent Intel driver stacks no longer expose the `fp64` aspect on Arc A770 / DG2
(`torch.xpu.get_device_properties(0).has_fp64 == False`), so every double-precision
kernel launch fails with `RuntimeError: Required aspect fp64 is not supported on the
device`. The op_regression / op_extended suites contain 176 test cases that use fp64
dtypes and therefore hard-fail on such devices (#6888 category 3).

Reproduced on a local Arc A770 (Linux, torch 2.17.0.dev20261225+xpu):
`torch.zeros(3, dtype=torch.float64, device="xpu")` succeeds (allocation needs no
fp64 kernels), but any fp64 compute kernel fails with exactly that error, e.g.:

* `test/regressions/test_nextafter.py` — the 3 fp64 dtype-config rows
* `test/regressions/test_maximum_minimum_signed_zero.py::test_signed_zero_xpu_float64`
* and analogously across the 26 regression files + extended/opinfo files that
  exercise fp64

## Fix

Add `test/conftest.py` with a `pytest_runtest_makereport` hook that converts a test
failure into a skip **only** when

1. the default XPU device does not expose the fp64 aspect, and
2. the call-phase failure carries exactly
   `Required aspect fp64 is not supported` (message match walks `__cause__`/`__context__`).

On devices that do expose fp64 (PVC, BMG, older DG2 stacks) the device check keeps the
hook fully inert, so CI on B580/BMG/PVC runners is unchanged. The `launch_test` runner
invokes pytest with the repo root as rootdir, so a single conftest at `test/` covers
`test/regressions` (op_regression) and `test/xpu` (op_ut / extended) suites.

## Verification (Arc A770, Linux, torch 2.17.0.dev20261225+xpu)

Before: `pytest test/regressions/test_nextafter.py` → 3 FAILED with
`Required aspect fp64 is not supported on the device` (the exact cases listed in #6888).
After: 3 SKIPPED with the explicit reason. `test_maximum_minimum_signed_zero.py`
goes from 4 FAILED (3 real #6252-era failures + 1 fp64) to `3 passed, 1 skipped`
on the current nightly, and the fp32/fp16/bf16 results are untouched.

## Notes

* #6888's other two buckets are not addressed by this change and are characterized
  separately: (1) 30 `UR_RESULT_ERROR_OUT_OF_HOST_MEMORY` cases appear cumulatively
  during long pytest processes (kernel-module JIT/bundle host-memory growth;
  a 6-file batch on A770 aborts inside `libze_intel_gpu` malloc via
  `and_kernel -> get_kernel_bundle` while each file passes standalone), and
  (2) `test_rand.py::test_random_numel_near_int32_max` wedges the A770 driver
  (`UR_RESULT_ERROR_DEVICE_LOST`) reproducibly while B580 passes the same op.
