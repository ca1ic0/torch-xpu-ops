# Unify the mixed-dtype strided elementwise path with the unrolled kernel

Fixes #6334

## Summary

`atan2(float32, bfloat16)` on XPU returns different results depending on
whether the float32 input is contiguous or strided: for every size >= 512,
~3% of elements differ by one float32 ulp between `atan2(x, y)` and
`atan2(x_nc, y)`. `test_cuda.py::TestCuda::test_mixed_dtype_binary_remainder_sizes`
(newly enabled for accelerators upstream by pytorch#206223) requires exact
equality and fails on BMG.

## Root cause

The dynamic-casting branch of `gpu_kernel_impl` (Loops.h) dispatches on layout:

| inputs | kernel |
|---|---|
| mixed dtype, contiguous | `UnrolledElementwiseKernel` + `LoadWithCastFP`/`StoreWithCastFP` |
| mixed dtype, strided | `LegacyKernelWithCastScalarFunctor` + `launch_legacy_group_range_kernel` |

Both instantiate the same `Atan2Functor<float>` (`sycl::atan2`), but they are
**different kernel templates**: with `-ffp-contract=fast` the inlined `atan2`
arithmetic can be contracted differently in each instantiation. On Arc Pro
B65 the legacy instantiation rounds differently for ~3% of elements
(max 1 ulp; also slightly farther from a float64 reference, 2.71e-7 vs
2.63e-7), which is exactly the one-ulp layout dependence the test rejects.
(The reporter verified 12 other mixed-dtype ops are bit-identical between
layouts — the divergence is per-instantiation codegen luck, not a formula
difference.)

## Fix

Route the non-contiguous dynamic-cast case through `launch_unrolled_kernel`
with real input/output offset calculators (`make_input_offset_calculator` /
`make_element_offset_calculator<1>`, both already used by the nocast
broadcast vectorization path) and the same `LoadWithCastFP`/`StoreWithCastFP`
or `LoadWithCast`/`StoreWithCast` loaders used for the contiguous case.

Both layouts now share the same kernel skeleton and loader machinery,
mirroring CUDA's design where every non-vectorized elementwise launch
funnels through one kernel; the only remaining instantiation difference is
the offset calculator itself (integer addressing, empirically not part of
the divergence). This also deletes the structurally divergent legacy
instantiation rather than trying to tune its codegen.

`LegacyKernelWithCastScalarFunctor`, `ElementwiseGroupRangeKernel` and
`launch_legacy_group_range_kernel` become dead code and are removed.

## Validation (Arc A770 / Linux, DPC++ nightly-2026-11-29 at the txo build
flags `-O2 -ffp-contract=fast`, patched Loops.h compiled into a standalone
harness linked against the torch 2.16 nightly wheel)

- **Layout bit-identity battery: 122/122 pass.** 11 binary functors
  (atan2, hypot, copysign, nextafter, pow, add, sub, mul, div, fmax,
  plus atan2 with the strided operand swapped) x {f32 x bf16, f32 x fp16}
  x sizes {31, 63, 512, 4096, 16385}, contiguous vs `[::2]`-strided, plus a
  2D strided-view + broadcast case — all NaN-aware bit-identical, with the
  2D case correct vs a CPU reference (max err 2.4e-7).
- The issue's exact predicate (`atan2(x, y) == atan2(x_nc, y)`, f32 x bf16):
  0 mismatches at n=4096 and identical max error vs a float64 reference for
  both layouts.
- A770 does not reproduce the original B65 mismatch with the nightly wheel's
  kernels either (0/4096) — the divergence is compiler/target-specific
  codegen, which is why the fix removes the second instantiation instead of
  tuning either one. BMG CI (op_ut) is the reference for the reported
  failure itself.
- Note: the full pytorch source-build verification could not be completed in
  this environment (see issue tracker analysis for the build-env saga); the
  standalone harness compiles the patched header with the real toolchain
  and drives the real `TensorIterator` + `gpu_kernel` path end to end.
