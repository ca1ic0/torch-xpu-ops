# Compute fp16/bf16 `sigmoid_backward` in `opmath_t`, round once

Fixes #6508

## Summary

`SigmoidBackwardFloatFunctor` in `src/ATen/native/xpu/sycl/BinaryMiscBackwardOpsKernels.cpp` returned `a * (scalar_t(1.) - b) * b`, evaluating the whole `grad * (1 - out) * out` chain in `scalar_t`. For `float16`/`bfloat16` the result is rounded after every multiply. Upstream requires reduced-precision `sigmoid_backward` to be computed in float and rounded once:

- CPU was fixed in pytorch/pytorch@d5289c62 ("[CPU] Compute fp16 sigmoid_backward in float", #207510, landed), which also added `test_sigmoid_backward_reduced_precision` — a device-generic exact-comparison test (`atol=0, rtol=0`, 1027 elements, `@dtypes(torch.half, torch.bfloat16)`).
- The CUDA follow-up pytorch/pytorch#207780 is still open, and nothing covers XPU: the XPU kernel lives in this repository.

This PR aligns the functor with the `TanhBackwardFunctor` pattern already in the same file (PR #3043 did the same for `tanh_backward`): upcast both operands to `at::opmath_type<scalar_t>`, multiply, cast back once. fp32/fp64 and the complex functor are untouched.

## Root cause

`grad * (1 - out) * out` in fp16: `1 - out` itself rounds to the fp16 grid, then each of the two multiplies rounds again — three roundings instead of one. 313/1027 fp16 and 304/1027 bf16 results differ by one ulp from the once-rounded float product (counts match the issue exactly, reproduced on A770). The same counts differ from an independent fp64 reference rounded once, i.e. the XPU result is wrong against the exact product, not just against a float reference.

## Evidence (before → after, A770, self-built torch 2.16.0a0+d0f2af8 with this patch)

```
torch.float16:  313/1027 differ from float-computed reference → 0/1027
torch.bfloat16: 304/1027 differ from float-computed reference → 0/1027
  e.g. idx 2: grad=-2.64453125 out=0.468994140625 actual=-0.6591796875 expected=-0.65869140625 (before)
```

## Testing

- `test/regressions/test_sigmoid_backward.py` (new): the upstream test verbatim (exact comparison, 1027 elements) plus a saturated-output variant (`out` clamped to `[1e-4, 1-1e-4]`, where `1 - out` loses the most precision in `scalar_t`). 2/2 pass on A770 with the patched build (both fail before).
- Upstream `test_unary_ufuncs.py` (current main, `allow_xpu=True`, containing `test_sigmoid_backward_reduced_precision`) deployed on the verification machine:
  - `test_sigmoid_backward_reduced_precision_xpu_float16`: **PASSED**
  - `test_sigmoid_backward_reduced_precision_xpu_bfloat16`: **PASSED**
  - Negative control: `..._cpu_float16` FAILS on the same machine because the local torch tree predates the CPU fix d5289c62 — i.e. the test does catch the scalar_t chain, and only the opmath implementations pass it.

## Notes for reviewers

- When the upstream test reaches the XPU CI (only CUDA is marked `@expectedFailureCUDA` upstream), it will fail on unpatched main; this PR makes XPU pass it ahead of that.
- This is the third instance of the same reduced-precision pattern in this file's family (`tanh_backward` #3043, CPU `sigmoid_backward` #207510, CUDA `sigmoid_backward` #207780); the fix is deliberately identical in shape to #3043.
