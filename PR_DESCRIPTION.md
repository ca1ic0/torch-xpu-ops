# Fix complex32 vector_norm dropping imaginary components (#5978)

https://github.com/intel/torch-xpu-ops/issues/5978

## Summary

`torch.linalg.vector_norm` on a `complex32` (ComplexHalf) XPU tensor returned
the norm of the real components only: `vector_norm([1+2j, 3+4j])` gave
`3.162109375` (sqrt(10)) instead of `5.477225575` (sqrt(30)). The complex64
control was correct on XPU and CPU was correct for both.

## Root cause

`norm_launch_kernel` / `powsum_launch_kernel` in
`src/ATen/native/xpu/sycl/ReduceNormKernel.cpp` selected their `at::Half`
fast path from the **output** dtype alone:

```cpp
if (iter.dtype(0) == kHalf) {
  return norm_kernel_xpu_impl<at::Half, float>(iter, ord);
}
```

The norm of a complex32 tensor has a float16 output, so this branch was taken
and the kernel read each 4-byte `c10::complex<at::Half>` element as a single
`at::Half` — i.e. only the real part. `powsum_launch_kernel` has the identical
branch. The trailing `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES` does not cover
`kComplexHalf`, so complex32 never reached the generic complex-capable path.

## Fix

Dispatch complex32 inputs to the generic reduce path (float accumulation,
`out_t = at::Half` matching the actual output buffer) **before** the
output-dtype fast paths:

```cpp
if (iter.input_dtype() == kComplexHalf) {
  return norm_kernel_xpu_impl<c10::complex<at::Half>, float>(iter, ord);
}
```

in both `norm_launch_kernel` and `powsum_launch_kernel`. Instantiating the
reduce ops with `scalar_t = c10::complex<at::Half>` needs one support change
in `SharedReduceOps.h`: `std::abs` has no overload for `c10::complex<c10::Half>`
(`std::complex` cannot hold `c10::Half`), so a new `abs_for_norm` helper
widens that input to `c10::complex<float>` before `std::abs`; every
pre-existing instantiation keeps taking `std::abs` unchanged.

## Validation (B580, torch 2.17.0.dev20261209 wheel → patched build)

- before: `vector_norm([1+2j, 3+4j], c32) = 3.162109375` (real-only, bug)
- after:  `= 5.4765625 == sqrt(30)` in fp16, bit-matching CPU for ords
  {0, 0.5, 1, 2, inf} and dim-wise norms
- `test/regressions/test_vector_norm_complex32.py` (new): 3 tests green

## Upstream context

Reported for CUDA as pytorch/pytorch#202941 (open); CPU is correct. The fix
uses the same generic reduce path complex64/128 already take.
