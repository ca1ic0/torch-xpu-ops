# Mirror ONEMKL FFT semantics in the CPU fallback path

## Summary

`USE_ONEMKL_XPU=0` builds (e.g. the dpclang CI job) fall back to the CPU MKL
FFT, but the `#else` branches of `src/ATen/native/xpu/SpectralOps.cpp` routed
`self.to(kCPU)` straight into `native::_fft_{c2c,c2r,r2c}_mkl`:

- CPU MKL rejects Half/BFloat16/ComplexHalf inputs — 10 of the 11 failing
  `test/regressions/test_fft_out.py` cases fail with "MKL FFT does not
  support tensors of type Half or BFloat16" (the bf16 promotion case already
  fails in the functional `aten::_fft_r2c` call).
- An empty dim list reached the CPU impl, which asserts the list is
  non-empty — "ArrayRef: attempted to access back() of empty list".

The `USE_ONEMKL_XPU` path (`xpu/mkl/SpectralOps.cpp`) already handles both:
low-precision inputs are promoted via `impl::promote_fft_input` (defined in
`sycl/FFTKernelFunctor.cpp`, compiled in every configuration), and an empty
dim list short-circuits to a clone.

This mirrors those semantics in the `#else` branches:

- empty dim → `self.clone()` (functional) / functional-result-then-copy
  (`out=`, the documented out= contract);
- promote low-precision inputs before the CPU transform;
- complex-half: CPU transform unnormalized → cast back to the low-precision
  dtype → normalize (cast-then-normalize, matching `_fft_c2c_mkl` /
  `_fft_c2r_mkl`); r2c normalizes at transform precision and casts after,
  matching `_fft_r2c_mkl`;
- out dtype mapping identical to the ONEMKL wrappers (half → complex half,
  bfloat16 → complex float).

The routing is configuration-conditional, not compiler-conditional — any
`USE_ONEMKL_XPU=0` build takes the same path, verified with a DPC++ build
reconfigured with `-DUSE_ONEMKL_XPU=OFF`.

Fixes #6483.

## Testing

A770 (DG2), DPC++ build reconfigured with `-DUSE_ONEMKL_XPU=OFF` (the
routing is configuration-conditional, so DPC++ stands in for the dpclang
job):

Before (unpatched, same configuration) — the issue's signatures
reproduced verbatim:

```
_fft_r2c half        -> RuntimeError: MKL FFT doesn't support tensors of type: Half
_fft_r2c bfloat16    -> RuntimeError: MKL FFT doesn't support tensors of type: BFloat16
_fft_r2c.out dim=[]  -> RuntimeError: ArrayRef: attempted to access back() of empty list
```

After (patched):

- `_fft_r2c` half → **complex32**, bf16 → **complex64** (the ONEMKL
  dtype contract); the half result is **bit-identical** to the public
  wheel's GPU oneMKL path (maxdiff 0.0);
- `_fft_r2c.out` with `dim=[]` → resize+copy, `out is result`, values
  equal the input;
- `_fft_c2c` / `_fft_c2r` fp32 with normalization match CPU references;
- `test/regressions/test_fft_out.py -k "empty_dim or dtype_promotion"`:
  4 passed; the single failure is the float64 parametrization, which
  aborts at fp64 tensor creation on DG2 (device lacks the fp64 aspect —
  environment, unrelated; passes on CI/BMG).

The 7 complex32-input cases (`test_fft_half_normalization` ×4,
`test_fft_out_casts_from_the_functional_result_dtype` ×3) construct
complex32 tensors via XPU-side casts in test setup, which require the
fp64 aspect DG2 lacks — they abort before reaching the FFT op and verify
on CI/BMG instead. The fix only casts to complex32 on the CPU followed
by a plain H2D copy, which works on DG2 (shown by the r2c half probe).
