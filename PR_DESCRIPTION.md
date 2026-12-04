# Compute `torch.round(x, decimals=...)` scaling in `opmath_t` for fp16/bf16

Fixes #6509

## Summary

`round_decimals_kernel` in `src/ATen/native/xpu/sycl/UnaryFractionKernels.cpp` stored `10**|d|` as `scalar_t` and evaluated `a * ten_pow_decimals` / `a / ten_pow_decimals` in `scalar_t` before casting the product to `at::opmath_type<scalar_t>`. The CPU kernel (`aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`) computes the whole chain in `opmath_t`, and CUDA has the identical defect reported upstream in pytorch/pytorch#207727 (open).

This PR mirrors the CPU kernel exactly: `ten_pow_decimals` is stored and passed as `at::opmath_type<scalar_t>`, and `a` is cast before the scale / `rint` / divide chain. fp32/fp64 behavior is unchanged (`opmath_t` is identity there).

## Root cause

For `float16`:

- `decimals` with `|d| >= 5`: `static_cast<scalar_t>(std::pow(10, d))` overflows to `inf`; `a * inf` → `±inf`, `rint(inf)/inf` → `NaN`. Every output element is `NaN` while CPU returns the correct rounded value.
- `|d| in {2,3,4}`: `a * 10**d` overflows `65504` for moderate inputs → `±inf`, or mis-rounds when only the intermediate product rounds (fp16 mantissa).
- `bfloat16`: fewer overflow cases but the same double-rounding (intermediate product rounded to 8-bit mantissa before the final rounding).

The product was formed in `scalar_t` because `RoundDecimalsFunctor` kept `ten_pow_decimals_` as `scalar_t`; the pre-existing `static_cast<at::opmath_type<scalar_t>>(...)` only wrapped the already-rounded result, so it could not fix the overflow.

## Evidence (before → after, A770, self-built torch 2.16.0a0+d0f2af8 with this patch)

```
torch.float16  dec=  5 | CPU=[1.0, 0.125, -2.5, 0.0]        | XPU before=[nan, nan, nan, nan] | after=[1.0, 0.125, -2.5, 0.0]     | OK
torch.float16  dec= -5 | CPU=[0.0, 0.0, -0.0, 0.0]          | XPU before=[nan, nan, nan, nan] | after=[0.0, 0.0, -0.0, 0.0]       | OK
torch.float16  dec=  4 | CPU=[1.0, 7.0, 10.0, -8.5]         | XPU before=[1.0, inf, inf, -inf]| after=[1.0, 7.0, 10.0, -8.5]      | OK
torch.float16  dec=  3 | CPU=[1.0, 66.0, 100.0, -70.0]      | XPU before=[1.0, inf, inf, -inf]| after=[1.0, 66.0, 100.0, -70.0]   | OK
torch.float16  dec=  2 | CPU=[500.0, 656.0, 1000.0, -1000.0]| XPU before=[499.75, inf, inf, -inf] | after=[500.0, 656.0, 1000.0, -1000.0] | OK
torch.bfloat16 dec= -4 | CPU=[0.0, 9984.0, 9984.0, 19968.0] | XPU before=[0.0, 9984.0, 19968.0, 19968.0] | after=[0.0, 9984.0, 9984.0, 19968.0] | OK
```

All six cases from the issue now match CPU bit-for-bit.

## Testing

- `test/regressions/test_round_decimals.py` (new): the six cases from the issue + random 2048-element × 7-decimal sweep against the once-rounded float oracle + the upstream "large value" fp16 tensor (±13440 etc.) that used to produce `inf`. 6/6 pass on A770 with the patched build (6/6 fail before).
- Upstream `test_unary_ufuncs.py` (current main, `allow_xpu=True`) deployed on the verification machine:
  - `test_reference_numerics_{small,normal,extremal}_round_decimals_{0,3,neg_3}_xpu_{float16,bfloat16}`: all pass.
  - `test_non_contig_round_decimals_*_xpu_{float16,bfloat16}`: pass.
  - Remaining `round_decimals` failures are unrelated to this change: all `float64` variants abort with `Required aspect fp64 is not supported on the device` (DG2 verification card limitation), and `test_reference_numerics_large_round_decimals_3_xpu_float16` compares against a NumPy fp16 reference that itself overflows to `inf` on `±13440 * 10**3` (the torch result is correct; the reference-side limitation is tracked by the accuracy umbrella #2257).

## Notes for reviewers

- The CUDA kernel still has the same bug (pytorch/pytorch#207727, no fix PR linked at the time of writing). This PR is the XPU-side fix and is independent of the upstream CUDA outcome; the CPU oracle already exists on the default branch.
- The functor constructor now takes `opmath_t`; the kernel computes `ten_pow_decimals` once per dispatch in `opmath_t`, exactly like the CPU lambda-capture path.
