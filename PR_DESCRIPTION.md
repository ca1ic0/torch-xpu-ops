# Fix polygamma(n>=2) fp16/bf16 accuracy: accumulate Cephes zeta in double on fp64-capable XPU devices (intel/torch-xpu-ops#6684)

## Summary

`torch.polygamma(4, x)` on float16 returns values ~1 fp16-ulp away from the reference
for a handful of elements (6 / 943593 in `test_reference_numerics_normal`), exceeding
the fp16 tolerance (rtol 1.2e-3 / atol 1e-3). The XPU `PolygammaFunctor` computed
`calc_polygamma` in `opmath_t` (float), whose Cephes `zeta()` accumulates with
`acc_type<float, /*is_cuda=*/true> = float`. The CPU (and scipy) reference accumulates
zeta in double (`acc_type<float, /*is_cuda=*/false> = double`), so the XPU float
accumulation occasionally rounds to a different fp16 neighbor than the reference.

## Root cause

`torch/headeronly/native/Math.h` `zeta<scalar_t, is_cuda>` selects its accumulation
type via `acc_type<scalar_t, is_cuda>`:
- CPU path (is_cuda=false): float -> **double** (matches scipy/Cephes double)
- CUDA/XPU path (is_cuda=true): float -> float

XPU passed `is_cuda=true` with `opmath_t=float`, so ζ(5, x) (≈ x^-5, steep near x→0)
carried float-accumulation error into the final fp16 rounding. Only n=4 fails because
ζ(2..4, x) grows far slower than ζ(5, x) on the sample domain (uniform [-9, 9]).

## Fix

`PolygammaFunctor<scalar_t, USE_FP64>`:
- Devices with fp64 (`has_fp64`, e.g. BMG): compute `calc_polygamma<double, false>` —
  identical arithmetic to the CPU/scipy reference, single rounding to the storage dtype.
- Devices without fp64 (e.g. A770): keep the previous float-accumulation path
  (unchanged behavior), mirroring the existing `DigammaFunctor<scalar_t, USE_FP64_PI>`
  pattern in the same file.

## Verification (Intel Arc B580, source build 2.17.0a0+git8887a55 / txo @ f69e08072+patch)

Replicated the official oracle (`generate_elementwise_unary_tensors` fp16 samples +
`assertEqual(dtype=half)` cast semantics, rtol 1.2e-3 / atol 1e-3, equal_nan):

| | before | after |
|---|---|---|
| test_reference_numerics_normal_polygamma_n_4 fp16 oracle | 3-6 mismatched / 943593 | **0 / 944405** |
| fp16/bf16/fp32/fp64 sanity sweep (quantized-input oracle) | — | PASS all dtypes |
| n=2, n=3 fp16 | PASS | PASS |
| torch.float32 maxdiff vs double oracle | — | bit-exact (double path) |

`torch.compile`/inductor not involved (pure eager ATen kernel). fp32 results become
bit-exact vs the CPU double-accumulation reference; n=2/3 improved; A770 (no fp64)
keeps the prior behavior.

Fixes intel/torch-xpu-ops#6684
