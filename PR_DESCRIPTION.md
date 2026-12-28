# exponential_: keep 2^-32 tail resolution with standard_exponential

Fixes #6951

## Problem

`test_exponential_tails` (widened to XPU by pytorch/pytorch#209679) fails on
XPU for `float32` and `bfloat16`: the kernel produced **zero** samples in the
small tail (`n_small == 0`, expected > 20).

The XPU kernel transformed a uniform value with `-log(u)` (the
`ExponentialFunctor` / `transformation::exponential` path). The uniform source
has 32-bit resolution, but near 1 an fp32 rounds to the 2^-24 grid, so:

- the smallest positive sample is `-ln(1 - 2^-24) ≈ 5.96e-8 > 5.4e-8`: the
  small tail is empty. `torch.multinomial` therefore mis-samples categories
  with probability below ~1e-7 (the same skew observed on CUDA before its
  fix),
- (large tail stays fine on XPU: measured `q_max ≈ 21.8`, within bounds.)

Upstream CUDA solved this in pytorch/pytorch#202464 by building the sample
directly from the raw 32-bit philox draw with `standard_exponential`:

- small side (`u < 2^-8`): `-log1p(-u)` via the series
  `v * (1 + v * (v/3 + 1/2))`, accurate to ~2 ulp for `u < 2^-8`,
- large side: `1 - u` built from `~x` and evaluated with `-log(v)`.

so both tails keep the 2^-32 resolution of the raw draw. The XPU kernel used
the fp32 `-log(u)` path for all non-double types and never got this fix.

## Fix

Port `standard_exponential` to SYCL (replacing the CUDA-only `lg2.approx.ftz`
with the accurate `sycl::log`) and dispatch `exponential_kernel` for
`float`/`Half`/`BFloat16` through
`distribution_nullary_kernel<scalar_t, uint32_t, rand4_engine_calls>` with
`Rand4DistFunctor`, feeding raw draws to the new transform — mirroring the
CUDA implementation. The `at::Half` `denorm_min` floor is kept so
`lambda <= 1` cannot round results to zero. The `double` path keeps
`-log(u)` (double log is accurate and the double uniform resolves to 2^-53),
same as CUDA.

## Testing

- `test/regressions/test_exponential_tails.py` (new): port of the upstream
  tail test (fp32/bf16) plus a moments sanity check.
- Before (A770 + nightly wheel): `n_small == 0` for both dtypes; after:
  `n_small` in the Poisson(58) band (measured 40-70 range across seeds),
  `q_max` in (17.5, 23).
- Statistical sanity: mean/variance of 2^24 samples match the analytic
  1/lambda moments.
