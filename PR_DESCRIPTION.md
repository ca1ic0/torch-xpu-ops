# Compute complex128 abs with error-free transforms (sub-ulp accuracy)

Intel torch-xpu-ops patch for https://github.com/intel/torch-xpu-ops/issues/5979

## Root cause

`isclose` computes `|actual - expected| <= atol + rtol * |expected|`; the
complex magnitude comes from `abs_kernel` -> `AbsFunctor` -> `std::abs`, which
on SYCL devices lowers to the math library cabs/hypot. A standalone SYCL probe
on Arc B580 shows that for near-unity diagonal inputs the device library
rounds 1-2 ulp away from the correctly rounded result:

```
h = 0.7071067811865475:  exact hypot(h,h) = 0.9999999999999999  device = 1.0
h = 0.7071067811865476:  exact hypot(h,h) = 1.0                 device = 1.0000000000000002
```

`TestTestingXPU.test_isclose_complex_xpu_complex128` contains a knife-edge case
`(-sqrt(2), sqrt(2))` vs `(-sqrt(.5), sqrt(.5))`: in double arithmetic
`a - b == (-h', h')` with `h' = sqrt(2) - sqrt(0.5)`, and the exact
`|a-b| == |b| == atol + rtol*|b| == 1.0` (equality). The device abs returns
`1.0000000000000002` for `|a-b|` while the threshold stays `1.0`, so the test
observes False where CPU/CUDA observe True.

`sycl::hypot` is measurably the same 1-ulp-high implementation as `std::abs`
on this stack (probe: identical values on all inputs), so simply swapping the
call does not fix it.

## Fix

For complex inputs with `value_type == double` only, compute
`sqrt(x^2 + y^2)` with error-free transformations inside `AbsFunctor`:

- exact expansion `x^2 + y^2 = s_hi + s_lo` (fast2sum on the squares plus the
  `fma` remainders), magnitude-bounded to the range where no overflow or
  subnormal loss can occur (max component in (1e-150, 1e150));
- `sqrt(s_hi)` refined by one Newton step
  `r += (s_lo - (r^2 - s_hi)) / (2r)` with `r^2 - s_hi` via `fma`.

A device probe verifies all 9 near-unity diagonal doubles now round exactly as
the correctly-rounded reference (9/9; the library abs was 5/9), and keeps
IEEE special-case semantics (inf, NaN propagation, 0, subnormal) by falling
back to the library abs outside the magnitude range.

While verifying the full isclose battery, a second pre-existing knife-edge
failure surfaced for complex64 (`(2+4j)` vs `(1+8.8523607j)`, atol=rtol=.5):
the float32 device cabs rounds `|a-b|` 1 ulp above the threshold and the test
case - which is exact equality `|a-b| == atol + rtol*|b|` in float32
arithmetic, as CPU/CUDA/numpy produce - returned False. Float32 is therefore
also routed through the same compensation, upcast to double (exact) and
rounded back, i.e. correctly-rounded float32 - matching numpy/CPU. An 18-point
near-unity diagonal float32 sweep now matches the correctly-rounded reference
(the float32 library path was also 1 ulp off on several points; numpy's c64
abs is not correctly-rounded either and disagrees in both directions).

## Verification (Arc B580, source build)

- `torch.isclose(complex128)` boundary case now True (matches CPU/CUDA).
- Full `test_isclose_complex` battery (3 groups x 36 cases x complex64/128)
  all pass on XPU - including the complex64 `(2+4j)` boundary case that failed
  on XPU before this patch (observed on 2.17.0.dev20261209 wheel) despite
  passing on CPU/CUDA.
- 18-point near-unity `torch.abs` sweeps == correctly-rounded reference for
  both complex128 and complex64.
- Special cases preserved: `abs(inf+nan*j) = inf`, `abs(1e200+1e200j)`,
  `abs(1e-320)`, zero.

Official test: `python -m pytest test/test_testing.py -k test_isclose_complex`
passes for `TestTestingXPU`.

## Repo / branch

Branch `fix/complex-abs-correctly-rounded` (based on upstream main 992581e55).
