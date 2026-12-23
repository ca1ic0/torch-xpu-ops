# Fix XPU frexp exponent for infinities and NaN on all driver stacks

Fixes #6841

## Why

`test_frexp_signed_zero.py` (added with #6655) fails on the Windows LNL
nightly (2.17.0.dev20261220+xpu, torch-xpu-ops 31c2db97): the exponent
output mismatches CPU for 2/8 inputs, greatest absolute difference 1 at
index (2,). The value list of the test is
`[-0.0, 0.0, -inf, inf, -subnormal, subnormal, -1.5, 3.0]`, so the two
mismatched elements are `±inf` (indices 2 and 3), each off by 1: CPU,
CUDA and C99 `frexp` return exponent **0** for infinite and NaN inputs,
while that driver stack's IGC `frexp` builtin reports **1**.

#6655 already worked around a different IGC `frexp` defect (mantissa
`+0.0` for `-0.0`) by wrapping the result in `sycl::copysign`, but
`copysign` does not touch the exponent, so the `±inf` exponent leak
remained. BMG on Linux (B580, driver 1.18.40196) does **not**
reproduce: the test passes 4/4 and a special-value + 200k-random sweep
is bit-exact against CPU for fp16, bf16, fp32 and fp64 — the defect is
confined to specific IGC versions, exactly like the `-0.0` one #6655
addressed.

## How

Normalize the exponent in `FrexpFunctor` instead of trusting the
builtin:

```cpp
opmath_t mantissa = sycl::frexp(x, &exponent);
if (sycl::isinf(x) || sycl::isnan(x)) {
  // CPU, CUDA and the C99 reference return exponent 0 for infinities
  // and NaN, but some IGC versions report 1 (#6841).
  exponent = 0;
}
mantissa = sycl::copysign(mantissa, x);
```

The branch only fires for inf/NaN, whose mantissa `sycl::frexp` already
returns as `x` itself (matching CPU), and whose exponent CPU/CUDA
define as 0. Every finite input — including ±0, subnormals and
denormal-range values — keeps the exact previous behavior. As with
#6655, this is a driver workaround that can be dropped once the
minimum supported driver has an IGC fix for both behaviors.

## Test Plan

BMG (Arc B580, Linux, driver 1.18.40196), before/after with an
incremental source rebuild (the functor text this commit produces is
byte-identical on the BMG runner base and on current main):

Before (nightly wheel 2.17.0.dev20261221+xpu and an unpatched build of
main 9f8a252f):

- `python test/regressions/test_frexp_signed_zero.py -v`: 4/4 OK
  (0.592s / 0.111s) — the reported defect does not reproduce on this
  driver stack.
- Special-value probe (±0, ±inf, NaN, ±subnormal, ±tiny, ±max, plus
  200k random values per dtype): bit-exact against CPU for
  fp16/bf16/fp32/fp64.

After (this commit applied, one-file incremental rebuild):

- `python test/regressions/test_frexp_signed_zero.py -v`: 4/4 OK
  (0.111s), no regression on well-behaved stacks.
- Special-value probe: identical results, still bit-exact; the inf/NaN
  exponent no longer depends on the IGC version at all, which is what
  unblocks the Windows LNL nightly reported in #6841.
- `python test/test_unary_ufuncs.py -k frexp`: 200 tests, OK (32 skipped), 1.120s.
