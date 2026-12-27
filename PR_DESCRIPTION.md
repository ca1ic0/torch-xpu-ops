# Compare threshold at opmath precision in threshold / threshold_backward (fixes #6913)

## Summary

For bf16/fp16 inputs, the XPU `threshold_kernel` rounded the `threshold` Scalar to the
input dtype before comparing, so an input exactly equal to `dtype(threshold)` was
replaced by `value` even though it is **greater than** the unrounded threshold.
CPU (and CUDA since pytorch/pytorch#210166) compare in opmath precision.
This PR mirrors the CUDA fix in `aten/src/ATen/native/cuda/ActivationThresholdKernel.cu`:
keep the threshold at `at::opmath_type<scalar_t>` and compare
`static_cast<opmath_t>(x) <= threshold`, with `value` still `scalar_t`.

`threshold_backward` needs no separate change: pytorch's
`TORCH_IMPL_FUNC(threshold_backward_out)` routes through the same `threshold_stub`
with `value = 0`, so the XPU forward kernel serves both entry points.

## Example (threshold = 0.3, bf16)

`0.3` rounds **up** to `0.30078125` in bf16, so an input equal to `dtype(0.3)` is
`> 0.3` and must be kept:

| | input tie | 0.25 | 0.5 | -1.0 |
|---|---|---|---|---|
| CPU / CUDA expected | `0.30078` (kept) | `2.0` | `0.5` | `2.0` |
| XPU before | `2.0` (wrong) | `2.0` | `0.5` | `2.0` |
| XPU after | `0.30078` (kept) | `2.0` | `0.5` | `2.0` |

Same for the gradient: the tie element got grad 0 before, 1 after.

## Root cause

`ThresholdFunctor` stored `threshold_` as `scalar_t` and compared
`x <= threshold_` in input precision. For bf16/fp16, `threshold.to<scalar_t>()`
rounds first, flipping the comparison for inputs that land exactly on
`dtype(threshold)`. All integral and 32/64-bit float dtypes are unaffected
(the Scalar is exactly representable); only `kHalf`/`kBFloat16` change behavior.

Side effect (intended, matches CUDA/CPU): an fp16 threshold outside the fp16
range (e.g. `1e5`) no longer raises "value cannot be converted to type
at::Half without overflow" — the threshold is converted to `float` instead.

## Verification (Intel Arc B580 / BMG, Linux, torch 2.17.0a0+git8887a55 build)

Before (unpatched tree = nightly-wheel behavior, also confirmed verbatim on
Arc A770 with 2.16.0.dev20261129 and on B580 with 2.17.0.dev20261226):

```
bf16 xpu out=[2.0, 2.0, 0.5, 2.0] grad=[0.0, 0.0, 1.0, 0.0]   # tie lost
fp16 xpu out=[2.0, 2.0, 0.5, 2.0] grad=[0.0, 0.0, 1.0, 0.0]   # tie lost
```

After (this patch, incremental rebuild, full battery 10/10):

- tie repro bf16/fp16: output and grad bit-identical to CPU reference — OK
- `threshold_backward` direct op call (bf16): bit-identical to CPU — OK
- fp16 out-of-range threshold `1e5`: matches CPU, no overflow error — OK
- f32/f64/int32/int64 parity vs CPU: unchanged — OK
- random 4096-element bf16/fp16 parity vs CPU: bit-exact — OK
- `pytest test/test_nn.py -k threshold`: **8 passed** (includes XPU variants)

Once this lands, pytorch/pytorch#210166's
`TestNNDeviceType.test_threshold_unrepresentable_threshold` (marked
`@expectedFailureXPU`) will report an unexpected success and the marker can
be removed upstream.
