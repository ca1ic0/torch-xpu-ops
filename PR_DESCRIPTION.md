# Fix fake_quantize per-channel float zero-point: mirror CPU lrintf narrowing and clamp in int64

Fixes #6541

## Summary

`torch.fake_quantize_per_channel_affine` with a **float zero_point** and a 32-bit
quantization range returned values **above `quant_max`** on XPU: inputs
`2147483647.0` and `3e9` (fp64, scale=1.0, zp=0.0) returned `2147483648.0`
while CPU returns `2147483647.0`. The functor clamped the `int64` quantized
value through `fminf`/`fmaxf`, which narrow every argument to float32 —
`quant_max 2147483647` rounds up to `2147483648.0f` and slips through the clamp.

Additionally, the quantized value itself was rounded at full input-dtype
precision (`sycl::rint` on `double`), while the CPU float zero-point path
rounds through `std::lrintf`, whose argument is narrowed to float. Matching
the clamp alone would still leave XPU/CPU mismatches on inputs such as
`16777217.0` and `-2147483647.0` (the xpu-alignment oracle is CPU parity).

## Root cause

`FakeQuantPerChannelCachemaskHelperBFunctor`
(src/ATen/native/quantized/sycl/FakeQuantizeCoreKernels.cpp):

```cpp
const auto qval = lrint_impl(input_val * inv_scale + zero_point);  // exact int64
const auto bounded_qval = fminf(quant_max_, fmaxf(quant_min_, qval)); // narrows all to f32
return (bounded_qval - zero_point) * scale;
```

- `fminf/fmaxf(float, float)`: int64 → float32 conversion loses > 24-bit
  integers; the float32 image of `quant_max 2147483647` is `2147483648.0f`,
  so clamping can *raise* the value above `quant_max`.
- CPU (`_fake_quant_per_channel_cachemask_cpu_helper` in
  QuantizedOpKernels.cpp) clamps with `std::fmin/std::fmax`, whose integer
  arguments promote to `double` — exact for `|v| < 2^53` — i.e. exact integer
  clamping; and rounds qval with `std::lrintf` (float-narrowed argument).
- The integer zero-point path (HelperC/D) already clamps in int64.

## Fix

- HelperA (mask) + HelperB (value): round the scaled value via a new
  `lrintf_impl` helper (`sycl::rint` + explicit float narrowing) to mirror
  the CPU float zero-point path bit for bit. No-op for float16/float32
  inputs (all arithmetic is already float).
- HelperB: clamp in int64 with `sycl::clamp(qval, quant_min_, quant_max_)`
  (same idiom as the integer zero-point HelperD) and compute the output in
  `SelfType` precision, matching CPU's double-promoted
  `(clamped - zero_point) * scale` chain. The output can never exceed
  `quant_max` anymore.
- Per-tensor functor is intentionally unchanged: CPU and XPU already agree
  there (both narrow through the float32 scale — tracked upstream in
  pytorch#208396).

## Reproducer

```python
import torch
x = torch.tensor([16777217.0, 2147483647.0, 3e9, -2147483647.0], dtype=torch.float64).view(1, 4)
qmin, qmax = -2147483648, 2147483647
scale = torch.tensor([1.0], dtype=torch.float32)
zero_point = torch.tensor([0.0], dtype=torch.float32)
out = torch.fake_quantize_per_channel_affine(x.to("xpu"), scale.to("xpu"), zero_point.to("xpu"), 0, qmin, qmax)
print(out[0].tolist(), bool((out > qmax).any()))
```

## Verification (Intel Arc B580, Linux, torch built from pytorch `8887a55c4e1` 2026-12-07 + torch-xpu-ops main `1273ad62` + patches)

Reproducer (`x` = float64 `[16777217.0, 2147483647.0, 3e9, -2147483647.0]`, scale 1.0, float zp 0.0, range [-2^31, 2^31-1]):

| | before | after |
|---|---|---|
| XPU output | `[16777216.0, 2147483648.0, 2147483648.0, -2147483648.0]`, exceeds quant_max: **True** | `[16777216.0, 2147483647.0, 2147483647.0, -2147483648.0]`, exceeds quant_max: **False** |
| CPU output (reference) | `[16777216.0, 2147483647.0, 2147483647.0, -2147483648.0]` | identical (XPU now bit-exact vs CPU, value and mask) |
| `test/regressions/test_fake_quantize_per_channel.py` | **FAILED** (failures=1: new int64-range test) | **OK (2 tests)** |
| CPU-parity fuzz: 12 configs (float32/float64 x int32/float32 zp x value ranges up to 3e9, values+mask) | **3/12 bit-exact** | **12/12 bit-exact** |
| `test/xpu/quantization/core/test_workflow_ops_xpu.py -k fake_quant` | - | **9 passed** |

The fuzz also covers the second commit: the int32 zero-point path (HelperC/D)
had two pre-existing CPU divergences - the dequantization ran in float32
arithmetic (float64 outputs with magnitudes above 2^24 lost 24-bit
precision), and the quantized value added the zero point in exact int64
where CPU adds it in the input dtype's arithmetic (float32 for float32
inputs). Both are mirrored from the CPU helper now; the large-value fp32
configs only become bit-exact with this.

## Tests

- Extended `test/regressions/test_fake_quantize_per_channel.py` with
  `test_int64_range_float_zero_point_matches_cpu` (value + mask CPU parity on
  the int32-range repro, plus output-within-bounds assertions).
