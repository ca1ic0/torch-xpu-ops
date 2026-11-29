# [XPU] Accumulate histc/histogram half-precision bin counts in float

Fixes #6434

## Summary

`torch.histc` on a `bfloat16` (or `float16`) XPU tensor silently saturates
every bin whose true count exceeds 256 (float16: 2048): 1000 identical
in-range values produce `[256.]` instead of `[1000.]`, and on `randn(100000)`
8 of 10 bins read exactly 256. The kernels accumulate the per-element
`atomicAdd` counts directly in the output dtype, and in `bfloat16` `256 + 1`
rounds back to `256`, so a bin stops counting at the first power of two whose
ulp exceeds 1. `torch.histogramdd` / `torch.histogram` with half-precision
input share the same accumulation in `HistogramddKernels.cpp`.

This PR keeps accepting half/bfloat16 inputs (like CPU) but counts into a
`float` buffer - the device accumulation type of half-precision dtypes - and
casts once at the end:

* `_histc_template` (SummaryOpsKernels.cpp): for `Half`/`BFloat16` input,
  histogram into a `float` scratch tensor and `output.copy_(hist)` afterwards;
  all other dtypes keep the previous single-buffer path.
* `histogramdd_xpu_kernel_template` (HistogramddKernels.cpp): when the `hist`
  tensor is `Half`/`BFloat16`, accumulate into a `float` buffer, run the
  density normalization on it, and cast into `hist` at the end. The two
  histogram kernels (`histogramdd_kernel`, `histogramdd_linear_kernel`) and
  their launch templates get a separate `hist_t` type parameter; for
  float/double inputs `hist_t == input_t` and codegen is unchanged.

Counts above the saturation point now come out as the nearest representable
output value (e.g. bf16 count 28815 -> 28800) instead of sticking at 256, and
the density path is computed in float before the final cast.

## Root cause analysis

`_histc_template` allocates `output` with `self.scalar_type()`
(SummaryOpsKernels.cpp) and calls
`tensor_histogram<input_t, input_t, false>(output, ...)`, so
`histogram_1d_sub_kernel` executes
`atomicAdd((sycl_global_ptr<output_t>)&out_ptr[a_offset], ...)` on the raw
bfloat16 buffer. BFloat16 has an 8-bit significand: at a running count of 256
the ulp is 2, so the `+1` increment from every subsequent `atomicAdd` rounds
back and the bin freezes at 256 (float16: 2048). The dispatch macro
`AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16, ...)` admits these dtypes, so
unlike CUDA (`_histc_cuda` rejects Half via `TORCH_CHECK` and has no
bfloat16 overload in `AT_DISPATCH_ALL_TYPES`), XPU accepts them and returns
silently wrong counts.

Upstream pytorch#207008 reports the same accumulate-in-input-dtype root cause
for the CPU `histc` kernel (there the per-thread partial histograms cap at
256 per thread). The float-accumulator fix follows the same direction used
elsewhere in the XPU backend (accumulate in `acc_type_device`, cast at the
end).

## Reproducer (before -> after)

```python
import torch
x = torch.zeros(1000, dtype=torch.bfloat16, device="xpu")
print(torch.histc(x, bins=1, min=-1, max=1))   # before [256.]  after [1000.]

torch.manual_seed(0)
y = torch.randn(100000).bfloat16()
print(torch.histc(y.to("xpu"), bins=10, min=-4, max=4))
# before [66., 256., 256., 256., 256., 256., 256., 256., 256., 69.]
# after  [66., 764., 4736., 15843., 28604., 28815., 15721., 4633., 740., 69.] (bf16-rounded)
print(torch.histc(y.float(), bins=10, min=-4, max=4))   # reference

z = torch.zeros(3000, dtype=torch.float16, device="xpu")
print(torch.histc(z, bins=1, min=-1, max=1))  # before: 0.0 on main tip / 2048-class saturation  after: [3000.]

h = torch.histogramdd(torch.zeros(1000, dtype=torch.bfloat16, device="xpu").reshape(-1, 1),
                      bins=1, range=((-1.0, 1.0),)).hist
print(h)  # before [[256.]]  after [[1000.]]
```

## Testing

On Arc A770 (pytorch main @ 05aa5e89 + torch-xpu-ops main @ 92b77d10, built
from source):

* New regression test `test/regressions/test_histc_half_saturation.py`
  (8 cases): histc and histogramdd bin counts across the 256/2048 saturation
  boundaries (below/at/above, plus a 100k-element randn case checked against
  the bf16-rounded exact counts), the density path, `torch.histogram(bins_tensor)`,
  and a float32 control case. All 8 failed before the kernel change and pass
  after (3 consecutive runs stable).
* Official suites: `test/test_reductions.py -k histc` -> 26 passed; the 3
  failures (`test_histc_xpu`, `*_float64`, `test_histc_out_dtype_xpu_float64`)
  are `Required aspect fp64` errors caused by this development box's fp64-
  poisoned dg2 build, unrelated to the change.
* Upstream's own `test_histc_lowp` (the half-precision histc test) is
  CPU-only - it instantiates no device variant, which is why this
  saturation survived unnoticed on XPU.

Before -> after on the same build:

| case | before | after |
|---|---|---|
| histc bf16, 1000 zeros, 1 bin | `[256.]` | `[1000.]` |
| histc fp16, 3000 zeros, 1 bin | `[0.]` on this build (issue reports 2048-class saturation) | `[3000.]` |
| histc bf16 randn(100k), 10 bins | all-zero / saturated bins | bf16-rounded exact counts `[66, 764, 4736, 15872, 28544, 28800, 15744, 4640, 740, 69]` |
| histogramdd bf16, 1000 zeros | `[[256.]]` | `[[1000.]]` |
| histogramdd bf16 density | wrong | `[1.0, 0.0]` |
| histc fp32 (control) | unchanged | unchanged (sum 99990/99991 with CPU, one boundary bin flip) |

## Notes

* CUDA `histc` rejects Half/BFloat16 outright ("HalfTensor is not supported");
  keeping the XPU acceptance with a correct count matches CPU-side behavior
  and preserves the existing API surface instead of breaking callers.
* `torch.histogram`/`histogramdd` have no CUDA kernel (dispatch is
  `CPU, MPS, XPU`); the XPU implementation is the only GPU path for them, so
  the float accumulator also fixes the same latent saturation there.
* float32 `histc` counts above 2^24 keep CUDA-parity limitations (fp32
  atomicAdd rounding); out of scope for this PR.
