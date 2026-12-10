# Add float8_e5m3fnu copy kernel for XPU (#5925)

https://github.com/intel/torch-xpu-ops/issues/5925

## Summary

Upstream added the `torch.float8_e5m3fnu` (NVIDIA UE5M3) shell dtype with CPU
and CUDA support (pytorch/pytorch#201269, commit 91542833) and explicitly
excluded XPU from the new test coverage with the comment
*"torch-xpu-ops has no copy kernel for float8_e5m3fnu yet"*. This PR closes
that gap: writing into a `float8_e5m3fnu` XPU tensor previously raised

```
RuntimeError: This input type is not Float8 type or has not been supported by copy.Float8_e5m3fnu
```

while the identical CPU operation succeeded.

## Root cause

The XPU copy router (`copy_kernel_xpu`) dispatches every `isFloat8Type`
output to `float8_copy_kernel_xpu`, which handled
e4m3fn / e5m2 / e4m3fnuz / e5m2fnuz / e8m0fnu but not `e5m3fnu` — it fell
into the final `TORCH_CHECK(false, ...)`.

## Fix

Add the missing `kFloat8_e5m3fnu` branch mirroring the existing
per-input-dtype switch (`CastScalarFunc<float/Half/BFloat16, Float8_e5m3fnu>`
for float/half/bfloat16 inputs, `CopyScalarFunc<Float8_e5m3fnu>` for the
same-dtype path). No new includes needed: `c10/util/TypeCast.h` already
pulls in `Float8_e5m3fnu.h`.

## Validation (B580, torch 2.17.0.dev20261209 wheel → patched build)

- before: `y.copy_(x)` / `x.to(torch.float8_e5m3fnu)` raise the RuntimeError
- after: bit-exact match with CPU for float32/float16/bfloat16 sources,
  value round-trip (0.25, 1.5, -7.0, 240.0) exact
- `test/regressions/test_float8_e5m3fnu_copy.py` (new): 3 tests green

## Upstream follow-up

With this kernel in place, the `XPU_FLOAT8_DTYPES` exclusion and
`@dtypesIfXPU` gating in `test/quantization/core/experimental/test_floatx.py`
(pytorch core) can be removed.
