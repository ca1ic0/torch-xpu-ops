# PR: Register _to_dtype_rounded.out on XPU

Fixes intel/torch-xpu-ops#6658, intel/torch-xpu-ops#6659
Upstream origin of the op: pytorch/pytorch#202753 ("Add round= to Tensor.to
for narrowing float conversions", merged 2026-12-14)

## Problem

The new `aten::_to_dtype_rounded` OpInfo fails two XPU test suites:

- `TestCommonXPU.test_compare_cpu__to_dtype_rounded_xpu_float32` (#6658)
- `TestMetaCudaRefXPU.test_dispatch_symbolic_meta_outplace_all_strides__to_dtype_rounded` (#6659)

with `NotImplementedError: aten::_to_dtype_rounded.out is not currently
implemented for the XPU device`.

## Root cause

The functional `_to_dtype_rounded` overload is `CompositeExplicitAutograd`,
but the `.out` overload explicitly dispatches to `CPU, CUDA, Meta:
_to_dtype_rounded_out` only. The functional impl allocates the output and
redispatches to `_to_dtype_rounded_out`, so every XPU call raises
NotImplementedError at the `.out` overload. Two gaps:

1. native_functions.yaml lacks `XPU: _to_dtype_rounded_out` in the `.out`
   dispatch table (pytorch-side, paired-PR pattern like #6294 ↔
   pytorch#206396 and the recent "[XPU] Register narrow_copy.out on XPU"
   pytorch#202200);
2. torch-xpu-ops has no kernel behind `to_dtype_rounded_stub`.

## Fix

Mirror the CUDA implementation
(aten/src/ATen/native/cuda/RoundedConversion.cu):

- `src/ATen/native/xpu/sycl/RoundedConversionKernels.{h,cpp}`: a single SYCL
  kernel for every dtype pair. The destination `FloatFormat` is an argument
  (not a template parameter); the source is widened to float (`double` stays
  `double`), rounded through the portable integer-based
  `convert_to_format` from `torch/headeronly/util/FloatRounding.h`
  (C10_HOST_DEVICE, supports IEEE formats and float8 including the
  saturation/NaN rules of the fnu/fnuz formats), and stored with
  `c10::cast_and_store`. Launch follows the established
  `sycl_kernel_submit` + `make_offset_calculator` idiom with the
  `can_use_32bit_indexing` split, and the contiguous fast path skips offset
  division.
- `src/ATen/native/xpu/RoundedConversion.cpp`:
  `REGISTER_XPU_DISPATCH(to_dtype_rounded_stub, &xpu::to_dtype_rounded_kernel)`.

### Required pytorch-side hunks (paired PR)

1. native_functions.yaml dispatch:

```diff
 - func: _to_dtype_rounded.out(Tensor self, ScalarType dtype, str round, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)
   dispatch:
     CPU, CUDA, Meta: _to_dtype_rounded_out
+    XPU: _to_dtype_rounded_out
```

2. OpInfo metadata (test_ops.py test_dtypes enumerates working dtypes and
   asserts they are declared; with the kernel the current
   `dtypesIfXPU=empty_types()` makes TestCommonXPU.test_dtypes fail):

```diff
-        # Only CPU and CUDA have kernels.
         dtypesIfMPS=empty_types(),
-        dtypesIfXPU=empty_types(),
-        backward_dtypesIfXPU=empty_types(),
+        dtypesIfXPU=floating_types_and(torch.float16, torch.bfloat16),
+        backward_dtypesIfXPU=floating_types_and(torch.float16, torch.bfloat16),
```

## Verification (B580)

Local verification on a source build (pytorch main 2026-12-07 + commit
44e5ef49 + prerequisite a10c4935 FloatRounding.h applied + this patch +
both pytorch hunks):

- Bit-exact battery: 202/202 — 10 seeds x {fp32→fp16, fp32→bf16,
  fp64→fp32, fp64→fp16, fp64→bf16} x 4 rounding modes
  (to_nearest_even/toward_zero/toward_positive/toward_negative) with
  inf/-inf/NaN/±0 injected, XPU vs CPU bit-for-bit (compared via integer
  bit views); non-contiguous (stride-2) input path and the `.out`
  overload also bit-exact.
- Official tests: test/xpu/test_ops_xpu.py -k `_to_dtype_rounded` —
  **18 passed, 2 skipped** (includes the CI-failing
  test_compare_cpu__to_dtype_rounded_xpu_float32, plus test_dtypes with
  the OpInfo hunk); test/xpu/test_meta_xpu.py -k `_to_dtype_rounded` —
  **13 passed** (includes the CI-failing
  test_dispatch_symbolic_meta_outplace_all_strides__to_dtype_rounded).
- Generated registration confirmed in RegisterXPU_0.cpp
  (wrapper_XPU_out__to_dtype_rounded_out).

## Reproducer (before the fix)

```python
import torch
x = torch.randn(1024, device="xpu")
torch.ops.aten._to_dtype_rounded(x, torch.float16, "to_nearest_even")
# NotImplementedError: aten::_to_dtype_rounded.out is not currently implemented for the XPU device
```
