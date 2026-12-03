# Force cuBLASLt feature flags off during XPU test import

Fixes #6427

## Summary

`test/xpu/test_scaled_matmul_cuda_xpu.py` (and any other XPU wrapper importing an upstream module that reads `PLATFORM_SUPPORTS_CUBLASLT_MNK4` at import time) crashes during **collection** with `KeyError: 0` on machines without CUDA.

## Root cause

`XPUPatchForImport.__enter__` (`test/xpu/xpu_test_utils.py`) fakes a CUDA environment while upstream test modules are being imported:

```python
common_cuda.TEST_CUDA = True
torch.cuda.get_device_capability = torch.xpu.get_device_capability
```

Upstream `evaluate_platform_supports_cublaslt_mnk4()` guards on `TEST_CUDA`, then does:

```python
torch.cuda.get_device_capability()[0] in (10, 11)
```

The redirected `torch.xpu.get_device_capability()` returns an attribute **dict** (empty when no CUDA device exists), so the tuple-index raises `KeyError: 0`. `test_scaled_matmul_cuda.py` reads the LazyVal in `TestFP8MatmulCudaOnly` at module level, so the whole file fails to collect.

## Fix

Pin the cuBLASLt feature LazyVals to `False` for the duration of the disguised import and restore them on exit — XPU has no cuBLASLt, so `False` is the semantically correct value:

- `__init__`: snapshot `PLATFORM_SUPPORTS_CUBLASLT_MNK4` / `_GROUPED_GEMM` / `_FP8_GROUPED_GEMM` / `_FP32_BLOCK_GROUPED_GEMM` (the other three share the same capability-probing evaluation pattern and would trip the same way; `hasattr` keeps older torchs working).
- `__enter__`: `setattr(common_cuda, flag, False)`.
- `__exit__`: restore the original LazyVals.

Upstream tests that skip on `not PLATFORM_SUPPORTS_CUBLASLT_MNK4` now skip cleanly instead of killing collection.

## Validation

On an XPU-only host (Arc B580, no CUDA driver), with upstream `common_cuda.py` that defines the MNK4 LazyVal:

- Before: mimicking the disguise (`TEST_CUDA = True` + capability redirect) and forcing the LazyVal evaluation → `REPRODUCED: KeyError: 0`.
- After: importing a module that performs the exact upstream module-level read (`SKIP = not PLATFORM_SUPPORTS_CUBLASLT_MNK4`) inside `with XPUPatchForImport(False):` → import succeeds, `SKIP == True`; on `__exit__` the module attribute is restored to the untouched `LazyVal` (`__bool__` not yet evaluated).
