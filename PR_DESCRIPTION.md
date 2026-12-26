# Fix test_nn_xpu.py import failure after upstream test_nn.py test-case refactoring

Fixes #6899

## Why

`test_nn_xpu.py` fails at import time on pytorch main, so the whole module
(all ~3.5k XPU cases) fails to collect:

```
AttributeError: type object 'TestNNDeviceType' has no attribute
'test_CTCLoss_max_threads_launch_bounds'
```

The cause is the upstream pytorch "Testcase Refactoring" series landed on
2026-12-25 (`074d56ab7` "Move the CUDA-specific test/test_nn.py tests into
TestNNCUDA", `fc2f2d6eb` "Classify TestNN as GENERIC and isolate its
accelerator tests", `945c25f2b` "Widen the historical @onlyCUDA decorators",
`00d95a5f0`, `dd719da7d`):

1. `test_CTCLoss_max_threads_launch_bounds` moved from `TestNNDeviceType`
   into `TestNNCUDA`, and its historical `@onlyCUDA` was widened away (it is
   device-generic now). The retarget loop at the top of `test_nn_xpu.py`
   still calls `getattr(TestNNDeviceType, ...)` for it, which raises.
2. The same refactoring moved seven CUDA-specific RNN/cudnn tests
   (`test_RNN_dropout`, `test_error_RNN_seq_len_zero`, `test_RNN_dropout_state`,
   `test_RNN_change_dropout`, `test_RNN_dropout_gradients`,
   `test_batchnorm_cudnn_half`, `test_batchnorm_cudnn_nhwc`) out of `TestNN`
   into `TestNNCUDA`. The `delattr(TestNN, _name)` loop further down now
   raises `AttributeError: type object 'TestNN' has no attribute
   'test_RNN_dropout'` as soon as the first crash is fixed (verified locally:
   removing only the retarget entry hits this second failure at line 1160).

Both breakages reproduce verbatim on Linux B580 against pytorch main tip
test files with the current `test/xpu/test_nn_xpu.py`.

## How

- Remove `test_CTCLoss_max_threads_launch_bounds` from the
  `TestNNDeviceType` retarget tuple — it no longer lives there and no longer
  carries `@onlyCUDA`, so there is nothing to retarget.
- Add it to the "Upstream TestNNCUDA (only_for=\"cuda\") tests that are
  device-generic" move loop instead, preserving the XPU coverage the retarget
  was added for (it instantiates as
  `test_CTCLoss_max_threads_launch_bounds_xpu_float32` / `_float64`; the test
  only needs `torch.backends.cudnn.flags(enabled=False)`, which is a no-op on
  XPU).
- Guard the `delattr(TestNN, _name)` loop with `hasattr`, so names that
  upstream moved out of `TestNN` are simply skipped and the loop keeps
  working if upstream ever moves tests back.

The `TestNNCUDA.test_layer_norm_gamma_beta_backward_huge_M_cancellation`
retarget (also touched by the refactoring — new `op` parametrization, fp16 /
bf16 dtypes, `@onlyCUDA` dropped) needed no change: the getattr target is
still valid and retargeting a test without `@onlyCUDA` is a no-op.

## Verification

On Linux B580 (server calico-B580) against pytorch main-tip `test/test_nn.py`
(downloaded from pytorch main, commit containing the refactoring series) and
torch-xpu-ops main tip:

- Before: `import test_nn_xpu` →
  `AttributeError: ... no attribute 'test_CTCLoss_max_threads_launch_bounds'`
  (verbatim CI failure); removing only that entry →
  `AttributeError: ... 'TestNN' has no attribute 'test_RNN_dropout'`.
- After this patch: `import test_nn_xpu` succeeds;
  `pytest --collect-only` reports **3573 tests collected, 0 errors**;
  `test_CTCLoss_max_threads_launch_bounds` present on `TestNNDeviceTypeXPU`
  as `..._xpu_float32` and `..._xpu_float64`.
