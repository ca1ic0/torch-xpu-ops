# test_workflow_module_xpu: follow upstream TestFakeQuantizeAccelerator rename

Fixes #6950

## Problem

The XPU wrapper `test/xpu/quantization/core/test_workflow_module_xpu.py`
references `TestFakeQuantize.test_fq_module_per_channel` at module level
(line 55). Upstream pytorch moved that hypothesis test from the CPU-class
`TestFakeQuantize` to the new accelerator class `TestFakeQuantizeAccelerator`
(`hw_classification = HardwareClassification.ACCELERATOR`), so the module now
raises

    AttributeError: type object 'TestFakeQuantize' has no attribute
    'test_fq_module_per_channel'

at import time and none of the ~45 wrapper cases run.

## Fix

- Import `TestFakeQuantizeAccelerator` alongside the existing classes.
- Re-point the `rewrap_hypothesis_test` call (device strategy + per-channel
  `X` strategy) at `TestFakeQuantizeAccelerator.test_fq_module_per_channel`.
- Instantiate the accelerator class with
  `instantiate_device_type_tests(TestFakeQuantizeAccelerator, globals(),
  only_for="xpu", allow_xpu=True)`, mirroring the upstream module-level
  instantiation (`allow_xpu=True`).

No product code is touched; this is a test-wrapper-only change.

## Testing

- `test/xpu/quantization/core/test_workflow_module_xpu.py` imports cleanly
  against pytorch main's `test/quantization/core/test_workflow_module.py`
  and collects `test_fq_module_per_channel_xpu` again.
