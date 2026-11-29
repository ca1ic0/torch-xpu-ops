# Sync `backend_str` signature with upstream `MultiProcContinuousTest`

Fixes #6360
Fixes #6361
Fixes #6362

## Summary

Upstream pytorch commit `bd56cda8be` ("[Test Refactoring] Standardizing the
definition format for `device_type` and `backend_str` for distributed
test-related files", pytorch#205504, merged 2026-11-22 after two reverts)
changed the `MultiProcContinuousTest.backend_str` hook to take the device
type:

```python
@classmethod
def backend_str(cls, device) -> str | None:
    ...
```

and `_ensure_processes_spawned` now calls `cls.backend_str(device_type)`.
The XPU test copies still override the hook with the old zero-argument
signature, so every case fails in `setUp` with:

```
TypeError: ProcessGroupXCCLOpTest.backend_str() takes 1 positional argument but 2 were given
```

This PR updates both overrides to the upstream signature:

```diff
     @classmethod
-    def backend_str(cls) -> str:
+    def backend_str(cls, device) -> str | None:
         return "xccl"
```

- `test/xpu/distributed/test_c10d_ops_xccl.py` — `ProcessGroupXCCLOpTest` (#6360, #6361)
- `test/xpu/distributed/test_c10d_xccl.py` — `SymmetricMemoryTest` (#6362)

## Root cause

Pure test-copy drift: the signature change lives in
`torch/testing/_internal/common_distributed.py` (pytorch core), and these two
files are the only `MultiProcContinuousTest` subclasses in this repo that
override `backend_str` (verified with `grep -rn "def backend_str"
test/xpu/distributed/`). No other caller of `backend_str` exists inside the
XPU copies, and `device_type` standardization does not affect them (the only
`device_type` occurrence is a module-level variable in `test_c10d_xccl.py`).

## Testing

The overridden hook is a classmethod, so the exact upstream call pattern can
be exercised directly on a machine with the XPU build:

```python
import test_c10d_ops_xccl as m
assert m.ProcessGroupXCCLOpTest.backend_str("xpu") == "xccl"   # upstream: cls.backend_str(device_type)
```

Before this patch the call raises `TypeError` (mirroring the CI `setUp`
failure); after it returns `"xccl"`. Full end-to-end verification additionally
requires a 2-GPU XCCL environment (`TEST_MULTIGPU`); on such a runner
`pytest -sv test_c10d_ops_xccl.py::ProcessGroupXCCLOpTest::test_all_to_all`
should get past `setUp` and execute the collective.
