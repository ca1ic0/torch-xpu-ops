# Drop dtypesIfXPU overrides superseded by the upstream XPU port of test_nestedtensor.py

Fixes #6449

## Summary

`test/xpu/test_nestedtensor_xpu.py` fails to import with
`AssertionError: dtypes redefinition for xpu`, which erases the whole module
(809 passing op_ut cases) from the test run instead of failing any of them.

Upstream pytorch `ad5df5a5` (*[Test][XPU] Port test/test_nestedtensor.py to
XPU*, pytorch/pytorch#196910, merged 2026-11-28) now decorates the tests our
wrapper was decorating:

| Test | XPU wrapper (this repo) | Upstream after ad5df5a5 |
|---|---|---|
| `TestNestedTensorDeviceType.test_layer_norm` | `dtypesIfXPU(float, half)` | `@dtypesIfXPU(torch.float, torch.half)` — identical |
| `TestNestedTensorDeviceType.test_layer_norm_breaking` | `dtypesIfXPU(float, half)` | `@dtypesIfXPU(torch.float, torch.half)` — identical |
| `TestNestedTensorSubclass.test_sdpa` | `dtypesIfXPU(bfloat16)` | `@dtypesIfXPU(torch.float16, torch.bfloat16, torch.float32)` — broader |

`common_device_type.dtype_if_device` raises on the second application of a
dtypes decorator for the same device type, so the wrapper's assignment at
line 74 aborts module import.

The fix removes the three superseded `dtypesIfXPU` overrides (and the now
unused import). For the two layer_norm tests the upstream dtypes are
identical, so behavior is unchanged; for `test_sdpa` the deliberately broader
upstream dtype set is trusted, matching the sync-with-upstream philosophy
used for the other wrapper cleanups (e.g. #6311).

## Root cause

- CI: last good 2026-11-27, first bad 2026-11-29 — exactly the window in
  which the nightly runner picked up pytorch `ad5df5a5` (2026-11-28).
- The failure is an import-time assertion, not a test failure: the module
  reports one row and its cases never run.

## Validation (Arc A770, Linux, torch 2.16.0.dev20261120+xpu wheel, upstream
test_nestedtensor.py @ current main)

- Before: collection aborts with `AssertionError: dtypes redefinition for xpu`
  (reproduced verbatim).
- After: module imports and collects **1664** cases.
- Spot runs of the tests whose gating changed, all green:
  - `test_layer_norm_xpu_{float,half}`, `test_layer_norm_breaking_xpu_*`
  - `test_sdpa_xpu_{float16,bfloat16,float32}` (the broadened upstream dtype set)

## Notes for reviewers

- The module-wide collection restored by this change is much larger than the
  809 baseline rows because the baseline counts only the op_ut selection;
  full parametrized collection is 1664 cases.
- `# ruff: noqa: F401` stays at the top of the wrapper; removing the unused
  `dtypesIfXPU` import is done in the same commit to keep the import list
  accurate.
