# Sync SDPA dropout test expectations after XPU FlashAttention dropout enable

## Summary

Upstream pytorch#205634 (`b423455cc7`, merged 2026-12-01) enabled dropout for
the XPU FlashAttention backend: `sdp_utils.cpp` no longer rejects
`dropout_p > 0`, and SDPA selection now picks `FLASH_ATTENTION` for
fp16/bf16 + dropout on Xe2+ platforms where flash is available.

`test/xpu/test_transformers_xpu.py` still asserted the pre-#205634 behavior
and fails on the CI (BMG) builds:

```
TestSDPAXpuOnlyXPU::test_flash_attention_unsupport_dropout_xpu
  AssertionError: RuntimeError not raised
TestSDPAXpuOnlyXPU::test_fused_sdp_choice_xpu_type_dense_dropout_0_7_{bfloat16,float16}_xpu
  AssertionError: expected MATH backend
```

This mirrors the two upstream test changes verbatim (checked against current
upstream main — no further drift):

- **delete** `test_flash_attention_unsupport_dropout` — removed upstream
  together with the dropout rejection;
- **rewrite** `test_fused_sdp_choice_xpu`'s expectation table: MATH for
  fp64, OVERRIDEABLE for `dropout == 0.0`, FLASH_ATTENTION for fp16/bf16
  with dropout when `PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU`
  (`not Windows and xpu arch >= Xe2`), MATH otherwise.

The upstream commit also extends `test_flash_attention_vs_math` with a
`dropout_p` parametrization — a feature-additive hunk out of scope for this
skip fix, left for a fuller test-sync pass.

Fixes #6477.

## Testing

A770 (DG2, Xe1 → `PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU == False`, public
wheel 2.17.0.dev20261201+xpu):

- `-k "test_fused_sdp_choice_xpu or test_flash_attention_unsupport_dropout"`:
  **6 passed** — including the two CI-failing parametrizations' counterparts
  (they take the MATH branch on DG2, which is exactly the non-flash branch of
  the new logic);
- the deleted test no longer collects;
- the 2 float64 parametrizations fail with
  `RuntimeError: Required aspect fp64 is not supported on the device` — a
  pre-existing A770 environment limitation (the unmodified test file fails
  identically); CI/BMG runs fp64 fine.

The FLASH_ATTENTION branch is what the CI failures show is selected on
Xe2 CI builds post-#205634, which the synced test now asserts.
