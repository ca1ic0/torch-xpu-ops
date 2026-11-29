# Sync `test_upsamplingBiMode2d_consistency` with upstream CPU channels-last behavior

Fixes #6366

## Summary

`TestNNDeviceTypeCPU.test_upsamplingBiMode2d_consistency` (the test copy in
`test/xpu/test_nn_xpu.py`) fails 96 cases at
`self.assertTrue(output_ui8.is_contiguous())` because upstream CPU behavior for
uint8 `F.interpolate` changed and the copy still asserts the old layout.

This PR ports the corresponding assertion update from upstream pytorch
commit `eb52ce7241` ("Fix `interpolate()` dispatching some channels-last image
views to the slow path", pytorch#205662, merged 2026-11-23):

```diff
-        # FIXME if-clause shows the current behaviour which is definitely unexpected.
-        # Ideally we want to fix it such that both the ui8 and f32 outputs are also channels_last
-        # See for more details: https://github.com/pytorch/pytorch/pull/100373
         if batch_size == 1 and check_as_unsqueezed_3d_tensor and memory_format == torch.channels_last:
-            self.assertTrue(output_ui8.is_contiguous())
+            # Channels-last inputs whose size-1 batch dim has a non-standard stride are only recognized
+            # as channels-last for uint8 on CPU.
+            self.assertTrue(output_ui8.is_contiguous(memory_format=memory_format) if torch.device(device).type == "cpu"
+                            else output_ui8.is_contiguous())
             self.assertTrue(output_f32.is_contiguous())
```

## Root cause

Upstream `eb52ce7241` changed the CPU `interpolate()` memory-format handling:
channels-last inputs whose size-1 batch dim carries a non-standard stride (the
exact shape this test builds via `input_ui8[0, ...][None, ...]`) are now
recognized as channels-last for uint8 and dispatched to the vectorized CPU
kernels, so the uint8 output is channels_last-contiguous rather than plain
contiguous. The upstream test was updated in the same commit; the XPU test
copy was not synced, so its `output_ui8.is_contiguous()` assertion now fails
on every bilinear/bicubic × antialias × align_corners × channels ×
output_size × non_contig combination (96 cases).

The `device == "cpu"` conditional is preserved verbatim from upstream, so
XPU-device variants keep asserting the previous (unchanged) XPU behavior.

## Testing

Before (unpatched `test/xpu/test_nn_xpu.py` on torch 2.16.0.dev20261128 CPU):

```
$ python test/xpu/test_nn_xpu.py TestNNDeviceTypeCPU.test_upsamplingBiMode2d_consistency_memory_format1_mode_bicubic_antialias_False_align_corners_False_num_channels_3_output_size_32_check_as_unsqueezed_3d_tensor_True_non_contig_False_batch_size_1_cpu
FAILED (failures=1)
```

After this patch, the full CPU matrix passes (768 CPU variants, other device
variants skipped on a CPU-only machine):

```
$ python test/xpu/test_nn_xpu.py -v -k "*upsamplingBiMode2d_consistency*"
Ran 1536 tests in 7.999s
OK (skipped=768)
```

A standalone sweep over the 96 affected parameter combinations additionally
confirmed no combination is left where the output is neither plain-contiguous
nor channels_last-contiguous.
