# Check oneCCL return codes in `xccl.cpp` wrappers

Fixes #6510

## Summary

All 13 `oneccl*` C API wrappers in `src/xccl/xccl.cpp` invoked the oneCCL C API as bare statements and discarded the returned `onecclResult_t`. oneCCL's C API never throws — `__safe_call_impl` is `noexcept`, logs the exception and returns `onecclPluginException` — so a failed collective was a **silent no-op**: the output buffer was never written, `Work::wait()` succeeded, and training continued on stale or uninitialized memory.

This PR routes every `oneccl` C API call in `xccl.cpp` through a `XCCL_CHECK` macro that `TORCH_CHECK`s the result against `onecclSuccess` and raises `RuntimeError` with `onecclGetErrorString(result)`, the stringified failing call, and the numeric code — the oneCCL counterpart of `C10D_NCCL_CHECK` in `ProcessGroupNCCL.cpp`.

Covered call sites (25): `onecclAllReduce`, `onecclReduce`, `onecclBroadcast`, `onecclReduceScatter`, `onecclAllGather`, `onecclSend`, `onecclRecv` (top-level wrappers), `onecclCommCount`/`onecclCommUserRank`/`onecclGroupStart`/`onecclGroupEnd`/inner `onecclSend`/`onecclRecv` in `gather`/`scatter`, and `onecclAllToAll` (+ its send/recv fallback). Communicator-setup calls (`onecclSetDevice`, `onecclCommInitRank`) in `ProcessGroupXCCL.cpp` were already checked and are untouched.

## Root cause / impact

Reported evidence (from the issue, PVC + torchtitan):

- With `torch.accelerator.Graph` capture, oneCCL rejects operations it cannot record (`sched algorithms do not support sycl_graph recording`). 384 dropped `onecclSend`/`onecclRecv` in a `cp_ulysses` step, `grad_norm` jumped 1.5 → ~1.19e6, and the test **reported success because nothing raised**.
- FSDP2 allgather/reduce-scatter on "sched"-algorithm runners: garbage numerics, later aborting on an unrelated-looking `torch._assert_async` device assertion.

oneCCL logs `|ERROR|` lines but returns an error code that nothing read (`grep -c 'onecclResult\|onecclSuccess\|onecclGetErrorString' src/xccl/xccl.cpp` was 0 on main). With this change the same failure surfaces as a `RuntimeError` at the failing collective instead of corrupting the run.

## Behavior

```cpp
// before: return value dropped, void wrapper returns, wait() succeeds
onecclAllGather(input.data_ptr(), ..., &stream.queue());
// after:
XCCL_CHECK(onecclAllGather(input.data_ptr(), ..., &stream.queue()));
// -> c10::Error "oneCCL error in: onecclAllGather(...): <onecclGetErrorString> (code 11)"
```

The wrappers keep their `void` signatures (`xccl.h` unchanged); the raise happens inside the wrapper, propagating through `ProcessGroupXCCL` to Python as `RuntimeError`, matching NCCL behavior where `C10D_NCCL_CHECK` throws at the collective.

## Validation

- Compile: `icpx -fsycl -std=c++20` against real oneCCL 2026 headers + full pytorch/txo header set — clean (`-fsyntax-only` exit 0); a full `USE_XCCL=1` build of the patched tree was also kicked off.
- Runtime multi-rank XCCL coverage requires a 2-GPU XCCL-enabled deployment which the verification machines (single-GPU A770/B580, `USE_XCCL=0` dev builds) cannot provide; the raise-path is exercised by construction (every wrapped call funnels through one `TORCH_CHECK`) and CI XCCL runners should confirm. The change adds no new control flow: for `onecclSuccess` results behavior is bit-identical to main.
- Semantics choice: no retry/timeout logic, no `onecclCommGetAsyncError` polling (oneCCL currently returns `CCL_C_NOT_IMPLEMENTED` for it) — strictly fail-fast at the call site, as the issue requests.

## Notes for reviewers

- `onecclInProgress` (=6) is treated as an error. All wrapped calls are enqueue-style (async on the SYCL queue) and return `onecclSuccess` on successful enqueue; `InProgress` reaching a caller here means a misused API, so raising is correct and matches NCCL treatment.
- The existing `preloaded_oneccl_legacy_dep` dlopen WA is untouched.
