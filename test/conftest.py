# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Some shipping devices (e.g. Arc A770 / DG2 on recent driver stacks) do not
# expose the fp64 aspect, so every double-precision kernel launch fails with
# "Required aspect fp64 is not supported on the device". The suites contain
# many fp64 coverage cases that can never pass on such devices, so convert
# exactly this failure into a skip with an explicit reason. On devices that
# do expose fp64 (PVC, BMG, older DG2 driver stacks) the device check below
# keeps the hook inert.

import pytest

_FP64_UNSUPPORTED_MSG = "Required aspect fp64 is not supported"

_SKIP_REASON = (
    "skipped: the default XPU device does not expose the fp64 aspect "
    "(fp64 kernels cannot run on this driver stack)"
)


def _default_device_has_fp64() -> bool:
    try:
        import torch

        if not torch.xpu.is_available():
            return True
        return bool(torch.xpu.get_device_properties(0).has_fp64)
    except Exception:
        # If anything is off (torch not importable here, older builds without
        # the has_fp64 property, non-XPU environment) never skip.
        return True


def _is_fp64_unsupported_error(exc) -> bool:
    seen = 0
    while exc is not None and seen < 8:
        if _FP64_UNSUPPORTED_MSG in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != "call" or rep.outcome != "failed":
        return
    if not _default_device_has_fp64():
        excinfo = call.excinfo
        if excinfo is not None and _is_fp64_unsupported_error(excinfo.value):
            # The skip reason must use the (path, lineno, message) tuple form
            # that pytest's terminal and junit reporters understand.
            lineno = item.location[1] if item.location else 0
            rep.outcome = "skipped"
            rep.longrepr = (str(item.fspath), lineno, _SKIP_REASON)
