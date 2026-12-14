# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest


class _GDNBackend:
    enable_mis = False


@pytest.fixture
def native_hooks(monkeypatch):
    hooks = defaultdict(list)

    def register(target, hook, hook_type):
        assert callable(hook)
        hooks[target].append((hook_type, hook))

    modules = {
        "disaggregation.utils": SimpleNamespace(DisaggregationMode=SimpleNamespace(NULL="none")),
        "layers.attention.linear.gdn_backend": SimpleNamespace(GDNAttnBackend=_GDNBackend),
        "managers.schedule_batch": SimpleNamespace(FINISH_ABORT=RuntimeError),
        "model_executor.forward_batch_info": SimpleNamespace(
            ForwardMode=SimpleNamespace(DECODE="decode", EXTEND="extend")
        ),
        "model_executor.runner_utils.capture_mode": SimpleNamespace(
            get_is_capture_mode=lambda: False
        ),
        "plugins.hook_registry": SimpleNamespace(
            _current_plugin_source=SimpleNamespace(get=lambda: "test_plugin"),
            HookRegistry=SimpleNamespace(register=register, _hooks=hooks),
            HookType=SimpleNamespace(AFTER="after", AROUND="around"),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"sglang.srt.{name}", module)
    return hooks
