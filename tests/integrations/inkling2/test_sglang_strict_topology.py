# SPDX-License-Identifier: Apache-2.0
"""INK-56 topology guard of the SGLang strict package (stubbed SGLang, CPU)."""

import importlib
import sys
from types import ModuleType

import pytest

MODEL = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.model"


def _engine_topology_module(monkeypatch, *, tp, ep=1, dp_attention=False):
    """Import the package's ``model`` module over stubbed SGLang modules reporting these sizes."""
    stubs = {
        "sglang": {},
        "sglang.srt": {"distributed": ModuleType("sglang.srt.distributed")},
        "sglang.srt.distributed": {
            "get_tensor_model_parallel_world_size": lambda: tp,
            "get_moe_expert_parallel_world_size": lambda: ep,
        },
        "sglang.srt.layers": {},
        "sglang.srt.layers.dp_attention": {"is_dp_attention_enabled": lambda: dp_attention},
        "sglang.srt.models": {},
        "sglang.srt.models.inkling2": {"Inkling2LoopForConditionalGeneration": object},
    }
    for name, members in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["sglang.srt"].distributed = sys.modules["sglang.srt.distributed"]
    monkeypatch.delitem(sys.modules, MODEL, raising=False)
    return importlib.import_module(MODEL)


@pytest.mark.parametrize(
    "shape,ok",
    [
        ({"tp": 1}, True),
        ({"tp": 2, "ep": 2}, False),
        ({"tp": 4, "ep": 4}, False),
        ({"tp": 1, "dp_attention": True}, False),
    ],
)
def test_strict_engine_refuses_parallel_shapes(monkeypatch, shape, ok):
    from rl_engine.models.inkling2.strict.topology import StrictTopologyError

    model = _engine_topology_module(monkeypatch, **shape)
    try:
        if ok:
            model._check_engine_topology()
        else:
            with pytest.raises(StrictTopologyError, match="one engine per GPU"):
                model._check_engine_topology()
    finally:
        sys.modules.pop(MODEL, None)
