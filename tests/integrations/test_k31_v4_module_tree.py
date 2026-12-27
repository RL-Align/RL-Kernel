"""The v4 SGLang seams must leave the model's ``nn.Module`` tree acyclic.

SGLang's loader ends with ``model.eval()``, which walks every child: a seam that stores a parent
(or any ancestor) as a plain attribute registers it as a child and the walk never ends.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import torch
from torch import nn

from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams


class _Experts(nn.Module):
    def forward(self, hidden_states, topk_output, **kwargs):
        return hidden_states


class _LoRAWrapper(nn.Module):  # stands in for FusedMoEWithLoRA (``base_layer`` = experts)
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base_layer = base


class _LatentMoE(nn.Module):
    use_latent_moe = True

    def __init__(self, wrap: bool):
        super().__init__()
        self.experts = _LoRAWrapper(_Experts()) if wrap else _Experts()
        self.proj = nn.Linear(4, 4)

    def _reduce_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return latent


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_LatentMoE(wrap=False), _LatentMoE(wrap=True)])


def _assert_acyclic(root: nn.Module) -> None:
    def walk(m: nn.Module, path: tuple[int, ...]) -> None:
        assert id(m) not in path, f"module cycle through {type(m).__name__}"
        for child in m._modules.values():
            if child is not None:
                walk(child, path + (id(m),))

    walk(root, ())


def test_moe_block_install_keeps_module_tree_acyclic(monkeypatch):
    if importlib.util.find_spec("sglang") is None:  # off-image: only the import is needed
        dist = types.ModuleType("sglang.srt.distributed")
        dist.get_tp_group = lambda: None
        for name in ("sglang", "sglang.srt"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "sglang.srt.distributed", dist)
    model = _Model()
    n_before = len(list(model.modules()))
    for m in model.modules():
        if hasattr(m, "_reduce_latent"):
            assert full_seams._install_moe_block(m)

    _assert_acyclic(model)
    assert len(list(model.modules())) == n_before  # the seams register no new children
    model.eval()  # SGLang's loader does this last; a cycle recursed forever here
    assert not any(m.training for m in model.modules())
    for mlp in model.layers:
        base = getattr(mlp.experts, "base_layer", mlp.experts)
        assert base._rlk_moe_owner is mlp  # the strict MoE path still finds its block
        assert "_rlk_moe_owner" not in base._modules
