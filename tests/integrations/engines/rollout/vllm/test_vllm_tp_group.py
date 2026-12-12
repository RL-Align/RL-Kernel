import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime


@pytest.mark.parametrize("tp_world", [1, 2, 4, 8])
@pytest.mark.parametrize("tied", [False, True], ids=["head", "tied-embedding"])
def test_qwen_logprob_context_keeps_explicit_tp_group(monkeypatch, tp_world, tied):
    """TP1 must not expand to the global CP group inside strict scoring."""
    monkeypatch.setattr(torch.version, "hip", None)
    group = object()
    published = []

    class Qwen:
        def __init__(self):
            self.lm_head = SimpleNamespace(
                weight=torch.ones(8, 3, dtype=torch.bfloat16),
                shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
                num_embeddings_padded=8 * tp_world,
                org_vocab_size=8 * tp_world,
            )
            self.model = SimpleNamespace(embed_tokens=self.lm_head if tied else None)

        def compute_logits(self, hidden):
            assert getattr(self.lm_head, vllm_runtime._STRICT_PROJECTION_MARKER) == "lm_head"
            return hidden

    distributed = ModuleType("vllm.distributed")
    distributed.get_pp_group = lambda: SimpleNamespace(is_last_rank=True)
    distributed.get_tp_group = lambda: SimpleNamespace(world_size=tp_world, device_group=group)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    for name in ("qwen2", "qwen3"):
        module = ModuleType("vllm.model_executor.models." + name)
        setattr(module, name.capitalize() + "ForCausalLM", Qwen)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        vllm_runtime,
        "publish_rollout_linear_logp_context",
        lambda *args, **kwargs: published.append(kwargs),
    )
    integration = SimpleNamespace(record_installed_hook=lambda *args: None)
    vllm_runtime._patch_qwen_compute_logits(integration)
    hidden = torch.ones(2, 3, dtype=torch.bfloat16)
    assert Qwen().compute_logits(hidden) is hidden
    assert len(published) == 1
    assert published[0]["tp_group"] is group
    assert published[0]["real_vocab_size"] == published[0]["global_vocab_size"] == 8 * tp_world


@pytest.mark.parametrize(
    ("expected_real", "expected_padded", "actual_real", "actual_padded", "mismatch"),
    [
        (130, 192, 130, 192, None),
        (192, 192, 130, 192, "real vocabulary 130.*192"),
        (130, 130, 130, 192, "padded vocabulary 192.*130"),
    ],
)
def test_tied_embedding_compute_logits_checks_both_vocab_sizes(
    monkeypatch, expected_real, expected_padded, actual_real, actual_padded, mismatch
):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", str(expected_real))
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", str(expected_padded))
    published = []
    computed = []

    class Qwen:
        def __init__(self):
            self.lm_head = SimpleNamespace(
                weight=torch.empty(1, 1),
                shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
                num_embeddings_padded=actual_padded,
                org_vocab_size=actual_real,
            )
            self.model = SimpleNamespace(embed_tokens=self.lm_head)

        def compute_logits(self, hidden):
            computed.append(True)
            return hidden

    distributed = ModuleType("vllm.distributed")
    distributed.get_pp_group = lambda: SimpleNamespace(is_last_rank=True)
    distributed.get_tp_group = lambda: SimpleNamespace(device_group=object())
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    for name in ("qwen2", "qwen3"):
        module = ModuleType("vllm.model_executor.models." + name)
        setattr(module, name.capitalize() + "ForCausalLM", Qwen)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        vllm_runtime,
        "publish_rollout_linear_logp_context",
        lambda *args, **kwargs: published.append(kwargs),
    )
    vllm_runtime._patch_qwen_compute_logits(
        SimpleNamespace(record_installed_hook=lambda *args: None)
    )
    hidden = object()
    if mismatch:
        with pytest.raises(RuntimeError, match=mismatch):
            Qwen().compute_logits(hidden)
        assert not computed and not published
    else:
        assert Qwen().compute_logits(hidden) is hidden
        assert computed == [True]
        assert published[0]["global_vocab_size"] == expected_padded
        assert published[0]["real_vocab_size"] == expected_real
