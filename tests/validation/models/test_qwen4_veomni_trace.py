# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exercise the eager module interfaces without installing VeOmni or QW4-02."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rl_engine.validation.models.qwen4_veomni_trace import trace_veomni_forward


class HC(nn.Module):
    def forward(self, residual):
        return residual.unflatten(-1, (4, 2)).mean(-2), residual, None


class QSA(nn.Module):
    def forward(self, x):
        return x, None


class Text(nn.Module):
    """Minimal VeOmni shape and call order, with an actual dilated convolution."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=2,
            hc_count=4,
            vocab_size=8,
            num_hidden_layers=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
        )
        self.embed_tokens = nn.Embedding(8, 2)
        self.layers = nn.ModuleList()
        for i in range(4):
            layer = nn.Module()
            layer.ple = None
            if i == 1:
                layer.ple = nn.Module()
                layer.ple.conv1d = nn.Conv1d(8, 8, 4, groups=8, dilation=3, bias=False)
            layer.attn_hyper_connection = HC()
            layer.mlp_hyper_connection = HC()
            if i < 3:
                layer.linear_attn = nn.Identity()
            else:
                layer.self_attn = QSA()
            layer.mlp = nn.Identity()
            self.layers.append(layer)

    def forward(self, input_ids, use_cache):
        assert not use_cache
        x = self.embed_tokens(input_ids).repeat(1, 1, 4)
        for i, layer in enumerate(self.layers):
            if layer.ple is not None:
                padded = F.pad(x.transpose(1, 2), (9, 0))
                x = x + layer.ple.conv1d(padded).transpose(1, 2)
                self.history = padded[0, :, -9:].clone()
                self.residual = x[0].unflatten(-1, (4, 2)).clone()
            y = layer.attn_hyper_connection(x)[0]
            y = layer.linear_attn(y) if i < 3 else layer.self_attn(y)[0]
            x = x + y.repeat(1, 1, 4) * 0.125
            x = x + layer.mlp(layer.mlp_hyper_connection(x)[0]).repeat(1, 1, 4) * 0.125
        return SimpleNamespace(last_hidden_state=x.unflatten(-1, (4, 2)).mean(-2))


def snapshot(**fields):
    return SimpleNamespace(
        key=(fields["layer_id"], fields["layer_type"], fields["sublayer"]), **fields
    )


@pytest.fixture
def case():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(923)
        text = Text().eval()
        head = nn.Linear(2, 8, bias=False).eval()
    api = SimpleNamespace(
        hash_tensor=lambda x: x.detach().clone(),
        OperatorTraceRecord=snapshot,
        OperatorTrace=lambda header, records: records,
        assert_strict_provenance=lambda trace: None,
    )
    header = SimpleNamespace(
        fallback_state=False,
        actual_backend="cpu",
        requested_backend="cpu",
        topology=SimpleNamespace(tp=1, sp=1, ep=1, fsdp=1, ple_parallel=1),
    )
    return dict(
        api=api,
        text_model=text,
        lm_head=head,
        token_ids=torch.tensor([2, 3, 5]),
        header=header,
        metadata=lambda module, i, stage: {"kernel_id": type(module).__name__},
    )


def test_residual_history_and_next_token_alignment(case):
    text, ids = case["text_model"], case["token_ids"]
    rows, selected = trace_veomni_forward(**case)
    assert len(rows) == 21
    assert rows[0].tensor_role == "input_ids"
    assert torch.equal(rows[0].tensor_hash, ids)
    assert rows[6].key == (2, "ple", "ple_conv")
    assert torch.equal(rows[6].tensor_hash, text.residual)
    assert torch.equal(rows[6].ple_conv_state_hash, text.history)
    assert rows[-1].sublayer == "selected_token_logprob"
    logits = case["lm_head"](text(input_ids=ids[None], use_cache=False).last_hidden_state)
    expected = logits.float().log_softmax(-1)[0, torch.arange(2), ids[1:]]
    assert torch.equal(selected.view(torch.int32), expected.view(torch.int32))
    assert not selected.requires_grad


def test_exception_removes_temporary_hooks_only(case):
    text = case["text_model"]
    calls = []
    original = text.embed_tokens.register_forward_hook(lambda *args: calls.append(1))

    def fail(module, i, stage):
        if stage == "qsa_out_proj":
            raise RuntimeError("provider interrupted")
        return {}

    with pytest.raises(RuntimeError, match="interrupted"):
        trace_veomni_forward(**{**case, "metadata": fail})
    trace_veomni_forward(**case)
    assert calls == [1, 1]
    original.remove()
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in text.modules())


@pytest.mark.parametrize("value", [torch.tensor([2]), torch.ones(1, 3), torch.zeros(3)])
def test_invalid_request(case, value):
    with pytest.raises(ValueError, match="int64"):
        trace_veomni_forward(**{**case, "token_ids": value})


def test_refuse_unsafe_profiles(case):
    case["header"].topology.tp = 2
    with pytest.raises(ValueError, match="unsharded"):
        trace_veomni_forward(**case)
    case["header"].topology.tp = 1
    case["header"].fallback_state = True
    with pytest.raises(ValueError, match="backend"):
        trace_veomni_forward(**case)


def test_reject_changed_ple_dilation_and_placement(case):
    ple_layer = case["text_model"].layers[1]
    ple_layer.ple.conv1d.dilation = (1,)
    with pytest.raises(ValueError, match="dilation"):
        trace_veomni_forward(**case)
    ple_layer.ple = None
    with pytest.raises(ValueError, match="placement"):
        trace_veomni_forward(**case)
