# SPDX-License-Identifier: Apache-2.0
"""INK-56 ARITH=v3: PaddedRows scoring through the fused LM head (CPU, Miles stubbed)."""

import importlib
import sys
import types
import weakref
from dataclasses import dataclass

import pytest
import torch

MODULE = "rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict"


def _entropy(logits, group):
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


@pytest.fixture
def strict(monkeypatch):
    class Fp32OutLinear(torch.nn.Module):
        @dataclass(kw_only=True, slots=True)
        class Config:
            in_features: int = 0
            out_features: int = 0

    class Inkling2Model(torch.nn.Module):
        @dataclass(kw_only=True, slots=True)
        class Config:
            pass

    names = {
        "miles": {},
        "miles.backends": {},
        "miles.backends.torchtitan_utils": {},
        "miles.backends.torchtitan_utils.models": {},
        "miles.backends.torchtitan_utils.models.inkling2": {
            "build_model_config": None,
            "dist_muon_layouts": None,
        },
        "miles.backends.torchtitan_utils.models.inkling2.model": {
            "Fp32OutLinear": Fp32OutLinear,
            "Inkling2Model": Inkling2Model,
        },
        "miles.backends.training_utils": {},
        "miles.backends.training_utils.loss": {},
        "miles.backends.training_utils.loss.hub": {},
        "miles.backends.training_utils.loss.hub.math_utils": {
            "compute_entropy_from_logits": _entropy
        },
    }
    for name, attrs in names.items():
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    package = MODULE.rsplit(".", 1)[0]
    monkeypatch.delitem(sys.modules, package, raising=False)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    module = importlib.import_module(MODULE)
    yield module
    module._FUSED_HEAD.clear()
    sys.modules.pop(MODULE, None)
    sys.modules.pop(package, None)


class FakeHead(torch.nn.Module):
    """Row-independent stand-in: logprob = -|row . w_t| - 1; logits = rows @ W.T."""

    def __init__(self, vocab=11, dim=4):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(vocab, dim, generator=torch.Generator().manual_seed(0))
        )
        self.calls = []

    def forward(self, x, targets=None, return_entropy=False):
        self.calls.append((x.shape[0], targets is not None, torch.is_grad_enabled()))
        if targets is None:
            return x.float() @ self.weight.t()
        logp = -(x.float() * self.weight[targets]).sum(-1).abs() - 1
        if return_entropy:
            return logp, (x.float() ** 2).sum(-1).detach()
        return logp


def _setup(strict, dim=4, vocab=11):
    head = FakeHead(vocab, dim)
    strict._FUSED_HEAD.update(head=weakref.ref(head), cap=30.0, dim=dim)
    T = 7
    hidden = torch.randn(1, T, dim, generator=torch.Generator().manual_seed(1), requires_grad=True)
    layout = types.SimpleNamespace(
        row_index=torch.tensor([2, 3, 5, 6]),
        _targets=torch.tensor([0, 0, 4, 9, 0, 1, 3]),
    )
    return head, hidden, layout


def test_scores_only_response_rows_and_scatters(strict):
    head, hidden, layout = _setup(strict)
    logp, entropy = strict._fused_score(
        layout, hidden, with_entropy=False, entropy_requires_grad=False, tp_group=None
    )
    assert entropy is None and logp.shape == (7,)
    rows = hidden[0, layout.row_index]
    want = -(rows * head.weight[layout._targets[layout.row_index]]).sum(-1).abs() - 1
    assert torch.equal(logp[layout.row_index], want)
    assert torch.equal(logp[[0, 1, 4]], torch.zeros(3))
    assert head.calls == [(4, True, True)]  # one call, response rows only
    logp.sum().backward()
    assert torch.equal(hidden.grad[0, [0, 1, 4]], torch.zeros(3, 4))
    assert bool(hidden.grad[0, layout.row_index].abs().sum() > 0)


def test_entropy_is_a_chunked_no_grad_metric(strict, monkeypatch):
    head, hidden, layout = _setup(strict)
    _, whole = strict._fused_score(
        layout, hidden, with_entropy=True, entropy_requires_grad=False, tp_group=None
    )
    monkeypatch.setattr(strict, "ENTROPY_ROW_CHUNK", 3)
    head.calls.clear()
    _, chunked = strict._fused_score(
        layout, hidden, with_entropy=True, entropy_requires_grad=False, tp_group=None
    )
    assert torch.equal(whole, chunked) and not chunked.requires_grad
    assert head.calls == [(4, True, True), (3, False, False), (1, False, False)]
    rows = hidden[0, layout.row_index].detach()
    assert torch.allclose(
        chunked[layout.row_index], _entropy(30 * torch.tanh(rows @ head.weight.t() / 30), None)
    )
    assert torch.equal(chunked[[0, 1, 4]], torch.zeros(3))


def test_fails_closed(strict):
    head, hidden, layout = _setup(strict)
    with pytest.raises(RuntimeError, match="entropy gradient"):
        strict._fused_score(
            layout, hidden, with_entropy=True, entropy_requires_grad=True, tp_group=None
        )
    with pytest.raises(RuntimeError, match="hidden rows"):
        strict._fused_score(
            layout,
            torch.zeros(1, 7, 11),
            with_entropy=False,
            entropy_requires_grad=False,
            tp_group=None,
        )
    empty = types.SimpleNamespace(
        row_index=torch.zeros(0, dtype=torch.long), _targets=layout._targets
    )
    with pytest.raises(RuntimeError, match="without response rows"):
        strict._fused_score(
            empty, hidden, with_entropy=False, entropy_requires_grad=False, tp_group=None
        )
    del head
    with pytest.raises(RuntimeError, match="is gone"):
        strict._fused_head()


def test_head_targets_need_v3(strict):
    cfg = strict.StrictFp32OutLinear.Config(in_features=4, out_features=12, valid_vocab_size=11)
    with pytest.raises(RuntimeError, match="ARITH=v3"):
        strict.StrictFp32OutLinear.forward(
            types.SimpleNamespace(valid_vocab_size=cfg.valid_vocab_size),
            torch.zeros(2, 4),
            targets=torch.zeros(2, dtype=torch.long),
        )


def test_fused_entropy_comes_from_the_scoring_pass(strict):
    head, hidden, layout = _setup(strict)
    plain, _ = strict._fused_score(
        layout, hidden, with_entropy=False, entropy_requires_grad=False, tp_group=None
    )
    strict._FUSED_HEAD["entropy"] = True
    head.calls.clear()
    logp, entropy = strict._fused_score(
        layout, hidden, with_entropy=True, entropy_requires_grad=False, tp_group=None
    )
    assert head.calls == [(4, True, True)]  # no extra logits pass
    assert torch.equal(logp, plain) and logp.requires_grad and not entropy.requires_grad
    rows = hidden[0, layout.row_index].detach()
    assert torch.equal(entropy[layout.row_index], (rows**2).sum(-1))
    assert torch.equal(entropy[[0, 1, 4]], torch.zeros(3))
