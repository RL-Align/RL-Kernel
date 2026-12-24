# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 op ``qkvg`` (CPU): op selection, the q|k|v|gate weight, when the fused launch applies.

The fused kernel's bytes against the ``seg8`` composition are gated on the GPU
(``tests/ops/gemm/test_seg8_qkvg_f2.py`` and the real-weight gate of gen2/qkvg).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.muse_glimmer import gen2


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(gen2.GEN2_ENV, raising=False)
    monkeypatch.delenv(gen2.GEN2_OPS_ENV, raising=False)
    return monkeypatch


def test_qkvg_needs_seg8(clean_env):
    clean_env.setenv(gen2.GEN2_ENV, "1")
    clean_env.setenv(gen2.GEN2_OPS_ENV, "qkvg")
    with pytest.raises(ValueError, match="needs op 'seg8'"):
        gen2.active_ops()
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8,qkvg")
    assert gen2.active_ops() == frozenset({"seg8", "qkvg"})
    clean_env.delenv(gen2.GEN2_OPS_ENV)
    assert "qkvg" in gen2.active_ops()  # default: every op of this tree


def test_contract_and_kernel_ids():
    ops = frozenset({"seg8", "qkvg"})
    assert gen2.strict_contract("B", ops) == "B+gen2.seg8v1.qkvgf2v1"
    assert gen2.kernel_ids(ops) == (
        "muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]",
        "muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm90.v1@b4f16ea2c]",
    )
    rb = gen2.readback(ops)
    assert [r["op"] for r in rb] == ["seg8", "qkvg"]
    assert rb[1]["commit"] == gen2.OPS["qkvg"].commit
    assert "cublaslt_nosplitk" in rb[1]["backward"]


def test_qkvg_refuses_non_cuda_backend(clean_env):
    from rl_engine.models.muse_glimmer.model import MuseKernels

    clean_env.setenv(gen2.GEN2_ENV, "1")
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8,qkvg")
    config = type("C", (), {"max_context": 64})()
    with pytest.raises(ValueError, match="qkvg"):
        MuseKernels.build(config, "reference", device="cpu")


def _weights(adjacent: bool):
    g = torch.Generator().manual_seed(0)
    rows = (4 * 128, 128, 128, 4 * 128)
    if adjacent:
        buf = torch.randn(sum(rows), 256, generator=g).to(torch.bfloat16)
        return buf, tuple(buf.split(rows, dim=0))
    return None, tuple(torch.randn(r, 256, generator=g).to(torch.bfloat16) for r in rows)


def test_weight_adjacent_rows_is_a_view():
    buf, parts = _weights(adjacent=True)
    w = gen2.qkvg_weight(*parts)
    assert w.data_ptr() == buf.data_ptr() and w.shape == buf.shape and torch.equal(w, buf)


def test_weight_cached_and_refreshed():
    _, parts = _weights(adjacent=False)
    w = gen2.qkvg_weight(*parts)
    assert torch.equal(w, torch.cat(parts))
    assert gen2.qkvg_weight(*parts) is w  # cached
    with torch.no_grad():
        parts[2].add_(1)  # an in-place weight update bumps the version
    w2 = gen2.qkvg_weight(*parts)
    assert w2 is not w and torch.equal(w2, torch.cat(parts))
    # another layer object with the same q tensor but a different k is not served the cache
    other = (parts[0], parts[1].clone(), parts[2], parts[3])
    w3 = gen2.qkvg_weight(*other)
    assert w3 is not w2 and torch.equal(w3, torch.cat(other))


def test_applies_only_without_adapter_and_gradient():
    u = torch.zeros(2, 8)
    assert gen2.qkvg_applies(u, adapted=False)
    assert not gen2.qkvg_applies(u, adapted=True)
    ug = u.clone().requires_grad_(True)
    assert not gen2.qkvg_applies(ug, adapted=False)
    with torch.no_grad():
        assert gen2.qkvg_applies(ug, adapted=False)


def test_trainable_weight_refused():
    _, parts = _weights(adjacent=False)
    q = parts[0].clone().requires_grad_(True)
    with pytest.raises(NotImplementedError):
        gen2.qkvg_attention_inputs(
            torch.zeros(1, 256, dtype=torch.bfloat16),
            q,
            *parts[1:],
            None,
            None,
            None,
            is_local=False,
            head_dim=128,
        )
