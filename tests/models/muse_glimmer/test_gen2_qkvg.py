# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 op ``qkvg`` (CPU): op selection, the q|k|v|gate weight, when the fused launch applies.

The fused kernel's bytes against the ``seg8`` composition are gated on the GPU
(``tests/ops/gemm/test_seg8_qkvg_f2.py`` and the real-weight gate of gen2/qkvg).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators import seg8_sm100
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
    prefix = gen2.CONTRACT_PREFIX
    assert gen2.strict_contract("B", ops) == f"B{prefix}seg8v1.qkvgf2v1"
    assert gen2.strict_contract("B", ops | {"gateup"}) == f"B{prefix}seg8v1.qkvgf2v1.gateupf5v1"
    sha = seg8_sm100.SOURCE_ID[:9]
    assert (
        gen2.kernel_ids(ops)
        == (
            f"muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm100.v1@{sha}]",
            f"muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm100.v1@{sha}]",
        )
        if gen2.SM100
        else (
            "muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]",
            "muse_glimmer.gen2.qkvg[rlkernel.gemm.seg8_qkvg_f2_sm90.v1@b4f16ea2c]",
        )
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


def test_weight_not_packed_runs_composition():
    _, parts = _weights(adjacent=False)
    assert gen2.qkvg_weight(*parts) is None  # no copy: the caller runs the composition
    out = gen2.qkvg_attention_inputs(
        torch.zeros(1, 256, dtype=torch.bfloat16), *parts, None, None, None,
        is_local=False, head_dim=128,
    )
    assert out is None


def test_pack_layer_views_same_bytes():
    g = torch.Generator().manual_seed(1)
    names = ("q_proj", "k_proj", "v_proj", "gate_proj", "mlp_gate_proj", "mlp_up_proj", "o_proj")
    rows = (512, 128, 128, 512, 256, 256, 64)
    parts = {n: torch.randn(r, 256, generator=g).to(torch.bfloat16) for n, r in zip(names, rows)}
    before = {n: t.clone() for n, t in parts.items()}
    assert gen2.pack_layer(dict(parts), frozenset()) == parts  # gen 1: untouched
    packed = gen2.pack_layer(dict(parts), frozenset({"seg8", "qkvg", "gateup"}))
    for n in names:
        assert torch.equal(packed[n], before[n]) and packed[n].is_contiguous()
    assert packed["o_proj"] is parts["o_proj"]
    w = gen2.qkvg_weight(*(packed[n] for n in names[:4]))
    assert w is not None and w.data_ptr() == packed["q_proj"].data_ptr()
    assert torch.equal(w, torch.cat([before[n] for n in names[:4]]))
    wgu = gen2.packed_weight("gateup", packed["mlp_gate_proj"], packed["mlp_up_proj"])
    assert wgu is not None and torch.equal(wgu, torch.cat([before["mlp_gate_proj"], before["mlp_up_proj"]]))


def test_gateup_needs_seg8(clean_env):
    clean_env.setenv(gen2.GEN2_ENV, "1")
    clean_env.setenv(gen2.GEN2_OPS_ENV, "gateup")
    with pytest.raises(ValueError, match="needs op 'seg8'"):
        gen2.active_ops()
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8,gateup")
    assert gen2.active_ops() == frozenset({"seg8", "gateup"})


def test_gateup_trainable_weight_refused():
    w = torch.zeros(256, 256, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(NotImplementedError):
        gen2.gateup_mlp(torch.zeros(1, 256, dtype=torch.bfloat16), w, w.detach())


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


def test_pack_layer_keeps_adjacent_rows_in_place():
    """SGLang's stacked gate_up_proj (and qkv_proj) hand row views of one parameter: no copy."""
    g = torch.Generator().manual_seed(2)
    owner_gu = torch.randn(512, 256, generator=g).to(torch.bfloat16)
    qkv = torch.randn(768, 256, generator=g).to(torch.bfloat16)
    gate = torch.randn(512, 256, generator=g).to(torch.bfloat16)
    parts = {
        "q_proj": qkv[:512], "k_proj": qkv[512:640], "v_proj": qkv[640:768], "gate_proj": gate,
        "mlp_gate_proj": owner_gu[:256], "mlp_up_proj": owner_gu[256:],
    }
    packed = gen2.pack_layer(dict(parts), frozenset({"seg8", "qkvg", "gateup"}))
    # gate|up: the owner's buffer itself
    assert packed["mlp_gate_proj"].data_ptr() == owner_gu.data_ptr()
    assert packed["mlp_up_proj"].data_ptr() == owner_gu[256:].data_ptr()
    wgu = gen2.packed_weight("gateup", packed["mlp_gate_proj"], packed["mlp_up_proj"])
    assert wgu is not None and wgu.data_ptr() == owner_gu.data_ptr() and torch.equal(wgu, owner_gu)
    # q|k|v|gate spans two buffers: packed into a new one, same bytes
    assert packed["q_proj"].data_ptr() != qkv.data_ptr()
    w = gen2.qkvg_weight(*(packed[n] for n in ("q_proj", "k_proj", "v_proj", "gate_proj")))
    assert w is not None and torch.equal(w, torch.cat([qkv, gate]))
