# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Forward / scoring / backward of the strict TorchTitan Muse package against the L1 model
(plan W7, M1c on a toy fixture; CPU reference backend)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchtitan")

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import (  # noqa: E402
    build_model_config,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (  # noqa: E402
    TP_NOT_QUALIFIED,
    lora_tensors,
    trainer_adapter_sha256,
)
from rl_engine.models.muse_glimmer.lora import (  # noqa: E402
    MuseLora,
    adapter_sha256,
    init_adapters,
)
from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights  # noqa: E402
from rl_engine.models.muse_glimmer.paged import MuseStepLayout  # noqa: E402
from tests.integrations.engines.train.torchtitan.titan_toy import packed, titan  # noqa: E402

LENS = [1, 5, 13]


def _ref(toy):
    w = MuseWeights.from_checkpoint(toy, "1.0", fixture=True)
    return MuseModel(w, backend="reference", rope_length=1024)


def _same(a, b, view):
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _set_lora(model, tensors):
    with torch.no_grad():
        for block in model.layers.values():
            for target in model._rlk.lora.targets:
                c, p = target.split(".")
                mod = getattr(getattr(block, c), p)
                base = f"model.language_model.layers.{block.index}.{target}"
                mod.lora_a.weight.copy_(tensors[f"{base}.lora_A.weight"])
                mod.lora_b.weight.copy_(tensors[f"{base}.lora_B.weight"])


def _adapter(model, seed=3):
    t = init_adapters(model.rlk_config, model._rlk.lora, seed=seed)
    g = torch.Generator().manual_seed(seed)
    return {k: (torch.randn(v.shape, generator=g) * 0.05 if k.endswith("lora_B.weight") else v)
            for k, v in t.items()}


def test_base_forward_and_head_equal_l1(toy):
    model, ref = titan(toy), _ref(toy)
    ids, pos = packed(LENS, 512)
    h = model(ids[None], pos[None])
    assert h.shape == (1, sum(LENS), 128) and h.dtype == torch.bfloat16
    h_ref = ref.forward_train(ids, MuseStepLayout.from_lens(LENS))
    assert _same(h[0], h_ref, torch.int16)
    tg = torch.roll(ids, -1)
    lp = model.lm_head(h[0], tg)
    assert lp.dtype == torch.float32
    assert _same(lp, ref.selected_logprob(h_ref, tg), torch.int32)


def test_lora_zero_b_is_base_and_nonzero_equals_l1(toy):
    model, ref = titan(toy, lora=(32, 64.0)), _ref(toy)
    ids, pos = packed(LENS, 512, seed=1)
    lay = MuseStepLayout.from_lens(LENS)
    with torch.no_grad():
        assert _same(model(ids[None], pos[None])[0], ref.forward_train(ids, lay), torch.int16)
        t = _adapter(model)
        _set_lora(model, t)
        h = model(ids[None], pos[None])[0]
    lora = MuseLora.from_tensors({k: v.to(torch.bfloat16) for k, v in t.items()},
                                 ref.config, model._rlk.lora)
    h_ref = ref.forward_train(ids, lay, lora=lora)
    assert _same(h, h_ref, torch.int16)
    assert not _same(h, ref.forward_train(ids, lay), torch.int16)
    digest = adapter_sha256({k: v.to(torch.bfloat16) for k, v in t.items()})
    assert trainer_adapter_sha256(model) == digest


def test_backward_lora_only_deterministic_and_step_used(toy):
    model, ref = titan(toy, lora=(32, 64.0)), _ref(toy)
    _set_lora(model, _adapter(model, seed=5))
    ids, pos = packed(LENS, 512, seed=2)
    tg = torch.roll(ids, -1)
    adv = torch.randn(ids.numel(), generator=torch.Generator().manual_seed(0))
    params = lora_tensors(model)

    def grads():
        model.zero_grad(set_to_none=True)
        h = model(ids[None], pos[None])[0]
        (-(model.lm_head(h, tg) * adv).sum()).backward()
        return {k: p.grad.clone() for k, p in params.items()}

    g1, g2 = grads(), grads()
    assert all(_same(g1[k], g2[k], torch.int32) for k in g1)
    assert sum(int(bool(v.abs().sum() > 0)) for v in g1.values()) == len(g1)
    for n, p in model.named_parameters():
        if ".lora_" not in n:
            assert p.grad is None, n
    before = trainer_adapter_sha256(model)
    torch.optim.AdamW(list(params.values()), lr=1e-3).step()
    after = trainer_adapter_sha256(model)
    assert before != after
    stepped = {k: v.detach().to(torch.bfloat16) for k, v in lora_tensors(model).items()}
    lora = MuseLora.from_tensors(stepped, ref.config, model._rlk.lora)
    with torch.no_grad():
        h = model(ids[None], pos[None])[0]
    assert _same(h, ref.forward_train(ids, MuseStepLayout.from_lens(LENS), lora=lora), torch.int16)


def test_weight_change_between_forward_and_backward_raises(toy):
    model = titan(toy, lora=(32, 64.0))
    ids, pos = packed(LENS, 512, seed=4)
    h = model(ids[None], pos[None])[0]
    loss = model.lm_head(h, torch.roll(ids, -1)).sum()
    with torch.no_grad():
        model.layers["1"].mlp.up_proj.weight.mul_(1)  # bumps the version counter, same content: allowed
        # a write that bypasses the version counter (``.data``) and changes one element is caught
        model.layers["1"].mlp.up_proj.weight.data.view(-1)[7].add_(1.0)
    with pytest.raises(RuntimeError, match="item 27"):
        loss.backward()


def test_unchanged_weights_pass_the_backward_check(toy):
    model = titan(toy, lora=(32, 64.0))
    ids, pos = packed(LENS, 512, seed=4)
    h = model(ids[None], pos[None])[0]
    with torch.no_grad():
        model.layers["1"].mlp.up_proj.weight.mul_(1)
    model.lm_head(h, torch.roll(ids, -1)).sum().backward()
    assert model._rlk.guard.checked == len(model.layers)


@pytest.mark.parametrize("mutate", ["swap", "lora"])
def test_row_swap_and_lora_change_between_forward_and_backward_raise(toy, mutate):
    """FIX_REVIEW M-2: a regather that swaps two rows keeps every int16/int32 sum but not the position-aware
    digest; a LoRA factor written between forward and backward is caught too."""
    model = titan(toy, lora=(32, 64.0))
    ids, pos = packed(LENS, 512, seed=4)
    h = model(ids[None], pos[None])[0]
    loss = model.lm_head(h, torch.roll(ids, -1)).sum()
    with torch.no_grad():
        if mutate == "swap":
            w = model.layers["1"].mlp.up_proj.weight.data

            def sums():
                flat = w.reshape(-1)
                return (int(flat.view(torch.int16).sum(dtype=torch.int64)),
                        int(flat.view(torch.int32).sum(dtype=torch.int64)))

            old = sums()
            w[[0, 1]] = w[[1, 0]].clone()
            assert sums() == old and not torch.equal(w[0], w[1])
        else:
            model.layers["0"].self_attn.q_proj.lora_b.weight.data.view(-1)[3].add_(1.0)
    with pytest.raises(RuntimeError, match="item 27"):
        loss.backward()


def test_weight_guard_report_counts_every_layer(toy):
    """FIX_REVIEW m-1: the runtime report needs checked == armed == layers x grad forwards."""
    model = titan(toy, lora=(32, 64.0))
    ids, pos = packed(LENS, 512, seed=4)
    assert model.weight_guard_report()["ok"] is False  # no grad forward yet
    for _ in range(2):
        with torch.no_grad():
            model(ids[None], pos[None])  # a scoring forward arms nothing
        h = model(ids[None], pos[None])[0]
        model.lm_head(h, torch.roll(ids, -1)).sum().backward()
    rep = model.weight_guard_report()
    assert rep == {"layers": len(model.layers), "grad_forwards": 2, "armed": 2 * len(model.layers),
                   "checked": 2 * len(model.layers), "skipped": 0, "ok": True}
    model(ids[None], pos[None])  # a grad forward whose backward never ran
    rep = model.weight_guard_report()
    assert rep["ok"] is False and rep["checked"] == 0 and rep["armed"] == len(model.layers)
    from rl_engine.integrations.orchestrators.miles import hooks

    hooks.STATE["model"] = None
    nolora = titan(toy)
    nolora(ids[None], pos[None])  # grad mode, no LoRA anchor, frozen embedding: the check cannot be inserted
    rep = nolora.weight_guard_report()
    assert rep["ok"] is False and rep["skipped"] == len(nolora.layers)


def test_refusals(toy):
    model = titan(toy)
    ids, pos = packed(LENS, 512)
    with pytest.raises(ValueError, match="0 .. len - 1|position 0"):
        model(ids[None], (pos + 1)[None])
    with pytest.raises(ValueError, match="positions"):
        model(ids[None])
    h = model(ids[None], pos[None])[0]
    with pytest.raises(RuntimeError, match="targets"):
        model.lm_head(h)
    with pytest.raises(ValueError, match="BF16"):
        model.lm_head(h.float(), ids)
    par = SimpleNamespace(tensor_parallel_degree=2)
    with pytest.raises(RuntimeError, match=r"TP>1 not yet qualified \(milestone TP-F\)"):
        build_model_config("t", parallelism=par, seq_len=1024,
                           hf_config={"_name_or_path": str(toy)}, fixture=True)
    assert TP_NOT_QUALIFIED == "TP>1 not yet qualified (milestone TP-F)"
    one = SimpleNamespace(tensor_parallel_degree=1)
    with pytest.raises(Exception, match="context length"):
        build_model_config("t", parallelism=one, seq_len=131073,
                           hf_config={"_name_or_path": str(toy)}, fixture=True)
    with pytest.raises(Exception, match="toy|fixture"):
        build_model_config("t", parallelism=one, seq_len=1024, hf_config={"_name_or_path": str(toy)})
    with pytest.raises(ValueError, match="local checkpoint"):
        build_model_config("t", parallelism=one, seq_len=1024, hf_config={}, fixture=True)


def test_unknown_backend_raises(toy, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_TITAN_BACKEND", "native")
    with pytest.raises(ValueError, match="native"):
        titan(toy)


def test_gen2_request_without_gen2_l1_raises(toy, monkeypatch):
    model = titan(toy)  # base only: no gen-2 kernel id on any L1 tree
    ids, pos = packed(LENS, 512)
    monkeypatch.setenv("RL_KERNEL_MUSE_GEN2", "1")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    # L1 itself refuses gen 2 on the reference backend (ValueError); a CUDA L1 without the full gen-2 set
    # is refused by common.muse_strict (Gen2ContractError, a RuntimeError)
    with pytest.raises((RuntimeError, ValueError), match="gen-2"):
        model(ids[None], pos[None])


def test_marker_and_evidence(toy, tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_READBACK_DIR", str(tmp_path))
    model = titan(toy, lora=(32, 64.0))
    ids, pos = packed(LENS, 512)
    model(ids[None], pos[None])
    (marker,) = tmp_path.glob("marker-trainer-*.json")
    m = json.loads(marker.read_text())
    assert m["schema"] == "rlk.muse.strict_marker.v1" and m["strict"] and m["side"] == "trainer"
    view = model.evidence_model()
    assert all(k in m["contract"].split("+") for k in view.kernel_ids)
    assert any("lora" in k for k in m["contract"].split("+"))
    assert m["module"].startswith("rl_engine.integrations.engines.train.torchtitan")
    (ev,) = tmp_path.glob("trainer-rank0-*.jsonl")
    rec = json.loads(ev.read_text().splitlines()[0])["record"]
    assert rec["schema"] == "rlk.muse.forward_evidence.v1" and rec["fallback_free"]
    assert rec["layers"] == 4 and rec["adapter_sha256"] == trainer_adapter_sha256(model)


def test_fsdp2_world1_same_bits_and_lora_grads(toy, monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    model = titan(toy, lora=(32, 64.0))
    _set_lora(model, _adapter(model, seed=9))
    ids, pos = packed(LENS, 512, seed=6)
    tg = torch.roll(ids, -1)
    with torch.no_grad():
        before = model.lm_head(model(ids[None], pos[None])[0], tg)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29813")
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        fully_shard(model.tok_embeddings, mesh=mesh, mp_policy=mp)
        fully_shard([model.norm, model.lm_head], mesh=mesh, mp_policy=mp)
        for block in model.layers.values():
            fully_shard(block, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)
        with torch.no_grad():
            after = model.lm_head(model(ids[None], pos[None])[0], tg)
        assert _same(after, before, torch.int32)
        model.lm_head(model(ids[None], pos[None])[0], tg).sum().backward()
        grads = [p.grad for n, p in model.named_parameters() if ".lora_" in n]
        assert grads and all(g is not None for g in grads)
    finally:
        if owned:
            dist.destroy_process_group()


def test_incomplete_forward_raises_without_readback_dir(toy, monkeypatch):
    """FIX_REVIEW m-6: no READBACK_DIR still fails closed on a forward that skipped layers."""
    monkeypatch.delenv("RL_KERNEL_MUSE_READBACK_DIR", raising=False)
    model = titan(toy)
    ids, pos = packed(LENS, 512)
    model(ids[None], pos[None])  # complete forward: fine
    with pytest.raises(RuntimeError, match="strict trainer forward incomplete: 3 of 4 layers"):
        model._write_evidence(rows=int(ids.numel()), layers=3)
