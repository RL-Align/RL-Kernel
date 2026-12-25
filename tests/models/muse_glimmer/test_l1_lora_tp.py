# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP2/4/8 strict LoRA is bitwise TP1, on CPU (one Gloo process per rank).

The production ``torch_distributed_balanced_tree`` collective folds a row host's ``lora_A``
roots and a column host's ``lora_B`` input-gradient roots on the canonical tree; every rank's
output, input gradient and adapter gradients are the matching slices of the TP1 result. The
rollout installs logical adapters as its shards and exports them back bit for bit. The [G]
GEMM is the CPU reference (``DetGemmTreeReferenceOp``); the GPU kernels are H100 evidence.
"""

from __future__ import annotations

import socket
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed import TorchDistributedDeterministicCollective
from rl_engine.integrations.common.weight_sync_identity import WeightSyncPolicy
from rl_engine.models.muse_glimmer.lora import (
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    export_adapters,
    init_adapters,
    install_adapters,
    lora_delta,
    muse_lora_specs,
)
from rl_engine.models.muse_glimmer.model import TP1, MuseConfig, MuseModel, MuseWeights, TPContext
from rl_engine.models.muse_glimmer.weight_sync import muse_glimmer_shard_specs
from rl_engine.models.muse_glimmer.workload import CANONICAL_TP, MuseGlimmerWorkloadError
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from tools.weights.make_museglimmer_toy_checkpoint import make_toy_checkpoint, toy_text_config

CFG = MuseLoraConfig()
LAYERS = 2
TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.down_proj")
LAYER = "model.language_model.layers.0."


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _config():
    return MuseConfig.from_text_config(toy_text_config("1.0", layers=LAYERS), "1.0")


def _case(config, target, seed):
    """Logical x, host weight, FP32 A/B masters and an output probe for one target."""
    spec = muse_lora_specs(config, CFG)[target]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(29, spec.in_features, generator=g).bfloat16()
    x[5] = 0.0  # a zero-delta row keeps the base's -0
    w = (torch.randn(spec.out_features, spec.in_features, generator=g) * 0.05).bfloat16()
    a = torch.randn(spec.rank, spec.in_features, generator=g) * spec.in_features**-0.5
    b = torch.randn(spec.out_features, spec.rank, generator=g) * 0.05
    probe = torch.randn(29, spec.out_features, generator=g).bfloat16()
    return spec, x, w, a, b, probe


def _run(x, a, b, base, probe, spec, tp, *, grad):
    if not grad:
        with torch.no_grad():
            return (lora_delta(x, a, b, CFG.scale, tp, spec, backend="reference", base=base),)
    x, a, b = (t.clone().requires_grad_(True) for t in (x, a, b))
    y = lora_delta(x, a, b, CFG.scale, tp, spec, backend="reference", base=base)
    return (y.detach(), *torch.autograd.grad(y, (x, a, b), probe))


def _shards(config, target):
    """ShardSpecs of the host weight and its adapter, from the strict weight-sync policy."""
    entries = CFG.adapters(config.num_layers)
    policy = WeightSyncPolicy(muse_glimmer_shard_specs(config.schema_config()), CANONICAL_TP)
    specs, _ = policy.specs("unmerged", entries)
    name = f"{LAYER}{target}"
    return specs[f"{name}.weight"], specs[f"{name}.lora_A.weight"], specs[f"{name}.lora_B.weight"]


def _check_ops(rank, tp, comm):
    config = _config()
    ctx = TPContext(collective=comm, rank=rank, world=tp)
    for i, target in enumerate(TARGETS):
        spec, x, w, a, b, probe = _case(config, target, seed=100 + i)
        base_full = fixed_leaf_linear(x, w, backend="reference")
        base_full[5, ::3] = -0.0
        w_spec, a_spec, b_spec = _shards(config, target)
        kv_copies = spec.kind == "kv" and tp > config.kv_heads
        full = _run(x, a, b, base_full, probe, spec, TP1, grad=not kv_copies)
        a_r, b_r = a_spec.shard(a, rank, tp), b_spec.shard(b, rank, tp)
        if spec.kind == "row":
            # Input sharded with the host weight's columns; output and B replicated.
            x_r = w_spec.shard(x, rank, tp).contiguous()
            got = _run(x_r, a_r, b_r, base_full, probe, spec, ctx, grad=True)
            want = (full[0], w_spec.shard(full[1], rank, tp), a_spec.shard(full[2], rank, tp))
            want += (full[3],)
        else:

            def out_slice(t):
                return b_spec.shard(t.T.contiguous(), rank, tp).T.contiguous()

            base_r, probe_r = out_slice(base_full), out_slice(probe)
            got = _run(x, a_r, b_r, base_r, probe_r, spec, ctx, grad=not kv_copies)
            want = (out_slice(full[0]),)
            if not kv_copies:
                want += (full[1], full[2], b_spec.shard(full[3], rank, tp))
            else:
                with pytest.raises(NotImplementedError, match="TP <= 2"):
                    _run(x, a_r, b_r, base_r, probe_r, spec, ctx, grad=True)
        assert len(got) == len(want)
        for j, (g_, w_) in enumerate(zip(got, want, strict=True)):
            assert _same(g_, w_.contiguous()), (tp, rank, target, ("y", "dx", "dA", "dB")[j])
        assert int((_bits(got[0][5]) == -32768).sum()) > 0, (target, "the -0 rows were lost")


def _check_install_export(rank, tp, comm, ckpt):
    weights = MuseWeights.from_checkpoint(
        ckpt, "1.0", fixture=True, tp=tp, tp_rank=rank, collective=comm
    )
    model = MuseModel(weights, backend="reference", rope_length=4096)
    logical = init_adapters(model.config, CFG, seed=3)
    g = torch.Generator().manual_seed(4)
    for name, t in logical.items():
        if name.endswith("lora_B.weight"):
            t.copy_(torch.randn(t.shape, generator=g) * 0.05)
    sent = {n: t.bfloat16() for n, t in logical.items()}
    digest = adapter_sha256(sent)
    # Trainer side: FP32 masters wrapped as this rank's shards, exported as the logical bytes.
    trainer = MuseLora.from_tensors(logical, model.config, CFG, weights.tp)
    exported = export_adapters(trainer)
    assert adapter_sha256(exported) == digest
    assert all(_same(exported[n], sent[n]) for n in sent)
    # Rollout side: install the logical bytes as BF16 shards; export gathers them back.
    record = install_adapters(model, exported, CFG, rank, tp, weight_version=1)
    assert record["installed"] and record["active_sha256"] == digest and record["tp"] == tp
    for name, t in model.lora.named_tensors().items():
        assert t.dtype == torch.bfloat16 and t.shape == trainer.shard_specs[name].local_shape(tp)
        assert _same(t, trainer.shard_specs[name].shard(sent[name], rank, tp))
    again = export_adapters(model.lora)
    assert adapter_sha256(again) == digest
    with pytest.raises(MuseGlimmerWorkloadError, match="rank"):
        install_adapters(model, exported, CFG, (rank + 1) % tp, tp)
    assert model.readback_installed_lora_adapters() == model.lora.readback()


def _worker(rank, tp, rendezvous, ckpt):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=Path(rendezvous).as_uri(),
        world_size=tp,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    try:
        comm = TorchDistributedDeterministicCollective(device="cpu")
        _check_ops(rank, tp, comm)
        _check_install_export(rank, tp, comm, ckpt)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [2, 4, CANONICAL_TP])
def test_lora_tp_matches_tp1_bitwise(tmp_path, tp):
    if not dist.is_gloo_available():
        pytest.skip("requires the Gloo backend")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            pass
    except PermissionError:
        pytest.skip("Gloo requires IPv4 sockets, which are blocked in this environment")
    ckpt = make_toy_checkpoint(tmp_path / "ckpt", layers=LAYERS)
    mp.spawn(_worker, nprocs=tp, args=(tp, str(tmp_path / "gloo-rendezvous"), str(ckpt)))
