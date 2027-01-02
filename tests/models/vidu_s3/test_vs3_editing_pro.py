# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54: Editing-Pro golden blocks and the TP / EP streaming session (CPU, tiny)."""

from __future__ import annotations

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.models.vidu_s3.tp_streaming import TPFixture, build_tp_fixture
from rl_engine.reference.vidu_s3 import block as B
from rl_engine.reference.vidu_s3.rope import apply_rotary


@pytest.fixture(autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _pro_session(layers=3, chunks=9):
    cfg = S.tiny_config("editing-pro", layers)
    fx = S.random_fixture(cfg, seed=layers)
    return cfg, fx, S.random_editing_inputs(cfg, chunks=chunks, seed=5, references=2)


def _spy():
    """Golden kernels that record the segment names of every attention call."""
    calls: list[tuple[str, ...]] = []
    base = JointAttention.for_numerics(NUMERICS["editing-pro"], backend="golden")

    def attend(q, segments):
        calls.append(tuple(n for n, _, _ in segments))
        return base(q, segments)

    return calls, B.Kernels(joint_attention=attend)


def _streams(cfg, n=6):
    g = torch.Generator().manual_seed(2)

    def r(m):
        return torch.randn(m, cfg.hidden_size, generator=g).to(torch.bfloat16)

    return r(n), r(n), r(5), r(4)  # target, source, refs, caption


# ------------------------------------------------------------------ golden block


def test_last_block_only_fills_the_kv_cache():
    cfg, fx, _ = _pro_session(layers=2)
    _, source, refs, caption = _streams(cfg)
    ref_pos = B.editing_reference_positions(cfg, [(1, 1, 5)])
    pos = B.editing_positions(cfg, grid=(2, 3), cached=0)
    for layer, last in ((0, False), (1, True)):
        calls, kernels = _spy()
        w, tables = fx.blocks[layer], fx.tables[layer]
        pre = B.pro_editing_prefill(cfg, w, layer, tables, refs, caption, ref_pos, kernels=kernels)
        src = B.pro_editing_source(cfg, w, layer, tables, source, pos, kernels=kernels)
        assert torch.equal(pre.refs, refs) is last
        assert torch.equal(pre.caption, caption) is last
        assert torch.equal(src.source, source) is last
        assert calls == ([] if last else [("ref", "caption"), ("caption",), ("source",)])


def test_target_segment_order_and_committed_key():
    cfg, fx, _ = _pro_session(layers=2)
    target, source, refs, caption = _streams(cfg)
    w, tables = fx.blocks[1], fx.tables[1]
    pre = B.pro_editing_prefill(
        cfg, w, 1, tables, refs, caption, B.editing_reference_positions(cfg, [(1, 1, 5)])
    )
    k = torch.randn(6, cfg.num_attention_heads, cfg.head_dim).to(torch.bfloat16)
    for cached, names in ((0, ()), (1, ("sink",)), (3, ("sink", "window"))):
        pos = B.editing_positions(cfg, grid=(2, 3), cached=cached)
        src = B.pro_editing_source(cfg, w, 1, tables, source, pos)
        out = {}
        for sink in (True, False):
            calls, kernels = _spy()
            out[sink] = B.pro_editing_block(
                cfg,
                w,
                1,
                tables,
                target,
                1,
                src.kv,
                pre.conditions,
                ([k] * cached, [k] * cached),
                pos,
                cache_sink=sink,
                kernels=kernels,
            )
            assert calls == [(*names, "target", "source", "ref", "caption")]
        assert torch.equal(out[True].target, out[False].target)
        roped = apply_rotary(out[False].current[0], pos.video, fused=True)
        assert torch.equal(out[True].current[0], roped)


def test_variants_do_not_mix():
    cfg, fx, _ = _pro_session(layers=2)
    mini = S.tiny_config("editing-mini", 2)
    _, source, refs, caption = _streams(cfg)
    pos = B.editing_reference_positions(cfg, [(1, 1, 5)])
    with pytest.raises(ValueError, match="editing-pro"):
        B.pro_editing_prefill(mini, fx.blocks[0], 0, fx.tables[0], refs, caption, pos)
    with pytest.raises(ValueError, match="editing-mini"):
        B.mini_editing_prefill(cfg, fx.blocks[0], 0, fx.tables[0], refs, caption, pos)
    with pytest.raises(ValueError, match="Editing"):
        B.editing_positions(S.tiny_config("avatar-pro"), grid=(2, 3), cached=0)


# ------------------------------------------------------------------ streaming


def test_rollout_equals_replay_with_gradients():
    cfg, fx, inputs = _pro_session()
    ro = S.rollout(fx, inputs, keep=True)
    assert ro.evicted  # nine frames through a seven-frame cache
    names = {(e.key.stream, e.key.step) for e in ro.ledger.entries if e.key.name == "hidden"}
    assert ("source", -1) in names and ("source", 0) not in names  # once per frame
    kernels = B.Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend="golden", self_replay=True
        )
    )
    for window in ((0, 1), (3, 5), (7, 8)):
        tfx = fx.trainable()
        rp = S.replay(tfx, inputs, ro.trace, window, kernels=kernels, keep=True)
        report = S.parity_report(ro.ledger, rp.ledger, window)
        assert report["pass"], report["first_drift"]
        S.probe_loss(rp.velocities).backward()
        grads = S.grad_digests(tfx, ["self_attention.x_qkv.weight"])
        assert all(grads.values())


# ------------------------------------------------------------------ TP / EP session


def _tp_fixture(cfg, fx, tp=par.SINGLE, ep=None) -> TPFixture:
    return build_tp_fixture(
        cfg, lambda i: dict(fx.blocks[i]), fx.globals, layer_ids=fx.layer_ids, tp=tp, ep=ep
    )


def _session_inputs(cfg, chunks):
    if cfg.is_avatar:
        return S.random_inputs(
            cfg, chunks=chunks, grid=(3, 4), seed=11, prompt_changes=(1,), reference_changes=(2,)
        )
    return S.random_editing_inputs(cfg, chunks=chunks, seed=5, references=2)


def test_shards_do_not_alias_the_whole_block():
    cfg, fx, _ = _pro_session(layers=2)
    tpfx = _tp_fixture(cfg, fx, par.TPGroup(2, 1, object()))
    whole = {t.untyped_storage().data_ptr() for w in fx.blocks for t in w.values()}
    assert not whole & {t.untyped_storage().data_ptr() for w in tpfx.blocks for t in w.values()}
    epfx = _tp_fixture(cfg, fx, par.TPGroup(2, 1, object()), tp_block.EPGroup(2, 1, object()))
    assert not whole & {t.untyped_storage().data_ptr() for w in epfx.blocks for t in w.values()}
    e = "x_mlp.experts.linear_fc1.weight"
    owned = epfx.blocks[1][e]
    assert owned.untyped_storage().nbytes() * 2 == fx.blocks[1][e].untyped_storage().nbytes()
    # Editing keeps c_proj and the dense FFN of block 0 whole; the expert slices are halves
    b0, b1 = tpfx.blocks
    for name in ("x_mlp.linear_fc1.weight", "self_attention.c_proj.weight"):
        assert b0[name].numel() == fx.blocks[0][name].numel()
    assert b1[e].numel() * 2 == fx.blocks[1][e].numel()


def test_tp_fixture_fails_closed():
    cfg, fx, inputs = _pro_session(layers=2, chunks=2)
    with pytest.raises(ValueError, match="Pro"):
        build_tp_fixture(S.tiny_config("editing-mini"), lambda i: {}, {}, layer_ids=(0,))
    with pytest.raises(ValueError, match="TP1"):
        build_tp_fixture(
            cfg,
            lambda i: {},
            {},
            layer_ids=(0,),
            tp=par.TPGroup(2, 0, object()),
            layer_devices=("cpu",),
        )
    with pytest.raises(ValueError, match="EP"):
        _tp_fixture(cfg, fx, par.TPGroup(2, 0, object()), tp_block.EPGroup(2, 1, None))
    tpfx = _tp_fixture(cfg, fx)
    with pytest.raises(NotImplementedError):
        tpfx.trainable()
    with pytest.raises(ValueError, match="kernels"):
        S.rollout(tpfx, inputs, kernels=B.Kernels(joint_attention=lambda q, s: q))


@pytest.mark.parametrize("variant", ["avatar-pro", "editing-pro"])
def test_tp1_session_follows_the_golden_session(variant):
    """Same keys, shapes and noise as the golden session; values close (different GEMMs)."""
    cfg = S.tiny_config(variant, 2)
    fx = S.random_fixture(cfg, seed=2)
    inputs = _session_inputs(cfg, 3)
    gold = S.rollout(fx, inputs, keep=True)
    got = S.rollout(_tp_fixture(cfg, fx), inputs, keep=True)
    assert [e.key for e in got.ledger.entries] == [e.key for e in gold.ledger.entries]
    assert [e.shape for e in got.ledger.entries] == [e.shape for e in gold.ledger.entries]
    assert got.ledger.noise == gold.ledger.noise
    first = next(e.key for e in gold.ledger.entries if e.key.name == "hidden")
    a, b = got.ledger.tensor(first), gold.ledger.tensor(first)
    assert a is not None and b is not None
    torch.testing.assert_close(a, b, atol=5e-2, rtol=5e-2)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, variant, failures):
    try:
        torch.set_num_threads(1)
        dist.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
        )
        tp = par.TPGroup(world, rank, dist.group.WORLD)
        cfg = S.tiny_config(variant, 2)
        fx = S.random_fixture(cfg, seed=2)
        inputs = _session_inputs(cfg, 3)
        ref = S.rollout(_tp_fixture(cfg, fx), inputs, keep=True)
        for ep in (None, tp_block.EPGroup(world, rank, dist.group.WORLD)):
            got = S.rollout(_tp_fixture(cfg, fx, tp, ep), inputs, keep=True)
            # whole tensors are recorded, so keys and shapes do not depend on the layout
            assert [(e.key, e.shape) for e in got.ledger.entries] == [
                (e.key, e.shape) for e in ref.ledger.entries
            ]
            first = [e.key for e in ref.ledger.entries if e.key.chunk <= 0][:12]
            for key in first:
                a, b = got.ledger.tensor(key), ref.ledger.tensor(key)
                torch.testing.assert_close(a, b, atol=5e-2, rtol=5e-2, msg=str(key))
            # the no-grad replay of the same layout is bitwise
            rp = S.replay(
                _tp_fixture(cfg, fx, tp, ep), inputs, got.trace, (1, 2), grad=False, keep=True
            )
            report = S.parity_report(got.ledger, rp.ledger, (1, 2))
            assert report["pass"], report["first_drift"]
    except Exception as exc:  # pragma: no cover - reported by the parent
        failures.put(f"rank {rank}: {type(exc).__name__}: {exc}")
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("variant", ["avatar-pro", "editing-pro"])
def test_tp2_and_ep2_sessions_over_gloo(variant):
    ctx = mp.get_context("spawn")
    failures = ctx.SimpleQueue()
    try:
        mp.spawn(_worker, args=(2, _free_port(), variant, failures), nprocs=2, join=True)
    except Exception:
        msgs = []
        while not failures.empty():
            msgs.append(failures.get())
        raise AssertionError("\n".join(msgs) or "worker failed")
