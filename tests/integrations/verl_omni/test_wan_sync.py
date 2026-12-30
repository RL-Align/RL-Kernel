# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import asyncio
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.verl_omni.wan.ipc import apply_snapshot, receive_snapshot
from rl_engine.integrations.verl_omni.wan.sync import WanSync, export_lora, export_weights
from rl_engine.moe.contract import tensor_sha256


def test_qkv_and_aliases():
    weights = {
        f"blocks.0.attn1.to_{k}.weight": torch.full((2, 2), i, dtype=torch.bfloat16)
        for i, k in enumerate("qkv")
    }
    shapes = {"blocks.0.attn1.to_qkv.weight": (6, 2)}
    (fused,) = export_weights(weights, shapes).values()
    assert torch.equal(fused, torch.cat(list(weights.values())))
    with pytest.raises(ValueError, match="wrong QKV"):
        export_weights(weights, {"blocks.0.attn1.to_qkv.weight": (3, 4)})
    with pytest.raises(ValueError, match="missing"):
        export_weights({}, shapes)
    with pytest.raises(ValueError, match="unexpected"):
        export_weights(weights, {})
    with pytest.raises(ValueError, match="duplicate"):
        export_weights({"to_q.weight": None, "transformer.to_q.weight": None}, {})


@pytest.mark.parametrize(
    "source,target",
    [
        ("attn2.to_out.0", "attn2.to_out"),
        ("ffn.net.0.proj", "ffn.net_0.proj"),
        ("ffn.net.2", "ffn.net_2"),
    ],
)
def test_export_adapter(source, target):
    layer = f"blocks.0.{source}"
    raw = {
        f"base_model.model.{layer}.lora_{side}.default.weight": torch.ones(2, 2) for side in "AB"
    }
    specs = {f"blocks.0.{target}.lora_{side}.weight": (2, 2) for side in "AB"}
    values, scales = export_lora(raw, {layer: 0.7}, specs)
    assert scales == {f"blocks.0.{target}": 0.7}
    assert set(values) == set(specs)
    for t in raw.values():
        t.zero_()
    assert all(t.all() for t in values.values())
    with pytest.raises(ValueError, match="precision"):
        export_lora({k: v.bfloat16() for k, v in raw.items()}, {layer: 1.0}, specs)
    with pytest.raises(ValueError, match="scales"):
        export_lora(raw, {}, specs)


class Engine:
    def __init__(self):
        self.base = {"scale_shift_table": torch.ones(2, dtype=torch.bfloat16)}
        self.factors = {f"blocks.0.attn1.to_q.lora_{s}.weight": torch.ones(2, 2) for s in "AB"}
        self.name = "output_scale_shift_prepare.scale_shift_table"
        self.scales = {"blocks.0.attn1.to_q": 0.7}
        self.tensors = {self.name: self.base["scale_shift_table"].clone()}
        self.version = None
        self.live_scales = {}

    def report(self, *, include_specs=False, verify_weights=False):
        assert verify_weights
        rows = []
        for rank in range(2):
            row = dict(
                rank=rank,
                version=self.version,
                scales=self.live_scales,
                digests={k: tensor_sha256(t) for k, t in self.tensors.items()},
            )
            if include_specs:
                row["specs"] = {
                    "scales": dict(self.scales),
                    "base": {self.name: (2,)},
                    "lora": {k: t.shape for k, t in self.factors.items()},
                }
            rows.append(row)
        return rows

    async def update_weights(self, weights, *, rlk_version, rlk_scales=None):
        self.version = rlk_version
        self.live_scales = rlk_scales or {}
        self.tensors.update(weights)


def test_checkpoint_and_three_versions():
    e = Engine()
    client = WanSync(e.report, 2, e.base)
    client.finish_rollout()
    client.before_replay()
    e.base["scale_shift_table"].zero_()
    asyncio.run(client.update(e, version=0, base=e.base))
    for step in (1, 2, 3):
        for t in e.factors.values():
            t.add_(1)
        asyncio.run(client.update(e, version=step, lora=e.factors, scales=e.scales))
        client.finish_rollout()
        client.before_replay()
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(client.update(e, version=3, base=e.base))
    with pytest.raises(ValueError, match="active adapter"):
        asyncio.run(client.update(e, version=4, base=e.base))
    with pytest.raises(ValueError, match="missing"):
        asyncio.run(client.update(e, version=4, lora={}, scales=e.scales))
    assert e.version == 3
    asyncio.run(client.update(e, version=4, base=e.base, lora=e.factors, scales=e.scales))
    e.live_scales.clear()
    with pytest.raises(ValueError, match="stale"):
        client.finish_rollout()


@pytest.mark.parametrize("change", ["version", "digests", "scales", "rank", "missing"])
def test_check_every_replica(change):
    e = Engine()

    def report(**kwargs):
        rows = e.report(**kwargs)
        if change == "missing":
            rows.pop()
        else:
            rows[-1][change] = 0
        return rows

    with pytest.raises(ValueError):
        WanSync(report, 2, e.base)


@pytest.mark.parametrize("dropped", [True, False])
def test_failed_write_blocks_replay(dropped):
    e = Engine()
    session = WanSync(e.report, 2, e.base)

    async def fail(weights, **kwargs):
        e.tensors.update(weights)
        if not dropped:
            raise RuntimeError("load failed")

    with pytest.raises((RuntimeError, ValueError), match="load failed|stale"):
        asyncio.run(session.update(SimpleNamespace(update_weights=fail), version=1, base=e.base))
    with pytest.raises(RuntimeError, match="unverified"):
        session.before_replay()


def test_bucket_reuse_and_duplicate():
    def receive(on_bucket_received):
        buffer = torch.ones(2)
        on_bucket_received([("a", buffer)], False)
        buffer.zero_()
        on_bucket_received([("b", buffer)], True)

    result = []
    receive_snapshot(
        SimpleNamespace(receive_weights=receive),
        lambda **kw: result.append(kw),
        version=2,
        scales=None,
    )
    assert len(result) == 1
    assert result[0]["base"]["a"].all() and not result[0]["base"]["b"].any()

    def duplicate(on_bucket_received):
        on_bucket_received([("a", torch.ones(2))] * 2, True)

    with pytest.raises(ValueError, match="duplicate"):
        receive_snapshot(SimpleNamespace(receive_weights=duplicate), None, version=2, scales=None)


@pytest.mark.parametrize("fault", ["stale", "partial", "wrong_scale"])
def test_adapter_readback_even_when_version_advanced(fault):
    e = Engine()
    for side in "AB":
        e.factors[f"blocks.0.ffn.net_2.lora_{side}.weight"] = torch.ones(2, 2)
    e.scales["blocks.0.ffn.net_2"] = 0.7
    session = WanSync(e.report, 2, e.base)
    asyncio.run(session.update(e, version=1, lora=e.factors, scales=e.scales))
    for value in e.factors.values():
        value.add_(1)

    async def broken(weights, *, rlk_version, rlk_scales):
        e.version = rlk_version
        if fault == "stale":
            return
        e.tensors.update(weights)
        if fault == "partial":
            del e.tensors["blocks.0.ffn.net_2.lora_B.weight"]
        else:
            e.live_scales["blocks.0.ffn.net_2"] = 1.0

    with pytest.raises(ValueError, match="partial"):
        asyncio.run(
            session.update(
                SimpleNamespace(update_weights=broken), version=2, lora=e.factors, scales=e.scales
            )
        )
    with pytest.raises(RuntimeError, match="unverified"):
        session.before_replay()


def test_checkpoint_bytes_and_unsupported_projection():
    e = Engine()
    with pytest.raises(ValueError, match="stale"):
        WanSync(e.report, 2, {"scale_shift_table": torch.zeros(2, dtype=torch.bfloat16)})
    client = WanSync(e.report, 2, e.base)
    e.factors["blocks.0.ffn.net_2.lora_A.weight"] = torch.ones(2, 2)
    with pytest.raises(ValueError, match="unexpected"):
        asyncio.run(client.update(e, version=0, lora=e.factors, scales=e.scales))
    assert e.version is None


@pytest.mark.parametrize("fail_load", [True, False])
def test_worker_blocks_inference_after_dropped_failure(fail_load):
    calls = []

    def receive(on_bucket_received):
        calls.append("receive")
        on_bucket_received([("weight", torch.ones(2))], True)

    def verify():
        raise ValueError("invalid binding")

    def load(**kwargs):
        calls.append("load")
        if fail_load:
            raise ValueError("write interrupted")

    pipeline = SimpleNamespace(_wan_failed=False, _wan_verify=verify)
    receiver = SimpleNamespace(receive_weights=receive)
    with pytest.raises(ValueError, match="invalid binding|write interrupted"):
        apply_snapshot(pipeline, receiver, load, version=0, scales=None)
    assert pipeline._wan_failed
    with pytest.raises(RuntimeError, match="no verified"):
        apply_snapshot(pipeline, receiver, load, version=1, scales=None)
    assert calls == ["receive", "load", "receive"]


def test_verify_once_before_sleep_and_invalidate_on_sync():
    engine = Engine()
    calls = []
    asleep = False

    def report(**kwargs):
        assert not asleep, "reading sleeping weights"
        calls.append(kwargs)
        return engine.report(**kwargs)

    session = WanSync(report, 2, engine.base)
    for version in (None, 0, 1):
        if version is not None:
            asyncio.run(session.update(engine, version=version, base=engine.base))
        with pytest.raises(RuntimeError, match="before sleep"):
            session.before_replay()
        session.finish_rollout()
        asleep = True
        for _ in range(24):
            session.before_replay()
        asleep = False
    assert len(calls) == 6
    engine.version = 2
    with pytest.raises(ValueError, match="stale"):
        session.finish_rollout()
    with pytest.raises(RuntimeError, match="unverified"):
        session.before_replay()


def test_refuse_mismatched_target_scale():
    engine = Engine()
    session = WanSync(engine.report, 2, engine.base)
    with pytest.raises(ValueError, match="unexpected adapter scales"):
        asyncio.run(
            session.update(
                engine, version=1, lora=engine.factors, scales=dict.fromkeys(engine.scales, 1.0)
            )
        )
    assert engine.version is None


def test_replicas_must_agree_on_specs():
    engine = Engine()

    def report(**kwargs):
        rows = engine.report(**kwargs)
        rows[1]["specs"]["base"][engine.name] = (3,)
        return rows

    with pytest.raises(ValueError, match="inconsistent"):
        WanSync(report, 2, engine.base)


def test_refuse_cast_base():
    engine = Engine()
    with pytest.raises(ValueError, match="precision"):
        WanSync(engine.report, 2, {"scale_shift_table": torch.ones(2)})


@pytest.mark.parametrize(
    "name,ends", [("a", [False]), ("a", [True, True]), ("a.lora_A.weight", [True])]
)
def test_bad_stream_never_reaches_worker(name, ends):
    def receive(on_bucket_received):
        for last in ends:
            on_bucket_received([(name, torch.ones(1))], last)

    with pytest.raises(ValueError, match="incomplete|after end"):
        receive_snapshot(SimpleNamespace(receive_weights=receive), None, version=1, scales=None)


def test_staging_failure_releases_views_and_drains_before_raising():
    import weakref

    acknowledgements = []
    staged = []
    pipeline = SimpleNamespace(_wan_failed=False, _wan_verify=lambda: pytest.fail("verified"))

    class View:
        def detach(self):
            return self

        def clone(self):
            if staged:
                raise torch.OutOfMemoryError("snapshot staging")
            value = torch.ones(1)
            staged.append(weakref.ref(value))
            return value

    def receive(on_bucket_received):
        failed = View()
        ref = weakref.ref(failed)
        on_bucket_received([("a", View()), ("b", failed)], False)
        acknowledgements.append(1)
        del failed
        assert ref() is None and staged[0]() is None
        # The receiver must still acknowledge the remaining buckets without staging.
        on_bucket_received([("c", None)], False)
        acknowledgements.append(2)
        on_bucket_received([("d", None)], True)
        acknowledgements.append(3)

    def unexpected_load(**kwargs):
        pytest.fail("partial write")

    with pytest.raises(torch.OutOfMemoryError, match="snapshot staging"):
        apply_snapshot(
            pipeline,
            SimpleNamespace(receive_weights=receive),
            unexpected_load,
            version=1,
            scales=None,
        )
    assert pipeline._wan_failed
    assert acknowledgements == [1, 2, 3]


@pytest.mark.parametrize("spec", [None, {}, {"unrelated": 0.7}])
def test_lora_binding_requires_target_scales(spec):
    engine = Engine()

    def report(**kwargs):
        rows = engine.report(**kwargs)
        for row in rows:
            if spec is None:
                del row["specs"]["scales"]
            else:
                row["specs"]["scales"] = spec
        return rows

    with pytest.raises(ValueError, match="adapter scales"):
        WanSync(report, 2, engine.base)


def test_base_only_binding_without_adapter_scales():
    engine = Engine()

    def report(**kwargs):
        rows = engine.report(**kwargs)
        for row in rows:
            row["specs"]["lora"] = {}
            del row["specs"]["scales"]
        return rows

    WanSync(report, 2, engine.base)


@pytest.mark.parametrize("scale", [True, float("nan"), float("inf"), "0.7"])
def test_invalid_bound_scale(scale):
    engine = Engine()
    engine.scales = dict.fromkeys(engine.scales, scale)
    with pytest.raises(ValueError, match="invalid LoRA scale"):
        WanSync(engine.report, 2, engine.base)


def test_scale_drift_is_rejected_before_transfer():
    engine = Engine()
    session = WanSync(engine.report, 2, engine.base)
    asyncio.run(session.update(engine, version=1, lora=engine.factors, scales=engine.scales))
    engine.scales = dict.fromkeys(engine.scales, 1.0)
    with pytest.raises(ValueError, match="unexpected adapter scales"):
        asyncio.run(session.update(engine, version=2, lora=engine.factors, scales=engine.scales))
    assert engine.version == 1
