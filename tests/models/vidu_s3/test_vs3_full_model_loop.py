# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 44 full-model gate: its checks on tiny fixtures, and adapter placement."""

from __future__ import annotations

import pytest
import torch

from benchmarks.vidu_s3 import row44_full_model_gate as R
from benchmarks.vidu_s3._gate import Gate
from benchmarks.vidu_s3.row53_full_mini_gate import session_for
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.lora import AdapterError, LoRASpec, init_adapter
from rl_engine.models.vidu_s3.replay_provider import ProviderError, ReplayProvider
from tests.models.vidu_s3.test_vs3_replay_provider import DENSE, fake_lora


def tiny(variant):
    cfg = S.tiny_config(variant)
    _, inputs, windows = session_for(cfg, None, "cpu", grid=(1, 2))
    return S.random_fixture(cfg, seed=1), inputs, windows


@pytest.mark.parametrize("variant", R.VARIANTS)
def test_every_check_passes_on_a_tiny_fixture(variant):
    fx, inputs, windows = tiny(variant)
    g = Gate("t")
    hist = R.run(
        g, fx, inputs, windows[-1], steps=3, rank=4, lr=2e-3, arm="golden", linear_fn=fake_lora
    )
    assert len(hist) == 3 and len(g.checks) == 7
    assert all(c["pass"] for c in g.checks), [c for c in g.checks if not c["pass"]]


def test_a_zero_learning_rate_fails_the_effect_checks():
    fx, inputs, windows = tiny("avatar-mini")
    g = Gate("t")
    R.run(g, fx, inputs, windows[0], steps=3, rank=4, lr=0.0, arm="golden", linear_fn=fake_lora)
    bad = {c["name"].rsplit(".", 1)[1] for c in g.checks if not c["pass"]}
    assert bad == {"every_update_effective", "missed_sync_is_visible", "loss_finite_and_falls"}


def test_loss_ends_average_up_to_five_steps():
    assert R.loss_ends([4.0, 1.0, 3.0]) == (4.0, 3.0)
    assert R.loss_ends([float(x) for x in range(20)]) == (2.0, 17.0)


def test_prefix_comparison():
    ref = [{"loss": 2.0, "adapter": "a"}, {"loss": 1.0, "adapter": "b"}]
    longer = [*ref, {"loss": 0.5, "adapter": "c"}]
    assert R.compare_prefix(longer, ref) == {
        "common_steps": 2,
        "first_difference": None,
        "equal": True,
    }
    other = [ref[0], {"loss": 1.0, "adapter": "x"}]
    assert R.compare_prefix(longer, other)["first_difference"] == 1
    assert not R.compare_prefix(longer, [])["equal"]


def test_adapter_follows_the_layer_devices():
    cfg = S.tiny_config("avatar-pro")
    spec = LoRASpec(4, 8.0, kinds=DENSE)
    ad = init_adapter(cfg, range(2), spec, seed=0, layer_devices=("cpu", "meta"))
    for key, pair in ad.tensors.items():
        want = "cpu" if key.startswith("vidu_blocks.0.") else "meta"
        assert {t.device.type for t in pair} == {want}
    plain = init_adapter(cfg, range(2), spec, seed=0)
    same = init_adapter(cfg, range(2), spec, seed=0, layer_devices=("cpu", "cpu"))
    assert all(torch.equal(x, y) for x, y in zip(plain.parameters(), same.parameters()))
    with pytest.raises(AdapterError, match="layer devices"):
        init_adapter(cfg, range(2), spec, seed=0, layer_devices=("cpu",))


def test_provider_refuses_an_adapter_on_another_device(monkeypatch):
    fx, inputs, _ = tiny("avatar-mini")
    spec = LoRASpec(4, 8.0, kinds=DENSE)
    ad = init_adapter(fx.cfg, range(2), spec, seed=0, layer_devices=("cpu", "meta"))
    monkeypatch.setattr(
        "rl_engine.models.vidu_s3.replay_provider.validate_adapter", lambda *a: None
    )
    with pytest.raises(ProviderError, match="not on the device"):
        ReplayProvider(fx, inputs, component="avatar-mini", adapter=ad)
