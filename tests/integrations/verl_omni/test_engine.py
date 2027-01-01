# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The ``rl_kernel_h3`` engine on CPU, over a fake ``H3GridActor`` with a tiny elementwise model.

Everything around the actor is real: verl-omni's H3 adapter, scheduler and FlowGRPO loss, and verl's
micro-batching.
"""
# flake8: noqa: E402

from __future__ import annotations

import pytest

pytest.importorskip("verl_omni", reason="needs verl-omni (scripts/h3_verl_omni/setup.sh)")

import io
import os
import pkgutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import verl_omni
from hydra import compose, initialize_config_dir
from torch import nn

try:
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.utils.tensor import tensordict_utils as tu
except ImportError:
    from verl.utils import tensordict_utils as tu
    from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import FSDPOptimizerConfig
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.base import EngineRegistry
from verl_omni.pipelines.minimax_h3_flow_grpo import common as h3c
from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.utils.losses import diffusion_loss

from rl_engine.backends.shared.triton.reduction import row_mean
from rl_engine.integrations.engines.train.h3_grid_actor import H3GridActor
from rl_engine.integrations.verl_omni import digests as dg
from rl_engine.integrations.verl_omni.engine import h3_engine
from rl_engine.integrations.verl_omni.engine.config import (
    RLKernelH3DiffusionActorConfig,
    RLKernelH3EngineConfig,
)

from .ranks import Ranks

VIDEO_ROWS, AUDIO_ROWS, TEXT_LEN = 4, 2, 3
SDE_STEPS = (2, 3)  # the scheduler steps of the synthetic trajectories
STEPS = len(SDE_STEPS)
VIDEO_MASK = torch.tensor([False, True, True, True])  # one conditioning row
SIGMAS = h3c.h3_sigma_schedules(10)


def _model_config(**overrides):
    values = dict(
        lora_rank=64,
        lora_alpha=128,
        target_modules=list(h3_engine.H3_RECIPE_LORA_TARGETS),
        lora_init_weights="gaussian",
        lora_adapter_path=None,
        target_parameters=None,
        exclude_modules=None,
        lora_dtype=None,
        policy_state_adapters=("default",),
        lora={},
        config_path=None,
        local_path="/ckpt/FL2VA",
        transformer_subfolder="transformer",
        architecture="MiniMaxH3Pipeline",
        algorithm="flow_grpo",
        external_lib=None,
        algo=SimpleNamespace(noise_level=0.8, sde_type="cps"),
    )
    return SimpleNamespace(**{**values, **overrides})


class FakeGridActor:
    """``H3GridActor``'s surface over ``video * wv`` and ``audio * wa``."""

    pipeline, scale = None, 2.0
    rollout_position = H3GridActor.rollout_position

    def __init__(self, engine, ranks=None):
        self.wv = nn.Parameter(torch.linspace(0.9, 1.1, h3c.H3_VIDEO_WIDTH))
        self.wa = nn.Parameter(torch.linspace(1.1, 0.9, h3c.H3_AUDIO_WIDTH))
        self.dp, self.dp_rank = engine.dp, engine.dp_rank
        self.replica, tp_rank = divmod(engine.rank, engine.tp)
        self.grid = SimpleNamespace(tp=engine.tp, cp=engine.cp, tp_rank=tp_rank, dp_group="column")
        self.ranks, self.ran, self.pending = ranks, [], []

    def parameters(self):
        return [self.wv, self.wa]

    def forward(self, inputs):
        video, audio = inputs["hidden_states"], inputs["audio_hidden_states"]
        return video.float() * self.wv, audio.float() * self.wa

    def _add(self, grads):
        for p, grad in zip(self.parameters(), grads, strict=True):
            p.grad = grad.clone() if p.grad is None else p.grad.add_(grad)

    def forward_backward(self, inputs, loss_fn, defer=None):
        assert (defer is None) == (self.dp == 1)
        with torch.enable_grad():
            loss = loss_fn(*self.forward(inputs))
            grads = torch.autograd.grad(loss, self.parameters())
        self.ran.append(defer)
        if defer is None:
            self._add(grads)
        else:
            self.pending.append((defer, grads))

    def exchange(self):
        mine, self.pending = self.pending, []
        everyone = [entry for got in self.ranks.all_gather(mine) for entry in got]
        for _, grads in sorted(everyone, key=lambda entry: entry[0]):
            self._add(grads)

    def finish_grads(self):
        pass

    def clip_grad_norm_(self, max_norm):
        return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def export(self, directory, *, rollout_tp=None):
        path = os.path.join(directory, "shard.pt")
        torch.save(self.rollout_position(rollout_tp), path)
        return {"path": path}

    def checkpoint_state(self, optimizer):
        lora = [p.detach().clone() for p in self.parameters()]
        return {"lora": lora, "optimizer": optimizer.state_dict()}

    def load_checkpoint_state(self, state, optimizer):
        with torch.no_grad():
            for p, saved in zip(self.parameters(), state["lora"], strict=True):
                p.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])


def _new_engine(monkeypatch, rank=0, world=8, model=None, optim=None, **engine_config):
    fake_dist = SimpleNamespace(
        get_rank=lambda: rank, get_world_size=lambda: world, barrier=lambda: None
    )
    monkeypatch.setattr(h3_engine, "dist", fake_dist)
    return h3_engine.RLKernelH3Engine(
        _model_config(**(model or {})),
        RLKernelH3EngineConfig(**engine_config),
        FSDPOptimizerConfig(**{"lr": 3e-4, "clip_grad": 1.0, **(optim or {})}),
        None,
    )


def _schedulers():
    pair = FlowMatchSDEDiscreteScheduler(), FlowMatchSDEDiscreteScheduler()
    for scheduler, sigmas in zip(pair, SIGMAS, strict=True):
        h3c.configure_flow_scheduler(scheduler, sigmas, torch.device("cpu"))
    return pair


def _engine(monkeypatch, rank=0, ranks=None, **engine_config):
    """An engine with what ``initialize()`` builds on the GPU replaced by CPU stand-ins."""
    monkeypatch.setattr(diffusers_impl, "device_name", "cpu")
    # The strict transition may be installed (test_rollout.py): a CPU stand-in for its CUDA kernel.
    monkeypatch.setattr(row_mean, "row_sums", lambda flat: flat.sum(dim=1))
    engine = _new_engine(monkeypatch, rank, **engine_config)
    engine._device = torch.device("cpu")
    engine.actor = FakeGridActor(engine, ranks)
    engine.optimizer = torch.optim.AdamW(engine.actor.parameters(), lr=3e-4, weight_decay=1e-4)
    engine.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(engine.optimizer, lambda _: 1.0)
    engine.scheduler = _schedulers()
    return engine


def _loss_fn():
    loss = DiffusionLossConfig(loss_mode="flow_grpo")
    config = RLKernelH3DiffusionActorConfig(rollout_n=1, diffusion_loss=loss)
    return partial(diffusion_loss, config=config)


def _transition(scheduler, sample, velocity, step, prev_sample):
    return h3c.sample_h3_transition(
        scheduler, sample, velocity, step, noise_level=0.8, sde_type="cps", prev_sample=prev_sample
    )


def _batch(n, engine, seed=0):
    """``n`` T2VA trajectories as the H3 rollout stores them, with the digests a rollout of the
    engine's model records (computed here without the engine)."""
    gen = torch.Generator().manual_seed(seed)
    wv, wa = (p.detach() for p in engine.actor.parameters())
    schedulers, seq_len = _schedulers(), TEXT_LEN + VIDEO_ROWS + AUDIO_ROWS
    rows: dict[str, list] = {}
    for _ in range(n):
        latents, next_latents, digests = [], [], []
        for step in SDE_STEPS:
            v = torch.randn(1, VIDEO_ROWS, h3c.H3_VIDEO_WIDTH, generator=gen)
            a = torch.randn(1, AUDIO_ROWS, h3c.H3_AUDIO_WIDTH, generator=gen)
            next_v = v + 0.05 * torch.randn(v.shape, generator=gen)
            next_a = a + 0.05 * torch.randn(a.shape, generator=gen)
            latents.append(h3c.flatten_joint_latents(v, a))
            next_latents.append(h3c.flatten_joint_latents(next_v, next_a))
            v, next_v = v[:, VIDEO_MASK], next_v[:, VIDEO_MASK]
            v_mean = _transition(schedulers[0], v, v * wv, step, next_v)[2]
            a_mean = _transition(schedulers[1], a, a * wa, step, next_a)[2]
            digests.append((dg.h3_pair_digest(v * wv, a * wa), dg.h3_pair_digest(v_mean, a_mean)))
        velocity, mean = (torch.stack(column)[None] for column in zip(*digests, strict=True))
        sample = {
            "all_latents": torch.stack(latents, dim=1),
            "all_next_latents": torch.stack(next_latents, dim=1),
            "all_timesteps": torch.tensor([[1.0 - float(SIGMAS[0][s]) for s in SDE_STEPS]]),
            "h3_audio_timesteps": torch.tensor([[1.0 - float(SIGMAS[1][s]) for s in SDE_STEPS]]),
            "h3_step_indices": torch.tensor([SDE_STEPS]),
            "h3_video_rows": torch.tensor([VIDEO_ROWS]),
            "h3_audio_rows": torch.tensor([AUDIO_ROWS]),
            "h3_seq_len": torch.tensor([seq_len]),
            "h3_position_ids": torch.arange(seq_len * 3).reshape(1, seq_len, 3),
            "h3_token_tags": torch.tensor([[1] * TEXT_LEN + [0] * VIDEO_ROWS + [2] * AUDIO_ROWS]),
            "h3_text_indices": torch.arange(TEXT_LEN)[None],
            "h3_video_indices": torch.arange(TEXT_LEN, TEXT_LEN + VIDEO_ROWS)[None],
            "h3_audio_indices": torch.arange(TEXT_LEN + VIDEO_ROWS, seq_len)[None],
            "h3_video_update_mask": VIDEO_MASK[None],
            "prompt_embeds": torch.randn(1, TEXT_LEN, 8, generator=gen),
            "prompt_embeds_mask": torch.ones(1, TEXT_LEN, dtype=torch.long),
            "advantages": torch.randn(1, 1, generator=gen).expand(1, STEPS).clone(),
            "old_log_probs": torch.zeros(1, STEPS),
            dg.VELOCITY_DIGEST_FIELD: velocity,
            dg.MEAN_DIGEST_FIELD: mean,
        }
        for key, value in sample.items():
            rows.setdefault(key, []).append(value)
    data = tu.get_tensordict({key: torch.cat(values) for key, values in rows.items()})
    tu.assign_non_tensor(data, micro_batch_size_per_gpu=1)
    return data


def _scored(engine, data):
    """The old-log-prob pass, stored in the batch as the trainer does."""
    out = engine.infer_batch(data)
    data["old_log_probs"] = out["model_output"]["log_probs"].clone()
    return out


def _train(engine, data):
    engine.optimizer_zero_grad()
    return engine.forward_backward_batch(data, _loss_fn(), forward_only=False)


# --- selection and refusals


def test_the_recipes_config_selects_the_engine(monkeypatch):
    try:
        from verl.utils.misc.import_utils import import_external_libs
    except ImportError:
        from verl.utils.import_utils import import_external_libs

    import_external_libs("rl_engine.integrations.verl_omni.engine.h3_engine")
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    engine_cls = EngineRegistry.get_engine_cls("diffusion_model", "rl_kernel_h3")
    assert engine_cls is h3_engine.RLKernelH3Engine

    config_dir = Path(verl_omni.__file__).resolve().parent / "trainer" / "config"
    overrides = [
        "hydra.searchpath=[pkg://rl_engine.integrations.verl_omni.hydra_config]",
        "+rl_kernel=h3_t2va_lora",
        # As verl-omni's script does.
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
    ]
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose("diffusion_trainer", overrides=overrides).actor_rollout_ref
    actor = omega_conf_to_dataclass(cfg.actor)
    assert isinstance(actor, RLKernelH3DiffusionActorConfig) and actor.strategy == "rl_kernel_h3"
    assert (actor.engine.tp, actor.engine.cp, actor.engine.dp) == (4, 1, 2)
    assert cfg.rollout.enforce_eager and not cfg.rollout.step_execution
    worker = cfg.rollout.engine_kwargs.vllm_omni.worker_extension_cls
    for name in (cfg.model.external_lib, cfg.rollout.external_lib, worker):
        assert pkgutil.resolve_name(name)
    assert isinstance(actor.optim, FSDPOptimizerConfig)
    assert omega_conf_to_dataclass(cfg.ref).engine.forward_only is True


MODEL_REFUSALS = [
    {"architecture": "QwenImagePipeline"},
    {"lora_rank": 0},
    {"target_modules": ["to_q", "to_k", "to_v"]},
    {"target_modules": "all-linear"},
    {"lora_init_weights": "pissa"},
    {"lora_adapter_path": "/some/adapter"},
    {"exclude_modules": "proj_out"},
    {"lora_dtype": "float32"},
    {"policy_state_adapters": ("default", "old")},
    {"lora": {"merge": True}},
]
OPTIM_REFUSALS = [
    {"optimizer": "SGD"},
    {"override_optimizer_config": {"eps": 1e-6}},
    {"clip_grad": 0.0},
    {"lr_scheduler_type": "cosine"},
    {"lr_warmup_steps": 10},
    {"lr_warmup_steps_ratio": 0.1},
]


@pytest.mark.parametrize(
    "refused", [{"model": m} for m in MODEL_REFUSALS] + [{"optim": o} for o in OPTIM_REFUSALS]
)
def test_refuses_settings_the_grid_does_not_implement(monkeypatch, refused):
    with pytest.raises(ValueError, match="rl_kernel_h3 engine needs"):
        _new_engine(monkeypatch, **refused)


def test_refuses_what_the_grid_cannot_serve(monkeypatch):
    with pytest.raises(ValueError, match="does not fill"):
        _new_engine(monkeypatch, world=4)
    with pytest.raises(NotImplementedError, match="no reference policy"):
        _new_engine(monkeypatch, forward_only=True)
    with pytest.raises(TypeError, match="diffusion/model_engine=rl_kernel_h3"):
        h3_engine.RLKernelH3Engine(None, FSDPEngineConfig(), None, None)
    engine = _engine(monkeypatch)
    engine.to("cpu", model=False, optimizer=False, grad=False)  # BaseEngineCtx on every exit
    for refused in (
        lambda: engine.to("cpu"),
        engine.disable_adapter,
        lambda: engine.save_checkpoint("/ckpt", "hdfs://ckpt"),
    ):
        with pytest.raises(NotImplementedError):
            refused()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"param_offload": True},
        {"optimizer_offload": True},
        {"tp": 8, "cp": 1},
        {"cp": 2, "dp": 2},
        {"rollout_tp": 2},
        {"tp": 1, "cp": 1, "dp": 8, "rollout_tp": 3},
        {"cp_mode": "allgather"},
        {"attention": "sdpa"},
        {"attention": "fa4"},  # needs cp_mode="ulysses"
        {"lora_gemm": "tc"},
        {"strict_boundaries": True},  # needs refiner_lora=False
        {"strategy": "fsdp2"},
        {"sequence_parallel": 1},
    ],
)
def test_engine_config_refusals(kwargs):
    with pytest.raises(ValueError):
        RLKernelH3EngineConfig(**kwargs)


def test_refuses_micro_batches_above_one_and_missing_digests(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(2, engine)
    tu.assign_non_tensor(data, micro_batch_size_per_gpu=2)
    with pytest.raises(ValueError, match="must be 1, got 2"):
        engine.infer_batch(data)
    with pytest.raises(KeyError, match="rlk_h3_velocity_digest"):
        data = _batch(2, engine)
        engine.infer_batch(data.exclude(dg.VELOCITY_DIGEST_FIELD))


# --- topology


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize(
    "tp, cp, dp, rollout_tp", [(4, 2, 1, 0), (4, 1, 2, 4), (2, 1, 4, 0), (1, 1, 8, 2), (1, 1, 8, 4)]
)
def test_ranks_and_the_rollout_worker_each_one_feeds(monkeypatch, rank, tp, cp, dp, rollout_tp):
    engine = _engine(monkeypatch, rank, tp=tp, cp=cp, dp=dp, rollout_tp=rollout_tp)
    assert engine.dp_rank == rank // (tp * cp)
    assert engine.transformer_dir == "/ckpt/FL2VA/transformer"
    # verl sees one replica: every rank gets the whole batch and rank 0 reports it.
    assert (engine.get_data_parallel_rank(), engine.get_data_parallel_size()) == (0, 1)
    assert engine.get_data_parallel_group() is None
    assert engine.is_mp_src_rank_with_outputs() is (rank == 0)
    # The shard is the cut of the rollout worker on this GPU: rank r is TP rank r % size there.
    size = rollout_tp or tp
    base, options = engine.get_per_tensor_param(base_sync_done=False)
    assert list(base) == [] and options == engine.get_lora_peft_config()
    pieces = [piece for _, piece in engine.get_per_tensor_param(base_sync_done=True)[0]]
    shard = io.BytesIO(torch.cat(pieces).numpy().tobytes())
    assert torch.load(shard) == (size, rank // size, rank % size)


# --- replay and gradients


def _reference_pass(engine, micro_batch, step, gradient_accumulation_steps):
    """One pass of verl-omni's FSDP engine on the fake model, outside the engine."""
    inputs, _ = MiniMaxH3FlowGRPO.prepare_model_inputs(
        None,
        _model_config(),
        *(micro_batch[k] for k in ("all_latents", "all_timesteps")),
        *(micro_batch[k] for k in ("prompt_embeds", "prompt_embeds_mask")),
        None,
        None,
        micro_batch,
        step,
    )
    velocity = engine.actor.forward(inputs)
    log_prob, mean, *_ = MiniMaxH3FlowGRPO.forward_and_sample_previous_step(
        h3_engine._GridVelocity(*velocity),
        _schedulers(),
        _model_config(),
        inputs,
        None,
        micro_batch,
        step,
    )
    data = tu.get_tensordict(
        {key: micro_batch[key][:, step] for key in ("old_log_probs", "advantages")}
    )
    tu.assign_non_tensor(data, gradient_accumulation_steps=gradient_accumulation_steps, sp_size=1)
    output = {"log_probs": log_prob, "prev_sample_mean": mean}
    return _loss_fn()(model_output=output, data=data, dp_group=None)[0], log_prob


def test_replay_matches_verl_omni(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(3, engine)
    tu.assign_non_tensor(data, use_dynamic_bsz=True)  # what the worker injects
    out = engine.infer_batch(data)["model_output"]
    assert out["log_probs"].shape == (3, STEPS)
    for i in range(3):
        for step in range(STEPS):
            _, log_prob = _reference_pass(engine, data[i : i + 1], step, 1)
            assert torch.equal(out["log_probs"][i, step], log_prob[0])


def test_gradient_scale_is_that_of_fsdp2_over_two_ranks(monkeypatch):
    """FSDP2 on W ranks divides each loss by a rank's own passes, then averages the ranks."""
    n, world = 4, 2
    engine = _engine(monkeypatch)
    data = _batch(n, engine, seed=3)
    _scored(engine, data)
    out = _train(engine, data)
    assert [len(per_sample) for per_sample in out["loss"]] == [STEPS] * n
    grads = [p.grad.clone() for p in engine.actor.parameters()]
    engine.optimizer_zero_grad()
    for i in range(n):
        for step in range(STEPS):
            loss, _ = _reference_pass(engine, data[i : i + 1], step, n // world * STEPS)
            (loss / world).backward()
    for got, want in zip(grads, engine.actor.parameters(), strict=True):
        assert got.abs().sum() > 0
        torch.testing.assert_close(got, want.grad, rtol=1e-5, atol=1e-9)


def test_train_pass_keeps_upstream_output_structure(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(2, engine)
    _scored(engine, data)
    out = _train(engine, data)
    assert out["model_output"] == {} and "actor/pg_clipfrac" in out["metrics"]
    tu.assign_non_tensor(data, return_model_output=True)
    out = _train(engine, data)["model_output"]
    assert "log_probs" in out  # the other outputs depend on the verl-omni version
    assert out["log_probs"].shape == (2, STEPS)


@pytest.mark.parametrize("grad, steps", [(1.0, 1), (float("nan"), 0)])
def test_optimizer_step_runs_only_on_a_finite_norm(monkeypatch, grad, steps):
    engine = _engine(monkeypatch)
    params = engine.actor.parameters()
    before = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.full_like(p, grad)
    norm = engine.optimizer_step()
    assert norm == pytest.approx((96 + 32) ** 0.5 * grad, nan_ok=True)
    assert [torch.equal(a, b) for a, b in zip(before, params, strict=True)] == [not steps] * 2
    assert engine.lr_scheduler_step() == pytest.approx(3e-4)


def test_leaving_train_mode_drops_the_gradients(monkeypatch):
    engine = _engine(monkeypatch)
    engine.actor.wv.grad = torch.ones_like(engine.actor.wv)
    with engine.eval_mode():
        assert engine.mode == "eval"
    assert engine.actor.wv.grad is not None
    with engine.train_mode():
        assert engine.mode == "train"
    assert engine.mode is None and engine.actor.wv.grad is None


# --- digests


def test_mismatches_are_counted_and_logged_with_the_next_training_pass(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(3, engine)
    data[dg.VELOCITY_DIGEST_FIELD][1, 0, 2] += 1  # sample 1, step 0, audio
    data[dg.MEAN_DIGEST_FIELD][2, 1, 0] += 1  # sample 2, step 1, video
    data[dg.MEAN_DIGEST_FIELD][2, 1, 3] += 1  # sample 2, step 1, audio
    want = {
        "rlk_velocity_mismatch": 1,
        "rlk_mean_mismatch": 2,
        "rlk_digests_compared": 4 * 3 * STEPS,
    }
    assert want.items() <= _scored(engine, data)["metrics"].items()
    assert want.items() <= _train(engine, data)["metrics"].items()
    assert not want.keys() & _train(engine, data)["metrics"].keys()  # once


def test_training_passes_are_compared_while_the_rollout_holds_this_lora(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(2, engine)
    _scored(engine, data)
    skipped = {"rlk_train_digests_skipped": 4 * 2 * STEPS}
    assert skipped.items() <= _train(engine, data)["metrics"].items()  # nothing exported yet

    engine.get_per_tensor_param(base_sync_done=True)
    metrics = _train(engine, data)["metrics"]
    assert metrics["rlk_train_velocity_mismatch"] == metrics["rlk_train_mean_mismatch"] == 0
    assert metrics["rlk_train_digests_compared"] == 4 * 2 * STEPS

    engine.optimizer_step()
    assert skipped.items() <= _train(engine, data)["metrics"].items()
    # The old-log-prob pass always compares, and the LoRA moved.
    assert engine.infer_batch(data)["metrics"]["rlk_velocity_mismatch"] > 0


# --- checkpoint


def test_a_resumed_run_continues_like_the_uninterrupted_one(monkeypatch, tmp_path):
    def step(engine):
        for p in engine.actor.parameters():
            p.grad = torch.ones_like(p)
        engine.optimizer_step()
        engine.lr_scheduler_step()

    engine, paths = _engine(monkeypatch), [str(tmp_path / f"global_step_{i}") for i in range(3)]
    for path in paths:
        step(engine)
        engine.save_checkpoint(path, None, 0, max_ckpt_to_keep=2)
    assert [os.path.isdir(path) for path in paths] == [False, True, True]
    resumed = _engine(monkeypatch)
    resumed.get_per_tensor_param(base_sync_done=True)
    resumed.load_checkpoint(paths[2], None, False)
    assert resumed._sent_version is None  # the rollout holds another LoRA than the checkpoint's
    for run in (engine, resumed):
        step(run)
    for a, b in zip(engine.actor.parameters(), resumed.actor.parameters(), strict=True):
        assert torch.equal(a, b)
    assert resumed.lr_scheduler.last_epoch == 4
    with pytest.raises(FileNotFoundError):
        _engine(monkeypatch, rank=4).load_checkpoint(paths[2])


# --- data parallelism inside the engine


def _plain(metrics):
    """Metrics comparable with ``==``: a verl ``Metric`` as its aggregation and values."""
    return {
        k: (str(v.aggregation), list(map(float, v.values))) if hasattr(v, "aggregation") else v
        for k, v in metrics.items()
    }


def _dp2(monkeypatch):
    ranks = Ranks(2)
    engines = [_engine(monkeypatch, 4 * r, ranks, cp=1, dp=2) for r in range(2)]

    def all_gather_object(out, obj, group):
        assert group == "column"
        out[:] = ranks.all_gather(obj)

    h3_engine.dist.all_gather_object = all_gather_object
    return ranks, engines


def test_dp2_splits_the_passes_and_matches_dp1(monkeypatch):
    def step(engine):
        data = _batch(3, engine, seed=5)
        return _scored(engine, data), _train(engine, data)

    single = _engine(monkeypatch)
    want = step(single)
    ranks, engines = _dp2(monkeypatch)
    for r, got in enumerate(ranks.run(lambda r: step(engines[r]))):
        assert engines[r].actor.ran == list(range(r, 3 * STEPS, 2))
        assert torch.equal(
            got[0]["model_output"]["log_probs"], want[0]["model_output"]["log_probs"]
        )
        for mine, reference in zip(got, want, strict=True):
            assert mine["loss"] == reference["loss"]
            assert _plain(mine["metrics"]) == _plain(reference["metrics"])
        for a, b in zip(engines[r].actor.parameters(), single.actor.parameters(), strict=True):
            assert torch.equal(a.grad, b.grad)


def test_dp2_refuses_a_missing_pass(monkeypatch):
    ranks, engines = _dp2(monkeypatch)
    for error in ranks.run(lambda r: engines[r]._gather_passes({0: ({}, [0, 0])}, 2)):
        assert isinstance(error, RuntimeError) and "ran passes [0] of 2" in str(error)
