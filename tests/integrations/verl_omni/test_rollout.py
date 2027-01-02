# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The rollout side on CPU: step digests, strict transition and the weights verl-omni's sync brings.

The transition's arithmetic is tested in ``tests/models/minimax_h3``. The pipeline's recording and
the digests' way to the actor are not tested here: when they break, the engine refuses the first
batch.
"""
# flake8: noqa: E402

import pytest

pytest.importorskip("verl_omni", reason="needs verl-omni (scripts/h3_verl_omni/setup.sh)")

import importlib
from pathlib import Path
from types import SimpleNamespace

import torch
from verl_omni.pipelines.minimax_h3_flow_grpo import common
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

# Before worker_extension, whose import replaces it.
upstream_transition = common.sample_h3_transition

from rl_engine.integrations.verl_omni import digests as dg
from rl_engine.integrations.verl_omni.rollout import pipeline, transition
from rl_engine.integrations.verl_omni.rollout.worker_extension import RLKernelH3OmniWorkerExtension


def test_a_mismatch_is_one_modality_of_one_step():
    video, audio = torch.randn(1, 5, 96), torch.randn(1, 3, 32)
    digest = dg.h3_pair_digest(video, audio)
    assert torch.equal(digest, dg.h3_pair_digest(video[0], audio[0]))  # the batch axis is no byte
    one_ulp = video.clone()
    one_ulp[0, 2, 7] = torch.nextafter(one_ulp[0, 2, 7], torch.tensor(1e9))
    steps = torch.stack([digest, digest])
    changed = torch.stack([digest, dg.h3_pair_digest(one_ulp, audio + 1)])
    assert dg.count_mismatches(steps, steps.clone()) == 0
    assert dg.count_mismatches(steps, changed) == 2  # both modalities of the second step
    with pytest.raises(ValueError):
        dg.count_mismatches(steps, digest)


def test_the_recorder_pairs_video_and_audio_inside_its_block():
    video, audio = torch.randn(1, 5, 96), torch.randn(1, 3, 32)
    with dg.record_sde_steps() as recorder:
        dg.observe_transition(video, video + 1)
        with pytest.raises(RuntimeError, match="audio half"):
            recorder.fields()
        dg.observe_transition(audio, audio + 1)
    dg.observe_transition(video, video)  # outside the block: ignored
    velocity, mean = recorder.fields().values()
    assert torch.equal(velocity, dg.h3_pair_digest(video, audio)[None, None])
    assert torch.equal(mean, dg.h3_pair_digest(video + 1, audio + 1)[None, None])


@pytest.mark.parametrize("modality, width", enumerate((96, 32)))
def test_the_strict_step_is_bitwise_upstream(modality, width):
    held = [getattr(importlib.import_module(m), transition.NAME) for m in transition.T2VA_MODULES]
    assert held == [transition.strict_sample_h3_transition] * 3
    scheduler = FlowMatchSDEDiscreteScheduler()
    common.configure_flow_scheduler(scheduler, common.h3_sigma_schedules(10)[modality], "cpu")
    for step in range(10):
        sample, velocity = torch.randn(2, 1, 12, width)
        for scoring in (True, False):
            outs = []
            for fn in (upstream_transition, held[0]):
                gen = torch.Generator().manual_seed(7)
                how = {"prev_sample": sample + 0.01} if scoring else {"generator": gen}
                how |= dict(noise_level=0.8, sde_type="cps", return_log_prob=False)
                outs.append(fn(scheduler, sample, velocity, step, **how))
            for want, got in zip(*outs, strict=True):
                assert (want is got is None) or torch.equal(want, got)


def test_the_plug_ins_pipeline_replaces_the_stock_one():
    path = VllmOmniPipelineBase.get_pipeline_path("MiniMaxH3Pipeline", "flow_grpo")
    assert path == f"{pipeline.__name__}.RLKernelH3PipelineWithLogProb"


OPTIONS = {"transformer_dir": "/ckpt", "attention": "fa4"}


@pytest.fixture
def worker(monkeypatch):
    """The plug-in's worker behind verl-omni's own receiving code; ``sent`` is what arrives."""
    worker = object.__new__(RLKernelH3OmniWorkerExtension)
    worker.calls, worker.sent = [], {}
    worker.device, worker.local_rank, worker.remove_lora = torch.device("cpu"), 0, lambda _: False
    worker.model_runner = SimpleNamespace(pipeline=SimpleNamespace(transformer=torch.nn.Module()))

    def install(**options):
        worker.calls.append(options)
        worker._rlk_h3 = object()

    worker.rlk_h3_install = install
    worker.rlk_h3_load_lora = lambda source, scale: worker.calls.append(
        (Path(source).read_bytes(), scale)
    )

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            for item in worker.sent.items():
                on_bucket_received([item], False)

    try:
        from verl.workers.rollout.vllm.utils import bucketed_weight_transfer
    except ImportError:
        from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer
    monkeypatch.setattr(bucketed_weight_transfer, "BucketedWeightReceiver", Receiver)
    return worker


def test_the_first_sync_binds_the_dit_and_the_lora_syncs_load_the_shard(worker):
    sync = {"peft_config": {**OPTIONS, "scale": 2.0}, "use_shm": False}
    worker.update_weights_from_ipc(base_sync_done=False, **sync)
    worker.sent = {"0": torch.tensor([1, 2], dtype=torch.uint8), "1": torch.tensor([3]).byte()}
    for _ in range(2):
        worker.update_weights_from_ipc(base_sync_done=True, **sync)
    assert worker.calls == [{**OPTIONS, "release_weights": True}] + [(b"\x01\x02\x03", 2.0)] * 2


def test_a_failed_sync_disables_the_dit(worker):
    def refuse(source, scale):
        raise RuntimeError("digest mismatch")

    worker.rlk_h3_load_lora = refuse
    worker.sent = {"0": torch.zeros(1, dtype=torch.uint8)}
    with pytest.raises(RuntimeError, match="digest mismatch"):
        worker.update_weights_from_ipc(peft_config={**OPTIONS, "scale": 2.0})
    with pytest.raises(RuntimeError, match="no usable DiT .*digest mismatch"):
        worker.model_runner.pipeline.transformer()
