# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA IPC exercise using a native torch consumer of the proposed Row 18 protocol."""
import asyncio
import multiprocessing as mp
import tempfile
from types import SimpleNamespace

import torch


def network():
    torch.manual_seed(123)
    from diffusers import WanTransformer3DModel

    return WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=16,
        out_channels=16,
        text_dim=64,
        ffn_dim=128,
        num_layers=2,
        freq_dim=32,
    ).to("cuda", torch.bfloat16)


def worker_name(name):
    return (
        name.replace(".to_out.0.", ".to_out.")
        .replace(".ffn.net.0.", ".ffn.net_0.")
        .replace(".ffn.net.2.", ".ffn.net_2.")
    )


def attach(model):
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=["attn1.to_q", "attn2.to_out.0", "ffn.net.0.proj", "ffn.net.2"],
    )
    inject_adapter_in_model(config, model, adapter_name="default")
    factors = {}
    scales = {}
    for name, layer in model.named_modules():
        if hasattr(layer, "lora_A"):
            scales[name] = layer.scaling["default"]
            for side in "AB":
                part = getattr(layer, "lora_" + side)["default"].float()
                factors[f"{name}.lora_{side}.weight"] = part.weight.detach()
    assert len(factors) == 16
    return factors, scales


def consumer(pipe, handle):
    from rl_engine.integrations.verl_omni.wan.ipc import WanIPCMixin
    from rl_engine.moe.contract import tensor_sha256

    class Worker(WanIPCMixin):
        device = torch.device("cuda", 0)
        version = None
        scales = {}

        def _get_zmq_handle(self):
            return handle

        def rlk_wan_load(self, *, version, base, lora, scales):
            if base is not None:
                assert set(base) == set(checkpoint)
                for name, value in base.items():
                    checkpoint[name].copy_(value)
            if lora is not None:
                assert set(lora) == set(targets)
                assert scales == bound_scales
                for name, value in lora.items():
                    targets[name].copy_(value)
                self.live = targets
            self.scales = scales or {}
            self.version = version

    model = network()
    worker = Worker()
    worker.model_runner = SimpleNamespace(
        pipeline=SimpleNamespace(_wan_failed=False, _wan_verify=lambda: None)
    )
    worker.live = {}
    checkpoint = model.state_dict()
    factors, scales = attach(model)
    targets = {worker_name(k): v for k, v in factors.items()}
    bound_scales = {
        worker_name(k + ".weight").removesuffix(".weight"): v for k, v in scales.items()
    }
    pipe.send("ready")
    while True:
        action, kw = pipe.recv()
        if action == "stop":
            return
        if action == "report":
            spec = {
                "base": {k: v.shape for k, v in checkpoint.items()},
                "lora": {k: v.shape for k, v in targets.items()},
                "scales": bound_scales,
            }
            pipe.send(
                [
                    dict(
                        rank=0,
                        version=worker.version,
                        specs=spec,
                        scales=worker.scales,
                        digests={
                            k: tensor_sha256(t) for k, t in {**checkpoint, **worker.live}.items()
                        },
                    )
                ]
            )
        if action == "load":
            worker.update_weights_from_ipc(**kw)
            pipe.send("done")


async def main():
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender
    from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase

    external = "rl_engine.integrations.verl_omni.wan.external"
    cls = DiffusionModelBase.get_class_by_name("WanPipeline", "dance_grpo", external)
    assert cls.__module__ == external
    assert VllmOmniPipelineBase.get_class("WanPipeline", "dance_grpo").__module__ == external
    rollout = VllmOmniPipelineBase.get_class("WanPipeline", "dance_grpo")
    pipeline = object.__new__(rollout)
    dummy = SimpleNamespace(prompt={"prompt": "dummy run"})
    assert pipeline.forward(dummy).output is None
    try:
        pipeline.forward(SimpleNamespace(prompt={"prompt": "real request"}))
    except RuntimeError as error:
        assert "no verified Wan binding" in str(error)
    else:
        raise AssertionError("unbound rollout accepted")
    print("both registered, startup and binding guards verified")
    model = network()
    checkpoint = model.state_dict()
    adapters, scales = attach(model)

    def report(**kw):
        pipe.send(("report", kw))
        assert pipe.poll(60)
        return pipe.recv()

    with tempfile.TemporaryDirectory() as d:
        handle = "ipc://" + d + "/wan"
        ctx = mp.get_context("spawn")
        pipe, child = ctx.Pipe()
        proc = ctx.Process(target=consumer, args=(child, handle))
        proc.start()
        try:
            assert pipe.poll(240) and pipe.recv() == "ready"

            class Sender:
                async def update_weights(self, weights, **options):
                    pipe.send(("load", dict(options, zmq_update_id="wan")))
                    from verl_omni.workers.rollout.vllm_rollout.zmq_utils import (
                        make_update_zmq_handle,
                    )

                    await BucketedWeightSender(
                        make_update_zmq_handle(handle, "wan"), bucket_size_mb=1
                    ).async_send_weights(weights)
                    assert pipe.poll(60) and pipe.recv() == "done"

            session = cls.bind_sync(
                model,
                bind=lambda: None,
                report=report,
                world_size=1,
                checkpoint=checkpoint,
                model_config=SimpleNamespace(lora_rank=32, lora_dtype="fp32"),
                rollout_config=SimpleNamespace(tensor_model_parallel_size=1),
            )
            session.finish_rollout()
            session.before_replay()
            with torch.no_grad():
                model.proj_out.weight.add_(0.125)
            await session.update(Sender(), version=0, base=checkpoint)
            print("native Wan IPC base verified")
            for version in (1, 2, 3):
                for factor in adapters.values():
                    factor.add_(0.01)
                await session.update(Sender(), version=version, lora=adapters, scales=scales)
                session.finish_rollout()
                session.before_replay()
                print("IPC factor readback", version, len(adapters))
        finally:
            pipe.send(("stop", {}))
            proc.join(10)
            if proc.is_alive():
                proc.terminate()


if __name__ == "__main__":
    asyncio.run(main())
