# SPDX-License-Identifier: Apache-2.0
"""Single-rank Megatron Core schedule for a checkpoint-backed verl replay batch."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch


def actor_step(directory, phase):
    import torch.distributed as dist
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import TransformerConfig
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3ForCausalLM
    from verl import DataProto
    from verl.utils.torch_functional import logprobs_from_logits_naive

    from .dense_consistency import digest
    from .dense_operators import replay_logits

    request = json.loads((directory / f"{phase}.json").read_text())
    cfg = TransformerConfig(
        num_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_query_groups=8,
        ffn_hidden_size=12288,
        bf16=True,
        params_dtype=torch.bfloat16,
    )

    class DenseActor(MegatronModule):
        model_type = ModelType.encoder_or_decoder

        def set_input_tensor(self, input_tensor):
            if input_tensor != [None]:
                raise RuntimeError("expected the first and only pipeline stage")

        def forward(self, batch):
            ids = batch["input_ids"]
            positions = batch["position_ids"]
            if request["role"] == "rl_kernel":
                return replay_logits(self.lm, ids, positions)
            return (
                self.lm(
                    input_ids=ids,
                    position_ids=positions,
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1]
                .float()
            )

    actor = DenseActor(cfg)
    actor.lm = (
        Qwen3ForCausalLM.from_pretrained(
            request["checkpoint"],
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
        .to("npu")
    )
    norm = actor.lm.model.norm.weight
    exchange = directory / "v1.safetensors"
    if phase == "v1":
        norm.copy_(load_file(exchange)["model.norm.weight"])
    norm.requires_grad_(True)
    initial = digest(norm)
    if initial != request["weight"]:
        raise RuntimeError("actor and rollout weights differ")

    def batch_for(row):
        ids = torch.tensor([row["prefix"]], device="npu")
        return DataProto.from_dict(
            tensors={
                "input_ids": ids,
                "position_ids": torch.arange(ids.size(1), device=ids.device)[None],
                "attention_mask": torch.ones_like(ids),
                "responses": torch.tensor([row["target"]], device=ids.device),
            }
        )

    def step(iterator, model):
        batch = next(iterator).batch
        scores = logprobs_from_logits_naive(model(batch), batch["responses"])
        return scores, lambda x: (-x.mean(), {"logp": x.detach().item()})

    schedule = get_forward_backward_func(pp_size=1)
    group = ProcessGroupCollection(tp=dist.group.WORLD, cp=dist.group.WORLD)

    def run(forward_only):
        rows = request["rows"]
        results = schedule(
            forward_step_func=step,
            data_iterator=map(batch_for, rows),
            model=actor,
            num_microbatches=len(rows),
            seq_length=len(rows[-1]["prefix"]),
            micro_batch_size=1,
            forward_only=forward_only,
            pg_collection=group,
        )
        return [item["logp"] for item in results]

    with torch.no_grad():
        replay = run(True)
    record = {
        "phase": phase,
        "weight": initial,
        "logprobs": replay,
        "software": {name: version(name) for name in ("megatron-core", "verl", "transformers")},
    }
    if phase == "v0":
        optimizer = torch.optim.SGD([norm], lr=request["learning_rate"])
        optimizer.zero_grad(set_to_none=True)
        train = run(False)
        if not torch.equal(
            torch.tensor(replay).view(torch.int32), torch.tensor(train).view(torch.int32)
        ):
            raise RuntimeError("gradient forward diverged from independent V0 replay")
        grad = norm.grad.float().norm().item()
        if not 0 < grad < float("inf"):
            raise RuntimeError("invalid final RMSNorm gradient")
        before = norm.detach().clone()
        optimizer.step()
        if not torch.isfinite(norm).all() or digest(norm) == initial:
            raise RuntimeError("optimizer produced unchanged or non-finite weights")
        save_file({"model.norm.weight": norm.detach().cpu()}, exchange)
        record.update(
            loss=-sum(train) / len(train),
            gradient_norm=grad,
            updated_weight=digest(norm),
            changed_elements=int((before != norm).sum().item()),
            total_elements=norm.numel(),
        )
    (directory / f"{phase}-actor.json").write_text(json.dumps(record, allow_nan=False))


def main():
    # Initialize the training libraries before torch_npu redirects CUDA APIs.
    # isort: off
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from verl import DataProto  # noqa: F401
    from megatron.core import parallel_state  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    # isort: on

    directory = Path(sys.argv[1]).resolve()
    phase = sys.argv[2]
    dist.init_process_group(
        "gloo", init_method=(directory / f"{phase}-group").as_uri(), world_size=1, rank=0
    )
    try:
        actor_step(directory, phase)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
