# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash in vLLM with unmerged LoRA: vLLM's own model, opted in to LoRA.

``RL_KERNEL_HY41_ROLLOUT=1`` makes the vLLM plugin call :func:`register`. Written against
vLLM 0b62ea77d521a3ae5a2bba1fd1716ab6b30ea2cc; vLLM's source is not changed.

At that commit ``HYV4FlashForCausalLM`` sets ``supports_lora = False``, which vLLM does not
honour: ``supports_lora()`` tests that the attribute exists, not its value, so the text
architecture accepts ``enable_lora`` while ``HYV4FlashVLForConditionalGeneration``, which
the release resolves to, is refused for lacking ``embedding_modules``. The subclasses here
keep both architecture names (vLLM keys Engram and iHC settings on them) and add:

- the LoRA interface on the VL wrapper, whose text model is then ours too;
- the ordinary ``linear_gate`` call: vLLM's HPC gate kernel (``VLLM_ENABLE_HPC_OPS=1``)
  reads ``linear_gate.weight`` and would drop that adapter without a message;
- the checks of ``vllm_lora`` and the sampler ledger of ``rollout_logprobs``.

Log-probs come from the FP32 logits of ``enable_lm_head_fp32``; a checkpoint that turns it
off is refused.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.models.hy_v4_flash import HYV4FlashForCausalLM, HYV4FlashVLForConditionalGeneration

ENV_ROLLOUT = "RL_KERNEL_HY41_ROLLOUT"


def _check_engine(vllm_config) -> None:
    model_config, parallel = vllm_config.model_config, vllm_config.parallel_config
    problems = []
    if model_config.head_dtype != torch.float32:
        problems.append(f"head_dtype={model_config.head_dtype} (enable_lm_head_fp32 is needed)")
    if vllm_config.speculative_config is not None:
        problems.append("speculative decoding")
    lora = vllm_config.lora_config
    if lora is not None:
        if parallel.enable_eplb:
            problems.append("EPLB with LoRA")
        if lora.enable_mixed_moe_lora_format or lora.enable_moe_shared_loras:
            problems.append("packed or shared expert adapters")
        if vllm_config.quant_config is not None:
            problems.append("LoRA on a quantized checkpoint")
    if problems:
        raise NotImplementedError("RL-Kernel Hy4.1-flash rollout: " + ", ".join(problems))


class RlkHYV4FlashForCausalLM(HYV4FlashForCausalLM):
    """vLLM's text model with LoRA on."""

    supports_lora = True
    rlk_lora_root = ""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        _check_engine(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if vllm_config.lora_config is not None:
            for module in self.modules():
                if getattr(module, "use_hpc_gated_mla", False):
                    module.use_hpc_gated_mla = False


class RlkHYV4FlashVLForConditionalGeneration(HYV4FlashVLForConditionalGeneration, SupportsLoRA):
    """vLLM's VL wrapper with LoRA on its text model; the vision tower stays frozen."""

    supports_lora = True
    embedding_modules: ClassVar[dict[str, str]] = {}
    rlk_lora_root = "language_model."


def ledger_sampler():
    """vLLM's V2 sampler, which also fills ``rlk_ledger`` once a worker sets it."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    class LedgerSampler(Sampler):
        rlk_ledger = None
        rlk_lora_state = None

        def __call__(self, logits, input_batch):
            out = super().__call__(logits, input_batch)
            scores = out.logprobs_tensors
            if self.rlk_ledger is None or scores is None:
                return out
            if logits.shape[0] != len(input_batch.req_ids):
                raise NotImplementedError("log-prob ledger: one sampled token per request")
            if logits.dtype != torch.float32 or scores.logprobs.dtype != torch.float32:
                raise TypeError(f"rollout log-probs need FP32 logits, got {logits.dtype}")
            self.rlk_ledger.append(
                input_batch.req_ids,
                self.rlk_lora_state.lora_ids[input_batch.idx_mapping_np].tolist(),
                out.sampled_token_ids[:, 0],
                scores.logprobs[:, 0],
                out.num_sampled,
            )
            return out

    return LedgerSampler


def register() -> None:
    """Make vLLM build the subclasses above for Hy4.1-flash checkpoints in this process."""
    import vllm.v1.worker.gpu.model_runner as runner
    import vllm.v1.worker.lora_model_runner_mixin as lora_mixin
    from vllm import ModelRegistry

    from rl_engine.integrations.hy41_flash.vllm_lora import Hy41WorkerLoRAManager

    for name in ("HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"):
        ModelRegistry.register_model(name, f"{__name__}:Rlk{name}")
    setattr(lora_mixin, "LRUCacheWorkerLoRAManager", Hy41WorkerLoRAManager)
    setattr(runner, "Sampler", ledger_sampler())
