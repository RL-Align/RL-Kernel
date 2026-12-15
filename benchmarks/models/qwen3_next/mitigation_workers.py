# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM workers of the mitigation comparison: a weight fingerprint, and strict logprobs.

``param_fingerprint`` (both engines) checks that a weight sync of unchanged trainer weights
reproduces the engine's checkpoint-loaded parameters bit for bit.

The strict worker also records the provider logprob of every sampled token.

The strict engine's sampler logprobs are vLLM's own arithmetic, not the RL-Kernel logprob
provider the trainer uses (``RLKernelQwen3NextForCausalLM.compute_selected_logprobs``).
This worker keeps each step's local logits rows (the model's ``shared_logits_hook``) and,
once the step's tokens are sampled, scores them with the same provider call and the same
``LogprobRole.INFER`` contract as the l2 rollout trace. Sampling itself is unchanged.
"""

import torch
from vllm.v1.worker.gpu_worker import Worker

from rl_engine.integrations.engines.rollout.vllm.qwen3_next_vllm_worker import SharedQwenWorker


def tensor_fingerprint(tensor):
    """Two int64 sums over a tensor's raw bits (plain and position-weighted).

    Not cryptographic; any changed element changes it with overwhelming probability.
    """
    flat = tensor.detach().contiguous().reshape(-1)
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()]
    raw = flat.view(bits)
    plain = weighted = 0
    chunk = 1 << 24  # bounded temporaries next to a nearly full engine
    for start in range(0, raw.numel(), chunk):
        values = raw[start : start + chunk].to(torch.int64)
        weights = (
            torch.arange(start, start + values.numel(), device=values.device, dtype=torch.int64)
            % 65521
            + 1
        )
        plain += int(values.sum())
        weighted += int((values * weights).sum())
    return [plain, weighted, str(tensor.dtype), list(tensor.shape)]


class ParamFingerprintMixin:
    def param_fingerprint(self):
        model = self.model_runner.get_model()
        with torch.no_grad():
            return {name: tensor_fingerprint(value) for name, value in model.named_parameters()}


class StockFingerprintWorker(ParamFingerprintMixin, Worker):
    """Stock vLLM worker plus ``param_fingerprint``; nothing else changes."""


class SampledLogprobWorker(ParamFingerprintMixin, SharedQwenWorker):
    """``SharedQwenWorker`` plus a per-request record of provider logprobs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampled_logprob_rows = None
        self.sampled_logprobs = {}
        self.sampled_tokens = {}

    def _shared_model(self):
        model = self.model_runner.get_model()
        while hasattr(model, "module"):
            model = model.module
        return model

    def start_sampled_logprobs(self):
        model = self._shared_model()
        self.sampled_logprobs, self.sampled_tokens = {}, {}

        def keep(_hidden, local, _full):
            self.sampled_logprob_rows = local.detach().clone()

        model.shared_logits_hook = keep
        return True

    def collect_sampled_logprobs(self):
        self._shared_model().shared_logits_hook = None
        result = {
            req_id: {"tokens": self.sampled_tokens[req_id], "logprobs": values}
            for req_id, values in self.sampled_logprobs.items()
        }
        self.sampled_logprobs, self.sampled_tokens = {}, {}
        self.sampled_logprob_rows = None
        return result

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        rows = self.sampled_logprob_rows
        self.sampled_logprob_rows = None
        if rows is None or not hasattr(output, "sampled_token_ids"):
            return output
        if len(output.req_ids) != rows.shape[0]:
            raise RuntimeError(
                f"{rows.shape[0]} logits rows for {len(output.req_ids)} requests in this step"
            )
        picked = []
        for index, (req_id, tokens) in enumerate(
            zip(output.req_ids, output.sampled_token_ids, strict=True)
        ):
            if not tokens:  # a partial prefill chunk samples nothing
                continue
            if len(tokens) != 1:
                raise RuntimeError("Speculative decoding is not part of this experiment")
            picked.append((index, req_id, int(tokens[0])))
        if not picked:
            return output
        model = self._shared_model()
        local_rows = rows.index_select(
            0, torch.tensor([index for index, _, _ in picked], device=rows.device)
        )
        target = torch.tensor([token for _, _, token in picked], device=rows.device)
        logprobs = self._provider_logprobs(model, local_rows, target)
        for (_, req_id, token), value in zip(picked, logprobs.float().cpu().tolist(), strict=True):
            self.sampled_logprobs.setdefault(req_id, []).append(value)
            self.sampled_tokens.setdefault(req_id, []).append(token)
        return output

    @staticmethod
    def _provider_logprobs(model, local, targets):
        """``compute_selected_logprobs`` on already computed local logits rows."""
        from vllm.distributed import get_tp_group

        from rl_engine.contracts.operators.logprob import LogprobRole
        from rl_engine.models.qwen3_next.qwen3_next_forward import shared_logprob
        from rl_engine.models.qwen3_next.qwen3_next_logprob import qwen_logprob_contract

        contract = qwen_logprob_contract(
            local, rank=get_tp_group().rank_in_group, world_size=4, role=LogprobRole.INFER
        )
        return shared_logprob(local, targets, contract=contract, tp_group=model.shared_tp_group)[0]
