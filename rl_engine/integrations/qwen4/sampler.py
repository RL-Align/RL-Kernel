# SPDX-License-Identifier: Apache-2.0
"""Qwen4's gathered-vocabulary sampler boundary for vLLM's GPU model runner."""

import torch

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.models.qwen4.spec import TEXT_SEMANTICS


def selected_logprobs(logits, ids):
    from rl_engine.backends.shared.triton.logprob.vocab_parallel_logp import (
        TritonVocabParallelLogprobOp,
    )

    rows, vocab = logits.shape
    if vocab != TEXT_SEMANTICS["logits_last_dim"]:
        raise ValueError("expected gathered Qwen4 logits with 248320 columns")
    # The LM head has already gathered TP shards. Re-reducing this replicated
    # vocabulary would count every logit once per TP rank.
    contract = LogprobContract(
        role="infer",
        dtype="fp32",
        mask=MaskSpec(rows, (True,) * rows),
        sharding=ShardingSpec(0, 1, ((0, vocab),), vocab, vocab),
        reduction=ReductionSpec(),
    )
    logp, _ = TritonVocabParallelLogprobOp()(logits.float(), ids.long(), contract=contract)
    return logp


class Qwen4Sampler:
    """Delegate sampling and request state to vLLM. Replace only the sampled score."""

    def __init__(self, sampler):
        if sampler.logprobs_mode != "raw_logprobs":
            raise NotImplementedError("Qwen4 logprob plugin requires raw_logprobs")
        self.sampler = sampler

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def __call__(self, logits, input_batch):
        # In raw_logprobs mode vLLM applies penalties and temperature on a
        # separate FP32 buffer. Keep the same raw logits as its top-k scores.
        output = self.sampler(logits, input_batch)
        scores = output.logprobs_tensors
        if scores is None or not logits.shape[0]:
            return output
        if output.sampled_token_ids.shape != (len(logits), 1):
            raise NotImplementedError("Qwen4 requires one sampled token per logit row")
        if scores.logprobs.dtype != torch.float32:
            raise NotImplementedError("expected FP32 scores")
        ids = output.sampled_token_ids[:, 0]
        chosen = selected_logprobs(logits, ids)
        scores.logprobs[:, 0] = chosen
        if scores.logprobs.shape[1] > 1:
            # vLLM builds a dict in column order. A duplicate top-k entry
            # would overwrite column zero. Leave masked custom-ID slots alone.
            alternatives = scores.logprobs[:, 1:]
            duplicate = scores.logprob_token_ids[:, 1:] == ids[:, None]
            alternatives.copy_(
                torch.where(duplicate & alternatives.isfinite(), chosen[:, None], alternatives)
            )
        return output
