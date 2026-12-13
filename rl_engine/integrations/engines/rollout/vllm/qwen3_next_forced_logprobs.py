# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Rollout-side logprobs of given responses, through the engine's own decode steps.

Every request carries ``extra_args={"forced_response": {"sample": i, "tokens": [...]}}``.
``ForceResponseTokens`` makes the sampler emit exactly those tokens, so the engine runs the
same prefill and decode steps (vLLM's own scheduler and continuous batching) as when it
sampled them, and ``ForcedLogprobTrace`` records each forced token's logprob from the logits
of the step that produced it: the RL-Kernel provider on the strict path, or the stock
computation under the A9 / A11 ablations. Unlike the L2 trace it keeps no hidden states or
full logits, so responses can be long and batches large.
"""

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

EXTRA_KEY = "forced_response"


class ForceResponseTokens(AdapterLogitsProcessor):
    """Sampling-only forcing; the raw model logits are observed before it."""

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        spec = (params.extra_args or {}).get(EXTRA_KEY)
        if spec is None:
            raise ValueError("Forced-logprob requests must carry their response tokens")
        tokens = spec["tokens"]
        if not tokens or any(type(t) is not int or not 0 <= t < 151936 for t in tokens):
            raise ValueError("Forced responses must be non-empty official token IDs")

        def force(output_ids, logits):
            index = len(output_ids)
            if index >= len(tokens):
                raise ValueError("Forcing exceeded the given response")
            selected = torch.full_like(logits, float("-inf"))
            selected[tokens[index]] = 0
            return selected

        return force


class ForcedLogprobTrace:
    """Worker-local: maps each logits row to (sample, response position)."""

    def __init__(self, worker, spec):
        self.worker = worker
        self.prompt_lengths = {int(k): v for k, v in spec["prompt_lengths"].items()}
        self.responses = {int(k): v for k, v in spec["responses"].items()}
        self.values = {sample: [None] * len(tokens) for sample, tokens in self.responses.items()}
        self.samples, self.counts, self.current = {}, {}, []
        self.model = worker.get_model()
        self.model.model.shared_forward_hook = self.begin_forward
        self.model.shared_logits_hook = self.record_logits

    def before_execute(self, scheduled):
        if scheduled.preempted_req_ids:
            raise RuntimeError("Forced-logprob runs size the cache so that nothing is preempted")
        for new in scheduled.scheduled_new_reqs:
            spec = (new.sampling_params.extra_args or {}).get(EXTRA_KEY)
            if spec is None or new.num_computed_tokens:
                raise ValueError("Unidentified request or prefix reuse in a forced-logprob run")
            self.samples[new.req_id] = int(spec["sample"])
        self.counts = dict(scheduled.num_scheduled_tokens)

    def begin_forward(self, input_ids, positions):
        ids = [req for req in self.worker.model_runner.input_batch.req_ids if req in self.counts]
        if set(ids) != set(self.counts):
            raise ValueError("The model input batch differs from the scheduler output")
        self.current, begin = [], 0
        for req in ids:
            end = begin + self.counts[req]
            self.current.append((self.samples[req], int(positions[begin]), end - begin))
            begin = end

    def record_logits(self, hidden, local, full):
        from rl_engine.contracts.operators.logprob import LogprobRole
        from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation
        from rl_engine.models.qwen3_next.qwen3_next_forward import shared_logprob
        from rl_engine.models.qwen3_next.qwen3_next_logprob import qwen_logprob_contract

        if full.shape[0] != len(self.current):
            raise ValueError("Logits rows do not correspond one-to-one with scheduled requests")
        eligible = []
        for index, (sample, computed, count) in enumerate(self.current):
            position = computed + count - self.prompt_lengths[sample]
            if position >= 0:
                eligible.append((index, sample, position))
        if not eligible:
            return
        rows = torch.tensor([index for index, _, _ in eligible], device=local.device)
        targets = torch.tensor(
            [self.responses[sample][position] for _, sample, position in eligible],
            device=local.device,
            dtype=torch.int64,
        )
        if ablation.active("logprob"):
            values = ablation.stock_logprob_rollout(full.index_select(0, rows), targets)
        else:
            selected = local.index_select(0, rows)
            contract = qwen_logprob_contract(
                selected, rank=self.worker.rank, world_size=4, role=LogprobRole.INFER
            )
            values, _, _ = shared_logprob(
                selected, targets, contract=contract, tp_group=self.model.shared_tp_group
            )
        for value, (_, sample, position) in zip(values.tolist(), eligible, strict=True):
            if self.values[sample][position] is not None:
                raise ValueError("A forced response position was observed twice")
            self.values[sample][position] = value

    def finish(self):
        self.model.model.shared_forward_hook = None
        self.model.shared_logits_hook = None
        missing = [s for s, row in self.values.items() if any(v is None for v in row)]
        if missing:
            raise RuntimeError(f"Forced responses without a logprob at some position: {missing}")
        return {"rank": self.worker.rank, "values": {str(k): v for k, v in self.values.items()}}
