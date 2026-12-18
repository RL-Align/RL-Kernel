# SPDX-License-Identifier: Apache-2.0
"""Strict logits and returned logprobs for SGLang's Inkling2 logits path.

* ``StrictLogitsProcessor`` (class swapped onto the model's own
  ``Inkling2LogitsProcessor`` instance) computes the sampling logits with the strict
  head, replaces prefill ``input_token_logprobs`` with the strict selected-token values
  for exactly the rows and targets SGLang chose (``input_logprob_indices`` /
  ``extend_input_logprob_token_ids_gpu``), and puts the final-norm hidden of the
  sampled rows in the output's ``hidden_states`` field (a dataclass field, so it also
  survives a CUDA-graph replay, where SGLang rebuilds the output object).
* ``install_sampler_hook`` wraps ``Sampler.forward`` once per process: after SGLang
  samples, ``next_token_logprobs`` becomes ``strict.selected_logprob(hidden, sampled
  ids)``, the function ``forward_full`` reports (under ARITH v3 a fused head over the
  full table, not the sampling logits). Strict mode does not serve
  ``return_hidden_states`` requests.

Returned logprobs are the temperature-1 values (what the trainer recomputes);
a request with another temperature is rejected rather than reported differently.
"""

from collections.abc import Callable

import torch
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.inkling2 import Inkling2LogitsProcessor

EAGER = "rlk_strict_eager"  # set on eager outputs; a replayed graph's output lacks it
_STRICT: dict = {}  # "head": the installed StrictHead, "replay_emit": readback for replays


class StrictHead:
    """The strict model's head, as the processor and the sampler hook use it.

    ``valid_logits(hidden)``: softcapped FP32 ``[T, valid vocab]`` (what SGLang samples
    from, padded with ``-inf`` to ``padded`` columns); ``selected_logprob(hidden, ids)``:
    the FP32 selected-token logprob at temperature 1 exactly as ``forward_full`` reports it.
    """

    def __init__(
        self,
        valid_logits: Callable[[torch.Tensor], torch.Tensor],
        selected_logprob: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        padded: int,
    ):
        self.valid_logits = valid_logits
        self.selected_logprob = selected_logprob
        self.padded = padded

    def pad(self, valid: torch.Tensor) -> torch.Tensor:
        out = valid.new_full((valid.shape[0], self.padded), float("-inf"))
        out[:, : valid.shape[1]] = valid
        return out


def _last_rows(forward_batch: ForwardBatch) -> torch.Tensor | None:
    mode = forward_batch.forward_mode
    if mode.is_decode():
        return None
    lens = torch.as_tensor(forward_batch.extend_seq_lens_cpu, dtype=torch.int64)
    return (torch.cumsum(lens, 0) - 1).to(forward_batch.input_ids.device)


class StrictLogitsProcessor(Inkling2LogitsProcessor):
    """The sampling logits run once for the sampled rows; the returned logprob is computed
    from their hidden by the sampler hook."""

    rlk_head: StrictHead
    _rlk_sample: tuple[int, torch.Tensor] | None = None

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if embedding_bias is not None:
            raise RuntimeError("strict Inkling2 head has no embedding bias")
        sample = self._rlk_sample
        if sample is not None and sample[0] == hidden_states.shape[0]:
            logits = self.rlk_head.pad(sample[1])  # the sampled rows' logits, already computed
        else:
            logits = self.rlk_head.pad(self.rlk_head.valid_logits(hidden_states))
        if out is not None and out.shape == logits.shape and out.dtype == logits.dtype:
            out.copy_(logits)
            return out
        return logits

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head,
        logits_metadata,
        aux_hidden_states=None,
        hidden_states_before_norm=None,
    ):
        if not isinstance(logits_metadata, ForwardBatch):
            raise TypeError("strict Inkling2 expects the ForwardBatch")
        forward_batch = logits_metadata
        meta = LogitsMetadata.from_forward_batch(forward_batch)
        input_logprobs = meta.forward_mode.is_extend() and meta.extend_return_logprob
        last = _last_rows(forward_batch)
        sample_hidden = hidden_states if last is None else hidden_states[last]
        head = self.rlk_head
        valid = head.valid_logits(sample_hidden)
        # with input logprobs SGLang computes logits for other rows too: no reuse there
        self._rlk_sample = None if input_logprobs else (valid.shape[0], valid)
        try:
            output = super().forward(
                input_ids,
                hidden_states,
                lm_head,
                forward_batch,
                aux_hidden_states,
                hidden_states_before_norm,
            )
        finally:
            self._rlk_sample = None
        if input_logprobs:
            pruned, _, _, _, rows, _ = self._get_pruned_states(hidden_states, None, None, meta)
            targets = meta.extend_input_logprob_token_ids_gpu
            if rows is None or targets is None or rows.shape[0] != targets.shape[0]:
                raise RuntimeError("cannot align strict input logprobs with SGLang's rows")
            strict = head.selected_logprob(pruned[rows], targets.to(torch.int64))
            native = output.input_token_logprobs
            if native is not None and native.shape != strict.shape:
                raise RuntimeError("strict input logprobs disagree with SGLang's layout")
            output.input_token_logprobs = strict

        if output.hidden_states is not None:
            raise RuntimeError("strict Inkling2 does not serve return_hidden_states")
        output.hidden_states = sample_hidden  # the sampler hook's input (survives a replay)
        emit = getattr(self, "rlk_emit", None)
        if emit is not None:  # captured: replays of this graph write their readback lines
            _STRICT["replay_emit"] = emit
        else:
            setattr(output, EAGER, True)
        return output


def swap_logits_processor(processor: Inkling2LogitsProcessor, head: StrictHead) -> None:
    if type(processor) is not Inkling2LogitsProcessor:
        raise TypeError(f"expected Inkling2LogitsProcessor, got {type(processor)}")
    if processor.do_tensor_parallel_all_gather or processor.do_tensor_parallel_all_gather_dp_attn:
        raise RuntimeError("strict Inkling2 head is TP1 only")
    processor.__class__ = StrictLogitsProcessor
    set_head(processor, head)


def set_head(processor: "StrictLogitsProcessor", head: StrictHead) -> None:
    processor.rlk_head = head
    _STRICT["head"] = head


_INSTALLED = False


def _install_temperature_guard() -> None:
    """Strict returns temperature-1 logprobs only. Checked on the host when a request's
    sampler params are written at admission: reading ``sampling_info.temperatures`` back in
    ``Sampler.forward`` synchronized with the device on every decode step. Greedy rows
    (``top_k`` 1) do not use their temperature.
    """
    from sglang.srt.sampling.sampler_params import SamplerParamsPool

    native_write = SamplerParamsPool.write

    def write(self, reqs):
        if _STRICT.get("head") is not None:
            for req in reqs:
                params = req.sampling_params
                if params.top_k > 1 and params.temperature != 1.0:
                    raise RuntimeError("strict Inkling2 returns temperature-1 logprobs only")
        return native_write(self, reqs)

    SamplerParamsPool.write = write


def install_sampler_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.layers.sampler import Sampler

    _install_temperature_guard()
    native_forward = Sampler.forward

    def forward(
        self,
        logits_output,
        sampling_info,
        return_logprob,
        top_logprobs_nums,
        token_ids_logprobs,
        positions,
        **kwargs,
    ):
        head = _STRICT.get("head")
        if head is None:  # no strict model in this process
            return native_forward(
                self,
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
                **kwargs,
            )
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError("strict Inkling2: no hidden states for this sampled step")
        ids = native_forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            **kwargs,
        )
        if return_logprob:
            # a replayed graph serves the first rows of the captured batch
            rows = hidden[: ids.shape[0]]
            logits_output.next_token_logprobs = head.selected_logprob(rows, ids.to(torch.int64))
        if not getattr(logits_output, EAGER, False) and _STRICT.get("replay_emit") is not None:
            _STRICT["replay_emit"](ids.shape[0])
        return ids

    Sampler.forward = forward
    _INSTALLED = True
