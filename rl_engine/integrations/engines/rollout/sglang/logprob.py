# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict sampling logits and every returned logprob from L1 ``MuseHead`` (plan 6.1 "Logprob").

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/logprob.py:64-228``
(``StrictLogitsProcessor`` instance ``__class__`` swap, prefill input logprobs aligned through
``_get_pruned_states``, ``Sampler.forward`` wrapper, admission guard), with the plan's fixes:

* the swap is over the base ``LogitsProcessor`` ([SM] ``layers/logits_processor.py:676``) and
  sets ``logit_scale=None``, ``final_logit_softcapping=None``,
  ``do_tensor_parallel_all_gather=False``: the strict ``MuseHead.logits`` already applies the
  output multiplier and the softcap once (no double scale/softcap of the sampling logits);
* ``forward`` is the strict one end to end: it never calls SGLang's LM head or its input
  logprob processor (whose borrowed-memory path copies to the host before any overwrite);
  every unsupported feature of the metadata raises;
* the sampler wrapper takes ``**kwargs`` ([SM] ``layers/sampler.py:145-155`` has
  ``logprob_logits``) and the guard hooks
  ``sglang.srt.sampling.sampling_params_pool.SamplingParamsPool.write`` ([SM] ``:172``);
  the [I] ``sampler_params.SamplerParamsPool`` no longer exists.

Returned logprobs: ``output_token_logprobs`` = ``MuseHead.selected_logprob(final hidden of the
sampled row, sampled id)``; ``input_token_logprobs`` = the same function over the prompt rows
SGLang selected. Both are temperature-1 FP32, the values the trainer recomputes. A one-pass head
(``MuseHead.one_pass``) samples from the projection those logprobs come from and keeps it
(:data:`SAMPLE_ATTR`), so the hook reads the output logprob without a second LM-head GEMM.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from . import guards

_STRICT: dict[str, Any] = {}
HIDDEN_ATTR = "rlk_hidden"
SAMPLE_ATTR = "rlk_sample"  # the one-pass head's SoftcapSample of the step


class StrictHead:
    """``logits(h)``: FP32 ``[T, vocab]`` sampling logits; ``selected_logprob(h, ids)``: the
    reported FP32 logprob. ``sample(h, buffers=)`` and ``sampled_logprob(sample, ids)`` replace the
    pair for sampled rows when the head is one-pass (else ``None``). All are L1 ``MuseHead``
    methods of the bound model."""

    def __init__(
        self,
        logits: Callable[[torch.Tensor], torch.Tensor],
        selected_logprob: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        vocab: int,
        *,
        sample: Callable[..., Any] | None = None,
        sampled_logprob: Callable[..., Any] | None = None,
    ):
        if (sample is None) != (sampled_logprob is None):
            raise ValueError("a one-pass head has both sample and sampled_logprob")
        self.logits = logits
        self.selected_logprob = selected_logprob
        self.vocab = vocab
        self.sample = sample
        self.sampled_logprob = sampled_logprob

    def output_logprob(self, hidden: torch.Tensor, sample: Any, ids: torch.Tensor) -> torch.Tensor:
        """The reported logprob of the sampled ids, from the step's projection if the head is one-pass."""
        if self.sampled_logprob is None:
            return self.selected_logprob(hidden, ids)
        self._check_sample(hidden, sample)
        return self.sampled_logprob(sample, ids)

    def replayed_logprob(self, hidden: torch.Tensor, sample: Any, ids: torch.Tensor, flag, bit: int):
        """One-pass head, replayed decode graph: the same logprob, and per row ``flag`` with ``bit``
        added where the id is outside the vocabulary. One kernel, no host read."""
        if self.sampled_logprob is None:
            raise RuntimeError("strict Muse Glimmer: the head has no one-pass projection")
        self._check_sample(hidden, sample)
        return self.sampled_logprob(sample, ids, flag=flag, flag_bit=bit)

    @staticmethod
    def _check_sample(hidden: torch.Tensor, sample: Any) -> None:
        if sample is None or sample.z.shape[0] != hidden.shape[0]:
            raise RuntimeError("strict Muse Glimmer: no one-pass projection for this sampled step")


def _strict_processor_cls():
    from sglang.srt.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
        LogitsProcessorOutput,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    class StrictLogitsProcessor(LogitsProcessor):
        rlk_head: StrictHead

        def _compute_lm_head(self, *args, **kwargs):  # never: the strict forward owns the head
            raise RuntimeError("strict Muse Glimmer: the native LM head must not run")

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
                raise TypeError("strict Muse Glimmer expects the ForwardBatch")
            fb = logits_metadata
            if aux_hidden_states is not None or hidden_states_before_norm is not None:
                raise RuntimeError("strict Muse Glimmer serves no aux / pre-norm hidden states")
            if fb.multi_item_delimiter_indices is not None or fb.token_indices_to_pool is not None:
                raise RuntimeError("strict Muse Glimmer serves no multi-item / position scoring")
            guards.forward_mode_name(fb)
            meta = LogitsMetadata.from_forward_batch(fb)
            if getattr(meta.capture_hidden_mode, "name", "NULL") != "NULL":
                raise RuntimeError("strict Muse Glimmer does not return hidden states")
            if meta.extend_return_top_logprob or meta.extend_token_ids_logprob:
                raise RuntimeError("strict Muse Glimmer returns no top / token-id logprobs")
            if meta.input_candidate_selectors is not None:
                raise RuntimeError("strict Muse Glimmer serves no input candidate selectors")
            if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim != 2:
                raise RuntimeError(f"unexpected strict hidden {hidden_states.dtype} {tuple(hidden_states.shape)}")
            pruned, _, _, sample_idx, input_idx, _ = self._get_pruned_states(
                hidden_states, None, None, meta
            )
            sample_hidden = pruned if sample_idx is None else pruned[sample_idx]
            head = self.rlk_head
            sample = None
            if head.sample is not None:
                from . import graphs

                sample = head.sample(sample_hidden, buffers=graphs.sample_buffers())
            logits = head.logits(sample_hidden) if sample is None else sample.logits
            if logits.dtype != torch.float32 or tuple(logits.shape) != (sample_hidden.shape[0], self.vocab_size):
                raise RuntimeError(f"strict sampling logits {logits.dtype} {tuple(logits.shape)}")
            out = LogitsProcessorOutput(next_token_logits=logits)
            if meta.extend_return_logprob:
                targets = meta.extend_input_logprob_token_ids_gpu
                if input_idx is None or targets is None or input_idx.shape[0] != targets.shape[0]:
                    raise RuntimeError("cannot align strict input logprobs with SGLang's rows")
                out.input_token_logprobs = _checked_logprob(
                    head.selected_logprob(pruned[input_idx].contiguous(), targets.to(torch.int64)),
                    int(targets.shape[0]), "input",
                )
            setattr(out, HIDDEN_ATTR, sample_hidden.contiguous())
            setattr(out, SAMPLE_ATTR, sample)
            return out

    return StrictLogitsProcessor


def _checked_logprob(lp: torch.Tensor, rows: int, what: str) -> torch.Tensor:
    """Every returned logprob is MuseHead's FP32 ``[rows]`` (Miles casts the Python floats to FP32 anyway,
    so the gate could not see another dtype here)."""
    if lp.dtype != torch.float32 or tuple(lp.shape) != (rows,):
        raise RuntimeError(f"strict {what} logprobs must be FP32 [{rows}], got {lp.dtype} {tuple(lp.shape)}")
    return lp


def swap_logits_processor(processor: Any, head: StrictHead) -> None:
    from sglang.srt.layers.logits_processor import LogitsProcessor

    if type(processor) is not LogitsProcessor:
        raise TypeError(f"expected the base LogitsProcessor, got {type(processor)}")
    if processor.do_tensor_parallel_all_gather_dp_attn:
        raise RuntimeError("strict Muse Glimmer: no DP-attention logits gather")
    processor.__class__ = _strict_processor_cls()
    processor.logit_scale = None
    processor.final_logit_softcapping = None
    processor.do_tensor_parallel_all_gather = False
    set_head(processor, head)


def set_head(processor: Any, head: StrictHead) -> None:
    processor.rlk_head = head
    _STRICT["head"] = head


def strict_head() -> StrictHead | None:
    return _STRICT.get("head")


_INSTALLED = False
_DUMPS = {"n": 0}


def _maybe_dump(hidden: torch.Tensor, logits: torch.Tensor) -> None:
    """Diagnostic (``RL_KERNEL_MUSE_SGLANG_DUMP_LOGITS``): the first 4 sampled steps' inputs."""
    import os

    from . import env

    directory = os.environ.get(env.DUMP_LOGITS)
    if not directory or _DUMPS["n"] >= 4:
        return
    os.makedirs(directory, exist_ok=True)
    torch.save({"hidden": hidden.detach().cpu(), "logits": logits.detach().cpu()},
               os.path.join(directory, f"logits-{os.getpid()}-{_DUMPS['n']}.pt"))
    _DUMPS["n"] += 1


def _install_admission_guard() -> None:
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

    native_write = SamplingParamsPool.write

    def write(self, reqs):
        # installed only by a strict server: every request is admitted through the guard, also before
        # the head binds (review: the guard must not depend on the head)
        guards.check_requests(reqs)
        return native_write(self, reqs)

    SamplingParamsPool.write = write


def install_sampler_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.layers.sampler import Sampler

    _install_admission_guard()
    native_forward = Sampler.forward
    # a Sampler subclass that overrides forward (a registered sampling backend) would bypass this hook:
    # guards.check_server_args refuses any sampling_backend that create_sampler would not build as Sampler()

    def forward(self, logits_output, sampling_info, return_logprob, top_logprobs_nums,
                token_ids_logprobs, positions, **kwargs):
        head = _STRICT.get("head")
        if head is None:
            # installed only by a strict server: a sampled step before the strict head binds would sample
            # native logits (no silent native passthrough)
            raise RuntimeError("strict Muse Glimmer: sampler called before the strict head bound")
        if type(self) is not Sampler:
            raise RuntimeError(f"strict Muse Glimmer: sampler {type(self).__qualname__} is not the built-in Sampler")
        hidden = getattr(logits_output, HIDDEN_ATTR, None)
        if hidden is None:
            raise RuntimeError("strict Muse Glimmer: no strict hidden for this sampled step")
        if kwargs.get("logprob_logits") is not None:
            raise RuntimeError("strict Muse Glimmer: logprob_logits (watermark) is refused")
        if any(int(n or 0) for n in (top_logprobs_nums or [])) or any(token_ids_logprobs or []):
            raise RuntimeError("strict Muse Glimmer returns no top / token-id logprobs")
        sample = getattr(logits_output, SAMPLE_ATTR, None)
        _maybe_dump(hidden, logits_output.next_token_logits)
        # a one-pass head (SM100) replaces the native logprob below, so the native sampler does not
        # compute it; it never enters the choice of the ids
        native_logprob = return_logprob and head.sampled_logprob is None
        ids = native_forward(self, logits_output, sampling_info, native_logprob,
                             top_logprobs_nums, token_ids_logprobs, positions, **kwargs)
        if ids.shape[0] != hidden.shape[0]:
            raise RuntimeError(f"sampled {ids.shape[0]} ids for {hidden.shape[0]} strict rows")
        from . import graphs

        if graphs.flags_pending():
            # a replayed strict decode graph (plan item 25), or an eager step with deferred checks: no
            # host read here; the sampled ids are range-checked on the device and every flag is read at
            # SGLang's post-sampling sync
            if return_logprob and head.sampled_logprob is not None:
                with graphs.replay_flags(logits_output) as step:
                    lp, step.flags = head.replayed_logprob(hidden, sample, ids, step.flag, graphs.FLAG_TARGET)
                logits_output.next_token_logprobs = _checked_logprob(lp, int(hidden.shape[0]), "output")
                return ids
            ids64 = ids.to(torch.int64)
            if return_logprob:
                with graphs.device_target_ids():
                    lp = head.output_logprob(hidden, sample, ids64)
                logits_output.next_token_logprobs = _checked_logprob(lp, int(hidden.shape[0]), "output")
            graphs.snapshot_flags(logits_output, ids64, head.vocab)
            return ids
        if return_logprob:
            logits_output.next_token_logprobs = _checked_logprob(
                head.output_logprob(hidden, sample, ids.to(torch.int64)), int(hidden.shape[0]), "output"
            )
        return ids

    Sampler.forward = forward
    _INSTALLED = True
