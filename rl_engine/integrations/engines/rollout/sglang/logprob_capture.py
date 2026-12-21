# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent target-logprob capture for SGLang rollouts (RFC #642 Task 46).

SGLang computes the logprob of a sampled token inside its ``Sampler`` from the FP32 logits its
``LogitsProcessor`` produced, after its own temperature handling. That value is SGLang's; the
RFC asks for target logprobs captured *independently* of it, so that training-side recomputation
is compared with a value produced by a declared contract rather than by the engine's sampler.

:class:`TargetLogprobCapture` records, for every row SGLang samples:

* the final hidden state the backbone (``model.model``) returned, i.e. after the final norm, the
  input of SGLang's lm_head GEMM;
* the token SGLang sampled, its request id and position;
* the **raw** target logprob ``log softmax(h @ W_lm^T)[token]`` (no temperature, top-k or top-p:
  the RFC keeps raw model logprobs separate from transformed sampling probabilities), computed
  with RL-Kernel's frozen-contract Triton fused linear-logprob
  (``triton_deterministic_linear_logp``, ``triton-fused-linear-logp-contract-v1``) from that
  hidden state and lm_head weight. At TP > 1 it is the TP variant
  (``triton_deterministic_linear_logp_tp``), bitwise-stable for a fixed TP size;
* SGLang's own sampler logprob for the same row when the request asked for logprobs
  (``logits_output.next_token_logprobs``), for comparison only.

It never changes what SGLang samples or returns.

Rows: in a decode forward every hidden row is sampled; in an extend (prefill) forward SGLang
samples the last row of each request (``cumsum(extend_seq_lens) - 1``). The position recorded is
the one SGLang hands its sampler (``positions`` in decode, ``seq_lens - 1`` in extend). A chunk of
a chunked prefill is recorded like any other extend row; consumers keep the last record of a
``(rid, position)`` pair.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

CAPTURE_CONTRACT = "sglang-target-logprob-capture-v1"
LOGPROB_KERNEL = "triton_deterministic_linear_logp (triton-fused-linear-logp-contract-v1)"
LOGPROB_KERNEL_TP = "triton_deterministic_linear_logp_tp (triton-fused-linear-logp-contract-v1)"


def float_bits(values: torch.Tensor) -> list[int]:
    """The IEEE-754 bit patterns of an FP32 tensor (signed zero and NaN payloads kept)."""

    return values.detach().to(torch.float32).contiguous().view(torch.int32).cpu().tolist()


def sampled_rows(forward_batch: Any, num_rows: int) -> torch.Tensor:
    """Indices of the hidden rows SGLang samples in this forward."""

    mode = forward_batch.forward_mode
    if mode.is_decode():
        return torch.arange(num_rows, device="cpu")
    if mode.is_extend():
        lengths = forward_batch.extend_seq_lens_cpu
        if lengths is None:
            lengths = forward_batch.extend_seq_lens.tolist()
        ends = torch.tensor(lengths, dtype=torch.int64).cumsum(0) - 1
        return ends
    raise RuntimeError(f"target-logprob capture: unsupported forward mode {mode}")


def sampled_positions(forward_batch: Any) -> list[int]:
    """The positions SGLang passes its sampler (``ModelRunner.sample``).

    One value per row: SGLang keeps the ``[3, T]`` M-RoPE positions in a field of their own
    (``ForwardBatch.mrope_positions``), which only the model's forward reads.
    """

    if forward_batch.forward_mode.is_decode():
        positions = forward_batch.positions
    else:
        positions = forward_batch.seq_lens - 1
    return [int(p) for p in positions.tolist()]


class TargetLogprobCapture:
    """Record independent raw target logprobs for every row SGLang samples."""

    def __init__(
        self,
        *,
        lm_head: Any,
        vocab_size: int,
        tp: int = 1,
        tp_group: Any = None,
        vocab_start: int = 0,
        path: Path | None = None,
        logprob_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._lm_head = lm_head
        self.vocab_size = int(vocab_size)
        self.tp = int(tp)
        self.tp_group = tp_group
        self.vocab_start = int(vocab_start)
        self.path = path
        self.kernel = LOGPROB_KERNEL if self.tp == 1 else LOGPROB_KERNEL_TP
        self._logprob_fn = logprob_fn
        self._hidden: torch.Tensor | None = None
        self.forwards = 0
        self.rows = 0
        # Running comparison with SGLang's sampler logprob; the rows themselves go to ``path``
        # only, so a long-lived worker keeps no per-token state.
        self.rows_compared = 0
        self.bitwise_equal = 0
        self.max_abs_diff: float | None = None
        if self.tp > 1 and logprob_fn is None:
            self._require_collective()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    @property
    def weight(self) -> torch.Tensor:
        """SGLang's live lm_head weight, read at every use.

        SGLang's weight updates copy into the existing parameter, but a path that assigns a new
        one (``set_embed_and_head``, a custom weight loader) must not leave the capture on the
        previous step's weights.
        """

        return self._lm_head.weight

    def _require_collective(self) -> None:
        """The TP merge's fixed-order all-gather, created now so a missing one refuses install.

        ``triton_deterministic_linear_logp_tp`` merges the per-rank ``(lse, target logit)``
        statistics through RL-Kernel's deterministic collective (``rl_engine._C``); without it
        the first sampled batch would fail mid-serving. Every TP rank calls this at the same
        install point.
        """

        from rl_engine.distributed.algorithms.collectives import collective_for_group

        try:
            collective = collective_for_group(self.tp_group, device=self.weight.device)
        except Exception as error:  # noqa: BLE001 - reported as the refusal
            raise RuntimeError(
                f"TP target-logprob capture needs RL-Kernel's deterministic collective: {error}"
            ) from error
        if collective is None:
            raise RuntimeError(
                "TP target-logprob capture needs RL-Kernel's deterministic collective over "
                "SGLang's TP group"
            )

    # -- hooks --------------------------------------------------------------------------------

    def on_hidden(self, hidden: torch.Tensor) -> None:
        """Called with the backbone's output (final-normed hidden states, all rows)."""

        if isinstance(hidden, tuple):
            raise RuntimeError(
                "target-logprob capture: the backbone returned auxiliary hidden states "
                "(layer capture is on); only the plain hidden-state output is supported"
            )
        self._hidden = hidden

    def on_sample(self, forward_batch: Any, next_token_ids: torch.Tensor, logits_output: Any):
        """Called after ``ModelRunner.sample`` with the tokens it sampled."""

        hidden = self._hidden
        self._hidden = None
        if hidden is None:
            raise RuntimeError(
                "target-logprob capture: SGLang sampled without a backbone forward in between"
            )
        rows = sampled_rows(forward_batch, hidden.shape[0]).to(hidden.device)
        ids = next_token_ids.reshape(-1)[: rows.numel()].to(torch.int64)
        if ids.numel() != rows.numel():
            raise RuntimeError(
                f"target-logprob capture: {rows.numel()} sampled rows, {ids.numel()} tokens"
            )
        logprobs = self.logprobs(hidden.index_select(0, rows), ids)
        sglang = getattr(logits_output, "next_token_logprobs", None)
        sglang_values = None
        if isinstance(sglang, torch.Tensor) and sglang.numel() >= ids.numel():
            sglang_values = sglang.reshape(-1)[: ids.numel()].to(torch.float32)
        self._record(forward_batch, ids, logprobs, sglang_values)

    # -- arithmetic ---------------------------------------------------------------------------

    def logprobs(self, hidden_rows: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self._logprob_fn is not None:
            return self._logprob_fn(hidden_rows, self.weight, ids)
        with torch.no_grad():
            if self.tp == 1:
                from rl_engine.backends.shared.triton.logprob.linear_logp import (
                    triton_deterministic_linear_logp,
                )

                logp, _lse = triton_deterministic_linear_logp(
                    hidden_rows.contiguous(),
                    self.weight,
                    ids,
                    real_vocab_size=self.vocab_size,
                )
            else:
                from rl_engine.backends.shared.triton.logprob.linear_logp import (
                    triton_deterministic_linear_logp_tp,
                )

                logp, _lse = triton_deterministic_linear_logp_tp(
                    hidden_rows.contiguous(),
                    self.weight,
                    ids,
                    vocab_start_index=self.vocab_start,
                    global_vocab_size=self.weight.shape[0] * self.tp,
                    real_vocab_size=self.vocab_size,
                    tp_group=self.tp_group,
                )
        return logp

    # -- records ------------------------------------------------------------------------------

    def _record(
        self,
        forward_batch: Any,
        ids: torch.Tensor,
        logprobs: torch.Tensor,
        sglang: torch.Tensor | None,
    ) -> None:
        rids = list(getattr(forward_batch, "rids", None) or [None] * ids.numel())
        positions = sampled_positions(forward_batch)
        bits = float_bits(logprobs)
        values = logprobs.detach().float().cpu().tolist()
        sglang_list = None if sglang is None else sglang.detach().cpu().tolist()
        sglang_bits = None if sglang is None else float_bits(sglang)
        mode = "decode" if forward_batch.forward_mode.is_decode() else "extend"
        new = []
        for row, token in enumerate(ids.tolist()):
            new.append(
                {
                    "forward": self.forwards,
                    "mode": mode,
                    "row": row,
                    "rid": rids[row] if row < len(rids) else None,
                    "position": positions[row] if row < len(positions) else None,
                    "token": int(token),
                    "logprob": values[row],
                    "logprob_bits": bits[row],
                    "sglang_logprob": None if sglang_list is None else sglang_list[row],
                }
            )
        self.forwards += 1
        self.rows += len(new)
        if sglang_list is not None and sglang_bits is not None:
            self.rows_compared += len(new)
            self.bitwise_equal += sum(1 for a, b in zip(sglang_bits, bits) if a == b)
            worst = max(abs(a - b) for a, b in zip(values, sglang_list[: len(new)]))
            if self.max_abs_diff is None or worst > self.max_abs_diff:
                self.max_abs_diff = worst
        if self.path is not None:
            with self.path.open("a") as handle:
                for record in new:
                    handle.write(json.dumps(record) + "\n")

    def report(self) -> dict[str, Any]:
        return {
            "contract": CAPTURE_CONTRACT,
            "kernel": self.kernel,
            "definition": "raw log_softmax(final_hidden @ lm_head^T)[sampled token], FP32, "
            "no temperature / top-k / top-p",
            "tp": self.tp,
            "vocab_size": self.vocab_size,
            "forwards": self.forwards,
            "rows": self.rows,
            "records_file": None if self.path is None else self.path.name,
            "vs_sglang_sampler": {
                "rows_compared": self.rows_compared,
                "bitwise_equal": self.bitwise_equal,
                "max_abs_diff": self.max_abs_diff,
            },
        }
