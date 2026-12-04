# SPDX-License-Identifier: Apache-2.0
"""INK-56: strict mode of the Miles Inkling2 model package.

The Miles module tree is kept as it is (parameter names, FSDP2 and EP layout,
state-dict adapter, weight sync); only forwards change:

* ``lm_head``: INK-32 unembedding, the fixed-tile, no-split-K Triton GEMM with
  an FP32 result (``_UnembedFP32``). Miles still slices the valid vocabulary
  and applies the FP32 softcap, which is the INK-32 ``softcap_valid_logits``
  arithmetic.
* selected-token logprob: Miles' two scoring layouts (``PaddedRows`` and
  ``PackedSlices``) are re-pointed at INK-32 ``selected_logprob`` (the Triton
  batch-invariant logprob). Entropy stays Miles' own metric.
* every other operator group: ``strict_layers.bind_layers`` swaps in forwards
  that call the shared strict model operators
  (``rl_engine.models.inkling2.strict``). A group whose implementation is
  not available keeps the Miles forward and is recorded as each visit's
  ``fallback``, so the run reports ``fallback_free=False`` until every group
  is strict (``STRICT_OPS`` lists what is bound).

Each model forward records the 48 logical visits in a ``VisitEvidence`` and,
when ``RL_KERNEL_INKLING2_READBACK_DIR`` is set, appends one JSON line per forward to
``<dir>/trainer-rank<r>.jsonl``.
"""

import json
import os
import sys
import time
from dataclasses import dataclass, fields

import torch
import torch.distributed as dist
from miles.backends.torchtitan_utils.models.inkling2.model import Fp32OutLinear, Inkling2Model

from rl_engine.integrations.common.inkling2_strict_env import READBACK_DIR as READBACK_ENV
from rl_engine.integrations.common.inkling2_strict_env import backend_names
from rl_engine.runtime.provenance.inkling2 import VisitEvidence, read_topology

LOGICAL_VISITS = 48
BACKEND = "miles-torchtitan"

# Operator groups of one visit -> the implementation bound in this process
# (``strict_layers.bind_layers`` fills it; "native:..." groups are fallbacks).
STRICT_OPS: dict[str, str] = {}
# inkling2_strict_env.backend_names() of this process: arithmetic contract and its backends
BACKENDS: dict = {}
HEAD_KERNEL = (
    "lm_head: STRICT_OPS['dense_linear'] (strict.ops.det_linear), else INK-32 _UnembedFP32"
)
LOGPROB_KERNEL = "rl_engine.lm_head_logprob.selected_logprob[triton.batch_invariant_logp]"


def visit_fallback() -> str | None:
    if not STRICT_OPS:
        return "native:unbound"
    native = sorted(name for name, impl in STRICT_OPS.items() if impl.startswith("native:"))
    parts = (["native:" + ",".join(native)] if native else []) + [
        "diagnostic:" + o for o in BACKENDS.get("overrides", [])
    ]
    return ";".join(parts) or None


def _convert(config, cls):
    """Rebuild a Miles config dataclass as the strict subclass' config (same field values)."""
    values = {f.name: getattr(config, f.name) for f in fields(config) if f.init}
    out = cls.Config(**values)
    for f in fields(config):
        if not f.init:
            object.__setattr__(out, f.name, getattr(config, f.name))
    return out


class StrictFp32OutLinear(Fp32OutLinear):
    """INK-32 unembedding over the valid vocabulary rows only."""

    @dataclass(kw_only=True, slots=True)
    class Config(Fp32OutLinear.Config):
        valid_vocab_size: int = 0

    def __init__(self, config: Config):
        super().__init__(config)
        if not 0 < config.valid_vocab_size <= config.out_features:
            raise ValueError("invalid valid vocabulary size")
        self.valid_vocab_size = config.valid_vocab_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw FP32 logits of the valid vocabulary; Miles applies the softcap after this.

        With the strict package bound this is the strict model's ``lm_head_logits`` GEMM
        (``strict.ops.det_linear`` through the contract's GEMM backend); otherwise INK-32's
        ``_UnembedFP32`` (the same det tile as v1).
        """
        from rl_engine.integrations.orchestrators.miles.titan_models.inkling2 import strict_layers

        weight = self.weight.to(x.dtype)[: self.valid_vocab_size]
        flat = x.reshape(-1, x.shape[-1])
        if strict_layers._Strict.ops is not None:
            out = strict_layers._Strict.ops.det_linear(flat, weight, out_dtype=torch.float32)
        else:
            from rl_engine.models.inkling2.lm_head_logprob import _UnembedFP32

            out = _UnembedFP32.apply(flat, weight)
        return out.view(*x.shape[:-1], -1)


class StrictInkling2Model(Inkling2Model):
    @dataclass(kw_only=True, slots=True)
    class Config(Inkling2Model.Config):
        rlk_hf_config: dict | None = None
        """The checkpoint's config.json, for the strict model geometry."""

    def __init__(self, config: Config):
        super().__init__(config)
        if type(self.lm_head) is not StrictFp32OutLinear:
            raise TypeError("strict config must build StrictFp32OutLinear")
        if self.lm_head.valid_vocab_size != self.unpadded_vocab_size:
            raise ValueError("head and model disagree on the valid vocabulary")
        from rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict_layers import (
            bind_layers,
        )

        if config.rlk_hf_config is None:
            raise RuntimeError("strict config carries no checkpoint config")
        STRICT_OPS.clear()
        BACKENDS.clear()
        BACKENDS.update(backend_names())
        STRICT_OPS.update(bind_layers(self, config.rlk_hf_config, backends=BACKENDS))
        print(
            f"[rlk-inkling2] strict ops {json.dumps(STRICT_OPS, sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
        install_strict_logprob()
        self._evidence: VisitEvidence | None = None
        self._topology: dict | None = None
        self._forwards = 0

    def _topology_once(self, device: torch.device) -> dict:
        if self._topology is None:
            groups = {"world": dist.group.WORLD if dist.is_initialized() else None}
            self._topology = read_topology(device, groups, platform="cuda")
        return self._topology

    def _run_layer(self, layer, blocks, partial, docs, messages=None):
        evidence = self._evidence
        if evidence is not None:
            visit = len(evidence.records)
            kernel = STRICT_OPS.get("attention", "native:unbound").split(":", 1)[-1]
            evidence.record(
                visit,
                backend=BACKEND,
                kernel=f"layer{layer.layer_id}:{kernel}",
                cache_slot=visit,
                conv_slot=visit,
                splits=1,
                fallback=visit_fallback(),
            )
        return super()._run_layer(layer, blocks, partial, docs, messages)

    def forward(self, tokens, positions=None, attention_metadata=None, **kwargs):
        self._evidence = VisitEvidence(self._topology_once(tokens.device))
        try:
            out = super().forward(tokens, positions, attention_metadata, **kwargs)
            report = self._evidence.report()
        finally:
            self._evidence = None
        self._forwards += 1
        _write_readback(report, forward=self._forwards, tokens=int(tokens.numel()))
        return out


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _write_readback(report: dict, *, forward: int, tokens: int) -> None:
    root = os.environ.get(READBACK_ENV)
    if not root:
        return
    os.makedirs(root, exist_ok=True)
    rank = _rank()
    records = report["records"]
    line = {
        "t": time.time(),
        "side": "trainer",
        "rank": rank,
        "forward": forward,
        "grad": torch.is_grad_enabled(),
        "tokens": tokens,
        "logical_visits": len(records),
        "complete": report["complete"],
        "fallback_free": report["fallback_free"],
        "fallbacks": sorted({r["fallback"] for r in records if r["fallback"] is not None}),
        "head": HEAD_KERNEL,
        "logprob": LOGPROB_KERNEL,
        "arith": BACKENDS.get("arith"),
        "backends": {k: BACKENDS.get(k) for k in ("gemm", "attention", "moe")},
    }
    with open(os.path.join(root, f"trainer-rank{rank}.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
    if forward == 1:
        with open(os.path.join(root, f"trainer-rank{rank}-first.json"), "w") as f:
            json.dump(
                {
                    **report,
                    "ops": STRICT_OPS,
                    "backends": BACKENDS,
                    "head": HEAD_KERNEL,
                    "logprob": LOGPROB_KERNEL,
                },
                f,
                indent=1,
            )


def strict_model_config(config, hf_config):
    """Miles' Inkling2 config -> the same config building the strict classes."""
    if type(config) is not Inkling2Model.Config or type(config.lm_head) is not Fp32OutLinear.Config:
        raise TypeError("expected the Miles Inkling2 model config")
    head = _convert(config.lm_head, StrictFp32OutLinear)
    head.valid_vocab_size = config.unpadded_vocab_size
    config = _convert(config, StrictInkling2Model)
    config.lm_head = head
    config.rlk_hf_config = hf_config if isinstance(hf_config, dict) else hf_config.to_dict()
    return config


# ---------------------------------------------------------------- logprob ---


def strict_selected_logprob(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    from rl_engine.models.inkling2.lm_head_logprob import selected_logprob

    if logits.dtype != torch.float32:
        raise TypeError("strict logprob needs the FP32 capped logits")
    return selected_logprob(logits.contiguous(), targets.to(torch.int64))


def _check_scoring_args(args) -> None:
    if args.true_on_policy_mode or args.rollout_temperature != 1.0:
        raise RuntimeError("strict logprob supports temperature 1 without true-on-policy mode only")
    if args.use_sampling_support_replay:
        raise RuntimeError("strict logprob does not support sampling-support replay")


_INSTALLED = False


def install_strict_logprob() -> None:
    """Point Miles' two scoring layouts at the strict selected logprob (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from miles.backends.training_utils.loss.hub import logit_processors, math_utils, response_layout

    padded_score = response_layout.PaddedRows.score

    def padded_rows_score(self, logits, *, with_entropy, entropy_requires_grad):
        _check_scoring_args(self.args)
        rows = logits.squeeze(0)
        log_probs = strict_selected_logprob(rows, self._targets)
        entropy = None
        if with_entropy:
            _, entropy = padded_score(
                self, logits, with_entropy=True, entropy_requires_grad=entropy_requires_grad
            )
        return log_probs, entropy

    native_calculate = logit_processors.calculate_log_probs_and_entropy

    def calculate_log_probs_and_entropy(logits, tokens, tp_group, with_entropy=False, **kwargs):
        if (
            kwargs.get("true_on_policy")
            or kwargs.get("sampling_mask") is not None
            or kwargs.get("temperature", 1.0) != 1.0
        ):
            raise RuntimeError("strict logprob: unsupported scoring option")
        if tp_group is not None and dist.is_initialized() and dist.get_world_size(tp_group) != 1:
            raise RuntimeError("strict logprob needs the whole vocabulary on one rank")
        if logits.size(0) == 0:
            log_prob = logits.new_zeros((0,), dtype=torch.float32)
        else:
            log_prob = strict_selected_logprob(logits.float(), tokens)
        entropy = None
        if with_entropy:
            chunk = math_utils._upcast_chunk_to_fp32(logits, 1.0)
            if kwargs.get("entropy_requires_grad", True):
                entropy = math_utils.compute_entropy_from_logits(chunk, tp_group)
            else:
                with torch.no_grad():
                    entropy = math_utils.compute_entropy_from_logits(chunk.detach(), tp_group)
        return log_prob, entropy

    calculate_log_probs_and_entropy.native = native_calculate  # type: ignore[attr-defined]
    response_layout.PaddedRows.score = padded_rows_score
    logit_processors.calculate_log_probs_and_entropy = calculate_log_probs_and_entropy
    _INSTALLED = True
    print("[rlk-inkling2] strict logprob installed", file=sys.stderr, flush=True)
