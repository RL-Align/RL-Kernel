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
* ``ARITH=v3``: the model forward returns the final hidden rows ``[1, T, H]``
  (Miles' ``_skip_lm_head``). Both layouts (``PaddedRows.score``; on CUDA
  ``PackedSlices`` through ``_torch_log_probs_and_entropy``, which Miles calls
  once per microbatch) gather the microbatch's response rows and call
  ``model.lm_head`` once with them and their targets, which runs the fused
  ``lm_head_logprob_tc`` over the full stored table (no FP32 logits). Calling
  the head module keeps FSDP2's unshard / reduce-scatter of its weight, as
  TorchTitan's ``ChunkedLossWrapper`` does; one call per microbatch keeps the
  collectives aligned across ranks. Entropy is a no-grad metric from the same
  kernel pass (``return_entropy``); every other logits consumer refuses.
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

import importlib
import inspect
import json
import os
import sys
import time
import weakref
from dataclasses import dataclass, fields

import torch
import torch.distributed as dist
from miles.backends.torchtitan_utils.models.inkling2.model import Fp32OutLinear, Inkling2Model

from rl_engine.integrations.common.inkling2_routing_replay import finish_forward
from rl_engine.integrations.common.inkling2_strict_env import ARITH as ARITH_ENV
from rl_engine.integrations.common.inkling2_strict_env import READBACK_DIR as READBACK_ENV
from rl_engine.integrations.common.inkling2_strict_env import backend_names, pin_ptxas, ptxas_record
from rl_engine.runtime.provenance.inkling2 import VisitEvidence, read_topology

LOGICAL_VISITS = 48
BACKEND = "miles-torchtitan"

# Operator groups of one visit -> the implementation bound in this process
# (``strict_layers.bind_layers`` fills it; "native:..." groups are fallbacks).
STRICT_OPS: dict[str, str] = {}
# inkling2_strict_env.backend_names() of this process: arithmetic contract and its backends
BACKENDS: dict = {}
# inkling2_strict_env.ptxas_record() after pin_ptxas(): the ptxas the strict kernels compile with
PTXAS: dict = {}
HEAD_KERNEL = (
    "lm_head: STRICT_OPS['dense_linear'] (strict.ops.det_linear), else INK-32 _UnembedFP32"
)
LOGPROB_KERNEL = "rl_engine.lm_head_logprob.selected_logprob[triton.batch_invariant_logp]"
# ARITH=v3: the fused head lm_head_logprob_tc fixes the softcap; the cap Miles' config must carry
FUSED_HEAD_SOFTCAP = 30.0
# ARITH=v3: the strict model whose head scores this process' response rows (set at model build)
_FUSED_HEAD: dict = {}


def fused_head_active() -> bool:
    return bool(_FUSED_HEAD)


def _lm_head_logprob_tc():
    """WS1's fused head (``rl_engine.models.inkling2.lm_head_logprob``, strict package side)."""
    module = importlib.import_module("rl_engine.models.inkling2.lm_head_logprob")
    if not hasattr(module, "lm_head_logprob_tc"):
        raise RuntimeError("ARITH=v3 needs lm_head_logprob_tc, which this checkout does not have")
    return module.lm_head_logprob_tc


def _fused_head():
    head = _FUSED_HEAD["head"]()
    if head is None:
        raise RuntimeError("ARITH=v3: the strict model that owns the LM head is gone")
    return head, _FUSED_HEAD["cap"], _FUSED_HEAD["dim"]


def _head_kernels() -> tuple[str, str]:
    """(head, logprob) provenance strings for this process' contract."""
    if not _FUSED_HEAD:
        return HEAD_KERNEL, LOGPROB_KERNEL
    kernel_id = importlib.import_module(
        "rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc"
    ).KERNEL_ID
    return (
        "lm_head: fused into the logprob (no logits); entropy metric: fused (return_entropy)",
        f"rl_engine.lm_head_logprob.lm_head_logprob_tc[{kernel_id}]",
    )


def visit_fallback() -> str | None:
    if not STRICT_OPS:
        return "native:unbound"
    native = sorted(name for name, impl in STRICT_OPS.items() if impl.startswith("native:"))
    parts = (["native:" + ",".join(native)] if native else []) + [
        "override:" + o for o in BACKENDS.get("overrides", [])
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

    def forward(
        self, x: torch.Tensor, targets: torch.Tensor | None = None, return_entropy: bool = False
    ):
        """Raw FP32 logits of the valid vocabulary; Miles applies the softcap after this.

        With the strict package bound this is the strict model's ``lm_head_logits`` GEMM
        (``strict.ops.det_linear`` through the contract's GEMM backend); otherwise INK-32's
        ``_UnembedFP32`` (the same det tile as v1).

        With ``targets`` (``ARITH=v3`` only): the FP32 selected logprob ``[N]`` of the
        ``[N, H]`` rows ``x`` from ``lm_head_logprob_tc`` over the FULL stored table (the 64
        vocabulary tiles are cut from its row count, so it is never sliced to the valid rows).
        ``return_entropy`` also returns the kernel's no-grad FP32 entropy ``[N]`` (same logprob
        bits either way).
        """
        if targets is not None:
            if not _FUSED_HEAD:
                raise RuntimeError("lm_head(targets=...) is the ARITH=v3 fused logprob only")
            extra = {"return_entropy": True} if return_entropy else {}
            return _lm_head_logprob_tc()(
                x,
                self.weight,
                targets,
                valid_vocab_size=self.valid_vocab_size,
                validate=False,
                **extra,
            )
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
        # the strict package reads ARITH with its own default: pin the contract's choice for this
        # process, so an unset variable cannot run one version while the readback reports another
        os.environ.setdefault(ARITH_ENV, BACKENDS["arith"])
        # assemble the strict kernels with the ptxas SGLang uses (flashinfer's rule, up front)
        pin_ptxas()
        PTXAS.clear()
        PTXAS.update(ptxas_record())
        STRICT_OPS.update(bind_layers(self, config.rlk_hf_config, backends=BACKENDS))
        _FUSED_HEAD.clear()
        if BACKENDS.get("logprob") == "lm_head_tc":
            self._bind_fused_head()
        print(
            f"[rlk-inkling2] strict ops {json.dumps(STRICT_OPS, sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
        print(f"[rlk-inkling2] ptxas {json.dumps(PTXAS, sort_keys=True)}", file=sys.stderr)
        install_strict_logprob()
        self._evidence: VisitEvidence | None = None
        self._topology: dict | None = None
        self._forwards = 0

    def _bind_fused_head(self) -> None:
        """ARITH=v3: forward returns the final hidden rows; the scoring layout calls the head."""
        fused = _lm_head_logprob_tc()  # fail at build time, not at the first score
        if "return_entropy" not in inspect.signature(fused).parameters:
            # Miles' old-logprob pass always asks for the entropy metric; computing it from
            # extra head calls would make the number of FSDP2 all-gathers depend on each
            # rank's row count, so only a head that returns it from the scoring pass will do
            raise RuntimeError("ARITH=v3 needs lm_head_logprob_tc with return_entropy")
        if self.final_logit_softcapping != FUSED_HEAD_SOFTCAP:
            raise ValueError(
                f"ARITH=v3: lm_head_logprob_tc fixes the softcap at {FUSED_HEAD_SOFTCAP}, "
                f"the checkpoint has {self.final_logit_softcapping}"
            )
        self._skip_lm_head = True
        _FUSED_HEAD.update(
            head=weakref.ref(self.lm_head),
            cap=float(self.final_logit_softcapping),
            dim=int(self.lm_head.weight.shape[1]),
        )

    def _forward_v3(self, tokens, positions):
        """Miles' ``Inkling2Model.forward`` (pinned by ``strict_layers.MILES_FORWARD_SHA256``)
        with the output read and final norm fused (``StrictOutputNormV3``); returns the hidden
        rows (``_skip_lm_head``)."""
        from miles.backends.torchtitan_utils.models.inkling2.layers import PackedDocs

        assert (
            positions is not None and positions.ndim == 1
        ), "Inkling2 trains on one packed sequence"
        docs = PackedDocs.build(
            positions, n_floor=self.log_scaling_n_floor, alpha=self.log_scaling_alpha
        )
        partial = self.embed_norm(self.tok_embeddings(tokens))
        blocks: list[torch.Tensor] = []
        layers = list(self.layers.values())
        for layer in layers[: self.core.start]:
            blocks, partial = self._run_layer(layer, blocks, partial, docs)
        prelude_blocks, prelude_partial = list(blocks), partial
        for pass_idx in range(self.num_passes):
            bank = None
            if pass_idx:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for core_index, layer in enumerate(layers[self.core.start : self.core.stop]):
                messages = None if bank is None else (self.loop_queries, bank, core_index)
                blocks, partial = self._run_layer(layer, blocks, partial, docs, messages)
        for layer in layers[self.core.stop :]:
            blocks, partial = self._run_layer(layer, blocks, partial, docs)
        return self.norm(blocks, partial, self.output_query())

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
            if _FUSED_HEAD:
                out = self._forward_v3(tokens, positions)
            else:
                out = super().forward(tokens, positions, attention_metadata, **kwargs)
            report = self._evidence.report()
        finally:
            self._evidence = None
        self._forwards += 1
        report["routing_replay"] = finish_forward(self)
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
    head_kernel, logprob_kernel = _head_kernels()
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
        "head": head_kernel,
        "logprob": logprob_kernel,
        "routing_replay": report["routing_replay"],
        "arith": BACKENDS.get("arith"),
        "backends": {k: BACKENDS.get(k) for k in ("gemm", "attention", "moe", "logprob")},
        "ptxas": PTXAS,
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
                    "ptxas": PTXAS,
                    "head": head_kernel,
                    "logprob": logprob_kernel,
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


def _fused_rows(rows, targets, *, with_entropy, entropy_requires_grad):
    """ARITH=v3: hidden rows ``[R, H]`` -> logprob ``[R]`` (and entropy ``[R]``), ONE head call.

    One module call per microbatch on every rank: under FSDP2 each call all-gathers the head
    (and its backward reduce-scatters), so the call count must not depend on a rank's rows.
    Each row's logprob depends only on that row; dW sums over these rows in the kernel's
    fixed order. The entropy (a no-grad metric) comes from the same kernel pass.
    """
    head, _, dim = _fused_head()
    if rows.ndim != 2 or rows.size(-1) != dim:
        raise RuntimeError(
            f"ARITH=v3: expected the strict model's hidden rows [R, {dim}], got {tuple(rows.shape)}"
        )
    if rows.size(0) == 0:
        raise RuntimeError("ARITH=v3: a microbatch without response rows")
    # PackedSlices.forward_log_probs leaves entropy_requires_grad at its default (True) in
    # Miles' no-grad old-logprob pass: only a request under autograd asks for a gradient
    if with_entropy and entropy_requires_grad and torch.is_grad_enabled():
        raise RuntimeError("ARITH=v3 has no entropy gradient (entropy_coef must be 0)")
    targets = targets.to(device=rows.device, dtype=torch.int64)
    if not with_entropy:
        return head(rows, targets=targets), None
    logp, entropy = head(rows, targets=targets, return_entropy=True)
    return logp, entropy.detach()


def _fused_score(layout, hidden, *, with_entropy, entropy_requires_grad):
    """ARITH=v3 ``PaddedRows.score``: the head scores only the response rows, scattered to [T].

    Prompt rows get 0 (their loss mask is 0); response rows carry the same bits as a full-[T]
    call (row-independent logprob).
    """
    rows = hidden.squeeze(0)
    if rows.ndim != 2:
        raise RuntimeError(f"ARITH=v3: expected hidden rows [1, T, H], got {tuple(hidden.shape)}")
    index = layout.row_index.to(rows.device, non_blocking=True)
    logp, values = _fused_rows(
        rows.index_select(0, index),
        layout._targets.index_select(0, index),
        with_entropy=with_entropy,
        entropy_requires_grad=entropy_requires_grad,
    )
    log_probs = logp.new_zeros(rows.size(0)).index_copy(0, index, logp)
    entropy = None
    if values is not None:
        entropy = values.new_zeros(rows.size(0)).index_copy(0, index, values)
    return log_probs, entropy


def _fused_packed(logit_processors, hidden, *, args, with_entropy, entropy_requires_grad, **layout):
    """ARITH=v3 ``_torch_log_probs_and_entropy`` (``PackedSlices``, the CUDA layout).

    Miles scores each sample's response chunk separately; v3 gathers the chunks of the
    microbatch (Miles' own ``_iter_response_chunks``), scores them in one head call and splits
    the result back per sample.
    """
    _check_scoring_args(args)
    if layout.get("rollout_sampling_mask") is not None or args.loss_type == "score_centering":
        raise RuntimeError("ARITH=v3: unsupported scoring option (sampling mask, score centering)")
    if logit_processors.get_parallel_state().tp.size != 1:
        raise RuntimeError("ARITH=v3 needs the whole vocabulary on one rank (no TP)")
    chunks = list(
        logit_processors._iter_response_chunks(
            hidden,
            args=args,
            unconcat_tokens=layout["unconcat_tokens"],
            total_lengths=layout["total_lengths"],
            response_lengths=layout["response_lengths"],
            max_seq_lens=layout.get("max_seq_lens"),
            include_response_indices=False,
        )
    )
    if not chunks:
        raise RuntimeError("ARITH=v3: a microbatch without response rows")
    sizes = [chunk.size(0) for chunk, _, _ in chunks]
    rows = torch.cat([chunk for chunk, _, _ in chunks])
    targets = torch.cat([tokens for _, tokens, _ in chunks])
    logp, entropy = _fused_rows(
        rows, targets, with_entropy=with_entropy, entropy_requires_grad=entropy_requires_grad
    )
    res = {"log_probs": list(logp.split(sizes))}
    if with_entropy:
        res["entropy"] = list(entropy.split(sizes))
    return res


_INSTALLED = False


def install_strict_logprob() -> None:
    """Point Miles' two scoring layouts at the strict selected logprob (idempotent).

    v1/v2: the model returns logits; ``PaddedRows.score`` and ``calculate_log_probs_and_entropy``
    (``PackedSlices``, per sample) take the INK-32 selected logprob. v3: the model returns the
    hidden rows; ``PaddedRows.score`` and ``_torch_log_probs_and_entropy`` (``PackedSlices``)
    score them in one fused head call per microbatch, and every other logits consumer refuses.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    from miles.backends.training_utils.loss.hub import logit_processors, math_utils, response_layout

    padded_score = response_layout.PaddedRows.score

    def padded_rows_score(self, logits, *, with_entropy, entropy_requires_grad):
        _check_scoring_args(self.args)
        if _FUSED_HEAD:
            return _fused_score(
                self, logits, with_entropy=with_entropy, entropy_requires_grad=entropy_requires_grad
            )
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
        if _FUSED_HEAD:
            raise RuntimeError(
                "ARITH=v3 scores a microbatch in one head call (_torch_log_probs_and_entropy)"
            )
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

    native_torch = logit_processors._torch_log_probs_and_entropy

    def torch_log_probs_and_entropy(logits, **kwargs):
        if _FUSED_HEAD:
            return _fused_packed(logit_processors, logits, **kwargs)
        return native_torch(logits, **kwargs)

    def refuse_on_v3(native):
        def map_logit_rows(self, logits, fn, side=None, *, side_fill=0):
            if _FUSED_HEAD:
                raise RuntimeError("ARITH=v3: the model returns hidden rows, not logits")
            return native(self, logits, fn, side, side_fill=side_fill)

        return map_logit_rows

    calculate_log_probs_and_entropy.native = native_calculate  # type: ignore[attr-defined]
    response_layout.PaddedRows.score = padded_rows_score
    for layout_type in (response_layout.PaddedRows, response_layout.PackedSlices):
        layout_type.map_logit_rows = refuse_on_v3(layout_type.map_logit_rows)
    logit_processors._torch_log_probs_and_entropy = torch_log_probs_and_entropy
    logit_processors.calculate_log_probs_and_entropy = calculate_log_probs_and_entropy
    _INSTALLED = True
    print("[rlk-inkling2] strict logprob installed", file=sys.stderr, flush=True)
