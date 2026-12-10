# SPDX-License-Identifier: Apache-2.0
"""INK-43..53: run the ablation probes as mutations of the strict model.

The probes in this package (``loop_pass``, ``message_gate``,
``shared_gradient``, ``attention_residual``, ``logits_topology``) and the
router / attention / short-conv / visit-cache / low-bit fault injectors were
written against reference functions. Here each one becomes a *mutation* of
``StrictInkling2Model`` (``rl_engine.models.inkling2.strict``): the model
routes every operator call through ``mutation(site, visit, fn, *args,
**kwargs)`` (see the model docstring), so a probe changes exactly one
operator at one logical visit of the real 48-visit forward and the driver
locates the first visit whose tensors change.

ARITH v2 / v3 fuse several v1 sites (the four q-side linears become
``linear.q_group``, the four loop messages one ``attn_res.message`` read, the
sink/gate epilogue moves into ``attention``, v3 fuses RMSNorm into the AttnRes
read and the message gate, and the LM head into the logprob). The catalog
reads ``arith_version()`` and puts each fault on the site that arm executes,
with the same semantics.

Diagnostics only. Nothing here is a production switch or a qualification
claim; every probe row stays ``diagnostic`` or ``rejected`` as in
``overlay.PROBES``.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.models.inkling2.precision_contracts import dequantize_per_tensor, quantize_per_tensor
from rl_engine.validation.ablation.inkling2.attention_residual import attention_residual_probe
from rl_engine.validation.ablation.inkling2.logits_topology import validate_ownership
from rl_engine.validation.ablation.inkling2.overlay import compare_boundaries
from rl_engine.validation.ablation.inkling2.shared_gradient import validate_shared_owner

ROLES = ("attention", "moe", "partial")
STREAMS = ("attn", "k", "v", "mlp")
# Visits used as default targets (logical IDs of the released schedule):
# 19 = core pass 1, physical layer 7 (local); 29 = core pass 1, layer 17 (full).
LOCAL_TARGET = 19
GLOBAL_TARGET = 29


# --------------------------------------------------------------------------- recording
class BoundaryRecorder:
    """Outermost mutation: records attention / MoE / partial outputs per logical visit.

    ``inner`` (a probe) sees every call first; the recorder stores what the
    model actually used. ``owners`` maps each executed logical visit to the
    physical layer whose weights ran it.
    """

    def __init__(self, inner: Any = None) -> None:
        self.inner = inner
        self.pass_order = getattr(inner, "pass_order", None)
        self.tensors: dict[tuple[int, str], torch.Tensor] = {}
        self.owners: dict[int, int] = {}
        self.order: list[int] = []

    def __call__(self, site: str, visit: int | None, fn: Callable, *args, **kwargs):
        if site == "visit":
            real = fn

            def fn(ctx, v, *rest):  # noqa: F811 - record the visit actually executed
                self.owners[v.logical] = v.physical
                self.order.append(v.logical)
                return real(ctx, v, *rest)

        out = (
            fn(*args, **kwargs)
            if self.inner is None
            else self.inner(site, visit, fn, *args, **kwargs)
        )
        if visit is not None:
            if site == "attention":
                self._keep(visit, "attention", out[0])
            elif site == "moe":
                self._keep(visit, "moe", out)
            elif site == "block_residual":
                self._keep(visit, "partial", out)
        return out

    def _keep(self, visit: int, role: str, tensor: torch.Tensor) -> None:
        self.tensors[(visit, role)] = tensor.detach().clone()

    def boundaries(self) -> dict[str, torch.Tensor]:
        """Tensors keyed ``visitNN.role`` in logical-visit order (not execution order)."""
        keys = sorted(self.tensors, key=lambda k: (k[0], ROLES.index(k[1])))
        return {f"visit{v:02d}.{role}": self.tensors[(v, role)] for v, role in keys}


# --------------------------------------------------------------------------- faults
Apply = Callable[[Callable, tuple, dict, "int | None"], Any]


@dataclass(frozen=True)
class SiteFault:
    """Replace the call at ``site`` (exact name or ``prefix.*``) for ``visits`` (None = all)."""

    site: str
    visits: frozenset[int] | None
    apply: Apply

    def matches(self, site: str, visit: int | None) -> bool:
        if self.site.endswith(".*"):
            hit = site.startswith(self.site[:-1])
        else:
            hit = site == self.site
        return hit and (self.visits is None or visit in self.visits)


class ProbeMutation:
    """A set of site faults plus an optional core pass order.

    ``patch`` (diagnostics only) is entered around the forward for a fault with
    no call site of its own: the softcap fused into ARITH v2's logprob kernel.
    """

    def __init__(self, faults: Iterable[SiteFault] = (), pass_order=None, patch=None) -> None:
        self.faults = tuple(faults)
        self.pass_order = pass_order
        self.patch = patch
        self.hits: dict[str, int] = {}

    def context(self):
        return contextlib.nullcontext() if self.patch is None else self.patch(self)

    def __call__(self, site: str, visit: int | None, fn: Callable, *args, **kwargs):
        for fault in self.faults:
            if fault.matches(site, visit):
                self.hits[site] = self.hits.get(site, 0) + 1
                return fault.apply(fn, args, kwargs, visit)
        return fn(*args, **kwargs)


def _visits(*values: int) -> frozenset[int]:
    return frozenset(values)


# --------------------------------------------------------------------------- probe catalog
@dataclass
class ModelProbe:
    task: str
    row: str
    name: str
    fault: str
    expected: str  # "diagnostic" or "rejected" (overlay.PROBES)
    mode: str  # "full", "cached", "grad", "metadata"
    targets: tuple[int, ...] = ()
    note: str = ""
    build: Callable[[Any], Any] | None = field(default=None, repr=False)

    @property
    def probe_id(self) -> str:
        return f"{self.task}/{self.row}/{self.name}/{self.fault}"


def _message_misroute(model, visit_set, fused: bool):
    cfg, w = model.config, model.weights

    def apply(fn, args, kwargs, visit):
        bank, partial, _query = args
        core_index = (visit - cfg.core_start) % cfg.num_core
        return fn(bank, partial, _loop_query(w, core_index, "k"), **kwargs)

    def apply_multi(fn, args, kwargs, visit):
        # v2/v3: one read with queries (attn, k, v, mlp); attn reads with the k query.
        bank, partial, queries = args
        return fn(bank, partial, [queries[1], *queries[1:]], **kwargs)

    if fused:
        return SiteFault("attn_res.message", visit_set, apply_multi)
    return SiteFault("attn_res.message.attn", visit_set, apply)


def _loop_query(weights, core_index: int, stream: str) -> torch.Tensor:
    queries = weights.loop_queries if stream in ("attn", "mlp") else weights.loop_kv_queries
    return queries[2 * core_index + int(stream in ("mlp", "v"))]


def _bypass(fn, args, kwargs, visit):
    out = fn(*args, **kwargs)
    return args[0].to(out.dtype)  # destination stream without the cross-pass message


def _bypass_v3(fn, args, kwargs, visit):
    # v3 fuses the gate and the following RMSNorm: keep the norm, drop the message.
    from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_strict

    stream, _message, _gate, norm_weight = args
    return inkling_rmsnorm_tree_strict(stream, norm_weight, eps=kwargs["eps"])


def _attn_res(fault: str):
    def apply(fn, args, kwargs, visit):
        if kwargs.get("partial_addend") is not None or args[1] is None:
            return fn(*args, **kwargs)
        blocks, partial, query = args
        if not isinstance(query, (list, tuple)):
            return attention_residual_probe(list(blocks), partial, query, fault=fault)
        # v2/v3 multi-query read, v3 optionally with the fused RMSNorm.
        mixes = [attention_residual_probe(list(blocks), partial, q, fault=fault) for q in query]
        if kwargs.get("rmsnorm"):
            from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_strict

            mixes = [
                inkling_rmsnorm_tree_strict(m, w, eps=kwargs["rmsnorm_eps"])
                for m, w in zip(mixes, kwargs["rmsnorm_weights"], strict=True)
            ]
        return mixes

    return apply


def _kwarg(name: str, value: Any):
    def apply(fn, args, kwargs, visit):
        return fn(*args, **{**kwargs, name: value})

    return apply


def _zeros(fn, args, kwargs, visit):
    return torch.zeros_like(fn(*args, **kwargs))


def _no_sink(fn, args, kwargs, visit):
    context, lse, sinks, gate = args
    return fn(context, lse, torch.full_like(sinks, float("-inf")), gate, **kwargs)


def _no_sink_fused(fn, args, kwargs, visit):
    # v2/v3 attention runs the sink/gate epilogue: sigmoid(lse - (-inf)) = 1.
    sinks = kwargs["sinks"]
    return fn(*args, **{**kwargs, "sinks": torch.full_like(sinks, float("-inf"))})


def _conv_leak(model, fused: bool) -> list[SiteFault]:
    """Short-conv history crosses document boundaries at ``LOCAL_TARGET``.

    v1: the history gather and the conv see one document (two sites). v2/v3:
    the packed conv gets positions 0..N-1 and no sequence split.
    """
    L = _visits(LOCAL_TARGET)

    def layout_of(n: int, device) -> Any:
        return model.full_layout(torch.arange(n, device=device))

    def history(fn, args, kwargs, visit):
        x, _layout, state = args
        return fn(x, layout_of(x.shape[0], x.device), state, **kwargs)

    def conv(fn, args, kwargs, visit):
        x, hist, _pos, kernel = args
        return fn(x, hist, torch.arange(x.shape[0], device=x.device), kernel, **kwargs)

    def packed(fn, args, kwargs, visit):
        if kwargs.get("state") is not None:
            raise ValueError("history_crosses_documents is a full-forward probe")
        x, _pos, *rest = args
        one_doc = torch.arange(x.shape[0], device=x.device)
        return fn(x, one_doc, *rest, **{**kwargs, "cu_seqlens": None})

    if fused:
        return [SiteFault("short_conv.*", L, packed)]
    return [SiteFault("conv_history.*", L, history), SiteFault("short_conv.*", L, conv)]


def _reverse_taps(fused: bool):
    def apply(fn, args, kwargs, visit):
        args = list(args)
        # v1: (x, history, pos, kernel); v2/v3: (x, pos, kernel[, coef]).
        i = 2 if fused else 3
        dynamic = "heads" in kwargs if fused else kwargs.get("dynamic") is not None
        args[i] = args[i].flip(0) if dynamic else args[i].flip(-1)
        return fn(*args, **kwargs)

    return apply


def _route_fault(model, fault: str):
    from rl_engine.models.inkling2.strict.ops import det_linear, fold_last

    def apply(fn, args, kwargs, visit):
        x, weight, bias = args
        top_k, scale = kwargs["top_k"], kwargs["route_scale"]
        logits = det_linear(x, weight, out_dtype=torch.float32)
        scores = torch.sigmoid(logits)
        choice = scores.detach() + bias.float()
        if fault == "reverse_tie_break":
            flipped = torch.argsort(choice.flip(-1), dim=-1, descending=True, stable=True)
            ids = (choice.shape[-1] - 1 - flipped)[:, :top_k]
        else:
            ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :top_k]
        selected = scores.gather(1, ids)
        if fault == "bias_in_weights":
            selected = selected + bias.float()[ids]
        if fault == "wrong_scale":
            scale = 1.0
        weights = selected / (fold_last(selected) + 1e-20).unsqueeze(-1) * scale
        return ids, weights

    return apply


def _fake_quant(fmt: str):
    def quant(weight: torch.Tensor) -> torch.Tensor:
        return dequantize_per_tensor(quantize_per_tensor(weight, format=fmt), dtype=weight.dtype)

    def apply(fn, args, kwargs, visit):
        x, weight = args  # v2/v3 linear.q_group: a list of weights, each quantized
        q = [quant(w) for w in weight] if isinstance(weight, list) else quant(weight)
        return fn(x, q, **kwargs)

    return apply


def _include_padding(fn, args, kwargs, visit):
    hidden, unembed, _valid, cap = args
    return fn(hidden, unembed, unembed.shape[0], cap, **kwargs)


def _omit_softcap(fn, args, kwargs, visit):
    from rl_engine.models.inkling2.strict.ops import det_linear

    hidden, unembed, valid, _cap = args
    return det_linear(hidden, unembed[:valid], out_dtype=torch.float32)


def _lm_head_fused(model, fault: str):
    """INK-53 on the v2/v3 LM head sites.

    ``lm_head`` runs ``det_linear(hidden, unembed[:valid], fp32)`` (v2, and v3
    sampling logits) or v3's fused ``lm_head_logprob_tc``. v2's softcap sits
    inside ``softcap_selected_logprob`` with no site: ``omit_softcap`` swaps
    that function for the uncapped ``selected_logprob`` while the probe runs.
    """
    from rl_engine.models.inkling2.strict.ops import det_linear, selected_logprob

    unembed, valid = model.weights.unembed, model.config.valid_vocab

    def apply(fn, args, kwargs, visit):
        if fn is det_linear:
            hidden = args[0]
            if fault == "include_padding":
                return fn(hidden, unembed, *args[2:], **kwargs)
            return fn(*args, **kwargs)  # omit_softcap: the softcap is applied later
        hidden, weight, targets = args  # v3 lm_head_logprob_tc
        if fault == "include_padding":
            return fn(*args, **{**kwargs, "valid_vocab_size": weight.shape[0]})
        raw = det_linear(hidden, weight[:valid], out_dtype=torch.float32)
        return selected_logprob(raw, targets)

    def patch(mutation):
        import rl_engine.models.inkling2.lm_head_logprob as lm

        def uncapped(raw, targets, *, validate=True):
            mutation.hits["softcap_selected_logprob"] = (
                mutation.hits.get("softcap_selected_logprob", 0) + 1
            )
            return selected_logprob(raw, targets)

        if fault != "omit_softcap":
            return contextlib.nullcontext()
        return _patched(lm, "softcap_selected_logprob", uncapped)

    return apply, patch


@contextlib.contextmanager
def _patched(module, name: str, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def _wrong_owner(model, physical: int):
    def apply(fn, args, kwargs, visit):
        ctx, v, *rest = args
        return fn(ctx, dataclasses.replace(v, physical=physical), *rest, **kwargs)

    return apply


def _lm_head_mutation(model, fault: str, fused: bool, v1_apply: Apply) -> ProbeMutation:
    if not fused:
        return ProbeMutation([SiteFault("lm_head", None, v1_apply)])
    apply, patch = _lm_head_fused(model, fault)
    return ProbeMutation([SiteFault("lm_head", None, apply)], patch=patch)


def probe_catalog(model) -> list[ModelProbe]:
    """Every INK-44..53 probe of ``overlay.PROBES`` as one or more model mutations.

    Sites follow the arithmetic in force (``RL_KERNEL_INKLING2_ARITH``); build
    and run the catalog under the same version.
    """
    from rl_engine.models.inkling2.strict.arith import arith_version

    cfg = model.config
    arith = arith_version()
    fused, v3 = arith != "v1", arith == "v3"
    L, G = _visits(LOCAL_TARGET), _visits(GLOBAL_TARGET)
    p: list[ModelProbe] = []

    def add(task, row, name, fault, expected, mode, targets, build, note=""):
        p.append(ModelProbe(task, row, name, fault, expected, mode, targets, note, build))

    add(
        "INK-44",
        "A7",
        "loop_pass_order",
        "order_0_2_1",
        "diagnostic",
        "full",
        (),
        lambda m: ProbeMutation(pass_order=(0, 2, 1)),
        "core passes run 0, 2, 1; visits keep logical IDs",
    )
    add(
        "INK-44",
        "A4",
        "loop_pass_count",
        "two_passes",
        "rejected",
        "full",
        (),
        lambda m: ProbeMutation(pass_order=(0, 1)),
        "36 visits: incomparable with 48",
    )
    for stream in STREAMS:
        add(
            "INK-45",
            "A2",
            "loop_message_gate",
            f"bypass_{stream}",
            "diagnostic",
            "full",
            (LOCAL_TARGET,),
            lambda m, s=stream: ProbeMutation(
                [SiteFault(f"message_controller.{s}", L, _bypass_v3 if v3 else _bypass)]
            ),
        )
    add(
        "INK-45",
        "A2",
        "loop_message_gate",
        "misroute_attn_from_k",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation([_message_misroute(m, L, fused)]),
    )
    add(
        "INK-46",
        "A7",
        "shared_gradient_order",
        "fold_0_2_1",
        "diagnostic",
        "grad",
        (cfg.core_start, cfg.core_start + cfg.num_core, cfg.core_start + 2 * cfg.num_core),
        None,
        "wq grads of the 3 visits of layer 6, folded in other orders",
    )
    add(
        "INK-46",
        "A4",
        "shared_weight_owner",
        "visit30_runs_layer7",
        "rejected",
        "full",
        (cfg.core_start + 2 * cfg.num_core,),
        lambda m: ProbeMutation(
            [SiteFault("visit", _visits(cfg.core_start + 2 * cfg.num_core), _wrong_owner(m, 7))]
        ),
        "owners (6, 6, 7) fail validate_shared_owner",
    )
    add(
        "INK-47",
        "A5",
        "logical_visit_cache_identity",
        "visit18_uses_visit6_kv",
        "diagnostic",
        "cached",
        (cfg.core_start + cfg.num_core,),
        None,
        "decode after prefill",
    )
    add(
        "INK-47",
        "A5",
        "logical_visit_cache_identity",
        "stale_conv_state_visit19",
        "diagnostic",
        "cached",
        (LOCAL_TARGET,),
        None,
        "set_conv_state dropped at visit 19",
    )
    for fault in ("skip_value_norm", "reverse_sources"):
        row = "A6" if fault == "skip_value_norm" else "A7"
        name = "attention_residual_normalization" if row == "A6" else "attention_residual_order"
        add(
            "INK-48",
            row,
            name,
            fault,
            "diagnostic",
            "full",
            (LOCAL_TARGET,),
            lambda m, f=fault: ProbeMutation(
                [
                    SiteFault("attn_res.input.*", L, _attn_res(f)),  # v1, v2 single reads
                    SiteFault("attn_res.input", L, _attn_res(f)),  # v2/v3 multi-query reads
                ]
            ),
        )
    add(
        "INK-49",
        "A3",
        "local_global_attention_mask",
        "local_visit_full_window",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation([SiteFault("attention", L, _kwarg("window", None))]),
        "visible only past the 1024 window",
    )
    add(
        "INK-49",
        "A3",
        "local_global_attention_mask",
        "full_visit_local_window",
        "diagnostic",
        "full",
        (GLOBAL_TARGET,),
        lambda m: ProbeMutation(
            [SiteFault("attention", G, _kwarg("window", cfg.sliding_window - 1))]
        ),
        "visible only past the 1024 window",
    )
    add(
        "INK-49",
        "A1",
        "relative_bias_and_log_scaling",
        "zero_relative_bias",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation([SiteFault("relative_logits", L, _zeros)]),
    )
    add(
        "INK-49",
        "A1",
        "relative_bias_and_log_scaling",
        "no_log_scaling",
        "diagnostic",
        "full",
        (GLOBAL_TARGET,),
        lambda m: ProbeMutation(
            [
                SiteFault("l2_clip.q", G, _kwarg("output_scale", None)),
                SiteFault("l2_clip.r", G, _kwarg("output_scale", None)),
            ]
        ),
        "tau = 1 below position 8192: invisible on short documents",
    )
    add(
        "INK-49",
        "A1",
        "relative_bias_and_log_scaling",
        "no_attention_sink",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation(
            [
                (
                    SiteFault("attention", L, _no_sink_fused)
                    if fused
                    else SiteFault("sink_gate", L, _no_sink)
                )
            ]
        ),
    )
    add(
        "INK-50",
        "A3",
        "short_conv_sequence_boundary",
        "history_crosses_documents",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation(_conv_leak(m, fused)),
        "needs >= 2 packed documents",
    )
    add(
        "INK-50",
        "A3",
        "short_conv_sequence_boundary",
        "reversed_taps_k",
        "diagnostic",
        "full",
        (LOCAL_TARGET,),
        lambda m: ProbeMutation([SiteFault("short_conv.k", L, _reverse_taps(fused))]),
    )
    for fault in ("bias_in_weights", "reverse_tie_break", "wrong_scale"):
        add(
            "INK-51",
            "A6",
            "top8_router_weight_policy",
            fault,
            "diagnostic",
            "full",
            (LOCAL_TARGET,),
            lambda m, f=fault: ProbeMutation([SiteFault("route", L, _route_fault(m, f))]),
            (
                "reverse tie-break only differs on exact score ties"
                if fault == "reverse_tie_break"
                else ""
            ),
        )
    for fmt in ("int8_symmetric", "float8_e4m3fn"):
        add(
            "INK-52",
            "A6",
            "low_bit_precision",
            f"{fmt}_attention_linears",
            "diagnostic",
            "full",
            (LOCAL_TARGET,),
            lambda m, f=fmt: ProbeMutation([SiteFault("linear.*", L, _fake_quant(f))]),
            "per-tensor fake quant of every attention linear at one visit",
        )
    add(
        "INK-53",
        "A6",
        "logit_softcap_padding",
        "include_padding",
        "diagnostic",
        "full",
        (),
        lambda m: _lm_head_mutation(m, "include_padding", fused, _include_padding),
    )
    add(
        "INK-53",
        "A6",
        "logit_softcap_padding",
        "omit_softcap",
        "diagnostic",
        "full",
        (),
        lambda m: _lm_head_mutation(m, "omit_softcap", fused, _omit_softcap),
    )
    add(
        "INK-53",
        "A4",
        "tp_ep_cp_ownership",
        "ep_owner_swap",
        "rejected",
        "metadata",
        (),
        None,
        "ownership metadata check, not a numerical comparison",
    )
    return p


# --------------------------------------------------------------------------- comparison
def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().contiguous().view(torch.int32)


def logprob_delta(ref: torch.Tensor, got: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    a, b = ref[mask].float(), got[mask].float()
    diff = (a - b).abs()
    finite = torch.isfinite(diff)
    return {
        "scored": int(mask.sum()),
        "mismatches": int((_bits(a) != _bits(b)).sum()),
        "nonfinite": int((~finite).sum()),
        "max_abs": float(diff[finite].max()) if bool(finite.any()) else None,
        "mean_abs": float(diff[finite].mean()) if bool(finite.any()) else None,
    }


def boundary_summary(reference: dict, changed: dict) -> dict[str, Any]:
    """``overlay.compare_boundaries`` plus the first drifting logical visit."""
    try:
        cmp = compare_boundaries(reference, changed)
    except ValueError as exc:
        return {"comparable": False, "reason": str(exc)}
    first = cmp["first_drift"]
    changed_visits = sorted({int(k[5:7]) for k, n in cmp["mismatches"].items() if n})
    per_role = {k: n for k, n in cmp["mismatches"].items() if n}
    return {
        "comparable": True,
        "first_drift": first,
        "first_drift_visit": None if first is None else int(first[5:7]),
        "changed_visits": len(changed_visits),
        "changed_boundaries": len(per_role),
        "first_drift_elements": None if first is None else per_role[first],
        "first_drift_max_abs": (
            None
            if first is None
            else float((reference[first].float() - changed[first].float()).abs().max())
        ),
        "last_visit_partial_mismatches": cmp["mismatches"].get(
            max((k for k in cmp["mismatches"] if k.endswith(".partial")), default=""), 0
        ),
    }


@dataclass
class ProbeInput:
    tokens: torch.Tensor  # [N] packed documents
    positions: torch.Tensor  # [N] restarting at 0 per document
    targets: torch.Tensor  # [N], -100 where unscored
    docs: list[torch.Tensor]

    @classmethod
    def pack(cls, docs: list[torch.Tensor], device) -> "ProbeInput":
        docs = [d.to(device=device, dtype=torch.long) for d in docs]
        tokens = torch.cat(docs)
        positions = torch.cat([torch.arange(len(d), device=device) for d in docs])
        targets = torch.cat([torch.cat((d[1:], d.new_full((1,), -100))) for d in docs])
        return cls(tokens, positions, targets, docs)


def run_full(model, data: ProbeInput, inner=None) -> tuple[Any, BoundaryRecorder]:
    recorder = BoundaryRecorder(inner)
    with torch.no_grad():
        out = model.forward_full(
            data.tokens, data.positions, targets=data.targets, mutation=recorder
        )
    return out, recorder


def _row(probe: ModelProbe) -> dict[str, Any]:
    return {
        "id": probe.probe_id,
        "task": probe.task,
        "row": probe.row,
        "probe": probe.name,
        "fault": probe.fault,
        "expected": probe.expected,
        "mode": probe.mode,
        "targets": list(probe.targets),
        "note": probe.note,
    }


def run_full_probe(model, probe: ModelProbe, data: ProbeInput, reference) -> dict[str, Any]:
    ref_out, ref_rec = reference
    assert probe.build is not None
    mutation = probe.build(model)
    with mutation.context():
        out, rec = run_full(model, data, mutation)
    row = _row(probe)
    row["fault_hits"] = dict(getattr(mutation, "hits", {}))
    row["logical_visits"] = out.evidence["logical_visits"]
    row["fallback_free"] = out.evidence["fallback_free"]  # False: a mutated run is never evidence
    row["mutated"] = out.evidence.get("mutated")
    row["executed_visits"] = len(rec.order)
    verdict = None
    core = model.config.core_start
    owners = tuple(rec.owners.get(core + i * model.config.num_core) for i in range(3))
    try:
        validate_shared_owner(owners)  # type: ignore[arg-type]
    except ValueError as exc:
        verdict = f"rejected: {exc}"
    if len(rec.order) != len(ref_rec.order):
        verdict = f"rejected: {len(rec.order)} logical visits, reference has {len(ref_rec.order)}"
    row["boundaries"] = boundary_summary(ref_rec.boundaries(), rec.boundaries())
    mask = data.targets != -100
    if verdict is None:
        row["logprob"] = logprob_delta(ref_out.logprob, out.logprob, mask)
        row["per_document_mismatches"] = [
            int((_bits(a[m]) != _bits(b[m])).sum())
            for a, b, m in zip(
                ref_out.logprob.split([len(d) for d in data.docs]),
                out.logprob.split([len(d) for d in data.docs]),
                mask.split([len(d) for d in data.docs]),
                strict=True,
            )
        ]
        row["status"] = "measured"
    else:
        row["status"] = verdict
    return row


# --------------------------------------------------------------------------- cached mode
class CacheFault:
    """``StrictCache`` wrapper: cross-visit KV aliasing or dropped conv-state updates."""

    def __init__(self, inner, *, kv_alias: dict[int, int] | None = None, stale: Iterable[int] = ()):
        self.inner = inner
        self.segments = inner.segments
        self.kv_alias = dict(kv_alias or {})
        self.stale = set(stale)

    def kv_buffers(self, visit: int):
        return self.inner.kv_buffers(self.kv_alias.get(visit, visit))

    def block_table(self, visit: int):
        return self.inner.block_table(self.kv_alias.get(visit, visit))

    def conv_state(self, visit: int, name: str):
        return self.inner.conv_state(visit, name)

    def set_conv_state(self, visit: int, name: str, value: torch.Tensor) -> None:
        if visit not in self.stale:
            self.inner.set_conv_state(visit, name, value)


def run_cached(model, doc: torch.Tensor, prefill: int, *, page_size: int = 128, fault=None):
    """Prefill ``doc[:prefill]`` then decode the rest one token at a time."""
    from rl_engine.models.inkling2.strict import StrictKVPool
    from rl_engine.models.inkling2.strict.cache import PagedSequenceCache

    doc = doc.to(model.device)
    targets = torch.cat((doc[1:], doc.new_full((1,), -100)))
    pool = StrictKVPool(model.config, num_pages=-(-len(doc) // page_size) + 1, page_size=page_size)
    state = model.new_sequence(pool)
    logprobs, recorders = [], []
    start = 0
    while start < len(doc):
        stop = prefill if start == 0 else start + 1
        cache = PagedSequenceCache([state], [stop - start])
        wrapped = cache if fault is None else fault(cache)
        recorder = BoundaryRecorder()
        out = model.forward_cached(
            doc[start:stop], None, wrapped, targets=targets[start:stop], mutation=recorder
        )
        cache.commit()
        logprobs.append(out.logprob)
        recorders.append(recorder)
        start = stop
    pool_bytes = sum(t.numel() * t.element_size() for t in (pool.k, pool.v))
    return torch.cat(logprobs), recorders, pool_bytes


def run_cached_probe(model, probe: ModelProbe, doc: torch.Tensor, prefill: int, reference):
    ref_lp, ref_recs = reference
    target = probe.targets[0]
    if "kv" in probe.fault:
        alias = {target: target - model.config.num_core}

        def fault(cache):
            return CacheFault(cache, kv_alias=alias)

    else:

        def fault(cache):
            return CacheFault(cache, stale={target})

    lp, recs, _ = run_cached(model, doc, prefill, fault=fault)
    row = _row(probe)
    mask = torch.cat((doc.new_ones(len(doc) - 1), doc.new_zeros(1))).bool().to(lp.device)
    row["logprob"] = logprob_delta(ref_lp, lp, mask)
    row["prefill_mismatches"] = int((_bits(ref_lp[:prefill]) != _bits(lp[:prefill])).sum())
    row["decode_mismatches"] = int((_bits(ref_lp[prefill:-1]) != _bits(lp[prefill:-1])).sum())
    first_step = None
    for step, (a, b) in enumerate(zip(ref_recs, recs, strict=True)):
        summary = boundary_summary(a.boundaries(), b.boundaries())
        if summary.get("first_drift") is not None:
            first_step = {"call": step, "kind": "prefill" if step == 0 else "decode", **summary}
            break
    row["boundaries"] = first_step or {"comparable": True, "first_drift": None}
    row["status"] = "measured"
    return row


# --------------------------------------------------------------------------- gradient order
def run_gradient_order_probe(model, probe: ModelProbe, data: ProbeInput) -> dict[str, Any]:
    """INK-46 A7: per-visit wq gradients of one shared core layer, folded in two orders.

    The three logical visits of physical layer 6 each get their own leaf copy
    of ``wq``; autograd then yields one gradient per visit. A shared leaf
    gives autograd's own accumulation. Forward logprobs do not change.
    """
    visits = probe.targets
    lw = model.weights.layers[model.config.core_start]
    leaves = {v: lw.wq.detach().clone().requires_grad_(True) for v in visits}
    shared = lw.wq.detach().clone().requires_grad_(True)
    mask = data.targets != -100

    from rl_engine.models.inkling2.strict.arith import arith_version

    fused = arith_version() != "v1"

    def run(weights: dict[int, torch.Tensor]) -> torch.Tensor:
        def swap(fn, args, kwargs, visit):
            if fused:  # linear.q_group(x, [wq, wr, gate, sink])
                return fn(args[0], [weights[visit], *args[1][1:]], **kwargs)
            return fn(args[0], weights[visit], **kwargs)

        site = "linear.q_group" if fused else "linear.wq"
        mutation = ProbeMutation([SiteFault(site, frozenset(visits), swap)])
        with torch.enable_grad():
            out = model.forward_full(
                data.tokens, data.positions, targets=data.targets, mutation=mutation
            )
            out.logprob[mask].sum().backward()
        return out.logprob.detach()

    # Indexed-accumulation backward ops must not add their own run-to-run noise.
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        lp_split = run(leaves)
        lp_shared = run({v: shared for v in visits})
    finally:
        torch.use_deterministic_algorithms(previous)
    grads = [leaves[v].grad.float() for v in visits]  # type: ignore[union-attr]

    def fold(order, dtype):
        acc = grads[order[0]].to(dtype)
        for i in order[1:]:
            acc = acc + grads[i].to(dtype)
        return acc

    natural = shared.grad
    row = _row(probe)
    row["logprob_split_vs_shared_mismatches"] = int((_bits(lp_split) != _bits(lp_shared)).sum())
    orders = {"0_1_2": (0, 1, 2), "0_2_1": (0, 2, 1), "2_1_0": (2, 1, 0)}
    folds = {k: fold(o, torch.float32) for k, o in orders.items()}
    base = folds["0_1_2"]
    row["fp32_fold_mismatches_vs_0_1_2"] = {
        k: int((_bits(v) != _bits(base)).sum()) for k, v in folds.items()
    }
    row["fp32_fold_max_abs_vs_0_1_2"] = {k: float((v - base).abs().max()) for k, v in folds.items()}
    bf16 = {k: fold(o, torch.bfloat16) for k, o in orders.items()}
    assert natural is not None
    row["autograd_shared_bf16_equals_bf16_fold"] = {
        k: bool(torch.equal(natural.view(torch.int16), v.view(torch.int16)))
        for k, v in bf16.items()
    }
    row["elements"] = int(base.numel())
    row["grad_norms"] = [float(g.norm()) for g in grads]
    row["status"] = "measured"
    return row


# --------------------------------------------------------------------------- metadata
def run_ownership_probe(model, probe: ModelProbe) -> dict[str, Any]:
    experts = tuple(range(model.config.num_experts))
    expected = {"tp": (0,), "ep": experts, "cp": (0,)}
    observed = {"tp": (0,), "ep": experts[1:] + experts[:1], "cp": (0,)}
    row = _row(probe)
    validate_ownership(expected, dict(expected))
    try:
        validate_ownership(expected, observed)
        row["status"] = "accepted (unexpected)"
    except ValueError as exc:
        row["status"] = f"rejected: {exc}"
    return row


# --------------------------------------------------------------------------- recompute order
class RecomputeProbe:
    """INK-23: per-visit activation checkpointing of the real strict model.

    Every ``visit`` call runs under non-reentrant ``torch.utils.checkpoint``
    (what TorchTitan's per-block activation checkpointing does). During
    backward the recomputed visits run on a shadow context (no evidence,
    trace or route side effects) and their outputs are kept so they can be
    compared bitwise with the forward pass.
    """

    def __init__(self) -> None:
        self.phase = "forward"
        self.events: list[tuple[str, int, int | None]] = []
        self.forward_out: dict[int, torch.Tensor] = {}
        self.recomputed_out: dict[int, torch.Tensor] = {}
        self.leaf: torch.Tensor | None = None

    @staticmethod
    def _shadow(ctx):
        shadow = copy.copy(ctx)
        shadow.evidence = _NullEvidence()
        shadow.trace = None
        shadow.recorder = None
        shadow.capture = False
        shadow.routes = []
        shadow.captures = {}
        return shadow

    def __call__(self, site: str, visit: int | None, fn: Callable, *args, **kwargs):
        if site != "visit":
            return fn(*args, **kwargs)
        ctx, v, blocks, partial, messages = args
        if self.leaf is None:
            partial = partial.detach().requires_grad_(True)
            self.leaf = partial

        def body(ctx_, v_, blocks_, partial_, messages_):
            phase = self.phase
            self.events.append((phase, v_.logical, v_.pass_index))
            out = fn(
                self._shadow(ctx_) if phase == "backward" else ctx_,
                v_,
                blocks_,
                partial_,
                messages_,
            )
            keep = self.recomputed_out if phase == "backward" else self.forward_out
            keep[v_.logical] = out[1].detach().clone()
            return out

        return torch.utils.checkpoint.checkpoint(
            body, ctx, v, blocks, partial, messages, use_reentrant=False
        )


class _NullEvidence:
    def record(self, *args, **kwargs) -> None:
        return None


def run_recompute_check(model, data: ProbeInput, *, deterministic: bool = True) -> dict[str, Any]:
    """Per-visit checkpointed backward vs plain backward on the same tokens.

    The gradient is taken w.r.t. the input of visit 0 (weights stay frozen),
    so every visit's backward runs. Two plain backward passes give the
    run-to-run noise floor of the backward itself. ``deterministic`` runs all
    three under ``torch.use_deterministic_algorithms`` (the reference
    attention and conv history backward use indexed accumulation).
    """
    from rl_engine.models.inkling2.sequence_contracts import (
        backward_recompute_order,
        build_recompute_schedule,
    )

    mask = data.targets != -100
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        probe = RecomputeProbe()
        # Early stop is read when checkpoint() runs in forward: disable it there so
        # every recompute runs to completion and its output can be compared.
        with torch.enable_grad(), torch.utils.checkpoint.set_checkpoint_early_stop(False):
            out = model.forward_full(
                data.tokens, data.positions, targets=data.targets, mutation=probe
            )
            probe.phase = "backward"
            out.logprob[mask].sum().backward()
        assert probe.leaf is not None and probe.leaf.grad is not None
        grad_ckpt = probe.leaf.grad.detach().clone()
        plain = [_plain_backward(model, data, mask) for _ in range(2)]
    finally:
        torch.use_deterministic_algorithms(previous)

    schedule = build_recompute_schedule()
    forward = [e for e in probe.events if e[0] == "forward"]
    backward = [e for e in probe.events if e[0] == "backward"]
    expected_fwd = [(e.logical_visit, e.pass_index) for e in schedule]
    expected_bwd = [(e.logical_visit, e.pass_index) for e in backward_recompute_order(schedule)]
    differing = [
        v
        for v in probe.forward_out
        if v not in probe.recomputed_out
        or not torch.equal(_bits(probe.forward_out[v]), _bits(probe.recomputed_out[v]))
    ]
    return {
        "tokens": int(data.tokens.numel()),
        "deterministic_algorithms": deterministic,
        "forward_order_matches_schedule": [(v, p) for _, v, p in forward] == expected_fwd,
        "recompute_order_matches_lifo": [(v, p) for _, v, p in backward] == expected_bwd,
        "recompute_order": [v for _, v, _ in backward],
        "recomputed_visits": len(probe.recomputed_out),
        "recomputed_partial_differs_at": differing,
        "logprob_ckpt_vs_plain_mismatches": int(
            (_bits(out.logprob.detach()) != _bits(plain[0][0])).sum()
        ),
        "input_grad_ckpt_vs_plain_mismatches": int((_bits(grad_ckpt) != _bits(plain[0][1])).sum()),
        "input_grad_plain_vs_plain_mismatches": int(
            (_bits(plain[0][1]) != _bits(plain[1][1])).sum()
        ),
        "input_grad_elements": int(grad_ckpt.numel()),
    }


def _plain_backward(model, data: ProbeInput, mask: torch.Tensor):
    leaf: list[torch.Tensor] = []

    def first_input_leaf(site, visit, fn, *args, **kwargs):
        if site == "visit" and not leaf:
            ctx, v, blocks, partial, messages = args
            leaf.append(partial.detach().requires_grad_(True))
            return fn(ctx, v, blocks, leaf[0], messages, **kwargs)
        return fn(*args, **kwargs)

    with torch.enable_grad():
        out = model.forward_full(
            data.tokens, data.positions, targets=data.targets, mutation=first_input_leaf
        )
        out.logprob[mask].sum().backward()
    assert leaf[0].grad is not None
    return out.logprob.detach(), leaf[0].grad.detach().clone()


__all__ = [
    "BoundaryRecorder",
    "CacheFault",
    "ModelProbe",
    "ProbeInput",
    "ProbeMutation",
    "RecomputeProbe",
    "SiteFault",
    "boundary_summary",
    "logprob_delta",
    "probe_catalog",
    "run_cached",
    "run_cached_probe",
    "run_full",
    "run_full_probe",
    "run_gradient_order_probe",
    "run_ownership_probe",
    "run_recompute_check",
]
