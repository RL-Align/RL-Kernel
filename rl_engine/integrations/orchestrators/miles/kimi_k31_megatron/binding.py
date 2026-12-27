# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Miles Megatron trainer binding (RFC #924 item 39).

The bootstrap ``sitecustomize`` calls :func:`on_import` right after Miles (or Transformer
Engine) executes one of the modules in :data:`TARGETS`. Each hook rebinds module-level
names or a class ``forward``; no Miles source file changes, and Miles keeps the optimizer,
dataflow, reward, weight sync and scheduling. The recipe stays byte-identical between arms:
only ``RL_KERNEL_KIMI_K31_*`` differs.

Three trainer modes (``RL_KERNEL_KIMI_K31_MODE`` / ``..._TRAIN_MODE``):

* ``strict``: the operator groups of ``ARITH`` run on RL-Kernel strict kernels; anything
  they cannot take raises (fail closed);
* ``audit``: Miles' native kernels run; the selected-token logprob is additionally
  recomputed by the strict WS2 operator (no grad) and the drift recorded, never blocking;
* ``passthrough`` (diagnostic): every hook is installed but calls the native function and
  records a ``native`` visit, which proves the seams are reached without changing a bit.

Generic seams (Transformer Engine RMSNorm, Miles ``compute_log_probs``) are shared by every
model in the process; they act only once a Kimi-K3/K3.1 model module has been imported
(:func:`k31_active`), so a non-K3.1 run with the variables set stays native (#980's
zero-regression passthrough).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

from rl_engine.integrations.common import kimi_k31_strict_env as env_contract

from . import strict_full, strict_ops
from .readback import Readback, trainer_unbound

logger = logging.getLogger(__name__)

MILES_OPS = "miles_plugins.models.kimi_k3.ops"
MILES_K3_MODEL = "miles_plugins.models.kimi_k3.model"
MILES_K3_LAYERS = "miles_plugins.models.kimi_k3.layers"
MILES_K3_BRIDGE = "miles_plugins.mbridge.kimi_k3"
MILES_LINEAR_ATTN = "miles_plugins.models.linear_attn"
MILES_K31_MODEL = "miles_plugins.models.kimi_k31.model"
MILES_MATH_UTILS = "miles.backends.training_utils.loss.hub.math_utils"
_LOSS_HUB = "miles.backends.training_utils.loss.hub"
MILES_SC_SELECTED = f"{_LOSS_HUB}.score_centering.selected_log_probs"
MILES_SC_PACKAGE = f"{_LOSS_HUB}.score_centering"
MILES_SC_LOSS = f"{_LOSS_HUB}.score_centering_loss"
MILES_LOGIT_PROCESSORS = f"{_LOSS_HUB}.logit_processors"
MILES_RESPONSE_LAYOUT = f"{_LOSS_HUB}.response_layout"
MILES_FUSED_LOGP = f"{_LOSS_HUB}.fused_log_probs"
MILES_ROW_LOGP = f"{_LOSS_HUB}.row_log_prob"
TE_RMSNORM = "transformer_engine.pytorch.module.rmsnorm"

#: Modules whose import triggers a hook, in the order hooks are documented.
TARGETS = (
    MILES_OPS,
    MILES_K3_MODEL,
    MILES_K3_LAYERS,
    MILES_K3_BRIDGE,
    MILES_LINEAR_ATTN,
    MILES_K31_MODEL,
    MILES_MATH_UTILS,
    MILES_SC_SELECTED,
    MILES_SC_PACKAGE,
    MILES_SC_LOSS,
    MILES_LOGIT_PROCESSORS,
    MILES_RESPONSE_LAYOUT,
    MILES_FUSED_LOGP,
    MILES_ROW_LOGP,
    TE_RMSNORM,
    *strict_full.TARGETS,
)

#: Every Miles trainer function that computes the selected-token logprob, by module.
#: ``bound``: runs the strict WS2 operator (readback entry in parentheses);
#: ``rejected``: no strict contract, raises in strict mode (fail closed).
LOGP_PATHS = {
    MILES_MATH_UTILS: {
        "compute_log_probs": "bound (compute_log_probs): policy_loss, sft_loss, forward-only "
        "log-probs with --log-probs-backend torch",
        "_calculate_log_probs_and_entropy_true_on_policy": "rejected: --true-on-policy-mode",
        "true_on_policy_full_log_probs": "rejected: --true-on-policy-mode diagnostics",
    },
    MILES_SC_SELECTED: {
        "selected_log_probs_and_entropy": "bound (selected_log_probs_and_entropy): "
        "--loss-type score_centering",
    },
    MILES_SC_PACKAGE: {"selected_log_probs_and_entropy": "bound (re-export)"},
    MILES_SC_LOSS: {"selected_log_probs_and_entropy": "bound (score_candidates)"},
    MILES_LOGIT_PROCESSORS: {
        "selected_log_probs_and_entropy": "bound (score_centering forward-only log-probs)",
        "true_on_policy_full_log_probs": "rejected: --true-on-policy-mode diagnostics",
    },
    MILES_FUSED_LOGP: {
        "fused_log_probs_and_entropy": "rejected: --log-probs-backend fused",
        "fused_lm_head_log_probs_and_entropy": "rejected: --log-probs-backend fused_lm_head",
    },
    MILES_ROW_LOGP: {"RowLogProb": "rejected: static-shape padded-row log-probs"},
    MILES_RESPONSE_LAYOUT: {"RowLogProb": "rejected: static-shape padded-row log-probs"},
}

#: The KDA functions of Miles' linear-attention module that the strict arm replaces
#: (checked against the Miles source by ``miles_logp_paths_probe``).
KDA_PATHS = {
    MILES_LINEAR_ATTN: {
        "kda_recurrence": "bound (kda)",
        "causal_short_conv": "bound (kda_conv, ARITH v2+)",
        "rms_norm_gated": "bound (kda_norm, ARITH v2+; v3 tile-tree dW)",
    },
}

#: Importing one of these marks the process as a Kimi-K3/K3.1 trainer.
_K31_MARKERS = (MILES_K3_MODEL, MILES_K31_MODEL, MILES_K3_BRIDGE)

_PATCHED = "_rlk_k31_native"


class _State:
    def __init__(self) -> None:
        self.mode = env_contract.mode()
        self.train_mode = env_contract.train_mode()
        self.backends = env_contract.backend_names()
        self.params = env_contract.ARITH_PARAMS[str(self.backends["arith"])]
        self.k31_active = False
        self.readback = Readback(
            "trainer",
            mode=self.mode if self.train_mode == "strict" else f"{self.mode}/passthrough",
            backends=self.backends,
            out_dir=env_contract.readback_dir(),
            unbound=trainer_unbound(self.backends),
        )
        self.installed: list[str] = []

    def backend(self, op: str) -> str:
        """The backend this process runs for ``op``: ``native`` unless strict and bound."""
        if self.mode != "strict" or self.train_mode != "strict":
            return "native"
        return str(self.backends[op])


@functools.lru_cache(maxsize=1)
def state() -> _State:
    return _State()


def k31_active() -> bool:
    return state().k31_active


def _native_visit(
    op: str, native: Callable[..., Any], *, entry: str | None = None
) -> Callable[..., Any]:
    """Call ``native`` and count a ``native`` visit (passthrough / unbound groups)."""

    @functools.wraps(native)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        out = native(*args, **kwargs)
        if state().k31_active:
            state().readback.visit(op, "native", entry=entry)
        return out

    setattr(wrapped, _PATCHED, native)
    return wrapped


def _gated(op: str, native: Callable[..., Any], strict: Callable[..., Any]) -> Callable[..., Any]:
    """``strict`` once a K3.1 model is active, else ``native`` (generic seams)."""

    @functools.wraps(native)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if state().k31_active:
            return strict(*args, **kwargs)
        return native(*args, **kwargs)

    setattr(wrapped, _PATCHED, native)
    return wrapped


def _rebind(
    module: Any, name: str, make: Callable[[Callable[..., Any]], Callable[..., Any]]
) -> None:
    native = getattr(module, name)
    if hasattr(native, _PATCHED) or getattr(native, "_rlk_strict", None):
        return
    replacement = make(native)
    if not hasattr(replacement, _PATCHED):
        try:
            setattr(replacement, _PATCHED, native)
        except AttributeError:  # pragma: no cover - builtins
            pass
    setattr(module, name, replacement)
    state().installed.append(f"{module.__name__}.{name}")


def _op_factory(op: str, factory: Callable[..., Callable[..., Any]], **kwargs: Any):
    st = state()
    backend = st.backend(op)
    if backend == "native":
        return lambda native: _native_visit(op, native)
    strict = factory(backend, st.readback, **kwargs)
    return lambda native: strict


def _gated_op_factory(op: str, factory: Callable[..., Callable[..., Any]], **kwargs: Any):
    """:func:`_op_factory` for a generic seam: strict (or a native visit) for K3.1 models only."""
    st = state()
    backend = st.backend(op)
    if backend == "native":
        return lambda native: _native_visit(op, native)
    strict = factory(backend, st.readback, **kwargs)
    return lambda native: _gated(op, native, strict)


# ------------------------------------------------------------------------- hooks
def _hook_ops(module: Any) -> None:
    _rebind(module, "situ_and_mul", _op_factory("situ_glu", strict_ops.make_situ_and_mul))
    _rebind(
        module, "attn_res_aggregate", _op_factory("attn_res", strict_ops.make_attn_res_aggregate)
    )
    _patch_rmsnorm_class(module.KimiRMSNorm, te=False)


def _hook_k3_model(module: Any) -> None:
    # configure_kimi_k3 reads the module global when it sets config.gated_activation_func
    _rebind(module, "situ_and_mul", _op_factory("situ_glu", strict_ops.make_situ_and_mul))


def _hook_k3_layers(module: Any) -> None:
    _rebind(
        module, "attn_res_aggregate", _op_factory("attn_res", strict_ops.make_attn_res_aggregate)
    )


def _hook_linear_attn(module: Any) -> None:
    _rebind(module, "kda_recurrence", _op_factory("kda", strict_ops.make_kda_recurrence))
    # The short conv and the gated output norm are shared with Miles' GDN layers: they act
    # only once a Kimi-K3/K3.1 model module is loaded (generic-seam rule), like TE RMSNorm.
    st = state()
    for name, op, factory, kwargs in (
        ("causal_short_conv", "kda_conv", strict_ops.make_causal_short_conv, {}),
        (
            "rms_norm_gated",
            "kda_norm",
            strict_ops.make_rms_norm_gated,
            {"dw_tile_rows": int(st.params["kda_norm_dw_tile_rows"])},
        ),
    ):
        if hasattr(module, name):  # rms_norm_gated is absent when fla is not installed
            _rebind(module, name, _gated_op_factory(op, factory, **kwargs))


def _hook_k31_model(module: Any) -> None:
    st = state()
    backend = st.backend("dsa_topk")

    def make(
        native_get: Callable[[str], Callable[..., Any]]
    ) -> Callable[[str], Callable[..., Any]]:
        def get_dsa_topk_fn(topk_backend: str) -> Callable[..., Any]:
            if backend == "native":
                return _native_visit("dsa_topk", native_get(topk_backend))
            # the recipe's --miles-dsa-topk-backend is overridden by the strict contract
            return strict_ops.make_dsa_topk_fn(backend, st.readback)

        return get_dsa_topk_fn

    _rebind(module, "get_dsa_topk_fn", make)
    strict_full.hook_k31_model(module)


def _hook_math_utils(module: Any) -> None:
    st = state()
    backend = st.backend("logp")
    tiles = int(st.params["logp_num_vocab_tiles"])

    def make(native: Callable[..., Any]) -> Callable[..., Any]:
        if backend != "native":
            return _gated(
                "logp",
                native,
                strict_ops.make_compute_log_probs(backend, st.readback, num_vocab_tiles=tiles),
            )
        if st.mode == "audit":
            return _gated("logp", native, _make_logp_audit(native, st, tiles))
        return _native_visit("logp", native, entry=strict_ops.LOGP_ENTRY_POLICY)

    _rebind(module, "compute_log_probs", make)
    for name in (
        "_calculate_log_probs_and_entropy_true_on_policy",
        "true_on_policy_full_log_probs",
    ):
        _reject_logp_path(module, name)


def _reject_logp_path(module: Any, name: str) -> None:
    """Strict: ``module.name`` computes a logprob outside the strict operator, so it raises.

    Passthrough / audit: it stays native and counts a ``native`` visit under its own entry,
    which shows the path was reached.
    """
    if not hasattr(module, name):
        return
    st = state()
    entry = f"{module.__name__.rsplit('.', 1)[-1]}.{name}"
    if st.backend("logp") == "native":
        if isinstance(getattr(module, name), type):
            return
        _rebind(module, name, lambda native: _native_visit("logp", native, entry=entry))
        return
    rejected = strict_ops.make_unbound_logp_path(entry, st.readback)
    if isinstance(getattr(module, name), type):
        native_cls = getattr(module, name)

        class _Rejected:
            """Fail-closed stand-in for an autograd Function with no strict contract."""

            @staticmethod
            def apply(*args: Any, **kwargs: Any) -> Any:
                if state().k31_active:
                    return rejected(*args, **kwargs)
                return native_cls.apply(*args, **kwargs)

        _Rejected.__name__ = _Rejected.__qualname__ = name
        _rebind(module, name, lambda native: _Rejected)
        return
    _rebind(module, name, lambda native: _gated("logp", native, rejected))


def _hook_selected_log_probs(module: Any) -> None:
    """Score centering: ``selected_log_probs_and_entropy`` wherever Miles binds the name."""
    st = state()
    backend = st.backend("logp")
    tiles = int(st.params["logp_num_vocab_tiles"])
    entry = strict_ops.LOGP_ENTRY_SCORE_CENTERING

    def make(native: Callable[..., Any]) -> Callable[..., Any]:
        if backend != "native":
            strict = strict_ops.make_selected_log_probs_and_entropy(
                backend, st.readback, num_vocab_tiles=tiles
            )
            return _gated("logp", native, strict)
        if st.mode == "audit":
            return _gated("logp", native, _make_selected_logp_audit(native, st, tiles))
        return _native_visit("logp", native, entry=entry)

    if hasattr(module, "selected_log_probs_and_entropy"):
        _rebind(module, "selected_log_probs_and_entropy", make)
    _reject_logp_path(module, "true_on_policy_full_log_probs")


def _hook_unbound_logp(module: Any) -> None:
    for name in LOGP_PATHS.get(module.__name__, {}):
        _reject_logp_path(module, name)


def _hook_te_rmsnorm(module: Any) -> None:
    _patch_rmsnorm_class(module.RMSNorm, te=True)


def _patch_rmsnorm_class(cls: Any, *, te: bool) -> None:
    native = cls.forward
    if hasattr(native, _PATCHED):
        return
    st = state()
    backend = st.backend("rmsnorm")
    if backend == "native":
        wrapped = _native_visit("rmsnorm", native)
    else:
        strict = strict_ops.make_rms_norm_forward(backend, st.readback, te=te)
        wrapped = _gated("rmsnorm", native, strict) if te else strict
        setattr(wrapped, _PATCHED, native)
    cls.forward = wrapped
    st.installed.append(f"{cls.__module__}.{cls.__qualname__}.forward")


def _make_logp_audit(native: Callable[..., Any], st: _State, tiles: int) -> Callable[..., Any]:
    """Audit: native result returned; strict WS2 recompute recorded next to it."""
    import torch

    strict = strict_ops.make_compute_log_probs("cuda", st.readback, num_vocab_tiles=tiles)

    def audited(logits, tokens, process_group, **kwargs):
        logits_copy = logits.detach().clone()
        out = native(logits, tokens, process_group, **kwargs)
        try:
            with torch.no_grad():
                independent = strict(logits_copy, tokens, process_group, **kwargs)
            same = independent.float() == out.detach().float()
            diff = (independent.float() - out.detach().float()).abs()
            st.readback.audit(
                "logp",
                tokens=int(diff.numel()),
                mismatched=int((~same).sum()),
                max_abs=float(diff.max()) if diff.numel() else 0.0,
            )
        except strict_ops.StrictBindingError as exc:
            st.readback.audit("logp", unavailable=str(exc))
        return out

    return audited


def _make_selected_logp_audit(
    native: Callable[..., Any], st: _State, tiles: int
) -> Callable[..., Any]:
    """Audit for score centering: native result returned, strict recompute recorded."""
    import torch

    strict = strict_ops.make_selected_log_probs_and_entropy(
        "cuda", st.readback, num_vocab_tiles=tiles
    )

    def audited(logits, token_ids, **kwargs):
        logits_copy = logits.detach().clone()
        out = native(logits, token_ids, **kwargs)
        try:
            with torch.no_grad():
                independent = strict(logits_copy, token_ids, **kwargs)[0]
            valid = token_ids >= 0
            ours, theirs = independent.float()[valid], out[0].detach().float()[valid]
            diff = (ours - theirs).abs()
            st.readback.audit(
                "logp",
                tokens=int(diff.numel()),
                mismatched=int((ours != theirs).sum()),
                max_abs=float(diff.max()) if diff.numel() else 0.0,
            )
        except strict_ops.StrictBindingError as exc:
            st.readback.audit("logp", unavailable=str(exc))
        return out

    return audited


HOOKS: dict[str, Callable[[Any], None]] = {
    MILES_OPS: _hook_ops,
    MILES_K3_MODEL: _hook_k3_model,
    MILES_K3_LAYERS: _hook_k3_layers,
    MILES_K3_BRIDGE: _hook_k3_model,
    MILES_LINEAR_ATTN: _hook_linear_attn,
    MILES_K31_MODEL: _hook_k31_model,
    MILES_MATH_UTILS: _hook_math_utils,
    MILES_SC_SELECTED: _hook_selected_log_probs,
    MILES_SC_PACKAGE: _hook_selected_log_probs,
    MILES_SC_LOSS: _hook_selected_log_probs,
    MILES_LOGIT_PROCESSORS: _hook_selected_log_probs,
    MILES_RESPONSE_LAYOUT: _hook_unbound_logp,
    MILES_FUSED_LOGP: _hook_unbound_logp,
    MILES_ROW_LOGP: _hook_unbound_logp,
    TE_RMSNORM: _hook_te_rmsnorm,
    **strict_full.HOOKS,
}


def on_import(name: str, module: Any) -> None:
    """Run the hook of ``name`` on the freshly executed ``module`` (idempotent)."""
    hook = HOOKS.get(name)
    if hook is None:
        return
    st = state()
    if name in _K31_MARKERS and not st.k31_active:
        st.k31_active = True
        logger.info(
            "RL-Kernel Kimi-K3.1 trainer binding active: mode=%s train_mode=%s backends=%s",
            st.mode,
            st.train_mode,
            st.backends,
        )
    hook(module)


def install_into_loaded_modules() -> None:
    """Apply hooks to target modules imported before the bootstrap (tests, notebooks)."""
    import sys

    for name in TARGETS:
        if name in sys.modules:
            on_import(name, sys.modules[name])


__all__ = [
    "KDA_PATHS",
    "HOOKS",
    "LOGP_PATHS",
    "TARGETS",
    "install_into_loaded_modules",
    "k31_active",
    "on_import",
    "state",
]
