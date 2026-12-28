# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SGLang ``EntryClass`` override for ``KimiK31ForConditionalGeneration``.

SGLang's registry keys model classes by ``__name__``, so the subclass keeps the
architecture name the checkpoint declares and replaces the native class when this
package is loaded through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.

``passthrough``: the native SGLang model, unchanged (the package loads with
Miles' flags and is bitwise neutral).

``strict``: SGLang still builds, loads and updates its own parameters and owns
scheduling, paging, the KDA state and conv-state pools, the state-slot allocator and
token sampling; the seams of ``seams.py``, ``contract_seams.py`` and
``kda_contract_seams.py`` run the RL-Kernel operators on SGLang's tensors.

``noop_control``: the same seams are installed but keep calling SGLang's ops while
reporting strict dispatch and the strict implementation IDs: a counterfeit binding
whose ledger passes but whose outputs are native. The offline recompute must reject
it (its readback ``plugin.mode`` still says ``noop_control``).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import torch
from sglang.srt.models.kimi_k3 import KimiK31ForConditionalGeneration as _NativeKimiK31

from rl_engine.integrations.common import kimi_k31_strict_env as contract

from . import rollout_env

logger = logging.getLogger(__name__)

ROUTER_PROFILE = "k31-router-sigmoid-top16-v1+k31-gate-gemm-fp32-v1"


def impl_id(seam: str, backend: str, arith: str) -> str:
    """Numeric profile a seam dispatches to (the contract's ``profile_id`` for its groups,
    the lookup the trainer records too)."""
    if seam == "router_top16":
        return ROUTER_PROFILE
    profile = contract.profile_id(seam, backend, arith)
    if profile is None:
        raise RuntimeError(f"no profile for {seam}={backend} under ARITH {arith}")
    return profile


# rl_engine._C symbols each seam needs on its CUDA backend (no JIT fallback)
REQUIRED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "kda": ("kda_recurrent_fwd",),
    "situ_glu": ("situ_glu_fwd",),
    "router_top16": ("k31_gate_gemm", "k31_router_topk"),
    "attn_res": ("attn_res_fwd",),
    "rmsnorm": ("rmsnorm_forward",),
    "dsa_topk": ("stable_topk_per_row_out",),
    "logp": ("deterministic_logp_tile_stats",),
    "kda_conv": ("k31_kda_short_conv_fwd", "k31_kda_short_conv_decode"),
    "kda_norm": ("rmsnorm_gated_forward",),
    "gemm": ("det_gemm_fwd_rhs_transposed", "k31_fixed_tree", "k31_lora_add_rows"),
    "tp_reduce": ("k31_fixed_tree",),
    "mla": (
        "det_gemm_fwd_rhs_transposed",
        "k31_indexer_scores",
        "k31_sparse_attn_tree_fwd",
        "stable_topk_per_row_out",
        "rmsnorm_forward",
    ),
    "moe": (
        "det_gemm_fwd_rhs_transposed",
        "k31_mxfp4_dequant_indexed",
        "k31_lora_add_rows",
        "k31_combine_slots",
        "k31_expert_plan",
        "k31_gather_rows",
        "k31_scatter_rows",
        "situ_glu_fwd",
        "rmsnorm_forward",
    ),
    "lm_head": ("det_gemm_fwd_rhs_transposed",),
}
#: backends that run an ``rl_engine._C`` kernel (``golden`` / ``reference`` are PyTorch)
EXTENSION_BACKENDS = ("cuda", "canonical")


def check_extension(seams: dict[str, str]) -> dict[str, Any]:
    """Fail closed unless ``rl_engine._C`` exports every symbol the bound seams use."""
    from . import provenance

    ext = provenance.extension()
    if not ext.get("loaded"):
        raise RuntimeError(f"strict Kimi-K3.1 needs rl_engine._C: {ext.get('error')}")
    from rl_engine import _C

    unused = {"det_gemm_fwd_rhs_transposed"} if contract.gemm_impl() == "quack" else set()
    missing = []
    for seam, backend in seams.items():
        if backend in EXTENSION_BACKENDS:
            needed = set(REQUIRED_SYMBOLS[seam]) - unused
            missing += sorted(s for s in needed if not hasattr(_C, s))
    if missing:
        raise RuntimeError(f"rl_engine._C ({ext['path']}) lacks {missing}; rebuild it")
    return ext


class KimiK31ForConditionalGeneration(_NativeKimiK31):
    """Native SGLang model in ``passthrough``; RL-Kernel seams in ``strict`` / ``noop_control``."""

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        super().__init__(config, quant_config=quant_config, prefix=prefix, **kwargs)
        self.rlk_mode = rollout_env.sglang_mode()
        self.rlk_ctx = None
        self.rlk_kda_backends = 0
        logger.info("RL-Kernel Kimi-K3.1 SGLang model package active, mode=%s", self.rlk_mode)
        if self.rlk_mode == "passthrough":
            return
        from .dispatch import DispatchLedger, SeamCapture, register_buffers
        from .seams import SeamContext

        # one backend per operator group from the shared contract (ARITH + overrides)
        self.rlk_backends = contract.backend_names()
        backends = rollout_env.bound_seams(self.rlk_backends)
        self.rlk_seams = tuple(backends)
        self.rlk_extension = check_extension(backends)
        # the strict ops must not be JIT-built from this tree's sources behind our back
        os.environ.setdefault("RL_KERNEL_REQUIRE_EXT", "1")
        device = torch.device("cuda", torch.cuda.current_device())
        ledger = DispatchLedger(self.rlk_seams, device)
        # survives a weights release without host copy (see dispatch.py)
        register_buffers(self, ledger)
        for seam, backend in backends.items():
            # noop_control claims the strict IDs too (see SeamContext.path)
            ledger.impl_ids[seam] = impl_id(seam, backend, str(self.rlk_backends["arith"]))
        capture = SeamCapture(
            os.environ.get(rollout_env.SGLANG_CAPTURE_DIR), rollout_env.capture_limit()
        )
        self.rlk_ctx = SeamContext(self.rlk_mode, backends, ledger, capture)
        from . import contract_seams, kda_contract_seams

        # AttnRes / DSA top-k / logp / KDA conv hook SGLang classes; they act for this
        # model only
        kda_contract_seams.check_backends(backends)
        contract_seams.install_class_hooks()
        kda_contract_seams.install_class_hooks()
        contract_seams.activate(self.rlk_ctx)
        from . import full_seams

        # ARITH v4 groups: class hooks and the raw-MXFP4 keep must precede weight loading
        full_seams.install_class_hooks(self.rlk_ctx, self.rlk_seams)
        if "dsa_topk" in backends:
            # before the attention backend is built (it reads the switch at init)
            contract_seams.unfuse_dsa_topk()
        self._rlk_readback_dir = contract.readback_dir()
        if self._rlk_readback_dir:
            os.makedirs(self._rlk_readback_dir, exist_ok=True)
        logger.info(
            "strict Kimi-K3.1: seams=%s arith=%s extension=%s",
            json.dumps(backends),
            self.rlk_backends["arith"],
            json.dumps(self.rlk_extension),
        )

    # ------------------------------------------------------------------ weights
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if self.rlk_ctx is not None:
            # online updates land here too: captures after it carry the new version
            self.rlk_ctx.weight_version += 1
            self._rlk_install()
        return loaded

    def post_load_weights(self):
        super().post_load_weights()  # re-merges the fused MoE front; undo that below
        if self.rlk_ctx is not None:
            self._rlk_install()

    def _rlk_install(self) -> None:
        from . import contract_seams, kda_contract_seams
        from .seams import disable_kda_fast_paths, install_mlp_seams

        ctx = self.rlk_ctx
        assert ctx is not None
        install_mlp_seams(self, ctx, self.rlk_seams)
        kda_layers = disable_kda_fast_paths(self)
        if "kda" in self.rlk_seams:
            ctx.ledger.installed["kda"] = kda_layers
            ctx.ledger.per_forward["kda"] = kda_layers
        if "kda_conv" in self.rlk_seams:
            # one packed q/k/v conv per KDA layer (prefill or decode)
            ctx.ledger.installed["kda_conv"] = kda_layers
            ctx.ledger.per_forward["kda_conv"] = kda_layers
        if "kda_norm" in self.rlk_seams:
            norms = kda_contract_seams.install_kda_norm_seams(self, ctx)
            if norms != kda_layers:
                raise RuntimeError(
                    f"strict Kimi-K3.1: {norms} KDA o_norm modules, {kda_layers} layers"
                )
            ctx.ledger.installed["kda_norm"] = norms
            ctx.ledger.per_forward["kda_norm"] = norms
        contract_seams.disable_fused_norm_paths(self)
        from . import full_seams

        full_seams.install_model_seams(self, ctx, self.rlk_seams)
        if "rmsnorm" in self.rlk_seams:
            # every bound norm runs once per forward
            norms = contract_seams.install_rmsnorm_seams(self, ctx)
            ctx.ledger.installed["rmsnorm"] = norms
            ctx.ledger.per_forward["rmsnorm"] = norms
        if "attn_res" in self.rlk_seams:
            # two bank reads per layer plus the stack's output read, minus layer 0's
            # attention read (nothing banked yet: its output norm alone)
            stack = self.language_model.model
            layers = int(stack.end_layer - stack.start_layer)
            ctx.ledger.installed["attn_res"] = layers
            ctx.ledger.per_forward["attn_res"] = 2 * layers

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        ctx = self.rlk_ctx
        if ctx is None:
            return super().forward(input_ids, positions, forward_batch, *args, **kwargs)
        if "kda" in self.rlk_seams and not self.rlk_kda_backends:
            from .seams import install_kda_seam

            self.rlk_kda_backends = install_kda_seam(ctx)
            if not self.rlk_kda_backends:
                raise RuntimeError("strict Kimi-K3.1: no KDA attention backend found to bind")
            logger.info("strict Kimi-K3.1: KDA dispatcher bound on %d backend(s)",
                        self.rlk_kda_backends)  # fmt: skip
        name = getattr(forward_batch.forward_mode, "name", "")
        if "VERIFY" in name or "DRAFT" in name:
            raise RuntimeError(f"strict Kimi-K3.1 serves no speculative decoding ({name})")
        from .decode_graph import GRAPH

        GRAPH.begin_forward()
        if not GRAPH.active:
            GRAPH.check()  # flags of the decode steps replayed since
        ctx.begin_forward(forward_batch)
        # the seams' bumps are tallied on the host and added once at the end (and the
        # add is captured with a CUDA graph)
        ctx.ledger.begin_forward()
        ctx.ledger.bump_forward()
        try:
            out = super().forward(input_ids, positions, forward_batch, *args, **kwargs)
            if GRAPH.active:
                GRAPH.publish_flags()
            return out
        finally:
            ctx.ledger.end_forward()
            ctx.forward_batch = None
            if self._rlk_readback_dir and not torch.cuda.is_current_stream_capturing():
                self._rlk_readback(forward_batch)

    def _rlk_readback(self, forward_batch) -> None:
        """One JSON line per eager forward in the shared trainer / rollout schema.

        ``ops`` / ``complete`` / ``fallback_free`` follow item 39's readback (one
        comparator reads both sides); the SGLang ledger, its verdict and the
        provenance ride along in the same line.
        """
        from . import full_seams, provenance
        from .decode_graph import GRAPH
        from .dispatch import ledger_verdict
        from .readback import contract_record
        from .seams import PENDING_GROUP, PENDING_SEAMS, SEAMS

        ctx = self.rlk_ctx
        assert ctx is not None and self._rlk_readback_dir
        snap = ctx.ledger.snapshot()
        GRAPH.check(sync=True)
        # eager forwards count on the host, replayed decode steps on the device
        layout = dict(full_seams.LAYOUT)
        for name, n in GRAPH.layout().items():
            layout[name] += n
        header = provenance.rank_record(self, _NativeKimiK31, ctx.mode)
        tp = header.get("tp") or {}
        rank = int(tp.get("rank", 0)) if "rank" in tp else 0
        line = {
            **contract_record(snap, self.rlk_backends, ctx.mode, rank),
            "forward_mode": forward_batch.forward_mode.name,
            "tokens": int(forward_batch.input_ids.shape[0]),
            "weight_version": ctx.weight_version,
            "v4_layout": layout,
            "decode_graph": {
                "batch_sizes": sorted(GRAPH.sites),
                "replays": GRAPH.replays,
                "width": GRAPH.width,
            },
            "gemm_kernel": full_seams.sm.gemm_kernel(),
            "seam_backends": dict(ctx.impls),
            "bound_seams": list(self.rlk_seams),
            "unbound_seams": [s for s in SEAMS if s not in self.rlk_seams],
            "pending_seams": sorted(
                s for s in PENDING_SEAMS if PENDING_GROUP[s] not in self.rlk_seams
            ),
            "kda_backends": self.rlk_kda_backends,
            "ledger": snap,
            "ledger_verdict": ledger_verdict(snap, ctx.mode),
            **header,
        }
        name = f"rollout-r{rank}-p{os.getpid()}.jsonl"
        with open(os.path.join(self._rlk_readback_dir, name), "a") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")


EntryClass = [KimiK31ForConditionalGeneration]
