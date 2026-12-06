# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SGLang ``EntryClass`` override for ``KimiK31ForConditionalGeneration``.

SGLang's registry keys model classes by ``__name__``, so the subclass keeps the
architecture name the checkpoint declares and replaces the native class when this
package is loaded through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.

``passthrough``: the native SGLang model, unchanged (the package loads with
Miles' flags and is bitwise neutral).

``strict``: SGLang still builds, loads and updates its own parameters and owns
scheduling, paging, the KDA convolution, the state-slot allocator and sampling;
the seams of ``seams.py`` run the RL-Kernel operators on SGLang's tensors.

``noop_control``: the same seams are installed but keep calling SGLang's ops while
reporting strict dispatch and the strict implementation IDs: a counterfeit binding
whose ledger passes but whose outputs are native. The offline recompute must reject
it (its readback ``plugin.mode`` still says ``noop_control``).
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import torch
from sglang.srt.models.kimi_k3 import KimiK31ForConditionalGeneration as _NativeKimiK31

from rl_engine.integrations.common import kimi_k31_strict_env as env

logger = logging.getLogger(__name__)

# profile each seam dispatches to, per RL_KERNEL_KIMI_K31_IMPL
IMPL_IDS: dict[str, dict[str, str]] = {
    "kda": {"cuda": "kda-recurrent-cuda-v1", "triton": "kda-recurrent-triton-v1"},
    "situ_glu": {"cuda": "situ-glu-cuda-v1", "triton": "situ-glu-triton-v1"},
    # the router has one implementation (CUDA); both families use it
    "router_top16": {
        "cuda": "k31-router-sigmoid-top16-v1+k31-gate-gemm-fp32-v1",
        "triton": "k31-router-sigmoid-top16-v1+k31-gate-gemm-fp32-v1",
    },
}
# rl_engine._C symbols each seam needs in strict mode with impl=cuda (no JIT fallback)
REQUIRED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "kda": ("kda_recurrent_fwd",),
    "situ_glu": ("situ_glu_fwd",),
    "router_top16": ("k31_gate_gemm", "k31_router_topk"),
}


def check_extension(seams: tuple[str, ...], impl: str) -> dict[str, Any]:
    """Fail closed unless ``rl_engine._C`` exports every symbol the bound seams use."""
    from . import provenance

    ext = provenance.extension()
    if not ext.get("loaded"):
        raise RuntimeError(f"strict Kimi-K3.1 needs rl_engine._C: {ext.get('error')}")
    from rl_engine import _C

    missing = []
    for seam in seams:
        if seam == "router_top16" or impl == "cuda":
            missing += [s for s in REQUIRED_SYMBOLS[seam] if not hasattr(_C, s)]
    if missing:
        raise RuntimeError(f"rl_engine._C ({ext['path']}) lacks {missing}; rebuild it")
    return ext


class KimiK31ForConditionalGeneration(_NativeKimiK31):
    """Native SGLang model in ``passthrough``; RL-Kernel seams in ``strict`` / ``noop_control``."""

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        super().__init__(config, quant_config=quant_config, prefix=prefix, **kwargs)
        self.rlk_mode = env.sglang_mode()
        self.rlk_ctx = None
        self.rlk_kda_backends = 0
        logger.info("RL-Kernel Kimi-K3.1 SGLang model package active, mode=%s", self.rlk_mode)
        if self.rlk_mode == "passthrough":
            return
        from .dispatch import DispatchLedger, SeamCapture
        from .seams import SEAMS, SeamContext

        impl = env.impl()
        self.rlk_seams = env.selected_seams(SEAMS)
        self.rlk_extension = check_extension(self.rlk_seams, impl)
        # the strict ops must not be JIT-built from this tree's sources behind our back
        os.environ.setdefault("RL_KERNEL_REQUIRE_EXT", "1")
        device = torch.device("cuda", torch.cuda.current_device())
        ledger = DispatchLedger(self.rlk_seams, device)
        for seam in self.rlk_seams:
            # noop_control claims the strict IDs too (see SeamContext.path)
            ledger.impl_ids[seam] = IMPL_IDS[seam][impl]
        capture = SeamCapture(os.environ.get(env.SGLANG_CAPTURE_DIR), env.capture_limit())
        self.rlk_ctx = SeamContext(self.rlk_mode, impl, ledger, capture)
        self._rlk_readback_dir = os.environ.get(env.READBACK_DIR)
        if self._rlk_readback_dir:
            os.makedirs(self._rlk_readback_dir, exist_ok=True)
        logger.info(
            "strict Kimi-K3.1: seams=%s impl=%s extension=%s",
            ",".join(self.rlk_seams),
            impl,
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
        from .seams import disable_kda_fast_paths, install_mlp_seams

        ctx = self.rlk_ctx
        assert ctx is not None
        install_mlp_seams(self, ctx, self.rlk_seams)
        kda_layers = disable_kda_fast_paths(self)
        if "kda" in self.rlk_seams:
            ctx.ledger.installed["kda"] = kda_layers
            ctx.ledger.per_forward["kda"] = kda_layers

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
        ctx.begin_forward(forward_batch)
        ctx.ledger.bump_forward()
        try:
            return super().forward(input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            ctx.forward_batch = None
            if self._rlk_readback_dir and not torch.cuda.is_current_stream_capturing():
                self._rlk_readback(forward_batch)

    def _rlk_readback(self, forward_batch) -> None:
        """One JSON line per eager forward: provenance, cumulative ledger, verdict."""
        from . import provenance
        from .dispatch import ledger_verdict
        from .seams import PENDING_SEAMS, SEAMS

        ctx = self.rlk_ctx
        assert ctx is not None and self._rlk_readback_dir
        snap = ctx.ledger.snapshot()
        line = {
            "t": time.time(),
            "side": "sglang",
            "forward_mode": forward_batch.forward_mode.name,
            "tokens": int(forward_batch.input_ids.shape[0]),
            "weight_version": ctx.weight_version,
            "impl": ctx.impl,
            "bound_seams": list(self.rlk_seams),
            "unbound_seams": [s for s in SEAMS if s not in self.rlk_seams],
            "pending_seams": sorted(PENDING_SEAMS),
            "kda_backends": self.rlk_kda_backends,
            "ledger": snap,
            "ledger_verdict": ledger_verdict(snap, ctx.mode),
            **provenance.rank_record(self, _NativeKimiK31, ctx.mode),
        }
        device = torch.cuda.current_device()
        path = os.path.join(self._rlk_readback_dir, f"sglang-gpu{device}-{os.getpid()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")


EntryClass = [KimiK31ForConditionalGeneration]
