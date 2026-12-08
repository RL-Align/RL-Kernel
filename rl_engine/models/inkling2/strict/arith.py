# SPDX-License-Identifier: Apache-2.0
"""Strict arithmetic version: one switch for the trainer and the rollout engine.

``RL_KERNEL_INKLING2_ARITH`` selects the whole arithmetic contract at once, so a
trainer and an engine that read the same environment can never mix contracts:

* ``v1``: GEMM ``det`` (FP32-FFMA ``det_gemm`` tile), attention and
  MoE ``reference`` (PyTorch), eager short convolution and LM-head logprob.
  This is the contract the Miles and SGLang bindings validated first.
* ``v3``: v2 plus ink56-ops-kernels' fused normalization (every RMSNorm is the
  fixed pair tree, fused into the multi-query AttnRes read or into the
  tensor-core message gate) and WS1's fused tensor-core LM-head logprob.
* ``v2`` (default since the 8-GPU v2 gates passed): GEMM ``tc``
  (ink56-moe-kernels' row-independent BF16 tensor-core
  ``fast_gemm_fp32``), attention ``triton`` (ink56-attention-kernel), MoE
  ``triton`` (ink56-moe-kernels + the INK-28 FP32 slot-order merge), WS1's
  packed short convolution, Triton embedding and fused softcap logprob.

The table and the override rule are the env contract of
``rl_engine.integrations.common.inkling2_strict_env`` (ink56-miles-binding);
when that module is importable it is the single source, otherwise the same
table below applies. ``RL_KERNEL_INKLING2_GEMM_BACKEND`` / ``..._ATTENTION_BACKEND``
/ ``..._MOE_BACKEND`` override one piece for diagnostics only: an override is
recorded as a fallback on every visit, so such a run is never ``fallback_free``.
"""

from __future__ import annotations

import os

PREFIX = "RL_KERNEL_INKLING2_"
ARITH_ENV = PREFIX + "ARITH"
GEMM_BACKEND_ENV = PREFIX + "GEMM_BACKEND"
ATTENTION_BACKEND_ENV = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND_ENV = PREFIX + "MOE_BACKEND"
DEFAULT_ARITH = "v2"  # the env contract's default (inkling2_strict_env.DEFAULT_ARITH)
ARITH_BACKENDS: dict[str, dict[str, str]] = {
    "v1": {"gemm": "det", "attention": "reference", "moe": "reference"},
    "v2": {"gemm": "tc", "attention": "triton", "moe": "triton"},
    # v3 = v2's backends + fused tree-RMSNorm AttnRes / message gate and the tc LM head.
    "v3": {"gemm": "tc", "attention": "triton", "moe": "triton"},
}
_OVERRIDES = {"gemm": GEMM_BACKEND_ENV, "attention": ATTENTION_BACKEND_ENV, "moe": MOE_BACKEND_ENV}


_CONTRACT: list = []  # [backend_names of the env contract, or None], resolved once


def _contract():
    if not _CONTRACT:
        try:
            from rl_engine.integrations.common import inkling2_strict_env
        except ImportError:
            _CONTRACT.append(None)
        else:
            _CONTRACT.append(getattr(inkling2_strict_env, "backend_names", None))
    return _CONTRACT[0]


def backend_names(env=None) -> dict:
    """``{"arith", "gemm", "attention", "moe", "overrides"}`` for this process."""
    contract = _contract()
    if contract is not None:
        return contract(env)
    env = os.environ if env is None else env
    version = env.get(ARITH_ENV) or DEFAULT_ARITH
    if version not in ARITH_BACKENDS:
        raise ValueError(f"{ARITH_ENV}={version!r}; expected one of {tuple(ARITH_BACKENDS)}")
    names = dict(ARITH_BACKENDS[version])
    overrides = []
    for op, var in _OVERRIDES.items():
        value = env.get(var)
        if value and value != names[op]:
            names[op] = value
            overrides.append(f"{op}={value}")
    return {"arith": version, **names, "overrides": overrides}


def arith_version() -> str:
    """The selected arithmetic version; an unknown value raises (no fallback)."""
    return backend_names()["arith"]


def is_v2() -> bool:
    """True for the tensor-core contracts (v2 and v3)."""
    return arith_version() in ("v2", "v3")
