# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Server, admission and per-forward guards of strict serving (plan 6.1 "Guards").

New for Muse; the refusals generalize the asserts spread over [I] ae646522b
``inkling2_strict/{model,logprob}.py`` (text only, temperature 1, TP1 head). Server args are
read RESOLVED (SGLang rewrites ``page_size`` for some backends, [SM]
``arg_groups/overrides.py:1520-1578``), then mapped onto L1's
``serving.check_strict_serving`` so the engine-neutral rule list stays in one place.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rl_engine.backends.extension import sm100_build
from rl_engine.models.muse_glimmer.serving import (
    StrictServingConfig,
    StrictServingError,
    check_strict_serving,
)

CHUNK = 512


def _get(args: Any, name: str) -> Any:
    if not hasattr(args, name):
        raise StrictServingError(f"server args have no {name!r} (SGLang API drift)")
    return getattr(args, name)


def check_server_args(args: Any, *, variant: str, lora: bool | None = None, graph_mode: str = "eager") -> None:
    """Raise :class:`StrictServingError` naming every non-strict resolved setting.

    ``graph_mode`` (``graphs.graph_mode()``): ``eager`` needs both CUDA-graph phases disabled;
    ``decode`` (plan item 25) needs the prefill graph disabled and the decode graph enabled."""
    problems: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    tp = _get(args, "tp_size")
    need(tp == 1, f"tp_size={tp}: TP>1 not yet qualified (milestone TP-F)")
    for name in ("pp_size", "dp_size", "attn_cp_size"):
        need(_get(args, name) in (1, None), f"{name}={_get(args, name)} must be 1")
    need(_get(args, "disable_radix_cache") is True, "--disable-radix-cache is required")
    need(_get(args, "disable_hybrid_swa_memory") is True, "--disable-hybrid-swa-memory is required")
    need(_get(args, "language_model_only") is True, "--language-model-only is required")
    need(_get(args, "disable_prefill_cuda_graph") is True, "--disable-prefill-cuda-graph is required")
    if graph_mode == "decode":
        need(_get(args, "disable_decode_cuda_graph") is False,
             "strict decode-graph mode needs the decode CUDA graph (drop --disable-decode-cuda-graph)")
    elif graph_mode == "eager":
        need(_get(args, "disable_decode_cuda_graph") is True, "--disable-decode-cuda-graph is required")
    else:
        need(False, f"unknown strict graph mode {graph_mode!r}")
    need(str(_get(args, "dtype")) in ("bfloat16", "bf16"), f"--dtype bfloat16, got {args.dtype}")
    chunk = _get(args, "chunked_prefill_size")
    need(
        chunk is not None and (chunk == -1 or (chunk > 0 and chunk % CHUNK == 0)),
        f"chunked_prefill_size={chunk} must be -1 or a positive multiple of {CHUNK}",
    )
    # On SM100 SGLang's default attention backend (trtllm_mha) starts with a FlashInfer autotune forward
    # over dummy KV slots, which the strict slot check rejects. The strict forward has no FlashInfer kernel.
    need(not sm100_build() or _get(args, "disable_flashinfer_autotune") is True,
         "--disable-flashinfer-autotune is required on an SM100 build")
    need(_get(args, "quantization") is None, f"quantization={args.quantization} is refused")
    need(_get(args, "enable_torch_compile") is False, "torch.compile is refused")
    need(not _get(args, "enable_deterministic_inference"), "enable_deterministic_inference refused")
    need(_get(args, "rl_on_policy_target") is None, "rl_on_policy_target (TOP contract) refused")
    need(not _get(args, "enable_hierarchical_cache"), "hierarchical cache refused")
    need(not _get(args, "enable_return_hidden_states"), "enable_return_hidden_states refused")
    need(not _get(args, "enable_custom_logit_processor"), "custom logit processors refused")
    # sampling / scheduling features that bypass the strict sampler or the 512-chunk rule (review
    # lens failclosed 8; field names checked on the resolved ServerArgs at sglang-miles 0a126aaf)
    need(not _get(args, "enable_watermark"), "--enable-watermark refused (sample_if_fused skips the strict sampler)")
    need(not _get(args, "enable_dynamic_chunking"), "dynamic chunking refused (chunk size % 512)")
    need(not _get(args, "enable_two_batch_overlap"), "two-batch overlap refused")
    need(not _get(args, "enable_mis"), "enable_mis refused")
    need(_get(args, "attn_dp_size") in (1, None), f"attn_dp_size={args.attn_dp_size}: attention DP refused")
    need(_get(args, "dcp_size") in (1, None), f"dcp_size={args.dcp_size} refused")
    need(not _get(args, "enable_memory_saver"),
         "--enable-memory-saver refused until the resume checks (KV re-zero, base digest recheck) exist")
    backend = _get(args, "sampling_backend")
    need(backend is None or backend in _builtin_sampling_backends(),
         f"sampling_backend={backend!r}: only the built-in Sampler (strict hook) is allowed")
    enable_lora = bool(_get(args, "enable_lora"))
    if lora is not None:
        need(enable_lora == lora, f"enable_lora={enable_lora}, expected {lora}")
    if enable_lora:
        need(_get(args, "max_device_loras") == 1, "LoRA needs --max-device-loras 1")
    try:
        check_strict_serving(
            StrictServingConfig(
                variant=variant,
                page_size=int(_get(args, "page_size") or 0),
                kv_cache_dtype=str(_get(args, "kv_cache_dtype")),
                radix_cache=not args.disable_radix_cache,
                speculative_decoding=_get(args, "speculative_algorithm") is not None,
                mixed_chunk=bool(_get(args, "enable_mixed_chunk")),
                cuda_graph=not args.disable_prefill_cuda_graph
                or (not args.disable_decode_cuda_graph and graph_mode != "decode"),
                decode_cuda_graph=not args.disable_decode_cuda_graph and graph_mode == "decode",
                context_length=_get(args, "context_length"),
            )
        )
    except StrictServingError as exc:
        problems.append(str(exc))
    if problems:
        raise StrictServingError("strict SGLang serving refused: " + "; ".join(problems))


def _builtin_sampling_backends() -> frozenset:
    from sglang.srt.layers import sampler

    custom = set(getattr(sampler, "_CUSTOM_SAMPLER_FACTORIES"))
    return frozenset(set(sampler.BUILT_IN_SAMPLING_BACKENDS) - custom)


def _top_k_ok(top_k: int) -> bool:
    from sglang.srt.sampling.sampling_params import TOP_K_ALL

    return top_k in (-1, 0, TOP_K_ALL)


def check_request(req: Any) -> None:
    """Admission: one request's sampling parameters (raise on anything not temperature-1 pure
    sampling, which is the only policy the reported logprob describes)."""
    p = req.sampling_params
    bad = []
    if _is_health_check(req) and _health_check_ok(req):
        HEALTH_CHECKS["admitted"] += 1
        return
    if float(p.temperature) != 1.0:
        bad.append(f"temperature={p.temperature}")
    if float(p.top_p) != 1.0:
        bad.append(f"top_p={p.top_p}")
    if not _top_k_ok(int(p.top_k)):
        bad.append(f"top_k={p.top_k}")
    if float(p.min_p) != 0.0:
        bad.append(f"min_p={p.min_p}")
    for name, neutral in (
        ("frequency_penalty", 0.0), ("presence_penalty", 0.0), ("repetition_penalty", 1.0)
    ):
        if float(getattr(p, name)) != neutral:
            bad.append(f"{name}={getattr(p, name)}")
    if getattr(p, "logit_bias", None):
        bad.append("logit_bias")
    for name in ("json_schema", "regex", "ebnf", "structural_tag"):
        if getattr(p, name, None):
            bad.append(name)
    if getattr(p, "custom_params", None) or getattr(req, "custom_logit_processor", None):
        bad.append("custom logit processor")
    if getattr(p, "watermark", None):
        bad.append("watermark")
    # at sglang-miles 0a126aaf these live on ``req.logprob`` (managers/req.py:108-111,626-629)
    lp = req.logprob
    if int(lp.top_logprobs_num or 0) > 0:
        bad.append(f"top_logprobs_num={lp.top_logprobs_num}")
    if lp.token_ids_logprob or lp.token_ids_logprob_rows:
        bad.append("token_ids_logprob")
    if req.return_sampling_mask:
        # native Sampler._build_sampling_mask_output computes selected logprobs from native logits and Miles'
        # append_sampling_metadata would replace the rollout logprobs with them
        bad.append("return_sampling_mask")
    if getattr(req, "return_hidden_states", False):
        bad.append("return_hidden_states")
    if SERVER["lora"] and req.lora_id is None:
        bad.append("no adapter on a LoRA server (only an admitted health check may run the base model)")
    if bad:
        raise StrictServingError(
            f"strict Muse Glimmer refuses request {getattr(req, 'rid', '?')}: " + ", ".join(bad)
        )


HEALTH_CHECKS = {"admitted": 0}
SERVER = {"lora": False}  # set by the strict model at init (enable_lora of the resolved args)


def _is_health_check(req: Any) -> bool:
    """A liveness probe the tokenizer manager minted ([SM] ``constants.is_health_check_request``,
    ``entrypoints/http_server.py:health_generate``; the manager admits the prefix only on a rid
    it created). It is greedy (``temperature=0`` -> ``top_k=1``), one token on ``input_ids=[0]``,
    and its output never reaches a client: it still runs the strict forward."""
    from sglang.srt.constants import is_health_check_request

    return is_health_check_request(getattr(req, "rid", None))


def _health_check_ok(req: Any) -> bool:
    p = req.sampling_params
    return (
        list(getattr(req, "origin_input_ids", []) or []) == [0]
        and int(p.max_new_tokens) == 1
        and not getattr(req, "return_logprob", False)
        and int(p.top_k) == 1
    )


def check_requests(reqs: Sequence[Any]) -> None:
    for req in reqs:
        check_request(req)


def forward_mode_name(forward_batch: Any) -> str:
    name = getattr(forward_batch.forward_mode, "name", "")
    if name not in ("EXTEND", "DECODE"):
        raise NotImplementedError(f"strict Muse Glimmer serves EXTEND and DECODE, not {name!r}")
    return name


def check_forward(forward_batch: Any, *, lora_enabled: bool, installed_id: str | None) -> str | None:
    """Per forward: the mode, and the one adapter id of the batch. ``None`` = a base batch (no
    LoRA on the server, or only base requests such as Miles' ``/health_generate``), served with
    the adapters off; an adapter batch must name the adapter installed in the strict slots."""
    forward_mode_name(forward_batch)
    # plain attribute access: a renamed field raises instead of reading "base batch" / "physical"
    if forward_batch.out_cache_loc_is_physical is not True:
        raise RuntimeError("strict Muse Glimmer needs physical out_cache_loc")
    ids = forward_batch.lora_ids
    if not lora_enabled:
        if ids and any(i is not None for i in ids):
            raise RuntimeError("a LoRA id reached a server started without LoRA")
        return None
    uniq = set(ids or [None])
    if len(uniq) != 1:
        raise RuntimeError(f"strict Muse Glimmer: mixed adapter ids in one batch {sorted(map(str, uniq))}")
    (only,) = uniq
    if only is None:
        return None
    if installed_id is None:
        raise RuntimeError("strict Muse Glimmer: no adapter installed in the strict slots yet")
    if only != installed_id:
        raise RuntimeError(f"strict Muse Glimmer: batch adapter {only!r} is not the installed {installed_id!r}")
    return only
