# SPDX-License-Identifier: Apache-2.0
"""Hooks H1-H6 of the strict Muse Miles run (plan 6.4), applied by ``bootstrap/sitecustomize.py``.

Ported from [I] origin/test-Inkling ae646522b:
``orchestrators/miles/titan_bootstrap/sitecustomize.py`` (``prepend_model_root``,
``forward_strict_env``) and ``orchestrators/miles/titan_models/inkling2/strict.py:371-470``
(ARITH=v3 ``_fused_rows`` / ``_fused_packed``: the model returns final hidden rows, Miles' packed
scoring gathers a microbatch's response rows and calls the head once). Changes for Muse: every hook
checks its target's sha256 (``pins.py``) and raises on a missing symbol; the head is bound by the
TorchTitan package (track T) through :func:`bind_strict_head`; LoRA validation is widened for
``rlk_muse_glimmer`` only; strict-run argument guards (plan 6.4 "Init guards") and the adapter
export digest (H4, plan items 18/21) are new.

Nothing is patched unless ``RL_KERNEL_MUSE_STRICT=1`` (the bootstrap installs the hooks only then).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Any

from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import pins

logger = logging.getLogger(__name__)

GATE_PATH = "rl_engine.integrations.orchestrators.miles.gate.exact_gate"
# HF targets the strict LoRA serves (plan item 4: fully qualified, the attention output gate
# excluded). Miles matches a dotted target against the WHOLE HF module name with fnmatch
# (miles/utils/lora/utils.py:12-13), so each one is a "*."-anchored suffix.
ALLOWED_TARGETS = (
    "*.self_attn.q_proj",
    "*.self_attn.k_proj",
    "*.self_attn.v_proj",
    "*.self_attn.o_proj",
    "*.mlp.gate_proj",
    "*.mlp.up_proj",
    "*.mlp.down_proj",
)
_FORBIDDEN_TARGET_PARTS = ("lm_head", "embed", "output_gate")


class HookError(RuntimeError):
    """A strict hook cannot be applied or a strict-run invariant is violated."""


# ----------------------------------------------------------------------------- shared state
_LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "model": None,  # weakref to the bound strict TorchTitan model (T calls bind_strict_head)
    "contract": None,
    "rollout_id": None,
    "train_calls": 0,
    "exports": [],  # trainer adapter exports: {export_index, rollout_id, sha256, tensors}
}


def _attr(module: Any, name: str) -> Any:
    if not hasattr(module, name):
        raise HookError(f"{module.__name__}.{name} is missing (API drift; pinned {pins.MILES_REVISION[:8]})")
    return getattr(module, name)


def _once(module: Any, name: str) -> bool:
    """True the first time a patch named ``name`` is applied to ``module``."""
    flag = f"_rlk_muse_{name}"
    if getattr(module, flag, False):
        return False
    setattr(module, flag, True)
    return True


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # pragma: no cover - torch missing only in torch-free callers
        pass
    return int(os.environ.get("RANK", "0"))


def _append_jsonl(path: str, record: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


# ----------------------------------------------------------------------------- strict head (T)
def bind_strict_head(model: Any) -> None:
    """Called once by the TorchTitan Muse package at model build (CONTRACTS.md, Track M).

    ``model.rlk_strict is True``, ``model.rlk_contract`` is the L1 contract id (``None`` at build:
    track T builds its kernels on the real device at the first forward and sets it then; every
    strict scoring call requires the string), the forward returns the final hidden rows ``[1, T, H]``
    and ``model.lm_head(rows, targets=ids)`` returns the FP32 ``MuseHead.selected_logprob`` of each row.
    """
    if getattr(model, "rlk_strict", None) is not True:
        raise HookError("bind_strict_head: the model does not carry rlk_strict = True")
    if not hasattr(model, "rlk_contract"):
        raise HookError("bind_strict_head: the model has no rlk_contract attribute (API drift)")
    contract = model.rlk_contract
    if contract is not None and (not isinstance(contract, str) or not contract):
        raise HookError(f"bind_strict_head: rlk_contract {contract!r} is not a contract id")
    head = getattr(model, "lm_head", None)
    if head is None or not callable(head):
        raise HookError("bind_strict_head: the model has no callable lm_head")
    with _LOCK:
        current = STATE["model"]() if STATE["model"] is not None else None
        if current is not None and current is not model:
            raise HookError("bind_strict_head: a second strict model in one process")
        STATE["model"] = weakref.ref(model)
        STATE["contract"] = contract


def strict_model() -> Any:
    ref = STATE["model"]
    model = None if ref is None else ref()
    if model is None:
        raise HookError(
            "strict scoring without a bound strict model: the TorchTitan Muse package did not "
            "call hooks.bind_strict_head (or --titan-model-name is not rlk_muse_glimmer)"
        )
    return model


def strict_rows_logprob(rows: Any, targets: Any) -> Any:
    """Hidden rows ``[R, H]`` -> FP32 selected logprob ``[R]``: ONE head call per microbatch."""
    import torch

    model = strict_model()
    if rows.ndim != 2:
        raise HookError(f"strict scoring expects hidden rows [R, H], got {tuple(rows.shape)}")
    if rows.size(0) == 0:
        raise HookError("strict scoring: a microbatch without response rows")
    targets = targets.to(device=rows.device, dtype=torch.int64)
    out = model.lm_head(rows, targets=targets)
    if not isinstance(out, torch.Tensor) or out.dtype != torch.float32 or tuple(out.shape) != (rows.size(0),):
        got = (getattr(out, "dtype", type(out)), tuple(getattr(out, "shape", ())))
        raise HookError(f"strict head returned {got}, expected float32 [{rows.size(0)}]")
    contract = getattr(model, "rlk_contract", None)
    if not isinstance(contract, str) or not contract:
        raise HookError("strict scoring: the model's forward ran but rlk_contract is still unset")
    if STATE["contract"] not in (None, contract):
        raise HookError(f"strict scoring: contract changed {STATE['contract']} -> {contract}")
    STATE["contract"] = contract
    return out


# ----------------------------------------------------------------------------- H1 (+ H2b)
def prepend_model_root(config_module: Any, root: str = menv.TITAN_MODEL_ROOT) -> None:
    roots = tuple(_attr(config_module, "_MODEL_PACKAGE_ROOTS"))
    if root not in roots:
        config_module._MODEL_PACKAGE_ROOTS = (root, *roots)


def expose_tie_word_embeddings(hf_config: Any) -> Any:
    """Plan item 2: Miles reads top-level ``tie_word_embeddings``; transformers 5.19 Muse has it on
    ``text_config`` only. Expose it (False) on the top level; a tied Muse checkpoint is refused."""
    if getattr(hf_config, "model_type", None) not in ("muse_glimmer", "muse_glimmer_text"):
        return hf_config
    text = getattr(hf_config, "text_config", None)
    tied = getattr(text, "tie_word_embeddings", None) if text is not None else None
    top = hf_config.__dict__.get("tie_word_embeddings", None)
    value = top if top is not None else tied
    if value is None:
        raise HookError("Muse HF config carries tie_word_embeddings on neither level")
    if value:
        raise HookError("Muse checkpoint with tie_word_embeddings=True: not the pinned layout")
    hf_config.tie_word_embeddings = False
    return hf_config


def patch_titan_config(config_module: Any) -> None:
    pins.verify(config_module)
    prepend_model_root(config_module)
    if not _once(config_module, "load_hf_config"):
        return
    native = _attr(config_module, "load_hf_config")

    def load_hf_config(*args: Any, **kwargs: Any) -> Any:
        return expose_tie_word_embeddings(native(*args, **kwargs))

    load_hf_config.__wrapped__ = native  # type: ignore[attr-defined]
    config_module.load_hf_config = load_hf_config


# ----------------------------------------------------------------------------- H2 + init guards
def _arg(args: Any, name: str) -> Any:
    if not hasattr(args, name):
        raise HookError(f"Miles args have no {name!r} (API drift; pinned {pins.MILES_REVISION[:8]})")
    return getattr(args, name)


def _targets(args: Any) -> list[str]:
    raw = _arg(args, "target_modules")
    if raw is None:
        raise HookError("strict Muse LoRA needs explicit --target-modules (plan item 5)")
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    return [t.strip() for t in items if t.strip()]


def check_lora_targets(targets: list[str]) -> None:
    if not targets:
        raise HookError("no LoRA targets")
    for t in targets:
        bare = t.split(".")[-1]
        if t not in ALLOWED_TARGETS:
            raise HookError(
                f"LoRA target {t!r}: strict Muse takes the fully qualified {ALLOWED_TARGETS} only "
                + ("(a bare gate_proj also matches the attention output gate, plan item 4)" if bare == "gate_proj" else "")
            )
        if any(part in t for part in _FORBIDDEN_TARGET_PARTS):
            raise HookError(f"LoRA target {t!r} is refused (lm_head / embedding / output gate)")


STRICT_LORA_RANK = 32  # plan D5: rank 32, alpha 64 (scale 2.0) on both sides
STRICT_LORA_ALPHA = 64.0


def check_strict_lora_args(args: Any) -> None:
    rank = _arg(args, "lora_rank")
    if type(rank) is not int or rank != STRICT_LORA_RANK:
        raise HookError(f"strict Muse LoRA rank must be {STRICT_LORA_RANK} (plan D5), got {rank!r}")
    alpha = _arg(args, "lora_alpha")
    if alpha is None or float(alpha) != STRICT_LORA_ALPHA:
        raise HookError(f"strict Muse LoRA alpha must be {STRICT_LORA_ALPHA} (plan D5), got {alpha!r}")
    if _arg(args, "lora_dropout") != 0:
        raise HookError("strict Muse LoRA has no dropout")
    if _arg(args, "lora_type") != "lora":
        raise HookError("strict Muse LoRA is --lora-type lora")
    check_lora_targets(_targets(args))
    if getattr(args, "exclude_modules", None):
        raise HookError("strict Muse LoRA takes explicit targets, no --exclude-modules")


def check_strict_args(args: Any) -> None:
    """Plan 6.4 init guards, item 23 (TP1) and item 26 (one optimizer update per rollout step)."""
    problems: list[str] = []

    def need(cond: bool, what: str) -> None:
        if not cond:
            problems.append(what)

    need(_arg(args, "train_backend") == "torchtitan", "--train-backend torchtitan")
    need(_arg(args, "titan_model_name") == menv.TITAN_MODEL_NAME, f"--titan-model-name {menv.TITAN_MODEL_NAME}")
    need(not _arg(args, "true_on_policy_mode"), "no --true-on-policy-mode")
    need(_arg(args, "rollout_temperature") == 1.0, "--rollout-temperature 1")
    need(_arg(args, "rollout_top_p") == 1.0, "--rollout-top-p 1")
    need(_arg(args, "rollout_top_k") in (-1, 0), "no --rollout-top-k")
    need(_arg(args, "entropy_coef") == 0, "--entropy-coef 0")
    need(not _arg(args, "observe_training_entropy"), "no --observe-training-entropy")
    need(not _arg(args, "use_kl_loss"), "no --use-kl-loss")
    need(_arg(args, "kl_coef") == 0, "--kl-coef 0")
    need(not getattr(args, "use_critic", False), "no critic")
    need(not _arg(args, "use_rollout_logprobs"), "no --use-rollout-logprobs")
    need(not _arg(args, "skip_actor_forward_only"), "the actor scoring pass runs (no --skip-actor-forward-only)")
    need(bool(_arg(args, "get_mismatch_metrics")), "--get-mismatch-metrics")
    need(_arg(args, "custom_tis_function_path") == GATE_PATH, f"--custom-tis-function-path {GATE_PATH}")
    need(not _arg(args, "use_tis"), "no --use-tis (the strict gate is the custom TIS function)")
    need(not getattr(args, "multi_lora", False), "no multi-LoRA")
    need(not _arg(args, "lora_train_only"), "no --lora-train-only")
    need(not _arg(args, "use_sampling_support_replay"), "no sampling-support replay")
    need(_arg(args, "log_probs_backend") == "torch", "--log-probs-backend torch (the strict head replaces it)")
    need(_arg(args, "context_parallel_size") == 1, "--context-parallel-size 1")
    need(_arg(args, "pipeline_model_parallel_size") == 1, "--pipeline-model-parallel-size 1")
    need(_arg(args, "num_steps_per_rollout") in (1, None), "--num-steps-per-rollout 1")
    gbs, rbs, n = (_arg(args, k) for k in ("global_batch_size", "rollout_batch_size", "n_samples_per_prompt"))
    need(gbs == rbs * n, f"one optimizer update per rollout step: global batch {gbs} == {rbs} x {n}")
    # plan item 23 (8x: FSDP2 DP4): the one update holds at any DP only if every DP rank gets an equal share
    dp = _arg(args, "actor_num_nodes") * _arg(args, "actor_num_gpus_per_node")
    mbs = _arg(args, "micro_batch_size")
    need(isinstance(gbs, int) and gbs % (dp * mbs) == 0,
         f"global batch {gbs} splits evenly over DP {dp} x micro batch {mbs} (item 26 at DP {dp})")
    need(_arg(args, "update_weights_interval") == 1, "--update-weights-interval 1")
    # paths that replace the strict trainer logprob / loss or the rollout logprob (review lens fallback 15,
    # lens bits 11, lens failclosed 15); names and defaults at Miles 95d7d277 utils/args/configs/*.py
    need(_arg(args, "loss_type") == "policy_loss", "--loss-type policy_loss")
    need(_arg(args, "advantage_estimator") == "grpo", "--advantage-estimator grpo")
    need(not _arg(args, "use_opsm"), "no --use-opsm")
    need(not _arg(args, "titan_fp8_recipe"), "no --titan-fp8-recipe")  # FIX_REVIEW n-1: field exists at the pin
    need(not _arg(args, "recompute_logprobs_via_prefill"), "no --recompute-logprobs-via-prefill (plan section 9)")
    need(not _arg(args, "fully_async"), "synchronous train.py only (no --fully-async)")
    for tp_key in ("tensor_model_parallel_size", "rollout_num_gpus_per_engine"):
        world = _arg(args, tp_key)
        if world != 1:
            raise RuntimeError(f"--{tp_key.replace('_', '-')} {world}: {menv.TP_F_ERROR}")
    if problems:
        raise HookError("strict Muse Miles run refuses these arguments; it needs: " + "; ".join(problems))


def patch_titan_arguments(arguments_module: Any) -> None:
    pins.verify(arguments_module)
    pins.verify_all()
    if not _once(arguments_module, "arguments"):
        return
    native_lora = _attr(arguments_module, "_validate_lora_args")
    native_validate = _attr(arguments_module, "validate_torchtitan_args")

    def _validate_lora_args(args: Any) -> None:
        if _arg(args, "titan_model_name") != menv.TITAN_MODEL_NAME:
            return native_lora(args)
        # replace only the qwen3-name refusal (arguments.py:185-189); keep every other native check
        args.titan_model_name = "qwen3"
        try:
            native_lora(args)
        finally:
            args.titan_model_name = menv.TITAN_MODEL_NAME
        check_strict_lora_args(args)

    def validate_torchtitan_args(args: Any, *a: Any, **kw: Any) -> Any:
        out = native_validate(args, *a, **kw)
        check_strict_args(args)
        return out

    _validate_lora_args.__wrapped__ = native_lora  # type: ignore[attr-defined]
    validate_torchtitan_args.__wrapped__ = native_validate  # type: ignore[attr-defined]
    arguments_module._validate_lora_args = _validate_lora_args
    arguments_module.validate_torchtitan_args = validate_torchtitan_args


# ----------------------------------------------------------------------------- H3
def patch_train_env_vars(common_module: Any) -> None:
    pins.verify(common_module)
    native = _attr(common_module, "train_env_vars")
    if getattr(native, "_rlk_muse_forwarding", False):
        return

    def train_env_vars(*args: Any, **kwargs: Any) -> dict[str, str]:
        out = native(*args, **kwargs)
        return {**out, **menv.forwarded(os.environ)}

    train_env_vars._rlk_muse_forwarding = True  # type: ignore[attr-defined]
    train_env_vars.__wrapped__ = native  # type: ignore[attr-defined]
    common_module.train_env_vars = train_env_vars


# ----------------------------------------------------------------------------- H4
def adapter_digest(tensors: dict[str, Any]) -> str:
    """L1 ``lora.adapter_sha256`` over canonical names: the digest every rollout install records."""
    from rl_engine.models.muse_glimmer import lora as l1_lora

    canon = {}
    for name, t in tensors.items():
        key = name.split(":", 1)[-1].removeprefix(l1_lora._PEFT_PREFIX)
        if key in canon:
            raise HookError(f"adapter tensor {key} exported twice")
        canon[key] = t
    return l1_lora.adapter_sha256(canon)


def record_export(tensors: dict[str, Any]) -> dict[str, Any]:
    digest = adapter_digest(tensors)
    with _LOCK:
        rec = {
            "export_index": len(STATE["exports"]),
            "rollout_id": STATE["rollout_id"],
            "sha256": digest,
            "tensors": len(tensors),
            "rank": _rank(),
        }
        STATE["exports"].append(rec)
    out = os.environ.get(menv.READBACK_DIR)
    if out:
        _append_jsonl(os.path.join(out, f"adapter-trainer-rank{rec['rank']}.jsonl"), rec)
    dump_adapter_export(rec, tensors)
    return rec


def dump_adapter_export(rec: dict[str, Any], tensors: dict[str, Any]) -> None:
    """M2 layout (probes/m2 ``adapters/step_<k>``, step_0 = initial): export k is the adapter after step k."""
    d = os.environ.get(menv.M2_DIR)
    if not d or rec["rank"] != 0:
        return
    import torch

    path = os.path.join(d, "adapters", f"step_{rec['export_index']}", "adapter.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def patch_hf_weight_iterator(module: Any) -> None:
    pins.verify(module)
    if not _once(module, "hf_adapter_weights"):
        return
    native = _attr(module, "hf_adapter_weights")

    def hf_adapter_weights(trainer: Any, **kwargs: Any) -> Iterator[tuple[str, Any]]:
        import torch

        seen: dict[str, Any] = {}
        for name, tensor in native(trainer, **kwargs):
            if tensor.dtype not in (torch.float32, torch.bfloat16):
                raise HookError(f"adapter tensor {name}: unexpected dtype {tensor.dtype}")
            bf16 = tensor.detach().to(torch.bfloat16)
            seen[name] = bf16
            yield name, bf16
        if not seen:
            raise HookError("the adapter export yielded no tensors")
        record_export(seen)

    hf_adapter_weights.__wrapped__ = native  # type: ignore[attr-defined]
    module.hf_adapter_weights = hf_adapter_weights


# ----------------------------------------------------------------------------- H5
def _check_scoring(args: Any, *, with_entropy: bool, entropy_requires_grad: bool) -> None:
    import torch

    if _arg(args, "true_on_policy_mode") or _arg(args, "rollout_temperature") != 1.0:
        raise HookError("strict scoring: temperature 1 without true-on-policy mode only")
    # Miles' forward-only scoring pass always asks for entropy as a logged metric
    # (torch_native/actor.py:349-354 keeps it only "if 'entropy' in result"); the strict head returns the
    # selected logprob only, so that metric is omitted. Entropy that can reach a loss (grad mode) is refused.
    # ``entropy_requires_grad`` is not the signal: get_log_probs_and_entropy defaults it to True even under
    # no_grad (logit_processors.py:180).
    del entropy_requires_grad
    if with_entropy and torch.is_grad_enabled():
        raise HookError("strict scoring computes no entropy (entropy_coef 0, no observe_training_entropy)")
    if _arg(args, "loss_type") == "score_centering":
        raise HookError("strict scoring: score centering is unsupported")


def strict_packed_log_probs(
    logit_processors: Any,
    hidden: Any,
    *,
    args: Any,
    unconcat_tokens: Any,
    total_lengths: Any,
    response_lengths: Any,
    with_entropy: bool,
    entropy_requires_grad: bool,
    max_seq_lens: Any,
    rollout_sampling_mask: Any,
) -> dict[str, list[Any]]:
    """``_torch_log_probs_and_entropy`` (PackedSlices, the CUDA layout) for the strict model: the
    microbatch's response rows in one head call, split back per sample ([I] ``_fused_packed``)."""
    import torch

    _check_scoring(args, with_entropy=with_entropy, entropy_requires_grad=entropy_requires_grad)
    if rollout_sampling_mask is not None:
        raise HookError("strict scoring: no sampling mask")
    if logit_processors.get_parallel_state().tp.size != 1:
        raise RuntimeError(f"strict scoring: {menv.TP_F_ERROR}")
    if hidden.dtype != torch.bfloat16:
        raise HookError(f"strict scoring expects the BF16 final hidden rows, got {hidden.dtype}")
    # The strict model returns [1, T, H] (CONTRACTS.md, Track M); Miles' TorchTitan loss wrapper adds a
    # leading dim (torchtitan_utils/loss.py:48 ``pred.unsqueeze(0)``, sized for native [T, V] outputs).
    if hidden.dim() == 4 and hidden.shape[0] == 1 and hidden.shape[1] == 1:
        hidden = hidden[0]
    if hidden.dim() != 3 or hidden.shape[0] != 1:
        raise HookError(f"strict scoring expects hidden rows [1, T, H] (or [1, 1, T, H]), got {tuple(hidden.shape)}")
    chunks = list(
        logit_processors._iter_response_chunks(
            hidden,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
            include_response_indices=False,
        )
    )
    if not chunks:
        raise HookError("strict scoring: a microbatch without response rows")
    sizes = [chunk.size(0) for chunk, _, _ in chunks]
    rows = torch.cat([chunk for chunk, _, _ in chunks])
    targets = torch.cat([tokens for _, tokens, _ in chunks])
    logp = strict_rows_logprob(rows, targets)
    return {"log_probs": list(logp.split(sizes))}


def patch_logit_processors(module: Any) -> None:
    pins.verify(module)
    if not _once(module, "torch_log_probs"):
        return
    _attr(module, "_iter_response_chunks")
    _attr(module, "get_parallel_state")
    native = _attr(module, "_torch_log_probs_and_entropy")
    native_fused = _attr(module, "_fused_log_probs_and_entropy")

    def _torch_log_probs_and_entropy(logits: Any, **kwargs: Any) -> Any:
        return strict_packed_log_probs(module, logits, **kwargs)

    def _fused_log_probs_and_entropy(*a: Any, **kw: Any) -> Any:
        raise HookError("strict run: --log-probs-backend fused/fused_lm_head is refused")

    _torch_log_probs_and_entropy.__wrapped__ = native  # type: ignore[attr-defined]
    _fused_log_probs_and_entropy.__wrapped__ = native_fused  # type: ignore[attr-defined]
    module._torch_log_probs_and_entropy = _torch_log_probs_and_entropy
    module._fused_log_probs_and_entropy = _fused_log_probs_and_entropy


def patch_response_layout(module: Any) -> None:
    """PaddedRows (platforms without dynamic shapes) is not a strict layout on CUDA: refuse it."""
    pins.verify(module)
    if not _once(module, "padded_rows"):
        return
    cls = _attr(module, "PaddedRows")
    for name in ("score", "forward_log_probs"):
        _attr(cls, name)

        def refuse(self: Any, *a: Any, _name: str = name, **kw: Any) -> Any:
            raise HookError(f"strict run: PaddedRows.{_name} is not a strict scoring layout (CUDA uses PackedSlices)")

        setattr(cls, name, refuse)


# ----------------------------------------------------------------------------- H6
def publish_rollout_id(rollout_id: int) -> None:
    with _LOCK:
        STATE["rollout_id"] = int(rollout_id)
        STATE["train_calls"] += 1


def weight_guard_report(actor: Any) -> dict[str, Any]:
    """FIX_REVIEW m-1 at runtime: the strict model's item-27 guard report for this ``train()`` call (every
    grad forward checked every layer in its backward). A model part without the report raises."""
    for part in _attr(actor, "model_parts"):
        for module in part.modules():
            report = getattr(module, "weight_guard_report", None)
            if callable(report):
                return report(reset=True)
    raise HookError("strict actor: no model part has weight_guard_report (not the strict Muse model?)")


def record_backward_kernels(rollout_id: int, weight_guard: dict[str, Any] | None = None) -> dict[str, Any]:
    """Item 28 evidence: the backward kernels this trainer process ran during ``train(rollout_id)``
    (``rl_engine.ops.autograd.backward_runtime``), one line per step, then reset; under gen 2 a gen-1
    fixed-leaf backward raises here (and fails the verdict). ``weight_guard`` (item 27, m-1) is recorded
    with it and raises when not ok."""
    from rl_engine.integrations.common import muse_strict
    from rl_engine.ops.autograd.backward_runtime import reset_backward_runtime, snapshot_backward_runtime

    snap = snapshot_backward_runtime()
    reset_backward_runtime()
    rec = {"rollout_id": int(rollout_id), "rank": _rank(), "snapshot": snap,
           "gen2": muse_strict.gen2_requested(), "weight_guard": weight_guard}
    out = os.environ.get(menv.READBACK_DIR)
    if out:
        _append_jsonl(os.path.join(out, f"trainer-bwd-rank{rec['rank']}.jsonl"), rec)
    bad = muse_strict.check_gen2_backward(snap)
    if weight_guard is not None and not weight_guard.get("ok"):
        bad.append(f"item-27 weight guard incomplete in train({rollout_id}): {weight_guard}")
    if bad:
        raise HookError("; ".join(bad))
    return rec


# ----------------------------------------------------------------------------- M2 weight identity (items 26-27)
def attach_weight_identity(actor: Any) -> Any:
    """Forward -> backward -> optimizer weight identity per step (probes/m2 ``fwd_bwd_identity`` records in
    ``<RL_KERNEL_MUSE_M2_DIR>/weight_identity/rank<r>.jsonl``): base checksum + adapter sha256 at the first
    no-grad forward, first train forward, first backward, every optimizer pre/post step. ``None`` without the
    env switch; a missing model/optimizer attribute raises (API drift)."""
    d = os.environ.get(menv.M2_DIR)
    if not d:
        return None
    from rl_engine.integrations.orchestrators.miles import fwd_bwd_identity as fbi

    parts = _attr(actor, "model_parts")
    optimizers = list(_attr(actor, "optimizers"))
    if len(parts) != 1 or not optimizers:
        raise HookError(f"weight identity: expected 1 model part and >= 1 optimizer, got {len(parts)} / {len(optimizers)}")
    model = parts[0]
    fsdp = any(callable(getattr(m, "_get_fsdp_state", None)) for m in model.modules())
    tracker = fbi.WeightIdentityTracker(
        model, optimizers, params_fn=fbi.fsdp2_local_shards(model) if fsdp else None, rank=_rank(),
        log_dir=os.path.join(d, "weight_identity"), every_microbatch=False,
    ).attach()
    logger.warning("RLK M2 weight identity attached: fsdp2=%s optimizers=%d dir=%s", fsdp, len(optimizers), d)
    return tracker


def last_export() -> dict[str, Any] | None:
    with _LOCK:
        return dict(STATE["exports"][-1]) if STATE["exports"] else None


def patch_titan_actor(actor_module: Any) -> None:
    pins.verify(actor_module)
    pins.verify_all()  # every pinned file the strict run depends on (losses.py included), not only the patched ones
    # the train() it inherits lives in torch_native/actor.py; pin that file too
    pins.verify("miles.backends.training_utils.torch_native.actor")
    cls = _attr(actor_module, "TorchtitanTrainRayActor")
    if getattr(cls, "_rlk_muse_train", False):
        return
    native_train: Callable[..., Any] = _attr(cls, "train")
    native_init: Callable[..., Any] = _attr(cls, "init")

    def init(self: Any, args: Any, *a: Any, **kw: Any) -> Any:
        # the full argument guards ran in the driver (validate_torchtitan_args); the actor sees the
        # structured TrainerConfig, whose backend namespace carries the model name and TP degree
        backend = _arg(args, "backend")
        if _arg(backend, "titan_model_name") != menv.TITAN_MODEL_NAME:
            raise HookError(f"strict actor: --titan-model-name must be {menv.TITAN_MODEL_NAME}")
        menv.require_tp1(_arg(backend, "tensor_model_parallel_size"), "strict Muse TorchTitan actor")
        return native_init(self, args, *a, **kw)

    def train(self: Any, rollout_id: int, *a: Any, **kw: Any) -> Any:
        publish_rollout_id(rollout_id)
        if not hasattr(self, "_rlk_wid"):
            self._rlk_wid = attach_weight_identity(self)
        if self._rlk_wid is not None:
            self._rlk_wid.begin_step(int(rollout_id) + 1)  # probes/m2 steps are 1-based
        out = native_train(self, rollout_id, *a, **kw)
        if self._rlk_wid is not None:
            self._rlk_wid.end_step()
        record_backward_kernels(rollout_id, weight_guard_report(self))
        return out

    init.__wrapped__ = native_init  # type: ignore[attr-defined]
    train.__wrapped__ = native_train  # type: ignore[attr-defined]
    cls.init = init
    cls.train = train
    cls._rlk_muse_train = True
