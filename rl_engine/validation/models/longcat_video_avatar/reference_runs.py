# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checks for the runs of the official code that set the limits (RFC #1210, section 3, rule 2).

``check_strict_run`` is for native runs. It refuses the flags of the released demo and its
nondeterministic backward, and it refuses FP32 convolutions and matrix-product attention. The
calibration row checks its records here instead::

    with record_run(profile_id, "dit") as run:          # as released, twice
        output = dit(...)
    check = check_reference_run(run.record, profile_id, required={
        "flash_attn::_flash_attn_forward": 144,         # 48 blocks, AI2V
        "flash_attn::_flash_attn_varlen_forward": 48,
    })
    check_trace(run.record, trace.profile)

    stand_ins = {"flash_attn_func": fp32_attention, "flash_attn_varlen_func": fp32_attention_varlen}
    with strict_environment(profile_id), patch.multiple("flash_attn", **stand_ins):
        with record_run(profile_id, "dit") as run:      # widened weights and recorded inputs
            output = dit(...)
    check = check_fp32_run(run.record)

    RunTensor(tensor, run.record.run_id, case_id, input_sha256, check)  # for propose and grade

Widen weights and inputs before the record begins: a cast from BF16 inside it is refused. Only the
timesteps and the distill factors are rounded to BF16 before they are widened. All other inputs are
widened as recorded at the DiT, and the FP32 speech features stay as they are, although the released
DiT rounds them inside. ``dit.float()`` does not widen adapters, because they are not submodules of
the DiT. Call ``enable_lora_mix`` again, which widens the rounded factors and returns to step 0. A
record holds dtypes, not values, so the caller must check all this.

These checks do not see:

- That the record belongs to the tensors, the trace or the weights. The run ID and the digest are
  the only link, so the caller takes both from the record of the same block.
- Kernels that bypass the dispatcher, and work outside the recorded block. For the official run,
  exact counts in ``required`` reveal a replaced FlashAttention call. An FP32 run has no counts.
  ``check_vendor_attention`` reads the switches.
- A cast to BF16 whose result no later operator of the block reads, such as one of the output.
  ``propose`` and ``grade`` need FP32 tensors, but cannot see a rounded value in one.
- That the code was the released one. A strict native run can pass ``check_reference_run`` too.
- That the two official runs had the same flags, autocast included. Compare ``record.flags``.
- The memory of a run. ``check_memory`` checks that part of a record.
"""

import re
from collections.abc import Mapping

import torch
from torch.utils.checkpoint import checkpoint

from .evidence_schema import CaptureProfile
from .strict_profile import STRICT_FLAGS, RunRecord, _require, _require_equal, load_profiles
from .threshold_registry import RunCheck

# Attention, and every operator outside aten except the markers of torch.profiler.
_ATTENTION = re.compile(
    r"(?!aten::|profiler::)|aten::(_softmax$|_transformer_encoder_layer|.*attention)"
)
# TF32 rounds the inputs of FP32 products. PyTorch allows it for convolutions by default.
_FP32_FLAGS = ("tf32", "cudnn_tf32", "float32_matmul_precision", "nvidia_tf32_override")
_QUERIES = 512  # per chunk of fp32_attention


def _check_record(record: RunRecord) -> set[str]:
    """Return the attention routes. Refuse an edited or incomplete record, or a failed route."""
    content = record.to_dict()
    digest = content.pop("digest")
    _require(digest == RunRecord.seal(**content).digest, "digest does not match the record")
    _require(bool(record.routes), "no operator was recorded")
    routes = {route.removesuffix("[failed]") for route in record.routes}
    complete = routes == record.dtypes.keys() and all(record.dtypes.values())
    _require(complete, "dtypes and routes do not name the same operators")
    names = {*STRICT_FLAGS, "autocast", "torch_compile"}
    _require(record.flags.keys() == names, f"flags differ in {record.flags.keys() ^ names}")
    compiled = record.flags["torch_compile"]
    _require(compiled is False, f"flags.torch_compile is {compiled}, so operators can be hidden")
    attention = {route for route in routes if _ATTENTION.match(route)}
    for route in sorted(attention):
        _require(f"{route}[failed]" not in record.routes, f"a call of {route} raised in the run")
    return attention


def check_reference_run(
    record: RunRecord, profile_id: str, *, required: Mapping[str, int]
) -> RunCheck:
    """Refuse an official run on another card or software, or with another attention route.

    ``required`` gives the exact call count of every FlashAttention route. The backward of the
    released code is ``..._backward[nondeterministic]``. Flags are recorded and not refused,
    except autocast to another dtype than FP32, which the released code does not use.
    """
    attention = _check_record(record)
    _require(record.profile_id == profile_id, f"profile_id is {record.profile_id!r}")
    profiles = load_profiles()
    _require(profile_id in profiles, f"profile {profile_id!r} is not registered")
    _require_equal("identity", record.identity, profiles[profile_id]["identity"])
    autocast = record.flags["autocast"]
    allowed = set(autocast.split("+")) <= {"none", "float32"}
    _require(allowed, f"flags.autocast is {autocast!r}, but the released code has it in FP32 only")
    counted = bool(required) and min(required.values()) > 0
    _require(counted, "required must count the FlashAttention calls")
    approved = profiles[profile_id]["components"].get(record.component, {})
    for route in sorted({*attention, *required}):
        count, wanted = record.routes.get(route, 0), required.get(route, 0)
        _require(count == wanted, f"{route} ran {count} times, expected {wanted}")
        dtypes = approved.get(route.replace("[nondeterministic]", "[deterministic]"))
        _require(record.dtypes[route] == dtypes, f"{route} with {record.dtypes[route]}")
    return RunCheck("official", record.run_id, record.digest)


def check_fp32_run(record: RunRecord) -> RunCheck:
    """Refuse a run with a tensor below FP32 in any operator, with TF32 allowed, or with another
    attention than softmax over matrix products, such as PyTorch's memory-efficient kernel.

    The result vouches for this record only. FP64 is accepted. The profile, the component and the
    card are not checked.
    """
    attention = _check_record(record)
    for name in _FP32_FLAGS:
        _require_equal("flags", {name: record.flags[name]}, {name: STRICT_FLAGS[name]})
    seen = set()
    for route, texts in sorted(record.dtypes.items()):
        dtypes = {dtype for text in texts for dtype in text.split("+") if dtype}
        lower = sorted(dtypes - {"float32", "float64"})
        _require(not lower, f"{route} got {lower} inside the FP32 run")
        seen |= dtypes
    _require("float32" in seen, "no float32 tensor was recorded")
    other = sorted(attention - {"aten::_softmax"})
    _require(not other, f"{other} ran in the FP32 run, which needs fp32_attention")
    return RunCheck("fp32", record.run_id, record.digest)


def check_trace(record: RunRecord, profile: CaptureProfile) -> None:
    """Refuse the profile of a trace that differs from the record of a FlashAttention run.

    The trace has ``device`` as the card's name, ``attention_route="flash_attn"``, and ``tf32`` for
    matrix products only. The checkpoint, code and scheduler are not in a record.
    """
    attention = _check_record(record)
    dtypes = {x for route in attention if route.endswith("_forward") for x in record.dtypes[route]}
    names = {"flash_attn" if x.startswith("flash_attn::") else x for x in attention}
    expected = {
        "device": record.identity["device_name"],
        "driver": record.identity["driver"],
        "torch_version": record.identity["torch_version"],
        "attention_route": "+".join(sorted(names)),
        "dtype": "+".join(sorted(dtypes)),
        "deterministic": record.flags["deterministic"],
        "tf32": record.flags["tf32"],
    }
    found = {name: getattr(profile, name) for name in expected}
    found["dtype"] = profile.dtype.removeprefix("torch.")
    found["torch_version"] = str(profile.torch_version)  # torch.__version__ is a subclass of str
    _require_equal("trace", found, expected)


def fp32_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Stand in for ``flash_attn_func``, which takes no FP32, on ``[B, S, H, D]`` tensors.

    It takes the arguments that the pinned code passes, and no others. Queries are handled in
    chunks, and the backward computes the scores again, because a full-size call would keep
    160 GiB of them. On our RTX PRO 6000 Blackwell with torch 2.7.1 such a call peaked at about
    7 GiB, and at about 14 GiB with the backward, inputs included. PyTorch's memory-efficient
    kernel is no replacement: there, at the DiT's 128 values per head, its FP32 output was about
    5 % away from FP64 in relative L2 and did not repeat.
    """
    if any(x.dtype != torch.float32 for x in (q, k, v)):
        raise ValueError(f"expected float32, got {q.dtype}, {k.dtype} and {v.dtype}")
    fits = q.ndim == 4 and q.shape[::2] == k.shape[::2] and q.shape[-1] == k.shape[-1]
    if not fits or k.shape != v.shape or not q.numel() or not k.numel():
        raise ValueError(f"unexpected shape: {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if dropout_p != 0:
        raise ValueError(f"expected no dropout, got {dropout_p}")
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    chunks = [
        checkpoint(_attend, x, k, v, scale, use_reentrant=False, preserve_rng_state=False)
        for x in q.split(_QUERIES, dim=2)
    ]
    return torch.cat(chunks, dim=2).transpose(1, 2)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.softmax(q @ k.mT * scale, dim=-1) @ v


def fp32_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Stand in for ``flash_attn_varlen_func`` on packed ``[S, H, D]`` tensors."""
    starts = cu_seqlens_q[0].item(), cu_seqlens_k[0].item()
    q_lens, k_lens = cu_seqlens_q.diff().tolist(), cu_seqlens_k.diff().tolist()
    longest = max(q_lens), max(k_lens)
    if (*starts, len(q_lens), *longest) != (0, 0, len(k_lens), max_seqlen_q, max_seqlen_k):
        raise ValueError(f"lengths {q_lens} and {k_lens} from {starts} do not fit the other ones")
    parts = zip(q.split(q_lens), k.split(k_lens), v.split(k_lens))
    return torch.cat([fp32_attention(*(x[None] for x in part))[0] for part in parts])
