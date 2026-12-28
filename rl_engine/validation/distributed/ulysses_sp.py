# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SP1-equivalence reference helpers and harness runners for QW4-33."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.distributed.algorithms.ulysses_sp import UlyssesSPError, UlyssesSPTopology
from rl_engine.models.qwen4.ulysses_sp import Qwen4GDNSPLayout, Qwen4QSASPLayout
from rl_engine.reference.attention.cp_attention import DeterministicCPAttentionReferenceOp
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence
from rl_engine.validation.common.tensor_comparison import (
    dtype_name,
    json_safe,
    metric_fields,
    raw_bitwise_equal,
    raw_mismatch_stats,
    single_thread_context,
    within_tolerance,
)

_ACT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_STATE_DTYPES = (torch.float32, torch.bfloat16)
_REDUCTION_CHUNK = 32
_SOFTPLUS_THRESHOLD = 20.0
_HASH_PIN_ENV_ALLOWLIST = {
    "torch_version": "2.15.0+cpu",
    "platform": "linux",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: Any, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise UlyssesSPError(f"{name} must be a positive int")
    return value


def _seed_value(value: Any) -> int:
    if not _is_int(value) or value < 0 or value >= 2**63:
        raise UlyssesSPError("seed must be a nonnegative int < 2**63")
    return value


def _scale_value(scale: Any, *, default: float) -> float:
    if scale is None:
        return float(default)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise UlyssesSPError("scale must be a positive finite real number")
    try:
        value = float(scale)
    except (OverflowError, TypeError, ValueError) as exc:
        raise UlyssesSPError("scale must be a positive finite real number") from exc
    if not math.isfinite(value) or value <= 0:
        raise UlyssesSPError("scale must be a positive finite real number")
    return value


def _require_cpu_tensors(named: Sequence[tuple[str, torch.Tensor]]) -> None:
    for name, tensor in named:
        if not isinstance(tensor, torch.Tensor):
            raise UlyssesSPError(f"{name} must be a Tensor")
        if tensor.device.type != "cpu":
            raise UlyssesSPError(f"{name} must be a CPU tensor")


def _canonical_dtype(value: Any, allowed: tuple[torch.dtype, ...], name: str) -> torch.dtype:
    if value not in allowed:
        raise UlyssesSPError(f"{name} must be one of {[dtype_name(d) for d in allowed]}")
    return value


def _as_tuple(value: Any, name: str, *, reject_strings: bool = True) -> tuple:
    if reject_strings and isinstance(value, (str, bytes)):
        raise UlyssesSPError(f"{name} must be a list/tuple")
    if not isinstance(value, (list, tuple)):
        raise UlyssesSPError(f"{name} must be a list/tuple")
    return tuple(value)


@contextmanager
def _harness_numeric_context():
    """Single-threaded CPU FP32-default, autocast-disabled fixture context."""
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with single_thread_context() as ambient_threads:
            with torch.autocast(device_type="cpu", enabled=False):
                yield ambient_threads
    finally:
        torch.set_default_dtype(previous_dtype)


def _check_object(expected: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    stats = raw_mismatch_stats(expected, observed)
    passed = bool(stats["shape_match"] and stats["dtype_match"] and stats["bitwise_equal"])
    if passed and expected.numel() == 0:
        status = "empty"
    else:
        status = "passed" if passed else "failed"
    return {"status": status, **stats}


def _failed_check(expected: torch.Tensor | None = None) -> dict[str, Any]:
    """Schema-compatible failed check when a tested helper raises."""
    if expected is None:
        expected = torch.zeros(1, dtype=torch.float32)
        observed = torch.ones(1, dtype=torch.float32)
    else:
        observed = torch.empty(0, dtype=expected.dtype)
    check = _check_object(expected, observed)
    if check["status"] != "failed":
        expected = torch.zeros(1, dtype=expected.dtype)
        observed = torch.ones(1, dtype=expected.dtype)
        check = _check_object(expected, observed)
    return check


def _metadata_check(expected: Sequence[int], observed_fn: Callable[[], Any]) -> dict[str, Any]:
    """Compare tested integer geometry metadata against independent geometry."""
    try:
        expected_tensor = torch.tensor(tuple(expected), dtype=torch.int64)
    except Exception:
        return _failed_check()
    try:
        observed = observed_fn()
        if isinstance(observed, (str, bytes)) or not isinstance(observed, (tuple, list)):
            raise TypeError(f"observed metadata must be tuple/list, got {type(observed).__name__}")
        observed_values = tuple(observed)
        if any(not _is_int(value) for value in observed_values):
            raise TypeError("observed metadata entries must be ints")
        observed_tensor = torch.tensor(observed_values, dtype=torch.int64)
    except Exception:
        return _failed_check(expected_tensor)
    return _check_object(expected_tensor, observed_tensor)


def _safe_check(
    expected_fn: Callable[[], torch.Tensor], observed_fn: Callable[[], torch.Tensor]
) -> dict[str, Any]:
    try:
        expected = expected_fn()
    except Exception:
        return _failed_check()
    try:
        observed = observed_fn()
    except Exception:
        return _failed_check(expected)
    return _check_object(expected, observed)


def _attempt(fn: Callable[[], Any]) -> tuple[Any | None, BaseException | None]:
    try:
        return fn(), None
    except Exception as exc:
        return None, exc


def _oracle_entry(
    expected: torch.Tensor,
    observed: torch.Tensor,
    *,
    comparison: str,
    atol: float | None = None,
    rtol: float | None = None,
    tolerance_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    raw = raw_mismatch_stats(expected, observed)
    metrics = metric_fields(observed, expected)
    shape_match = bool(raw["shape_match"])
    dtype_match = bool(raw["dtype_match"])
    bitwise_equal = bool(raw["bitwise_equal"])
    if comparison == "raw_bit":
        return {
            "expected_shape": raw["expected_shape"],
            "observed_shape": raw["observed_shape"],
            "expected_dtype": raw["expected_dtype"],
            "observed_dtype": raw["observed_dtype"],
            "shape_match": shape_match,
            "dtype_match": dtype_match,
            "comparison": "raw_bit",
            "bitwise_equal": bitwise_equal,
            "mismatched_elements": raw["mismatched_elements"],
            "total_elements": raw["total_elements"],
            "first_flat_index": raw["first_flat_index"],
            "metrics": metrics,
            "tolerance": None,
            "within_tolerance": None,
            "passed": bool(shape_match and dtype_match and bitwise_equal),
        }
    if comparison != "within_tolerance":
        raise UlyssesSPError(f"unknown oracle comparison {comparison!r}")
    if atol is None or rtol is None:
        raise UlyssesSPError("within_tolerance oracle entry requires atol and rtol")
    within = within_tolerance(observed, expected, atol=atol, rtol=rtol)
    t_dtype = tolerance_dtype if tolerance_dtype is not None else expected.dtype
    return {
        "expected_shape": raw["expected_shape"],
        "observed_shape": raw["observed_shape"],
        "expected_dtype": raw["expected_dtype"],
        "observed_dtype": raw["observed_dtype"],
        "shape_match": shape_match,
        "dtype_match": dtype_match,
        "comparison": "within_tolerance",
        "bitwise_equal": bitwise_equal,
        "mismatched_elements": raw["mismatched_elements"],
        "total_elements": raw["total_elements"],
        "first_flat_index": raw["first_flat_index"],
        "metrics": metrics,
        "tolerance": {
            "dtype": dtype_name(t_dtype),
            "atol": float(atol),
            "rtol": float(rtol),
        },
        "within_tolerance": bool(within),
        "passed": bool(within and shape_match and dtype_match),
    }


def _oracle_case(
    fixture: Mapping[str, Any], entries: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    status = "passed" if all(e["passed"] for e in entries.values()) else "failed"
    return {"fixture": json_safe(dict(fixture)), "status": status, "tensors": dict(entries)}


def _tensor_fixture(
    out_shapes: Mapping[str, Sequence[int]], out_dtypes: Mapping[str, torch.dtype], **params: Any
) -> dict[str, Any]:
    seed = params.pop("seed", None)
    extra_shapes = params.pop("shapes", None)
    extra_dtypes = params.pop("dtypes", None)
    parameters = dict(params)
    if extra_shapes is not None:
        parameters["input_shapes"] = {k: list(v) for k, v in dict(extra_shapes).items()}
    if extra_dtypes is not None:
        parameters["input_dtypes"] = {
            k: (dtype_name(v) if isinstance(v, torch.dtype) else v)
            for k, v in dict(extra_dtypes).items()
        }
    return {
        "seed": seed,
        "shapes": {k: list(v) for k, v in out_shapes.items()},
        "dtypes": {k: dtype_name(v) for k, v in out_dtypes.items()},
        "parameters": json_safe(parameters),
    }


# ---------------------------------------------------------------------------
# GDN reference helpers and independent oracle
# ---------------------------------------------------------------------------


def _validate_gdn_common(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    scale: float,
    use_qk_l2norm: bool,
) -> tuple[int, int, int, int, float, bool]:
    for name, val in (
        ("num_k_heads", num_k_heads),
        ("num_v_heads", num_v_heads),
        ("key_dim", key_dim),
        ("value_dim", value_dim),
    ):
        _positive_int(val, name)
    if num_v_heads % num_k_heads:
        raise UlyssesSPError("num_v_heads must be divisible by num_k_heads")
    if not isinstance(use_qk_l2norm, bool):
        raise UlyssesSPError("use_qk_l2norm must be bool")
    resolved_scale = _scale_value(scale, default=key_dim**-0.5)
    _require_cpu_tensors(
        (
            ("mixed_qkv", mixed_qkv),
            ("a", a),
            ("b", b),
            ("A_log", A_log),
            ("dt_bias", dt_bias),
            ("state", state),
            ("indices", indices),
            ("cu_seqlens", cu_seqlens),
        )
    )
    try:
        contract = GDNContract(
            num_k_heads,
            num_v_heads,
            key_dim,
            value_dim,
            scale=resolved_scale,
            use_qk_l2norm=use_qk_l2norm,
        )
        contract.validate(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
    except (TypeError, ValueError) as exc:
        raise UlyssesSPError(str(exc)) from exc
    if mixed_qkv.shape[0] <= 0 or state.shape[0] <= 0:
        raise UlyssesSPError("mixed_qkv tokens and state blocks must be positive")
    return num_k_heads, num_v_heads, key_dim, value_dim, resolved_scale, use_qk_l2norm


def gdn_per_head_reference(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    hk, hv, k_dim, v_dim, resolved_scale, l2 = _validate_gdn_common(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        cu_seqlens,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )
    with single_thread_context():
        try:
            group = hv // hk
            outputs: list[torch.Tensor] = []
            states: list[torch.Tensor] = []
            q_width = hk * k_dim
            v_start = 2 * q_width
            for j in range(hv):
                kh = j // group
                mixed_h = torch.cat(
                    (
                        mixed_qkv[:, kh * k_dim : (kh + 1) * k_dim],
                        mixed_qkv[:, q_width + kh * k_dim : q_width + (kh + 1) * k_dim],
                        mixed_qkv[:, v_start + j * v_dim : v_start + (j + 1) * v_dim],
                    ),
                    dim=1,
                )
                contract = GDNContract(1, 1, k_dim, v_dim, scale=resolved_scale, use_qk_l2norm=l2)
                out_h, state_h = gated_delta_rule_sequence(
                    mixed_h,
                    a[:, j : j + 1],
                    b[:, j : j + 1],
                    A_log[j : j + 1],
                    dt_bias[j : j + 1],
                    state[:, j : j + 1],
                    indices,
                    cu_seqlens,
                    contract=contract,
                )
                outputs.append(out_h)
                states.append(state_h)
            output = torch.cat(outputs, dim=1).contiguous()
            state_out = torch.cat(states, dim=1).contiguous()
            return output, state_out
        except UlyssesSPError:
            raise
        except (TypeError, ValueError, RuntimeError) as exc:
            raise UlyssesSPError(str(exc)) from exc


def gdn_batched_reference(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    hk, hv, k_dim, v_dim, resolved_scale, l2 = _validate_gdn_common(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        cu_seqlens,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )
    with single_thread_context():
        try:
            contract = GDNContract(hk, hv, k_dim, v_dim, scale=resolved_scale, use_qk_l2norm=l2)
            return gated_delta_rule_sequence(
                mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens, contract=contract
            )
        except UlyssesSPError:
            raise
        except (TypeError, ValueError, RuntimeError) as exc:
            raise UlyssesSPError(str(exc)) from exc


def _chunked_sum_local(x: torch.Tensor) -> torch.Tensor:
    tail = x.shape[-1]
    if tail % _REDUCTION_CHUNK:
        x = torch.nn.functional.pad(x, (0, _REDUCTION_CHUNK - tail % _REDUCTION_CHUNK))
        tail = x.shape[-1]
    return x.reshape(*x.shape[:-1], tail // _REDUCTION_CHUNK, _REDUCTION_CHUNK).sum(-1).sum(-1)


def _softplus_local(x: torch.Tensor) -> torch.Tensor:
    small = x <= _SOFTPLUS_THRESHOLD
    safe = torch.where(small, x, torch.zeros_like(x))
    return torch.where(small, torch.log1p(torch.exp(safe)), x)


def _l2_local(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt(_chunked_sum_local(x * x) + 1e-6).unsqueeze(-1)


def _independent_gdn_loop(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    scale: float,
    use_qk_l2norm: bool,
    state_dtype: torch.dtype,
    round_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent recurrence loop; does not call production GDN helpers/ops."""
    tokens = mixed_qkv.shape[0]
    group = num_v_heads // num_k_heads
    q_width = num_k_heads * key_dim
    v_start = 2 * q_width
    boundaries = [int(x) for x in cu_seqlens.tolist()]
    out_bank = torch.zeros(
        tokens, num_v_heads, value_dim, dtype=mixed_qkv.dtype, device=mixed_qkv.device
    )
    state_bank = state.to(state_dtype).clone()
    for j in range(num_v_heads):
        kh = j // group
        a_exp = torch.exp(A_log[j : j + 1].float())
        bias = dt_bias[j : j + 1].float()
        for seq in range(len(indices)):
            start, end = boundaries[seq], boundaries[seq + 1]
            slot = int(indices[seq].item())
            h = state_bank[slot : slot + 1, j : j + 1].float().clone()
            carried = h
            for token in range(start, end):
                q_t = (
                    mixed_qkv[token : token + 1, kh * key_dim : (kh + 1) * key_dim]
                    .float()
                    .reshape(1, 1, key_dim)
                )
                k_t = (
                    mixed_qkv[
                        token : token + 1,
                        q_width + kh * key_dim : q_width + (kh + 1) * key_dim,
                    ]
                    .float()
                    .reshape(1, 1, key_dim)
                )
                v_t = (
                    mixed_qkv[
                        token : token + 1,
                        v_start + j * value_dim : v_start + (j + 1) * value_dim,
                    ]
                    .float()
                    .reshape(1, 1, value_dim)
                )
                if use_qk_l2norm:
                    q_t = _l2_local(q_t)
                    k_t = _l2_local(k_t)
                q_t = q_t * scale
                a_row = a[token : token + 1, j : j + 1].float()
                b_row = b[token : token + 1, j : j + 1].float()
                decay_factor = torch.stack(
                    [torch.exp(-a_exp * _softplus_local(row + bias)) for row in a_row]
                )
                beta = torch.stack([torch.sigmoid(row) for row in b_row])
                h = carried * decay_factor.unsqueeze(-1).unsqueeze(-1)
                k_sel = k_t
                v_sel = v_t - _chunked_sum_local(h * k_sel.unsqueeze(-2))
                v_sel = v_sel * beta.unsqueeze(-1)
                h = h + v_sel.unsqueeze(-1) * k_sel.unsqueeze(-2)
                o = _chunked_sum_local(h * q_t.unsqueeze(-2))
                out_bank[token, j] = o[0, 0]
                if round_state:
                    stored = h.to(state_dtype)
                    carried = stored.float()
                    if token == end - 1:
                        state_bank[slot, j] = stored[0, 0]
                else:
                    carried = h
                    if token == end - 1:
                        state_bank[slot, j] = h[0, 0].to(state_dtype)
    return out_bank.contiguous(), state_bank.contiguous()


def _mixed_qkv_from(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = q.shape[0]
    return torch.cat((q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1)), dim=1).contiguous()


def _make_one_token_fixture(hk: int, hv: int, k_dim: int, v_dim: int):
    q = torch.zeros(1, hk, k_dim, dtype=torch.float32, device="cpu")
    k = torch.zeros(1, hk, k_dim, dtype=torch.float32, device="cpu")
    for h in range(hk):
        q[0, h, h] = 1.0
        k[0, h, h] = 1.0
    v = torch.zeros(1, hv, v_dim, dtype=torch.float32, device="cpu")
    for j in range(hv):
        v[0, j, 0] = float(2 + 2 * (j // 2))
        v[0, j, 1] = float(3 + 2 * (j // 2))
    if hv % 4:
        for j in range(hv):
            v[0, j, 0] = float(2 + j)
            v[0, j, 1] = float(3 + j)
    mixed_qkv = _mixed_qkv_from(q, k, v)
    a = torch.zeros(1, hv, dtype=torch.float32, device="cpu")
    if hv <= 6:
        b_values = [math.log(x) for x in (3, 7, 5, 11, 13, 17)[:hv]]
    else:
        b_values = [math.log(3 + 2 * j) for j in range(hv)]
    b = torch.tensor([b_values], dtype=torch.float32, device="cpu")
    A_log = torch.zeros(hv, dtype=torch.float32, device="cpu")
    dt_bias = torch.zeros(hv, dtype=torch.float32, device="cpu")
    state = torch.zeros(1, hv, v_dim, k_dim, dtype=torch.float32, device="cpu")
    indices = torch.tensor([0], dtype=torch.int32, device="cpu")
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
    params = {
        "num_k_heads": hk,
        "num_v_heads": hv,
        "key_dim": k_dim,
        "value_dim": v_dim,
        "q": "one-hot unit q_h=k_h at dim h",
        "v": "distinct per-head vectors",
        "b": b_values,
    }
    return dict(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        indices=indices,
        cu_seqlens=cu_seqlens,
        q=q,
        k=k,
        v=v,
        params=params,
    )


def _seed37_fixture():
    gen = torch.Generator().manual_seed(37)
    kw = dict(generator=gen, dtype=torch.float32, device="cpu")
    A_log = torch.randn(4, **kw) * 0.5
    dt_bias = torch.randn(4, **kw) * 0.1
    initial_state = torch.randn(1, 4, 2, 2, **kw) * 0.2
    mixed_qkv = torch.randn(2, 16, **kw) * 0.2
    a = torch.randn(2, 4, **kw) * 0.3
    b = torch.randn(2, 4, **kw)
    indices = torch.tensor([0], dtype=torch.int32, device="cpu")
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32, device="cpu")
    return dict(
        A_log=A_log,
        dt_bias=dt_bias,
        state=initial_state,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        indices=indices,
        cu_seqlens=cu_seqlens,
    )


def _gen_fixture(
    seed: int,
    *,
    hk: int,
    hv: int,
    key_dim: int,
    value_dim: int,
    tokens: int,
    blocks: int,
    seq: tuple[int, ...],
    a_override: torch.Tensor | None = None,
):
    gen = torch.Generator().manual_seed(seed)
    kw = dict(generator=gen, dtype=torch.float32, device="cpu")
    A_log = torch.randn(hv, **kw) * 0.5
    dt_bias = torch.randn(hv, **kw) * 0.1
    state = torch.randn(blocks, hv, value_dim, key_dim, **kw) * 0.2
    width = 2 * hk * key_dim + hv * value_dim
    mixed_qkv = torch.randn(tokens, width, **kw) * 0.2
    a = a_override if a_override is not None else torch.randn(tokens, hv, **kw) * 0.3
    b = torch.randn(tokens, hv, **kw)
    indices = torch.arange(blocks, dtype=torch.int32, device="cpu")
    cu = [0]
    for s in seq:
        cu.append(cu[-1] + s)
    return dict(
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        indices=indices,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device="cpu"),
    )


@functools.lru_cache(maxsize=1)
def _gdn_oracle_self_check_cached() -> dict[str, Any]:
    cases: dict[str, Any] = {}
    env_case_params = {
        "two_token_fp32_state": {
            "helper": "gdn_per_head_reference",
            "per_call": [1, 1],
            "gate_shape": [1, 1],
        },
        "two_token_bf16_state": {
            "helper": "gdn_per_head_reference",
            "per_call": [1, 1],
            "gate_shape": [1, 1],
        },
    }
    # Closed-form one-token ratio-2 and ratio-3 cases.
    for name, hv in (("one_token_ratio2", 4), ("one_token_ratio3", 6)):
        fx = _make_one_token_fixture(2, hv, 2, 2)
        ref_out, ref_state = gdn_per_head_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=hv,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )
        beta = torch.sigmoid(fx["b"])
        group = hv // 2
        target_out = torch.zeros_like(ref_out)
        target_state = torch.zeros_like(ref_state)
        for j in range(hv):
            kh = j // group
            dot = torch.dot(fx["k"][0, kh], fx["q"][0, kh])
            vj_beta = fx["v"][0, j] * beta[0, j]
            target_out[0, j] = vj_beta * dot
            target_state[0, j] = torch.outer(vj_beta, fx["k"][0, kh])
        entries = {
            "output": _oracle_entry(
                target_out, ref_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                target_state, ref_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        }
        fixture = _tensor_fixture(
            {"output": target_out.shape, "state": target_state.shape},
            {"output": target_out.dtype, "state": target_state.dtype},
            seed=None,
            **fx["params"],
        )
        cases[name] = _oracle_case(fixture, entries)

    # Seed-37 FP32 and BF16-state cases.
    fx37 = _seed37_fixture()
    ref_out, ref_state = gdn_per_head_reference(
        fx37["mixed_qkv"],
        fx37["a"],
        fx37["b"],
        fx37["A_log"],
        fx37["dt_bias"],
        fx37["state"],
        fx37["indices"],
        fx37["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
    )
    ind_out, ind_state = _independent_gdn_loop(
        fx37["mixed_qkv"],
        fx37["a"],
        fx37["b"],
        fx37["A_log"],
        fx37["dt_bias"],
        fx37["state"],
        fx37["indices"],
        fx37["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
        state_dtype=torch.float32,
        round_state=True,
    )
    entries = {
        "output": _oracle_entry(
            ind_out, ref_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
        ),
        "state": _oracle_entry(
            ind_state, ref_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
        ),
    }
    fixture = _tensor_fixture(
        {"output": ind_out.shape, "state": ind_state.shape},
        {"output": ind_out.dtype, "state": ind_state.dtype},
        seed=37,
        activation_dtype="float32",
        state_dtype="float32",
        shapes={
            "A_log": [4],
            "dt_bias": [4],
            "initial_state": [1, 4, 2, 2],
            "mixed_qkv": [2, 16],
            "a": [2, 4],
            "b": [2, 4],
        },
        **env_case_params["two_token_fp32_state"],
    )
    cases["two_token_fp32_state"] = _oracle_case(fixture, entries)

    fx37_bf = dict(fx37)
    fx37_bf["state"] = fx37["state"].to(torch.bfloat16)
    ref_out_bf, ref_state_bf = gdn_per_head_reference(
        fx37_bf["mixed_qkv"],
        fx37_bf["a"],
        fx37_bf["b"],
        fx37_bf["A_log"],
        fx37_bf["dt_bias"],
        fx37_bf["state"],
        fx37_bf["indices"],
        fx37_bf["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
    )
    rounded_out, rounded_state = _independent_gdn_loop(
        fx37_bf["mixed_qkv"],
        fx37_bf["a"],
        fx37_bf["b"],
        fx37_bf["A_log"],
        fx37_bf["dt_bias"],
        fx37_bf["state"],
        fx37_bf["indices"],
        fx37_bf["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
        state_dtype=torch.bfloat16,
        round_state=True,
    )
    unrounded_out, unrounded_state = _independent_gdn_loop(
        fx37_bf["mixed_qkv"],
        fx37_bf["a"],
        fx37_bf["b"],
        fx37_bf["A_log"],
        fx37_bf["dt_bias"],
        fx37_bf["state"],
        fx37_bf["indices"],
        fx37_bf["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
        state_dtype=torch.bfloat16,
        round_state=False,
    )
    entries = {
        "output": _oracle_entry(
            rounded_out, ref_out_bf, comparison="within_tolerance", atol=1e-5, rtol=1e-4
        ),
        "state": _oracle_entry(rounded_state, ref_state_bf, comparison="raw_bit"),
    }
    fixture = _tensor_fixture(
        {"output": rounded_out.shape, "state": rounded_state.shape},
        {"output": rounded_out.dtype, "state": rounded_state.dtype},
        seed=37,
        activation_dtype="float32",
        state_dtype="bfloat16",
        shapes={
            "A_log": [4],
            "dt_bias": [4],
            "initial_state": [1, 4, 2, 2],
            "mixed_qkv": [2, 16],
            "a": [2, 4],
            "b": [2, 4],
        },
        **env_case_params["two_token_bf16_state"],
    )
    cases["two_token_bf16_state"] = _oracle_case(fixture, entries)
    discriminator_observed = not raw_bitwise_equal(unrounded_state, rounded_state)
    discriminators = {
        "rounding_discriminator": {
            "status": "passed" if discriminator_observed else "failed",
            "condition": "unrounded_fp32_carry_final_bf16_state_bits_differ_from_rounded",
            "observed": bool(discriminator_observed),
        }
    }

    # Packed multi-slot K=40.
    fx38 = _gen_fixture(38, hk=1, hv=2, key_dim=40, value_dim=4, tokens=2, blocks=2, seq=(1, 1))
    ref_out, ref_state = gdn_per_head_reference(
        fx38["mixed_qkv"],
        fx38["a"],
        fx38["b"],
        fx38["A_log"],
        fx38["dt_bias"],
        fx38["state"],
        fx38["indices"],
        fx38["cu_seqlens"],
        num_k_heads=1,
        num_v_heads=2,
        key_dim=40,
        value_dim=4,
        scale=0.25,
        use_qk_l2norm=False,
    )
    ind_out, ind_state = _independent_gdn_loop(
        fx38["mixed_qkv"],
        fx38["a"],
        fx38["b"],
        fx38["A_log"],
        fx38["dt_bias"],
        fx38["state"],
        fx38["indices"],
        fx38["cu_seqlens"],
        num_k_heads=1,
        num_v_heads=2,
        key_dim=40,
        value_dim=4,
        scale=0.25,
        use_qk_l2norm=False,
        state_dtype=torch.float32,
    )
    cases["packed_multislot_k40_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": ind_out.shape, "state": ind_state.shape},
            {"output": ind_out.dtype, "state": ind_state.dtype},
            seed=38,
            shapes={"mixed_qkv": [2, 88], "state": [2, 2, 4, 40]},
            sequence_lengths=[1, 1],
        ),
        {
            "output": _oracle_entry(
                ind_out, ref_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                ind_state, ref_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        },
    )

    # QK L2 norm + K!=V.
    fx39 = _gen_fixture(39, hk=2, hv=4, key_dim=4, value_dim=2, tokens=2, blocks=1, seq=(2,))
    ref_out, ref_state = gdn_per_head_reference(
        fx39["mixed_qkv"],
        fx39["a"],
        fx39["b"],
        fx39["A_log"],
        fx39["dt_bias"],
        fx39["state"],
        fx39["indices"],
        fx39["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=4,
        value_dim=2,
        scale=0.5,
        use_qk_l2norm=True,
    )
    ind_out, ind_state = _independent_gdn_loop(
        fx39["mixed_qkv"],
        fx39["a"],
        fx39["b"],
        fx39["A_log"],
        fx39["dt_bias"],
        fx39["state"],
        fx39["indices"],
        fx39["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=4,
        value_dim=2,
        scale=0.5,
        use_qk_l2norm=True,
        state_dtype=torch.float32,
    )
    cases["qk_l2norm_kv_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": ind_out.shape, "state": ind_state.shape},
            {"output": ind_out.dtype, "state": ind_state.dtype},
            seed=39,
            shapes={"mixed_qkv": [2, 24], "state": [1, 4, 2, 4]},
        ),
        {
            "output": _oracle_entry(
                ind_out, ref_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                ind_state, ref_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        },
    )

    # Softplus threshold branch.
    fx40 = _gen_fixture(40, hk=2, hv=4, key_dim=2, value_dim=2, tokens=1, blocks=1, seq=(1,))
    fx40["a"] = torch.tensor([[25.0, -25.0, 20.5, 0.0]], dtype=torch.float32, device="cpu")
    ref_out, ref_state = gdn_per_head_reference(
        fx40["mixed_qkv"],
        fx40["a"],
        fx40["b"],
        fx40["A_log"],
        fx40["dt_bias"],
        fx40["state"],
        fx40["indices"],
        fx40["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
    )
    ind_out, ind_state = _independent_gdn_loop(
        fx40["mixed_qkv"],
        fx40["a"],
        fx40["b"],
        fx40["A_log"],
        fx40["dt_bias"],
        fx40["state"],
        fx40["indices"],
        fx40["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
        state_dtype=torch.float32,
    )
    cases["softplus_threshold_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": ind_out.shape, "state": ind_state.shape},
            {"output": ind_out.dtype, "state": ind_state.dtype},
            seed=40,
            a=[25.0, -25.0, 20.5, 0.0],
        ),
        {
            "output": _oracle_entry(
                ind_out, ref_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                ind_state, ref_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        },
    )

    # Degenerate actual-geometry one-token case.
    hk, hv, k_dim, v_dim = 16, 32, 128, 128
    fx_geom = _make_one_token_fixture(hk, hv, k_dim, v_dim)
    ref_out, ref_state = gdn_per_head_reference(
        fx_geom["mixed_qkv"],
        fx_geom["a"],
        fx_geom["b"],
        fx_geom["A_log"],
        fx_geom["dt_bias"],
        fx_geom["state"],
        fx_geom["indices"],
        fx_geom["cu_seqlens"],
        num_k_heads=hk,
        num_v_heads=hv,
        key_dim=k_dim,
        value_dim=v_dim,
        scale=1.0,
        use_qk_l2norm=False,
    )
    beta = torch.sigmoid(fx_geom["b"])
    target_out = torch.zeros_like(ref_out)
    target_state = torch.zeros_like(ref_state)
    for j in range(hv):
        kh = j // 2
        target_out[0, j] = fx_geom["v"][0, j] * beta[0, j]
        target_state[0, j] = torch.outer(fx_geom["v"][0, j] * beta[0, j], fx_geom["k"][0, kh])
    cases["actual_geometry_one_token_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": target_out.shape, "state": target_state.shape},
            {"output": target_out.dtype, "state": target_state.dtype},
            seed=None,
            shapes={"mixed_qkv": [1, 8192], "state": [1, 32, 128, 128]},
        ),
        {
            "output": _oracle_entry(
                target_out, ref_out, comparison="within_tolerance", atol=1e-5, rtol=1e-4
            ),
            "state": _oracle_entry(
                target_state, ref_state, comparison="within_tolerance", atol=1e-5, rtol=1e-4
            ),
        },
    )

    # Nondegenerate actual-geometry two-token case.
    fx42 = _gen_fixture(42, hk=16, hv=32, key_dim=128, value_dim=128, tokens=2, blocks=1, seq=(2,))
    ref_out, ref_state = gdn_per_head_reference(
        fx42["mixed_qkv"],
        fx42["a"],
        fx42["b"],
        fx42["A_log"],
        fx42["dt_bias"],
        fx42["state"],
        fx42["indices"],
        fx42["cu_seqlens"],
        num_k_heads=16,
        num_v_heads=32,
        key_dim=128,
        value_dim=128,
        scale=128**-0.5,
        use_qk_l2norm=True,
    )
    ind_out, ind_state = _independent_gdn_loop(
        fx42["mixed_qkv"],
        fx42["a"],
        fx42["b"],
        fx42["A_log"],
        fx42["dt_bias"],
        fx42["state"],
        fx42["indices"],
        fx42["cu_seqlens"],
        num_k_heads=16,
        num_v_heads=32,
        key_dim=128,
        value_dim=128,
        scale=128**-0.5,
        use_qk_l2norm=True,
        state_dtype=torch.float32,
    )
    cases["actual_geometry_two_token_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": ind_out.shape, "state": ind_state.shape},
            {"output": ind_out.dtype, "state": ind_state.dtype},
            seed=42,
            shapes={"mixed_qkv": [2, 8192], "state": [1, 32, 128, 128]},
            scale=float(128**-0.5),
            use_qk_l2norm=True,
        ),
        {
            "output": _oracle_entry(
                ind_out, ref_out, comparison="within_tolerance", atol=1e-5, rtol=1e-4
            ),
            "state": _oracle_entry(
                ind_state, ref_state, comparison="within_tolerance", atol=1e-5, rtol=1e-4
            ),
        },
    )

    # Batched-reference oracle cases.
    fx1 = _make_one_token_fixture(2, 4, 2, 2)
    b_out, b_state = gdn_batched_reference(
        fx1["mixed_qkv"],
        fx1["a"],
        fx1["b"],
        fx1["A_log"],
        fx1["dt_bias"],
        fx1["state"],
        fx1["indices"],
        fx1["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
    )
    beta1 = torch.sigmoid(fx1["b"])
    target_out = torch.zeros_like(b_out)
    target_state = torch.zeros_like(b_state)
    for j in range(4):
        kh = j // 2
        target_out[0, j] = fx1["v"][0, j] * beta1[0, j]
        target_state[0, j] = torch.outer(fx1["v"][0, j] * beta1[0, j], fx1["k"][0, kh])
    cases["batched_one_token_ratio2"] = _oracle_case(
        _tensor_fixture(
            {"output": target_out.shape, "state": target_state.shape},
            {"output": b_out.dtype, "state": b_state.dtype},
            seed=None,
            helper="gdn_batched_reference",
            per_call=[2, 4],
            gate_shape=[1, 4],
        ),
        {
            "output": _oracle_entry(
                target_out, b_out, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                target_state, b_state, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        },
    )
    b_out37, b_state37 = gdn_batched_reference(
        fx37["mixed_qkv"],
        fx37["a"],
        fx37["b"],
        fx37["A_log"],
        fx37["dt_bias"],
        fx37["state"],
        fx37["indices"],
        fx37["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
    )
    ind_out37, ind_state37 = _independent_gdn_loop(
        fx37["mixed_qkv"],
        fx37["a"],
        fx37["b"],
        fx37["A_log"],
        fx37["dt_bias"],
        fx37["state"],
        fx37["indices"],
        fx37["cu_seqlens"],
        num_k_heads=2,
        num_v_heads=4,
        key_dim=2,
        value_dim=2,
        scale=1.0,
        use_qk_l2norm=False,
        state_dtype=torch.float32,
    )
    cases["batched_two_token_fp32_state"] = _oracle_case(
        _tensor_fixture(
            {"output": ind_out37.shape, "state": ind_state37.shape},
            {"output": b_out37.dtype, "state": b_state37.dtype},
            seed=37,
            helper="gdn_batched_reference",
            per_call=[2, 4],
            gate_shape=[1, 4],
        ),
        {
            "output": _oracle_entry(
                ind_out37, b_out37, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
            "state": _oracle_entry(
                ind_state37, b_state37, comparison="within_tolerance", atol=1e-6, rtol=1e-5
            ),
        },
    )
    all_passed = all(case["status"] == "passed" for case in cases.values()) and all(
        d["status"] == "passed" for d in discriminators.values()
    )
    return {
        "status": "passed" if all_passed else "failed",
        "cases": cases,
        "discriminators": discriminators,
    }


def _gdn_oracle_self_check() -> dict[str, Any]:
    with _harness_numeric_context():
        return copy.deepcopy(_gdn_oracle_self_check_cached())


# ---------------------------------------------------------------------------
# QSA reference helpers and independent oracle
# ---------------------------------------------------------------------------


def qsa_geometry_reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    document_lengths: Sequence[int],
    causal: bool = True,
    scale: float | None = None,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense causal strict attention per document (CPU stand-in for QW4-24)."""
    if not isinstance(causal, bool):
        raise UlyssesSPError("causal must be bool")
    docs = _as_tuple(document_lengths, "document_lengths")
    if not docs:
        raise UlyssesSPError("document_lengths must be nonempty")
    total = 0
    for length in docs:
        if not _is_int(length) or length <= 0:
            raise UlyssesSPError("document_lengths must contain positive ints")
        if length > 2048:
            raise UlyssesSPError("per-document length must be <= 2048")
        total += length
    if total > 2048:
        raise UlyssesSPError("total token count must be <= 2048")
    if isinstance(scale, (bool,)) or (scale is not None and not isinstance(scale, (int, float))):
        raise UlyssesSPError("scale must be a positive finite real or None")
    if scale is not None and (not math.isfinite(float(scale)) or float(scale) <= 0):
        raise UlyssesSPError("scale must be a positive finite real or None")
    if output_dtype is not None and output_dtype not in _ACT_DTYPES:
        raise UlyssesSPError("output_dtype must be FP32/BF16/FP16 or None")
    _require_cpu_tensors((("q", q), ("k", k), ("v", v)))
    if any(not isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise UlyssesSPError("q/k/v must be Tensors")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise UlyssesSPError("q/k/v must be 3-D token-major tensors")
    tokens, hq, dim = q.shape
    if tokens != total:
        raise UlyssesSPError("q token count must equal sum(document_lengths)")
    if hq <= 0 or dim <= 0 or k.shape[1] <= 0:
        raise UlyssesSPError("head counts and head_dim must be positive")
    if k.shape[0] != tokens or v.shape[0] != tokens or k.shape[2] != dim or v.shape[2] != dim:
        raise UlyssesSPError("q/k/v token counts and head_dim must match")
    if v.shape[1] != k.shape[1]:
        raise UlyssesSPError("k/v head counts must match")
    if hq % k.shape[1]:
        raise UlyssesSPError("Hq must be divisible by Hkv")
    if q.dtype not in _ACT_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise UlyssesSPError("q/k/v must share one FP32/BF16/FP16 dtype")
    if k.device != q.device or v.device != q.device:
        raise UlyssesSPError("q/k/v must share one exact device")
    resolved_out = output_dtype if output_dtype is not None else q.dtype
    with single_thread_context():
        try:
            op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
            outs: list[torch.Tensor] = []
            lses: list[torch.Tensor] = []
            start = 0
            for length in docs:
                end = start + length
                qb = q[start:end].transpose(0, 1).unsqueeze(0).contiguous()
                kb = k[start:end].transpose(0, 1).unsqueeze(0).contiguous()
                vb = v[start:end].transpose(0, 1).unsqueeze(0).contiguous()
                out_b, lse_b = op.forward_with_lse(
                    qb,
                    kb,
                    vb,
                    causal=causal,
                    scale=None if scale is None else float(scale),
                    cp_world_size=1,
                    output_dtype=resolved_out,
                )
                outs.append(out_b.squeeze(0).transpose(0, 1).contiguous())
                lses.append(lse_b.squeeze(0).transpose(0, 1).contiguous())
                start = end
            return (
                torch.cat(outs, dim=0).to(resolved_out).contiguous(),
                torch.cat(lses, dim=0).to(torch.float32).contiguous(),
            )
        except UlyssesSPError:
            raise
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as exc:
            raise UlyssesSPError(str(exc)) from exc


def _naive_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    document_lengths: Sequence[int],
    *,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hq, hkv = q.shape[1], k.shape[1]
    group = hq // hkv
    resolved_scale = float(scale) if scale is not None else float(q.shape[2] ** -0.5)
    outs = []
    lses = []
    start = 0
    for length in document_lengths:
        end = start + length
        qd = q[start:end].to(torch.float64)
        kd = k[start:end].to(torch.float64).repeat_interleave(group, dim=1)
        vd = v[start:end].to(torch.float64).repeat_interleave(group, dim=1)
        scores = torch.einsum("shd,thd->hst", qd, kd) * resolved_scale
        if causal:
            mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=q.device), diagonal=1
            )
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hst,thd->shd", probs, vd)
        outs.append(out.to(q.dtype))
        lses.append(lse.transpose(0, 1).to(torch.float32))
        start = end
    return torch.cat(outs, dim=0), torch.cat(lses, dim=0)


@functools.lru_cache(maxsize=1)
def _qsa_oracle_self_check_cached() -> dict[str, Any]:
    cases: dict[str, Any] = {}
    gen35 = torch.Generator().manual_seed(35)
    kw = dict(generator=gen35, dtype=torch.float32, device="cpu")
    q35 = torch.randn(5, 4, 8, **kw) * 0.5
    k35 = torch.randn(5, 2, 8, **kw) * 0.5
    v35 = torch.randn(5, 2, 8, **kw) * 0.5
    for case, dtype, atol, rtol in (
        ("fp32", torch.float32, 1e-5, 1e-5),
        ("bf16", torch.bfloat16, 1e-3, 1.6e-2),
        ("fp16", torch.float16, 1e-3, 1e-2),
    ):
        qd, kd, vd = q35.to(dtype), k35.to(dtype), v35.to(dtype)
        out, lse = qsa_geometry_reference_attention(
            qd, kd, vd, document_lengths=(2, 3), output_dtype=dtype
        )
        tgt_out, tgt_lse = _naive_attention(qd, kd, vd, (2, 3))
        cases[case] = _oracle_case(
            _tensor_fixture(
                {"output": out.shape, "lse": lse.shape},
                {"output": out.dtype, "lse": lse.dtype},
                seed=35,
                document_lengths=[2, 3],
                hq=4,
                hkv=2,
                dim=8,
                input_dtype=dtype_name(dtype),
                scale="D**-0.5",
            ),
            {
                "output": _oracle_entry(
                    tgt_out, out, comparison="within_tolerance", atol=atol, rtol=rtol
                ),
                "lse": _oracle_entry(
                    tgt_lse, lse, comparison="within_tolerance", atol=1e-5, rtol=1e-5
                ),
            },
        )
    gen36 = torch.Generator().manual_seed(36)
    kw = dict(generator=gen36, dtype=torch.float32, device="cpu")
    q36 = torch.randn(2, 16, 256, **kw) * 0.5
    k36 = torch.randn(2, 2, 256, **kw) * 0.5
    v36 = torch.randn(2, 2, 256, **kw) * 0.5
    for case, dtype, atol, rtol in (
        ("actual_geometry_fp32", torch.float32, 1e-5, 1e-5),
        ("actual_geometry_bf16", torch.bfloat16, 1e-3, 1.6e-2),
        ("actual_geometry_fp16", torch.float16, 1e-3, 1e-2),
    ):
        qd, kd, vd = q36.to(dtype), k36.to(dtype), v36.to(dtype)
        out, lse = qsa_geometry_reference_attention(
            qd, kd, vd, document_lengths=(2,), output_dtype=dtype
        )
        tgt_out, tgt_lse = _naive_attention(qd, kd, vd, (2,))
        cases[case] = _oracle_case(
            _tensor_fixture(
                {"output": out.shape, "lse": lse.shape},
                {"output": out.dtype, "lse": lse.dtype},
                seed=36,
                document_lengths=[2],
                hq=16,
                hkv=2,
                dim=256,
                input_dtype=dtype_name(dtype),
                scale="256**-0.5",
            ),
            {
                "output": _oracle_entry(
                    tgt_out, out, comparison="within_tolerance", atol=atol, rtol=rtol
                ),
                "lse": _oracle_entry(
                    tgt_lse, lse, comparison="within_tolerance", atol=1e-5, rtol=1e-5
                ),
            },
        )
    gen41 = torch.Generator().manual_seed(41)
    kw = dict(generator=gen41, dtype=torch.float32, device="cpu")
    q41 = torch.randn(5, 4, 8, **kw) * 0.5
    k41 = torch.randn(5, 1, 8, **kw) * 0.5
    v41 = torch.randn(5, 1, 8, **kw) * 0.5
    out, lse = qsa_geometry_reference_attention(
        q41, k41, v41, document_lengths=(2, 3), output_dtype=torch.float32
    )
    tgt_out, tgt_lse = _naive_attention(q41, k41, v41, (2, 3))
    cases["reduced_hkv1_fp32"] = _oracle_case(
        _tensor_fixture(
            {"output": out.shape, "lse": lse.shape},
            {"output": out.dtype, "lse": lse.dtype},
            seed=41,
            document_lengths=[2, 3],
            hq=4,
            hkv=1,
            dim=8,
            input_dtype="float32",
            scale="D**-0.5",
        ),
        {
            "output": _oracle_entry(
                tgt_out, out, comparison="within_tolerance", atol=1e-5, rtol=1e-5
            ),
            "lse": _oracle_entry(tgt_lse, lse, comparison="within_tolerance", atol=1e-5, rtol=1e-5),
        },
    )
    all_passed = all(case["status"] == "passed" for case in cases.values())
    return {"status": "passed" if all_passed else "failed", "cases": cases, "discriminators": {}}


def _qsa_oracle_self_check() -> dict[str, Any]:
    with _harness_numeric_context():
        return copy.deepcopy(_qsa_oracle_self_check_cached())


# ---------------------------------------------------------------------------
# Environment/fixture helpers
# ---------------------------------------------------------------------------


def _cpu_capability() -> str:
    try:
        return str(torch.backends.cpu.get_cpu_capability())
    except Exception:
        return "unknown"


def _environment(ambient_threads: int) -> dict[str, Any]:
    return {
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": sys.platform if sys.platform != "linux" else "linux",
        "cpu_capability": _cpu_capability(),
        "byteorder": sys.byteorder,
        "env_aten_cpu_capability": os.environ.get("ATEN_CPU_CAPABILITY"),
        "ambient_torch_num_threads": ambient_threads,
        "execution_torch_num_threads": torch.get_num_threads(),
    }


def _hash_tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def _fixture_hash(
    metadata: Mapping[str, Any],
    ordered_tensors: Sequence[tuple[str, torch.Tensor]],
) -> str:
    meta_bytes = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    chunks = [meta_bytes]
    for _, tensor in ordered_tensors:
        chunks.append(_hash_tensor_bytes(tensor))
    return hashlib.sha256(b"".join(chunks)).hexdigest()


def _descriptor(name: str, tensor: torch.Tensor) -> dict[str, Any]:
    return {"name": name, "shape": list(tensor.shape), "dtype": dtype_name(tensor.dtype)}


def _rank_bounds(shard_lengths: Sequence[int]) -> list[tuple[int, int]]:
    bounds = []
    start = 0
    for length in shard_lengths:
        bounds.append((start, start + length))
        start += length
    return bounds


def _head_slice_range(num_heads: int, sp_size: int, rank: int) -> tuple[int, int]:
    local = num_heads // sp_size
    return rank * local, rank * local + local


def _make_report(
    *,
    op: str,
    claim_scope: str,
    topology: UlyssesSPTopology,
    run_params: Mapping[str, Any],
    environment: Mapping[str, Any],
    fixture: Mapping[str, Any],
    self_checks: Mapping[str, Any],
    checks: Mapping[str, Any],
    diagnostic: Any,
    indexer_sp_policy: str | None,
    status: str,
    notes: Sequence[str],
) -> dict[str, Any]:
    report = {
        "schema_version": "qw4_33_ulysses_sp_equivalence/v1",
        "op": op,
        "claim_scope": claim_scope,
        "exchange_execution": "in_process_simulation",
        "topology": {
            "sp_size": topology.sp_size,
            "shard_lengths": list(topology.shard_lengths),
            "total_tokens": topology.total_tokens,
        },
        "run_params": dict(run_params),
        "environment": dict(environment),
        "fixture": dict(fixture),
        "self_checks": dict(self_checks),
        "checks": dict(checks),
        "diagnostic": diagnostic,
        "indexer_sp_policy": indexer_sp_policy,
        "status": status,
        "notes": list(notes),
    }
    return json_safe(report)


# ---------------------------------------------------------------------------
# QSA harness
# ---------------------------------------------------------------------------


def run_qwen4_qsa_sp_equivalence(
    *,
    sp_size: int = 1,
    shard_lengths: Sequence[int] | None = None,
    document_lengths: Sequence[int] = (4, 4),
    activation_dtype: torch.dtype = torch.bfloat16,
    seed: int = 34,
) -> dict[str, Any]:
    if not _is_int(sp_size) or sp_size not in (1, 2):
        raise UlyssesSPError("sp_size must be 1 or 2 for the QSA harness")
    seed = _seed_value(seed)
    activation_dtype = _canonical_dtype(activation_dtype, _ACT_DTYPES, "activation_dtype")
    docs = _as_tuple(document_lengths, "document_lengths")
    if not docs:
        raise UlyssesSPError("document_lengths must be nonempty")
    for length in docs:
        if not _is_int(length) or length <= 0 or length > 2048:
            raise UlyssesSPError("document_lengths must be positive ints <= 2048")
    total = sum(docs)
    if total > 2048:
        raise UlyssesSPError("total tokens must be <= 2048")
    if shard_lengths is None:
        if total % sp_size:
            raise UlyssesSPError("equal shards require total tokens divisible by sp_size")
        shards = tuple([total // sp_size] * sp_size)
    else:
        shards = _as_tuple(shard_lengths, "shard_lengths")
        if len(shards) != sp_size or any(not _is_int(v) or v < 0 for v in shards):
            raise UlyssesSPError("shard_lengths must have sp_size nonnegative ints")
        if sum(shards) != total:
            raise UlyssesSPError("shard_lengths must sum to total tokens")
    topology = UlyssesSPTopology(sp_size=sp_size, sp_rank=0, shard_lengths=shards)
    layout = Qwen4QSASPLayout(topology, dense_proxy=True)
    layout.require_supported()
    bounds = _rank_bounds(shards)

    with _harness_numeric_context() as ambient_threads:
        environment = _environment(ambient_threads)
        gen = torch.Generator().manual_seed(seed)
        kw = dict(generator=gen, dtype=torch.float32, device="cpu")
        q = torch.randn(total, 16, 256, **kw) * 0.1
        k = torch.randn(total, 2, 256, **kw) * 0.1
        v = torch.randn(total, 2, 256, **kw) * 0.1
        q = q.to(activation_dtype).contiguous()
        k = k.to(activation_dtype).contiguous()
        v = v.to(activation_dtype).contiguous()
        fixture_meta = {
            "seed": seed,
            "document_lengths": list(docs),
            "activation_dtype": dtype_name(activation_dtype),
            "tensor_descriptors": [_descriptor("q", q), _descriptor("k", k), _descriptor("v", v)],
        }
        fixture = {
            "generator": (
                "one CPU torch.Generator stream seed; " "FP32 randn*0.1 order q,k,v then cast"
            ),
            "seed": seed,
            "document_lengths": list(docs),
            "activation_dtype": dtype_name(activation_dtype),
            "sha256": _fixture_hash(fixture_meta, [("q", q), ("k", k), ("v", v)]),
        }
        self_checks = {"qsa_oracle": _qsa_oracle_self_check()}
        checks: dict[str, Any] = {}
        failed_checks: list[str] = []
        head_metrics: dict[int, dict[str, Any]] = {}
        sp1_out, sp1_lse = qsa_geometry_reference_attention(
            q, k, v, document_lengths=docs, output_dtype=activation_dtype
        )
        per_rank_inputs = [
            (q[start:end].contiguous(), k[start:end].contiguous(), v[start:end].contiguous())
            for start, end in bounds
        ]
        local_exchanged = layout.simulate_to_head_sharded(per_rank_inputs)
        local_outputs: list[torch.Tensor] = []
        local_lses: list[torch.Tensor] = []
        for rank in range(sp_size):
            start, end = bounds[rank]
            for role_idx, (role_name, full_t) in enumerate((("q", q), ("k", k), ("v", v))):
                name = f"r{rank}.step1.control.ownership.input.{role_name}"
                expected_input = full_t.narrow(0, start, end - start).contiguous()
                observed_input = per_rank_inputs[rank][role_idx]
                check = _check_object(expected_input, observed_input)
                checks[name] = check
                if check["status"] == "failed":
                    failed_checks.append(name)
            ex_q, ex_k, ex_v = local_exchanged[rank]
            q_hs, q_he = _head_slice_range(16, sp_size, rank)
            k_hs, k_he = _head_slice_range(2, sp_size, rank)
            for role_name, expected, observed in (
                ("q", q[:, q_hs:q_he].contiguous(), ex_q),
                ("k", k[:, k_hs:k_he].contiguous(), ex_k),
                ("v", v[:, k_hs:k_he].contiguous(), ex_v),
            ):
                name = f"r{rank}.step1.control.ownership.head_sharded.{role_name}"
                check = _check_object(expected, observed)
                checks[name] = check
                if check["status"] == "failed":
                    failed_checks.append(name)
            # expected_token_bounds control: explicit bounds vs topology token_range cross-check.
            tb_name = f"r{rank}.step1.control.expected_token_bounds"
            topo_start, topo_end = topology.token_range(rank)
            if (start, end) != (topo_start, topo_end):
                tb_check = _check_object(
                    q.narrow(0, start, end - start).contiguous(),
                    q.narrow(0, topo_start, topo_end - topo_start).contiguous(),
                )
                tb_check["status"] = "failed"
            else:
                tb_check = _check_object(
                    q.narrow(0, start, end - start).contiguous(),
                    q.narrow(0, topo_start, topo_end - topo_start).contiguous(),
                )
            checks[tb_name] = tb_check
            if checks[tb_name]["status"] == "failed":
                failed_checks.append(tb_name)
            # Local geometry strict attention (direct SP1 slice vs post-exchange).
            local_hq = 16 // sp_size
            local_hkv = 2 // sp_size
            out_a, lse_a = qsa_geometry_reference_attention(
                q[:, q_hs:q_he].contiguous(),
                k[:, k_hs:k_he].contiguous(),
                v[:, k_hs:k_he].contiguous(),
                document_lengths=docs,
                output_dtype=activation_dtype,
            )
            out_b, lse_b = qsa_geometry_reference_attention(
                ex_q, ex_k, ex_v, document_lengths=docs, output_dtype=activation_dtype
            )
            # The local heads may be 0 for zero-token ranks but heads positive for SP2.
            del local_hq, local_hkv
            for suffix, expected, observed in (
                ("no_exchange_output", out_a, out_b),
                ("no_exchange_lse", lse_a, lse_b),
            ):
                name = f"r{rank}.step1.control.{suffix}"
                check = _check_object(expected, observed)
                checks[name] = check
                if check["status"] == "failed":
                    failed_checks.append(name)
            local_outputs.append(out_b)
            local_lses.append(lse_b)
            # arithmetic head-slice comparisons
            exp_head_out = sp1_out[:, q_hs:q_he].contiguous()
            exp_head_lse = sp1_lse[:, q_hs:q_he].contiguous()
            out_name = f"r{rank}.step1.output.head_sharded"
            lse_name = f"r{rank}.step1.lse.head_sharded"
            out_check = _check_object(exp_head_out, out_b)
            lse_check = _check_object(exp_head_lse, lse_b)
            checks[out_name] = out_check
            checks[lse_name] = lse_check
            if out_check["status"] == "failed":
                failed_checks.append(out_name)
            if lse_check["status"] == "failed":
                failed_checks.append(lse_name)
            head_metrics[rank] = {
                "output": metric_fields(out_b, exp_head_out),
                "lse": metric_fields(lse_b, exp_head_lse),
                "output_failed": out_check["status"] == "failed",
                "lse_failed": lse_check["status"] == "failed",
            }
        restored = layout.simulate_to_sequence_sharded(local_outputs)
        for rank in range(sp_size):
            start, end = bounds[rank]
            expected_restore = torch.cat(
                [local_outputs[src][start:end] for src in range(sp_size)],
                dim=1,
            ).contiguous()
            rt_name = f"r{rank}.step1.control.exchange_roundtrip.output"
            rt_check = _check_object(expected_restore, restored[rank])
            checks[rt_name] = rt_check
            if rt_check["status"] == "failed":
                failed_checks.append(rt_name)
            seq_name = f"r{rank}.step1.output.sequence_shard"
            seq_check = _check_object(sp1_out[start:end].contiguous(), restored[rank])
            checks[seq_name] = seq_check
            if seq_check["status"] == "failed":
                failed_checks.append(seq_name)

        oracle_failed = self_checks["qsa_oracle"]["status"] != "passed"
        failing_cases = [
            name
            for name, case in self_checks["qsa_oracle"]["cases"].items()
            if case["status"] != "passed"
        ]
        failing_tensors = []
        for cname in failing_cases:
            for tname, entry in self_checks["qsa_oracle"]["cases"][cname]["tensors"].items():
                if not entry["passed"]:
                    failing_tensors.append(f"{cname}.{tname}")
        failing_controls = [name for name in failed_checks if ".control." in name]
        failing_arith = [
            name
            for name in failed_checks
            if name.endswith(".output.head_sharded") or name.endswith(".lse.head_sharded")
        ]
        failing_other = [
            name
            for name in failed_checks
            if name not in failing_controls and name not in failing_arith
        ]
        env_diag = {
            "cpu_capability": environment["cpu_capability"],
            "ambient_torch_num_threads": environment["ambient_torch_num_threads"],
            "execution_torch_num_threads": environment["execution_torch_num_threads"],
        }
        notes = [
            "exchange_simulated_in_process_no_collective_ran",
            "qsa_dense_causal_standin_differs_from_sparse_arithmetic_and_order",
            "qsa_document_and_total_caps_2048_conservative",
            (
                "unverified_dependencies:qk_norm,mrope,fp4_roundtrip,"
                "output_gate,qsa_sparse_attention,head_local_gqa_mapping"
            ),
            "gloo_wrapper_crosscheck_reference",
        ]
        diagnostic: dict[str, Any] | None = None
        if oracle_failed:
            diagnostic = {
                "status": "oracle_failure",
                "failing_cases": failing_cases,
                "failing_tensors": failing_tensors,
                "failing_discriminators": [],
                **env_diag,
            }
        elif failing_controls:
            diagnostic = {
                "status": "control_failure",
                "failing_controls": failing_controls,
                "checks": {name: checks[name] for name in failing_controls},
                **env_diag,
            }
        elif failing_arith:
            ranks_failed = {
                f"r{rank}": {
                    "output": head_metrics[rank]["output"],
                    "lse": head_metrics[rank]["lse"],
                }
                for rank in range(sp_size)
                if head_metrics[rank]["output_failed"] or head_metrics[rank]["lse_failed"]
            }
            diagnostic = {
                "status": "unexpected_drift",
                "failing_checks": failed_checks,
                "ranks": ranks_failed,
                **env_diag,
            }
            notes.append("qsa_head_slice_invariance_not_established_on_dispatch")
        elif failing_other or failed_checks:
            failing = failed_checks
            diagnostic = {
                "status": "output_mismatch",
                "failing_checks": failing,
                "checks": {name: checks[name] for name in failing},
                **env_diag,
            }
        status = (
            "passed"
            if not any(c["status"] == "failed" for c in checks.values())
            and self_checks["qsa_oracle"]["status"] == "passed"
            and diagnostic is None
            else "failed"
        )
        return _make_report(
            op="qsa",
            claim_scope=(
                "qsa_dense_causal_reference" if sp_size == 1 else "qsa_dense_causal_exchange_proxy"
            ),
            topology=topology,
            run_params={
                "document_lengths": list(docs),
                "shard_lengths": list(shards),
                "activation_dtype": dtype_name(activation_dtype),
                "seed": seed,
            },
            environment=environment,
            fixture=fixture,
            self_checks=self_checks,
            checks=checks,
            diagnostic=diagnostic,
            indexer_sp_policy="not_applicable" if sp_size == 1 else "unsupported_pending_qw4_22_23",
            status=status,
            notes=notes,
        )


# ---------------------------------------------------------------------------
# GDN harness
# ---------------------------------------------------------------------------


def _gdn_unpack(
    mixed_qkv: torch.Tensor, hk: int, hv: int, k_dim: int, v_dim: int, activation_dtype: torch.dtype
):
    tokens = mixed_qkv.shape[0]
    q = mixed_qkv[:, : hk * k_dim].reshape(tokens, hk, k_dim)
    k = mixed_qkv[:, hk * k_dim : 2 * hk * k_dim].reshape(tokens, hk, k_dim)
    v = mixed_qkv[:, 2 * hk * k_dim :].reshape(tokens, hv, v_dim)
    return q, k, v


def _pack_local(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = q.shape[0]
    return torch.cat((q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1)), dim=1).contiguous()


def _independent_gdn_rank_geometry(
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    sp_size: int,
    rank: int,
    channel_order: Sequence[str],
) -> dict[str, Any]:
    """Compute expected GDN ownership from global geometry without layout helpers.

    This deliberately does not touch ``GDNHeadSlicing`` or the layout under test:
    wrong Q/K channel ranges, wrong ranks, wrong offsets or ignored channel order
    must fail the harness controls.
    """
    if not _is_int(sp_size) or sp_size <= 0 or not _is_int(rank) or not (0 <= rank < sp_size):
        raise UlyssesSPError("invalid independent GDN geometry rank/sp_size")
    for name, value in (
        ("num_k_heads", num_k_heads),
        ("num_v_heads", num_v_heads),
        ("key_dim", key_dim),
        ("value_dim", value_dim),
    ):
        _positive_int(value, name)
    if num_v_heads % num_k_heads:
        raise UlyssesSPError("num_v_heads must be divisible by num_k_heads")
    order = _validate_channel_order_for_harness(channel_order)
    local_k_heads = num_k_heads // sp_size
    local_v_heads = num_v_heads // sp_size
    group_totals = {
        "q": num_k_heads * key_dim,
        "k": num_k_heads * key_dim,
        "v": num_v_heads * value_dim,
    }
    if any(total % sp_size for total in group_totals.values()):
        raise UlyssesSPError("channel group totals must be divisible by sp_size")
    global_channel_ranges: dict[str, tuple[int, int]] = {}
    cursor = 0
    for group in order:
        total = group_totals[group]
        local_count = total // sp_size
        global_channel_ranges[group] = (cursor + rank * local_count, local_count)
        cursor += total
    local_channel_ranges: dict[str, tuple[int, int]] = {}
    local_cursor = 0
    for group in order:
        count = global_channel_ranges[group][1]
        local_channel_ranges[group] = (local_cursor, count)
        local_cursor += count
    channel_total = sum(group_totals.values())
    return {
        "channel_order": order,
        "k_head_range": (rank * local_k_heads, local_k_heads),
        "v_head_range": (rank * local_v_heads, local_v_heads),
        "q_channel_range": global_channel_ranges["q"],
        "k_channel_range": global_channel_ranges["k"],
        "v_channel_range": global_channel_ranges["v"],
        "local_channel_ranges": local_channel_ranges,
        "channel_total": channel_total,
        "local_channel_total": channel_total // sp_size,
    }


def _gdn_expected_channel_slices(
    full: torch.Tensor,
    *,
    channel_axis: int,
    geometry: Mapping[str, Any],
    order: Sequence[str] | None = None,
) -> torch.Tensor:
    effective_order = geometry["channel_order"] if order is None else order
    pieces = []
    for group in effective_order:
        key = f"{group}_channel_range"
        start, count = geometry[key]
        pieces.append(full.narrow(channel_axis, start, count))
    return torch.cat(pieces, dim=channel_axis).contiguous()


def _gdn_explicit_expected_channel_slices(
    full: torch.Tensor,
    *,
    channel_axis: int,
    geometry: Mapping[str, Any],
) -> torch.Tensor:
    return _gdn_expected_channel_slices(full, channel_axis=channel_axis, geometry=geometry)


_GDN_CHANNEL_ORDER_CODES = {"q": 0, "k": 1, "v": 2}
_GDN_STEP_CONTROL_CHECK_SUFFIXES = (
    "ownership.input.q",
    "ownership.input.k",
    "ownership.input.v",
    "ownership.input.z",
    "ownership.input.a",
    "ownership.input.b",
    "ownership.q",
    "ownership.k",
    "ownership.v",
    "ownership.z",
    "ownership.a",
    "ownership.b",
    "no_exchange_output",
    "no_exchange_state",
    "exchange_roundtrip.output",
)
_GDN_PERSISTENT_OWNERSHIP_CHECK_SUFFIXES = (
    "A_log",
    "dt_bias",
    "state_initial",
    "conv_weight",
    "conv_bias",
    "conv_state.dim_first",
    "conv_state.sd",
    "conv_state_bf16.dim_first",
    "conv_state_bf16.sd",
    "norm_weight",
    "channel_order",
    "channel_total",
    "local_channel_total",
    "global_channel_range.q",
    "global_channel_range.k",
    "global_channel_range.v",
    "local_channel_range.q",
    "local_channel_range.k",
    "local_channel_range.v",
    "reorder_local_conv_weight",
    "reorder_local_conv_state",
)


def run_qwen4_gdn_sp_equivalence(
    *,
    sp_size: int = 1,
    shard_lengths: Sequence[int] | None = None,
    sequence_lengths: Sequence[int] = (3, 3),
    activation_dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    seed: int = 33,
    steps: int = 1,
    norm_weight_per_head: bool = False,
    channel_order: Sequence[str] = ("q", "k", "v"),
) -> dict[str, Any]:
    if not _is_int(sp_size) or sp_size not in (1, 2, 4):
        raise UlyssesSPError("sp_size must be 1, 2, or 4 for the GDN harness")
    seed = _seed_value(seed)
    activation_dtype = _canonical_dtype(activation_dtype, _ACT_DTYPES, "activation_dtype")
    state_dtype = _canonical_dtype(state_dtype, _STATE_DTYPES, "state_dtype")
    seqs = _as_tuple(sequence_lengths, "sequence_lengths")
    if not seqs or any(not _is_int(v) or v <= 0 for v in seqs):
        raise UlyssesSPError("sequence_lengths must be nonempty positive ints")
    total = sum(seqs)
    if total > 1024 or len(seqs) > 32:
        raise UlyssesSPError("sequence_lengths exceeds harness caps (T<=1024, len<=32)")
    if not _is_int(steps) or steps <= 0 or steps > 16:
        raise UlyssesSPError("steps must be an int in [1, 16]")
    if not isinstance(norm_weight_per_head, bool):
        raise UlyssesSPError("norm_weight_per_head must be bool")
    order = _validate_channel_order_for_harness(channel_order)
    if shard_lengths is None:
        if total % sp_size:
            raise UlyssesSPError("equal shards require total tokens divisible by sp_size")
        shards = tuple([total // sp_size] * sp_size)
    else:
        shards = _as_tuple(shard_lengths, "shard_lengths")
        if len(shards) != sp_size or any(not _is_int(v) or v < 0 for v in shards):
            raise UlyssesSPError("shard_lengths must have sp_size nonnegative ints")
        if sum(shards) != total:
            raise UlyssesSPError("shard_lengths must sum to total tokens")
    topology = UlyssesSPTopology(sp_size=sp_size, sp_rank=0, shard_lengths=shards)
    bounds = _rank_bounds(shards)
    hk, hv, k_dim, v_dim = 16, 32, 128, 128
    blocks = len(seqs)
    conv_width = 4
    # Fixture sizing/ownership metadata come from independent geometry, never from
    # the layout/slicing implementation under test.
    geometries = [
        _independent_gdn_rank_geometry(
            num_k_heads=hk,
            num_v_heads=hv,
            key_dim=k_dim,
            value_dim=v_dim,
            sp_size=sp_size,
            rank=r,
            channel_order=order,
        )
        for r in range(sp_size)
    ]
    channel_total = geometries[0]["channel_total"]

    with _harness_numeric_context() as ambient_threads:
        environment = _environment(ambient_threads)
        g_param = torch.Generator().manual_seed(seed)
        kw = dict(generator=g_param, dtype=torch.float32, device="cpu")
        A_log = torch.randn(hv, **kw) * 0.5
        dt_bias = torch.randn(hv, **kw) * 0.1
        conv_weight = torch.randn(channel_total, conv_width, **kw) * 0.05
        conv_bias = torch.randn(channel_total, **kw) * 0.05
        conv_state = torch.randn(blocks, channel_total, conv_width - 1, **kw) * 0.1
        initial_state = torch.randn(blocks, hv, v_dim, k_dim, **kw) * 0.1
        norm_shape = (hv, v_dim) if norm_weight_per_head else (v_dim,)
        norm_weight = (1.0 + 0.1 * torch.randn(*norm_shape, **kw)).contiguous()
        indices = torch.arange(blocks, dtype=torch.int32, device="cpu")
        cu_parts = [0]
        for s in seqs:
            cu_parts.append(cu_parts[-1] + s)
        cu_seqlens = torch.tensor(cu_parts, dtype=torch.int32, device="cpu")

        step_inputs = []
        step_hashes = []
        for step in range(1, steps + 1):
            input_seed = seed + 1000 + step - 1
            gen = torch.Generator().manual_seed(input_seed)
            kw = dict(generator=gen, dtype=torch.float32, device="cpu")
            mixed_qkv = (torch.randn(total, 2 * hk * k_dim + hv * v_dim, **kw) * 0.1).to(
                activation_dtype
            )
            a = (torch.randn(total, hv, **kw) * 0.5).to(activation_dtype)
            b = torch.randn(total, hv, **kw).to(activation_dtype)
            z = (torch.randn(total, hv, v_dim, **kw) * 0.1).to(activation_dtype)
            fixed_meta = {
                "seed": seed,
                "sequence_lengths": list(seqs),
                "activation_dtype": dtype_name(activation_dtype),
                "state_dtype": dtype_name(state_dtype),
                "norm_weight_per_head": norm_weight_per_head,
                "channel_order": list(order),
                "steps": steps,
                "input_seed": input_seed,
                "tensor_descriptors": [
                    _descriptor("A_log", A_log),
                    _descriptor("dt_bias", dt_bias),
                    _descriptor("conv_weight", conv_weight),
                    _descriptor("conv_bias", conv_bias),
                    _descriptor("conv_state", conv_state),
                    _descriptor("initial_state", initial_state.to(state_dtype)),
                    _descriptor("norm_weight", norm_weight),
                    _descriptor("mixed_qkv", mixed_qkv),
                    _descriptor("a", a),
                    _descriptor("b", b),
                    _descriptor("z", z),
                ],
            }
            digest = _fixture_hash(
                fixed_meta,
                [
                    ("A_log", A_log),
                    ("dt_bias", dt_bias),
                    ("conv_weight", conv_weight),
                    ("conv_bias", conv_bias),
                    ("conv_state", conv_state),
                    ("initial_state", initial_state.to(state_dtype)),
                    ("norm_weight", norm_weight),
                    ("mixed_qkv", mixed_qkv),
                    ("a", a),
                    ("b", b),
                    ("z", z),
                ],
            )
            step_inputs.append(dict(mixed_qkv=mixed_qkv, a=a, b=b, z=z, input_seed=input_seed))
            step_hashes.append({"step": step, "input_seed": input_seed, "sha256": digest})

        fixture = {
            "generator": (
                "two CPU torch.Generator streams: g_param seed, "
                "g_step(k) seed+1000+k-1; FP32 randn*scale fixed role order then casts"
            ),
            "seed": seed,
            "sequence_lengths": list(seqs),
            "activation_dtype": dtype_name(activation_dtype),
            "state_dtype": dtype_name(state_dtype),
            "norm_weight_per_head": norm_weight_per_head,
            "channel_order": list(order),
            "step_hashes": step_hashes,
        }
        self_checks = {"gdn_oracle": _gdn_oracle_self_check()}
        checks: dict[str, Any] = {}
        diagnostics: dict[str, Any] = {}
        env_diag = {
            "cpu_capability": environment["cpu_capability"],
            "ambient_torch_num_threads": environment["ambient_torch_num_threads"],
            "execution_torch_num_threads": environment["execution_torch_num_threads"],
        }

        # Persistent fixtures and per-rank layouts.
        layouts = [
            Qwen4GDNSPLayout(
                UlyssesSPTopology(sp_size=sp_size, sp_rank=r, shard_lengths=shards),
                channel_order=order,
            )
            for r in range(sp_size)
        ]
        # SP1 persistent ownership checks at step 1.
        expected_order_codes = tuple(_GDN_CHANNEL_ORDER_CODES[g] for g in order)
        for r in range(sp_size):
            layout_r = layouts[r]
            geom = geometries[r]
            v_range = geom["v_head_range"]
            checks[f"r{r}.step1.control.ownership.channel_order"] = _metadata_check(
                expected_order_codes,
                lambda lay=layout_r: tuple(
                    _GDN_CHANNEL_ORDER_CODES[g] for g in lay.require_supported().channel_order
                ),
            )
            checks[f"r{r}.step1.control.ownership.channel_total"] = _metadata_check(
                (geom["channel_total"],),
                lambda lay=layout_r: (lay.require_supported().channel_total,),
            )
            checks[f"r{r}.step1.control.ownership.local_channel_total"] = _metadata_check(
                (geom["local_channel_total"],),
                lambda lay=layout_r: (lay.require_supported().local_channel_total,),
            )
            for group in ("q", "k", "v"):
                checks[f"r{r}.step1.control.ownership.global_channel_range.{group}"] = (
                    _metadata_check(
                        geom[f"{group}_channel_range"],
                        lambda lay=layout_r, g=group: lay.require_supported().global_channel_range(
                            g
                        ),
                    )
                )
                checks[f"r{r}.step1.control.ownership.local_channel_range.{group}"] = (
                    _metadata_check(
                        geom["local_channel_ranges"][group],
                        lambda lay=layout_r, g=group: (
                            lay.require_supported().local_channel_ranges()[g]
                        ),
                    )
                )
            slicing_checks = [
                (
                    "A_log",
                    A_log,
                    lambda lay=layout_r: lay.slice_a_log(A_log),
                    lambda vr=v_range: A_log.narrow(0, *vr),
                ),
                (
                    "dt_bias",
                    dt_bias,
                    lambda lay=layout_r: lay.slice_dt_bias(dt_bias),
                    lambda vr=v_range: dt_bias.narrow(0, *vr),
                ),
            ]
            for suffix, full, observed_fn, expected_fn in slicing_checks:
                name = f"r{r}.step1.control.ownership.{suffix}"
                checks[name] = _safe_check(expected_fn, observed_fn)
            exp_state = initial_state.to(state_dtype).narrow(1, *v_range)
            checks[f"r{r}.step1.control.ownership.state_initial"] = _safe_check(
                lambda es=exp_state: es,
                lambda lay=layout_r: lay.slice_initial_state(initial_state.to(state_dtype)),
            )
            exp_weight = _gdn_explicit_expected_channel_slices(
                conv_weight, channel_axis=0, geometry=geom
            )
            exp_bias = _gdn_explicit_expected_channel_slices(
                conv_bias, channel_axis=0, geometry=geom
            )
            exp_cs_df = _gdn_explicit_expected_channel_slices(
                conv_state, channel_axis=1, geometry=geom
            )
            exp_cs_sd = exp_cs_df
            obs_df, err_df = _attempt(
                lambda lay=layout_r: lay.slice_conv_parameters(
                    conv_weight, conv_bias, conv_state, state_layout="dim_first"
                )
            )
            obs_w = obs_b = obs_cs = None
            if err_df is None:
                obs_w, obs_b, obs_cs = obs_df
                checks[f"r{r}.step1.control.ownership.conv_weight"] = _check_object(
                    exp_weight, obs_w
                )
                checks[f"r{r}.step1.control.ownership.conv_bias"] = _check_object(exp_bias, obs_b)
                checks[f"r{r}.step1.control.ownership.conv_state.dim_first"] = _check_object(
                    exp_cs_df, obs_cs
                )
            else:
                for suffix, exp_tensor in (
                    ("conv_weight", exp_weight),
                    ("conv_bias", exp_bias),
                    ("conv_state.dim_first", exp_cs_df),
                ):
                    checks[f"r{r}.step1.control.ownership.{suffix}"] = _failed_check(exp_tensor)
            obs_sd, err_sd = _attempt(
                lambda lay=layout_r: lay.slice_conv_parameters(
                    conv_weight,
                    conv_bias,
                    conv_state.transpose(-1, -2).contiguous(),
                    state_layout="sd",
                )
            )
            if err_sd is None:
                _, _, obs_cs_sd = obs_sd
                checks[f"r{r}.step1.control.ownership.conv_state.sd"] = _check_object(
                    exp_cs_sd, obs_cs_sd
                )
            else:
                checks[f"r{r}.step1.control.ownership.conv_state.sd"] = _failed_check(exp_cs_sd)
            exp_cs_bf_df = _gdn_explicit_expected_channel_slices(
                conv_state.to(torch.bfloat16), channel_axis=1, geometry=geom
            )
            exp_cs_bf_sd = exp_cs_bf_df
            obs_bf_df, err_bf_df = _attempt(
                lambda lay=layout_r: lay.slice_conv_parameters(
                    conv_weight, conv_bias, conv_state.to(torch.bfloat16), state_layout="dim_first"
                )
            )
            if err_bf_df is None:
                _, _, obs_bf_df_tensor = obs_bf_df
                checks[f"r{r}.step1.control.ownership.conv_state_bf16.dim_first"] = _check_object(
                    exp_cs_bf_df, obs_bf_df_tensor
                )
            else:
                checks[f"r{r}.step1.control.ownership.conv_state_bf16.dim_first"] = _failed_check(
                    exp_cs_bf_df
                )
            obs_bf_sd, err_bf_sd = _attempt(
                lambda lay=layout_r: lay.slice_conv_parameters(
                    conv_weight,
                    conv_bias,
                    conv_state.to(torch.bfloat16).transpose(-1, -2).contiguous(),
                    state_layout="sd",
                )
            )
            if err_bf_sd is None:
                _, _, obs_bf_sd_tensor = obs_bf_sd
                checks[f"r{r}.step1.control.ownership.conv_state_bf16.sd"] = _check_object(
                    exp_cs_bf_sd, obs_bf_sd_tensor
                )
            else:
                checks[f"r{r}.step1.control.ownership.conv_state_bf16.sd"] = _failed_check(
                    exp_cs_bf_sd
                )
            exp_reordered_w = _gdn_expected_channel_slices(
                conv_weight, channel_axis=0, geometry=geom, order=("q", "k", "v")
            )
            exp_reordered_cs = _gdn_expected_channel_slices(
                conv_state, channel_axis=1, geometry=geom, order=("q", "k", "v")
            )
            if err_df is None:
                checks[f"r{r}.step1.control.ownership.reorder_local_conv_weight"] = _safe_check(
                    lambda ew=exp_reordered_w: ew,
                    lambda lay=layout_r, w=obs_w: lay.reorder_local_conv_channels(
                        w.transpose(0, 1).contiguous(), channel_axis=1
                    )
                    .transpose(0, 1)
                    .contiguous(),
                )
                checks[f"r{r}.step1.control.ownership.reorder_local_conv_state"] = _safe_check(
                    lambda ecs=exp_reordered_cs: ecs,
                    lambda lay=layout_r, cs=obs_cs: lay.reorder_local_conv_channels(cs),
                )
            else:
                checks[f"r{r}.step1.control.ownership.reorder_local_conv_weight"] = _failed_check(
                    exp_reordered_w
                )
                checks[f"r{r}.step1.control.ownership.reorder_local_conv_state"] = _failed_check(
                    exp_reordered_cs
                )
            if norm_weight_per_head:
                exp_norm = norm_weight.narrow(0, *v_range)
                exp_policy = "per_head"
            else:
                exp_norm = norm_weight
                exp_policy = "replicated"
            norm_obs, norm_err = _attempt(lambda lay=layout_r: lay.slice_norm_weight(norm_weight))
            if norm_err is not None:
                norm_check = _failed_check(exp_norm)
            else:
                obs_norm, policy = norm_obs
                norm_check = _check_object(exp_norm, obs_norm)
                if policy != exp_policy:
                    norm_check["status"] = "failed"
            checks[f"r{r}.step1.control.ownership.norm_weight"] = norm_check

        # Arm state banks.
        sp1_state = initial_state.to(state_dtype).clone()
        sp1_batched_state = initial_state.to(state_dtype).clone()
        local_states = [
            layouts[r].slice_initial_state(initial_state.to(state_dtype)).clone()
            for r in range(sp_size)
        ]
        control_a_states = [
            layouts[r].slice_initial_state(initial_state.to(state_dtype)).clone()
            for r in range(sp_size)
        ]
        control_b_states = [
            layouts[r].slice_initial_state(initial_state.to(state_dtype)).clone()
            for r in range(sp_size)
        ]
        for step in range(1, steps + 1):
            inp = step_inputs[step - 1]
            mixed_qkv, a_in, b_in, z = inp["mixed_qkv"], inp["a"], inp["b"], inp["z"]
            full_q, full_k, full_v = _gdn_unpack(mixed_qkv, hk, hv, k_dim, v_dim, activation_dtype)
            # SP1 canonical per-head reference.
            sp1_out, sp1_state_new = gdn_per_head_reference(
                mixed_qkv,
                a_in,
                b_in,
                A_log,
                dt_bias,
                sp1_state,
                indices,
                cu_seqlens,
                num_k_heads=hk,
                num_v_heads=hv,
                key_dim=k_dim,
                value_dim=v_dim,
                scale=k_dim**-0.5,
                use_qk_l2norm=True,
            )
            sp1_batched_out, sp1_batched_state_new = gdn_batched_reference(
                mixed_qkv,
                a_in,
                b_in,
                A_log,
                dt_bias,
                sp1_batched_state,
                indices,
                cu_seqlens,
                num_k_heads=hk,
                num_v_heads=hv,
                key_dim=k_dim,
                value_dim=v_dim,
                scale=k_dim**-0.5,
                use_qk_l2norm=True,
            )
            # per-rank wrapper inputs
            per_rank_inputs = []
            for r in range(sp_size):
                start, end = bounds[r]
                per_rank_inputs.append(
                    (
                        full_q[start:end].contiguous(),
                        full_k[start:end].contiguous(),
                        full_v[start:end].contiguous(),
                        z[start:end].contiguous(),
                        a_in[start:end].contiguous(),
                        b_in[start:end].contiguous(),
                    )
                )
            exchanged = layouts[0].simulate_to_head_sharded(per_rank_inputs)
            local_outputs = []
            local_states_new = []
            local_batched_outputs = []
            local_batched_states = []
            batched_a_outputs = []
            batched_a_states = []
            for r in range(sp_size):
                start, end = bounds[r]
                layout_r = layouts[r]
                ex_q, ex_k, ex_v, ex_z, ex_a, ex_b = exchanged[r]
                # input ownership token slices
                for role_idx, (role_name, full_t) in enumerate(
                    (
                        ("q", full_q),
                        ("k", full_k),
                        ("v", full_v),
                        ("z", z),
                        ("a", a_in),
                        ("b", b_in),
                    )
                ):
                    name = f"r{r}.step{step}.control.ownership.input.{role_name}"
                    expected_slice = full_t.narrow(0, start, end - start).contiguous()
                    local_slice = per_rank_inputs[r][role_idx][: (end - start)]
                    check = _check_object(expected_slice, local_slice.contiguous())
                    checks[name] = check
                # exchanged roles ownership
                q_hs, q_he = _head_slice_range(hk, sp_size, r)
                v_hs, v_he = _head_slice_range(hv, sp_size, r)
                for role_name, expected_full, observed in (
                    ("q", full_q, ex_q),
                    ("k", full_k, ex_k),
                    ("v", full_v, ex_v),
                    ("z", z, ex_z),
                ):
                    if role_name in ("q", "k"):
                        expected = expected_full[:, q_hs:q_he].contiguous()
                    else:
                        expected = expected_full[:, v_hs:v_he].contiguous()
                    name = f"r{r}.step{step}.control.ownership.{role_name}"
                    checks[name] = _check_object(expected, observed)
                checks[f"r{r}.step{step}.control.ownership.a"] = _check_object(
                    a_in[:, v_hs:v_he].contiguous(), ex_a
                )
                checks[f"r{r}.step{step}.control.ownership.b"] = _check_object(
                    b_in[:, v_hs:v_he].contiguous(), ex_b
                )
                # local per-head canonical
                local_packed = _pack_local(ex_q, ex_k, ex_v)
                local_out, local_state = gdn_per_head_reference(
                    local_packed,
                    ex_a,
                    ex_b,
                    layout_r.slice_a_log(A_log),
                    layout_r.slice_dt_bias(dt_bias),
                    local_states[r],
                    indices,
                    cu_seqlens,
                    num_k_heads=hk // sp_size,
                    num_v_heads=hv // sp_size,
                    key_dim=k_dim,
                    value_dim=v_dim,
                    scale=k_dim**-0.5,
                    use_qk_l2norm=True,
                )
                exp_local_out = sp1_out[:, v_hs:v_he].contiguous()
                exp_local_state = sp1_state_new[:, v_hs:v_he].contiguous()
                checks[f"r{r}.step{step}.output.head_sharded"] = _check_object(
                    exp_local_out, local_out
                )
                checks[f"r{r}.step{step}.state.head_sharded"] = _check_object(
                    exp_local_state, local_state
                )
                local_outputs.append(local_out)
                local_states_new.append(local_state)
                # batched controls/diagnostics
                direct_packed = _pack_local(
                    full_q[:, q_hs:q_he].contiguous(),
                    full_k[:, q_hs:q_he].contiguous(),
                    full_v[:, v_hs:v_he].contiguous(),
                )
                post_packed = _pack_local(ex_q, ex_k, ex_v)
                local_a = a_in[:, v_hs:v_he].contiguous()
                local_b = b_in[:, v_hs:v_he].contiguous()
                out_a, state_a = gdn_batched_reference(
                    direct_packed,
                    local_a,
                    local_b,
                    layout_r.slice_a_log(A_log),
                    layout_r.slice_dt_bias(dt_bias),
                    control_a_states[r],
                    indices,
                    cu_seqlens,
                    num_k_heads=hk // sp_size,
                    num_v_heads=hv // sp_size,
                    key_dim=k_dim,
                    value_dim=v_dim,
                    scale=k_dim**-0.5,
                    use_qk_l2norm=True,
                )
                out_b, state_b = gdn_batched_reference(
                    post_packed,
                    ex_a,
                    ex_b,
                    layout_r.slice_a_log(A_log),
                    layout_r.slice_dt_bias(dt_bias),
                    control_b_states[r],
                    indices,
                    cu_seqlens,
                    num_k_heads=hk // sp_size,
                    num_v_heads=hv // sp_size,
                    key_dim=k_dim,
                    value_dim=v_dim,
                    scale=k_dim**-0.5,
                    use_qk_l2norm=True,
                )
                checks[f"r{r}.step{step}.control.no_exchange_output"] = _check_object(out_a, out_b)
                checks[f"r{r}.step{step}.control.no_exchange_state"] = _check_object(
                    state_a, state_b
                )
                batched_a_outputs.append(out_a)
                batched_a_states.append(state_a)
                local_batched_outputs.append(out_b)
                local_batched_states.append(state_b)
                # persistent ownership only step1 already reported.
            restored = layouts[0].simulate_to_sequence_sharded(local_outputs)

            def _rank_control_failed(rank: int, step_index: int) -> bool:
                # Step controls (ownership/no-exchange/round-trip) plus persistent
                # parameter ownership failures taint every step for that rank.
                if any(
                    checks.get(f"r{rank}.step{step_index}.control.{suffix}", {}).get("status")
                    == "failed"
                    for suffix in _GDN_STEP_CONTROL_CHECK_SUFFIXES
                ):
                    return True
                return any(
                    checks.get(f"r{rank}.step1.control.ownership.{name}", {}).get("status")
                    == "failed"
                    for name in _GDN_PERSISTENT_OWNERSHIP_CHECK_SUFFIXES
                )

            # build tensor_struct for diagnostic
            def _tensor_struct(expected, observed, *, control_fail: bool):
                raw = raw_mismatch_stats(expected, observed)
                metrics = metric_fields(observed, expected)
                within, budget = _within_dtype_budget_safe(observed, expected)
                if control_fail:
                    status = "control_failure"
                elif not (raw["shape_match"] and raw["dtype_match"]) or (
                    metrics["nonfinite_bitwise_equal"] is False
                ):
                    status = "unexpected_drift"
                elif raw["bitwise_equal"]:
                    status = "bitwise_equal"
                elif within:
                    status = "cpu_reference_dispatch_drift"
                else:
                    status = "unexpected_drift"
                return {
                    "status": status,
                    "bitwise_equal": raw["bitwise_equal"],
                    "expected_shape": raw["expected_shape"],
                    "observed_shape": raw["observed_shape"],
                    "expected_dtype": raw["expected_dtype"],
                    "observed_dtype": raw["observed_dtype"],
                    "shape_match": raw["shape_match"],
                    "dtype_match": raw["dtype_match"],
                    "mismatched_elements": raw["mismatched_elements"],
                    "total_elements": raw["total_elements"],
                    "first_flat_index": raw["first_flat_index"],
                    "mismatched_nonfinite_elements": metrics["mismatched_nonfinite_elements"],
                    "nonfinite_bitwise_equal": metrics["nonfinite_bitwise_equal"],
                    "finite_pairs": metrics["finite_pairs"],
                    "max_abs_diff": metrics["max_abs_diff"],
                    "max_rel_diff": metrics["max_rel_diff"],
                    "max_ulp_distance": metrics["max_ulp_distance"],
                    "within_dtype_budget": within,
                    "budget": budget,
                }

            for r in range(sp_size):
                start, end = bounds[r]
                v_hs, v_he = _head_slice_range(hv, sp_size, r)
                exp_restore = torch.cat(
                    [local_outputs[src][start:end] for src in range(sp_size)], dim=1
                ).contiguous()
                checks[f"r{r}.step{step}.control.exchange_roundtrip.output"] = _check_object(
                    exp_restore, restored[r]
                )
                checks[f"r{r}.step{step}.output.sequence_shard"] = _check_object(
                    sp1_out[start:end].contiguous(), restored[r]
                )
                # per-rank batched diagnostic
                exp_batched_out = sp1_batched_out[:, v_hs:v_he].contiguous()
                exp_batched_state = sp1_batched_state_new[:, v_hs:v_he].contiguous()
                obs_out = local_batched_outputs[r]
                obs_state = local_batched_states[r]

                rank_control_fail = _rank_control_failed(r, step)
                out_struct = _tensor_struct(
                    exp_batched_out, obs_out, control_fail=rank_control_fail
                )
                state_struct = _tensor_struct(
                    exp_batched_state, obs_state, control_fail=rank_control_fail
                )
                proxy_local_out = _tensor_struct(
                    local_outputs[r], obs_out, control_fail=rank_control_fail
                )
                proxy_local_state = _tensor_struct(
                    local_states_new[r], obs_state, control_fail=rank_control_fail
                )
                statuses = [out_struct["status"], state_struct["status"]]
                if "control_failure" in statuses:
                    rank_status = "control_failure"
                elif "unexpected_drift" in statuses:
                    rank_status = "unexpected_drift"
                elif all(s == "bitwise_equal" for s in statuses):
                    rank_status = "bitwise_equal"
                else:
                    rank_status = "cpu_reference_dispatch_drift"
                diagnostics.setdefault(f"step{step}", {"ranks": {}})["ranks"][f"r{r}"] = {
                    "status": rank_status,
                    "output": out_struct,
                    "state": state_struct,
                    "proxy_fidelity_sp_local": {
                        "output": proxy_local_out,
                        "state": proxy_local_state,
                    },
                }
                diagnostics[f"step{step}"].update(env_diag)
            # Step-level proxy_fidelity_sp1 is rank-independent (SP1 per-head vs SP1
            # batched), so aggregate control_fail over all ranks instead of keeping
            # only the last rank's iteration.
            any_rank_control_fail = any(_rank_control_failed(rank, step) for rank in range(sp_size))
            diagnostics[f"step{step}"]["proxy_fidelity_sp1"] = {
                "output": _tensor_struct(
                    sp1_out, sp1_batched_out, control_fail=any_rank_control_fail
                ),
                "state": _tensor_struct(
                    sp1_state_new, sp1_batched_state_new, control_fail=any_rank_control_fail
                ),
            }
            # aggregate status & carry states
            ranks_diag = diagnostics[f"step{step}"]["ranks"]
            rank_statuses = [entry["status"] for entry in ranks_diag.values()]
            if any(s == "control_failure" for s in rank_statuses):
                agg = "control_failure"
            elif any(s == "unexpected_drift" for s in rank_statuses):
                agg = "unexpected_drift"
            elif all(s == "bitwise_equal" for s in rank_statuses):
                agg = "bitwise_equal"
            else:
                agg = "cpu_reference_dispatch_drift"
            diagnostics[f"step{step}"]["status"] = agg
            sp1_state = sp1_state_new
            sp1_batched_state = sp1_batched_state_new
            local_states = local_states_new
            control_a_states = batched_a_states
            control_b_states = local_batched_states
        # oracle failure diagnostics
        oracle = self_checks["gdn_oracle"]
        failing_cases = [name for name, c in oracle["cases"].items() if c["status"] != "passed"]
        failing_tensors = []
        for cname in failing_cases:
            for tname, entry in oracle["cases"][cname]["tensors"].items():
                if not entry["passed"]:
                    failing_tensors.append(f"{cname}.{tname}")
        failing_discs = [
            name for name, d in oracle.get("discriminators", {}).items() if d["status"] != "passed"
        ]
        diagnostics["oracle"] = {
            "status": oracle["status"],
            "failing_cases": failing_cases,
            "failing_tensors": failing_tensors,
            "failing_discriminators": failing_discs,
        }
        status = (
            "passed"
            if all(c["status"] in ("passed", "empty") for c in checks.values())
            and oracle["status"] == "passed"
            else "failed"
        )
        notes = [
            "exchange_simulated_in_process_no_collective_ran",
            "gdn_recurrence_exchange_proxy",
            (
                "unverified_dependencies:conv_silu_device,gated_rmsnorm_device,"
                "gdn_gates_device,qk_l2norm_device,head_local_norm_assumption"
            ),
            "gloo_wrapper_crosscheck_reference",
            "default_sequence_lengths_(3,3)_supports_SP1/SP2_equal_shards_only",
        ]
        return _make_report(
            op="gdn",
            claim_scope=(
                "gdn_recurrence_reference" if sp_size == 1 else "gdn_recurrence_exchange_proxy"
            ),
            topology=topology,
            run_params={
                "sequence_lengths": list(seqs),
                "shard_lengths": list(shards),
                "activation_dtype": dtype_name(activation_dtype),
                "state_dtype": dtype_name(state_dtype),
                "seed": seed,
                "steps": steps,
                "norm_weight_per_head": norm_weight_per_head,
                "channel_order": list(order),
            },
            environment=environment,
            fixture=fixture,
            self_checks=self_checks,
            checks=checks,
            diagnostic=diagnostics,
            indexer_sp_policy=None,
            status=status,
            notes=notes,
        )


def _validate_channel_order_for_harness(channel_order: Any) -> tuple[str, str, str]:
    if isinstance(channel_order, (str, bytes)) or not isinstance(channel_order, (list, tuple)):
        raise UlyssesSPError("channel_order must be a list/tuple permutation of ('q','k','v')")
    order = tuple(channel_order)
    if len(order) != 3 or set(order) != {"q", "k", "v"}:
        raise UlyssesSPError("channel_order must be a permutation of ('q','k','v')")
    return order  # type: ignore[return-value]


def _within_dtype_budget_safe(observed: torch.Tensor, reference: torch.Tensor):
    from rl_engine.validation.common.tensor_comparison import within_dtype_budget

    return within_dtype_budget(observed, reference)


# ---------------------------------------------------------------------------
# Suite manifest loader/consumer
# ---------------------------------------------------------------------------


def load_qwen4_ws2_suite(path: str) -> dict[str, Any]:
    """Load and validate the minimal ws2_suite/v1 manifest."""
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise UlyssesSPError(f"cannot load suite manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise UlyssesSPError("suite manifest must be a JSON object")
    required = {
        "schema_version",
        "suite_id",
        "claim_scope",
        "hardware_gates",
        "pytest_targets",
        "cases",
    }
    if set(manifest.keys()) != required:
        raise UlyssesSPError("suite manifest fields do not match schema")
    if manifest["schema_version"] != "ws2_suite/v1":
        raise UlyssesSPError("unsupported suite schema_version")
    if not isinstance(manifest["cases"], list) or not manifest["cases"]:
        raise UlyssesSPError("suite manifest cases must be nonempty")
    normalized_cases = []
    seen = set()
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    for case in manifest["cases"]:
        if not isinstance(case, dict) or set(case.keys()) != {"name", "runner", "kwargs"}:
            raise UlyssesSPError("malformed suite case")
        name = case["name"]
        if not isinstance(name, str) or not name or name in seen:
            raise UlyssesSPError("suite case names must be unique nonempty strings")
        seen.add(name)
        runner = case["runner"]
        if runner not in {"run_qwen4_qsa_sp_equivalence", "run_qwen4_gdn_sp_equivalence"}:
            raise UlyssesSPError(f"unknown suite runner {runner!r}")
        kwargs = case["kwargs"]
        if not isinstance(kwargs, dict):
            raise UlyssesSPError("suite case kwargs must be a dict")
        allowed = {
            "run_qwen4_qsa_sp_equivalence": {
                "sp_size",
                "shard_lengths",
                "document_lengths",
                "activation_dtype",
                "seed",
            },
            "run_qwen4_gdn_sp_equivalence": {
                "sp_size",
                "shard_lengths",
                "sequence_lengths",
                "activation_dtype",
                "state_dtype",
                "seed",
                "steps",
                "norm_weight_per_head",
                "channel_order",
            },
        }
        if set(kwargs) - allowed[runner]:
            raise UlyssesSPError(
                f"unknown kwargs for {runner}: {sorted(set(kwargs) - allowed[runner])}"
            )
        if "sp_size" not in kwargs:
            raise UlyssesSPError("suite case requires sp_size")
        converted: dict[str, Any] = {}
        for key, value in kwargs.items():
            if key in {"shard_lengths", "document_lengths", "sequence_lengths", "channel_order"}:
                if not isinstance(value, list):
                    raise UlyssesSPError(f"{key} must be a JSON list")
                converted[key] = tuple(value)
            elif key in {"activation_dtype", "state_dtype"}:
                if value not in dtype_map:
                    raise UlyssesSPError(f"unsupported dtype string {value!r}")
                converted[key] = dtype_map[value]
            else:
                converted[key] = value
        normalized_cases.append({"name": name, "runner": runner, "kwargs": converted})
    return {
        "schema_version": manifest["schema_version"],
        "suite_id": manifest["suite_id"],
        "claim_scope": manifest["claim_scope"],
        "hardware_gates": manifest["hardware_gates"],
        "pytest_targets": manifest["pytest_targets"],
        "cases": normalized_cases,
    }


def run_qwen4_ws2_suite(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch manifest cases to the public harness runners."""
    runners = {
        "run_qwen4_qsa_sp_equivalence": run_qwen4_qsa_sp_equivalence,
        "run_qwen4_gdn_sp_equivalence": run_qwen4_gdn_sp_equivalence,
    }
    reports = {}
    for case in manifest["cases"]:
        kwargs = dict(case["kwargs"])
        reports[case["name"]] = runners[case["runner"]](**kwargs)
    return reports


def _terminate_process_group(
    proc: Any,
    pgid: int,
    *,
    grace: float = 0.5,
    kill_wait: float = 2.0,
) -> None:
    """Terminate an entire process group with bounded waiting.

    SIGKILL is escalated for the whole group whenever any group member survives
    SIGTERM, even if the direct child already exited (descendants may still hold
    stdout/stderr pipes).
    """
    import signal
    import time

    def group_alive() -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()
        if not group_alive():
            break
        time.sleep(0.02)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    kill_deadline = time.monotonic() + kill_wait
    while time.monotonic() < kill_deadline:
        proc.poll()
        if proc.returncode is not None and not group_alive():
            break
        time.sleep(0.02)
    try:
        proc.wait(timeout=0.2)
    except Exception:
        pass


def run_supervised_probe(
    command: Sequence[str],
    *,
    timeout: float,
    marker_path: str,
    sidecar_path: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run a child probe in its own process group with a hard timeout and marker check."""
    import subprocess

    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        raise UlyssesSPError("timeout must be a positive number")
    try:
        os.remove(marker_path)
    except FileNotFoundError:
        pass
    child_env = dict(os.environ if env is None else env)
    proc = subprocess.Popen(
        list(command),
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=child_env,
    )
    status = "failed"
    stdout = stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout))
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        status = "timeout"
        _terminate_process_group(proc, proc.pid)
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            # Unkillable descendant holding pipes: never block forever.
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            stdout = stderr = ""
        returncode = proc.returncode
    marker: Any = None
    if status != "timeout":
        try:
            with open(marker_path, encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, json.JSONDecodeError):
            marker = None
        if returncode == 0 and isinstance(marker, dict) and marker.get("ok") is True:
            status = "passed"
    result = {
        "status": status,
        "returncode": returncode,
        "marker": marker,
        "stdout": stdout,
        "stderr": stderr,
    }
    if sidecar_path is not None:
        parent = os.path.dirname(sidecar_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(sidecar_path, "w", encoding="utf-8") as handle:
            json.dump(
                json_safe({k: result[k] for k in ("status", "returncode", "marker")}),
                handle,
                indent=2,
                sort_keys=True,
            )
    return result


__all__ = [
    "gdn_batched_reference",
    "gdn_per_head_reference",
    "load_qwen4_ws2_suite",
    "qsa_geometry_reference_attention",
    "run_qwen4_gdn_sp_equivalence",
    "run_qwen4_qsa_sp_equivalence",
    "run_qwen4_ws2_suite",
    "run_supervised_probe",
]
