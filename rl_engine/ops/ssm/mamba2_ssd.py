# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA Nemotron-3 mixer, between the input and output projections."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.mamba2 import (
    Mamba2SSDContract,
    Mamba2StateCacheSpec,
    packed_offsets,
)
from rl_engine.ops.autograd.canonical_backward import active_session

_DEFAULT = Mamba2SSDContract()


def validate_mixer_inputs(inputs, weights, profile):
    z, xbc, dt = inputs
    if not isinstance(profile, Mamba2SSDContract):
        raise TypeError("expected a Mamba2SSDContract")
    if z.ndim != 3 or min(z.shape[:2]) < 1:
        raise ValueError("expected nonempty [batch, time, features] inputs")
    if any(
        x.shape != (*z.shape[:2], n) or x.dtype != torch.bfloat16
        for x, n in zip(inputs, profile.split, strict=True)
    ):
        raise ValueError("expected BF16 z, xBC and dt matching the local TP slice")
    w, b, db, a, d, gamma = weights
    c, h = profile.channels, profile.heads
    if w.shape not in ((c, 4), (c, 1, 4)) or b.shape != (c,) or gamma.shape != (profile.inner,):
        raise ValueError("invalid convolution or gated RMSNorm geometry")
    if any(v.dtype != torch.bfloat16 for v in (w, b, gamma)):
        raise ValueError("expected BF16 convolution weights, bias and norm weight")
    if any(v.shape != (h,) or v.dtype not in (torch.bfloat16, torch.float32) for v in (db, a, d)):
        raise ValueError("expected BF16 or FP32 per-head dt_bias, A_log and D")
    if (
        torch.version.hip is not None
        or not z.is_cuda
        or any(v.device != z.device for v in (*inputs, *weights))
    ):
        raise ValueError("expected all inputs on one NVIDIA CUDA device")
    if torch.cuda.get_device_capability(z.device) != (9, 0):
        raise RuntimeError("Nemotron-3 SSD is qualified on SM90 only")


def _keys(z, logical_keys, offset):
    b, t, _ = z.shape
    if logical_keys is None:
        return None
    if (
        logical_keys.shape != (b, 2)
        or logical_keys.dtype != torch.int64
        or logical_keys.device != z.device
    ):
        raise ValueError("logical_keys must be int64 [batch,2] on the input device")
    starts = torch.arange(0, t, 128, device=z.device) + offset
    ids, origin = logical_keys.unbind(-1)
    keys = torch.stack((ids[:, None].expand(-1, starts.numel()), origin[:, None] + starts), dim=-1)
    return keys.flatten(0, 1)


def _sorted_indices(keys):
    if keys.ndim != 2 or keys.size(1) != 2 or keys.dtype != torch.int64:
        raise ValueError("expected pairs of int64 chunk keys")
    order = keys[:, 1].argsort(stable=True)
    order = order.index_select(0, keys[:, 0].index_select(0, order).argsort(stable=True))
    ordered = keys.index_select(0, order)
    valid = (ordered >= 0).all() & (ordered[1:] != ordered[:-1]).any(dim=-1).all()
    torch._assert_async(valid, "duplicate or negative Mamba chunk key")
    return order


def canonical_parameter_gradient(rows, keys):
    """Fold global unrounded [chunk, parameter] rows in (request, offset) order."""
    from rl_engine.backends.shared.triton.ssm.mamba2_ssd import reduce_rows

    if (
        rows.ndim != 2
        or rows.size(0) != keys.size(0)
        or rows.dtype != torch.float32
        or not rows.is_cuda
        or rows.device != keys.device
    ):
        raise ValueError("expected FP32 CUDA parameter rows with matching keys")
    return reduce_rows(rows.index_select(0, _sorted_indices(keys)))


def unpack_parameter_gradient(flat, weights):
    """Unpack conv weight, bias, dt_bias, A_log, D, gamma after the global fold."""
    pieces = flat.split([w.numel() for w in weights])
    return tuple(p.reshape_as(w).to(w.dtype) for w, p in zip(weights, pieces, strict=True))


class _Mixer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z,
        xbc,
        dt,
        w,
        bias,
        dt_bias,
        a_log,
        d,
        gamma,
        initial,
        halo,
        keys,
        parameter_id,
        parameter_reducer,
        conv_fp64,
    ):
        from rl_engine.backends.shared.triton.ssm.mamba2_ssd import forward

        weights = w, bias, dt_bias, a_log, d, gamma
        args = z, xbc, dt, *weights, initial, halo
        ctx.conv_fp64 = conv_fp64
        y, final, tail, tape = forward(*(x.contiguous() for x in args), conv_fp64=conv_fp64)
        ctx.save_for_backward(final, *tape)
        ctx.keys = keys
        ctx.parameter_reducer = parameter_reducer
        ctx.session = active_session() if any(ctx.needs_input_grad[3:9]) else None
        if ctx.session is not None:
            if keys is None or parameter_reducer is not None:
                raise ValueError("canonical backward requires logical keys and a single reducer")
            ctx.pid = parameter_id
            prior = [e.keys for e in ctx.session.uses.get(parameter_id, [])]
            _sorted_indices(torch.cat([*prior, keys]))
            ctx.slot = ctx.session.register(ctx.pid, keys)
        # This edge carries BF16 values in FP32 storage. Its adjoint can then
        # reach the preceding convolution before the input gradient is cast.
        return y, final, tail.float()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, dstate, dhalo):
        from rl_engine.backends.shared.triton.ssm.mamba2_ssd import backward, reduce_rows

        final, *tape = ctx.saved_tensors
        weights = tape[2:8]
        with torch.cuda.device(final.device):
            dz, dxbc, ddt, dinitial, prev, rows = backward(
                tape, final, grad, dstate, dhalo, conv_fp64=ctx.conv_fp64
            )
            if ctx.session is not None:
                total = ctx.session.submit_rows(ctx.pid, ctx.slot, rows, reduce_rows)
            elif ctx.parameter_reducer is not None:
                total = ctx.parameter_reducer(rows, ctx.keys)
            elif ctx.keys is not None:
                total = canonical_parameter_gradient(rows, ctx.keys)
            else:
                total = reduce_rows(rows)
            dw = (None,) * 6 if total is None else unpack_parameter_gradient(total, weights)
        return dz, dxbc, ddt, *dw, dinitial, prev, None, None, None, None


def mamba2_ssd_mixer(
    z,
    xbc,
    dt,
    conv_weight,
    conv_bias,
    dt_bias,
    a_log,
    d,
    norm_weight,
    *,
    contract=_DEFAULT,
    initial_ssm_state=None,
    initial_conv_state=None,
    sequence_offset=0,
    return_final_states=False,
    logical_keys=None,
    cu_seqlens=None,
    parameter_reducer=None,
):
    """Apply the fused mixer to [B,T,width] or independently packed [T,width].

    Logical keys are [request_id, absolute_sequence_origin] for each row.
    Supply both initial states and the true offset for a resumed sequence.
    The contract fixes convolution precision for the whole sequence.
    The optional CP reducer receives FP32 chunk rows before any parameter cast.
    """
    weights = conv_weight, conv_bias, dt_bias, a_log, d, norm_weight
    inputs = z, xbc, dt
    if cu_seqlens is not None:
        from contextlib import nullcontext

        from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

        if (
            z.ndim != 2
            or any(v.ndim != 2 or v.size(0) != z.size(0) for v in inputs)
            or initial_ssm_state is not None
            or initial_conv_state is not None
            or sequence_offset != 0
            or parameter_reducer is not None
        ):
            raise ValueError("packed mode requires complete independent [T,width] sequences")
        cuts = packed_offsets(cu_seqlens, z.size(0))
        count = len(cuts) - 1
        if logical_keys is None:
            if active_session() is not None:
                raise ValueError("supply unique logical keys across packed microbatches")
            logical_keys = torch.zeros((count, 2), dtype=torch.int64, device=z.device)
            logical_keys[:, 0] = torch.arange(count, device=z.device)
        if logical_keys.shape != (count, 2):
            raise ValueError("packed logical_keys require one pair per request")
        session = canonical_backward_session() if active_session() is None else nullcontext()
        # A single split per input concatenates disjoint VJPs. Independent
        # slices add zero-filled gradients and erase the sign of negative zero.
        lengths = [hi - lo for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)]
        requests = zip(*(x.split(lengths) for x in inputs), strict=True)
        with session:
            parts = [
                mamba2_ssd_mixer(
                    req_z.unsqueeze(0),
                    req_xbc.unsqueeze(0),
                    req_dt.unsqueeze(0),
                    *weights,
                    contract=contract,
                    return_final_states=True,
                    logical_keys=logical_keys[i : i + 1],
                )
                for i, (req_z, req_xbc, req_dt) in enumerate(requests)
            ]
        out, state, halo = (
            torch.cat(values, dim=axis)
            for values, axis in zip(zip(*parts, strict=True), (1, 0, 0), strict=True)
        )
        return (out[0], state, halo) if return_final_states else out[0]

    validate_mixer_inputs(inputs, weights, contract)
    contract.validate_offset(sequence_offset)
    if sequence_offset and (initial_ssm_state is None or initial_conv_state is None):
        raise ValueError("resuming at an offset requires both boundary states")
    b = z.shape[0]
    state_shape = (b, contract.heads, 64, 128)
    conv_shape = (b, contract.channels, 3)
    initial = initial_ssm_state
    halo = initial_conv_state
    if initial is None:
        initial = z.new_zeros(state_shape, dtype=torch.float32)
    if halo is None:
        halo = z.new_zeros(conv_shape)
    if initial.shape != state_shape or initial.dtype != torch.float32 or initial.device != z.device:
        raise ValueError("expected an FP32 SSM state on the input device")
    if (
        halo.shape != conv_shape
        or halo.dtype not in (torch.bfloat16, torch.float32)
        or halo.device != z.device
    ):
        raise ValueError("expected three BF16 history values or an FP32 convolution edge")
    if halo.dtype == torch.bfloat16 and halo.requires_grad:
        raise ValueError("use an FP32 convolution edge when history gradients are needed")
    keys = _keys(z, logical_keys, sequence_offset)
    if parameter_reducer is not None and (not callable(parameter_reducer) or keys is None):
        raise ValueError("a parameter reducer requires a callable and explicit logical keys")
    pid = "mamba2:" + ",".join(str(id(x)) for x in weights)
    with torch.cuda.device(z.device):
        results = _Mixer.apply(
            *inputs,
            *weights,
            initial,
            halo,
            keys,
            pid,
            parameter_reducer,
            contract.conv_compute_dtype == torch.float64,
        )
    return results if return_final_states else results[0]


mamba2_ssd_mixer_forward = mamba2_ssd_mixer


class Mamba2StateCache:
    """Request-owned cache with a boundary checkpoint and one open chunk.

    Slots in a call must have the same phase modulo 128. Reset a slot before
    reassigning it to another request. Each layer owns a separate cache.
    """

    def __init__(self, spec: Mamba2StateCacheSpec, *, device):
        if torch.device(device).type != "cuda" or torch.version.hip is not None:
            raise ValueError("cache requires NVIDIA CUDA")
        self.spec = spec
        profile = spec.contract
        n = spec.slots
        self._lengths = [0] * n
        self.boundary = torch.zeros(
            (n, profile.heads, 64, 128), dtype=spec.state_dtype, device=device
        )
        self.conv_state = torch.zeros(
            (n, profile.channels, 3), dtype=spec.conv_dtype, device=device
        )
        self.v = torch.empty((n, 128, profile.channels), dtype=torch.bfloat16, device=device)
        self.dt = torch.empty((n, 128, profile.heads), dtype=torch.bfloat16, device=device)
        self.delta = torch.empty((n, profile.heads, 128), dtype=torch.float32, device=device)
        self.a = self.delta.new_empty((n, profile.heads, 2, 128))
        self._ids = torch.arange(n, device=device)

    @property
    def ssm_state(self):
        """Materialize a current FP32 snapshot, including partial chunks."""
        from rl_engine.backends.shared.triton.ssm.mamba2_ssd import open_state

        result = self.boundary.clone()
        groups: dict[int, list[int]] = {}
        for slot, length in enumerate(self._lengths):
            if length % 128:
                groups.setdefault(length % 128, []).append(slot)
        with torch.cuda.device(result.device):
            for phase, slots in groups.items():
                _, ids = self._select(slots)
                open_state(self, ids, phase, result)
        return result

    @property
    def lengths(self):
        return tuple(self._lengths)

    def _select(self, slots):
        slots = self.spec.check_slots(slots)
        if slots == tuple(range(len(slots))):
            return slots, self._ids[: len(slots)]
        return slots, torch.tensor(slots, dtype=torch.long, device=self._ids.device)

    def reset(self, slots):
        slots, ids = self._select(slots)
        for v in (self.boundary, self.conv_state):
            v.index_fill_(0, ids, 0)
        for slot in slots:
            self._lengths[slot] = 0

    def append(self, z, xbc, dt, conv_weight, conv_bias, dt_bias, a_log, d, norm_weight, *, slots):
        """Advance one or more time steps for requests at a common phase."""
        from rl_engine.backends.shared.triton.ssm.mamba2_ssd import prefill, step

        weights = conv_weight, conv_bias, dt_bias, a_log, d, norm_weight
        inputs = z, xbc, dt
        validate_mixer_inputs(inputs, weights, self.spec.contract)
        slots, ids = self._select(slots)
        if len(slots) != z.size(0) or z.device != ids.device:
            raise ValueError("cache slot count or device mismatch")
        if torch.is_grad_enabled() and any(x.requires_grad for x in (*inputs, *weights)):
            raise ValueError("the mutable SSD cache is inference-only")
        phase = self._lengths[slots[0]] % 128
        if any(self._lengths[i] % 128 != phase for i in slots):
            raise ValueError("group requests by chunk phase before appending")

        weights = tuple(w.contiguous() for w in weights)
        with torch.cuda.device(z.device):
            if z.size(1) == 1:
                out = step(inputs, weights, self, ids, phase)
            elif not phase:
                out = prefill(inputs, weights, self, ids)
            else:
                count = min(128 - phase, z.size(1))
                parts = [
                    step(tuple(x[:, i : i + 1] for x in inputs), weights, self, ids, phase + i)
                    for i in range(count)
                ]
                if count < z.size(1):
                    parts.append(prefill(tuple(x[:, count:] for x in inputs), weights, self, ids))
                out = torch.cat(parts, dim=1)
            for i in slots:
                self._lengths[i] += z.size(1)
        return out


def mamba2_ssd_mixer_decode(z, xbc, dt, *weights, cache: Mamba2StateCache, slots):
    """Advance exactly one token per active slot."""
    if z.ndim != 3 or z.size(1) != 1:
        raise ValueError("decode requires a single step per sequence")
    return cache.append(z, xbc, dt, *weights, slots=slots)


def build_ssd_mixer():
    """Materialize the strict registry binding without an implicit vendor fallback."""
    return mamba2_ssd_mixer
