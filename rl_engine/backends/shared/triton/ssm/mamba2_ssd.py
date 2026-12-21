# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton launch schedule shared by full sequence and open-chunk replay."""

import torch
import triton

from . import pointwise as pw
from . import ssd_scan as scan

_FLAGS = dict(enable_fp_fusion=False)


def _states(v, delta, a, initial, g=None):
    batch, t, _ = v.shape
    h = initial.shape[1]
    k = triton.cdiv(t, 128)
    states = initial.new_empty((batch, k, h, 64, 128))
    final = torch.empty_like(initial)
    scan.summary[(batch * k * h, 8)](
        v, delta, a, g, states, t, k, h, g is not None, num_warps=4, **_FLAGS
    )
    scan.carry[(batch * h, 32)](
        states, a, initial, final, t, k, h, g is not None, num_warps=4, **_FLAGS
    )
    return states, final


def forward(z, xbc, dt, weight, bias, dt_bias, a_log, d, gamma, initial, halo):
    b, t, h = dt.shape
    k = triton.cdiv(t, 128)
    c = h * 96
    u = torch.cat((halo.transpose(1, 2).to(xbc.dtype), xbc), dim=1)
    v = torch.empty_like(xbc)
    pw.conv_silu[(b * t, c // 128)](u, weight, bias, v, t, c, 128, **_FLAGS)
    delta = z.new_empty((b, k, h, 128), dtype=torch.float32)
    a = torch.empty_like(delta)
    scan.prefix[(b * k * h,)](dt, dt_bias, a_log, delta, a, t, k, h, num_warps=1, **_FLAGS)
    gram = z.new_empty((b, k, h // 8, 128, 128), dtype=torch.float32)
    scan.gram[(b * k * h // 8, 4)](v, gram, t, k, h, num_warps=4, **_FLAGS)
    states, final = _states(v, delta, a, initial)
    y = torch.empty_like(z, dtype=torch.float32)
    scan.output[(b * k * h, 4)](v, delta, a, gram, states, d, y, t, k, h, num_warps=4, **_FLAGS)
    out = torch.empty_like(z)
    pw.gated_norm[(b * t * h // 8,)](
        y, z, gamma, out, None, None, None, None, h * 64, False, **_FLAGS
    )
    tail = u[:, -3:].transpose(1, 2).contiguous()
    return (
        out,
        final,
        tail,
        (z, dt, weight, bias, dt_bias, a_log, d, gamma, u, v, delta, a, gram, states, y),
    )


def reduce_rows(rows):
    """Accumulate already canonical chunk rows in increasing logical order."""
    total = rows.new_empty(rows.shape[1])
    pw.sum_rows[(triton.cdiv(rows.shape[1], 128),)](
        rows.contiguous(), total, rows.shape[0], rows.shape[1], **_FLAGS
    )
    return total


def backward(tape, final, grad, dstate, dhalo):
    from . import ssd_backward as rev

    z, dt, weight, bias, dt_bias, a_log, d, gamma, u, v, delta, a, gram, states, y = tape
    b, t, h = dt.shape
    k = triton.cdiv(t, 128)
    count = b * k * h
    c = h * 96
    width = 5 * c + 3 * h + h * 64
    rows = y.new_empty((b * k, width))
    dy = torch.empty_like(y)
    dz = torch.empty_like(z)
    dg = torch.empty_like(y)
    pw.gated_norm[(b * t * h // 8,)](
        y, z, gamma, None, grad.contiguous(), dy, dz, dg, h * 64, True, **_FLAGS
    )
    ds, dinitial = _states(v, delta, a, dstate.contiguous(), dy)
    dcb = y.new_empty((count, 128, 128))
    rev.gram_grad[(count, 4)](dy, v, delta, a, dcb, t, k, h, **_FLAGS)
    dx = torch.empty_like(y)
    dd = torch.empty_like(a)
    dskip = torch.empty_like(a)
    da = torch.empty_like(a)
    rev.input_grad[(count, 4)](dy, v, delta, a, gram, ds, d, dx, dd, dskip, t, k, h, **_FLAGS)
    db = y.new_empty((b, t, h, 128))
    dc = torch.empty_like(db)
    rev.bc_grad[(count, 8)](dy, v, delta, a, dcb, states, ds, db, dc, da, t, k, h, **_FLAGS)
    ddt = torch.empty_like(dt)
    rev.decay_grad[(count,)](
        dt,
        dt_bias,
        a_log,
        delta,
        dd,
        da,
        dskip,
        states,
        final,
        ds,
        ddt,
        rows,
        t,
        k,
        h,
        width,
        **_FLAGS,
    )
    dp = y.new_empty(v.shape)
    pw.conv_adjoint[(b * t, c // 128)](u, weight, bias, dx, db, dc, dp, t, h, **_FLAGS)
    dxbc = torch.empty_like(v)
    prev = y.new_empty((b, c, 3))
    pw.input_adjoint[(b * (t + 3), c // 128)](
        dp, weight, dhalo.contiguous(), dxbc, prev, t, c, **_FLAGS
    )
    pw.conv_weight_rows[(b * k, c // 32)](u, dp, dg, rows, t, k, h, width, **_FLAGS)
    return dz, dxbc, ddt, dinitial, prev, rows
