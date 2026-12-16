# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-request GDN fixture for the QW4-31 backward chain."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence


class TinyGDN(nn.Module):
    """Two Q/K heads, four value heads, and a fresh FP32 state per request."""

    def __init__(self, width: int):
        super().__init__()
        self.contract = GDNContract(2, 4, 4, 4, scale=0.5)
        self.in_proj_qkv = nn.Linear(width, 32, bias=False)
        self.conv1d = nn.Conv1d(32, 32, kernel_size=4, groups=32, bias=False)
        self.in_proj_a = nn.Linear(width, 4, bias=False)
        self.in_proj_b = nn.Linear(width, 4, bias=False)
        self.A_log = nn.Parameter(torch.zeros(4))
        self.dt_bias = nn.Parameter(torch.zeros(4))
        self.in_proj_z = nn.Linear(width, 16, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(4))
        self.out_proj = nn.Linear(16, width, bias=False)

    def _recurrent(self, qkv: Tensor, a: Tensor, b: Tensor, state: Tensor) -> Tensor:
        # Expand the Q/K heads explicitly, independent of the reference's paged step.
        qk, v = qkv.float().split(16, dim=-1)
        qk = qk.reshape(-1, 4, 4)
        qk = qk / (qk.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        q, k = qk.repeat_interleave(2, dim=1).chunk(2, dim=1)
        v = v.reshape(-1, 4, 4)
        decay = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())).exp()
        beta = b.float().sigmoid()
        outputs = []
        for t in range(qkv.size(0)):
            state = state * decay[t, :, None, None]
            key = k[t, :, None, :]
            delta = beta[t, :, None] * (v[t] - (state * key).sum(-1))
            state = state + delta.unsqueeze(-1) * key
            outputs.append((state * (q[t, :, None, :] * self.contract.scale)).sum(-1))
        return torch.stack(outputs)

    def forward(self, x: Tensor, *, golden: bool) -> Tensor:
        # QW4-18 keeps the causal convolution, SiLU and recurrence in FP32.
        padded = F.pad(self.in_proj_qkv(x).T.float(), (3, 0))
        qkv = F.silu(F.conv1d(padded, self.conv1d.weight.float(), groups=self.conv1d.groups).T)
        a, b = self.in_proj_a(x), self.in_proj_b(x)
        state = x.new_zeros((4, 4, 4), dtype=torch.float32)
        if golden:
            y, _ = gated_delta_rule_sequence(
                qkv,
                a,
                b,
                self.A_log.float(),
                self.dt_bias.float(),
                state.unsqueeze(0),
                torch.tensor([0]),
                torch.tensor([0, x.size(0)]),
                contract=self.contract,
            )
        else:
            y = self._recurrent(qkv, a, b, state)
        y = y.to(x.dtype)
        z = self.in_proj_z(x).reshape_as(y)
        y = F.rms_norm(y.float(), (4,), self.norm_weight.float(), eps=1e-6)
        return self.out_proj((y * F.silu(z.float())).flatten(1).to(x.dtype))
