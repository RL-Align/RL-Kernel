# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The adjacent-pair summation trees (``backends/shared/triton/pair_tree``).

Each helper must give exactly the sum of a PyTorch adjacent-pair tree over the zero-padded block,
for any ``num_warps`` and for any power-of-two block that holds the data (padding with ``+0.0``
does not change the sum). ``tl.sum`` is printed next to it for contrast, not checked: its order
is Triton's.
"""

from __future__ import annotations

import pytest
import torch

triton = pytest.importorskip("triton")

from rl_engine.backends.shared.triton.pair_tree import (  # noqa: E402
    pair_tree_sum,
    pair_tree_sum_rows,
)

tl = triton.language

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@triton.jit
def _sum_1d(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * n + offs, mask=offs < n, other=0.0)
    tl.store(out_ptr + row, pair_tree_sum(x))


@triton.jit
def _sum_rows(x_ptr, out_ptr, rows, n, M: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    offs = tl.arange(0, BLOCK)
    keep = (r[:, None] < rows) & (offs[None, :] < n)
    x = tl.load(x_ptr + r[:, None] * n + offs[None, :], mask=keep, other=0.0)
    tl.store(out_ptr + r, pair_tree_sum_rows(x), mask=r < rows)


def _reference(x: torch.Tensor, block: int) -> torch.Tensor:
    pad = x.new_zeros(x.shape[0], block)
    pad[:, : x.shape[1]] = x
    while pad.shape[1] > 1:
        pad = pad[:, 0::2] + pad[:, 1::2]
    return pad[:, 0]


def _data(rows: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # wide dynamic range, so a different order shows in the bits
    return (torch.randn(rows, n, generator=g) * torch.logspace(-3, 3, n)).cuda()


@requires_cuda
@pytest.mark.parametrize("n", [1, 2, 5, 64, 1000, 2048, 5120, 100000])
@pytest.mark.parametrize("num_warps", [1, 4, 8])
def test_pair_tree_sum_is_the_adjacent_pair_order(n, num_warps):
    x = _data(19, n, n)
    block = triton.next_power_of_2(n)
    for b in (block, 2 * block):  # padding does not change the sum
        out = torch.empty(19, device="cuda")
        _sum_1d[(19,)](x, out, n, BLOCK=b, num_warps=num_warps)
        assert torch.equal(out, _reference(x, block))


@requires_cuda
@pytest.mark.parametrize(("n", "m"), [(64, 32), (50, 16), (1024, 4), (2048, 8)])
@pytest.mark.parametrize("num_warps", [4, 8])
def test_pair_tree_sum_rows_is_the_adjacent_pair_order(n, m, num_warps):
    rows = 37
    x = _data(rows, n, n + 1)
    block = triton.next_power_of_2(n)
    out = torch.empty(rows, device="cuda")
    _sum_rows[(triton.cdiv(rows, m),)](x, out, rows, n, M=m, BLOCK=block, num_warps=num_warps)
    assert torch.equal(out, _reference(x, block))


_KERNEL_MODULES = (
    "rl_engine.backends.shared.triton.norm.rmsnorm",
    "rl_engine.backends.shared.triton.loss.grpo_loss",
    "rl_engine.backends.shared.triton.loss.ratio_kl",
    "rl_engine.backends.shared.triton.logprob.batch_invariant_logp",
    "rl_engine.backends.shared.triton.logprob.linear_logp",
    "rl_engine.backends.shared.triton.logprob.vocab_parallel_logp",
)


@pytest.mark.parametrize("module", _KERNEL_MODULES)
def test_pair_tree_kernels_read_no_global_constexpr(module):
    """Triton re-checks every global a kernel reads on each launch, and comparing two
    ``tl.constexpr`` objects there costs about 1 us of host time per launch. The helpers keep
    their bound as a literal, so no kernel that calls them records one. No GPU needed."""
    import importlib

    from triton.runtime.jit import JITFunction

    from rl_engine.backends.shared.triton.autotuning import TunableKernel

    mod = importlib.import_module(module)
    # Tuned kernels are bound to their module name as a wrapper around the JIT function.
    values = [k.kernel if isinstance(k, TunableKernel) else k for k in vars(mod).values()]
    kernels = [k for k in values if isinstance(k, JITFunction) and k.__module__ == module]
    assert kernels, f"no Triton kernel in {module}"
    for kernel in [*kernels, _sum_1d, _sum_rows]:
        kernel.cache_key  # noqa: B018 - computes used_global_vals
        found = [
            name
            for (name, _), (val, _) in kernel.used_global_vals.items()
            if isinstance(val, tl.constexpr)
        ]
        assert not found, f"{kernel.fn.__name__} reads global constexpr {found} on every launch"
