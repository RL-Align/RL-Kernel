# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-16: strict temporal chunks for packed training forward and prefill."""

from itertools import accumulate
from typing import Literal

import torch

from rl_engine.contracts.operators.gdn import GDNContract


def _active_sequences(boundaries, valid_mask):
    """Longest first so each round's survivors form a prefix of the compact bank."""
    rows = torch.arange(boundaries[-1], device="cpu")
    live = []
    for seq, (start, end) in enumerate(zip(boundaries, boundaries[1:], strict=False)):
        tokens = rows[start:end]
        if valid_mask is not None:
            tokens = tokens[valid_mask[start:end]]
        if tokens.numel():
            live.append((seq, tokens))

    return sorted(live, key=lambda pair: pair[1].numel(), reverse=True)


def _wy_factors(qkv, a, b, A_log, dt_bias, contract, valid):
    """Factor independent temporal blocks together, without predicting any states.

    For token i, p_i is decay from block start, and R_ij is decay after j
    through i. S_i = p_i S_in + sum_{j<=i} R_ij delta_j k_j^T.
    Solve one unit lower triangular system for [U, W] per block. Then
    delta = U - W @ S_in.T, so only this last substitution depends on S_in.
    """
    h, hv = contract.num_k_heads, contract.num_v_heads
    k, v = contract.key_dim, contract.value_dim
    width = qkv.shape[1]

    def grouped(x):
        x = x.float().unflatten(-1, (h, k))
        if contract.use_qk_l2norm:
            x = x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        return x.repeat_interleave(hv // h, dim=2).transpose(1, 2)

    keys = grouped(qkv[..., h * k : 2 * h * k])
    values = qkv[..., 2 * h * k :].float().unflatten(-1, (hv, v)).transpose(1, 2)
    beta = b.float().sigmoid().transpose(1, 2).unsqueeze(-1)
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    if valid is not None:
        g.masked_fill_(~valid.unsqueeze(-1), 0.0)
    decay = g.exp().transpose(1, 2)
    prefix = decay.cumprod(-1).unsqueeze(-1)
    # Direct products avoid division by a prefix that may have underflowed.
    pos = torch.arange(width, device=qkv.device)
    after = pos[:, None] > pos[None, :]
    relative = torch.where(after, decay.unsqueeze(-1), 1.0).cumprod(-2).tril()
    kt = keys.transpose(-1, -2)
    lower = (beta * relative * (keys @ kt)).tril(-1)
    rhs = torch.cat((values, prefix * keys), dim=-1).mul_(beta)
    uw = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    del lower, rhs, values
    u, w = uw.split((v, k), dim=-1)
    return u, w, keys, prefix, relative


def _wy_window(qkv, a, b, A_log, dt_bias, state, offsets, contract, backend):
    """Batch multiple rounds of WY solves, then propagate actual block states."""
    if len(qkv) == len(offsets[0]) - 1:
        # A one-position block has no internal dependency to solve.
        positions = torch.arange(len(qkv) + 1, device=qkv.device)
        y, final = _local_equations(
            qkv, a, b, A_log, dt_bias, state[: len(qkv)], contract, backend, positions
        )
        state[: len(qkv)] = final
        return y
    lengths = [
        end - start
        for bounds in offsets
        for start, end in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    width = max(lengths)
    uniform = len(qkv) == len(lengths) * width
    valid = None
    if not uniform:
        # Trailing padding has identity decay and zero updates. This makes
        # the last row of every padded block a valid carry boundary.
        lens = torch.tensor(lengths, device=qkv.device)
        pos = torch.arange(width, device=qkv.device)
        rows = (lens.cumsum(0) - lens)[:, None] + pos
        valid = pos < lens[:, None]
        rows = rows.clamp_max(len(qkv) - 1)

    def pack(x):
        if uniform:
            return x.unflatten(0, (len(lengths), width))
        return torch.where(valid.unsqueeze(-1), x[rows], 0.0)

    u, w, keys, prefix, relative = _wy_factors(
        pack(qkv), pack(a), pack(b), A_log, dt_bias, contract, valid
    )
    ys = []
    start = row = 0
    for bounds in offsets:
        n = len(bounds) - 1
        block = slice(start, start + n)
        incoming = state[:n]
        st = incoming.float().transpose(-1, -2)
        delta = u[block] - w[block] @ st
        # Compute the whole incoming state trajectory, not just S_end.
        # No recurrent prefix is needed to start the local equations.
        prev = _wy_inputs(
            delta, keys[block], prefix[block], relative[block], incoming, lengths[block]
        )
        end = row + bounds[-1]
        values, final = _certify(
            qkv[row:end],
            a[row:end],
            b[row:end],
            A_log,
            dt_bias,
            prev,
            bounds,
            contract,
            backend,
        )
        state[:n] = final
        ys.append(values)
        row = end
        start += n
    return torch.cat(ys).to(qkv.dtype)


def _wy_inputs(delta, keys, prefix, relative, initial, lengths):
    """Materialize S_in, S_1, ..., S_(C-1) for each request in parallel."""
    if max(lengths) == 1:
        return initial
    weights = relative[:, :, :-1].unsqueeze(-2) * delta.transpose(-1, -2).unsqueeze(2)
    states = weights @ keys.unsqueeze(2)
    states += prefix[:, :, :-1].unsqueeze(-1) * initial.float().unsqueeze(2)
    states = states.transpose(1, 2).to(initial.dtype)
    return torch.cat(
        [
            x
            for i, length in enumerate(lengths)
            for x in (initial[i : i + 1], states[i, : length - 1])
        ]
    )


def _local_equations(qkv, a, b, A_log, dt_bias, incoming, contract, backend, positions):
    """One independent equation per temporal position. No time loop in a lane."""
    if backend == "torch":
        from rl_engine.reference.linear_attn import GatedDeltaRuleRecurrentStepOp

        # Slot zero is reserved only by the legacy step.
        bank = torch.cat((torch.zeros_like(incoming[:1]), incoming))
        values, updated = GatedDeltaRuleRecurrentStepOp()(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            bank,
            positions[1:],
            scale=contract.scale,
            num_k_heads=contract.num_k_heads,
            use_qk_l2norm=contract.use_qk_l2norm,
        )
        return values[:, 0], updated[1:]

    from rl_engine.backends.shared.triton.linear_attn import gated_delta_rule as gdn

    # One slot per position keeps the provider's launch independent of time.
    with torch.cuda.device(qkv.device):
        return gdn.launch_gated_delta_rule_recurrent(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            incoming,
            positions[:-1],
            positions,
            num_k_heads=contract.num_k_heads,
            scale=contract.scale,
            use_qk_l2norm=contract.use_qk_l2norm,
            profile=contract.profile,
        )


def _certify(qkv, a, b, A_log, dt_bias, prev, bounds, contract, backend):
    """Solve the rounded equations in parallel by Jacobi iteration.

    A changed store invalidates only its immediate successor, never another
    request. Stop revisiting positions whose incoming bits did not change.
    Even without contraction the first r states are exact after r sweeps, so
    the strictly causal dependency graph guarantees finite termination.
    """
    device = qkv.device
    bits = torch.int32 if prev.dtype == torch.float32 else torch.int16
    positions = torch.arange(len(qkv) + 1, device=device)
    y = qkv.new_empty((len(qkv), contract.num_v_heads, contract.value_dim))
    # Ragged batches have no edges between requests. Compact only the
    # affected successors, retaining outputs even when a BF16 store hides
    # the change to the pre-rounding readout.
    ends = {end - 1: i for i, end in enumerate(bounds[1:])}
    final = prev.new_empty((len(ends), *prev.shape[1:]))
    todo = list(range(len(qkv)))
    while todo:
        rows = torch.tensor(todo, device=device)
        values, updated = _local_equations(
            qkv[rows],
            a[rows],
            b[rows],
            A_log,
            dt_bias,
            prev[rows],
            contract,
            backend,
            positions[: len(todo) + 1],
        )
        y.index_copy_(0, rows, values)
        edges = []
        for i, t in enumerate(todo):
            if t in ends:
                final[ends[t]].copy_(updated[i])
            else:
                edges.append(i)
        if not edges:
            break
        src = torch.tensor(edges, device=device)
        dst = rows[src] + 1
        new = updated.index_select(0, src)
        old = prev.index_select(0, dst)
        changed = (new.view(bits) != old.view(bits)).flatten(1).any(1).tolist()
        prev.index_copy_(0, dst, new)
        todo = [todo[i] + 1 for i, dirty in zip(edges, changed, strict=True) if dirty]
    return y, final


def _windows(tokens, chunk_size):
    """Group complete rounds by the number of live blocks, including ragged tails."""
    pending = list(tokens)
    plan = []
    blocks = 0
    consumed = 0
    while pending:
        if blocks + len(pending) > 8:
            yield plan
            plan = []
            blocks = 0
        size = min(4, chunk_size - consumed % chunk_size)
        pieces = [t[:size] for t in pending]
        plan.append((pieces, list(accumulate((p.numel() for p in pieces), initial=0))))
        blocks += len(pieces)
        consumed += size
        pending = [t[size:] for t in pending if t.numel() > size]
    if plan:
        yield plan


def _fused_blocks(args, contract, chunk_size, valid_mask):
    from rl_engine.backends.shared.triton.linear_attn.qwen4_gdn_chunked_forward import run

    x, a, b, al, bias, state, slots, bounds = args
    with torch.cuda.device(x.device):
        if valid_mask is None:
            return run(args, contract, chunk_size)

        # Compact once. No padded Q/K or gate (including NaNs) enters the kernel.
        prefix = torch.nn.functional.pad(valid_mask.cumsum(0), (1, 0))
        compact = prefix[bounds.long()]
        rows = valid_mask.nonzero().flatten().to(x.device)
        inputs = [t.index_select(0, rows) for t in (x, a, b)]
        y, bank = run(
            (*inputs, al, bias, state, slots, compact),
            contract,
            chunk_size,
        )
        return y.new_zeros((len(x), *y.shape[1:])).index_copy_(0, rows, y), bank


def qwen4_gdn_chunked_forward(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    contract: GDNContract,
    chunk_size: int,
    valid_mask: torch.Tensor | None = None,
    backend: Literal["torch", "triton"] = "torch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [T, HV, V] output and an independent complete [blocks, HV, V, K] bank.

    Inputs follow gated_delta_rule_sequence. Offsets span physical rows, including
    padding. Optional CPU bool valid_mask[T] selects real tokens. Skipped rows
    produce zeros and never advance state. chunk_size counts real tokens per
    sequence. Pass the returned bank unchanged to continue prefill.

    "torch" follows the sequence reference. On CUDA, "triton" follows
    contract.profile: vllm_decode_v1 for serving and train_fp32_v1 for
    QW4-18 training and matching QW4-17 decode (FP32 state only).
    Inputs are post-convolution. Forward only, without graph capture.

    Both Triton implementations certify predicted inputs bit for bit.
    SM90 fuses four positions, sharing a projection for BF16 state
    and using a compact WY solve for FP32 state. Other shapes
    use batched triangular solves and the provider's single-step equations
    in parallel, with host synchronization for convergence. A chunk can
    contain multiple tiles. Tiles pass the exact carry in sequence.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(contract, GDNContract):
        raise ValueError("contract must be a GDNContract")
    # Match recurrent/decode: widen stored BF16 gate parameters exactly.
    if A_log.dtype == torch.bfloat16:
        A_log = A_log.float()
    if dt_bias.dtype == torch.bfloat16:
        dt_bias = dt_bias.float()
    boundaries = contract.validate(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
    if valid_mask is not None and (
        valid_mask.device.type != "cpu"
        or valid_mask.dtype != torch.bool
        or valid_mask.shape != (boundaries[-1],)
    ):
        raise ValueError("valid_mask must be a CPU bool vector of length T")
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (mixed_qkv, a, b, A_log, dt_bias, state)
    ):
        raise NotImplementedError("QW4-16 is forward only; use torch.no_grad() or QW4-18")

    device = mixed_qkv.device
    if backend == "triton":
        if device.type != "cuda" or torch.version.hip is not None:
            raise ValueError("triton requires NVIDIA CUDA")
        import triton

        if contract.profile == "train_fp32_v1":
            if mixed_qkv.dtype == torch.float16:
                raise ValueError("QW4-18 requires FP32 or BF16 activations")
        elif mixed_qkv.dtype != torch.float32 and state.dtype == torch.float32:
            # On A30 the same one-hot fixture returns 0 instead of 0.04419 on
            # 3.3.1. Both 3.4.0 and 3.8.0 pass. Keep the requested state dtype.
            if triton.__version__.split("+")[0] == "3.3.1":
                raise ValueError(
                    "Triton 3.3.1 miscomputes FP16/BF16 QKV with FP32 state; "
                    "use Triton 3.4.0 or 3.8.0, or select backend='torch'"
                )
        if max(contract.key_dim, contract.value_dim) > 128:
            raise ValueError("triton requires K,V <= 128")
        # A change of reduction layout or compiler needs fresh bitwise qualification.
        if (
            contract == GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=contract.profile)
            and mixed_qkv.dtype in (torch.float32, torch.bfloat16)
            and mixed_qkv.numel() <= 2**31
            and len(indices) <= 65535
            and torch.cuda.get_device_capability(device) == (9, 0)
            and triton.__version__ in ("3.4.0", "3.8.0")
        ):
            return _fused_blocks(
                (mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens),
                contract,
                chunk_size,
                valid_mask,
            )
    elif backend != "torch":
        raise ValueError("unknown GDN backend")

    active = _active_sequences(boundaries, valid_mask)
    out = mixed_qkv.new_zeros((boundaries[-1], contract.num_v_heads, contract.value_dim))
    bank = state.clone(memory_format=torch.contiguous_format)
    if not active:
        return out, bank

    A_log, dt_bias = A_log.contiguous(), dt_bias.contiguous()
    # At most eight simultaneous four-position tiles, even for long chunks.
    for first in range(0, len(active), 8):
        seqs, tokens = zip(*active[first : first + 8], strict=True)
        slots = indices.index_select(0, torch.tensor(seqs, device=device)).long()
        carry = state.index_select(0, slots)
        for plan in _windows(tokens, chunk_size):
            offsets = [bounds for _, bounds in plan]
            rows = torch.cat([piece for pieces, _ in plan for piece in pieces]).to(device)
            with torch.autocast(device_type=device.type, enabled=False):
                values = _wy_window(
                    mixed_qkv.index_select(0, rows),
                    a.index_select(0, rows),
                    b.index_select(0, rows),
                    A_log,
                    dt_bias,
                    carry,
                    offsets,
                    contract,
                    backend,
                )
            out.index_copy_(0, rows, values)
        bank.index_copy_(0, slots, carry)
    return out, bank


class Qwen4GDNChunkedForwardOp:
    """Pin the semantic registry entry to the CUDA backend."""

    def __call__(self, *args, **kwargs):
        return qwen4_gdn_chunked_forward(*args, backend="triton", **kwargs)
