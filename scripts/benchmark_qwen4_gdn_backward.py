# SPDX-License-Identifier: Apache-2.0
"""QW4-18 single and packed training comparisons."""

import argparse
import json
import statistics
import time
from importlib.metadata import version

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn, qwen4_gdn_conv_training

C = GDNContract(16, 32, 128, 128, 128**-0.5)
NAMES = ("out", "final", "mixed_qkv", "a", "b", "A_log", "dt_bias", "state")
CHAIN_NAMES = ("out", "conv_final", "final", "x", "weight", "history", *NAMES[3:])


def inputs(lengths, state_dtype, device):
    gen = torch.Generator(device=device).manual_seed(18)
    t = sum(lengths)
    shapes = [(t, 8192), (t, 32), (t, 32), (32,), (32,), (len(lengths), 32, 128, 128)]

    def draw(shape, dtype):
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * 0.1).to(
            dtype
        )

    args = [
        draw(s, d).requires_grad_()
        for s, d in zip(
            shapes, [torch.bfloat16] * 3 + [torch.float32] * 2 + [state_dtype], strict=True
        )
    ]
    return args, (draw((t, 32, 128), torch.bfloat16), draw(shapes[-1], state_dtype))


def prepare(args, c):
    x, a, b, al, bias, state = args
    h, hv, k, v = c.num_k_heads, c.num_v_heads, c.key_dim, c.value_dim
    q, key, value = x.split((h * k, h * k, hv * v), dim=-1)

    def normalize(z):
        z = z.float().reshape(-1, h, k)
        return z / (z.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    return (
        normalize(q),
        normalize(key),
        value.reshape(-1, hv, v),
        -al.exp() * F.softplus(a.float() + bias),
        b.float().sigmoid(),
        state,
    )


def eager(args, lengths, c=C):
    """Match the training operator with FP32 state throughout replay."""
    q, k, v, g, beta, state = prepare(args, c)
    if state.dtype != torch.float32:
        raise ValueError("benchmark requires FP32 recurrent state")
    group = c.num_v_heads // c.num_k_heads
    q = (q * c.scale).repeat_interleave(group, 1)
    k = k.repeat_interleave(group, 1)
    # Unbind once so backward does not scatter each token into a full T-row buffer.
    steps = zip(
        q.unbind(), k.unbind(), v.float().unbind(), g.exp().unbind(), beta.unbind(), strict=True
    )
    outputs, bank = [], []
    if sum(lengths) != v.shape[0]:
        raise ValueError("request lengths must span the input")
    for slot, length in enumerate(lengths):
        h = state[slot].float()
        for _ in range(length):
            qt, kt, vt, decay, bt = next(steps)
            d = h * decay[:, None, None]
            r = vt - torch.bmm(d, kt.unsqueeze(-1)).squeeze(-1)
            h = d + (bt[:, None] * r).unsqueeze(-1) * kt[:, None, :]
            outputs.append(torch.bmm(h, qt.unsqueeze(-1)).squeeze(-1))
        bank.append(h)
    return torch.stack(outputs).to(v.dtype), torch.stack(bank).to(state.dtype)


def fla_forward(args, bounds, chunk):
    q, k, v, g, beta, state = prepare(args, C)
    # FLA uses K-major state by default. Include layout conversion and
    # normalized Q/K quantization in its measured path.
    out, final = chunk(
        q=q.bfloat16()[None],
        k=k.bfloat16()[None],
        v=v.bfloat16().contiguous()[None],
        g=g[None],
        beta=beta[None],
        scale=C.scale,
        initial_state=state.transpose(-1, -2).contiguous(),
        output_final_state=True,
        cu_seqlens=bounds,
        use_qk_l2norm_in_kernel=False,
    )
    return out.squeeze(0), final.transpose(-1, -2).contiguous()


def fla_chain(args, slots, bounds, device_bounds, chunk):
    """Same FP32 SiLU convolution and state edges, BF16 Q/K/V at the FLA boundary."""
    from rl_engine.ops.linear_attn import causal_conv1d_sequence

    x, weight, history, a, b, al, bias, state = args
    mixed, final_history = causal_conv1d_sequence(
        x.float(), weight.float(), history.float(), slots, bounds, activation="silu"
    )
    out, final = fla_forward((mixed, a.float(), b.float(), al, bias, state), device_bounds, chunk)
    return out, final_history, final


def measure(forward, args, seeds, warmups, repeats):
    for _ in range(warmups):
        torch.autograd.grad(forward(), args, seeds)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        wall = time.perf_counter()
        start.record()
        out = forward()
        middle.record()
        grads = torch.autograd.grad(out, args, seeds)
        end.record()
        torch.cuda.synchronize()
        samples.append(
            (
                (time.perf_counter() - wall) * 1000,
                start.elapsed_time(middle),
                middle.elapsed_time(end),
            )
        )
        del out, grads
    peak = torch.cuda.max_memory_allocated()
    wall, fwd, bwd = map(statistics.median, zip(*samples, strict=True))
    out = forward()
    result = [x.detach().cpu() for x in (*out, *torch.autograd.grad(out, args, seeds))]
    if not all(torch.isfinite(x).all() for x in result):
        raise ValueError("nonfinite output or gradient")
    return (
        dict(
            wall_ms=wall,
            forward_ms=fwd,
            backward_ms=bwd,
            peak_mib=peak / 2**20,
            incremental_mib=(peak - baseline) / 2**20,
            samples_wall_fwd_bwd_ms=samples,
        ),
        result,
    )


def eager_chain(args, lengths, c=C):
    """Depthwise width-four FIR with the same FP32 bridge and state edges."""
    x, w, history, a, b, al, bias, state = args
    rows, banks = [], []
    for prev, chunk in zip(history.unbind(), x.split(lengths), strict=True):
        window = torch.cat((prev.float(), chunk.float().T), dim=1)
        banks.append(window[:, -3:])
        if chunk.shape[0]:
            taps = window.unfold(1, 4, 1)
            rows.append(F.silu((taps * w.float().reshape(-1, 1, 4)).sum(-1)).T)
    out, final = eager((torch.cat(rows), a.float(), b.float(), al, bias, state), lengths, c)
    return out.to(x.dtype), torch.stack(banks), final


def chain_inputs(args, seeds):
    x = args[0]
    gen = torch.Generator(device=x.device).manual_seed(418)

    def draw(shape):
        return torch.randn(shape, generator=gen, device=x.device) * 0.25

    weight = draw((x.shape[1], 1, 4)).to(x.dtype).requires_grad_()
    history = draw((args[-1].shape[0], x.shape[1], 3)).requires_grad_()
    return [x, weight, history, *args[1:]], (seeds[0], draw(history.shape), seeds[1])


def compare(result, reference, names=NAMES):
    errors = {}
    for name, x, y in zip(names, result, reference, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(
                f"{name} layout or dtype mismatch: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
            )
        errors[name] = (x.float() - y.float()).abs().max().item()
    return errors


def benchmark(lengths, options, chunk):
    args, seeds = inputs(lengths, torch.float32, "cuda")
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    device_bounds = bounds.cuda()
    slots = torch.arange(len(lengths), device="cuda")
    if options.chain:
        args, seeds = chain_inputs(args, seeds)
    baseline = eager_chain if options.chain else eager
    operator = qwen4_gdn_conv_training if options.chain else qwen4_gdn
    methods = {"eager": lambda: baseline(args, lengths)}
    if chunk is not None:
        if options.chain:
            methods["fla"] = lambda: fla_chain(args, slots, bounds, device_bounds, chunk)
        else:
            methods["fla"] = lambda: fla_forward(args, device_bounds, chunk)
    for interval in (8, 32):
        methods[f"triton_c{interval}"] = lambda interval=interval: operator(
            *args, slots, bounds, contract=C, gradient_policy=POLICY, checkpoint_interval=interval
        )
    times = {}
    reference = None
    failed = False
    for name, method in methods.items():
        row = dict(lengths=lengths, state=str(args[-1].dtype), method=name, chain=options.chain)
        try:
            data, result = measure(method, args, seeds, options.warmups, options.repeats)
            if name == "eager":
                reference = result
            if reference is not None:
                row["max_abs_vs_eager"] = compare(
                    result, reference, CHAIN_NAMES if options.chain else NAMES
                )
            times[name] = data["wall_ms"]
            row.update(data, tokens_per_second=sum(lengths) * 1000 / times[name])
            if name.startswith("triton"):
                if chunk is not None and "fla" not in times:
                    row["fla_comparison"] = "unavailable"
                row["speedup_vs"] = {
                    k: v / times[name] for k, v in times.items() if k in ("eager", "fla")
                }
            del result
        except torch.cuda.OutOfMemoryError:
            failed |= name != "fla"
            row["error"] = "CUDA out of memory"
            row["optional_baseline"] = name == "fla"
        except (ValueError, TypeError, RuntimeError, AssertionError) as exc:
            if name != "fla":
                raise
            row["optional_baseline"] = True
            row["error"] = repr(exc)
        if "error" in row:
            # Release failed method allocations after the exception traceback unwinds.
            torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--chain", action="store_true", help="include convolution and history VJP")
    parser.add_argument(
        "--fla",
        action="store_true",
        help="Also run installed flash-linear-attention for FP32 state",
    )
    parser.add_argument(
        "--quick", action="store_true", help="128 tokens only, one warmup and two samples"
    )
    options = parser.parse_args()
    if options.quick:
        options.warmups, options.repeats = 1, 2
    if min(options.warmups, options.repeats) < 1:
        parser.error("warmups and repeats must be positive")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("NVIDIA CUDA required")
    import triton

    chunk = None
    if options.fla:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        chunk = chunk_gated_delta_rule
    torch.backends.cuda.matmul.allow_tf32 = False
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                triton=triton.__version__,
                gpu=torch.cuda.get_device_name(),
                capability=torch.cuda.get_device_capability(),
                policy=POLICY,
                seed=18,
                convolution_seed=418 if options.chain else None,
                options=vars(options),
                fla=version("flash-linear-attention") if chunk else None,
            )
        ),
        flush=True,
    )
    failed = False
    cases = [(128,)] if options.quick else [(128,), (512,), (2048,), (4096,), (128, 384, 512, 1024)]
    for lengths in cases:
        failed |= benchmark(lengths, options, chunk)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
