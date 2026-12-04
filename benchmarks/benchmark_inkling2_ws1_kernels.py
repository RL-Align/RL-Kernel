# SPDX-License-Identifier: Apache-2.0
"""Time the INK-56 WS1 Triton rows against the implementations they replace.

Inkling 2 Mini shapes: hidden 2304, vocabulary 201024 (200058 valid), K/V
width 1024 (8 heads x 128), O projection 3072 -> 2304, kernel size 4. For each
row and token count, median milliseconds (``triton.testing.do_bench``) of:

* INK-06 embedding: ``F.embedding`` vs Triton, forward and forward+backward
  (the SM90 ``_C`` embedding is not built on SM100, reported as missing);
* INK-10 short conv (2304 and 1024 channels): Miles eager ``ShortConv``,
  the scalar ``_C`` kernel ([1, T, C] contract) and Triton;
* INK-16 dynamic K/V conv: Miles eager (cuBLAS coefficients), scalar ``_C``
  (precomputed per-channel coefficients, both streams) and Triton (det-GEMM
  coefficients + conv);
* INK-17 O projection + residual: Triton and cuBLAS ``F.linear`` + add for
  scale at 3072 -> 2304; scalar ``_C`` vs Triton on its square 2304 -> 2304
  contract;
* INK-32 / INK-40 logprob: unfused eager softcap + Triton logprob vs fused;
* INK-32 LM head end to end (hidden -> selected logprob): the FP32-FFMA path
  (``lm_head_logprob``), the same GEMM with the fused softcap logprob
  (``lm_head_logprob_fused``), the fused tensor-core v2 (``lm_head_logprob_tc``)
  and Miles-style cuBLAS FP32 logits + eager softcap + ``log_softmax``.

    python benchmarks/benchmark_inkling2_ws1_kernels.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import platform

import torch
import torch.nn.functional as F
from triton.testing import do_bench

HIDDEN, VOCAB, VALID, KV, HEADS, O_IN = 2304, 201024, 200058, 1024, 8, 3072


def _bench(fn) -> float:
    return float(do_bench(fn, warmup=25, rep=100, return_mode="median"))


def _grad_run(fn, inputs, grad):
    leaves = [t for t in inputs if isinstance(t, torch.Tensor) and t.requires_grad]

    def run():
        out = fn()
        if isinstance(out, tuple):
            out = out[0]
        torch.autograd.grad(out, leaves, grad)

    return run


def _native(name: str):
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return getattr(_C, name, None) if _EXT_AVAILABLE else None


def bench_embedding(tokens: int) -> dict:
    from rl_engine.models.inkling2.token_embedding import token_embedding_triton

    weight = (torch.randn(VOCAB, HIDDEN, device="cuda") * 0.02).bfloat16().requires_grad_()
    ids = torch.randint(0, VALID, (tokens,), device="cuda")
    grad = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    return {
        "torch_fwd": _bench(lambda: F.embedding(ids, weight)),
        "triton_fwd": _bench(lambda: token_embedding_triton(ids, weight, validate=False)),
        "torch_fwd_bwd": _bench(_grad_run(lambda: F.embedding(ids, weight), [weight], grad)),
        "triton_fwd_bwd": _bench(
            _grad_run(lambda: token_embedding_triton(ids, weight, validate=False), [weight], grad)
        ),
        "native_sm90_available": _native("embedding_sm90_forward") is not None,
    }


def bench_short_conv(tokens: int, channels: int) -> dict:
    from rl_engine.models.inkling2.short_conv import causal_short_conv_cuda
    from rl_engine.models.inkling2.short_conv_triton import (
        inkling_short_conv,
        miles_short_conv_reference,
    )

    x = torch.randn(tokens, channels, device="cuda", dtype=torch.bfloat16).requires_grad_()
    weight = (torch.randn(channels, 1, 4, device="cuda") * 0.3).requires_grad_()
    positions = torch.arange(tokens, device="cuda") % 4096
    grad = torch.randn_like(x)
    result = {
        "miles_fwd": _bench(lambda: miles_short_conv_reference(x, positions, weight=weight)),
        "triton_fwd": _bench(lambda: inkling_short_conv(x, positions, weight)),
        "miles_fwd_bwd": _bench(
            _grad_run(
                lambda: miles_short_conv_reference(x, positions, weight=weight), [x, weight], grad
            )
        ),
        "triton_fwd_bwd": _bench(
            _grad_run(lambda: inkling_short_conv(x, positions, weight), [x, weight], grad)
        ),
    }
    if _native("inkling2_short_conv_forward_with_state") is not None:
        x3 = x.detach().unsqueeze(0).requires_grad_()
        w2 = weight.detach().reshape(channels, 4).bfloat16().requires_grad_()
        result["native_scalar_fwd"] = _bench(lambda: causal_short_conv_cuda(x3, w2))
        result["native_scalar_fwd_bwd"] = _bench(
            _grad_run(lambda: causal_short_conv_cuda(x3, w2), [x3, w2], grad.unsqueeze(0))
        )
    return result


def bench_dynamic_conv(tokens: int) -> dict:
    from rl_engine.models.inkling2.dynamic_kv_conv import dynamic_kv_conv_cuda
    from rl_engine.models.inkling2.short_conv_triton import (
        inkling_dynamic_kv_conv,
        miles_short_conv_reference,
    )

    x = torch.randn(tokens, KV, device="cuda", dtype=torch.bfloat16).requires_grad_()
    static_w = (torch.randn(4, KV, device="cuda") * 0.3).requires_grad_()
    proj = (torch.randn(HEADS * 4, HIDDEN, device="cuda") * 0.02).bfloat16().requires_grad_()
    din = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_()
    positions = torch.arange(tokens, device="cuda") % 4096
    grad = torch.randn_like(x)

    def miles():
        coef = F.linear(din, proj)
        return miles_short_conv_reference(x, positions, static_w=static_w, coef=coef, heads=HEADS)

    def triton_conv():
        return inkling_dynamic_kv_conv(x, positions, static_w, proj, din, heads=HEADS)

    leaves = [x, static_w, proj, din]
    result = {
        "miles_fwd": _bench(miles),
        "triton_fwd": _bench(triton_conv),
        "miles_fwd_bwd": _bench(_grad_run(miles, leaves, grad)),
        "triton_fwd_bwd": _bench(_grad_run(triton_conv, leaves, grad)),
    }
    if _native("inkling2_dynamic_kv_conv_forward_with_state") is not None:
        # The old contract takes both K and V and full per-channel coefficients.
        x4 = torch.randn(1, tokens, 2, KV, device="cuda", dtype=torch.bfloat16).requires_grad_()
        coef = torch.randn(1, tokens, 2, KV, 4, device="cuda", dtype=torch.bfloat16)
        coef.requires_grad_()
        result["native_scalar_kv_pair_fwd"] = _bench(lambda: dynamic_kv_conv_cuda(x4, coef))
        result["native_scalar_kv_pair_fwd_bwd"] = _bench(
            _grad_run(lambda: dynamic_kv_conv_cuda(x4, coef), [x4, coef], torch.randn_like(x4))
        )
        result["note"] = "native_scalar_kv_pair_* covers K and V together; triton/miles one stream"
    return result


def bench_o_residual(tokens: int) -> dict:
    from rl_engine.models.inkling2.attention_residual import (
        attention_o_residual_cuda,
        attention_o_residual_triton,
    )

    attention = torch.randn(tokens, O_IN, device="cuda", dtype=torch.bfloat16).requires_grad_()
    weight = (torch.randn(HIDDEN, O_IN, device="cuda") * 0.02).bfloat16().requires_grad_()
    residual = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_()
    grad = torch.randn_like(residual)
    leaves = [attention, weight, residual]
    triton = lambda: attention_o_residual_triton(attention, residual, weight)  # noqa: E731
    cublas = lambda: F.linear(attention, weight) + residual  # noqa: E731
    result = {
        "cublas_fwd": _bench(cublas),
        "triton_fwd": _bench(triton),
        "cublas_fwd_bwd": _bench(_grad_run(cublas, leaves, grad)),
        "triton_fwd_bwd": _bench(_grad_run(triton, leaves, grad)),
    }
    if _native("inkling2_attention_o_residual_forward") is not None:
        # The scalar kernel only takes the square [T, H] x [H, H] contract.
        sq_attention = attention[:, :HIDDEN].detach().contiguous().requires_grad_()
        sq_weight = weight[:, :HIDDEN].detach().contiguous().requires_grad_()
        sq_leaves = [sq_attention, sq_weight, residual]
        native = lambda: attention_o_residual_cuda(sq_attention, residual, sq_weight)  # noqa: E731
        sq_triton = lambda: attention_o_residual_triton(  # noqa: E731
            sq_attention, residual, sq_weight
        )
        result["square_native_scalar_fwd"] = _bench(native)
        result["square_triton_fwd"] = _bench(sq_triton)
        if tokens <= 4096:
            result["square_native_scalar_fwd_bwd"] = _bench(_grad_run(native, sq_leaves, grad))
        result["square_triton_fwd_bwd"] = _bench(_grad_run(sq_triton, sq_leaves, grad))
    return result


def bench_logprob(tokens: int) -> dict:
    from rl_engine.models.inkling2.lm_head_logprob import (
        selected_logprob,
        softcap_selected_logprob,
        softcap_valid_logits,
    )
    from rl_engine.models.inkling2.vocab_logprob import vocab_logprob, vocab_logprob_fused

    raw = (torch.randn(tokens, VALID, device="cuda") * 20).requires_grad_()
    targets = torch.randint(0, VALID, (tokens,), device="cuda")
    grad = torch.randn(tokens, device="cuda")
    unfused = lambda: selected_logprob(softcap_valid_logits(raw), targets)  # noqa: E731
    fused = lambda: softcap_selected_logprob(raw, targets, validate=False)  # noqa: E731
    padded = (torch.randn(tokens, VOCAB, device="cuda") * 20).requires_grad_()
    vocab_unfused = lambda: vocab_logprob(padded, targets, platform="cuda")  # noqa: E731
    vocab_fused = lambda: vocab_logprob_fused(  # noqa: E731
        padded, targets, platform="cuda", validate=False
    )
    return {
        "ink32_unfused_fwd": _bench(unfused),
        "ink32_fused_fwd": _bench(fused),
        "ink32_unfused_fwd_bwd": _bench(_grad_run(unfused, [raw], grad)),
        "ink32_fused_fwd_bwd": _bench(_grad_run(fused, [raw], grad)),
        "ink40_unfused_fwd": _bench(vocab_unfused),
        "ink40_fused_fwd": _bench(vocab_fused),
        "ink40_unfused_fwd_bwd": _bench(_grad_run(vocab_unfused, [padded], grad)),
        "ink40_fused_fwd_bwd": _bench(_grad_run(vocab_fused, [padded], grad)),
    }


def bench_lm_head(tokens: int) -> dict:
    from rl_engine.models.inkling2.lm_head_logprob import (
        lm_head_logprob,
        lm_head_logprob_fused,
        lm_head_logprob_tc,
    )

    hidden = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_()
    weight = (torch.randn(VOCAB, HIDDEN, device="cuda") * 0.02).bfloat16().requires_grad_()
    targets = torch.randint(0, VALID, (tokens,), device="cuda")
    grad = torch.randn(tokens, device="cuda")
    leaves = [hidden, weight]

    def cublas():
        logits = F.linear(hidden, weight[:VALID]).float()
        capped = 30.0 * torch.tanh(logits / 30.0)
        return torch.log_softmax(capped, dim=-1).gather(1, targets[:, None])[:, 0]

    ffma = lambda: lm_head_logprob(hidden, weight, targets)  # noqa: E731
    ffma_fused = lambda: lm_head_logprob_fused(  # noqa: E731
        hidden, weight, targets, validate=False
    )
    tc = lambda: lm_head_logprob_tc(hidden, weight, targets, validate=False)  # noqa: E731
    tc_entropy = lambda: lm_head_logprob_tc(  # noqa: E731
        hidden, weight, targets, validate=False, return_entropy=True
    )[0]
    result = {}
    for name, fn in (("ffma", ffma), ("ffma_fused", ffma_fused), ("tc", tc), ("cublas", cublas)):
        result[f"{name}_fwd"] = _bench(fn)
        result[f"{name}_fwd_bwd"] = _bench(_grad_run(fn, leaves, grad))
        torch.cuda.empty_cache()
    with torch.no_grad():
        result["tc_with_entropy_fwd"] = _bench(tc_entropy)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--tokens", default="1,64,4096,16384")
    parser.add_argument("--logprob-tokens", default="1,64,1024,4096")
    parser.add_argument("--lm-head-tokens", default="1,64,1024,4096")
    args = parser.parse_args()
    tokens = [int(t) for t in args.tokens.split(",")]
    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    results: dict = {
        "device": props.name,
        "capability": f"sm{props.major}{props.minor}",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "rows": {},
    }
    for t in tokens:
        results["rows"][f"ink06_embedding/T{t}"] = bench_embedding(t)
        results["rows"][f"ink10_short_conv_c{HIDDEN}/T{t}"] = bench_short_conv(t, HIDDEN)
        results["rows"][f"ink10_short_conv_c{KV}/T{t}"] = bench_short_conv(t, KV)
        results["rows"][f"ink16_dynamic_kv_conv/T{t}"] = bench_dynamic_conv(t)
        results["rows"][f"ink17_o_residual/T{t}"] = bench_o_residual(t)
        torch.cuda.empty_cache()
    for t in (int(t) for t in args.logprob_tokens.split(",")):
        results["rows"][f"ink32_40_logprob/T{t}"] = bench_logprob(t)
        torch.cuda.empty_cache()
    for t in (int(t) for t in args.lm_head_tokens.split(",")):
        results["rows"][f"ink32_lm_head/T{t}"] = bench_lm_head(t)
        torch.cuda.empty_cache()
    text = json.dumps(results, indent=2, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
