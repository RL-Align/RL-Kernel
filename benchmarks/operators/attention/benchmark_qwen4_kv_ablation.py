# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen4 QSA KV precision, round-trip and paged-write variants."""

import argparse
import json
from functools import partial
from statistics import median

import torch
import triton
from triton.testing import do_bench_cudagraph

from rl_engine.validation.ablation.qwen4_kv import (
    kv_variants,
    nvfp4_dequantize,
    nvfp4_quantize,
    nvfp4_roundtrip,
    packed_rows,
    read_paged_rows,
    selected_gqa,
)

PAGE_SIZE = 16
HEADS = 2
DIM = 256


def _median_us(variants):
    names = tuple(variants)
    samples = {name: [] for name in names}
    for trial in range(3):
        shift = trial % len(names)
        for name in names[shift:] + names[:shift]:
            samples[name].append(do_bench_cudagraph(variants[name], rep=30, return_mode="median"))
    return {name: round(1000 * median(times), 3) for name, times in samples.items()}


def _resolve_nvfp4_ops(parser, *, require_cuda_ext: bool):
    try:
        from rl_engine.kernels.ops.cuda.quant.nvfp4_kv_quant import (
            nvfp4_kv_dequantize_cuda as dequantize,
        )
        from rl_engine.kernels.ops.cuda.quant.nvfp4_kv_quant import (
            nvfp4_kv_quantize_cuda as quantize,
        )
        from rl_engine.kernels.ops.cuda.quant.nvfp4_kv_quant import (
            nvfp4_kv_roundtrip_cuda as roundtrip,
        )
    except (ImportError, OSError) as exc:
        if require_cuda_ext:
            parser.error(f"QW4-21 CUDA NVFP4 extension unavailable ({exc})")
        return "pytorch_reference", nvfp4_quantize, nvfp4_dequantize, nvfp4_roundtrip

    # Once the wrapper imports, a failed kernel launch must fail the benchmark.
    roundtrip(torch.zeros((1, HEADS, DIM), device="cuda", dtype=torch.bfloat16))
    return "qw4_21_cuda", quantize, dequantize, roundtrip


def _edge_fixture(rand):
    key, value = rand((5, HEADS, DIM)), rand((5, HEADS, DIM))
    for rows in (key, value):
        rows[0, 0, :8] = rows.new_tensor([-0.0, 0.25, -0.75, 1.25, 1.75, 2.5, 3.5, 6.0])
        rows[1, 1, :16] = 2.0**-10
        rows[3, 0, :16] = 4096.0
    return key, value


def _check_pages(write, quantize, dequantize, roundtrip, key, value):
    # Leave the last physical slot untouched to detect accidental -1 indexing.
    slots = torch.tensor([15, 16, -1, 46, 5], device=key.device)
    active = slots >= 0
    # Compare payload bytes directly, independently of NaN propagation on decode.
    probe = key[:1].clone()
    probe[0, 0, :48:16] = probe.new_tensor([float("inf"), -float("inf"), float("nan")])
    probe[0, 0, 1:48:16] = -448.0
    page = torch.zeros((1, PAGE_SIZE, HEADS, DIM * 9 // 16), dtype=torch.uint8, device=key.device)
    write(page, slots[:1], probe)
    expected = packed_rows(*nvfp4_quantize(probe))
    actual = read_paged_rows(page, slots[:1], page_size=PAGE_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(packed_rows(*quantize(probe)), expected, rtol=0, atol=0)
    for rows in (key, value):
        cache = torch.full(
            (3, PAGE_SIZE, HEADS, DIM * 9 // 16), 173, dtype=torch.uint8, device=key.device
        )
        write(cache, slots, rows)
        codes, scales = quantize(rows[active])
        torch.testing.assert_close(
            read_paged_rows(cache, slots[active], page_size=PAGE_SIZE),
            packed_rows(codes, scales),
            rtol=0,
            atol=0,
        )
        restored = dequantize(codes, scales)
        torch.testing.assert_close(
            restored.view(torch.int16), roundtrip(rows[active]).view(torch.int16), rtol=0, atol=0
        )
        chunked = torch.full_like(cache, 173)
        write(chunked, slots[:2], rows[:2])
        write(chunked, slots[2:], rows[2:])
        torch.testing.assert_close(cache, chunked, rtol=0, atol=0)
        untouched = torch.ones(3 * PAGE_SIZE, device=key.device, dtype=torch.bool)
        untouched[slots[active]] = False
        untouched_rows = cache.flatten(0, 1)[untouched]
        torch.testing.assert_close(
            untouched_rows, torch.full_like(untouched_rows, 173), rtol=0, atol=0
        )


def _quantization_drift(rand, roundtrip):
    key, value, query = rand((68, HEADS, DIM)), rand((68, HEADS, DIM)), rand((3, 16, DIM))
    pos = torch.tensor([63, 64, 66], device="cuda")[:, None]
    index = torch.arange(68, device="cuda").expand(3, -1)
    visible = (index <= pos) & ((index // 4 % 2 == 0) | (index // 4 == pos // 4))
    selection = index.masked_fill(~visible, -1)
    k_scale = key.float().abs().max().item() / 448
    v_scale = value.float().abs().max().item() / 448
    output, lse = selected_gqa(query, key, value, selection)
    result = {}
    for name, (k, v) in kv_variants(
        key, value, roundtrip, k_scale=k_scale, v_scale=v_scale
    ).items():
        candidate, candidate_lse = selected_gqa(query, k, v, selection)
        diff = (candidate - output).abs()
        changes = diff.nonzero()
        result[name] = {
            "output_max_abs": diff.max().item(),
            "first_output_difference": changes[0].tolist() if changes.numel() else None,
            "lse_max_abs": (candidate_lse - lse).abs().max().item(),
        }
    return {"scales": [k_scale, v_scale], "quantization_drift": result}


def _benchmark_readers(write, roundtrip, rand):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    major = torch.cuda.get_device_capability()[0]

    # 512 compressed 4-token QSA blocks (2048 tokens) + 3-token causal tail = 2051 logical tokens,
    # mapped onto cdiv(2051, 16) = 129 physical 16-token KV cache pages via `table`.
    compress_ratio = 4
    qsa_blocks = 512
    length = qsa_blocks * compress_ratio + 3
    pages = triton.cdiv(length, PAGE_SIZE)
    shape = (pages, PAGE_SIZE, HEADS, DIM)
    key, value = rand((pages * PAGE_SIZE, HEADS, DIM)), rand((pages * PAGE_SIZE, HEADS, DIM))
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")[None, :]
    logical = torch.arange(length, device="cuda")
    slots = table[0, logical // PAGE_SIZE].long() * PAGE_SIZE + logical % PAGE_SIZE
    bf16 = tuple(tensor.view(shape).flip(0) for tensor in (key, value))
    scales = (2.0**-6, 2.0**-5)
    limit = torch.finfo(torch.float8_e4m3fn).max
    fp8 = tuple(
        (x.float() / s).clamp(-limit, limit).to(torch.float8_e4m3fn)
        for x, s in zip(bf16, scales, strict=True)
    )
    if major in (11, 12):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton

        fp4 = tuple(torch.zeros_like(x[..., : DIM * 9 // 16], dtype=torch.uint8) for x in bf16)
        for cache, tensor in zip(fp4, (key, value), strict=True):
            write(cache, slots, tensor[:length])
    else:
        print(json.dumps({"nvfp4_reader_skipped_major": major}), flush=True)
    references = kv_variants(
        key[:length], value[:length], roundtrip, k_scale=scales[0], v_scale=scales[1]
    )

    for rows in (1, 16):
        # Start from E4M3-representable Q so both reader input dtypes carry the same values.
        q8 = rand((rows, 16, DIM)).to(torch.float8_e4m3fn)
        query, gate = q8.bfloat16(), rand(q8.shape)
        out = torch.empty_like(query)
        block_ids = torch.arange(qsa_blocks, device="cuda", dtype=torch.int32).repeat(rows, 1)
        requests = torch.zeros(rows, device="cuda", dtype=torch.int32)
        positions = torch.full((rows,), length - 1, device="cuda", dtype=torch.int64)
        kwargs = {
            "out": out,
            "output_gate": gate,
            "positions": positions,
            "compress_ratio": compress_ratio,
        }
        shared = (block_ids, table, requests)
        runs = {
            "bf16": partial(qsa_sparse_paged_attention, query, *bf16, *shared, False, **kwargs),
            "fp8_kv": partial(
                qsa_sparse_paged_attention,
                q8,
                *fp8,
                *shared,
                False,
                k_scale=scales[0],
                v_scale=scales[1],
                **kwargs,
            ),
        }
        if major in (11, 12):
            runs["nvfp4_kv"] = partial(
                qsa_nvfp4_triton, query, *fp4, *shared, positions, compress_ratio, out, gate
            )
        drift = {}
        for name, run in runs.items():
            out.fill_(float("nan"))
            run()
            expected, _ = selected_gqa(query, *references[name], logical.expand(rows, -1))
            expected = (expected * gate.float().sigmoid()).to(out.dtype)
            torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
            drift[name] = (out.float() - expected.float()).abs().max().item()
        result = {
            "query_rows": rows,
            "selected_tokens": length,
            "paged_read_us": _median_us(runs),
            "reader_max_abs": drift,
        }
        print(json.dumps(result), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 1024, 8192])
    parser.add_argument(
        "--cuda-ext",
        action="store_true",
        help="require the QW4-21 CUDA NVFP4 extension (auto-used when built)",
    )
    parser.add_argument(
        "--vllm", action="store_true", help="compare with the vLLM Qwen4 page writer and readers"
    )
    args = parser.parse_args()
    if min(args.tokens) <= 0 or torch.version.hip is not None or not torch.cuda.is_available():
        parser.error("positive token counts and an NVIDIA GPU are required")

    backend_name, quantize, dequantize, roundtrip = _resolve_nvfp4_ops(
        parser, require_cuda_ext=args.cuda_ext
    )

    vllm_write = None
    if args.vllm:
        try:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import (
                qsa_store_nvfp4_cache as vllm_write,
            )
        except (ImportError, OSError) as exc:
            parser.error(f"vLLM Qwen4 NVFP4 operators unavailable ({exc})")

    def rand(shape):
        return torch.randn(shape, device="cuda").bfloat16()

    torch.manual_seed(26)
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "pytorch": torch.__version__,
                "triton": triton.__version__,
                "nvfp4_backend": backend_name,
                "trials": 3,
                "bench_rep_ms": 30,
            }
        ),
        flush=True,
    )
    print(json.dumps(_quantization_drift(rand, roundtrip)), flush=True)
    edge_key, edge_value = _edge_fixture(rand)
    if backend_name == "qw4_21_cuda":
        for rows in (edge_key, edge_value):
            torch.testing.assert_close(
                packed_rows(*quantize(rows)), packed_rows(*nvfp4_quantize(rows)), rtol=0, atol=0
            )
            torch.testing.assert_close(
                roundtrip(rows).view(torch.int16),
                nvfp4_roundtrip(rows).view(torch.int16),
                rtol=0,
                atol=0,
            )
    if vllm_write is not None:
        _check_pages(vllm_write, quantize, dequantize, roundtrip, edge_key, edge_value)
        print(json.dumps({"vllm_paged_payload_and_chunk_parity": True}), flush=True)

    for tokens in args.tokens:
        key, value = rand((tokens, HEADS, DIM)), rand((tokens, HEADS, DIM))

        def split(key=key, value=value):
            for rows in (key, value):
                dequantize(*quantize(rows))

        times = {}
        if backend_name == "qw4_21_cuda":
            times["roundtrip_us"] = _median_us(
                {
                    "fused": lambda key=key, value=value: (roundtrip(key), roundtrip(value)),
                    "quantize_dequantize": split,
                }
            )
        else:
            times["roundtrip_us"] = _median_us({"pytorch_reference": split})
        if vllm_write is not None:
            pages = triton.cdiv(tokens + 1, PAGE_SIZE)
            cache = torch.empty(
                (2, pages, PAGE_SIZE, HEADS, DIM * 9 // 16), device="cuda", dtype=torch.uint8
            )
            slots = torch.arange(tokens, 0, -1, device="cuda")

            def rlk_write(cache=cache, key=key, value=value, slots=slots):
                for pool, rows in zip(cache, (key, value), strict=True):
                    pool.flatten(0, 1).index_copy_(0, slots, packed_rows(*quantize(rows)))

            def native_write(cache=cache, key=key, value=value, slots=slots):
                for pool, rows in zip(cache, (key, value), strict=True):
                    vllm_write(pool, slots, rows)

            cache.fill_(173)
            rlk_write()
            expected = cache.clone()
            cache.fill_(173)
            native_write()
            torch.testing.assert_close(cache, expected, rtol=0, atol=0)
            times["paged_write_us"] = _median_us(
                {
                    f"rlkernel_{backend_name}_quantize_scatter": rlk_write,
                    "vllm_fused_write": native_write,
                }
            )
        print(json.dumps({"tokens": tokens, **times}), flush=True)

    if vllm_write is not None:
        _benchmark_readers(vllm_write, roundtrip, rand)


if __name__ == "__main__":
    main()
