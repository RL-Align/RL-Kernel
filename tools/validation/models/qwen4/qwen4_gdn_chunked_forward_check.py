# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-16 真实权重验证。用一层 GDN 的投影和卷积检查分块前向与 decode 交接。"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import triton
from qwen4_gdn_projection_conv_check import (
    MANIFEST,
    checkpoint_report,
    expected_tensors,
    load_layer,
    same_bits,
    tensor_sha256,
)
from qwen4_gdn_recurrent_decode_check import Layer, chain_rows, decode, recurrent

from rl_engine.ops.linear_attn import GDNProjectionGeometry, qwen4_gdn_chunked_forward
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn_training


def check_pair(got, expected, case):
    for name, a, b in zip(("output", "state"), got, expected, strict=True):
        if not same_bits(a, b):
            raise AssertionError(f"{case} {name} differs")


@torch.no_grad()
def validate(weights, cfg, seed):
    geom = GDNProjectionGeometry.from_hf_config(cfg)
    text = cfg["text_config"]
    expected = expected_tensors(geom, text["hidden_size"], text["linear_conv_kernel_dim"])
    if {k: (tuple(v.shape), v.dtype) for k, v in weights.items()} != expected:
        raise ValueError("GDN tensor names, shapes or dtypes differ from the checkpoint contract")
    layer = Layer({k: v.cuda() for k, v in weights.items()}, geom, seed, torch.device("cuda"))
    prompts = [448, 0, 3, 65]
    lengths, pre, steps = chain_rows(prompts, 8)
    qkv, a, b, cu = layer.tokens(lengths)
    slots = torch.tensor([5, 0, 3, 1], device="cuda")
    bounds = torch.tensor([0, *prompts]).cumsum(0)
    # 每个样本加一个 NaN 填充位置，包含完全空的 prompt。
    padded = bounds + torch.arange(len(bounds))
    mask = torch.ones(int(padded[-1]), dtype=torch.bool)
    mask[padded[1:] - 1] = False
    inputs = []
    for x in (qkv, a, b):
        buf = x.new_full((len(mask), *x.shape[1:]), float("nan"))
        buf[mask] = x[pre]
        inputs.append(buf)

    gen = torch.Generator().manual_seed(seed + 1)
    initial = torch.randn(7, geom.num_v_heads, geom.head_v_dim, geom.head_k_dim, generator=gen)
    cases = []
    for profile, dtype in (
        ("vllm_decode_v1", torch.float32),
        ("vllm_decode_v1", torch.bfloat16),
        ("train_fp32_v1", torch.float32),
    ):
        c = replace(layer.contract, profile=profile)
        bank = (initial * 0.1).to("cuda", dtype)
        seed_bank = bank.clone()
        full = recurrent(layer, qkv, a, b, bank, slots, cu, contract=c)
        prefix = recurrent(layer, qkv[pre], a[pre], b[pre], bank, slots, bounds, contract=c)
        if profile == "train_fp32_v1":
            train = qwen4_gdn_training(
                qkv,
                a,
                b,
                layer.A_log.float(),
                layer.dt_bias.float(),
                bank,
                slots,
                cu,
                contract=c,
                gradient_policy=POLICY,
            )
            check_pair(full, train, "QW4-17 vs QW4-18")
        for size in (1, 7, 64, 65, 128):
            case = (profile, str(dtype), size)
            y, carry = qwen4_gdn_chunked_forward(
                *inputs,
                layer.A_log,
                layer.dt_bias,
                bank,
                slots,
                padded,
                contract=c,
                backend="triton",
                valid_mask=mask,
                chunk_size=size,
            )
            check_pair((y[mask], carry), prefix, case)
            if not same_bits(y[~mask], torch.zeros_like(y[~mask])):
                raise AssertionError(f"{case} padding")
            got = torch.empty_like(full[0])
            got[pre] = y[mask]
            for rows in steps:
                got[rows] = decode(layer, qkv[rows], a[rows], b[rows], carry, slots, contract=c)
            check_pair((got, carry), full, case)
            if not same_bits(bank, seed_bank):
                raise AssertionError(f"{case} input bank modified")
            cases.append(case)
    return {
        "gpu": torch.cuda.get_device_name(),
        "triton": triton.__version__,
        "seed": seed,
        "tensors": {k: tensor_sha256(v) for k, v in weights.items()},
        "prompts": prompts,
        "steps": len(steps),
        "passed": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=923)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    gdn = manifest["gdn"]
    files = gdn["shards_by_layer"][str(args.layer)]
    checks = checkpoint_report(args.weights, manifest, files, True)
    if not (
        checks["config_sha256_matches"]
        and checks["index_sha256_matches"]
        and all(checks["shards_sha256_match"].values())
    ):
        raise ValueError("checkpoint does not match manifest")
    weights = load_layer(args.weights, gdn["tensor_prefix"].format(layer=args.layer))
    cfg = json.loads((args.weights / "config.json").read_text())
    report = validate(weights, cfg, args.seed)
    report.update(layer=args.layer, revision=manifest["model_identity"]["revision"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
