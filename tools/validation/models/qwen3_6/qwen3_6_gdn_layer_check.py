# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.6-35B-A3B GDN layer on real weights through the RFC #642 GDN operators.

Loads ``model.language_model.layers.<L>.linear_attn.*`` from the pinned
checkpoint shards (``configs/models/qwen3_6_35b_a3b.json``), then:

1. checks names, shapes and dtypes against the manifest geometry (Task 21
   projection layout: ``in_proj_qkv`` flat q|k|v, separate ``in_proj_z/b/a``,
   ``conv1d`` [8192, 1, 4] no bias; Task 22 parameter dtypes);
2. runs the layer as RL-Kernel operators (projection GEMMs, packed causal
   conv, canonical recurrence, gated RMSNorm, out projection) and compares it
   with HuggingFace ``Qwen3_5MoeGatedDeltaNet`` and with an FP64 evaluation of
   the same mathematics;
3. converts the q/k/v projection rows and conv channels to miles' group-major
   layout, runs projection + conv there, permutes back and requires the
   recurrence input to be bit-identical to the flat path; optionally checks
   the permutation against miles' own ``qkv_flat_to_group_major``;
4. checks prompt -> decode continuation: prefill of the first P tokens with
   carried conv and recurrent state, then one call per remaining token, must
   reproduce the one-call layer output bit for bit.

    python tools/validation/models/qwen3_6/qwen3_6_gdn_layer_check.py \
        --weights <dir with config.json, index and shards> --out report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    causal_conv1d_sequence,
    flat_to_group_major_index,
    gated_delta_rule_recurrent,
    reorder_qkv_channels,
)

MANIFEST = Path(__file__).resolve().parents[4] / "configs/models/qwen3_6_35b_a3b.json"
PREFIX = "model.language_model.layers.{layer}.linear_attn."
EXPECTED = {
    "in_proj_qkv.weight": ((8192, 2048), torch.bfloat16),
    "in_proj_z.weight": ((4096, 2048), torch.bfloat16),
    "in_proj_b.weight": ((32, 2048), torch.bfloat16),
    "in_proj_a.weight": ((32, 2048), torch.bfloat16),
    "conv1d.weight": ((8192, 1, 4), torch.bfloat16),
    "A_log": ((32,), torch.bfloat16),
    "dt_bias": ((32,), torch.bfloat16),
    "norm.weight": ((128,), torch.bfloat16),
    "out_proj.weight": ((2048, 4096), torch.bfloat16),
}


def load_layer(weights: Path, layer: int) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = PREFIX.format(layer=layer)
    names = sorted(n for n in index if n.startswith(prefix))
    tensors = {}
    for name in names:
        with safe_open(str(weights / index[name]), framework="pt") as f:
            tensors[name[len(prefix) :]] = f.get_tensor(name)
    return tensors


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def gated_rmsnorm(core, z, weight, eps):
    """HF Qwen3_5MoeRMSNormGated: plain w (not 1+w), norm before the SiLU gate."""
    dtype = core.dtype
    x = core.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = weight * x.to(dtype)
    return (x * F.silu(z.float())).to(dtype)


def project(w, hidden, *, layout="flat", geom):
    """Projection GEMMs; ``mixed`` channels in ``layout`` order."""
    qkv_w = w["in_proj_qkv.weight"]
    if layout == "group_major":
        qkv_w = reorder_qkv_channels(qkv_w, geom, src="flat", dst="group_major", dim=0)
    return (
        F.linear(hidden, qkv_w),
        F.linear(hidden, w["in_proj_z.weight"]),
        F.linear(hidden, w["in_proj_b.weight"]),
        F.linear(hidden, w["in_proj_a.weight"]),
    )


def gdn_core(w, proj, conv_bank, rec_bank, cu, *, layout="flat", geom, eps):
    """Conv -> recurrence -> gated norm -> out_proj; returns (out, conv bank, rec bank, mixed)."""
    mixed, z, b, a = proj
    conv_w = w["conv1d.weight"][:, 0]
    if layout == "group_major":
        conv_w = reorder_qkv_channels(conv_w, geom, src="flat", dst="group_major", dim=0)
        conv_bank = reorder_qkv_channels(conv_bank, geom, src="flat", dst="group_major", dim=1)
    slots = torch.zeros(1, dtype=torch.int64, device=mixed.device)
    with torch.no_grad():
        mixed, conv_bank = causal_conv1d_sequence(mixed, conv_w, conv_bank, slots, cu)
    if layout == "group_major":
        mixed = reorder_qkv_channels(mixed, geom, src="group_major", dst="flat", dim=1)
        conv_bank = reorder_qkv_channels(conv_bank, geom, src="group_major", dst="flat", dim=1)
    contract = GDNContract(
        geom.num_k_heads,
        geom.num_v_heads,
        geom.head_k_dim,
        geom.head_v_dim,
        scale=geom.head_k_dim**-0.5,
    )
    core, rec_bank = gated_delta_rule_recurrent(
        mixed, a, b, w["A_log"], w["dt_bias"], rec_bank, slots, cu, contract=contract
    )
    tokens = mixed.shape[0]
    core = gated_rmsnorm(
        core.reshape(-1, geom.head_v_dim), z.reshape(-1, geom.head_v_dim), w["norm.weight"], eps
    )
    return core.reshape(tokens, -1), conv_bank, rec_bank, mixed


def rlk_layer(w, hidden, conv_bank, rec_bank, cu, *, layout="flat", geom, eps):
    proj = project(w, hidden, layout=layout, geom=geom)
    core, conv_bank, rec_bank, mixed = gdn_core(
        w, proj, conv_bank, rec_bank, cu, layout=layout, geom=geom, eps=eps
    )
    return F.linear(core, w["out_proj.weight"]), conv_bank, rec_bank, mixed


def fp64_layer(w, hidden, geom, eps):
    """Same mathematics in FP64 from the BF16 weights (accuracy oracle)."""
    d = {k: v.double() for k, v in w.items()}
    x = hidden.double()
    mixed = x @ d["in_proj_qkv.weight"].T
    z, b, a = x @ d["in_proj_z.weight"].T, x @ d["in_proj_b.weight"].T, x @ d["in_proj_a.weight"].T
    cw = d["conv1d.weight"][:, 0]
    pad = torch.cat([mixed.new_zeros(cw.shape[1] - 1, mixed.shape[1]), mixed])
    acc = sum(pad[j : j + x.shape[0]] * cw[:, j] for j in range(cw.shape[1]))
    mixed = acc * torch.sigmoid(acc)
    h, hv, kd, vd = geom.num_k_heads, geom.num_v_heads, geom.head_k_dim, geom.head_v_dim
    head = torch.arange(hv, device=x.device) // (hv // h)
    S = x.new_zeros(hv, vd, kd)
    outs = []
    for t in range(x.shape[0]):
        q = mixed[t, : h * kd].reshape(h, kd)
        k = mixed[t, h * kd : 2 * h * kd].reshape(h, kd)
        v = mixed[t, 2 * h * kd :].reshape(hv, vd)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * kd**-0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q, k = q[head], k[head]
        g = -torch.exp(d["A_log"]) * F.softplus(a[t] + d["dt_bias"])
        S = S * torch.exp(g)[:, None, None]
        delta = (v - torch.einsum("hvk,hk->hv", S, k)) * torch.sigmoid(b[t])[:, None]
        S = S + delta[:, :, None] * k[:, None, :]
        outs.append(torch.einsum("hvk,hk->hv", S, q))
    core = torch.stack(outs).reshape(-1, vd)
    core = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + eps) * d["norm.weight"]
    core = core * F.silu(z.reshape(-1, vd))
    return core.reshape(x.shape[0], -1) @ d["out_proj.weight"].T


def hf_layer(weights: Path, w, hidden, layer):
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

    config = AutoConfig.from_pretrained(str(weights)).text_config
    module = Qwen3_5MoeGatedDeltaNet(config, layer).to(hidden.device, torch.bfloat16)
    module.load_state_dict(dict(w), strict=True)
    with torch.no_grad():
        return module(hidden[None])[0]


def rel_err(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


def miles_group_major(src: str | None, weight, geom):
    """Compare with miles' own conversion, loading only its layout module.

    The module's sole miles import (``load_hf_config``) is stubbed, so the full
    miles/Megatron/SGLang stack need not be importable.
    """
    if not src:
        return None
    import importlib.util
    import types

    path = Path(src) / "miles/backends/megatron_utils/megatron_to_hf/linear_attn_layout.py"
    if not path.is_file():
        return f"unavailable: {path} not found"
    for name in ("miles", "miles.utils", "miles.utils.hf_utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    stub = types.ModuleType("miles.utils.hf_utils.config")
    stub.load_hf_config = None  # type: ignore[attr-defined]
    sys.modules["miles.utils.hf_utils.config"] = stub
    spec = importlib.util.spec_from_file_location("miles_linear_attn_layout", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    heads = module.LinearAttnHeads(
        geom.num_k_heads, geom.num_v_heads, geom.head_k_dim, geom.head_v_dim
    )
    converted = module.qkv_flat_to_group_major(weight, heads)
    return {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "qkv_rows_bitwise": bool(torch.equal(converted, weight[flat_to_group_major_index(geom)])),
        "round_trip_bitwise": bool(
            torch.equal(module.qkv_group_major_to_flat(converted, heads), weight)
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--prompt", type=int, default=61)
    parser.add_argument("--miles-src", default=os.environ.get("MILES_SRC"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    fingerprint = manifest["model_identity"]["config_fingerprint"]
    geom = GDNProjectionGeometry.from_hf_config(fingerprint)
    eps = fingerprint["rms_norm_eps"]
    index_sha = hashlib.sha256(
        (args.weights / "model.safetensors.index.json").read_bytes()
    ).hexdigest()
    report = {
        "layer": args.layer,
        "index_sha256_matches_manifest": index_sha
        == manifest["model_identity"]["weight_snapshot"]["index_sha256"],
        "geometry": vars(geom) | {"qkv_dim": geom.qkv_dim},
    }

    w_cpu = load_layer(args.weights, args.layer)
    report["tensors"] = {
        name: {
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "sha256": tensor_sha256(t),
        }
        for name, t in w_cpu.items()
    }
    report["layout_ok"] = sorted(w_cpu) == sorted(EXPECTED) and all(
        tuple(w_cpu[n].shape) == s and w_cpu[n].dtype == d for n, (s, d) in EXPECTED.items()
    )
    report["miles_group_major_matches"] = miles_group_major(
        args.miles_src, w_cpu["in_proj_qkv.weight"], geom
    )

    dev = torch.device("cuda")
    w = {k: v.to(dev) for k, v in w_cpu.items()}
    gen = torch.Generator(device="cpu").manual_seed(642)
    hidden = (
        (torch.randn(args.tokens, fingerprint["hidden_size"], generator=gen) * 0.5)
        .bfloat16()
        .to(dev)
    )
    width = w["conv1d.weight"].shape[-1]
    conv0 = torch.zeros(1, geom.qkv_dim, width - 1, dtype=torch.bfloat16, device=dev)
    rec0 = torch.zeros(
        1, geom.num_v_heads, geom.head_v_dim, geom.head_k_dim, dtype=torch.float32, device=dev
    )
    cu = torch.tensor([0, args.tokens])

    out, conv_bank, rec_bank, mixed = rlk_layer(w, hidden, conv0, rec0, cu, geom=geom, eps=eps)
    oracle = fp64_layer(w, hidden, geom, eps)
    hf = hf_layer(args.weights, w_cpu, hidden, args.layer).to(dev)
    report["rel_err_rlk_vs_fp64"] = rel_err(out, oracle)
    report["rel_err_hf_vs_fp64"] = rel_err(hf, oracle)
    report["rel_err_rlk_vs_hf"] = rel_err(out, hf.double())

    gm_out, gm_conv, gm_rec, gm_mixed = rlk_layer(
        w, hidden, conv0, rec0, cu, layout="group_major", geom=geom, eps=eps
    )
    report["group_major_bitwise"] = {
        "recurrence_input": bool(torch.equal(gm_mixed, mixed)),
        "layer_output": bool(torch.equal(gm_out, out)),
        "conv_state": bool(torch.equal(gm_conv, conv_bank)),
        "recurrent_state": bool(torch.equal(gm_rec, rec_bank)),
    }

    # Prompt prefill then one call per decode token, from the same projections
    # (projection GEMM row invariance is Task 12's, not checked here).
    p = args.prompt
    proj = project(w, hidden, geom=geom)
    full_core, _, _, _ = gdn_core(w, proj, conv0, rec0, cu, geom=geom, eps=eps)
    cores = []
    c, cb, rb, _ = gdn_core(
        w, [t[:p] for t in proj], conv0, rec0, torch.tensor([0, p]), geom=geom, eps=eps
    )
    cores.append(c)
    for t in range(p, args.tokens):
        c, cb, rb, _ = gdn_core(
            w, [x[t : t + 1] for x in proj], cb, rb, torch.tensor([0, 1]), geom=geom, eps=eps
        )
        cores.append(c)
    report["prefill_then_decode_bitwise"] = {
        "normed_core_output": bool(torch.equal(torch.cat(cores), full_core)),
        "conv_state": bool(torch.equal(cb, conv_bank)),
        "recurrent_state": bool(torch.equal(rb, rec_bank)),
    }
    report["device"] = torch.cuda.get_device_name()
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
