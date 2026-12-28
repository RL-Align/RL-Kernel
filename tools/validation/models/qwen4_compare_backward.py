# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-31 single-GPU QW4-21 integration against saved QW4-03 evidence."""

import argparse
import json
import math
import os
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from rl_engine.models.qwen4.spec import REVISIONS
from rl_engine.validation.models.qwen4_saved_backward import (
    DecisionMismatch,
    SavedBackward,
    check_saved_backward,
)
from rl_engine.validation.models.qwen4_veomni_backward import VeOmniBackward


def preflight(root, depth, weight_hash):
    try:
        return _preflight(root, depth, weight_hash)
    except ImportError as exc:
        raise RuntimeError(
            f"Missing or incompatible QW4-31 dependency ({exc}). "
            "Stage QW4-03 #1590 f0ffb545, QW4-02 b10f3afe, QW4-29 c24de5b8, "
            "VeOmni 3336c403 and Transformers 5.16.1 as described in "
            "docs/validation/qwen4-ws1-backward.md."
        ) from exc


def _preflight(root, depth, weight_hash):
    """Check the pinned interfaces and complete gradient layout without allocating weights."""
    import transformers

    from rl_engine.validation.models.qwen4_reference_golden import (
        VEOMNI_REVISION,
        build_meta,
        request,
    )
    from tools.validation.models.qwen4.reference_golden import check_sources

    if transformers.__version__ != "5.16.1":
        raise RuntimeError("QW4-31 requires transformers==5.16.1 for the staged VeOmni loader")
    api = check_sources()
    ref = SavedBackward(root, depth=depth, weight_hash=weight_hash, digests_only=True)
    trace = api.OperatorTrace.from_json((root / "forward.json").read_text())
    api.assert_strict_provenance(trace)
    ids, seed = request(len(ref.request["input_ids"]))
    if not torch.equal(ids, ref.request["input_ids"]) or not torch.equal(
        seed, ref.request["cotangents"]
    ):
        raise ValueError("expected QW4-31 prompt and cotangents")
    for tensor, record in (("input_ids", 0), ("logits", -2), ("selected_logp", -1)):
        if api.hash_tensor(ref.request[tensor]) != trace.records[record].tensor_hash:
            raise ValueError(f"{tensor} differs from forward trace")
    config = Path(__file__).resolve().parents[3] / "tests/models/qwen4/fixtures/config.json"
    model = build_meta(json.loads(config.read_bytes()), depth).prepare()
    layout = {
        "param." + k: list(p.shape)
        for k, p in model.named_parameters()
        if p.requires_grad and "param." + k not in model.unused
    }
    cfg = model.decoder.config
    n = len(ids)
    for k in ref.boundaries:
        if k.endswith(("_in", "_out")):
            layout[k] = [1, cfg.num_key_value_heads, n, cfg.head_dim]
        else:
            layout[k] = [1, n, cfg.hidden_size * (cfg.hc_count if k.endswith(".ple") else 1)]
    if (
        sorted(ref.frozen) != sorted(model.frozen)
        or sorted(ref.unused) != sorted(model.unused)
        or layout.keys() != ref.gradients.keys()
    ):
        raise ValueError("reference inventory differs from meta model")
    for name, shape in layout.items():
        record = ref.gradients[name]
        if (
            shape != record["shape"]
            or record["dtype"] != "torch.bfloat16"
            or len(bytes.fromhex(record["sha256"])) != 32
        ):
            raise ValueError(f"{name}: invalid gradient record")
    return dict(
        depth=depth,
        checkpoint_revision=REVISIONS["huggingface"],
        veomni_revision=VEOMNI_REVISION,
        transformers_version=transformers.__version__,
        reference_manifest_sha256=ref.manifest_sha256,
        tokens=n,
        gradients=len(layout),
        frozen=len(ref.frozen),
        unused=len(ref.unused),
        weight_hash=weight_hash,
    )


def _failure(name, **details):
    match = re.search(r"(?:^|[.])layers[.](\d+)[.]", name or "")
    return dict(tensor=name, layer_id=int(match[1]) if match else None, **details)


def _compare_passes(args, candidate, metadata):
    for number in (1, 2):
        run = dict(pass_number=number, passed=False, first_mismatch=None)
        metadata["runs"].append(run)
        candidate.provenance = []
        try:
            report = check_saved_backward(
                candidate,
                args.reference,
                weight_hash=args.weight_hash,
                digests_only=not args.full_gradients,
                manifest_sha256=metadata["reference_manifest_sha256"],
            )
            run["kv_backend"] = _verified_backend(
                candidate.provenance,
                args.depth,
                metadata["configured_profile"]["quant_scale_rounding_id"],
            )
            run.update(passed=report.passed, first_mismatch=report.first_mismatch, **asdict(report))
            # Finite operands can overflow the FP32 error reduction on a bad comparison.
            for comparison in run["comparisons"]:
                for key in ("max_abs_error", "mean_abs_error", "max_rel_error"):
                    if not math.isfinite(comparison[key]):
                        comparison[key] = None
            if not report.passed:
                name = report.first_mismatch
                kind = (
                    "gradient_digest"
                    if name in getattr(report, "mismatched_gradients", ())
                    else "bits"
                )
                run["failure"] = _failure(name, kind=kind)
                break
        except Exception as exc:
            name = None
            detail = {}
            if isinstance(exc, DecisionMismatch):
                name, detail = exc.tensor, exc.detail
            elif str(exc).startswith(("layers.", "param.")):
                name = str(exc).partition(":")[0]
            run["first_mismatch"] = name
            run["failure"] = _failure(name, kind=type(exc).__name__, message=str(exc), **detail)
            raise
        finally:
            run["layers"] = candidate.provenance


def _verified_backend(layers, depth, recipe):
    observed = {layer["layer_id"]: layer["kv"] for layer in layers if "kv" in layer}
    if observed.keys() != set(range(3, depth, 4)):
        raise ValueError("incomplete QW4-21 CUDA dispatch")
    for i, kv in observed.items():
        if (
            kv["actual_backend"] != "qw4_21_cuda"
            or kv["requested_backend"] != "qw4_21_cuda"
            or kv["fallback_state"] is not False
            or kv["quant_scale_rounding_id"] != recipe
            or kv["scale_dtype"] != "e4m3fn"
            or kv["block_size"] != 16
            or not kv["scale_hash"]
            or kv["ste"] != "identity"
        ):
            raise ValueError(f"layers.{i}.qsa: inconsistent QW4-21 CUDA provenance")
    return next(iter(observed.values()))["actual_backend"]


def _live(args, metadata):
    metadata["stage"] = "load"
    from rl_engine.backends.cuda.quant.nvfp4_kv_quant import Nvfp4KvQuantCudaOp
    from rl_engine.integrations.qwen4.verl_veomni.registration import VeOmniBringupConfig
    from rl_engine.validation.models.qwen4_reference_golden import load_reference
    from tools.validation.models.qwen4.reference_golden import configure_cuda

    configure_cuda()
    Nvfp4KvQuantCudaOp()
    from rl_engine import _C

    extension_hash = sha256()
    with Path(_C.__file__).open("rb") as extension:
        for chunk in iter(lambda: extension.read(1024 * 1024), b""):
            extension_hash.update(chunk)
    metadata.update(
        extension_sha256=extension_hash.hexdigest(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        requested_kv_backend="qw4_21_cuda",
    )
    torch.cuda.reset_peak_memory_stats()
    model, verified = load_reference(args.checkpoint, args.depth, host_ple=True)
    if verified["files_sha256"] != args.weight_hash:
        raise ValueError("unexpected checkpoint")
    for layer in model.decoder.layers:
        if layer.layer_type == "full_attention":
            hook = layer.self_attn.kv_fp4_fake_quant
            hook.prefer_qw4_21 = True
            hook.require_cuda_backend = True
    candidate = VeOmniBackward(model.decoder, model.lm_head)

    profile = VeOmniBringupConfig()
    tables = [candidate.get_parameter(name) for name in candidate.frozen_ple]
    if any(t.device.type != "cpu" or t.dtype != torch.bfloat16 for t in tables):
        raise ValueError("expected frozen BF16 PLE on host")
    metadata.update(
        ple_placement=tables[0].device.type,
        ple_dtype=str(tables[0].dtype),
        scope="VeOmni eager with QW4-21 CUDA K/V",
        split_policy="unsharded",
        topology=dict(fsdp=1, ep=1, sp=1, ple=1, tp=1),
        configured_profile=dict(
            kernel_schedule_id="veomni-eager-single-sequence",
            kv_entry_points=["nvfp4_kv_quantize_forward", "nvfp4_kv_dequantize_forward"],
            gdn_state_dtype=profile.gdn_state_dtype,
            qsa_indexer_dtype=profile.qsa_indexer_dtype,
            quant_scale_rounding_id=profile.kv_recipe_id,
            logprob_accumulator_dtype="float32",
            tf32=torch.backends.cuda.matmul.allow_tf32,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ),
        stage="compare",
    )
    _compare_passes(args, candidate, metadata)
    torch.cuda.synchronize()
    metadata.update(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    runs = metadata["runs"]
    metadata["kv_backend"] = runs[0]["kv_backend"]
    metadata["passed"] = len(runs) == 2 and all(r["passed"] for r in runs)
    metadata["stage"] = "complete"


def _write_run(args):
    metadata = dict(
        stage="preflight",
        depth=args.depth,
        weight_hash=args.weight_hash,
        torch_version=torch.__version__,
        passed=False,
        runs=[],
    )
    # Reserve the path before loading weights. Keep completed passes on ordinary errors.
    with args.output.open("x") as stream:
        try:
            metadata.update(preflight(args.reference, args.depth, args.weight_hash))
            _live(args, metadata)
        except Exception as exc:
            metadata.update(passed=False, error=dict(kind=type(exc).__name__, message=str(exc)))
            raise
        finally:
            json.dump(metadata, stream, indent=2, allow_nan=False)
    if not metadata["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--depth", choices=(4, 40), type=int, required=True)
    parser.add_argument("--weight-hash", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--full-gradients",
        action="store_true",
        help="read every reference gradient file for elementwise comparisons",
    )
    args = parser.parse_args()
    if not args.preflight:
        if not args.checkpoint or not args.output or args.output.exists():
            parser.error("supply --checkpoint and a new --output file")
        if (
            not torch.cuda.is_available()
            or torch.version.hip
            or not torch.cuda.is_bf16_supported()
            or int(os.getenv("WORLD_SIZE", "1")) != 1
        ):
            parser.error("requires a single BF16-capable NVIDIA GPU")
    if args.preflight:
        print(json.dumps(preflight(args.reference, args.depth, args.weight_hash)), flush=True)
    else:
        _write_run(args)


if __name__ == "__main__":
    main()
