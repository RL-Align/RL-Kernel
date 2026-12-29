# SPDX-License-Identifier: Apache-2.0
"""Capture the QW4-03 CUDA reference from a verified local HF snapshot."""

import argparse
import json
import os
import shutil
from hashlib import sha256
from pathlib import Path

import torch

from rl_engine.integrations.qwen4.verl_veomni.registration import VeOmniBringupConfig
from rl_engine.models.qwen4.spec import REVISIONS
from rl_engine.validation.models.qwen4_reference_golden import (
    VEOMNI_REVISION,
    VERL_COMPAT_REVISION,
    export_reference,
    load_reference,
    request,
)


def check_sources():
    from rl_engine.models.qwen4 import trace_topology
    from rl_engine.runtime.provenance import qwen4_trace
    from rl_engine.validation.models import qwen4_veomni_trace, qwen4_ws1_forward_chain

    for module, digest in (
        (trace_topology, "880fb018234b64bca72187aa82077d3a1853e28966ac092f39591464f0a86e38"),
        (qwen4_trace, "2be61fb8a6346cf746f4f23ed36fa15873becd33011fc516882c4c9a74644f7e"),
        (qwen4_veomni_trace, "4c9b5fbd6ff5aa884a5f9bc12dbef79bf4db90301f22dbab06f956494dcd18c7"),
        (
            qwen4_ws1_forward_chain,
            "668cdd8bdfad8097f6583527bf1dd70dc2033307f361e776f91517d3eacabaa6",
        ),
    ):
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{module.__name__}: expected QW4-02 51d86a3d and QW4-29 85d7b435")
    return qwen4_trace


def configure_cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, choices=(4, 40), default=4)
    parser.add_argument("--length", type=int, choices=(11, 33), default=11)
    parser.add_argument("--host-ple", action="store_true", help="Read frozen BF16 rows on CPU")
    parser.add_argument("--sparse-files", action="store_true", help="Reclaim zero blocks on Linux")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.hip or not torch.cuda.is_bf16_supported():
        parser.error("requires a BF16-capable CUDA GPU")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("run with one unsharded process")
    if args.output.exists():
        parser.error("choose a new output directory")
    if not args.checkpoint.is_dir():
        parser.error("expected a local HF snapshot directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    required = 9 if args.depth == 4 else 66
    if args.sparse_files:
        if not shutil.which("fallocate"):
            parser.error("sparse output requires Linux fallocate")
        # At most (T-1) * 8 experts per layer plus unsliced dense parameters.
        required = min(required, 5 + (args.depth * 3 * (args.length - 1) * 8 + 511) // 512)
    if shutil.disk_usage(args.output.parent).free < required * 2**30:
        parser.error(f"need at least {required} GiB for gradients")
    import transformers

    qwen4_trace = check_sources()
    if transformers.__version__ != "5.16.1":
        parser.error("expected transformers 5.16.1")
    configure_cuda()
    torch.cuda.reset_peak_memory_stats()
    print("Verifying the 33 checkpoint files before loading weights", flush=True)
    model, verified = load_reference(args.checkpoint, args.depth, host_ple=args.host_ple)
    pair = VeOmniBringupConfig().resolve_precision_pair(
        weight_sha256=verified["files_sha256"], strict=True, release=True
    )
    ids, seed = request(args.length)
    print(f"Capturing {args.depth} layers, {args.length} tokens, two passes", flush=True)
    report = export_reference(
        model,
        ids.cuda(),
        seed,
        args.output,
        verified["files_sha256"],
        REVISIONS["huggingface"],
        sparse_files=args.sparse_files,
    )
    saved = qwen4_trace.OperatorTrace.from_json((args.output / "forward.json").read_text())
    qwen4_trace.assert_strict_provenance(saved)
    report.update(
        scope="unsharded VeOmni eager reference only",
        checkpoint=verified,
        veomni_revision=VEOMNI_REVISION,
        verl_compatibility_target=VERL_COMPAT_REVISION,
        trace_revision="51d86a3d5a972276ef86ce62df5e2612187ec679",
        forward_revision="85d7b435aaeebbd529d3f5a1a7d98b58a8490d58",
        precision_profile=pair.profile_id,
        kv_backend="standalone_pytorch",
        ste="identity",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    # Publish the completion marker last.
    temp = args.output / "manifest.partial"
    temp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.rename(args.output / "manifest.json")
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
