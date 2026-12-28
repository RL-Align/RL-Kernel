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
        (trace_topology, "ebfdc3fbc76525ce6d43d0cd419f85fdedbb63823399195a185990b8eb2ad706"),
        (qwen4_trace, "de174b71bd65242d8664fa1bdf2f53cd67e4c724c7d44bf9416954bdc948c101"),
        (qwen4_veomni_trace, "858a17dafa34dd4621b0faff27e2d5d2a36e6d8389221acfc87d41cf4b167eba"),
        (
            qwen4_ws1_forward_chain,
            "63d8c8ddd3b5c235f0d37bde7b0c561d03669fd91779e1cb4c333b0d48e2f9ce",
        ),
    ):
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{module.__name__}: expected QW4-02 b10f3afe and QW4-29 c24de5b8")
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
        trace_revision="b10f3afed1ef3d79183798750978f5f7a092e05f",
        forward_revision="c24de5b861072235b4e66eb455d005c7d179dc74",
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
