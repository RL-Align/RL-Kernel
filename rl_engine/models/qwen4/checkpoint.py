# SPDX-License-Identifier: Apache-2.0
"""QW4-04: compare the BF16 text checkpoint with VeOmni and vLLM readbacks."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from hashlib import sha256
from pathlib import Path

import torch

from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT, REVISIONS, Qwen4Spec

# Raw HF index and sorted {text key: [safetensors dtype, shape]} at the QW4-01 pin.
INDEX_SHA256 = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
LAYOUT_SHA256 = "f7d7d7c3bdfae1c9033b37a0cd4eb18bf643a20cfa9765b24759aaadae861fce"
# Sorted {filename: published LFS SHA-256} for the 33 safetensors at the HF pin.
FILES_SHA256 = "52b0717b8ea02c1306c84b0c3b64a844a4d79deaa416b7436b33b3c32e851575"

_PLE = "model.language_model.layers.1.ple."
_EMBEDDING = _PLE + "ple_embedding."
_TABLE = _EMBEDDING + "ngram_embedding."
_BUFFERS = {
    _EMBEDDING + suffix
    for suffix in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
}
_TABLES = tuple(
    f"{_TABLE}shard_{i}.weight" for i in range(OFFICIAL_FINGERPRINT["split_ngram_parts"])
)
_A_LOG = frozenset(
    f"model.language_model.layers.{i}.linear_attn.A_log"
    for i, kind in enumerate(OFFICIAL_FINGERPRINT["layer_types"])
    if kind == "linear_attention"
)
# Includes global checkpoint padding. Only VeOmni adds a second pad per shard.
_ROWS, _PADDED_ROWS, _WIDTH = 1_250_028, 1_250_304, 128
_CHUNK_BYTES = 8 << 20
Weight = tuple[str, torch.Tensor]


def _digest(data: dict) -> str:
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _tensor_record(tensor: torch.Tensor) -> dict:
    """Hash logical rows immediately, including signed zero and NaN payload bits."""
    digest = sha256()
    row_bytes = tensor[0].numel() * tensor.element_size()
    for rows in tensor.detach().split(max(1, _CHUNK_BYTES // row_bytes)):
        # A single strided element can be contiguous with a non-unit last stride.
        raw = rows.contiguous().unsqueeze(-1).view(torch.uint8)
        digest.update(memoryview(raw.cpu().numpy()))
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": digest.hexdigest()}


def _widened_record(source: torch.Tensor) -> dict:
    # Build the expected words from raw HF bits. A cast back to BF16 on the
    # destination would lose the low 16 bits, including any corruption there.
    words = source.contiguous().view(torch.int16).to(torch.int32) << 16
    return _tensor_record(words.view(torch.float32))


def _experts(name: str, tensor: torch.Tensor, first_expert: int) -> Iterator[Weight]:
    """VeOmni export_weights splits gate then up along dim 1, without transposing."""
    if tensor.ndim != 3 or type(first_expert) is not int or first_expert < 0:
        raise ValueError(f"{name}: invalid expert block or global expert offset")
    prefix, proj = name.rsplit(".", 1)
    if proj == "gate_up_proj":
        if tensor.shape[1] % 2:
            raise ValueError(f"{name}: uneven gate/up split")
        gate, up = tensor.chunk(2, dim=1)
        projections = (("gate_proj", gate), ("up_proj", up))
    else:
        projections = ((proj, tensor),)
    for part, block in projections:
        for expert, weight in enumerate(block.unbind(), start=first_expert):
            yield f"{prefix}.{expert}.{part}.weight", weight


def _check_ple_parameter(role: str, name: str, tensor: torch.Tensor) -> None:
    if role == "sync":
        raise ValueError(f"sync: unexpected frozen PLE table {name}")
    if role == "actor":
        if not isinstance(tensor, torch.nn.Parameter):
            raise ValueError(f"{name}: need live actor parameter to verify freeze")
        if tensor.requires_grad:
            raise ValueError(f"{name}: actor PLE table is trainable")
        if tensor.shape == (_PADDED_ROWS, _WIDTH):
            return
    if tensor.shape != (_ROWS, _WIDTH):
        raise ValueError(f"{role}: {name} invalid PLE shard shape {tensor.shape}")


# Unquantized CUDA TP1, without LoRA. Sizes are the HF output rows, in vLLM
# packing order. HC also allocates twelve trailing rows for GEMM alignment.
_PACKED = {
    "in_proj_qkvz": (("in_proj_qkv", 8192), ("in_proj_z", 4096)),
    "in_proj_ba": (("in_proj_b", 32), ("in_proj_a", 32)),
    "qkv_proj": (
        ("q_proj", 8192),
        ("k_proj", 512),
        ("v_proj", 512),
        ("indexer.index_qk_proj", 640),
    ),
    "gate_up_proj": (("gate_proj", 512), ("up_proj", 512)),
    "input_mix_weight_down_block_inject": (
        ("input_mix_weight_down", 256),
        ("block_inject_weight", 4),
    ),
}


def _packed_views(name: str, tensor: torch.Tensor) -> Iterator[Weight]:
    """Yield TP1 views only for the pinned, unquantized projection layouts."""
    parent, projection, _ = name.rsplit(".", 2)
    parts = _PACKED[projection]
    hc = projection == "input_mix_weight_down_block_inject"
    rows = sum(size for _, size in parts)
    expected = (rows + (12 if hc else 0), 8192 if hc else 2048)
    if tensor.shape != expected:
        raise ValueError(f"{name}: expected packed TP1 shape {expected}, got {tensor.shape}")
    offset = 0
    for target, size in parts:
        yield f"{parent}.{target}.weight", tensor.narrow(0, offset, size)
        offset += size


def _rollout_name(name: str) -> str:
    """Reverse the Qwen4 VL wrapper's HF-to-vLLM prefix mapping."""
    if name.startswith("language_model.model."):
        return "model.language_model." + name.removeprefix("language_model.model.")
    if name.startswith("language_model.lm_head."):
        return name.removeprefix("language_model.")
    if name.startswith(
        ("model.layers.", "model.embed_tokens.", "model.norm.", "model.hyper_connection_mixer.")
    ):
        return "model.language_model." + name.removeprefix("model.")
    if name.startswith("visual."):
        return "model." + name
    return name


def triton_expert_view(name: str, tensor: torch.Tensor) -> Weight:
    """Map only unquantized TP1/EP1 Triton storage with no expert permutation.

    Verify the selected backend before calling. A matching shape cannot distinguish
    other backends that repack or reorder experts.
    """
    prefix, _, suffix = name.rpartition(".mlp.experts.routed_experts.")
    projections = {
        "w13_weight": ("gate_up_proj", (256, 1024, 2048)),
        "w2_weight": ("down_proj", (256, 2048, 512)),
    }
    if not prefix or suffix not in projections:
        raise ValueError(f"{name}: expected a routed expert matrix")
    target, shape = projections[suffix]
    if tensor.shape != shape or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected BF16 Triton expert shape {shape}")
    return f"{prefix}.mlp.experts.{target}", tensor


class WeightCapture:
    """Observe one stream at initial load. Keep only JSON records, never live views."""

    def __init__(self, role: str, *, revision: str, fp32_a_log: bool = False):
        if role not in ("actor", "sync", "ple_stream", "rollout", "checkpoint"):
            raise ValueError(f"unknown weight source: {role}")
        if fp32_a_log and role != "rollout":
            raise ValueError("FP32 A_log storage is only supported on rollout")
        self.fp32_a_log = fp32_a_log
        self.role = role
        self.revision = revision
        self.tensors: dict[str, dict] = {}

    def _add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.tensors:
            raise ValueError(f"{self.role}: duplicate tensor {name}")
        self.tensors[name] = _tensor_record(tensor)

    def record(
        self,
        name: str,
        tensor: torch.Tensor,
        *,
        first_expert: int = 0,
        gather_actor: bool = False,
    ) -> None:
        """Record an HF-space tensor or a contiguous EP block starting at first_expert.

        Supply live PLE parameters on the actor and post-load logical views on rollout.
        Only the separate all-rank actor audit may opt into DTensor collectives.
        """
        if self.role == "rollout":
            name = _rollout_name(name)
        if name.startswith(("model.visual.", "mtp.")):
            return
        dtype = torch.int64 if name in _BUFFERS else torch.bfloat16
        if self.fp32_a_log and name in _A_LOG:
            dtype = torch.float32
            if tensor.shape != (OFFICIAL_FINGERPRINT["linear_num_value_heads"],):
                raise ValueError(f"{name}: expected one full A_log vector")
        if tensor.is_meta or tensor.layout != torch.strided:
            raise ValueError(f"{self.role}: {name} requires materialized, strided storage")
        if tensor.dtype != dtype or not tensor.ndim or not tensor.numel():
            raise ValueError(f"{self.role}: {name} expected nonempty {dtype}, got {tensor.dtype}")
        if name in _TABLES:
            # Inspect the original parameter before full_tensor() loses freeze metadata.
            _check_ple_parameter(self.role, name, tensor)
        if hasattr(tensor, "full_tensor"):
            from torch.distributed.tensor import DTensor, Replicate, Shard

            if self.role != "actor" or not gather_actor or not isinstance(tensor, DTensor):
                raise ValueError(f"{self.role}: {name} requires explicit all-rank actor readback")
            if not all(isinstance(p, (Shard, Replicate)) for p in tensor.placements):
                raise ValueError(f"{name}: cannot reduce partial weights during readback")
            if tensor.to_local().dtype != dtype:
                raise ValueError(f"{name}: local storage dtype differs from DTensor dtype")
            tensor = tensor.detach().full_tensor()
        if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            for key, weight in _experts(name, tensor, first_expert):
                self._add(key, weight)
            return
        if first_expert != 0:
            raise ValueError(f"{name}: first_expert only applies to fused experts")
        if self.role == "actor" and name in _TABLES:
            tensor = tensor[:_ROWS]
        if self.role == "rollout" and name.endswith(
            (
                ".linear_attn.in_proj_qkvz.weight",
                ".linear_attn.in_proj_ba.weight",
                ".self_attn.qkv_proj.weight",
                ".mlp.shared_expert.gate_up_proj.weight",
                "_hyper_connection.input_mix_weight_down_block_inject.weight",
            )
        ):
            for key, view in _packed_views(name, tensor):
                self._add(key, view)
            return
        if self.role == "rollout" and name == _TABLE + "weight":
            # vLLM TP1 host table, in numeric shard order (shard_10 follows shard_9).
            if tensor.shape != (len(_TABLES) * _ROWS, _WIDTH):
                raise ValueError(f"{name}: expected complete vLLM PLE table")
            for key, shard in zip(_TABLES, tensor.split(_ROWS), strict=True):
                self._add(key, shard)
            return
        if self.role == "rollout" and name == _PLE + "kv_proj.weight":
            width = OFFICIAL_FINGERPRINT["hidden_size"]
            key_rows = width * OFFICIAL_FINGERPRINT["hc_count"]
            if tensor.shape != (key_rows + width, OFFICIAL_FINGERPRINT["ple_embed_dim"]):
                raise ValueError(f"{name}: invalid vLLM PLE projection shape {tensor.shape}")
            key, value = tensor.split([key_rows, width])
            self._add(_PLE + "key_proj.weight", key)
            self._add(_PLE + "value_proj.weight", value)
            return
        self._add(name, tensor)

    def observe(self, weights: Iterable[Weight]) -> Iterator[Weight]:
        """Tap a loader/export iterator before its next broadcast reuses the buffer."""
        for name, tensor in weights:
            self.record(name, tensor)
            yield name, tensor

    def to_dict(self) -> dict:
        return {"role": self.role, "revision": self.revision, "tensors": self.tensors.copy()}


def _scan_checkpoint(
    root: Path,
    *,
    capture: WeightCapture | None = None,
    ple_only: bool = False,
    widened: dict | None = None,
) -> dict:
    """With no capture, read all indexed text headers without touching tensor payloads."""
    from safetensors import safe_open

    revision = REVISIONS["huggingface"]
    Qwen4Spec.from_metadata(
        "huggingface",
        revision,
        (root / "config.json").read_bytes(),
        (root / "tokenizer_config.json").read_bytes(),
        trust_remote_code=True,
    )
    files = defaultdict(list)
    for name, filename in _weight_map(root).items():
        if name == "lm_head.weight" or name.startswith("model.language_model."):
            files[filename].append(name)

    layout = {}
    for filename, names in files.items():
        with safe_open(str(root / filename), framework="pt", device="cpu") as archive:
            available = set(archive.keys())
            for name in names:
                if name not in available:
                    raise ValueError(f"{filename}: missing indexed tensor {name}")
                view = archive.get_slice(name)
                layout[name] = [view.get_dtype(), view.get_shape()]
                if capture is not None and (not ple_only or name in _TABLES):
                    tensor = archive.get_tensor(name)
                    capture.record(name, tensor)
                    if widened is not None and name in _A_LOG:
                        widened[name] = _widened_record(tensor)
                    del tensor
    if _digest(layout) != LAYOUT_SHA256:
        raise ValueError("checkpoint text tensor layout SHA256 mismatch")
    return {
        "checkpoint_revision": revision,
        "index_sha256": INDEX_SHA256,
        "layout_sha256": LAYOUT_SHA256,
        "text_tensors": len(layout),
        "files": len(files),
    }


def _weight_map(root: Path) -> dict:
    index = (root / "model.safetensors.index.json").read_bytes()
    if sha256(index).hexdigest() != INDEX_SHA256:
        raise ValueError("checkpoint index SHA256 mismatch")
    return json.loads(index)["weight_map"]


def verify_files(root: str | Path, *, workers: int = 1) -> dict:
    """Check the complete staged checkpoint against the publisher's file hashes."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(root)
    names = sorted(set(_weight_map(root).values()))

    def file_hash(name):
        digest = sha256()
        with (root / name).open("rb") as stream:
            while block := stream.read(_CHUNK_BYTES):
                digest.update(block)
        return digest.hexdigest()

    if workers == 1:
        records = {name: file_hash(name) for name in names}
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = dict(zip(names, pool.map(file_hash, names), strict=True))
    if _digest(records) != FILES_SHA256:
        raise ValueError("safetensors content differs from the pinned HF file manifest")
    return {
        "scope": "checkpoint_files_only",
        **_scan_checkpoint(root),
        "files_sha256": FILES_SHA256,
        "file_hashes": records,
    }


def ple_manifest(root: str | Path) -> dict:
    """Read the HF tables independently of both engines for QW4-35 placement checks."""
    source = WeightCapture("checkpoint", revision=REVISIONS["huggingface"])
    info = _scan_checkpoint(Path(root), capture=source, ple_only=True)
    if source.tensors.keys() != set(_TABLES):
        raise ValueError("incomplete checkpoint PLE table")
    return {
        **info,
        "scope": "checkpoint_ple_only",
        "ple_sha256": _digest(source.tensors),
        "frozen_tables": len(source.tensors),
    }


def check_checkpoint(
    root: str | Path,
    *,
    actor: dict,
    sync: dict,
    ple_stream: dict,
    rollout: dict,
    fp32_a_log: bool = False,
) -> dict:
    """Verify independent observations against the initial HF checkpoint, before any update."""
    revision = REVISIONS["huggingface"]
    observations = {"actor": actor, "sync": sync, "ple_stream": ple_stream, "rollout": rollout}
    for role, capture in observations.items():
        if capture["role"] != role or capture["revision"] != revision:
            raise ValueError(f"{role}: capture source or checkpoint revision mismatch")

    source = WeightCapture("checkpoint", revision=revision)
    widened = {}
    _scan_checkpoint(Path(root), capture=source, widened=widened if fp32_a_log else None)
    if fp32_a_log and widened.keys() != _A_LOG:
        raise ValueError("incomplete checkpoint A_log coverage")
    reference = source.tensors
    tables = set(_TABLES)
    for role, capture in observations.items():
        actual = capture["tensors"]
        expected = set(reference)
        if role == "sync":
            expected -= tables
        elif role == "ple_stream":
            expected = tables | _BUFFERS
        if missing := expected - actual.keys():
            raise ValueError(f"{role}: missing {min(missing)}")
        if extra := actual.keys() - expected:
            raise ValueError(f"{role}: unexpected {min(extra)}")
        for name in sorted(expected):
            target = widened[name] if role == "rollout" and name in widened else reference[name]
            if actual[name] != target:
                raise ValueError(f"{role}: {name} mismatch: expected {target}, got {actual[name]}")

    return {
        "checkpoint_revision": revision,
        "weight_sha256": _digest(reference),
        "rollout_sha256": _digest(rollout["tensors"]),
        "rollout_a_log_dtype": "torch.float32" if fp32_a_log else "torch.bfloat16",
        "exactly_widened_vectors": len(widened),
        "ple_sha256": _digest({name: reference[name] for name in tables}),
        "logical_tensors": len(reference),
        "frozen_tables": len(tables),
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local pinned Hugging Face snapshot")
    parser.add_argument("captures", type=Path, nargs="?", help="directory of four capture files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headers-only", action="store_true", help="check local layout only")
    mode.add_argument("--ple-only", action="store_true", help="hash HF tables for QW4-35")
    mode.add_argument("--verify-files", action="store_true", help="verify all HF file contents")
    mode.add_argument(
        "--fp32-a-log",
        action="store_true",
        help="require exact FP32 widening of all vLLM A_log vectors after load",
    )
    args = parser.parse_args()
    if args.verify_files:
        if args.captures is not None:
            parser.error("--verify-files does not compare captures")
        print(json.dumps(verify_files(args.checkpoint), indent=2))
        return
    if args.ple_only:
        if args.captures is not None:
            parser.error("--ple-only does not compare captures")
        print(json.dumps(ple_manifest(args.checkpoint), indent=2))
        return
    if args.headers_only:
        if args.captures is not None:
            parser.error("--headers-only does not compare captures")
        print(json.dumps({"scope": "headers_only", **_scan_checkpoint(args.checkpoint)}, indent=2))
        return
    if args.captures is None:
        parser.error("provide a capture directory or use --headers-only")
    observations = {}
    for role in ("actor", "sync", "ple_stream", "rollout"):
        path = args.captures / f"{role}.json"
        observations[role] = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    result = check_checkpoint(args.checkpoint, **observations, fp32_a_log=args.fp32_a_log)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
