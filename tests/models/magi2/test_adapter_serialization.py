# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit tests for MAGI-2 Preview adapter_serialization (RFC #1114 row 50)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
from torch import nn

from rl_engine.models.magi2.adapter_serialization import (
    AdapterSerializationError,
    AdapterTensorSpec,
    apply_lora_factors,
    deserialize_adapter_bytes,
    extract_lora_factors,
    load_adapter,
    save_adapter,
    serialize_adapter_bytes,
)

BASE_DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64


class _ReducedLoRAModule(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 6, rank: int = 2, alpha: float = 4.0):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, in_dim, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.empty(out_dim, rank, dtype=torch.float32))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def _patch_raw_safetensors(blob: bytes, mutate) -> bytes:
    (header_len,) = struct.unpack_from("<Q", blob, 0)
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    data = bytearray(blob[8 + header_len :])
    mutate(header, data)
    new_header = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return struct.pack("<Q", len(new_header)) + new_header + bytes(data)


def test_reduced_module_round_trip_is_byte_identical(tmp_path: Path) -> None:
    torch.manual_seed(42)
    src = _ReducedLoRAModule()
    nn.init.normal_(src.lora_A)
    nn.init.normal_(src.lora_B)
    dst = _ReducedLoRAModule()
    with torch.no_grad():
        dst.base.weight.copy_(src.base.weight)
        dst.lora_A.zero_()
        dst.lora_B.zero_()

    path_a = tmp_path / "adapter_a.safetensors"
    path_b = tmp_path / "adapter_b.safetensors"
    saved = save_adapter(
        path_a,
        extract_lora_factors(src),
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v1",
        rank=2,
        alpha=4.0,
    )
    loaded = load_adapter(
        path_a,
        expected_base_digest=BASE_DIGEST,
        expected_adapter_version="v1",
        expected_specs=[
            AdapterTensorSpec("lora_A", (2, 8)),
            AdapterTensorSpec("lora_B", (6, 2)),
        ],
    )
    assert loaded.file_sha256 == saved.file_sha256
    assert loaded.manifest == saved.manifest

    apply_lora_factors(dst, loaded.tensors)
    resaved = save_adapter(
        path_b,
        extract_lora_factors(dst),
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v1",
        rank=2,
        alpha=4.0,
    )
    assert path_a.read_bytes() == path_b.read_bytes()
    assert resaved.file_sha256 == saved.file_sha256

    x = torch.randn(3, 8, dtype=torch.float32)
    assert torch.equal(src(x), dst(x))


def test_all_ranks_load_identical_artifact(tmp_path: Path) -> None:
    torch.manual_seed(9)
    factors = {
        "layer0.lora_B": torch.randn(6, 2, dtype=torch.float32),
        "layer0.lora_A": torch.randn(2, 8, dtype=torch.float32),
    }
    path = tmp_path / "shared_adapter.safetensors"
    saved = save_adapter(
        path,
        factors,
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="step-10",
        rank=2,
        alpha=8.0,
    )
    assert [s.name for s in saved.manifest.tensors] == ["layer0.lora_A", "layer0.lora_B"]

    rank_loads = [
        load_adapter(path, expected_base_digest=BASE_DIGEST, expected_adapter_version="step-10")
        for _ in range(4)
    ]
    for loaded in rank_loads:
        assert loaded.manifest == saved.manifest
        assert loaded.file_sha256 == saved.file_sha256
        for name in ("layer0.lora_A", "layer0.lora_B"):
            assert torch.equal(loaded.tensors[name], rank_loads[0].tensors[name])


def test_rejects_missing_extra_reordered_and_wrong_shape_tensors() -> None:
    factors = {
        "lora_A": torch.randn(2, 8, dtype=torch.float32),
        "lora_B": torch.randn(6, 2, dtype=torch.float32),
    }
    blob, _ = serialize_adapter_bytes(
        factors,
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v1",
        rank=2,
        alpha=4.0,
    )

    with pytest.raises(AdapterSerializationError, match="missing expected"):
        deserialize_adapter_bytes(
            blob,
            expected_base_digest=BASE_DIGEST,
            expected_specs=[
                AdapterTensorSpec("lora_A", (2, 8)),
                AdapterTensorSpec("lora_B", (6, 2)),
                AdapterTensorSpec("lora_C", (4, 2)),
            ],
        )

    with pytest.raises(AdapterSerializationError, match="extra tensor"):
        deserialize_adapter_bytes(
            blob,
            expected_base_digest=BASE_DIGEST,
            expected_specs=[AdapterTensorSpec("lora_A", (2, 8))],
        )

    with pytest.raises(AdapterSerializationError, match="order mismatch"):
        deserialize_adapter_bytes(
            blob,
            expected_base_digest=BASE_DIGEST,
            expected_specs=[
                AdapterTensorSpec("lora_B", (6, 2)),
                AdapterTensorSpec("lora_A", (2, 8)),
            ],
        )

    with pytest.raises(AdapterSerializationError, match="shape mismatch"):
        deserialize_adapter_bytes(
            blob,
            expected_base_digest=BASE_DIGEST,
            expected_specs=[
                AdapterTensorSpec("lora_A", (4, 8)),
                AdapterTensorSpec("lora_B", (6, 2)),
            ],
        )


def test_rejects_wrong_base_digest_stale_version_and_corrupted_payload() -> None:
    factors = {
        "lora_A": torch.ones(2, 4, dtype=torch.float32),
        "lora_B": torch.ones(4, 2, dtype=torch.float32),
    }
    blob, _ = serialize_adapter_bytes(
        factors,
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v2",
        rank=2,
        alpha=4.0,
    )

    with pytest.raises(AdapterSerializationError, match="base checkpoint digest mismatch"):
        deserialize_adapter_bytes(blob, expected_base_digest=OTHER_DIGEST)

    with pytest.raises(AdapterSerializationError, match="stale or mismatched adapter_version"):
        deserialize_adapter_bytes(
            blob, expected_base_digest=BASE_DIGEST, expected_adapter_version="v1"
        )

    # Flip one payload byte -> per-tensor SHA-256 mismatch.
    tampered_data = bytearray(blob)
    tampered_data[-1] ^= 0x01
    with pytest.raises(AdapterSerializationError, match="sha256 mismatch"):
        deserialize_adapter_bytes(bytes(tampered_data), expected_base_digest=BASE_DIGEST)

    # Append trailing byte -> EOF misalignment.
    with pytest.raises(AdapterSerializationError, match="trailing bytes"):
        deserialize_adapter_bytes(blob + b"\x00", expected_base_digest=BASE_DIGEST)

    # Tamper header metadata without updating manifest_digest.
    bad_meta = _patch_raw_safetensors(
        blob, lambda h, _d: h["__metadata__"].update({"alpha": "9.0"})
    )
    with pytest.raises(AdapterSerializationError, match="manifest_digest mismatch"):
        deserialize_adapter_bytes(bad_meta, expected_base_digest=BASE_DIGEST)

    # Non-FP32 or non-finite tensors rejected on save.
    with pytest.raises(AdapterSerializationError, match="float32"):
        serialize_adapter_bytes(
            {
                "lora_A": torch.ones(2, 4, dtype=torch.bfloat16),
                "lora_B": torch.ones(4, 2, dtype=torch.bfloat16),
            },
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )
    with pytest.raises(AdapterSerializationError, match="non-finite"):
        serialize_adapter_bytes(
            {
                "lora_A": torch.tensor([[float("nan"), 1.0]], dtype=torch.float32),
                "lora_B": torch.ones(2, 1, dtype=torch.float32),
            },
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=1,
            alpha=2.0,
        )


def test_extract_rejects_bf16_module_and_rank_pair_checks() -> None:
    mod = _ReducedLoRAModule()
    with torch.no_grad():
        mod.lora_A.fill_(0.5 + 1e-4)
    mod.to(torch.bfloat16)
    with pytest.raises(AdapterSerializationError, match="float32"):
        extract_lora_factors(mod)

    # Mismatched rank vs factor shape rejected on save.
    with pytest.raises(AdapterSerializationError, match="does not match rank=16"):
        serialize_adapter_bytes(
            {"lora_A": torch.ones(2, 8), "lora_B": torch.ones(6, 2)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=16,
            alpha=4.0,
        )
    # Unpaired lora_A without lora_B rejected on save.
    with pytest.raises(AdapterSerializationError, match="unpaired LoRA factor"):
        serialize_adapter_bytes(
            {"lora_A": torch.ones(2, 8)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )

    # Mismatched rank tampered consistently with manifest_digest rejected on load.
    import hashlib

    blob, _ = serialize_adapter_bytes(
        {"lora_A": torch.ones(2, 8), "lora_B": torch.ones(6, 2)},
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v2",
        rank=2,
        alpha=4.0,
    )

    def _tamper_rank(header, _data):
        meta = header["__metadata__"]
        meta["rank"] = "16"
        body = {
            "schema_version": meta["schema_version"],
            "model_id": meta["model_id"],
            "base_checkpoint_digest": meta["base_checkpoint_digest"],
            "adapter_version": meta["adapter_version"],
            "rank": 16,
            "alpha": float(meta["alpha"]),
            "tensors": json.loads(meta["tensor_manifest_json"]),
        }
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        meta["manifest_digest"] = hashlib.sha256(canon).hexdigest()

    bad_rank_blob = _patch_raw_safetensors(blob, _tamper_rank)
    with pytest.raises(AdapterSerializationError, match="does not match rank=16"):
        deserialize_adapter_bytes(bad_rank_blob, expected_base_digest=BASE_DIGEST)

    # Duplicate JSON key in raw header rejected.
    (hlen,) = struct.unpack_from("<Q", blob, 0)
    raw_hdr = blob[8 : 8 + hlen].decode("utf-8")
    dup_hdr = ('{"__metadata__":{},' + raw_hdr[1:]).encode("utf-8")
    dup_blob = struct.pack("<Q", len(dup_hdr)) + dup_hdr + blob[8 + hlen :]
    with pytest.raises(AdapterSerializationError, match="duplicate JSON key"):
        deserialize_adapter_bytes(dup_blob, expected_base_digest=BASE_DIGEST)

    # Integer shape in header raises AdapterSerializationError (not TypeError).
    bad_shape_blob = _patch_raw_safetensors(blob, lambda h, _d: h["lora_A"].update({"shape": 16}))
    with pytest.raises(AdapterSerializationError, match="list of positive ints"):
        deserialize_adapter_bytes(bad_shape_blob, expected_base_digest=BASE_DIGEST)


def test_apply_lora_factors_validates_all_before_copying() -> None:
    dst = _ReducedLoRAModule()
    with torch.no_grad():
        dst.lora_A.fill_(1.25)
        dst.lora_B.fill_(2.5)
    orig_a = dst.lora_A.detach().clone()
    orig_b = dst.lora_B.detach().clone()

    with pytest.raises(AdapterSerializationError, match="missing LoRA factor"):
        apply_lora_factors(dst, {"lora_A": torch.zeros(2, 8)})
    with pytest.raises(AdapterSerializationError, match="extra LoRA factor"):
        apply_lora_factors(
            dst,
            {"lora_A": torch.zeros(2, 8), "lora_B": torch.zeros(6, 2), "lora_C": torch.zeros(1)},
        )
    # Valid lora_A + wrong-shape lora_B must leave lora_A completely untouched!
    with pytest.raises(AdapterSerializationError, match="shape mismatch"):
        apply_lora_factors(
            dst,
            {"lora_A": torch.zeros(2, 8), "lora_B": torch.zeros(99, 2)},
        )
    assert torch.equal(dst.lora_A, orig_a)
    assert torch.equal(dst.lora_B, orig_b)


def test_peft_names_and_unrecognized_factor_names_validated() -> None:
    # PEFT-style names must be paired and rank-checked (not skipped).
    with pytest.raises(AdapterSerializationError, match="does not match rank=16"):
        serialize_adapter_bytes(
            {
                "q.lora_A.default.weight": torch.ones(2, 8),
                "q.lora_B.default.weight": torch.ones(6, 2),
            },
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=16,
            alpha=4.0,
        )

    # Valid PEFT-style pair round-trips cleanly.
    blob, art = serialize_adapter_bytes(
        {
            "q.lora_A.default.weight": torch.ones(2, 8),
            "q.lora_B.default.weight": torch.ones(6, 2),
        },
        base_checkpoint_digest=BASE_DIGEST,
        adapter_version="v2",
        rank=2,
        alpha=4.0,
    )
    loaded = deserialize_adapter_bytes(
        blob, expected_base_digest=BASE_DIGEST, expected_adapter_version="v2"
    )
    assert loaded.manifest.manifest_digest == art.manifest.manifest_digest

    # Unpaired PEFT name rejected.
    with pytest.raises(AdapterSerializationError, match="unpaired LoRA factor"):
        serialize_adapter_bytes(
            {"q.lora_A.default.weight": torch.ones(2, 8)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )

    # Unrecognized factor name (neither lora_A nor lora_B segment) rejected.
    with pytest.raises(AdapterSerializationError, match="unrecognized LoRA factor name"):
        serialize_adapter_bytes(
            {"q.weight": torch.ones(2, 8)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )

    # A-only and B-only rank mismatches are each caught independently.
    with pytest.raises(AdapterSerializationError, match="LoRA A shape"):
        serialize_adapter_bytes(
            {"lora_A": torch.ones(4, 8), "lora_B": torch.ones(6, 2)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )
    with pytest.raises(AdapterSerializationError, match="LoRA B shape"):
        serialize_adapter_bytes(
            {"lora_A": torch.ones(2, 8), "lora_B": torch.ones(6, 4)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )
