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
    bad_meta = _patch_raw_safetensors(blob, lambda h, _d: h["__metadata__"].update({"rank": "4"}))
    with pytest.raises(AdapterSerializationError, match="manifest_digest mismatch"):
        deserialize_adapter_bytes(bad_meta, expected_base_digest=BASE_DIGEST)

    # Non-FP32 or non-finite tensors rejected on save.
    with pytest.raises(AdapterSerializationError, match="float32"):
        serialize_adapter_bytes(
            {"lora_A": torch.ones(2, 4, dtype=torch.bfloat16)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )
    with pytest.raises(AdapterSerializationError, match="non-finite"):
        serialize_adapter_bytes(
            {"lora_A": torch.tensor([[float("nan"), 1.0]], dtype=torch.float32)},
            base_checkpoint_digest=BASE_DIGEST,
            adapter_version="v2",
            rank=2,
            alpha=4.0,
        )
