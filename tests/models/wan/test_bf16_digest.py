# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib
import struct

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.wan.bf16_digest import weights_digest, weights_digest_from_shards

from .helpers import (
    bf16_bits_from_f32_bits,
    bf16_tensor_from_bits,
    f32_tensor_from_bits,
    reference_digest_from_f32,
)

F32_BITS = {
    "blocks.0.weight": [0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001],
    "blocks.1.weight": [0xBF808000, 0xBF818000, 0x3F800000, 0xBF800000],
    "scale_shift_table": [0x3F808000, 0xBF818000],
    "z.bias": [
        0x3F818000,
        0x3F807FFF,
        0xBF808000,
        0x3F808001,
        0x3F800000,
        0xBF800000,
        0x3F808000,
        0x3F818000,
    ],
}
SHAPES = {
    "blocks.0.weight": (2, 2),
    "blocks.1.weight": (2, 2),
    "scale_shift_table": (1, 2),
    "z.bias": (2, 2, 2),
}
GOLDEN_DIGEST = "d5505238a8880d3b1ded576006b6e02808fa2c16d6173159e2a5ba3075d5c458"
GOLDEN_BF16_BITS = {
    0x3F808000: 0x3F80,
    0x3F818000: 0x3F82,
    0x3F807FFF: 0x3F80,
    0x3F808001: 0x3F81,
    0xBF808000: 0xBF80,
    0xBF818000: 0xBF82,
    0x3F800000: 0x3F80,
    0xBF800000: 0xBF80,
}


def f32_weights() -> dict[str, torch.Tensor]:
    return {name: f32_tensor_from_bits(F32_BITS[name], SHAPES[name]) for name in F32_BITS}


def bf16_weights() -> dict[str, torch.Tensor]:
    return {
        name: bf16_tensor_from_bits(
            [bf16_bits_from_f32_bits(bits) for bits in F32_BITS[name]], SHAPES[name]
        )
        for name in F32_BITS
    }


def test_rne_midpoint_bits_and_golden_digest():
    for source, expected in GOLDEN_BF16_BITS.items():
        assert bf16_bits_from_f32_bits(source) == expected
    expected_bits = {
        name: [bf16_bits_from_f32_bits(bits) for bits in values]
        for name, values in F32_BITS.items()
    }
    assert expected_bits["blocks.0.weight"] == [0x3F80, 0x3F82, 0x3F80, 0x3F81]
    assert expected_bits["blocks.1.weight"] == [0xBF80, 0xBF82, 0x3F80, 0xBF80]
    converted = {name: tensor.bfloat16() for name, tensor in f32_weights().items()}
    assert reference_digest_from_f32(f32_weights()) == GOLDEN_DIGEST
    assert weights_digest(converted) == GOLDEN_DIGEST
    assert weights_digest(bf16_weights()) == GOLDEN_DIGEST


def test_1435_mixed_dtype_golden():
    weights = {"b": torch.tensor([1.0, -2.0]), "a": torch.tensor([[1.0, 0.5]]).bfloat16()}
    assert (
        weights_digest(weights)
        == "8e225cc5af7d66454a8514f5350e5f80e35aaacd6351d56c0b3091051fdd6714"
    )


def test_order_independence_and_shards(tmp_path):
    bf16 = {name: tensor.bfloat16() for name, tensor in f32_weights().items()}
    reversed_order = {name: bf16[name] for name in reversed(sorted(bf16))}
    assert weights_digest(reversed_order) == GOLDEN_DIGEST
    f32 = f32_weights()
    shard_one = tmp_path / "part-00001.safetensors"
    shard_two = tmp_path / "part-00002.safetensors"
    save_file(
        {name: f32[name] for name in ("z.bias", "blocks.1.weight")},
        str(shard_one),
        metadata={"format": "pt"},
    )
    save_file(
        {name: f32[name] for name in ("blocks.0.weight", "scale_shift_table")},
        str(shard_two),
        metadata={"format": "pt"},
    )
    assert weights_digest_from_shards([shard_one, shard_two]) == GOLDEN_DIGEST
    assert weights_digest_from_shards([shard_two, shard_one]) == GOLDEN_DIGEST


def test_name_shape_and_bit_changes_change_digest():
    values = bf16_weights()
    renamed = {("renamed." + name if name == "z.bias" else name): t for name, t in values.items()}
    assert weights_digest(renamed) != GOLDEN_DIGEST
    reshaped = dict(values)
    reshaped["blocks.0.weight"] = values["blocks.0.weight"].reshape(4)
    assert weights_digest(reshaped) != GOLDEN_DIGEST
    modified = {name: t.clone() for name, t in values.items()}
    words = modified["z.bias"].reshape(-1).view(torch.uint16)
    words[0] ^= 1
    assert weights_digest(modified) != GOLDEN_DIGEST


def test_duplicate_shard_tensor_rejected(tmp_path):
    tensor = torch.tensor([1.0], dtype=torch.float32)
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    save_file({"dup": tensor}, str(first), metadata={"format": "pt"})
    save_file({"dup": tensor}, str(second), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="duplicate tensor"):
        weights_digest_from_shards([first, second])


def test_bf16_digest_golden_matches_hashlib_reference():
    reference = hashlib.sha256()
    for name in sorted(F32_BITS):
        bits = [GOLDEN_BF16_BITS[item] for item in F32_BITS[name]]
        raw = b"".join(struct.pack("<H", item) for item in bits)
        line = f"{name} torch.bfloat16{list(SHAPES[name])} {hashlib.sha256(raw).hexdigest()}\n"
        reference.update(line.encode())
    assert reference.hexdigest() == GOLDEN_DIGEST
