# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import pytest
import torch

from rl_engine.models.wan import TensorSpec
from rl_engine.models.wan.bf16_digest import (
    Bf16TensorDigest,
    add_shard_tensors_to_digest,
    bf16_tensor_digest_from_shards,
    bf16_tensor_digest_from_state_dict,
    convert_transformer_to_bf16,
)
from rl_engine.models.wan.checkpoint_identity import CheckpointIdentityError

from .helpers import (
    build_tiny_checkpoint,
    make_precision_map,
    make_tiny_profile,
    reference_bf16_tensor_digest,
    reference_f32_to_bf16_bits,
)

GOLDEN_DIGEST = "09250d6d0a561406473a8880db0b81d46927a0b13c8f72aff95b975630c6135e"


def golden_tensors() -> dict[str, torch.Tensor]:
    return {
        "a": torch.tensor([[1.0, -0.0], [0.1, -2.5]], dtype=torch.float32),
        "b": torch.tensor([0.33333334, 65504.0, -1e-7], dtype=torch.float32),
        "é": torch.tensor(
            [[3.1415927, 2.0**-130], [1.0 + 2.0**-8, 1.0 + 2.0**-7]],
            dtype=torch.float32,
        ),
    }


def golden_profile(digest: str | None = GOLDEN_DIGEST):
    specs = {
        name: TensorSpec("F32", tuple(tensor.shape))
        for name, tensor in golden_tensors().items()
    }
    return make_tiny_profile(specs, checkpoint_id="wan-bf16-golden", digest=digest)


def test_hardcoded_golden_digest():
    tensors = golden_tensors()
    profile = golden_profile()
    assert (
        reference_bf16_tensor_digest(tensors, checkpoint_id=profile.checkpoint_id)
        == GOLDEN_DIGEST
    )
    hasher = Bf16TensorDigest(profile)
    for name, tensor in tensors.items():
        hasher.add_source_tensor(name, tensor)
    assert hasher.hexdigest() == GOLDEN_DIGEST
    assert bf16_tensor_digest_from_state_dict(profile, tensors, input_dtype="F32") == GOLDEN_DIGEST


def test_out_of_order_add_and_bf16_direct_path_match_golden():
    tensors = golden_tensors()
    profile = golden_profile()
    hasher = Bf16TensorDigest(profile)
    for name in reversed(list(tensors)):
        hasher.add_source_tensor(name, tensors[name])
    assert hasher.hexdigest() == GOLDEN_DIGEST

    bf16_tensors = {name: tensor.to(torch.bfloat16) for name, tensor in tensors.items()}
    direct = bf16_tensor_digest_from_state_dict(profile, bf16_tensors, input_dtype="BF16")
    assert direct == GOLDEN_DIGEST
    # add_bf16_tensor does not round a second time: re-wrapping exact BF16 values matches.
    assert reference_bf16_tensor_digest(
        {name: tensor.float() for name, tensor in bf16_tensors.items()},
        checkpoint_id=profile.checkpoint_id,
    ) == GOLDEN_DIGEST


def test_convert_transformer_to_bf16_matches_digest():
    tensors = golden_tensors()
    profile = golden_profile()
    converted = convert_transformer_to_bf16(profile, tensors)
    assert set(converted) == set(tensors)
    for name, tensor in converted.items():
        assert tensor.dtype == torch.bfloat16
        assert tensor.shape == tensors[name].shape
    hasher = Bf16TensorDigest(profile)
    for name, tensor in converted.items():
        hasher.add_bf16_tensor(name, tensor)
    assert hasher.hexdigest() == GOLDEN_DIGEST


def test_single_value_name_shape_tamper_changes_digest():
    base = golden_tensors()
    profile = golden_profile()
    base_digest = bf16_tensor_digest_from_state_dict(profile, base, input_dtype="F32")
    changed = {name: tensor.clone() for name, tensor in base.items()}
    changed["a"][0, 1] = 0.10000001
    changed_digest = bf16_tensor_digest_from_state_dict(profile, changed, input_dtype="F32")
    assert changed_digest != base_digest

    renamed_profile = make_tiny_profile(
        {
            ("renamed" if name == "a" else name): TensorSpec("F32", tuple(tensor.shape))
            for name, tensor in base.items()
        },
        checkpoint_id="wan-bf16-golden",
        digest=GOLDEN_DIGEST,
    )
    renamed = {("renamed" if name == "a" else name): tensor for name, tensor in base.items()}
    assert bf16_tensor_digest_from_state_dict(
        renamed_profile, renamed, input_dtype="F32"
    ) != GOLDEN_DIGEST

    reshaped_profile = make_tiny_profile(
        {
            "a": TensorSpec("F32", (4,)),
            "b": TensorSpec("F32", (3,)),
            "é": TensorSpec("F32", (2, 2)),
        },
        checkpoint_id="wan-bf16-golden",
        digest=GOLDEN_DIGEST,
    )
    reshaped = {
        name: tensor.reshape(-1) if name == "a" else tensor
        for name, tensor in base.items()
    }
    assert bf16_tensor_digest_from_state_dict(
        reshaped_profile, reshaped, input_dtype="F32"
    ) != GOLDEN_DIGEST


def test_rejects_duplicate_missing_extra_and_bad_inputs():
    tensors = golden_tensors()
    profile = golden_profile()
    hasher = Bf16TensorDigest(profile)
    hasher.add_source_tensor("a", tensors["a"])
    with pytest.raises(CheckpointIdentityError, match="duplicate"):
        hasher.add_source_tensor("a", tensors["a"])
    with pytest.raises(CheckpointIdentityError, match="key set mismatch"):
        hasher.hexdigest()
    full = Bf16TensorDigest(profile)
    for name, tensor in tensors.items():
        full.add_source_tensor(name, tensor)
    with pytest.raises(CheckpointIdentityError, match="unexpected transformer tensor"):
        full.add_source_tensor("extra", torch.zeros(1, dtype=torch.float32))
    with pytest.raises(CheckpointIdentityError, match="shape mismatch"):
        Bf16TensorDigest(profile).add_source_tensor("a", torch.zeros(4, dtype=torch.float32))
    with pytest.raises(CheckpointIdentityError, match="source dtype"):
        Bf16TensorDigest(profile).add_source_tensor("a", tensors["a"].double())
    with pytest.raises(CheckpointIdentityError, match="torch.bfloat16"):
        Bf16TensorDigest(profile).add_bf16_tensor("a", tensors["a"])
    nan = tensors["a"].clone()
    nan[0, 0] = float("nan")
    with pytest.raises(CheckpointIdentityError, match="non-finite"):
        Bf16TensorDigest(profile).add_source_tensor("a", nan)
    inf = tensors["a"].clone()
    inf[0, 0] = float("inf")
    with pytest.raises(CheckpointIdentityError, match="non-finite"):
        Bf16TensorDigest(profile).add_source_tensor("a", inf)
    with pytest.raises(CheckpointIdentityError, match="input_dtype"):
        bf16_tensor_digest_from_state_dict(profile, tensors, input_dtype="F16")
    extra_state = dict(tensors)
    extra_state["extra"] = torch.zeros(1, dtype=torch.float32)
    with pytest.raises(CheckpointIdentityError, match="key set mismatch"):
        bf16_tensor_digest_from_state_dict(profile, extra_state, input_dtype="F32")


def test_f32_overflow_to_bf16_inf_is_rejected():
    tensors = golden_tensors()
    overflow = {name: tensor.clone() for name, tensor in tensors.items()}
    overflow["a"][0, 0] = torch.tensor(3.4028234e38, dtype=torch.float32)
    profile = golden_profile()
    with pytest.raises(CheckpointIdentityError, match="non-finite"):
        bf16_tensor_digest_from_state_dict(profile, overflow, input_dtype="F32")
    with pytest.raises(OverflowError):
        reference_f32_to_bf16_bits(3.4028234e38)


def test_rne_reference_ties_subnormals_and_negative_zero():
    values = [
        1.0 + 2.0**-8,
        1.0 + 2.0**-7,
        1.0 + 3.0 * 2.0**-8,
        -1.0 - 2.0**-8,
        2.0**-130,
        -(2.0**-130),
        2.0**-133,
        -0.0,
        0.0,
        3.3895314e38,
    ]
    tensor = torch.tensor(values, dtype=torch.float32)
    converted = tensor.to(torch.bfloat16).contiguous()
    actual_bits = [
        int.from_bytes(converted.view(torch.uint8)[i * 2 : i * 2 + 2].numpy().tobytes(), "little")
        for i in range(len(values))
    ]
    expected_bits = [reference_f32_to_bf16_bits(value) for value in values]
    assert actual_bits == expected_bits
    assert expected_bits[6] != 0
    assert expected_bits[7] == 0x8000
    assert expected_bits[8] == 0x0000
    # Sign of -0.0 is preserved by the digest byte stream.
    profile = make_tiny_profile(
        {"x": TensorSpec("F32", (2,))}, checkpoint_id="wan-zero", digest=None
    )
    plus = Bf16TensorDigest(profile)
    plus.add_source_tensor("x", torch.tensor([0.0, 1.0], dtype=torch.float32))
    minus = Bf16TensorDigest(profile)
    minus.add_source_tensor("x", torch.tensor([-0.0, 1.0], dtype=torch.float32))
    assert plus.hexdigest() != minus.hexdigest()


def test_non_contiguous_input_matches_contiguous():
    profile = make_tiny_profile(
        {"x": TensorSpec("F32", (2, 2))}, checkpoint_id="wan-noncontig", digest=None
    )
    base = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    noncontiguous = base.t()
    assert not noncontiguous.is_contiguous()
    hasher_a = Bf16TensorDigest(profile)
    hasher_a.add_source_tensor("x", noncontiguous)
    hasher_b = Bf16TensorDigest(profile)
    hasher_b.add_source_tensor("x", noncontiguous.contiguous())
    assert hasher_a.hexdigest() == hasher_b.hexdigest()


def test_digest_spec_and_precision_map_binding():
    specs = {name: TensorSpec("F32", tuple(t.shape)) for name, t in golden_tensors().items()}
    tampered = make_tiny_profile(specs, checkpoint_id="wan-tamper", digest=None)
    tampered.precision_map["bf16_digest_spec"] = "different-spec"
    with pytest.raises(CheckpointIdentityError, match="bf16_digest_spec"):
        Bf16TensorDigest(tampered)
    profile = golden_profile()
    with pytest.raises(CheckpointIdentityError, match="digest_spec"):
        Bf16TensorDigest(profile, digest_spec="different-spec")
    assert Bf16TensorDigest(profile, digest_spec=identity_spec()).digest_spec == identity_spec()
    bad_count = make_tiny_profile(specs, checkpoint_id="wan-tamper", digest=None)
    bad_count = CheckpointProfile_copy(bad_count, make_precision_map(99, 0, None))
    with pytest.raises(CheckpointIdentityError, match="tensor_count"):
        Bf16TensorDigest(bad_count)


def identity_spec() -> str:
    return "rlk-wan-bf16-tensors-v1"


def CheckpointProfile_copy(profile, precision):
    from rl_engine.models.wan import CheckpointProfile

    return CheckpointProfile(
        checkpoint_id=profile.checkpoint_id,
        hf_repo=profile.hf_repo,
        revision=profile.revision,
        license=profile.license,
        config_fingerprint=profile.config_fingerprint,
        files=profile.files,
        transformer_tensors=profile.transformer_tensors,
        precision_map=precision,
    )


def test_shard_split_and_streaming_files_give_same_digest(tmp_path):
    first = build_tiny_checkpoint(tmp_path / "two", shard_count=2)
    second = build_tiny_checkpoint(tmp_path / "three", shard_count=3)
    assert first.digest == second.digest
    assert bf16_tensor_digest_from_shards(first.profile, first.shards) == first.digest
    assert bf16_tensor_digest_from_shards(second.profile, second.shards) == first.digest
    hasher = Bf16TensorDigest(first.profile)
    for shard in first.shards:
        add_shard_tensors_to_digest(hasher, shard)
    assert hasher.hexdigest() == first.digest


def test_cuda_cpu_conversion_consistency_optional():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; CPU is the canonical BF16 conversion path")
    tensors = golden_tensors()
    profile = golden_profile()
    cpu_hasher = Bf16TensorDigest(profile)
    cuda_hasher = Bf16TensorDigest(profile)
    for name, tensor in tensors.items():
        cpu_hasher.add_source_tensor(name, tensor)
        cuda_hasher.add_source_tensor(name, tensor.cuda())
    assert cpu_hasher.hexdigest() == cuda_hasher.hexdigest()
