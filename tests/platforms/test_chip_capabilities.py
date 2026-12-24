# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit tests for chip, SoC, software-stack schema, and fail-closed capability filtering."""

from __future__ import annotations

import json
import subprocess
import sys
from enum import IntEnum
from types import ModuleType
from typing import Any, Mapping, Optional

import pytest

import rl_engine.platforms as platforms_pkg
from rl_engine.platforms import (
    PLATFORM_CAPABILITIES_SCHEMA_VERSION,
    CapabilityFlags,
    CapabilityRequirements,
    DeviceContext,
    DeviceIdentity,
    DeviceType,
    PlatformCapabilities,
    SoftwareStackInfo,
    check_capabilities,
    classify_ascend_soc,
    derive_capabilities,
    device_ctx,
    filter_candidates,
    normalize_ascend_soc_version,
    parse_version_tuple,
    version_at_least,
)
from rl_engine.platforms.capabilities import (
    _classify_cuda_device,
    _classify_musa_device,
    _classify_rocm_device,
    _unwrap_balanced_quotes,
    _validate_whole_version_string,
)
from rl_engine.platforms.constants import Constants, constants

GIB = 1024**3


def _make_ascend_caps(
    *,
    raw_device_name: str = "Ascend910B2C",
    soc_version: Optional[str | int | IntEnum] = None,
    device_index: int = 0,
    visible_device_count: int = 8,
    total_memory_bytes: Optional[int] = 64 * GIB,
    torch_version: str = "2.5.1",
    python_version: str = "3.11.9",
    torch_npu_version: Optional[str] = "2.5.1.post1",
    cann_version: Optional[str] = "8.0.RC3",
    driver_version: Optional[str] = "24.1.rc2",
    firmware_version: Optional[str] = "7.3.0.1.231",
    hccl_available: bool = True,
    native_c_npu: bool = True,
    native_c: bool = False,
    acl_graph_api: bool = True,
) -> PlatformCapabilities:
    profile = classify_ascend_soc(raw_device_name, soc_version)
    device = DeviceIdentity(
        device_kind="npu",
        raw_device_name=raw_device_name,
        soc_model=profile.soc_model,
        chip_family=profile.chip_family,
        architecture=profile.architecture,
        generation=profile.generation,
        is_known_soc=profile.is_known_soc,
        device_index=device_index,
        visible_device_count=visible_device_count,
        total_memory_bytes=total_memory_bytes,
    )
    software = SoftwareStackInfo(
        python_version=python_version,
        torch_version=torch_version,
        torch_npu_version=torch_npu_version,
        cann_version=cann_version,
        driver_version=driver_version,
        firmware_version=firmware_version,
        backend_runtime_version=cann_version,
        hccl_available=hccl_available,
        nccl_available=False,
        distributed_backends=("hccl", "gloo") if hccl_available else ("gloo",),
        native_c_available=native_c,
        native_c_npu_available=native_c_npu,
        native_extensions={"_C": native_c, "_C_npu": native_c_npu},
    )
    flags = derive_capabilities(device, software, acl_graph_api_available=acl_graph_api)
    return PlatformCapabilities(device=device, software=software, capabilities=flags)


class TestAscendSocClassificationAndCapabilities:
    @pytest.mark.parametrize(
        ("raw_name", "soc_version", "expected_model", "expected_family", "expected_arch", "gen"),
        [
            ("Ascend910B2C", None, "ascend910b2c", "ascend_910b", "dav_c220", "a2"),
            ("Ascend910B3", None, "ascend910b3", "ascend_910b", "dav_c220", "a2"),
            ("Ascend910B4", None, "ascend910b4", "ascend_910b", "dav_c220", "a2"),
            ("Ascend910B4-1", None, "ascend910b4_1", "ascend_910b", "dav_c220", "a2"),
            ("Ascend910_9382", None, "ascend910_9382", "ascend_910c", "dav_c220", "a3"),
            ("Ascend910_9362", None, "ascend910_9362", "ascend_910c", "dav_c220", "a3"),
            ("Ascend910C", None, "ascend910c", "ascend_910c", "dav_c220", "a3"),
            ("Atlas 900 A3", None, "ascend910c", "ascend_910c", "dav_c220", "a3"),
            ("dav_c220", None, "dav_c220", "ascend_910b", "dav_c220", "a2"),
            ("dav-2201", None, "dav_c220", "ascend_910b", "dav_c220", "a2"),
            ("dav_c310", None, "dav_c310", "ascend_c310", "dav_c310", "a5"),
            ("Ascend910_9599", None, "ascend910_9599", "ascend_c310", "dav_c310", "a5"),
            ("Ascend910_9599", "dav_c310", "ascend910_9599", "ascend_c310", "dav_c310", "a5"),
            ("Ascend910B2C", "dav_c220", "ascend910b2c", "ascend_910b", "dav_c220", "a2"),
            ("Ascend910_9382", "dav_c220", "ascend910_9382", "ascend_910c", "dav_c220", "a3"),
            ("Ascend910ProB", None, "ascend910prob", "ascend_910a", "dav_c100", "a1"),
            ("Ascend310P3", None, "ascend310p3", "ascend_310p", "dav_m200", "310p"),
        ],
    )
    def test_known_ascend_models(
        self,
        raw_name: str,
        soc_version: Optional[str],
        expected_model: str,
        expected_family: str,
        expected_arch: str,
        gen: str,
    ):
        profile = classify_ascend_soc(raw_name, soc_version)
        assert profile.is_known_soc is True
        assert profile.soc_model == expected_model
        assert profile.chip_family == expected_family
        assert profile.architecture == expected_arch
        assert profile.generation == gen

    @pytest.mark.parametrize(
        "unknown_name",
        [
            None,
            "",
            "   ",
            "Ascend999X",
            "Ascend910_9999",
            "Ascend910BX",
            "Ascend NPU",
            "FutureChip",
        ],
    )
    def test_unknown_ascend_models_fail_closed(self, unknown_name: Optional[str]):
        profile = classify_ascend_soc(unknown_name)
        assert profile.is_known_soc is False
        assert profile.soc_model == "unknown"
        assert profile.chip_family == "unknown"
        assert profile.architecture == "unknown"
        assert profile.generation == "unknown"

    def test_910b2c_vs_910_9382_vs_unknown_capabilities(self):
        caps_910b2c = _make_ascend_caps(
            raw_device_name="Ascend910B2C",
            total_memory_bytes=64 * GIB,
            cann_version="8.0.RC3",
        )
        caps_a3 = _make_ascend_caps(
            raw_device_name="Ascend910_9382",
            total_memory_bytes=64 * GIB,
            cann_version="8.1.RC1",
        )
        caps_c310 = _make_ascend_caps(
            raw_device_name="dav_c310",
            total_memory_bytes=128 * GIB,
            cann_version="8.2.RC1",
        )
        caps_unknown = _make_ascend_caps(
            raw_device_name="Ascend999X",
            total_memory_bytes=64 * GIB,
            cann_version="8.2.RC1",
            hccl_available=True,
            native_c_npu=True,
            acl_graph_api=True,
        )

        # Distinct chip classification
        assert caps_910b2c.soc_model == "ascend910b2c"
        assert caps_910b2c.chip_family == "ascend_910b"
        assert caps_910b2c.architecture == "dav_c220"

        assert caps_a3.soc_model == "ascend910_9382"
        assert caps_a3.chip_family == "ascend_910c"
        assert caps_a3.device.generation == "a3"

        assert caps_c310.architecture == "dav_c310"
        assert caps_c310.chip_family == "ascend_c310"

        assert caps_unknown.soc_model == "unknown"
        assert caps_unknown.chip_family == "unknown"
        assert caps_unknown.device.is_known_soc is False

        # Capability differences: 910B2C vs 910_9382/A3 vs dav_c310 vs unknown
        assert caps_910b2c.supports("bf16") is True
        assert caps_910b2c.supports("cube_gemm") is True
        assert caps_910b2c.supports("hccl") is True
        assert caps_910b2c.supports("acl_graph_capture") is True
        assert caps_910b2c.supports("native_npu_ops") is True
        assert caps_910b2c.supports("multi_node") is True
        assert caps_910b2c.supports("supernode_interconnect") is False
        assert caps_910b2c.supports("fp8") is False

        assert caps_a3.supports("bf16") is True
        assert caps_a3.supports("supernode_interconnect") is True
        assert caps_a3.supports("fp8") is False

        assert caps_c310.supports("supernode_interconnect") is True
        assert caps_c310.supports("fp8") is True

        # Unknown Ascend SoC must fail-closed on ALL capabilities.
        assert caps_unknown.capabilities == CapabilityFlags()
        assert caps_unknown.supported_capabilities() == ()
        # Software probe fields still accurately record raw software facts.
        assert caps_unknown.software.hccl_available is True
        assert caps_unknown.software.native_c_npu_available is True

    def test_software_gated_capabilities_fail_closed_on_missing_or_old_stack(self):
        # Old CANN 7.0 disables ACL graph capture on 910B2C
        old_cann = _make_ascend_caps(
            raw_device_name="Ascend910B2C",
            cann_version="7.0.RC1",
            acl_graph_api=True,
            native_c_npu=False,
            hccl_available=False,
        )
        assert old_cann.supports("acl_graph_capture") is False
        assert old_cann.supports("native_npu_ops") is False
        assert old_cann.supports("hccl") is False
        assert old_cann.supports("multi_node") is False
        assert old_cann.supports("bf16") is True

        # Missing CANN version disables FP8 even on dav_c310
        unverified_c310 = _make_ascend_caps(
            raw_device_name="dav_c310",
            cann_version=None,
            acl_graph_api=True,
        )
        assert unverified_c310.supports("fp8") is False
        assert unverified_c310.supports("acl_graph_capture") is False


class TestSoftwareVersionExtractionAndFallbacks:
    def test_version_tuple_parsing(self):
        assert parse_version_tuple("8.0.RC3") == (8, 0)
        assert parse_version_tuple("2.5.1+cu124") == (2, 5, 1)
        assert parse_version_tuple("24.1.rc2") == (24, 1)
        assert parse_version_tuple("N/A") is None
        assert parse_version_tuple(None) is None
        assert version_at_least("8.0.RC3", "8.0") is True
        assert version_at_least("7.6.0", "8.0") is False
        assert version_at_least(None, "8.0") is False

    def test_whole_version_validation_and_balanced_quotes(self):
        for good, expected in (
            ("8.2", "8.2"),
            ('"8.2"', "8.2"),
            ("'8.2'", "8.2"),
            ("9.3.0.P257", "9.3.0.P257"),
        ):
            assert _unwrap_balanced_quotes(good) == expected
            assert _validate_whole_version_string(good) == expected

        for bad_quoted in ('"8.2', '8.2"', "'8.2\"", '""', "''"):
            assert _unwrap_balanced_quotes(bad_quoted) is None
            assert _validate_whole_version_string(bad_quoted) is None

        for bad_val in ("8.2garbage", "junk8.2", '"8.2garbage"', "N/A", None):
            assert _validate_whole_version_string(bad_val) is None


class TestCapabilityFilteringAndFailClosedExclusion:
    def test_unsupported_and_unknown_capabilities_are_explicitly_excluded(self):
        caps_910b2c = _make_ascend_caps(
            raw_device_name="Ascend910B2C",
            total_memory_bytes=64 * GIB,
            cann_version="8.0.RC3",
        )

        assert caps_910b2c.supports("nonexistent_capability") is False

        result = caps_910b2c.check(["bf16", "fp8", "supernode_interconnect", "future_magic"])
        assert result.supported is False
        assert set(result.missing_capabilities) == {
            "fp8",
            "supernode_interconnect",
            "future_magic",
        }
        assert len(result.exclusions) == 3
        reason_by_cap = {item.capability: item.reason for item in result.exclusions}
        assert "unsupported" in reason_by_cap["fp8"]
        assert "ascend910b2c" in reason_by_cap["fp8"]
        assert "fail-closed" in reason_by_cap["future_magic"]

    def test_structured_requirements_and_candidate_filtering(self):
        caps_910b4 = _make_ascend_caps(
            raw_device_name="Ascend910B4",
            total_memory_bytes=32 * GIB,
            visible_device_count=2,
            cann_version="8.0.RC3",
            torch_npu_version="2.5.1",
        )

        candidates = [
            {
                "id": "ascend_bf16_det_gemm",
                "req": CapabilityRequirements(
                    required_capabilities=("bf16", "cube_gemm", "native_npu_ops"),
                    allowed_device_kinds=("npu",),
                    allowed_chip_families=("ascend_910b", "ascend_910c"),
                    min_memory_gb=16.0,
                    min_cann_version="8.0",
                ),
            },
            {
                "id": "ascend_fp8_gemm",
                "req": CapabilityRequirements(
                    required_capabilities=("fp8", "cube_gemm"),
                    allowed_device_kinds=("npu",),
                ),
            },
            {
                "id": "a3_supernode_ep",
                "req": CapabilityRequirements(
                    required_capabilities=("supernode_interconnect", "hccl"),
                    allowed_chip_families=("ascend_910c",),
                    min_memory_gb=64.0,
                    min_visible_devices=8,
                    min_cann_version="8.1",
                ),
            },
        ]

        filtered = filter_candidates(caps_910b4, candidates, lambda item: item["req"])
        assert [item["id"] for item in filtered.eligible] == ["ascend_bf16_det_gemm"]
        assert [entry.candidate["id"] for entry in filtered.excluded] == [
            "ascend_fp8_gemm",
            "a3_supernode_ep",
        ]

        fp8_excl = filtered.excluded[0].result
        assert fp8_excl.missing_capabilities == ("fp8",)

        a3_excl = filtered.excluded[1].result
        assert set(a3_excl.missing_capabilities) == {
            "supernode_interconnect",
            "chip_family",
            "min_memory_gb",
            "min_visible_devices",
            "min_cann_version",
        }
        assert a3_excl.to_dict()["supported"] is False


class TestCacheKeyStabilityAndInvalidation:
    def test_cache_key_stable_for_identical_snapshots_and_across_device_indices(self):
        caps_rank0 = _make_ascend_caps(device_index=0)
        caps_rank0_again = _make_ascend_caps(device_index=0)
        caps_rank3 = _make_ascend_caps(device_index=3)

        assert caps_rank0.schema_version == PLATFORM_CAPABILITIES_SCHEMA_VERSION
        assert caps_rank0.cache_key() == caps_rank0_again.cache_key()
        assert caps_rank0.fingerprint() == caps_rank0_again.fingerprint()
        assert len(caps_rank0.fingerprint()) == 64
        # Homogeneous cards on the same host share the tuning cache key.
        assert caps_rank0.cache_key() == caps_rank3.cache_key()
        assert caps_rank0.cache_key().startswith("npu:ascend910b2c:dav_c220:")
        assert json.loads(caps_rank0.to_json()) == caps_rank0.to_dict()

    @pytest.mark.parametrize(
        "override",
        [
            {"raw_device_name": "Ascend910B3"},
            {"raw_device_name": "Ascend910_9382"},
            {"total_memory_bytes": 32 * GIB},
            {"visible_device_count": 4},
            {"cann_version": "8.1.RC1"},
            {"driver_version": "24.1.rc3"},
            {"firmware_version": "7.5.0.1.129"},
            {"torch_npu_version": "2.5.1.post2"},
            {"torch_version": "2.6.0"},
            {"native_c_npu": False},
            {"acl_graph_api": False},
            {"hccl_available": False},
        ],
    )
    def test_cache_key_invalidates_on_any_hardware_software_or_capability_change(
        self,
        override: Mapping[str, Any],
    ):
        baseline = _make_ascend_caps()
        mutated = _make_ascend_caps(**override)

        assert mutated.fingerprint() != baseline.fingerprint()
        assert mutated.cache_key() != baseline.cache_key()


class TestOtherPlatformsAndBackwardsCompatibility:
    def test_cpu_cuda_rocm_musa_and_ascend_derive_capabilities(self):
        sw_gpu = SoftwareStackInfo(
            python_version="3.11.9",
            torch_version="2.5.1",
            nccl_available=True,
            distributed_backends=("gloo", "nccl"),
            native_c_available=True,
        )
        # CPU excludes accelerator capabilities; unknown CPU fails closed.
        cpu_dev = DeviceIdentity(
            device_kind="cpu",
            raw_device_name="arm64",
            soc_model="cpu",
            chip_family="cpu",
            architecture="arm64",
            generation="cpu",
            is_known_soc=True,
            visible_device_count=1,
        )
        cpu_flags = derive_capabilities(cpu_dev, sw_gpu)
        assert cpu_flags.fp32 is True
        assert cpu_flags.bf16 is True
        assert cpu_flags.fp16 is True
        assert cpu_flags.fp8 is False
        assert cpu_flags.cube_gemm is False
        assert cpu_flags.nccl is False
        assert (
            derive_capabilities(
                DeviceIdentity(
                    device_kind="cpu",
                    raw_device_name="unknown",
                    soc_model="unknown",
                    chip_family="unknown",
                    architecture="unknown",
                    is_known_soc=False,
                ),
                sw_gpu,
            )
            == CapabilityFlags()
        )

        # CUDA H100
        soc, fam, arch, gen, known = _classify_cuda_device("NVIDIA H100 80GB HBM3", (9, 0))
        h100_dev = DeviceIdentity(
            device_kind="cuda",
            raw_device_name="NVIDIA H100 80GB HBM3",
            soc_model=soc,
            chip_family=fam,
            architecture=arch,
            generation=gen,
            is_known_soc=known,
            visible_device_count=8,
            total_memory_bytes=80 * GIB,
            compute_capability=(9, 0),
        )
        h100 = PlatformCapabilities(
            device=h100_dev,
            software=sw_gpu,
            capabilities=derive_capabilities(h100_dev, sw_gpu, cuda_graph_api_available=True),
        )
        assert h100.architecture == "sm90"
        assert h100.supports("bf16") is True
        assert h100.supports("fp8") is True
        assert h100.supports("nccl") is True
        assert h100.supports("cuda_graph_capture") is True
        assert h100.supports("native_gpu_ops") is True
        assert h100.supports("cube_gemm") is False
        assert h100.supports("hccl") is False
        assert h100.supports("native_npu_ops") is False

        # ROCm MI300X
        soc, fam, arch, gen, known = _classify_rocm_device(
            "AMD Instinct MI300X", "gfx942:sramecc+:xnack-"
        )
        mi300x_dev = DeviceIdentity(
            device_kind="rocm",
            raw_device_name="AMD Instinct MI300X",
            soc_model=soc,
            chip_family=fam,
            architecture=arch,
            generation=gen,
            is_known_soc=known,
            visible_device_count=8,
            total_memory_bytes=192 * GIB,
        )
        mi300x = PlatformCapabilities(
            device=mi300x_dev,
            software=sw_gpu,
            capabilities=derive_capabilities(mi300x_dev, sw_gpu, cuda_graph_api_available=True),
        )
        assert mi300x.architecture == "gfx942"
        assert mi300x.chip_family == "amd_cdna3"
        assert mi300x.supports("bf16") is True
        assert mi300x.supports("fp8") is True
        assert mi300x.supports("cube_gemm") is False

        # MUSA unknown/placeholder fails closed with bf16=False.
        m_soc, m_fam, m_arch, m_gen, m_known = _classify_musa_device("unknown", "musa")
        assert m_known is False
        assert m_soc == "unknown"
        musa_unknown_dev = DeviceIdentity(
            device_kind="musa",
            raw_device_name="unknown",
            soc_model=m_soc,
            chip_family=m_fam,
            architecture=m_arch,
            generation=m_gen,
            is_known_soc=m_known,
            visible_device_count=1,
        )
        assert derive_capabilities(musa_unknown_dev, sw_gpu) == CapabilityFlags()

        # Direct derive_capabilities checks for 910A (no bf16) and 310P (no multi_node/bf16).
        sw = SoftwareStackInfo(
            python_version="3.11.9",
            torch_version="2.5.1",
            cann_version="8.0.RC3",
            hccl_available=True,
            native_c_npu_available=True,
        )
        dev_910a = DeviceIdentity(
            device_kind="npu",
            raw_device_name="Ascend910ProB",
            soc_model="ascend910prob",
            chip_family="ascend_910a",
            architecture="dav_c100",
            generation="a1",
            is_known_soc=True,
            visible_device_count=8,
            total_memory_bytes=32 * GIB,
        )
        flags_910a = derive_capabilities(dev_910a, sw, acl_graph_api_available=True)
        assert flags_910a.fp16 is True
        assert flags_910a.bf16 is False
        assert flags_910a.cube_gemm is True
        assert flags_910a.multi_node is True

        dev_310p = DeviceIdentity(
            device_kind="npu",
            raw_device_name="Ascend310P3",
            soc_model="ascend310p3",
            chip_family="ascend_310p",
            architecture="dav_m200",
            generation="310p",
            is_known_soc=True,
            visible_device_count=1,
            total_memory_bytes=24 * GIB,
        )
        flags_310p = derive_capabilities(dev_310p, sw, acl_graph_api_available=True)
        assert flags_310p.fp16 is True
        assert flags_310p.bf16 is False
        assert flags_310p.multi_node is False

        with pytest.raises(ValueError, match="unsupported device_kind"):
            DeviceIdentity(
                device_kind="quantum",
                raw_device_name="QPU",
                soc_model="qpu",
                chip_family="qpu",
                architecture="qpu",
            )

        assert platforms_pkg.device_ctx is device_ctx
        assert isinstance(device_ctx, DeviceContext)
        assert constants.DeviceType is DeviceType


class TestCodexReviewRegressions:
    """Explicit regression coverage for every Part 1 P1 and P2 review counterexample."""

    @pytest.mark.parametrize(
        ("raw_name", "soc_version"),
        [
            ("Ascend310P3", "dav_c310"),
            ("310P3", "dav_c310"),
            ("Ascend910B2C", "dav_c310"),
            ("Ascend910C", "dav_c310"),
            ("Ascend910B2C", "Ascend910_9382"),
            ("Ascend910B2C", "Ascend910B3"),
            ("Ascend910_9599", "dav_c220"),
        ],
    )
    def test_p1_2b_conflicting_chip_and_architecture_fail_closed(
        self,
        raw_name: str,
        soc_version: str,
    ):
        profile = classify_ascend_soc(raw_name, soc_version)
        assert profile.is_known_soc is False
        assert profile.soc_model == "unknown"
        assert profile.chip_family == "unknown"
        assert profile.architecture == "unknown"

        caps = _make_ascend_caps(
            raw_device_name=raw_name,
            soc_version=soc_version,
            cann_version="8.2.RC1",
        )
        assert caps.supports("fp8") is False
        assert caps.supports("bf16") is False
        assert caps.supports("cube_gemm") is False
        assert caps.capabilities == CapabilityFlags()

    @pytest.mark.parametrize(
        "malformed_name",
        [
            "Ascend910_9599invalid",
            "Ascend910_9382invalid",
            "Ascend910B2Cinvalid",
            "Ascend910Cinvalid",
            "310P3invalid",
            "dav_c310_invalid",
            "prefix_Ascend910B2C",
            "Atlas 900 A3 invalid",
        ],
    )
    def test_p1_3_malformed_chip_names_classified_unknown_and_fail_closed(
        self,
        malformed_name: str,
    ):
        profile = classify_ascend_soc(malformed_name)
        assert profile.is_known_soc is False
        assert profile.soc_model == "unknown"
        assert profile.chip_family == "unknown"
        assert profile.architecture == "unknown"

        caps = _make_ascend_caps(
            raw_device_name=malformed_name,
            cann_version="8.3.RC1",
        )
        assert caps.supports("fp8") is False
        assert caps.supports("bf16") is False
        assert caps.capabilities == CapabilityFlags()

    def test_p2_5_exact_byte_memory_threshold_rejects_one_byte_below_64_gib(self):
        caps_minus_one = _make_ascend_caps(
            raw_device_name="Ascend910B2C",
            total_memory_bytes=64 * GIB - 1,
        )
        caps_exact = _make_ascend_caps(
            raw_device_name="Ascend910B2C",
            total_memory_bytes=64 * GIB,
        )

        req_64g = CapabilityRequirements(min_memory_gb=64.0)
        res_minus_one = check_capabilities(caps_minus_one, req_64g)
        res_exact = check_capabilities(caps_exact, req_64g)

        assert res_minus_one.supported is False
        assert res_minus_one.missing_capabilities == ("min_memory_gb",)
        assert str(64 * GIB - 1) in res_minus_one.reasons[0]
        assert res_exact.supported is True

    def test_p2_7_constants_submodule_is_not_shadowed_by_package_init(self):
        import rl_engine.platforms
        import rl_engine.platforms.constants as constants_mod

        assert isinstance(constants_mod, ModuleType)
        assert hasattr(constants_mod, "Constants")
        assert constants_mod.Constants is Constants
        assert hasattr(constants_mod, "constants")
        assert constants_mod.constants is constants
        assert isinstance(rl_engine.platforms.constants, ModuleType)
        assert rl_engine.platforms.constants is constants_mod

        # Verify both import orders in clean subprocesses without eager device probing.
        for snippet in (
            (
                "import sys, rl_engine.platforms, rl_engine.platforms.constants as m; "
                "assert m.Constants and 'rl_engine.platforms.device' not in sys.modules"
            ),
            (
                "import sys, rl_engine.platforms.constants as m, rl_engine.platforms as p; "
                "assert m.Constants and 'rl_engine.platforms.device' not in sys.modules; "
                "assert p.DeviceContext is not None and p.device_ctx is not None; "
                "assert 'rl_engine.platforms.device' in sys.modules"
            ),
            (
                "import sys, rl_engine.platforms.capabilities; "
                "assert 'rl_engine.platforms.device' not in sys.modules"
            ),
        ):
            completed = subprocess.run(
                [sys.executable, "-c", snippet],
                check=False,
                capture_output=True,
                text=True,
            )
            assert completed.returncode == 0, completed.stderr


class TestCodexSecondReviewRegressions:
    """Explicit regression coverage for Part 1 second-review counterexamples."""

    def test_p1_1_integer_soc_version_codes_resolve_and_validate_consistency(self, monkeypatch):
        # Direct classification of verified Ascend/pytorch@19c2f8c5 integer codes
        p_910b2c = classify_ascend_soc("Ascend910B2C", 222)
        assert p_910b2c.is_known_soc is True
        assert p_910b2c.soc_model == "ascend910b2c"
        assert p_910b2c.chip_family == "ascend_910b"
        assert p_910b2c.architecture == "dav_c220"

        p_9382 = classify_ascend_soc("Ascend910_9382", 253)
        assert p_9382.is_known_soc is True
        assert p_9382.soc_model == "ascend910_9382"
        assert p_9382.chip_family == "ascend_910c"
        assert p_9382.architecture == "dav_c220"

        # Conflicting or unknown integer codes MUST fail closed.
        for bad_raw, bad_soc in (
            ("Ascend910B2C", 253),
            ("Ascend310P3", 260),
            ("Ascend910B2C", -1),
            ("Ascend910B2C", 999),
            (None, -1),
            (None, 999),
        ):
            bad_prof = classify_ascend_soc(bad_raw, bad_soc)
            assert bad_prof.is_known_soc is False
            assert bad_prof.soc_model == "unknown"

        # Runtime SocVersion IntEnum on torch_npu takes priority over static fallback table
        # (222 is statically Ascend910B2C, overridden at runtime to Ascend910B3).
        class RuntimeSocVersion(IntEnum):
            Ascend910B3 = 222

        fake_torch_npu = ModuleType("torch_npu")
        fake_npu_sub = ModuleType("torch_npu.npu")
        fake_npu_sub.SocVersion = RuntimeSocVersion  # type: ignore[attr-defined]
        fake_torch_npu.npu = fake_npu_sub  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

        assert normalize_ascend_soc_version(222) == "Ascend910B3"
        assert classify_ascend_soc("Ascend910B3", 222).soc_model == "ascend910b3"
        assert classify_ascend_soc("Ascend910B2C", 222).is_known_soc is False

    def test_p2_5_version_parser_rejects_trailing_garbage_and_disables_fp8(self):
        for malformed in ("8.2garbage", "8.2.garbage", "8.2 extra", "8.2.rc", "abc8.2"):
            assert parse_version_tuple(malformed) is None
            assert version_at_least(malformed, "8.2") is False

        for valid, expected in (
            ("8.2", (8, 2)),
            ("8.2.0", (8, 2, 0)),
            ("8.2.RC1", (8, 2)),
            ("8.1.RC1.alpha001", (8, 1)),
            ("9.3.0.P257", (9, 3, 0)),
            ("8.2.T10", (8, 2)),
            ("24.1.rc2", (24, 1)),
            ("2.5.1+cu124", (2, 5, 1)),
            ("2.5.1.post1", (2, 5, 1)),
        ):
            assert parse_version_tuple(valid) == expected

        caps_garbage = _make_ascend_caps(
            raw_device_name="dav_c310",
            cann_version="8.2garbage",
            acl_graph_api=True,
        )
        assert caps_garbage.supports("fp8") is False
        assert caps_garbage.supports("acl_graph_capture") is False

        caps_valid = _make_ascend_caps(
            raw_device_name="dav_c310",
            cann_version="9.3.0.P257",
            acl_graph_api=True,
        )
        assert caps_valid.supports("fp8") is True
        assert caps_valid.supports("acl_graph_capture") is True

    def test_ocr_finding1_and_5_requirements_validation_and_single_str(self):
        with pytest.raises(ValueError, match="contradictory"):
            CapabilityRequirements(required_capabilities=("fp8",), capability_flags={"fp8": False})
        with pytest.raises(ValueError, match="contradictory"):
            CapabilityRequirements(capability_flags={"fp8": True, " fp8 ": False})

        reqs = CapabilityRequirements(required_capabilities=("fp8",))
        object.__setattr__(reqs, "capability_flags", {"fp8": False})
        caps = _make_ascend_caps(raw_device_name="Ascend910B2C")
        assert check_capabilities(caps, reqs).supported is False
        assert check_capabilities(caps, reqs).missing_capabilities == ("fp8",)

        assert check_capabilities(caps, "bf16").supported is True
        assert caps.check("bf16").supported is True
        assert caps.check("fp8").missing_capabilities == ("fp8",)

    def test_ocr_finding3_and_4_rocm_and_musa_fail_closed(self):
        sw = SoftwareStackInfo(python_version="3.11.9", torch_version="2.5.1")
        unknown = ("unknown", "unknown", "unknown", "unknown", False)
        for bad_arch in ("gfx95junk", "gfx942junk", "gfx942:bad+", "gfx942:", "gfx"):
            res = _classify_rocm_device("AMD GPU", bad_arch)
            assert res == unknown
            assert (
                derive_capabilities(DeviceIdentity("rocm", "AMD GPU", *res), sw)
                == CapabilityFlags()
            )
        assert _classify_rocm_device("MI350X", "gfx950:sramecc+:xnack-")[1:] == (
            "amd_cdna4",
            "gfx950",
            "cdna4",
            True,
        )

        for raw, hint in (
            ("unverified_future_gpu", None),
            ("unverified_future_gpu", "musa"),
            ("unverified_future_gpu", "mp_22"),
            ("MTT S4000", "mp_31"),
        ):
            res = _classify_musa_device(raw, hint)
            assert res == unknown
            assert derive_capabilities(DeviceIdentity("musa", raw, *res), sw) == CapabilityFlags()
        assert _classify_musa_device("Moore Threads MTT S4000", "mp_22") == (
            "mtt_s4000",
            "musa_gpu",
            "mp_22",
            "mp_22",
            True,
        )
        assert _classify_musa_device(None, "mp_31") == ("mp_31", "musa_gpu", "mp_31", "mp_31", True)
