# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn.cache_boundary import GDNCacheBoundary


def make_boundary(layout="SD", dtype=torch.float32):
    contract = GDNContract(1, 2, 3, 2, scale=3**-0.5)
    recurrent = torch.arange(48).reshape(4, 2, 2, 3).to(dtype)
    logical = torch.arange(120).reshape(4, 10, 3).to(torch.bfloat16)
    physical = logical.transpose(1, 2).contiguous() if layout == "SD" else logical.clone()
    return GDNCacheBoundary(recurrent, physical, contract=contract, conv_layout=layout), logical


def assert_bytes(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_physical_roundtrip_preserves_bytes_and_unrelated_slots(layout, dtype):
    boundary, logical = make_boundary(layout, dtype)
    before_r = boundary.recurrent.clone()
    before_c = boundary.convolution.clone()
    # Repeated padding is legal; strided indices and nonmonotonic real slots matter.
    indices = torch.tensor([3, 99, 0, 99, 1, 99, 0, 99], dtype=torch.int32)[::2]
    rows, recurrent, convolution = boundary.read(indices)
    assert rows.tolist() == [0, 2]
    assert recurrent.is_contiguous() and convolution.is_contiguous()
    assert_bytes(recurrent, before_r[[3, 1]])
    assert_bytes(convolution, logical[[3, 1]])
    # Independent read snapshots must not alias caller-owned banks.
    recurrent.fill_(-0.0)
    convolution.fill_(-0.0)
    recurrent[0, 0, 0, 0] = float("nan")
    convolution[1, 0, 0] = float("nan")
    assert_bytes(boundary.recurrent, before_r)
    assert_bytes(boundary.convolution, before_c)
    boundary.write(indices, recurrent, convolution)
    _, after_r, after_c = boundary.read(indices)
    assert_bytes(after_r, recurrent)
    assert_bytes(after_c, convolution)
    assert_bytes(boundary.recurrent[[0, 2]], before_r[[0, 2]])
    assert_bytes(boundary.convolution[[0, 2]], before_c[[0, 2]])


@pytest.mark.parametrize("indices", [[], [0, 0]])
def test_empty_or_all_dummy_batch_does_not_modify_banks(indices):
    boundary, _ = make_boundary()
    before = (boundary.recurrent.clone(), boundary.convolution.clone())
    indices = torch.tensor(indices, dtype=torch.int64)
    rows, recurrent, convolution = boundary.read(indices)
    assert rows.numel() == 0
    boundary.write(indices, recurrent, convolution)
    assert_bytes(boundary.recurrent, before[0])
    assert_bytes(boundary.convolution, before[1])


@pytest.mark.parametrize("indices", [[-1], [4], [1, 1]])
def test_bad_slots_rejected_without_modification(indices):
    boundary, _ = make_boundary()
    before = boundary.recurrent.clone(), boundary.convolution.clone()
    with pytest.raises(ValueError):
        boundary.write(torch.tensor(indices), torch.empty(0), torch.empty(0))
    assert_bytes(boundary.recurrent, before[0])
    assert_bytes(boundary.convolution, before[1])


def test_bad_second_state_cannot_partially_commit_first_state():
    boundary, _ = make_boundary()
    indices = torch.tensor([1])
    _, recurrent, convolution = boundary.read(indices)
    before = boundary.recurrent.clone(), boundary.convolution.clone()
    with pytest.raises(ValueError, match="dtype"):
        boundary.write(indices, recurrent + 1, convolution.float())
    assert_bytes(boundary.recurrent, before[0])
    assert_bytes(boundary.convolution, before[1])


def test_aliased_sources_are_snapshotted_before_slot_permutation():
    boundary, _ = make_boundary("DS")
    before = boundary.recurrent.clone(), boundary.convolution.clone()
    boundary.write(torch.tensor([2, 1]), boundary.recurrent[1:3], boundary.convolution[1:3])
    assert_bytes(boundary.recurrent[[2, 1]], before[0][1:3])
    assert_bytes(boundary.convolution[[2, 1]], before[1][1:3])


@pytest.mark.parametrize("bad", ["strides", "speculation", "axes", "layout"])
def test_unsupported_physical_contract_rejected(bad):
    boundary, _ = make_boundary()
    recurrent, conv = boundary.recurrent, boundary.convolution
    layout = "SD"
    if bad == "strides":
        conv = torch.empty(4, 3, 20, dtype=conv.dtype)[:, :, ::2]
    elif bad == "speculation":
        conv = torch.empty(4, 4, 10, dtype=conv.dtype)
    elif bad == "axes":
        recurrent = recurrent.transpose(-1, -2).contiguous()
    else:
        layout = "unknown"
    with pytest.raises(ValueError):
        GDNCacheBoundary(
            recurrent,
            conv,
            contract=GDNContract(1, 2, 3, 2, scale=3**-0.5),
            conv_layout=layout,
        )


def test_reject_shared_bank_storage():
    storage = torch.ones(120)
    with pytest.raises(ValueError, match="separate storage"):
        GDNCacheBoundary(
            storage[:48].view(4, 2, 2, 3),
            storage.view(4, 3, 10),
            contract=GDNContract(1, 2, 3, 2, scale=3**-0.5),
            conv_layout="SD",
        )


@pytest.mark.parametrize("inference", [False, True])
def test_invalid_second_copy_preserves_both_banks(inference):
    with torch.inference_mode(inference):
        boundary, _ = make_boundary()
    slots = torch.tensor([1])
    _, r, c = boundary.read(slots)
    if inference:
        with pytest.raises(RuntimeError, match="inference_mode"):
            boundary.write(slots, r + 1, c + 1)
    else:
        with pytest.raises(ValueError, match="strided"):
            boundary.write(slots, r + 1, c.to_sparse())
    _, after_r, after_c = boundary.read(slots)
    assert_bytes(after_r, r)
    assert_bytes(after_c, c)
