# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GLM loop LoRA sync, including a rollout that acknowledges v1 but keeps a v0 shard."""

from typing import NamedTuple

import pytest
import torch

from rl_engine.models.glm_loop.adapter_sync_audit import AdapterSyncAudit


class Slot(NamedTuple):
    layer: int
    visit: int


def layout(prelude=1, core=2, coda=1):
    layers = range(prelude + core + coda)
    slots = [Slot(i, 0) for i in layers]
    end = prelude + core
    slots[end:end] = [Slot(i, 1) for i in range(prelude, end)]
    targets = {i: ("q_a_proj", "o_proj") if i else ("o_proj",) for i in layers}
    return slots, targets


SLOTS, TARGETS = layout()
AUDIT = AdapterSyncAudit(SLOTS, TARGETS, core_layers=range(1, 3))


def bindings(slots=SLOTS, targets=TARGETS, *, rank=0, device="cpu", actor=False):
    layers = {}
    for layer, names in targets.items():
        layers[layer] = {}
        for index, name in enumerate(names):
            value = 10 * layer + index + 100 * rank
            a = torch.full((2, 3), value, dtype=torch.bfloat16, device=device)
            b = torch.full_like(a.T, -value - 1)
            layers[layer][name] = (
                (torch.nn.Parameter(a), torch.nn.Parameter(b)) if actor else (a, b)
            )
    return [dict(layers[s.layer]) for s in slots]


def refresh(device="cpu", stale=False):
    phases = dict(actor_before=[], rollout_before=[], actor_after=[], rollout_after=[])
    for rank in (0, 1):
        actor = bindings(rank=rank, device=device, actor=True)
        rollout = bindings(rank=rank, device=device)

        def read(side, adapters, version, *, cache=None, rank=rank):
            return AUDIT.capture(
                adapters, side=side, rank=rank, policy_version=version, cached_tokens=cache
            )

        phases["actor_before"].append(read("actor", actor, 4))
        phases["rollout_before"].append(read("rollout", rollout, 4))
        # Mutate live storage after capture. Only rank 1's B projection changes.
        if rank == 1:
            a, b = actor[1]["q_a_proj"]
            initial = b.detach().float() @ a.float()
            loss = sum(
                (right.float() @ left.float())[1, 0]
                for left, right in (actor[1]["q_a_proj"], actor[3]["q_a_proj"])
            )
            (grad,) = torch.autograd.grad(loss, b)
            assert torch.isfinite(grad).all() and grad.count_nonzero()
            with torch.no_grad():
                b.add_(grad, alpha=-0.025)
                assert not torch.equal(initial, b.float() @ a.float())
                if not stale:
                    rollout[1]["q_a_proj"][1].copy_(b)
        phases["actor_after"].append(read("actor", actor, 5))
        phases["rollout_after"].append(read("rollout", rollout, 5, cache=[0] * len(SLOTS)))
    phases["rollout_after"].reverse()  # arrivals are not ordered by destination rank
    return phases


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_rank_local_update_and_stale_shard(device):
    AUDIT.verify(world_size=2, **refresh(device))
    with pytest.raises(
        ValueError, match=r"after, rank 1: stale shard for layers\.1\.q_a_proj\.lora_B"
    ):
        AUDIT.verify(world_size=2, **refresh(device, stale=True))


@pytest.mark.parametrize("dims", [(7, 4, 4), (26, 28, 24)])
def test_one_pair_per_physical_target(dims):
    slots, targets = layout(*dims)
    audit = AdapterSyncAudit(slots, targets)
    adapters = bindings(slots, targets)
    first = dims[0]
    second = first + dims[1]
    a, b = adapters[first]["o_proj"]
    adapters[second]["o_proj"] = (a.view_as(a), b)
    shard = audit.capture(adapters, side="rollout", rank=0, policy_version=0)
    assert len(shard.weights) == 2 * sum(map(len, targets.values()))
    adapters[second]["o_proj"] = (a, b.clone())
    with pytest.raises(ValueError, match=f"slot {second}, layer {first}: o_proj not shared"):
        audit.capture(adapters, side="rollout", rank=0, policy_version=0)


def test_post_sync_occupancy_in_second_bank():
    phases = refresh()
    rank1 = phases["rollout_after"][0]
    phases["rollout_after"][0] = rank1._replace(cached_tokens=(0, 0, 0, 1, 0, 0))
    with pytest.raises(ValueError, match="rank 1, slot 3: expected empty KV"):
        AUDIT.verify(world_size=2, **phases)


@pytest.mark.parametrize(
    "phase,field,value,error",
    [
        ("rollout_before", "side", "actor", "wrong source"),
        ("actor_after", "layers", (0, 1, 2, 2, 1, 3), "wrong source or slot map"),
        ("actor_after", "rank", 2, "unexpected or duplicate rank 2"),
        ("actor_before", "rank", 1, "duplicate rank 1"),
        ("actor_after", "rank", True, "invalid rank"),
        ("actor_after", "policy_version", 4, "did not advance"),
        ("rollout_after", "policy_version", 4, "after, rank 1: expected policy version 5"),
        ("actor_before", "policy_version", False, "invalid policy version"),
        ("rollout_before", "weights", (), "incomplete adapter inventory"),
        ("rollout_after", "cached_tokens", None, "missing post-sync KV"),
        ("rollout_after", "cached_tokens", (), "missing post-sync KV"),
        ("rollout_after", "cached_tokens", (False,) * 6, "expected empty KV"),
    ],
)
def test_incomplete_or_stale_evidence(phase, field, value, error):
    phases = refresh()
    phases[phase][0] = phases[phase][0]._replace(**{field: value})
    with pytest.raises(ValueError, match=error):
        AUDIT.verify(world_size=2, **phases)


def test_missing_checksum_on_both_sides():
    phases = refresh()
    for phase in ("actor_before", "rollout_before"):
        shard = phases[phase][0]
        invalid = shard.weights[0]._replace(sha256="")
        phases[phase][0] = shard._replace(weights=(invalid, *shard.weights[1:]))
    with pytest.raises(ValueError, match="invalid checksum"):
        AUDIT.verify(world_size=2, **phases)


def test_cross_layer_alias():
    adapters = bindings(actor=True)
    adapters[2]["o_proj"] = adapters[4]["o_proj"] = adapters[1]["o_proj"]
    with pytest.raises(ValueError, match=r"layers\.2\.o_proj.* overlaps layers\.1\.o_proj"):
        AUDIT.capture(adapters, side="actor", rank=1, policy_version=4)


def test_missing_rank():
    phases = refresh()
    phases["rollout_after"].pop(0)
    with pytest.raises(ValueError, match=r"rollout after: missing ranks \[1\]"):
        AUDIT.verify(world_size=2, **phases)


def test_version_only_refresh():
    phases = refresh(stale=True)
    phases["actor_after"][1] = phases["actor_before"][1]._replace(policy_version=5)
    with pytest.raises(ValueError, match="without an effective adapter weight change"):
        AUDIT.verify(world_size=2, **phases)


def test_bad_initial_rollout():
    phases = refresh()
    phases["rollout_before"][1] = phases["rollout_before"][0]._replace(rank=1)
    with pytest.raises(ValueError, match="before, rank 1: adapter mismatch"):
        AUDIT.verify(world_size=2, **phases)


def test_matching_but_changed_shard_layout():
    phases = refresh()
    for phase, index in (("actor_after", 1), ("rollout_after", 0)):
        rank1 = phases[phase][index]
        first = rank1.weights[0]._replace(dtype="torch.float16")
        phases[phase][index] = rank1._replace(weights=(first, *rank1.weights[1:]))
    with pytest.raises(ValueError, match="rank 1: adapter layout changed"):
        AUDIT.verify(world_size=2, **phases)


def test_same_bytes_different_layout():
    phases = refresh()
    rank1 = phases["rollout_after"][0]
    first = rank1.weights[0]
    second = rank1.weights[1]
    changed = (
        first._replace(shape=first.shape[::-1]),
        second._replace(shape=second.shape[::-1]),
        *rank1.weights[2:],
    )
    phases["rollout_after"][0] = rank1._replace(weights=changed)
    with pytest.raises(ValueError, match="after, rank 1: adapter mismatch"):
        AUDIT.verify(world_size=2, **phases)


def test_packed_views_hash_only_the_selected_matrix():
    adapters = bindings(actor=True)
    packed = torch.arange(18, dtype=torch.float32).view(3, 2, 3)
    a, b = packed[1], packed[2].T
    adapters[0]["o_proj"] = (a, b)
    before = AUDIT.capture(adapters, side="actor", rank=0, policy_version=0)
    packed[0].zero_()
    adapters[0]["o_proj"] = (a.clone(), b.contiguous())
    assert AUDIT.capture(adapters, side="actor", rank=0, policy_version=0) == before


def test_bad_bindings():
    adapters = bindings()
    adapters[1]["o_proj"][0][0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite layers.1.o_proj.lora_A"):
        AUDIT.capture(adapters, side="actor", rank=0, policy_version=0)
    del adapters[1]["o_proj"]
    with pytest.raises(ValueError, match="slot 1, layer 1: adapter target mismatch"):
        AUDIT.capture(adapters, side="actor", rank=0, policy_version=0)


def test_missing_or_duplicate_visit():
    with pytest.raises(ValueError, match="expected 6 execution slots"):
        AdapterSyncAudit(SLOTS[:3], TARGETS, core_layers=range(1, 3))
    with pytest.raises(ValueError, match="invalid layer or visit at slot 4"):
        AdapterSyncAudit([*SLOTS[:4], SLOTS[3], SLOTS[5]], TARGETS, core_layers=range(1, 3))


def test_separate_actor_parameters_on_same_storage():
    adapters = bindings(actor=True)
    a, b = adapters[1]["o_proj"]
    left = torch.nn.Parameter(b)
    right = torch.nn.Parameter(left.detach())
    assert left.is_set_to(right) and left is not right
    adapters[1]["o_proj"] = a, left
    adapters[3]["o_proj"] = a, right
    with pytest.raises(ValueError, match="slot 3, layer 1: o_proj"):
        AUDIT.capture(adapters, side="actor", rank=0, policy_version=0)


@pytest.mark.parametrize("offset", [1, 3, 5])
def test_partial_cross_layer_overlap(offset):
    adapters = bindings()
    packed = torch.arange(12, dtype=torch.bfloat16)
    for slot, start in ((1, 0), (3, 0), (2, offset), (4, offset)):
        adapters[slot]["o_proj"] = packed[start : start + 6].view(2, 3), adapters[slot]["o_proj"][1]
    with pytest.raises(ValueError, match="overlap"):
        AUDIT.capture(adapters, side="rollout", rank=0, policy_version=0)


@pytest.mark.parametrize("dims", [(7, 4, 4), (26, 28, 24)])
def test_truncated_second_visit(dims):
    slots, targets = layout(*dims)
    count = len(slots)
    del slots[sum(dims[:2])]
    with pytest.raises(ValueError, match=f"expected {count} execution slots, got {count - 1}"):
        AdapterSyncAudit(slots, targets)


def test_rescaled_factors_leave_effective_weight_unchanged():
    actor, rollout = bindings(actor=True), bindings()

    def read(side, table, version):
        return [
            AUDIT.capture(
                table, side=side, rank=0, policy_version=version, cached_tokens=[0] * len(SLOTS)
            )
        ]

    old_actor, old_rollout = read("actor", actor, 0), read("rollout", rollout, 0)
    with torch.no_grad():
        for table in (actor, rollout):
            a, b = table[1]["q_a_proj"]
            before = b.float() @ a.float()
            a.mul_(2)
            b.mul_(0.5)
            assert torch.equal(before, b.float() @ a.float())
    with pytest.raises(ValueError, match="effective"):
        AUDIT.verify(
            world_size=1,
            actor_before=old_actor,
            rollout_before=old_rollout,
            actor_after=read("actor", actor, 1),
            rollout_after=read("rollout", rollout, 1),
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("dtype", None),
        ("dtype", "torch.int8"),
        ("shape", ()),
        ("shape", (True, 3)),
        ("shape", (0, 3)),
        ("shape", (3, 2)),  # A no longer matches the rank of B
        ("shape", (2.0, 3)),
    ],
)
def test_invalid_metadata_even_if_all_snapshots_agree(field, value):
    phases = refresh()
    for shards in phases.values():
        for i, shard in enumerate(shards):
            first = shard.weights[0]._replace(**{field: value})
            shards[i] = shard._replace(weights=(first, *shard.weights[1:]))
    with pytest.raises(ValueError, match="invalid adapter metadata"):
        AUDIT.verify(world_size=2, **phases)


def test_disjoint_interleaved_targets_and_offset_overlap():
    adapters = bindings()
    packed = torch.arange(14, dtype=torch.bfloat16)
    for slot in (1, 2, 3, 4):
        view = packed[(slot - 1) % 2 : 12 : 2].view(2, 3)
        adapters[slot]["o_proj"] = view, adapters[slot]["o_proj"][1]
    AUDIT.capture(adapters, side="rollout", rank=0, policy_version=1)
    for slot in (2, 4):
        adapters[slot]["o_proj"] = packed[2::2].view(2, 3), adapters[slot]["o_proj"][1]
    with pytest.raises(ValueError, match="overlaps"):
        AUDIT.capture(adapters, side="rollout", rank=0, policy_version=1)


def test_missing_effective_checksum():
    phases = refresh()
    phases["actor_after"][1] = phases["actor_after"][1]._replace(effective_sha256=None)
    with pytest.raises(ValueError, match="rank 1: invalid effective adapter checksum"):
        AUDIT.verify(world_size=2, **phases)


def test_detached_actor_does_not_establish_parameter_identity():
    adapters = bindings()
    with pytest.raises(ValueError, match="slot 3, layer 1: o_proj"):
        AUDIT.capture(adapters, side="actor", rank=0, policy_version=0)
