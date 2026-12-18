# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""How one run decides which reduction tree both of its sides use.

The subject is a function over declared configuration, so these tests need no
AReaL, no Megatron and no GPU.  What they pin is the refusal: a strict run whose
two sides cannot reduce in the same order must stop before it starts, because
the failure it prevents is silent.
"""

from __future__ import annotations

import pytest

from rl_engine.integrations.orchestrators.areal import topology
from rl_engine.integrations.orchestrators.areal.topology import Topology


def test_every_declared_dimension_is_read() -> None:
    parsed = topology.parse_backend("megatron:d4p2t8c2", role="actor")

    assert (parsed.dp, parsed.pp, parsed.tp, parsed.cp) == (4, 2, 8, 2)
    assert parsed.source == "megatron:d4p2t8c2"


def test_a_named_backend_and_a_bare_dimension_string_are_both_accepted() -> None:
    assert topology.parse_backend("vllm[rollout]:d1p1t2", role="rollout").tp == 2
    assert topology.parse_backend("t2", role="rollout").tp == 2


@pytest.mark.parametrize(
    "value",
    [
        "megatron:d4p1t1|vllm:d4p1t1",
        "megatron:d4p1t1+vllm:d2p1t1",
        "megatron:attn:t4|ffn:e8",
    ],
)
def test_a_placed_expression_is_refused(value: str) -> None:
    with pytest.raises(topology.ParallelismError, match="task 23"):
        topology.parse_backend(value, role="actor")


@pytest.mark.parametrize("value", ["t0", "d4x1", "t04", ""])
def test_a_string_that_names_no_plain_topology_is_refused(value: str) -> None:
    with pytest.raises(topology.ParallelismError):
        topology.parse_backend(value, role="rollout")


def test_a_repeated_dimension_is_refused() -> None:
    with pytest.raises(topology.ParallelismError, match="repeats dimension"):
        topology.parse_backend("t4t2", role="actor")


def test_an_unresolved_reference_is_refused() -> None:
    with pytest.raises(topology.ParallelismError, match="did not resolve"):
        topology.parse_backend("${actor.backend}", role="ref")


def test_a_reference_resolves_against_the_document() -> None:
    document = {"actor": {"backend": "megatron:d4p1t1"}}

    assert topology.resolve_reference(document, "${actor.backend}") == "megatron:d4p1t1"


def test_a_dangling_reference_is_refused() -> None:
    with pytest.raises(topology.ParallelismError, match="does not resolve"):
        topology.resolve_reference({"ref": {}}, "${actor.backend}")


def test_a_reference_follows_references_to_its_value() -> None:
    document = {
        "actor": {"backend": "megatron:d4p1t1"},
        "ref": {"backend": "${actor.backend}"},
        "critic": {"backend": "${ref.backend}"},
    }

    assert topology.resolve_reference(document, "${critic.backend}") == "megatron:d4p1t1"
    assert topology.resolve_reference(document, " ${actor.backend} ") == "megatron:d4p1t1"


def test_a_dangling_link_in_the_chain_is_named() -> None:
    document = {"ref": {"backend": "${actor.backend}"}}

    with pytest.raises(
        topology.ParallelismError,
        match=r"\$\{ref\.backend\} -> \$\{actor\.backend\} does not resolve",
    ):
        topology.resolve_reference(document, "${ref.backend}")


@pytest.mark.parametrize(
    "document, value",
    [
        ({"actor": {"backend": "${actor.backend}"}}, "${actor.backend}"),
        (
            {"actor": {"backend": "${ref.backend}"}, "ref": {"backend": "${actor.backend}"}},
            "${actor.backend}",
        ),
    ],
)
def test_a_circular_reference_is_refused(document: dict, value: str) -> None:
    with pytest.raises(topology.ParallelismError, match="is circular"):
        topology.resolve_reference(document, value)


def test_a_reference_through_a_leaf_is_refused() -> None:
    with pytest.raises(topology.ParallelismError, match="does not resolve"):
        topology.resolve_reference({"actor": {"backend": "megatron:d4p1t1"}}, "${actor.backend.tp}")


@pytest.mark.parametrize("value", ["megatron:d4p1t1", " megatron:d4p1t1 ", "${actor", 4, None])
def test_a_value_that_is_not_a_reference_comes_back_unchanged(value) -> None:
    assert topology.resolve_reference({"actor": {}}, value) == value


def test_resolve_reference_is_exported() -> None:
    assert "resolve_reference" in topology.__all__


def test_training_topologies_reads_the_roles_that_declare_a_backend() -> None:
    document = {
        "actor": {"kl_ctl": 0.1, "backend": "megatron:d1p1t4"},
        "ref": {"backend": "${actor.backend}"},
    }

    parsed = topology.training_topologies(document, ("actor", "ref"))

    assert [topology.tp for topology in parsed] == [4, 4]


@pytest.mark.parametrize("ref", [None, {}, {"backend": "megatron:d2p1t1"}])
def test_omitted_kl_ctl_enables_only_a_configured_reference(ref) -> None:
    document = {"actor": {"backend": "megatron:d1p1t1"}}
    if ref is not None:
        document["ref"] = ref

    parsed = topology.training_topologies(document, ("actor", "ref"))

    assert [role.dp for role in parsed] == ([1, 2] if ref else [1])


def test_an_actor_without_a_backend_is_refused() -> None:
    with pytest.raises(topology.ParallelismError, match="actor.backend is missing"):
        topology.training_topologies({"actor": {"scheduling_spec": []}}, ("actor", "ref"))


def test_the_shared_value_is_used_when_both_sides_agree() -> None:
    assert topology.canonical_tp([Topology(tp=4)], Topology(tp=4)) == 4


def test_two_reduction_trees_are_refused_without_an_explicit_choice() -> None:
    with pytest.raises(topology.ParallelismError, match="training TP=4, rollout TP=2"):
        topology.canonical_tp([Topology(tp=4)], Topology(tp=2))


def test_an_explicit_canonical_tp_accepts_the_layout() -> None:
    assert topology.canonical_tp([Topology(tp=4)], Topology(tp=2), explicit=4) == 4


def test_an_explicit_canonical_tp_must_cover_both_sides() -> None:
    with pytest.raises(topology.ParallelismError, match="positive multiple of training TP=4"):
        topology.canonical_tp([Topology(tp=4)], Topology(tp=2), explicit=3)


def test_an_explicit_canonical_tp_must_form_a_binary_tree() -> None:
    with pytest.raises(topology.ParallelismError, match="power of two"):
        topology.canonical_tp([Topology(tp=4)], Topology(tp=2), explicit=12)


def test_the_training_roles_must_agree_with_each_other() -> None:
    with pytest.raises(topology.ParallelismError, match="training roles disagree on TP"):
        topology.canonical_tp([Topology(tp=4), Topology(tp=2)], Topology(tp=4))


def test_a_differing_context_parallel_is_refused() -> None:
    """No strict site reads a canonical CP, so this pair cannot be reconciled."""
    with pytest.raises(topology.ParallelismError, match="training CP=2, rollout CP=1"):
        topology.canonical_tp([Topology(tp=4, cp=2)], Topology(tp=4, cp=1))


def test_the_training_roles_must_agree_on_context_parallel_too() -> None:
    with pytest.raises(topology.ParallelismError, match="training roles disagree on CP"):
        topology.canonical_tp([Topology(tp=4, cp=2), Topology(tp=4, cp=1)], Topology(tp=4, cp=2))


def test_an_explicit_canonical_tp_does_not_reconcile_context_parallel() -> None:
    with pytest.raises(topology.ParallelismError, match="training CP=2"):
        topology.canonical_tp([Topology(tp=4, cp=2)], Topology(tp=4, cp=1), explicit=4)
