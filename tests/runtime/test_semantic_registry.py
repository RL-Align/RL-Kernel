# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from contextlib import ContextDecorator

import pytest

from rl_engine.runtime import semantic_registry as registry

HELPER = registry.__name__


class LocalOp:
    def __call__(self):
        pass


@pytest.mark.parametrize("declaration", [None, (), []], ids=["absent", "tuple", "list"])
def test_same_module_fingerprint_payload_is_unchanged(declaration):
    op = LocalOp()
    if declaration is not None:
        op._implementation_source_modules = declaration
    expected = registry._fingerprint(
        {
            "factory": registry._implementation_identity(LocalOp),
            "concrete_type": registry._implementation_identity(LocalOp),
            "runtime_entrypoints": {"__call__": registry._callable_identity(op.__call__)},
        }
    )
    assert registry.operator_implementation_fingerprint(LocalOp, op) == expected


def test_fingerprint_includes_inherited_entrypoint_module():
    class InheritedOp(ContextDecorator):
        pass

    op = InheritedOp()
    module = ContextDecorator.__module__
    expected = registry._fingerprint(
        {
            "factory": registry._implementation_identity(InheritedOp),
            "concrete_type": registry._implementation_identity(InheritedOp),
            "runtime_entrypoints": {"__call__": registry._callable_identity(op.__call__)},
            "entrypoint_modules": {module: registry._module_identity(module)},
        }
    )
    assert registry.operator_implementation_fingerprint(InheritedOp, op) == expected


@pytest.mark.parametrize("declaration", [HELPER, [HELPER]], ids=["string", "list"])
def test_source_module_declaration_matches_tuple(declaration):
    op = LocalOp()
    op._implementation_source_modules = (HELPER,)
    expected = registry.operator_implementation_fingerprint(LocalOp, op)
    del op._implementation_source_modules
    assert registry.operator_implementation_fingerprint(LocalOp, op) != expected
    op._implementation_source_modules = declaration
    assert registry.operator_implementation_fingerprint(LocalOp, op) == expected


@pytest.mark.parametrize(
    "declaration",
    [None, 42, b"", bytearray(), {HELPER: 1}, {HELPER}, (HELPER, 1), "", ".helper"],
)
def test_fingerprint_rejects_invalid_source_module_declaration(declaration):
    op = LocalOp()
    op._implementation_source_modules = declaration
    with pytest.raises(TypeError, match="_implementation_source_modules"):
        registry.operator_implementation_fingerprint(LocalOp, op)


@pytest.mark.parametrize("own_module", [False, True], ids=["helper", "factory-module"])
def test_fingerprint_rejects_unimportable_source_module(monkeypatch, own_module):
    op = LocalOp()
    missing_module = "rl_engine.runtime._missing_source_module"
    if own_module:
        monkeypatch.setattr(LocalOp, "__module__", missing_module)
        registry.operator_implementation_fingerprint(LocalOp, op)
    op._implementation_source_modules = (HELPER, missing_module)

    with pytest.raises(ValueError, match="_implementation_source_modules") as exc:
        registry.operator_implementation_fingerprint(LocalOp, op)

    assert missing_module in str(exc.value)
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
