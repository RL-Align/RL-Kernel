# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare a live unsharded BF16 VJP with one trusted QW4-03 export."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.models.qwen4.spec import REVISIONS
from rl_engine.validation.models._qwen4_gradient_stream import logical_blocks
from rl_engine.validation.models.qwen4_ws1_backward_chain import (
    BackwardReport,
    _capture,
    _check_weights,
    _compare_gradient,
    backward_boundaries,
)
from rl_engine.validation.operators.accelerator import disable_tf32


@dataclass(frozen=True)
class DigestReport(BackwardReport):
    """Numerical forward comparisons plus whole-tensor gradient digests."""

    gradient_count: int = 0
    mismatched_gradients: tuple[str, ...] = ()

    @property
    def first_mismatch(self):
        return super().first_mismatch or next(iter(self.mismatched_gradients), None)


def _digest(name, tensor, record):
    if list(tensor.shape) != record["shape"] or str(tensor.dtype) != record["dtype"]:
        raise ValueError(f"{name}: incorrect shape or dtype")
    digest = sha256()
    for block in logical_blocks(tensor):
        if not torch.isfinite(block).all():
            raise ValueError(f"{name}: non-finite tensor")
        digest.update(block.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _verify(name, tensor, record):
    if _digest(name, tensor, record) != record["sha256"]:
        raise ValueError(f"{name}: reference digest differs")


class DecisionMismatch(ValueError):
    """Preserve the first differing route or QSA selection in logical order."""

    def __init__(self, name, expected, actual):
        self.tensor = name
        self.detail = {
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "expected_dtype": str(expected.dtype),
            "actual_dtype": str(actual.dtype),
        }
        if actual.shape == expected.shape and actual.dtype == expected.dtype:
            flat = int((actual != expected).flatten().to(torch.uint8).argmax())
            index = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), actual.shape))
            self.detail.update(
                index=index, expected=int(expected[index]), actual=int(actual[index])
            )
        super().__init__(f"{name}: replay decisions differ")


class SavedBackward:
    """Read one reference leaf per comparison. The manifest is the trust anchor."""

    def __init__(
        self,
        root,
        *,
        weight_hash,
        depth,
        revision=REVISIONS["huggingface"],
        digests_only=False,
        manifest_sha256=None,
    ):
        from safetensors.torch import load

        self.root = Path(root)
        self.digests_only = digests_only
        self.failed_digests = set()
        self.boundaries = backward_boundaries(depth)
        raw = (self.root / "manifest.json").read_bytes()
        self.manifest_sha256 = sha256(raw).hexdigest()
        if manifest_sha256 is not None and self.manifest_sha256 != manifest_sha256:
            raise ValueError("reference manifest changed since preflight")
        m = json.loads(raw)
        if (
            m["depth"] != depth
            or m["checkpoint_revision"] != revision
            or not weight_hash
            or m["weight_hash"] != weight_hash
            or m["precision_profile"] != "BF16_KV_FP4_GDN_FLOAT32"
            or m["ste"] != "identity"
            or m["kv_backend"] != "standalone_pytorch"
            or m["bitwise_repeats"] != 2
            or m["attention_mask"] is not None
            or m["use_cache"] is not False
        ):
            raise ValueError("incompatible QW4-03 reference profile or checkpoint")
        for name in ("forward.json", "request.safetensors", "decisions.safetensors"):
            data = (self.root / name).read_bytes()
            if sha256(data).hexdigest() != m["payload_sha256"][name]:
                raise ValueError(f"{name}: reference digest differs")
            if name == "forward.json":
                trace = json.loads(data)["payload"]
                header = trace["header"]
                if (
                    header["weight_hash"] != weight_hash
                    or header["checkpoint_revision"] != revision
                    or header["num_layers"] != depth
                    or header["fallback_state"] is not False
                    or len(trace["records"]) != m["forward_records"]
                    or m["forward_records"] != 7 * depth + 5
                ):
                    raise ValueError("reference trace differs from manifest")
            elif name == "request.safetensors":
                self.request = load(data)
            elif name == "decisions.safetensors":
                self.decisions = load(data)
        req = self.request
        ids, seed = req["input_ids"], req["cotangents"]
        n = ids.numel()
        if (
            ids.ndim != 1
            or n < 2
            or ids.dtype != torch.long
            or req["targets"].dtype != torch.long
            or not torch.equal(req["targets"], ids[1:])
            or seed.shape != (n - 1,)
            or seed.dtype != torch.float32
            or not torch.isfinite(seed).all()
            or not torch.count_nonzero(seed)
            or ids.tolist() != m["input_ids"]
            or seed.tolist() != m["cotangents"]
            or m["positions"] != list(range(n))
            or req["logits"].dtype != torch.bfloat16
            or req["logits"].ndim != 2
            or req["logits"].shape[0] != n
            or ids.min() < 0
            or ids.max() >= req["logits"].shape[1]
            or not torch.isfinite(req["logits"]).all()
            or req["selected_logp"].dtype != torch.float32
            or req["selected_logp"].shape != (n - 1,)
            or req["selected_logp"].tolist() != m["selected_logp"]
            or not torch.isfinite(req["selected_logp"]).all()
        ):
            raise ValueError("invalid QW4-03 next-token request")
        keys = {f"layers.{i}.{kind}" for i in range(depth) for kind in ("routes", "weights")}
        keys.update(f"layers.{i}.selection" for i in range(3, depth, 4))
        if keys != self.decisions.keys() or keys != m["decisions"].keys():
            raise ValueError("reference decision inventory differs")
        for name, value in self.decisions.items():
            _verify(name, value, m["decisions"][name])
        self.gradients = m["gradients"]
        edges = {k for k in self.gradients if not k.startswith("param.")}
        if edges != set(self.boundaries):
            raise ValueError("reference activation inventory differs")
        self.frozen = tuple(m["frozen_ple"])
        self.unused = tuple(m["unused_parameters"])
        self.contract = load_contract()
        self.details = {}
        self.errors = {}

    def compare(self, name, actual):
        """Require native bits. Cross-precision accuracy uses check_backward_chain."""
        from safetensors.torch import load_file

        if name in self.details:
            raise ValueError(f"{name}: duplicate comparison")
        if name in ("logits", "selected_logp"):
            expected = self.request[name]
        elif name in self.decisions:
            expected = self.decisions[name]
            if not name.endswith(".weights"):
                if actual.dtype != expected.dtype or not torch.equal(expected, actual):
                    raise DecisionMismatch(name, expected, actual)
                self.details[name] = None
                return
        else:
            if name not in self.gradients or not all(
                p.isidentifier() or p.isdecimal() for p in name.split(".")
            ):
                raise ValueError(f"{name}: unexpected gradient")
            if self.digests_only:
                record = self.gradients[name]
                if _digest(name, actual, record) != record["sha256"]:
                    self.failed_digests.add(name)
                self.details[name] = None
                return
            data = load_file(self.root / (name + ".safetensors"))
            if data.keys() != {name}:
                raise ValueError(f"{name}: invalid reference gradient file")
            expected = data[name]
            _verify(name, expected, self.gradients[name])
        if expected.dtype not in (torch.bfloat16, torch.float32) or not all(
            torch.isfinite(x).all() for x in logical_blocks(actual)
        ):
            raise ValueError(f"{name}: invalid tensor")
        forward = name in ("logits", "selected_logp") or name in self.decisions
        detail, count = _compare_gradient(
            name, expected, actual, self.contract, True, expected.dtype if forward else None
        )
        self.details[name], self.errors[name] = detail, count

    def finish(self):
        required = {"logits", "selected_logp", *self.decisions, *self.gradients}
        if self.details.keys() != required:
            raise ValueError(f"incomplete comparison: {sorted(required ^ self.details.keys())}")
        weights = sorted(k for k in self.decisions if k.endswith(".weights"))
        params = sorted(k for k in self.gradients if k.startswith("param."))
        names = ["selected_logp", "logits", *weights, *self.boundaries, *params]
        if self.digests_only:
            numeric = [n for n in names if n not in self.gradients]
            return DigestReport(
                tuple(self.details[n] for n in numeric),
                {n: self.errors[n] for n in numeric},
                tuple(n.removeprefix("param.") for n in self.unused),
                len(self.gradients),
                tuple(n for n in names if n in self.failed_digests),
            )
        return BackwardReport(
            tuple(self.details[n] for n in names),
            {n: self.errors[n] for n in names},
            tuple(n.removeprefix("param.") for n in self.unused),
        )


def check_saved_backward(
    candidate,
    root,
    *,
    weight_hash,
    revision=REVISIONS["huggingface"],
    digests_only=False,
    manifest_sha256=None,
):
    """Run an already loaded VeOmniBackward. The caller owns routing and weight verification."""
    ref = SavedBackward(
        root,
        weight_hash=weight_hash,
        depth=candidate.depth,
        revision=revision,
        digests_only=digests_only,
        manifest_sha256=manifest_sha256,
    )
    params = dict(candidate.named_parameters())
    expected_unused = frozenset("param." + k for k in candidate.unused)
    trainable = {"param." + k for k, p in params.items() if p.requires_grad}
    if (
        sorted(candidate.frozen_ple) != sorted(ref.frozen)
        or sorted(expected_unused) != sorted(ref.unused)
        or not expected_unused <= trainable
        or ref.gradients.keys() != (trainable - expected_unused) | set(ref.boundaries)
    ):
        raise ValueError("QW4-03 gradient inventory differs")
    _check_weights(candidate, candidate, candidate.frozen_ple, True)

    def forward(module, args, result):
        for key, value in module.decisions.items():
            ref.compare(key, value)
        ref.compare("logits", result[0].detach().cpu())

    with ExitStack() as stack:
        if any(p.is_cuda for p in params.values()):
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            disable_tf32("cuda")
        stack.callback(candidate.register_forward_hook(forward).remove)
        for i, layer in enumerate(candidate.model.language_model.layers):

            def weights(module, args, name=f"layers.{i}.weights"):
                ref.compare(name, args[2].detach().cpu())

            stack.callback(layer.mlp.experts.register_forward_pre_hook(weights).remove)
        req = ref.request
        edges, _, _ = _capture(
            candidate,
            req["input_ids"],
            req["targets"],
            req["cotangents"],
            ref.boundaries,
            candidate.frozen_ple,
            expected_unused,
            sink=ref.compare,
        )
        for name, value in edges.items():
            ref.compare(name, value)
    return ref.finish()
