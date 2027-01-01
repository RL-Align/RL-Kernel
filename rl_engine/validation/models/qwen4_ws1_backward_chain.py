# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-31: selected-token backward validation for the Qwen4 text chain.

Adapters return raw [tokens, vocab] logits and live intermediate tensors from
the same forward. The checker owns the loss, so both runs see exactly the same
selected tokens and FP32 cotangent. No model imports or CUDA extensions required.
"""

from __future__ import annotations

import shutil
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryFile

import torch
from torch import Tensor, nn

from rl_engine.contracts.numerical import load_contract, normalize_dtype_name
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.validation.models._qwen4_gradient_stream import (
    BLOCK_SIZE,
    GradientSink,
    ReferenceGradients,
    logical_blocks,
    streamed_backward,
)
from rl_engine.validation.operators.accelerator import disable_tf32
from rl_engine.validation.operators.forward_invariance import (
    TensorComparisonDetail,
    _compare_logical_tensors,
)


@dataclass(frozen=True)
class BackwardReport:
    comparisons: tuple[TensorComparisonDetail, ...]
    violations: dict[str, int]
    unused_parameters: tuple[str, ...] = ()

    @property
    def first_mismatch(self) -> str | None:
        return next((c.tensor_name for c in self.comparisons if not c.passed), None)

    @property
    def passed(self) -> bool:
        return self.first_mismatch is None


def backward_boundaries(num_layers: int) -> tuple[str, ...]:
    """Required activation gradients, listed from the loss toward the embedding."""
    if num_layers not in (4, len(LAYER_TYPES)):
        raise ValueError("expected the four-layer fixture or the 40-layer text chain")
    names = []
    for i, kind in enumerate(LAYER_TYPES[:num_layers]):
        prefix = f"layers.{i}."
        # Config IDs are one-based. The released checkpoint uses layers.1.ple.
        if i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"]:
            names.append(prefix + "ple")
        names.append(prefix + "hc_attention")
        if kind == "linear_attention":
            names.append(prefix + "gdn")
        else:
            for side in ("k", "v"):
                names.extend((prefix + f"qsa.{side}_in", prefix + f"qsa.{side}_out"))
            names.append(prefix + "qsa")
        names.extend((prefix + "hc_moe", prefix + "moe"))
    return tuple(reversed(names))


def _bits(x: Tensor) -> Tensor:
    # Equal-width views also work for a strided singleton and preserve signed zero.
    return x.view({torch.float32: torch.int32, torch.bfloat16: torch.int16}[x.dtype])


@torch.no_grad()
def _check_roundtrip(name: str, x: Tensor, y: Tensor) -> None:
    """Independent scaled-midpoint check of QW4-21's per-16 NVFP4 forward."""
    if x.shape != y.shape or not x.ndim or x.size(-1) % 16:
        raise ValueError(f"{name}: incompatible K/V shape")
    if torch.equal(x, y):
        raise ValueError(f"{name}: unexercised QSA STE")
    data = x.float().unflatten(-1, (-1, 16))
    scale = (data.abs().amax(-1, keepdim=True) * (1 / 6)).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float()
    # Even codes win midpoint ties. Compare before division, independently
    # of the fixture's normalized E2M1 encoder.
    levels = data.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    index = torch.zeros_like(data, dtype=torch.long)
    for i, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        threshold = scale * midpoint
        index += data.abs() >= threshold if i % 2 else data.abs() > threshold
    expected = torch.copysign(levels[index] * scale, data).reshape_as(x).to(y.dtype)
    if not torch.equal(_bits(expected), _bits(y)):
        raise ValueError(f"{name}: NVFP4 round-trip mismatch")


def _check_weights(
    golden: nn.Module, candidate: nn.Module, frozen_ple: tuple[str, ...], exact: bool
) -> None:
    replay = golden is candidate and exact
    if (golden is candidate and not replay) or not frozen_ple:
        raise ValueError("supply independent models and the frozen PLE table names")
    lhs, rhs = dict(golden.named_parameters()), dict(candidate.named_parameters())
    for model, params in ((golden, lhs), (candidate, rhs)):
        buffers = dict(model.named_buffers())
        for name in frozen_ple:
            if name not in params:
                if name not in buffers:
                    raise ValueError(f"{name}: missing frozen PLE table")
                params[name] = buffers[name]
            if params[name].requires_grad or params[name].grad is not None:
                raise ValueError(f"{name}: PLE table must be frozen and gradient-free")
    if lhs.keys() != rhs.keys():
        raise ValueError(f"parameter inventory differs: {sorted(lhs.keys() ^ rhs.keys())}")
    for name, ref in lhs.items():
        other = rhs[name]
        if name not in frozen_ple and not (ref.requires_grad and other.requires_grad):
            raise ValueError(f"{name}: unexpectedly frozen trainable parameter")
        shared = (
            ref.device == other.device
            and ref.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
        )
        if (
            (shared and not replay and name not in frozen_ple)
            or ref.shape != other.shape
            or not ref.numel()
        ):
            raise ValueError(f"{name}: shared, empty or incompatible weights")
        if other.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{name}: expected FP32 or BF16 weights")
        # A frozen host table can be shared. Cast only the looked-up rows in
        # the FP32 adapter, avoiding a full FP32 copy of 20B frozen entries.
        same_table_dtype = name in frozen_ple and ref.dtype == other.dtype
        if not same_table_dtype and ref.dtype != (other.dtype if exact else torch.float32):
            raise ValueError(f"{name}: golden dtype does not match the comparison mode")
        if ref is other:
            continue
        # Bound the temporary copy even for host-resident PLE and large expert tensors.
        for a, b in zip(
            logical_blocks(ref.detach()),
            logical_blocks(other.detach()),
            strict=True,
        ):
            if not torch.equal(_bits(a), _bits(b.to(a))):
                raise ValueError(f"{name}: weights do not share the same source values")


def _capture(
    model: nn.Module,
    tokens: Tensor,
    targets: Tensor,
    seed: Tensor,
    boundaries: tuple[str, ...],
    frozen_ple: tuple[str, ...],
    expected_unused: frozenset[str],
    sink: GradientSink | None = None,
) -> tuple[dict[str, Tensor], torch.dtype, int]:
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("no trainable parameters")
    device = next(iter(params.values())).device
    if any(p.device != device for p in params.values()):
        raise ValueError("expected all trainable parameters on one device per adapter")
    weights = dict(model.named_parameters()) | dict(model.named_buffers())
    original = {name: (p, p._version, p.requires_grad) for name, p in weights.items()}
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        logits, trace = model(tokens.to(device, copy=True))
        if logits.ndim != 2 or logits.size(0) != tokens.numel() or not logits.requires_grad:
            raise ValueError("expected differentiable [tokens, vocab] logits")
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite raw logits")
        if set(trace) != set(boundaries):
            raise ValueError(f"backward boundaries differ: {sorted(set(trace) ^ set(boundaries))}")
        if len({id(t) for t in trace.values()}) != len(boundaries):
            raise ValueError("duplicate activation in backward trace")
        for name in boundaries:
            if getattr(trace[name], "_backward_hooks", None):
                # autograd.grad can return a pre-hook value while a later hook sees
                # the modified gradient. Both capture modes must see the same VJP.
                raise ValueError(f"{name}: pre-existing trace gradient hooks are unsupported")
            if not trace[name].requires_grad or not trace[name].numel():
                raise ValueError(f"{name}: detached or empty activation")
            if trace[name].dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"{name}: unsupported activation dtype")
            if not torch.isfinite(trace[name]).all():
                raise ValueError(f"{name}: non-finite activation")
        if (targets < 0).any() or (targets >= logits.size(1)).any():
            raise ValueError("target outside the vocabulary")
        logp = (
            logits[: targets.numel()]
            .float()
            .log_softmax(-1)
            .gather(1, targets.to(device)[:, None])
            .squeeze(1)
        )
        if not torch.isfinite(logp).all():
            raise ValueError("non-finite selected logprob")

        inputs = {name: trace[name] for name in boundaries}
        if sink is None:
            inputs.update({f"param.{name}": p for name, p in params.items()})
            grads = torch.autograd.grad(
                logp, tuple(inputs.values()), seed.to(device), allow_unused=True
            )
        else:
            captured = streamed_backward(
                logp, seed.to(device), inputs, params, sink, expected_unused
            )
            grads = tuple(captured.get(name) for name in inputs)

    weights = dict(model.named_parameters()) | dict(model.named_buffers())
    if weights.keys() != original.keys():
        raise ValueError("model tensor inventory changed during validation")
    for name, (tensor, version, trainable) in original.items():
        if (
            weights[name] is not tensor
            or tensor._version != version
            or tensor.requires_grad != trainable
        ):
            kind = "frozen PLE table" if name in frozen_ple else "model tensor"
            raise ValueError(f"{name}: {kind} changed during validation")

    result = {"selected_logp": logp.detach().cpu()}
    for name, grad in zip(inputs, grads, strict=True):
        if name in expected_unused:
            if grad is not None:
                raise ValueError(f"{name}: unexpected gradient")
            continue
        if grad is None:
            raise ValueError(f"{name}: missing gradient")
        if not torch.isfinite(grad).all():
            raise ValueError(f"{name}: non-finite gradient")
        result[name] = grad.detach().cpu()

    # QW4-21 identity STE. Test each edge locally, before applying any WS1
    # tolerance: both implementations could otherwise agree on a broken STE.
    for name in boundaries:
        if name.endswith((".k_in", ".v_in")):
            out = name.removesuffix("_in") + "_out"
            _check_roundtrip(name, trace[name], trace[out])
            if not torch.count_nonzero(result[out]):
                raise ValueError(f"{name}: unexercised QSA STE")
            if not torch.equal(_bits(result[name]), _bits(result[out].to(result[name].dtype))):
                raise ValueError(f"{name}: identity STE gradient mismatch")
    return result, logits.dtype, logits.size(1)


def check_backward_chain(
    golden: nn.Module,
    candidate: nn.Module,
    tokens: Tensor,
    targets: Tensor,
    seed: Tensor,
    *,
    num_layers: int,
    frozen_ple: tuple[str, ...],
    exact: bool = False,
    unused_parameters: tuple[str, ...] = (),
    scratch_dir: str | Path | None = None,
) -> BackwardReport:
    """Compare all trainable gradients and Qwen4 boundaries on a fixed request.

    Pass targets=tokens[1:] with T-1 cotangents for next-token scoring.
    Use an FP32 upcast of the candidate weights for WS1 accuracy. For same-dtype
    replay use exact=True, which compares the native bits including signed zero.
    The adapters own position IDs, fixed expert routes and QSA block selections.
    Use a request that exercises rounding and a nonzero VJP on both K and V.
    With scratch_dir, stream parameter gradients to a private temporary file.
    Explicitly declared unused leaves must be trainable but disconnected on
    both sides. Even a materialized zero gradient violates that declaration.
    Exact replay accepts the same unmodified model for both passes.
    """
    boundaries = backward_boundaries(num_layers)
    if tokens.ndim != 1 or not tokens.numel() or not targets.numel():
        raise ValueError("expected matching nonempty token and target vectors")
    if tokens.shape != targets.shape and (
        targets.shape != tokens[1:].shape or not torch.equal(targets.to(tokens.device), tokens[1:])
    ):
        raise ValueError("expected matching nonempty token and target vectors")
    if tokens.dtype != torch.long or targets.dtype != torch.long:
        raise ValueError("token and target IDs must be int64")
    if seed.shape != targets.shape or seed.dtype != torch.float32 or not torch.isfinite(seed).all():
        raise ValueError("expected one finite FP32 cotangent per target")
    if not torch.count_nonzero(seed):
        raise ValueError("zero cotangent cannot exercise backward")
    _check_weights(golden, candidate, frozen_ple, exact)
    # Autograd callback order must not determine the first reported failure.
    order = ["selected_logp", *boundaries]
    trainable = [n for n, p in golden.named_parameters() if p.requires_grad]
    unused = frozenset(unused_parameters)
    if len(unused) != len(unused_parameters) or not unused.issubset(trainable):
        raise ValueError("expected unique trainable names for unused parameters")
    expected_unused = frozenset(f"param.{n}" for n in unused)
    order.extend(f"param.{n}" for n in trainable if n not in unused)
    contract = load_contract()
    details = {}
    violations = {}

    def compare(name, expected, value, logits_dtype=None):
        detail, count = _compare_gradient(name, expected, value, contract, exact, logits_dtype)
        details[name] = detail
        violations[name] = count

    with ExitStack() as stack:
        save = consume = None
        if scratch_dir is not None:
            required = sum(
                p.nbytes
                for n, p in golden.named_parameters()
                if p.requires_grad and n not in unused
            )
            if shutil.disk_usage(scratch_dir).free < required:
                raise OSError(f"insufficient space for {required} bytes of reference gradients")
            store = ReferenceGradients(stack.enter_context(TemporaryFile(dir=scratch_dir)))
            save = store.write

            def compare_saved(name, value):
                compare(name, store.read(name), value)

            consume = compare_saved

        if any(p.is_cuda for model in (golden, candidate) for p in model.parameters()):
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            disable_tf32("cuda")
        args = (tokens, targets, seed, boundaries, frozen_ple, expected_unused)
        ref, ref_dtype, ref_vocab = _capture(golden, *args, sink=save)
        if exact and save is None and golden is candidate:
            # A CPU gradient hook can return the same mutable buffer on both passes.
            ref = {name: value.clone() for name, value in ref.items()}
        got, dtype, vocab = _capture(candidate, *args, sink=consume)
    if ref_dtype != (dtype if exact else torch.float32):
        raise ValueError("golden logits dtype does not match the comparison mode")
    if ref_vocab != vocab:
        raise ValueError("vocabulary size differs between adapters")

    for name, expected in ref.items():
        compare(name, expected, got[name], dtype if name == "selected_logp" else None)
    return BackwardReport(
        tuple(details[n] for n in order), {n: violations[n] for n in order}, tuple(sorted(unused))
    )


def _compare_gradient(name, expected, value, contract, exact, logits_dtype):
    """Bound comparison temporaries for large packed experts. Reuse the WS1 comparator."""
    if expected.shape != value.shape or (exact and expected.dtype != value.dtype):
        raise ValueError(f"{name}: incompatible shape or replay dtype")
    if not exact and expected.dtype != torch.float32:
        raise ValueError(f"{name}: expected FP32 golden gradients")
    kind = "forward" if logits_dtype is not None else "gradient"
    mode = "invariance" if exact else "accuracy"
    parts = []
    count = 0
    zero = not exact and logits_dtype is None and not torch.count_nonzero(value)
    for a, b in zip(
        logical_blocks(expected, BLOCK_SIZE), logical_blocks(value, BLOCK_SIZE), strict=True
    ):
        if zero and torch.count_nonzero(a.to(b.dtype)):
            raise ValueError(f"{name}: entire gradient collapsed to zero")
        detail = _compare_logical_tensors(
            a,
            b,
            judgment=f"{kind}_{mode}",
            contract=contract,
            op_class="logprob" if logits_dtype is not None else "reduction",
            dtype=logits_dtype or value.dtype,
            tensor_name=name,
            config_pair=("golden", "candidate"),
        )
        parts.append(detail)
        if exact:
            count += int(torch.count_nonzero(_bits(a) != _bits(b)))
        elif not detail.passed:
            close = torch.isclose(b.float(), a, atol=detail.atol, rtol=detail.rtol)
            count += int(torch.count_nonzero(~close))
    return (
        replace(
            parts[0],
            shape=tuple(value.shape),
            dtype=normalize_dtype_name(value.dtype),
            passed=count == 0,
            max_abs_error=max(p.max_abs_error for p in parts),
            max_rel_error=max(p.max_rel_error for p in parts),
            mean_abs_error=sum(p.mean_abs_error * p.shape[0] for p in parts) / value.numel(),
        ),
        count,
    )
