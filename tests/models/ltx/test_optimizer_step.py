# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Two optimizer steps on a small adapter, the first of which clips (RFC #1208 row 27).

A hand-written FP64 formula checks the arithmetic. With ``LTX2_REF``, as for row 25's tests, the
unmodified ``train_step`` of the pinned trainer checks the settings and the order. ``-s`` shows the
ratios, where a ratio is the largest error over the allowed one.
"""

import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.ltx.evidence import TensorRecord
from rl_engine.models.ltx.lora_target_map import add_lora
from rl_engine.models.ltx.optimizer_step import apply_update, make_optimizer
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes, strict_environment
from tests.models.ltx import test_strict_cuda_profile as profile
from tests.models.ltx.test_latent_flow_objective import ltx_ref, trainer_path  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio

pytestmark = pytest.mark.unit

FACTORS = {
    "0.lora_a.weight": (4, 64),
    "0.lora_b.weight": (32, 4),
    "1.lora_a.weight": (4, 32),
    "1.lora_b.weight": (8, 4),
}
LR, WEIGHT_DECAY = 1e-3, 1e-2  # RFC §3: with smaller ones a missing weight decay can pass
TOTAL_STEPS = 2000  # of ``t2v_lora.yaml``
NORMS = (3.0, 0.5)
TIER = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.float32
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
each_process_count = pytest.mark.parametrize("processes", [1, 4])
both_devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])


def base_model(device):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 32), nn.Linear(32, 8)).to(device, torch.bfloat16)


def adapted_model(device):
    model = base_model(device)
    add_lora(model, ["0", "1"], rank=4, alpha=4)
    rng = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, shape in FACTORS.items():
            model.get_parameter(name).copy_(0.02 * torch.randn(shape, generator=rng))
    return model


def supplied_gradients(device):
    """The gradients of both updates. Each factor has its own scale, so that ``eps`` matters.

    They are transposed views, because the memory order changes the bits of a norm.
    """
    updates = []
    for seed, norm in enumerate(NORMS, 2):
        rng = torch.Generator().manual_seed(seed)
        gradients = {
            name: torch.randn(shape[::-1], generator=rng).T / 10**i
            for i, (name, shape) in enumerate(FACTORS.items())
        }
        scale = norm / fp64_norm(gradients)
        updates.append({name: (scale * g).to(device) for name, g in gradients.items()})
    return updates


def fp64_norm(gradients):
    return math.sqrt(sum(g.double().square().sum().item() for g in gradients.values()))


def record(norm, lrs, optimizer, starts, gradients):
    """Everything that one update changed, on the CPU. ``lrs`` are its own LR and the next one."""
    values = {("norm", ""): norm[None]}
    factors = optimizer.param_groups[0]["params"]
    for name, factor, start, gradient in zip(FACTORS, factors, starts, gradients, strict=True):
        state = optimizer.state[factor]
        values["grad", name], values["step", name] = gradient, state["step"][None]
        values["exp_avg", name], values["exp_avg_sq", name] = state["exp_avg"], state["exp_avg_sq"]
        values["factor", name] = factor.detach()
        values["change", name] = factor.detach().double() - start.double()
    return lrs, {key: value.to("cpu", copy=True) for key, value in values.items()}


def native_run(device, updates=None, settings=None, **options):
    settings = {"lr": LR, **(settings or {})}
    optimizer, scheduler = make_optimizer(adapted_model(device), TOTAL_STEPS, **settings)
    factors, records = optimizer.param_groups[0]["params"], []
    for gradients in updates or supplied_gradients(device):
        starts = [factor.detach().clone() for factor in factors]
        lr = optimizer.param_groups[0]["lr"]
        norm = apply_update(optimizer, scheduler, gradients, **options)
        lrs = (lr, *scheduler.get_last_lr())
        records.append(record(norm, lrs, optimizer, starts, [factor.grad for factor in factors]))
    return records


def formula_run(processes=1):
    """Clipping, AdamW (Loshchilov and Hutter, 2019, algorithm 2) and the linear LR in FP64."""
    model, records = adapted_model("cpu"), []
    theta = {name: model.get_parameter(name).detach().double() for name in FACTORS}
    m, v = dict.fromkeys(FACTORS, 0.0), dict.fromkeys(FACTORS, 0.0)
    for t, gradients in enumerate(supplied_gradients("cpu"), 1):
        lr, next_lr = (LR * (1 - 0.9 * processes * done / TOTAL_STEPS) for done in (t - 1, t))
        norm = fp64_norm(gradients)
        values = {("norm", ""): torch.tensor([norm], dtype=torch.float64)}
        for name in FACTORS:
            g = gradients[name].double() * min(1.0, 1.0 / (norm + 1e-6))
            m[name] = 0.9 * m[name] + 0.1 * g
            v[name] = 0.999 * v[name] + 0.001 * g**2
            direction = m[name] / (1 - 0.9**t) / ((v[name] / (1 - 0.999**t)).sqrt() + 1e-8)
            change = -lr * (direction + WEIGHT_DECAY * theta[name])
            theta[name] = theta[name] + change
            values["grad", name], values["change", name] = g, change
            values["exp_avg", name], values["exp_avg_sq", name] = m[name], v[name]
            values["step", name] = torch.tensor([t])
        records.append(((lr, next_lr), values))
    return records


def ratios(actual, expected):
    """The ratio of each result under RFC §3, by update, quantity and factor."""
    result = {}
    for update, ((_, ours), (_, reference)) in enumerate(zip(actual, expected, strict=True), 1):
        for (quantity, name), value in ours.items():
            if quantity == "factor":
                assert value.dtype == torch.float32
                continue
            target = reference[quantity, name].double()
            if quantity == "change":
                # Two units in the last place of the stored factor are allowed as well.
                stored = ours["factor", name].abs()
                ulp = torch.nextafter(stored, torch.tensor(math.inf)).double() - stored.double()
                limit = TIER.atol + TIER.rtol * (target / LR).abs() + 2 * ulp / LR
                ratio = ((value - target).abs() / LR / limit).max().item()
            else:
                assert value.dtype == torch.float32
                op_class = "reduction" if quantity == "norm" else "elementwise"
                ratio = _tier_ratio(value, target, op_class, "gradient_accuracy")
            result[update, quantity, name] = ratio
    return result


def failed(result):
    """The keys of the ratios above 1. A NaN fails too."""
    worst = {}
    for (update, quantity, _), ratio in result.items():
        worst.setdefault(f"{quantity} {update}", []).append(ratio)
    print({key: f"{max(values):.3g}" for key, values in worst.items()})
    return {key for key, ratio in result.items() if not ratio <= 1}


@both_devices
@each_process_count
def test_update_matches_the_formula(device, processes):
    actual, expected = native_run(device, num_processes=processes), formula_run(processes)
    assert expected[0][1]["norm", ""] > 1 > expected[1][1]["norm", ""]
    assert not failed(ratios(actual, expected))
    for (lrs, _), (expected_lrs, _) in zip(actual, expected):
        assert lrs == pytest.approx(expected_lrs, rel=1e-12)


@both_devices
def test_skipped_clipping_fails(device):
    """The gradient of each factor fails in the update that clips, and only there."""
    wrong = failed(ratios(native_run(device, max_norm=math.inf), formula_run()))
    assert {key for key in wrong if key[1] == "grad"} == {(1, "grad", name) for name in FACTORS}


@both_devices
def test_missing_weight_decay_fails(device):
    wrong = failed(ratios(native_run(device, settings={"weight_decay": 0.0}), formula_run()))
    assert {key[:2] for key in wrong} == {(1, "change"), (2, "change")}


@pytest.fixture
def pinned_run(trainer_path):  # noqa: F811
    """The pinned LoRA setup, optimizer, scheduler and ``train_step`` on the small model.

    The loss is replaced by one with the supplied gradients, and a small frozen layer stands in for
    the connectors. The test makes the strategy without ``__init__``, and the ``Accelerator``.
    """
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState, PartialState
    from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy
    from ltx_trainer.training_strategies.shared_config import LoraConfig, OptimizerConfig
    from ltx_trainer.training_strategies.types import ModelBundle, OptimizationBundle, StepContext

    def run(device, processes, lr=LR):
        # Accelerate keeps the device of the first ``Accelerator`` in a process.
        AcceleratorState._reset_state(reset_partial_state=True)
        accelerator = Accelerator(mixed_precision="bf16", cpu=device == "cpu")
        for state in (PartialState, AcceleratorState):
            state._shared_state["num_processes"] = processes

        strategy = object.__new__(FlexibleStrategy)
        strategy.config = SimpleNamespace(
            lora=LoraConfig(rank=4, alpha=4, dropout=0.0, target_modules=["0", "1"]),
            optimizer=OptimizerConfig(learning_rate=lr),
        )
        model = strategy._setup_lora(base_model(device).requires_grad_(False))
        factors = [p for p in model.parameters() if p.requires_grad]
        with torch.no_grad():
            for name, factor in zip(FACTORS, factors, strict=True):
                factor.copy_(adapted_model(device).get_parameter(name))
        # The clipping call also gets the frozen parameters of the second model.
        models = {"transformer": model, "embeddings_processor": nn.Linear(4, 4).to(device)}
        models["embeddings_processor"].requires_grad_(False)
        built = strategy.build_optimizers(ModelBundle(models), TOTAL_STEPS)
        strategy.models = ModelBundle({k: accelerator.prepare(x) for k, x in models.items()})
        optimizer = accelerator.prepare(built.optimizers["main"])
        scheduler = accelerator.prepare(built.schedulers["main"])
        strategy.optimization = OptimizationBundle({"main": optimizer}, {"main": scheduler})

        # The gradient of this loss is the supplied one.
        strategy._compute_loss = lambda gradients, _: (
            sum((p * g).sum() for p, g in zip(factors, gradients.values(), strict=True)),
            {},
        )
        # PyTorch chooses the implementation of the trainer's AdamW.
        assert built.optimizers["main"].defaults["foreach"] is None
        assert built.optimizers["main"].defaults["fused"] is None
        norms, clipped, used, clip = [], [], [], accelerator.clip_grad_norm_
        accelerator.clip_grad_norm_ = lambda *args: norms.append(clip(*args))

        def before_step(adamw, *_):
            clipped.append([p.grad.clone() for p in factors])
            used.append(adamw.param_groups[0]["lr"])

        optimizer.optimizer.register_step_pre_hook(before_step)
        records = []
        for step, gradients in enumerate(supplied_gradients(device)):
            starts = [factor.detach().clone() for factor in factors]
            context = StepContext(step, accelerator, accelerator.device, Path(), max_grad_norm=1.0)
            strategy.train_step(gradients, context)
            lrs = (used[-1], *scheduler.get_last_lr())
            records.append(record(norms[-1], lrs, optimizer.optimizer, starts, clipped[-1]))
        return records

    yield run
    AcceleratorState._reset_state(reset_partial_state=True)


@both_devices
@each_process_count
def test_pinned_trainer(pinned_run, device, processes):
    """Equal bits on CUDA. On the CPU the trainer runs AdamW without ``foreach``: tier only.

    Accelerate moves the scheduler once per process. Its process count is set here, so this starts
    no processes.
    """
    actual, expected = native_run(device, num_processes=processes), pinned_run(device, processes)
    assert [lrs for lrs, _ in actual] == [lrs for lrs, _ in expected]
    assert not failed(ratios(actual, expected))
    same = [_same_bits(a[key], b[key]) for (_, a), (_, b) in zip(actual, expected) for key in a]
    print(f"{sum(same)} of {len(same)} tensors have equal bits")
    assert device == "cpu" or all(same)

    if processes > 1:  # the first update has the same LR, the second one does not
        wrong = failed(ratios(native_run(device), expected))
        assert {key[:2] for key in wrong} == {(2, "change")}


# The LR of the first two updates and of the third one with ``t2v_lora.yaml``. It is 1e-4 times
# 1 - 0.9 * position / 2000, and each update moves the position by the number of processes.
SCHEDULE = {1: (1e-4, 0.99955e-4, 0.9991e-4), 4: (1e-4, 0.9982e-4, 0.9964e-4)}


def check_schedule(records, processes):
    (first, second), (used, third) = (lrs for lrs, _ in records)
    assert second == used
    assert (first, second, third) == pytest.approx(SCHEDULE[processes], rel=1e-12)


@each_process_count
def test_lr_of_the_reference_config(processes):
    settings = {"lr": 1e-4}
    check_schedule(native_run("cpu", settings=settings, num_processes=processes), processes)


@each_process_count
def test_lr_of_the_pinned_trainer(pinned_run, processes):
    check_schedule(pinned_run("cpu", processes, lr=1e-4), processes)


def adamw_kind(run, *args):
    """Which AdamW of PyTorch ran, from the operators that the profiler saw."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        run(*args)
    seen = {event.key for event in profiler.key_averages()}
    kinds = {
        "fused": "aten::_fused_adamw_",
        "foreach": "aten::_foreach_addcdiv_",
        "loop": "aten::addcdiv_",
    }
    # On the CPU ``foreach`` calls the operator of the loop too, so the first match counts.
    return next(kind for kind, operator in kinds.items() if operator in seen)


@both_devices
def test_adamw_kind(device):
    assert adamw_kind(native_run, device) == "foreach"


@both_devices
def test_adamw_kind_of_the_pinned_trainer(pinned_run, device):
    """The trainer leaves the choice to PyTorch, and the kinds can round differently."""
    kind = adamw_kind(pinned_run, device, 1)
    print(f"PyTorch {torch.__version__}, {device}: {kind}")
    assert device == "cpu" or kind == "foreach"


def test_reference_config(trainer_path):  # noqa: F811
    """``t2v_lora.yaml`` has the settings that this row covers, and our default LR."""
    import yaml
    from ltx_trainer.training_strategies.shared_config import OptimizerConfig

    path = Path(os.environ["LTX2_REF"], "packages/ltx-trainer/configs/t2v_lora.yaml")
    config = yaml.safe_load(path.read_text())
    optimizer = OptimizerConfig(**config["training_strategy"]["optimizer"])
    assert (optimizer.optimizer_type, optimizer.scheduler_type) == ("adamw", "linear")
    assert not optimizer.scheduler_params
    _, scheduler = make_optimizer(adapted_model("cpu"), TOTAL_STEPS)
    assert scheduler.get_last_lr() == [optimizer.learning_rate]
    names = ("steps", "max_grad_norm", "gradient_accumulation_steps", "mixed_precision_mode")
    assert [config["optimization"][name] for name in names] == [TOTAL_STEPS, 1.0, 1, "bf16"]


def digests(records):
    return {
        (update, *key): TensorRecord.capture(value, name="x", layout="AB").sha256
        for update, (_, values) in enumerate(records, 1)
        for key, value in values.items()
        if key[0] in ("grad", "exp_avg", "exp_avg_sq", "factor")
    }


@both_devices
def test_repeat(device):
    first = digests(native_run(device))
    assert digests(native_run(device)) == first
    updates = supplied_gradients(device)
    updates[1]["1.lora_b.weight"][0, 0] += 1  # now the second update clips every gradient
    changed = digests(native_run(device, updates))
    assert {key for key in first if first[key] != changed[key]} == {k for k in first if k[0] == 2}


@profile.needs_approved_gpu
def test_strict_run(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with strict_environment():
        model, (gradients, _) = adapted_model("cuda"), supplied_gradients("cuda")
        optimizer, scheduler = make_optimizer(model, TOTAL_STEPS)
        with record_routes() as recorder:
            apply_update(optimizer, scheduler, gradients)
        runtime = recorder.runtime("bfloat16", 1)
    check_strict_run(profile.manifest(runtime), operators=())


@pytest.mark.parametrize("max_norm", [1.0, math.inf])
def test_supplied_gradients_are_kept(max_norm):
    """The caller's tensors never change, and names decide which factor gets which gradient.

    Without a limit, ``grad`` holds the supplied values. Half of the gradients are row-major, as
    autograd stores them: ``contiguous()`` returns those without a copy.
    """
    gradients = supplied_gradients("cpu")[0]
    for name in list(gradients)[::2]:
        gradients[name] = gradients[name].contiguous()
    assert {g.is_contiguous() for g in gradients.values()} == {True, False}
    copies = {name: g.clone() for name, g in gradients.items()}
    model = adapted_model("cpu")
    another_order = dict(reversed(gradients.items()))
    norm = apply_update(*make_optimizer(model, TOTAL_STEPS), another_order, max_norm=max_norm)
    assert norm.item() == pytest.approx(3, rel=1e-6)
    for name, copy in copies.items():
        factor = model.get_parameter(name)
        assert _same_bits(gradients[name], copy)
        assert _same_bits(factor.grad, copy) == (max_norm == math.inf)
        assert factor.grad.stride() == factor.stride()  # as autograd stores it


NAME = "1.lora_b.weight"
REJECTED = {
    "missing name": (lambda g: g.pop(NAME), {}, "differ"),
    "extra name": (lambda g: g.update(extra=g[NAME]), {}, "differ"),
    "nan": (lambda g: g[NAME].fill_(math.nan), {}, "non-finite"),
    "norm overflow": (lambda g: g[NAME].fill_(1e30), {}, "non-finite"),
    "bf16": (lambda g: g.update({NAME: g[NAME].bfloat16()}), {}, "type"),
    "fp64": (lambda g: g.update({NAME: g[NAME].double()}), {}, "type"),
    "shape": (lambda g: g.update({NAME: g[NAME].T}), {}, "size"),
    "max_norm 0": (None, {"max_norm": 0.0}, "max_norm"),
    "max_norm nan": (None, {"max_norm": math.nan}, "max_norm"),
    "no process": (None, {"num_processes": 0}, "num_processes"),
    "float processes": (None, {"num_processes": 4.0}, "integer"),
}


@pytest.mark.parametrize("spoil, options, message", REJECTED.values(), ids=REJECTED)
def test_rejected(spoil, options, message):
    """The factors, the moments and the LR keep their values."""
    optimizer, scheduler = make_optimizer(adapted_model("cpu"), TOTAL_STEPS)
    first, second = supplied_gradients("cpu")
    apply_update(optimizer, scheduler, first)

    def current():
        factors = optimizer.param_groups[0]["params"]
        moments = [x.clone() for p in factors for x in optimizer.state[p].values()]
        return [p.detach().clone() for p in factors] + moments, scheduler.get_last_lr()

    tensors, lr = current()
    if spoil:
        spoil(second)
    with pytest.raises((ValueError, TypeError, RuntimeError), match=message):
        apply_update(optimizer, scheduler, second, **options)
    tensors_after, lr_after = current()
    assert all(map(torch.equal, tensors, tensors_after)) and lr == lr_after


def test_rejected_scheduler():
    """With the scheduler of another optimizer, the LR would never move."""
    optimizer, _ = make_optimizer(adapted_model("cpu"), TOTAL_STEPS)
    _, other = make_optimizer(adapted_model("cpu"), TOTAL_STEPS)
    with pytest.raises(ValueError, match="another optimizer"):
        apply_update(optimizer, other, supplied_gradients("cpu")[0])
    assert not optimizer.state


def test_rejected_factors():
    """BF16 factors, or a frozen model without an adapter."""
    for model in (adapted_model("cpu").bfloat16(), base_model("cpu").requires_grad_(False)):
        with pytest.raises(ValueError, match="FP32"):
            make_optimizer(model, TOTAL_STEPS)
