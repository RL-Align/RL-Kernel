# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Names, digests, manifest and loader of the released fixtures, on a synthetic case of a few KB."""

import hashlib
import json
import shutil
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.validation.models.longcat_video_avatar import released_fixtures as fixtures
from rl_engine.validation.models.longcat_video_avatar import released_runner as runner
from rl_engine.validation.models.longcat_video_avatar.evidence_schema import (
    INPUTS,
    PHASES,
    AvatarTrace,
    CaptureProfile,
    TensorRecord,
    TraceStep,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    STRICT_FLAGS,
    RunRecord,
    load_profiles,
)
from rl_engine.validation.models.longcat_video_avatar.threshold_registry import (
    RunTensor,
    approve,
    grade,
    load_registry,
    save,
)

BF16 = torch.bfloat16
PROFILE_ID, PROFILE = next(iter(load_profiles().items()))
URL = "https://github.com/RL-Align/RL-Kernel/pull/1500#pullrequestreview-1"
SMALL = dict(fixture_version="small.v1", depth=3, blocks=(0, 2), height=16, width=16)
SMALL |= dict(num_frames=5, max_sequence_length=3)
SETTINGS = {
    "model": {"num_cond_latents": 1},
    "block": {"num_cond_latents": 1, "latent_shape": [2, 1, 1], "y_seqlen": [3]},
}
SHAPES = {
    "prediction": (1, 16, 2, 2, 2),
    "hidden_states": (1, 16, 2, 2, 2),
    "encoder_hidden_states": (1, 1, 3, 4),
    "audio_embs": (1, 5, 5, 5, 4),
    "t_embedder.output": (2, 4),
    "text": (1, 3, 4),
    "grad.text": (1, 3, 4),
    "timestep": (1, 2, 4),
    "grad.timestep": (1, 2, 4),
    "audio": (2, 8, 4),
    "grad.audio": (2, 8, 4),
}


def random(*key, shape):
    seed = int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16)
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def record(kind, part, name, **changes):
    """A record as record_run writes it, without the run."""
    identity, dit = PROFILE["identity"], PROFILE["components"]["dit"]
    if kind == "fp32":
        flags = dict(STRICT_FLAGS)
        routes, dtypes = {"aten::_softmax": 4, "aten::mm": 9}, ["float32"]
        dtypes = {route: dtypes for route in routes}
    else:
        flags = {**STRICT_FLAGS, "deterministic": False, "cudnn_tf32": True}
        n = SMALL["depth"] if part == "model" else 1
        routes = {"flash_attn::_flash_attn_forward": 3 * n}
        routes["flash_attn::_flash_attn_varlen_forward"] = n
        dtypes = {route: dit[route] for route in routes}
        if part != "model":
            for route, count in (("_flash_attn_backward", 3), ("_flash_attn_varlen_backward", 1)):
                routes[f"flash_attn::{route}[nondeterministic]"] = count
                dtypes[f"flash_attn::{route}[nondeterministic]"] = ["bfloat16+float32"]
    sizes = {"peak_allocated_gib": 1.0, "peak_reserved_gib": 2.0, "total_gib": 95.0}
    content = dict(profile_id=PROFILE_ID, component="dit", run_id=name, identity=identity)
    content |= dict(flags={**flags, "autocast": "float32+none", "torch_compile": False})
    content |= dict(routes=routes, dtypes=dtypes, memory={"rank": 0, "world_size": 1, **sizes})
    return RunRecord.seal(**{**content, **changes})


def make_case(root, seed=17, tag="", profile=None, case=None, scale=None, **changes):
    """Write a complete case. ``changes`` replaces tensors by name."""
    scale = {"fp32": 1 + 2**-6, **(scale or {})}
    (root / "sources").mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ("image", "waveform"):
        (root / "sources" / name).write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        sources[name] = {"path": f"sources/{name}", "sha256": digest}
    case = fixtures.FixtureCase(
        **{"seed": seed, "prompt": "hello", **sources, **SMALL, **(case or {})}
    )
    latents = random("latents", seed, shape=case.latent_shape)
    values = {
        "initial_rng_state": torch.tensor([seed % 256], dtype=torch.uint8),
        "initial_latents": latents,
        "image_mask": torch.tensor([[True, False]]),
        "prompt_embeds": random("prompt", shape=(1, 1, 3, 4)).to(BF16),
        "prompt_attention_mask": torch.tensor([[1, 1, 0]]),
        "speech_features": random("speech", shape=(5, 5, 4)),
        "audio_windows": (torch.arange(5)[:, None] + torch.arange(-2, 3)).clamp(0, 4),
        "sigmas": SchedulePhasePlan().sigmas,
        "token_ids": torch.tensor([[7, 1, 0]]),
        **{f"next_latents.{i}": random("next", seed, i, shape=latents.shape) for i in range(8)},
    }
    values |= {k: v for k, v in changes.items() if k in values}
    values["noise"] = values["initial_latents"][:, :, 1:]
    values |= {k: v for k, v in changes.items() if k in values}
    layouts = dict(zip(INPUTS, ("N", "BCTHW", "BT", "BNSD", "BS", "TGD", "TW", "S")))
    layouts["token_ids"] = "BS"
    tensors = {}

    def put(name, value, role, layout):
        file = f"ai2v-seed{seed}/{name}.safetensors"
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        save_file({"tensor": value.contiguous().clone()}, root / file)
        kept = TensorRecord.capture(value, layout, role=role)
        tensors[name] = fixtures.StoredTensor(kept, file)
        return kept

    for name, value in values.items():
        put(name, value, name.split(".")[0], layouts.get(name, "BCTHW"))
    runs = {}
    for key in sorted(fixtures.expected_runs(case)):
        kind, part, step = key.split("/")
        table = fixtures.DIT_LAYOUTS if part == "model" else fixtures.BLOCK_LAYOUTS
        given = dict(SETTINGS["model" if part == "model" else "block"])
        for role, layout in table.items():
            if layout is None:
                continue
            name = f"inputs/{role}/{part}/{step}"
            fixed = role in ("output_gradient", "text", "encoder_hidden_states")
            value = random(
                role, part, 0 if fixed else (step, seed), shape=SHAPES.get(role, (1, 2, 4))
            )
            value = value if role in ("audio_embs",) or layout == "BTD" else value.to(BF16)
            if role == "encoder_attention_mask":
                value = values["prompt_attention_mask"]
            elif (role, part) == ("timestep", "model"):
                value = torch.tensor([[0.0, 1000.0 - int(step)]]).to(BF16)
            given[role] = value
            put(name, value, role, layout)
        phase = PHASES[int(step)]
        digest = fixtures.input_sha256(given, table, phase)
        runs[key] = fixtures.FixtureRun(phase, digest, record(kind, part, f"{seed}{tag}/{key}"))
    for name in sorted(fixtures.expected_tensors(case) - tensors.keys()):
        kind, stream, block, step = name.split("/")
        value = random(stream, block, step, seed, shape=SHAPES.get(stream, (1, 2, 4)))
        if stream != "t_embedder.output":
            value = value * scale.get(kind, 1)
        plain = kind == "fp32" or stream in ("prediction", "t_embedder.output", "grad.timestep")
        put(name, value if plain else value.to(BF16), stream, fixtures.OUTPUT_LAYOUTS[stream])
    content = dict(checkpoint_sha256="c" * 64, code_revision="58eb", dtype="bfloat16")
    content |= dict(device=PROFILE["identity"]["device_name"], driver=PROFILE["identity"]["driver"])
    content |= dict(torch_version=PROFILE["identity"]["torch_version"], deterministic=False)
    content |= dict(attention_route="flash_attn", tf32=False, scheduler_sha256="d" * 64)
    trace_profile = CaptureProfile(**{**content, **(profile or {})})
    trace = AvatarTrace(
        profile=trace_profile,
        steps=[
            TraceStep(
                i,
                PHASES[i],
                trace_profile.identity,
                tensors[f"official/prediction/model/{i}"].record,
                tensors[f"next_latents.{i}"].record,
            )
            for i in range(8)
        ],
        **{name: tensors[name].record for name in INPUTS},
    )
    manifest = fixtures.CaseManifest(case, SETTINGS, trace, runs, tensors)
    (root / case.case_id / "manifest.json").write_text(manifest.to_json())
    return manifest


FOLDER = "issue-1210/row41"


def pin(root):
    path = root.parent / "released_fixtures.json"
    dataset = {"repo_id": "someone/fixtures", "revision": "a" * 40, "path": FOLDER}
    path.write_text(json.dumps(fixtures.build_pins(root, dataset)))
    return path


def measure(root, manifest):
    """Write metrics.json, and return the entries. Runs and steps that no file has are filled in."""
    names = "case", "settings", "trace"
    case = fixtures.ReleasedCase(root, *(getattr(manifest, x) for x in names), {}, {})
    case.runs, case.tensors = dict(manifest.runs), dict(manifest.tensors)
    if case.case.calibration:
        for stream, block in case.case.streams:
            for run, other in (("official", "official"), ("repeat", "official"), ("fp32", "fp32")):
                for step in range(8):
                    name, first = (f"{other}/{stream}/{block}/{i}" for i in (step, 3))
                    found = case.tensors.get(name, case.tensors[first])
                    case.tensors.setdefault(f"{run}/{stream}/{block}/{step}", found)
    metrics, entries = runner.measure_case(case)
    (root / case.case_id / "metrics.json").write_text(json.dumps(metrics))
    return entries


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Three cases with their measurements and entries. Tests do not write to it."""
    root = tmp_path_factory.mktemp("released") / "dataset"
    manifests = {seed: make_case(root, seed) for seed in (17, 42, 1337)}
    entries = [entry for manifest in manifests.values() for entry in measure(root, manifest)]
    save(entries, root.parent / "thresholds.json")
    return root, pin(root), manifests


def verify(output):
    runner.main(["--stage", "verify", "--output", str(output)])


def refused(match):
    return pytest.raises(ValueError, match=match)


CALL = {
    "hidden_states": random("x", shape=(1, 16, 2, 4, 6)).to(BF16),
    "timestep": torch.tensor([[0.0, 876.0]]).to(BF16),
    "encoder_hidden_states": random("text", shape=(1, 1, 8, 4)).to(BF16),
    "encoder_attention_mask": torch.ones(1, 8, dtype=torch.int64),
    "audio_embs": random("audio", shape=(1, 5, 5, 5, 4)),
    "num_cond_latents": 1,
}
BLOCK_CALL = {
    "x": random("x", shape=(1, 12, 4)).to(BF16),
    "text": random("text", shape=(1, 8, 4)).to(BF16),
    "timestep": random("t", shape=(1, 2, 4)),
    "audio": random("audio", shape=(2, 3, 4)).to(BF16),
    "output_gradient": random("gradient", shape=(1, 12, 4)).to(BF16),
    "num_cond_latents": 1,
    "latent_shape": (2, 2, 3),
    "y_seqlen": [8],
}


def test_input_digest_is_the_documented_one():
    """Written out with hashlib, so a change of the format is seen: it would change every entry."""
    names = "BCTHW", "BT", "BNSD", "BS", "BTWGD"
    tensors = {}
    for (role, value), layout in zip(CALL.items(), names):
        head = json.dumps([layout, str(value.dtype), list(value.shape)]).encode()
        data = value.contiguous().flatten().view(torch.uint8).numpy().tobytes()
        tensors[role] = {
            "dtype": str(value.dtype),
            "layout": layout,
            "role": role,
            "sha256": hashlib.sha256(head + data).hexdigest(),
            "shape": list(value.shape),
        }
    content = {"adapter": "dmd", "settings": {"num_cond_latents": 1}, "tensors": tensors}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256(text.encode()).hexdigest()
    assert fixtures.input_sha256(CALL, fixtures.DIT_LAYOUTS, "dmd") == expected


@pytest.mark.parametrize("call, layouts", [(CALL, "DIT_LAYOUTS"), (BLOCK_CALL, "BLOCK_LAYOUTS")])
def test_input_digest_covers_the_whole_call(call, layouts):
    layouts = getattr(fixtures, layouts)
    digest = fixtures.input_sha256(call, layouts, "dmd")
    seen = {digest}

    def differs(**changes):
        seen.add(fixtures.input_sha256({**call, **changes}, layouts, "dmd"))
        assert len(seen) == before + 1, changes

    for role, layout in layouts.items():
        before, value = len(seen), call[role]
        if layout is None:
            differs(**{role: [x + 1 for x in value] if isinstance(value, (list, tuple)) else 0})
        else:
            bits = value.clone()
            bits.view(torch.uint8).view(-1)[0] ^= 1
            differs(**{role: bits})
            before = len(seen)
            differs(**{role: value.to(torch.float64 if value.is_floating_point() else torch.int32)})
        with refused("expected the inputs"):
            fixtures.input_sha256({k: v for k, v in call.items() if k != role}, layouts, "dmd")
    if "latent_shape" in call:  # passes the limits of a small model
        before = len(seen)
        differs(latent_shape=(2, 3, 2))
    first = next(iter(layouts))
    zero = call[first].clone()
    zero.view(-1)[0] = 0.0
    before = len(seen) + 1
    seen.add(fixtures.input_sha256({**call, first: zero}, layouts, "dmd"))
    zero = zero.clone()
    zero.view(-1)[0] = -0.0
    differs(**{first: zero})
    moved = call[first].transpose(1, -1).contiguous().transpose(1, -1)
    assert not moved.is_contiguous()
    assert fixtures.input_sha256({**call, first: moved}, layouts, "dmd") == digest
    phases = ("dmd", "opsd", "none", "mix:0.5", "mix:0.25")
    assert len({fixtures.input_sha256(call, layouts, phase) for phase in phases}) == 5
    for phase in ("", "DMD", "mix", "mix:0.0", "mix:1.0", "mix:0.50", None):
        with refused("unknown adapter phase"):
            fixtures.input_sha256(call, layouts, phase)
    for wrong in (True, None, 1.0, [], [1.0], torch.tensor(1)):
        with refused("num_cond_latents"):
            fixtures.input_sha256({**call, "num_cond_latents": wrong}, layouts, "dmd")
    bits = call[first].clone()
    bits.view(-1)[-1] = float("nan")
    with refused("nonfinite"):
        fixtures.input_sha256({**call, first: bits}, layouts, "dmd")


def test_the_released_case_has_the_planned_size():
    source = {"path": "sources/a", "sha256": "a" * 64}
    case = fixtures.FixtureCase(17, "a man", source, source)
    assert (case.depth, case.blocks) == (48, (0, 12, 24, 36, 47))
    assert case.latent_shape == (1, 16, 24, 60, 104)
    assert len(case.streams) == 53  # 5 blocks with 10 streams, and three outside the blocks
    # Three runs of 8 DiT calls and of 5 blocks at 8 steps. Held out: two runs, steps 3 and 4.
    assert len(fixtures.expected_runs(case)) == 3 * (8 + 40)
    held_out = replace(case, seed=42)
    assert len(fixtures.expected_runs(held_out)) == 2 * (8 + 10)
    trace = 8 + 2 + 8
    inputs = 8 * 5 + 40 * 5
    everywhere = 3 * 8 * (2 + 5)  # prediction, timestep embedding and five block outputs
    at_the_switch = 2 * 2 * (1 + 5 * 9)
    assert len(fixtures.expected_tensors(case)) == trace + inputs + everywhere + at_the_switch
    inputs = 8 * 5 + 10 * 5
    outputs = 2 * 8 * 2 + 2 * 2 * 5 + 2 * (1 + 5 * 4) + 2 * 2 * 5 * 5
    assert len(fixtures.expected_tensors(held_out)) == trace + inputs + outputs
    names = fixtures.expected_tensors(held_out)
    for name in (
        "grad.audio/blocks.47/4",
        "local.block.output/blocks.0/3",
        "block.output/blocks.0/3",
    ):
        assert {f"official/{name}", f"fp32/{name}"} <= names


@pytest.mark.parametrize(
    "change, message",
    [
        ({"seed": 18}, "unknown seed"),
        ({"seed": True}, "unknown seed"),
        ({"prompt": " "}, "expected a prompt"),
        ({"image": {"path": "../a", "sha256": "a" * 64}}, "inside the dataset"),
        ({"waveform": {"path": "/a", "sha256": "a" * 64}}, "inside the dataset"),
        ({"image": {"path": "a"}}, "path and sha256"),
        ({"image": {"path": "a", "sha256": "A"}}, "SHA-256"),
        ({"depth": 0}, "positive sizes"),
        ({"height": 488}, "multiples of 16"),
        ({"num_frames": 92}, "4n"),
        ({"blocks": (0, 0)}, "ordered blocks"),
        ({"blocks": (0, 48)}, "ordered blocks"),
        ({"blocks": ()}, "ordered blocks"),
        ({"blocks": (0, 47)}, "another geometry or list of blocks"),
        ({"num_frames": 5}, "another geometry or list of blocks"),
    ],
)
def test_wrong_case_data(change, message):
    source = {"path": "sources/a", "sha256": "a" * 64}
    good = dict(seed=17, prompt="a man", image=source, waveform=source)
    fixtures.FixtureCase(**good)
    with refused(message):
        fixtures.FixtureCase(**{**good, **change})


def test_manifest_is_complete(dataset):
    manifest = dataset[2][17]
    assert fixtures.CaseManifest.from_json(manifest.to_json()) == manifest

    def without(kind, match):
        content = getattr(manifest, kind)
        kept = {name: value for name, value in content.items() if not match(name)}
        assert 0 < len(kept) < len(content)
        with refused(f"{kind}: {len(content) - len(kept)} missing"):
            replace(manifest, **{kind: kept})

    parts = {part for name in manifest.tensors for part in name.split("/")}
    for part in parts:  # each stream, input, block, step, kind of run and tensor of the trace
        without("tensors", lambda name: part in name.split("/"))
    for part in {part for key in manifest.runs for part in key.split("/")}:
        without("runs", lambda key: part in key.split("/"))
    first = next(iter(manifest.runs.values()))
    with refused("runs: 1 unexpected"):
        replace(manifest, runs={**manifest.runs, "official/model/8": first})
    with refused("unsupported manifest schema"):
        fixtures.CaseManifest.from_json(manifest.to_json().replace(fixtures.SCHEMA, "v2"))
    with refused("tensors: 1 unexpected"):
        replace(manifest, tensors={**manifest.tensors, "x": manifest.tensors["noise"]})
    # Every field of the file, of a run, of its record and of a stored tensor.
    where = [(), ("runs", "official/model/3"), ("runs", "official/model/3", "record")]
    where += [("tensors", "noise"), ("tensors", "noise", "record"), ("trace",), ("case",)]
    optional = {"fixture_version", "depth", "blocks", "height", "width", "num_frames"}
    optional |= {"max_sequence_length"}
    for path in where:
        payload = json.loads(manifest.to_json())
        for step in path:
            payload = payload[step]
        for field in payload:
            whole = json.loads(manifest.to_json())
            inner = whole
            for step in path:
                inner = inner[step]
            del inner[field]
            if path != ("case",) or field not in optional:
                with pytest.raises(ValueError):
                    fixtures.CaseManifest.from_json(json.dumps(whole))


def test_trace_has_eight_steps_in_order(dataset):
    whole = json.loads(dataset[2][17].to_json())
    steps = whole["trace"]["steps"]
    early = {**steps[3], "adapter": "opsd"}
    for wrong, message in (
        (steps[:7], "expected eight AI2V steps"),
        ([*steps, steps[7]], "expected eight AI2V steps"),
        ([*steps[:2], steps[3], steps[2], *steps[4:]], "expected step 2 with dmd"),
        ([*steps[:3], early, *steps[4:]], "expected step 3 with dmd"),
    ):
        whole["trace"]["steps"] = wrong
        with refused(message):
            fixtures.CaseManifest.from_json(json.dumps(whole))
    whole["trace"]["steps"] = steps
    assert fixtures.CaseManifest.from_json(json.dumps(whole)) == dataset[2][17]


def test_runs_must_agree(dataset):
    manifest = dataset[2][17]
    runs, depth = manifest.runs, manifest.case.depth
    fixtures.check_runs(runs, depth)

    def other(key, message, record_change=None, **changes):
        run = runs[key]
        if record_change:
            content = run.record.to_dict()
            del content["digest"]
            changes["record"] = RunRecord.seal(**{**content, **record_change})
        with refused(message):
            fixtures.check_runs({**runs, key: replace(run, **changes)}, depth)

    model, block, wide = "repeat/model/3", "repeat/blocks.0/4", "fp32/model/4"
    other(model, "have the same record", record=runs["official/model/3"].record)
    again = {"run_id": runs["official/blocks.0/4"].record.run_id}
    again["memory"] = {**runs[block].record.memory, "peak_reserved_gib": 3.0}  # another digest
    other(block, "have the same record", again)
    for key, other_phase in ((model, "opsd"), (wide, "dmd"), (block, "none")):
        other(key, f"adapter '{other_phase}', but step", adapter=other_phase)
        other(key, "other inputs than another run", input_sha256="e" * 64)
        other(key, "digest does not match", record=replace(runs[key].record, run_id="edited"))
        other(key, "memory is incomplete", {"memory": {}})
    flags = dict(runs[model].record.flags)
    for flag in ("deterministic", "cudnn_benchmark", "tf32"):
        other(model, f"flags.{flag} is", {"flags": {**flags, flag: not flags[flag]}})
    flags = dict(runs[wide].record.flags)
    other(wide, "flags.cudnn_benchmark is", {"flags": {**flags, "cudnn_benchmark": True}})
    other(wide, "driver is '1'", {"identity": {**PROFILE["identity"], "driver": "1"}})
    routes = dict(runs[model].record.routes)
    fewer = {**routes, "flash_attn::_flash_attn_forward": 8}
    other(model, "ran 8 times, expected 9", {"routes": fewer})
    backward = r"_flash_attn_backward.nondeterministic. ran 3 times, expected 0"
    other(model, backward, record=record("official", "blocks.0", "a block"))
    other(wide, "bfloat16", {"dtypes": {"aten::_softmax": ["bfloat16"], "aten::mm": ["float32"]}})
    torch_attention = {"aten::_scaled_dot_product_efficient_attention": 1}
    dtypes = {route: ["float32"] for route in torch_attention}
    other(wide, "needs fp32_attention", {"routes": torch_attention, "dtypes": dtypes})
    # The step of a run is part of its key, so a run cannot move to a neighbouring step.
    moved = {**runs, "official/model/3": runs["official/model/2"]}
    del moved["official/model/2"]
    with refused("other inputs"):
        fixtures.check_runs(moved, depth)


def test_manifest_fields_must_not_contradict(dataset):
    manifest = dataset[2][17]
    tensors, trace = manifest.tensors, manifest.trace

    def swapped(first, second):
        return {**tensors, first: tensors[second], second: tensors[first]}

    for role, part in (("hidden_states", "model"), ("x", "blocks.0")):
        with refused("stored inputs are of another call"):
            replace(manifest, tensors=swapped(f"inputs/{role}/{part}/3", f"inputs/{role}/{part}/4"))
    with refused("stored inputs are of another call"):
        replace(manifest, tensors=swapped("inputs/x/blocks.0/3", "inputs/x/blocks.2/3"))
    for name, value in (("num_cond_latents", 0), ("latent_shape", [1, 2, 1]), ("y_seqlen", [2])):
        settings = {**SETTINGS, "block": {**SETTINGS["block"], name: value}}
        with refused("stored inputs are of another call"):
            replace(manifest, settings=settings)
    for name in ("sigmas", "next_latents.4", "official/prediction/model/7"):
        changed = replace(tensors[name].record, sha256="e" * 64)
        with refused(f"{name} differs from the trace"):
            replace(manifest, tensors={**tensors, name: replace(tensors[name], record=changed)})
    name = "fp32/block.output/blocks.0/3"
    changed = replace(tensors[name].record, dtype="torch.bfloat16")
    with refused("is torch.bfloat16"):
        replace(manifest, tensors={**tensors, name: replace(tensors[name], record=changed)})
    with refused("have the same record"):
        same = {"repeat/model/3": manifest.runs["official/model/3"]}
        replace(manifest, runs={**manifest.runs, **same})
    with refused("is listed twice"):
        shared = replace(tensors[name], file=tensors["noise"].file)
        replace(manifest, tensors={**tensors, name: shared})
    with refused("inside the dataset"):
        replace(tensors[name], file="../secret")
    with refused("trace.driver is '1'"):
        profile = replace(trace.profile, driver="1")
        steps = [replace(step, profile_id=profile.identity) for step in trace.steps]
        replace(manifest, trace=replace(trace, profile=profile, steps=steps))
    with refused("latents"):
        replace(manifest, case=replace(manifest.case, height=32))
    with refused("tokens"):
        replace(manifest, case=replace(manifest.case, max_sequence_length=4))


def test_more_than_one_output_gradient(tmp_path):
    name = "inputs/output_gradient/blocks.0/4"
    second = random("another", shape=(1, 2, 4)).to(BF16)
    layouts = fixtures.BLOCK_LAYOUTS
    manifest = make_case(tmp_path)
    changed = TensorRecord.capture(second, "BSD", role="output_gradient")
    tensors = {**manifest.tensors, name: fixtures.StoredTensor(changed, "other")}
    records = {
        role: tensors[f"inputs/{role}/blocks.0/4"].record for role, x in layouts.items() if x
    }
    digest = fixtures._input_digest(records, SETTINGS["block"], "opsd")
    runs = {
        key: replace(run, input_sha256=digest) if key.endswith("blocks.0/4") else run
        for key, run in manifest.runs.items()
    }
    with refused("more than one output gradient"):
        replace(manifest, tensors=tensors, runs=runs)


IDENTITY_CHANGES = {
    "prompt": dict(case={"prompt": "hello."}),
    "image": dict(case={"image": {"path": "sources/image", "sha256": "e" * 64}}),
    "waveform": dict(case={"waveform": {"path": "sources/waveform", "sha256": "e" * 64}}),
    "version": dict(case={"fixture_version": "small.v2"}),
    "token IDs": dict(token_ids=torch.tensor([[7, 2, 0]])),
    "audio windows": dict(audio_windows=torch.zeros(5, 5, dtype=torch.int64)),
    "noise": dict(initial_latents=random("other noise", shape=(1, 16, 2, 2, 2))),
    "sigma grid": dict(sigmas=torch.linspace(1, 0, 9)),
    "RNG state": dict(initial_rng_state=torch.tensor([18], dtype=torch.uint8)),
    "checkpoint": dict(profile={"checkpoint_sha256": "e" * 64}),
    "code": dict(profile={"code_revision": "59eb"}),
    "scheduler": dict(profile={"scheduler_sha256": "e" * 64}),
}


@pytest.mark.parametrize("name", IDENTITY_CHANGES)
def test_identity_covers_every_input(dataset, tmp_path, name):
    root, pins, manifests = dataset
    changed = make_case(tmp_path, **IDENTITY_CHANGES[name])
    assert changed.identity_sha256 != manifests[17].identity_sha256
    with refused("another prompt, source, seed, component or code than pinned"):
        fixtures.load_case(tmp_path, "ai2v-seed17", pins=pins)


def test_identity_leaves_out_results(dataset, tmp_path):
    root, pins, manifests = dataset
    latents = random("latents", 17, shape=(1, 16, 2, 2, 2))
    latents[:, :, 0] += 1  # the image latent, a result of the VAE
    changed = make_case(tmp_path, tag="again", initial_latents=latents)
    assert changed.identity_sha256 == manifests[17].identity_sha256
    with refused("the manifest was changed"):
        fixtures.load_case(tmp_path, "ai2v-seed17", pins=pins)


def test_changed_case_fails_before_a_tensor_is_read(dataset, tmp_path, monkeypatch):
    root, pins, _ = dataset

    def reader(path):
        raise AssertionError(f"read {path}")

    monkeypatch.setattr(fixtures, "load_file", reader)
    case = fixtures.load_case(root, "ai2v-seed17", pins=pins)
    with pytest.raises(AssertionError, match="read .*noise"):
        case.tensor("noise")
    for change in ({"case": {"prompt": "bye"}}, {"profile": {"checkpoint_sha256": "e" * 64}}):
        make_case(tmp_path, **change)
        with refused("another prompt, source, seed, component"):
            fixtures.load_case(tmp_path, "ai2v-seed17", pins=pins)
    make_case(tmp_path, seed=42)
    (tmp_path / "ai2v-seed42/manifest.json").rename(tmp_path / "ai2v-seed17/manifest.json")
    with refused("ai2v-seed17 holds ai2v-seed42"):
        fixtures.load_case(tmp_path, "ai2v-seed17", pins=pins)


def test_three_cases_are_pinned(dataset, tmp_path):
    root, pins, _ = dataset
    shipped = fixtures.load_pins()
    if shipped["cases"]:
        assert shipped["cases"].keys() == {"ai2v-seed17", "ai2v-seed42", "ai2v-seed1337"}
        assert shipped["dataset"]["repo_id"] and len(shipped["dataset"]["revision"]) == 40
    else:
        with refused("unknown case 'ai2v-seed42', no case is pinned yet"):
            fixtures.load_case(root, "ai2v-seed42")
        with refused("expected the cases"):
            fixtures.verify_dataset(root)
    good = json.loads(pins.read_text())
    assert good["cases"].keys() == {"ai2v-seed17", "ai2v-seed42", "ai2v-seed1337"}
    path = tmp_path / "pins.json"

    def write(cases, **changes):
        path.write_text(json.dumps({**good, "cases": cases, **changes}))
        return path

    fixtures.verify_dataset(root, pins=write(good["cases"]))
    for case_id in good["cases"]:
        rest = {k: v for k, v in good["cases"].items() if k != case_id}
        with refused("expected the cases"):
            fixtures.verify_dataset(root, pins=write(rest))
        with refused(f"unknown case '{case_id}', pinned"):
            fixtures.load_case(root, case_id, pins=path)
    second = {**good["cases"], "ai2v-seed42-b": good["cases"]["ai2v-seed42"]}
    with refused("unexpected case 'ai2v-seed42-b'"):
        fixtures.load_pins(write(second))
    held_out = {**good["cases"]["ai2v-seed17"], "role": "held_out"}  # the seed gives the role
    with refused("ai2v-seed17: unsupported structure"):
        fixtures.load_pins(write({**good["cases"], "ai2v-seed17": held_out}))
    with refused("SHA-256"):
        missing = {**good["cases"]["ai2v-seed17"], "manifest_sha256": None}
        fixtures.load_pins(write({"ai2v-seed17": missing}))
    with refused("unsupported structure"):
        fixtures.load_pins(write(good["cases"], schema="v2"))
    where = good["dataset"]
    for wrong in (None, {k: where[k] for k in ("repo_id", "revision")}, {**where, "tag": "v1"}):
        with refused("unsupported structure of the dataset"):
            fixtures.load_pins(write(good["cases"], dataset=wrong))
    for path_in_dataset in (None, "", "/row41", "../row41"):
        with refused("inside the dataset"):
            fixtures.load_pins(write(good["cases"], dataset={**where, "path": path_in_dataset}))


def test_reader_returns_what_was_recorded(dataset):
    root, pins, manifests = dataset
    case = fixtures.load_case(root, "ai2v-seed42", pins=pins)
    for step in (3, 4):
        digest = fixtures.input_sha256(case.dit_inputs(step), fixtures.DIT_LAYOUTS, PHASES[step])
        assert digest == case.runs[f"official/model/{step}"].input_sha256
        call = case.block_inputs("blocks.2", step)
        with refused("expected the inputs"):
            fixtures.input_sha256(call, fixtures.BLOCK_LAYOUTS, PHASES[step])
        call["output_gradient"] = case.output_gradient("blocks.2")
        digest = fixtures.input_sha256(call, fixtures.BLOCK_LAYOUTS, PHASES[step])
        assert digest == case.runs[f"fp32/blocks.2/{step}"].input_sha256
    found = case.run_tensor("official", "grad.x", "blocks.2", 4)
    assert (found.run_id, found.case_id) == ("42/official/blocks.2/4", "ai2v-seed42")
    assert found.check.kind == "official" and found.input_sha256 == digest
    assert case.run_tensor("fp32", "block.output", "blocks.2", 4).run_id == "42/fp32/model/4"
    assert case.source("prompt") == "hello"
    assert case.source("image").read_bytes() == b"image"
    for wrong in (
        ("official", "block.output", "blocks.1", 3),
        ("fp32", "ffn.output", "blocks.0", 3),
    ):
        with refused("has no"):
            case.run_tensor(*wrong)
    with refused("has no tensor"):
        case.block_inputs("blocks.0", 5)
    # A record that was edited after the load, and the one of an FP32 run for an official tensor.
    key = "official/model/3"
    edited = replace(case.runs[key].record, run_id="edited")
    for wrong, message in (
        (edited, "digest does not match"),
        (case.runs["fp32/model/3"].record, "aten::_softmax ran 4 times, expected 0"),
    ):
        case.runs[key] = replace(case.runs[key], record=wrong)
        with refused(message):
            case.run_tensor("official", "prediction", "model", 3)


def test_files_are_checked_when_they_are_read(tmp_path):
    root = tmp_path / "download" / FOLDER
    for seed in (17, 42, 1337):
        make_case(root, seed)
    pins = pin(root)
    fixtures.verify_dataset(root, pins=pins)
    case = fixtures.load_case(root, "ai2v-seed17", pins=pins)
    name = "official/block.output/blocks.0/3"
    path, neighbour = (root / case.tensors[x].file for x in (name, name[:-1] + "4"))
    data = path.read_bytes()

    def broken(content, message="differs from the manifest"):
        path.write_bytes(content)
        with refused(message):
            case.tensor(name)
        with refused("SHA-256 mismatch"):
            fixtures.verify_dataset(root, pins=pins)
        path.write_bytes(data)

    broken(data[:-1] + bytes([data[-1] ^ 1]))
    broken(neighbour.read_bytes())
    value = case.tensor(name)
    for wrong in (value.float(), value.view(1, 1, 8), value.view(8)):
        save_file({"tensor": wrong}, tmp_path / "wrong")
        broken((tmp_path / "wrong").read_bytes())
    save_file({"other": value}, tmp_path / "wrong")
    broken((tmp_path / "wrong").read_bytes(), "expected one tensor")

    cache = ".cache/huggingface"
    for hidden in (".gitattributes", f"{cache}/.gitignore", f"{cache}/CACHEDIR.TAG"):  # by the hub
        (root / hidden).parent.mkdir(parents=True, exist_ok=True)
        (root / hidden).write_text("x")
    notes = tmp_path / "download/.cache/huggingface/download"  # not in the pinned folder
    note = notes / FOLDER / f"{case.tensors[name].file}.metadata"
    note.parent.mkdir(parents=True)
    note.write_text("a" * 40 + "\netag\n1.0\n")
    fixtures.verify_dataset(root, pins=pins)
    note.write_text("b" * 40 + "\netag\n1.0\n")
    with refused("is of revision bbbb"):
        fixtures.verify_dataset(root, pins=pins)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        with refused("is of revision bbbb"):
            fixtures.verify_dataset(type(root)("."), pins=pins)
    fixtures.verify_dataset(shutil.copytree(root, tmp_path / "download/another/copy"), pins=pins)
    note.unlink()
    (root / "extra.txt").write_text("x")
    with refused("not in the list: .'extra.txt'"):
        fixtures.verify_dataset(root, pins=pins)
    (root / "extra.txt").unlink()
    path.unlink()
    with refused("missing or not in the list"):
        fixtures.verify_dataset(root, pins=pins)
    path.write_bytes(data)
    path.write_bytes(neighbour.read_bytes())  # pinned by its file, but not the recorded tensor
    with refused("differs from the manifest"):
        fixtures.verify_dataset(root, pins=pin(root))
    path.write_bytes(data)
    (root / "sources/image").write_bytes(b"another")
    with refused("SHA-256 mismatch"):
        case.source("image")


def test_work_folder_of_a_held_out_seed(dataset, tmp_path):
    """It keeps only what is published, and all calls have the same settings."""
    case = fixtures.load_case(dataset[0], "ai2v-seed42", pins=dataset[1])
    work = runner.WorkCase(tmp_path, case.case)

    def add(step, model=None, block=None):
        names = ("prediction", "model"), ("block.output", "blocks.0")
        outputs = {x: random(x, step, shape=SHAPES.get(x[0], (1, 2, 4))) for x in names}
        inputs = {
            "model": {**case.dit_inputs(step), **(model or {})},
            "blocks.0": {**case.block_inputs("blocks.0", 3), **(block or {})},
        }
        key = f"official/model/{step}"
        work.add_call(key, case.runs[key], outputs, inputs)

    add(3)
    add(5)
    kept = {f"inputs/{role}/blocks.0/3" for role in ("x", "text", "timestep", "audio")}
    kept.add("official/block.output/blocks.0/3")
    assert {name for name in work.tensors if "blocks.0" in name} == kept
    assert {"official/prediction/model/5", "inputs/timestep/model/5"} <= work.tensors.keys()
    for wrong in ({"model": {"num_cond_latents": 2}}, {"block": {"y_seqlen": [2]}}):
        with refused("official/model/4: .* differs from"):
            add(4, **wrong)
    assert len(work.runs) == len(list(tmp_path.glob("*/calls/*"))) == 2


def test_noise_belongs_to_the_latents(tmp_path):
    make_case(tmp_path / "a", noise=random("other", shape=(1, 16, 1, 2, 2)))
    case = fixtures.load_case(tmp_path / "a", "ai2v-seed17", pins=pin(tmp_path / "a"))
    with refused("not the one of the initial latents"):
        case.verify()


OTHER_VERSION = {
    "prompt": dict(case={"prompt": "bye"}),
    "image": dict(case={"image": {"path": "sources/image", "sha256": "e" * 64}}),
    "waveform": dict(case={"waveform": {"path": "sources/waveform", "sha256": "e" * 64}}),
    "fixture_version": dict(case={"fixture_version": "small.v2"}),
    "blocks": dict(case={"blocks": (0, 1)}),
    "checkpoint_sha256": dict(profile={"checkpoint_sha256": "e" * 64}),
    "code_revision": dict(profile={"code_revision": "59eb"}),
    "scheduler_sha256": dict(profile={"scheduler_sha256": "e" * 64}),
}


@pytest.mark.parametrize("name", OTHER_VERSION)
@pytest.mark.parametrize("seed", [17, 1337])
def test_cases_differ_only_in_the_seed(dataset, tmp_path, name, seed):
    root = shutil.copytree(dataset[0], tmp_path / "dataset")
    shutil.rmtree(root / f"ai2v-seed{seed}")
    make_case(root, seed, **OTHER_VERSION[name])
    with refused(f"differs in .*'{name}'|has another {name} than"):
        fixtures.verify_dataset(root, pins=pin(root))


def test_only_listed_files_are_pinned(dataset, tmp_path):
    root = shutil.copytree(dataset[0], tmp_path / "dataset")
    for name in ("README.md", "LICENSE", "NOTICE", ".gitattributes"):
        (root / name).write_text("text")
    fixtures.verify_dataset(root, pins=pin(root))
    assert {"README.md", "LICENSE", "NOTICE"} <= json.loads(pin(root).read_text())["files"].keys()
    for name in ("ai2v-seed17/old.safetensors", "ai2v-seed17/README.md", "notes.txt"):
        (root / name).write_text("left over")
        with refused(f"no manifest lists .'{name}'"):
            pin(root)
        (root / name).unlink()


# The streams that seed 17 publishes at all eight steps, for two of the blocks.
STREAMS = [("prediction", "model"), ("t_embedder.output", "t_embedder")]
STREAMS += [("block.output", "blocks.0"), ("block.output", "blocks.2")]
METRICS = ("relative_l2", "max_abs_over_rms")


def test_from_the_files_to_a_verdict(dataset, tmp_path):
    """Propose on seed 17, approve, and grade a native run on a held-out seed."""
    root, pins, _ = dataset
    calibration = fixtures.load_case(root, "ai2v-seed17", pins=pins)
    with refused("has no 'official/x_embedder.output/x_embedder/0'"):  # published at two steps
        runner.measure_case(calibration)
    _, proposed = runner.measure_case(calibration, STREAMS)
    assert [(e.stream, e.block) for e in proposed] == STREAMS
    measured, none = runner.measure_case(fixtures.load_case(root, "ai2v-seed42", pins=pins))
    steps = {}
    for row in measured["measurements"]:
        assert "repeat" not in row
        steps.setdefault(row["stream"], set()).add(row["step"])
    assert none == [] and steps.pop("prediction") == steps.pop("t_embedder.output") == {*range(8)}
    assert steps == dict.fromkeys(("block.output", *fixtures.LOCAL), {3, 4})
    assert all(len(entry.inputs) == 8 and not entry.approved for entry in proposed)
    where = dict(profile_id=PROFILE_ID, fixture_version="small.v1", boundary="step 4")
    case = fixtures.load_case(root, "ai2v-seed42", pins=pins)
    name = ("block.output", "blocks.2")
    where |= dict(stream=name[0], block=name[1])
    official, wide = (case.run_tensor(run, *name, 4) for run in ("official", "fp32"))
    digest = fixtures.input_sha256(case.dit_inputs(4), fixtures.DIT_LAYOUTS, "opsd")
    native = RunTensor(official.tensor.clone(), "native", "ai2v-seed42", digest)
    with refused("is only proposed"):
        grade(proposed, native, official, fp32=wide, **where)
    entries = [approve(e, reviewed_sha256=e.values_sha256, approval_url=URL) for e in proposed]
    save(entries, tmp_path / "thresholds.json")
    entries = load_registry([PROFILE_ID], tmp_path / "thresholds.json")
    assert grade(entries, native, official, fp32=wide, **where)
    for factor in (0, 0.5, 1.1):
        wrong = replace(native, tensor=(official.tensor.float() * factor).to(BF16))
        assert not grade(entries, wrong, official, fp32=wide, **where)
    phase = fixtures.input_sha256(case.dit_inputs(4), fixtures.DIT_LAYOUTS, "dmd")
    with refused("differ in input_sha256"):
        grade(entries, replace(native, input_sha256=phase), official, fp32=wide, **where)


@pytest.fixture
def check(dataset, tmp_path):
    """Check the entries of the dataset with other measurements of a seed."""
    root, pins, _ = dataset
    entries = load_registry([PROFILE_ID], root.parent / "thresholds.json")
    names = {seed: f"ai2v-seed{seed}" for seed in (17, 42, 1337)}
    cases = {seed: fixtures.load_case(root, name, pins=pins) for seed, name in names.items()}

    def run(change=lambda metrics: None, seed=17, entries=entries):
        name = names[seed]
        metrics = json.loads((root / name / "metrics.json").read_text())
        metrics = change(metrics) or metrics
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics))
        runner.check_metrics(replace(cases[seed], root=tmp_path), entries)
        return metrics

    run.entries = entries
    return run


def test_largest_measurements_are_the_entries(check):
    """The largest numbers of seed 17 give the limits. A larger one and a missing one are seen."""
    metrics = check()
    assert len(metrics["measurements"]) == 8 * len(check.entries) == 8 * 23
    for number, row in enumerate(metrics["measurements"]):
        for kind, metric in ((k, m) for k in ("measured", "repeat") for m in METRICS):
            name = f"{row['stream']}/{row['block']}"
            same = [x[kind] for x in metrics["measurements"] if x["block"] == row["block"]]
            same = [x[metric] or 0 for x in same if x["stream"] == row["stream"]]

            def change(content, value):
                content["measurements"][number][kind][metric] = value

            values = [0.4]
            if same.count(row[kind][metric]) == 1 and row[kind][metric] == max(same) > 0:
                values.append(0.0)
            for value in values:
                with refused(f"{name}: |reported_only differs"):
                    check(lambda content: change(content, value))
    with refused("reported_only differs"):
        check(lambda content: content.update(reported_only={"prediction/model": "wide"}))
    first = check.entries[0]
    for entries in (check.entries[1:], [replace(first, profile_id="other"), *check.entries[1:]]):
        with refused("entries and measurements differ"):
            check(entries=entries)
    for name in ("official_records", "fp32_records"):
        records = dict(getattr(first, name))
        records[next(iter(records))] = "e" * 64
        with refused(f"prediction/model: the entry names other {name.split('_')[0]} runs"):
            check(entries=[replace(first, **{name: records}), *check.entries[1:]])
    with refused("other inputs than the entry"):
        check(entries=[replace(first, inputs=first.inputs[::-1]), *check.entries[1:]])


@pytest.mark.parametrize("seed", [17, 42, 1337])
def test_measurements_are_complete(check, seed):
    """For the held-out seeds this is all that is checked: they have no entries."""
    metrics = check(seed=seed)
    rows, last = metrics["measurements"], len(metrics["measurements"]) - 1
    kinds = ("measured", "repeat") if seed == 17 else ("measured",)
    assert all(row.keys() & {"measured", "repeat"} == {*kinds} for row in rows)
    assert len(rows) == (184 if seed == 17 else 2 * 8 + 2 * 2 * 6)
    for wrong in (rows[1:], rows[:-1], [*rows, rows[-1]], [rows[1], rows[0], *rows[2:]], []):
        with refused("not one measurement for each run"):
            check(lambda content: {**content, "measurements": wrong}, seed)
    for number in (0, last):
        row = rows[number]
        records = {**row["records"], "fp32": "e" * 64}
        for change in (
            {"step": 5 if row["step"] != 5 else 4},
            {"records": records},
            {"records": {k: v for k, v in row["records"].items() if k != "official"}},
            {"input_sha256": "e" * 64},
            {"note": "x"},
        ):
            wrong = [*rows[:number], {**row, **change}, *rows[number + 1 :]]
            with refused("not one measurement for each run"):
                check(lambda content: {**content, "measurements": wrong}, seed)
        for kind in kinds:
            fields = row[kind]
            for value, message in (
                (None, f"no valid {kind}"),
                ({k: v for k, v in fields.items() if k != "relative_l2"}, f"no valid {kind}"),
                ({**fields, "relative_l2": None}, "invalid comparison metric|no valid"),
                ({**fields, "relative_l2": -1.0}, "invalid comparison metric"),
                ({**fields, "max_abs": float("inf")}, "invalid comparison|constant|finite"),
                ({**fields, "boundary": "model/step9"}, "holds a comparison of"),
                ({**fields, "stream": "ffn.output"}, "holds a comparison of"),
            ):
                wrong = [*rows[:number], {**row, kind: value}, *rows[number + 1 :]]
                with refused(message):
                    check(lambda content: {**content, "measurements": wrong}, seed)
            missing = {k: v for k, v in row.items() if k != kind}
            with refused(f"no valid {kind}"):
                wrong = [*rows[:number], missing, *rows[number + 1 :]]
                check(lambda content: {**content, "measurements": wrong}, seed)
    with refused("unsupported structure"):
        check(lambda content: {"anything": 1}, seed)
    for change in ({"case_id": "ai2v-seed18"}, {"fixture_version": "small.v2"}):
        with refused("is of another case"):
            check(lambda content: {**content, **change}, seed)


def test_verify_compares_runs_measurements_and_entries(dataset, tmp_path):
    """A stage that is repeated needs new measurements and entries, for every seed."""
    root = shutil.copytree(dataset[0].parent, tmp_path / "out") / "dataset"
    verify(root.parent)
    for seed in (42, 17):
        manifest = make_case(root, seed, tag="again")  # equal tensors of other runs
        pin(root)
        with refused("not one measurement for each run"):
            verify(root.parent)
        entries = measure(root, manifest)
        pin(root)
        if seed == 17:
            with refused("the entry names other official runs"):
                verify(root.parent)
            save(entries, root.parent / "thresholds.json")
        verify(root.parent)
    path = root / "ai2v-seed1337/metrics.json"
    path.write_text(json.dumps({"anything": 1}))
    pin(root)
    with refused("unsupported structure"):
        verify(root.parent)


def test_seal_refuses_measurements_of_other_runs(dataset, tmp_path):
    root, pins, _ = dataset
    entries = load_registry([PROFILE_ID], root.parent / "thresholds.json")
    where = tmp_path / "dataset", tmp_path / "pins.json"
    for seed in (17, 42, 1337):
        case = fixtures.load_case(root, f"ai2v-seed{seed}", pins=pins)
        key = "fp32/model/3"
        other = replace(case.runs[key], record=record("fp32", "model", "repeated"))
        with refused("not one measurement for each run"):
            runner.seal(replace(case, runs={**case.runs, key: other}), *where, entries)
        assert not (tmp_path / f"dataset/{case.case_id}").exists()
        if seed == 17:
            with refused("entries and measurements differ"):
                runner.seal(case, *where, ())
        runner.seal(case, *where, entries)
    fixtures.verify_dataset(where[0], pins=where[1])
    assert json.loads(where[1].read_text())["cases"] == json.loads(pins.read_text())["cases"]
    work = shutil.copytree(root, tmp_path / "work")
    for name in ("waveform", "image"):  # the image is checked first
        (work / "sources" / name).write_text("edited")
        with refused(f"{name}: SHA-256 mismatch"):
            runner.seal(replace(case, root=work), *where, entries)


@pytest.mark.parametrize(
    "scale, message", [({"fp32": 3}, "is not below 1"), ({"repeat": 1.2}, "below the repeat")]
)
def test_a_stream_without_a_valid_limit_is_only_reported(tmp_path, scale, message):
    manifest = make_case(tmp_path / "a", scale=scale)
    case = fixtures.load_case(tmp_path / "a", manifest.case.case_id, pins=pin(tmp_path / "a"))
    streams = [("prediction", "model"), ("t_embedder.output", "t_embedder")]
    metrics, entries = runner.measure_case(case, streams)
    assert [entry.stream for entry in entries] == ["t_embedder.output"]
    assert len(metrics["measurements"]) == 16
    assert metrics["reported_only"].keys() == {"prediction/model"}
    assert message in metrics["reported_only"]["prediction/model"]
    save(measure(tmp_path / "a", manifest), tmp_path / "thresholds.json")
    runner.check_metrics(case, load_registry([PROFILE_ID], tmp_path / "thresholds.json"))
