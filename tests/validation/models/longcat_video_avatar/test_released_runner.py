# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The runner of the released fixtures: guards on the CPU, all stages on a small model on CUDA."""

import hashlib
import json
import os
import shutil
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.longcat_video_avatar.checkpoint_identity import (
    ADAPTER_PATHS,
    CHECKPOINT,
    _layout_sha256,
)
from rl_engine.validation.models.longcat_video_avatar import released_fixtures as fixtures
from rl_engine.validation.models.longcat_video_avatar import released_runner as runner
from rl_engine.validation.models.longcat_video_avatar.evidence_schema import PHASES
from rl_engine.validation.models.longcat_video_avatar.fixture_comparators import measure_fixture
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    current_profile_id,
    strict_environment,
)
from rl_engine.validation.models.longcat_video_avatar.threshold_registry import (
    RunTensor,
    approve,
    grade,
    load_registry,
)

BF16 = torch.bfloat16
URL = "https://github.com/RL-Align/RL-Kernel/pull/1500#pullrequestreview-1"
CASE = dict(prompt="hello world", fixture_version="small.v1", depth=2, blocks=[0, 1])
CASE |= dict(num_frames=5, max_sequence_length=16)


def refused(match):
    return pytest.raises(ValueError, match=match)


# --- CPU -----------------------------------------------------------------------------------------


@pytest.fixture
def weights(tmp_path, monkeypatch):
    """Two small snapshots and one checkout, with pins that fit them."""
    root, pins = tmp_path / "weights", {"avatar": {}, "video": {}}
    layout = hashlib.sha256(b'{"x":["F32",[2]]}').hexdigest()
    for snapshot, name in (
        ("avatar", "base_model/a.safetensors"),
        ("avatar", "loraA/lora.safetensors"),
        ("avatar", "loraB/lora.safetensors"),
        ("avatar", "whisper-large-v3/a.safetensors"),
        ("avatar", "scheduler/a.safetensors"),
        ("video", "text_encoder/a.safetensors"),
        ("video", "tokenizer/a.safetensors"),
        ("video", "vae/a.safetensors"),
    ):
        path = root / runner.SNAPSHOTS[snapshot] / name
        path.parent.mkdir(parents=True)
        save_file({"x": torch.tensor([1.0, len(str(path))]) * len(pins["avatar"])}, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pins[snapshot][name] = {"sha256": digest, "layout_sha256": layout}
    for snapshot, files in pins.items():
        monkeypatch.setitem(CHECKPOINT[snapshot], "files", files)
    code = tmp_path / "longcat_video"
    (code / "modules").mkdir(parents=True)
    (code / "modules/a.py").write_text("a = 1\n")
    (code / "b.py").write_text("b = 1\n")
    lines = "".join(
        f"{hashlib.sha256((code / name).read_bytes()).hexdigest()}  {name}\n"
        for name in ("b.py", "modules/a.py")
    )
    monkeypatch.setattr(runner, "CODE_SHA256", hashlib.sha256(lines.encode()).hexdigest())
    monkeypatch.setattr(runner, "_code_root", lambda: code)

    def build(*args, **kwargs):
        raise RuntimeError("loading starts")

    model = SimpleNamespace(from_pretrained=build)
    vendor = SimpleNamespace(LongCatVideoAvatarTransformer3DModel=model)
    name = "longcat_video.modules.avatar.longcat_video_dit_avatar"
    monkeypatch.setitem(sys.modules, name, vendor)
    return root, code


def test_wrong_weights_stop_before_loading(weights):
    root, code = weights
    avatar = root / runner.SNAPSHOTS["avatar"]
    loaders = (runner.load_pipeline, lambda path: runner.load_dit(path, "cpu"))

    def stops(message, loaders=loaders, error=ValueError):
        for load in loaders:
            with pytest.raises(error, match=message):
                load(root)

    stops("loading starts", error=RuntimeError)
    path = avatar / "base_model/a.safetensors"
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    stops("base_model/a.safetensors: SHA-256 mismatch")
    path.unlink()
    stops("base_model", error=FileNotFoundError)
    path.write_bytes(data)
    first, second = (avatar / f"{name}/lora.safetensors" for name in ("loraA", "loraB"))
    a, b = first.read_bytes(), second.read_bytes()
    first.write_bytes(b)
    second.write_bytes(a)
    stops("loraA/lora.safetensors: SHA-256 mismatch")
    first.write_bytes(a)
    stops("loraB/lora.safetensors: SHA-256 mismatch")
    second.write_bytes(b)
    stops("loading starts", error=RuntimeError)
    vae = root / runner.SNAPSHOTS["video"] / "vae/a.safetensors"
    vae.write_bytes(a)
    stops("vae/a.safetensors: SHA-256 mismatch", loaders[:1])
    for path, text in ((code / "b.py", "b = 2\n"), (code / "c.py", "")):
        old = path.read_text() if path.exists() else None
        path.write_text(text)
        stops("is not LongCat-Video 58eb336e")
        path.unlink() if old is None else path.write_text(old)
    stops("loading starts", loaders[1:], error=RuntimeError)


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Start a GPU stage by the command line. The loaders raise."""

    def load(*args):
        raise RuntimeError("loading starts")

    monkeypatch.setattr(runner, "load_pipeline", load)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    (tmp_path / "sources").mkdir()
    output = tmp_path / "out"

    def run(seed, free=0, **changes):
        case = {**CASE, **changes}
        for name in ("image", "waveform"):
            path = tmp_path / f"sources/{name}"
            path.write_text(changes.get(name, name))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            case[name] = {"path": f"sources/{name}", "sha256": digest}
        (tmp_path / "case.json").write_text(json.dumps(case))
        where = ["--weights", tmp_path, "--case", tmp_path / "case.json", "--output", output]
        args = ["--stage", "official", "--seed", seed, "--min-free-gib", free, *where]
        runner.main([str(x) for x in args])

    return run, output


@pytest.mark.parametrize("value", [None, ":16:8", ""])
def test_gpu_stage_needs_the_cublas_setting(start, monkeypatch, value):
    run, output = start
    with pytest.raises(RuntimeError, match="loading starts"):
        run(17)
    shutil.rmtree(output)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    if value is not None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
    with refused("start Python with CUBLAS_WORKSPACE_CONFIG=:4096:8"):
        run(17)
    assert not output.exists()


def test_weights_and_disk_space_are_checked_before_loading(start):
    run, output = start
    with refused("expected --weights"):
        case = ["--case", "case.json", "--output", str(output)]
        runner.main(["--stage", "official", "--seed", "17", *case])
    with refused("GiB free, expected 1000000000.0"):
        run(17, free=1e9)
    with pytest.raises(RuntimeError, match="loading starts"):
        run(42, free=1e9)  # the space is for seed 17


@pytest.mark.parametrize("sealed", [False, True])
def test_other_version_stops_before_loading(start, sealed):
    """The first case is in the work folder, or its work files are gone after the seal."""
    run, output = start
    with pytest.raises(RuntimeError, match="loading starts"):
        run(17)
    if sealed:
        case = json.loads((output / "work/ai2v-seed17/case.json").read_text())
        (output / "dataset/ai2v-seed17").mkdir(parents=True)
        (output / "dataset/ai2v-seed17/manifest.json").write_text(json.dumps({"case": case}))
        shutil.rmtree(output / "work")
    changes = dict(prompt="bye", image="other", waveform="other", fixture_version="small.v2")
    for name, value in {**changes, "blocks": [0], "num_frames": 9}.items():
        for seed in (17, 42):
            with refused(f"differs in .*'{name}'.* from ai2v-seed17"):
                run(seed, **{name: value})
            assert not (output / "work/ai2v-seed42").exists()
    for seed in (42, 17):  # a refused case leaves nothing behind
        with pytest.raises(RuntimeError, match="loading starts"):
            run(seed)
    for name in ("waveform", "image"):  # the image is checked first
        (output / "work/sources" / name).write_text("edited")
        with refused(f"{name}: SHA-256 mismatch"):
            run(17)


def test_active_adapter_reads_the_network(build_dit):
    dit = build_dit(2)
    with refused("the enabled adapters are"):
        runner.active_adapter(dit)
    dit.enable_lora_mix("opsd", "dmd", mix_alpha=1.0, mix_steps=4)  # each has the other's steps
    with refused("mixed as .*'dmd_key': 'opsd'"):
        runner.active_adapter(dit)
    dit.lora_dict["other"] = dit.lora_dict["opsd"]
    dit.enable_lora_mix("dmd", "other", mix_alpha=1.0, mix_steps=4)
    with refused("mixed as .*'opsd_key': 'other'"):
        runner.active_adapter(dit)
    del dit.lora_dict["other"]
    dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=4)
    for step in (0, 3, 4, 7, 3):
        dit.set_lora_mix_step(step)
        assert runner.active_adapter(dit) == PHASES[step]
    dmd, opsd = dit.lora_dict["dmd"], dit.lora_dict["opsd"]
    dit.set_lora_mix_step(0)
    dit.lora_dict["opsd"].set_use_lora(True)
    with refused("opsd has the multiplier 0.0"):
        runner.active_adapter(dit)
    opsd.set_multiplier(1.0)
    with refused(r"got \['dmd', 'opsd'\]"):
        runner.active_adapter(dit)
    for network in (dmd, opsd):
        network.set_multiplier(0.0)
        network.set_use_lora(False)
    with refused(r"got \[\]"):
        runner.active_adapter(dit)
    for network, layer in ((dmd, 1), (opsd, 0)):
        dit._lora_mix_active = None
        dit.set_lora_mix_step(0)
        network.loras[layer].set_use_lora(network is opsd)
        with refused("layers of .* differ"):
            runner.active_adapter(dit)
    dit.enable_lora_mix("dmd", "opsd", mix_alpha=0.5, mix_steps=4)
    with refused("multiplier 0.5"):
        runner.active_adapter(dit)
    dit.disable_all_loras()
    with refused("the enabled adapters are"):
        runner.active_adapter(dit)


def test_fp32_run_needs_rounded_values(build_dit):
    def widen(dit, order):
        for step in order:
            dit.float() if step == "widen" else dit.enable_lora_mix("dmd", "opsd", 1.0, 4)
        return runner.weights_of(dit)

    weights = widen(build_dit(2), ("round", "widen", "round"))
    assert {x.dtype for x in weights.values()} == {torch.float32}
    assert sum("lora_down" in name for name in weights) == 4
    runner.require_rounded(weights)
    with refused("dmd.*lora.* was not rounded to BF16"):
        runner.require_rounded(widen(build_dit(2), ("widen", "round")))
    times = torch.tensor([[0.0, 954.49]])
    runner.require_rounded({"timestep": times.to(BF16).float(), "num_cond_latents": 1})
    with refused("timestep was not rounded"):
        runner.require_rounded({"timestep": times})
    assert runner.make_output_gradient(0, (1, 2, 4)).dtype == BF16
    weights["dit.blocks.1.attn.qkv.weight"].data[0, 0] += 1e-4
    with refused("blocks.1.attn.qkv.weight was not rounded"):
        runner.require_rounded(weights)


def test_other_arguments_keep_their_defaults(build_dit):
    dit, x = build_dit(1), torch.zeros(1)
    given = dict.fromkeys(fixtures.DIT_LAYOUTS, x)
    assert runner.read_call(dit.forward, (), given, runner.DIT_ARGUMENTS) == given
    for name, value in (("skip_crs_attn", True), ("ref_target_masks", x), ("num_ref_latents", 0)):
        with refused(f"argument {name} is"):
            runner.read_call(dit.forward, (), {**given, name: value}, runner.DIT_ARGUMENTS)
    block, names = dit.blocks[0], runner.BLOCK_ARGUMENTS
    args = ("x", "y", "t", [3], (2, 1, 1), 1, False, None, False, None, "audio", None, None)
    found = runner.read_call(block.forward, args, {}, names)
    assert found == dict(
        x="x",
        text="y",
        timestep="t",
        audio="audio",
        num_cond_latents=1,
        latent_shape=(2, 1, 1),
        y_seqlen=[3],
    )
    with refused("argument return_kv is True"):
        runner.read_call(block.forward, (*args[:6], True, *args[7:]), {}, names)


def test_waveform_has_the_length_of_the_demo(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    source = {"path": "a", "sha256": "a" * 64}
    case = fixtures.FixtureCase(seed=17, image=source, waveform=source, **CASE)
    path, wave = tmp_path / "a.wav", torch.linspace(-0.5, 0.5, 19200).numpy()  # 5 frames and 1 s
    soundfile.write(path, wave, 16000, subtype="FLOAT")
    assert (runner._read_waveform(path, case) == wave).all()
    for samples, rate in ((wave[1:], 16000), (wave, 24000), (wave.reshape(-1, 2), 16000)):
        soundfile.write(path, samples, rate, subtype="FLOAT")
        with refused("expected 19200 mono samples at 16 kHz"):
            runner._read_waveform(path, case)


def test_a_shared_file_is_not_overwritten(tmp_path):
    """Equal tensors of two runs share a file. A repeat of one run alone must not change it."""
    source = {"path": "sources/a", "sha256": "a" * 64}
    case = fixtures.FixtureCase(17, "hello world", source, source)
    work = runner.WorkCase(tmp_path, case)
    first, second = (f"{run}/grad.text/blocks.0/0" for run in ("official", "repeat"))
    for name in (first, second):
        kept = work._store({name: (torch.zeros(1, 2, 3), "BSD")})
        work._add(kept)
    assert work.tensors[first].file == work.tensors[second].file

    work = runner.WorkCase(tmp_path, case)
    work._add(kept)  # the call of the first run was deleted
    with refused(f"another run uses .*/{first}.safetensors"):
        work._store({first: (torch.ones(1, 2, 3), "BSD")})
    assert torch.equal(work.tensor(second), torch.zeros(1, 2, 3))
    with refused("ai2v-seed17 belongs to another case"):
        runner.WorkCase(tmp_path, replace(case, prompt="bye"))


# --- CUDA ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def profile_id():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    for name in ("flash_attn", "longcat_video", "soundfile"):
        pytest.importorskip(name)
    try:
        return current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))


def save_weights(pipe, root):
    """Save the small pipeline like the released snapshots, and return pins that fit it."""
    avatar, video = (root / name for name in runner.SNAPSHOTS.values())
    for part, folder in (
        (pipe.dit, avatar / "base_model"),
        (pipe.audio_encoder, avatar / "whisper-large-v3"),
        (pipe.audio_feature_extractor, avatar / "whisper-large-v3"),
        (pipe.scheduler, avatar / "scheduler"),
        (pipe.text_encoder, video / "text_encoder"),
        (pipe.tokenizer, video / "tokenizer"),
        (pipe.vae, video / "vae"),
    ):
        part.save_pretrained(folder)
    generator = torch.Generator().manual_seed(17)
    for name, path in ADAPTER_PATHS.items():
        factors = {}
        for lora in pipe.dit.lora_dict[name].loras:  # rank 128, and FP32 values that BF16 rounds
            for factor in ("lora_down", "lora_up"):
                shape = (128, 256) if factor == "lora_down" else (256, 128)
                value = torch.randn(shape, generator=generator) / 32
                factors[f"{lora.lora_name}.{factor}.weight"] = value
            factors[f"{lora.lora_name}.alpha_scale"] = torch.tensor(0.5)
        (avatar / path).parent.mkdir()
        save_file(factors, avatar / path)
    pins = {}
    for snapshot, folder in (("avatar", avatar), ("video", video)):
        files = [path for path in sorted(folder.rglob("*")) if path.is_file()]
        pins[snapshot] = {
            path.relative_to(folder).as_posix(): {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "layout_sha256": _layout_sha256(path) if path.suffix == ".safetensors" else None,
            }
            for path in files
        }
    return pins


@pytest.fixture(scope="module")
def made(profile_id, build_pipeline, tmp_path_factory):
    """Every stage for all three seeds, by the command line. Only the pins of the weights differ."""
    import numpy as np
    import soundfile
    from PIL import Image

    root = tmp_path_factory.mktemp("small")
    (root / "sources").mkdir()
    pixels = np.random.default_rng(17).integers(0, 256, (480, 832, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(root / "sources/image.png")
    wave = np.sin(np.arange(19200) * 0.09).astype("float32") * 0.2
    soundfile.write(root / "sources/speech.wav", wave, 16000, subtype="FLOAT")
    case = dict(CASE)
    for name, file in (("image", "sources/image.png"), ("waveform", "sources/speech.wav")):
        digest = hashlib.sha256((root / file).read_bytes()).hexdigest()
        case[name] = {"path": file, "sha256": digest}
    (root / "case.json").write_text(json.dumps(case))
    where = {"weights": root / "weights", "case": root / "case.json", "output": root / "out"}
    where = [str(x) for name, path in where.items() for x in (f"--{name}", path)]

    def needs_no_card(*args):
        raise AssertionError("a CPU stage used the card or the weights")

    def stage(name, *args):
        names = ("load_pipeline", "load_dit", "current_profile_id", "read_identity")
        on_cpu = name in ("propose", "seal", "verify")
        fakes = dict.fromkeys(names, needs_no_card) if on_cpu else {}
        with patch.multiple(runner, **fakes) if fakes else nullcontext():
            runner.main(["--stage", name, "--min-free-gib", "1", *where, *args])

    pins = save_weights(build_pipeline(depth=2)[0], root / "weights")
    with (
        patch.dict(CHECKPOINT["avatar"], files=pins["avatar"]),
        patch.dict(CHECKPOINT["video"], files=pins["video"]),
    ):
        for seed in ("17", "42", "1337"):
            stage("official", "--seed", seed)
            if seed == "17":
                stage("official", "--seed", seed, "--run", "b")
            for name in ("fp32", "gradients", "propose", "seal"):
                stage(name, "--seed", seed)
        # Work files can go before the check of the dataset.
        (root / "out/work").rename(root / "work")
        stage("verify")
        yield root


@pytest.fixture
def dit(made):
    return runner.load_dit(made / "weights", "cuda")


@pytest.fixture(scope="module")
def entries(made, profile_id):
    proposed = load_registry([profile_id], made / "out/thresholds.json")
    return [approve(e, reviewed_sha256=e.values_sha256, approval_url=URL) for e in proposed]


def released(made, seed):
    pins = made / "out/released_fixtures.json"
    return fixtures.load_case(made / "out/dataset", f"ai2v-seed{seed}", pins=pins)


def unfinished(made, tmp_path, seed, drop):
    """A copy of the work folder without some calls."""
    shutil.copytree(made / "work", tmp_path / "work", copy_function=os.link)
    folder = tmp_path / f"work/ai2v-seed{seed}"
    for path in folder.glob(f"calls/{drop}*.json"):
        path.unlink()
    case = fixtures.FixtureCase(**json.loads((folder / "case.json").read_text()))
    return runner.WorkCase(tmp_path / "work", case)


def test_image_of_another_size_stops_at_the_first_call(made, tmp_path):
    """The pipeline takes the size from the ratio of the image, like the uncropped demo image."""
    from PIL import Image

    case = json.loads((made / "case.json").read_text())
    shutil.copytree(made / "sources", tmp_path / "sources")
    path = tmp_path / case["image"]["path"]
    Image.open(path).resize((768, 512)).save(path)
    case["image"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "case.json").write_text(json.dumps(case))
    where = {"weights": made / "weights", "case": tmp_path / "case.json", "output": tmp_path}
    args = [str(x) for name, value in where.items() for x in (f"--{name}", value)]

    def must_not_run(*args):
        raise AssertionError("the DiT runs")

    with patch.object(runner, "record_dit", must_not_run):
        with refused(r"latents \(1, 16, 2, 64, 96\), not \(1, 16, 2, 60, 104\)"):
            runner.main(["--stage", "official", "--seed", "17", "--min-free-gib", "1", *args])
    assert not list(tmp_path.glob("work/*/calls/*"))


@pytest.fixture
def watch():
    """Read the streams of a DiT call without hooks: wrap each forward that the block calls."""

    def run(dit, inputs):
        seen = {}

        def wrap(stack, name, module, pick=lambda result: result):
            forward = module.forward

            def call(*args, **kwargs):
                result = forward(*args, **kwargs)
                assert name not in seen
                seen[name] = pick(result).detach().cpu().clone()
                return result

            stack.enter_context(patch.object(module, "forward", call))

        with ExitStack() as stack, torch.no_grad():
            wrap(stack, ("prediction", "model"), dit)
            wrap(stack, ("x_embedder.output", "x_embedder"), dit.x_embedder)
            wrap(stack, ("t_embedder.output", "t_embedder"), dit.t_embedder)
            for i, block in enumerate(dit.blocks):
                name = f"blocks.{i}"
                wrap(stack, ("block.output", name), block)
                wrap(stack, ("ffn.output", name), block.ffn)
                wrap(stack, ("text_attn.output", name), block.cross_attn)
                wrap(stack, ("self_attn.output", name), block.attn, lambda result: result[0])
                speech = block.audio_cross_attn  # returns the first frame and the others
                wrap(stack, ("audio_attn.output", name), speech, lambda result: result[1])
            dit(**inputs)
        return seen

    return run


def on_card(inputs, wide=False):
    found = {}
    for name, value in inputs.items():
        if torch.is_tensor(value):
            value = value.cuda()
            value = value.float() if wide and value.is_floating_point() else value
        found[name] = value
    return found


def require_equal_bits(case, run, step, found):
    for (stream, block), value in found.items():
        published = case.run_tensor(run, stream, block, step).tensor
        same = value.dtype == published.dtype and torch.equal(value, published)
        assert same, (run, stream, block, step)


def test_streams_are_the_outputs_of_their_modules(made, dit, watch):
    case = released(made, 17)
    whole = {name for name in case.case.streams if name[0] not in fixtures.LOCAL}
    for step in fixtures.SWITCH:
        dit.set_lora_mix_step(step)
        found = watch(dit, on_card(case.dit_inputs(step)))
        assert found.keys() == whole
        require_equal_bits(case, "official", step, found)


def test_fp32_runs_on_the_published_inputs(made, dit, watch, profile_id):
    """Widen the loaded weights and the published inputs here, without the code of the runner."""
    case = released(made, 17)
    for module in (dit, *dit.lora_dict.values()):  # BF16 as loaded
        assert {x.dtype for x in module.parameters()} == {BF16}
        module.float().requires_grad_(False)

    for step in fixtures.SWITCH:
        dit.set_lora_mix_step(step)
        speech = case.dit_inputs(step)["audio_embs"]
        assert speech.dtype == torch.float32 and not torch.equal(speech, speech.to(BF16).float())
        with runner.fp32_environment(profile_id):
            found = watch(dit, on_card(case.dit_inputs(step), wide=True))
        require_equal_bits(case, "fp32", step, found)
        for i, block in enumerate(dit.blocks):
            name = f"blocks.{i}"
            inputs = case.block_inputs(name, step)
            time = inputs["timestep"]
            assert time.dtype == torch.float32 and not torch.equal(time, time.to(BF16).float())
            inputs = on_card(inputs, wide=True)
            leaves = [inputs[k].requires_grad_() for k in ("x", "text", "timestep", "audio")]
            with runner.fp32_environment(profile_id):
                output = block(
                    inputs["x"],
                    inputs["text"],
                    inputs["timestep"],
                    inputs["y_seqlen"],
                    inputs["latent_shape"],
                    num_cond_latents=inputs["num_cond_latents"],
                    audio_hidden_states=inputs["audio"],
                )
                gradient = case.output_gradient(name).cuda().float()
                grads = torch.autograd.grad(output, leaves, gradient)
            values = [x.detach().cpu() for x in (output, *grads)]
            local = [(stream, name) for stream in fixtures.LOCAL]
            require_equal_bits(case, "fp32", step, dict(zip(local, values)))


def test_gradient_stage_runs_the_recorded_block(made, tmp_path):
    """The two blocks are exchanged with their adapters, so every call looks right."""
    work = unfinished(made, tmp_path, 17, "*-blocks")
    kept = set(work.runs)

    def exchanged():
        dit = runner.load_dit(made / "weights", "cpu")
        dit.blocks = torch.nn.ModuleList(reversed(dit.blocks))
        name = "blocks___lorahyphen___{}"
        for network in dit.lora_dict.values():
            for lora in network.loras:
                old = int(name.format(1) in lora.lora_name)
                lora.lora_name = lora.lora_name.replace(name.format(old), name.format(1 - old))
        return dit

    def backward(*args):
        raise AssertionError("the backward runs")

    with patch.object(torch.autograd, "grad", backward):
        with refused("official/blocks.0/0: the block alone does not give the recorded output"):
            runner.run_gradients(exchanged, work)
    assert set(work.runs) == kept
    runner.run_gradients(lambda: runner.load_dit(made / "weights", "cpu"), work)
    assert fixtures.expected_runs(work.case) == work.runs.keys()


def test_small_model_end_to_end(made, entries):
    case = released(made, 17)
    assert len(case.runs) == 3 * (8 + 2 * 8)
    assert {(e.stream, e.block) for e in entries} == set(case.case.streams)
    assert len(entries) == 3 + 2 * 10 and all(len(e.inputs) == 8 for e in entries)
    for entry in entries:
        zero = entry.stream == "t_embedder.output"
        assert (entry.tier == "fp32_reduction") == zero, entry.entry_id
        print(f"{entry.stream} {entry.block}: {entry.measured_relative_l2:.2e}", end=", ")
        print(f"repeat {entry.repeat_relative_l2:.2e}")
    ids = [run.record.run_id for run in case.runs.values()]
    assert len(set(ids)) == len(ids)
    manifest = fixtures.CaseManifest(case.case, case.settings, case.trace, case.runs, case.tensors)
    official, repeat = (case.runs[f"{run}/model/2"] for run in ("official", "repeat"))
    content = repeat.record.to_dict()
    del content["digest"]
    flags = {**content["flags"], "cudnn_benchmark": True}
    for wrong, message in (
        (official, "have the same record"),
        (replace(repeat, record=type(repeat.record).seal(**{**content, "flags": flags})), "flags"),
        (replace(repeat, input_sha256=case.runs["official/model/3"].input_sha256), "other inputs"),
    ):
        with refused(message):
            replace(manifest, runs={**case.runs, "repeat/model/2": wrong})


def test_saved_inputs_reproduce_the_block(made, dit, entries, profile_id):
    """The official block fed from the public files, with each wrong input."""
    case, name, step = released(made, 17), "blocks.1", 4
    dit.set_lora_mix_step(step)
    limits = {e.stream: e.limits for e in entries if e.block == name}
    recorded = {s: case.run_tensor("official", s, name, step).tensor for s in fixtures.LOCAL}

    def run(inputs, gradient):
        inputs = runner._move(inputs, "cuda")
        return runner.official_gradients(dit.blocks[1], inputs, gradient.cuda(), profile_id)[0]

    def distances(outputs):
        assert outputs.keys() == recorded.keys()
        found = {}
        for stream, value in outputs.items():
            metrics = measure_fixture(value, recorded[stream], stream=stream, boundary="4")
            found[stream] = metrics.within_limits(replace(limits[stream], approved=True))
        return found

    inputs, gradient = case.block_inputs(name, step), case.output_gradient(name)
    outputs = run(inputs, gradient)
    assert torch.equal(outputs["local.block.output"], recorded["local.block.output"])
    same = case.run_tensor("official", "block.output", name, step).tensor
    assert torch.equal(same, recorded["local.block.output"])
    assert all(distances(outputs).values())
    for wrong in (case.block_inputs(name, 3), case.block_inputs("blocks.0", step)):
        for role in ("x", "timestep"):
            if torch.equal(wrong[role], inputs[role]):
                continue
            assert not distances(run({**inputs, role: wrong[role]}, gradient))["local.block.output"]
    second = runner.make_output_gradient(5, gradient.shape)
    found = distances(run(inputs, second))
    assert found.pop("local.block.output") and not any(found.values())
    layer = dit.lora_dict["opsd"].loras[0].lora_up.weight.requires_grad_()  # as row 27 will ask
    arguments = (runner._move(inputs, "cuda"), gradient.cuda(), profile_id)
    index = int("blocks___lorahyphen___1" in dit.lora_dict["opsd"].loras[0].lora_name)
    grads, _ = runner.official_gradients(dit.blocks[index], *arguments, {"up": layer})
    assert grads.keys() == {*recorded, "grad.up"} and grads["grad.up"].any()
    layer.requires_grad_(False)
    with refused("a parameter is named as an input"):
        runner.official_gradients(dit.blocks[1], *arguments, {"x": layer})


def test_held_out_seed_in_the_strict_environment(made, dit, entries, profile_id):
    """The official code with strict flags stands in for the native run of a later row."""
    case = released(made, 42)
    passed = 0
    where = dict(profile_id=profile_id, fixture_version="small.v1")

    def call(step, phase_step, part, **changes):
        dit.set_lora_mix_step(phase_step)
        adapter = runner.active_adapter(dit)
        with strict_environment(profile_id), torch.no_grad():
            if part == "model":
                inputs, layouts = case.dit_inputs(step) | changes, fixtures.DIT_LAYOUTS
                digest = fixtures.input_sha256(inputs, layouts, adapter)
                wide = runner._move(inputs, "cuda")
                outputs = runner.record_dit(dit, (0, 1), profile_id, lambda: dit(**wide))[1]
                return outputs, digest
            inputs, gradient = case.block_inputs(part, step) | changes, case.output_gradient(part)
            whole = {**inputs, "output_gradient": gradient}
            digest = fixtures.input_sha256(whole, fixtures.BLOCK_LAYOUTS, adapter)
            arguments = runner._move(inputs, "cuda"), gradient.cuda(), profile_id
            outputs, _ = runner.official_gradients(dit.blocks[int(part[-1])], *arguments)
            return {(stream, part): x for stream, x in outputs.items()}, digest

    def verdict(value, digest, name, step):
        official = case.run_tensor("official", *name, step)
        fp32 = (
            case.run_tensor("fp32", *name, step)
            if f"fp32/{'/'.join(name)}/{step}" in case.tensors
            else None
        )
        native = RunTensor(value, "native", "ai2v-seed42", digest)
        stream, block = name
        return grade(
            entries,
            native,
            official,
            stream=stream,
            block=block,
            boundary=f"step{step}",
            fp32=fp32,
            **where,
        )

    for step in fixtures.SWITCH:
        for part in ("model", "blocks.0", "blocks.1"):
            outputs, digest = call(step, step, part)
            for name, value in outputs.items():
                assert verdict(value, digest, name, step), name
                passed += 1
                for factor in (0, 0.5, 1.1):
                    wrong = (value.float() * factor).to(value.dtype)
                    assert not verdict(wrong, digest, name, step), (name, factor)
            other, wrong_digest = call(step, 7 - step, part)  # the other adapter
            name = ("prediction", "model") if part == "model" else ("local.block.output", part)
            with refused("differ in input_sha256"):
                verdict(other[name], wrong_digest, name, step)
            assert not verdict(other[name], digest, name, step), "the other adapter passes"
    # Height and width swapped can stay within the limits, so only the digest can refuse it.
    shape = case.settings["block"]["latent_shape"]
    changed, digest = call(3, 3, "blocks.0", latent_shape=(shape[0], shape[2], shape[1]))
    with refused("differ in input_sha256"):
        verdict(changed["grad.x", "blocks.0"], digest, ("grad.x", "blocks.0"), 3)
    assert passed == 2 * len(entries)
    print(f"{passed} comparisons on seed 42 passed")


@pytest.mark.parametrize(
    "mistake, message",
    [
        ("none", None),
        ("inputs in BF16", "got .'bfloat16'. inside the FP32 run"),
        ("PyTorch attention", "needs fp32_attention"),
        ("inputs not rounded", "hidden_states was not rounded"),
        ("adapters not rounded", "lora_up.weight was not rounded"),
        ("adapters at step 0", "step 4 with dmd: not the call of the official run"),
    ],
)
def test_wrong_fp32_run(made, dit, tmp_path, mistake, message):
    work = unfinished(made, tmp_path, 1337, "fp32-model")
    select, move, scope = dit.set_lora_mix_step, runner._move, nullcontext()
    if mistake == "inputs in BF16":
        scope = patch.object(runner, "_move", lambda inputs, device, dtype: move(inputs, device))
    elif mistake == "inputs not rounded":

        def shifted(inputs, *to):
            wide = move(inputs, *to)
            return {**wide, "hidden_states": wide["hidden_states"] + 1e-4}

        scope = patch.object(runner, "_move", shifted)
    elif mistake == "PyTorch attention":

        def attention(q, k, v, **unused):
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
            return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)

        scope = patch.object(runner, "fp32_attention", attention)
    elif mistake == "adapters at step 0":
        scope = patch.object(dit, "set_lora_mix_step", lambda step: select(0))
    elif mistake == "adapters not rounded":
        dit.float()
        dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=4)
        dit.lora_dict["opsd"].loras[0].lora_up.weight.data += 1e-4
    with scope, refused(message) if message else nullcontext():
        runner.run_fp32(lambda: dit, work)
    assert message or fixtures.expected_runs(work.case) <= work.runs.keys()


def test_second_run_with_other_inputs(made, tmp_path, capsys):
    """From the first other input on, the second run starts from the recorded ones."""
    work, count = unfinished(made, tmp_path, 17, "repeat-model"), []
    pipe, profile = runner.load_pipeline(made / "weights")
    runner.generate(pipe, profile, work)  # a used pipeline has the prompt in its cache

    def must_not_load():
        raise AssertionError("loaded the weights before the check")

    def disturb(module, args, result):
        count.append(None)
        return result + 0.25 if len(count) == 3 else None

    recorded = work.dit_inputs
    with pipe.dit.register_forward_hook(disturb):
        with patch.object(work, "dit_inputs", lambda step: recorded(min(step, 6))):
            with refused("the recorded inputs do not give their digest"):
                runner.run_official(lambda: (pipe, profile), work, "repeat")
        assert "repeat/model/7" not in work.runs
        count.clear()
        runner.run_official(lambda: (pipe, profile), work, "repeat")
    assert "in ['steps'], DiT inputs at steps [3, 4, 5, 6, 7]" in capsys.readouterr().out
    assert fixtures.expected_runs(work.case) <= work.runs.keys()
    fixtures.check_runs(work.runs, 2)
    with refused("is held out and needs no second run"):
        other = unfinished(made, tmp_path / "b", 42, "none")
        runner.run_official(must_not_load, other, "repeat")
    with refused("has its official run"):
        runner.run_official(must_not_load, work, "official")
    work.trace = None
    with refused("holds an unfinished official run"):
        runner.run_official(must_not_load, work, "official")


def test_loudness_norm_is_refused(made, tmp_path):
    pipe, profile = runner.load_pipeline(made / "weights")
    shutil.copytree(made / "sources", tmp_path / "sources")
    work = runner.WorkCase(tmp_path, released(made, 17).case)
    speech = pipe.get_audio_embedding_whisper

    def loud(*args, **kwargs):
        return speech(*args, **{**kwargs, "use_loudness_norm": True})  # the pinned default

    with patch.object(pipe, "get_audio_embedding_whisper", loud):
        with refused("without loudness normalization"):
            runner.run_official(lambda: (pipe, profile), work, "official")
    assert not work.runs
    for stage in (runner.run_fp32, runner.run_gradients):
        with refused("run --stage official --run a"):
            stage(None, work)
