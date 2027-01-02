# SPDX-License-Identifier: Apache-2.0
"""CPU evidence for the Miles GLM-5.4 BF16 recipe (RFC #1388, row 02)."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

IMAGE = "radixark/miles:glm-5.4"
INDEX = "sha256:240e81d9ff9f3f2389f3ff8636b00e76d7e402c5563f1324b1a4bc14e5ca9e99"
AMD64 = "sha256:aeab9ff9ce00a1dcebb5f767c69eb1bf8ba8d6f6290abc60c3cde8c3f51348cd"
CHECKOUTS = {
    "root/miles": ("refs/heads/glm-5.4", "a0fd881a736c5ee275cf72ba1e3a1c54997fd308"),
    "root/Megatron-LM": (None, "42fd63693b7d9012c0d0bb80f5ec85553f6f2ead"),
    "sgl-workspace/sglang": (None, "9f36269954fef60ae53dccdc50d7008461ac9096"),
}
BF16_CONFIG = "ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0"
SPEC = ["miles_plugins.models.glm_loop.glm_loop", "get_glm_loop_spec"]
FULL = "GLM-5.4"
REDUCED = "GLM-5.4-15layer-16experts-bf16"


def _check_file(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = "sha256:" + digest.hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {actual}")


def _checkout_refs(layers: list[Path]) -> dict:
    # These four pinned layers contain the three git checkouts and a final build check.
    # Read only the expected regular files. Never extract an image into the host filesystem.
    names = {f"{root}/.git/HEAD" for root in CHECKOUTS}
    names.update(f"{root}/.git/{ref}" for root, (ref, _) in CHECKOUTS.items() if ref)
    files = {}
    for path in layers:
        with tarfile.open(path, "r|*") as archive:
            for entry in archive:
                name = entry.name.removeprefix("./")
                if name in names and entry.isfile():
                    files[name] = archive.extractfile(entry).read(256).decode().strip()

    result = {}
    for root, (branch, expected) in CHECKOUTS.items():
        head = files.get(f"{root}/.git/HEAD")
        if branch and head != f"ref: {branch}":
            raise ValueError(f"{root}: unexpected HEAD {head!r}")
        revision = files.get(f"{root}/.git/{branch}") if branch else head
        if revision != expected:
            raise ValueError(f"{root}: expected {expected}, got {revision}")
        result[root] = {"ref": branch, "commit": revision}
    return result


def image_snapshot(directory: Path) -> dict:
    """Verify original OCI bytes before parsing any layer of the pinned amd64 image."""
    index, manifest = directory / "index.json", directory / "amd64.json"
    _check_file(index, INDEX)
    platforms = [
        item["digest"]
        for item in json.loads(index.read_bytes())["manifests"]
        if item["platform"]["os"] == "linux" and item["platform"]["architecture"] == "amd64"
    ]
    if platforms != [AMD64]:
        raise ValueError(f"unexpected linux/amd64 descriptors: {platforms}")
    _check_file(manifest, AMD64)
    layers = []
    descriptors = json.loads(manifest.read_bytes())["layers"]
    for number in range(121, 125):
        path = directory / f"{number}.tar.gz"
        _check_file(path, descriptors[number]["digest"])
        layers.append(path)
    return dict(image=IMAGE, index=INDEX, linux_amd64=AMD64, checkouts=_checkout_refs(layers))


def _option(tokens: list[str], name: str, count: int = 1) -> list[str]:
    flag = "--" + name
    if tokens.count(flag) != 1 or any(t.startswith(flag + "=") for t in tokens):
        raise ValueError(f"expected exactly one {flag}")
    start = tokens.index(flag) + 1
    values = tokens[start : start + count]
    if len(values) != count or any(v.startswith("--") for v in values):
        raise ValueError(f"missing value for {flag}")
    return values


def recipe_snapshot(model: str, tokens: list[str]) -> dict:
    """Validate an allowlist. Raw train arguments may contain credentials."""
    slots, experts, nodes, ep, engine, segment = {
        FULL: (106, 256, 4, 32, 32, "32gb"),
        REDUCED: (19, 16, 1, 8, 2, "16gb"),
    }[model]
    expected = {
        "num-layers": slots,
        "num-experts": experts,
        "actor-num-nodes": nodes,
        "actor-num-gpus-per-node": 8,
        "tensor-model-parallel-size": 2,
        "pipeline-model-parallel-size": 1,
        "context-parallel-size": 4,
        "expert-model-parallel-size": ep,
        "rollout-num-gpus-per-engine": engine,
        "sglang-attn-dp-size": engine,
        "sglang-ep-size": engine,
        "sglang-dsa-topk-backend": "flashinfer",
        "sglang-lora-backend": "triton",
        "sglang-router-policy": "consistent_hashing",
        "lora-rank": 16,
        "lora-alpha": 32,
        "advantage-estimator": "grpo",
        "rm-type": "deepscaler",
        "rollout-temperature": 1,
        "object-store-backend": "mooncake",
    }
    if model == FULL:
        expected["sglang-kv-cache-dtype"] = "bfloat16"
    elif any(t.split("=", 1)[0] == "--sglang-kv-cache-dtype" for t in tokens):
        raise ValueError("expected the reduced KV dtype to be unspecified")

    for name, value in expected.items():
        if _option(tokens, name) != [str(value)]:
            raise ValueError(f"unexpected --{name}, expected {value}")
    if _option(tokens, "spec", 2) != SPEC or any(
        t.split("=", 1)[0] == "--megatron-to-hf-mode" for t in tokens
    ):
        raise ValueError("expected Miles raw Megatron GLM loop spec")
    for flag in (
        "sequence-parallel",
        "allgather-cp",
        "use-rollout-routing-replay",
        "check-lora-weight-equal",
        "use-output-store",
        "colocate",
    ):
        _option(tokens, flag, 0)
        expected[flag] = True
    checkpoint = _option(tokens, "hf-checkpoint")[0]
    if checkpoint != _option(tokens, "ref-load")[0]:
        raise ValueError("trainer and engine checkpoints differ")
    if Path(checkpoint).name != ("GLM-5.4-BF16" if model == FULL else REDUCED):
        raise ValueError("unexpected BF16 checkpoint")
    store = json.loads(_option(tokens, "mooncake-store-init-kwargs")[0])
    store_fields = {
        "protocol": "tcp",
        "global_segment_size": segment,
        "local_buffer_size": "2gb",
        "master_server_address": "127.0.0.1:50051",
    }
    if any(store.get(key) != value for key, value in store_fields.items()):
        raise ValueError("unexpected Mooncake configuration")
    return {
        **expected,
        "spec": SPEC,
        "hf-checkpoint": checkpoint,
        "sglang-kv-cache-dtype": expected.get("sglang-kv-cache-dtype"),
        "target-modules": _option(tokens, "target-modules")[0].split(","),
        "prompt-data": _option(tokens, "prompt-data")[0],
        "mooncake": store_fields,
    }


def launcher_snapshot() -> dict:
    from miles.utils.external_utils.model_args_utils import load_model_args

    from scripts import run_glm_loop_754b_lora as recipe

    result = {}
    for model in (REDUCED, FULL):
        args = recipe.ScriptArgs(model_name=model, hardware="H200", run_id="snapshot")
        with patch.object(recipe.ScriptArgs, "create_backend") as backend:
            recipe._train(args)
            submit = backend.return_value.execute_train
            submit.assert_called_once()
            kwargs = submit.call_args.kwargs
        tokens = shlex.split(load_model_args(kwargs["megatron_model_type"]))
        result[model] = recipe_snapshot(model, tokens + shlex.split(kwargs["train_args"]))
    return result


def _config(path: Path):
    if path.name != "config.json":
        raise ValueError("expected the checkpoint's config.json")
    _check_file(path, "sha256:" + BF16_CONFIG)
    from miles.utils.hf_utils.config import load_hf_config
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

    text = load_hf_config(str(path.parent), trust_remote_code=False).text_config
    return text, resolve_glm_loop_layout(text)


def sglang_snapshot(path: Path) -> dict:
    from sglang.srt.layers.logprob_processor import InputLogprobProcessor, OutputLogprobProcessor
    from sglang.srt.models.glm_loop import GlmLoopForConditionalGeneration as Model

    _, layout = _config(path)
    owner = SimpleNamespace(loop_layout=layout)
    slots = [Model.get_lora_layer_slots(owner, i) for i in range(layout.physical_layers)]
    if len(slots) != 78 or slots[26] != (26, 54) or slots[54] != (82,):
        raise ValueError("unexpected physical layer to LoRA slot mapping")
    if sorted(i for group in slots for i in group) != list(range(106)):
        raise ValueError("LoRA slots must cover the decoder exactly once")
    for physical, group in enumerate(slots):
        if any(layout.effective_to_physical[i] != physical for i in group):
            raise ValueError(f"incorrect LoRA mapping for physical layer {physical}")
    hooks = [
        Model.rebind_shared_parameters,
        InputLogprobProcessor._forward_by_chunk,
        OutputLogprobProcessor.compute_logprobs,
    ]
    return {
        "lora_slots": slots,
        "hooks": [fn.__qualname__ for fn in hooks],
        "server_started": False,
    }


def megatron_guards(path: Path) -> dict:
    from miles_plugins.models.glm_loop.glm_loop import _validate_loop_training_config
    from miles_plugins.models.glm_loop.loop_region import GlmLoopRegion

    text, layout = _config(path)
    region = GlmLoopRegion(layout, text.indexer_types, text.index_topk, text.loop_swa_window)
    if len(region.topk_source_slots) != 78 or len(layout.alias_pairs) != 28:
        raise ValueError("incomplete first-visit index sources or alias pairs")
    for later, first in layout.alias_pairs:
        if region.later_cycle_offset(later) != region.first_cycle_offset(first):
            raise ValueError(f"unpaired loop slots: {later}, {first}")
    valid = dict(
        pipeline_model_parallel_size=1,
        context_parallel_size=4,
        fp8=None,
        fp4=None,
        num_layers=106,
        moe_layer_freq=[0] * 3 + [1] * 103,
    )
    _validate_loop_training_config(SimpleNamespace(**valid), text, layout, allgather_cp=True)
    rejected = []
    for name, change, reason in (
        ("pp2", {"pipeline_model_parallel_size": 2}, "pipeline parallelism"),
        ("cp_without_allgather", {}, "--allgather-cp"),
        ("fp8", {"fp8": "e4m3"}, "fp8/fp4"),
        ("fp4", {"fp4": "nvfp4"}, "fp8/fp4"),
        ("physical_count", {"num_layers": 78}, "106 effective slots"),
        ("extra_dense", {"moe_layer_freq": [0] * 4 + [1] * 102}, "--moe-layer-freq"),
    ):
        try:
            _validate_loop_training_config(
                SimpleNamespace(**(valid | change)),
                text,
                layout,
                allgather_cp=name != "cp_without_allgather",
            )
        except ValueError as exc:
            if reason not in str(exc):
                raise
            rejected.append(name)
        else:
            raise ValueError(f"Miles accepted invalid configuration: {name}")
    return {
        "rejected": rejected,
        "config_sha256": BF16_CONFIG,
        "boundaries": layout.region_boundaries,
        "first_visit_index_sources": region.topk_source_slots,
        "alias_pairs": layout.alias_pairs,
    }


def megatron_spec(path: Path) -> dict:
    import torch
    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine import HAVE_TE
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from miles_plugins.models.glm_loop.attention import GlmLoopDSASelfAttention
    from miles_plugins.models.glm_loop.glm_loop import get_glm_loop_spec
    from miles_plugins.models.glm_loop.layers import GlmLoopAliasLayer, GlmLoopTransformerLayer

    text, layout = _config(path)
    if not HAVE_TE:
        raise ImportError("Megatron requires Transformer Engine for get_glm_loop_spec")
    config = MLATransformerConfig(
        num_layers=layout.effective_layers,
        hidden_size=text.hidden_size,
        ffn_hidden_size=text.intermediate_size,
        num_attention_heads=text.num_attention_heads,
        moe_ffn_hidden_size=text.moe_intermediate_size,
        num_moe_experts=text.n_routed_experts,
        moe_router_topk=text.num_experts_per_tok,
        moe_router_dtype="fp32",
        moe_layer_freq=[int(kind == "sparse") for kind in text.mlp_layer_types],
        q_lora_rank=text.q_lora_rank,
        kv_lora_rank=text.kv_lora_rank,
        qk_head_dim=text.qk_nope_head_dim,
        v_head_dim=text.v_head_dim,
        qk_pos_emb_head_dim=text.qk_rope_head_dim,
        qk_layernorm=True,
        add_bias_linear=False,
        gated_linear_unit=True,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    args = SimpleNamespace(
        hf_checkpoint=str(path.parent), allgather_cp=True, miles_dsa_topk_backend="triton"
    )
    # The native spec builder asks for a pipeline rank even at PP=1.
    # Supply that single rank only for this call, without starting a process group.
    with patch.object(parallel_state, "get_pipeline_model_parallel_rank", return_value=0):
        layers = get_glm_loop_spec(args, config, None).layer_specs
    expected = [GlmLoopAliasLayer if 54 <= i < 82 else GlmLoopTransformerLayer for i in range(106)]
    if [layer.module for layer in layers] != expected:
        raise ValueError("unexpected GLM loop layer classes")
    region = layers[0].params["loop_region"]
    if region is None or any(layer.params["loop_region"] is not region for layer in layers):
        raise ValueError("GLM slots do not share the same loop region")
    for layer in layers:
        if layer.module is GlmLoopTransformerLayer:
            attention = layer.submodules.self_attention
            if (
                attention.module is not GlmLoopDSASelfAttention
                or attention.params["loop_region"] is not region
            ):
                raise ValueError("unexpected GLM loop attention spec")
    if not config.disable_parameter_transpose_cache:
        raise ValueError("the shared-weight gradient overwrite guard is disabled")
    return {
        "layer_specs": len(layers),
        "attention": GlmLoopDSASelfAttention.__name__,
        "aliases": 28,
        "weights_loaded": False,
        "simulated_pp_rank": 0,
    }


def mooncake_snapshot() -> dict:
    from miles.utils import object_store

    object_store._check_mooncake_available()
    return {
        "structured_api": object_store.MooncakeBundleTransfer.__name__,
        "version": metadata.version("mooncake-transfer-engine"),
        "store_started": False,
    }


def _git(directory: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def installed_sources() -> dict:
    """Identify the modules actually imported. Wheel versions alone do not identify Git HEAD."""
    import torch

    expected = {
        "miles": CHECKOUTS["root/miles"][1],
        "sglang": CHECKOUTS["sgl-workspace/sglang"][1],
        "megatron.core": CHECKOUTS["root/Megatron-LM"][1],
    }
    records = {}
    for module, dist in (
        ("miles", "miles"),
        ("sglang", "sglang"),
        ("megatron.core", "megatron-core"),
        ("transformer_engine", "transformer-engine"),
        ("verl", "verl"),
    ):
        origin = getattr(sys.modules.get(module), "__file__", None)
        commit = branch = version = None
        if origin:
            path = Path(origin).resolve()
            if _git(path.parent, "ls-files", "--error-unmatch", path.name):
                commit = _git(path.parent, "rev-parse", "HEAD")
                branch = _git(path.parent, "symbolic-ref", "-q", "--short", "HEAD")
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
        records[module] = dict(
            import_path=origin,
            commit=commit,
            branch=branch,
            distribution_version=version,
            matches_image_commit=(
                commit == expected[module] if commit and module in expected else None
            ),
        )
    return dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        modules=records,
    )


def verl_snapshot(root: Path) -> dict:
    """A bounded, case-insensitive source search, independent of runtime support."""
    files = sorted((root / "verl").rglob("*.py"))
    if not files:
        raise ValueError("no verl Python sources")
    pattern = r"glm[_-]?loop|glm[-_]?5[.-]?4"
    hits = [str(p.relative_to(root)) for p in files if re.search(pattern, p.read_text(), re.I)]
    return dict(
        commit=_git(root, "rev-parse", "HEAD") if (root / ".git").exists() else None,
        pattern=pattern,
        python_files=len(files),
        hits=hits,
        runtime_tested=False,
    )
