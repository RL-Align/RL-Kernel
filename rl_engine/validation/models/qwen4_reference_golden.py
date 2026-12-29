# SPDX-License-Identifier: Apache-2.0
"""QW4-03: unsharded VeOmni text reference for QW4-29 and QW4-31."""

from __future__ import annotations

import json
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from rl_engine.integrations.qwen4.verl_veomni.registration import (
    VeOmniBringupConfig,
    adapt_qwen4_moe_config_dict,
    prepare_qwen4_veomni_model,
)
from rl_engine.models.qwen4 import checkpoint
from rl_engine.models.qwen4.spec import LAYER_TYPES, REVISIONS
from rl_engine.runtime.provenance.identity import stable_operator_path

VEOMNI_REVISION = "3336c403bc86e68927bbc1259571402333e0facb"
VERL_COMPAT_REVISION = "64aef647d08113b2dc3643624ec916dbf025926d"
MODELING_SHA256 = "3a17618f015ddfd9818c40a516c83391931b1e72596248c9556c19a55549bcc5"
PREFIX = "model.language_model."


def text_keys(index, depth):
    """Keep the released names, including the untied head and final HC mixer."""
    if type(depth) is not int or depth not in (4, 40):
        raise ValueError("expected 4 or 40 layers")
    prefixes = tuple(f"{PREFIX}layers.{i}." for i in range(depth))
    return {
        name: file
        for name, file in index.items()
        if name == "lm_head.weight"
        or name.startswith(PREFIX)
        and (not name.startswith(PREFIX + "layers.") or name.startswith(prefixes))
    }


def build_meta(config, depth):
    """Use VeOmni's native text stack. Never construct vision, MTP or dense random weights."""
    from transformers import Qwen4ExpTextConfig
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.configuration_base import as_veomni_config
    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling

    if sha256(Path(modeling.__file__).read_bytes()).hexdigest() != MODELING_SHA256:
        raise ValueError(f"expected VeOmni modeling source at {VEOMNI_REVISION}")
    data = adapt_qwen4_moe_config_dict(config)["text_config"]
    if depth not in (4, 40) or tuple(data["layer_types"][:depth]) != LAYER_TYPES[:depth]:
        raise ValueError("unexpected Qwen4 layer schedule")
    data.update(num_hidden_layers=depth, layer_types=data["layer_types"][:depth], use_cache=False)
    cfg = Qwen4ExpTextConfig.from_dict(data)
    ops = OpsImplementationConfig(
        **{
            f.name: "none" if f.name == "kv_round_implementation" else "eager"
            for f in fields(OpsImplementationConfig)
            if f.name.endswith("_implementation")
        }
    )
    as_veomni_config(cfg, validate=False)._set_ops_implementation(ops)
    # Transformers 5.16 canonicalizes QSA to qwen_sparse_attention. VeOmni checks
    # the released spelling when preparing shared QSA metadata.
    cfg.layer_types = list(data["layer_types"])
    with torch.device("meta"):
        decoder = modeling.Qwen4ExpTextModel(cfg)
        head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    # Non-persistent RoPE constants are absent from HF. Keep the native FP32 frequencies.
    decoder.rotary_emb = modeling.Qwen4ExpTextRotaryEmbedding(cfg)
    return VeOmniReference(decoder, head)


class VeOmniReference(nn.Module):
    """Return live graph edges for QW4-31. Each call owns its hooks and trace."""

    def __init__(self, decoder, head):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = decoder
        self.lm_head = head

    @property
    def decoder(self):
        return self.model.language_model

    def prepare(self):
        receipt, hooks = prepare_qwen4_veomni_model(self, VeOmniBringupConfig())
        cfg = self.decoder.config
        if (
            receipt.frozen_ple_param_count != cfg.split_ngram_parts
            or receipt.hooked_qsa_layer_count != len(self.decoder.layers) // 4
            or [i for i, layer in enumerate(self.decoder.layers) if layer.ple is not None] != [1]
        ):
            raise ValueError("unexpected PLE or QSA inventory")
        for _, hook in hooks:
            # Independent QW4-07 math, even when candidate CUDA kernels are installed.
            hook.prefer_qw4_21 = False
        self.frozen = receipt.frozen_ple_params
        self.unused = frozenset(
            f"param.{PREFIX}layers.{i}.self_attn.indexer.{leaf}.weight"
            for i in range(3, len(self.decoder.layers), 4)
            for leaf in ("index_qk_proj", "q_layernorm", "k_layernorm")
        )
        return self.eval()

    def forward(self, tokens):
        if tokens.ndim != 1 or tokens.numel() < 2 or tokens.dtype != torch.long:
            raise ValueError("expected one unpadded int64 token sequence")
        trace = {}

        def save(name, value):
            if name in trace or not value.requires_grad:
                raise ValueError(f"duplicate or detached boundary {name}")
            trace[name] = value

        with ExitStack() as hooks:

            def watch(module, name, first=False):
                def observe(_, args, output):
                    save(name, output[0] if first else output)

                hooks.callback(module.register_forward_hook(observe).remove)

            def watch_kv(module, name):
                def observe(_, args, output):
                    for side, before, after in zip(("k", "v"), args, output, strict=True):
                        save(name + side + "_in", before)
                        save(name + side + "_out", after)

                hooks.callback(module.register_forward_hook(observe).remove)

            for i, layer in enumerate(self.decoder.layers):
                prefix = f"layers.{i}."
                if layer.ple is not None:

                    def residual(_, args, name=prefix + "ple"):
                        save(name, args[0])

                    hooks.callback(
                        layer.attn_hyper_connection.register_forward_pre_hook(residual).remove
                    )
                watch(layer.attn_hyper_connection, prefix + "hc_attention", True)
                if layer.layer_type == "linear_attention":
                    watch(layer.linear_attn, prefix + "gdn")
                else:
                    watch_kv(layer.self_attn.kv_fp4_fake_quant, prefix + "qsa.")
                    watch(layer.self_attn, prefix + "qsa", True)
                watch(layer.mlp_hyper_connection, prefix + "hc_moe", True)
                watch(layer.mlp, prefix + "moe")
            hidden = self.decoder(input_ids=tokens[None], use_cache=False).last_hidden_state
            return self.lm_head(hidden)[0], trace


def _host_lookup(embedding):
    """Move only frozen row reads to host. Hashing and all projections stay on CUDA."""
    local = embedding._lookup_local_rows

    def lookup(shard_ids, row_ids, output_dtype=None):
        result = local(shard_ids.cpu(), row_ids.cpu(), output_dtype=output_dtype)
        return result.to(shard_ids.device)

    embedding._lookup_local_rows = lookup


def install_weights(model, keys, read, device, *, host_ple=False):
    """Read one tensor at a time into meta slots. The caller owns file verification."""
    slots = model.state_dict()
    if set(keys) != set(slots):
        raise ValueError(f"checkpoint/model inventory mismatch: {sorted(set(keys)^set(slots))}")
    embedding = model.decoder.layers[1].ple.ple_embedding
    for name, slot in slots.items():
        value = read(name)
        dtype = torch.bfloat16 if slot.is_floating_point() else slot.dtype
        if value.dtype != dtype:
            raise ValueError(f"{name}: expected {dtype}")
        table = ".ngram_embedding.shard_" in name
        if table:
            rows = embedding.rows_per_checkpoint_shard
            if value.shape != (rows, slot.size(1)) or rows > slot.size(0):
                raise ValueError(f"{name}: invalid PLE rows")
            value = nn.functional.pad(value, (0, 0, 0, slot.size(0) - rows))
        if value.shape != slot.shape:
            raise ValueError(f"{name}: unexpected shape {value.shape}")
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        attr = name.rsplit(".", 1)[1]
        value = value.to("cpu" if table and host_ple else device)
        if isinstance(getattr(parent, attr), nn.Parameter):
            value = nn.Parameter(value)
        setattr(parent, attr, value)
    if host_ple:
        _host_lookup(embedding)
    model.decoder.rotary_emb.to(device)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("uninitialized model tensor")
    return model.prepare()


def load_reference(root: Path, depth: int, *, host_ple=False):
    from safetensors import safe_open

    verified = checkpoint.verify_files(root, workers=8)
    keys = text_keys(checkpoint._weight_map(root), depth)
    model = build_meta(json.loads((root / "config.json").read_bytes()), depth)
    with ExitStack() as stack:
        files = {
            f: stack.enter_context(safe_open(root / f, framework="pt", device="cpu"))
            for f in set(keys.values())
        }
        install_weights(
            model, keys, lambda k: files[keys[k]].get_tensor(k), "cuda", host_ple=host_ple
        )
    return model, verified


def capture_forward(model, tokens, weight_hash, revision=REVISIONS["huggingface"]):
    """Use the optional QW4-02 and QW4-29 interfaces without vendoring either PR."""
    from rl_engine.runtime.provenance import qwen4_trace as api
    from rl_engine.validation.models.qwen4_veomni_trace import trace_veomni_forward

    backend = tokens.device.type
    if backend != "cuda" and revision == REVISIONS["huggingface"]:
        raise ValueError("official reference capture requires CUDA")
    header = api.RuntimeProvenance(
        checkpoint_revision=revision,
        weight_hash=weight_hash,
        requested_backend=backend,
        actual_backend=backend,
        kernel_schedule_id="veomni-eager-single-sequence",
        accumulator_dtype="float32",
        quant_scale_rounding_id=VeOmniBringupConfig().kv_recipe_id,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_placement=model.get_parameter(model.frozen[0]).device.type,
        ple_dtype="bfloat16",
        split_policy="unsharded",
        topology=api.Topology(1, 1, 1, 1, 1),
        fallback_state=False,
        num_layers=len(model.decoder.layers),
    )

    def metadata(module, index, stage):
        return dict(
            requested_backend=backend,
            actual_backend=backend,
            kernel_id=stable_operator_path(module),
            fallback_used=False,
            accumulation_dtype=header.accumulator_dtype,
            schedule_id=header.kernel_schedule_id,
            split_policy=header.split_policy,
            weight_hash=weight_hash,
        )

    return trace_veomni_forward(
        api,
        model.decoder,
        model.lm_head,
        tokens,
        header=header,
        metadata=metadata,
        route_digest=lambda i, ids: api.hash_tensor(ids.sort(dim=-1).values),
        capture_eager_gdn=True,
        qsa_kv_backend="standalone_pytorch",
    )


def request(length):
    """QW4-31 short prompt with the unscored final position removed from the VJP."""
    if type(length) is not int or length not in (11, 33):
        raise ValueError("expected 11 or 33 tokens")
    ids = torch.tensor([1, 4, 2, 9, 7, 3, 4, 2, 5, 6, 7]).repeat(length // 11)
    seed = torch.linspace(-0.3, 0.5, 11, dtype=torch.float32).repeat(length // 11)[:-1]
    return ids, seed


def capture_backward(model, tokens, seed, trace, sink):
    """Stream final parameter gradients. Retain only small boundary gradients for STE checks."""
    from rl_engine.runtime.provenance import qwen4_trace as api

    if (
        seed.shape != tokens[1:].shape
        or seed.dtype != torch.float32
        or not torch.isfinite(seed).all()
    ):
        raise ValueError("expected one finite FP32 cotangent per next-token score")
    if not torch.count_nonzero(seed) or not torch.is_grad_enabled():
        raise ValueError("expected a nonzero VJP with gradients enabled")
    params = dict(model.named_parameters())
    frozen = {k for k, p in params.items() if not p.requires_grad}
    expected = {"param." + k for k, p in params.items() if p.requires_grad}
    if frozen != set(model.frozen) or not model.unused <= expected:
        raise ValueError("invalid PLE or indexer inventory")
    if any(p.grad is not None for p in params.values()):
        raise ValueError("expected fresh parameters")
    versions = [(t, t._version) for t in (*model.parameters(), *model.buffers())]
    seen = set()

    def export(name, param):
        if name in seen or name in model.unused:
            raise ValueError(f"{name}: duplicate or unexpected gradient")
        seen.add(name)
        grad = param.grad.detach().cpu()
        param.grad = None
        for chunk in grad.reshape(-1).split(1 << 22):
            if not torch.isfinite(chunk).all():
                raise ValueError(f"{name}: non-finite gradient")
        sink(name, grad)

    with ExitStack() as hooks:
        for key, param in params.items():
            if param.requires_grad:
                handle = param.register_post_accumulate_grad_hook(
                    lambda p, name="param." + key: export(name, p)
                )
                hooks.callback(handle.remove)
        logits, edges = model(tokens)
        if (
            api.hash_tensor(tokens) != trace.records[0].tensor_hash
            or api.hash_tensor(logits) != trace.records[-2].tensor_hash
        ):
            raise ValueError("backward request or logits differ from forward trace")
        scores = logits[:-1].float().log_softmax(-1).gather(1, tokens[1:, None]).squeeze(1)
        if api.hash_tensor(scores) != trace.records[-1].tensor_hash:
            raise ValueError("selected scores differ from forward trace")
        depth = len(model.decoder.layers)
        if len(edges) != 5 * depth + 1 or len(set(map(id, edges.values()))) != len(edges):
            raise ValueError("missing or aliased boundary")
        for name, value in edges.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"{name}: non-finite activation")
            value.retain_grad()
        scores.backward(seed.to(scores.device))
    if seen != expected - model.unused:
        raise ValueError(f"missing gradients: {sorted(expected-model.unused-seen)}")
    if any(t._version != v for t, v in versions) or any(
        p.grad is not None for p in params.values()
    ):
        raise ValueError("unexpected model mutation or residual gradient")
    for name, value in edges.items():
        grad = value.grad
        if grad is None or not torch.isfinite(grad).all():
            raise ValueError(f"{name}: missing or non-finite gradient")
        if name.endswith((".k_in", ".v_in")):
            after = edges[name[:-3] + "_out"]
            if (
                torch.equal(value, after)
                or not torch.count_nonzero(grad)
                or not torch.equal(grad, after.grad)
            ):
                raise ValueError(f"{name}: unexercised or incorrect identity STE")
        sink(name, grad.detach().cpu())
    return logits.detach().cpu()


@contextmanager
def decisions(model):
    """Copy discrete dispatch inputs before VeOmni can reuse the storage."""
    values = {}

    def remember(name, value):
        if name in values:
            raise ValueError(f"repeated decision {name}")
        values[name] = value.detach().to(device="cpu", copy=True).contiguous()

    with ExitStack() as hooks:
        for i, layer in enumerate(model.decoder.layers):

            def route(_, args, prefix=f"layers.{i}."):
                remember(prefix + "routes", args[1].int())
                remember(prefix + "weights", args[2])

            hooks.callback(layer.mlp.experts.register_forward_pre_hook(route).remove)
            if layer.layer_type == "full_attention":

                def select(_, args, out, key=f"layers.{i}.selection"):
                    remember(key, out)

                hooks.callback(layer.self_attn.indexer.register_forward_hook(select).remove)
        yield values
    if len(values) != len(model.decoder.layers) * 9 // 4:
        raise ValueError("missing route or selection")


def export_reference(model, tokens, seed, output, weight_hash, revision, *, sparse_files=False):
    """Require two identical forward traces and two identical backward manifests."""
    from safetensors.torch import load, load_file, save_file

    output.mkdir(exist_ok=False, parents=True)
    with decisions(model) as choices:
        trace, scores = capture_forward(model, tokens, weight_hash, revision)

    def save_payload(name, tensors):
        expected = {k: checkpoint._tensor_record(v) for k, v in tensors.items()}
        save_file(tensors, str(output / name))
        return expected

    decision_records = save_payload("decisions.safetensors", choices)

    def backward(sink):
        with decisions(model) as observed:
            result = capture_backward(model, tokens, seed, trace, sink)
        for name, tensor in choices.items():
            if not torch.equal(tensor.view(torch.uint8), observed[name].view(torch.uint8)):
                raise ValueError(f"{name}: decisions changed between forward and backward")
        return result

    (output / "forward.json").write_text(trace.to_json())
    records = {}

    def write(name, value):
        records[name] = checkpoint._tensor_record(value)
        path = output / (name + ".safetensors")
        save_file({name: value.contiguous()}, str(path))
        # Reclaim only all-zero disk blocks. The replay checks the logical bytes.
        if sparse_files and value.nbytes >= (64 << 20):
            subprocess.run(["fallocate", "--dig-holes", str(path)], check=True)

    logits = backward(write)
    request_records = save_payload(
        "request.safetensors",
        {
            "logits": logits,
            "selected_logp": scores,
            "input_ids": tokens.cpu(),
            "targets": tokens[1:].cpu().clone(),
            "cotangents": seed.cpu(),
        },
    )
    repeat, _ = capture_forward(model, tokens, weight_hash, revision)
    if repeat != trace:
        raise ValueError("non-repeatable forward trace")
    checked = set()

    def compare(name, value):
        if records.get(name) != checkpoint._tensor_record(value):
            raise ValueError(f"{name}: non-repeatable backward")
        saved = load_file(output / (name + ".safetensors"))[name]
        if checkpoint._tensor_record(saved) != records[name]:
            raise ValueError(f"{name}: saved gradient differs")
        checked.add(name)

    backward(compare)
    if checked != records.keys():
        raise ValueError("backward inventory changed")
    forward = (output / "forward.json").read_bytes()
    if forward != trace.to_json().encode():
        raise ValueError("saved forward trace differs")
    payload_hashes = {"forward.json": sha256(forward).hexdigest()}
    for name, expected in (
        ("request.safetensors", request_records),
        ("decisions.safetensors", decision_records),
    ):
        data = (output / name).read_bytes()
        if {k: checkpoint._tensor_record(v) for k, v in load(data).items()} != expected:
            raise ValueError(f"{name}: saved tensors differ")
        payload_hashes[name] = sha256(data).hexdigest()
    return dict(
        payload_sha256=payload_hashes,
        decisions=decision_records,
        checkpoint_revision=revision,
        weight_hash=weight_hash,
        ple_placement=trace.header.ple_placement,
        sparse_files=sparse_files,
        depth=len(model.decoder.layers),
        input_ids=tokens.tolist(),
        cotangents=seed.tolist(),
        positions=list(range(tokens.numel())),
        attention_mask=None,
        use_cache=False,
        frozen_ple=model.frozen,
        unused_parameters=sorted(model.unused),
        forward_records=len(trace.records),
        selected_logp=scores.tolist(),
        gradients=records,
        bitwise_repeats=2,
    )
