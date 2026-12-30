#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``final_e2e_h3_image_cuda`` (one runtime per process).

    # 1. Diffusers 875373ac (image venv, one GPU): R/R first (it writes the R bundles), then
    #    R/P, P/P, P/R, then the repeats of all four
    python tools/validation/models/h3_image_final_e2e.py diffusers --root <MiniMax-H3-Image> \\
        --text-encoder-root <MiniMax-H3> --out <DIR>/diffusers --bundles <DIR>/bundles
    # 2. vLLM-Omni 6039984e (its venv): one engine per mode; R arms wait for the bundles
    python tools/validation/models/h3_image_final_e2e.py vllm --mode observe \\
        --root <serving view> --out <DIR>/vllm_omni --bundles <DIR>/bundles
    python tools/validation/models/h3_image_final_e2e.py vllm --mode strict ...
    #    the communication arm: DiT TP 4, text encoder TP 4
    python tools/validation/models/h3_image_final_e2e.py vllm --mode strict --tp 4 \\
        --text-encoder-tp 4 --arms P/R,R/R --repeats 1 --out <DIR>/vllm_omni_tp4 ...
    # 3. SGLang 7716b0de (its venv): one generator per mode
    python tools/validation/models/h3_image_final_e2e.py sglang --mode observe \\
        --model-path <SGLang model dir> --root <MiniMax-H3-Image> --out <DIR>/sglang ...
    # 4. second processes, one GPU each: run_loop replay of every engine strict arm in the
    #    engine's own torch build (SGLang: image venv; vLLM-Omni: its venv, TP4 on Grid(1, 1)),
    #    and the stack's VAE decode of every engine arm's final rows (image venv)
    python tools/validation/models/h3_image_final_e2e.py replay --root <MiniMax-H3-Image> \\
        --out <DIR> --dirs sglang --loader stack --tag stack
    python tools/validation/models/h3_image_final_e2e.py replay --root <serving view> \\
        --out <DIR> --dirs vllm_omni --loader vllm --tag vllm
    python tools/validation/models/h3_image_final_e2e.py replay --root <serving view> \\
        --out <DIR> --dirs vllm_omni_tp4 --loader vllm --grid canonical --tag vllm-tp4
    python tools/validation/models/h3_image_final_e2e.py decode --root <MiniMax-H3-Image> \\
        --out <DIR>
    # 5. CPU: merge, gate and seal; then verify in another process; then the charts
    python tools/validation/models/h3_image_final_e2e.py merge --out <DIR>
    python tools/validation/models/h3_image_final_e2e.py verify --out <DIR>
    python tools/validation/models/h3_image_final_e2e.py chart --out <DIR>

``--attention fa4`` (``diffusers``, ``vllm``, ``sglang``) runs every strict arm and the R bundle's
chain on ``Grid(1, 1)`` with FlashAttention 4 (``h3_image_parallel.strict_transformer_for``)
instead of the strict transformer on its own (``h3_full``, the default, unchanged). The two differ
in bytes: give every stage of one run the same attention, in a directory of its own. A replay
runs the attention its arm recorded; ``--attention`` there only refuses an arm that ran another.
Every strict arm, replay and process record names its attention (with ``fa4``, the FA4 build),
and the gate requires one per run.

    python tools/validation/models/h3_image_final_e2e.py diffusers --attention fa4 \\
        --root <MiniMax-H3-Image> --text-encoder-root <MiniMax-H3> --out <DIR>/diffusers ...
    python tools/validation/models/h3_image_final_e2e.py vllm --mode strict --attention fa4 ...
    python tools/validation/models/h3_image_final_e2e.py sglang --mode strict --attention fa4 ...
    python tools/validation/models/h3_image_final_e2e.py replay --root <MiniMax-H3-Image> \\
        --out <DIR> --dirs sglang --loader stack --tag stack --attention fa4

On 93.6 GiB cards (H100) vLLM-Omni's engine and the strict transformer do not fit one GPU, and
SGLang (which then offloads to the CPU) runs out of memory on its second strict request. The
``vllm-omni-tp4`` gate profile (``h3_image_e2e.PROFILES``) covers that layout:

    # SGLang: one request per process (one fixture, one arm, one repeat), each with its own tag
    python tools/validation/models/h3_image_final_e2e.py sglang --mode strict --fixtures <F> \
        --arms R/R --repeat-index 1 --tag <F>-R-R-r1 --out <DIR>/sglang ...
    # vLLM-Omni: all four arms at DiT TP 4 / text-encoder TP 4, two repeats each
    python tools/validation/models/h3_image_final_e2e.py vllm --mode observe --tp 4 \
        --text-encoder-tp 4 --out <DIR>/vllm_omni_tp4 ...
    python tools/validation/models/h3_image_final_e2e.py vllm --mode strict --tp 4 \
        --text-encoder-tp 4 --out <DIR>/vllm_omni_tp4 ...
    # replays: SGLang in the image venv; vLLM-Omni TP4 on Grid(1, 1) and Diffusers' strict arms
    # in the vLLM-Omni venv (the stack runtime's R/R in the other torch build)
    python tools/validation/models/h3_image_final_e2e.py replay --root <serving view> \
        --out <DIR> --dirs diffusers --loader vllm --tag stack-in-vllm-build
    python tools/validation/models/h3_image_final_e2e.py merge --out <DIR> --profile vllm-omni-tp4

The workload is ``examples/models/minimax_h3_image/e2e-contract.json``. Every arm writes
``arms/<fixture>.<arm>.r<repeat>.json`` (``h3_image_e2e.arm_record``), its step tensors
(``.safetensors``: ``trajectory.<i>.velocity`` / ``.latent`` / ``.reference_rows``, and
``output_uint8``) and its start tensors (``.start.safetensors``). An arm that raises is kept as
a failed record. No path, host or user name is written to any output.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.util
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from rl_engine.validation.models import h3_image_e2e as e2e

VLLM_EXTENSION = "rl_engine.validation.models.h3_image_e2e_vllm.H3ImageE2EOmniWorkerExtension"


def source_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_e2e_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract() -> dict[str, Any]:
    return e2e.load_contract(source_root() / e2e.CONTRACT)


def _names(args: argparse.Namespace, contract: dict[str, Any]) -> list[str]:
    return args.fixtures.split(",") if args.fixtures else e2e.contract_fixtures(contract)


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")


def _git(cwd: Path) -> dict[str, Any]:
    import subprocess

    def run(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "clean": run("status", "--porcelain") == ""}


def _environment(runtime: str) -> dict[str, Any]:
    env: dict[str, Any] = {
        "runtime": runtime,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": (
            list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
        ),
        "source": _git(source_root()),
    }
    for name in ("diffusers", "triton", "transformers", "vllm", "vllm_omni", "sglang"):
        module = sys.modules.get(name)
        if module is not None:
            env[name] = getattr(module, "__version__", "?")
    return env


def _vae_release_flags() -> dict[str, bool]:
    """Set the process's backend flags to the image VAE release policy and return them.

    The #883 adapter's strict mode runs the pipeline's VAE calls under this policy (cuDNN
    algorithm selection pinned, PyTorch's TF32 defaults: cuDNN TF32 on, matmul TF32 off).
    The Diffusers P/P arm runs the same pipeline unbound, so the process holds the same flags;
    otherwise P/P's reference encode differs from P/R's (gate 1, matched inputs).
    """

    from rl_engine.models.minimax_h3_image import image_vae as iv

    policy = iv.RELEASE_POLICY
    torch.backends.cudnn.deterministic = policy.cudnn_deterministic
    torch.backends.cudnn.benchmark = policy.cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = policy.cudnn_allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = policy.matmul_allow_tf32
    return {
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def _arm_paths(out: Path, fixture: str, arm: str, repeat: int) -> tuple[Path, Path, Path]:
    # not ``stem.with_suffix``: it would replace ``.r<repeat>`` and repeats would share a file
    stem = f"{out / 'arms' / fixture}.{e2e.arm_tag(arm)}.r{repeat}"
    return Path(f"{stem}.json"), Path(f"{stem}.safetensors"), Path(f"{stem}.start.safetensors")


def _save_arm(
    out: Path,
    record: dict[str, Any],
    steps: dict[str, torch.Tensor] | None,
    start: dict[str, torch.Tensor] | None,
) -> None:
    from safetensors.torch import save_file

    jpath, tpath, spath = _arm_paths(out, record["fixture"], record["arm"], record["repeat"])
    jpath.parent.mkdir(parents=True, exist_ok=True)
    if steps:
        save_file({k: v.contiguous() for k, v in steps.items()}, str(tpath))
    if start:
        save_file({k: v.contiguous() for k, v in start.items()}, str(spath))
    _write(jpath, record)
    ok = e2e.check_arm(record)["ok"]
    print(
        record["runtime"], record["fixture"], record["arm"], record["repeat"], "ok", ok, flush=True
    )


def _failed(out: Path, runtime: str, fixture: str, arm: str, repeat: int, exc: BaseException):
    error = f"{type(exc).__name__}: {exc}"
    traceback.print_exc()
    _save_arm(
        out,
        e2e.failed_arm(runtime=runtime, arm=arm, fixture=fixture, repeat=repeat, error=error),
        None,
        None,
    )


def _start(rows: torch.Tensor, embeds: torch.Tensor, tags: torch.Tensor) -> dict[str, torch.Tensor]:
    rows = rows[0] if rows.ndim == 3 else rows
    embeds = embeds[0] if embeds.ndim == 3 else embeds
    return {
        "start_rows": rows.detach().float().cpu(),
        "prompt_embeds": embeds.detach().cpu(),
        "text_token_tags": tags.detach().cpu().long().reshape(-1),
    }


def _strict_name(name: str, attention: str) -> str:
    """A record's name for the strict transformer: ``name`` for ``h3_full`` (as before); for
    another attention it also says where the blocks run."""

    if attention == e2e.DEFAULT_ATTENTION:
        return name
    return f"{name} on Grid(1, 1), attention {attention}"


def _reported_attention(reported: Any) -> dict[str, Any]:
    """The attention fields of an engine worker's readback: ``attention`` and, with ``fa4``,
    ``attention_readback`` (the FA4 build). A strict worker that reports no attention ran the
    strict transformer on its own (``h3_full``)."""

    reported = reported if isinstance(reported, dict) else {}
    out: dict[str, Any] = {"attention": reported.get("attention", e2e.DEFAULT_ATTENTION)}
    if reported.get("attention_readback") is not None:
        out["attention_readback"] = reported["attention_readback"]
    return out


def _strict_attention(reported: Any, wanted: str) -> dict[str, Any]:
    """Those fields for a strict arm's record; the worker must have run ``--attention``."""

    out = _reported_attention(reported)
    if out["attention"] != wanted:
        raise RuntimeError(
            f"the strict transformer ran attention {out['attention']!r}, not --attention {wanted}"
        )
    return out


def _plan_arms(
    mode: str, arms: str | None, repeats: int, only: int | None = None
) -> list[tuple[str, int]]:
    """``(arm, repeat)`` in serving order: P arms before R arms (R arms wait for bundles).

    Every arm runs ``repeats`` times; the timing split is reported from the last repeat (the
    first request of a process carries its warm-up). ``only`` serves that one repeat (one
    request per process, as SGLang needs on a 93.6 GiB card).
    """

    chosen = arms.split(",") if arms else (["P/P", "R/P"] if mode == "observe" else ["P/R", "R/R"])
    for arm in chosen:
        e2e.arm_tag(arm)
        if (arm in e2e.STRICT_ARMS) != (mode == "strict"):
            raise SystemExit(f"arm {arm} is not served in {mode} mode")
    if only is not None:
        if not 0 <= only < repeats:
            raise SystemExit(f"--repeat-index {only} is not in [0, {repeats})")
        return [(arm, only) for arm in chosen]
    return [(arm, rep) for rep in range(repeats) for arm in chosen]


# --- Diffusers ---------------------------------------------------------------------------------


def _chain_inputs(run: Any, text: Any, embeds_dtype: Any = None) -> dict[str, Any]:
    traj = run.artifact["trajectory"]
    lay = traj["inputs"]["layout"]
    start = _start(
        run.tensors["reference_conditioning.image_rows"], text.prompt_embeds, text.text_token_tags
    )
    return {
        **e2e.start_digests(
            start["start_rows"],
            start["prompt_embeds"],
            start["text_token_tags"],
            embeds_dtype=embeds_dtype,
        ),
        "num_reference_rows": lay["num_reference_rows"],
        "conditioned_reference_rows_sha256": lay.get("conditioned_reference_rows_sha256", ""),
        "layout_sequence_length": lay["sequence_length"],
        "reference_grids": [r["latent"] for r in traj["inputs"]["references"]],
        "target_grid": list(traj["inputs"]["canvas"]["latent"]),
        "source": text.source,
    }


def _chain_steps(run: Any) -> dict[str, torch.Tensor]:
    steps = e2e.chain_step_tensors(run.tensors)
    steps["output_uint8"] = run.output.detach().cpu().contiguous()
    return steps


class DiffusersArms:
    """The four arms on one GPU, with the released weights loaded once."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.ra = _tool("h3_image_runtime_adapter")  # the #883 runner: context and loaders
        self.step_tool = self.ra.STEP_TOOL
        self.fixtures = self.step_tool._chain_fixtures(args.root)
        self.texts: dict[str, Any] = {}

    # text phase: the released Qwen3-VL, then freed
    def encode_texts(self, names: list[str]) -> None:
        from transformers import AutoProcessor, AutoTokenizer

        from rl_engine.models.minimax_h3 import qwen3vl_text as q
        from rl_engine.models.minimax_h3_image import full_chain as fc
        from rl_engine.models.minimax_h3_image import text_presentation as tp

        args = self.args
        tokenizer = AutoTokenizer.from_pretrained(str(args.root / "tokenizer"))
        processor = AutoProcessor.from_pretrained(str(args.root / "processor"))
        tp.verify_presentation_files(args.root)
        full, _ = q.load_release_text_encoder(
            args.text_encoder_root / "text_encoder",
            device=torch.device("cuda"),
            num_layers=q.RELEASE_NUM_LAYERS,
        )
        encoder = q.Qwen3VLLayer50Encoder(full)
        resize_pipe = fc.diffusers_pipeline()
        for name in names:
            request = self.fixtures[name]["request"]
            timer = e2e.BucketTimer()
            prepared = [fc.prepare_reference(r) for r in request.references]
            vision = fc.diffusers_resize(resize_pipe, request)[1] if request.references else None
            ours = timer("ours", fc.contract_text, request, prepared, encoder, tokenizer, processor)
            theirs = timer("theirs", fc.diffusers_text, request, vision, full, tokenizer, processor)
            for text in (ours, theirs):
                text.prompt_embeds = text.prompt_embeds.cpu()
            self.texts[name] = {
                "prepared": prepared,
                "R": ours,
                "P": theirs,
                "seconds": {"R": timer.total("ours"), "P": timer.total("theirs")},
            }
            print(name, "text", self.texts[name]["seconds"], flush=True)
        del encoder, full
        gc.collect()
        torch.cuda.empty_cache()

    def load(self) -> None:
        from rl_engine.validation.models import h3_image_parallel as hp

        self.ctx = self.ra._Context(self.args)
        bare = self.ctx.strict
        # R/R and the R bundle's chain run this transformer: the bare one for h3_full
        self.ctx.strict = hp.strict_transformer_for(bare, self.args.attention)
        # P/R: with h3_full the adapter builds the strict transformer itself, as before; with
        # another attention it binds the one R/R runs
        self.adapter_strict = None if self.ctx.strict is bare else self.ctx.strict
        self.attention = hp.attention_record(self.ctx.strict)  # fa4: raises if FA4 is missing
        self.env = _environment("diffusers")

    def _declared(self, arm: str) -> dict[str, Any]:
        """The attention fields of a strict arm's record (an observe arm has none)."""

        return self.attention if arm in e2e.STRICT_ARMS else {}

    def _timer(self, name: str, side: str) -> e2e.BucketTimer:
        timer = e2e.BucketTimer()
        timer.add("text_encode", self.texts[name]["seconds"][side])
        timer.note(
            "text_encode",
            ("RL-Kernel text contract" if side == "R" else "the pinned Diffusers text step")
            + " on the released Qwen3-VL, timed in the text phase before the transformer loads",
        )
        timer.add("communication", 0.0)
        timer.note("communication", "world 1: no collective in the transformer (one GPU)")
        return timer

    # run_chain arms: R/R (strict) and R/P (pinned transformer + pinned scheduler)
    def chain_arm(self, name: str, arm: str, repeat: int) -> tuple[Any, dict[str, Any]]:
        from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
        from rl_engine.models.minimax_h3_image import canvas as cv
        from rl_engine.models.minimax_h3_image import full_chain as fc
        from rl_engine.models.minimax_h3_image import pdd_head as ph
        from rl_engine.models.minimax_h3_image import velocity_step as vs
        from rl_engine.validation.models import h3_image_final_run as fr
        from rl_engine.validation.models import h3_image_step as hs

        ctx, request = self.ctx, self.fixtures[name]["request"]
        text = self.texts[name]["R"]
        timer = self._timer(name, "R")
        if arm == "R/R":
            denoiser: Any = hs.StrictImageDenoiser(ctx.strict)
            bank = ctx.strict.heads
            sampler = vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")
        else:
            denoiser = fc.DiffusersTransformerDenoiser(ctx.model)
            bank = ctx.heads
            pipe = ctx.pipe()
            sample_sigmas = list(getattr(pipe.config, "sample_sigmas", None) or [])
            if not sample_sigmas:
                raise RuntimeError("the pinned pipeline config has no sample_sigmas")
            sampler = e2e.pinned_sampler(
                ctx._scheduler_cls.from_pretrained(str(self.args.root / "scheduler")),
                sample_sigmas,
                "cuda",
            )
        counting = _Counting(denoiser)
        if arm == "R/R":
            counting.backend_id = _strict_name(counting.backend_id, self.args.attention)
        t0 = time.perf_counter()
        with e2e.patched(cv, "resize_output", e2e.timed(timer, "output_resize")):
            run = fc.run_chain(
                request,
                text,
                vae_contract=fr.TimedVAE(ctx.contract, timer),
                denoiser=fr.TimedDenoiser(counting, timer),
                device=torch.device("cuda"),
                sampler=fr.TimedSampler(sampler, timer),
                prepared=self.texts[name]["prepared"],
                label=f"{name}:{arm}",
                keep_tensors=True,
            )
        total = time.perf_counter() - t0 + self.texts[name]["seconds"]["R"]
        if not request.references:
            timer.add("vae_encode", 0.0)
            timer.note("vae_encode", "T2I: no reference to encode")
        timer.note("vae_decode", "image_vae_contract decode to canvas uint8")
        timer.note("output_resize", "canvas.resize_output (PIL LANCZOS) to the request")
        readback = {
            "denoiser": counting.backend_id,
            "sampler": sampler.provenance(),
            "updates": sampler.records,
        }
        if arm == "R/P":
            readback["pinned_scheduler_grid_equal_to_stack"] = e2e.pinned_grid_equal(sampler)
        record = e2e.arm_record(
            runtime="diffusers",
            arm=arm,
            fixture=name,
            repeat=repeat,
            inputs=_chain_inputs(run, text),
            step_records=_records(run),
            calls=counting.calls,
            heads=[e2e.head_entry(bank.select(i).artifact()) for i in counting.calls],
            final_rows_sha256=_digest(run.tensors["denoise.final_image_rows"]),
            decoded=e2e.decoded_entry(run.output, "image_vae_contract"),
            timing=e2e.timing_split(timer, request_total=total),
            provenance={
                "environment": self.env,
                "preprocessing": "RL-Kernel (text contract, image VAE contract, conditioning)",
                "transformer": counting.backend_id,
                "update": sampler.backend_id,
                "head_source": (
                    "the strict transformer's head readback"
                    if arm == "R/R"
                    else "the PDD step index the pinned transformer is called with"
                ),
                "artifact_sha256": run.artifact["artifact_sha256"],
                "heads_released": bank.digests == ph.released_digests(),
            },
            readback=readback,
            **self._declared(arm),
        )
        return run, record

    # run_diffusers arms: P/P (unbound) and P/R (the #883 adapter, strict)
    def pipeline_arm(self, name: str, arm: str, repeat: int) -> tuple[Any, dict[str, Any]]:
        from diffusers.modular_pipelines.minimax_h3_image import decoders as dec

        from rl_engine.models.minimax_h3_image import full_chain as fc
        from rl_engine.models.minimax_h3_image import runtime as rt

        ctx, request = self.ctx, self.fixtures[name]["request"]
        text = self.texts[name]["P"]
        timer = self._timer(name, "P")
        pipe = ctx.pipe()
        adapter = rt.H3ImageDiffusersAdapter(
            pipe, "strict" if arm == "P/R" else "off", strict_transformer=self.adapter_strict
        )
        steps_seconds: list[float] = []
        decode_seconds: list[float] = []
        step_cls = dec.MiniMaxH3ImageDecodeStep

        def decode_step(fn: Any) -> Any:
            def call(self_: Any, *a: Any, **k: Any) -> Any:
                torch.cuda.synchronize()
                began = time.perf_counter()
                out = fn(self_, *a, **k)
                torch.cuda.synchronize()
                steps_seconds.append(time.perf_counter() - began)
                return out

            return call

        def vae_decode(fn: Any) -> Any:
            def call(*a: Any, **k: Any) -> Any:
                torch.cuda.synchronize()
                began = time.perf_counter()
                out = fn(*a, **k)
                torch.cuda.synchronize()
                decode_seconds.append(time.perf_counter() - began)
                return out

            return call

        transformer = pipe.transformer
        calls: list[int] = []

        def pre(module: Any, args: Any, kwargs: Any) -> None:
            torch.cuda.synchronize()
            calls.append(int(kwargs.get("pdd_step_index", -1)))
            module._e2e_began = time.perf_counter()

        def post(module: Any, args: Any, kwargs: Any, out: Any) -> None:
            torch.cuda.synchronize()
            timer.add("transformer", time.perf_counter() - module._e2e_began)

        t0 = time.perf_counter()
        with adapter.active():
            h1 = transformer.register_forward_pre_hook(pre, with_kwargs=True)
            h2 = transformer.register_forward_hook(post, with_kwargs=True)
            try:
                with (
                    e2e.patched(pipe.vae, "encode", e2e.timed(timer, "vae_encode")),
                    e2e.patched(pipe.vae, "decode", vae_decode),
                    e2e.patched(pipe.scheduler, "step", e2e.timed(timer, "scheduler")),
                    e2e.patched(step_cls, "__call__", decode_step),
                ):
                    run = fc.run_diffusers(
                        request, text, pipe, label=f"{name}:{arm}", keep_tensors=True
                    )
            finally:
                h1.remove()
                h2.remove()
        total = time.perf_counter() - t0 + self.texts[name]["seconds"]["P"]
        report = adapter.report()
        if not request.references:
            timer.add("vae_encode", 0.0)
            timer.note("vae_encode", "T2I: no reference to encode")
        if len(steps_seconds) != 2 or len(decode_seconds) != 2:
            raise RuntimeError(
                f"expected the decode step twice, got {len(steps_seconds)} steps and "
                f"{len(decode_seconds)} VAE decodes"
            )
        # run_diffusers runs the decode step twice: at the canvas (the decode-stage digest) and
        # at the requested size (the output). The request's decode is the second one.
        timer.add("vae_decode", decode_seconds[1])
        timer.add("output_resize", steps_seconds[1] - decode_seconds[1])
        timer.note("vae_decode", "the VAE decode of the decode step at the requested size")
        timer.note(
            "output_resize",
            "that decode step minus its VAE decode: output conversion and PIL LANCZOS resize",
        )
        timer.note("scheduler", "pipe.scheduler.step (the adapter's Triton step when bound)")
        timer.note("transformer", "forward hooks on the transformer module (bound or not)")
        if arm == "P/R":
            heads = [e2e.head_entry(c["head"]) for c in report["transformer"]["calls"]]
            readback = {
                "readback_ok": rt.readback_ok(report),
                "provider_module_calls": report["transformer"]["provider_module_calls"],
                "updates": report["scheduler"]["updates"],
                "vae_calls": [
                    {"kind": c["kind"], "tiling": c["tiling"]["mode"]}
                    for c in report["vae"]["calls"]
                ],
            }
        else:
            heads = [e2e.head_entry(ctx.heads.select(i).artifact()) for i in calls]
            readback = {"bound": report["bound"]}
        record = e2e.arm_record(
            runtime="diffusers",
            arm=arm,
            fixture=name,
            repeat=repeat,
            inputs=_chain_inputs(run, text),
            step_records=_records(run),
            calls=calls,
            heads=heads,
            final_rows_sha256=_digest(run.tensors["denoise.final_image_rows"]),
            decoded=e2e.decoded_entry(run.output, "pinned decode step"),
            timing=e2e.timing_split(timer, request_total=total),
            provenance={
                "environment": self.env,
                "preprocessing": "pinned Diffusers modular pipeline (text step, VAE, layout)",
                "transformer": (
                    _strict_name(
                        "RL-Kernel StrictImageTransformer (H3ImageDiffusersAdapter)",
                        self.args.attention,
                    )
                    if arm == "P/R"
                    else "diffusers:MiniMaxH3ImageTransformer2DModel"
                ),
                "update": (
                    "rl-kernel:H3ImageVelocityStepTritonOp (adapter)"
                    if arm == "P/R"
                    else "diffusers:MiniMaxH3Scheduler"
                ),
                "adapter_mode": adapter.policy.mode.value,
                "artifact_sha256": run.artifact["artifact_sha256"],
            },
            readback=readback,
            **self._declared(arm),
        )
        return run, record


class _Counting:
    """A ``full_chain`` denoiser with the PDD step of every call kept."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[int] = []
        self.backend_id = getattr(inner, "backend_id", type(inner).__name__)

    def __call__(self, image_rows, prompt_embeds, layout, unique, indices, step):
        self.calls.append(int(step))
        return self.inner(image_rows, prompt_embeds, layout, unique, indices, step)


def _digest(t: torch.Tensor) -> str:
    from rl_engine.models.minimax_h3_image import trajectory as tj

    t = t.detach().float().cpu()
    return tj.tensor_digest((t[0] if t.ndim == 3 else t).contiguous())


def _records(run: Any) -> list[dict[str, Any]]:
    from rl_engine.validation.models import h3_image_trajectory as ht

    return ht.chain_records(run.artifact)


def cmd_diffusers(args: argparse.Namespace) -> int:
    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention
    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from rl_engine.validation.models import h3_image_training as tr

    contract = _contract()
    names = _names(args, contract)
    out, bundles = args.out, args.bundles
    flags = _vae_release_flags()
    # the P arms run the pipeline's own transformer, on PyTorch's SDPA: the strict transformer
    # loaded beside it (FA4 through vLLM's build) must leave these backends as the process had them
    sdpa = {"at_start": fa4_attention.sdpa_backends()}
    arms = DiffusersArms(args)
    arms.encode_texts(names)
    arms.load()
    ok = True

    def keep(fixture: str, arm: str, repeat: int, fn: Any) -> Any:
        nonlocal ok
        try:
            run, record = fn(fixture, arm, repeat)
        except Exception as exc:  # kept as a failed arm (gate 3)
            _failed(out, "diffusers", fixture, arm, repeat, exc)
            ok = False
            return None
        text = arms.texts[fixture]["R" if arm in e2e.R_ARMS else "P"]
        start = _start(
            run.tensors["reference_conditioning.image_rows"],
            text.prompt_embeds,
            text.text_token_tags,
        )
        _save_arm(out, record, _chain_steps(run), start)
        ok &= e2e.check_arm(record)["ok"]
        return run

    # R/R first on every fixture: it is the bundle the engines' R arms wait for
    for name in names:
        run = keep(name, "R/R", 0, arms.chain_arm)
        if run is None:
            continue
        text = arms.texts[name]["R"]
        provider = tr.ImageTrainingProvider.from_chain(run, text, arms.ctx.strict.heads)
        bundle = e2e.bundle_from_provider(
            provider, text.text_token_tags, fixture=name, chain=e2e.chain_identity(run)
        )
        e2e.save_bundle(bundle, bundles)
        print(name, "bundle", bundle.meta["bundle_sha256"][:16], flush=True)
        del run, provider
        gc.collect()
        torch.cuda.empty_cache()
    for name in names:
        for arm, repeat, fn in (
            ("R/P", 0, arms.chain_arm),
            ("P/P", 0, arms.pipeline_arm),
            ("P/R", 0, arms.pipeline_arm),
        ):
            keep(name, arm, repeat, fn)
            gc.collect()
            torch.cuda.empty_cache()
    for repeat in range(1, args.repeats):
        for name in names:
            keep(name, "P/P", repeat, arms.pipeline_arm)
            keep(name, "R/P", repeat, arms.chain_arm)
            keep(name, "P/R", repeat, arms.pipeline_arm)
            keep(name, "R/R", repeat, arms.chain_arm)
            gc.collect()
            torch.cuda.empty_cache()
    sdpa["at_end"] = fa4_attention.sdpa_backends()
    if sdpa["at_end"] != sdpa["at_start"]:
        print("the process's SDPA backends changed under the P arms:", sdpa, flush=True)
        ok = False
    _write(
        out / "process.json",
        {
            "runtime": "diffusers",
            "contract_sha256": contract["contract_sha256"],
            "environment": arms.env,
            "heads_released": arms.ctx.heads.digests == ph.released_digests(),
            "strict_bindings": arms.ctx.strict.bindings,
            "backend_flags": flags,
            "sdpa_backends": sdpa,
            "fixtures": names,
            **arms.attention,
        },
    )
    print("ok", ok)
    return 0 if ok else 1


# --- vLLM-Omni ---------------------------------------------------------------------------------


async def _vllm(args: argparse.Namespace) -> int:
    contract = _contract()
    names = _names(args, contract)
    vt = _tool("h3_image_omni_rollout")  # the #884 runner: engine, requests, RPC
    vt.EXTENSION = VLLM_EXTENSION
    fixtures = vt._fixtures(args.root, names)
    plan = [
        (name, arm, rep)
        for arm, rep in _plan_arms(args.mode, args.arms, args.repeats)
        for name in names
    ]
    world = args.tp * args.ulysses * args.ring
    out = args.out
    engine = vt._make_engine(args)
    served: list[dict[str, Any]] = []
    try:
        install = await vt._rpc(
            engine,
            "rlk_h3_image_install",
            kwargs=dict(
                transformer_dir=str(args.root / "transformer_diffusers"),
                mode=args.mode,
                cp=args.ulysses * args.ring,
                cp_mode="ulysses" if args.ulysses > 1 else "ring",
                release_weights=args.mode == "strict",
                keep_tensors=True,
                keep_steps=True,
                attention=args.attention,
            ),
        )
        e2e_install = await vt._rpc(
            engine,
            "rlk_e2e_install",
            kwargs={"bundles": str(args.bundles), "profile_comm": world > 1},
        )
        # the text encoder off cuDNN SDPA on every rank: its plan is chosen per process
        sdp = [r.get("text_encoder_cudnn_sdp") for r in e2e_install]
        if any(v is not False for v in sdp):
            raise RuntimeError(f"the text encoder's cuDNN SDPA is not off on every rank: {sdp}")
        for k, (name, arm, rep) in enumerate(plan):
            inject = arm in e2e.R_ARMS
            if inject:
                e2e.wait_for_bundle(args.bundles, name)
            label = f"{name}:{arm}:r{rep}"
            await vt._rpc(engine, "rlk_e2e_next", args=(name, inject, label))
            t0 = time.perf_counter()
            try:
                result = await vt._request(
                    engine, f"{name}-{e2e.arm_tag(arm)}-{rep}-{k}", fixtures[name]
                )
                image = vt._output_images(result)[0]
                served.append({"k": k, "image": image, "seconds": time.perf_counter() - t0})
            except Exception as exc:
                served.append({"k": k, "error": f"{type(exc).__name__}: {exc}"})
                traceback.print_exc()
            print(label, round(time.perf_counter() - t0, 1), "s", flush=True)
        ranks = await vt._rpc(engine, "rlk_h3_image_report")
        timing_ranks = await vt._rpc(engine, "rlk_e2e_report")
        tensors_path = out / f"tensors-{args.mode}.pt"
        out.mkdir(parents=True, exist_ok=True)
        await vt._rpc(engine, "rlk_h3_image_save", args=(str(tensors_path),))
    finally:
        engine.shutdown()
    blobs = torch.load(tensors_path, weights_only=False)
    lead, timing = ranks[0], timing_ranks[0]
    env = {**vt._environment(), **_environment("vllm_omni")}
    ok = True
    done = [s for s in served if "image" in s]
    if len(lead["requests"]) != len(done) or len(timing["requests"]) != len(done):
        raise RuntimeError(
            f"{len(done)} served, {len(lead['requests'])} bound, {len(timing['requests'])} timed"
        )
    j = 0
    for s in served:
        name, arm, rep = plan[s["k"]]
        if "error" in s:
            _failed(out, "vllm_omni", name, arm, rep, RuntimeError(s["error"]))
            ok = False
            continue
        req, tim, blob = lead["requests"][j], timing["requests"][j], blobs[j]
        j += 1
        if tim["label"] != f"{name}:{arm}:r{rep}":
            raise RuntimeError(f"request {j - 1} is {tim['label']}, the plan says {name} {arm}")
        try:
            record, steps, start = _vllm_arm(
                args, name, arm, rep, req, tim, blob, s, lead, env, ranks, install, j - 1
            )
            _save_arm(out, record, steps, start)
            ok &= e2e.check_arm(record)["ok"]
        except Exception as exc:
            _failed(out, "vllm_omni", name, arm, rep, exc)
            ok = False
    _write(
        out / f"process-{args.mode}.json",
        {
            "runtime": "vllm_omni",
            "mode": args.mode,
            "contract_sha256": contract["contract_sha256"],
            "topology": {
                "tp": args.tp,
                "ulysses": args.ulysses,
                "ring": args.ring,
                "text_encoder_tp": args.text_encoder_tp,
                "world": world,
            },
            "environment": env,
            "install": install,
            "e2e_install": e2e_install,
            "binding": {k: v for k, v in lead.items() if k != "requests"},
            # the strict transformer's, as the worker read it back; an observe engine has none
            **(
                _reported_attention(lead.get("grid"))
                if args.mode == "strict"
                else {"attention": None}
            ),
        },
    )
    print("ok", ok)
    return 0 if ok else 1


def _vllm_arm(args, name, arm, rep, req, tim, blob, served, lead, env, ranks, install, j):
    from rl_engine.models.minimax_h3_image import trajectory as tj

    r = int(req["layout"]["num_reference_rows"])
    steps = e2e.step_tensors_from_rows(
        [s["velocity"] for s in blob["steps"]], [s["rows"] for s in blob["steps"]], r
    )
    steps["output_uint8"] = e2e.pil_uint8(served["image"])
    start = _start(blob["start_rows"], blob["prompt_embeds"], blob["text_tags"])
    dtype = None
    if arm in e2e.R_ARMS:
        dtype = e2e.load_bundle(args.bundles, name).prompt_embeds.dtype
    inputs = {
        **e2e.start_digests(
            start["start_rows"],
            start["prompt_embeds"],
            start["text_token_tags"],
            embeds_dtype=dtype,
        ),
        "num_reference_rows": r,
        "conditioned_reference_rows_sha256": (
            tj.tensor_digest(start["start_rows"][None, :r]) if r else ""
        ),
        "reference_grids": req["layout"]["reference_grids"],
        "target_grid": req["layout"]["target_grid"],
        "source": "R bundle" if arm in e2e.R_ARMS else "vLLM-Omni preprocessing",
        "injection": tim.get("injection"),
    }
    timing = dict(tim["timing"])
    timing.setdefault("extra", {})["collective_kernels"] = tim.get("collective_kernels", {})
    timing["request_total_client"] = round(served["seconds"], 3)
    same_ranks = all(rank["requests"][j]["step_records"] == req["step_records"] for rank in ranks)
    declared = _strict_attention(lead.get("grid"), args.attention) if arm in e2e.STRICT_ARMS else {}
    record = e2e.arm_record(
        runtime="vllm_omni",
        arm=arm,
        fixture=name,
        repeat=rep,
        inputs=inputs,
        step_records=req["step_records"],
        calls=req["calls"],
        heads=[e2e.head_entry(h) for h in req["heads"]],
        final_rows_sha256=_digest(blob["final_rows"]) if blob["final_rows"] is not None else None,
        decoded=e2e.decoded_entry(steps["output_uint8"], "vLLM-Omni decode and resize"),
        timing=timing,
        provenance={
            "environment": env,
            "engine": "vllm-omni 6039984e MiniMaxH3ImagePipeline",
            "mode": args.mode,
            "topology": {
                "tp": args.tp,
                "ulysses": args.ulysses,
                "ring": args.ring,
                "text_encoder_tp": args.text_encoder_tp,
            },
            "transformer": lead["transformer"],
            "sampler": lead["sampler"],
            "grid": lead.get("grid"),
            "engine_heads_equal": lead.get("engine_heads_equal"),
            "weights_sha256": install[0].get("weights_sha256"),
            "text_encoder": lead.get("text_encoder"),
            "vae": {k: v for k, v in (lead.get("vae") or {}).items() if k != "calls"},
        },
        readback={
            "engine_rows_mismatches": req["engine_rows_mismatches"],
            "reference_rows_fixed": req["reference_rows_fixed"],
            "ranks_equal": same_ranks,
            "six_in_order": req["six_in_order"],
        },
        **declared,
    )
    return record, steps, start


def cmd_vllm(args: argparse.Namespace) -> int:
    return asyncio.run(_vllm(args))


# --- SGLang ------------------------------------------------------------------------------------


def cmd_sglang(args: argparse.Namespace) -> int:
    from rl_engine.integrations.engines.rollout.sglang import h3_image as si
    from rl_engine.integrations.engines.rollout.sglang import plugin
    from rl_engine.validation.models import h3_image_e2e_sglang as es

    contract = _contract()
    names = _names(args, contract)
    st = _tool("h3_image_sglang_rollout")  # the #885 runner: requests
    out = args.out
    suffix = f"-{args.tag}" if args.tag else ""
    run_dir = out / f"serve-{args.mode}{suffix}"
    capture, e2e_dir = run_dir / "capture", run_dir / "e2e"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    dist = run_dir / "dist"
    es.write_dist_info(dist)
    sys.path.insert(0, str(dist))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(dist), os.environ.get("PYTHONPATH", "")])
    os.environ[plugin.IMAGE] = args.mode
    os.environ[plugin.IMAGE_CAPTURE_DIR] = str(capture)
    os.environ[plugin.IMAGE_KEEP_STEPS] = "1"
    os.environ[plugin.IMAGE_ROOT] = str(args.root)
    os.environ[plugin.IMAGE_ATTENTION] = args.attention
    os.environ[es.ENV_DIR] = str(e2e_dir)
    os.environ[es.ENV_BUNDLES] = str(args.bundles)
    from sglang.multimodal_gen import DiffGenerator

    kwargs: dict[str, Any] = dict(
        model_path=str(args.model_path),
        num_gpus=1,
        warmup_mode="off",
        minimax_h3_adaln_online=False,
        disable_conditioning_cache=True,
        output_path=str(run_dir / "images"),
    )
    if args.text_encoder:
        kwargs["component_paths"] = {"text_encoder": str(args.text_encoder)}
    if args.master_port is not None:
        kwargs["master_port"] = args.master_port
    gen = DiffGenerator.from_pretrained(**kwargs)
    table = st.requests(args.root)
    plan = [
        (name, arm, rep)
        for arm, rep in _plan_arms(args.mode, args.arms, args.repeats, args.repeat_index)
        for name in names
    ]
    served: list[dict[str, Any]] = []
    for k, (name, arm, rep) in enumerate(plan):
        inject = arm in e2e.R_ARMS
        if inject:
            e2e.wait_for_bundle(args.bundles, name)
        label = f"{name}:{arm}:r{rep}"
        _write(e2e_dir / "next.json", {"fixture": name, "inject": inject, "label": label})
        req = table[name]
        width, height = req["size"]
        file = f"{name}.{e2e.arm_tag(arm)}.r{rep}.png"
        params: dict[str, Any] = {
            "prompt": req["prompt"],
            "width": width,
            "height": height,
            "seed": req["seed"],
            "generator_device": "cpu",
            "output_file_name": file,
            "save_output": True,
        }
        if req.get("images"):
            params["image_path"] = [str(p) for p in req["images"]]
        t0 = time.perf_counter()
        try:
            result = gen.generate(sampling_params_kwargs=params)
            served.append(
                {
                    "k": k,
                    "ok": result is not None,
                    "file": file,
                    "seconds": time.perf_counter() - t0,
                }
            )
        except Exception as exc:
            served.append({"k": k, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            traceback.print_exc()
        print(label, round(time.perf_counter() - t0, 1), "s", flush=True)
    shutdown = getattr(gen, "shutdown", None)
    if callable(shutdown):
        shutdown()
    env = {**_environment("sglang"), "sglang_commit": si.sglang_commit()}
    report = json.loads(next(capture.glob("image-rank*.json")).read_text())
    ok = True
    j = 0
    for s in served:
        name, arm, rep = plan[s["k"]]
        if not s["ok"]:
            _failed(out, "sglang", name, arm, rep, RuntimeError(s.get("error", "no result")))
            ok = False
            continue
        try:
            record, steps, start = _sglang_arm(
                args, name, arm, rep, capture, e2e_dir, j, s, run_dir, report, env
            )
            _save_arm(out, record, steps, start)
            ok &= e2e.check_arm(record)["ok"]
        except Exception as exc:
            _failed(out, "sglang", name, arm, rep, exc)
            ok = False
        j += 1
    _write(
        out / f"process-{args.mode}{suffix}.json",
        {
            "runtime": "sglang",
            "mode": args.mode,
            "contract_sha256": contract["contract_sha256"],
            "environment": env,
            "binding": {k: v for k, v in report.items() if k != "requests"},
            # the strict transformer's, as the worker read it back; an observe generator has none
            **(_reported_attention(report) if args.mode == "strict" else {"attention": None}),
        },
    )
    print("ok", ok)
    return 0 if ok else 1


def _sglang_arm(args, name, arm, rep, capture, e2e_dir, j, served, run_dir, report, env):
    from PIL import Image

    readback = json.loads((capture / f"request{j}.json").read_text())
    tensors = torch.load(capture / f"request{j}.pt", weights_only=True)
    tim = json.loads((e2e_dir / f"e2e-request{j}.json").read_text())
    if tim["label"] != f"{name}:{arm}:r{rep}":
        raise RuntimeError(f"request {j} is {tim['label']}, the plan says {name} {arm} r{rep}")
    r = int(readback["layout"]["num_reference_rows"])
    velocities = [tensors[f"step{i}.velocity"] for i in range(6)]
    rows_after = [tensors[f"step{i + 1}.rows"] for i in range(5)] + [tensors["final_rows"]]
    steps = e2e.step_tensors_from_rows(velocities, rows_after, r)
    image = Image.open(run_dir / "images" / served["file"])
    steps["output_uint8"] = e2e.pil_uint8(image)
    start = _start(tensors["start_rows"], tensors["prompt_embeds"], tensors["text_token_tags"])
    dtype = None
    if arm in e2e.R_ARMS:
        dtype = e2e.load_bundle(args.bundles, name).prompt_embeds.dtype
    inputs = {
        **e2e.start_digests(
            start["start_rows"],
            start["prompt_embeds"],
            start["text_token_tags"],
            embeds_dtype=dtype,
        ),
        "num_reference_rows": r,
        "conditioned_reference_rows_sha256": readback["engine"].get(
            "conditioned_reference_rows_sha256", ""
        ),
        "reference_grids": [list(g) for g in readback["layout"]["reference_grids"]],
        "target_grid": list(readback["layout"]["target_grid"]),
        "source": "R bundle" if arm in e2e.R_ARMS else "SGLang preprocessing",
        "injection": tim.get("injection"),
    }
    bank_ok = (
        report.get("stack_heads_sha256")
        if arm in e2e.STRICT_ARMS
        else report.get("engine_heads_sha256")
    ) == report.get("released_heads_sha256")
    from rl_engine.models.minimax_h3_image import pdd_head as ph

    released = ph.released_digests()
    heads = [
        {
            "head": int(h),
            "weight_sha256": released[int(h)][0] if bank_ok else None,
            "bias_sha256": released[int(h)][1] if bank_ok else None,
        }
        for h in readback["heads"]
    ]
    timing = dict(tim["timing"])
    timing["request_total_client"] = round(served["seconds"], 3)
    timing.setdefault("extra", {})["hooks_fired"] = tim.get("hooks_fired")
    declared = _strict_attention(report, args.attention) if arm in e2e.STRICT_ARMS else {}
    record = e2e.arm_record(
        runtime="sglang",
        arm=arm,
        fixture=name,
        repeat=rep,
        inputs=inputs,
        step_records=readback["step_records"],
        calls=readback["calls"],
        heads=heads,
        final_rows_sha256=_digest(tensors["final_rows"]),
        decoded=e2e.decoded_entry(steps["output_uint8"], "SGLang decode and resize"),
        timing=timing,
        provenance={
            "environment": env,
            "engine": "sglang 7716b0de MiniMaxH3ImagePipeline",
            "mode": args.mode,
            "transformer": (
                _strict_name("RL-Kernel StrictImageTransformer", args.attention)
                if arm in e2e.STRICT_ARMS
                else "sglang:MiniMaxH3DiTModel"
            ),
            "update": "SGLang's inline update (read back against the stack's)",
            "sampler": readback.get("sampler"),
            "heads_bank_released": bank_ok,
            "head_source": "the adapter's call readback; bank digest against the release",
        },
        readback={
            "scheduler_equal_to_stack": readback["scheduler_equal_to_stack"],
            "reference_rows_fixed": readback["reference_rows_fixed"],
            "complete": readback["complete"],
            "problems": readback["engine"].get("problems", []),
        },
        **declared,
    )
    return record, steps, start


# --- replay (second process) ---------------------------------------------------------------------


def _load_arm(directory: Path, fixture: str, arm: str, repeat: int):
    from safetensors.torch import load_file

    jpath, tpath, spath = _arm_paths(directory, fixture, arm, repeat)
    record = json.loads(jpath.read_text())
    steps = load_file(str(tpath)) if tpath.exists() else {}
    start = load_file(str(spath)) if spath.exists() else {}
    return record, steps, start


REPLAY_ARMS = ("P/R", "R/R")


def _replay_attentions(
    root: Path, dirs: list[str], names: list[str], wanted: str | None
) -> dict[str, str]:
    """``"<dir>/<fixture>/<arm>"`` -> the attention of every strict arm a replay will run.

    It is the arm record's (``h3_full`` for a record from before the field), read before
    anything loads: a replay runs its arm's attention. ``wanted`` (``--attention``) refuses an
    arm that ran another one. Failed arms are left to the replay loop.
    """

    found: dict[str, str] = {}
    for sub in dirs:
        for name in names:
            for arm in REPLAY_ARMS:
                path = _arm_paths(root / sub, name, arm, 0)[0]
                if not path.exists():
                    continue
                record = json.loads(path.read_text())
                if record.get("error"):
                    continue
                key = f"{sub}/{name}/{arm}"
                recorded = e2e.record_attention(record)
                if recorded not in e2e.ATTENTIONS:
                    raise SystemExit(
                        f"{key} records attention {record.get('attention')!r}, "
                        f"not one of {e2e.ATTENTIONS}"
                    )
                if wanted is not None and wanted != recorded:
                    raise SystemExit(
                        f"{key} ran attention {recorded}: refusing to replay it with "
                        f"--attention {wanted} (a replay runs its arm's attention)"
                    )
                found[key] = recorded
    return found


def cmd_replay(args: argparse.Namespace) -> int:
    """``run_loop`` replay of the strict arms (``P/R``, ``R/R``, repeat 0) of the given runtime
    directories, from each arm's own start rows, in a process of its own on one GPU.

    The replay runs in the runtime's own torch build (``--loader vllm`` in the vLLM-Omni venv:
    #884's ``load_strict`` and Triton update; ``--loader stack`` in a torch 2.13 venv: the
    stack's ``StrictImageTransformer`` and its update). A multi-rank arm is replayed on
    ``Grid(1, 1)`` (``--grid canonical``), its #878 reference. Each arm is replayed with the
    attention its record names (``_replay_attentions``; with ``fa4`` both grids are
    ``Grid(1, 1)``). Writes ``replay-<tag>.json``.
    """

    from rl_engine.models.minimax_h3_image import packed_layout as pl
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_image_trajectory as ht

    contract = _contract()
    names = _names(args, contract)
    attentions = _replay_attentions(args.out, args.dirs.split(","), names, args.attention)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sampler: Any
    if args.loader == "vllm":
        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk

        strict, _ = wk.load_strict(str(args.root / "transformer_diffusers"), device)
        sampler = wk.triton_sampler
    else:
        from rl_engine.integrations.engines.rollout.sglang import h3_image as si

        strict = si.strict_denoiser(str(args.root), device)
        sampler = si.velocity_sampler
    # one transformer per attention the arms name, on the weights loaded once; h3_full on
    # ``--grid ws1`` is ``strict`` itself
    denoisers: dict[str, tuple[Any, dict[str, Any]]] = {}
    for attention in sorted(set(attentions.values())):
        denoiser: Any = (
            hp.ParallelImageTransformer(strict, hp.canonical_grid(attention))
            if args.grid == "canonical"
            else hp.strict_transformer_for(strict, attention)
        )
        # fa4: raises here, before any replay, when FA4 is unavailable
        denoisers[attention] = (denoiser, hp.attention_record(denoiser))
    out: dict[str, Any] = {
        "stage": "replay",
        "loader": args.loader,
        "grid": args.grid,
        "environment": _environment("replay"),
        "replays": {},
    }
    ok = True
    for sub in args.dirs.split(","):
        for name in names:
            for arm in REPLAY_ARMS:
                try:
                    record, _, start = _load_arm(args.out / sub, name, arm, 0)
                except FileNotFoundError:
                    continue
                key = f"{sub}/{name}/{arm}"
                if record.get("error") or not start:
                    out["replays"][key] = {"equal": False, "error": "arm failed or has no start"}
                    ok = False
                    continue
                layout = pl.build_layout(
                    start["text_token_tags"].cpu().long(),
                    [(int(h), int(w)) for h, w in record["inputs"]["reference_grids"]],
                    tuple(int(x) for x in record["inputs"]["target_grid"]),
                )
                run_start = ht.TrajectoryStart(
                    start["start_rows"][None].float().to(device),
                    start["prompt_embeds"][None].to(device),
                    layout,
                )
                denoiser, declared = denoisers[attentions[key]]
                t0 = time.perf_counter()
                loop = ht.run_loop(denoiser, run_start, sampler=sampler, keep_inputs=False)
                torch.cuda.synchronize()
                drift = ht.first_record_drift(loop.records[0], record["step_records"])
                final = _digest(loop.final_rows[0]) == record["final_rows_sha256"]
                res = {
                    "equal": drift is None and final,
                    "first_drift": drift,
                    "final_rows_equal": final,
                    "calls": loop.calls,
                    "seconds": round(time.perf_counter() - t0, 1),
                    "loader": args.loader,
                    "grid": args.grid,
                    "torch": torch.__version__,
                    **declared,
                }
                out["replays"][key] = res
                ok &= res["equal"]
                print(key, "replay", res["equal"], flush=True)
                del loop
                torch.cuda.empty_cache()
    _write(args.out / f"replay-{args.tag}.json", out)
    print("ok", ok)
    return 0 if ok else 1


def cmd_decode(args: argparse.Namespace) -> int:
    """The stack's VAE decode of every engine arm's final rows (image venv, one GPU): secondary
    evidence next to each engine's own decode. Writes ``decode.json``."""

    from diffusers import AutoencoderKLMiniMaxH3Image

    from rl_engine.models.minimax_h3_image import canvas as cv
    from rl_engine.models.minimax_h3_image import image_vae as iv
    from rl_engine.models.minimax_h3_image import patch_pack as pp

    contract = _contract()
    names = _names(args, contract)
    ra = _tool("h3_image_runtime_adapter")
    fixtures = ra.STEP_TOOL._chain_fixtures(args.root)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = iv.load_release_vae(AutoencoderKLMiniMaxH3Image, args.root / "vae_diffusers", device)
    contract_vae = iv.ImageVAEContract(vae)
    out: dict[str, Any] = {
        "stage": "decode",
        "environment": _environment("decode"),
        "stack_decode": {},
    }
    for sub in args.dirs.split(","):
        for name in names:
            request = fixtures[name]["request"]
            plan = cv.resolve_canvas(request.height, request.width, request.min_generation_area)
            for arm in e2e.ARMS:
                try:
                    record, steps, _ = _load_arm(args.out / sub, name, arm, 0)
                except FileNotFoundError:
                    continue
                if record.get("error") or not steps:
                    continue
                r = int(record["inputs"]["num_reference_rows"])
                rows = torch.cat(
                    [steps["trajectory.5.reference_rows"], steps["trajectory.5.latent"]], dim=1
                )
                latents = pp.ImagePatchPacker().unpack_target(rows.to(device), r, plan.latent)
                decoded = contract_vae.decode(latents.float())
                output = cv.resize_output(decoded.pixels, plan)
                entry = e2e.decoded_entry(output, "image_vae_contract on the arm's final rows")
                entry["equal_to_runtime_decode"] = entry["sha256"] == record["decoded"]["sha256"]
                runtime_px = steps.get("output_uint8")
                if runtime_px is not None and tuple(runtime_px.shape) == tuple(output.shape):
                    mse = float((runtime_px.double() - output.cpu().double()).pow(2).mean())
                    entry["psnr_db_to_runtime_decode"] = (
                        10 * math.log10(255.0**2 / mse) if mse else "bitwise"
                    )
                out["stack_decode"][f"{sub}/{name}/{arm}"] = entry
    _write(args.out / "decode.json", out)
    print("decoded", len(out["stack_decode"]))
    return 0


RUNTIME_DIRS = {"diffusers": "diffusers", "vllm_omni": "vllm_omni", "sglang": "sglang"}
TOPOLOGY_DIRS = ("vllm_omni_tp4",)


def _all_arms(directory: Path) -> list[tuple[dict[str, Any], Path]]:
    found = []
    for path in sorted((directory / "arms").glob("*.json")):
        found.append((json.loads(path.read_text()), path))
    return found


def _builds(processes: dict[str, Any]) -> dict[str, str]:
    """Runtime (and topology directory) -> its torch build; one build per runtime."""

    builds: dict[str, set[str]] = {}
    for key, proc in processes.items():
        sub = key.split("/", 1)[0]
        torch_build = str((proc.get("environment") or {}).get("torch"))
        runtime = next((rt for rt, d in RUNTIME_DIRS.items() if d == sub), sub)
        builds.setdefault(runtime, set()).add(torch_build)
    for runtime, seen in builds.items():
        if len(seen) != 1:
            raise SystemExit(f"{runtime}: processes in more than one torch build: {sorted(seen)}")
    return {k: next(iter(v)) for k, v in sorted(builds.items())}


def cmd_merge(args: argparse.Namespace) -> int:
    from safetensors.torch import load_file

    contract = _contract()
    names = _names(args, contract)
    root = args.out
    bundles = {
        n: json.loads((root / "bundles" / f"{n}.json").read_text())
        for n in names
        if (root / "bundles" / f"{n}.json").exists()
    }
    arms: list[dict[str, Any]] = []
    for rt, sub in RUNTIME_DIRS.items():
        arms += [rec for rec, _ in _all_arms(root / sub)] if (root / sub).exists() else []
    topology = []
    for sub in TOPOLOGY_DIRS:
        if (root / sub).exists():
            for rec, _ in _all_arms(root / sub):
                rec = dict(rec)
                rec["topology_arm"] = sub
                topology.append(rec)
    replay: dict[str, Any] = {"processes": {}, "replays": {}}
    for path in sorted(root.glob("replay-*.json")):
        part = json.loads(path.read_text())
        replay["processes"][path.stem] = {k: part.get(k) for k in ("loader", "grid", "environment")}
        replay["replays"].update(part["replays"])
    decode = (
        json.loads((root / "decode.json").read_text()) if (root / "decode.json").exists() else {}
    )
    processes = {}
    for sub in (*RUNTIME_DIRS.values(), *TOPOLOGY_DIRS):
        for p in sorted((root / sub).glob("process*.json")) if (root / sub).exists() else []:
            processes[f"{sub}/{p.stem}"] = json.loads(p.read_text())
    builds = _builds(processes)
    report = e2e.gate(
        arms,
        bundles,
        fixtures=names,
        replays=replay["replays"],
        topology_arms=topology,
        builds=builds,
        profile=args.profile,
    )
    # reported: distances to the stack's R/R, per arm and runtime; and the R/P vs P/P pair
    dist: dict[str, Any] = {}
    for name in names:
        base_path = _arm_paths(root / "diffusers", name, "R/R", 0)[1]
        if not base_path.exists():
            continue
        base = load_file(str(base_path))
        r = int(bundles[name]["num_reference_rows"]) if name in bundles else 0
        for rt, sub in RUNTIME_DIRS.items():
            for arm in e2e.ARMS:
                p = _arm_paths(root / sub, name, arm, 0)[1]
                if p.exists():
                    dist[f"{rt}/{name}/{arm} vs diffusers R/R"] = e2e.distances(
                        load_file(str(p)), base, r
                    )
        for sub in TOPOLOGY_DIRS:
            for arm in e2e.ARMS:
                p = _arm_paths(root / sub, name, arm, 0)[1]
                if p.exists():
                    dist[f"{sub}/{name}/{arm} vs diffusers R/R"] = e2e.distances(
                        load_file(str(p)), base, r
                    )
        # against the runtime's own R/R (same build): P/P -> R/P isolates preprocessing,
        # R/P -> R/R the transformer and update, P/R -> R/R preprocessing under the strict loop
        for rt, sub in (*RUNTIME_DIRS.items(), *((t, t) for t in TOPOLOGY_DIRS)):
            own = _arm_paths(root / sub, name, "R/R", 0)[1]
            if not own.exists():
                continue
            own_t = load_file(str(own))
            for arm in ("P/P", "R/P", "P/R"):
                p = _arm_paths(root / sub, name, arm, 0)[1]
                if p.exists():
                    dist[f"{rt}/{name}/{arm} vs {rt} R/R"] = e2e.distances(
                        load_file(str(p)), own_t, r
                    )
        for rt, sub in (*RUNTIME_DIRS.items(), *((t, t) for t in TOPOLOGY_DIRS)):
            a, b = (_arm_paths(root / sub, name, x, 0)[1] for x in ("P/P", "R/P"))
            if a.exists() and b.exists():
                dist[f"{rt}/{name}/P/P vs R/P"] = e2e.distances(
                    load_file(str(a)), load_file(str(b)), r
                )
    timing = {
        f"{a.get('topology_arm') or RUNTIME_DIRS[a['runtime']]}/{a['fixture']}/{a['arm']}"
        f"/r{a['repeat']}": a["timing"].get("buckets")
        for a in arms + topology
    }
    run = e2e.seal(
        {
            "schema": e2e.SCHEMA,
            "row": e2e.ROW,
            "profile": args.profile,
            "contract": contract,
            "bundles": bundles,
            "arms": arms,
            "topology_arms": topology,
            "replay": replay,
            "decode": decode,
            "builds": builds,
            "gate": report,
            "distances": dist,
            "timing": timing,
            "processes": processes,
        }
    )
    _write(root / "final.json", run)
    print("gate", report["ok"], "seal", run["seal_sha256"][:16])
    return 0 if report["ok"] else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Second process, CPU: the seal, the gate recomputed, every step tensor re-hashed."""

    from safetensors.torch import load_file

    root = args.out
    run = json.loads((root / "final.json").read_text())
    e2e.verify_seal(run)
    names = e2e.contract_fixtures(run["contract"])
    again = e2e.gate(
        run["arms"],
        run["bundles"],
        fixtures=names,
        replays=run["replay"].get("replays", {}),
        topology_arms=run["topology_arms"],
        builds=run["builds"],
        profile=run.get("profile", e2e.DEFAULT_PROFILE),
    )
    if "attention" not in run["gate"]:
        # sealed before the gate's attention entry: its records declare none (h3_full)
        again.pop("attention", None)
    out: dict[str, Any] = {
        "seal_sha256": run["seal_sha256"],
        "seal_ok": True,
        "gate_recomputed_equal": again == run["gate"],
        "gate_ok": run["gate"]["ok"],
        "rehash": {},
        "bundles": {},
    }
    for name in names:
        try:
            e2e.load_bundle(root / "bundles", name)
            out["bundles"][name] = "ok"
        except Exception as exc:
            out["bundles"][name] = f"{type(exc).__name__}: {exc}"
    for rec in run["arms"] + run["topology_arms"]:
        if rec.get("error"):
            continue
        sub = rec.get("topology_arm") or RUNTIME_DIRS[rec["runtime"]]
        jpath, tpath, _ = _arm_paths(root / sub, rec["fixture"], rec["arm"], rec["repeat"])
        tensors = load_file(str(tpath))
        bad = e2e.rehash_records(rec["step_records"], tensors)
        decoded = e2e.decoded_entry(tensors["output_uint8"], "")["sha256"]
        if decoded != rec["decoded"]["sha256"]:
            bad.append("decoded")
        out["rehash"][f"{sub}/{rec['fixture']}/{rec['arm']}/r{rec['repeat']}"] = bad
    out["rehash_ok"] = all(not v for v in out["rehash"].values())
    out["bundles_ok"] = all(v == "ok" for v in out["bundles"].values())
    out["ok"] = bool(
        out["gate_recomputed_equal"] and out["gate_ok"] and out["rehash_ok"] and out["bundles_ok"]
    )
    _write(root / "verify.json", out)
    print("verify", out["ok"])
    return 0 if out["ok"] else 1


def _last_repeat(timing: dict[str, Any], prefix: str) -> Any:
    reps = sorted(
        int(k.rsplit("/r", 1)[1]) for k in timing if k.rsplit("/r", 1)[0] == prefix and timing[k]
    )
    return timing[f"{prefix}/r{reps[-1]}"] if reps else None


def cmd_chart(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = json.loads((args.out / "final.json").read_text())
    names = e2e.contract_fixtures(run["contract"])
    charts = args.charts or args.out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    colors = {
        "diffusers": "#2a6fdb",
        "vllm_omni": "#d9822b",
        "sglang": "#2e9d6a",
        "vllm_omni_tp4": "#8c564b",
    }
    profile = e2e.PROFILES[run.get("profile", e2e.DEFAULT_PROFILE)]
    shown = (*e2e.RUNTIMES, *profile["full_topology"])
    gpus = sorted(
        {
            str((p.get("environment") or {}).get("gpu"))
            for p in run.get("processes", {}).values()
            if (p.get("environment") or {}).get("gpu")
        }
    )
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        for rt in shown:
            for arm, style in (("P/P", "-"), ("R/P", "--"), ("P/R", ":")):
                d = run["distances"].get(f"{rt}/{name}/{arm} vs {rt} R/R")
                if not d:
                    continue
                ys = [max(s["latent"], 1e-12) for s in d["per_step"]]
                ax.plot(range(6), ys, style, marker="o", color=colors[rt], label=f"{rt} {arm}")
        d = run["distances"].get(f"vllm_omni/{name}/R/R vs diffusers R/R")
        if d and any(s["latent"] for s in d["per_step"]):
            ys = [max(s["latent"], 1e-12) for s in d["per_step"]]
            ax.plot(
                range(6),
                ys,
                "-.",
                marker="x",
                color="#777777",
                label="vllm_omni R/R vs diffusers R/R (torch build)",
            )
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("generated latent rel. L2 to the runtime's R/R")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(charts / "e2e-latent-vs-rr.png", dpi=140)
    plt.close(fig)
    # timing split, the last repeat of every matched-topology arm (warm)
    labels, rows = [], []
    for name in names:
        for rt in shown:
            for arm in e2e.ARMS:
                b = _last_repeat(run["timing"], f"{rt}/{name}/{arm}")
                if b:
                    labels.append(f"{name} {rt} {arm}")
                    rows.append([b.get(k) or 0.0 for k in e2e.BUCKETS])
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(labels) + 1.5))
    left = [0.0] * len(rows)
    palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#9d755d"]
    for k, bucket in enumerate(e2e.BUCKETS):
        vals = [row[k] for row in rows]
        ax.barh(labels, vals, left=left, color=palette[k], label=bucket)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("seconds per request" + (f" ({', '.join(gpus)})" if gpus else ""))
    ax.invert_yaxis()
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(charts / "e2e-timing-split.png", dpi=140)
    plt.close(fig)
    print("charts", sorted(p.name for p in charts.glob("*.png")))
    return 0


# --- main ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    att = (
        "the strict transformer of every strict arm: h3_full, on its own (the default); fa4, "
        "its blocks on Grid(1, 1) with FlashAttention 4. One attention per run."
    )

    d = sub.add_parser("diffusers")
    d.add_argument("--root", required=True, type=Path)
    d.add_argument("--text-encoder-root", required=True, type=Path)
    d.add_argument("--out", required=True, type=Path)
    d.add_argument("--bundles", required=True, type=Path)
    d.add_argument("--fixtures", default=None)
    d.add_argument("--repeats", type=int, default=2)
    d.add_argument("--attention", choices=e2e.ATTENTIONS, default=e2e.DEFAULT_ATTENTION, help=att)

    v = sub.add_parser("vllm")
    v.add_argument("--root", required=True, type=Path)
    v.add_argument("--out", required=True, type=Path)
    v.add_argument("--bundles", required=True, type=Path)
    v.add_argument("--mode", choices=("strict", "observe"), required=True)
    v.add_argument("--arms", default=None)
    v.add_argument("--repeats", type=int, default=2)
    v.add_argument("--fixtures", default=None)
    v.add_argument("--tp", type=int, default=1)
    v.add_argument("--ulysses", type=int, default=1)
    v.add_argument("--ring", type=int, default=1)
    v.add_argument("--text-encoder-tp", type=int, default=1)
    v.add_argument("--init-timeout", type=int, default=1800)
    v.add_argument("--attention", choices=e2e.ATTENTIONS, default=e2e.DEFAULT_ATTENTION, help=att)

    s = sub.add_parser("sglang")
    s.add_argument("--model-path", required=True, type=Path)
    s.add_argument("--root", required=True, type=Path)
    s.add_argument("--text-encoder", default=None, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--bundles", required=True, type=Path)
    s.add_argument("--mode", choices=("strict", "observe"), required=True)
    s.add_argument("--arms", default=None)
    s.add_argument("--repeats", type=int, default=2)
    s.add_argument("--fixtures", default=None)
    s.add_argument(
        "--repeat-index",
        type=int,
        default=None,
        help="serve only this repeat (one request per process with one fixture and one arm)",
    )
    s.add_argument("--tag", default="", help="names this process's serve folder and record")
    s.add_argument("--attention", choices=e2e.ATTENTIONS, default=e2e.DEFAULT_ATTENTION, help=att)
    s.add_argument(
        "--master-port",
        type=int,
        default=None,
        help="the worker's torch.distributed port (SGLang's default 30005); give processes that "
        "start together distinct ports: SGLang checks the port when it parses the arguments and "
        "binds it later, so two of them can both take the default and one fails with EADDRINUSE",
    )

    r = sub.add_parser("replay")
    r.add_argument("--root", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--fixtures", default=None)
    r.add_argument("--dirs", required=True, help="runtime directories, comma separated")
    r.add_argument("--loader", choices=("stack", "vllm"), required=True)
    r.add_argument("--grid", choices=("ws1", "canonical"), default="ws1")
    r.add_argument("--tag", required=True)
    r.add_argument(
        "--attention",
        choices=e2e.ATTENTIONS,
        default=None,
        help="refuse an arm that ran another attention (a replay always runs its arm's own)",
    )
    dc = sub.add_parser("decode")
    dc.add_argument("--root", required=True, type=Path)
    dc.add_argument("--out", required=True, type=Path)
    dc.add_argument("--fixtures", default=None)
    dc.add_argument("--dirs", default="vllm_omni,sglang,vllm_omni_tp4")

    for name in ("merge", "verify"):
        m = sub.add_parser(name)
        m.add_argument("--out", required=True, type=Path)
        m.add_argument("--fixtures", default=None)
        if name == "merge":
            m.add_argument("--profile", choices=sorted(e2e.PROFILES), default=e2e.DEFAULT_PROFILE)
    c = sub.add_parser("chart")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--charts", default=None, type=Path)

    args = p.parse_args(argv)
    return {
        "diffusers": cmd_diffusers,
        "vllm": cmd_vllm,
        "sglang": cmd_sglang,
        "replay": cmd_replay,
        "decode": cmd_decode,
        "merge": cmd_merge,
        "verify": cmd_verify,
        "chart": cmd_chart,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
