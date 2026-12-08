#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 40: SGLang probe for the strict Kimi-K3.1 rollout binding.

Runs inside the Miles Kimi-K3.1 image (SGLang + Miles) on a B200 / H100 node.

``fixture``
    Writes a config-only Kimi-K3.1 checkpoint directory: the pinned release config
    truncated to ``--layers`` decoder layers (original widths, 896 experts, top-16,
    KDA / DSA layer pattern kept), with the MXFP4 ``quantization_config`` dropped so
    SGLang's ``--load-format dummy`` builds BF16 experts with deterministic values.

``probe``
    Starts one SGLang server (``--mode native | passthrough | strict | noop_control``)
    with the flags of Miles' 4-layer K3.1 recipe and records, on deterministic token
    prompts (16 short ones, 64..512 tokens, and one of ``--long-len`` tokens that
    passes the DSA top-2048 and is chunk-prefilled):

    * prefill scores, one request at a time and 16 concurrent;
    * greedy generations with their logprobs, one at a time and 16 concurrent;
    * a few temperature-0.8 generations (the sampled-logprob path; not compared);
    * optionally (``--update``) the same after the Miles weight-update session
      (``update_weights_from_tensor`` with ``flattened_bucket``) that rewrites a
      router gate, its correction bias, a shared-expert projection and a KDA
      layer's ``A_log`` / ``dt_bias``;
    * optionally (``--tput N``) generation throughput of N concurrent requests.

    ``native`` runs stock SGLang; the other modes load
    ``rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict`` through
    ``SGLANG_EXTERNAL_MODEL_PACKAGE``. Every mode uses the same flags.

``recompute``
    Independent process: re-runs the RL-Kernel operator of every captured seam
    call (``RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR``) from its saved inputs and
    compares the result with what the server produced, bit for bit (KDA: output
    and the slot states after the step; router: logits, weights, ids; SiTU,
    RMSNorm, AttnRes mix, DSA top-k and the returned selected-token logprobs:
    output). It also checks KDA state continuity: a slot's state entering a step
    equals the state the previous captured step of the same layer left there.

``compare a.json b.json``
    FP32 bit mismatches and token mismatches between two probe outputs, key by key.

``gate``
    Aggregates a run directory into the gate verdicts of the validation doc.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Any

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

KEY = "local-k31-40"
MODES = ("native", "passthrough", "strict", "noop_control")

# Miles' 4-layer Kimi-K3.1 rollout flags (scripts/run_kimi_k3.py, rollout_bf16), plus
# what a dummy, tokenizer-less fixture needs and what strict KDA requires (no radix
# track snapshots: --disable-radix-cache). The KDA state pool has exactly as many slots
# as running requests, so a full batch holds every slot, including the last one, which
# a CUDA-graph pad row's slot -1 aliases under Python indexing (gate G8).
SERVER_FLAGS = [
    "--load-format",
    "dummy",
    "--skip-tokenizer-init",
    "--random-seed",
    "1234",
    "--skip-server-warmup",
    "--moe-runner-backend",
    "triton",
    "--mem-fraction-static",
    "0.7",
    "--disable-shared-experts-fusion",
    "--max-running-requests",
    "16",
    "--max-mamba-cache-size",
    "16",
    "--disable-radix-cache",
    "--chunked-prefill-size",
    "1024",
    "--context-length",
    "8192",
]
GRAPH_FLAGS = ["--cuda-graph-bs-decode", "1", "2", "4", "8", "16"]
EAGER_FLAGS = ["--disable-cuda-graph"]

# HF names rewritten by the weight-update session (4-layer fixture: layer 0 is the
# dense KDA layer, layer 1 the first MoE layer).
UPDATE_LAYER_MOE = 1
UPDATE_LAYER_KDA = 0


# ---------------------------------------------------------------------------- fixture
def fixture_config(layers: int) -> dict[str, Any]:
    from rl_engine.models.kimi_k31.config import load_release_config_dict

    cfg = load_release_config_dict()
    text = cfg["text_config"]
    text["num_hidden_layers"] = layers
    dsa = text["dsa_config"]
    dsa["dsa_layers"] = [i for i in dsa["dsa_layers"] if i <= layers]
    lin = text["linear_attn_config"]
    lin["full_attn_layers"] = [i for i in lin["full_attn_layers"] if i <= layers]
    lin["kda_layers"] = [i for i in lin["kda_layers"] if i <= layers]
    # BF16 experts: dummy weights are well defined for floating-point tensors only
    text.pop("quantization_config", None)
    cfg.pop("quantization_config", None)
    # no tokenizer / image processor files: SGLang's ModelConfig reads this flag and
    # skips the multimodal processor (the CLI's --language-model-only is limited to
    # other architectures); the vision tower is still built, and never called
    cfg["language_model_only"] = True
    return cfg


def cmd_fixture(a: argparse.Namespace) -> None:
    os.makedirs(a.out, exist_ok=True)
    cfg = fixture_config(a.layers)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(a.out, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": cfg["bos_token_id"], "eos_token_id": cfg["eos_token_id"]}, f)
    text = cfg["text_config"]
    print(
        json.dumps(
            {
                "out": a.out,
                "layers": a.layers,
                "kda_layers": text["linear_attn_config"]["kda_layers"],
                "dsa_layers": text["dsa_config"]["dsa_layers"],
                "experts": text["num_experts"],
            }
        )
    )


# ---------------------------------------------------------------------------- prompts
def prompts(long_len: int) -> list[list[int]]:
    import torch

    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(16):
        n = 64 + 32 * i  # 64 .. 544
        out.append(torch.randint(1000, 160000, (n,), generator=g).tolist())
    out.append(torch.randint(1000, 160000, (long_len,), generator=g).tolist())
    return out


# ----------------------------------------------------------------------------- server
class Server:
    def __init__(self, a: argparse.Namespace, log: str):
        from rl_engine.integrations.common import kimi_k31_strict_env as contract
        from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import rollout_env

        env = {k: v for k, v in os.environ.items() if not k.startswith(contract.PREFIX)}
        env = rollout_env.server_env(a.mode, env)
        env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        if a.mode != "native":
            if a.readback:
                env[contract.READBACK_DIR] = a.readback
            if a.capture:
                env[rollout_env.SGLANG_CAPTURE_DIR] = a.capture
                env[rollout_env.SGLANG_CAPTURE_LIMIT] = str(a.capture_limit)
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            a.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(a.port),
            "--admin-api-key",
            KEY,
            "--tp-size",
            str(a.tp),
            *SERVER_FLAGS,
            *(EAGER_FLAGS if a.eager else GRAPH_FLAGS),
            *a.extra,
        ]
        self.port = a.port
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"server died, see {log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5)
                self.startup_s = time.time() - t0
                return
            except Exception:
                if time.time() - t0 > 2400:
                    raise SystemExit("server start timeout")
                time.sleep(5)

    def post(self, path: str, obj: dict, timeout: int = 3600) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(obj).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode()[:2000]}") from exc
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"text": body[:200]}

    def get(self, path: str) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", headers={"Authorization": f"Bearer {KEY}"}
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return {"status": r.status, "body": r.read().decode()[:200]}

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(120)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def score(server: Server, ids: list[int]) -> list[float]:
    """Prefill logprobs of every prompt token after the first."""
    out = server.post(
        "/generate",
        {
            "input_ids": ids,
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {"max_new_tokens": 0, "temperature": 0},
        },
    )
    return [x[0] for x in out["meta_info"]["input_token_logprobs"]][1:]


def generate(server: Server, ids: list[int], n: int) -> dict:
    out = server.post(
        "/generate",
        {
            "input_ids": ids,
            "return_logprob": True,
            "sampling_params": {"max_new_tokens": n, "temperature": 0, "ignore_eos": True},
        },
    )
    rows = out["meta_info"]["output_token_logprobs"]
    return {"tokens": [t for _, t, _ in rows], "logprobs": [lp for lp, _, _ in rows]}


def generate_sampled(server: Server, ids: list[int], n: int) -> dict:
    """Temperature 0.8 sampling: the returned logprobs are of ``logits / temperature``
    (not compared across servers: the tokens are random; the capture recompute checks them)."""
    out = server.post(
        "/generate",
        {
            "input_ids": ids,
            "return_logprob": True,
            "sampling_params": {"max_new_tokens": n, "temperature": 0.8, "ignore_eos": True},
        },
    )
    rows = out["meta_info"]["output_token_logprobs"]
    return {"tokens": [t for _, t, _ in rows], "logprobs": [lp for lp, _, _ in rows]}


TOP_K = 128  # Miles' K3.1 score-centering recipe: --rollout-top-logprobs-num 128
TOKEN_IDS = [0, 1, 7, 100, 1000, 65535]


def _flat_b64(meta: dict, field: str, dtype: str, shape: list[int]) -> list:
    import base64

    import numpy as np

    wire = np.dtype(meta[f"{field}_flat_b64_dtype"]).newbyteorder("<")
    raw = base64.b64decode(meta[f"{field}_flat_b64"])
    return np.frombuffer(raw, dtype=wire).astype(dtype).reshape(shape).tolist()


def generate_topk(server: Server, ids: list[int], n: int, temperature: float = 0.8) -> dict:
    """Miles' score-centering request: sampled tokens with the top-128 candidates as
    base64 flat arrays, explicit temperature / top_p / top_k / min_p."""
    out = server.post(
        "/generate",
        {
            "input_ids": ids,
            "return_logprob": True,
            "top_logprobs_num": TOP_K,
            "return_flat_raw_output_top_logprobs": True,
            "return_flat_raw_top_logprobs_b64": True,
            "sampling_params": {"max_new_tokens": n, "temperature": temperature, "top_p": 1.0,
                                "top_k": -1, "min_p": 0.0, "ignore_eos": True},
        },
    )  # fmt: skip
    meta = out["meta_info"]
    rows = meta["output_token_logprobs"]
    shape = meta["output_top_logprobs_shape"]
    return {
        "tokens": [t for _, t, _ in rows],
        "logprobs": [lp for lp, _, _ in rows],
        "top_ids": _flat_b64(meta, "output_top_logprobs_idx", "int64", shape),
        "top_vals": _flat_b64(meta, "output_top_logprobs_val", "float32", shape),
    }


def generate_topk_greedy(server: Server, ids: list[int], n: int) -> dict:
    """The same request greedy. The fixture's next-token distribution is close to flat
    over the vocabulary, so a token sampled at temperature 0.8 is almost never among the
    top 128; the greedy token is the top candidate, which lets G7 check that a served
    candidate value equals the token's returned logprob bit for bit."""
    return generate_topk(server, ids, n, temperature=0.0)


def generate_token_ids(server: Server, ids: list[int], n: int) -> dict:
    """Greedy tokens with the logprobs of fixed token ids at every step."""
    out = server.post(
        "/generate",
        {
            "input_ids": ids,
            "return_logprob": True,
            "token_ids_logprob": TOKEN_IDS,
            "sampling_params": {"max_new_tokens": n, "temperature": 0, "ignore_eos": True},
        },
    )
    meta = out["meta_info"]
    rows = meta["output_token_logprobs"]
    return {
        "tokens": [t for _, t, _ in rows],
        "logprobs": [lp for lp, _, _ in rows],
        "token_ids_vals": [[e[0] for e in step] for step in meta["output_token_ids_logprobs"]],
        "token_ids": [[e[1] for e in step] for step in meta["output_token_ids_logprobs"]],
    }


SHRINK_LEN, SHRINK_SHORT, SHRINK_AT = 24, (0, 8), 4


def shrink_probe(server: Server, ps: list[list[int]]) -> dict:
    """16 greedy requests in one batch (one prefill batch, decode graph bucket 16), then
    the same batch with one request stopping after SHRINK_AT tokens: from there the
    decode graph replays with a pad row. The survivors must match the full batch."""
    batch = [p[:48] for p in ps[:16]]

    def run(lens: list[int]) -> list[dict]:
        out = server.post(
            "/generate",
            {
                "input_ids": batch,
                "return_logprob": True,
                "sampling_params": [
                    {"max_new_tokens": n, "temperature": 0, "ignore_eos": True} for n in lens
                ],
            },
        )
        rows = [o["meta_info"]["output_token_logprobs"] for o in out]
        return [{"tokens": [t for _, t, _ in r], "logprobs": [lp for lp, _, _ in r]} for r in rows]

    res: dict[str, Any] = {"ref": run([SHRINK_LEN] * 16)}
    for short in SHRINK_SHORT:
        lens = [SHRINK_LEN] * 16
        lens[short] = SHRINK_AT
        res[f"short{short}"] = run(lens)
    return res


def run_many(fn, args: list, workers: int) -> list:
    if workers == 1:
        return [fn(*x) for x in args]
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda x: fn(*x), args))


def _rand(shape, seed: int, lo: float, hi: float, dtype):
    import torch

    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo).to(dtype)


def fixture_init_tensors(layers: int) -> list[tuple[str, Any]]:
    """The first load every server receives (weights version 1), identical in every mode.

    SGLang's dummy loader draws every parameter from U(-1e-3, 1e-3), norm weights
    included, which leaves each logprob within ~1e-5 of -log(vocab): outputs would
    not react to the layers. Setting every norm weight to 1 (biases 0) makes them
    react. The DSA indexer weights ride along because SGLang's K3.1 ``load_weights``
    requires all of them in the first ``load_weights`` call.
    """
    import torch

    from rl_engine.models.kimi_k31.config import load_release_config_dict

    text = load_release_config_dict()["text_config"]
    hidden = text["hidden_size"]
    dsa = text["dsa_config"]
    idx_heads, idx_dim = dsa["index_num_heads"], dsa["index_head_dim"]
    lin = text["linear_attn_config"]
    bf16, fp32 = torch.bfloat16, torch.float32
    out: list[tuple[str, Any]] = []
    root = "language_model.model"
    for i in range(layers):
        layer = f"{root}.layers.{i}"
        names = ["input_layernorm", "post_attention_layernorm", "mlp_res_norm",
                 "self_attention_res_norm"]  # fmt: skip
        out += [(f"{layer}.{n}.weight", torch.ones(hidden, dtype=bf16)) for n in names]
        if i + 1 in dsa["dsa_layers"]:
            att = f"{layer}.self_attn"
            out += [
                (f"{att}.q_a_layernorm.weight", torch.ones(text["q_lora_rank"], dtype=bf16)),
                (f"{att}.kv_a_layernorm.weight", torch.ones(text["kv_lora_rank"], dtype=bf16)),
                (f"{att}.indexer.k_norm.weight", torch.ones(idx_dim, dtype=fp32)),
                (f"{att}.indexer.k_norm.bias", torch.zeros(idx_dim, dtype=fp32)),
                (f"{att}.indexer.wq_b.weight",
                 _rand((idx_heads * idx_dim, text["q_lora_rank"]), 100 + i, -1e-3, 1e-3, bf16)),
                (f"{att}.indexer.wk.weight", _rand((idx_dim, hidden), 200 + i, -1e-3, 1e-3, bf16)),
                (f"{att}.indexer.weights_proj.weight",
                 _rand((idx_heads, hidden), 300 + i, -1e-3, 1e-3, bf16)),
            ]  # fmt: skip
        else:
            out.append(
                (f"{layer}.self_attn.o_norm.weight", torch.ones(lin["head_dim"], dtype=bf16))
            )
        if i >= text["first_k_dense_replace"]:
            out.append((
                f"{layer}.block_sparse_moe.routed_expert_norm.weight",
                torch.ones(text["routed_expert_hidden_size"], dtype=bf16),
            ))  # fmt: skip
    out += [(f"{root}.norm.weight", torch.ones(hidden, dtype=bf16)),
            (f"{root}.output_attn_res_norm.weight", torch.ones(hidden, dtype=bf16))]  # fmt: skip
    return out


def update_tensors() -> list[tuple[str, Any]]:
    """The online update under test (weights version 2): same bits in every run and mode."""
    import torch

    from rl_engine.models.kimi_k31.config import load_release_config_dict

    text = load_release_config_dict()["text_config"]
    hidden, experts = text["hidden_size"], text["num_experts"]
    shared = text["moe_intermediate_size"] * text["num_shared_experts"]
    heads = text["linear_attn_config"]["num_heads"]
    head_dim = text["linear_attn_config"]["head_dim"]
    moe = f"language_model.model.layers.{UPDATE_LAYER_MOE}.block_sparse_moe"
    kda = f"language_model.model.layers.{UPDATE_LAYER_KDA}.self_attn"
    bf16, fp32 = torch.bfloat16, torch.float32
    return [
        (f"{moe}.gate.weight", _rand((experts, hidden), 11, -0.05, 0.05, bf16)),
        (f"{moe}.shared_experts.gate_proj.weight", _rand((shared, hidden), 12, -0.02, 0.02, bf16)),
        (f"{moe}.gate.e_score_correction_bias", _rand((experts,), 13, -0.01, 0.01, fp32)),
        (f"{kda}.A_log", _rand((heads,), 14, -0.5, 0.5, fp32)),
        (f"{kda}.dt_bias", _rand((heads * head_dim,), 15, -0.5, 0.5, fp32)),
    ]


def weight_update(server: Server, tp: int, named: list[tuple[str, Any]]) -> dict:
    """The Miles weight-update session with one ``flattened_bucket`` (mixed dtypes)."""
    import torch
    from sglang.srt.utils import MultiprocessingSerializer

    try:
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
    except ImportError:  # older layout
        from sglang.srt.model_executor.model_runner import FlattenedTensorBucket

    results = [server.post("/pause_generation", {"mode": "retract"})]
    results.append(server.get("/flush_cache"))
    results.append(server.post("/begin_weight_update", {"selector": "all", "sync_base": True}))
    for group in ([(n, t.cuda()) for n, t in named],):
        bucket = FlattenedTensorBucket(named_tensors=group)
        data = {
            "flattened_tensor": bucket.get_flattened_tensor(),
            "metadata": bucket.get_metadata(),
        }
        torch.cuda.synchronize()
        blob = MultiprocessingSerializer.serialize(data, output_str=True)
        results.append(
            server.post(
                "/update_weights_from_tensor",
                {
                    "serialized_named_tensors": [blob] * tp,
                    "load_format": "flattened_bucket",
                    "selector": "all",
                },
            )
        )
        del group, bucket, data
        torch.cuda.empty_cache()
    results.append(server.post("/end_weight_update", {"expected_lora_checksums": None}))
    results.append(server.post("/continue_generation", {}))
    return {"updated": [n for n, _ in named], "responses": results}


def cmd_probe(a: argparse.Namespace) -> None:
    ps = prompts(a.long_len)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    server = Server(a, a.log)
    res: dict[str, Any] = {
        "mode": a.mode,
        "eager": a.eager,
        "tp": a.tp,
        "prompt_lens": [len(p) for p in ps],
        "max_new_tokens": a.max_new_tokens,
        "startup_s": server.startup_s,
        "flags": server.cmd[3:],
    }
    gen_args = [(server, p, a.max_new_tokens) for p in ps]
    timing = res["seconds"] = {}

    def block(suffix: str) -> None:
        for key, fn, args, workers in (
            ("prefill_solo", score, [(server, p) for p in ps], 1),
            ("prefill_conc16", score, [(server, p) for p in ps], 16),
            ("gen_solo", generate, gen_args, 1),
            ("gen_conc16", generate, gen_args, 16),
            ("gen_sampled", generate_sampled, [(server, p, 8) for p in ps[:4]], 4),
            ("gen_topk", generate_topk, [(server, p, 8) for p in ps[:3] + ps[-1:]], 4),
            ("gen_topk_greedy", generate_topk_greedy, [(server, p, 4) for p in ps[:2]], 2),
            ("gen_tokenids", generate_token_ids, [(server, p, 4) for p in ps[:2]], 2),
        ):
            t0 = time.time()
            res[key + suffix] = run_many(fn, args, workers)
            timing[key + suffix] = time.time() - t0

    try:
        res["fixture_init"] = weight_update(server, a.tp, fixture_init_tensors(a.layers))
        block("")
        res["gen_shrink"] = shrink_probe(server, ps)
        if a.tput:
            short = ps[:16]
            args = [(server, short[i % 16], a.tput_tokens) for i in range(a.tput)]
            # warm every batch shape the timed round hits (eager servers compile and tune
            # per shape on first use; graph servers replay their captured graphs)
            run_many(generate, args, a.tput)
            t0 = time.time()
            out = run_many(generate, args, a.tput)
            dt = time.time() - t0
            ntok = sum(len(g["tokens"]) for g in out)
            res["throughput"] = {
                "requests": a.tput,
                "new_tokens_per_request": a.tput_tokens,
                "tokens": ntok,
                "seconds": dt,
                "tokens_per_s": ntok / dt,
            }
        if a.update:
            res["weight_update"] = weight_update(server, a.tp, update_tensors())
            block("_upd")
    finally:
        server.close()
        with open(a.out, "w") as f:
            json.dump(res, f)
    print(json.dumps({"out": a.out, "throughput": res.get("throughput")}, indent=1))


# ---------------------------------------------------------------------------- compare
def _bits(values: list):
    import torch

    return torch.tensor(
        [float("nan") if v is None else v for v in values], dtype=torch.float32
    ).view(torch.int32)


def compare_lists(x: list, y: list) -> dict:
    out: dict[str, Any] = {"rows": len(x), "values": 0, "bit_mismatch": 0, "token_mismatch_rows": 0}
    for u, v in zip(x, y, strict=True):
        if isinstance(u, dict):
            if u["tokens"] != v["tokens"]:
                out["token_mismatch_rows"] += 1
                # first divergence: logprobs before it are still comparable
                k = next(i for i, (s, t) in enumerate(zip(u["tokens"], v["tokens"])) if s != t)
                u, v = u["logprobs"][: k + 1], v["logprobs"][: k + 1]
            else:
                u, v = u["logprobs"], v["logprobs"]
        out["values"] += len(u)
        bu, bv = _bits(u), _bits(v)
        out["bit_mismatch"] += int((bu != bv).sum())
        if u:
            import torch

            d = (bu.view(torch.float32) - bv.view(torch.float32)).abs()
            out["max_abs"] = max(out.get("max_abs", 0.0), float(d.max()))
    return out


SERIES = (
    "prefill_solo",
    "prefill_conc16",
    "gen_solo",
    "gen_conc16",
    "prefill_solo_upd",
    "prefill_conc16_upd",
    "gen_solo_upd",
    "gen_conc16_upd",
)


def _gen_in_window(row: dict, prompt_len: int, prefill_limit: int) -> dict:
    """Decode steps whose query sees as many keys as the last kept prefill position."""
    # prefill position j attends j + 2 keys and the window keeps j < prefill_limit; decode
    # step s of a prompt of length L attends L + s keys
    n = max(0, prefill_limit + 2 - prompt_len)
    return {"tokens": row["tokens"][:n], "logprobs": row["logprobs"][:n]}


def compare_runs(x: dict, y: dict, prefill_limit: int | None = None) -> dict:
    """Series by series; ``prefill_limit`` keeps the first N scored positions per prompt
    and the decode steps that see no more keys than those positions."""
    out = {}
    for k in SERIES:
        if k in x and k in y:
            u, v = x[k], y[k]
            if prefill_limit is not None and k.startswith("prefill"):
                u, v = [r[:prefill_limit] for r in u], [r[:prefill_limit] for r in v]
            elif prefill_limit is not None and k.startswith("gen"):
                lens = x["prompt_lens"]
                u = [_gen_in_window(r, n, prefill_limit) for r, n in zip(u, lens, strict=True)]
                v = [_gen_in_window(r, n, prefill_limit) for r, n in zip(v, lens, strict=True)]
            out[k] = compare_lists(u, v)
    return out


def _topk_window() -> int:
    """Scored positions whose query sees at most index_topk keys (DSA selects all)."""
    from rl_engine.models.kimi_k31.config import load_release_config_dict

    # position j scores token j + 1, whose query attends to j + 2 keys
    return load_release_config_dict()["text_config"]["dsa_config"]["index_topk"] - 1


def topk_consistency(run: dict) -> dict:
    """What a score-centering client reads, as served: per generated token TOP_K distinct
    candidate ids, values non-increasing, the sampled token's candidate value equal to
    its returned logprob bit for bit (wherever the token is a candidate: always in the
    greedy series, rarely at temperature 0.8 on the fixture); token-id logprobs for every
    requested id."""
    import struct

    def bits(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    out = {"tokens": 0, "bad_width": 0, "duplicate_ids": 0, "not_sorted": 0,
           "sampled_candidates": 0, "sampled_value_mismatch": 0, "token_id_rows": 0,
           "token_id_bad": 0}  # fmt: skip
    for key in [k for k in run if k.startswith("gen_topk")]:
        for row in run[key]:
            for t, lp, ids, vals in zip(row["tokens"], row["logprobs"], row["top_ids"],
                                        row["top_vals"], strict=True):  # fmt: skip
                out["tokens"] += 1
                out["bad_width"] += len(ids) != TOP_K
                out["duplicate_ids"] += len(set(ids)) != len(ids)
                out["not_sorted"] += any(a < b for a, b in zip(vals, vals[1:]))
                if t in ids:
                    out["sampled_candidates"] += 1
                    out["sampled_value_mismatch"] += bits(vals[ids.index(t)]) != bits(lp)
    for key in [k for k in run if k.startswith("gen_tokenids")]:
        for row in run[key]:
            for ids, vals in zip(row["token_ids"], row["token_ids_vals"], strict=True):
                out["token_id_rows"] += 1
                out["token_id_bad"] += ids != TOKEN_IDS or len(vals) != len(TOKEN_IDS)
    out["ok"] = (
        out["tokens"] > 0
        and out["sampled_candidates"] > 0
        and out["token_id_rows"] > 0
        and not any(out[k] for k in ("bad_width", "duplicate_ids", "not_sorted",
                                     "sampled_value_mismatch", "token_id_bad"))  # fmt: skip
    )
    return out


def shrink_check(run: dict | None) -> dict | None:
    """Survivors of a mid-decode batch shrink vs the full batch, bitwise."""
    if not run or "gen_shrink" not in run:
        return None
    s = run["gen_shrink"]
    out: dict[str, Any] = {}
    for short in SHRINK_SHORT:
        rows = s[f"short{short}"]
        survivors = [i for i in range(len(rows)) if i != short]
        cmp = compare_lists([s["ref"][i] for i in survivors], [rows[i] for i in survivors])
        cmp["short_row_prefix_equal"] = (
            rows[short]["tokens"] == s["ref"][short]["tokens"][:SHRINK_AT]
        )
        cmp["diverged_rows"] = [
            i for i in survivors
            if s["ref"][i]["tokens"] != rows[i]["tokens"]
            or bool((_bits(s["ref"][i]["logprobs"]) != _bits(rows[i]["logprobs"])).any())
        ]  # fmt: skip
        out[f"short{short}"] = cmp
    out["ok"] = all(
        v["bit_mismatch"] == 0 and v["token_mismatch_rows"] == 0 and v["short_row_prefix_equal"]
        for v in out.values()
    )
    return out


def _solo_equal(cmp: dict) -> bool:
    return all(
        v["bit_mismatch"] == 0 and v["token_mismatch_rows"] == 0
        for k, v in cmp.items()
        if "solo" in k
    )


def cmd_compare(a: argparse.Namespace) -> None:
    x, y = (json.load(open(p)) for p in (a.a, a.b))
    print(json.dumps(compare_runs(x, y), indent=1))


# -------------------------------------------------------------------------- recompute
def _eq(a, b) -> int:
    """Number of differing elements, bitwise (shape mismatch counts every element)."""
    import torch

    if a is None or b is None:
        return 0 if a is None and b is None else -1
    if a.shape != b.shape:
        return max(a.numel(), b.numel())
    if a.dtype.is_floating_point:
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return int((a.contiguous().view(width) != b.to(a.dtype).contiguous().view(width)).sum())
    return int((a != b.to(a.dtype)).sum())


def recompute_kda(rec: dict) -> dict:
    import torch

    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_decode_

    q, k, v = rec["q"].cuda(), rec["k"].cuda(), rec["v"].cuda()
    lb = rec["lower_bound"]
    contract = KDAContract(
        num_heads=q.shape[1],
        num_v_heads=v.shape[1],
        head_k_dim=q.shape[2],
        head_v_dim=v.shape[2],
        gate_mode="softplus" if lb is None else "lower_bound_sigmoid",
        lower_bound=None if lb is None else float(lb),
    )
    pool = rec["state_before"].cuda().clone()
    idx = torch.arange(pool.shape[0], dtype=torch.int64, device="cuda")
    out = kda_decode_(
        q, k, v, rec["g"].cuda(), rec["beta"].cuda(), rec["A_log"].cuda(), rec["dt_bias"].cuda(),
        pool, idx, contract=contract, impl=rec["impl"], cu_seqlens=rec["cu_seqlens"],
        out_dtype=v.dtype,
    )  # fmt: skip
    served = rec["out"].cuda().reshape(out.shape)
    return {
        "out_mismatch": _eq(out, served),
        "state_mismatch": _eq(pool, rec["state_after"].cuda()),
        "elements": out.numel() + pool.numel(),
    }


_AUX: dict[str, Any] = {}


def recompute_router(rec: dict) -> dict:
    import torch

    from rl_engine.kernels.ops.cuda.router.k31_router import k31_route_topk_cuda
    from rl_engine.ops.router.k31_router import k31_gate_logits

    path = os.path.join(rec["_dir"], rec["gate_weight_file"])
    if path not in _AUX:
        _AUX[path] = torch.load(path).cuda()
    hidden, w = rec["hidden"].cuda(), _AUX[path]
    logits = k31_gate_logits(hidden.contiguous(), w.float().contiguous())
    served_logits = rec["logits"].cuda()
    # top-k from the served logits isolates the top-k kernel from the GEMM
    weights, ids = k31_route_topk_cuda(
        served_logits.float().contiguous(),
        rec["bias"].cuda().float().contiguous(),
        rec["routed_scaling_factor"],
    )
    return {
        "logits_mismatch": _eq(logits, served_logits),
        "weights_mismatch": _eq(weights, rec["weights"].cuda()),
        "ids_mismatch": _eq(ids, rec["ids"].cuda()),
        "elements": logits.numel() + 2 * weights.numel(),
    }


def recompute_situ(rec: dict) -> dict:
    from rl_engine.ops.activation.situ_glu import situ_glu

    x = rec["x"].cuda()
    out = situ_glu(x, beta=rec["beta"], linear_beta=rec["linear_beta"], impl=rec["impl"])
    return {"out_mismatch": _eq(out, rec["out"].cuda()), "elements": out.numel()}


def recompute_rmsnorm(rec: dict) -> dict:
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.contract_seams import (
        rms_norm,
    )

    out = rms_norm(rec["x"].cuda(), rec["weight"].cuda(), rec["eps"])
    return {"out_mismatch": _eq(out, rec["out"].cuda()), "elements": out.numel()}


def recompute_attn_res(rec: dict) -> dict:
    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    prefix = rec["prefix"].cuda()
    out = attn_res_mix(
        prefix, rec["bank"].cuda(), rec["norm_weight"].cuda(), rec["proj_weight"].cuda(),
        contract=AttnResContract(hidden=prefix.shape[-1], eps=rec["eps"]), impl=rec["impl"],
    )  # fmt: skip
    return {"out_mismatch": _eq(out, rec["out"].cuda()), "elements": out.numel()}


def recompute_dsa_topk(rec: dict) -> dict:
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.contract_seams import (
        dsa_topk,
    )

    out = dsa_topk(
        rec["score"].cuda(), rec["starts"].cuda(), rec["ends"].cuda(), rec["topk"], rec["impl"]
    )
    return {"out_mismatch": _eq(out, rec["out"].cuda()), "elements": out.numel()}


def recompute_logp(rec: dict) -> dict:
    """WS2 at TP 1 with the served contract's tile count: ``num_vocab_tiles`` are global
    tiles of the whole vocabulary, so the op is TP-invariant (each rank reduces the
    tiles of its shard, the merge runs in global tile order). Top-logprob and token-id
    captures are checked against the same normaliser."""
    import torch

    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.contract_seams import (
        _logp_op,
    )

    z, ids = rec["z"].cuda(), rec["ids"].cuda().reshape(-1).long()
    rows, vocab = z.shape
    spec = LogprobContract(
        role=LogprobRole.INFER,
        dtype=LogprobDType.FP32,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(
            tp_rank=0, tp_world_size=1, vocab_shard_bounds=((0, vocab),),
            real_vocab_size=vocab, padded_vocab_size=vocab,
        ),
        reduction=ReductionSpec(),
    )  # fmt: skip
    out, lse = _logp_op(rec["impl"]).apply(
        z, ids, contract=spec, num_vocab_tiles=rec["num_vocab_tiles"]
    )
    served = rec["out"].cuda().reshape(-1)
    res = {"out_mismatch": _eq(out, served.float()), "elements": out.numel()}
    if rec.get("top_nums"):
        top = _recompute_top_logprobs(rec, z, lse)
        res["elements"] += top.pop("top_elements")
        res.update(top)
    if rec.get("token_ids_req"):
        bad = n = 0
        for r, (wanted, got) in enumerate(zip(rec["token_ids_req"], rec["token_ids_vals"],
                                              strict=True)):  # fmt: skip
            want = z[r, torch.tensor(wanted, dtype=torch.long, device=z.device)] - lse[r]
            bad += _eq(want, got.cuda().float())
            n += len(wanted)
        res["token_ids_mismatch"] = bad
        res["elements"] += n
    return res


def _recompute_top_logprobs(rec: dict, z: Any, lse: Any) -> dict:
    """Top-k ids by the PyTorch golden of the stable top-k (higher value first, equal FP32
    bits to the larger id), values ``z[id] - lse`` of the TP1 WS2 recompute."""
    import torch

    from rl_engine.kernels.ops.pytorch.topk.stable_topk import stable_topk_per_row

    nums = rec["top_nums"]
    rows, vocab = z.shape
    starts = torch.zeros(rows, dtype=torch.int32, device=z.device)
    ends = torch.full((rows,), vocab, dtype=torch.int32, device=z.device)
    ids = stable_topk_per_row(z, starts, ends, max(nums)).long()
    vals = z.gather(1, ids) - lse[:, None]
    ids_bad = vals_bad = n = 0
    for r, k in enumerate(nums):
        ids_bad += _eq(ids[r, :k], rec["top_ids"][r].cuda().long())
        vals_bad += _eq(vals[r, :k], rec["top_vals"][r].cuda().float())
        n += 2 * k
    return {"top_ids_mismatch": ids_bad, "top_vals_mismatch": vals_bad, "top_elements": n}


def recompute_kda_conv(rec: dict) -> dict:
    """#983's short conv on the captured input and conv state (the rows of live slots)."""
    import torch

    from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv, kda_short_conv_decode_

    x, w = rec["x"].cuda().contiguous(), rec["weight"].cuda().contiguous()
    before = rec["state_before"].cuda().contiguous()
    if "seq_lens" in rec:  # extend: packed sequences, zero state where there is no prefix
        cu = torch.tensor([0, *torch.tensor(rec["seq_lens"]).cumsum(0).tolist()],
                          dtype=torch.int32)  # fmt: skip
        out, after = kda_short_conv(x, w, cu, before)
        live = slice(None)
        out_live = out
        served_out = rec["out"].cuda()
    else:  # decode: one token per row; CUDA-graph pad rows (slot -1) are not compared
        after = before.clone()
        rows = torch.arange(x.shape[0], dtype=torch.int64, device=x.device)
        out = kda_short_conv_decode_(x, w, after, rows, check_slots=False)
        live = rec["slots"].cuda() >= 0
        out_live, served_out = out[live], rec["out"].cuda()[live]
    return {
        "out_mismatch": _eq(out_live, served_out),
        "state_mismatch": _eq(after[live], rec["state_after"].cuda()[live]),
        "elements": out_live.numel(),
    }


def recompute_kda_norm(rec: dict) -> dict:
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.kda_contract_seams import (
        gated_norm,
    )

    out = gated_norm(rec["x"].cuda(), rec["gate"].cuda(), rec["weight"].cuda(), rec["eps"])
    return {"out_mismatch": _eq(out, rec["out"].cuda()), "elements": out.numel()}


RECOMPUTE = {
    "kda": recompute_kda,
    "router_top16": recompute_router,
    "situ_glu": recompute_situ,
    "rmsnorm": recompute_rmsnorm,
    "attn_res": recompute_attn_res,
    "dsa_topk": recompute_dsa_topk,
    "logp": recompute_logp,
    "kda_conv": recompute_kda_conv,
    "kda_norm": recompute_kda_norm,
}


def _mismatches(row: dict) -> int:
    """Differing elements of one call (a missing tensor on one side counts as 1)."""
    return sum(v if v >= 0 else 1 for k, v in row.items() if k.endswith("_mismatch"))


def kda_continuity(records: list[tuple[str, dict]]) -> dict:
    """Pairs (step i, step i+1) of one layer and slot: state in == state the last step left.

    Valid for an eager server whose capture limit covered every step of the run
    (the probe's capture server). A row whose request starts here (prefix 0, state
    zeroed) starts a new chain.
    """
    chains: dict[tuple, Any] = {}
    checked = mismatched = 0
    for _, rec in records:
        # KDA layer ordinal within the forward (dummy weights make layers' A_log equal)
        layer = rec.get("kda_layer")
        if layer is None:
            layer = hashlib.sha1(rec["A_log"].numpy().tobytes()).hexdigest()[:12]
        prefix = rec.get("prefix_lens")
        for row, slot in enumerate(rec["slots"].tolist()):
            key = (layer, slot)
            fresh = prefix is not None and int(prefix[row]) == 0
            if not fresh and key in chains:
                checked += 1
                mismatched += int(_eq(rec["state_before"][row], chains[key]) != 0)
            chains[key] = rec["state_after"][row]
    return {"pairs_checked": checked, "pairs_mismatched": mismatched}


def cmd_recompute(a: argparse.Namespace) -> None:
    import torch

    files = sorted(
        p for p in glob.glob(os.path.join(a.captures, "*.pt"))
        if not os.path.basename(p).startswith("aux-")
    )  # fmt: skip
    summary: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    kda_by_pid: dict[str, list] = defaultdict(list)
    pruned_kept: dict[tuple[str, str, bool], int] = defaultdict(int)
    modes = set()
    for path in files:
        rec = torch.load(path, weights_only=False)
        rec["_dir"] = a.captures
        modes.add(rec["mode"])
        seam = rec["seam"]
        kind = rec["kind"]
        group = "-".join(kind.split("-")[:2])  # forward kind + weights version
        row = RECOMPUTE[seam](rec)
        if a.prune is not None:
            # keep the first ``prune`` matching and mismatching files of each seam and
            # group as evidence; the rest are checked and need no disk
            kept = pruned_kept[(seam, group, _mismatches(row) > 0)]
            if kept >= a.prune:
                os.remove(path)
            else:
                pruned_kept[(seam, group, _mismatches(row) > 0)] = kept + 1
        agg = summary[seam][group]
        agg["calls"] = agg.get("calls", 0) + 1
        agg["mismatched_calls"] = agg.get("mismatched_calls", 0) + int(_mismatches(row) > 0)
        agg["mismatched_elements"] = agg.get("mismatched_elements", 0) + _mismatches(row)
        agg["elements"] = agg.get("elements", 0) + row["elements"]
        if seam == "kda":
            pid = os.path.basename(path).split("-")[-2]
            seq = int(os.path.basename(path).split("-")[-1].split(".")[0])
            keep = ("A_log", "kda_layer", "kind", "slots", "prefix_lens", "state_before",
                    "state_after")  # fmt: skip
            kda_by_pid[pid].append((seq, {k: rec[k] for k in keep}))
    continuity = {}
    for pid, recs in kda_by_pid.items():
        recs.sort(key=lambda x: x[0])
        continuity[pid] = kda_continuity([(str(s), r) for s, r in recs])
    total_bad = sum(g["mismatched_calls"] for s in summary.values() for g in s.values())
    total = sum(g["calls"] for s in summary.values() for g in s.values())
    out = {
        "captures": a.captures,
        "files": len(files),
        "modes": sorted(modes),
        "calls": total,
        "mismatched_calls": total_bad,
        "per_seam": {s: dict(g) for s, g in summary.items()},
        "kda_continuity": continuity,
        "device": torch.cuda.get_device_name(),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------- gate
def ledger_verdict(snapshot: dict, mode: str) -> dict:
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.dispatch import (
        ledger_verdict as verdict,
    )

    return verdict(snapshot, mode)


def _last_readback(directory: str) -> dict[str, dict]:
    lines = {}
    for path in sorted(glob.glob(os.path.join(directory, "rollout-r*-p*.jsonl"))):
        with open(path) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        if rows:
            lines[os.path.basename(path)] = rows[-1]
    return lines


def cmd_gate(a: argparse.Namespace) -> None:
    d = a.run_dir

    def load(name: str) -> dict | None:
        p = os.path.join(d, name)
        return json.load(open(p)) if os.path.exists(p) else None

    native, passthrough = load("probe-native.json"), load("probe-passthrough.json")
    native2 = load("probe-native-repeat.json")
    window = _topk_window()
    strict_g, strict_e = load("probe-strict-graph.json"), load("probe-strict-eager.json")
    noop = load("probe-noop_control-eager.json")
    rec_strict, rec_noop = load("recompute-strict.json"), load("recompute-noop_control.json")
    gates: dict[str, Any] = {}
    # Native SGLang is not run-to-run reproducible past the DSA top-k window (positions
    # whose query sees more than index_topk keys) nor across concurrent batches (batch
    # composition varies with timing): G1 / G6 gate the solo series inside the window
    # and report the rest next to the native-vs-native noise floor.
    noise = compare_runs(native, native2) if native and native2 else None
    if native and passthrough:
        windowed = compare_runs(native, passthrough, window)
        gates["G1_passthrough_eq_native"] = {
            "ok": _solo_equal(windowed),
            "gated": f"solo series, first {window} scored positions per prompt",
            "windowed": windowed,
            "full": compare_runs(native, passthrough),
            "native_vs_native_repeat": noise,
        }
    rb = _last_readback(os.path.join(d, "readback-strict-eager"))
    rb_graph = _last_readback(os.path.join(d, "readback-strict-graph"))
    rb_noop = _last_readback(os.path.join(d, "readback-noop_control-eager"))

    def ranks(lines: dict) -> list[dict]:
        return [
            {
                "file": name,
                "side": x["side"],
                "rank": x["rank"],
                "mode": x["mode"],
                "sglang_mode": x["sglang_mode"],
                "arith": x["arith"],
                "ops": {op: {k: v[k] for k in ("requested", "actual", "profile", "visits")}
                        for op, v in x["ops"].items()},  # fmt: skip
                "overrides": x["overrides"],
                "fallbacks": x["fallbacks"],
                "complete": x["complete"],
                "fallback_free": x["fallback_free"],
                "tp": x.get("tp"),
                "device": x["device"],
                "plugin": x["plugin"],
                "impl_ids": {s: r["impl_id"] for s, r in x["ledger"]["seams"].items()},
                "ledger": x["ledger"],
                "ledger_verdict": x["ledger_verdict"],
                "extension": x["extension"],
                "versions": x["versions"],
                "pending_seams": x["pending_seams"],
            }
            for name, x in lines.items()
        ]

    def contract_ok(x: dict) -> bool:
        """Shared-schema fields: rollout side, strict, no override, every contract group
        bound and visited on its requested backend only (``complete``)."""
        from rl_engine.integrations.common import kimi_k31_strict_env as contract

        bound = [op for op in contract.OP_GROUPS if x["ops"][op]["requested"] != "native"]
        return (
            x["side"] == "rollout"
            and x["mode"] == "strict"
            and not x["overrides"]
            and not x["fallbacks"]
            and all(
                x["ops"][op]["visits"] > 0 and x["ops"][op]["actual"] == [x["ops"][op]["requested"]]
                for op in bound
            )
            and x["complete"]
        )

    gates["G2_ledger_and_provenance"] = {
        "ok": bool(rb)
        and all(x["ledger_verdict"]["ok"] and contract_ok(x) for x in rb.values())
        and bool(rb_graph)
        and all(x["ledger_verdict"]["ok"] and contract_ok(x) for x in rb_graph.values()),
        "strict_eager_ranks": ranks(rb),
        "strict_graph_ranks": ranks(rb_graph),
        "noop_control_ranks": ranks(rb_noop),
    }
    if rec_strict:
        groups = {f"{s}/{g}": v for s, x in rec_strict["per_seam"].items() for g, v in x.items()}
        # w1 = the fixture-init load, w2 = after the online update under test
        forward_seams = ("kda", "router_top16", "situ_glu", "attn_res", "rmsnorm", "kda_conv",
                         "kda_norm")  # fmt: skip
        needed = [f"{s}/{k}-{w}" for s in forward_seams
                  for k in ("prefill", "decode") for w in ("w1", "w2")]  # fmt: skip
        # the indexer selects only once a request's keys pass the top-2048: the
        # 3,000-token prompt's continuation chunks and the decode steps after it
        needed += [f"dsa_topk/{k}-{w}" for k in ("extend_cached", "decode") for w in ("w1", "w2")]
        # chunked-prefill continuation: recurrence and conv start from the slot's state
        needed += ["kda/extend_cached-w1", "kda_conv/extend_cached-w1"]
        # returned logprobs: sampled output tokens and prompt tokens
        needed += [
            f"logp/{k}-{w}" for k in ("sample", "sample_top", "prompt") for w in ("w1", "w2")
        ]
        gates["G3_strict_seams_bitwise"] = {
            "ok": rec_strict["mismatched_calls"] == 0
            and all(groups.get(n, {}).get("calls", 0) > 0 for n in needed),
            "required_groups": needed,
            "missing_groups": [n for n in needed if groups.get(n, {}).get("calls", 0) == 0],
            "calls": rec_strict["calls"],
            "mismatched_calls": rec_strict["mismatched_calls"],
            "per_seam": rec_strict["per_seam"],
        }
        cont = rec_strict["kda_continuity"]
        gates["G5_kda_state_continuity"] = {
            "ok": all(c["pairs_mismatched"] == 0 for c in cont.values())
            and sum(c["pairs_checked"] for c in cont.values()) > 0,
            "per_rank": cont,
        }
    if rec_noop:
        per = {
            s: sum(g["mismatched_calls"] for g in x.values())
            for s, x in rec_noop["per_seam"].items()
        }
        # the counterfeit passes the self-reported ledger check; the recompute must not
        noop_verdicts = [ledger_verdict(x["ledger"], "strict") for x in rb_noop.values()]
        looked_bound = bool(rb_noop) and all(
            v["ok"] and contract_ok(x) for v, x in zip(noop_verdicts, rb_noop.values())
        )
        gates["G4_noop_control_detected"] = {
            "ok": looked_bound and rec_noop["mismatched_calls"] > 0,
            "readback_looked_strict": looked_bound,
            "ledger_verdict_as_strict": noop_verdicts,
            "mismatched_calls_per_seam": per,
            "seams_not_rejected": sorted(s for s, n in per.items() if n == 0),
            "calls": rec_noop["calls"],
            "ledger_looked_bound": [x["ledger"] for x in rb_noop.values()],
            "probe_completed": noop is not None,
        }
    landed = {}
    for name, x in (("native", native), ("strict-graph", strict_g), ("strict-eager", strict_e)):
        if x and "prefill_solo_upd" in x:
            landed[name] = compare_lists(x["prefill_solo"], x["prefill_solo_upd"])["bit_mismatch"]
    gates["G0_outputs_react_to_update"] = {
        "ok": bool(landed) and all(v > 0 for v in landed.values()),
        "changed_prefill_logprobs": landed,
    }
    if strict_g and strict_e:
        windowed = compare_runs(strict_e, strict_g, window)
        gates["G6_strict_graph_eq_eager"] = {
            "ok": _solo_equal(windowed),
            "gated": f"solo series, first {window} scored positions per prompt",
            "windowed": windowed,
            "full": compare_runs(strict_e, strict_g),
            "native_vs_native_repeat": noise,
        }
    shrink = {
        n: shrink_check(x)
        for n, x in (("strict-graph", strict_g), ("native", native),
                     ("passthrough", passthrough), ("strict-eager", strict_e))
    }  # fmt: skip
    if shrink["strict-graph"] is not None:
        # the graph server is the one that pads; eager servers run the survivors at a
        # smaller M, which batch-variant GEMMs outside the seams may round differently
        gates["G8_strict_decode_batch_shrink"] = {
            "ok": bool(shrink["strict-graph"]["ok"]),
            "gated": "strict graph server: survivors of a mid-decode shrink == full batch",
            "per_server": shrink,
        }
    if strict_g and strict_e:
        per = {
            n: topk_consistency(x)
            for n, x in (("strict-graph", strict_g), ("strict-eager", strict_e))
        }
        gates["G7_strict_top_logprobs_served"] = {
            "ok": all(v["ok"] for v in per.values()),
            "per_server": per,
        }
    tput = {}
    for name in ("native", "passthrough", "strict-graph", "native-eager", "strict-eager-tput"):
        x = load(f"probe-{name}.json")
        if x and x.get("throughput"):
            tput[name] = x["throughput"]
    gates["throughput"] = tput
    info = {}
    if native and strict_g:
        info["strict_vs_native"] = compare_runs(native, strict_g)
    if native:
        info["native_solo_vs_conc16"] = {
            "prefill": compare_lists(native["prefill_solo"], native["prefill_conc16"]),
            "gen": compare_lists(native["gen_solo"], native["gen_conc16"]),
        }
    if strict_e:
        info["strict_solo_vs_conc16"] = {
            "prefill": compare_lists(strict_e["prefill_solo"], strict_e["prefill_conc16"]),
            "gen": compare_lists(strict_e["gen_solo"], strict_e["gen_conc16"]),
        }
    gates["informational"] = info
    with open(a.out, "w") as f:
        json.dump(gates, f, indent=1)
    verdict = {k: v.get("ok") for k, v in gates.items() if isinstance(v, dict) and "ok" in v}
    print(json.dumps({"out": a.out, "verdicts": verdict, "throughput": tput}, indent=1))


# ------------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("--layers", type=int, default=4)
    f.add_argument("--out", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--model", required=True)
    pr.add_argument("--mode", choices=MODES, required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--log", required=True)
    pr.add_argument("--tp", type=int, default=2)
    pr.add_argument("--port", type=int, default=int(os.environ.get("K31_PORT", "31400")))
    pr.add_argument("--eager", action="store_true", help="--disable-cuda-graph")
    pr.add_argument("--update", action="store_true", help="run the weight-update session")
    pr.add_argument("--tput", type=int, default=0, help="concurrent requests for tok/s")
    pr.add_argument("--tput-tokens", type=int, default=128)
    pr.add_argument("--max-new-tokens", type=int, default=8)
    pr.add_argument("--long-len", type=int, default=3000)
    pr.add_argument("--layers", type=int, default=4, help="decoder layers of the fixture")
    pr.add_argument("--readback", default=None)
    pr.add_argument("--capture", default=None)
    pr.add_argument("--capture-limit", type=int, default=100000)
    pr.add_argument("extra", nargs="*", help="extra SGLang flags after --")
    rc = sub.add_parser("recompute")
    rc.add_argument("--captures", required=True)
    rc.add_argument("--out", required=True)
    rc.add_argument(
        "--prune", type=int, default=None, metavar="N",
        help="delete each capture once checked, keeping N matching and N mismatching files "
        "per seam and group",
    )  # fmt: skip
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    g = sub.add_parser("gate")
    g.add_argument("--run-dir", required=True)
    g.add_argument("--out", required=True)
    a = p.parse_args()
    {
        "fixture": cmd_fixture,
        "probe": cmd_probe,
        "recompute": cmd_recompute,
        "compare": cmd_compare,
        "gate": cmd_gate,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
