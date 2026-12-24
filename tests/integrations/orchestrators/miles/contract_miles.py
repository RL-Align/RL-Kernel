# SPDX-License-Identifier: Apache-2.0
"""Contract of the strict Muse hooks against the REAL pinned Miles 95d7d277 (H100 box, miles-env).

Pattern: [Q] bb9c1fecb ``tests/integrations/orchestrators/miles/contract_miles.py`` (real Miles
objects, not stubs). Run explicitly (not collected as ``test_*``):

    RLK_MUSE_CUT=<staged cut dir with tokenizer> $PY -m pytest -q tests/integrations/orchestrators/miles/contract_miles.py

Each case is a fresh interpreter with the bootstrap on PYTHONPATH, so the hooks apply exactly as
in a run. Golden argv: the recipe's argv goes through ``miles.utils.arguments.parse_args``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("miles")

ROOT = Path(__file__).resolve().parents[4]
BOOT = ROOT / "rl_engine/integrations/orchestrators/miles/bootstrap"
CUT = os.environ.get("RLK_MUSE_CUT", str(Path.home() / "rlk-muse/out-miles/track-m/models/m10-L1"))
DATA = os.environ.get("RLK_MUSE_DATA", str(Path.home() / "rlk-muse/data/m2-mix/selected-full/m10/train.jsonl"))
REWARD_DIR = str(Path.home() / "rlk-muse/probes/m2")

PARSE = r"""
import sys, json
from rl_engine.integrations.orchestrators.miles.muse_glimmer import recipe as r
cfg = r.load_config(None, json.loads(sys.argv[1]))
argv = r.miles_argv(cfg, model=sys.argv[2], data=sys.argv[3], reward_fn="reward_fn.miles_reward", steps=1,
                    out="/tmp/rlk-contract")
sys.argv = ["train.py", *argv, *json.loads(sys.argv[4])]
from miles.utils.arguments import parse_args
args = parse_args()
import sitecustomize
print("RESULT " + json.dumps(dict(
    applied=sorted(sitecustomize.APPLIED),
    targets=list(args.lora_adapter_targets),
    gbs=args.global_batch_size,
    tis=str(args.custom_tis_function_path),
    mismatch=args.get_mismatch_metrics,
    transfer=args.update_weight_transfer_mode,
)))
"""


def _run(code, *argv, mode="passthrough", extra_env=None):
    env = dict(os.environ)
    env.update(
        RL_KERNEL_MUSE_STRICT="1",
        RL_KERNEL_MUSE_SGLANG_MODE=mode,
        PYTHONPATH=os.pathsep.join([str(BOOT), str(ROOT), REWARD_DIR]),
    )
    env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
    env.update(extra_env or {})
    return subprocess.run([sys.executable, "-s", "-c", code, *argv], env=env, capture_output=True, text=True,
                          timeout=600)


def _parse(overrides=None, extra=None, **kw):
    if not Path(CUT, "tokenizer.json").exists():
        pytest.skip(f"no staged cut with a tokenizer at {CUT}")
    return _run(PARSE, json.dumps(overrides or {}), CUT, DATA, json.dumps(extra or []), **kw)


def _result(proc):
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise AssertionError(f"no RESULT\nstdout:{proc.stdout[-3000:]}\nstderr:{proc.stderr[-3000:]}")


def test_every_pinned_file_matches():
    proc = _run("from rl_engine.integrations.orchestrators.miles import pins; print('RESULT', __import__('json').dumps(pins.verify_all()))")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert len(_result(proc)) == 9


def test_bootstrap_lands_package_root_in_real_miles():
    code = (
        "import json, sitecustomize, miles.backends.torchtitan_utils.config as c;"
        "import miles.backends.torchtitan_utils.actor, miles.backends.torchtitan_utils.hf_weight_iterator;"
        "import miles.utils.external_utils.command_utils.common;"
        "print('RESULT', json.dumps(dict(roots=list(c._MODEL_PACKAGE_ROOTS), applied=sorted(sitecustomize.APPLIED))))"
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = _result(proc)
    assert res["roots"][0] == "rl_engine.integrations.engines.train.torchtitan.models"
    assert len(res["applied"]) == 7


def test_strict_mode_without_the_sglang_package_kills_the_interpreter():
    if (ROOT / "rl_engine/integrations/engines/rollout/sglang/models/__init__.py").exists():
        pytest.skip("the strict SGLang package is present in this checkout")
    proc = _run("print('RESULT {}')", mode="strict")
    assert proc.returncode == 78 and "refusing to serve native SGLang" in proc.stderr


def test_golden_argv_parses_with_the_real_parser():
    proc = _parse()
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = _result(proc)
    assert res["gbs"] == 64 and res["mismatch"] is True and res["transfer"] == "broadcast"
    assert "rl_engine.integrations.orchestrators.miles.gate.exact_gate" in res["tis"]
    assert all(t.startswith("*.") for t in res["targets"]) and not any("self_attn.gate_proj" in t for t in res["targets"])
    assert "miles.backends.torchtitan_utils.arguments" in res["applied"]


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--global-batch-size", "128"], "one optimizer update|global_batch_size 128 is not equal"),
        (["--entropy-coef", "0.01"], "entropy-coef 0"),
        (["--rollout-temperature", "0.7"], "temperature"),
        (["--rollout-num-gpus-per-engine", "2"], r"TP>1 not yet qualified \(milestone TP-F\)"),
        (["--titan-model-name", "muse_glimmer"], "qwen3"),
        (["--target-modules", "gate_proj,up_proj"], "attention output gate|fully qualified"),
        (["--no-such-flag"], "unrecognized|no-such-flag"),
    ],
)
def test_real_parser_refuses(extra, match):
    import re

    proc = _parse(extra=extra)
    assert proc.returncode != 0
    assert re.search(match, proc.stderr), proc.stderr[-3000:]
