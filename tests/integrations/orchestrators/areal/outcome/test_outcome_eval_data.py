# SPDX-License-Identifier: Apache-2.0
"""Pinned grader, data preparation, training entry helpers and held-out evaluation (CPU)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    capture,
    eval_heldout,
    grader,
    prepare_data,
    train_dapo,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- grader


@pytest.mark.parametrize(
    "response, reference, correct",
    [
        ("Step 1 ... so the sum is 34.\nAnswer: 34", "34", True),
        ("Answer: 35", "34", False),
        ("no answer line, 34", "34", False),
        ("Answer: 1,000", "1000", True),
        ("answer:   $\\frac{1}{2}$", "\\frac{1}{2}", True),
        ("Answer: \\boxed{7}", "7", True),
        ("Answer: 12 degrees", "12", True),
        ("Answer: 3\nwait, recheck.\nAnswer: 4", "4", True),  # the last line counts
        ("Answer: 4\n" + "x" * 400, "4", False),  # outside the last 300 characters
        ("Answer: \\frac12", "\\frac{1}{2}", True),
        ("Answer: 0.5", "\\frac{1}{2}", False),  # no symbolic equivalence, as in DAPO
    ],
)
def test_dapo_answer_line_v1(response, reference, correct):
    assert grader.is_correct(response, reference)[0] is correct
    assert grader.score(response, reference) == (1.0 if correct else 0.0)
    assert grader.reward(response, reference) == (1.0 if correct else -1.0)


def test_reward_fn_signature_matches_rlvr_workflow():
    # RLVRWorkflow calls reward_fn(prompt, completions, prompt_ids, completion_ids, **data)
    data = {"prompt_text": "p", "answer": "2"}
    assert grader.dapo_reward_fn("p", "Answer: 2", [1], [2], **data) == 1.0
    assert grader.dapo_reward_fn("p", "Answer: 3", [1], [2], **data) == -1.0
    assert grader.GRADER_ID == "dapo_answer_line_v1"
    assert len(grader.implementation_sha256()) == 64


def test_graders_match_the_protocol(monkeypatch):
    view = load_view()
    assert view.grader == grader.GRADER_ID  # training reward
    block = view.eval_grader
    assert block["id"] == grader.EVAL_GRADER_ID and block["extraction"] == grader.GRADER_ID
    assert block["also_report"] == grader.GRADER_ID
    assert block["equivalence"] == f"math-verify=={grader.MATH_VERIFY_VERSION}"
    monkeypatch.setattr(grader, "math_verify_version", lambda: "0.9.9")
    with pytest.raises(SystemExit, match="pins 0.8.0"):
        eval_heldout.check_graders(view)
    monkeypatch.setattr(grader, "math_verify_version", lambda: grader.MATH_VERIFY_VERSION)
    eval_heldout.check_graders(view)


@pytest.mark.skipif(importlib.util.find_spec("math_verify") is None, reason="needs math_verify")
@pytest.mark.parametrize(
    "response, reference, score, strict",
    [
        ("Answer: 34", "34", 1.0, 1.0),
        ("Answer: 0.5", "\\frac{1}{2}", 1.0, 0.0),  # equivalent, not the same string
        ("Answer: $\\dfrac{\\pi}{2}$", "\\frac{\\pi}{2}", 1.0, 0.0),
        (
            "Answer: \\left(3,\\frac{\\pi}{2}\\right)",
            "\\left( 3, \\frac{\\pi}{2} \\right)",
            1.0,
            1.0,
        ),
        ("Answer: 35", "34", 0.0, 0.0),
        ("The answer is 34.", "34", 0.0, 0.0),  # no answer line: nothing to compare
    ],
)
def test_eval_grader_strict_or_math_verify(response, reference, score, strict):
    assert grader.eval_grade(response, reference) == {"score": score, "score_strict": strict}


# --------------------------------------------------------------------------- data


def test_heldout_records():
    rows = [{"problem": "1+1?", "answer": "2", "unique_id": "a"}, {"Problem": "x", "Answer": 3}]
    records = prepare_data.heldout_records("math500", rows, "\n\n")
    assert records[0]["prompt_text"] == prepare_data.dapo_prompt_text("1+1?") + "\n\n"
    assert records[0]["problem"] == "1+1?"
    assert records[0]["prompt"] == [
        {"role": "user", "content": prepare_data.dapo_prompt_text("1+1?")}
    ]
    assert records[1]["label"] == "3" and records[1]["source_index"] == "1"
    gsm = prepare_data.heldout_records("gsm8k", [{"question": "q", "answer": "a\n#### 1,234"}])
    assert gsm[0]["label"] == "1234"
    with pytest.raises(ValueError, match="missing answer"):
        prepare_data.heldout_records("x", [{"problem": "p", "answer": " "}])
    with pytest.raises(ValueError, match="duplicate"):
        prepare_data.heldout_records("x", [{"problem": "p", "answer": 1, "id": 1}] * 2)


def test_decontamination_rule():
    held = "Let x be a real number such that x squared plus four x plus four equals zero. Find x."
    decon = prepare_data.Decontaminator({"math500": [held]})
    assert decon.match(held.upper()) == "math500"  # exact after normalisation
    shared = "Some preface. " + " ".join(held.split()[:13])
    assert decon.match(shared) == "math500"  # one shared 13-gram
    assert decon.match(" ".join(held.split()[:12])) is None
    gram = tuple(prepare_data.normalize_problem(held).split()[:13])
    assert prepare_data.Decontaminator({"m": [held]}, ignored_grams=[gram]).match(shared) is None
    assert prepare_data.problem_of(prepare_data.dapo_prompt_text("P")) == "P"


@pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="needs pyarrow")
def test_prepare_writes_decontaminated_layout(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    held = "a b c d e f g h i j k l m n o p"
    prompts = [held, "an unrelated training problem", "an unrelated training problem"]
    dapo = {
        "data_source": ["math_dapo"] * 3,
        "prompt": [
            [{"role": "user", "content": prepare_data.dapo_prompt_text(p)}] for p in prompts
        ],
        "ability": ["MATH"] * 3,
        "reward_model": [{"ground_truth": "1", "style": "rule"}] * 3,
        "extra_info": [{"index": "x"}, {"index": "a"}, {"index": "a"}],
    }
    pq.write_table(pa.table(dapo), tmp_path / "dapo.parquet")
    pq.write_table(
        pa.table({"ID": ["1"], "Problem": [held], "Answer": ["1"]}), tmp_path / "aime.parquet"
    )
    (tmp_path / "math500.jsonl").write_text(
        json.dumps({"problem": "m", "answer": "\\frac12", "unique_id": "u"}) + "\n"
    )
    pq.write_table(pa.table({"question": ["q"], "answer": ["#### 5"]}), tmp_path / "gsm.parquet")
    out = tmp_path / "data"
    sources = {
        "dapo": tmp_path / "dapo.parquet",
        "aime2024": tmp_path / "aime.parquet",
        "math500": tmp_path / "math500.jsonl",
        "gsm8k": tmp_path / "gsm.parquet",
    }
    manifest = prepare_data.prepare(out, sources, check_counts=False, prompt_suffix="\n\n")
    train = manifest["files"]["dapo-math-17k/train.jsonl"]
    assert train["rows"] == 1 and train["duplicates_removed"] == 1
    assert train["decontaminated_removed"] == 1
    assert manifest["decontamination"]["removed"] == [{"source_index": "x", "matched": "aime2024"}]
    assert sorted(p.name for p in (out / "dapo-math-17k").iterdir()) == ["train.jsonl"]
    assert not (out / "staging").exists()
    row = json.loads((out / "dapo-math-17k" / "train.jsonl").read_text())
    assert row["prompt_text"].startswith(prepare_data.DAPO_PREFIX)
    assert row["prompt_text"].endswith(prepare_data.DAPO_SUFFIX + "\n\n")
    assert manifest["prompt_template"]["prompt_suffix"] == "\n\n"
    assert manifest["decontamination"]["removed_count"] == 1
    assert str(tmp_path) not in (out / "manifest.json").read_text()


# --------------------------------------------------------------------------- training entry


class _Tokenizer:
    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False  # no BOS / chat template
        return {"input_ids": list(range(len(text.split())))}


def test_train_dapo_helpers(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [{"prompt_text": "a b c", "label": "1"}, {"prompt_text": "a b c d e f", "label": "2"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    loaded = train_dapo.load_rows(tmp_path)
    kept, dropped = train_dapo.filter_by_length(loaded, _Tokenizer(), 4)
    assert [r["label"] for r in kept] == ["1"] and dropped == 1
    assert train_dapo.get_input_ids_fn("a b", _Tokenizer(), False) == [0, 1]
    assert train_dapo.data_extract_prompt_fn({"prompt_text": "x"}) == "x"


# --------------------------------------------------------------------------- evaluation


def test_checkpoint_discovery_sharding_and_retention(tmp_path):
    root = tmp_path / "checkpoints" / "user" / "exp" / "trial" / "default"
    for name in ("epoch0epochstep9globalstep9", "epoch0epochstep19globalstep19",
                 "epoch0epochstep4globalstep4", "recover_checkpoint"):  # fmt: skip
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text("{}")
    (root / "epoch0epochstep29globalstep29").mkdir()  # being written: no config.json yet
    found = eval_heldout.find_checkpoints(tmp_path)
    assert [c.updates for c in found] == [5, 10, 20]
    assert found[1].label == "step_00010" and found[1].global_step == 9
    shards = [eval_heldout.select(found, wanted=[10, 20], shard=(i, 2)) for i in range(2)]
    assert [[c.updates for c in s] for s in shards] == [[10], [20]]
    assert [u for u in (10, 50, 60, 100, 300) if eval_heldout.keep_checkpoint(u, 300, 50)] == [
        50, 100, 300,
    ]  # fmt: skip


def test_summarize_benchmark_per_eval_fields():
    problems = [{"label": "1", "source_index": "a"}, {"label": "2", "source_index": "b"}]

    outs = [
        [{"text": "Answer: 1", "n_tokens": 5},
         {"text": "Answer: 0", "n_tokens": 7, "finish_reason": "length"}],
        [{"text": "Answer: 2", "n_tokens": 4}, {"text": "Answer: 2", "n_tokens": 4}],
    ]  # fmt: skip

    def grade(text, label):  # strict: exact text; lenient: also accepts "Answer: 0" for 1
        strict = float(text == f"Answer: {label}")
        return {"score": max(strict, float(text == "Answer: 0")), "score_strict": strict}

    def strict_only(text, label):
        return {"score": grade(text, label)["score_strict"], "score_strict": 0.0}

    result = eval_heldout.summarize_benchmark("math500", problems, outs, grade)
    assert result["score"] == pytest.approx(1.0)
    assert result["score_strict"] == pytest.approx(0.75)  # avg@2: (0.5 + 1) / 2
    result = eval_heldout.summarize_benchmark("math500", problems, outs, strict_only)
    assert result["score"] == pytest.approx(0.75)
    assert result["std_over_samples"] == pytest.approx(0.25)  # sample 1: 1.0, sample 2: 0.5
    assert result["mean_response_tokens"] == pytest.approx(5.0)
    assert result["truncation_rate"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="results"):
        eval_heldout.summarize_benchmark("x", problems, outs[:1])


def test_evaluate_checkpoint_writes_and_resumes(tmp_path):
    view = load_view()
    data = tmp_path / "data"
    for bench in view.benchmark_ids:
        prepare_data.write_jsonl(
            data / "heldout" / f"{bench}.jsonl",
            [{"prompt_text": f"q{i}", "label": str(i), "source_index": str(i)} for i in range(3)],
        )
    calls = []

    def generate(model, prompts, *, n, view):
        calls.append((len(prompts), n))
        return [[{"text": f"Answer: {p[1:]}", "n_tokens": 2}] * n for p in prompts]

    checkpoint = eval_heldout.Checkpoint(tmp_path / "ckpt", 10, 9)
    kwargs = dict(model_path=tmp_path / "ckpt", run_dir=tmp_path / "run", data_root=data,
                  view=view, generate=generate)  # fmt: skip
    written = eval_heldout.evaluate_checkpoint(checkpoint, **kwargs)
    assert sorted(p.parent.name for p in written) == sorted(view.benchmark_ids)
    assert sorted(calls) == sorted(
        (3, view.benchmark(b).samples_per_problem) for b in view.benchmark_ids
    )
    payload = json.loads(written[0].read_text())
    assert payload["score"] == 1.0 and payload["updates"] == 10 and payload["global_step"] == 9
    assert payload["grader"] == grader.EVAL_GRADER_ID and payload["protocol"] == view.label
    assert payload["grader_also_report"] == grader.GRADER_ID
    assert payload["score_strict"] == 1.0
    assert payload["sampling"] == dict(view.eval_sampling)
    assert eval_heldout.evaluate_checkpoint(checkpoint, **kwargs) == []  # resumes
    evals = capture.read_evals(tmp_path / "run" / "eval")
    assert evals[view.primary][0]["updates"] == 10
    assert evals[view.primary][0]["truncation_rate"] == 0.0


def test_capture_flags_nonfinite_grad_norm(tmp_path):
    launch = tmp_path / "r" / "launch"
    launch.mkdir(parents=True)
    row = {"wall_time": 1.0, "trainer_started": 0.0, "global_step": 0, "index": 0,
           "stats": {"ppo_actor/update/grad_norm": "nan"}}  # fmt: skip
    (launch / "stats.jsonl").write_text(json.dumps(row) + "\n")
    record = capture.capture(Path(tmp_path / "r"), steps_planned=1)
    assert record["steps"][0]["grad_norm_nonfinite"] is True
    assert "grad_norm" not in record["steps"][0]
