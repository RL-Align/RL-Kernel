"""CPU negative controls for strict logprob and update evidence."""

import json

import pytest

from tools.validation.kimi_k31_multiupdate import check_run, compare_tokens

D = "a" * 64


def token(source, bits="bf800000", **kwargs):
    return (
        dict(
            source=source,
            policy_digest=D,
            fallback=False,
            backend_id="strict-v1",
            independent_recompute=True,
            sample_id="s",
            position=0,
            token_id=42,
            logp_bits=bits,
        )
        | kwargs
    )


def test_exact_bits_and_signed_zero():
    assert compare_tokens([token("trainer")], [token("rollout")], D)["mismatched_tokens"] == 0
    diff = compare_tokens([token("trainer", "00000000")], [token("rollout", "80000000")], D)
    assert diff["mismatched_tokens"] == 1
    assert diff["max_abs_diff"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"independent_recompute": False},
        {"fallback": True},
        {"backend_id": ["strict"]},
        {"policy_digest": "b" * 64},
        {"logp_bits": "7fc00000"},
        {"position": 1},
    ],
)
def test_bad_capture(change):
    with pytest.raises(ValueError):
        compare_tokens([token("trainer", **change)], [token("rollout")], D)


@pytest.mark.parametrize("failure", ["acknowledge", "Frozen base changed"])
def test_full_update_chain(tmp_path, failure):
    steps = []
    for i in range(4):
        d = f"{i:064x}"
        record = {"step": i, "policy_digest": d}
        for source in ("trainer", "rollout"):
            name = f"{i}-{source}.jsonl"
            (tmp_path / name).write_text(json.dumps(token(source, policy_digest=d)) + "\n")
            record[source + "_file"] = name
        if i < 3:
            nxt = f"{i + 1:064x}"
            record["update"] = dict(
                grad_norm=1.0,
                before_digest=d,
                after_digest=nxt,
                rollout_ack_digest=nxt,
                base_before_digest=D,
                base_after_digest=D,
            )
        steps.append(record)
    manifest = {"schema": "kimi-k31.multiupdate.v1", "run_id": "strict", "rollouts": steps}
    assert check_run(tmp_path, manifest, 3)["pass"]
    if failure == "acknowledge":
        steps[1]["update"]["rollout_ack_digest"] = D
    else:
        steps[1]["update"].update(base_before_digest="b" * 64, base_after_digest="b" * 64)
    with pytest.raises(ValueError, match=failure):
        check_run(tmp_path, manifest, 3)


@pytest.mark.parametrize("missing", ["sample_id", "position", "token_id", "logp_bits"])
def test_missing_token_fields_rejected(missing):
    t = token("trainer")
    t.pop(missing)
    with pytest.raises(ValueError):
        compare_tokens([t], [token("rollout")], D)


@pytest.mark.parametrize("malformed", [
    [], None, {}, {"schema": "kimi-k31.multiupdate.v1", "run_id": "x"},
    {"schema": "kimi-k31.multiupdate.v1", "run_id": "x", "rollouts": [{}] * 4},
])
def test_malformed_manifest_rejected(tmp_path, malformed):
    with pytest.raises(ValueError):
        check_run(tmp_path, malformed, 3)


def test_cli_emits_failure_report_for_invalid_evidence(tmp_path, monkeypatch):
    from tools.validation.kimi_k31_multiupdate import main

    source = tmp_path / "steps.json"
    output = tmp_path / "result.json"
    source.write_text('{"schema": "kimi-k31.multiupdate.v1", "run_id": "x"}')
    monkeypatch.setattr(
        "sys.argv", ["validator", "--manifest", str(source),
                      "--updates", "3", "--out", str(output)],
    )
    assert main() == 1
    evidence = json.loads(output.read_text())
    assert evidence["pass"] is False
    assert evidence["error"]


def test_missing_after_digest_writes_failure_report(tmp_path, monkeypatch):
    from tools.validation.kimi_k31_multiupdate import main

    steps = []
    for index in range(4):
        digest = f"{index:064x}"
        record = {"step": index, "policy_digest": digest}
        for source in ("trainer", "rollout"):
            name = f"{index}-{source}.jsonl"
            (tmp_path / name).write_text(
                json.dumps(token(source, policy_digest=digest)) + "\n",
                encoding="utf-8",
            )
            record[f"{source}_file"] = name
        if index < 3:
            nxt = f"{index + 1:064x}"
            record["update"] = {
                "grad_norm": 1.0,
                "before_digest": digest,
                "after_digest": nxt,
                "rollout_ack_digest": nxt,
                "base_before_digest": D,
                "base_after_digest": D,
            }
        steps.append(record)
    steps[0]["update"].pop("after_digest")
    source = tmp_path / "steps.json"
    output = tmp_path / "failed-report.json"
    source.write_text(
        json.dumps({"schema": "kimi-k31.multiupdate.v1",
                    "run_id": "missing-digest", "rollouts": steps}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["validator", "--manifest", str(source),
                     "--updates", "3", "--out", str(output)],
    )
    assert main() == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["pass"] is False
    assert "SHA-256" in report["error"]
