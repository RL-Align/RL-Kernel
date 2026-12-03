# SPDX-License-Identifier: Apache-2.0
"""M0 contract of the DSv4.1 ROCm port: roles, reduced tiers, spec integrity, runtime pins."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from rl_engine.models.deepseek_v41 import contract_rocm as c
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures" / "config.json"
GENERATED = ROOT / "examples" / "operators" / "dsv41_rocm_contract"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def raw():
    return json.loads(FIXTURE.read_bytes())


@pytest.fixture(scope="module")
def cfg(raw):
    return DeepSeekV41Config(raw)


@pytest.fixture(scope="module")
def roles(cfg):
    return c.layer_roles(cfg)


def test_official_pins(cfg):
    assert hashlib.sha256(FIXTURE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == (
        c.OFFICIAL_CONFIG_SHA256
    )
    assert c.MODEL_ID == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert c.OFFICIAL_REVISION == "08c8657f02291e11b6f6b63e0e16014f8e748518"
    c.check_config_bytes(FIXTURE.read_bytes().replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError):
        c.check_config_bytes(FIXTURE.read_bytes().replace(b"\r\n", b"\n") + b" ")


def test_role_table(cfg, roles):
    assert len(roles) == 40 and c.decoder_start(cfg) == 20
    for r in roles:
        if r.layer in (0, 1):
            assert (r.mode, r.ratio) == ("window", 0)
        elif r.layer in (2, 8, 14, 20):
            assert r.mode == "full"
        elif r.layer in (24, 28, 32, 36):
            assert r.mode == "reindex" and r.uses_candidates
        else:
            assert r.mode == "reuse"
        assert r.candidate_source == (r.layer == 20)
        if r.layer <= 20:
            assert not r.uses_candidates
        assert r.engram == {1: 0, 14: 1}.get(r.layer)
        assert r.dspark_tap == (r.layer in (37, 38, 39))
        assert r.part == ("encoder" if r.layer < 20 else "decoder")
        assert r.routing == "scored"
    assert roles[3].kv_source == 2 and roles[23].index_source == 20
    assert roles[25].index_source == 24 and roles[25].kv_source == 20
    assert roles[0].kv_source is None


def test_model_roles(cfg):
    m = c.model_roles(cfg)
    assert m["image_token_id"] == 129264 and m["multimodal"] == "opt-in"
    assert m["vision_default"] is False and m["image_routing_bias"] == "bias_vl"
    assert m["image_engram"] is False and "text_only" not in m
    assert m["dspark_supported"] is False and m["num_nextn_predict_layers"] == 3


def test_roles_agree_with_layer_plan(cfg, roles):
    for r in roles:
        p = cfg.layer_plan(r.layer)
        assert r.kv_source == p.kv_source_layer_id
        assert r.index_source == p.index_source_layer_id
        assert p.compress_ratio == r.ratio
        assert (p.engram) == (r.engram is not None)
        cand = p.candidate_source_layer_id
        assert (cand is not None) == (r.ratio != 0 and r.layer >= 20)
        assert r.candidate_source == (cand == r.layer)
        assert r.uses_candidates == (
            r.index_source == r.layer and cand is not None and cand < r.layer
        )


EXPECTED = {
    "4+4": [0, 1, 2, 3, 20, 21, 22, 24],
    "10+10": list(range(10)) + list(range(20, 30)),
    "15+15": list(range(15)) + list(range(20, 35)),
    "20+20": list(range(40)),
}


@pytest.mark.parametrize("tier", list(EXPECTED))
def test_tiers(cfg, tier):
    spec = c.reduced_spec(cfg, tier)
    assert spec["layer_ids"] == EXPECTED[tier]
    n = c.TIERS[tier]
    assert spec["pp2_stages"] == [spec["encoder_layer_ids"], spec["decoder_layer_ids"]]
    assert spec["encoder_layer_ids"] == list(range(n))
    assert [r["layer"] for r in spec["roles"]] == EXPECTED[tier]
    if tier == "4+4":
        assert spec["substitutions"] == [{"replaced": 23, "with": 24, "rule": 2}]
        assert spec["decoder_layer_ids"] == [20, 21, 22, 24]
    else:
        assert spec["substitutions"] == []
    assert json.loads(json.dumps(spec)) == spec
    c.check_layer_ids(cfg, spec["layer_ids"])


def test_rule1(cfg):
    for ids in ([0, 1, 3], [21, 22], [24, 20, 21]):
        with pytest.raises(ValueError):
            c.check_layer_ids(cfg, ids)
    with pytest.raises(ValueError, match="rule 1: layer 3"):
        c.check_layer_ids(cfg, [0, 1, 3])
    with pytest.raises(ValueError, match="rule 1: layer 21"):
        c.check_layer_ids(cfg, [21, 22])
    # candidate source missing: 24 reads kv/index sources 20/24 but candidates from 20
    with pytest.raises(ValueError, match="rule 1"):
        c.check_layer_ids(cfg, [24])


def test_rule2(cfg):
    with pytest.raises(ValueError, match="rule 2"):
        c.check_layer_ids(cfg, [20, 21, 22])  # no index source after the candidate source
    with pytest.raises(ValueError, match="rule 2"):
        c.check_layer_ids(cfg, [20, 24])  # no reuse layer
    c.check_layer_ids(cfg, [20, 21, 24])
    c.check_layer_ids(cfg, [0, 1])  # encoder only: rule 2 does not apply


def test_rule3(raw):
    bad = copy.deepcopy(raw)
    bad["text_config"]["candidate_source_layer_id"] = 14  # candidate source in the encoder stage
    with pytest.raises(ValueError, match="rule 3"):
        c.check_layer_ids(DeepSeekV41Config(bad), [2, 8, 14, 20, 21, 24])


def test_rule4_and_dspark(cfg):
    with pytest.raises(ValueError, match="rule 4"):
        c.reduced_spec(cfg, "4+4", dspark=True)
    with pytest.raises(ValueError, match="unsupported"):
        c.reduced_spec(cfg, "20+20", dspark=True)
    with pytest.raises(ValueError, match="unknown tier"):
        c.reduced_spec(cfg, "5+5")


def test_spec_integrity(cfg):
    spec = c.reduced_spec(cfg, "4+4")
    assert c.reduced_spec(cfg, "4+4")["fingerprint"] == spec["fingerprint"]
    assert len(spec["fingerprint"]) == 64
    assert c.load_reduced_spec(spec, cfg) == spec
    lf = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    assert c.load_reduced_spec(spec, cfg, config_bytes=lf) == spec
    with pytest.raises(ValueError):
        c.load_reduced_spec(spec, cfg, config_bytes=lf + b" ")
    ids = copy.deepcopy(spec)
    ids["layer_ids"] = [0, 1, 2, 3, 20, 21, 22, 23]
    with pytest.raises(ValueError, match="fingerprint"):
        c.load_reduced_spec(ids, cfg)
    fp = copy.deepcopy(spec)
    fp["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        c.load_reduced_spec(fp, cfg)
    for key, value in (("schema", "x"), ("model_id", "x"), ("revision", "x")):
        bad = copy.deepcopy(spec)
        bad[key] = value
        with pytest.raises(ValueError):
            c.load_reduced_spec(bad, cfg)
    # self-consistent fingerprint but not the plan the config gives
    forged = copy.deepcopy(spec)
    forged["layer_ids"] = [0, 1, 2, 3, 20, 21, 22, 23]
    forged["fingerprint"] = c._fingerprint(forged)
    with pytest.raises(ValueError, match="recomputed"):
        c.load_reduced_spec(forged, cfg)


def _good():
    return {
        "torch": "2.13.0+rocm10.0.0",
        "hip": "7.15.26333",
        "triton": "3.8.0",
        "aiter": "0.1.29",
        "rccl": "2.30.4",
        "gcn_arch": "gfx942:sramecc+:xnack-",
        "vllm": "0.31.0",
        "ck": None,
        "verl": None,
        "megatron": "0.9",
    }


def test_check_runtime():
    assert c.check_runtime(_good()) == []
    bad = _good() | {"torch": "2.12.0"}
    (problem,) = c.check_runtime(bad)
    assert problem.startswith("torch")
    assert any(p.startswith("aiter") for p in c.check_runtime(_good() | {"aiter": None}))
    assert c.check_runtime({k: v for k, v in _good().items() if k != "vllm"})[0].startswith("vllm")
    assert any(p.startswith("gcn_arch") for p in c.check_runtime(_good() | {"gcn_arch": "gfx90a"}))
    assert c.check_runtime(_good() | {"vllm": "0.31"}) == []
    assert c.check_runtime(_good() | {"vllm": "0.40.1"}) == []
    assert c.check_runtime(_good() | {"vllm": "1.0"}) == []
    assert [p[:4] for p in c.check_runtime(_good() | {"vllm": "0.30.9"})] == ["vllm"]
    assert [p[:4] for p in c.check_runtime(_good() | {"vllm": "0.4"})] == ["vllm"]
    # unpinned only with require_all; not-used never
    assert [p.split(":")[0] for p in c.check_runtime(_good(), require_all=True)] == ["ck", "verl"]
    assert c.check_runtime(_good() | {"megatron": None}, require_all=True)[0].startswith("ck")
    assert not any(p.startswith("megatron") for p in c.check_runtime(_good() | {"megatron": None}))


def test_collect_runtime_never_raises():
    out = c.collect_runtime()
    assert set(out) == set(c.RUNTIME_PINS)


def test_generated_files_match(tmp_path):
    make = _script("make_dsv41_reduced_configs_rocm")
    assert make.main(["--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(p.name for p in GENERATED.iterdir())
    assert "layer-roles.md" in names and "reduced-4+4.json" in names
    for name in names:
        fresh = (tmp_path / name).read_bytes().replace(b"\r\n", b"\n")
        committed = (GENERATED / name).read_bytes().replace(b"\r\n", b"\n")
        assert fresh == committed, name


def test_preflight_script(tmp_path):
    check = _script("check_dsv41_contract_rocm")
    good = GENERATED / "reduced-4+4.json"
    assert check.main(["--skip-runtime", "--reduced", str(good)]) == 0
    spec = json.loads(good.read_text())
    spec["layer_ids"][-1] = 23
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(spec))
    assert check.main(["--skip-runtime", "--reduced", str(bad)]) == 1
    # a checkpoint dir with a modified config fails closed
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_bytes(FIXTURE.read_bytes() + b" ")
    assert check.main(["--skip-runtime", "--checkpoint", str(ckpt)]) == 1
    (ckpt / "config.json").write_bytes(FIXTURE.read_bytes().replace(b"\r\n", b"\n"))
    assert check.main(["--skip-runtime", "--checkpoint", str(ckpt), "--reduced", str(good)]) == 0
