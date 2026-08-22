#!/usr/bin/env python3
"""Checks for the deploy path. No GPU, no index, no network.

  python tests/test_deploy.py

Everything here guards a failure that is silent in production: a shard filter
that matches nothing, a language list that never loads, an empty CORS flag that
blocks the browser, or a duplicated language map that drifted.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deploy.bake import MMS_LANG as BAKE_LANG          # noqa: E402
from deploy.boot import build_cmd                      # noqa: E402
from scripts.build_and_publish import val_shards       # noqa: E402
from src.guardrails import (GuardrailConfig, Guardrails,  # noqa: E402
                            calibrate_topic_threshold)
from src.router import Passage                          # noqa: E402
from src.voice import MMS_LANG as VOICE_LANG           # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_val_shards_picks_the_right_languages():
    # The REAL ai4bharat/MSMARCO-XI layout, read off the hub. An earlier version
    # of this test invented "hin_Deva_validation-00000-of-00002.parquet" and
    # passed while the actual build matched nothing -- a fixture is only worth
    # what its resemblance to production is.
    files = [
        ".gitattributes", "README.md", "ms_marco_translations.py",
        "validation/hinval.parquet", "validation/benval.parquet",
        "validation/kanval.parquet", "validation/marval.parquet",
        "validation/tamval.parquet", "validation/urdval.parquet",
        "train/hintrain.parquet", "train/bentrain.parquet",
    ]
    got = val_shards(files, {"hi", "bn", "kn", "mr"})
    assert sorted(got) == ["validation/benval.parquet", "validation/hinval.parquet",
                           "validation/kanval.parquet", "validation/marval.parquet"], got

    # "validation/" contains the substring "val", so filtering on the full path
    # would drag every train shard in with it. The filter must use .name.
    assert not any("train" in f for f in val_shards(files, {"hi"})), "train leaked in"
    assert not any(f.endswith((".md", ".py")) for f in got), got
    assert val_shards(files, {"zz"}) == []


def test_download_lands_where_the_schema_step_looks():
    # 02_inspect_schema.py:find_parquets scans root/hf_cache only. Downloading to
    # root/data made it find zero parquet, exit non-zero, and stop the build
    # before any index existed -- with the failure three steps upstream of the
    # traceback the user actually saw.
    schema = (REPO / "scripts" / "02_inspect_schema.py").read_text(encoding="utf-8")
    build = (REPO / "scripts" / "build_and_publish.py").read_text(encoding="utf-8")
    assert 'root / "hf_cache"' in schema, "the scan root moved; update the download dest"
    assert 'root / "hf_cache" / "MSMARCO-XI"' in build, "download dest is not under hf_cache"


def test_bake_language_map_has_not_drifted():
    # deploy/bake.py duplicates the map because it runs before src/ is copied
    # into the image. If they disagree, the image bakes the wrong voice and the
    # first spoken request downloads 145 MB while a judge watches.
    assert BAKE_LANG == VOICE_LANG, {
        k: (BAKE_LANG.get(k), VOICE_LANG.get(k))
        for k in set(BAKE_LANG) | set(VOICE_LANG)
        if BAKE_LANG.get(k) != VOICE_LANG.get(k)
    }


def test_build_cmd_omits_flags_for_unset_variables():
    base = build_cmd({}, python="py")
    assert "--cors" not in base, base
    assert "--langs" not in base, base
    assert base[-2:] == ["--port", "7860"], base

    full = build_cmd({"PORT": "8010", "VOICERAG_CORS": "https://x.vercel.app",
                      "VOICERAG_PREWARM": "hi,bn", "VOICERAG_LANGS": " hi "},
                     python="py")
    assert "8010" in full, full
    assert full[full.index("--cors") + 1] == "https://x.vercel.app", full
    assert full[full.index("--langs") + 1] == "hi", full   # stripped

    # An empty-string variable is the Space UI's idea of "unset".
    assert "--cors" not in build_cmd({"VOICERAG_CORS": "   "}, python="py")


def test_tau_topic_lets_98_percent_of_real_queries_through():
    scores = [i / 1000 for i in range(1000)]          # 0.000 .. 0.999
    tau = calibrate_topic_threshold(scores, max_false_refusal=0.02)
    refused = sum(1 for s in scores if s < tau)
    assert refused / len(scores) <= 0.02, (tau, refused)
    assert calibrate_topic_threshold([]) == 0.35      # documented placeholder


def test_serve_derives_languages_from_the_manifest():
    # index_build.py writes indices/model/strategies and never a "languages"
    # key. serve.py used to read one, so every run without --langs raised
    # KeyError. Assert the manifest shape and that serve.py no longer asks.
    src = (REPO / "src" / "serve.py").read_text(encoding="utf-8")
    assert '["languages"]' not in src, "serve.py is reading a key that is never written"
    assert 'manifest.get("indices", {})' in src

    manifest = {"model": "BAAI/bge-m3", "strategies": ["FW", "FCC"],
                "default_strategy": "FW", "indices": {
                    "hi__FW": {"lang": "hi", "strategy": "FW"},
                    "hi__FCC": {"lang": "hi", "strategy": "FCC"},
                    "bn__FW": {"lang": "bn", "strategy": "FW"}}}
    langs = sorted({v["lang"] for v in manifest.get("indices", {}).values()})
    assert langs == ["bn", "hi"], langs
    assert json.loads(json.dumps(manifest))["default_strategy"] == "FW"


# --------------------------------------------------------------- gate 3


def _passages(scores):
    return [Passage(f"c{i}", f"text {i}", s, "kn") for i, s in enumerate(scores)]


def _write_cal(tmp, **kw):
    d = {"topic_signal": "spread", "tau_topic": 0.04, "gate_depth": 20, "n": 400}
    d.update(kw)
    tmp.write_text(json.dumps(d))
    return tmp


def test_tau_topic_cannot_return_the_other_signals_scale():
    # Bug 11: `spread` shipped paired with 0.35 -- a top-1-scale value about ten
    # times any spread observed -- and the gate abstained on all 300 benchmark
    # queries while reporting a fast pipeline that never ran the reader.
    top1 = GuardrailConfig()
    assert top1.topic_signal == "top1" and top1.tau_topic == top1.tau_top1

    spread = GuardrailConfig(topic_signal="spread")
    assert spread.tau_topic == spread.tau_spread
    assert spread.tau_topic < 0.25, "a spread tau on a top-1 scale is bug 11"


def test_load_refuses_a_threshold_written_on_the_wrong_scale():
    import tempfile
    d = Path(tempfile.mkdtemp())

    ok = _write_cal(d / "ok.json", topic_signal="spread", tau_topic=0.0393)
    cfg = GuardrailConfig.load(ok)
    assert cfg.topic_signal == "spread" and cfg.tau_topic == 0.0393
    assert cfg.topic_calibrated and cfg.gate_depth == 20

    for bad, why in [
        (_write_cal(d / "b1.json", topic_signal="spread", tau_topic=0.35),
         "spread with a top-1 tau"),
        (_write_cal(d / "b2.json", topic_signal="top1", tau_topic=0.04),
         "top1 with a spread tau"),
        (_write_cal(d / "b3.json", topic_signal="nonsense", tau_topic=0.3),
         "unknown signal"),
    ]:
        try:
            GuardrailConfig.load(bad)
        except ValueError:
            continue
        raise AssertionError(f"load() accepted {why}")

    # A missing file is a placeholder, not a crash.
    assert GuardrailConfig.load(d / "nope.json").topic_calibrated is False


def test_spread_reads_shape_not_height():
    cfg = GuardrailConfig(topic_signal="spread", tau_spread=0.05, gate_depth=20)
    g = Guardrails(cfg)

    # A peaked neighbourhood: high rank-1, long flat tail. Answerable.
    peaked = _passages([0.72] + [0.40] * 19)
    v, detail = g.topic_value(peaked)
    assert abs(v - 0.32) < 1e-6, v
    assert g.check_topical(peaked).action.name == "ALLOW"

    # A hub: rank-1 just as high, but everything else is nearly as close. This
    # is the case top-1 cannot see -- both have top_score 0.72.
    hub = _passages([0.72] + [0.70] * 19)
    v2, _ = g.topic_value(hub)
    assert abs(v2 - 0.02) < 1e-6, v2
    assert g.check_topical(hub).action.name == "ABSTAIN"

    top1 = Guardrails(GuardrailConfig(topic_signal="top1", tau_top1=0.35))
    assert top1.check_topical(hub).action.name == "ALLOW",         "top-1 allows the hub; that is exactly why spread was measured"


def test_short_depth_is_reported_not_hidden():
    g = Guardrails(GuardrailConfig(topic_signal="spread", gate_depth=20))
    _, detail = g.topic_value(_passages([0.7, 0.6, 0.5]))
    assert detail["depth"] == 3
    assert "short_depth" in detail, "a shape from 3 points must say so"


def test_gate_3_retrieves_the_depth_it_was_calibrated_on():
    # "A shape read from 5 points is not the shape the threshold was calibrated
    # on." The harness must retrieve gate_depth and slice k for the reader.
    h = (REPO / "src" / "harness.py").read_text(encoding="utf-8")
    assert "max(req.k, self.guards.cfg.gate_depth)" in h
    assert 'ctx["gate_passages"]' in h
    assert 'ctx["passages"] = deep[:req.k]' in h


def test_describe_quotes_the_translated_verbatim_rate():
    # Bug 13: 11.1% is the ENGLISH *absent* rate. The served corpus is 8.2%.
    d = Guardrails(GuardrailConfig()).describe()
    cost = d["hallucination"]["cost"]
    assert "8.2%" in cost, cost
    assert "only 11.1% appear verbatim" not in cost


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} passed")
