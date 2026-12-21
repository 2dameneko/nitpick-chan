import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import nitpick_chan.common as common
import nitpick_chan.scorer as nc


def _make_images(tmp_path, count=6):
    files = []
    for i in range(count):
        p = tmp_path / f"img_{i}.png"
        Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(p)
        files.append(p)
    return files


def _results(files, scores):
    return [{"file": str(f), "filename": f.name, "prompt": "p", "neko_pickscore": float(s)} for f, s in zip(files, scores)]


def test_normalize_scores_per_row_available_models():
    df = pd.DataFrame({"a": [1.0, 2.0, float("nan")], "b": [10.0, 20.0, 30.0]})
    out = nc.normalize_scores(df, ["a", "b"], {"a": 1.0, "b": 2.0})
    assert out["avg_score"].iloc[0] == 0.0
    assert out["avg_score"].iloc[1] == pytest.approx(0.6666666666666666)
    # Row with missing a uses b only (not biased to 0.5).
    assert out["avg_score"].iloc[2] == 1.0


def test_normalize_scores_calibration_weights():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    out = nc.normalize_scores(df, ["a", "b"], {"a": 1.0, "b": 1.0}, calibration={"weights": {"a": 0.0, "b": 1.0}})
    assert out["avg_score"].iloc[0] == 0.0
    assert out["avg_score"].iloc[1] == 1.0


def test_normalize_scores_zscore_calibration():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
    out = nc.normalize_scores(
        df, ["a", "b"], {"a": 1.0, "b": 1.0},
        calibration={"weights": {"a": 1.0, "b": 1.0}, "normalization": "zscore"},
    )
    assert out["a_norm"].to_numpy() == pytest.approx([-1.22474487, 0.0, 1.22474487])
    assert out["b_norm"].to_numpy() == pytest.approx([-1.22474487, 0.0, 1.22474487])
    assert out["avg_score"].to_numpy() == pytest.approx([-1.22474487, 0.0, 1.22474487])


def test_normalize_scores_zscore_constant_column():
    df = pd.DataFrame({"a": [5.0, 5.0], "b": [1.0, 2.0]})
    out = nc.normalize_scores(
        df, ["a", "b"], {"a": 1.0, "b": 1.0},
        calibration={"weights": {"a": 1.0, "b": 1.0}, "normalization": "zscore"},
    )
    assert out["a_norm"].tolist() == [0.0, 0.0]


def test_load_calibration(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"weights": {"a": 1.0}}), encoding="utf-8")
    assert nc.load_calibration(p) == {"weights": {"a": 1.0}}
    assert nc.load_calibration(tmp_path / "missing.json") == {}
    p2 = tmp_path / "bad.json"
    p2.write_text("not json", encoding="utf-8")
    assert nc.load_calibration(p2) == {}


def test_save_outputs_top_k(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 4)
    out = tmp_path / "out"
    out.mkdir()
    results = _results(files, [0.1, 0.2, 0.5, 0.9])
    summary = nc.save_outputs(results, out, "txt", 4, ["neko_pickscore"], {"neko_pickscore": 1.0}, top_k=2)
    assert summary["images"] == 2
    csv = pd.read_csv(out / "scoring_results.csv")
    assert len(csv) == 2


def test_save_outputs_min_score(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 3)
    out = tmp_path / "out"
    out.mkdir()
    results = _results(files, [0.1, 0.5, 0.9])
    summary = nc.save_outputs(results, out, "txt", 3, ["neko_pickscore"], {"neko_pickscore": 1.0}, min_score=0.5)
    assert summary["images"] == 2


def test_save_outputs_min_score_empty(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 2)
    out = tmp_path / "out"
    out.mkdir()
    results = _results(files, [0.1, 0.2])
    summary = nc.save_outputs(results, out, "txt", 2, ["neko_pickscore"], {"neko_pickscore": 1.0}, min_score=0.9)
    assert summary["images"] == 1
    assert (out / "scoring_results.csv").exists()


def test_generate_html_report(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 2)
    out = tmp_path / "out"
    out.mkdir()
    results = _results(files, [0.1, 0.9])
    nc.save_outputs(results, out, "txt", 2, ["neko_pickscore"], {"neko_pickscore": 1.0}, html_report=True)
    html_text = (out / "report.html").read_text(encoding="utf-8")
    assert "img_0.png" in html_text
    assert "img_1.png" in html_text
    assert "FAILED" not in html_text


def test_copy_mode_move(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 2)
    out = tmp_path / "out"
    out.mkdir()
    results = _results(files, [0.1, 0.9])
    nc.save_outputs(results, out, "hierarchy", 2, ["neko_pickscore"], {"neko_pickscore": 1.0}, clustering_method="percentile", copy_mode="move")
    assert not files[0].exists()
    assert not files[1].exists()


def test_parse_args_new_options():
    args = nc.parse_args(["x", "--calibration-file", "cal.json", "--html-report", "--watch", "--watch-interval", "0.1", "--watch-max-runs", "2"])
    assert args.calibration_file == Path("cal.json")
    assert args.html_report is True
    assert args.watch is True
    assert args.watch_max_runs == 2


def test_load_config_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("mode: txt\ntiers: 3\nskip_prompts: true\n", encoding="utf-8")
    args = nc.parse_args(["x", "--config", str(cfg)])
    args = nc.load_config(args)
    assert args.mode == "txt"
    assert args.tiers == 3
    assert args.skip_prompts is True


def test_resolve_weights_custom_default(tmp_path):
    registry, _ = nc.core.load_model_config()
    args = nc.parse_args(["x", "--weighting", "custom"])
    w = nc.resolve_weights(args, ["pickscore"], registry)
    assert w["pickscore"] == registry["pickscore"]["default_weight"]


def test_main_config_and_dry_run(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 2)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("mode: txt\nskip_prompts: true\ndry_run: true\n", encoding="utf-8")
    rc = nc.main([str(src), "--config", str(cfg), "--models", "pickscore", "--output", str(tmp_path / "out")])
    assert rc == 0


def test_main_preset_unknown(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 1)
    rc = nc.main([str(src), "--preset", "nope", "--skip-prompts"])
    assert rc == 1


def test_main_no_valid_models(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 1)
    rc = nc.main([str(src), "--models", "nope", "--skip-prompts"])
    assert rc == 1


def test_main_only_new(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = _make_images(src, 2)
    registry, _ = nc.core.load_model_config()
    cache_path = tmp_path / "cache.json"
    keys = [nc.core.make_cache_key(f, "pickscore", registry["pickscore"]["repo"], common.GENERIC_PROMPT) for f in files]
    cache_path.write_text(json.dumps({k: 1.0 for k in keys}), encoding="utf-8")
    rc = nc.main([str(src), "--models", "pickscore", "--skip-prompts", "--score-cache", str(cache_path), "--only-new", "--dry-run", "--output", str(tmp_path / "out")])
    assert rc == 0


def test_main_debug(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 2)
    rc = nc.main([str(src), "--skip-prompts", "--debug"])
    assert rc == 0
