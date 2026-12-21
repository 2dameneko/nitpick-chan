import json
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
    return [
        {"file": str(f), "filename": f.name, "prompt": "p", "neko_pickscore": float(s)}
        for f, s in zip(files, scores)
    ]


def test_normalize_scores_weights():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
    out = nc.normalize_scores(df, ["a", "b"], {"a": 1.0, "b": 2.0})
    assert "a_norm" in out.columns
    assert out["a_norm"].iloc[0] == 0.0
    assert out["a_norm"].iloc[-1] == 1.0
    assert out["avg_score"].iloc[0] == 0.0
    assert out["avg_score"].iloc[-1] == 1.0


def test_save_outputs_txt_in_output_dir(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 4)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, 0.2, 0.5, 0.9])
    summary = nc.save_outputs(results, out_dir, "txt", 4, ["neko_pickscore"], {"neko_pickscore": 1.0})
    assert summary["images"] == 4
    assert (out_dir / "scoring_results.csv").exists()
    assert (out_dir / "txt").exists()
    assert len(list((out_dir / "txt").glob("*_score.txt"))) == 4
    # Source directory must not be polluted.
    assert not list(src_dir.glob("*_score.txt"))
    # Prompts excluded by default.
    csv_text = (out_dir / "scoring_results.csv").read_text(encoding="utf-8")
    assert "prompt" not in csv_text.splitlines()[0]


def test_save_outputs_include_prompts(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 2)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, 0.9])
    nc.save_outputs(results, out_dir, "txt", 2, ["neko_pickscore"], {"neko_pickscore": 1.0}, include_prompts=True)
    csv_text = (out_dir / "scoring_results.csv").read_text(encoding="utf-8")
    assert "prompt" in csv_text.splitlines()[0]


def test_save_outputs_hierarchy_clamps_tiers(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 3)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, 0.5, 0.9])
    summary = nc.save_outputs(results, out_dir, "hierarchy", 5, ["neko_pickscore"], {"neko_pickscore": 1.0}, clustering_method="kmeans")
    assert summary["tiers"] <= 3
    assert (out_dir / "tier_boundaries.json").exists()
    assert (out_dir / "hierarchy").exists()
    data = json.loads((out_dir / "tier_boundaries.json").read_text(encoding="utf-8"))
    assert data["effective_tiers"] == summary["tiers"]


def test_save_outputs_nan_failed_dir(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 3)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, float("nan"), 0.9])
    summary = nc.save_outputs(results, out_dir, "hierarchy", 3, ["neko_pickscore"], {"neko_pickscore": 1.0})
    assert summary["failed"] == 1
    failed_dir = out_dir / "failed"
    assert failed_dir.exists()
    assert len(list(failed_dir.iterdir())) == 1
    # NaN image must not be placed in top tier.
    hierarchy_files = [p.name for p in (out_dir / "hierarchy").rglob("*") if p.is_file()]
    assert "img_1.png" not in hierarchy_files


def test_save_outputs_custom_tier_labels(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 4)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, 0.2, 0.5, 0.9])
    nc.save_outputs(results, out_dir, "hierarchy", 4, ["neko_pickscore"], {"neko_pickscore": 1.0},
                    clustering_method="percentile", tier_labels=["low", "mid", "high", "top"])
    names = sorted(p.name for p in (out_dir / "hierarchy").iterdir() if p.is_dir())
    assert names == ["high", "low", "mid", "top"]


def test_save_outputs_json_report(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    files = _make_images(src_dir, 2)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    results = _results(files, [0.1, 0.9])
    nc.save_outputs(results, out_dir, "txt", 2, ["neko_pickscore"], {"neko_pickscore": 1.0}, report_format="both")
    assert (out_dir / "scoring_results.json").exists()


def test_save_outputs_empty_results(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary = nc.save_outputs([], out_dir, "both", 3, ["neko_pickscore"], {"neko_pickscore": 1.0})
    assert summary["images"] == 0


def test_parse_args_defaults():
    args = nc.parse_args(["some_dir"])
    assert args.dtype == "bfloat16"
    assert args.input == Path("some_dir")
    assert args.mode == "both"
    assert args.tiers == 5
    assert args.clustering == "jenks"
    assert args.prompt_mode == "fixed"
    assert args.prompt == "masterpiece, best quality, highly detailed"


def test_parse_args_models_and_preset_exclusive():
    args = nc.parse_args(["some_dir", "--models", "pickscore"])
    assert args.models == "pickscore"
    args2 = nc.parse_args(["some_dir", "--preset", "fast"])
    assert args2.preset == "fast"


def test_resolve_weights(tmp_path):
    registry, _ = nc.core.load_model_config()
    args = nc.parse_args(["some_dir", "--weighting", "uniform"])
    w = nc.resolve_weights(args, ["pickscore", "hpsv2"], registry)
    assert w == {"pickscore": 1.0, "hpsv2": 1.0}

    args = nc.parse_args(["some_dir", "--weighting", "custom", "--weights", "pickscore=2.5,hpsv2=0.5"])
    w = nc.resolve_weights(args, ["pickscore", "hpsv2"], registry)
    assert w["pickscore"] == 2.5 and w["hpsv2"] == 0.5

    wf = tmp_path / "weights.yaml"
    wf.write_text("pickscore: 3.0\nhpsv2: 0.2\n", encoding="utf-8")
    args = nc.parse_args(["some_dir", "--weighting", "custom", "--weights-file", str(wf)])
    w = nc.resolve_weights(args, ["pickscore", "hpsv2"], registry)
    assert w["pickscore"] == 3.0 and w["hpsv2"] == 0.2


def test_main_dry_run(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 2)
    out = tmp_path / "out"
    rc = nc.main([str(src), "--preset", "fast", "--skip-prompts", "--dry-run", "--output", str(out)])
    assert rc == 0
    assert not (out / "scoring_results.csv").exists()


def test_main_list_models():
    rc = nc.main(["--list-models"])
    assert rc == 0


def test_main_model_info():
    rc = nc.main(["--model-info", "pickscore"])
    assert rc == 0
    rc2 = nc.main(["--model-info", "nope"])
    assert rc2 == 1


def test_main_missing_input(tmp_path):
    rc = nc.main([str(tmp_path / "missing")])
    assert rc == 1


def test_main_strict_models(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_images(src, 1)
    rc = nc.main([str(src), "--models", "nope", "--strict-models", "--skip-prompts"])
    assert rc == 1
