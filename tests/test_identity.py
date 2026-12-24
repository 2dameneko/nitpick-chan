# -*- coding: utf-8 -*-
"""Tests for character identity similarity module (separate axis)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nitpick_chan import identity


def test_verdict_thresholds():
    assert identity.verdict_ccip(0.10, 0.16) == "similar"
    assert identity.verdict_ccip(0.22, 0.16) == "doubtful"
    assert identity.verdict_ccip(0.30, 0.16) == "not_similar"
    assert identity.verdict_ace(0.60, 0.45) == "similar"
    assert identity.verdict_ace(0.30, 0.45) == "doubtful"
    assert identity.verdict_ace(0.10, 0.45) == "not_similar"


def test_parse_reference_list_and_dict(tmp_path):
    crops = ["a.png", "b.png"]
    assert identity.parse_reference(crops) == crops
    p = tmp_path / "ref.json"
    p.write_text(json.dumps({"reference_crops": crops}), encoding="utf-8")
    assert identity.parse_reference(p) == crops
    p2 = tmp_path / "ref2.json"
    p2.write_text(json.dumps(crops), encoding="utf-8")
    assert identity.parse_reference(p2) == crops


def test_score_image_no_face_when_models_missing(tmp_path):
    sc = identity.IdentityScorer(models_dir=str(tmp_path / "missing"))
    out = sc.score_image("x.png")
    assert out["identity_verdict"] == "no_face"
    assert np.isnan(out["identity_distance"])


def test_identity_columns_written_in_report(tmp_path):
    """save_outputs keeps identity columns and writes them into TXT/CSV."""
    from nitpick_chan import reporting
    results = [
        {"file": str(tmp_path / "a.png"), "filename": "a.png", "prompt": "",
         "laion": 1.0, "identity_distance": 0.12, "identity_verdict": "similar",
         "identity_ace_cos": 0.6, "face_count": 1},
        {"file": str(tmp_path / "b.png"), "filename": "b.png", "prompt": "",
         "laion": 2.0, "identity_distance": float("nan"), "identity_verdict": "no_face",
         "identity_ace_cos": float("nan"), "face_count": 0},
    ]
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary = reporting.save_outputs(results, out_dir, mode="txt", tiers=2,
                                     selected_models=["laion"], weights={"laion": 1.0},
                                     calibration={"normalization": "zscore"},
                                     report_format="csv", include_prompts=False)
    assert summary["images"] == 2
    csv_path = out_dir / "scoring_results.csv"
    df = pd.read_csv(csv_path)
    assert "identity_verdict" in df.columns and "identity_distance" in df.columns
    txt = (out_dir / "txt" / "a_score.txt").read_text(encoding="utf-8")
    assert "Identity similarity: similar" in txt
    txt2 = (out_dir / "txt" / "b_score.txt").read_text(encoding="utf-8")
    assert "Identity similarity: no_face" in txt2


def test_identity_not_in_ensemble_avg(tmp_path):
    """Identity columns must not be treated as ensemble model columns."""
    from nitpick_chan import ensemble
    df = pd.DataFrame({
        "file": ["a.png"], "laion": [1.0],
        "identity_distance": [0.12], "identity_verdict": ["similar"],
    })
    out = ensemble.normalize_scores(df, ["laion"], {"laion": 1.0}, {"normalization": "zscore"})
    assert "avg_score" in out.columns
    assert "identity_distance_norm" not in out.columns
    assert "identity_verdict_norm" not in out.columns


def test_reference_features_npz_roundtrip(tmp_path, monkeypatch):
    """Reference features save to npz and load back without images (repo stores numbers)."""
    sc = identity.IdentityScorer(models_dir="models")
    sc._ref_feat = np.random.RandomState(0).rand(10, 768).astype(np.float32)
    sc._ref_n = 10
    sc._ref_emb = np.random.RandomState(1).rand(10, 512).astype(np.float32)
    npz = tmp_path / "identity_reference.npz"
    assert sc.save_reference_features(npz, meta={"good_folders": [516, 606], "n_ref": 10})

    sc2 = identity.IdentityScorer(models_dir="models")
    monkeypatch.setattr(sc2, "_load", lambda: True)  # skip real ONNX session load
    assert sc2.load_reference_features(npz) == 10
    assert sc2._ref_n == 10
    np.testing.assert_allclose(sc2._ref_feat, sc._ref_feat)
    np.testing.assert_allclose(sc2._ref_emb, sc._ref_emb)

    d = np.load(str(npz), allow_pickle=False)
    assert json.loads(str(d["meta"]))["good_folders"] == [516, 606]


def test_attach_reference_dispatch(tmp_path, monkeypatch):
    """attach_reference uses npz features for .npz paths, crops otherwise."""
    calls = []

    class Fake:
        def load_reference_features(self, path):
            calls.append(("npz", str(path)))
            return 10

        def set_reference(self, crops):
            calls.append(("crops", list(crops)))
            return len(crops)

    assert identity.attach_reference(Fake(), Path("ref.npz")) == 10
    crops_json = tmp_path / "ref.json"
    crops_json.write_text(json.dumps({"reference_crops": ["a.png"]}), encoding="utf-8")
    assert identity.attach_reference(Fake(), crops_json) == 1
    assert calls[0][0] == "npz" and calls[1][0] == "crops"