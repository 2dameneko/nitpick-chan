import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import nitpick_chan.evaluation as ev
import nitpick_chan.core as core


def _make_tiered(tmp_path):
    for subj in ["S1", "S2"]:
        for tier, label in [(0, "0 norm"), (1, "1 best"), (2, "2 best")]:
            d = tmp_path / subj / label
            d.mkdir(parents=True)
            for i in range(2):
                Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(d / f"{subj}_{tier}_{i}.png")
    return tmp_path


def test_score_dataset_with_fake_model(tmp_path):
    _make_tiered(tmp_path)
    df = ev.load_tiered_dataset(tmp_path)
    registry = {"fake": {"class": object, "repo": "fake", "multimodal": False, "default_weight": 1.0}}
    # Monkeypatch core.load_model/score_model for deterministic scoring.
    orig_load = core.load_model
    orig_score = core.score_model
    try:
        core.load_model = lambda name, reg, **kw: object()
        core.score_model = lambda name, reg, model, files, prompts, **kw: ([float(i) for i in range(len(files))], False)
        out = ev.score_dataset(df, ["fake"], registry, "cpu", torch.float32, 16, 1024, 8, True, None, None)
        assert "fake" in out.columns
        assert len(out) == len(df)
    finally:
        core.load_model = orig_load
        core.score_model = orig_score


def test_evaluate_models_with_calibration(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b", "c"],
        "subject": ["S1"] * 3,
        "tier": [0, 1, 2],
        "prompt": ["p"] * 3,
        "m1": [0.1, 0.5, 0.9],
        "m2": [0.2, 0.6, 1.0],
    })
    pairs = ev.build_pairs(df)
    report = ev.evaluate_models(df, pairs, ["m1", "m2"], {"m1": 1.0, "m2": 1.0})
    assert report["models"]["m1"]["pairwise_acc"] == 1.0
    assert report["models"]["m2"]["pairwise_acc"] == 1.0
    assert report["calibration"]["n_pairs"] > 0
    assert report["ensemble"]["pairwise_acc"] == 1.0


def test_evaluate_models_nan():
    df = pd.DataFrame({
        "file": ["a", "b"],
        "subject": ["S1"] * 2,
        "tier": [0, 1],
        "prompt": ["p"] * 2,
        "m1": [float("nan"), float("nan")],
    })
    pairs = ev.build_pairs(df)
    report = ev.evaluate_models(df, pairs, ["m1"], {"m1": 1.0})
    assert np.isnan(report["models"]["m1"]["pairwise_acc"])
    assert np.isnan(report["ensemble"]["pairwise_acc"])


def test_calibrate_ensemble_insufficient():
    df = pd.DataFrame({
        "file": ["a"],
        "subject": ["S1"],
        "tier": [0],
        "prompt": ["p"],
        "m1": [0.1],
    })
    pairs = ev.build_pairs(df)
    cal = ev.calibrate_ensemble(df, pairs, ["m1"], {"m1": 1.0})
    assert cal["n_pairs"] == 0


def test_main_eval_with_fake_model(tmp_path, monkeypatch):
    _make_tiered(tmp_path)
    orig_load = core.load_model
    orig_score = core.score_model
    orig_cfg = core.load_model_config
    try:
        core.load_model_config = lambda path=None: ({"fake": {"class": object, "repo": "fake", "multimodal": False, "default_weight": 1.0}}, {"fast": ["fake"]})
        core.load_model = lambda name, reg, **kw: object()
        core.score_model = lambda name, reg, model, files, prompts, **kw: ([float(i) for i in range(len(files))], False)
        rc = ev.main([str(tmp_path), "--models", "fake", "--output", str(tmp_path / "out")])
        assert rc == 0
        assert (tmp_path / "out" / "eval_report.json").exists()
        assert (tmp_path / "out" / "eval_scores.csv").exists()
        assert (tmp_path / "out" / "calibration.json").exists()
    finally:
        core.load_model = orig_load
        core.score_model = orig_score
        core.load_model_config = orig_cfg


def test_main_eval_unknown_model(tmp_path):
    _make_tiered(tmp_path)
    rc = ev.main([str(tmp_path), "--models", "nope"])
    assert rc == 1


def test_main_eval_missing_dataset(tmp_path):
    rc = ev.main([str(tmp_path / "missing"), "--preset", "fast"])
    assert rc == 1


def test_main_eval_max_pairs(tmp_path, monkeypatch):
    _make_tiered(tmp_path)
    orig_load = core.load_model
    orig_score = core.score_model
    orig_cfg = core.load_model_config
    try:
        core.load_model_config = lambda path=None: ({"fake": {"class": object, "repo": "fake", "multimodal": False, "default_weight": 1.0}}, {"fast": ["fake"]})
        core.load_model = lambda name, reg, **kw: object()
        core.score_model = lambda name, reg, model, files, prompts, **kw: ([float(i) for i in range(len(files))], False)
        rc = ev.main([str(tmp_path), "--models", "fake", "--max-pairs", "5", "--output", str(tmp_path / "out")])
        assert rc == 0
    finally:
        core.load_model = orig_load
        core.score_model = orig_score
        core.load_model_config = orig_cfg
