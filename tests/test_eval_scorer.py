import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import nitpick_chan.evaluation as ev


def _make_tiered(tmp_path):
    for subj in ["S1", "S2"]:
        for tier, label in [(0, "0 norm"), (1, "1 best"), (2, "2 best")]:
            d = tmp_path / subj / label
            d.mkdir(parents=True)
            for i in range(2):
                Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(d / f"{subj}_{tier}_{i}.png")
    return tmp_path


def test_load_tiered_dataset(tmp_path):
    _make_tiered(tmp_path)
    df = ev.load_tiered_dataset(tmp_path)
    assert len(df) == 12
    assert set(df["subject"]) == {"S1", "S2"}
    assert set(df["tier"]) == {0, 1, 2}
    assert "prompt" in df.columns


def test_build_pairs(tmp_path):
    _make_tiered(tmp_path)
    df = ev.load_tiered_dataset(tmp_path)
    pairs = ev.build_pairs(df)
    # Each subject: tiers 0,1,2 => pairs 1>0, 2>0, 2>1 => 3 combos * 2*2 = 12 per subject
    assert len(pairs) == 24
    assert set(pairs["subject"]) == {"S1", "S2"}


def test_pairwise_accuracy_and_rank(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b", "c", "d"],
        "subject": ["S1"] * 4,
        "tier": [0, 1, 2, 2],
        "prompt": ["p"] * 4,
        "m": [0.1, 0.5, 0.9, 0.8],
    })
    pairs = ev.build_pairs(df)
    acc, n, breakdown = ev.pairwise_accuracy(df, pairs, "m")
    assert n > 0
    assert acc == 1.0
    tau, rho = ev.rank_correlation(df, "m")
    assert tau > 0.9
    assert rho > 0.9


def test_pairwise_accuracy_skips_nan(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b"],
        "subject": ["S1"] * 2,
        "tier": [0, 1],
        "prompt": ["p"] * 2,
        "m": [0.5, float("nan")],
    })
    pairs = ev.build_pairs(df)
    acc, n, breakdown = ev.pairwise_accuracy(df, pairs, "m")
    assert n == 0
    assert np.isnan(acc)


def test_folder_pairwise_accuracy_ties_are_order_invariant():
    scores = {"a": 0.5, "b": 0.5}
    forward = {"a": 1, "b": 2}
    reverse = {"b": 2, "a": 1}
    acc1, n1 = ev.folder_pairwise_accuracy(scores, forward)
    acc2, n2 = ev.folder_pairwise_accuracy(scores, reverse)
    assert n1 == n2 == 1
    assert acc1 == acc2 == 0.5


def test_pairwise_accuracy_ties_half_credit():
    df = pd.DataFrame({
        "file": ["a", "b"],
        "subject": ["S1"] * 2,
        "tier": [0, 1],
        "prompt": ["p"] * 2,
        "m": [0.5, 0.5],
    })
    pairs = ev.build_pairs(df)
    acc, n, _ = ev.pairwise_accuracy(df, pairs, "m")
    assert n == 1
    assert acc == 0.5


def test_folder_pairwise_accuracy_merges_top_good_folders():
    score_map = {"a": 10.0, "b": 11.0, "c": 5.0, "d": 1.0}
    folder_of = {"a": 7, "b": 6, "c": 2, "d": 0}
    # Without merging, b(6) < a(7) is a mistake; with (6,7) merged the 6-vs-7 pair is excluded.
    acc_old, n_old = ev.folder_pairwise_accuracy(score_map, folder_of)
    acc_merged, n_merged = ev.folder_pairwise_accuracy(score_map, folder_of, merge_groups=((6, 7),))
    assert n_old == 6
    assert n_merged == 5
    assert acc_old < 1.0
    assert acc_merged == 1.0


def test_calibrate_ensemble(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b", "c"],
        "subject": ["S1"] * 3,
        "tier": [0, 1, 2],
        "prompt": ["p"] * 3,
        "m1": [0.1, 0.5, 0.9],
        "m2": [0.2, 0.6, 1.0],
    })
    pairs = ev.build_pairs(df)
    cal = ev.calibrate_ensemble(df, pairs, ["m1", "m2"], {"m1": 1.0, "m2": 1.0})
    assert cal["n_pairs"] > 0
    assert "weights" in cal


def test_calibration_curve(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b", "c"],
        "subject": ["S1"] * 3,
        "tier": [0, 1, 2],
        "prompt": ["p"] * 3,
        "m": [0.1, 0.5, 0.9],
    })
    curve = ev.calibration_curve(df, "m", bins=3)
    assert len(curve) >= 1
    assert "predicted_prob" in curve[0]
    assert "observed_accuracy" in curve[0]


def test_evaluate_models(tmp_path):
    df = pd.DataFrame({
        "file": ["a", "b", "c"],
        "subject": ["S1"] * 3,
        "tier": [0, 1, 2],
        "prompt": ["p"] * 3,
        "m1": [0.1, 0.5, 0.9],
    })
    pairs = ev.build_pairs(df)
    report = ev.evaluate_models(df, pairs, ["m1"], {"m1": 1.0})
    assert "models" in report and "ensemble" in report
    assert report["models"]["m1"]["pairwise_acc"] == 1.0
    assert report["ensemble"]["pairwise_acc"] == 1.0


def test_parse_args():
    args = ev.parse_args(["dataset", "--preset", "fast", "--max-pairs", "10"])
    assert args.preset == "fast"
    assert args.max_pairs == 10
