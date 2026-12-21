import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import nitpick_chan.training as tp


def _make_csv(tmp_path, pairs=2):
    rows = []
    for i in range(pairs):
        a = tmp_path / f"a_{i}.png"
        b = tmp_path / f"b_{i}.png"
        Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(a)
        Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(b)
        rows.append({"img_a": str(a), "img_b": str(b), "prompt_a": "good", "prompt_b": "bad", "label": 1.0})
    df = pd.DataFrame(rows)
    path = tmp_path / "pairs.csv"
    df.to_csv(path, index=False)
    return path


def test_dataset_and_collate(tmp_path):
    path = _make_csv(tmp_path, pairs=2)
    ds = tp.PairwisePreferenceDataset(str(path))
    assert len(ds) == 2
    item = ds[0]
    assert item is not None
    assert item["img_a"].shape == (224, 224, 3)
    batch = tp.collate_fn([ds[0], ds[1]])
    assert batch["pixel_values_a"].shape == (2, 3, 224, 224)
    assert batch["pixel_values_b"].shape == (2, 3, 224, 224)
    assert batch["prompt_a"] == ["good", "good"]


def test_dataset_skips_corrupt(tmp_path):
    path = _make_csv(tmp_path, pairs=1)
    df = pd.read_csv(path)
    df.at[0, "img_b"] = str(tmp_path / "missing.png")
    df.to_csv(path, index=False)
    ds = tp.PairwisePreferenceDataset(str(path))
    assert ds[0] is None
    assert ds.skipped == 1
    assert tp.collate_fn([ds[0]]) is None


def test_collect_unique_prompts(tmp_path):
    path = _make_csv(tmp_path, pairs=2)
    prompts = tp.collect_unique_prompts([str(path)])
    assert "good" in prompts and "bad" in prompts
    assert tp.common.GENERIC_PROMPT in prompts


def test_lookup_text_features():
    cache = {"good": torch.rand(1024), tp.common.GENERIC_PROMPT: torch.rand(1024)}
    feats = tp.lookup_text_features(cache, ["good", ""], device="cpu", dtype=torch.float32)
    assert feats.shape == (2, 1024)


def test_lookup_text_features_missing():
    cache = {}
    with pytest.raises(KeyError):
        tp.lookup_text_features(cache, ["x"], device="cpu", dtype=torch.float32)


def test_build_optimizer_adam_cpu():
    model = torch.nn.Linear(4, 4)
    opt = tp.build_optimizer(model, "adam", "cpu", lr=1e-3, adam_8bit=True)
    assert isinstance(opt, torch.optim.AdamW)


def test_build_optimizer_muon():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    opt = tp.build_optimizer(model, "muon", "cpu", lr=1e-5, muon_lr=1e-4)
    from pytorch_optimizer import Muon
    assert isinstance(opt, Muon)
    groups = opt.param_groups
    assert len(groups) == 2
    assert groups[0]["use_muon"] is True
    assert groups[1]["use_muon"] is False
    # Step works.
    for p in model.parameters():
        p.grad = torch.rand_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_build_optimizer_muon_no_2d_params():
    class Only1D(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.rand(4))
    model = Only1D()
    with pytest.raises(ValueError):
        tp.build_optimizer(model, "muon", "cpu", lr=1e-5)


def test_group_cosine_scheduler():
    model = torch.nn.Linear(4, 4)
    opt = tp.build_optimizer(model, "muon", "cpu", lr=1e-5, muon_lr=1e-4)
    sched = tp.GroupCosineScheduler(opt, total_steps=10, warmup_steps=2)
    assert sched.get_last_lr()[0] == 0.0
    sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(0.5 * 1e-4)
    for _ in range(10):
        sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(0.0, abs=1e-9)


def test_metric_score():
    assert tp.metric_score("val_loss", 0.5, 0.9) == 0.5
    assert tp.metric_score("val_acc", 0.5, 0.9) == -0.9
    assert tp.metric_score("composite", 0.5, 0.9) == pytest.approx(0.6)
    assert tp.metric_score("val_loss", float("nan"), 0.0) == float("inf")


def test_append_metrics_csv(tmp_path):
    path = tmp_path / "metrics.csv"
    tp.append_metrics_csv(path, {"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "val_acc": 0.8, "lr": 1e-5, "optimizer": "adam", "seconds": 1.0, "best": True})
    tp.append_metrics_csv(path, {"epoch": 2, "train_loss": 0.4, "val_loss": 0.3, "val_acc": 0.9, "lr": 1e-5, "optimizer": "adam", "seconds": 2.0, "best": True})
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["epoch"] == "1"


def test_as_feature_tensor_and_logit_scale():
    t = torch.rand(2, 10)
    assert tp._as_feature_tensor(t) is t

    class FakeModel:
        logit_scale = torch.nn.Parameter(torch.tensor(4.0))

    ls = tp._get_logit_scale(FakeModel())
    assert ls.item() <= 100.0
    assert ls.item() > 0


def test_parse_args():
    args = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv", "--optimizer", "muon", "--muon-lr", "2e-4"])
    assert args.optimizer == "muon"
    assert args.muon_lr == 2e-4
    assert args.metric == "val_loss"
    assert args.seed == 42
