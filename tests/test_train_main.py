import json
import tempfile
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
        Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(a)
        Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(b)
        rows.append({"img_a": str(a), "img_b": str(b), "prompt_a": "good", "prompt_b": "bad", "label": 1.0})
    df = pd.DataFrame(rows, columns=["img_a", "img_b", "prompt_a", "prompt_b", "label"])
    path = tmp_path / "pairs.csv"
    df.to_csv(path, index=False)
    return path


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)
        self.logit_scale = torch.nn.Parameter(torch.tensor(4.0))
        self.saved = []
        self.gc = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc = True

    def get_image_features(self, pixel_values):
        brightness = pixel_values.mean(dim=(1, 2, 3)).unsqueeze(-1)
        feat = torch.ones(pixel_values.shape[0], 8)
        feat[:, 0] = brightness[:, 0]
        return feat

    def get_text_features(self, input_ids, attention_mask):
        return torch.ones(input_ids.shape[0], 8)

    def save_pretrained(self, path, safe_serialization=True):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "fake_config.json").write_text("{}", encoding="utf-8")
        self.saved.append(str(path))


class FakeProcessor:
    def __call__(self, text, return_tensors, padding, truncation, max_length):
        class Inputs:
            input_ids = torch.zeros(len(text), 4, dtype=torch.long)
            attention_mask = torch.ones(len(text), 4, dtype=torch.long)
        return Inputs()

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "fake_processor.json").write_text("{}", encoding="utf-8")


def test_main_training_adam(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=2)
    val_csv = train_csv
    out_dir = tmp_path / "model"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--batch-size", "2", "--grad-accum", "1",
        "--epochs", "1", "--lr", "1e-5", "--optimizer", "adam", "--device", "cpu",
        "--dtype", "float32", "--num-workers", "0", "--no-save-epochs", "--patience", "1",
    ])

    fake_model = FakeModel()
    fake_proc = FakeProcessor()

    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (fake_model, fake_proc))
    monkeypatch.setattr(tp, "precompute_text_features", lambda model, proc, prompts, device, dtype, batch_size=32: {p: torch.ones(8) for p in prompts})

    rc = tp.main(args)
    assert rc == 0
    assert fake_model.gc is True
    assert (out_dir / "best_model").exists()
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "fake_config.json").exists()


def test_main_training_muon(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=2)
    val_csv = train_csv
    out_dir = tmp_path / "model_muon"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--batch-size", "2", "--grad-accum", "1",
        "--epochs", "1", "--lr", "1e-5", "--optimizer", "muon", "--muon-lr", "1e-4",
        "--device", "cpu", "--dtype", "float32", "--num-workers", "0", "--no-save-epochs", "--patience", "1",
    ])

    fake_model = FakeModel()
    fake_proc = FakeProcessor()

    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (fake_model, fake_proc))
    monkeypatch.setattr(tp, "precompute_text_features", lambda model, proc, prompts, device, dtype, batch_size=32: {p: torch.ones(8) for p in prompts})

    rc = tp.main(args)
    assert rc == 0
    assert (out_dir / "best_model").exists()


def test_main_eval_only(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=2)
    val_csv = train_csv
    out_dir = tmp_path / "model_eval"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--batch-size", "2", "--epochs", "1",
        "--device", "cpu", "--dtype", "float32", "--num-workers", "0",
        "--eval-only",
    ])

    fake_model = FakeModel()
    fake_proc = FakeProcessor()
    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (fake_model, fake_proc))
    monkeypatch.setattr(tp, "precompute_text_features", lambda model, proc, prompts, device, dtype, batch_size=32: {p: torch.ones(8) for p in prompts})

    rc = tp.main(args)
    assert rc == 0
    assert (out_dir / "metrics.csv").exists()


def test_main_empty_train_csv(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=0)
    val_csv = train_csv
    out_dir = tmp_path / "model_empty"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--device", "cpu", "--dtype", "float32", "--num-workers", 0,
    ])
    fake_model = FakeModel()
    fake_proc = FakeProcessor()
    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (fake_model, fake_proc))
    monkeypatch.setattr(tp, "precompute_text_features", lambda model, proc, prompts, device, dtype, batch_size=32: {p: torch.ones(8) for p in prompts})
    rc = tp.main(args)
    assert rc == 1


def test_main_load_failure(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=2)
    val_csv = train_csv
    out_dir = tmp_path / "model_fail"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--device", "cpu", "--dtype", "float32", "--num-workers", 0,
    ])
    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (_ for _ in ()).throw(RuntimeError("load fail")))
    rc = tp.main(args)
    assert rc == 1


def test_main_early_stopping(tmp_path, monkeypatch):
    train_csv = _make_csv(tmp_path, pairs=2)
    val_csv = train_csv
    out_dir = tmp_path / "model_es"
    args = tp.parse_args([
        "--train-csv", str(train_csv), "--val-csv", str(val_csv),
        "--output-dir", str(out_dir), "--batch-size", "2", "--grad-accum", "1",
        "--epochs", "5", "--lr", "1e-5", "--optimizer", "adam", "--device", "cpu",
        "--dtype", "float32", "--num-workers", "0", "--no-save-epochs", "--patience", "1",
    ])

    fake_model = FakeModel()
    fake_proc = FakeProcessor()
    monkeypatch.setattr(tp, "load_model_and_processor", lambda args, device: (fake_model, fake_proc))
    monkeypatch.setattr(tp, "precompute_text_features", lambda model, proc, prompts, device, dtype, batch_size=32: {p: torch.ones(8) for p in prompts})
    # Force evaluate to return constant metrics so early stopping triggers after epoch 1.
    monkeypatch.setattr(tp, "evaluate", lambda model, loader, cache, device, dtype, ls: (0.5, 0.5, 2))

    rc = tp.main(args)
    assert rc == 0
    assert (out_dir / "best_model").exists()
