import csv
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
    df = pd.DataFrame(rows)
    path = tmp_path / "pairs.csv"
    df.to_csv(path, index=False)
    return path


def test_precompute_text_features_and_lookup(tmp_path):
    class FakeModel:
        def eval(self):
            return self

        def get_text_features(self, input_ids, attention_mask):
            # deterministic feature per batch row
            return torch.ones(input_ids.shape[0], 8)

    class FakeProcessor:
        def __call__(self, text, return_tensors, padding, truncation, max_length):
            class Inputs:
                input_ids = torch.zeros(len(text), 4, dtype=torch.long)
                attention_mask = torch.ones(len(text), 4, dtype=torch.long)
            return Inputs()

    cache = tp.precompute_text_features(FakeModel(), FakeProcessor(), ["a", "b", tp.common.GENERIC_PROMPT], "cpu", torch.float32, batch_size=2)
    assert set(cache.keys()) == {"a", "b", tp.common.GENERIC_PROMPT}
    feats = tp.lookup_text_features(cache, ["a", "b"], "cpu", torch.float32)
    assert feats.shape == (2, 8)


def test_evaluate_fake_model(tmp_path):
    class FakeModel:
        def eval(self):
            return self

        def get_image_features(self, pixel_values):
            # score depends on image brightness; a brighter than b
            brightness = pixel_values.mean(dim=(1, 2, 3)).unsqueeze(-1)
            feat = torch.ones(pixel_values.shape[0], 8)
            feat[:, 0] = brightness[:, 0]
            return feat

    class FakeLoader:
        def __iter__(self):
            yield {
                "pixel_values_a": torch.ones(2, 3, 224, 224),
                "pixel_values_b": torch.zeros(2, 3, 224, 224),
                "prompt_a": ["a", "a"],
                "prompt_b": ["b", "b"],
            }

    cache = {"a": torch.ones(8), "b": torch.ones(8)}
    ls = torch.tensor(10.0)
    loss, acc, total = tp.evaluate(FakeModel(), FakeLoader(), cache, "cpu", torch.float32, ls)
    assert total == 2
    assert acc == 1.0
    assert np.isfinite(loss)


def test_evaluate_empty_loader():
    class EmptyLoader:
        def __iter__(self):
            return iter([])

    class FakeModel:
        def eval(self):
            return self

    loss, acc, total = tp.evaluate(FakeModel(), EmptyLoader(), {}, "cpu", torch.float32, torch.tensor(1.0))
    assert total == 0
    assert np.isnan(loss)
    assert acc == 0.0


def test_pair_scores_oom_retry(monkeypatch):
    calls = []

    def fake_pair(model, pixel_a, pixel_b, text_a, text_b, ls, device, dtype):
        calls.append(pixel_a.shape[0])
        if pixel_a.shape[0] > 1 and len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return torch.ones(pixel_a.shape[0]), torch.zeros(pixel_b.shape[0])

    monkeypatch.setattr(tp, "_pair_scores", fake_pair)
    sa, sb = tp.pair_scores_with_oom_retry(object(), torch.ones(4, 3, 224, 224), torch.zeros(4, 3, 224, 224),
                                           torch.ones(4, 8), torch.ones(4, 8), torch.tensor(1.0), "cpu", torch.float32)
    assert sa.shape[0] == 4
    assert sb.shape[0] == 4
    assert calls == [4, 2, 2]


def test_freeze_text_encoder():
    class FakeModel:
        text_model = torch.nn.Linear(4, 4)
        text_projection = torch.nn.Linear(4, 4)

    m = FakeModel()
    tp.freeze_text_encoder(m)
    assert all(not p.requires_grad for p in m.text_model.parameters())
    assert all(not p.requires_grad for p in m.text_projection.parameters())


def test_enable_gradient_checkpointing():
    class FakeModel:
        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.kwargs = gradient_checkpointing_kwargs

    m = FakeModel()
    tp.enable_gradient_checkpointing(m)
    assert m.kwargs == {"use_reentrant": False}


def test_enable_gradient_checkpointing_typeerror_fallback():
    class FakeModel:
        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            if gradient_checkpointing_kwargs is not None:
                raise TypeError("no kwargs")
            self.called = True

    m = FakeModel()
    tp.enable_gradient_checkpointing(m)
    assert getattr(m, "called", False) is True


def test_group_cosine_scheduler_steps():
    model = torch.nn.Linear(4, 4)
    opt = tp.build_optimizer(model, "muon", "cpu", lr=1e-5, muon_lr=1e-4)
    sched = tp.GroupCosineScheduler(opt, total_steps=10, warmup_steps=2)
    assert sched.get_last_lr()[0] == 0.0
    sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(0.5 * 1e-4)
    for _ in range(12):
        sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(0.0, abs=1e-9)


def test_build_scheduler_adam():
    model = torch.nn.Linear(4, 4)
    opt = tp.build_optimizer(model, "adam", "cpu", lr=1e-5)
    sched = tp.build_scheduler(opt, "adam", 10, 2)
    assert sched is not None


def test_metric_score_all():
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


def test_as_feature_tensor_variants():
    t = torch.rand(2, 10)
    assert tp._as_feature_tensor(t) is t
    assert tp._as_feature_tensor((t,)) is t

    class Out:
        pooler_output = t

    assert tp._as_feature_tensor(Out()) is t
    with pytest.raises(TypeError):
        tp._as_feature_tensor(object())


def test_get_logit_scale():
    class FakeModel:
        logit_scale = torch.nn.Parameter(torch.tensor(4.0))

    ls = tp._get_logit_scale(FakeModel())
    assert ls.item() <= 100.0
    assert ls.item() > 0


def test_get_logit_scale_base_model():
    class Inner:
        logit_scale = torch.nn.Parameter(torch.tensor(4.0))

    class Base:
        model = Inner()

    class FakeModel:
        base_model = Base()

    ls = tp._get_logit_scale(FakeModel())
    assert ls.item() > 0


def test_get_logit_scale_missing():
    with pytest.raises(AttributeError):
        tp._get_logit_scale(object())


def test_load_model_and_processor_resume(tmp_path):
    # Resume path nonexistent -> FileNotFoundError
    args = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv", "--resume", str(tmp_path / "missing")])
    with pytest.raises(FileNotFoundError):
        tp.load_model_and_processor(args, "cpu")


def test_parse_args_defaults_and_muon():
    args = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv"])
    assert args.optimizer == "adam"
    assert args.metric == "val_loss"
    assert args.seed == 42
    assert args.save_all_epochs is True
    assert args.adam_8bit is True
    args2 = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv", "--optimizer", "muon", "--muon-lr", "2e-4", "--no-save-epochs", "--no-adam-8bit"])
    assert args2.optimizer == "muon"
    assert args2.muon_lr == 2e-4
    assert args2.save_all_epochs is False
    assert args2.adam_8bit is False


def test_dataset_getitem_default_prompts(tmp_path):
    path = _make_csv(tmp_path, pairs=1)
    df = pd.read_csv(path)
    df.at[0, "prompt_a"] = ""
    df.at[0, "prompt_b"] = None
    df.to_csv(path, index=False)
    ds = tp.PairwisePreferenceDataset(str(path))
    item = ds[0]
    assert item["prompt_a"] == tp.common.GENERIC_PROMPT
    assert item["prompt_b"] == tp.common.GENERIC_PROMPT


def test_dataset_corrupt_warning(tmp_path):
    path = _make_csv(tmp_path, pairs=1)
    df = pd.read_csv(path)
    df.at[0, "img_a"] = str(tmp_path / "missing.png")
    df.to_csv(path, index=False)
    ds = tp.PairwisePreferenceDataset(str(path))
    assert ds[0] is None
    assert ds.skipped == 1


def test_collate_empty_batch():
    assert tp.collate_fn([None, None]) is None
