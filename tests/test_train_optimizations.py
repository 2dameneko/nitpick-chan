import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import nitpick_chan.training as tp


def _make_csv(tmp_path, pairs=2, name="pairs.csv"):
    rows = []
    for i in range(pairs):
        a = tmp_path / f"a_{i}.png"
        b = tmp_path / f"b_{i}.png"
        Image.fromarray(np.full((48, 32, 3), 200, dtype=np.uint8)).save(a)
        Image.fromarray(np.full((32, 64, 3), 10, dtype=np.uint8)).save(b)
        rows.append({"img_a": str(a), "img_b": str(b), "prompt_a": "good", "prompt_b": "bad", "label": 1.0})
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class DummyVisionLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.gradient_checkpointing = False


class DummyGC(torch.nn.Module):
    def __init__(self, n_layers=4):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.text_model = torch.nn.Linear(4, 4)
        self.text_projection = torch.nn.Linear(4, 4)
        self.vision_model = torch.nn.Module()
        self.vision_model.encoder = torch.nn.Module()
        self.vision_model.encoder.layers = torch.nn.ModuleList([DummyVisionLayer() for _ in range(n_layers)])
        self.enabled = False
        self.disabled = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.enabled = True

    def gradient_checkpointing_disable(self):
        self.disabled = True


def test_prepare_pixel_values_uint8_normalizes_on_device():
    px = torch.zeros(1, 3, 2, 2, dtype=torch.uint8)
    out = tp.prepare_pixel_values(px, "cpu", torch.float32, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.full_like(out, -1.0))
    px = torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)
    out = tp.prepare_pixel_values(px, "cpu", torch.float32, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert torch.allclose(out, torch.full_like(out, 1.0))


def test_prepare_pixel_values_float_passthrough():
    px = torch.rand(2, 3, 4, 4)
    out = tp.prepare_pixel_values(px, "cpu", torch.float32)
    assert torch.allclose(out, px)


def test_get_image_stats_defaults_and_custom():
    class P:
        image_mean = [0.1, 0.2, 0.3]
        image_std = [0.4, 0.5, 0.6]

    assert tp.get_image_stats(object()) == (tp.DEFAULT_IMAGE_MEAN, tp.DEFAULT_IMAGE_STD)
    assert tp.get_image_stats(P()) == ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6))


def test_pair_scores_single_batched_forward():
    class FakeModel:
        def __init__(self):
            self.calls = []

        def get_image_features(self, pixel_values):
            self.calls.append(pixel_values.shape[0])
            # features: first feature = sum of pixels
            feats = torch.ones(pixel_values.shape[0], 4)
            feats[:, 0] = pixel_values.sum(dim=(1, 2, 3))
            return feats

    model = FakeModel()
    pa = torch.ones(2, 3, 2, 2)
    pb = torch.zeros(2, 3, 2, 2)
    ta = torch.ones(2, 4)
    tb = torch.ones(2, 4)
    sa, sb = tp._pair_scores(model, pa, pb, ta, tb, torch.tensor(5.0), "cpu", torch.float32)
    assert model.calls == [4]
    assert sa.shape == (2,) and sb.shape == (2,)
    assert not torch.allclose(sa, sb)


def test_text_feature_bank_lookup():
    cache = {"good": torch.ones(4), "bad": torch.zeros(4), tp.common.GENERIC_PROMPT: torch.full((4,), 2.0)}
    bank = tp.build_text_bank(cache, "cpu", torch.float32)
    feats = tp.lookup_text_features(bank, ["good", ""], "cpu", torch.float32)
    assert feats.shape == (2, 4)
    assert torch.allclose(feats[0], torch.ones(4))
    assert torch.allclose(feats[1], torch.full((4,), 2.0))
    with pytest.raises(KeyError):
        tp.lookup_text_features(tp.build_text_bank({"a": torch.ones(4)}, "cpu", torch.float32), ["missing"], "cpu", torch.float32)


def test_configure_gradient_checkpointing_modes():
    m = DummyGC(4)
    assert tp.configure_gradient_checkpointing(m, "auto", "cpu") == "on"
    assert m.enabled is True

    m = DummyGC(4)
    assert tp.configure_gradient_checkpointing(m, "auto", "cuda", vram_gb=31.8) == "off"
    assert all(not l.gradient_checkpointing for l in m.vision_model.encoder.layers)
    assert m.disabled is True

    m = DummyGC(4)
    assert tp.configure_gradient_checkpointing(m, "auto", "cuda", vram_gb=24.0) == "selective"
    flags = [l.gradient_checkpointing for l in m.vision_model.encoder.layers]
    assert flags == [True, False, True, False]

    m = DummyGC(4)
    assert tp.configure_gradient_checkpointing(m, "auto", "cuda", vram_gb=16.0) == "on"

    m = DummyGC(4)
    tp.configure_gradient_checkpointing(m, "selective", "cuda", vram_gb=16.0, frozen_layers=2)
    flags = [l.gradient_checkpointing for l in m.vision_model.encoder.layers]
    assert flags == [False, False, True, False]

    m = DummyGC(4)
    assert tp.configure_gradient_checkpointing(m, "off", "cpu") == "off"

    with pytest.raises(ValueError):
        tp.configure_gradient_checkpointing(DummyGC(1), "bogus", "cpu")


def test_freeze_vision_layers():
    m = DummyGC(4)
    assert tp.freeze_vision_layers(m, 2) == 2
    assert all(not p.requires_grad for p in m.vision_model.encoder.layers[0].parameters())
    assert all(p.requires_grad for p in m.vision_model.encoder.layers[2].parameters())
    assert tp.freeze_vision_layers(object(), 2) == 0
    assert tp.freeze_vision_layers(m, 0) == 0


def test_apply_compile_off_and_wrapper(monkeypatch):
    class FakeModel:
        def get_image_features(self, pixel_values):
            return pixel_values

    m = FakeModel()
    assert tp.apply_compile(m, "off") is False
    calls = {}

    def fake_compile(fn, mode, dynamic):
        calls["mode"] = mode
        calls["dynamic"] = dynamic
        return lambda **kw: fn(**kw) + 1

    monkeypatch.setattr(tp.torch, "compile", fake_compile)
    assert tp.apply_compile(m, "default") is True
    assert calls == {"mode": "default", "dynamic": False}
    assert torch.equal(m.get_image_features(pixel_values=torch.zeros(1)), torch.ones(1))


def test_configure_attention_backend(monkeypatch):
    flags = {}
    monkeypatch.setattr(tp.torch.backends.cuda, "enable_flash_sdp", lambda v: flags.__setitem__("flash", v))
    monkeypatch.setattr(tp.torch.backends.cuda, "enable_mem_efficient_sdp", lambda v: flags.__setitem__("mem", v))
    monkeypatch.setattr(tp.torch.backends.cuda, "enable_cudnn_sdp", lambda v: flags.__setitem__("cudnn", v))
    tp.configure_attention_backend("sdpa")
    assert flags == {}
    tp.configure_attention_backend("cudnn")
    assert flags == {"flash": False, "mem": False, "cudnn": True}
    with pytest.raises(ValueError):
        tp.configure_attention_backend("bogus")


def test_image_cache_build_reuse_and_corrupt(tmp_path):
    csv_path = _make_csv(tmp_path, pairs=2)
    df = pd.read_csv(csv_path)
    corrupt = tmp_path / "missing.png"
    paths = set(df["img_a"].astype(str)) | set(df["img_b"].astype(str)) | {str(corrupt)}
    cache_dir = tmp_path / "cache"
    data_file, index = tp.build_image_cache(paths, str(cache_dir))
    assert Path(data_file).exists()
    valid_paths = set(df["img_a"].astype(str)) | set(df["img_b"].astype(str))
    assert set(index.keys()) == valid_paths
    assert str(corrupt) not in index
    # Reuse (same key) returns same index without rebuilding.
    data_file2, index2 = tp.build_image_cache(paths, str(cache_dir))
    assert data_file2 == data_file and index2 == index

    ds = tp.PairwisePreferenceDataset(str(csv_path), use_image_cache=True, cache_dir=str(cache_dir))
    item = ds[0]
    assert item is not None
    assert item["img_a"].shape == (224, 224, 3)
    assert item["img_a"].dtype == np.uint8
    batch = tp.collate_fn([item])
    assert batch["pixel_values_a"].dtype == torch.uint8
    assert batch["pixel_values_a"].shape == (1, 3, 224, 224)
    # Cache array handle is not pickled (workers remap lazily).
    state = ds.__getstate__()
    assert state["_cache_arr"] is None


def test_dataset_with_cache_skips_corrupt(tmp_path):
    csv_path = _make_csv(tmp_path, pairs=1)
    df = pd.read_csv(csv_path)
    df.at[0, "img_b"] = str(tmp_path / "gone.png")
    df.to_csv(csv_path, index=False)
    ds = tp.PairwisePreferenceDataset(str(csv_path), use_image_cache=True, cache_dir=str(tmp_path / "cache"))
    assert ds[0] is None
    assert ds.skipped == 1


def test_parse_args_optimization_flags():
    args = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv"])
    assert args.grad_checkpoint == "auto"
    assert args.compile_mode == "off"
    assert args.freeze_layers == 0
    assert args.attn_backend == "sdpa"
    assert args.image_cache is True
    assert args.image_cache_dir is None
    a2 = tp.parse_args([
        "--train-csv", "t.csv", "--val-csv", "v.csv",
        "--grad-checkpoint", "selective", "--compile", "max-autotune-no-cudagraphs",
        "--freeze-layers", "16", "--attn-backend", "cudnn",
        "--no-image-cache", "--image-cache-dir", "x",
    ])
    assert a2.grad_checkpoint == "selective"
    assert a2.compile_mode == "max-autotune-no-cudagraphs"
    assert a2.freeze_layers == 16
    assert a2.attn_backend == "cudnn"
    assert a2.image_cache is False
    assert a2.image_cache_dir == "x"


def test_build_image_cache_nonexistent_dir_is_created(tmp_path):
    csv_path = _make_csv(tmp_path, pairs=1)
    df = pd.read_csv(csv_path)
    ds = tp.PairwisePreferenceDataset(str(csv_path), use_image_cache=True, cache_dir=str(tmp_path / "nested" / "cache"))
    assert ds[0] is not None
