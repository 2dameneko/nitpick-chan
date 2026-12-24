import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import nitpick_chan.common as common
import nitpick_chan.core as core


def _make_image(path: Path, size=(64, 64)):
    img = Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    img.save(path)
    return path


def test_load_model_config():
    registry, presets = core.load_model_config()
    assert "pickscore" in registry
    assert "neko_pickscore" in registry
    assert registry["pickscore"]["multimodal"] is True
    assert registry["laion"]["multimodal"] is False
    assert "balanced" in presets
    assert "neko_pickscore" not in presets["all"]


def test_resolve_device_and_dtype():
    assert core.resolve_device("cpu") == "cpu"
    assert core.resolve_dtype("float32") == torch.float32
    assert core.resolve_dtype("bfloat16") == torch.bfloat16
    with pytest.raises(ValueError):
        core.resolve_dtype("int8")


def test_load_image_tensor_unicode_and_resize(tmp_path):
    p = tmp_path / "café_テスト image.png"
    _make_image(p, size=(120, 80))
    t = core.load_image_tensor(p, max_side=64)
    assert t is not None
    assert t.shape[0] == 3
    assert max(t.shape[1], t.shape[2]) == 64
    assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0


def test_score_model_bfloat16_output(tmp_path):
    p = _make_image(tmp_path / "a.png", size=(32, 32))

    class Bf16Model:
        def score(self, pixels):
            return torch.tensor([1.25], dtype=torch.bfloat16)

    reg = {"multimodal": False, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, Bf16Model(), [p], [""], batch_size=1, workers=1, device="cpu", dtype=torch.float32)
    assert failed is False
    assert scores == [pytest.approx(1.25)]


def test_custom_pick_scorer_to_accepts_dtype():
    from nitpick_chan import models

    sc = models.CustomPickScorer(torch.nn.Linear(4, 4), processor=None)
    sc.to(dtype=torch.bfloat16)
    assert next(sc.model.parameters()).dtype == torch.bfloat16
    assert str(sc.device) == "cpu"
    sc.to("cpu")
    assert next(sc.model.parameters()).device.type == "cpu"


def test_split_repo_subfolder(tmp_path):
    from nitpick_chan import models

    # plain HF repo: unchanged
    assert models.split_repo_subfolder("RE-N-Y/laion-aesthetic") == ("RE-N-Y/laion-aesthetic", None)
    # repo with subfolder variant (neko_pickscore muon-v2d)
    assert models.split_repo_subfolder("2dameneko/neko-pickscore/muon-v2d") == ("2dameneko/neko-pickscore", "muon-v2d")
    # Windows local paths (backslashes and forward slashes with drive letter) are not split
    assert models.split_repo_subfolder("E:\\models\\best_model") == ("E:\\models\\best_model", None)
    assert models.split_repo_subfolder("E:/models/x/best_model") == ("E:/models/x/best_model", None)
    # existing local dirs win over repo parsing
    local = tmp_path / "best_model"
    local.mkdir()
    assert models.split_repo_subfolder(str(local)) == (str(local), None)


def test_enable_fp32_score_output_keeps_head_precision():
    import types
    import torch.nn as nn
    from nitpick_chan import models

    class _Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 8, bias=False)

        def forward(self, pixel_values):
            return types.SimpleNamespace(last_hidden_state=self.lin(pixel_values).unsqueeze(1))

    class SiglipAestheticScorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Backbone()
            self.head = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1))
            self.tform = nn.Identity()

    m = SiglipAestheticScorer().to(torch.bfloat16)
    models._enable_fp32_score_output(m)
    assert all(p.dtype == torch.float32 for p in m.head.parameters())
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    out = m.score(x)
    assert out.dtype == torch.float32
    assert len(torch.unique(out)) == 3
    assert m._fp32_score_output is True


def test_load_image_tensor_corrupt(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(b"not an image")
    assert core.load_image_tensor(p) is None


def test_prepare_image_with_transform(tmp_path):
    p = _make_image(tmp_path / "a.png", size=(120, 80))
    transform = torch.nn.Sequential(
        torch.nn.Identity(),
    )
    t = core.prepare_image(p, transform, max_side=64)
    assert t is not None and t.shape[0] == 3
    # A crop transform should produce fixed shape.
    from torchvision import transforms as T
    crop = T.Compose([T.Resize(224), T.CenterCrop(224)])
    t2 = core.prepare_image(p, crop, max_side=256)
    assert t2 is not None and t2.shape == (3, 224, 224)


def test_capture_and_disable_transform():
    class FakeModel:
        def __init__(self):
            from torchvision import transforms as T
            self.resize = T.Resize(224)
            self.crop = T.CenterCrop(224)
            self.normalize = T.Normalize([0.5] * 3, [0.5] * 3)

    m = FakeModel()
    t = core.capture_transform(m)
    assert t is not None
    core.disable_model_transforms(m)
    assert isinstance(m.resize, torch.nn.Identity)
    assert isinstance(m.crop, torch.nn.Identity)
    assert isinstance(m.normalize, torch.nn.Identity)


def test_score_cache_roundtrip(tmp_path):
    path = tmp_path / "cache.json"
    cache = core.ScoreCache(path)
    cache.set("k1", 1.5)
    cache.set("k2", float("nan"))
    cache.save()
    cache2 = core.ScoreCache(path)
    assert cache2.get("k1") == 1.5
    assert cache2.get("k2") is None


def test_make_cache_key_differs_on_prompt(tmp_path):
    p = _make_image(tmp_path / "a.png")
    k1 = core.make_cache_key(p, "pickscore", "repo", "prompt1")
    k2 = core.make_cache_key(p, "pickscore", "repo", "prompt2")
    assert k1 != k2


def test_score_model_fake_model(tmp_path):
    files = [_make_image(tmp_path / "a.png"), _make_image(tmp_path / "b.png")]
    prompts = ["p1", "p2"]

    class FakeModel:
        def score(self, pixels, prompts):
            return torch.tensor([float(pixels.shape[0]) + 1.0, float(pixels.shape[0]) + 2.0])

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=2, workers=2)
    assert not failed
    assert scores == [3.0, 4.0]


def test_score_model_cache(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    prompts = ["p"]
    cache = core.ScoreCache(tmp_path / "cache.json")
    calls = []

    class FakeModel:
        def score(self, pixels, prompts):
            calls.append(len(pixels))
            return torch.tensor([7.0])

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1, cache=cache)
    assert scores == [7.0]
    assert len(calls) == 1
    scores2, failed2 = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1, cache=cache)
    assert scores2 == [7.0]
    assert len(calls) == 1


def test_score_model_handles_corrupt(tmp_path):
    files = [_make_image(tmp_path / "a.png"), tmp_path / "bad.png"]
    prompts = ["p", "p"]

    class FakeModel:
        def score(self, pixels, prompts):
            return torch.tensor([5.0])

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=2, workers=2)
    assert not failed
    assert scores[0] == 5.0
    assert np.isnan(scores[1])


def test_custom_pick_scorer_preprocess():
    from torchvision import transforms as T

    class FakeProcessor:
        image_mean = [0.5, 0.5, 0.5]
        image_std = [0.5, 0.5, 0.5]

    class FakeModel:
        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1))])

    scorer = core.CustomPickScorer(FakeModel(), FakeProcessor())
    x = torch.rand(1, 3, 480, 640)
    processed = scorer._process(x)
    assert processed.shape == (1, 3, 224, 224)


def test_extract_feature_tensor_variants():
    t = torch.rand(2, 10)
    assert core._extract_feature_tensor(t) is t
    assert core._extract_feature_tensor((t,)) is t

    class Out:
        pooler_output = t

    assert core._extract_feature_tensor(Out()) is t
    with pytest.raises(TypeError):
        core._extract_feature_tensor(object())
