import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import nitpick_chan.core as core


def _make_image(path: Path, size=(64, 64)):
    img = Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    img.save(path)
    return path


def test_extract_feature_tensor_all_variants():
    t = torch.rand(2, 10)
    assert core._extract_feature_tensor(t) is t

    class TupleOut(tuple):
        pass

    assert core._extract_feature_tensor((t,)) is t

    class OutImage:
        image_embeds = t

    assert core._extract_feature_tensor(OutImage()) is t

    class OutText:
        text_embeds = t

    assert core._extract_feature_tensor(OutText()) is t

    class OutHidden:
        last_hidden_state = t

    assert core._extract_feature_tensor(OutHidden()) is t

    class OutPooler:
        pooler_output = t

    assert core._extract_feature_tensor(OutPooler()) is t


def test_from_pretrained_with_fallback_unsupported_kwargs():
    class FakeCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            if kwargs:
                raise TypeError("unexpected keyword")
            return {"repo": repo}

    result = core._from_pretrained_with_fallback(FakeCls, "repo", {"local_files_only": True})
    assert result == {"repo": "repo"}


def test_from_pretrained_with_fallback_raises():
    class FakeCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            raise TypeError("always fails")

    with pytest.raises(TypeError):
        core._from_pretrained_with_fallback(FakeCls, "repo", {})


def test_load_model_fake_registry(tmp_path):
    class FakeModel:
        def __init__(self):
            self.device = None
            self.dtype = None
            self.eval_called = False

        def to(self, device=None, dtype=None):
            if isinstance(device, torch.dtype):
                self.dtype = device
            else:
                self.device = device
            return self

        def eval(self):
            self.eval_called = True
            return self

    class FakeCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return FakeModel()

    registry = {"fake": {"class": FakeCls, "repo": "fake-repo", "multimodal": True, "default_weight": 1.0}}
    model = core.load_model("fake", registry, device="cpu", dtype=torch.float32, local_files_only=True, cache_dir=tmp_path)
    assert model.eval_called


def test_capture_transform_tform_and_preprocess():
    from torchvision import transforms as T

    class FakeTform:
        tform = T.Resize(224)

    class FakePreprocess:
        preprocess = T.Resize(224)

    assert core.capture_transform(FakeTform()) is not None
    assert core.capture_transform(FakePreprocess()) is not None
    assert core.capture_transform(object()) is None


def test_disable_model_transforms_tform_and_preprocess():
    from torchvision import transforms as T

    class Fake:
        tform = T.Resize(224)
        preprocess = T.Resize(224)
        resize = T.Resize(224)
        crop = T.CenterCrop(224)
        normalize = T.Normalize([0.5] * 3, [0.5] * 3)

    m = Fake()
    core.disable_model_transforms(m)
    for attr in ("tform", "preprocess", "resize", "crop", "normalize"):
        assert isinstance(getattr(m, attr), torch.nn.Identity)


def test_prepare_batch(tmp_path):
    files = [_make_image(tmp_path / f"a{i}.png") for i in range(3)]
    tensors = core.prepare_batch(None, files, max_side=32, workers=2)
    assert len(tensors) == 3
    assert all(t is not None for t in tensors)
    assert tensors[0].shape[0] == 3


def test_prepare_batch_workers_zero(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    tensors = core.prepare_batch(None, files, max_side=32, workers=0)
    assert len(tensors) == 1


def test_score_cache_roundtrip_and_save(tmp_path):
    path = tmp_path / "cache.json"
    cache = core.ScoreCache(path)
    cache.set("k1", 1.5)
    cache.set("k2", float("nan"))
    cache.save()
    cache2 = core.ScoreCache(path)
    assert cache2.get("k1") == 1.5
    assert cache2.get("k2") is None


def test_score_cache_invalid_file(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("not json", encoding="utf-8")
    cache = core.ScoreCache(path)
    assert cache.data == {}


def test_score_model_cache_and_corrupt(tmp_path):
    files = [_make_image(tmp_path / "a.png"), tmp_path / "bad.png"]
    prompts = ["p", "p"]
    cache = core.ScoreCache(tmp_path / "cache.json")

    class FakeModel:
        def score(self, pixels, prompts):
            return torch.tensor([5.0])

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=2, workers=2, cache=cache)
    assert not failed
    assert scores[0] == 5.0
    assert np.isnan(scores[1])


def test_score_model_shape_mismatch(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    prompts = ["p"]

    class FakeModel:
        def score(self, pixels, prompts):
            return torch.tensor([1.0, 2.0, 3.0])

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1)
    assert not failed
    assert scores[0] == 1.0


def test_score_model_type_error_transformers_incompat(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    prompts = ["p"]

    class FakeModel:
        def score(self, pixels, prompts):
            raise TypeError("unexpected keyword argument return_dict")

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1)
    assert failed is True
    assert np.isnan(scores[0])


def test_score_model_generic_exception(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    prompts = ["p"]

    class FakeModel:
        def score(self, pixels, prompts):
            raise RuntimeError("boom")

    reg = {"multimodal": True, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1)
    assert failed is False
    assert np.isnan(scores[0])


def test_score_model_non_multimodal(tmp_path):
    files = [_make_image(tmp_path / "a.png")]
    prompts = ["p"]

    class FakeModel:
        def score(self, pixels):
            return torch.tensor([3.0])

    reg = {"multimodal": False, "repo": "fake"}
    scores, failed = core.score_model("fake", reg, FakeModel(), files, prompts, batch_size=1, workers=1)
    assert not failed
    assert scores[0] == 3.0
