# -*- coding: utf-8 -*-
"""Tests for aspect-preserving transform patch and its cache-key effect."""

import torch
from torchvision import transforms as T

from nitpick_chan import core
from nitpick_chan.cache import cache_context, make_cache_key_for
from nitpick_chan.models import apply_aspect_preserving


class _FakeScorer(torch.nn.Module):
    def __init__(self, tform):
        super().__init__()
        self.tform = tform


def _square_tform():
    return T.Compose([
        T.Resize((384, 384)),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def test_apply_aspect_preserving_replaces_square_resize():
    m = _FakeScorer(_square_tform())
    assert apply_aspect_preserving(m) is True
    ops = m.tform.transforms
    assert isinstance(ops[0], T.Resize) and ops[0].size == 384
    assert isinstance(ops[1], T.CenterCrop) and tuple(ops[1].size) == (384, 384)
    assert isinstance(ops[2], T.Normalize)


def test_apply_aspect_preserving_idempotent_and_noop_cases():
    m = _FakeScorer(_square_tform())
    assert apply_aspect_preserving(m) is True
    assert apply_aspect_preserving(m) is False  # CenterCrop already present
    m2 = _FakeScorer(T.Compose([T.Resize((384, 512)), T.Normalize([0.5] * 3, [0.5] * 3)]))
    assert apply_aspect_preserving(m2) is False  # non-square resize untouched
    m3 = _FakeScorer(torch.nn.Identity())
    assert apply_aspect_preserving(m3) is False  # not a Compose


def test_cache_key_changes_only_for_aspect_flagged_models():
    reg_base = {"class": "SiglipAestheticScorer", "repo": "r/x"}
    reg_ap = {"class": "SiglipAestheticScorer", "repo": "r/x", "aspect_preserving": True}
    reg_false = {"class": "SiglipAestheticScorer", "repo": "r/x", "aspect_preserving": False}
    k_base = cache_context("m", reg_base, dtype="bfloat16")["preprocess_fp"]
    k_ap = cache_context("m", reg_ap, dtype="bfloat16")["preprocess_fp"]
    k_false = cache_context("m", reg_false, dtype="bfloat16")["preprocess_fp"]
    assert k_ap != k_base  # flagged model gets a new fingerprint
    assert k_false == k_base  # unflagged models keep byte-identical keys
    k_file = make_cache_key_for("f.png", "m", reg_ap, prompt="p", dtype="bfloat16")
    assert k_file != make_cache_key_for("f.png", "m", reg_base, prompt="p", dtype="bfloat16")


def test_registry_carries_aspect_preserving_flag(tmp_path):
    yaml_text = (
        "models:\n"
        "  sig_a:\n"
        "    class: SiglipAestheticScorer\n"
        "    repo: r/a\n"
        "    aspect_preserving: true\n"
        "  sig_b:\n"
        "    class: SiglipAestheticScorer\n"
        "    repo: r/b\n"
    )
    p = tmp_path / "models.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    from nitpick_chan.registry import load_model_config
    reg, _ = load_model_config(p)
    assert reg["sig_a"].get("aspect_preserving") is True
    assert "aspect_preserving" not in reg["sig_b"]


def test_production_models_yaml_flags_siglip_only():
    reg, _ = core.load_model_config()
    assert reg["ava_siglip_unsampled"].get("aspect_preserving") is True
    assert reg["ava_siglip"].get("aspect_preserving") is True
    assert not reg.get("ava_clip_unsampled", {}).get("aspect_preserving")
    assert not reg.get("laion", {}).get("aspect_preserving")