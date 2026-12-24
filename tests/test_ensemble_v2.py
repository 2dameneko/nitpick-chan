# -*- coding: utf-8 -*-
"""Tests for the production ensemble_v2 preset (4 slots, no dinov2)."""

import json
from pathlib import Path

from nitpick_chan import core

ROOT = Path(__file__).resolve().parents[1]


def test_ensemble_v2_preset_and_calibration():
    _, presets = core.load_model_config()
    members = presets["ensemble_v2"]
    assert members == ["ava_clip_unsampled", "ava_siglip_unsampled", "laion", "neko_pickscore"]
    assert "ava_dinov2_unsampled" not in members
    cal = json.loads((ROOT / "ensemble_v2_calibration.json").read_text(encoding="utf-8"))
    assert cal["normalization"] == "zscore"
    assert set(cal["weights"]) == set(members)
    assert all(w == 1.0 for w in cal["weights"].values())


def test_top5_kept_for_rollback_and_v2_bat_exists():
    _, presets = core.load_model_config()
    assert "ava_dinov2_unsampled" in presets["ensemble_top5"]
    bat = (ROOT / "score_by_ensemble_v2.bat").read_text(encoding="utf-8")
    assert "--preset ensemble_v2" in bat
    assert "ensemble_v2_calibration.json" in bat
    # models come from HuggingFace (as in the old version), not from a local models/ dir
    assert "custom-model-path" not in bat
    registry, _ = core.load_model_config()
    assert registry["neko_pickscore"]["repo"] == "2dameneko/neko-pickscore/muon-v2d"


def test_generalist3_frozen_candidate():
    _, presets = core.load_model_config()
    members = presets["ensemble_generalist3"]
    assert members == ["ava_clip_unsampled", "ava_siglip_unsampled", "laion"]
    cal = json.loads((ROOT / "ensemble_generalist3_calibration.json").read_text(encoding="utf-8"))
    assert cal["normalization"] == "zscore"
    assert set(cal["weights"]) == set(members)
    assert all(w == 1.0 for w in cal["weights"].values())