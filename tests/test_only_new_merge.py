# -*- coding: utf-8 -*-
"""Tests for --only-new / watch folder-wide merge of cached scores."""

from PIL import Image

from nitpick_chan import scorer as nc


def _make(path, i):
    Image.new("RGB", (16, 16), (i * 10 % 255, 0, 0)).save(path)
    return path


def test_merge_cached_folder_extends_rows(tmp_path):
    files = [_make(tmp_path / f"{i}.png", i) for i in range(3)]
    registry, _ = nc.core.load_model_config()
    model = "laion"  # non-multimodal: cache key uses empty prompt
    reg = registry[model]
    cache = nc.core.ScoreCache(None)
    for f in files[:2]:
        k = nc.core.make_cache_key_for(f, model, reg, "", dtype="bfloat16", max_side=1024)
        cache.set(k, 2.5)
    results = [{"file": str(files[2]), "filename": files[2].name, "prompt": ""}]
    merged = nc._merge_cached_folder(results, files, [""] * 3, [model], registry, cache, "bfloat16", 1024)
    assert len(merged) == 3
    by = {r["file"]: r for r in merged}
    assert by[str(files[0])][model] == 2.5
    assert by[str(files[1])][model] == 2.5


def test_merge_cached_folder_skips_incomplete(tmp_path):
    files = [_make(tmp_path / f"{i}.png", i) for i in range(2)]
    registry, _ = nc.core.load_model_config()
    model = "laion"
    reg = registry[model]
    cache = nc.core.ScoreCache(None)
    # cache only one of the two selected models for file0 -> row must be skipped
    k = nc.core.make_cache_key_for(files[0], model, reg, "", dtype="bfloat16", max_side=1024)
    cache.set(k, 1.0)
    results = [{"file": str(files[1]), "filename": files[1].name, "prompt": ""}]
    merged = nc._merge_cached_folder(results, files, [""] * 2, [model, "pickscore"], registry,
                                     cache, "bfloat16", 1024)
    assert len(merged) == 1  # file0 incomplete (pickscore missing), not merged
    assert str(files[0]) not in {r["file"] for r in merged}


def test_merge_cached_folder_warns_about_skipped_and_tier_recompute(tmp_path, capsys):
    files = [_make(tmp_path / f"{i}.png", i) for i in range(2)]
    registry, _ = nc.core.load_model_config()
    model = "laion"
    reg = registry[model]
    cache = nc.core.ScoreCache(None)
    # file0 fully cached -> merged; file1 not cached at all -> skipped with warning
    k = nc.core.make_cache_key_for(files[0], model, reg, "", dtype="bfloat16", max_side=1024)
    cache.set(k, 1.0)
    results = []
    merged = nc._merge_cached_folder(results, files, [""] * 2, [model], registry,
                                     cache, "bfloat16", 1024)
    assert len(merged) == 1
    out = capsys.readouterr().out
    assert "skipped" in out and "incomplete cache" in out
    assert "previously sorted files may change tier" in out