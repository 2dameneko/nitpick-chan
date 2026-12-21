import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image, PngImagePlugin

import nitpick_chan.dataset as gp


class FakeTokenizer:
    def __call__(self, text, truncation=None, max_length=77, add_special_tokens=True):
        toks = str(text).split()
        if truncation and max_length:
            toks = toks[:max_length]
        return {"input_ids": toks}

    def encode(self, text, add_special_tokens=True):
        return str(text).split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(x) for x in ids)


def _img(path, seed=0, size=(24, 24), png_text=None):
    arr = np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr)
    if png_text is not None:
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps(png_text))
        im.save(path, pnginfo=info)
    else:
        im.save(path)


def _comfy_workflow(prompt_text):
    return {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "negative"}},
    }


def _make_tiered(root, tiers, seed_base=0):
    for t, n in tiers.items():
        d = root / f"{t} tier"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            _img(d / f"t{t}_{i}.png", seed=seed_base + t * 100 + i)


def test_truncate_prompt_clip():
    tok = FakeTokenizer()
    text = " ".join(f"word{i}" for i in range(20))
    out = gp.truncate_prompt_clip(text, tok, max_length=5)
    assert out == "word0 word1 word2 word3 word4"
    assert gp.truncate_prompt_clip("", tok) == gp.common.GENERIC_PROMPT
    assert gp.truncate_prompt_clip(gp.common.GENERIC_PROMPT, tok) == gp.common.GENERIC_PROMPT


def test_coverage_pairs_cover_all_images():
    tiers = {0: [object() for _ in range(7)], 1: [object() for _ in range(2)], 2: [object() for _ in range(1)]}
    import random
    pairs = gp._v2_coverage_pairs(tiers, random.Random(1))
    used = set()
    for tb, ib, tw, iw in pairs:
        assert tb > tw
        used.add((tb, ib))
        used.add((tw, iw))
    expected = {(t, i) for t, imgs in tiers.items() for i in range(len(imgs))}
    assert used == expected
    assert len(pairs) == len(set(pairs))
    assert len(pairs) <= gp._v2_min_cover([len(v) for v in tiers.values()]) + 1


def test_sample_scene_pairs_no_duplicates_full_raw():
    tiers = {0: [object() for _ in range(3)], 1: [object() for _ in range(2)], 2: [object() for _ in range(1)]}
    import random
    raw = 3 * 2 + 3 * 1 + 2 * 1
    pairs = gp._v2_sample_scene_pairs(tiers, raw, random.Random(3), hard_negative_ratio=0.6)
    assert len(pairs) == raw
    assert len(set(pairs)) == raw
    for tb, ib, tw, iw in pairs:
        assert tb > tw
    used = {(t, i) for t, imgs in tiers.items() for i in range(len(imgs))}
    covered = {(tb, ib) for tb, ib, _, _ in pairs} | {(tw, iw) for _, _, tw, iw in pairs}
    assert covered == used


def test_sample_scene_pairs_hard_negative_share():
    import random
    tiers = {0: [object() for _ in range(20)], 1: [object() for _ in range(20)], 2: [object() for _ in range(20)]}
    pairs = gp._v2_sample_scene_pairs(tiers, 100, random.Random(4), hard_negative_ratio=0.6)
    assert len(pairs) == 100
    gap1 = sum(1 for tb, _, tw, _ in pairs if tb - tw == 1)
    assert gap1 >= 50


def test_allocate_quotas_weighted_and_capped():
    items = [
        {"raw_pairs": 1000, "weight": 1.0, "min_cover": 1},
        {"raw_pairs": 1000, "weight": 5.0, "min_cover": 1},
        {"raw_pairs": 50, "weight": 2.0, "min_cover": 1},
    ]
    q = gp._v2_allocate_quotas(items, 1000, floor=10)
    assert sum(q) == 1000
    assert q[0] >= 10 and q[1] >= 10 and q[2] == 50
    assert q[1] > q[0]


def test_generate_pairs_from_folders(tmp_path):
    # Line 0: folder without tiers (skipped)
    old = tmp_path / "old_entry"
    old.mkdir()
    _img(old / "0.png", seed=1)

    # Line 1: entry with one nested scene and duplicate tier + root/tif noise
    entry_a = tmp_path / "100"
    scene_a = entry_a / "SceneA"
    _make_tiered(scene_a, {0: 3, 1: 2, 2: 2}, seed_base=10)
    # duplicate tier folder merged (same tier 1)
    _img(scene_a / "1 extra" / "extra.png", seed=99)
    # root image and tif are ignored
    _img(scene_a / "root.png", seed=5)
    _img(scene_a / "3 tif" / "no.tif", seed=6)
    # corrupt image
    (scene_a / "2 tier" / "bad.png").write_bytes(b"broken")

    # Line 2: entry itself is a scene (tiers directly inside), with a long prompt metadata
    entry_b = tmp_path / "200"
    long_prompt = " ".join(f"tok{i}" for i in range(120))
    _img(entry_b / "0 norm" / "a.png", seed=20, png_text=_comfy_workflow(long_prompt))
    _img(entry_b / "0 norm" / "b.png", seed=21)
    _img(entry_b / "1 best" / "c.png", seed=22)
    _img(entry_b / "1 best" / "d.png", seed=23)
    _img(entry_b / "2 bestest" / "e.png", seed=24)
    _img(entry_b / "2 bestest" / "f.png", seed=25)

    # Line 3: newest nested scene with duplicate image content across tiers (dedup check)
    entry_c = tmp_path / "300"
    scene_c = entry_c / "Group" / "SceneC"
    _make_tiered(scene_c, {1: 2, 2: 2, 3: 1}, seed_base=30)
    dup_src = scene_c / "1 tier" / "t1_0.png"
    dup_dst = scene_c / "3 tier" / "dup.png"
    dup_dst.write_bytes(dup_src.read_bytes())

    folders_file = tmp_path / "folders.txt"
    folders_file.write_text("\n".join([
        str(old), str(entry_a), str(entry_b), str(entry_c),
    ]), encoding="utf-8")

    train, val = gp.generate_pairs_from_folders(
        folders_file, tmp_path / "out" / "pairs.csv",
        train_pairs=200, val_pairs=40, seed=7, workers=2,
        min_pairs_per_scene=5, hard_negative_ratio=0.6, val_scene_ratio=0.3,
        prompt_tokenizer=FakeTokenizer(), verbose=False,
    )
    assert len(train) + len(val) > 0
    assert list(train.columns) == gp.V2_COLUMNS
    assert list(val.columns) == gp.V2_COLUMNS
    # Outputs exist
    for suffix in ("_train.csv", "_val.csv", "_scenes_manifest.json", "_dataset_stats.json"):
        assert (tmp_path / "out" / f"pairs{suffix}").exists()
    stats = json.loads((tmp_path / "out" / "pairs_dataset_stats.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "out" / "pairs_scenes_manifest.json").read_text(encoding="utf-8"))
    assert stats["total_lines"] == 4
    assert stats["lines_skipped_by_reason"].get("no_tier_directories", 0) == 1
    assert stats["overlap_checks"]["image_hash_overlap_train_val"] == 0
    assert stats["overlap_checks"]["prompt_hash_overlap_train_val_non_generic"] == 0
    assert stats["duplicate_pairs"]["train_unordered"] == 0
    assert stats["duplicate_pairs"]["val_unordered"] == 0
    assert any(t in ("L001_100/SceneA", "L002_200", "L003_300/Group/SceneC") for t in train["subject"])

    # No scene in both splits
    assert set(train["subject"]).isdisjoint(set(val["subject"]))
    # No duplicate unordered pairs in final data
    for df in (train, val):
        if len(df):
            lo = df[["img_a", "img_b"]].min(axis=1)
            hi = df[["img_a", "img_b"]].max(axis=1)
            assert not pd.DataFrame({"lo": lo, "hi": hi}).duplicated().any()
            assert (df["tier_a"] > df["tier_b"]).all()
            assert (df["tier_gap"] == df["tier_a"] - df["tier_b"]).all()
    # Root images, tif and corrupt skipped
    all_files = set(train["img_a"]) | set(train["img_b"]) | set(val["img_a"]) | set(val["img_b"])
    assert not any(f.endswith("root.png") or f.endswith(".tif") or f.endswith("bad.png") for f in all_files)
    # Prompt truncation to <=77 whitespace tokens and fallback generic
    prompts = list(train["prompt_a"]) + list(train["prompt_b"]) + list(val["prompt_a"]) + list(val["prompt_b"])
    assert all(len(p.split()) <= 77 for p in prompts)
    assert gp.common.GENERIC_PROMPT in prompts
    # Recency weights: newest entry weight > oldest usable entry weight
    w_by_rank = manifest["scenes"]
    weights = {s["source_line"]: s["weight"] for s in w_by_rank}
    assert weights[3] > weights[1]
    # Manifest has required fields
    for sc in manifest["scenes"]:
        for key in ("subject", "source_line", "folder_id", "recency_rank", "weight", "recency_band",
                    "split", "tiers", "images", "quota", "pairs", "covered_images"):
            assert key in sc
    # Prompt coverage recorded
    assert stats["generic_prompt_images"] >= 1


def test_parse_args_v2_flags(tmp_path):
    args = gp.parse_args(["--folders-file", "list.txt", "--output", "out.csv", "--train-pairs", "1000",
                          "--val-pairs", "100", "--min-pairs-per-scene", "5", "--hard-negative-ratio", "0.5",
                          "--val-scene-ratio", "0.2"])
    assert args.folders_file.name == "list.txt"
    assert args.base_dir is None
    assert args.train_pairs == 1000
    assert args.val_pairs == 100
    assert args.min_pairs_per_scene == 5
    assert args.hard_negative_ratio == 0.5
    assert args.val_scene_ratio == 0.2


def test_main_v2_mode(tmp_path, monkeypatch):
    entry = tmp_path / "10"
    _make_tiered(entry / "S", {1: 2, 2: 2}, seed_base=1)
    folders = tmp_path / "f.txt"
    folders.write_text(str(entry), encoding="utf-8")
    out = tmp_path / "res.csv"
    monkeypatch.setattr(gp, "_v2_load_prompt_tokenizer", lambda: FakeTokenizer())
    rc = gp.main(["--folders-file", str(folders), "--output", str(out), "--train-pairs", "10", "--val-pairs", "2",
                  "--min-pairs-per-scene", "1", "--workers", "1"])
    assert rc == 0
    assert (tmp_path / "res_train.csv").exists()
    assert (tmp_path / "res_val.csv").exists()


def test_main_requires_input():
    assert gp.main([]) == 1
