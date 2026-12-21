import numpy as np
import pandas as pd
import pytest
from PIL import Image

import nitpick_chan.dataset as gp


def _make_dataset(tmp_path, subjects=None, tiers=(0, 1, 2), per_tier=2):
    subjects = subjects or ["S1", "S2"]
    labels = {0: "0 norm", 1: "1 best", 2: "2 best"}
    for subj in subjects:
        for tier in tiers:
            d = tmp_path / subj / labels.get(tier, f"{tier} tier")
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_tier):
                Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(d / f"{subj}_{tier}_{i}.png")
    return tmp_path


def test_discover_subject_dirs_fallback_base(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    # Base dir itself contains tiers -> fallback should return base dir.
    subjects = gp.discover_subject_dirs(tmp_path / "S1")
    assert len(subjects) == 1
    assert subjects[0].name == "S1"


def test_collect_tiers_merge(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    dup = tmp_path / "S1" / "1 bestest"
    dup.mkdir()
    Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(dup / "dup.png")
    tiers = gp.collect_tiers(tmp_path / "S1")
    assert 1 in tiers
    assert len(tiers[1]) == 3


def test_sample_pairs_cap(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1), per_tier=10)
    tiers = gp.collect_tiers(tmp_path / "S1")
    import random
    rng = random.Random(1)
    pairs = gp._sample_pairs(tiers, 5, rng)
    assert len(pairs) == 5
    assert all(better > worse for better, worse, _, _ in pairs)


def test_sample_pairs_full(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1), per_tier=2)
    tiers = gp.collect_tiers(tmp_path / "S1")
    import random
    rng = random.Random(1)
    pairs = gp._sample_pairs(tiers, 100, rng)
    assert len(pairs) == 4


def test_build_pairs_for_subject(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    tiers = gp.collect_tiers(tmp_path / "S1")
    prompts = {img: "p" for imgs in tiers.values() for img in imgs}
    import random
    rng = random.Random(1)
    pairs = gp._build_pairs_for_subject(tmp_path / "S1", tiers, prompts, 100, rng)
    assert len(pairs) > 0
    assert all(p["label"] == 1.0 for p in pairs)
    assert all(p["prompt_a"] == "p" for p in pairs)


def test_extract_prompts_for_images(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    imgs = [p for p in tmp_path.rglob("*.png")]
    prompts = gp._extract_prompts_for_images(imgs, 2, "positive")
    assert len(prompts) == len(imgs)
    assert all(p == gp.common.GENERIC_PROMPT for p in prompts.values())


def test_generate_pairs_subject_split(tmp_path):
    _make_dataset(tmp_path)
    train, val = gp.generate_pairs(tmp_path, tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.1, split_by="subject", seed=1)
    assert len(train) > 0 and len(val) > 0
    assert set(train["subject"]) & set(val["subject"]) == set()
    assert (tmp_path / "out_train.csv").exists()
    assert (tmp_path / "out_val.csv").exists()


def test_generate_pairs_image_split_no_leak(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1), per_tier=3)
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.2, split_by="image", seed=2)
    assert len(val) > 0
    train_files = set(train["img_a"]) | set(train["img_b"])
    val_files = set(val["img_a"]) | set(val["img_b"])
    assert train_files.isdisjoint(val_files)


def test_generate_pairs_pair_split(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1), per_tier=2)
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.25, split_by="pair", seed=3)
    assert len(train) > 0 and len(val) > 0


def test_generate_pairs_val_ratio_zero(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.0, split_by="subject", seed=2)
    assert len(train) > 0
    assert len(val) == 0


def test_generate_pairs_output_without_csv_suffix(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    gp.generate_pairs(tmp_path / "S1", tmp_path / "dataset", max_pairs_per_subject=100, val_ratio=0.1, split_by="image", seed=2)
    assert (tmp_path / "dataset_train.csv").exists()
    assert (tmp_path / "dataset_val.csv").exists()
    assert not (tmp_path / "dataset").exists()


def test_generate_pairs_cap(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1), per_tier=10)
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=5, val_ratio=0.0, split_by="subject", seed=2)
    assert len(train) <= 5


def test_generate_pairs_corrupt_skipped(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    bad = tmp_path / "S1" / "1 best" / "bad.png"
    bad.write_bytes(b"not an image")
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.0, split_by="subject", seed=2)
    files = set(train["img_a"]) | set(train["img_b"])
    assert str(bad) not in files


def test_generate_pairs_prompt_extraction(tmp_path):
    from PIL import PngImagePlugin
    import json
    d = tmp_path / "S1" / "1 best"
    d.mkdir(parents=True)
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "good prompt"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad prompt"}},
    }
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(data))
    Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(d / "a.png", pnginfo=info)
    d0 = tmp_path / "S1" / "0 norm"
    d0.mkdir()
    Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(d0 / "b.png")
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.0, split_by="subject", seed=2)
    assert len(train) == 1
    assert train["prompt_a"].iloc[0] == "good prompt"
    assert train["prompt_b"].iloc[0] == gp.common.GENERIC_PROMPT


def test_generate_pairs_no_valid_structure(tmp_path):
    train, val = gp.generate_pairs(tmp_path, tmp_path / "out.csv")
    assert train.empty and val.empty


def test_generate_pairs_single_subject_val_fallback(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1, 2), per_tier=2)
    train, val = gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", max_pairs_per_subject=100, val_ratio=0.1, split_by="subject", seed=2)
    assert len(train) > 0
    assert len(val) > 0


def test_generate_pairs_unknown_split(tmp_path):
    _make_dataset(tmp_path, subjects=["S1"], tiers=(0, 1))
    with pytest.raises(ValueError):
        gp.generate_pairs(tmp_path / "S1", tmp_path / "out.csv", split_by="nope")


def test_parse_args():
    args = gp.parse_args(["dir", "--output", "out.csv", "--val-ratio", "0.2", "--split-by", "image", "--seed", "7"])
    assert args.base_dir.name == "dir"
    assert args.val_ratio == 0.2
    assert args.split_by == "image"
    assert args.seed == 7
