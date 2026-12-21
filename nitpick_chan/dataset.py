#!/usr/bin/env python3
"""
Dataset converter: hierarchical folders -> pairwise preference CSV.

- Prompt extraction uses nitpick_chan.common (ComfyUI API/UI, A1111, EXIF).
- Output paths handled with Path (works without .csv suffix).
- Train/val split by subject (default), image, or pair; seed for reproducibility.
- Duplicate tier folders with the same leading number are merged.
- Pair generation sampled directly when raw combinations exceed cap.
- Corrupt/unreadable images skipped with warning.
- Parallel prompt extraction; val-ratio 0 supported.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import nitpick_chan.common as common


def discover_subject_dirs(base_dir: Path) -> List[Path]:
    subjects: List[Path] = []
    for item in base_dir.iterdir():
        if item.is_dir():
            has_tiers = any(common.parse_tier(sub.name) != -1 for sub in item.iterdir() if sub.is_dir())
            if has_tiers:
                subjects.append(item)
    if not subjects:
        if any(common.parse_tier(sub.name) != -1 for sub in base_dir.iterdir() if sub.is_dir()):
            subjects.append(base_dir)
    return sorted(subjects)


def collect_tiers(subject_dir: Path) -> Dict[int, List[Path]]:
    """Collect tier -> images, merging folders that share the same leading number."""
    tiers: Dict[int, List[Path]] = {}
    for sub in sorted(subject_dir.iterdir()):
        if not sub.is_dir():
            continue
        tier = common.parse_tier(sub.name)
        if tier == -1:
            continue
        imgs = sorted([f for f in sub.iterdir() if f.is_file() and common.is_image_file(f)])
        if tier in tiers:
            print(f"  [Warn] duplicate tier {tier} folders merged: {sub.name}", file=sys.stderr)
            tiers[tier].extend(imgs)
        else:
            tiers[tier] = imgs
    return tiers


def _sample_pairs(tiers: Dict[int, List[Path]], cap: int, rng: random.Random) -> List[Tuple[int, int, Path, Path]]:
    """Sample (better_tier, worse_tier, better_img, worse_img) pairs without materializing all combos."""
    tier_keys = sorted(tiers.keys())
    tier_pairs: List[Tuple[int, int, int]] = []
    total = 0
    for better in tier_keys:
        for worse in tier_keys:
            if better <= worse:
                continue
            count = len(tiers[better]) * len(tiers[worse])
            tier_pairs.append((better, worse, count))
            total += count
    if total == 0:
        return []

    if total <= cap:
        pairs: List[Tuple[int, int, Path, Path]] = []
        for better, worse, _ in tier_pairs:
            for b_img in tiers[better]:
                for w_img in tiers[worse]:
                    pairs.append((better, worse, b_img, w_img))
        rng.shuffle(pairs)
        return pairs

    pairs = []
    weights = [count for _, _, count in tier_pairs]
    for _ in range(cap):
        choice = rng.choices(range(len(tier_pairs)), weights=weights, k=1)[0]
        better, worse, _ = tier_pairs[choice]
        b_img = rng.choice(tiers[better])
        w_img = rng.choice(tiers[worse])
        pairs.append((better, worse, b_img, w_img))
    return pairs


def _build_pairs_for_subject(
    subject_dir: Path,
    tiers: Dict[int, List[Path]],
    prompts_by_file: Dict[Path, str],
    cap: int,
    rng: random.Random,
    allowed_images: Dict[int, List[Path]] = None,
) -> List[Dict]:
    effective_tiers = tiers if allowed_images is None else allowed_images
    sampled = _sample_pairs(effective_tiers, cap, rng)
    pairs: List[Dict] = []
    for better, worse, b_img, w_img in sampled:
        pairs.append({
            "img_a": str(b_img),
            "img_b": str(w_img),
            "prompt_a": prompts_by_file.get(b_img, common.GENERIC_PROMPT),
            "prompt_b": prompts_by_file.get(w_img, common.GENERIC_PROMPT),
            "label": 1.0,
            "subject": subject_dir.name,
            "tier_a": better,
            "tier_b": worse,
        })
    return pairs


def _prompt_for_file(img: Path, mode: str = "positive") -> str:
    prompt = common.extract_prompt_from_image(img, mode)
    return prompt if prompt.strip() else common.GENERIC_PROMPT


def _extract_prompts_for_images(images: List[Path], workers: int, mode: str) -> Dict[Path, str]:
    prompts: Dict[Path, str] = {}
    if not images:
        return prompts
    _, extracted = common.extract_prompts_parallel(images, max_workers=workers, mode=mode)
    for img, prompt in zip(images, extracted):
        prompts[img] = prompt if prompt.strip() else common.GENERIC_PROMPT
    return prompts


def generate_pairs(
    base_dir: Path,
    output_csv: Path,
    max_pairs_per_subject: int = 10000,
    val_ratio: float = 0.1,
    split_by: str = "subject",
    seed: int = 42,
    workers: int = 8,
    prompt_mode: str = "positive",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_dir = Path(base_dir).resolve()
    if not base_dir.is_dir():
        print(f"Error: {base_dir} is not a directory.", file=sys.stderr)
        return pd.DataFrame(), pd.DataFrame()

    subject_dirs = discover_subject_dirs(base_dir)
    if not subject_dirs:
        print("No valid tiered folder structure found. Expected directories starting with a number.", file=sys.stderr)
        return pd.DataFrame(), pd.DataFrame()

    rng = random.Random(seed)
    print(f"Found {len(subject_dirs)} subject(s) to process.\n")

    subject_tiers: Dict[str, Dict[int, List[Path]]] = {}
    all_images: List[Path] = []
    for subject_dir in subject_dirs:
        tiers = collect_tiers(subject_dir)
        if len(tiers) < 2:
            print(f"  Skipped {subject_dir.name}: needs at least 2 numbered folders to form pairs.")
            continue
        subject_tiers[subject_dir.name] = tiers
        for imgs in tiers.values():
            all_images.extend(imgs)

    if not subject_tiers:
        print("No pairs generated.")
        return pd.DataFrame(), pd.DataFrame()

    # Inspect images once: metadata extraction + integrity check.
    print("Inspecting images and extracting prompts...")
    inspected = common.inspect_images_parallel(all_images, max_workers=workers, mode=prompt_mode)
    prompts_by_file: Dict[Path, str] = {}
    valid_images: Dict[Path, bool] = {}
    corrupt: List[Path] = []
    for img, (valid, prompt) in zip(all_images, inspected):
        valid_images[img] = valid
        prompts_by_file[img] = prompt if prompt.strip() else common.GENERIC_PROMPT
        if not valid:
            corrupt.append(img)
    if corrupt:
        print(f"[Warn] Skipping {len(corrupt)} unreadable/corrupt image(s): {', '.join(p.name for p in corrupt[:5])}", file=sys.stderr)

    for name, tiers in subject_tiers.items():
        for tier, imgs in list(tiers.items()):
            tiers[tier] = [img for img in imgs if valid_images.get(img, False)]
        subject_tiers[name] = {t: imgs for t, imgs in tiers.items() if imgs}

    val_ratio = max(0.0, min(1.0, float(val_ratio)))
    if split_by not in ("subject", "image", "pair"):
        raise ValueError(f"Unknown split_by: {split_by}")

    train_pairs: List[Dict] = []
    val_pairs: List[Dict] = []

    if split_by == "subject":
        subject_names = sorted(subject_tiers.keys())
        rng.shuffle(subject_names)
        val_subjects: List[str] = []
        train_subjects: List[str] = []
        if val_ratio > 0 and len(subject_names) >= 2:
            total_pairs_estimate = sum(
                len(_sample_pairs(subject_tiers[name], max_pairs_per_subject, rng))
                for name in subject_names
            )
            target_val = max(1, int(total_pairs_estimate * val_ratio))
            val_count = 0
            for name in subject_names:
                if val_count >= target_val:
                    train_subjects.append(name)
                    continue
                val_subjects.append(name)
                val_count += len(_sample_pairs(subject_tiers[name], max_pairs_per_subject, rng))
            if not val_subjects:
                val_subjects.append(subject_names[0])
                train_subjects = subject_names[1:]
        else:
            train_subjects = subject_names

        for name in train_subjects:
            train_pairs.extend(_build_pairs_for_subject(
                base_dir / name if name != base_dir.name else base_dir,
                subject_tiers[name], prompts_by_file, max_pairs_per_subject, rng,
            ))
        for name in val_subjects:
            val_pairs.extend(_build_pairs_for_subject(
                base_dir / name if name != base_dir.name else base_dir,
                subject_tiers[name], prompts_by_file, max_pairs_per_subject, rng,
            ))

        if val_ratio > 0 and not val_pairs:
            split_by = "image"

    if split_by == "image":
        for name, tiers in subject_tiers.items():
            train_tiers: Dict[int, List[Path]] = {}
            val_tiers: Dict[int, List[Path]] = {}
            for tier, imgs in tiers.items():
                shuffled = list(imgs)
                rng.shuffle(shuffled)
                n_val = max(1, int(len(shuffled) * val_ratio)) if val_ratio > 0 and len(shuffled) > 1 else 0
                val_tiers[tier] = shuffled[:n_val]
                train_tiers[tier] = shuffled[n_val:]
            train_tiers = {t: imgs for t, imgs in train_tiers.items() if imgs}
            val_tiers = {t: imgs for t, imgs in val_tiers.items() if imgs}
            subject_dir = base_dir / name if name != base_dir.name else base_dir
            train_pairs.extend(_build_pairs_for_subject(subject_dir, tiers, prompts_by_file, max_pairs_per_subject, rng, allowed_images=train_tiers))
            if val_ratio > 0 and len(val_tiers) >= 2:
                val_pairs.extend(_build_pairs_for_subject(subject_dir, tiers, prompts_by_file, max_pairs_per_subject, rng, allowed_images=val_tiers))

    if split_by == "pair":
        all_pairs: List[Dict] = []
        for name, tiers in subject_tiers.items():
            subject_dir = base_dir / name if name != base_dir.name else base_dir
            all_pairs.extend(_build_pairs_for_subject(subject_dir, tiers, prompts_by_file, max_pairs_per_subject, rng))
        rng.shuffle(all_pairs)
        val_size = max(1, int(len(all_pairs) * val_ratio)) if val_ratio > 0 and len(all_pairs) > 1 else 0
        val_pairs = all_pairs[:val_size]
        train_pairs = all_pairs[val_size:]

    if not train_pairs and not val_pairs:
        print("No pairs generated.")
        return pd.DataFrame(), pd.DataFrame()

    train_df = pd.DataFrame(train_pairs)
    val_df = pd.DataFrame(val_pairs)

    output_csv = Path(output_csv)
    if output_csv.suffix.lower() == ".csv":
        base_name = output_csv.with_suffix("")
    else:
        base_name = output_csv
    train_path = Path(str(base_name) + "_train.csv")
    val_path = Path(str(base_name) + "_val.csv")
    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")

    if verbose:
        print("\nDataset ready!")
        print(f"  Train: {len(train_df):>6} pairs -> {train_path}")
        print(f"  Val:   {len(val_df):>6} pairs -> {val_path}")
        print(f"  Ratio: {val_ratio:.0%} validation | split_by={split_by} | seed={seed}")
        if corrupt:
            print(f"  Skipped corrupt images: {len(corrupt)}")
    return train_df, val_df


# ---------------------------------------------------------------------------
# v2: folder-list mode with scenes, recency weights, coverage and split stats
# ---------------------------------------------------------------------------

V2_SKIP_EXTS = {".tif", ".tiff"}
V2_IMAGE_EXTS = {ext for ext in common.IMAGE_EXTS if ext not in V2_SKIP_EXTS}
V2_COLUMNS = [
    "img_a", "img_b", "prompt_a", "prompt_b", "label", "subject", "source_line",
    "folder_id", "tier_a", "tier_b", "tier_gap", "recency_rank", "recency_band",
    "sample_weight", "img_a_hash", "img_b_hash", "prompt_a_hash", "prompt_b_hash",
]


def _v2_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _v2_sha256_text(text: str) -> str:
    return _v2_sha256_bytes(text.encode("utf-8"))


def _v2_sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _v2_load_prompt_tokenizer() -> Any:
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None
    for local_only in (True, False):
        try:
            return AutoTokenizer.from_pretrained("yuvalkirstain/PickScore_v1", local_files_only=local_only)
        except Exception:
            continue
    return None


def truncate_prompt_clip(text: str, tokenizer: Any, max_length: int = 77) -> str:
    """Truncate a prompt to the CLIP token budget; generic fallback for empty text."""
    if not text or not text.strip():
        return common.GENERIC_PROMPT
    if text == common.GENERIC_PROMPT:
        return text
    if tokenizer is not None:
        try:
            try:
                enc = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)
                ids = list(enc["input_ids"])
            except TypeError:
                ids = list(tokenizer.encode(text, add_special_tokens=True))[:max_length]
            ids = ids[:max_length]
            decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
            return decoded if decoded else common.GENERIC_PROMPT
        except Exception:
            pass
    return text[: max_length * 6].strip() or common.GENERIC_PROMPT


def _v2_discover_entry_scenes(entry_dir: Path, line_index: int, folder_id: str) -> Tuple[List[Dict[str, Any]], int]:
    """Find tiered scenes inside one listed directory (up to tier depth 3)."""
    found: Dict[Path, Dict[int, List[Path]]] = {}
    duplicate_tier_folders = 0

    def walk(current: Path, depth: int) -> None:
        nonlocal duplicate_tier_folders
        try:
            children = sorted(current.iterdir())
        except OSError:
            return
        for child in children:
            if not child.is_dir():
                continue
            tier = common.parse_tier(child.name)
            if tier != -1:
                parent = child.parent
                tiers = found.setdefault(parent, {})
                try:
                    imgs = sorted(
                        f for f in child.iterdir()
                        if f.is_file() and f.suffix.lower() in V2_IMAGE_EXTS
                    )
                except OSError:
                    imgs = []
                if tier in tiers:
                    duplicate_tier_folders += 1
                    tiers[tier].extend(imgs)
                else:
                    tiers[tier] = imgs
            elif depth < 2:
                walk(child, depth + 1)

    walk(entry_dir, 0)
    scenes: List[Dict[str, Any]] = []
    for parent, tiers in found.items():
        rel = parent.relative_to(entry_dir)
        rel_str = rel.as_posix() if str(rel) != "." else ""
        subject = f"L{line_index:03d}_{folder_id}" + (f"/{rel_str}" if rel_str else "")
        scenes.append({
            "subject": subject,
            "scene_dir": parent,
            "tiers": tiers,
            "source_line": line_index,
            "folder_id": folder_id,
        })
    return scenes, duplicate_tier_folders


def _v2_min_cover(counts: List[int]) -> int:
    if not counts:
        return 0
    n = sum(counts)
    if n <= 1:
        return 0
    return max(max(counts), (n + 1) // 2)


def _v2_allocate_quotas(items: List[Dict[str, Any]], target: int, floor: int, min_cover_key: str = "min_cover") -> List[int]:
    """Allocate pair budgets proportional to weight with a per-scene floor and raw caps."""
    n = len(items)
    if n == 0 or target <= 0:
        return [0] * n
    caps = [max(0, int(it["raw_pairs"])) for it in items]
    weights = [max(0.0, float(it["weight"])) for it in items]
    bases = [min(caps[i], max(1, int(floor), int(items[i].get(min_cover_key, 0)))) for i in range(n)]
    total_base = sum(bases)
    if total_base > target:
        if total_base > 0:
            bases = [max(1, int(target * b / total_base)) if caps[i] > 0 else 0 for i, b in enumerate(bases)]
            bases = [min(bases[i], caps[i]) for i in range(n)]
        total_base = sum(bases)
    q = [float(b) for b in bases]
    remaining = float(target - total_base)
    active = [i for i in range(n) if q[i] < caps[i] - 1e-9]
    while remaining > 1e-9 and active:
        wsum = sum(weights[i] for i in active)
        if wsum <= 0:
            wsum = sum(1.0 for _ in active)
            active_weights = {i: 1.0 for i in active}
        else:
            active_weights = {i: weights[i] for i in active}
        used = 0.0
        new_active = []
        for i in active:
            room = caps[i] - q[i]
            add = remaining * active_weights[i] / wsum
            take = min(room, add)
            q[i] += take
            used += take
            if q[i] < caps[i] - 1e-9:
                new_active.append(i)
        if used <= 1e-9:
            break
        remaining -= used
        active = new_active
    ints = [int(math.floor(x + 1e-9)) for x in q]
    ints = [min(ints[i], caps[i]) for i in range(n)]
    residual = target - sum(ints)
    if residual > 0:
        order = sorted(range(n), key=lambda i: (q[i] - math.floor(q[i] + 1e-9)), reverse=True)
        for i in order:
            if residual <= 0:
                break
            if ints[i] < caps[i]:
                ints[i] += 1
                residual -= 1
        if residual > 0:
            for i in sorted(range(n), key=lambda i: weights[i], reverse=True):
                while residual > 0 and ints[i] < caps[i]:
                    ints[i] += 1
                    residual -= 1
                if residual <= 0:
                    break
    elif residual < 0:
        for i in sorted(range(n), key=lambda i: ints[i], reverse=True):
            while residual < 0 and ints[i] > 0:
                ints[i] -= 1
                residual += 1
            if residual >= 0:
                break
    return ints


def _v2_orient_pair(t1: int, i1: int, t2: int, i2: int) -> Tuple[int, int, int, int]:
    if t1 > t2:
        return t1, i1, t2, i2
    if t2 > t1:
        return t2, i2, t1, i1
    raise ValueError("pair requires different tiers")


def _v2_coverage_pairs(tiers: Dict[int, List[Any]], rng: random.Random) -> List[Tuple[int, int, int, int]]:
    """Pairs covering every image at least once with ~min_cover count."""
    keys = sorted(tiers.keys())
    if len(keys) < 2:
        return []
    counts = {t: len(tiers[t]) for t in keys}
    n = sum(counts.values())
    if n <= 1:
        return []
    big = max(keys, key=lambda t: counts[t])
    pairs: List[Tuple[int, int, int, int]] = []
    seen = set()

    def add(t1, i1, t2, i2):
        key = _v2_orient_pair(t1, i1, t2, i2)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    if counts[big] * 2 > n:
        others = [(t, i) for t in keys if t != big for i in range(counts[t])]
        for i in range(counts[big]):
            ot, oi = others[i % len(others)]
            add(big, i, ot, oi)
    else:
        avail = {t: list(range(counts[t])) for t in keys}
        total_left = n
        while total_left > 1:
            nonempty = sorted([t for t in keys if avail[t]], key=lambda t: len(avail[t]), reverse=True)
            if len(nonempty) < 2:
                break
            t1, t2 = nonempty[0], nonempty[1]
            i1 = avail[t1].pop(rng.randrange(len(avail[t1])))
            i2 = avail[t2].pop(rng.randrange(len(avail[t2])))
            add(t1, i1, t2, i2)
            total_left -= 2
        leftovers = [(t, avail[t][0]) for t in keys if avail[t]]
        if leftovers:
            t1, i1 = leftovers[0]
            others = [t for t in keys if t != t1]
            t2 = rng.choice(others)
            i2 = rng.randrange(counts[t2])
            add(t1, i1, t2, i2)
    return pairs


def _v2_sample_tier_pairs(
    tier_pairs: List[Tuple[int, int, int]],
    count: int,
    tiers: Dict[int, List[Any]],
    selected: set,
    rng: random.Random,
) -> List[Tuple[int, int, int, int]]:
    """Sample unique oriented pairs uniformly over tier-pair products, avoiding selected."""
    if count <= 0 or not tier_pairs:
        return []
    total = sum(p for _, _, p in tier_pairs)
    if total <= 0:
        return []
    out: List[Tuple[int, int, int, int]] = []
    if total <= max(2000, 5 * (count + len(selected))):
        combos = []
        for tb, tw, _ in tier_pairs:
            for ib in range(len(tiers[tb])):
                for iw in range(len(tiers[tw])):
                    key = (tb, ib, tw, iw)
                    if key not in selected:
                        combos.append(key)
        rng.shuffle(combos)
        take = combos[:count]
        for key in take:
            selected.add(key)
            out.append(key)
        return out
    cum = []
    acc = 0
    for _, _, p in tier_pairs:
        acc += p
        cum.append(acc)
    import bisect
    attempts = 0
    max_attempts = max(1000, count * 50 + 1000)
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        idx = bisect.bisect_right(cum, rng.randrange(total))
        tb, tw, _ = tier_pairs[idx]
        ib = rng.randrange(len(tiers[tb]))
        iw = rng.randrange(len(tiers[tw]))
        key = (tb, ib, tw, iw)
        if key in selected:
            continue
        selected.add(key)
        out.append(key)
    if len(out) < count:
        for tb, tw, _ in tier_pairs:
            for ib in range(len(tiers[tb])):
                for iw in range(len(tiers[tw])):
                    if len(out) >= count:
                        return out
                    key = (tb, ib, tw, iw)
                    if key not in selected:
                        selected.add(key)
                        out.append(key)
    return out


def _v2_sample_scene_pairs(
    tiers: Dict[int, List[Any]],
    quota: int,
    rng: random.Random,
    hard_negative_ratio: float = 0.6,
) -> List[Tuple[int, int, int, int]]:
    keys = sorted(t for t in tiers.keys() if len(tiers[t]) > 0)
    if len(keys) < 2 or quota <= 0:
        return []
    tier_pairs = []
    raw_total = 0
    for i, tb in enumerate(keys):
        for tw in keys[:i]:
            prod = len(tiers[tb]) * len(tiers[tw])
            if prod > 0:
                tier_pairs.append((tb, tw, prod))
                raw_total += prod
    effective = min(int(quota), raw_total)
    if effective <= 0:
        return []
    selected: set = set()
    coverage = _v2_coverage_pairs(tiers, rng)
    pairs = []
    for key in coverage[:effective]:
        if key not in selected:
            selected.add(key)
            pairs.append(key)
    existing_gap1 = sum(1 for tb, _, tw, _ in pairs if tb - tw == 1)
    gap1_pairs = [(tb, tw, p) for tb, tw, p in tier_pairs if tb - tw == 1]
    target_gap1 = int(round(max(0.0, min(1.0, hard_negative_ratio)) * effective))
    need_gap1 = max(0, target_gap1 - existing_gap1)
    if need_gap1 > 0 and gap1_pairs:
        added = _v2_sample_tier_pairs(gap1_pairs, need_gap1, tiers, selected, rng)
        pairs.extend(added)
    remaining = effective - len(pairs)
    if remaining > 0:
        added = _v2_sample_tier_pairs(tier_pairs, remaining, tiers, selected, rng)
        pairs.extend(added)
    return pairs


def _v2_union_find_scenes(scenes: List[Dict[str, Any]], generic_hash: str) -> List[List[int]]:
    """Group scenes that share any non-generic full prompt hash (or image hash)."""
    parent = list(range(len(scenes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    owners: Dict[str, int] = {}
    for idx, scene in enumerate(scenes):
        hashes = set()
        for recs in scene["tiers"].values():
            for rec in recs:
                if rec["full_prompt_hash"] != generic_hash:
                    hashes.add("P:" + rec["full_prompt_hash"])
                hashes.add("I:" + rec["hash"])
        for h in hashes:
            if h in owners:
                union(idx, owners[h])
            else:
                owners[h] = idx
    groups: Dict[int, List[int]] = {}
    for i in range(len(scenes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _v2_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_pairs_from_folders(
    folders_file: Path,
    output_base: Path,
    train_pairs: int = 80000,
    val_pairs: int = 8000,
    seed: int = 42,
    workers: int = 8,
    prompt_mode: str = "positive",
    min_pairs_per_scene: int = 120,
    hard_negative_ratio: float = 0.6,
    val_scene_ratio: float = 0.12,
    prompt_tokenizer: Any = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    folders_file = Path(folders_file)
    output_base = Path(output_base)
    if not folders_file.is_file():
        print(f"Error: folders file not found: {folders_file}", file=sys.stderr)
        return pd.DataFrame(), pd.DataFrame()
    lines = [ln.strip() for ln in folders_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        print("Error: folders file is empty.", file=sys.stderr)
        return pd.DataFrame(), pd.DataFrame()

    if prompt_tokenizer is None:
        prompt_tokenizer = _v2_load_prompt_tokenizer()

    n_lines = len(lines)
    skipped_lines: List[Dict[str, Any]] = []
    scene_candidates: List[Dict[str, Any]] = []
    duplicate_tier_folders = 0
    for line_index, raw_line in enumerate(lines):
        entry = Path(raw_line)
        if not entry.is_dir():
            skipped_lines.append({"source_line": line_index, "path": raw_line, "reason": "missing_directory"})
            continue
        folder_id = entry.name
        scenes, dup_tiers = _v2_discover_entry_scenes(entry, line_index, folder_id)
        duplicate_tier_folders += dup_tiers
        if not scenes:
            skipped_lines.append({"source_line": line_index, "path": raw_line, "reason": "no_tier_directories"})
            continue
        r = line_index / (n_lines - 1) if n_lines > 1 else 1.0
        weight = 1.0 + 4.0 * r * r
        for sc in scenes:
            sc["recency_rank"] = r
            sc["weight"] = weight
            sc["raw_line"] = raw_line
            scene_candidates.append(sc)

    all_images_set = set()
    for sc in scene_candidates:
        for imgs in sc["tiers"].values():
            all_images_set.update(imgs)
    all_images = sorted(all_images_set)

    print(f"Listed entries: {n_lines} | candidate scenes: {len(scene_candidates)} | images: {len(all_images)}")
    print("Inspecting images and extracting prompts...")
    inspected = common.inspect_images_parallel(all_images, max_workers=workers, mode=prompt_mode)
    valid_by_path: Dict[Path, bool] = {}
    full_prompt_by_path: Dict[Path, str] = {}
    corrupt_count = 0
    generic_images = 0
    for img, (valid, prompt) in zip(all_images, inspected):
        valid_by_path[img] = bool(valid)
        text = prompt.strip() if prompt and prompt.strip() else common.GENERIC_PROMPT
        full_prompt_by_path[img] = text
        if not valid:
            corrupt_count += 1
        if text == common.GENERIC_PROMPT:
            generic_images += 1

    valid_images = [p for p in all_images if valid_by_path.get(p, False)]
    hash_by_path: Dict[Path, Optional[str]] = {}
    if valid_images:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            hashes = list(ex.map(_v2_sha256_file, valid_images))
        for p, h in zip(valid_images, hashes):
            hash_by_path[p] = h
    # Truncated prompt cache.
    prompt_cache: Dict[str, str] = {}
    generic_hash = _v2_sha256_text(common.GENERIC_PROMPT)

    def image_record(path: Path) -> Dict[str, Any]:
        full = full_prompt_by_path.get(path, common.GENERIC_PROMPT)
        trunc = prompt_cache.get(full)
        if trunc is None:
            trunc = truncate_prompt_clip(full, prompt_tokenizer, 77)
            prompt_cache[full] = trunc
        return {
            "path": path,
            "full_prompt": full,
            "prompt": trunc,
            "full_prompt_hash": _v2_sha256_text(full),
            "hash": hash_by_path.get(path),
        }

    generic_hash = _v2_sha256_text(common.GENERIC_PROMPT)

    # Filter scenes/tiers and drop corrupt/empty tiers.
    scenes_valid: List[Dict[str, Any]] = []
    scenes_skipped: List[Dict[str, Any]] = []
    for sc in scene_candidates:
        tiers_filtered: Dict[int, List[Path]] = {}
        for tier, imgs in sc["tiers"].items():
            good = [p for p in imgs if valid_by_path.get(p, False) and hash_by_path.get(p)]
            if good:
                tiers_filtered[tier] = good
        if len(tiers_filtered) < 2:
            scenes_skipped.append({
                "subject": sc["subject"], "source_line": sc["source_line"],
                "reason": "fewer_than_two_nonempty_tiers",
                "tiers": {str(k): len(v) for k, v in sc["tiers"].items()},
            })
            continue
        sc["path_tiers"] = tiers_filtered
        scenes_valid.append(sc)

    # Global exact-image dedup (newest lines first; within a scene higher tier first).
    scenes_by_freshness = sorted(scenes_valid, key=lambda s: (-s["source_line"], s["subject"]))
    seen_image_hash: set = set()
    duplicate_images_removed = 0
    duplicate_within_scene = 0
    final_scenes: List[Dict[str, Any]] = []
    for sc in scenes_by_freshness:
        tiers_rec: Dict[int, List[Dict[str, Any]]] = {}
        for tier in sorted(sc["path_tiers"].keys(), reverse=True):
            kept = []
            for p in sc["path_tiers"][tier]:
                h = hash_by_path.get(p)
                if not h or h in seen_image_hash:
                    duplicate_images_removed += 1
                    continue
                seen_image_hash.add(h)
                kept.append(image_record(p))
            if kept:
                tiers_rec[tier] = kept
        if len(tiers_rec) < 2:
            scenes_skipped.append({"subject": sc["subject"], "source_line": sc["source_line"], "reason": "fewer_than_two_tiers_after_dedup"})
            continue
        sc["tiers"] = tiers_rec
        sc["raw_pairs"] = sum(
            len(tiers_rec[tb]) * len(tiers_rec[tw])
            for tb in sorted(tiers_rec) for tw in sorted(tiers_rec) if tb > tw
        )
        sc["min_cover"] = _v2_min_cover([len(v) for v in tiers_rec.values()])
        sc["images"] = sum(len(v) for v in tiers_rec.values())
        final_scenes.append(sc)

    final_scenes.sort(key=lambda s: (s["source_line"], s["subject"]))
    scenes = final_scenes

    # Assign recency bands by normalized line rank thirds.
    for sc in scenes:
        r = sc["recency_rank"]
        sc["band"] = "old" if r < 1.0 / 3.0 else ("mid" if r < 2.0 / 3.0 else "new")

    # Split by connected scene groups (shared image or non-generic prompt hashes).
    groups = _v2_union_find_scenes(scenes, generic_hash)
    band_groups: Dict[str, List[List[int]]] = {"old": [], "mid": [], "new": []}
    for g in groups:
        mean_r = sum(scenes[i]["recency_rank"] for i in g) / max(1, len(g))
        band = "old" if mean_r < 1.0 / 3.0 else ("mid" if mean_r < 2.0 / 3.0 else "new")
        band_groups[band].append(g)
    rng = random.Random(seed)
    val_group_ids: set = set()
    for band in ("old", "mid", "new"):
        gs = band_groups[band]
        if not gs:
            continue
        rng.shuffle(gs)
        if len(gs) == 1:
            n_val = 0
        elif len(gs) == 2:
            n_val = 1
        else:
            n_val = min(len(gs) - 1, max(2, int(round(len(gs) * val_scene_ratio))))
        for g in gs[:n_val]:
            val_group_ids.add(tuple(g))
    val_scene_indices = {i for g in groups if tuple(g) in val_group_ids for i in g}
    if not val_scene_indices and len(scenes) >= 2:
        # fallback: keep at least one scene in val, one in train
        rng.shuffle(scenes_indices := list(range(len(scenes))))
        val_scene_indices = {scenes_indices[0]}
    if len(val_scene_indices) >= len(scenes) and len(scenes) >= 2:
        val_scene_indices = set(sorted(val_scene_indices)[1:])
    for i, sc in enumerate(scenes):
        sc["split"] = "val" if i in val_scene_indices else "train"

    train_scenes = [sc for sc in scenes if sc["split"] == "train"]
    val_scenes = [sc for sc in scenes if sc["split"] == "val"]

    train_quotas = _v2_allocate_quotas(train_scenes, int(train_pairs), int(min_pairs_per_scene))
    val_quotas = _v2_allocate_quotas(val_scenes, int(val_pairs), int(min_pairs_per_scene))
    for sc, q in zip(train_scenes, train_quotas):
        sc["quota"] = q
    for sc, q in zip(val_scenes, val_quotas):
        sc["quota"] = q

    def build_rows(scene_list: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        gap_counts: Dict[int, int] = {}
        covered_hashes: set = set()
        total_images = 0
        all_scene_pairs = 0
        for sc in scene_list:
            total_images += sc["images"]
            keys = _v2_sample_scene_pairs(sc["tiers"], sc["quota"], rng, hard_negative_ratio)
            sc["pairs"] = len(keys)
            all_scene_pairs += len(keys)
            covered_scene = set()
            for tb, ib, tw, iw in keys:
                rec_a = sc["tiers"][tb][ib]
                rec_b = sc["tiers"][tw][iw]
                covered_scene.add(rec_a["hash"])
                covered_scene.add(rec_b["hash"])
                gap = tb - tw
                gap_counts[gap] = gap_counts.get(gap, 0) + 1
                rows.append({
                    "img_a": str(rec_a["path"]),
                    "img_b": str(rec_b["path"]),
                    "prompt_a": rec_a["prompt"],
                    "prompt_b": rec_b["prompt"],
                    "label": 1.0,
                    "subject": sc["subject"],
                    "source_line": sc["source_line"],
                    "folder_id": sc["folder_id"],
                    "tier_a": int(tb),
                    "tier_b": int(tw),
                    "tier_gap": int(gap),
                    "recency_rank": round(float(sc["recency_rank"]), 6),
                    "recency_band": sc["band"],
                    "sample_weight": round(float(sc["weight"]), 6),
                    "img_a_hash": rec_a["hash"],
                    "img_b_hash": rec_b["hash"],
                    "prompt_a_hash": rec_a["full_prompt_hash"],
                    "prompt_b_hash": rec_b["full_prompt_hash"],
                })
            sc["covered_images"] = len(covered_scene)
            covered_hashes.update(covered_scene)
        stats = {
            "pairs": len(rows),
            "scenes": len(scene_list),
            "images": total_images,
            "covered_images": len(covered_hashes),
            "coverage": round(len(covered_hashes) / total_images, 4) if total_images else 0.0,
            "tier_gap_distribution": {str(k): v for k, v in sorted(gap_counts.items())},
        }
        return rows, stats

    train_rows, train_stats = build_rows(train_scenes)
    val_rows, val_stats = build_rows(val_scenes)
    train_df = pd.DataFrame(train_rows, columns=V2_COLUMNS)
    val_df = pd.DataFrame(val_rows, columns=V2_COLUMNS)

    # Checks / stats.
    train_img_hashes = set(train_df["img_a_hash"]) | set(train_df["img_b_hash"]) if len(train_df) else set()
    val_img_hashes = set(val_df["img_a_hash"]) | set(val_df["img_b_hash"]) if len(val_df) else set()
    train_prompt_hashes = (set(train_df["prompt_a_hash"]) | set(train_df["prompt_b_hash"])) - {generic_hash} if len(train_df) else set()
    val_prompt_hashes = (set(val_df["prompt_a_hash"]) | set(val_df["prompt_b_hash"])) - {generic_hash} if len(val_df) else set()

    def dup_counts(df: pd.DataFrame) -> Tuple[int, int]:
        if len(df) == 0:
            return 0, 0
        ordered = int(df.duplicated(subset=["img_a", "img_b"]).sum())
        lo = df[["img_a", "img_b"]].min(axis=1)
        hi = df[["img_a", "img_b"]].max(axis=1)
        unordered = int(pd.DataFrame({"lo": lo, "hi": hi}).duplicated().sum())
        return ordered, unordered

    train_dups = dup_counts(train_df)
    val_dups = dup_counts(val_df)
    truncated_lengths = [len(str(x)) for df_ in (train_df, val_df) for col in ("prompt_a", "prompt_b") for x in df_[col]] if len(train_df) or len(val_df) else []
    stats: Dict[str, Any] = {
        "mode": "folders_file",
        "folders_file_name": folders_file.name,
        "seed": seed,
        "parameters": {
            "train_pairs_target": int(train_pairs),
            "val_pairs_target": int(val_pairs),
            "min_pairs_per_scene": int(min_pairs_per_scene),
            "hard_negative_ratio": float(hard_negative_ratio),
            "val_scene_ratio": float(val_scene_ratio),
            "prompt_mode": prompt_mode,
            "truncate_prompt_tokens": 77,
            "skipped_extensions": sorted(V2_SKIP_EXTS),
        },
        "total_lines": n_lines,
        "lines_with_scenes": n_lines - len(skipped_lines),
        "lines_skipped_count": len(skipped_lines),
        "lines_skipped_by_reason": {},
        "scenes_discovered": len(scene_candidates),
        "scenes_valid": len(scenes),
        "scenes_skipped_count": len(scenes_skipped),
        "scenes_skipped_by_reason": {},
        "duplicate_tier_folders_merged": duplicate_tier_folders,
        "images_total_found": len(all_images),
        "images_corrupt_or_unreadable": corrupt_count,
        "images_valid_unique": len(valid_images),
        "duplicate_images_removed": duplicate_images_removed,
        "generic_prompt_images": generic_images,
        "unique_full_prompts": len(prompt_cache),
        "train": train_stats,
        "val": val_stats,
        "overlap_checks": {
            "image_hash_overlap_train_val": len(train_img_hashes & val_img_hashes),
            "prompt_hash_overlap_train_val_non_generic": len(train_prompt_hashes & val_prompt_hashes),
        },
        "duplicate_pairs": {
            "train_ordered": train_dups[0], "train_unordered": train_dups[1],
            "val_ordered": val_dups[0], "val_unordered": val_dups[1],
        },
        "prompt_truncated_chars_median": int(sorted(truncated_lengths)[len(truncated_lengths) // 2]) if truncated_lengths else 0,
        "recency_weights": {
            "min": round(min((s["weight"] for s in scenes), default=1.0), 4),
            "max": round(max((s["weight"] for s in scenes), default=1.0), 4),
        },
        "skipped_lines_sample": skipped_lines[:20],
        "skipped_scenes_sample": scenes_skipped[:20],
    }
    for item in skipped_lines:
        stats["lines_skipped_by_reason"][item["reason"]] = stats["lines_skipped_by_reason"].get(item["reason"], 0) + 1
    for item in scenes_skipped:
        stats["scenes_skipped_by_reason"][item["reason"]] = stats["scenes_skipped_by_reason"].get(item["reason"], 0) + 1

    manifest_scenes = []
    for sc in scenes:
        manifest_scenes.append({
            "subject": sc["subject"],
            "scene_dir": str(sc["scene_dir"]),
            "source_line": sc["source_line"],
            "folder_id": sc["folder_id"],
            "recency_rank": round(float(sc["recency_rank"]), 6),
            "weight": round(float(sc["weight"]), 6),
            "recency_band": sc["band"],
            "split": sc["split"],
            "tiers": {str(t): len(v) for t, v in sorted(sc["tiers"].items())},
            "images": sc["images"],
            "raw_pairs": sc["raw_pairs"],
            "min_cover": sc["min_cover"],
            "quota": sc["quota"],
            "pairs": sc["pairs"],
            "covered_images": sc["covered_images"],
        })

    if output_base.suffix.lower() == ".csv":
        base_name = output_base.with_suffix("")
    else:
        base_name = output_base
    train_path = Path(str(base_name) + "_train.csv")
    val_path = Path(str(base_name) + "_val.csv")
    manifest_path = Path(str(base_name) + "_scenes_manifest.json")
    stats_path = Path(str(base_name) + "_dataset_stats.json")
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    _v2_write_json(manifest_path, {"folders_file_name": folders_file.name, "scenes": manifest_scenes})
    _v2_write_json(stats_path, stats)

    if verbose:
        print("\nDataset v2 ready!")
        print(f"  Train: {len(train_df):>6} pairs ({train_stats['scenes']} scenes) -> {train_path}")
        print(f"  Val:   {len(val_df):>6} pairs ({val_stats['scenes']} scenes) -> {val_path}")
        print(f"  Image coverage: train {train_stats['coverage']:.1%}, val {val_stats['coverage']:.1%}")
        print(f"  Overlap checks: image={stats['overlap_checks']['image_hash_overlap_train_val']}, "
              f"prompt={stats['overlap_checks']['prompt_hash_overlap_train_val_non_generic']}")
        print(f"  Duplicate pairs: train={train_dups[1]}, val={val_dups[1]}")
        print(f"  Stats: {stats_path}")
        print(f"  Manifest: {manifest_path}")
    return train_df, val_df


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate preference pairs with train/val split.")
    p.add_argument("base_dir", type=Path, nargs="?", default=None, help="Root directory containing subject folders")
    p.add_argument("--folders-file", type=Path, default=None, help="Text file listing dataset folders (v2 mode)")
    p.add_argument("--output", type=Path, default="preference_pairs.csv", help="Base name for output CSVs")
    p.add_argument("--max-pairs-per-subject", type=int, default=10000, help="Cap pairs per subject (v1 mode)")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of data to reserve for validation (v1 mode)")
    p.add_argument("--split-by", choices=["subject", "image", "pair"], default="subject", help="Split strategy (v1 mode)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prompt-mode", choices=["positive", "negative", "full", "all"], default="positive")
    p.add_argument("--train-pairs", type=int, default=80000, help="Target train pairs (v2 mode)")
    p.add_argument("--val-pairs", type=int, default=8000, help="Target val pairs (v2 mode)")
    p.add_argument("--min-pairs-per-scene", type=int, default=120, help="Minimum pairs per scene floor (v2 mode)")
    p.add_argument("--hard-negative-ratio", type=float, default=0.6, help="Target share of gap=1 pairs (v2 mode)")
    p.add_argument("--val-scene-ratio", type=float, default=0.12, help="Fraction of scene groups per recency band to hold out (v2 mode)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.folders_file is not None:
        train_df, val_df = generate_pairs_from_folders(
            args.folders_file, args.output,
            train_pairs=args.train_pairs, val_pairs=args.val_pairs,
            seed=args.seed, workers=args.workers, prompt_mode=args.prompt_mode,
            min_pairs_per_scene=args.min_pairs_per_scene,
            hard_negative_ratio=args.hard_negative_ratio,
            val_scene_ratio=args.val_scene_ratio,
        )
    elif args.base_dir is not None:
        train_df, val_df = generate_pairs(
            args.base_dir, args.output, args.max_pairs_per_subject, args.val_ratio,
            split_by=args.split_by, seed=args.seed, workers=args.workers, prompt_mode=args.prompt_mode,
        )
    else:
        print("Error: provide base_dir or --folders-file.", file=sys.stderr)
        return 1
    if train_df.empty and val_df.empty:
        return 1
    return 0
