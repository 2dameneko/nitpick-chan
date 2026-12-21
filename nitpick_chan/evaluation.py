#!/usr/bin/env python3
"""
Evaluation and calibration harness: pairwise accuracy, rank correlation,
calibration curves, logistic-regression ensemble calibration.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import nitpick_chan.common as common
import nitpick_chan.core as core
import nitpick_chan.dataset as dataset


def load_tiered_dataset(base_dir: Path) -> pd.DataFrame:
    """Return DataFrame with file, subject, tier, prompt for all images in tiered folders."""
    rows: List[Dict] = []
    base_dir = Path(base_dir).resolve()
    subjects = []
    for item in sorted(base_dir.iterdir()):
        if item.is_dir() and any(common.parse_tier(sub.name) != -1 for sub in item.iterdir() if sub.is_dir()):
            subjects.append(item)
    if not subjects:
        if any(common.parse_tier(sub.name) != -1 for sub in base_dir.iterdir() if sub.is_dir()):
            subjects.append(base_dir)

    for subject in subjects:
        tiers: Dict[int, List[Path]] = {}
        for sub in sorted(subject.iterdir()):
            if not sub.is_dir():
                continue
            tier = common.parse_tier(sub.name)
            if tier == -1:
                continue
            imgs = sorted([f for f in sub.iterdir() if f.is_file() and common.is_image_file(f)])
            tiers.setdefault(tier, []).extend(imgs)
        for tier, imgs in tiers.items():
            for img in imgs:
                rows.append({
                    "file": str(img),
                    "subject": subject.name,
                    "tier": tier,
                })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    prompts = []
    for f in df["file"]:
        p = common.extract_prompt_from_image(f, "positive")
        prompts.append(p if p.strip() else common.GENERIC_PROMPT)
    df["prompt"] = prompts
    return df


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """All higher-tier vs lower-tier pairs within the same subject."""
    pairs: List[Dict] = []
    for subject, group in df.groupby("subject"):
        tiers = sorted(group["tier"].unique())
        for better in tiers:
            for worse in tiers:
                if better <= worse:
                    continue
                b_rows = group[group["tier"] == better]
                w_rows = group[group["tier"] == worse]
                for _, b in b_rows.iterrows():
                    for _, w in w_rows.iterrows():
                        pairs.append({
                            "img_a": b["file"], "img_b": w["file"],
                            "prompt_a": b["prompt"], "prompt_b": w["prompt"],
                            "subject": subject, "tier_a": better, "tier_b": worse,
                        })
    return pd.DataFrame(pairs)


def score_dataset(
    df: pd.DataFrame,
    models: List[str],
    registry: Dict[str, Dict],
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    max_side: int,
    workers: int,
    local_files_only: bool,
    cache_dir: Optional[Path],
    cache: Optional[core.ScoreCache],
) -> pd.DataFrame:
    files = [Path(f) for f in df["file"]]
    prompts = df["prompt"].tolist()
    out = df.copy()
    for model_name in models:
        reg = registry[model_name]
        model = core.load_model(model_name, registry, device=device, dtype=dtype,
                                local_files_only=local_files_only, cache_dir=cache_dir)
        scores, failed = core.score_model(
            model_name, reg, model, files, prompts,
            batch_size=batch_size, max_side=max_side, workers=workers,
            device=device, dtype=dtype, cache=cache,
        )
        out[model_name] = scores
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return out


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau
    tau, _ = kendalltau(x, y)
    return float(tau) if tau is not None else float("nan")


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    return float(rho) if rho is not None else float("nan")


def pairwise_accuracy(scores_df: pd.DataFrame, pairs_df: pd.DataFrame, model_name: str) -> Tuple[float, int, Dict[str, float]]:
    """Compute pairwise accuracy for a model over pairs. Returns (acc, n, per_subject)."""
    score_map = {row["file"]: row[model_name] for _, row in scores_df.iterrows()}
    correct = 0
    total = 0
    per_subject: Dict[str, List[int]] = {}
    for _, pair in pairs_df.iterrows():
        sa = score_map.get(pair["img_a"])
        sb = score_map.get(pair["img_b"])
        if sa is None or sb is None or not np.isfinite(sa) or not np.isfinite(sb):
            continue
        total += 1
        if sa > sb:
            correct += 1
            per_subject.setdefault(pair["subject"], [0, 0])[0] += 1
        else:
            per_subject.setdefault(pair["subject"], [0, 0])[1] += 1
    acc = correct / total if total else float("nan")
    breakdown = {s: c / (c + w) if (c + w) else float("nan") for s, (c, w) in per_subject.items()}
    return acc, total, breakdown


def folder_pairwise_accuracy(
    score_map: Dict[str, float],
    folder_of: Dict[str, int],
    merge_groups: Tuple[Tuple[int, ...], ...] = (),
) -> Tuple[float, int]:
    """Pairwise accuracy over images from different folder ranks.

    Ranks listed in the same merge group are treated as one tier: pairs inside a
    group are excluded, and every member gets the group's lowest rank so ordering
    against lower folders is preserved (e.g. merge (6, 7) for top-good folders).
    """
    effective_rank = {}
    for group in merge_groups:
        ranks = [int(r) for r in group]
        if not ranks:
            continue
        low = min(ranks)
        for r in ranks:
            effective_rank[r] = low
    items = []
    for item, rank in folder_of.items():
        eff = effective_rank.get(int(rank), int(rank))
        items.append((item, eff))
    correct = 0
    total = 0
    for i in range(len(items)):
        item_a, rank_a = items[i]
        score_a = score_map.get(item_a)
        if score_a is None or not np.isfinite(score_a):
            continue
        for j in range(i + 1, len(items)):
            item_b, rank_b = items[j]
            if rank_a == rank_b:
                continue
            score_b = score_map.get(item_b)
            if score_b is None or not np.isfinite(score_b):
                continue
            total += 1
            if (score_a > score_b) == (rank_a > rank_b):
                correct += 1
    acc = correct / total if total else float("nan")
    return acc, total


def rank_correlation(scores_df: pd.DataFrame, model_name: str) -> Tuple[float, float]:
    valid = scores_df[["tier", model_name]].dropna()
    if len(valid) < 2:
        return float("nan"), float("nan")
    tau = _kendall_tau(valid[model_name].values, valid["tier"].values)
    rho = _spearman(valid[model_name].values, valid["tier"].values)
    return tau, rho


def calibrate_ensemble(
    scores_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    model_names: List[str],
    weights: Dict[str, float],
) -> Dict[str, object]:
    """Fit logistic regression on pairwise outcomes using weighted model score differences."""
    rows = []
    labels = []
    score_map = {row["file"]: row for _, row in scores_df.iterrows()}
    for _, pair in pairs_df.iterrows():
        ra = score_map.get(pair["img_a"])
        rb = score_map.get(pair["img_b"])
        if ra is None or rb is None:
            continue
        features = []
        ok = True
        for m in model_names:
            sa = ra.get(m, np.nan)
            sb = rb.get(m, np.nan)
            if not np.isfinite(sa) or not np.isfinite(sb):
                ok = False
                break
            features.append(float(sa - sb))
        if not ok:
            continue
        rows.append(features)
        labels.append(1.0)
        rows.append([-f for f in features])
        labels.append(0.0)
    if len(rows) < 2:
        return {"weights": weights, "coef": [], "intercept": None, "n_pairs": len(rows)}

    X = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=float)
    try:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=1000, fit_intercept=True)
        clf.fit(X, y)
        coef = clf.coef_.ravel().tolist()
        intercept = float(clf.intercept_[0])
        raw = np.asarray(coef, dtype=float)
        if np.allclose(raw, 0.0):
            calibrated = dict(weights)
        else:
            calibrated = {m: float(abs(c)) for m, c in zip(model_names, raw)}
            total = sum(calibrated.values())
            if total > 0:
                calibrated = {m: v / total for m, v in calibrated.items()}
        return {"weights": calibrated, "coef": coef, "intercept": intercept, "n_pairs": len(rows)}
    except Exception as exc:
        return {"weights": weights, "coef": [], "intercept": None, "n_pairs": len(rows), "error": str(exc)}


def calibration_curve(scores_df: pd.DataFrame, model_name: str, bins: int = 10) -> List[Dict[str, float]]:
    valid = scores_df[["tier", model_name]].dropna()
    if len(valid) == 0:
        return []
    scores = valid[model_name].values
    tiers = valid["tier"].values
    edges = np.linspace(scores.min(), scores.max(), bins + 1)
    curve: List[Dict[str, float]] = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores <= hi if i == bins - 1 else scores < hi)
        if mask.sum() == 0:
            continue
        curve.append({
            "bin": i,
            "lo": float(lo),
            "hi": float(hi),
            "count": int(mask.sum()),
            "mean_score": float(scores[mask].mean()),
            "mean_tier": float(tiers[mask].mean()),
        })
    return curve


def evaluate_models(
    scores_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    model_names: List[str],
    weights: Dict[str, float],
) -> Dict[str, object]:
    report: Dict[str, object] = {"models": {}, "ensemble": {}}
    for m in model_names:
        acc, n, breakdown = pairwise_accuracy(scores_df, pairs_df, m)
        tau, rho = rank_correlation(scores_df, m)
        report["models"][m] = {
            "pairwise_acc": acc,
            "n_pairs": n,
            "per_subject": breakdown,
            "kendall_tau": tau,
            "spearman": rho,
            "calibration_curve": calibration_curve(scores_df, m),
        }
    norm = scores_df.copy()
    norm_cols = []
    for m in model_names:
        valid = norm[m].dropna()
        if valid.empty:
            continue
        mn, mx = valid.min(), valid.max()
        nc = f"{m}_norm"
        norm[nc] = (norm[m] - mn) / (mx - mn + 1e-8) if mx > mn else 0.5
        norm_cols.append(nc)
    if norm_cols:
        ws = np.zeros(len(norm))
        tw = 0.0
        for m in model_names:
            nc = f"{m}_norm"
            if nc in norm.columns:
                w = float(weights.get(m, 1.0))
                ws += norm[nc].fillna(0.5).values * w
                tw += w
        norm["ensemble_score"] = ws / tw if tw > 0 else np.nan
    else:
        norm["ensemble_score"] = np.nan
    acc, n, breakdown = pairwise_accuracy(norm, pairs_df, "ensemble_score")
    tau, rho = rank_correlation(norm, "ensemble_score")
    report["ensemble"] = {
        "weights": weights,
        "pairwise_acc": acc,
        "n_pairs": n,
        "per_subject": breakdown,
        "kendall_tau": tau,
        "spearman": rho,
    }
    report["calibration"] = calibrate_ensemble(scores_df, pairs_df, model_names, weights)
    return report


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate and calibrate nitpick-chan scorers on tiered data")
    p.add_argument("dataset", type=Path)
    p.add_argument("-o", "--output", type=Path, default=None)
    mg = p.add_mutually_exclusive_group()
    mg.add_argument("--models", type=str, default=None)
    mg.add_argument("--preset", type=str, default="balanced")
    p.add_argument("--models-config", type=Path, default=None)
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--weights-file", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--score-cache", type=Path, default=None)
    p.add_argument("--max-pairs", type=int, default=None, help="Cap pairs used in evaluation")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    registry, presets = core.load_model_config(args.models_config)
    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        if args.preset not in presets:
            print(f"Unknown preset: {args.preset}", file=sys.stderr)
            return 1
        selected = list(presets[args.preset])
    unknown = [m for m in selected if m not in registry]
    if unknown:
        print(f"Unknown models: {', '.join(unknown)}", file=sys.stderr)
        return 1

    weights: Dict[str, float] = {}
    if args.weights_file:
        import yaml
        data = yaml.safe_load(Path(args.weights_file).read_text(encoding="utf-8")) or {}
        for m in selected:
            weights[m] = float(data.get(m, registry[m]["default_weight"]))
    elif args.weights:
        for item in args.weights.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                weights[k.strip()] = float(v)
        for m in selected:
            weights.setdefault(m, float(registry[m]["default_weight"]))
    else:
        for m in selected:
            weights[m] = float(registry[m]["default_weight"])

    dataset_path = args.dataset.resolve()
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    df = load_tiered_dataset(dataset_path)
    if df.empty:
        print("No tiered images found.", file=sys.stderr)
        return 1
    pairs_df = build_pairs(df)
    if args.max_pairs and len(pairs_df) > args.max_pairs:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(pairs_df), size=args.max_pairs, replace=False)
        pairs_df = pairs_df.iloc[sorted(idx)].reset_index(drop=True)

    device = core.resolve_device(args.device)
    dtype = core.resolve_dtype(args.dtype)
    if device != "cuda" and dtype == torch.bfloat16:
        print("[Warn] bfloat16 on CPU is slow; using float32 instead.", file=sys.stderr)
        dtype = torch.float32
    cache = core.ScoreCache(args.score_cache) if args.score_cache else None
    print(f"Dataset: {len(df)} images, {len(pairs_df)} pairs | Device: {device} | Models: {', '.join(selected)}")

    scores_df = score_dataset(df, selected, registry, device, dtype, args.batch_size, args.max_side,
                              args.workers, args.local_files_only, args.cache_dir, cache)
    if cache:
        cache.save()

    report = evaluate_models(scores_df, pairs_df, selected, weights)
    output_dir = args.output.resolve() if args.output else dataset_path.parent / f"{dataset_path.name}_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    scores_df.to_csv(output_dir / "eval_scores.csv", index=False, encoding="utf-8")
    calibration_path = output_dir / "calibration.json"
    calibration_path.write_text(json.dumps(report.get("calibration", {}), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved report: {report_path}")
    print(f"Saved scores: {output_dir / 'eval_scores.csv'}")
    print(f"Saved calibration: {calibration_path}")
    for m, info in report["models"].items():
        print(f"  {m:<20} pairwise_acc={info['pairwise_acc']:.4f} (n={info['n_pairs']}) tau={info['kendall_tau']:.3f} rho={info['spearman']:.3f}")
    ens = report["ensemble"]
    print(f"  Ensemble           pairwise_acc={ens['pairwise_acc']:.4f} (n={ens['n_pairs']}) tau={ens['kendall_tau']:.3f} rho={ens['spearman']:.3f}")
    return 0
