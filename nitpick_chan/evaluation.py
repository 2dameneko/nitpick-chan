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
import nitpick_chan.ensemble as ensemble


DEFAULT_FIXED_PROMPT = "masterpiece, best quality, highly detailed"


def load_tiered_dataset(
    base_dir: Path,
    prompt_mode: str = "fixed",
    prompt: str = DEFAULT_FIXED_PROMPT,
    workers: int = 8,
) -> pd.DataFrame:
    """Return DataFrame with file, subject, tier, prompt for all images in tiered folders.

    Prompt resolution uses the same contract as the scorer: fixed shared prompt by
    default (production ranking regime), metadata extraction via prompt_mode.
    """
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
    files = [Path(f) for f in df["file"]]
    df["prompt"] = common.resolve_prompts(
        files, mode=prompt_mode, fixed_prompt=prompt, workers=workers,
    )
    return df


def build_pairs(df: pd.DataFrame, merge_groups: Tuple[Tuple[int, ...], ...] = ()) -> pd.DataFrame:
    """All higher-tier vs lower-tier pairs within the same subject.

    Uses integer-index construction (no iterrows loop), vectorized by tier pairs.
    merge_groups maps ranks in the same group to the group's lowest rank so
    merged top-good folders are not compared against each other.
    """
    rank_map: Dict[int, int] = {}
    for group in merge_groups:
        if not group:
            continue
        low = min(int(r) for r in group)
        for r in group:
            rank_map[int(r)] = low
    df = df.reset_index(drop=True)
    files = df["file"].astype(str).to_numpy()
    prompts = df["prompt"].astype(str).to_numpy() if "prompt" in df.columns else np.array([""] * len(df))
    tiers = df["tier"].to_numpy(dtype=np.int64)
    subjects = df["subject"].astype(str).to_numpy()
    groups = df.groupby("subject", sort=False).indices
    rows: List[Dict] = []
    for subject, indices in groups.items():
        indices = np.asarray(indices, dtype=np.int64)
        ranks = np.asarray([rank_map.get(int(r), int(r)) for r in tiers[indices]], dtype=np.int64)
        unique_ranks = np.unique(ranks)
        for i in range(len(unique_ranks)):
            for j in range(len(unique_ranks)):
                if unique_ranks[i] <= unique_ranks[j]:
                    continue
                better_mask = ranks == unique_ranks[i]
                worse_mask = ranks == unique_ranks[j]
                better_idx = indices[better_mask]
                worse_idx = indices[worse_mask]
                for bi in better_idx:
                    for wi in worse_idx:
                        rows.append({
                            "img_a": str(files[bi]), "img_b": str(files[wi]),
                            "prompt_a": str(prompts[bi]), "prompt_b": str(prompts[wi]),
                            "subject": subject, "tier_a": int(unique_ranks[i]),
                            "tier_b": int(unique_ranks[j]),
                        })
    return pd.DataFrame(rows)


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
    dtype_name = str(dtype).replace("torch.", "")
    for model_name in models:
        reg = registry[model_name]
        # Per-model cache planning before loading weights: if every raw score is
        # already cached, skip load_model entirely (warm runs stay instant).
        if cache is not None:
            ckpt_fp = core.checkpoint_fingerprint(reg.get("repo", ""))
            keys = [
                core.make_cache_key_for(f, model_name, reg, prompts[i] if reg.get("multimodal", False) else "",
                                        dtype=dtype_name, max_side=max_side, ckpt_fp=ckpt_fp)
                for i, f in enumerate(files)
            ]
            if all(cache.get(k) is not None for k in keys):
                out[model_name] = [cache.get(k) for k in keys]
                continue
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
    """Compute pairwise accuracy for a model over pairs. Returns (acc, n, per_subject).

    Vectorized over integer pair indices; ties (score_a == score_b) count as 0.5
    (half credit), matching folder_pairwise_accuracy and scene-macro metrics.
    """
    score_map = {row["file"]: row[model_name] for _, row in scores_df.iterrows()}
    winners = pairs_df["img_a"].astype(str).to_numpy()
    losers = pairs_df["img_b"].astype(str).to_numpy()
    subjects = pairs_df["subject"].astype(str).to_numpy()
    sa = np.asarray([score_map.get(w, np.nan) for w in winners], dtype=np.float64)
    sb = np.asarray([score_map.get(l, np.nan) for l in losers], dtype=np.float64)
    valid = np.isfinite(sa) & np.isfinite(sb)
    n = int(valid.sum())
    if n == 0:
        return float("nan"), 0, {}
    points = ((sa[valid] > sb[valid]).astype(np.float64)
              + 0.5 * (sa[valid] == sb[valid]).astype(np.float64))
    subj_valid = subjects[valid]
    breakdown: Dict[str, float] = {}
    for s in np.unique(subj_valid):
        mask = subj_valid == s
        breakdown[str(s)] = float(points[mask].mean())
    return float(points.mean()), n, breakdown


def folder_pairwise_accuracy(
    score_map: Dict[str, float],
    folder_of: Dict[str, int],
    merge_groups: Tuple[Tuple[int, ...], ...] = (),
) -> Tuple[float, int]:
    """Pairwise accuracy over images from different folder ranks.

    Ranks listed in the same merge group are treated as one tier: pairs inside a
    group are excluded, and every member gets the group's lowest rank so ordering
    against lower folders is preserved (e.g. merge (6, 7) for top-good folders).
    Ties (score_a == score_b) count as 0.5 and are order-invariant.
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
    correct = 0.0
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
            if score_a == score_b:
                correct += 0.5
            elif (score_a > score_b) == (rank_a > rank_b):
                correct += 1.0
    acc = correct / total if total else float("nan")
    return acc, total


def folder_pairwise_by_gap(
    score_map: Dict[str, float],
    folder_of: Dict[str, int],
    merge_groups: Tuple[Tuple[int, ...], ...] = (),
) -> Dict[str, Dict[str, float]]:
    """Gap-stratified folder pairwise accuracy (gap 1, 2, 3+), ties 0.5."""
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
    buckets = {"gap1": [0.0, 0], "gap2": [0.0, 0], "gap3plus": [0.0, 0]}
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
            gap = abs(rank_a - rank_b)
            bucket = "gap1" if gap == 1 else ("gap2" if gap == 2 else "gap3plus")
            buckets[bucket][1] += 1
            if score_a == score_b:
                buckets[bucket][0] += 0.5
            elif (score_a > score_b) == (rank_a > rank_b):
                buckets[bucket][0] += 1.0
    out = {}
    for name, (correct, total) in buckets.items():
        out[name] = {"acc": correct / total if total else float("nan"), "n": total}
    return out


def rank_correlation(scores_df: pd.DataFrame, model_name: str) -> Tuple[float, float]:
    valid = scores_df[["tier", model_name]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 2:
        return float("nan"), float("nan")
    tau = _kendall_tau(valid[model_name].values, valid["tier"].values)
    rho = _spearman(valid[model_name].values, valid["tier"].values)
    return tau, rho


def rank_correlation_by_subject(scores_df: pd.DataFrame, model_name: str) -> Tuple[float, float]:
    """Macro-averaged Kendall/Spearman across subjects (within-scene ranking).

    Global correlation mixes within-scene ordering with cross-scene score offsets;
    macro-subject correlation is the primary diagnostic for relative tiers.
    """
    taus: List[float] = []
    rhos: List[float] = []
    excluded = 0
    for subject, group in scores_df.groupby("subject"):
        values = group[["tier", model_name]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 2 or values["tier"].nunique() < 2 or values[model_name].nunique() < 2:
            excluded += 1
            continue
        taus.append(_kendall_tau(values[model_name].to_numpy(), values["tier"].to_numpy()))
        rhos.append(_spearman(values[model_name].to_numpy(), values["tier"].to_numpy()))
    if not taus:
        return float("nan"), float("nan")
    tau = float(np.mean(taus))
    rho = float(np.mean(rhos))
    return tau, rho


def calibrate_ensemble(
    scores_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    model_names: List[str],
    weights: Dict[str, float],
    *,
    normalization: str = "zscore",
    regularization: float = 0.3,
) -> Dict[str, object]:
    """Fit shrinkage stacking on normalized pairwise score differences.

    Optimization: simplex weights w_m >= 0, sum(w_m) = 1, with a strong prior
    toward equal weights 1/M:
        L = mean log(1 + exp(-Delta z_i^T w)) + lambda * ||w - 1/M||^2
    Features are normalized with the SAME normalization that inference applies
    (zscore by default), fixing the old raw-vs-normalized mismatch and the
    abs(coef) sign inversion. Returns weights plus normalization metadata.
    """
    norm_df = ensemble.normalize_scores(scores_df.copy(), model_names, weights,
                                        normalization=normalization)
    score_map = {row["file"]: row for _, row in norm_df.iterrows()}
    rows = []
    labels = []
    n_original = 0
    for _, pair in pairs_df.iterrows():
        ra = score_map.get(pair["img_a"])
        rb = score_map.get(pair["img_b"])
        if ra is None or rb is None:
            continue
        features = []
        ok = True
        for m in model_names:
            sa = ra.get(f"{m}_norm", np.nan)
            sb = rb.get(f"{m}_norm", np.nan)
            if not np.isfinite(sa) or not np.isfinite(sb):
                ok = False
                break
            features.append(float(sa - sb))
        if not ok:
            continue
        n_original += 1
        rows.append(features)
        labels.append(1.0)
        rows.append([-f for f in features])
        labels.append(0.0)
    if n_original == 0:
        return {"weights": weights, "coef": [], "intercept": None,
                "n_pairs": 0, "n_original_pairs": 0, "n_augmented_rows": 0,
                "normalization": normalization, "regularization": regularization}

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    m = len(model_names)
    prior = np.full(m, 1.0 / m)
    sw = np.full(len(X), 1.0 / len(X))
    try:
        from scipy.optimize import minimize
        from scipy.special import expit

        def objective(w):
            margins = X @ w
            ranking_loss = np.sum(sw * np.logaddexp(0.0, -margins))
            penalty = regularization * np.sum((w - prior) ** 2)
            return ranking_loss + penalty

        def gradient(w):
            margins = X @ w
            return -(X.T @ (sw * expit(-margins))) + 2.0 * regularization * (w - prior)

        result = minimize(objective, prior, jac=gradient, method="SLSQP",
                          bounds=[(0.0, 1.0)] * m,
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                        "jac": lambda w: np.ones_like(w)}],
                          options={"maxiter": 500, "ftol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        w = result.x
        calibrated = {name: float(v) for name, v in zip(model_names, w)}
        return {"weights": calibrated, "coef": w.tolist(), "intercept": None,
                "n_pairs": len(X), "n_original_pairs": n_original,
                "n_augmented_rows": len(X), "normalization": normalization,
                "regularization": regularization}
    except Exception as exc:
        return {"weights": weights, "coef": [], "intercept": None,
                "n_pairs": len(X), "n_original_pairs": n_original,
                "n_augmented_rows": len(X), "normalization": normalization,
                "regularization": regularization, "error": str(exc)}


def calibration_curve(scores_df: pd.DataFrame, model_name: str, bins: int = 10) -> List[Dict[str, float]]:
    """Pairwise confidence calibration curve: predicted preference probability vs observed accuracy.

    Uses both orientations of each labeled pair (score_a - score_b and its negation)
    so ties are symmetric; bins by predicted confidence sigma(delta / T).
    """
    rows = scores_df[["file", "tier", model_name]].copy()
    score_map = {row["file"]: row[model_name] for _, row in rows.iterrows()}
    pairs_df = build_pairs(scores_df)
    deltas: List[float] = []
    outcomes: List[float] = []
    for _, pair in pairs_df.iterrows():
        sa = score_map.get(pair["img_a"])
        sb = score_map.get(pair["img_b"])
        if sa is None or sb is None or not np.isfinite(sa) or not np.isfinite(sb):
            continue
        d = float(sa - sb)
        deltas.append(d)
        outcomes.append(1.0)
        deltas.append(-d)
        outcomes.append(0.0)
    if not deltas:
        return []
    deltas_arr = np.asarray(deltas, dtype=np.float64)
    outcomes_arr = np.asarray(outcomes, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-deltas_arr))
    edges = np.linspace(0.0, 1.0, bins + 1)
    curve: List[Dict[str, float]] = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == bins - 1 else probs < hi)
        if mask.sum() == 0:
            continue
        curve.append({
            "bin": i,
            "lo": float(lo),
            "hi": float(hi),
            "count": int(mask.sum()),
            "predicted_prob": float(probs[mask].mean()),
            "observed_accuracy": float(outcomes_arr[mask].mean()),
        })
    return curve


def evaluate_models(
    scores_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    model_names: List[str],
    weights: Dict[str, float],
    *,
    normalization: str = "zscore",
) -> Dict[str, object]:
    """Evaluate individual models and the ensemble using the shared normalize_scores contract."""
    report: Dict[str, object] = {"models": {}, "ensemble": {},
                                 "normalization": normalization}
    for m in model_names:
        acc, n, breakdown = pairwise_accuracy(scores_df, pairs_df, m)
        tau, rho = rank_correlation(scores_df, m)
        tau_macro, rho_macro = rank_correlation_by_subject(scores_df, m)
        report["models"][m] = {
            "pairwise_acc": acc,
            "n_pairs": n,
            "per_subject": breakdown,
            "kendall_tau": tau,
            "spearman": rho,
            "spearman_macro_subject": rho_macro,
            "kendall_tau_macro_subject": tau_macro,
            "calibration_curve": calibration_curve(scores_df, m),
        }
    norm = ensemble.normalize_scores(scores_df.copy(), model_names, weights,
                                     normalization=normalization)
    norm["ensemble_score"] = norm["avg_score"]
    acc, n, breakdown = pairwise_accuracy(norm, pairs_df, "ensemble_score")
    tau, rho = rank_correlation(norm, "ensemble_score")
    tau_macro, rho_macro = rank_correlation_by_subject(norm, "ensemble_score")
    report["ensemble"] = {
        "weights": weights,
        "pairwise_acc": acc,
        "n_pairs": n,
        "per_subject": breakdown,
        "kendall_tau": tau,
        "spearman": rho,
        "spearman_macro_subject": rho_macro,
        "kendall_tau_macro_subject": tau_macro,
    }
    report["calibration"] = calibrate_ensemble(scores_df, pairs_df, model_names, weights,
                                               normalization=normalization)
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
    p.add_argument("--prompt-mode", choices=["fixed", "positive", "negative", "full", "all"],
                   default="fixed", help="Prompt resolution mode (same contract as scorer)")
    p.add_argument("--prompt", type=str, default=DEFAULT_FIXED_PROMPT,
                   help="Shared prompt used when --prompt-mode fixed")
    p.add_argument("--skip-prompts", action="store_true")
    p.add_argument("--normalization", choices=["minmax", "zscore", "robust_zscore", "rank"],
                   default="zscore", help="Score normalization mode for ensemble aggregation")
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

    df = load_tiered_dataset(dataset_path, prompt_mode=args.prompt_mode, prompt=args.prompt,
                             workers=args.workers)
    if args.skip_prompts:
        df["prompt"] = common.GENERIC_PROMPT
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

    report = evaluate_models(scores_df, pairs_df, selected, weights,
                             normalization=args.normalization)
    report["prompt_mode"] = args.prompt_mode
    report["prompt"] = args.prompt if args.prompt_mode == "fixed" else None
    report["skip_prompts"] = bool(args.skip_prompts)
    report["clustering_requested"] = None
    report["clustering_effective"] = common.clustering_effective_method()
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
