#!/usr/bin/env python3
"""
Output reporting: CSV/JSON/TXT/HTML reports, clustering visualization, tier hierarchy.
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import nitpick_chan.clustering as clustering
import nitpick_chan.common as common
import nitpick_chan.ensemble as ensemble

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False


def visualize_clustering(scores: np.ndarray, boundaries: np.ndarray, method_name: str, output_dir: Path) -> None:
    if not HAS_VIZ:
        return
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.histplot(scores, bins=50, kde=True, ax=ax, alpha=0.6, color="skyblue", edgecolor="white")
    for i, b in enumerate(boundaries):
        ax.axvline(x=b, color=plt.cm.Set2(i / max(1, len(boundaries))), linestyle="--", linewidth=2,
                   label=f"Bound {i}: {b:.3f}" if i < 5 else None)
    ax.text(0.98, 0.95,
            f"Method: {method_name}\nTiers: {max(0, len(boundaries) - 1)}\nImages: {len(scores)}\n"
            f"Range: {scores.min():.3f}-{scores.max():.3f}\nMean: {scores.mean():.3f}",
            transform=ax.transAxes, fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
    ax.set_xlabel("Average Score (normalized)")
    ax.set_ylabel("Count")
    ax.set_title(f"Clustering: {method_name.upper()}", fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.savefig(output_dir / f"clustering_{method_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_outputs(
    results: List[Dict],
    output_dir: Path,
    mode: str,
    tiers: int,
    selected_models: List[str],
    weights: Dict[str, float],
    clustering_method: str = "jenks",
    include_prompts: bool = False,
    seed: int = 42,
    failed_dir: bool = True,
    tier_labels: Optional[List[str]] = None,
    copy_mode: str = "copy",
    report_format: str = "csv",
    calibration: Optional[Dict[str, object]] = None,
    top_k: Optional[int] = None,
    min_score: Optional[float] = None,
    html_report: bool = False,
) -> Dict[str, object]:
    """Save CSV/TXT/hierarchy outputs. Returns summary dict."""
    if not results:
        return {"images": 0, "failed": 0, "tiers": 0}

    df = pd.DataFrame(results)
    if "prompt" in df.columns and not include_prompts:
        df = df.drop(columns=["prompt"])
    elif "prompt" in df.columns and include_prompts:
        df["prompt"] = df["prompt"].fillna("")

    model_cols = [c for c in df.columns if c in selected_models]
    effective_weights = ensemble.effective_weights(weights, calibration, model_cols)
    df = ensemble.normalize_scores(df, model_cols, weights, calibration)

    if top_k is not None and top_k > 0:
        df = df.sort_values("avg_score", ascending=False, na_position="last").head(top_k).reset_index(drop=True)
    if min_score is not None:
        df = df[df["avg_score"].fillna(float("-inf")) >= min_score].reset_index(drop=True)

    csv_path = output_dir / "scoring_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Saved CSV: {csv_path}")

    if df.empty:
        return {"images": 0, "failed": 0, "tiers": 0}

    if report_format in ("json", "both"):
        json_path = output_dir / "scoring_results.json"
        json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON: {json_path}")

    if html_report:
        html_path = ensemble.generate_html_report(df, output_dir, model_cols)
        print(f"Saved HTML report: {html_path}")

    if mode in ["txt", "both"]:
        txt_dir = output_dir / "txt"
        txt_dir.mkdir(parents=True, exist_ok=True)
        for _, row in df.iterrows():
            src = Path(row["file"])
            out_txt = txt_dir / (src.stem + "_score.txt")
            with open(out_txt, "w", encoding="utf-8") as f:
                f.write(f"Average Score: {row['avg_score']:.4f}\n{'-'*50}\n")
                if include_prompts and "prompt" in df.columns:
                    f.write(f"Prompt: {row['prompt']}\n{'-'*50}\n")
                f.write(f"{'Model':<20} {'Raw':<10} {'Norm':<10} {'Weight':<10}\n")
                for m in model_cols:
                    if pd.notna(row[m]):
                        f.write(f"{m:<20} {row[m]:7.4f}    {row[f'{m}_norm']:.4f}    {effective_weights.get(m, 1.0):.2f}\n")
                    else:
                        f.write(f"{m:<20} {'FAILED':<10} {'FAILED':<10} {'N/A':<10}\n")
                if "identity_verdict" in df.columns:
                    idv = row.get("identity_verdict", "no_face")
                    dist = row.get("identity_distance", float("nan"))
                    dist_text = f"{dist:.4f}" if pd.notna(dist) else "n/a"
                    f.write(f"{'-'*50}\nIdentity similarity: {idv} (distance={dist_text})\n")
        print(f"Saved TXT reports: {txt_dir}")

    summary: Dict[str, object] = {
        "images": len(df),
        "failed": int(df["avg_score"].isna().sum()),
        "tiers": 0,
    }

    if mode in ["hierarchy", "both"]:
        finite_scores = df["avg_score"].dropna().values
        boundaries, effective_tiers = clustering.compute_boundaries(finite_scores, tiers, clustering_method, seed)
        summary["tiers"] = effective_tiers
        summary["boundaries"] = boundaries.tolist()

        print(f"\nApplying {clustering_method.upper()} clustering ({effective_tiers} tiers)...")
        if HAS_VIZ and finite_scores.size:
            visualize_clustering(finite_scores, boundaries, clustering_method, output_dir)
        tier_indices = clustering.assign_tiers(finite_scores, boundaries, effective_tiers)
        print(f"\nCluster stats ({clustering_method}):")
        for i in range(effective_tiers):
            cs = finite_scores[np.asarray(tier_indices) == i]
            if len(cs) > 0:
                lo = boundaries[i] if i < len(boundaries) else float("nan")
                hi = boundaries[i + 1] if i + 1 < len(boundaries) else float("nan")
                print(f"  Tier {i+1:2d}: {len(cs):4d} | [{lo:.3f}-{hi:.3f}] | mean: {cs.mean():.3f}")

        boundaries_path = output_dir / "tier_boundaries.json"
        boundaries_path.write_text(json.dumps({
            "method": clustering_method,
            "requested_tiers": tiers,
            "effective_tiers": effective_tiers,
            "boundaries": boundaries.tolist(),
            "labels": tier_labels or [f"tier_{i+1}" for i in range(effective_tiers)],
        }, indent=2), encoding="utf-8")

        hdir = output_dir / "hierarchy"
        failed_dir_path = output_dir / "failed"
        scores = df["avg_score"].values
        all_tier_indices = clustering.assign_tiers(
            [float(s) if pd.notna(s) else float("nan") for s in scores],
            boundaries, effective_tiers,
        )
        for row_idx, (_, row) in enumerate(df.iterrows()):
            src = Path(row["file"])
            tier_idx = all_tier_indices[row_idx]
            if tier_idx < 0:
                if failed_dir:
                    ddir = failed_dir_path
                else:
                    continue
            else:
                label = tier_labels[tier_idx] if tier_labels and tier_idx < len(tier_labels) else str(tier_idx + 1)
                ddir = hdir / label
            ddir.mkdir(parents=True, exist_ok=True)
            dest = ddir / src.name
            c = 1
            while dest.exists():
                dest = ddir / f"{src.stem}_{c}{src.suffix}"
                c += 1
            if copy_mode == "move":
                shutil.move(str(src), str(dest))
            elif copy_mode == "link":
                try:
                    os.link(str(src), str(dest))
                except Exception:
                    shutil.copy2(src, dest)
            else:
                shutil.copy2(src, dest)
        print(f"Saved hierarchy: {hdir}")
        if failed_dir and summary["failed"]:
            print(f"Saved failed images: {failed_dir_path}")

    return summary
