#!/usr/bin/env python3
"""Sort images by character identity similarity (CCIP diff to reference) into 10 tiers.

Higher tier number = MORE similar to the character reference (identity_10 = best, like aesthetic
tiers); lower = less similar. Images with no face or NaN distance go to no_face/. Optional ACE
cosine is reported alongside.
"""
import argparse
import json
import shutil
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from nitpick_chan import files as common_files
from nitpick_chan import identity, reporting


def main(argv=None):
    p = argparse.ArgumentParser(description="Sort images by character identity similarity")
    p.add_argument("input", type=Path, help="Input folder with images")
    p.add_argument("--output", type=Path, default=None, help="Output folder (default: <input>_identity_sorted)")
    p.add_argument("--tiers", type=int, default=10)
    p.add_argument("--reference", type=Path, required=True, help="JSON with reference_crops")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--ccip-threshold", type=float, default=0.16)
    p.add_argument("--ace-threshold", type=float, default=0.45)
    p.add_argument("--clustering", choices=["jenks", "percentile", "kmeans", "gmm"], default="jenks")
    p.add_argument("--copy-mode", choices=["copy", "move", "link"], default="copy")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    input_path = args.input.resolve()
    output_dir = args.output.resolve() if args.output else input_path.parent / f"{input_path.name}_identity_sorted"
    output_dir.mkdir(parents=True, exist_ok=True)
    files = common_files.gather_files(input_path, recursive=True)
    if not files:
        print("No images found.")
        return 0
    print(f"Found {len(files)} images")

    ref_crops = identity.parse_reference(args.reference)
    scorer = identity.IdentityScorer(models_dir=str(args.models_dir),
                                     ccip_thr=args.ccip_threshold, ace_thr=args.ace_threshold)
    n_ref = scorer.set_reference(ref_crops)
    if n_ref == 0:
        print("[Error] identity reference empty or models missing.", file=sys.stderr)
        return 1
    print(f"Identity scorer ready: reference crops={n_ref}")

    scores = scorer.score_images([str(f) for f in files])
    df = pd.DataFrame(scores)
    df["file"] = [str(f) for f in files]
    df["filename"] = [f.name for f in files]
    df["identity_distance"] = df["identity_distance"].astype(float)
    csv_path = output_dir / "identity_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Saved CSV: {csv_path}")

    # cluster by identity_distance (lower = more similar) into tiers
    finite = df["identity_distance"].dropna().values
    if finite.size == 0:
        print("No finite identity distances; nothing to sort.")
        return 0
    boundaries, effective = reporting.clustering.compute_boundaries(
        finite, args.tiers, args.clustering, args.seed)

    # tier index: lower distance = lower tier index; inverted below so HIGHER folder number = more similar
    tier_indices = reporting.clustering.assign_tiers(
        [float(x) if pd.notna(x) else np.nan for x in df["identity_distance"]], boundaries, effective)
    hdir = output_dir / "identity_tiers"
    for row_idx, (_, row) in enumerate(df.iterrows()):
        src = Path(row["file"])
        ti = tier_indices[row_idx]
        if ti is None or ti < 0 or (isinstance(ti, float) and np.isnan(ti)):
            ddir = output_dir / "no_face"
        else:
            ddir = hdir / f"identity_{effective - int(ti):02d}"
        ddir.mkdir(parents=True, exist_ok=True)
        dest = ddir / src.name
        c = 1
        while dest.exists():
            dest = ddir / f"{src.stem}_{c}{src.suffix}"
            c += 1
        if args.copy_mode == "move":
            shutil.move(str(src), str(dest))
        elif args.copy_mode == "link":
            try:
                import os
                os.link(str(src), str(dest))
            except Exception:
                shutil.copy2(str(src), str(dest))
        else:
            shutil.copy2(str(src), str(dest))
    print(f"Saved identity tiers: {hdir}")
    # summary
    counts = df["identity_verdict"].value_counts()
    print("Verdict counts:", dict(counts))
    print(f"Done. Results: {output_dir}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())