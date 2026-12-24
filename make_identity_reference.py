#!/usr/bin/env python3
"""Build precomputed identity reference features (.npz) from face crops JSON.

Images stay local (datasets/ is gitignored); the npz holds CCIP feats + ACE embs (~50 KB)
and is committed under references/. Identity scoring then works without the reference crop
images. Rebuild after re-marking good folders:
    python make_identity_reference.py --crops-json datasets/my_dataset/identity_reference.json \
        --out references/identity_reference.npz
"""
import argparse
import json
import sys
from pathlib import Path

from nitpick_chan import identity


def main(argv=None):
    p = argparse.ArgumentParser(description="Build identity reference npz from crops")
    p.add_argument("--crops-json", type=Path, required=True, help="JSON with reference_crops list")
    p.add_argument("--out", type=Path, required=True, help="Output .npz path")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--ccip-threshold", type=float, default=identity.DEFAULT_CCIP_THR)
    p.add_argument("--ace-threshold", type=float, default=identity.DEFAULT_ACE_THR)
    args = p.parse_args(argv)

    crops = identity.parse_reference(args.crops_json)
    if not crops:
        print("[Error] no reference_crops in JSON", file=sys.stderr)
        return 1
    sc = identity.IdentityScorer(models_dir=str(args.models_dir),
                                 ccip_thr=args.ccip_threshold, ace_thr=args.ace_threshold)
    n = sc.set_reference(crops)
    if n == 0:
        print("[Error] reference empty or models missing", file=sys.stderr)
        return 1
    try:
        src = json.loads(Path(args.crops_json).read_text(encoding="utf-8"))
        good_folders = src.get("good_folders") if isinstance(src, dict) else None
    except Exception:
        good_folders = None
    meta = {
        "ccip_threshold": args.ccip_threshold,
        "ace_threshold": args.ace_threshold,
        "n_ref": n,
        "good_folders": good_folders,
        "sources": [Path(c).name for c in crops],
    }
    sc.save_reference_features(args.out, meta)
    emb_shape = None if sc._ref_emb is None else list(sc._ref_emb.shape)
    print(f"Saved {args.out}: ref_feat={list(sc._ref_feat.shape)}, ref_emb={emb_shape}, "
          f"good_folders={good_folders}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
