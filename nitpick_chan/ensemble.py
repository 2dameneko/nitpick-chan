"""
Score normalization, calibration weights, and HTML report helpers.
"""

import html
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd


def load_calibration(path: Optional[Union[str, Path]]) -> Dict[str, object]:
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception as exc:
        print(f"[Warn] Could not read calibration file {path}: {exc}", file=sys.stderr)
    return {}


def effective_weights(
    weights: Dict[str, float],
    calibration: Optional[Dict[str, object]],
    model_cols: List[str],
) -> Dict[str, float]:
    effective = dict(weights)
    if calibration and isinstance(calibration.get("weights"), dict):
        for m, w in calibration["weights"].items():
            if m in model_cols:
                try:
                    effective[m] = float(w)
                except Exception:
                    pass
    return effective


def normalize_scores(
    df: pd.DataFrame,
    model_cols: List[str],
    weights: Dict[str, float],
    calibration: Optional[Dict[str, object]] = None,
    normalization: Optional[str] = None,
) -> pd.DataFrame:
    """Add per-model normalized columns and weighted average score.

    Normalization is per-column over finite scores: min-max by default, or
    z-score when calibration specifies ``"normalization": "zscore"`` or the
    explicit ``normalization`` argument is given. Missing/NaN/inf scores stay
    NaN in normalized columns (never silently become a valid value). The
    weighted average is computed per row over available finite models only;
    rows with no finite model scores get NaN (failed), not a biased 0.5 fill.

    Supported normalization modes: minmax, zscore, robust_zscore (median/MAD,
    clipped to +/-3), rank (percentile rank within the column).
    """
    effective = effective_weights(weights, calibration, model_cols)
    norm_mode = "minmax"
    if normalization:
        norm_mode = str(normalization).lower()
    elif calibration and isinstance(calibration.get("normalization"), str):
        norm_mode = calibration["normalization"].lower()
    if norm_mode not in ("minmax", "zscore", "robust_zscore", "rank"):
        raise ValueError(f"Unknown normalization: {norm_mode}")
    norm_cols: List[str] = []
    norm_model_cols: List[str] = []
    for col in model_cols:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        mask = np.isfinite(x)
        if not mask.any():
            continue
        valid = x[mask]
        nc = f"{col}_norm"
        normalized = np.full(len(x), np.nan, dtype=np.float64)
        if norm_mode == "zscore":
            mu = valid.mean()
            sd = valid.std(ddof=0)
            normalized[mask] = (valid - mu) / sd if sd > 1e-12 else 0.0
        elif norm_mode == "robust_zscore":
            med = np.median(valid)
            mad = np.median(np.abs(valid - med))
            scale = 1.4826 * mad
            normalized[mask] = np.clip((valid - med) / scale, -3.0, 3.0) if scale > 1e-12 else 0.0
        elif norm_mode == "rank":
            order = np.argsort(valid, kind="stable")
            ranks = np.empty(len(valid), dtype=np.float64)
            ranks[order] = np.arange(len(valid), dtype=np.float64)
            normalized[mask] = ranks / max(1.0, len(valid) - 1.0)
        else:
            mn, mx = valid.min(), valid.max()
            normalized[mask] = (valid - mn) / (mx - mn) if mx > mn else 0.5
        df[nc] = normalized
        norm_cols.append(nc)
        norm_model_cols.append(col)

    if norm_cols:
        vals = df[norm_cols].to_numpy(dtype=float)
        w = np.array([float(effective.get(col, 1.0)) for col in norm_model_cols], dtype=float)
        finite = np.isfinite(vals)
        weighted = np.where(finite, vals * w[None, :], 0.0).sum(axis=1)
        weight_sum = np.where(finite, w[None, :], 0.0).sum(axis=1)
        avg = np.full(len(df), np.nan)
        positive = weight_sum > 0
        avg[positive] = weighted[positive] / weight_sum[positive]
        df["avg_score"] = avg
    else:
        df["avg_score"] = np.nan
    return df


def generate_html_report(df: pd.DataFrame, output_dir: Path, model_cols: List[str]) -> Path:
    """Write a simple HTML report with thumbnails and per-model score stats."""
    rows_html: List[str] = []
    for _, row in df.iterrows():
        src = Path(row["file"])
        avg = row["avg_score"]
        avg_text = f"{avg:.4f}" if pd.notna(avg) else "FAILED"
        cells = []
        for m in model_cols:
            val = row.get(m, float("nan"))
            cells.append(f"{val:.4f}" if pd.notna(val) else "FAILED")
        id_cells = ""
        if "identity_verdict" in df.columns:
            idv = str(row.get("identity_verdict", "no_face"))
            dist = row.get("identity_distance", float("nan"))
            dist_text = f"{dist:.4f}" if pd.notna(dist) else "n/a"
            id_cells = f"<td>{html.escape(idv)}</td><td>{html.escape(dist_text)}</td>"
        rows_html.append(
            f"<tr><td><img src='{html.escape(src.as_uri())}' loading='lazy' style='max-height:80px'></td>"
            f"<td>{html.escape(src.name)}</td><td>{avg_text}</td>"
            f"<td>{html.escape(', '.join(cells))}</td>{id_cells}</tr>"
        )
    stats: List[str] = []
    for m in model_cols:
        vals = df[m].dropna()
        if vals.empty:
            stats.append(f"<li>{html.escape(m)}: no valid scores</li>")
        else:
            stats.append(f"<li>{html.escape(m)}: min={vals.min():.4f} max={vals.max():.4f} mean={vals.mean():.4f}</li>")
    html_text = (
        "<!doctype html><html><head><meta charset='utf-8'><title>nitpick-chan report</title>"
        "<style>body{font-family:sans-serif;margin:20px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ddd;padding:4px 8px}</style></head><body>"
        f"<h1>nitpick-chan scoring report</h1><p>Images: {len(df)}</p><ul>{''.join(stats)}</ul>"
        "<table><thead><tr><th>Thumbnail</th><th>File</th><th>Avg score</th><th>Per-model raw scores</th>"
        + ("<th>Identity verdict</th><th>Identity distance</th>" if "identity_verdict" in df.columns else "")
        + "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )
    path = output_dir / "report.html"
    path.write_text(html_text, encoding="utf-8")
    return path
