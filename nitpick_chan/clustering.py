"""
Score clustering and tier assignment.
"""

import sys
from typing import Iterable, List, Optional, Tuple

import numpy as np

# Effective method of the most recent compute_boundaries call (jenks may fall back
# to percentile when jenkspy is unavailable); reported alongside requested method.
_LAST_EFFECTIVE_METHOD = None


def clustering_effective_method() -> Optional[str]:
    return _LAST_EFFECTIVE_METHOD


def _finite(scores: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(scores), dtype=float)
    return arr[np.isfinite(arr)]


def kmeans_breaks(data: np.ndarray, n_classes: int, seed: int = 42) -> np.ndarray:
    from sklearn.cluster import KMeans
    data = np.asarray(data, dtype=float)
    if n_classes <= 1 or data.size == 0:
        return np.array([data.min(), data.max()]) if data.size else np.array([])
    centers = np.sort(KMeans(n_clusters=n_classes, random_state=seed, n_init=10).fit(data.reshape(-1, 1)).cluster_centers_.flatten())
    return np.array([data.min()] + [(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)] + [data.max()])


def gmm_breaks(data: np.ndarray, n_classes: int, seed: int = 42) -> np.ndarray:
    from sklearn.mixture import GaussianMixture
    data = np.asarray(data, dtype=float)
    if n_classes <= 1 or data.size == 0:
        return np.array([data.min(), data.max()]) if data.size else np.array([])
    means = np.sort(GaussianMixture(n_components=n_classes, random_state=seed, n_init=5).fit(data.reshape(-1, 1)).means_.flatten())
    return np.array([data.min()] + [(means[i] + means[i + 1]) / 2 for i in range(len(means) - 1)] + [data.max()])


def percentile_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        return np.array([])
    return np.percentile(data, np.linspace(0, 100, n_classes + 1))


def equal_width_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        return np.array([])
    return np.linspace(data.min(), data.max(), n_classes + 1)


def jenks_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    """Return monotone thresholds separating Jenks classes.

    jenkspy returns inclusive upper bounds of each class (e.g. [1, 2, 101] for
    [1, 2, 100, 101] with 2 classes). Those are class maxima, not cut points:
    assigning with searchsorted(side="right") would push a value equal to an
    internal bound into the next tier. Convert each internal upper bound into a
    midpoint between it and the next unique observed value, so the returned
    array has the same contract as kmeans/gmm/percentile thresholds:
    [min, threshold_1, ..., threshold_{n-1}, max].
    """
    data = np.asarray(data, dtype=np.float64)
    if data.size == 0:
        return np.array([])
    if n_classes <= 1:
        return np.array([data.min(), data.max()])
    try:
        import jenkspy
    except ImportError:
        print("[Warn] jenkspy unavailable; using percentile", file=sys.stderr)
        return percentile_breaks(data, n_classes)
    raw = np.asarray(jenkspy.jenks_breaks(data, n_classes), dtype=np.float64)
    values = np.unique(data)
    upper = raw[1:-1]
    next_idx = np.searchsorted(values, upper, side="right")
    if np.any(next_idx >= len(values)):
        raise ValueError("Invalid Jenks internal boundary")
    next_values = values[next_idx]
    thresholds = upper + (next_values - upper) / 2.0
    thresholds = np.where(thresholds > upper, thresholds, np.nextafter(upper, next_values))
    return np.concatenate([[data.min()], thresholds, [data.max()]])


def compute_boundaries(scores: Iterable[float], tiers: int, method: str = "jenks", seed: int = 42) -> Tuple[np.ndarray, int]:
    """Compute tier boundaries, clamping tiers to unique values and sample count.

    Returns (boundaries, effective_tiers). boundaries has effective_tiers + 1 values.
    """
    finite = _finite(scores)
    if finite.size == 0:
        return np.array([]), 0
    requested = max(1, int(tiers))
    n_unique = len(np.unique(finite))
    n_samples = finite.size
    effective = max(1, min(requested, n_unique, n_samples))
    if effective < requested:
        print(f"[Warn] tiers clamped from {requested} to {effective} (unique={n_unique}, samples={n_samples})", file=sys.stderr)

    methods = {
        "jenks": lambda d, n: jenks_breaks(d, n),
        "kmeans": lambda d, n: kmeans_breaks(d, n, seed),
        "gmm": lambda d, n: gmm_breaks(d, n, seed),
        "percentile": lambda d, n: percentile_breaks(d, n),
        "equal_width": lambda d, n: equal_width_breaks(d, n),
    }
    if method not in methods:
        raise ValueError(f"Unknown clustering method: {method}")
    boundaries = np.asarray(methods[method](finite, effective), dtype=float)
    boundaries = np.sort(boundaries)
    effective_method = method
    if boundaries.size != effective + 1:
        boundaries = percentile_breaks(finite, effective)
        effective_method = "percentile"
    global _LAST_EFFECTIVE_METHOD
    _LAST_EFFECTIVE_METHOD = effective_method
    return boundaries, effective


def assign_tier(score: float, boundaries: np.ndarray, effective_tiers: Optional[int] = None) -> int:
    """Return 0-based tier index for a finite score, or -1 for NaN/failed."""
    if score is None or not np.isfinite(score):
        return -1
    boundaries = np.asarray(boundaries, dtype=float)
    if boundaries.size == 0:
        return 0
    tiers = effective_tiers if effective_tiers is not None else max(0, boundaries.size - 1)
    if tiers <= 1:
        return 0
    thresholds = boundaries[1:-1]
    if thresholds.size == 0:
        return 0
    idx = int(np.searchsorted(thresholds, score, side="right"))
    return max(0, min(idx, tiers - 1))


def assign_tiers(scores: Iterable[float], boundaries: np.ndarray, effective_tiers: Optional[int] = None) -> List[int]:
    """Vectorized tier assignment. Returns list aligned with scores; NaN -> -1."""
    arr = np.asarray(list(scores), dtype=float)
    out = np.full(arr.shape, -1, dtype=int)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return out.tolist()
    boundaries = np.asarray(boundaries, dtype=float)
    if boundaries.size == 0:
        out[finite_mask] = 0
        return out.tolist()
    tiers = effective_tiers if effective_tiers is not None else max(0, boundaries.size - 1)
    if tiers <= 1:
        out[finite_mask] = 0
        return out.tolist()
    thresholds = boundaries[1:-1]
    if thresholds.size == 0:
        out[finite_mask] = 0
        return out.tolist()
    idx = np.searchsorted(thresholds, arr[finite_mask], side="right")
    out[finite_mask] = np.clip(idx, 0, tiers - 1)
    return out.tolist()
