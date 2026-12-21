"""Standalone weighted z-score ensemble for multi-model aesthetic/preference scoring.

Drop this single file into any project. It combines raw scores from several
scorer models into one comparable score. Each model's raw outputs are converted
to z-scores (per frozen calibration, or fitted from a reference set), then a
weighted average is taken. Missing / NaN scores for some model are handled by
renormalizing the remaining weights (never silently biasing the result).

Typical flow:

    from ensemble import ZScoreEnsemble

    # 1) Fit once on a reference set of raw scores (e.g. a validation batch):
    ens = ZScoreEnsemble()
    ens.fit({
        "clip_head":  [3.1, 2.9, 5.2, ...],
        "siglip_head": [4.4, 4.1, 6.0, ...],
        "my_lora":     [0.21, 0.19, 0.42, ...],
    })
    ens.save("ensemble_calibration.json")

    # 2) Score anywhere later (frozen calibration):
    ens = ZScoreEnsemble.load("ensemble_calibration.json")
    final = ens.score({"clip_head": 3.4, "siglip_head": 4.9, "my_lora": 0.30})

    # 3) Or combine a whole matrix:
    finals = ens.score_rows([
        {"clip_head": 3.1, "siglip_head": 4.4, "my_lora": 0.21},
        {"clip_head": 5.0, "siglip_head": 6.1},   # my_lora missing -> renormalized
    ])

Calibration file format (JSON):
    {
      "normalization": "zscore",            // or "minmax"
      "members": {
        "<name>": {"weight": 1.0, "mu": 3.7, "sd": 0.9},   // zscore
        "<name>": {"weight": 1.0, "min": 1.0, "max": 9.0}  // minmax
      }
    }

No third-party dependencies (stdlib only).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Union

_MISSING = float("nan")


def _is_finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class ZScoreEnsemble:
    """Combine scores of several models via per-member normalization + weighted mean."""

    def __init__(self, normalization: str = "zscore", members: Optional[Dict[str, dict]] = None):
        norm = str(normalization).lower()
        if norm not in ("zscore", "minmax"):
            raise ValueError(f"Unknown normalization: {normalization!r}")
        self.normalization = norm
        self.members: Dict[str, dict] = dict(members or {})

    # ------------------------------------------------------------------ fit
    def fit(self, reference: Mapping[str, Iterable[float]], weights: Optional[Mapping[str, float]] = None) -> "ZScoreEnsemble":
        """Compute per-member calibration statistics from a reference set.

        ``reference`` maps member name -> iterable of raw scores observed on a
        representative corpus (the same kind of corpus the ensemble will be
        used on; z-scores are only comparable within that scale).
        """
        for name, values in reference.items():
            vals = [float(v) for v in values if _is_finite(v)]
            if not vals:
                raise ValueError(f"No finite reference scores for member {name!r}")
            stats = {"weight": float(weights.get(name, 1.0)) if weights else 1.0}
            if self.normalization == "zscore":
                mu = sum(vals) / len(vals)
                var = sum((v - mu) ** 2 for v in vals) / len(vals)
                stats["mu"] = mu
                stats["sd"] = math.sqrt(var)
            else:
                stats["min"] = min(vals)
                stats["max"] = max(vals)
            self.members[name] = stats
        return self

    # -------------------------------------------------------------- scoring
    def _normalize(self, name: str, raw: float) -> float:
        stats = self.members[name]
        raw = float(raw)
        if self.normalization == "zscore":
            sd = float(stats.get("sd", 0.0))
            mu = float(stats.get("mu", 0.0))
            return (raw - mu) / sd if sd > 1e-12 else 0.0
        lo, hi = float(stats.get("min", 0.0)), float(stats.get("max", 0.0))
        return (raw - lo) / (hi - lo) if hi > lo else 0.5

    def score(self, row: Mapping[str, float]) -> float:
        """Combined score for one item. NaN if no member has a finite score.

        Members present in ``row`` but absent from the calibration are ignored
        (with NaN results they behave the same as missing ones).
        """
        total = weight_sum = 0.0
        for name, weight in ((m, float(s.get("weight", 1.0))) for m, s in self.members.items()):
            value = row.get(name, None)
            if weight == 0.0 or not _is_finite(value):
                continue
            try:
                norm = self._normalize(name, value)
            except KeyError:
                continue
            if not math.isfinite(norm):
                continue
            total += norm * weight
            weight_sum += weight
        return total / weight_sum if weight_sum > 0 else _MISSING

    def score_rows(self, rows: Iterable[Mapping[str, float]]) -> List[float]:
        return [self.score(row) for row in rows]

    # --------------------------------------------------------------- config
    def to_dict(self) -> dict:
        return {"normalization": self.normalization, "members": self.members}

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "ZScoreEnsemble":
        # Tolerate the nitpick-chan calibration shape:
        # {"normalization": "zscore", "weights": {name: w}} -> equal-fit stats
        if "members" not in data and isinstance(data.get("weights"), dict):
            members = {name: {"weight": float(w)} for name, w in data["weights"].items()}
            return cls(data.get("normalization", "zscore"), members)
        return cls(data.get("normalization", "zscore"), data.get("members", {}))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ZScoreEnsemble":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def fit_weights(self, weights: Mapping[str, float]) -> "ZScoreEnsemble":
        for name, weight in weights.items():
            self.members.setdefault(name, {})["weight"] = float(weight)
        return self


if __name__ == "__main__":
    # Self-test.
    rng_a = [3.0 + 0.1 * i for i in range(100)]
    rng_b = [10.0 + 0.5 * i for i in range(100)]
    ens = ZScoreEnsemble().fit({"a": rng_a, "b": rng_b}, weights={"a": 1.0, "b": 2.0})
    # Perfectly correlated members -> combined z must equal each member's z.
    za = (rng_a[40] - ens.members["a"]["mu"]) / ens.members["a"]["sd"]
    zb = (rng_b[40] - ens.members["b"]["mu"]) / ens.members["b"]["sd"]
    combined = ens.score({"a": rng_a[40], "b": rng_b[40]})
    assert abs(combined - (za + 2 * zb) / 3) < 1e-9, combined
    # Missing member: weights renormalized -> equals the remaining member's z.
    partial = ens.score({"b": rng_b[40]})
    assert abs(partial - zb) < 1e-9, partial
    assert math.isnan(ens.score({}))
    ens.save("_ens_test.json")
    assert ZScoreEnsemble.load("_ens_test.json").score({"a": rng_a[40], "b": rng_b[40]}) - combined < 1e-12
    Path("_ens_test.json").unlink()
    print("ensemble.py self-test OK")
