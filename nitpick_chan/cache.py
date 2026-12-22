"""
Score cache for incremental scoring/resume.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np


def make_cache_key(
    file_path: Union[str, Path],
    model_name: str,
    repo: str,
    prompt: str = "",
    *,
    dtype: Optional[str] = None,
    max_side: Optional[int] = None,
    preprocess_fp: Optional[str] = None,
    ckpt_fp: Optional[str] = None,
    score_version: int = 2,
) -> str:
    """Cache key for a raw model score (never for ensemble/normalized results).

    Includes image identity (path+mtime+size), model/repo, prompt hash, and the
    inference fingerprint: dtype, max-side, preprocessing fingerprint, checkpoint
    fingerprint and scoring implementation version. Changing any of these must
    invalidate cached raw scores.
    """
    path = Path(file_path)
    try:
        st = path.stat()
        file_part = f"{path.resolve()}|{int(st.st_mtime)}|{st.st_size}"
    except Exception:
        file_part = str(path.resolve())
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else ""
    raw = (
        f"v{score_version}|{file_part}|{model_name}|{repo}|{prompt_hash}|"
        f"{dtype or ''}|{max_side if max_side is not None else ''}|"
        f"{preprocess_fp or ''}|{ckpt_fp or ''}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_context(
    model_name: str,
    reg: Dict,
    dtype: Optional[str] = None,
    max_side: Optional[int] = None,
    ckpt_fp: Optional[str] = None,
) -> Dict:
    """Return the inference fingerprint arguments shared by scorer and score_model."""
    cls_name = getattr(reg.get("class"), "__name__", str(reg.get("class", "")))
    repo = str(reg.get("repo", ""))
    # aspect_preserving changes the effective image pipeline; include it only when
    # set so cache keys of unflagged models stay byte-identical (no mass invalidation).
    ap_flag = "|aspect" if reg.get("aspect_preserving") else ""
    preprocess_fp = hashlib.sha256(
        f"{cls_name}|{repo}|{dtype or ''}|{max_side if max_side is not None else ''}{ap_flag}".encode("utf-8")
    ).hexdigest()
    return {
        "dtype": dtype,
        "max_side": max_side,
        "preprocess_fp": preprocess_fp,
        "ckpt_fp": ckpt_fp,
    }


def make_cache_key_for(
    file_path: Union[str, Path],
    model_name: str,
    reg: Dict,
    prompt: str = "",
    dtype: Optional[str] = None,
    max_side: Optional[int] = None,
    ckpt_fp: Optional[str] = None,
) -> str:
    """Single source of truth for raw-score cache keys (scorer, eval, score_model)."""
    ctx = cache_context(model_name, reg, dtype=dtype, max_side=max_side, ckpt_fp=ckpt_fp)
    return make_cache_key(file_path, model_name, str(reg.get("repo", "")), prompt, **ctx)


def checkpoint_fingerprint(repo: Union[str, Path]) -> str:
    """Fingerprint a local checkpoint directory (model.safetensors mtime/size)."""
    p = Path(repo)
    if not p.exists():
        return ""
    candidates = sorted(p.glob("*.safetensors")) + sorted(p.glob("*.bin"))
    h = hashlib.sha256()
    for f in candidates:
        try:
            st = f.stat()
            h.update(f"{f.name}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
        except OSError:
            pass
    return h.hexdigest()[:16] if candidates else ""


class ScoreCache:
    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path else None
        self.data: Dict[str, float] = {}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {str(k): float(v) for k, v in loaded.items() if isinstance(v, (int, float))}
            except Exception:
                self.data = {}

    def get(self, key: str) -> Optional[float]:
        val = self.data.get(key)
        if val is None:
            return None
        try:
            val = float(val)
        except Exception:
            return None
        if not np.isfinite(val):
            return None
        return val

    def set(self, key: str, value: float) -> None:
        if np.isfinite(value):
            self.data[key] = float(value)

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
