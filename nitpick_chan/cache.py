"""
Score cache for incremental scoring/resume.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np


def make_cache_key(file_path: Union[str, Path], model_name: str, repo: str, prompt: str = "") -> str:
    path = Path(file_path)
    try:
        st = path.stat()
        file_part = f"{path.resolve()}|{int(st.st_mtime)}|{st.st_size}"
    except Exception:
        file_part = str(path.resolve())
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else ""
    raw = f"{file_part}|{model_name}|{repo}|{prompt_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
