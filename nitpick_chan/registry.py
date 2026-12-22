"""
Model registry loaded from models.yaml.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import yaml

from .models import MODEL_CLASSES


def load_model_config(path: Union[str, Path] = None) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[str]]]:
    """Load models.yaml and resolve class names to actual classes."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "models.yaml"
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw_models = data.get("models", {}) or {}
    registry: Dict[str, Dict[str, Any]] = {}
    for name, info in raw_models.items():
        cls_name = info.get("class")
        if cls_name not in MODEL_CLASSES:
            raise ValueError(f"Unknown model class '{cls_name}' for model '{name}'")
        registry[name] = {
            "class": MODEL_CLASSES[cls_name],
            "repo": str(info.get("repo", "")),
            "multimodal": bool(info.get("multimodal", False)),
            "default_weight": float(info.get("default_weight", 1.0)),
        }
        if info.get("dtype"):
            registry[name]["dtype"] = str(info["dtype"])
        if info.get("aspect_preserving"):
            registry[name]["aspect_preserving"] = True
    presets = {k: list(v) for k, v in (data.get("presets", {}) or {}).items()}
    return registry, presets
