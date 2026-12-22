"""
Facade for core scoring utilities: registry, model loading/preprocessing, score cache.
"""

from .registry import load_model_config
from .models import (
    MODEL_CLASSES,
    CustomPickScorer,
    resolve_device,
    resolve_dtype,
    _from_pretrained_with_fallback,
    load_model,
    capture_transform,
    disable_model_transforms,
    apply_aspect_preserving,
    load_image_tensor,
    prepare_image,
    prepare_batch,
    score_model,
)
from .cache import make_cache_key, make_cache_key_for, cache_context, checkpoint_fingerprint, ScoreCache
from .features import extract_feature_tensor, get_logit_scale

# Backward-compatible aliases used by tests / external callers.
_extract_feature_tensor = extract_feature_tensor

