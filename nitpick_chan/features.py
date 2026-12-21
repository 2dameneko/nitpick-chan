"""
Shared helpers for extracting feature tensors and logit scale from transformers/imscore models.
"""

from typing import Any

import torch


def extract_feature_tensor(output: Any) -> torch.Tensor:
    """Normalize transformers get_image_features/get_text_features output to a tensor."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple):
        for item in output:
            if isinstance(item, torch.Tensor) and item.ndim >= 2:
                return item
        raise TypeError("Feature output tuple contains no tensor")
    if hasattr(output, "pooler_output") and isinstance(output.pooler_output, torch.Tensor):
        return output.pooler_output
    if hasattr(output, "image_embeds") and isinstance(output.image_embeds, torch.Tensor):
        return output.image_embeds
    if hasattr(output, "text_embeds") and isinstance(output.text_embeds, torch.Tensor):
        return output.text_embeds
    if hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
        return output.last_hidden_state
    raise TypeError(f"Unsupported feature output type: {type(output).__name__}")


def get_logit_scale(model: Any) -> torch.Tensor:
    if hasattr(model, "logit_scale"):
        return model.logit_scale.exp().clamp(max=100.0)
    base = getattr(model, "base_model", None)
    inner = getattr(base, "model", None) if base is not None else None
    if inner is not None and hasattr(inner, "logit_scale"):
        return inner.logit_scale.exp().clamp(max=100.0)
    raise AttributeError("Model has no logit_scale")
