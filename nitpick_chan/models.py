"""
Model loading, preprocessing, image loading, and scoring.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

try:
    import cv2
except ImportError:
    cv2 = None

from imscore.aesthetic.model import (
    ShadowAesthetic, CLIPAestheticScorer, SiglipAestheticScorer,
    Dinov2AestheticScorer, LAIONAestheticScorer,
)
from imscore.hps.model import HPSv2
from imscore.mps.model import MPS
from imscore.imreward.model import ImageReward
from imscore.preference.model import SiglipPreferenceScorer, CLIPScore
from imscore.pickscore.model import PickScorer
from imscore.cyclereward.model import CycleReward
from imscore.evalmuse.model import EvalMuse
from imscore.hpsv3.model import HPSv3

from transformers import AutoModel, AutoProcessor

from .cache import ScoreCache, make_cache_key, make_cache_key_for, cache_context, checkpoint_fingerprint


def _extract_feature_tensor(output: Any) -> torch.Tensor:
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


def split_repo_subfolder(repo: str) -> Tuple[str, Optional[str]]:
    """Split "owner/name/subfolder" HF references into (repo_id, subfolder).

    Local paths (existing dirs, Windows drives) and plain owner/name repos return (repo, None).
    """
    p = str(repo)
    if Path(p).exists():
        return p, None
    parts = p.split("/")
    if len(parts) >= 3 and all(parts[:2]) and ":" not in parts[0]:
        return "/".join(parts[:2]), "/".join(parts[2:])
    return p, None


class CustomPickScorer:
    """PickScore wrapper with canonical CLIP preprocessing."""

    def __init__(self, model: Any, processor: Any):
        self.model = model
        self.processor = processor
        self.device = next(model.parameters()).device
        img_proc = getattr(processor, "image_processor", processor)
        mean = list(getattr(img_proc, "image_mean", [0.48145466, 0.4578275, 0.40821073]))
        std = list(getattr(img_proc, "image_std", [0.26862954, 0.26130258, 0.27577711]))
        self.mean = torch.tensor(mean).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(std).view(1, 3, 1, 1).to(self.device)
        self.tform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.Normalize(mean=mean, std=std),
        ])

    @classmethod
    def from_pretrained(cls, repo: str, **kwargs):
        dtype = kwargs.pop("torch_dtype", torch.bfloat16)
        local_files_only = kwargs.pop("local_files_only", False)
        cache_dir = kwargs.pop("cache_dir", None)
        model_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        if local_files_only:
            model_kwargs["local_files_only"] = True
        if cache_dir:
            model_kwargs["cache_dir"] = cache_dir
        repo_id, subfolder = split_repo_subfolder(repo)
        if subfolder:
            model_kwargs["subfolder"] = subfolder
        model = AutoModel.from_pretrained(repo_id, **model_kwargs)
        proc_kwargs: Dict[str, Any] = {"use_fast": False}
        if local_files_only:
            proc_kwargs["local_files_only"] = True
        if cache_dir:
            proc_kwargs["cache_dir"] = cache_dir
        if subfolder:
            proc_kwargs["subfolder"] = subfolder
        try:
            processor = AutoProcessor.from_pretrained(repo_id, **proc_kwargs)
        except (TypeError, ValueError):
            proc_kwargs.pop("use_fast", None)
            processor = AutoProcessor.from_pretrained(repo_id, **proc_kwargs)
        return cls(model, processor)

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        if device is not None or dtype is not None:
            self.model = self.model.to(device=self.device, dtype=dtype) if dtype is not None else self.model.to(device=self.device)
            self.mean = self.mean.to(device=self.device, dtype=dtype or self.mean.dtype)
            self.std = self.std.to(device=self.device, dtype=dtype or self.std.dtype)
        return self

    def eval(self):
        self.model.eval()
        return self

    def _process(self, images_tensor: torch.Tensor) -> torch.Tensor:
        dtype = images_tensor.dtype
        images_tensor = self.tform(images_tensor)
        images_tensor = images_tensor.to(dtype=dtype)
        return images_tensor

    def score(self, images_tensor: torch.Tensor, prompts: List[str]):
        images_tensor = self._process(images_tensor)
        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        with torch.no_grad():
            img_feat = _extract_feature_tensor(self.model.get_image_features(pixel_values=images_tensor))
            txt_feat = self._cached_text_features(prompts, input_ids, attention_mask)
            # Keep the final similarity in float32 so bf16 scalar scores retain full resolution.
            img_feat = img_feat.float()
            txt_feat = txt_feat.float()
            img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
            logit_scale = self.model.logit_scale.float().exp().clamp(max=100.0)
            scores = logit_scale * (img_feat * txt_feat).sum(dim=-1)
        return scores

    def _cached_text_features(self, prompts, input_ids, attention_mask):
        """Cache normalized text embeddings for repeated prompts (fixed prompt mode).

        The text tower is independent of images in CLIP/PickScore, so identical
        prompts produce identical normalized embeddings; caching removes a full
        text forward per batch when scoring with one shared prompt.
        """
        cache = getattr(self, "_text_feat_cache", None)
        if cache is None:
            cache = {}
            self._text_feat_cache = cache
        out = []
        missing_idx = []
        missing_prompts = []
        for i, p in enumerate(prompts):
            key = str(p)
            if key in cache:
                out.append(cache[key])
            else:
                out.append(None)
                missing_idx.append(i)
                missing_prompts.append(key)
        if missing_idx:
            raw = _extract_feature_tensor(
                self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            ).float()
            raw = raw / raw.norm(p=2, dim=-1, keepdim=True)
            for i, key in zip(missing_idx, missing_prompts):
                cache[key] = raw[i]
                out[i] = raw[i]
        return torch.stack(out) if out else torch.empty(0, device=self.device)


MODEL_CLASSES: Dict[str, Any] = {
    "PickScorer": PickScorer,
    "HPSv2": HPSv2,
    "MPS": MPS,
    "ImageReward": ImageReward,
    "SiglipPreferenceScorer": SiglipPreferenceScorer,
    "CLIPScore": CLIPScore,
    "CycleReward": CycleReward,
    "LAIONAestheticScorer": LAIONAestheticScorer,
    "ShadowAesthetic": ShadowAesthetic,
    "CLIPAestheticScorer": CLIPAestheticScorer,
    "SiglipAestheticScorer": SiglipAestheticScorer,
    "Dinov2AestheticScorer": Dinov2AestheticScorer,
    "CustomPickScorer": CustomPickScorer,
    "EvalMuse": EvalMuse,
    "HPSv3": HPSv3,
}


def resolve_device(device_arg: str = "auto") -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[Warn] CUDA requested but not available; using CPU.", file=sys.stderr)
        return "cpu"
    if device_arg not in ("cuda", "cpu"):
        raise ValueError(f"Unknown device: {device_arg}")
    return device_arg


def resolve_dtype(dtype_arg: str = "float32") -> torch.dtype:
    if dtype_arg == "float32":
        return torch.float32
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unknown dtype: {dtype_arg}")


def _from_pretrained_with_fallback(cls: Any, repo: str, kwargs: Dict[str, Any]) -> Any:
    """Try loading with optional kwargs, dropping unsupported ones on TypeError."""
    attempts: List[Dict[str, Any]] = []
    attempts.append(dict(kwargs))
    for key in ("cache_dir", "local_files_only", "torch_dtype"):
        if key in kwargs:
            reduced = dict(kwargs)
            reduced.pop(key, None)
            attempts.append(reduced)
    attempts.append({})
    last_error = None
    for attempt in attempts:
        try:
            return cls.from_pretrained(repo, **attempt)
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not load model '{repo}'")


def _enable_fp32_score_output(model: Any) -> None:
    """Run the small score head in float32 after a reduced-precision backbone.

    bf16 scalar outputs are rounded to a coarse grid (1/32 near 5.5), which creates
    huge tie groups and distorts tier clustering and ranking. Keeping only the tiny
    head/dot-product in float32 restores score resolution at negligible cost.
    """
    import types

    if getattr(model, "_fp32_score_output", False):
        return
    cls_name = type(model).__name__
    patched = False

    if cls_name == "SiglipAestheticScorer" and hasattr(model, "head"):
        model.head.to(torch.float32)

        def score(self, pixels, prompts=None):
            pixels = self.tform(pixels)
            hiddens = self.model(pixel_values=pixels).last_hidden_state
            hiddens = torch.mean(hiddens, dim=1)
            return self.head(hiddens.float()).squeeze()

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "CLIPAestheticScorer" and hasattr(model, "head"):
        model.head.to(torch.float32)

        def score(self, pixels, prompts=None):
            pixels = self.tform(pixels)
            hiddens = self.model(pixel_values=pixels).last_hidden_state
            return self.head(hiddens[:, 0, :].float()).squeeze()

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "Dinov2AestheticScorer" and hasattr(model, "head"):
        model.head.to(torch.float32)

        def score(self, pixels, prompts=None):
            pixels = self.tform(pixels)
            hiddens = self.model(pixel_values=pixels).last_hidden_state
            hiddens = torch.cat([hiddens[:, 0], hiddens[:, 1:].mean(dim=1)], dim=1)
            return self.head(hiddens.float()).squeeze()

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "ShadowAesthetic" and hasattr(model, "classifier"):
        model.classifier.to(torch.float32)

        def score(self, pixels, prompts=None):
            pixels = self.resize(pixels)
            pixels = self.normalize(pixels)
            vit = getattr(self.model, "vit", None)
            if vit is not None:
                hiddens = vit(pixels).last_hidden_state[:, 0, :]
                logits = self.classifier(hiddens.float())
                if logits.shape[-1] == 2:
                    return (logits[:, 0] - logits[:, 1]).squeeze()
                return logits.squeeze()
            return self.model(pixels).logits.float().squeeze()

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "LAIONAestheticScorer" and hasattr(model, "mlp"):
        model.mlp.to(torch.float32)

        def score(self, pixels, prompts=None):
            pixels = self.resize(pixels)
            pixels = self.crop(pixels)
            pixels = self.normalize(pixels)
            embed = self.clip(pixel_values=pixels).image_embeds.float()
            embed = embed / torch.linalg.vector_norm(embed, dim=-1, keepdim=True)
            return self.mlp(embed).squeeze(-1)

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "PickScorer":

        def score(self, pixels, prompts):
            texts = self.processor(
                text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(pixels.device)
            pixels = self._process(pixels)
            img_feat = _extract_feature_tensor(self.model.get_image_features(pixel_values=pixels)).float()
            txt_feat = _extract_feature_tensor(self.model.get_text_features(**texts)).float()
            img_feat = img_feat / torch.norm(img_feat, dim=-1, keepdim=True)
            txt_feat = txt_feat / torch.norm(txt_feat, dim=-1, keepdim=True)
            logit_scale = self.model.logit_scale.float().exp()
            scores = logit_scale * (txt_feat @ img_feat.T)
            return torch.diagonal(scores)

        model.score = types.MethodType(score, model)
        patched = True
    elif cls_name == "EvalMuse" and hasattr(model, "itm_head"):
        model.itm_head.to(torch.float32)

        def score(self, opixels, prompts):
            pixels = self.preprocess(opixels)
            texts = self.tokenizer(
                prompts, padding="max_length", return_tensors="pt", max_length=32, truncation=True
            ).to(opixels.device)
            embeds = self.ln_vision(self.visual_encoder(pixels))
            dt = embeds.dtype
            query_tokens = self.query_tokens.to(dtype=dt).expand(len(prompts), -1, -1)
            bq, tq, _ = query_tokens.shape
            be, te, _ = embeds.shape
            query_attention_mask = torch.ones(bq, tq, device=embeds.device, dtype=dt)
            embeds_attention_mask = torch.ones(be, te, device=embeds.device, dtype=dt)
            attention_mask = torch.cat([query_attention_mask, texts.attention_mask.to(dt)], dim=1)
            output = self.Qformer.bert(
                texts.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=embeds,
                encoder_attention_mask=embeds_attention_mask,
            )
            logit = self.itm_head(output[:, :tq, :].float())
            scores = torch.nn.functional.softmax(logit, dim=2)
            return scores[:, :, 1].mean(dim=1) * 4 + 1

        model.score = types.MethodType(score, model)
        patched = True

    if patched:
        model._fp32_score_output = True


def apply_aspect_preserving(model: Any) -> bool:
    """Replace a square Resize((s, s)) in model.tform with shortest-edge resize + CenterCrop.

    A square resize distorts aspect ratio of non-square images; measured +1.8pp on
    clean_val pairwise accuracy for ava_siglip_unsampled. No-op (returns False) when
    the transform is not a Compose, already contains a CenterCrop, or has no square
    Resize.
    """
    tform = getattr(model, "tform", None)
    if not isinstance(tform, T.Compose):
        return False
    ops = list(tform.transforms)
    if any(isinstance(op, T.CenterCrop) for op in ops):
        return False
    new_ops: List[Any] = []
    changed = False
    for op in ops:
        if isinstance(op, T.Resize):
            size = op.size
            if isinstance(size, (list, tuple)) and len(size) == 2 and size[0] == size[1]:
                new_ops.append(T.Resize(size[0], interpolation=op.interpolation))
                new_ops.append(T.CenterCrop(size[0]))
                changed = True
                continue
        new_ops.append(op)
    if changed:
        model.tform = T.Compose(new_ops)
    return changed


def load_model(
    model_name: str,
    registry: Dict[str, Dict[str, Any]],
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = False,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Any:
    reg = registry[model_name]
    cls = reg["class"]
    repo = reg["repo"]
    kwargs: Dict[str, Any] = {}
    if local_files_only:
        kwargs["local_files_only"] = True
    if cache_dir:
        kwargs["cache_dir"] = str(Path(cache_dir).resolve())
    if dtype != torch.float32:
        # Ask the loader for the target precision directly; avoids a full fp32
        # checkpoint load on GPU (peak was 1.5x model size during the cast).
        kwargs["torch_dtype"] = dtype
    model = _from_pretrained_with_fallback(cls, repo, kwargs)
    # Cast before moving to GPU: wrappers that ignore torch_dtype would otherwise
    # allocate the fp32 copy in VRAM and a second reduced-precision copy on top.
    if dtype != torch.float32:
        inner = getattr(model, "model", None)
        params = list(model.parameters()) if hasattr(model, "parameters") else (
            list(inner.parameters()) if inner is not None and hasattr(inner, "parameters") else []
        )
        if params and params[0].dtype != dtype:
            model = model.to(dtype=dtype)
    model = model.to(device)
    if dtype == torch.bfloat16:
        _enable_fp32_score_output(model)
    if reg.get("aspect_preserving"):
        apply_aspect_preserving(model)
    model.eval()
    return model


def capture_transform(model: Any) -> Optional[Any]:
    """Return the model's own image transform before disabling it."""
    if hasattr(model, "tform"):
        return model.tform
    if hasattr(model, "preprocess"):
        return model.preprocess
    parts: List[Any] = []
    if hasattr(model, "resize"):
        parts.append(model.resize)
    if hasattr(model, "crop"):
        parts.append(model.crop)
    if hasattr(model, "normalize"):
        parts.append(model.normalize)
    if parts:
        return T.Compose(parts)
    return None


def disable_model_transforms(model: Any) -> None:
    """Replace transform attributes with identity so score() accepts prepared tensors."""
    for attr in ("tform", "preprocess", "resize", "crop", "normalize"):
        if hasattr(model, attr):
            setattr(model, attr, torch.nn.Identity())


_TRANSFORM_ATTRS = ("tform", "preprocess", "resize", "crop", "normalize")


def save_model_transforms(model: Any) -> Dict[str, Any]:
    saved: Dict[str, Any] = {}
    for attr in _TRANSFORM_ATTRS:
        if hasattr(model, attr):
            saved[attr] = getattr(model, attr)
    return saved


def restore_model_transforms(model: Any, saved: Dict[str, Any]) -> None:
    modules = getattr(model, "_modules", None)
    for attr, value in saved.items():
        if modules is not None and attr in modules:
            modules.pop(attr, None)
        try:
            setattr(model, attr, value)
        except TypeError:
            object.__setattr__(model, attr, value)


def load_image_tensor(path: Union[str, Path], max_side: int = 1024) -> Optional[torch.Tensor]:
    """Load an image as RGB tensor [3, H, W] in [0, 1] using cv2 (unicode-safe)."""
    if cv2 is None:
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                arr = np.asarray(img, dtype=np.uint8)
        except Exception:
            return None
    else:
        try:
            img_bytes = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            return None
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        if cv2 is not None:
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img = np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.Resampling.LANCZOS))
    tensor = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
    return tensor


def prepare_image(path: Union[str, Path], transform: Optional[Any], max_side: int = 1024, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
    tensor = load_image_tensor(path, max_side=max_side)
    if tensor is None:
        return None
    if transform is not None:
        tensor = transform(tensor)
    if dtype != torch.float32:
        tensor = tensor.to(dtype=dtype)
    return tensor


def prepare_batch(
    transform: Optional[Any],
    files: List[Path],
    max_side: int = 1024,
    workers: int = 8,
    dtype: torch.dtype = torch.float32,
    executor: Optional[ThreadPoolExecutor] = None,
) -> List[Optional[torch.Tensor]]:
    if executor is not None:
        return list(executor.map(lambda f: prepare_image(f, transform, max_side, dtype), files))
    if workers <= 0:
        workers = 1
    workers = min(workers, max(1, len(files)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda f: prepare_image(f, transform, max_side, dtype), files))


def score_model(
    model_name: str,
    reg: Dict[str, Any],
    model: Any,
    files: List[Path],
    prompts: List[str],
    batch_size: int = 16,
    max_side: int = 1024,
    workers: int = 8,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    cache: Optional[ScoreCache] = None,
    ckpt_fp: Optional[str] = None,
) -> Tuple[List[float], bool]:
    """Score files with one model. Returns (scores aligned with files, model_failed)."""
    n = len(files)
    scores: List[float] = [float("nan")] * n
    saved_transforms = save_model_transforms(model)
    transform = capture_transform(model)
    disable_model_transforms(model)
    is_mm = bool(reg.get("multimodal", False))
    repo = reg.get("repo", "")
    model_failed = False
    dtype_name = str(dtype).replace("torch.", "")
    ckpt_fp = ckpt_fp or checkpoint_fingerprint(repo)

    def _key(idx: int) -> str:
        prompt = prompts[idx] if is_mm else ""
        return make_cache_key_for(files[idx], model_name, reg, prompt,
                                  dtype=dtype_name, max_side=max_side, ckpt_fp=ckpt_fp)

    executor = None
    try:
        if workers > 0:
            executor = ThreadPoolExecutor(max_workers=max(1, min(workers, max(1, len(files)))))
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            uncached_indices: List[int] = []
            uncached_files: List[Path] = []
            uncached_prompts: List[str] = []
            for idx in range(start, end):
                prompt = prompts[idx] if is_mm else ""
                key = _key(idx)
                cached = cache.get(key) if cache else None
                if cached is not None:
                    scores[idx] = cached
                else:
                    uncached_indices.append(idx)
                    uncached_files.append(files[idx])
                    uncached_prompts.append(prompts[idx] if is_mm else "")

            if not uncached_indices:
                continue

            prepared = prepare_batch(transform, uncached_files, max_side=max_side, workers=workers,
                                     dtype=dtype, executor=executor)
            valid_positions = [j for j, t in enumerate(prepared) if t is not None]
            if not valid_positions:
                continue
            tensors = torch.stack([prepared[j] for j in valid_positions]).to(device)
            batch_prompts = [uncached_prompts[j] for j in valid_positions]
            n_valid = len(valid_positions)

            try:
                with torch.no_grad():
                    raw = model.score(tensors, batch_prompts) if is_mm else model.score(tensors)
                if torch.is_tensor(raw):
                    arr = raw.detach().to(torch.float32).cpu().numpy().flatten()
                else:
                    arr = np.asarray(raw).flatten()
                if len(arr) == n_valid:
                    batch_scores = arr
                elif len(arr) == 2 * n_valid:
                    batch_scores = arr.reshape(-1, 2).mean(axis=1)
                    print(f"  [Note] {model_name} returns 2 scores/image. Averaging.", file=sys.stderr)
                else:
                    print(f"  [Warn] {model_name} shape mismatch ({len(arr)} vs {n_valid}). Truncating/padding.", file=sys.stderr)
                    if len(arr) > n_valid:
                        batch_scores = arr[:n_valid]
                    else:
                        batch_scores = np.pad(arr, (0, n_valid - len(arr)), constant_values=np.nan)
                for j, s in enumerate(batch_scores):
                    idx = uncached_indices[valid_positions[j]]
                    s = float(s)
                    scores[idx] = s
                    if cache and np.isfinite(s):
                        cache.set(_key(idx), s)
            except TypeError as exc:
                msg = str(exc)
                if "return_dict" in msg or "unexpected keyword" in msg:
                    print(f"[ERROR] {model_name} failed: transformers incompatibility ({msg}).", file=sys.stderr)
                    model_failed = True
                    break
                for idx in uncached_indices:
                    scores[idx] = float("nan")
            except Exception as exc:
                print(f"Error {model_name}: {exc}", file=sys.stderr)
                for idx in uncached_indices:
                    scores[idx] = float("nan")
    finally:
        restore_model_transforms(model, saved_transforms)
        if executor is not None:
            executor.shutdown(wait=False)

    return scores, model_failed
