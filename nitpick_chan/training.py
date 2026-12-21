#!/usr/bin/env python3
"""
PickScore fine-tuning: pairwise preference data, AdamW/Muon optimizers, validation,
checkpointing, metrics, and training optimizations (concat forward, uint8 GPU
normalization, image cache, selective gradient checkpointing, torch.compile, layer
freezing, cuDNN SDPA).
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*triton not found.*")
warnings.filterwarnings("ignore", message="None of the inputs have requires_grad=True.*")

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor, get_cosine_schedule_with_warmup
from tqdm import tqdm

import nitpick_chan.common as common
import nitpick_chan.features as features
import nitpick_chan.monitoring as monitoring

# Backward-compatible aliases used by tests / external callers.
_as_feature_tensor = features.extract_feature_tensor
_get_logit_scale = features.get_logit_scale

cv2.setNumThreads(2)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# CLIP default normalization (used when processor has no image_mean/image_std).
DEFAULT_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Image loading / cached preprocessing
# ---------------------------------------------------------------------------

def load_image_224(path: str) -> Optional[np.ndarray]:
    """Fast decode + resize + center-crop to 224x224 RGB uint8."""
    try:
        img_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if h < w:
            new_h, new_w = 224, int(w * 224 / h)
        else:
            new_h, new_w = int(h * 224 / w), 224
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top = (new_h - 224) // 2
        left = (new_w - 224) // 2
        img = img[top:top + 224, left:left + 224]
        return np.ascontiguousarray(img)
    except Exception:
        return None


def _default_image_cache_root() -> Path:
    return Path(tempfile.gettempdir()) / "nitpick_chan_image_cache"


def _image_cache_key(paths: List[str]) -> str:
    h = hashlib.sha1()
    h.update(f"v{IMAGE_CACHE_VERSION}\n".encode("utf-8"))
    for p in paths:
        try:
            st = os.stat(p)
            h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
        except OSError:
            h.update(f"{p}|missing\n".encode("utf-8"))
    return h.hexdigest()[:16]


def build_image_cache(paths, cache_dir: Optional[str] = None) -> Tuple[str, Dict[str, int]]:
    """Decode+resize all images once into a disk memmap shared by DataLoader workers."""
    unique = sorted(set(str(p) for p in paths))
    root = Path(cache_dir) if cache_dir else _default_image_cache_root()
    key = _image_cache_key(unique)
    folder = root / key
    index_path = folder / "index.json"
    data_path = folder / "images.npy"
    if index_path.exists() and data_path.exists():
        try:
            info = json.loads(index_path.read_text(encoding="utf-8"))
            if info.get("version") == IMAGE_CACHE_VERSION and info.get("total") == len(unique):
                return str(data_path), {str(k): int(v) for k, v in info["index"].items()}
        except Exception:
            pass

    folder.mkdir(parents=True, exist_ok=True)
    tmp_path = folder / f"images.{os.getpid()}.tmp.npy"
    arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(len(unique), 224, 224, 3))
    index: Dict[str, int] = {}

    def _work(item):
        i, p = item
        return i, p, load_image_224(p)

    workers = max(1, min(8, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, p, img in ex.map(_work, enumerate(unique)):
            if img is not None and img.shape == (224, 224, 3):
                arr[i] = img
                index[p] = i
    arr.flush()
    del arr
    try:
        os.replace(tmp_path, data_path)
    except OSError:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return str(data_path), index

    info = {
        "version": IMAGE_CACHE_VERSION,
        "total": len(unique),
        "valid": len(index),
        "index": index,
    }
    tmp_index = folder / f"index.{os.getpid()}.tmp.json"
    tmp_index.write_text(json.dumps(info), encoding="utf-8")
    try:
        os.replace(tmp_index, index_path)
    except OSError:
        pass
    return str(data_path), index


class PairwisePreferenceDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        processor: Any = None,
        use_image_cache: bool = False,
        cache_dir: Optional[str] = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=["img_a", "img_b"])
        self.processor = processor
        self.skipped = 0
        self._warned_paths: set = set()
        self._cache_file: Optional[str] = None
        self._cache_index: Optional[Dict[str, int]] = None
        self._cache_arr = None
        if use_image_cache and len(self.df) > 0:
            paths = set(self.df["img_a"].astype(str)) | set(self.df["img_b"].astype(str))
            try:
                self._cache_file, self._cache_index = build_image_cache(paths, cache_dir)
            except Exception as exc:
                print(f"[Warn] Image cache unavailable ({exc}); decoding on the fly.", file=sys.stderr)
                self._cache_file = None
                self._cache_index = None

    def __len__(self) -> int:
        return len(self.df)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache_arr"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache_arr = None

    def _fast_load_and_resize(self, path: str) -> Optional[np.ndarray]:
        cache_index = getattr(self, "_cache_index", None)
        cache_file = getattr(self, "_cache_file", None)
        if cache_index is not None and cache_file is not None:
            row = cache_index.get(str(path))
            if row is None:
                return None  # corrupt/missing image recorded during cache build
            if getattr(self, "_cache_arr", None) is None:
                self._cache_arr = np.load(cache_file, mmap_mode="r")
            return np.array(self._cache_arr[row], copy=True)
        return load_image_224(path)

    def __getitem__(self, idx: int) -> Optional[Dict[str, Any]]:
        row = self.df.iloc[idx]
        img_a = self._fast_load_and_resize(str(row["img_a"]))
        img_b = self._fast_load_and_resize(str(row["img_b"]))
        if img_a is None or img_b is None:
            self.skipped += 1
            for p in (str(row["img_a"]), str(row["img_b"])):
                if p not in self._warned_paths:
                    self._warned_paths.add(p)
                    print(f"[Warn] Skipping unreadable/corrupt image: {p}", file=sys.stderr)
            return None
        prompt_a = str(row["prompt_a"]) if pd.notna(row["prompt_a"]) else ""
        prompt_b = str(row["prompt_b"]) if pd.notna(row["prompt_b"]) else ""
        if not prompt_a.strip():
            prompt_a = common.GENERIC_PROMPT
        if not prompt_b.strip():
            prompt_b = common.GENERIC_PROMPT
        return {
            "img_a": img_a,
            "img_b": img_b,
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
        }


def collate_fn(batch: List[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Stack uint8 HWC arrays into uint8 NCHW tensors (normalized later on GPU)."""
    valid = [x for x in batch if x is not None]
    if not valid:
        return None
    imgs_a = [x["img_a"] for x in valid]
    imgs_b = [x["img_b"] for x in valid]
    prompts_a = [x["prompt_a"] for x in valid]
    prompts_b = [x["prompt_b"] for x in valid]

    def process_imgs(imgs_np: List[np.ndarray]) -> torch.Tensor:
        batch_imgs = np.stack(imgs_np, axis=0)
        return torch.from_numpy(batch_imgs).permute(0, 3, 1, 2).contiguous()

    pixel_values_a = process_imgs(imgs_a)
    pixel_values_b = process_imgs(imgs_b)
    return {
        "pixel_values_a": pixel_values_a,
        "pixel_values_b": pixel_values_b,
        "prompt_a": prompts_a,
        "prompt_b": prompts_b,
    }


def get_image_stats(processor: Any) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    mean = getattr(processor, "image_mean", None) or DEFAULT_IMAGE_MEAN
    std = getattr(processor, "image_std", None) or DEFAULT_IMAGE_STD
    return tuple(float(x) for x in mean), tuple(float(x) for x in std)


def prepare_pixel_values(
    pixels: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    image_mean=None,
    image_std=None,
) -> torch.Tensor:
    """Transfer uint8 images to device and normalize there (4x less PCIe traffic)."""
    if pixels.dtype == torch.uint8:
        mean = image_mean or DEFAULT_IMAGE_MEAN
        std = image_std or DEFAULT_IMAGE_STD
        x = pixels.to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - mean_t) / std_t
        return x.to(dtype=dtype)
    return pixels.to(device=device, dtype=dtype, non_blocking=True)


# ---------------------------------------------------------------------------
# Text feature cache
# ---------------------------------------------------------------------------

def collect_unique_prompts(csv_paths: List[str]) -> List[str]:
    prompts: set = set()
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        for col in ("prompt_a", "prompt_b"):
            if col not in df.columns:
                continue
            for value in df[col].dropna():
                text = str(value)
                prompts.add(text if text.strip() else common.GENERIC_PROMPT)
    prompts.add(common.GENERIC_PROMPT)
    return sorted(prompts)


def precompute_text_features(
    model: Any,
    processor: Any,
    prompts: List[str],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute normalized text features once for unique prompts (text encoder frozen)."""
    cache: Dict[str, torch.Tensor] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77)
            input_ids = inputs.input_ids.to(device)
            attention_mask = inputs.attention_mask.to(device)
            feats = features.extract_feature_tensor(model.get_text_features(input_ids=input_ids, attention_mask=attention_mask))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            feats = feats.detach().to("cpu").float()
            for prompt, feat in zip(batch, feats):
                cache[prompt] = feat
    return cache


class TextFeatureBank:
    """Device-resident stacked text features with fast index gather."""

    def __init__(self, cache: Dict[str, torch.Tensor], device: str, dtype: torch.dtype):
        keys = sorted(cache.keys())
        self.index = {k: i for i, k in enumerate(keys)}
        if keys:
            self.bank = torch.stack([cache[k] for k in keys], dim=0).to(device=device, dtype=dtype)
        else:
            self.bank = torch.empty(0, 0, device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype
        self.pixel_stats: Optional[Tuple[Any, Any]] = None

    def lookup(self, prompts: List[str]) -> torch.Tensor:
        rows = []
        generic_row = self.index.get(common.GENERIC_PROMPT)
        for prompt in prompts:
            key = prompt if prompt.strip() else common.GENERIC_PROMPT
            row = self.index.get(key)
            if row is None:
                row = generic_row
            if row is None:
                raise KeyError(f"Prompt not found in text cache: {key[:50]}")
            rows.append(row)
        idx = torch.tensor(rows, device=self.device, dtype=torch.long)
        return self.bank.index_select(0, idx).to(dtype=self.dtype)


def build_text_bank(cache: Dict[str, torch.Tensor], device: str, dtype: torch.dtype) -> TextFeatureBank:
    return TextFeatureBank(cache, device, dtype)


def lookup_text_features(cache: Any, prompts: List[str], device: str, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(cache, TextFeatureBank):
        return cache.lookup(prompts)
    rows = []
    for prompt in prompts:
        key = prompt if prompt.strip() else common.GENERIC_PROMPT
        feat = cache.get(key)
        if feat is None:
            feat = cache.get(common.GENERIC_PROMPT)
        if feat is None:
            raise KeyError(f"Prompt not found in text cache: {key[:50]}")
        rows.append(feat)
    return torch.stack(rows, dim=0).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Optimizers / schedulers
# ---------------------------------------------------------------------------

def _has_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def build_optimizer(
    model: Any,
    optimizer_type: str,
    device: str,
    lr: float,
    adam_8bit: bool = True,
    muon_lr: float = 1e-4,
    muon_momentum: float = 0.95,
    muon_weight_decay: float = 0.1,
    muon_nesterov: bool = True,
    muon_adjusted_lr: bool = False,
    muon_ns_steps: int = 5,
) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found")

    if optimizer_type == "adam":
        if device == "cuda" and adam_8bit and _has_bitsandbytes():
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(trainable, lr=lr, betas=(0.9, 0.999))
        if device == "cuda":
            try:
                return torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), fused=True)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999))

    if optimizer_type == "muon":
        try:
            from pytorch_optimizer import Muon
        except ImportError as exc:
            raise ImportError("Muon requires 'pytorch_optimizer'. Install: pip install pytorch_optimizer") from exc
        muon_params = [p for p in trainable if p.ndim >= 2]
        adam_params = [p for p in trainable if p.ndim < 2]
        if not muon_params:
            raise ValueError("Muon needs at least one 2D trainable parameter")
        groups = [
            {
                "params": muon_params,
                "use_muon": True,
                "lr": muon_lr,
                "momentum": muon_momentum,
                "weight_decay": muon_weight_decay,
                "nesterov": muon_nesterov,
                "use_adjusted_lr": muon_adjusted_lr,
                "ns_steps": muon_ns_steps,
            }
        ]
        if adam_params:
            groups.append({
                "params": adam_params,
                "use_muon": False,
                "lr": lr,
                "weight_decay": 0.0,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
            })
        return Muon(groups)

    raise ValueError(f"Unknown optimizer: {optimizer_type}")


class GroupCosineScheduler:
    """Cosine schedule that scales each optimizer param group's own base LR."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_ratio: float = 0.0):
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, min(int(warmup_steps), self.total_steps))
        self.min_ratio = float(min_ratio)
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.step_count = 0
        self._apply_lambda(self._lambda())

    def _lambda(self) -> float:
        if self.step_count < self.warmup_steps:
            return self.step_count / max(1, self.warmup_steps)
        progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(self.min_ratio, cosine)

    def _apply_lambda(self, lam: float) -> None:
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * lam

    def step(self) -> None:
        self.step_count += 1
        self._apply_lambda(self._lambda())

    def get_last_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    optimizer_type: str,
    total_steps: int,
    warmup_steps: int,
):
    if optimizer_type == "muon":
        return GroupCosineScheduler(optimizer, total_steps, warmup_steps)
    return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


# ---------------------------------------------------------------------------
# Model setup / forward
# ---------------------------------------------------------------------------

def _autocast_context(device: str, dtype: torch.dtype):
    if device == "cuda" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device == "cpu" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


def _pair_scores(
    model: Any,
    pixel_a: torch.Tensor,
    pixel_b: torch.Tensor,
    text_a: torch.Tensor,
    text_b: torch.Tensor,
    logit_scale: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with _autocast_context(device, dtype):
        # Single batched forward for both images of every pair (larger GEMMs, fewer launches).
        both = torch.cat([pixel_a, pixel_b], dim=0)
        feats = features.extract_feature_tensor(model.get_image_features(pixel_values=both))
        img_a, img_b = feats.split(pixel_a.shape[0], dim=0)
        img_a = img_a / img_a.norm(p=2, dim=-1, keepdim=True)
        img_b = img_b / img_b.norm(p=2, dim=-1, keepdim=True)
        score_a = logit_scale * (img_a * text_a).sum(dim=-1)
        score_b = logit_scale * (img_b * text_b).sum(dim=-1)
    return score_a, score_b


def pair_scores_with_oom_retry(
    model: Any,
    pixel_a: torch.Tensor,
    pixel_b: torch.Tensor,
    text_a: torch.Tensor,
    text_b: torch.Tensor,
    logit_scale: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        return _pair_scores(model, pixel_a, pixel_b, text_a, text_b, logit_scale, device, dtype)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" in msg and pixel_a.shape[0] > 1:
            if device == "cuda":
                torch.cuda.empty_cache()
            n = pixel_a.shape[0]
            mid = n // 2
            sa1, sb1 = pair_scores_with_oom_retry(model, pixel_a[:mid], pixel_b[:mid], text_a[:mid], text_b[:mid], logit_scale, device, dtype)
            sa2, sb2 = pair_scores_with_oom_retry(model, pixel_a[mid:], pixel_b[mid:], text_a[mid:], text_b[mid:], logit_scale, device, dtype)
            print(f"[Warn] CUDA OOM on batch of {n}; split into {mid}+{n-mid}.", file=sys.stderr)
            return torch.cat([sa1, sa2]), torch.cat([sb1, sb2])
        raise


def load_model_and_processor(args, device: str) -> Tuple[Any, Any]:
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume path not found: {resume_path}")
        model = AutoModel.from_pretrained(resume_path, torch_dtype=dtype, attn_implementation="sdpa")
        processor_path = resume_path if (resume_path / "tokenizer_config.json").exists() or (resume_path / "processor_config.json").exists() else args.model_name
        processor = _load_processor(processor_path)
    else:
        model = AutoModel.from_pretrained(args.model_name, torch_dtype=dtype, attn_implementation="sdpa")
        processor = _load_processor(args.model_name)
    model = model.to(device)
    return model, processor


def _load_processor(repo: Any) -> Any:
    try:
        return AutoProcessor.from_pretrained(repo, use_fast=False)
    except (TypeError, ValueError):
        return AutoProcessor.from_pretrained(repo)


def freeze_text_encoder(model: Any) -> None:
    if hasattr(model, "text_model"):
        for param in model.text_model.parameters():
            param.requires_grad = False
    if hasattr(model, "text_projection"):
        for param in model.text_projection.parameters():
            param.requires_grad = False


def freeze_vision_layers(model: Any, num_layers: int) -> int:
    """Freeze the first `num_layers` vision encoder blocks (skips their backward/memory)."""
    if num_layers <= 0:
        return 0
    vision = getattr(model, "vision_model", None)
    encoder = getattr(vision, "encoder", None) if vision is not None else None
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    if not layers:
        return 0
    frozen = 0
    for layer in list(layers)[:num_layers]:
        for param in layer.parameters():
            param.requires_grad = False
        frozen += 1
    return frozen


def enable_gradient_checkpointing(model: Any) -> None:
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        try:
            model.gradient_checkpointing_enable()
        except Exception as exc:
            print(f"[Warn] Could not enable gradient checkpointing: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"[Warn] Could not enable gradient checkpointing: {exc}", file=sys.stderr)


def _vision_encoder_layers(model: Any):
    vision = getattr(model, "vision_model", None)
    encoder = getattr(vision, "encoder", None) if vision is not None else None
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    return list(layers) if layers is not None else None


def configure_gradient_checkpointing(
    model: Any,
    mode: str = "auto",
    device: str = "cpu",
    vram_gb: Optional[float] = None,
    frozen_layers: int = 0,
) -> str:
    """Resolve and apply gradient checkpointing policy: auto|on|off|selective."""
    if mode == "auto":
        if device != "cuda":
            mode = "on"
        elif vram_gb is None or vram_gb >= 30.0:
            mode = "off"
        elif vram_gb >= 18.0:
            mode = "selective"
        else:
            mode = "on"

    if mode == "off":
        disable = getattr(model, "gradient_checkpointing_disable", None)
        if callable(disable):
            try:
                disable()
            except Exception:
                pass
        layers = _vision_encoder_layers(model)
        if layers:
            for layer in layers:
                layer.gradient_checkpointing = False
        return "off"

    if mode == "on":
        enable_gradient_checkpointing(model)
        return "on"

    if mode == "selective":
        enable_gradient_checkpointing(model)
        layers = _vision_encoder_layers(model)
        if layers:
            for i, layer in enumerate(layers):
                active = i >= frozen_layers and (i % 2 == 0)
                layer.gradient_checkpointing = active
        return "selective"

    raise ValueError(f"Unknown gradient checkpointing mode: {mode}")


def configure_attention_backend(backend: str) -> None:
    if backend == "sdpa":
        return
    if backend == "cudnn":
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(True)
        except Exception as exc:
            print(f"[Warn] Could not enable cuDNN SDPA: {exc}", file=sys.stderr)
        return
    raise ValueError(f"Unknown attention backend: {backend}")


def apply_compile(model: Any, mode: str) -> bool:
    """Compile model.get_image_features with torch.compile; returns whether applied."""
    if not mode or mode == "off":
        return False
    if not hasattr(torch, "compile"):
        print("[Warn] torch.compile is not available in this build.", file=sys.stderr)
        return False
    orig = getattr(model, "get_image_features", None)
    if orig is None:
        print("[Warn] Model has no get_image_features; skipping compile.", file=sys.stderr)
        return False
    try:
        compiled = torch.compile(orig, mode=mode, dynamic=False)
        model.get_image_features = compiled
        return True
    except Exception as exc:
        print(f"[Warn] torch.compile failed to initialize: {exc}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Evaluation / metrics
# ---------------------------------------------------------------------------

def evaluate(
    model: Any,
    val_loader: DataLoader,
    text_cache: Any,
    device: str,
    dtype: torch.dtype,
    logit_scale: torch.Tensor,
) -> Tuple[float, float, int]:
    """Return (val_loss, val_acc, total_pairs). Pair-weighted metrics."""
    pixel_stats = getattr(text_cache, "pixel_stats", None)
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            if batch is None:
                continue
            if pixel_stats is not None:
                pixel_a = prepare_pixel_values(batch["pixel_values_a"], device, dtype, pixel_stats[0], pixel_stats[1])
                pixel_b = prepare_pixel_values(batch["pixel_values_b"], device, dtype, pixel_stats[0], pixel_stats[1])
            else:
                pixel_a = batch["pixel_values_a"].to(device, non_blocking=True)
                pixel_b = batch["pixel_values_b"].to(device, non_blocking=True)
            text_a = lookup_text_features(text_cache, batch["prompt_a"], device, dtype)
            text_b = lookup_text_features(text_cache, batch["prompt_b"], device, dtype)
            score_a, score_b = pair_scores_with_oom_retry(model, pixel_a, pixel_b, text_a, text_b, logit_scale, device, dtype)
            n = score_a.shape[0]
            loss = -F.logsigmoid(score_a - score_b).mean()
            loss_sum += float(loss.item()) * n
            correct += int((score_a > score_b).sum().item())
            total += n
    if total == 0:
        return float("nan"), 0.0, 0
    return loss_sum / total, correct / total, total


def metric_score(metric: str, val_loss: float, val_acc: float) -> float:
    """Lower is better."""
    if metric == "val_loss":
        return val_loss if math.isfinite(val_loss) else float("inf")
    if metric == "val_acc":
        return -val_acc
    if metric == "composite":
        loss_part = val_loss if math.isfinite(val_loss) else 1.0
        return loss_part + (1.0 - val_acc)
    raise ValueError(f"Unknown metric: {metric}")


def append_metrics_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = ["epoch", "train_loss", "val_loss", "val_acc", "lr", "optimizer", "seconds", "best"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main(args) -> int:
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    with monitoring.tee_output(output_dir / "train.log"):
        return _main_impl(args)


def _main_impl(args) -> int:
    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else ("cpu" if args.device in ("cpu", "auto") else args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[Warn] CUDA requested but unavailable; using CPU.", file=sys.stderr)
        device = "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available; running on CPU.")

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if device == "cpu" and dtype == torch.bfloat16:
        print("[Warn] bfloat16 on CPU may be slow; using float32 instead.", file=sys.stderr)
        dtype = torch.float32

    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    has_triton = importlib.util.find_spec("triton") is not None
    print(f"Triton status: {'ENABLED' if has_triton else 'DISABLED (using native PyTorch SDPA)'}")
    print(f"Optimizer: {args.optimizer} | Device: {device} | dtype: {args.dtype}")

    try:
        model, processor = load_model_and_processor(args, device)
    except Exception as exc:
        print(f"Failed to load model: {exc}", file=sys.stderr)
        return 1

    freeze_text_encoder(model)
    frozen_layers = freeze_vision_layers(model, args.freeze_layers)
    if frozen_layers:
        print(f"Frozen first {frozen_layers} vision encoder layer(s).")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    image_cache = bool(getattr(args, "image_cache", True))
    if image_cache:
        print("Preparing decoded image cache (shared memmap, decoded once)...")
    train_dataset = PairwisePreferenceDataset(
        args.train_csv, processor, use_image_cache=image_cache, cache_dir=getattr(args, "image_cache_dir", None)
    )
    val_dataset = PairwisePreferenceDataset(
        args.val_csv, processor, use_image_cache=image_cache, cache_dir=getattr(args, "image_cache_dir", None)
    )
    if len(train_dataset) == 0:
        print("Error: train CSV has no valid rows.", file=sys.stderr)
        return 1
    if len(val_dataset) == 0:
        print("[Warn] val CSV has no valid rows; validation metrics will be NaN/0.", file=sys.stderr)

    unique_prompts = collect_unique_prompts([args.train_csv, args.val_csv])
    print(f"Precomputing text features for {len(unique_prompts)} unique prompt(s)...")
    image_mean, image_std = get_image_stats(processor)
    pixel_stats = (image_mean, image_std)
    text_cache = precompute_text_features(model, processor, unique_prompts, device, dtype, batch_size=args.text_batch_size)
    if isinstance(text_cache, dict):
        text_cache = build_text_bank(text_cache, device, dtype)
    if isinstance(text_cache, TextFeatureBank):
        text_cache.pixel_stats = pixel_stats

    vram_gb = None
    if device == "cuda":
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        except Exception:
            vram_gb = None
    gc_mode = configure_gradient_checkpointing(
        model, getattr(args, "grad_checkpoint", "auto"), device, vram_gb, frozen_layers=frozen_layers
    )
    print(f"Gradient checkpointing: {gc_mode}" + (f" | GPU VRAM: {vram_gb:.1f} GB" if vram_gb else ""))
    if device == "cuda":
        configure_attention_backend(getattr(args, "attn_backend", "sdpa"))
        print(f"Attention backend: {getattr(args, 'attn_backend', 'sdpa')}")
    compile_mode = getattr(args, "compile_mode", "off")
    if compile_mode != "off":
        applied = apply_compile(model, compile_mode)
        print(f"torch.compile: {'enabled (' + compile_mode + ')' if applied else 'not applied'}")

    num_workers = max(0, int(args.num_workers))
    loader_kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device == "cuda"),
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    # Static shapes for compile / CUDA graphs: drop a tiny partial last train batch.
    drop_last = len(train_dataset) >= args.batch_size and (len(train_dataset) % args.batch_size != 0)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=drop_last, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, **loader_kwargs)

    optimizer = build_optimizer(
        model, args.optimizer, device, args.lr,
        adam_8bit=args.adam_8bit,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_weight_decay=args.muon_weight_decay,
        muon_nesterov=args.muon_nesterov,
        muon_adjusted_lr=args.muon_adjusted_lr,
        muon_ns_steps=args.muon_ns_steps,
    )

    if args.resume:
        resume_path = Path(args.resume).resolve()
        opt_state_path = resume_path / "optimizer_state.pt"
        if opt_state_path.exists():
            try:
                optimizer.load_state_dict(torch.load(opt_state_path, map_location=device))
                print(f"Loaded optimizer state from {opt_state_path}")
            except Exception as exc:
                print(f"[Warn] Could not load optimizer state: {exc}", file=sys.stderr)

    total_steps = max(1, math.ceil(len(train_loader) / args.grad_accum)) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = build_scheduler(optimizer, args.optimizer, total_steps, warmup_steps)

    metrics_path = Path(args.metrics_csv) if args.metrics_csv else Path(args.output_dir) / "metrics.csv"
    logger = monitoring.TrainingLogger(
        Path(args.output_dir), tensorboard=bool(getattr(args, "tensorboard", True))
    )
    print(
        f"Realtime logs: {logger.jsonl_path} | Console/train.log | TensorBoard: {logger.tb_dir or 'disabled'}",
        flush=True,
    )

    if args.eval_only:
        val_loss, val_acc, total = evaluate(
            model, val_loader, text_cache, device, dtype, features.get_logit_scale(model)
        )
        print(f"Eval-only: val_loss={val_loss:.4f} | val_acc={100 * val_acc:.2f}% | pairs={total}", flush=True)
        logger.log_validation(0, 0, val_loss, val_acc, pairs=total)
        append_metrics_csv(metrics_path, {"epoch": "eval", "train_loss": "", "val_loss": val_loss, "val_acc": val_acc, "lr": args.lr, "optimizer": args.optimizer, "seconds": 0, "best": False})
        logger.close()
        return 0

    print("Starting training...", flush=True)
    model.train()
    global_step = 0
    best_score = float("inf")
    best_val_loss = float("nan")
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_dir = Path(args.output_dir) / "best_model"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    eval_steps = int(getattr(args, "eval_steps", 0) or 0)
    log_every = max(1, int(getattr(args, "log_every", 10) or 10))
    last_periodic_step = -1
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    snapshot_steps = set()
    for token in str(getattr(args, "snapshot_steps", "") or "").split(","):
        token = token.strip()
        if token.isdigit():
            snapshot_steps.add(int(token))

    def save_snapshot(epoch_num: int, micro_step: int, opt_step_num: int) -> None:
        snap_dir = Path(args.output_dir) / "snapshots" / f"epoch{epoch_num}_step{micro_step}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(snap_dir, safe_serialization=True)
        processor.save_pretrained(snap_dir)
        try:
            torch.save(optimizer.state_dict(), snap_dir / "optimizer_state.pt")
        except Exception as exc:
            print(f"[Warn] Could not save snapshot optimizer state: {exc}", file=sys.stderr, flush=True)
        logger.log_snapshot(epoch_num, micro_step, opt_step_num, str(snap_dir))
        print(f"[snapshot] Saved epoch={epoch_num} micro_step={micro_step} opt_step={opt_step_num} -> {snap_dir}", flush=True)

    def save_best(step_label: str, val_loss_val: float, val_acc_val: float, score_val: float, tag: str = "") -> None:
        nonlocal best_score, best_val_loss, best_val_acc, epochs_no_improve
        best_score = score_val
        best_val_loss = val_loss_val
        best_val_acc = val_acc_val
        epochs_no_improve = 0
        model.save_pretrained(best_model_dir, safe_serialization=True)
        processor.save_pretrained(best_model_dir)
        try:
            torch.save(optimizer.state_dict(), best_model_dir / "optimizer_state.pt")
        except Exception as exc:
            print(f"[Warn] Could not save optimizer state: {exc}", file=sys.stderr, flush=True)
        print(f"New best model! ({tag}metric={args.metric} score={score_val:.4f}, val_loss={val_loss_val:.4f}, val_acc={100 * val_acc_val:.2f}%). Saved to {best_model_dir}", flush=True)

    def current_lrs() -> Tuple[float, float]:
        lrs = [float(g["lr"]) for g in optimizer.param_groups]
        lr_muon = lrs[0]
        lr_adam = lrs[1] if len(lrs) > 1 else lrs[0]
        return lr_muon, lr_adam

    def gpu_mem_gb() -> Optional[float]:
        if device != "cuda":
            return None
        try:
            return torch.cuda.max_memory_allocated() / 1024**3
        except Exception:
            return None

    def log_step(epoch_num: int, opt_step: int, step_loss: float, step_count: int,
                 grad_norm_val: float, elapsed_val: float, micro_batches_val: int, micro_step: int) -> None:
        if not (opt_step == 1 or opt_step % log_every == 0):
            return
        lr_muon, lr_adam = current_lrs()
        ips = (micro_batches_val * args.batch_size * 2 / elapsed_val) if elapsed_val > 0 else None
        lval = step_loss / max(1, step_count)
        mem = gpu_mem_gb()
        logger.log_step(epoch_num, opt_step, lval, lr_muon, lr_adam, grad_norm_val,
                        elapsed_val, ips, mem, micro_batch=micro_step)
        ips_s = f"{ips:.1f} img/s" if ips is not None else "n/a"
        print(f"[step {opt_step}] loss={lval:.4f} lr_muon={lr_muon:.2e} lr_adam={lr_adam:.2e} "
              f"grad_norm={grad_norm_val:.2f} {ips_s}", flush=True)

    def validate_and_log(epoch_num: int, step_num: int, periodic: bool, elapsed_val: Optional[float] = None):
        val_loss_v, val_acc_v, val_total_v = evaluate(
            model, val_loader, text_cache, device, dtype, features.get_logit_scale(model)
        )
        score_v = metric_score(args.metric, val_loss_v, val_acc_v)
        improved_v = score_v < best_score
        if improved_v:
            save_best(step_num if periodic else epoch_num, val_loss_v, val_acc_v, score_v,
                      tag=f"step={step_num} " if periodic else "")
        logger.log_validation(epoch_num, step_num, val_loss_v, val_acc_v,
                              best_score=best_score, is_best=improved_v, pairs=val_total_v,
                              elapsed=elapsed_val)
        where = f"step={step_num}" if periodic else f"epoch={epoch_num}"
        print(f"[val {where}] val_loss={val_loss_v:.4f} val_acc={100 * val_acc_v:.2f}% "
              f"best={best_score:.4f}" + (" NEW BEST" if improved_v else ""), flush=True)
        model.train()
        return val_loss_v, val_acc_v, val_total_v, score_v, improved_v

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        loss_sum = 0.0
        micro_batches = 0
        step_loss_acc = 0.0
        step_micro = 0
        snapshotted_this_epoch = set()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for step, batch in enumerate(progress_bar):
            if batch is None:
                continue
            pixel_a = prepare_pixel_values(batch["pixel_values_a"], device, dtype, image_mean, image_std)
            pixel_b = prepare_pixel_values(batch["pixel_values_b"], device, dtype, image_mean, image_std)
            text_a = lookup_text_features(text_cache, batch["prompt_a"], device, dtype)
            text_b = lookup_text_features(text_cache, batch["prompt_b"], device, dtype)

            logit_scale = features.get_logit_scale(model)
            score_a, score_b = pair_scores_with_oom_retry(model, pixel_a, pixel_b, text_a, text_b, logit_scale, device, dtype)
            loss = -F.logsigmoid(score_a - score_b).mean()
            loss_scaled = loss / args.grad_accum
            loss_scaled.backward()

            loss_val = float(loss.item())
            loss_sum += loss_val
            step_loss_acc += loss_val
            step_micro += 1
            micro_batches += 1

            if (step + 1) % args.grad_accum == 0:
                trainable = [p for p in model.parameters() if p.requires_grad]
                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                elapsed_s = time.time() - epoch_start
                log_step(epoch + 1, global_step, step_loss_acc, step_micro, grad_norm_val, elapsed_s, micro_batches, step)
                step_loss_acc = 0.0
                step_micro = 0
                if eval_steps > 0 and global_step % eval_steps == 0 and global_step % steps_per_epoch != 0:
                    last_periodic_step = global_step
                    validate_and_log(epoch + 1, global_step, True, elapsed_val=time.time() - epoch_start)

            if snapshot_steps and micro_batches in snapshot_steps and micro_batches not in snapshotted_this_epoch:
                save_snapshot(epoch + 1, micro_batches, global_step)
                snapshotted_this_epoch.add(micro_batches)

            progress_bar.set_postfix({
                "loss": f"{loss_sum / max(1, micro_batches):.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

        if micro_batches % args.grad_accum != 0:
            trainable = [p for p in model.parameters() if p.requires_grad]
            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            elapsed_s = time.time() - epoch_start
            log_step(epoch + 1, global_step, step_loss_acc, step_micro, grad_norm_val, elapsed_s, micro_batches, step)
            step_loss_acc = 0.0
            step_micro = 0
            if eval_steps > 0 and global_step % eval_steps == 0 and global_step % steps_per_epoch != 0:
                last_periodic_step = global_step
                validate_and_log(epoch + 1, global_step, True, elapsed_val=time.time() - epoch_start)

        train_loss = loss_sum / max(1, micro_batches)

        model.train()
        val_loss, val_acc, val_total, score, improved = validate_and_log(
            epoch + 1, global_step, False, elapsed_val=time.time() - epoch_start
        )
        elapsed = time.time() - epoch_start
        print(f"\nEpoch {epoch+1} Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {100 * val_acc:.2f}% | pairs={val_total}", flush=True)

        epoch_dir = Path(args.output_dir) / f"epoch_{epoch+1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        if args.save_all_epochs:
            model.save_pretrained(epoch_dir, safe_serialization=True)
            processor.save_pretrained(epoch_dir)
            try:
                torch.save(optimizer.state_dict(), epoch_dir / "optimizer_state.pt")
            except Exception as exc:
                print(f"[Warn] Could not save optimizer state: {exc}", file=sys.stderr, flush=True)
            print(f"Saved Epoch {epoch+1} checkpoint to {epoch_dir}", flush=True)

        if not improved:
            epochs_no_improve += 1
            print(f"No improvement in {args.metric}. ({epochs_no_improve}/{args.patience} epochs without improvement)", flush=True)

        append_metrics_csv(metrics_path, {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
            "optimizer": args.optimizer,
            "seconds": elapsed,
            "best": improved,
        })
        logger.log_epoch(epoch + 1, train_loss, val_loss, val_acc, elapsed)

        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping triggered! No improvement in {args.metric} for {args.patience} epochs.", flush=True)
            print(f"Best model saved in: {best_model_dir}", flush=True)
            break

    print(f"Copying best model to root output directory: {args.output_dir}...", flush=True)
    if best_model_dir.exists():
        for item in best_model_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, Path(args.output_dir) / item.name)
    else:
        model.save_pretrained(args.output_dir, safe_serialization=True)
        processor.save_pretrained(args.output_dir)

    logger.close()
    print("Training complete!", flush=True)
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PickScore with AdamW or Muon")
    parser.add_argument("--model-name", type=str, default="yuvalkirstain/PickScore_v1")
    parser.add_argument("--train-csv", type=str, required=True)
    parser.add_argument("--val-csv", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16, help="Pairs per GPU. 16 pairs = 32 images.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Effective batch size = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=1e-5, help="AdamW / Muon Adam-group learning rate")
    parser.add_argument("--optimizer", choices=["adam", "muon"], default="adam")
    parser.add_argument("--adam-8bit", action="store_true", default=True)
    parser.add_argument("--no-adam-8bit", dest="adam_8bit", action="store_false")
    parser.add_argument("--muon-lr", type=float, default=1e-4)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-weight-decay", type=float, default=0.1)
    parser.add_argument("--muon-nesterov", action="store_true", default=True)
    parser.add_argument("--no-muon-nesterov", dest="muon_nesterov", action="store_false")
    parser.add_argument("--muon-adjusted-lr", action="store_true", default=False)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--metric", choices=["val_loss", "val_acc", "composite"], default="val_loss")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="./pickscore_personal_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--metrics-csv", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-all-epochs", action="store_true", default=True)
    parser.add_argument("--no-save-epochs", dest="save_all_epochs", action="store_false")
    parser.add_argument("--eval-steps", type=int, default=0,
                        help="Validate every N optimizer steps and save best checkpoint (0 = epoch-end only).")
    parser.add_argument("--snapshot-steps", type=str, default="",
                        help="Comma-separated micro-batch positions within an epoch to save full model snapshots (e.g. 2000,3000,4000).")
    parser.add_argument("--log-every", type=int, default=10,
                        help="Write step metrics/tensorboard every N optimizer steps.")
    parser.add_argument("--tensorboard", action="store_true", default=True,
                        help="Write TensorBoard event logs to <output-dir>/tb_logs (default: on).")
    parser.add_argument("--no-tensorboard", dest="tensorboard", action="store_false")
    # Training optimization options.
    parser.add_argument("--grad-checkpoint", choices=["auto", "on", "off", "selective"], default="auto",
                        help="Gradient checkpointing policy (auto: off on >=30GB GPUs, selective on 18-30GB, on below).")
    parser.add_argument("--compile", dest="compile_mode", choices=["off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                        default="off", help="torch.compile mode for vision forward (requires triton).")
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="Freeze the first N vision encoder layers (skips backward through them).")
    parser.add_argument("--attn-backend", choices=["sdpa", "cudnn"], default="sdpa",
                        help="Attention backend: default SDPA or cuDNN SDPA (Blackwell tuning).")
    parser.add_argument("--image-cache", action="store_true", default=True,
                        help="Cache decoded 224x224 uint8 images in a shared disk memmap (default: on).")
    parser.add_argument("--no-image-cache", dest="image_cache", action="store_false")
    parser.add_argument("--image-cache-dir", type=str, default=None,
                        help="Directory for the decoded image cache (default: system temp).")
    return parser.parse_args(argv)
