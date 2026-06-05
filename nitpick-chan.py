#!/usr/bin/env python3
"""
Nitpick-chan Image Scorer using imscore library.
Optimized: Parallel image preprocessing + EXIF-aware prompt extraction.
Features: Custom PickScore model support, no prompt caching, prompts excluded from outputs.
"""

import argparse
import json
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from imscore.aesthetic.model import (
        ShadowAesthetic, CLIPAestheticScorer, SiglipAestheticScorer, 
        Dinov2AestheticScorer, LAIONAestheticScorer
    )
    from imscore.hps.model import HPSv2
    from imscore.mps.model import MPS
    from imscore.imreward.model import ImageReward
    from imscore.preference.model import SiglipPreferenceScorer, CLIPScore
    from imscore.pickscore.model import PickScorer
    from imscore.cyclereward.model import CycleReward
except ImportError:
    print("Error: 'imscore' library is required.")
    sys.exit(1)

try:
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
except ImportError:
    print("Error: 'scikit-learn' is required for clustering.")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False

try:
    import jenkspy
    HAS_JENKS = True
except ImportError:
    HAS_JENKS = False

from transformers import AutoModel, AutoProcessor

# ============================================================================
# CUSTOM PICKSCORE WRAPPER (Bypasses imscore's hardcoded loading logic)
# ============================================================================
class CustomPickScorer:
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.device = next(model.parameters()).device
        
        # Extract CLIP normalization stats from the processor
        img_proc = getattr(processor, "image_processor", processor)
        self.mean = torch.tensor(img_proc.image_mean).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(img_proc.image_std).view(1, 3, 1, 1).to(self.device)

    @classmethod
    def from_pretrained(cls, repo, **kwargs):
        # Load in float32 for stable inference scoring
        model = AutoModel.from_pretrained(repo, torch_dtype=torch.float32)
        processor = AutoProcessor.from_pretrained(repo)
        return cls(model, processor)

    def to(self, device):
        self.device = device
        self.model = self.model.to(device)
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def eval(self):
        self.model.eval()
        return self

    def score(self, images_tensor, prompts):
        # images_tensor from imscore is [B, 3, 224, 224] in [0, 1] range
        # Normalize it for CLIP
        images_tensor = (images_tensor - self.mean) / self.std
        
        # Tokenize prompts on the fly
        inputs = self.processor(
            text=prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=77
        )
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        
        with torch.no_grad():
            img_feat = self.model.get_image_features(pixel_values=images_tensor)
            txt_feat = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            
            img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
            
            # PickScore uses the model's learned logit_scale
            logit_scale = self.model.logit_scale.exp().clamp(max=100.0)
            scores = logit_scale * (img_feat * txt_feat).sum(dim=-1)
            
        return scores

MODEL_REGISTRY = {
    "pickscore": {"class": PickScorer, "repo": "RE-N-Y/pickscore", "multimodal": True, "default_weight": 1.0},
    "hpsv2": {"class": HPSv2, "repo": "RE-N-Y/hpsv21", "multimodal": True, "default_weight": 0.95},
    "mps": {"class": MPS, "repo": "RE-N-Y/mpsv1", "multimodal": True, "default_weight": 0.90},
    "imreward": {"class": ImageReward, "repo": "RE-N-Y/ImageReward", "multimodal": True, "default_weight": 0.80},
    "siglip_pref": {"class": SiglipPreferenceScorer, "repo": "RE-N-Y/pickscore-siglip", "multimodal": True, "default_weight": 1.0},
    "clip_pref": {"class": CLIPScore, "repo": "RE-N-Y/pickscore-clip", "multimodal": True, "default_weight": 1.0},
    "cyclereward": {"class": CycleReward, "repo": "NagaSaiAbhinay/CycleReward-Combo", "multimodal": True, "default_weight": 0.85},
    "laion": {"class": LAIONAestheticScorer, "repo": "RE-N-Y/laion-aesthetic", "multimodal": False, "default_weight": 0.70},
    "shadow": {"class": ShadowAesthetic, "repo": "RE-N-Y/aesthetic-shadow-v2", "multimodal": False, "default_weight": 0.75},
    "ava_clip": {"class": CLIPAestheticScorer, "repo": "RE-N-Y/ava-rating-clip-sampled-True", "multimodal": False, "default_weight": 0.72},
    "ava_siglip": {"class": SiglipAestheticScorer, "repo": "RE-N-Y/ava-rating-siglip-sampled-True", "multimodal": False, "default_weight": 0.72},
    "ava_dinov2": {"class": Dinov2AestheticScorer, "repo": "RE-N-Y/ava-rating-dinov2-sampled-True", "multimodal": False, "default_weight": 0.72},
    "imreward_siglip": {"class": SiglipAestheticScorer, "repo": "RE-N-Y/imreward-fidelity_rating-siglip", "multimodal": False, "default_weight": 0.80},
    "imreward_clip": {"class": CLIPAestheticScorer, "repo": "RE-N-Y/imreward-fidelity_rating-clip", "multimodal": False, "default_weight": 0.80},
    "imreward_dinov2": {"class": Dinov2AestheticScorer, "repo": "RE-N-Y/imreward-fidelity_rating-dinov2", "multimodal": False, "default_weight": 0.80},
    # Custom Neko PickScore
    "neko_pickscore": {"class": CustomPickScorer, "repo": "2dameneko/neko-pickscore", "multimodal": True, "default_weight": 1.0},
}

PRESETS = {
    "fast": ["pickscore", "hpsv2", "laion"],
    "balanced": ["pickscore", "hpsv2", "mps", "imreward", "laion"],
    "comprehensive": ["pickscore", "hpsv2", "mps", "imreward", "laion", "siglip_pref", "shadow", "ava_dinov2", "imreward_dinov2"],
    "aesthetic": ["laion", "shadow", "ava_clip", "ava_siglip", "ava_dinov2", "imreward_siglip", "imreward_clip", "imreward_dinov2"],
    "preference": ["pickscore", "hpsv2", "mps", "imreward", "siglip_pref", "clip_pref", "cyclereward"],
    # Excluded neko_pickscore from 'all' so it remains a standalone single model
    "all": [k for k in MODEL_REGISTRY.keys() if k != "neko_pickscore"] 
}

# ============================================================================
# PROMPT EXTRACTION (NO CACHING)
# ============================================================================
def _parse_comfy_json(raw: str) -> str:
    if not raw: return ""
    raw_str = str(raw).strip()
    if raw_str.startswith("workflow:"): raw_str = raw_str[9:]
    elif raw_str.startswith("prompt:"): raw_str = raw_str[7:]
    try:
        data = json.loads(raw_str) if isinstance(raw_str, str) else raw_str
    except:
        return ""
    if isinstance(data, dict):
        texts = []
        for node in data.values():
            if isinstance(node, dict):
                inputs = node.get("inputs", {})
                if isinstance(inputs, dict) and "text" in inputs:
                    t = inputs["text"]
                    if isinstance(t, str) and t.strip():
                        texts.append(t.strip())
        if texts: return " | ".join(texts)
        nodes = data.get("nodes", [])
        if nodes:
            texts = []
            for node in nodes:
                if isinstance(node, dict) and node.get("type") == "CLIPTextEncode":
                    wv = node.get("widgets_values", [])
                    if wv and isinstance(wv[0], str) and wv[0].strip():
                        texts.append(wv[0].strip())
            if texts: return " | ".join(texts)
    return ""

def extract_comfy_prompt(img_path: str) -> str:
    try:
        with Image.open(img_path) as img:
            info = img.info
            text = getattr(img, "text", {})
            for source in [info, text]:
                for key in ["prompt", "workflow"]:
                    if key in source:
                        res = _parse_comfy_json(source[key])
                        if res: return res
            exif = img.getexif()
            if exif:
                for tag_id in [0x0110, 0x010F]:
                    val = exif.get(tag_id)
                    if val:
                        res = _parse_comfy_json(val)
                        if res: return res
            return ""
    except Exception:
        return ""

def extract_prompts_parallel(files: List[Path], max_workers: int = 16) -> Tuple[List[Path], List[str]]:
    valid_files, prompts = [], []
    print(f"\nExtracting prompts ({max_workers} workers)...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(extract_comfy_prompt, str(f)): f for f in files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting"):
            f = futures[future]
            prompt = future.result()
            valid_files.append(f); prompts.append(prompt)
    return valid_files, prompts

# ============================================================================
# CLUSTERING & VISUALIZATION
# ============================================================================
def jenks_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    if HAS_JENKS:
        try: return np.array(jenkspy.jenks_breaks(data, n_classes))
        except: pass
    return kmeans_breaks(data, n_classes)

def kmeans_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    centers = np.sort(KMeans(n_clusters=n_classes, random_state=42, n_init=10).fit(data.reshape(-1, 1)).cluster_centers_.flatten())
    return np.array([data.min()] + [(centers[i] + centers[i+1]) / 2 for i in range(len(centers)-1)] + [data.max()])

def gmm_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    means = np.sort(GaussianMixture(n_components=n_classes, random_state=42, n_init=5).fit(data.reshape(-1, 1)).means_.flatten())
    return np.array([data.min()] + [(means[i] + means[i+1]) / 2 for i in range(len(means)-1)] + [data.max()])

def percentile_breaks(data: np.ndarray, n_classes: int) -> np.ndarray:
    return np.percentile(data, np.linspace(0, 100, n_classes + 1))

def visualize_clustering(df: pd.DataFrame, scores: np.ndarray, boundaries: np.ndarray, method_name: str, output_dir: Path):
    if not HAS_VIZ: return
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.histplot(scores, bins=50, kde=True, ax=ax, alpha=0.6, color='skyblue', edgecolor='white')
    for i, b in enumerate(boundaries):
        ax.axvline(x=b, color=plt.cm.Set2(i/len(boundaries)), linestyle='--', linewidth=2, 
                   label=f'Bound {i}: {b:.3f}' if i < 5 else None)
    ax.text(0.98, 0.95, f"Method: {method_name}\nTiers: {len(boundaries)-1}\nImages: {len(scores)}\n"
            f"Range: {scores.min():.3f}-{scores.max():.3f}\nMean: {scores.mean():.3f}",
            transform=ax.transAxes, fontsize=9, va='top', ha='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    ax.set_xlabel('Average Score (normalized)'); ax.set_ylabel('Count')
    ax.set_title(f'Clustering: {method_name.upper()}', fontweight='bold'); ax.grid(True, alpha=0.3, linestyle=':')
    plt.savefig(output_dir / f"clustering_{method_name}.png", dpi=300, bbox_inches='tight'); plt.close()

# ============================================================================
# SAVE LOGIC (PROMPTS EXCLUDED FROM OUTPUTS)
# ============================================================================
def save_outputs(results: List[Dict], output_dir: Path, mode: str, tiers: int, 
                 selected_models: List[str], weights: Dict[str, float], clustering_method: str = "jenks"):
    if not results: return
    df = pd.DataFrame(results)
    
    # Ensure prompts are never saved to disk
    if "prompt" in df.columns:
        df = df.drop(columns=["prompt"])
        
    model_cols = [c for c in df.columns if c in MODEL_REGISTRY]
    norm_cols = []
    for col in model_cols:
        valid = df[col].dropna()
        if valid.empty: continue
        mn, mx = valid.min(), valid.max()
        nc = f"{col}_norm"
        df[nc] = (df[col] - mn) / (mx - mn + 1e-8) if mx > mn else 0.5
        norm_cols.append(nc)

    if norm_cols:
        ws = np.zeros(len(df)); tw = 0.0
        for c in model_cols:
            nc = f"{c}_norm"
            if nc in df.columns:
                w = weights.get(c, 1.0)
                ws += df[nc].fillna(0.5).values * w; tw += w
        df["avg_score"] = ws / tw if tw > 0 else df[norm_cols].mean(axis=1)
    else:
        df["avg_score"] = 0.0

    csv_path = output_dir / "scoring_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Saved CSV: {csv_path}")

    if mode in ["txt", "both"]:
        for _, row in df.iterrows():
            src = Path(row["file"])
            with open(src.with_name(src.stem + "_score.txt"), "w", encoding="utf-8") as f:
                f.write(f"Average Score: {row['avg_score']:.4f}\n{'-'*50}\n")
                f.write(f"{'Model':<20} {'Raw':<10} {'Norm':<10} {'Weight':<10}\n")
                for m in model_cols:
                    if pd.notna(row[m]):
                        f.write(f"{m:<20} {row[m]:7.4f}    {row[f'{m}_norm']:.4f}    {weights.get(m, 1.0):.2f}\n")
                    else:
                        f.write(f"{m:<20} {'FAILED':<10} {'FAILED':<10} {'N/A':<10}\n")
        print("Saved .txt files.")

    if mode in ["hierarchy", "both"]:
        scores = df["avg_score"].values
        methods = {"jenks": jenks_breaks, "kmeans": kmeans_breaks, "gmm": gmm_breaks, "percentile": percentile_breaks}
        cm = clustering_method if clustering_method in methods else "jenks"
        boundaries = methods[cm](scores, tiers)
        print(f"\nApplying {cm.upper()} clustering ({tiers} tiers)...")
        if HAS_VIZ: visualize_clustering(df, scores, boundaries, cm, output_dir)
        print(f"\nCluster stats ({cm}):")
        for i in range(tiers):
            mask = (scores >= boundaries[i]) & (scores <= boundaries[i+1] if i == tiers-1 else scores < boundaries[i+1])
            cs = scores[mask]
            if len(cs) > 0:
                print(f"  Tier {i+1:2d}: {len(cs):4d} | [{boundaries[i]:.3f}-{boundaries[i+1]:.3f}] | mean: {cs.mean():.3f}")
        hdir = output_dir / "hierarchy"
        for _, row in df.iterrows():
            score = row["avg_score"]; tier = tiers
            for t in range(tiers):
                if (t == tiers-1 and score >= boundaries[t]) or (boundaries[t] <= score < boundaries[t+1]):
                    tier = t + 1; break
            src = Path(row["file"]); ddir = hdir / str(tier); ddir.mkdir(parents=True, exist_ok=True)
            dest = ddir / src.name; c = 1
            while dest.exists(): dest = ddir / f"{src.stem}_{c}{src.suffix}"; c += 1
            shutil.copy2(src, dest)
        print(f"Saved hierarchy: {hdir}")

# ============================================================================
# MAIN
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Score images with imscore + weighted clustering")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=None)
    p.add_argument("--mode", choices=["hierarchy", "txt", "both"], default="both")
    p.add_argument("--tiers", type=int, default=5)
    mg = p.add_mutually_exclusive_group()
    mg.add_argument("--models", type=str, default=None)
    mg.add_argument("--preset", type=str, default="balanced", choices=list(PRESETS.keys()))
    p.add_argument("--weighting", type=str, default="benchmark", choices=["uniform", "benchmark", "custom"])
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-recursive", action="store_true")
    p.add_argument("--clustering", choices=["jenks", "kmeans", "gmm", "percentile"], default="jenks")
    p.add_argument("--extract-workers", type=int, default=16, help="Threads for prompt extraction")
    p.add_argument("--preprocess-workers", type=int, default=8, help="Threads for image loading/resizing")
    p.add_argument("--skip-prompts", action="store_true", help="Skip prompt extraction")
    p.add_argument("--debug", action="store_true", help="Print first 10 extracted prompts and exit")
    p.add_argument("--custom-model-path", type=str, default=None, 
                   help="Local path to override the 'neko_pickscore' model. If not provided, downloads from HuggingFace.")
    return p.parse_args()

def gather_files(input_path: Path, recursive: bool) -> List[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else []
    ext = {".png", ".jpg", ".jpeg", ".webp"}
    if recursive:
        return sorted([f for f in input_path.rglob("*") if f.is_file() and f.suffix.lower() in ext])
    return sorted([f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in ext])

def main():
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.exists(): print(f"Error: '{input_path}' not found."); sys.exit(1)
    output_dir = args.output.resolve() if args.output else input_path.parent / f"{input_path.name}_scored"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = gather_files(input_path, not args.no_recursive)
    if not files: print("No images found."); sys.exit(0)
    print(f"Found {len(files)} images")

    if args.skip_prompts:
        valid_files = files
        prompts = ["a high quality, detailed, aesthetically pleasing image"] * len(files)
    else:
        valid_files, prompts = extract_prompts_parallel(files, max_workers=args.extract_workers)

    if args.debug:
        print("\n" + "="*60 + "\nDEBUG: First 10 extracted prompts\n" + "="*60)
        for i in range(min(10, len(valid_files))):
            print(f"[{i}] {valid_files[i].name}:\n    PROMPT: '{prompts[i][:150]}{'...' if len(prompts[i])>150 else ''}'\n    LENGTH: {len(prompts[i])}")
        print("="*60)
        sys.exit(0)

    # OPTIMIZED PREPROCESSING
    print(f"\nLoading and preprocessing images ({args.preprocess_workers} workers)...")
    transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    
    def preprocess_single(args_tuple):
        f, prompt = args_tuple
        try:
            tensor = transform(Image.open(f).convert("RGB"))
            return tensor, prompt, str(f), f.name, None
        except Exception as e:
            return None, prompt, str(f), f.name, str(e)

    preprocess_args = [(f, prompts[i]) for i, f in enumerate(valid_files)]
    tensors, results, errors = [], [], 0

    with ThreadPoolExecutor(max_workers=args.preprocess_workers) as executor:
        for tensor, prompt, path_str, name, err in tqdm(executor.map(preprocess_single, preprocess_args), total=len(preprocess_args), desc="Preprocessing"):
            if tensor is not None:
                tensors.append(tensor)
                results.append({"file": path_str, "filename": name, "prompt": prompt[:200]+"..." if len(prompt)>200 else prompt})
            else:
                errors += 1
                
    if errors: print(f"Skipped {errors} unreadable/corrupt images.")
    if not tensors: sys.exit(0)
    images_dataset = torch.stack(tensors)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected_models = [m.strip() for m in args.models.split(",")] if args.models else PRESETS[args.preset]
    weights = {}
    if args.weighting == "uniform":
        for m in selected_models: weights[m] = 1.0
    elif args.weighting == "benchmark":
        for m in selected_models:
            if m in MODEL_REGISTRY: weights[m] = MODEL_REGISTRY[m]["default_weight"]
    elif args.weighting == "custom" and args.weights:
        for item in args.weights.split(","):
            if "=" in item: k, v = item.split("="); weights[k.strip()] = float(v)

    print(f"Device: {device} | Models: {', '.join(selected_models)}")
    
    # ========================================================================
    # CUSTOM MODEL OVERRIDE
    # ========================================================================
    if args.custom_model_path:
        custom_path = Path(args.custom_model_path)
        if custom_path.is_dir():
            print(f"\n🌟 Overriding 'neko_pickscore' with local model path: {custom_path.resolve()}")
            MODEL_REGISTRY["neko_pickscore"]["repo"] = str(custom_path.resolve())
        else:
            print(f"⚠️ Warning: Local path '{args.custom_model_path}' not found. Using default HuggingFace repo for 'neko_pickscore'.")

    for model_name in selected_models:
        if model_name not in MODEL_REGISTRY: continue
        reg = MODEL_REGISTRY[model_name]
        print(f"\n--- Loading {model_name} ---")
        try:
            model = reg["class"].from_pretrained(reg["repo"]).to(device); model.eval()
        except Exception as e: print(f"Load failed {model_name}: {e}"); continue

        print(f"Scoring {model_name}...")
        is_mm = reg["multimodal"]
        model_failed = False
        warned_shape = False

        for i in tqdm(range(0, len(valid_files), args.batch_size), desc=f"  -> {model_name}"):
            bt = images_dataset[i:i+args.batch_size].to(device)
            bp = prompts[i:i+args.batch_size]
            n_imgs = len(bt)
            try:
                with torch.no_grad():
                    scores = model.score(bt, bp) if is_mm else model.score(bt)
                scores_np = scores.cpu().numpy().flatten()
                if len(scores_np) == n_imgs:
                    batch_scores = scores_np
                elif len(scores_np) == 2 * n_imgs:
                    batch_scores = scores_np.reshape(-1, 2).mean(axis=1)
                    if not warned_shape: print(f"  [Note] {model_name} returns 2 scores/image. Averaging."); warned_shape = True
                else:
                    if not warned_shape: print(f"  [Warn] {model_name} shape mismatch ({len(scores_np)} vs {n_imgs}). Truncating."); warned_shape = True
                    batch_scores = scores_np[:n_imgs] if len(scores_np) > n_imgs else np.pad(scores_np, (0, n_imgs - len(scores_np)), constant_values=np.nan)
                for j, s in enumerate(batch_scores): results[i+j][model_name] = float(s)
            except TypeError as e:
                if "return_dict" in str(e) or "unexpected keyword" in str(e):
                    print(f"[ERROR] {model_name} failed: transformers incompatibility. Fix: pip install 'transformers<4.40.0'")
                    model_failed = True; break
                else:
                    for j in range(n_imgs): results[i+j][model_name] = np.nan
            except Exception as e:
                print(f"Error {model_name}: {e}")
                for j in range(n_imgs): results[i+j][model_name] = np.nan

        del model; torch.cuda.empty_cache()
        print(f"Unloaded {model_name}")
        if model_failed:
            for r in results: r.pop(model_name, None)

    print(f"\nSaving results...")
    save_outputs(results, output_dir, args.mode, args.tiers, selected_models, weights, args.clustering)
    print(f"\nDone! Results: {output_dir}")

if __name__ == "__main__":
    main()