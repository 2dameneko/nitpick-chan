#!/usr/bin/env python3
"""
Nitpick-chan Dataset Converter: Hierarchical Folders to Pairwise Preference CSV

This script converts a ranked, hierarchical folder structure of images into a 
pairwise preference dataset suitable for fine-tuning image scoring models 
like PickScore (using Bradley-Terry / Margin Ranking loss).

EXPECTED DIRECTORY STRUCTURE:
    root_dir/
    ├── subject_1/
    │   ├── 0_baseline/      (Lowest tier)
    │   ├── 1_good/
    │   └── 5_masterpiece/   (Highest tier)
    └── subject_2/
        ├── 0_normal/
        └── 2_best/

FEATURES:
    - Automatic Tier Parsing: Reads folder names starting with a number to 
      determine image ranking (higher number = better image).
    - Prompt Extraction: Automatically reads and parses generation prompts 
      from ComfyUI/A1111 metadata embedded in PNG, JPEG, and WEBP files.
    - Pair Generation: Creates all valid (Better Image, Worse Image) pairs 
      across different tiers within the same subject.
    - Balancing & Splitting: Caps the maximum pairs per subject to prevent 
      dataset imbalance, shuffles the data, and splits it into Train/Val sets.

OUTPUT:
    Generates two CSV files based on the --output argument:
    - {output_base}_train.csv
    - {output_base}_val.csv

USAGE EXAMPLE:
    python generate_pairs.py ./my_ranked_images --output dataset.csv --val-ratio 0.1
"""

import json
import re
import random
from pathlib import Path
import pandas as pd
from PIL import Image

def extract_prompt(img_path: Path) -> str:
    """Extracts prompt from ComfyUI/A1111 metadata (PNG/JPEG/WEBP)."""
    try:
        with Image.open(img_path) as img:
            info = img.info
            text = getattr(img, "text", {})
            for source in [info, text]:
                raw = source.get("prompt") or source.get("workflow")
                if raw:
                    raw_str = str(raw).strip()
                    if raw_str.startswith("workflow:"): raw_str = raw_str[9:]
                    elif raw_str.startswith("prompt:"): raw_str = raw_str[7:]
                    try:
                        data = json.loads(raw_str) if isinstance(raw_str, str) else raw_str
                        if isinstance(data, dict):
                            # ComfyUI API format
                            for node in data.values():
                                if isinstance(node, dict):
                                    inp = node.get("inputs", {})
                                    if isinstance(inp, dict) and "text" in inp:
                                        return inp["text"]
                            # ComfyUI UI format
                            nodes = data.get("nodes", [])
                            for n in nodes:
                                if isinstance(n, dict) and n.get("type") == "CLIPTextEncode":
                                    wv = n.get("widgets_values", [])
                                    if wv and isinstance(wv[0], str): return wv[0]
                    except Exception:
                        pass
            return ""
    except Exception:
        return ""

def parse_tier(folder_name: str) -> int:
    """Extracts the leading integer from a folder name (e.g., '5 best' -> 5)."""
    match = re.match(r"^(\d+)", folder_name.strip())
    return int(match.group(1)) if match else -1

def generate_pairs(base_dir: Path, output_csv: Path, max_pairs_per_subject: int = 10000, val_ratio: float = 0.1):
    base_dir = Path(base_dir).resolve()
    if not base_dir.is_dir():
        print(f"Error: {base_dir} is not a directory.")
        return

    # 1. Discover Subject and Tier Directories
    subject_dirs = []
    for item in base_dir.iterdir():
        if item.is_dir():
            has_tiers = any(re.match(r"^\d+", sub.name) for sub in item.iterdir() if sub.is_dir())
            if has_tiers:
                subject_dirs.append(item)

    if not subject_dirs:
        # Fallback: Check if the base_dir itself contains tiers
        has_tiers = any(re.match(r"^\d+", sub.name) for sub in base_dir.iterdir() if sub.is_dir())
        if has_tiers:
            subject_dirs.append(base_dir)
        else:
            print("No valid tiered folder structure found. Expected directories starting with a number.")
            return

    all_pairs = []
    print(f"Found {len(subject_dirs)} subject(s) to process.\n")

    # 2. Process Each Subject
    for subject_dir in subject_dirs:
        print(f"Processing: {subject_dir.name}")
        tier_folders = []
        for sub in subject_dir.iterdir():
            if sub.is_dir():
                tier = parse_tier(sub.name)
                if tier != -1:
                    tier_folders.append((tier, sub))

        if len(tier_folders) < 2:
            print(f"  Skipped: needs at least 2 numbered folders to form pairs.")
            continue

        tier_folders.sort(key=lambda x: x[0])
        images_by_tier = {}
        prompts_by_file = {}
        valid_exts = {'.png', '.jpg', '.jpeg', '.webp'}

        print("  Scanning images & extracting prompts...")
        for tier, folder in tier_folders:
            imgs = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]
            images_by_tier[tier] = imgs
            for img in imgs:
                prompts_by_file[img] = extract_prompt(img) or "a high quality image"

        # 3. Generate Pairwise Combinations (Better vs Worse)
        subject_pairs = []
        tier_keys = sorted(images_by_tier.keys())
        for better_tier in tier_keys:
            for worse_tier in tier_keys:
                if better_tier <= worse_tier: 
                    continue  # Only pair higher tiers against lower tiers
                
                for b_img in images_by_tier[better_tier]:
                    for w_img in images_by_tier[worse_tier]:
                        subject_pairs.append({
                            "img_a": str(b_img),        # The better image
                            "img_b": str(w_img),        # The worse image
                            "prompt_a": prompts_by_file[b_img],
                            "prompt_b": prompts_by_file[w_img],
                            "label": 1.0,               # 1.0 implies img_a is preferred over img_b
                            "subject": subject_dir.name
                        })

        print(f"  Generated {len(subject_pairs)} raw pairs.")
        
        # Cap pairs per subject to prevent one subject from dominating the dataset
        if len(subject_pairs) > max_pairs_per_subject:
            random.shuffle(subject_pairs)
            subject_pairs = subject_pairs[:max_pairs_per_subject]
            print(f"  Sampled down to {max_pairs_per_subject} pairs.")
            
        all_pairs.extend(subject_pairs)

    if not all_pairs:
        print("No pairs generated.")
        return

    # 4. Shuffle and Split into Train/Val
    df = pd.DataFrame(all_pairs)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    val_size = max(1, int(len(df) * val_ratio))
    train_df = df.iloc[val_size:]
    val_df = df.iloc[:val_size]

    # 5. Save to CSV
    train_path = str(output_csv).replace('.csv', '_train.csv')
    val_path = str(output_csv).replace('.csv', '_val.csv')
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"\nDataset ready!")
    print(f"  Train: {len(train_df):>6} pairs -> {train_path}")
    print(f"  Val:   {len(val_df):>6} pairs -> {val_path}")
    print(f"  Ratio: {val_ratio:.0%} validation")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Generate preference pairs with train/val split.")
    p.add_argument("base_dir", type=Path, help="Root directory containing subject folders")
    p.add_argument("--output", type=Path, default="preference_pairs.csv", help="Base name for output CSVs")
    p.add_argument("--max-pairs-per-subject", type=int, default=10000, help="Cap pairs per subject to prevent imbalance")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of data to reserve for validation (default: 0.1)")
    args = p.parse_args()
    
    generate_pairs(args.base_dir, args.output, args.max_pairs_per_subject, args.val_ratio)