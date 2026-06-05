#!/usr/bin/env python3
"""
Nitpick Optimized Full Fine-Tuning PickScore on Pairwise Preference Data.
- Uses OpenCV for blazing fast CPU decode/resize (Bypasses slow PIL).
- Offloads Normalization to the GPU.
- Uses Bradley-Terry Loss, SDPA, and 8-bit AdamW.
"""

import argparse
import os
import sys
import shutil
import importlib.util
import warnings

# 1. Suppress warnings
warnings.filterwarnings("ignore", message=".*triton not found.*")
warnings.filterwarnings("ignore", message="None of the inputs have requires_grad=True.*")

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import cv2 # <--- NEW: OpenCV for ultra-fast image processing
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor, get_cosine_schedule_with_warmup
from tqdm import tqdm
from functools import partial
import bitsandbytes as bnb

# Prevent OpenCV thread contention with PyTorch DataLoader workers
cv2.setNumThreads(2) 

# ============================================================================
# SPEED OPTIMIZATIONS
# ============================================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ============================================================================
# DATASET & COLLATE
# ============================================================================
class PairwisePreferenceDataset(Dataset):
    def __init__(self, csv_path, processor):
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=['img_a', 'img_b'])
        self.processor = processor
        
    def __len__(self):
        return len(self.df)
        
    def _fast_load_and_resize(self, path):
        # Unicode-safe OpenCV load (Crucial for Windows paths with spaces/special chars)
        img_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            return np.zeros((224, 224, 3), dtype=np.uint8)
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        # Resize shortest side to 224 (matching CLIP processor logic)
        if h < w:
            new_h, new_w = 224, int(w * 224 / h)
        else:
            new_h, new_w = int(h * 224 / w), 224
            
        # INTER_LINEAR is drastically faster than LANCZOS/BICUBIC and virtually identical for CLIP
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Center crop 224x224
        top = (new_h - 224) // 2
        left = (new_w - 224) // 2
        img = img[top:top+224, left:left+224]
        
        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_a = self._fast_load_and_resize(row['img_a'])
        img_b = self._fast_load_and_resize(row['img_b'])
        
        prompt_a = str(row['prompt_a']) if pd.notna(row['prompt_a']) else ""
        prompt_b = str(row['prompt_b']) if pd.notna(row['prompt_b']) else ""
        
        return {
            'img_a': img_a,  # numpy array [224, 224, 3]
            'img_b': img_b,
            'prompt_a': prompt_a, 
            'prompt_b': prompt_b
        }

def collate_fn(batch, processor):
    imgs_a = [x['img_a'] for x in batch]
    imgs_b = [x['img_b'] for x in batch]
    prompts_a = [x['prompt_a'] for x in batch]
    prompts_b = [x['prompt_b'] for x in batch]
    
    # Text processing (CPU)
    inputs_a = processor(text=prompts_a, return_tensors="pt", padding=True, truncation=True, max_length=77)
    inputs_b = processor(text=prompts_b, return_tensors="pt", padding=True, truncation=True, max_length=77)
    
    # Image processing (Fast Numpy -> Tensor)
    def process_imgs(imgs_np):
        batch_imgs = np.stack(imgs_np, axis=0) # [B, 224, 224, 3]
        # Convert to [B, 3, 224, 224] and scale to [0, 1]
        batch_imgs = torch.from_numpy(batch_imgs).permute(0, 3, 1, 2).contiguous()
        return batch_imgs.float() / 255.0 

    pixel_values_a = process_imgs(imgs_a)
    pixel_values_b = process_imgs(imgs_b)
    
    return {
        'pixel_values_a': pixel_values_a,
        'input_ids_a': inputs_a['input_ids'],
        'attention_mask_a': inputs_a['attention_mask'],
        'pixel_values_b': pixel_values_b,
        'input_ids_b': inputs_b['input_ids'],
        'attention_mask_b': inputs_b['attention_mask'],
    }

# ============================================================================
# MAIN TRAINING LOGIC
# ============================================================================
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available.")

    has_triton = importlib.util.find_spec("triton") is not None
    print(f"Triton status: {'ENABLED' if has_triton else 'DISABLED (Using native PyTorch SDPA)'}")

    print(f"Loading model: {args.model_name} with SDPA...")
    model = AutoModel.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa"
    ).to(device)
    
    processor = AutoProcessor.from_pretrained(args.model_name)

    # 1. MEMORY OPTIMIZATION: Gradient Checkpointing
    model.gradient_checkpointing_enable()
    print("Gradient Checkpointing enabled.")

    # 2. MEMORY/PERFORMANCE OPTIMIZATION: Freeze Text Encoder
    for param in model.text_model.parameters():
        param.requires_grad = False
    if hasattr(model, 'text_projection'):
        for param in model.text_projection.parameters():
            param.requires_grad = False
            
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    # 3. SETUP DATALOADERS
    train_dataset = PairwisePreferenceDataset(args.train_csv, processor)
    val_dataset = PairwisePreferenceDataset(args.val_csv, processor)
    
    collate_fn_with_processor = partial(collate_fn, processor=processor)
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, 
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn_with_processor
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, 
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn_with_processor
    )

    # 4. EXTRACT NORMALIZATION STATS FOR GPU
    # We pull the mean/std from the processor so we can do the heavy math on the GPU instead of CPU
    img_proc = getattr(processor, "image_processor", processor)
    mean = torch.tensor(img_proc.image_mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(img_proc.image_std).view(1, 3, 1, 1).to(device)

    # 5. OPTIMIZER & SCHEDULER
    optimizer = bnb.optim.AdamW8bit(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.lr,
        betas=(0.9, 0.999)
    )
    
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(0.1 * num_training_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)

    # ============================================================================
    # TRAINING LOOP
    # ============================================================================
    print("Starting training...")
    model.train()
    global_step = 0
    
    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for step, batch in enumerate(progress_bar):
            pixel_values_a = batch["pixel_values_a"].to(device, non_blocking=True)
            input_ids_a = batch["input_ids_a"].to(device, non_blocking=True)
            attention_mask_a = batch["attention_mask_a"].to(device, non_blocking=True)
            
            pixel_values_b = batch["pixel_values_b"].to(device, non_blocking=True)
            input_ids_b = batch["input_ids_b"].to(device, non_blocking=True)
            attention_mask_b = batch["attention_mask_b"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # GPU Normalization (Offloads heavy math from CPU to GPU)
                pixel_values_a = (pixel_values_a - mean) / std
                pixel_values_b = (pixel_values_b - mean) / std

                img_feat_a = model.get_image_features(pixel_values=pixel_values_a)
                txt_feat_a = model.get_text_features(input_ids=input_ids_a, attention_mask=attention_mask_a)
                
                img_feat_b = model.get_image_features(pixel_values=pixel_values_b)
                txt_feat_b = model.get_text_features(input_ids=input_ids_b, attention_mask=attention_mask_b)

                img_feat_a = img_feat_a / img_feat_a.norm(p=2, dim=-1, keepdim=True)
                txt_feat_a = txt_feat_a / txt_feat_a.norm(p=2, dim=-1, keepdim=True)
                img_feat_b = img_feat_b / img_feat_b.norm(p=2, dim=-1, keepdim=True)
                txt_feat_b = txt_feat_b / txt_feat_b.norm(p=2, dim=-1, keepdim=True)

                logit_scale = model.logit_scale.exp().clamp(max=100.0) if hasattr(model, 'logit_scale') else model.base_model.model.logit_scale.exp().clamp(max=100.0)

                score_a = logit_scale * (img_feat_a * txt_feat_a).sum(dim=-1)
                score_b = logit_scale * (img_feat_b * txt_feat_b).sum(dim=-1)

                loss = -F.logsigmoid(score_a - score_b).mean()
                loss = loss / args.grad_accum

            loss.backward()
            total_loss += loss.item() * args.grad_accum

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            progress_bar.set_postfix({"loss": f"{total_loss / (step + 1):.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        # ============================================================================
        # VALIDATION & CHECKPOINTING
        # ============================================================================
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                pixel_values_a = batch["pixel_values_a"].to(device)
                input_ids_a = batch["input_ids_a"].to(device)
                attention_mask_a = batch["attention_mask_a"].to(device)
                pixel_values_b = batch["pixel_values_b"].to(device)
                input_ids_b = batch["input_ids_b"].to(device)
                attention_mask_b = batch["attention_mask_b"].to(device)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    # GPU Normalization
                    pixel_values_a = (pixel_values_a - mean) / std
                    pixel_values_b = (pixel_values_b - mean) / std

                    img_feat_a = model.get_image_features(pixel_values=pixel_values_a)
                    txt_feat_a = model.get_text_features(input_ids=input_ids_a, attention_mask=attention_mask_a)
                    img_feat_b = model.get_image_features(pixel_values=pixel_values_b)
                    txt_feat_b = model.get_text_features(input_ids=input_ids_b, attention_mask=attention_mask_b)

                    img_feat_a /= img_feat_a.norm(p=2, dim=-1, keepdim=True)
                    txt_feat_a /= txt_feat_a.norm(p=2, dim=-1, keepdim=True)
                    img_feat_b /= img_feat_b.norm(p=2, dim=-1, keepdim=True)
                    txt_feat_b /= txt_feat_b.norm(p=2, dim=-1, keepdim=True)

                    logit_scale = model.logit_scale.exp().clamp(max=100.0) if hasattr(model, 'logit_scale') else model.base_model.model.logit_scale.exp().clamp(max=100.0)
                    score_a = logit_scale * (img_feat_a * txt_feat_a).sum(dim=-1)
                    score_b = logit_scale * (img_feat_b * txt_feat_b).sum(dim=-1)

                    loss = -F.logsigmoid(score_a - score_b).mean()
                    val_loss += loss.item()
                    val_acc += (score_a > score_b).float().mean().item()

        val_loss_avg = val_loss / len(val_loader)
        val_acc_avg = val_acc / len(val_loader)
        
        print(f"\nEpoch {epoch+1} Val Loss: {val_loss_avg:.4f} | Val Accuracy: {100 * val_acc_avg:.2f}%")

        # --- SAVE CURRENT EPOCH CHECKPOINT ---
        epoch_dir = os.path.join(args.output_dir, f"epoch_{epoch+1}")
        os.makedirs(epoch_dir, exist_ok=True)
        model.save_pretrained(epoch_dir, safe_serialization=True)
        print(f"Saved Epoch {epoch+1} checkpoint to {epoch_dir}")

        # --- BEST MODEL & EARLY STOPPING LOGIC ---
        if val_acc_avg > best_val_acc:
            best_val_acc = val_acc_avg
            epochs_no_improve = 0
            best_model_dir = os.path.join(args.output_dir, "best_model")
            os.makedirs(best_model_dir, exist_ok=True)
            print(f"🏆 New best model! (Accuracy: {100 * best_val_acc:.2f}%). Saving to {best_model_dir}...")
            model.save_pretrained(best_model_dir, safe_serialization=True)
            processor.save_pretrained(best_model_dir)
        else:
            epochs_no_improve += 1
            print(f"No improvement in validation accuracy. ({epochs_no_improve}/{args.patience} epochs without improvement)")
            
        if epochs_no_improve >= args.patience:
            print(f"\n🛑 Early stopping triggered! Validation accuracy hasn't improved for {args.patience} epochs.")
            print(f"The best model is safely saved in: {os.path.join(args.output_dir, 'best_model')}")
            break

        model.train()

    # ============================================================================
    # FINAL SAVE (Copy best model to root directory for easy loading)
    # ============================================================================
    print(f"Copying best model to root output directory: {args.output_dir}...")
    best_model_dir = os.path.join(args.output_dir, "best_model")
    if os.path.exists(best_model_dir):
        for item in os.listdir(best_model_dir):
            s = os.path.join(best_model_dir, item)
            d = os.path.join(args.output_dir, item)
            if os.path.isfile(s):
                shutil.copy2(s, d)
    else:
        model.save_pretrained(args.output_dir, safe_serialization=True)
        processor.save_pretrained(args.output_dir)
        
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="yuvalkirstain/PickScore_v1")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train CSV")
    parser.add_argument("--val-csv", type=str, required=True, help="Path to val CSV")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16, help="Pairs per GPU. 16 pairs = 32 images.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Effective batch size = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=1e-5, help="Keep low to prevent catastrophic forgetting")
    parser.add_argument("--patience", type=int, default=2, help="Early stopping patience (epochs without improvement before stopping)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="./pickscore_personal_full")
    args = parser.parse_args()
    
    main(args)