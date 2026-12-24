# nitpick-chan

A lightweight, end-to-end toolkit for training and using **personalized aesthetic image scorers** based on [imscore](https://github.com/RE-N-Y/imscore).

If you want an AI model that rates images exactly according to *your* personal taste, `nitpick-chan` provides the complete pipeline: from organizing your favorite images, to training a custom model (based on [PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1) (CLIP ViT-H/14)), to batch-scoring and sorting your datasets.

## Pre-trained Custom Model
Custom-trained PickScore checkpoints (bf16, weights-only) on Hugging Face:
[2dameneko/neko-pickscore](https://huggingface.co/2dameneko/neko-pickscore)

| Subfolder | Training data | Notes |
|---|---|---|
| `v1/` | ~11k preference pairs | first release (legacy) |
| `muon-v1/` | v1 pairs | Muon optimizer comparison on v1 data |
| `muon-v2a/` | 80k pairs (v2) | best in-distribution val; overconfident scores |
| `muon-v2c/` | 80k pairs (v2) | best score calibration |
| `muon-v2d/` | 80k pairs (v2) | **recommended**: best ranking on unseen collections |

Load any checkpoint as a subfolder of the repo:

```python
from transformers import AutoModel, AutoProcessor
model_id = "2dameneko/neko-pickscore"
model = AutoModel.from_pretrained(model_id, subfolder="muon-v2d", torch_dtype=torch.bfloat16)
processor = AutoProcessor.from_pretrained(model_id, subfolder="muon-v2d")
```

The `muon-v2d` checkpoint is also the PickScore slot of the production `ensemble_v2` preset
(`score_by_ensemble_v2.bat`). It is the default `neko_pickscore` entry in `models.yaml`
(`repo: 2dameneko/neko-pickscore/muon-v2d`), so all scoring loads it straight from Hugging
Face — no local model files needed.

---

## The Pipeline (6 Scripts)

### 1. `generate_pairs.py` (Dataset Converter)
Converts a manually sorted, hierarchical folder structure into a pairwise preference dataset (CSV).
* **How it works:** You sort your images into folders like `0_bad`, `1_ok`, `2_good`. The script automatically extracts generation prompts from ComfyUI/A1111 metadata and generates `(Better Image, Worse Image)` pairs for training.
* **Prompt extraction:** Supports ComfyUI API/UI workflows, Automatic1111 `parameters`, and EXIF tags in PNG/JPEG/WEBP. Positive prompt only (negative prompt is parsed separately).
* **Leak-free split:** `--split-by subject` (default), `image`, or `pair`; `--seed` for reproducibility.
* **Duplicate tiers:** folders sharing the same leading number are merged.
* **Sampling:** when raw pair count exceeds `--max-pairs-per-subject`, pairs are sampled directly instead of materializing all combinations.

### 2. `train_pickscore.py` (Training Script)
A highly memory-optimized script for **full fine-tuning** the PickScore Vision Encoder.
* **Optimizations:** Bradley-Terry pairwise loss, SDPA, text embeddings precomputed once for unique prompts and gathered on GPU, 8-bit AdamW (CUDA) or Muon (`pytorch_optimizer`).
* **bf16 inference by default:** scorer/evaluator default to `--dtype bfloat16` on CUDA (CPU falls back to float32); use `--dtype float32` for strict fp32 comparison. Backbones run in bf16, but the small final score head/dot-product stays in float32 so scalar scores keep full resolution (no bf16 rounding ties in tiering).
* **Realtime logs:** `<output-dir>/train.log` (stdout/stderr tee), `<output-dir>/train_log.jsonl` (step/val/epoch records flushed live), TensorBoard events in `<output-dir>/tb_logs` (`tensorboard --logdir <output-dir>/tb_logs`), flags `--log-every N`, `--no-tensorboard`, `--eval-steps N`, `--snapshot-steps 2000,3000,4000` (saves full snapshots at those micro-batch positions into `<output-dir>/snapshots/epoch{N}_step{M}/`).
* **Speed / VRAM flags:** single batched forward for both images of a pair; uint8 HWC→GPU normalization (4× less PCIe traffic); decoded 224×224 image cache in a shared disk memmap (`--image-cache/--no-image-cache`, `--image-cache-dir`); `--grad-checkpoint auto|on|off|selective` (auto: off on ≥30 GB GPUs, every 2nd layer on 18–30 GB, full on smaller); `--compile default|max-autotune-no-cudagraphs|...` (torch.compile; install `triton-windows` on Windows); `--freeze-layers N` (freeze first N vision blocks to skip their backward); `--attn-backend sdpa|cudnn`.
* **Optimizers:** `--optimizer adam` (default) or `--optimizer muon` (2D weights via Muon, biases/norms via AdamW group).
* **Correct scheduler:** cosine schedule steps per optimizer step, warmup ratio, residual gradient flush at epoch end.
* **Validation:** pair-weighted val_loss / val_acc; best model by `--metric val_loss|val_acc|composite`.
* **Robustness:** corrupt images skipped with warning; OOM batch split retry; seed/resume/eval-only/metrics CSV.
* **VRAM:** Can run on a single 24GB GPU (RTX 3090/4090) with a batch size of 16 pairs and grad-accum 4.

### 3. `nitpick-chan.py` (Scorer & Sorter)
A batch image scorer built on top of the `imscore` library.
* **Features:** Supports multiple aesthetic models (HPSv2, PickScore, LAION, etc.), calculates weighted average scores, and automatically sorts your images into tiered folders or outputs CSV/TXT/JSON/HTML reports.
* **Per-model preprocessing:** each model applies its own transform (Siglip/Dinov2/DFN5B use 384/256px; HPSv2 uses aspect-preserving resize; PickScore uses canonical CLIP 224px).
* **Lazy loading:** images are loaded per batch (cv2, Unicode-safe), not stacked into one CPU tensor.
* **Score cache:** `--score-cache`, `--resume`, `--only-new` for incremental scoring.
* **Clustering:** Jenks/KMeans/GMM/percentile/equal-width; tiers clamped to unique values/sample count; NaN/failed images go to `failed/` dir; boundaries saved to `tier_boundaries.json`.
* **Reports:** TXT reports written to `output_dir/txt/` (not next to source images); prompts optional via `--include-prompts`.
* **Calibration:** `--calibration-file` from `eval_scorer.py` applies calibrated ensemble weights; a calibration JSON may also set `"normalization": "zscore"` to standardize each model column before applying weights (default is per-column min-max).
* **Extras:** `--list-models`, `--model-info`, `--strict-models`, `--config`, `--html-report`, `--top-k`, `--min-score`, `--dry-run`, `--watch`.
* **Identity (optional):** `--identity-reference references/identity_reference.npz` adds `identity_distance` /
  `identity_verdict` / `face_count` columns to the reports (separate axis; never part of `avg_score`).
  For sorting purely by similarity use `sort_by_identity.bat`.

### 4. `eval_scorer.py` (Evaluation & Calibration)
Evaluates scorers on a tiered dataset (e.g. `./tiered_dataset`):
* pairwise accuracy vs human tiers, per-subject breakdown
* Kendall tau / Spearman rank correlation
* calibration curves (raw score -> mean tier)
* logistic-regression calibration of ensemble weights (symmetrized pairwise examples)
* outputs `eval_report.json`, `eval_scores.csv`, `calibration.json`.

### 5. `sort_identity.py` (Character Similarity Sorter)
Sorts images by how similar the character is to a reference set — a **separate axis from
aesthetics** (it never affects `avg_score` of the ensemble).
* **How it works:** anime face detector (`deepghs/anime_face_detection`) finds faces; CCIP
  (`deepghs/ccip_onnx`) scores each face crop against reference features; verdict per image =
  best face's median CCIP distance. Verdicts: `similar` (≤0.16) / `doubtful` (≤0.24) /
  `not_similar`; images without faces go to `no_face/`.
* **Output:** `identity_tiers/identity_01 … identity_10` (higher number = MORE similar,
  like aesthetic tiers) + `no_face/` + `identity_results.csv`.
* **Reference:** `references/identity_reference.npz` — precomputed CCIP features of curated
  reference crops (~30 KB of numbers, committed; the crop images themselves stay local).
  Rebuild after re-marking references with `make_identity_reference.py`.
* **Models:** auto-download from Hugging Face on first run (standard HF cache); a local
  `models/` dir overrides. GPU via `onnxruntime-gpu` (CUDA EP), automatic CPU fallback.

### 6. Shared package `nitpick_chan/`
* `metadata.py` — prompt/metadata extraction (ComfyUI API/UI, A1111, EXIF PNG/WEBP/JPEG), image inspection.
* `files.py` — image discovery, tier parsing.
* `clustering.py` — clustering boundaries and tier assignment.
* `identity.py` — character identity similarity (face detection + CCIP, GPU ORT with CPU fallback, feature npz save/load).
* `models.py` — model loading, per-model preprocessing, lazy image loading, scoring loop.
* `registry.py` — model registry loading from `models.yaml`.
* `cache.py` — score cache / incremental scoring.
* `features.py` — feature tensor/logit scale helpers.
* `ensemble.py` — score normalization, calibration weights, HTML report.
* `reporting.py` — CSV/JSON/TXT/HTML reports, clustering visualization, hierarchy.
* `dataset.py` — pairwise preference dataset generation.
* `training.py` — PickScore fine-tuning (AdamW/Muon).
* `evaluation.py` — evaluation and calibration harness.
* `monitoring.py` — run monitoring/logging helpers.
* `scorer.py` — scorer CLI/orchestration.
* `common.py`, `core.py` — backward-compatible facades.
* `models.yaml` — model registry and presets (no hardcoded registry in code).

---

## Installation

```bash
# Clone the repository
git clone https://github.com/2dameneko/nitpick-chan.git
cd nitpick-chan

# Recommended: install_deps.py uses uv (downloads managed Python 3.12.9 into python_embeded)
python install_deps.py

# Windows wrapper
install.bat
```

`install_deps.py`:
* embeds/downloads a managed Python (default 3.12.9) via `uv` if available, so you do not depend on the system Python version;
* creates `venv` (self-contained, on top of embedded `python_embeded`; override with `--venv`);
* installs CUDA `torch==2.14.1+cu130` / `torchvision==0.29.1+cu130` from PyTorch index (or `--cpu` for CPU wheels);
* installs pinned `requirements.txt` (transformers 4.53.3, imscore 0.0.11, onnxruntime-gpu 1.32.0, bitsandbytes 0.51.0, pytorch_optimizer 4.1.1, etc.);
* verifies key imports.

All scoring/identity models are fetched from Hugging Face on demand (into the standard HF
cache) — the repo itself contains no model weights.

`requirements.txt` (pinned):

```text
numpy>=2.5.5
transformers==4.53.3
tokenizers==0.21.4
huggingface-hub==0.36.2
bitsandbytes==0.51.0
pytorch_optimizer==4.1.1
triton-windows==3.9.0.post30; sys_platform == "win32"
opencv-python==5.1.0.95
pandas==2.3.3
tqdm==4.70.2
imscore==0.0.11
open-clip-torch==4.3.0
Pillow==12.3.0
onnxruntime-gpu==1.32.0
jenkspy==0.4.1
scikit-learn==1.7.2
scipy==1.18.1
matplotlib==3.10.9
seaborn==0.13.2
pyarrow==25.0.1
pyyaml==6.0.5
einops==0.8.2
sentencepiece==0.2.3
protobuf==7.37.1
pytest==9.2.0
pytest-cov==7.1.0
```

Python requirement: `>=3.12` (scipy 1.18 / numpy 2.5 require 3.12).

---

## Quickstart: Score Images (No Training Required)

```bash
python nitpick-chan.py ./path/to/your/images --preset aesthetic --mode both --tiers 4
```
*This will score your images using LAION Aesthetic, Shadow, and AVA models, then automatically copy them into 4 tiered folders based on their visual appeal.*

For the owner's personal taste ranking use `--preset ensemble_v2 --calibration-file ensemble_v2_calibration.json`
(or `score_by_ensemble_v2.bat`) — 3 zero-shot aesthetic models plus `neko_pickscore muon-v2d`, all loaded from Hugging Face.

### Smart Prompt Extraction for Multimodal Models
Models like PickScore, HPSv2, and ImageReward are **multimodal**—they evaluate how well an image aligns with its text prompt.

Scoring now defaults to **`--prompt-mode fixed`**: one shared prompt (default
`masterpiece, best quality, highly detailed`, overridable with `--prompt`) is used
for every image. This is the recommended mode when ranking a curated selection
across scenes; extracting each image's own generation prompt instead adds a
per-prompt score offset that acts as noise for ranking.

Per-image metadata extraction remains available via `--prompt-mode positive|negative|full|all`:
* **ComfyUI API and UI workflows** embedded in PNG/JPEG/WEBP metadata (EXIF tags 0x010f workflow, 0x0110 prompt, 0x9286 UserComment).
* **Automatic1111 `parameters`** text metadata (positive prompt before `Negative prompt:`).
* **EXIF PNG/WEBP/JPEG** tags.

*Tip: Keep your metadata intact when exporting images from your UI for the best multimodal scoring results!*

---

## Windows .bat Wrappers

All bats run from their own folder, resolve `venv`/`.venv`/system Python automatically and
pin `CUDA_VISIBLE_DEVICES=0`; drop a folder onto a bat (drag & drop) to process it.

| Bat | What it does |
|---|---|
| `install.bat` | one-shot dependency install (`install_deps.py`, uv + embedded Python) |
| `score_by_ensemble_v2.bat` | **production taste ranking**: 4-slot ensemble, all weights from HF, 10 tiers + HTML/CSV/TXT reports |
| `scoreby_by_neko_pickcore.bat` | single-model ranking with `neko_pickscore` (default `muon-v2d` from HF) |
| `scoreby_by_neko_pickcore_v1.bat` | same, `muon-v1` checkpoint |
| `score_by_aesthetic_ensemble.bat` | general-purpose `aesthetic` preset (zero-shot models) |
| `sort_by_identity.bat` | sort by character similarity (`identity_10` = most similar; `no_face/` separate) |
| `train_dataset_prepare.bat` | tiered folders → `dataset_train.csv` / `dataset_val.csv` |
| `train_pickscore.bat` | fine-tune PickScore on your dataset |

---

## Advanced Usage: Train Your Own Taste

### Step 1: Generate the Dataset
Organize your images into folders starting with a number (higher number = better image).
```text
my_dataset/
├── subject_cats/
│   ├── 0_mmm...ok/
│   ├── 1_okay/
│   └── 2_beautiful/
└── subject_dogs/
    ├── 0_bad/
    └── 1_good/
```
Run the converter:
```bash
python generate_pairs.py ./my_dataset --output dataset.csv --val-ratio 0.1 --split-by subject
```

### Step 2: Train your Custom Model
Use the generated `dataset_train.csv` and `dataset_val.csv` to fine-tune PickScore to your taste.
```bash
python train_pickscore.py \
  --train-csv dataset_train.csv \
  --val-csv dataset_val.csv \
  --batch-size 16 \
  --grad-accum 4 \
  --lr 1e-5 \
  --optimizer adam \
  --output-dir ./my_custom_model
```
*The script includes Early Stopping, metrics CSV, and automatically saves the `best_model` to prevent overfitting.*

Muon variant:
```bash
python train_pickscore.py \
  --train-csv dataset_train.csv \
  --val-csv dataset_val.csv \
  --optimizer muon \
  --muon-lr 1e-4 \
  --lr 1e-5 \
  --batch-size 16 \
  --grad-accum 4 \
  --output-dir ./my_custom_model_muon
```
Muon uses Newton–Schulz orthogonalization on 2D weight matrices; biases/norms stay in an AdamW group. Install `pytorch_optimizer` (done by `install_deps.py`).

### Step 3: Score and Sort Images with Your Custom Model
From Hugging Face (default `neko_pickscore` = `muon-v2d`, or point at another subfolder):
```bash
python nitpick-chan.py ./path/to/generations --models neko_pickscore --mode both --tiers 5
python nitpick-chan.py ./path/to/generations --models neko_pickscore \
  --custom-model-repo 2dameneko/neko-pickscore/muon-v1 --mode both --tiers 5
```
Or from a local checkpoint (offline):
```bash
python nitpick-chan.py ./path/to/generations \
  --models neko_pickscore \
  --custom-model-path ./my_custom_model/best_model \
  --mode both \
  --tiers 5
```
*This will output `scoring_results.csv`, TXT reports in `txt/`, `tier_boundaries.json`, and a `hierarchy/` folder with images sorted into 5 tiers based on your custom model's scores.*

### Step 4: Evaluate & Calibrate
```bash
python eval_scorer.py ./tiered_dataset --preset balanced --output ./eval_out
```
Produces pairwise accuracy, rank correlation, calibration curve, and calibrated ensemble weights (`calibration.json`). Use with:
```bash
python nitpick-chan.py ./images --preset balanced --calibration-file ./eval_out/calibration.json
```

---

## Testing

```bash
python -m pytest tests -q
python -m pytest tests --cov=nitpick_chan --cov-report=term-missing
```

Tests cover prompt extraction (ComfyUI API/UI, A1111, EXIF PNG/WEBP), clustering/tier assignment, scorer core/cache/preprocessing, output saving, dataset pair generation/splits, optimizer/scheduler/Muon, evaluation/calibration.

---

## License
This project is licensed under the **Apache License 2.0** (see `LICENSE`).
