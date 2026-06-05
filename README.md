# nitpick-chan

A lightweight, end-to-end toolkit for training and using **personalized aesthetic image scorers** based on [imscore](https://github.com/RE-N-Y/imscore). 

If you want an AI model that rates images exactly according to *your* personal taste, `nitpick-chan` provides the complete pipeline: from organizing your favorite images, to training a custom model (based on [PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1) (CLIP ViT-H/14)), to batch-scoring and sorting your datasets.

## Pre-trained Custom Model
Check out our custom-trained PickScore model on Hugging Face: [2dameneko/neko-pickscore](https://huggingface.co/2dameneko/neko-pickscore)

---

## The Pipeline (3 Scripts)

### 1. `generate_pairs.py` (Dataset Converter)
Converts a manually sorted, hierarchical folder structure into a pairwise preference dataset (CSV).
* **How it works:** You sort your images into folders like `0_bad`, `1_ok`, `2_good`. The script automatically extracts generation prompts from ComfyUI/A1111 metadata and generates `(Better Image, Worse Image)` pairs for training.

### 2. `train_pickscore_full.py` (Training Script)
A highly memory-optimized script for **full fine-tuning** the PickScore Vision Encoder.
* **Optimizations:** Uses Bradley-Terry pairwise loss, SDPA (Scaled Dot-Product Attention), Vision-only Gradient Checkpointing, OpenCV fast-loading, and 8-bit AdamW. 
* **VRAM:** Can run on a single 24GB GPU (RTX 3090/4090) with a batch size of 16 pairs.

### 3. `score_images.py` (Scorer & Sorter)
A batch image scorer built on top of the `imscore` library.
* **Features:** Supports multiple aesthetic models (HPSv2, PickScore, LAION, etc.), calculates weighted average scores, and automatically sorts your images into tiered folders or outputs CSV/TXT reports.
* **Custom Model Support:** Natively supports loading custom Hugging Face models (like `neko-pickscore`) or local checkpoints.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/2dameneko/nitpick-chan.git
cd nitpick-chan

# Create a virtual environment (Recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

<details>
<summary><b>requirements.txt</b> (Click to expand)</summary>

```text
torch
torchvision
numpy

transformers<=4.52
bitsandbytes
opencv-python
pandas
tqdm

imscore
Pillow
jenkspy
scikit-learn
matplotlib
seaborn

einops
sentencepiece
protobuf
```
</details>

---

## Quickstart: Score Images (No Training Required)

If you just want to score and sort your generated images using state-of-the-art aesthetic models without training anything, use the built-in `aesthetic` preset.

```bash
python score_images.py ./path/to/your/images --preset aesthetic --mode both --tiers 4
```
*This will score your images using LAION Aesthetic, Shadow, and AVA models, then automatically copy them into 4 tiered folders based on their visual appeal.*

### Smart Prompt Extraction for Multimodal Models
Models like PickScore, HPSv2, and ImageReward are **multimodal**—they evaluate how well an image aligns with its text prompt. 

`score_images.py` (and `generate_pairs.py`) automatically parses **ComfyUI and Automatic1111 metadata** embedded in your PNG/JPEG/WEBP files:
* **With Metadata:** The image is scored against its actual generation prompt for highly accurate, context-aware preference ranking.
* **Without Metadata:** The script gracefully falls back to a generic positive prompt (`"a high quality, detailed, aesthetically pleasing image"`).

*Tip: Keep your metadata intact when exporting images from your UI for the best multimodal scoring results!*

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
python generate_pairs.py ./my_dataset --output dataset.csv --val-ratio 0.1
```

### Step 2: Train your Custom Model
Use the generated `dataset_train.csv` and `dataset_val.csv` to fine-tune PickScore to your taste.
```bash
python train_pickscore_full.py \
  --train-csv dataset_train.csv \
  --val-csv dataset_val.csv \
  --batch-size 16 \
  --grad-accum 4 \
  --lr 1e-5 \
  --output-dir ./my_custom_model
```
*The script includes Early Stopping and automatically saves the `best_model` to prevent overfitting.*

### Step 3: Score and Sort Images with Your Custom Model
Use your newly trained model to score a massive folder of generated images and sort them into tiers.
```bash
python score_images.py ./path/to/generations \
  --models neko_pickscore \
  --custom-model-path ./my_custom_model/best_model \
  --mode both \
  --tiers 5
```
*This will output a `scoring_results.csv`, detailed `.txt` logs, and a `hierarchy/` folder with images sorted into 5 tiers based on your custom model's scores.*

---

## License
This project is licensed under the **Apache License 2.0**.
