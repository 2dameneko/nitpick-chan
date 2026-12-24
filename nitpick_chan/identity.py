"""
Character identity similarity (separate axis, not an ensemble slot).

Uses CCIP (anime character similarity, diff matrix lower=closer) on face crops detected by
the anime face detector, against a user-provided reference set of crops. ACE (DINOv3 LoRA)
cosine is optional (requires transformers 5.x with dinov3_vit). Verdicts: similar / doubtful /
not_similar, with calibrated thresholds (CCIP 0.16, ACE 0.45 for this generator).
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

# HF sources for identity models; local models/ dir (if present) overrides them.
CCIP_REPO = "deepghs/ccip_onnx"
CCIP_SUB = "ccip-caformer-24-randaug-pruned"
DET_REPO = "deepghs/anime_face_detection"
DET_SUB = "face_detect_v1.4_s"
ACE_REPO = "Be-Un-Merre-Human/Anime-Character-Embedder"
ACE_DIR = "anime_char_embedder"

DEFAULT_CCIP_THR = 0.16
DEFAULT_ACE_THR = 0.45
DET_SIZE = 640
MARGIN = 0.5
MAX_CROP_SIDE = 512


def verdict_ccip(diff: float, thr: float = DEFAULT_CCIP_THR) -> str:
    """CCIP diff: lower = closer. similar <= thr, doubtful <= 1.5*thr, else not_similar."""
    if diff <= thr:
        return "similar"
    if diff <= 1.5 * thr:
        return "doubtful"
    return "not_similar"


def verdict_ace(cos: float, thr: float = DEFAULT_ACE_THR) -> str:
    """ACE cosine: higher = closer. similar >= thr, doubtful >= 0.6*thr, else not_similar."""
    if cos >= thr:
        return "similar"
    if cos >= 0.6 * thr:
        return "doubtful"
    return "not_similar"


def is_feature_reference(path: Any) -> bool:
    """True if reference path is a precomputed feature npz (no crops needed at runtime)."""
    return str(path).lower().endswith(".npz")


def attach_reference(scorer: "IdentityScorer", path_or_list: Any) -> int:
    """Set scorer reference from crops JSON/list (computes features) or npz (precomputed)."""
    if isinstance(path_or_list, (str, Path)) and is_feature_reference(path_or_list):
        return scorer.load_reference_features(path_or_list)
    return scorer.set_reference(parse_reference(path_or_list))


def parse_reference(path_or_list: Any) -> List[str]:
    """Parse reference crops: JSON list of crop paths or dict with 'reference_crops'."""
    if isinstance(path_or_list, (list, tuple)):
        return [str(p) for p in path_or_list]
    p = Path(path_or_list)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        crops = data.get("reference_crops") or data.get("crops") or []
        return [str(c) for c in crops]
    if isinstance(data, list):
        return [str(c) for c in data]
    return []


def _hf_snapshot(repo: str, patterns: Optional[List[str]] = None) -> Optional[Path]:
    """Fetch model files from HuggingFace hub into the standard HF cache (one-time)."""
    try:
        from huggingface_hub import snapshot_download
        print(f"Downloading {repo} from HuggingFace (one-time)...", flush=True)
        return Path(snapshot_download(repo, allow_patterns=patterns))
    except Exception as exc:
        print(f"[Warn] HF download failed for {repo}: {exc}", file=sys.stderr)
        return None


def _bounded(img: Image.Image, size: int = MAX_CROP_SIDE) -> Image.Image:
    w, h = img.size
    scale = size / max(w, h)
    if scale < 1:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    return img


def ccip_preprocess(image: Image.Image, size: int = 384) -> np.ndarray:
    image = image.resize((size, size), resample=Image.BILINEAR)
    data = np.array(image).transpose(2, 0, 1).astype(np.float32) / 255.0
    mean = np.asarray((0.48145466, 0.4578275, 0.40821073))
    std = np.asarray((0.26862954, 0.26130258, 0.27577711))
    return (data - mean[:, None, None]) / std[:, None, None]


def detect_faces(sess: Any, img: Image.Image, det_size: int = DET_SIZE, margin: float = MARGIN,
                 thr: float = 0.307, thr_iou: float = 0.35) -> List[Image.Image]:
    """Detect anime faces with YOLO ONNX output and NMS; return expanded crops."""
    arr = np.array(img.resize((det_size, det_size), Image.BILINEAR)).transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(None, {"images": arr[None, ...]})[0][0]
    conf = out[4]
    order = np.argsort(-conf)
    keep = []
    for i in order:
        if conf[i] < thr:
            break
        b = out[:4, i]
        x0, y0, x1, y1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        overlap = False
        for k in keep:
            kb = out[:4, k]
            kx0, ky0, kx1, ky1 = kb[0], kb[1], kb[0] + kb[2], kb[1] + kb[3]
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = b[2] * b[3] + kb[2] * kb[3] - inter
            if union > 0 and inter / union > thr_iou:
                overlap = True
                break
        if not overlap:
            keep.append(i)
    w0, h0 = img.size
    sx, sy = w0 / det_size, h0 / det_size
    crops = []
    for i in keep:
        x, y, bw, bh = out[0, i], out[1, i], out[2, i], out[3, i]
        x0, y0 = x * sx, y * sy
        x1, y1 = (x + bw) * sx, (y + bh) * sy
        mx, my = bw * sx * margin, bh * sy * margin
        x0, y0 = max(0, x0 - mx), max(0, y0 - my)
        x1, y1 = min(w0, x1 + mx), min(h0, y1 + my)
        crops.append(img.crop((int(x0), int(y0), int(x1), int(y1))))
    return crops


class IdentityScorer:
    """CCIP (+ optional ACE) identity scorer against a fixed reference crop set."""

    def __init__(self, models_dir: Optional[str] = None, ccip_thr: float = DEFAULT_CCIP_THR,
                 ace_thr: float = DEFAULT_ACE_THR, margin: float = MARGIN):
        self.models_dir = Path(models_dir or "models")
        self.ccip_thr = float(ccip_thr)
        self.ace_thr = float(ace_thr)
        self.margin = float(margin)
        self._feat_sess = None
        self._met_sess = None
        self._det_sess = None
        self._ace_model = None
        self._ace_cfg = None
        self._ace_deps = None
        self._ace_model_dir = None
        self._ref_feat = None
        self._ref_emb = None
        self._ref_n = 0

    @staticmethod
    def _ensure_cudnn_path() -> None:
        """Add torch's lib dir to PATH so onnxruntime-gpu can find cudnn64_9.dll (bundled by torch)."""
        import os
        try:
            import torch
            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            if (torch_lib / "cudnn64_9.dll").exists():
                p = os.environ.get("PATH", "")
                if str(torch_lib) not in p.split(os.pathsep):
                    os.environ["PATH"] = str(torch_lib) + os.pathsep + p
        except Exception:
            pass

    def _load(self) -> bool:
        if ort is None:
            return False
        self._ensure_cudnn_path()
        # Local models/ dir overrides; otherwise auto-download from HF into the hub cache.
        ccip_dir = self.models_dir / "ccip" / CCIP_SUB
        if not ((ccip_dir / "model_feat.onnx").exists() and (ccip_dir / "model_metrics.onnx").exists()):
            snap = _hf_snapshot(CCIP_REPO, [f"{CCIP_SUB}/model_feat.onnx", f"{CCIP_SUB}/model_metrics.onnx"])
            if snap is None:
                return False
            ccip_dir = snap / CCIP_SUB
        det_dir = self.models_dir / "anime_face_detection" / DET_SUB
        if not (det_dir / "model.onnx").exists():
            snap = _hf_snapshot(DET_REPO, [f"{DET_SUB}/model.onnx", f"{DET_SUB}/threshold.json"])
            if snap is None:
                return False
            det_dir = snap / DET_SUB
        feat_path = ccip_dir / "model_feat.onnx"
        met_path = ccip_dir / "model_metrics.onnx"
        det_path = det_dir / "model.onnx"
        # GPU first (onnxruntime-gpu), automatic CPU fallback if CUDA EP unavailable.
        # kSameAsRequested arena + limited cuDNN workspace keep VRAM low.
        cuda_opts = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"}
        providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        self._feat_sess = ort.InferenceSession(str(feat_path), providers=providers)
        self._met_sess = ort.InferenceSession(str(met_path), providers=providers)
        self._det_sess = ort.InferenceSession(str(det_path), providers=providers)
        thr_path = det_dir / "threshold.json"
        self._det_thr = 0.307
        if thr_path.exists():
            try:
                self._det_thr = float(json.loads(thr_path.read_text(encoding="utf-8")).get("threshold", 0.307))
            except Exception:
                pass
        return True

    def _try_ace(self) -> bool:
        """ACE (DINOv3 LoRA) requires transformers 5.x (dinov3_vit); main venv has 4.53.
        Run ACE in a separate subprocess with PYTHONPATH=models/dinov3_deps so main venv stays
        compatible with imscore models (SiglipVisionModel.vision_model). Model weights:
        local models/anime_char_embedder overrides, otherwise HF cache."""
        ace_dir = self.models_dir / ACE_DIR
        if not (ace_dir / "config.json").exists():
            snap = _hf_snapshot(ACE_REPO)
            if snap is None:
                return False
            ace_dir = snap
        deps_dir = self.models_dir / "dinov3_deps"
        if not deps_dir.exists():
            return False
        self._ace_model_dir = str(ace_dir)
        self._ace_deps = str(deps_dir)
        return True

    def _ace_emb(self, imgs: List[Image.Image], paths: Optional[List[str]] = None) -> np.ndarray:
        """Compute ACE embeddings via subprocess (PYTHONPATH=dinov3_deps)."""
        import os
        import subprocess
        import sys
        import tempfile
        deps = self._ace_deps
        if not deps:
            return np.zeros((0, 512), dtype=np.float32)
        env = os.environ.copy()
        env["PYTHONPATH"] = deps + os.pathsep + str(Path(__file__).resolve().parents[1])
        if self._ace_model_dir:
            env["NITPICK_ACE_DIR"] = self._ace_model_dir
        tmp_dir = Path(tempfile.mkdtemp(prefix="ace_"))
        try:
            if paths is None:
                paths = []
                for i, im in enumerate(imgs):
                    p = tmp_dir / f"c{i}.png"
                    im.save(p, "PNG")
                    paths.append(str(p))
            paths_json = tmp_dir / "paths.json"
            paths_json.write_text(json.dumps(paths), encoding="utf-8")
            out_npy = tmp_dir / "embs.npy"
            code = (
                "import json, os, sys, numpy as np, torch\n"
                "from PIL import Image\n"
                "from transformers import AutoModel\n"
                "ace_dir = os.environ.get('NITPICK_ACE_DIR', 'models/anime_char_embedder')\n"
                "m = AutoModel.from_pretrained(ace_dir, trust_remote_code=True, local_files_only=True)\n"
                "cfg = m.config\n"
                "mean = torch.tensor(cfg.normalize_mean).view(3,1,1); std = torch.tensor(cfg.normalize_std).view(3,1,1)\n"
                "paths = json.loads(open(sys.argv[1], encoding='utf-8').read())\n"
                "tensors = []\n"
                "for p in paths:\n"
                "    im = Image.open(p).convert('RGB')\n"
                "    w,h = im.size; sc = cfg.img_size/max(w,h); nw,nh = max(1,round(w*sc)), max(1,round(h*sc))\n"
                "    im2 = im.resize((nw,nh), Image.Resampling.BICUBIC if sc>1 else Image.Resampling.BILINEAR)\n"
                "    canvas = Image.new('RGB', (cfg.img_size, cfg.img_size), (cfg.letterbox_fill,)*3)\n"
                "    canvas.paste(im2, ((cfg.img_size-nw)//2, (cfg.img_size-nh)//2))\n"
                "    arr = np.asarray(canvas, dtype=np.float32)/255.0\n"
                "    tensors.append((torch.from_numpy(arr.transpose(2,0,1))-mean)/std)\n"
                "batch_t = torch.stack(tensors)\n"
                "if torch.cuda.is_available(): m = m.to('cuda')\n"
                "embs = []\n"
                "for i in range(0, batch_t.shape[0], 32):\n"
                "    batch = batch_t[i:i + 32]\n"
                "    if torch.cuda.is_available(): batch = batch.to('cuda')\n"
                "    with torch.no_grad(): embs.append(m(batch).detach().float().cpu())\n"
                "embs = torch.cat(embs).numpy()\n"
                "embs = embs/np.linalg.norm(embs, axis=1, keepdims=True)\n"
                "np.save(sys.argv[2], embs)\n"
            )
            r = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(paths_json), str(out_npy)],
                               env=env, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not out_npy.exists():
                return np.zeros((0, 512), dtype=np.float32)
            return np.load(out_npy)
        finally:
            try:
                import shutil
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass

    def save_reference_features(self, path: Any, meta: Optional[Dict] = None) -> bool:
        """Persist reference CCIP feats + ACE embs to npz so the repo can store numbers, not images."""
        if self._ref_feat is None:
            return False
        arrays = {"ref_feat": np.asarray(self._ref_feat, dtype=np.float32)}
        if self._ref_emb is not None and len(self._ref_emb):
            arrays["ref_emb"] = np.asarray(self._ref_emb, dtype=np.float32)
        if meta:
            arrays["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False))
        np.savez(str(path), **arrays)
        return True

    def load_reference_features(self, path: Any) -> int:
        """Load precomputed reference features from npz. Returns count (0 on failure)."""
        if not self._load():
            return 0
        try:
            d = np.load(str(path), allow_pickle=False)
        except Exception:
            return 0
        if "ref_feat" not in d:
            return 0
        self._ref_feat = np.asarray(d["ref_feat"], dtype=np.float32)
        self._ref_n = int(self._ref_feat.shape[0])
        self._ref_emb = np.asarray(d["ref_emb"], dtype=np.float32) if "ref_emb" in d else None
        if self._ref_emb is not None:
            self._try_ace()  # set _ace_deps so ACE cos can be computed against loaded embs
        return self._ref_n

    def set_reference(self, crops: List[str]) -> int:
        """Compute reference CCIP features (and ACE embeddings if available). Returns count."""
        if not self._load():
            return 0
        imgs = []
        for p in crops:
            try:
                im = Image.open(p).convert("RGB")
                imgs.append(_bounded(im))
            except Exception:
                pass
        if not imgs:
            return 0
        data = np.stack([ccip_preprocess(im, 384) for im in imgs]).astype(np.float32)
        ref_feat, = self._feat_sess.run(["output"], {"input": data})
        self._ref_feat = ref_feat
        self._ref_n = ref_feat.shape[0]
        if self._try_ace():
            self._ref_emb = self._ace_emb(imgs, paths=crops)
        return self._ref_n

    def score_image(self, path: str) -> Dict[str, Any]:
        """Score one image: detect faces, CCIP median diff and optional ACE cosine to reference."""
        out: Dict[str, Any] = {"identity_distance": float("nan"), "identity_verdict": "no_face",
                               "identity_ace_cos": float("nan"), "face_count": 0}
        if self._ref_n == 0 or self._det_sess is None:
            return out
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            return out
        crops = detect_faces(self._det_sess, im, thr=self._det_thr, margin=self.margin)
        out["face_count"] = len(crops)
        if not crops:
            return out
        crops = [_bounded(c) for c in crops]
        data = np.stack([ccip_preprocess(c, 384) for c in crops]).astype(np.float32)
        feat, = self._feat_sess.run(["output"], {"input": data})
        stacked = np.concatenate([feat, self._ref_feat], axis=0).astype(np.float32)
        diff, = self._met_sess.run(["output"], {"input": stacked})
        n_c = feat.shape[0]
        cand_ref = diff[:n_c, n_c:n_c + self._ref_n]
        med = np.median(cand_ref, axis=1)
        best = float(np.min(med))
        out["identity_distance"] = best
        out["identity_verdict"] = verdict_ccip(best, self.ccip_thr)
        if self._ref_emb is not None and self._ref_emb.shape[0] > 0:
            emb = self._ace_emb(crops)
            if emb.shape[0] > 0:
                sim = emb @ self._ref_emb.T
                cos = float(np.max(np.median(sim, axis=1)))
                out["identity_ace_cos"] = cos
        return out

    def score_images(self, paths: List[str], progress_every: int = 25) -> List[Dict[str, Any]]:
        """Batch scoring: ACE computed once for all crops in one subprocess call.
        Prints progress every `progress_every` images (0 disables)."""
        import time
        outs = []
        all_crops = []
        crop_map = []
        t0 = time.time()
        for i, p in enumerate(paths):
            if progress_every and (i + 1) % progress_every == 0:
                el = time.time() - t0
                eta = el / (i + 1) * (len(paths) - i - 1)
                print(f"  identity: {i + 1}/{len(paths)} ({el:.0f}s elapsed, ~{eta:.0f}s left)", flush=True)
            out = {"identity_distance": float("nan"), "identity_verdict": "no_face",
                   "identity_ace_cos": float("nan"), "face_count": 0}
            outs.append(out)
            if self._ref_n == 0 or self._det_sess is None:
                continue
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                continue
            crops = detect_faces(self._det_sess, im, thr=self._det_thr, margin=self.margin)
            out["face_count"] = len(crops)
            if not crops:
                continue
            crops = [_bounded(c) for c in crops]
            data = np.stack([ccip_preprocess(c, 384) for c in crops]).astype(np.float32)
            feat, = self._feat_sess.run(["output"], {"input": data})
            stacked = np.concatenate([feat, self._ref_feat], axis=0).astype(np.float32)
            diff, = self._met_sess.run(["output"], {"input": stacked})
            n_c = feat.shape[0]
            cand_ref = diff[:n_c, n_c:n_c + self._ref_n]
            med = np.median(cand_ref, axis=1)
            best = float(np.min(med))
            out["identity_distance"] = best
            out["identity_verdict"] = verdict_ccip(best, self.ccip_thr)
            crop_map.append((len(outs) - 1, crops))
            all_crops.extend(crops)
        if self._ref_emb is not None and self._ref_emb.shape[0] > 0 and all_crops:
            embs = self._ace_emb(all_crops)
            if embs.shape[0] == len(all_crops):
                pos = 0
                for idx, crops in crop_map:
                    n = len(crops)
                    emb = embs[pos:pos + n]
                    pos += n
                    sim = emb @ self._ref_emb.T
                    cos = float(np.max(np.median(sim, axis=1)))
                    outs[idx]["identity_ace_cos"] = cos
        return outs