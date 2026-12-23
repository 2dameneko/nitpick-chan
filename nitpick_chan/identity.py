"""
Character identity similarity (separate axis, not an ensemble slot).

Uses CCIP (anime character similarity, diff matrix lower=closer) on face crops detected by
the anime face detector, against a user-provided reference set of crops. ACE (DINOv3 LoRA)
cosine is optional (requires transformers 5.x with dinov3_vit). Verdicts: similar / doubtful /
not_similar, with calibrated thresholds (CCIP 0.16, ACE 0.45 for this generator).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

CCIP_FEAT = "ccip-caformer-24-randaug-pruned/model_feat.onnx"
CCIP_METRICS = "ccip-caformer-24-randaug-pruned/model_metrics.onnx"
CCIP_METRICS_JSON = "ccip-caformer-24-randaug-pruned/metrics.json"
DET_MODEL = "face_detect_v1.4_s/model.onnx"
DET_THRESHOLD = "face_detect_v1.4_s/threshold.json"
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
        self._ref_feat = None
        self._ref_emb = None
        self._ref_n = 0

    def _load(self) -> bool:
        if ort is None:
            return False
        feat_path = self.models_dir / "ccip" / CCIP_FEAT
        met_path = self.models_dir / "ccip" / CCIP_METRICS
        det_path = self.models_dir / "anime_face_detection" / DET_MODEL
        if not feat_path.exists() or not met_path.exists() or not det_path.exists():
            return False
        self._feat_sess = ort.InferenceSession(str(feat_path), providers=["CPUExecutionProvider"])
        self._met_sess = ort.InferenceSession(str(met_path), providers=["CPUExecutionProvider"])
        self._det_sess = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
        thr_path = self.models_dir / "anime_face_detection" / DET_THRESHOLD
        self._det_thr = 0.307
        if thr_path.exists():
            try:
                self._det_thr = float(json.loads(thr_path.read_text(encoding="utf-8")).get("threshold", 0.307))
            except Exception:
                pass
        return True

    def _try_ace(self) -> bool:
        """Load ACE (DINOv3 LoRA) if transformers supports dinov3_vit; otherwise skip."""
        if self._ace_model is not None:
            return True
        ace_dir = self.models_dir / ACE_DIR
        if not ace_dir.exists():
            return False
        try:
            from transformers import AutoModel
            import torch
            m = AutoModel.from_pretrained(str(ace_dir), trust_remote_code=True, local_files_only=True)
            self._ace_model = m
            self._ace_cfg = m.config
            self._torch = torch
            return True
        except Exception:
            return False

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
            self._ref_emb = self._ace_emb(imgs)
        return self._ref_n

    def _ace_emb(self, imgs: List[Image.Image]) -> np.ndarray:
        cfg = self._ace_cfg
        torch = self._torch
        mean = torch.tensor(cfg.normalize_mean).view(3, 1, 1)
        std = torch.tensor(cfg.normalize_std).view(3, 1, 1)
        tensors = []
        for im in imgs:
            w, h = im.size
            scale = cfg.img_size / max(w, h)
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            resample = Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BILINEAR
            im2 = im.resize((nw, nh), resample=resample)
            canvas = Image.new("RGB", (cfg.img_size, cfg.img_size), (cfg.letterbox_fill,) * 3)
            canvas.paste(im2, ((cfg.img_size - nw) // 2, (cfg.img_size - nh) // 2))
            arr = np.asarray(canvas, dtype=np.float32) / 255.0
            tensors.append((torch.from_numpy(arr.transpose(2, 0, 1)) - mean) / std)
        batch = torch.stack(tensors)
        if torch.cuda.is_available():
            batch = batch.to("cuda")
            self._ace_model.to("cuda")
        with torch.no_grad():
            embs = self._ace_model(batch)
        embs = embs.detach().float().cpu().numpy()
        return embs / np.linalg.norm(embs, axis=1, keepdims=True)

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
        if self._ref_emb is not None:
            emb = self._ace_emb(crops)
            sim = emb @ self._ref_emb.T
            cos = float(np.max(np.median(sim, axis=1)))
            out["identity_ace_cos"] = cos
        return out

    def score_images(self, paths: List[str]) -> List[Dict[str, Any]]:
        return [self.score_image(p) for p in paths]