"""
Realtime training logs: JSONL step/validation log, TensorBoard scalars,
and tee of stdout/stderr into a per-run train.log.
"""

import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class _TeeStream:
    def __init__(self, original, file):
        self._original = original
        self._file = file

    def write(self, data):
        try:
            self._original.write(data)
        except Exception:
            pass
        try:
            self._file.write(data)
            self._file.flush()
        except Exception:
            pass
        return len(data)

    def flush(self):
        try:
            self._original.flush()
        except Exception:
            pass
        try:
            self._file.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._original, name)


@contextmanager
def tee_output(log_path: Path):
    """Mirror stdout/stderr into an immediately flushed log file."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a", encoding="utf-8", buffering=1)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(old_out, f)
    sys.stderr = _TeeStream(old_err, f)
    try:
        yield
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
        try:
            f.close()
        except Exception:
            pass


class TrainingLogger:
    """Realtime metrics writer: JSONL (flushed per record) + optional TensorBoard."""

    def __init__(self, output_dir: Path, tensorboard: bool = True, flush_secs: float = 1.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "train_log.jsonl"
        self._f = open(self.jsonl_path, "a", encoding="utf-8", buffering=1)
        self.tb = None
        self.tb_dir: Optional[Path] = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_dir = self.output_dir / "tb_logs"
                self.tb_dir.mkdir(parents=True, exist_ok=True)
                self.tb = SummaryWriter(log_dir=str(self.tb_dir), flush_secs=flush_secs)
            except Exception as exc:
                print(f"[Warn] TensorBoard logging unavailable: {exc}", file=sys.stderr, flush=True)
                self.tb = None

    def _append(self, record: Dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("time", datetime.now().isoformat(timespec="seconds"))
        record.setdefault("timestamp", time.time())
        try:
            self._f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._f.flush()
        except Exception:
            pass

    def log_step(
        self,
        epoch: int,
        step: int,
        train_loss: float,
        lr_muon: float,
        lr_adam: float,
        grad_norm: Optional[float] = None,
        elapsed: Optional[float] = None,
        images_per_sec: Optional[float] = None,
        gpu_mem_gb: Optional[float] = None,
        micro_batch: Optional[int] = None,
    ) -> None:
        rec = {
            "event": "step",
            "epoch": int(epoch),
            "step": int(step),
            "train_loss": float(train_loss),
            "lr_muon": float(lr_muon),
            "lr_adam": float(lr_adam),
        }
        if grad_norm is not None:
            rec["grad_norm"] = float(grad_norm)
        if elapsed is not None:
            rec["elapsed_s"] = float(elapsed)
        if images_per_sec is not None:
            rec["images_per_sec"] = float(images_per_sec)
        if gpu_mem_gb is not None:
            rec["gpu_mem_gb"] = round(float(gpu_mem_gb), 3)
        if micro_batch is not None:
            rec["micro_batch"] = int(micro_batch)
        self._append(rec)
        if self.tb is not None:
            try:
                self.tb.add_scalar("train/loss", rec["train_loss"], int(step))
                self.tb.add_scalar("train/lr_muon", rec["lr_muon"], int(step))
                self.tb.add_scalar("train/lr_adam", rec["lr_adam"], int(step))
                if grad_norm is not None:
                    self.tb.add_scalar("train/grad_norm", float(grad_norm), int(step))
                if images_per_sec is not None:
                    self.tb.add_scalar("train/images_per_sec", float(images_per_sec), int(step))
                if gpu_mem_gb is not None:
                    self.tb.add_scalar("train/gpu_mem_gb", float(gpu_mem_gb), int(step))
                self.tb.flush()
            except Exception:
                pass

    def log_validation(
        self,
        epoch: int,
        step: Optional[int],
        val_loss: float,
        val_acc: float,
        best_score: Optional[float] = None,
        is_best: Optional[bool] = None,
        pairs: Optional[int] = None,
        elapsed: Optional[float] = None,
    ) -> None:
        rec = {
            "event": "val",
            "epoch": int(epoch),
            "step": int(step) if step is not None else None,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
        }
        if best_score is not None:
            rec["best_score"] = float(best_score)
        if is_best is not None:
            rec["is_best"] = bool(is_best)
        if pairs is not None:
            rec["pairs"] = int(pairs)
        if elapsed is not None:
            rec["elapsed_s"] = float(elapsed)
        self._append(rec)
        if self.tb is not None:
            try:
                x = int(step) if step is not None else int(epoch)
                self.tb.add_scalar("val/loss", float(val_loss), x)
                self.tb.add_scalar("val/acc", float(val_acc), x)
                if best_score is not None:
                    self.tb.add_scalar("val/best_score", float(best_score), x)
                if is_best is not None:
                    self.tb.add_scalar("val/is_best", 1.0 if is_best else 0.0, x)
                self.tb.flush()
            except Exception:
                pass

    def log_snapshot(self, epoch: int, micro_step: int, opt_step: int, path: str) -> None:
        rec = {
            "event": "snapshot",
            "epoch": int(epoch),
            "micro_step": int(micro_step),
            "step": int(opt_step),
            "path": str(path),
        }
        self._append(rec)

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float, val_acc: float, seconds: float) -> None:
        rec = {
            "event": "epoch",
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "seconds": float(seconds),
        }
        self._append(rec)
        if self.tb is not None:
            try:
                self.tb.add_scalar("epoch/train_loss", float(train_loss), int(epoch))
                self.tb.add_scalar("epoch/val_loss", float(val_loss), int(epoch))
                self.tb.add_scalar("epoch/val_acc", float(val_acc), int(epoch))
                self.tb.add_scalar("epoch/seconds", float(seconds), int(epoch))
                self.tb.flush()
            except Exception:
                pass

    def close(self) -> None:
        if self.tb is not None:
            try:
                self.tb.flush()
                self.tb.close()
            except Exception:
                pass
            self.tb = None
        try:
            self._f.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
