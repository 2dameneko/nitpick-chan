#!/usr/bin/env python3
"""
Install dependencies for nitpick-chan using uv (preferred) or pip fallback.

- Embeds/downloads a managed Python (default 3.12.9) if uv is available.
- Creates a project venv (default: venv, self-contained with embedded Python).
- Installs CUDA torch/torchvision wheels from PyTorch cu130 index when CUDA is
  requested, otherwise CPU wheels from PyPI.
- Installs pinned requirements (transformers 4.53.3, imscore 0.0.11, etc.).
- Works on Windows/Linux/macOS and does not depend on system Python version.

Usage:
    python install_deps.py
    python install_deps.py --python 3.12.9 --venv venv --cuda cu130
    python install_deps.py --cpu --no-python-install
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
PY_TARGET_DEFAULT = "3.12.9"
CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH_VERSION = "2.14.1"
TORCHVISION_VERSION = "0.29.1"


def _run(cmd: List[str], check: bool = True) -> int:
    print("+ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode


def _find_uv() -> Optional[str]:
    uv = shutil.which("uv")
    if uv:
        return uv
    local = Path.home() / ".local" / "bin" / "uv.exe"
    if local.exists():
        return str(local)
    local2 = Path.home() / ".local" / "bin" / "uv"
    if local2.exists():
        return str(local2)
    return None


def _find_python(venv_dir: Path) -> Optional[Path]:
    if os.name == "nt":
        candidates = [venv_dir / "Scripts" / "python.exe"]
    else:
        candidates = [venv_dir / "bin" / "python"]
    for c in candidates:
        if c.exists():
            return c
    return None


def _install_embedded_python(uv: str, version: str, install_dir: Path) -> Path:
    """Install a uv-managed Python into python_embeded and return its interpreter."""
    install_dir.mkdir(parents=True, exist_ok=True)
    # If already installed, reuse it.
    exact = sorted(install_dir.glob(f"cpython-{version}*-windows-x86_64-none/python.exe"))
    if exact:
        return exact[0]
    existing = sorted(install_dir.glob("cpython-*/python.exe"))
    if existing:
        return existing[0]
    _run([uv, "python", "install", version, "--install-dir", str(install_dir)])
    for candidate in sorted(install_dir.glob("cpython-*/python.exe")):
        return candidate
    raise RuntimeError(f"Could not locate embedded python after install in {install_dir}")


def _create_venv(uv: Optional[str], python_exe: Optional[Path], venv_dir: Path) -> None:
    if venv_dir.exists():
        # Verify interpreter version; recreate if incompatible.
        py = _find_python(venv_dir)
        if py is not None:
            rc = subprocess.run([str(py), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"], capture_output=True, text=True)
            print(f"Reusing existing venv: {venv_dir} ({rc.stdout.strip()})")
            if rc.returncode == 0 and rc.stdout.strip().startswith("3 12"):
                return
            print(f"[Warn] Existing venv interpreter is not 3.12; recreating.")
        else:
            print(f"[Warn] Existing venv has no interpreter; recreating.")
        shutil.rmtree(venv_dir, ignore_errors=True)
    if uv:
        cmd = [uv, "venv", "--python", str(python_exe) if python_exe else PY_TARGET_DEFAULT, str(venv_dir)]
        _run(cmd)
    else:
        base = str(python_exe) if python_exe else sys.executable
        _run([base, "-m", "venv", str(venv_dir)])


def _pip_install(uv: Optional[str], venv_py: Path, args: List[str]) -> None:
    if uv:
        cmd = [uv, "pip", "install", "--python", str(venv_py)] + args
    else:
        cmd = [str(venv_py), "-m", "pip", "install"] + args
    _run(cmd)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install nitpick-chan dependencies")
    parser.add_argument("--python", default=PY_TARGET_DEFAULT, help="Managed Python version to install/use")
    parser.add_argument("--venv", type=Path, default=ROOT / "venv", help="Virtual environment directory")
    parser.add_argument("--cuda", default="cu130", help="PyTorch CUDA index tag (cu130) or 'cpu'")
    parser.add_argument("--cpu", action="store_true", help="Install CPU torch wheels instead of CUDA")
    parser.add_argument("--no-python-install", action="store_true", help="Do not download/install embedded Python")
    parser.add_argument("--requirements", type=Path, default=ROOT / "requirements.txt")
    parser.add_argument("--skip-identity-deps", action="store_true",
                        help="Do not install models/dinov3_deps (transformers 5.x shadow env for ACE)")
    parser.add_argument("--skip-torch", action="store_true", help="Skip torch/torchvision installation")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    uv = _find_uv()
    print(f"uv: {uv or 'not found (falling back to pip)'}")

    embedded_dir = ROOT / "python_embeded"
    python_exe: Optional[Path] = None
    if uv and not args.no_python_install:
        try:
            python_exe = _install_embedded_python(uv, args.python, embedded_dir)
            print(f"Embedded Python: {python_exe}")
        except Exception as exc:
            print(f"[Warn] Could not install embedded Python: {exc}", file=sys.stderr)

    venv_dir = args.venv.resolve()
    _create_venv(uv, python_exe, venv_dir)
    venv_py = _find_python(venv_dir)
    if venv_py is None:
        print(f"Error: no python interpreter found in {venv_dir}", file=sys.stderr)
        return 1
    print(f"Venv interpreter: {venv_py}")

    if not args.skip_torch:
        if args.cpu:
            _pip_install(uv, venv_py, [f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}"])
        else:
            _pip_install(uv, venv_py, [
                "--index-url", CUDA_INDEX,
                f"torch=={TORCH_VERSION}+{args.cuda}",
                f"torchvision=={TORCHVISION_VERSION}+{args.cuda}",
            ])

    if args.requirements.exists():
        _pip_install(uv, venv_py, ["-r", str(args.requirements)])
    else:
        print(f"[Warn] requirements file not found: {args.requirements}", file=sys.stderr)

    # ACE (identity) shadow env: Anime-Character-Embedder needs transformers 5.x (dinov3_vit);
    # main venv stays on 4.53 for imscore. Installed isolated under models/dinov3_deps and
    # shadowed via PYTHONPATH in the ACE subprocess (nitpick_chan/identity.py).
    if not args.skip_identity_deps:
        shadow = ROOT / "models" / "dinov3_deps"
        if any(shadow.glob("transformers-5*.dist-info")):
            print("models/dinov3_deps already installed, skipping.")
        else:
            shadow.mkdir(parents=True, exist_ok=True)
            _pip_install(uv, venv_py, [
                "--target", str(shadow), "--upgrade",
                "transformers==5.27.1", "numpy==2.5.5",
            ])

    # Ensure torch/torchvision are present if skipped (e.g. venv already has them).
    if args.skip_torch:
        rc = subprocess.run([str(venv_py), "-c", "import torch, torchvision"], capture_output=True)
        if rc.returncode != 0:
            print("[Warn] torch/torchvision missing; installing CPU wheels as fallback.", file=sys.stderr)
            _pip_install(uv, venv_py, [f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}"])

    # Verify key imports.
    check = _run([str(venv_py), "-c",
                  "import torch, torchvision, transformers, imscore, bitsandbytes, cv2, pandas, sklearn, matplotlib, seaborn, jenkspy, pytorch_optimizer, pytest; "
                  "print('torch', torch.__version__, 'tv', torchvision.__version__, 'transformers', transformers.__version__, 'imscore', imscore.__version__)"],
                 check=False)
    if check != 0:
        print("[Warn] Import verification failed; see output above.", file=sys.stderr)
        return check
    print("Installation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
