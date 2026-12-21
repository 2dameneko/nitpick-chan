import os
import sys
from pathlib import Path

import pytest

import install_deps as inst


def test_find_uv_or_none():
    uv = inst._find_uv()
    assert uv is None or isinstance(uv, str)


def test_find_python_missing(tmp_path):
    assert inst._find_python(tmp_path) is None


def test_find_python_existing(tmp_path):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    py = scripts / "python.exe"
    py.write_bytes(b"fake")
    assert inst._find_python(tmp_path) == py


def test_install_embedded_python_existing(tmp_path):
    # Create fake cpython dir with python.exe
    d = tmp_path / "cpython-3.12.9-windows-x86_64-none"
    d.mkdir()
    py = d / "python.exe"
    py.write_bytes(b"fake")
    result = inst._install_embedded_python("uv", "3.12.9", tmp_path)
    assert result == py


def test_install_embedded_python_missing_raises(tmp_path, monkeypatch):
    def fake_run(cmd, check=True):
        # simulate install but don't create files
        return 0

    monkeypatch.setattr(inst, "_run", fake_run)
    with pytest.raises(RuntimeError):
        inst._install_embedded_python("uv", "3.12.9", tmp_path)


def test_parse_args_defaults():
    args = inst.parse_args([])
    assert args.python == inst.PY_TARGET_DEFAULT
    assert args.cuda == "cu130"
    assert args.cpu is False
    assert args.no_python_install is False
    assert args.venv.name == "venv"


def test_parse_args_custom():
    args = inst.parse_args(["--python", "3.12.9", "--venv", "venv", "--cpu", "--skip-torch"])
    assert args.venv.name == "venv"
    assert args.cpu is True
    assert args.skip_torch is True
