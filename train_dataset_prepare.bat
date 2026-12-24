@echo off
cd /d "%~dp0"
set CUDA_VISIBLE_DEVICES=0
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" generate_pairs.py %1 --max-pairs-per-subject 4000 --val-ratio 0.1 --split-by subject
if errorlevel 1 (
    echo Dataset generation failed.
    pause
    exit /b 1
)
