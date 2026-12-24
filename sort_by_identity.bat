@echo off
cd /d "%~dp0"
set "CUDA_VISIBLE_DEVICES=0"
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" sort_identity.py %1 --output "%~dp0%~n1_identity_sorted" --tiers 10 --reference "%~dp0datasets\my_dataset\identity_reference.json" --models-dir "%~dp0models" --ccip-threshold 0.16 --ace-threshold 0.45 --clustering jenks
if errorlevel 1 (
    echo Sorting failed.
    pause
    exit /b 1
)