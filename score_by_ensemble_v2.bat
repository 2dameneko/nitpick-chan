@echo off
cd /d "%~dp0"
set CUDA_VISIBLE_DEVICES=0
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" nitpick-chan.py %1 --output "%~dp0%~n1_ensemble_scored" --tiers 10 --batch-size 32 --preset ensemble_v2 --calibration-file "%~dp0ensemble_v2_calibration.json" --dtype bfloat16
if errorlevel 1 (
    echo Scoring failed.
    pause
    exit /b 1
)