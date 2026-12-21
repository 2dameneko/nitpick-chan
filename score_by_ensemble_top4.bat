@echo off
cd /d "%~dp0"
set CUDA_VISIBLE_DEVICES=0
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" nitpick-chan.py %1 --output "%~dp0%~n1_ensemble_scored" --tiers 10 --batch-size 32 --preset ensemble_top4 --custom-model-path "%~dp0models\neko_pickscore_muon_v2d\best_model" --calibration-file "%~dp0ensemble_top4_calibration.json" --dtype bfloat16
if errorlevel 1 (
    echo Scoring failed.
    pause
    exit /b 1
)
