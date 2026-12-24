@echo off
cd /d "%~dp0"
set CUDA_VISIBLE_DEVICES=0
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" nitpick-chan.py %1 --output "%~dp0%~n1_aes2_scored" --tiers 10 --batch-size 32 --preset aesthetic
if errorlevel 1 (
    echo Scoring failed.
    pause
    exit /b 1
)
