@echo off
cd /d "%~dp0"
set CUDA_VISIBLE_DEVICES=0
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" train_pickscore.py ^
--train-csv "preference_pairs_train.csv" ^
--val-csv "preference_pairs_val.csv" ^
--output-dir "%~dp0models\pickscore_custom" ^
--batch-size 16 ^
--grad-accum 4 ^
--epochs 5 ^
--lr 1e-5 ^
--optimizer adam
if errorlevel 1 (
    echo Training failed.
    pause
    exit /b 1
)