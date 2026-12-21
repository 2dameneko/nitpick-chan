@echo off
cd /d "%~dp0"
Title install nitpick-chan dependencies
if exist "python_embeded\cpython-3.12.9-windows-x86_64-none\python.exe" (
    "python_embeded\cpython-3.12.9-windows-x86_64-none\python.exe" install_deps.py %*
) else (
    python install_deps.py %*
)
if errorlevel 1 (
    echo Install failed.
    pause
    exit /b 1
)
pause
