@echo off
rem Packs 13_PIPELINE_RESULTS\G13_2DCI_v1 (summary, tables, figures, logs, unit files; never checkpoints) into a zip with its sha256 (G13-2D-CI v1).
rem   package_g13ci.cmd                                        production results
rem   package_g13ci.cmd --config configs\g13ci_v1_smoke.yaml   smoke results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_g13ci] no Python environment yet: run run_g13ci.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13ci_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_g13ci] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
