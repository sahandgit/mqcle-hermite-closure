@echo off
rem Packs 13_PIPELINE_RESULTS\g13dw (results, summary, figures, logs, unit files) into a verified zip for upload (G13-DW).
rem   package_g13dw.cmd                                   production results
rem   package_g13dw.cmd --config configs\g13dw_smoke.yaml  smoke results;   --no-units  leaves out the unit .npz files
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_g13dw] no Python environment yet: run run_g13dw.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13dw_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_g13dw] finished with exit code %RC%: 0 = archive written and verified, 1 = error, 4 = no results directory
exit /b %RC%
