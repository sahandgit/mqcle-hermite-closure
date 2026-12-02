@echo off
rem Packs 13_PIPELINE_RESULTS\g12f (results, summary, figures, logs, unit files) into a verified zip for upload (G12-F).
rem   package_g12f.cmd                                   production results
rem   package_g12f.cmd --config configs\g12f_smoke.yaml  smoke results;   --no-units  leaves out the unit .npz files
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_g12f] no Python environment yet: run run_g12f.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g12f_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_g12f] finished with exit code %RC%: 0 = archive written and verified, 1 = error, 4 = no results directory
exit /b %RC%
