@echo off
rem Builds and verifies 13_PIPELINE_RESULTS\packages\G12D_results_<platform>_<UTC>.zip: configs, code and hashes, registration,
rem results, per-batch units, uncertainties, figures, logs and gate summaries; then re-runs the analyses from the archive
rem alone and checks that they are identical.  Usage: package_results.cmd [--config configs\smoke_windows.yaml] [--no-units]
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_results] no Python environment yet: run run_reviewers.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline package --config configs\reviewer_suite.yaml --reanalyze %*
set "RC=%ERRORLEVEL%"
echo [package_results] finished with exit code %RC%: 0 = archive written and verified, 4 = verification failed, 1 = error
exit /b %RC%
