@echo off
rem Packs 13_PIPELINE_RESULTS\G13_2DCI_A6 (summary, tables, units, per-line records, logs) with the A6 registration, code manifest and config
rem into results_clcct.zip and prints its sha256 (S20261124-03).   package_clcct.cmd [--config configs\clcct_v1_vmtest.yaml]
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_clcct] no Python environment & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.clcct_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_clcct] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
