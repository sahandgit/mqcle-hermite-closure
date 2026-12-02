@echo off
rem Packs 13_PIPELINE_RESULTS\G13_2DCI_A5_1 (summary, tables, unit outputs and records, logs; no checkpoints) with the A5.1 registration, code
rem manifest and config into results_g13x1.zip and prints its sha256 (S20261128-01).
rem   package_g13x1.cmd                                         production results
rem   package_g13x1.cmd --config configs\g13x1_v1_vmtest.yaml   VM-test results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_g13x1] no Python environment yet: run run_g13x1.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13x1_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_g13x1] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
