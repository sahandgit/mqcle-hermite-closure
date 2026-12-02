@echo off
rem Packs 13_PIPELINE_RESULTS\G13_2DCI_A5 (summary, tables, unit outputs and records, logs; no checkpoints) with the A5 registration, code
rem manifest and config into results_g13x.zip and prints its sha256 (S20261124-03).
rem   package_g13x.cmd                                        production results
rem   package_g13x.cmd --config configs\g13x_v1_vmtest.yaml   VM-test results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_g13x] no Python environment yet: run run_g13x.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13x_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_g13x] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
