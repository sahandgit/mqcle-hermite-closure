@echo off
rem Packs 13_PIPELINE_RESULTS\REV2 (summary, tables, unit outputs and records, logs; no checkpoints) with the REV2 registration, code
rem manifest and config into results_rev2.zip and prints its sha256 (S20261130-01).
rem   package_rev2.cmd                                    production results
rem   package_rev2.cmd --config configs\rev2_vmtest.yaml  VM-test results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_rev2] no Python environment yet: run run_rev2.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev2_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_rev2] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
