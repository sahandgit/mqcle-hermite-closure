@echo off
rem Packs 13_PIPELINE_RESULTS\REV3 (summary, tables, series, figure, unit outputs and records, logs) with the REV3 registration, code
rem manifest and config into results_rev3.zip and prints its sha256 (S20261201-01).
rem   package_rev3.cmd                                    production results
rem   package_rev3.cmd --config configs\rev3_vmtest.yaml  VM-test results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_rev3] no Python environment yet & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev3_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_rev3] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
