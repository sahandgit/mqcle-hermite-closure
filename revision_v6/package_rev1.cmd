@echo off
rem Packs 13_PIPELINE_RESULTS\REV1 (summary, tables, task records, logs) with the REV1 registration, code manifest and config into a zip and
rem prints its sha256 (S20261124-02).
rem   package_rev1.cmd                                        production results
rem   package_rev1.cmd --config configs\rev1_vmtest.yaml      VM-test results
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [package_rev1] no Python environment yet: run run_rev1.cmd first & exit /b 10)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev1_cli package %*
set "RC=%ERRORLEVEL%"
echo [package_rev1] finished with exit code %RC%: 0 = archive written, 1 = error
exit /b %RC%
