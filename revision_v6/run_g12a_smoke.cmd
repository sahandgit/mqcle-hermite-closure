@echo off
rem G12-A smoke test (S20261116-03), native Windows CMD. Usage: run_g12a_smoke.cmd
rem Uses the same virtual environment as run_reviewers.cmd (run that once first, or this script creates it).
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "NUMEXPR_NUM_THREADS=2"
set "PYTHONPATH=%~dp008_CODE"
if exist "%VENV%\Scripts\python.exe" goto run
where py >nul 2>nul
if errorlevel 1 (python -m venv "%VENV%" || (echo [g12a_smoke] venv creation failed & exit /b 10)) else (py -3 -m venv "%VENV%" || (echo [g12a_smoke] venv creation failed & exit /b 10))
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [g12a_smoke] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g12a_smoke %*
set "RC=%ERRORLEVEL%"
echo [g12a_smoke] finished with exit code %RC% (0 = PASS, 1 = FAIL). Result: 13_PIPELINE_RESULTS\g12a\smoke_win32.json
exit /b %RC%
