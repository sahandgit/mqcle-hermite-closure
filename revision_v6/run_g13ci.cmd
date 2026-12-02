@echo off
rem G13-2D-CI v1 workflow (Windows CMD): two-dimensional anharmonic double-well conical intersection, all five methods (S20261122-04).
rem Registration 02_ALGORITHMS\G13CI_REGISTRATION.md; instructions README_G13CI_WINDOWS.md.  Replaces the superseded G13-DW (do not run run_g13dw.cmd).
rem   run_g13ci.cmd --config configs\g13ci_v1_smoke.yaml   smoke test first (minutes, non-inferential, separate directory)
rem   run_g13ci.cmd                                        production: stages 0,1,U,A; units one at a time; resumes automatically
rem   run_g13ci.cmd --dry-run                              plan with estimated hours and peak memory; runs nothing
rem Memory: before every unit the available RAM must exceed its estimated peak + 2 GB (8 GB cap); otherwise the run waits, then stops (exit 3).
rem Stop: Ctrl+C, or create 13_PIPELINE_RESULTS\G13_2DCI_v1\STOP (the running unit finishes).  Rerun the same command to resume: finished
rem units are never repeated and long units continue from their last verified checkpoint.
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if exist "%VENV%\Scripts\python.exe" goto run
echo [run_g13ci] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13ci] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_g13ci] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13ci] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_g13ci] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_g13ci] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, sympy, matplotlib, yaml; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13ci] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check psutil || echo [run_g13ci] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13ci_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_g13ci] finished with exit code %RC%
echo   0 = analysis written (the scientific outcome is in SUMMARY_G13CI.md); 2 = infrastructure or self-test FAILED;
echo   3 = incomplete (memory gate, STOP file or a failed unit: see the log) - rerun the same command to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
