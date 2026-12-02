@echo off
rem G12-C diagnostic W1 (S20261116-04), native Windows CMD.  Time-resolved CCT coherence at P0=30, t=1300..2000, 2,400 paired samples.
rem Resumable: rerun to continue.  Expected cost about 3 CPU-hours on one core; split with --first/--last in two windows.
rem Usage: run_g12c_diag.cmd [--first 0 --last 19]   then   run_g12c_diag.cmd report
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "PYTHONPATH=%~dp008_CODE"
if not exist "%VENV%\Scripts\python.exe" (echo [g12c_diag] run run_reviewers.cmd once first to create .venv_reviewers & exit /b 10)
if /i "%~1"=="report" goto report
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g12c_diag run %*
set "RC=%ERRORLEVEL%"
echo [g12c_diag] finished with exit code %RC%; then run: run_g12c_diag.cmd report
exit /b %RC%
:report
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g12c_diag report
exit /b %ERRORLEVEL%
