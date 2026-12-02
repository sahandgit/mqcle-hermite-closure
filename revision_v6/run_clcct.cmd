@echo off
rem G13-2D-CI Amendment A6 (Windows CMD): conditional-line PF-CCT at t = 242..550.  Registration 02_ALGORITHMS\G13CI_AMENDMENT_A6.md
rem (with A6.1, A6.2); instructions README_CLCCT_WINDOWS.md (S20261124-03).  Can run while run_g13x.cmd (A5) is running.
rem   stage 0  verifies the registration, the A6/A5/G13/REV1 code, the submitted code and the G13 units (about 1 min)
rem   stage 1  seven self-tests (about 1 min)
rem   stage C  convergence units CL_conv60 and CL_conv120 in parallel (about 0.5-1 h); fixes nv (and the number of units)
rem   stage U  CL_b00.. (4 draws x 4 phases each), 2 unit processes at a time (about 6-9 h in total)
rem   stage A  13_PIPELINE_RESULTS\G13_2DCI_A6\SUMMARY_CLCCT.md, results_clcct.json, table_clcct.csv (uses the A5 reference if it exists)
rem Resumable: finished lines and units are never repeated.  Stop: Ctrl+C, or create 13_PIPELINE_RESULTS\G13_2DCI_A6\STOP.
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%VENV%\Scripts\python.exe" (echo [run_clcct] no Python environment: run run_g13x.cmd or run_rev1.cmd once first & exit /b 10)
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_clcct] dependencies missing & exit /b 11)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.clcct_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_clcct] finished with exit code %RC%
echo   0 = done (13_PIPELINE_RESULTS\G13_2DCI_A6\SUMMARY_CLCCT.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped (STOP file, memory, or a unit failed - see logs) - rerun to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
