@echo off
rem REV3 (Windows CMD): P0 = 10 PBME time step at production size, PBME time-step checks at P30-P100, reference error bounds per momentum,
rem tangent-map sensitivity analysis on G13-2D-CI.  Registration 02_ALGORITHMS\REV3_REGISTRATION.md; instructions README_REV3_WINDOWS.md
rem (S20261201-01).
rem   stage 0  verifies the registration, the REV3/G13/REV1 code, the submitted code and scripts 11/11c/20, the archived inputs, the
rem            27_TULLY_DAC_ALL_METHODS files and the 68 G13 units (about 1 min)
rem   stage 1  eight REV3 self-tests (the driver against the unchanged scripts 11, 11c and 20, the tangent map, the archived records) (about 1-2 min)
rem   stage U  four slots: 18 P10 projected-PBME chunks, 12 P10 focused-PBME slices, 4 time-step checks, the reference records and the
rem            6 sensitivity units (about 15-20 h in total; longest units first)
rem   stage A  analysis: 13_PIPELINE_RESULTS\REV3\SUMMARY_REV3.md, results_rev3.json, tables, series and fig_sens_rev3.png
rem   run_rev3.cmd             production; resumes automatically (finished units are never repeated)
rem   run_rev3.cmd --dry-run   prints the plan and the available RAM only
rem Stop: Ctrl+C at any time, or create 13_PIPELINE_RESULTS\REV3\STOP (running units finish first).  Rerun to resume.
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
echo [run_rev3] no Python environment .venv_reviewers: run run_rev2.cmd once (it creates it), or restore the folder
exit /b 10
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml, matplotlib; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev3] dependencies missing or Python older than 3.10 & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || echo [run_rev3] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev3_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_rev3] finished with exit code %RC%
echo   0 = done (13_PIPELINE_RESULTS\REV3\SUMMARY_REV3.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped (STOP file, not enough free RAM, or a unit failed - see logs) - rerun to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
