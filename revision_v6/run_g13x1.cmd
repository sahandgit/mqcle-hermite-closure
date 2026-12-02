@echo off
rem G13-2D-CI Amendment A5.1 (Windows CMD): the registered time set and a finer QCLE reference.  Registration
rem 02_ALGORITHMS\G13CI_AMENDMENT_A5_1.md; instructions README_G13X1_WINDOWS.md (S20261128-01).
rem   stage 0  verifies the registration, the A5.1/A5/G13/REV1 code, the submitted code, the 68 G13 units, the A5 units and results, the A6 table
rem   stage 1  the seven A5 self-tests (solver acceptance included) and seven A5.1 self-tests (about 5 min)
rem   stage U  QX_y24 96x24x64x24 dt 1 (~45 min), gate Y, then QX_448 448x24x336x24 dt 1 (~18-24 h, peak ~5.6 GB; ~7.8 GB free RAM needed)
rem   stage A  analysis: 13_PIPELINE_RESULTS\G13_2DCI_A5_1\SUMMARY_G13X1.md, results_g13x1.json and the tables (about 1 min)
rem   run_g13x1.cmd                                       production; resumes automatically (finished units are never repeated, QX_448
rem                                                       restarts from its last verified checkpoint, at most 20 min lost)
rem   run_g13x1.cmd --dry-run                             prints the plan and the available RAM only
rem Stop: Ctrl+C at any time, or create 13_PIPELINE_RESULTS\G13_2DCI_A5_1\STOP (the running unit finishes first).  Rerun to resume.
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
echo [run_g13x1] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x1] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_g13x1] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x1] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_g13x1] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_g13x1] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x1] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check psutil || echo [run_g13x1] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13x1_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_g13x1] finished with exit code %RC%
echo   0 = done (13_PIPELINE_RESULTS\G13_2DCI_A5_1\SUMMARY_G13X1.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped (STOP file, not enough free RAM, or a unit failed - see logs) - rerun to resume;
echo   4 = gate Y stopped the run before QX_448 (see gate_Y.json; the analysis-only corrections are written); 1 = error; 10/11 = Python environment problem
exit /b %RC%
