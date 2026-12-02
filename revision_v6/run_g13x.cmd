@echo off
rem G13-2D-CI Amendment A5 (Windows CMD): extended QCLE reference and dense PF-PBME.  Registration 02_ALGORITHMS\G13CI_AMENDMENT_A5.md;
rem instructions README_G13X_WINDOWS.md (S20261124-03).
rem   stage 0  verifies the registration, the A5/G13/REV1 code, the submitted code and the 68 G13 units (about 1 min)
rem   stage 1  seven self-tests, among them the solver acceptance against Strang4D and against the unit QS_base (about 3 min)
rem   stage U  units in the registered order (estimates for this PC, about 39 h in total):
rem              QX_y32 96x32x64x32 dt 1 (~1 h) - PFD_b00..b09 dense PF-PBME (~15 min) - QX_256 256x32x192x32 dt 1 (~8 h, 3.4 GB)
rem              - QX_320 320x32x240x32 dt 1 (~13 h, 5.1 GB) - QX_256h 256x32x192x32 dt 0.5 (~16 h, 3.4 GB)
rem   stage A  analysis: 13_PIPELINE_RESULTS\G13_2DCI_A5\SUMMARY_G13X.md, results_g13x.json and the tables (seconds)
rem   run_g13x.cmd                                        production; resumes automatically (finished units are never repeated, grid
rem                                                       units restart from their last verified checkpoint, at most 20 min lost)
rem   run_g13x.cmd --dry-run                              prints the plan and the available RAM only
rem Stop: Ctrl+C at any time, or create 13_PIPELINE_RESULTS\G13_2DCI_A5\STOP (the running unit finishes first).  Rerun to resume.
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
echo [run_g13x] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_g13x] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_g13x] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_g13x] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g13x] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check psutil || echo [run_g13x] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g13x_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_g13x] finished with exit code %RC%
echo   0 = done (13_PIPELINE_RESULTS\G13_2DCI_A5\SUMMARY_G13X.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped (STOP file, not enough free RAM, or a unit failed - see logs) - rerun to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
