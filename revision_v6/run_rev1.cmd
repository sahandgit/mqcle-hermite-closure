@echo off
rem REV1 revision inputs (Windows CMD), registration 02_ALGORITHMS\REV1_REGISTRATION.md; instructions README_REV1_WINDOWS.md (S20261124-02).
rem   1 A4      G13-2D-CI PF-CCT analysis correction (analysis only, seconds; no G13 unit is rerun)
rem   2 FOC     focused PBME vs QCLE at the 24 registered Tully cells (analysis only)
rem   3 COST    cost table from the run records (analysis only)
rem   4 DT_CI, DT_P10, DT_P20   paired PBME time-step checks (dt 0.5 vs 0.25): 2-D CI ~25 min; Tully P0 = 10 and 20 with the submitted
rem             script 11c (about 1 h together)
rem   run_rev1.cmd --config configs\rev1_vmtest.yaml   optional quick test (minutes, separate directory, not evidence)
rem   run_rev1.cmd                                      production; resumes automatically (finished tasks are never repeated)
rem Stop: Ctrl+C, or create 13_PIPELINE_RESULTS\REV1\STOP (the running task finishes).  Rerun the same command to resume.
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
echo [run_rev1] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev1] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_rev1] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev1] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_rev1] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_rev1] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev1] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check psutil || echo [run_rev1] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev1_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_rev1] finished with exit code %RC%
echo   0 = all tasks done (results in 13_PIPELINE_RESULTS\REV1\SUMMARY_REV1.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped by the STOP file - rerun to resume; 1 = error (see the log in 13_PIPELINE_RESULTS\REV1\logs); 10/11 = Python environment problem
exit /b %RC%
