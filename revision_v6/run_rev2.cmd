@echo off
rem REV2 (Windows CMD): the final revision computations.  Registration 02_ALGORITHMS\REV2_REGISTRATION.md; instructions
rem README_REV2_WINDOWS.md (S20261130-01).
rem   stage 0  verifies the registration, the REV2/G13/A5/A5.1/REV1/G12-G code, the submitted code, the 68 G13 units, the A5 units QX_256 and
rem            QX_320, and the development outputs that the H units reproduce (about 1 min)
rem   stage 1  nine REV2 self-tests (symbolic harmonic selection included) and the seven A5 solver self-tests (about 5-10 min)
rem   stage U  two slots: heavy PQX_256 (~6 h) then PQX_320 (~14 h, peak ~5.3 GB); light units alongside (~4 h in total)
rem   stage A  analysis: 13_PIPELINE_RESULTS\REV2\SUMMARY_REV2.md, results_rev2.json and the tables (about 1 min)
rem   run_rev2.cmd             production; resumes automatically (finished units are never repeated; a QCLE grid restarts from its last
rem                            verified checkpoint, at most 20 min lost)
rem   run_rev2.cmd --dry-run   prints the plan and the available RAM only
rem Stop: Ctrl+C at any time, or create 13_PIPELINE_RESULTS\REV2\STOP (running units finish first).  Rerun to resume.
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
echo [run_rev2] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev2] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_rev2] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev2] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_rev2] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_rev2] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, yaml, sympy; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_rev2] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -c "import psutil" 2>nul || "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check psutil || echo [run_rev2] psutil unavailable: the identical GlobalMemoryStatusEx value is used
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.rev2_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_rev2] finished with exit code %RC%
echo   0 = done (13_PIPELINE_RESULTS\REV2\SUMMARY_REV2.md); 2 = verification or self-test FAILED (nothing ran);
echo   3 = stopped (STOP file, not enough free RAM, or a unit failed - see logs) - rerun to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
