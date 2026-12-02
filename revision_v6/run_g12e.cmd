@echo off
rem G12-E workflow (Windows CMD): PF-CCT production, integrator stability, decision analysis (S20261119-03).
rem Registration 02_ALGORITHMS\G12E_REGISTRATION.md; instructions README_G12E_WINDOWS.md.
rem   run_g12e.cmd --config configs\g12e_smoke.yaml   smoke test first (about 5 min, non-inferential, separate directory)
rem   run_g12e.cmd                                    production: stages 0,1,S,E,A; resumes automatically; no time limit
rem   run_g12e.cmd --dry-run                          registry check + plan + estimated CPU hours; runs nothing
rem   run_g12e.cmd --stages 0,1,S,A                   stability stage first (about 3 h on 4 cores) + interim analysis
rem   options: --workers N   --max-ram-gb X   --reserve-ram-gb X   --normal-priority
rem Stop: Ctrl+C (completed units are kept; rerun to resume) or create the file 13_PIPELINE_RESULTS\g12e\STOP
rem (running units finish, no new ones start; delete STOP before resuming).
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv_reviewers"
rem one numerical thread per worker process: no CPU oversubscription
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "PYTHONPATH=%~dp008_CODE"
set "PYTHONDONTWRITEBYTECODE=1"
if exist "%VENV%\Scripts\python.exe" goto run
echo [run_g12e] creating virtual environment %VENV%
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g12e] Python 3.10 or newer is required & exit /b 10)
py -3 -m venv "%VENV%" || (echo [run_g12e] venv creation failed & exit /b 10)
goto deps
:nopy
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g12e] Python 3.10 or newer is required on PATH & exit /b 10)
python -m venv "%VENV%" || (echo [run_g12e] venv creation failed & exit /b 10)
:deps
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.lock || (echo [run_g12e] dependency installation failed & exit /b 11)
:run
"%VENV%\Scripts\python.exe" -c "import sys, numpy, scipy, sympy, matplotlib, yaml, h5py; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" || (echo [run_g12e] dependencies missing or Python older than 3.10: delete .venv_reviewers and rerun & exit /b 11)
"%VENV%\Scripts\python.exe" -m reviewer_pipeline.g12e_cli run %*
set "RC=%ERRORLEVEL%"
echo [run_g12e] finished with exit code %RC%
echo   0 = analysis written, all units complete, infrastructure PASS (the scientific outcome is in SUMMARY_G12E.md); 2 = infrastructure or self-test FAILED;
echo   3 = incomplete - rerun the same command to resume; 4 = validation failure; 130 = interrupted - rerun to resume; 1 = error; 10/11 = Python environment problem
exit /b %RC%
