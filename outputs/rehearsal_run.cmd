@echo off
rem Held-out rehearsal at 2b330f9: track, then baseline, then the report. Commands exactly as the Mac session gave.
cd /d C:\cis6280
set PY=C:\cis6280\.venv\Scripts\python.exe
set ARGS=--scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal

call :snap "before track"
echo === python assignment\planning\sweep.py run track %ARGS%   (HEAD 2b330f9, started %DATE% %TIME%)> outputs\rehearsal_track.log
"%PY%" assignment\planning\sweep.py run track %ARGS% >> outputs\rehearsal_track.log 2>&1
echo exit=%ERRORLEVEL% finished %DATE% %TIME%>> outputs\rehearsal_track.log
findstr /b /c:"exit=0 " outputs\rehearsal_track.log >nul || goto :eof

call :snap "before baseline"
echo === python assignment\planning\sweep.py run baseline %ARGS%   (HEAD 2b330f9, started %DATE% %TIME%)> outputs\rehearsal_baseline.log
"%PY%" assignment\planning\sweep.py run baseline %ARGS% >> outputs\rehearsal_baseline.log 2>&1
echo exit=%ERRORLEVEL% finished %DATE% %TIME%>> outputs\rehearsal_baseline.log
findstr /b /c:"exit=0 " outputs\rehearsal_baseline.log >nul || goto :eof

echo === python assignment\planning\sweep.py report track baseline --scenes 100 --seeds 0 2 3 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal> outputs\report_rehearsal_test100_2b330f9.txt
"%PY%" assignment\planning\sweep.py report track baseline --scenes 100 --seeds 0 2 3 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal >> outputs\report_rehearsal_test100_2b330f9.txt 2>&1
echo exit=%ERRORLEVEL%>> outputs\report_rehearsal_test100_2b330f9.txt
goto :eof

:snap
echo ===== %~1 at %DATE% %TIME% =====>> outputs\rehearsal_snapshots.log
powershell -NoProfile -Command "$os=Get-CimInstance Win32_OperatingSystem; 'CPU load {0}%%, free memory {1:N1} GB of {2:N1} GB, vmmem processes {3}' -f (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average, ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB), @(Get-Process vmmem* -ErrorAction SilentlyContinue).Count" >> outputs\rehearsal_snapshots.log
nvidia-smi >> outputs\rehearsal_snapshots.log
exit /b 0
