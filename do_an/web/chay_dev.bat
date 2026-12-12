@echo off
rem Che do phat trien: API tu nap lai khi sua code (cong 8010) + Vite hot reload (cong 5173).
cd /d "%~dp0"

rem Tat server RL-YOLO cu dang chiem cong 8010 (neu co).
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8010 -State Listen -EA SilentlyContinue | ForEach-Object { Get-CimInstance Win32_Process -Filter ('ProcessId=' + $_.OwningProcess) } | Where-Object { $_.CommandLine -like '*api.main:app*' } | ForEach-Object { Write-Host ('Tat server cu PID ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force }"

start "RL-YOLO API (8010)" cmd /k .venv\Scripts\python.exe -m uvicorn api.main:app --port 8010 --reload
start "RL-YOLO Vite (5173)" cmd /k "cd frontend && npm run dev"
timeout /t 6 /nobreak >nul
start "" http://localhost:5173/
