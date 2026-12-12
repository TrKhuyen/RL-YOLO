@echo off
rem Chay he thong demo RL-YOLO o cong 8010, TU CAP NHAT khi sua code:
rem   - sua file .py (api, services, db, ai, config)  -> server tu khoi dong lai
rem   - sua file trong frontend\src                     -> giao dien tu build lai (cho vai giay, roi F5)
rem Bam dup file nay. Tat: dong 2 cua so "RL-YOLO API (8010)" va "RL-YOLO build giao dien".
cd /d "%~dp0"

rem Tat server RL-YOLO cu dang chiem cong 8010 (neu co), de chay ban code moi nhat.
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8010 -State Listen -EA SilentlyContinue | ForEach-Object { Get-CimInstance Win32_Process -Filter ('ProcessId=' + $_.OwningProcess) } | Where-Object { $_.CommandLine -like '*api.main:app*' } | ForEach-Object { Write-Host ('Tat server cu PID ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force }"

if not exist frontend\node_modules (
  echo Lan dau: dang cai thu vien giao dien...
  pushd frontend
  call npm install
  popd
)
if not exist frontend\dist\index.html (
  echo Chua co frontend\dist. Dang build giao dien...
  pushd frontend
  call npm run build
  popd
)

rem cmd /k: neu loi thi cua so van mo de doc loi
start "RL-YOLO build giao dien" cmd /k "cd frontend && npx vite build --watch"
start "RL-YOLO API (8010)" cmd /k .venv\Scripts\python.exe -m uvicorn api.main:app --port 8010 --reload --reload-dir api --reload-dir services --reload-dir db --reload-dir ai
timeout /t 6 /nobreak >nul
start "" http://localhost:8010/
