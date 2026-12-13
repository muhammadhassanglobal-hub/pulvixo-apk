@echo off
cd /d "%~dp0"
echo ================================================================
echo   Pulvixo (pulvixo.com) — Final Client Suite ^& EXE/APK Builder
echo ================================================================
echo 1. Browser App Chalayein (localhost:8080 - Full Camera Support)
echo 2. Python Desktop App Chalayein (pulvixo_desktop.py)
echo 3. Standalone Windows .EXE File Banayein (Pulvixo_Desktop.exe)
echo 4. FastAPI Backend Server Chalayein (Port 8000)
echo 5. Android Mobile .APK Build Karein (Capacitor + Gradle)
echo ================================================================
set /p ch="Number likh kar Enter dabayein (1, 2, 3, 4 ya 5): "

if "%ch%"=="1" (
    start "" "http://localhost:8080/pulvixo_app.html"
    python -m http.server 8080
)
if "%ch%"=="2" (
    pip install -r requirements.txt
    python pulvixo_desktop.py
    pause
)
if "%ch%"=="3" (
    pip install -r requirements.txt
    pyinstaller --noconsole --onefile --name Pulvixo_Desktop pulvixo_desktop.py
    echo.
    echo Windows EXE Ready: dist\Pulvixo_Desktop.exe
    pause
)
if "%ch%"=="4" (
    pip install -r requirements.txt
    uvicorn pulvixo_api_server:app --host 0.0.0.0 --port 8000
    pause
)
if "%ch%"=="5" (
    mkdir mobile_www 2>nul
    copy /Y pulvixo_app.html mobile_www\index.html
    call npm init -y
    call npm install @capacitor/core @capacitor/cli @capacitor/android
    call npx cap init Pulvixo com.pulvixo.biometrics --web-dir mobile_www
    call npx cap add android
    call npx cap sync android
    cd android && call gradlew.bat assembleDebug
    echo.
    echo Android APK Ready: android\app\build\outputs\apk\debug\app-debug.apk
    pause
)