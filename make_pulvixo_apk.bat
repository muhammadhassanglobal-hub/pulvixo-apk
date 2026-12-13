@echo off
cd /d "%~dp0"
echo === Building Pulvixo Android .APK with Camera + Flashlight Permissions ===
mkdir mobile_www 2>nul
copy /Y pulvixo_app.html mobile_www\index.html

call npm init -y
call npm install @capacitor/core @capacitor/cli @capacitor/android
call npx cap init Pulvixo com.pulvixo.biometrics --web-dir mobile_www
call npx cap add android

python -c "p='android/app/src/main/AndroidManifest.xml'; s=open(p,encoding='utf-8').read(); perm='<uses-permission android:name=\"android.permission.CAMERA\" />\n    <uses-permission android:name=\"android.permission.FLASHLIGHT\" />\n    <uses-feature android:name=\"android.hardware.camera\" android:required=\"false\" />\n    <uses-feature android:name=\"android.hardware.camera.flash\" android:required=\"false\" />\n'; open(p,'w',encoding='utf-8').write(s.replace('</manifest>', perm+'</manifest>') if 'android.permission.CAMERA' not in s else s); print('Injected Camera + Torch Permissions OK')"

call npx cap sync android
cd android && call gradlew.bat assembleDebug
echo.
echo FINAL APK READY: android\app\build\outputs\apk\debug\app-debug.apk
pause