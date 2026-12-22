@echo off
REM GoldForecast-CNN - Windows baslatici
REM Cift tiklayin: ilk calistirmada kurulum yapar (internet gerekir, 5-10 dk), sonra uygulamayi acar.
chcp 65001 >nul
cd /d "%~dp0"
title GoldForecast-CNN

REM ZIP icinden calistirilmissa (Windows gecici klasore acar) kurulum yol uzunlugu yuzunden bozulur
set "YOL=%~dp0"
if /i not "%YOL:\AppData\Local\Temp\=%"=="%YOL%" goto zip_icinden

if exist ".venv\Scripts\python.exe" goto calistir

echo ============================================================
echo  Ilk kurulum: sanal ortam olusturuluyor...
echo ============================================================
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY goto python_yok

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto python_eski

%PY% -m venv .venv
if errorlevel 1 goto hata

echo.
echo Kutuphaneler yukleniyor (PyTorch buyuk bir paket, birkac dakika surebilir)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto hata_kurulum
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto hata_kurulum

:calistir
echo.
echo ============================================================
echo  Uygulama baslatiliyor. Tarayici birkac saniye icinde acilir.
echo  Adres: http://localhost:8501
echo  Kapatmak icin bu pencereyi kapatin (veya Ctrl+C).
echo ============================================================
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
exit /b 0

:zip_icinden
echo.
echo [HATA] Bu dosya ZIP'in icinden calistirildi.
echo Once ZIP dosyasina sag tiklayin, "Tumunu ayikla" deyin ve kisa bir klasore cikarin,
echo ornegin:  C:\GoldForecast
echo Sonra cikardiginiz klasordeki baslat.bat dosyasina cift tiklayin.
pause
exit /b 1

:python_yok
echo.
echo [HATA] Python bulunamadi.
echo Python 3.12'yi https://www.python.org/downloads/ adresinden indirin.
echo Kurulumun ilk ekraninda "Add Python to PATH" kutusunu MUTLAKA isaretleyin.
echo Sonra bu dosyaya tekrar cift tiklayin.
pause
exit /b 1

:python_eski
echo.
echo [HATA] Uygun Python bulunamadi. En az Python 3.10 gerekli (onerilen: 3.12).
echo python.org adresinden kurun ve "Add Python to PATH" kutusunu isaretleyin.
pause
exit /b 1

:hata_kurulum
echo.
echo [HATA] Kutuphaneler yuklenemedi.
echo - Internet baglantinizi kontrol edin.
echo - Klasor yolu cok uzunsa projeyi C:\GoldForecast gibi kisa bir yere tasiyin.
echo Yarim kalan kurulumu silmek icin ".venv" klasorunu silip tekrar deneyin.
rmdir /s /q .venv
pause
exit /b 1

:hata
echo.
echo [HATA] Sanal ortam olusturulamadi.
pause
exit /b 1
