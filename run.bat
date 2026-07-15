@echo off
REM Fix for MediaPipe non-ASCII path crash
REM Change to the short path (ASCII only) before running Python
cd /d %~dps0
python -c "import ctypes; buf=ctypes.create_unicode_buffer(500); ctypes.windll.kernel32.GetShortPathNameW('%cd%', buf, 500); open('shortpath.tmp', 'w').write(buf.value)"
set /p SHORTPATH=<shortpath.tmp
del shortpath.tmp
cd /d "%SHORTPATH%"
echo Starting Smart Classroom AI...
python app.py
pause
