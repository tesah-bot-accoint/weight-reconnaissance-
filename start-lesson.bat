@echo off
rem Double-click to open the 3D lesson. Needs Python 3.10 or newer from https://www.python.org
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (python -m weightrecon.learn) else (py -3 -m weightrecon.learn)
if errorlevel 1 pause
