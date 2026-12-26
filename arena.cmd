@echo off
cd /d "%~dp0"
".venvs\buildabot\Scripts\python.exe" -m arena.play %*
pause
