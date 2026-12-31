@echo off
cd /d "%~dp0"
python -c "import fastapi, uvicorn; import water_network_ai.webapp.api" >nul 2>&1
if errorlevel 1 (
 echo Install the dashboard dependencies first:
 echo python -m pip install ".[web]"
 pause
 exit /b 1
)
python -m water_network_ai.webapp --open
pause
