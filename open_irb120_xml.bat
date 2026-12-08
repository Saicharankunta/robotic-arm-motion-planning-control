@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m mujoco.viewer --mjcf=irb120.xml
) else (
  python -m mujoco.viewer --mjcf=irb120.xml
)
