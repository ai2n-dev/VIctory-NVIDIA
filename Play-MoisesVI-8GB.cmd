@echo off
title MoisesVI - 8GB VRAM-Guard Launcher - 720p DLSS 4 Quality Preset K + FG 3x
echo ============================================================================
echo   MoisesVI - 8GB VRAM-Guard Profile (by Moises)
echo   720p Internal + DLSS 4 Quality Preset K + FrameGen 3x
echo   Auto VRAM Guard: VRAM=5800 MB / Tex=2200 MB / Sweep=2500 ms
echo   Controls: F1 = Settings Menu / F3 = Live Telemetry Overlay
echo ============================================================================
echo.
set "HERE=%~dp0"
if not exist "%HERE%victory.exe" (
  echo ERROR: Put this launcher beside victory.exe and game_scarlett_master.exe
  echo Or pass the path to game_scarlett_master.exe as the first argument.
  pause
  exit /b 1
)
set "GAME=%~1"
if "%GAME%"=="" set "GAME=%HERE%game_scarlett_master.exe"
"%HERE%victory.exe" play "%GAME%" --series-s --res 1440 --dlss quality --framegen 3 --fg-type dlss --fps 1000 --vram-8gb
pause
