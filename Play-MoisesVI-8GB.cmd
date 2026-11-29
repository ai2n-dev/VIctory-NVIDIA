@echo off
title MoisesVI v0.2.1 - 8GB VRAM-Guard + Selective Mip-Drop + FG 3x
echo ============================================================================
echo   MoisesVI v0.2.1 - 8GB VRAM-Guard Profile (by Moises)
echo   720p Internal + DLSS 4 Quality Preset K + FrameGen 3x
echo   Auto 8GB Guard: VRAM=5800 MB / Tex=2000 MB / MipDrop=1024px / CardBuf=1280 MB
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
