<#
.SYNOPSIS
  MoisesVI Scientific A/B Benchmark & Autonomous Shader Explorer Runner
.EXAMPLE
  .\Run-AB-Suite.ps1 -VictoryExe "C:\Path\To\victory.exe" -GameExe "C:\Path\To\game_scarlett_master.exe"
.EXAMPLE
  .\Run-AB-Suite.ps1 -VictoryExe "C:\Path\To\victory.exe" -GameExe "C:\Path\To\game_scarlett_master.exe" -ProfilesCsv "Explore_8GB_5Min" -WorldSeconds 300
#>
param(
  [Parameter(Mandatory = $true)]
  [string]$VictoryExe,
  [Parameter(Mandatory = $true)]
  [string]$GameExe,
  [string]$ProfilesCsv = "Baseline_Default,MoisesVI_8GB_720_Quality_FG3x,MoisesVI_8GB_626_Balanced_FG4x,MoisesVI_8GB_UltraSafe_FG3x",
  [int]$WorldSeconds = 55
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $VictoryExe)) { throw "victory.exe not found: $VictoryExe" }
if (-not (Test-Path $GameExe))    { throw "game_scarlett_master.exe not found: $GameExe" }

$bot    = Join-Path $PSScriptRoot "BotAutoTuner.ps1"
$resDir = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force -Path $resDir | Out-Null

$vSettings = "$env:LOCALAPPDATA\victory\victory-settings.txt"
$vSettingsBak = Join-Path $resDir "victory-settings.backup.txt"
if (Test-Path $vSettings) { Copy-Item $vSettings $vSettingsBak -Force }

function Write-VictorySettings([string[]]$lines) {
  $dir = Split-Path -Parent $vSettings
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  $content = (@("# Managed by MoisesVI BotAutoTuner") + $lines) -join "`r`n"
  [System.IO.File]::WriteAllText($vSettings, $content + "`r`n", [System.Text.Encoding]::ASCII)
}

$profiles = $ProfilesCsv.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
$workDir  = Split-Path -Parent $VictoryExe
$allResults = @()

foreach ($prof in $profiles) {
  Write-Output "`n=========================================================================="
  Write-Output "  MOISESVI AUTO-TUNER PROFILE: $prof"
  Write-Output "=========================================================================="
  $outJson = Join-Path $resDir "$prof.json"

  switch ($prof) {
    "Baseline_Default" {
      Write-VictorySettings @(
        "VICTORY_8GB_AUTO=0","VICTORY_DLSS_PRESET=k","VICTORY_PANEL=1","VICTORY_FULLSCREEN=1",
        "VICTORY_MENU_CONSOLE=series-s","VICTORY_MENU_RES=1440","VICTORY_MENU_DLSS=balanced","VICTORY_MENU_S_RES=626",
        "VICTORY_MENU_FRAMEGEN=3","VICTORY_MENU_FG_TYPE=dlss"
      )
      & $bot -Mode benchmark -ProfileName $prof -ExePath $VictoryExe -WorkDir $workDir `
        -ExeArgs @("play", $GameExe, "--series-s", "--res", "1440", "--dlss", "balanced", "--framegen", "3", "--fg-type", "dlss", "--fps", "1000", "--set", "VICTORY_8GB_AUTO=0") `
        -WorldSeconds $WorldSeconds -OutJson $outJson
    }

    "MoisesVI_8GB_720_Quality_FG3x" {
      Write-VictorySettings @(
        "VICTORY_DLSS_PRESET=k","VICTORY_PANEL=1","VICTORY_FULLSCREEN=1",
        "VICTORY_MENU_CONSOLE=series-s","VICTORY_MENU_RES=1440","VICTORY_MENU_DLSS=quality","VICTORY_MENU_S_RES=720",
        "VICTORY_MENU_FRAMEGEN=3","VICTORY_MENU_FG_TYPE=dlss",
        "VICTORY_VRAM_BUDGET_MB=5800","VICTORY_TEXTURE_BUDGET_MB=2200","VICTORY_TEXTURE_ROOM_PERCENT=52",
        "VICTORY_SWEEP_EVERY_MS=2500","VICTORY_TEXTURE_KEEP=0","VICTORY_SAMPLED_EVICT=1","VICTORY_WATER_LIGHT=0","VICTORY_SKIP_BINK=1"
      )
      & $bot -Mode benchmark -ProfileName $prof -ExePath $VictoryExe -WorkDir $workDir `
        -ExeArgs @("play", $GameExe, "--series-s", "--res", "1440", "--dlss", "quality", "--framegen", "3", "--fg-type", "dlss", "--fps", "1000", "--vram-8gb") `
        -WorldSeconds $WorldSeconds -OutJson $outJson
    }

    "MoisesVI_8GB_626_Balanced_FG4x" {
      Write-VictorySettings @(
        "VICTORY_DLSS_PRESET=k","VICTORY_PANEL=1","VICTORY_FULLSCREEN=1",
        "VICTORY_MENU_CONSOLE=series-s","VICTORY_MENU_RES=1440","VICTORY_MENU_DLSS=balanced","VICTORY_MENU_S_RES=626",
        "VICTORY_MENU_FRAMEGEN=4","VICTORY_MENU_FG_TYPE=dlss",
        "VICTORY_VRAM_BUDGET_MB=5800","VICTORY_TEXTURE_BUDGET_MB=2200","VICTORY_TEXTURE_ROOM_PERCENT=52",
        "VICTORY_SWEEP_EVERY_MS=2500","VICTORY_TEXTURE_KEEP=0","VICTORY_SAMPLED_EVICT=1","VICTORY_WATER_LIGHT=0","VICTORY_SKIP_BINK=1"
      )
      & $bot -Mode benchmark -ProfileName $prof -ExePath $VictoryExe -WorkDir $workDir `
        -ExeArgs @("play", $GameExe, "--series-s", "--res", "1440", "--dlss", "balanced", "--framegen", "4", "--fg-type", "dlss", "--fps", "1000", "--vram-8gb") `
        -WorldSeconds $WorldSeconds -OutJson $outJson
    }

    "MoisesVI_8GB_UltraSafe_FG3x" {
      Write-VictorySettings @(
        "VICTORY_DLSS_PRESET=k","VICTORY_PANEL=1","VICTORY_FULLSCREEN=1",
        "VICTORY_MENU_CONSOLE=series-s","VICTORY_MENU_RES=1440","VICTORY_MENU_DLSS=balanced","VICTORY_MENU_S_RES=626",
        "VICTORY_MENU_FRAMEGEN=3","VICTORY_MENU_FG_TYPE=dlss",
        "VICTORY_VRAM_BUDGET_MB=5600","VICTORY_TEXTURE_BUDGET_MB=1800","VICTORY_TEXTURE_ROOM_PERCENT=48",
        "VICTORY_SWEEP_EVERY_MS=2000","VICTORY_TEXTURE_KEEP=0","VICTORY_SAMPLED_EVICT=1","VICTORY_WATER_LIGHT=0","VICTORY_SKIP_BINK=1"
      )
      & $bot -Mode benchmark -ProfileName $prof -ExePath $VictoryExe -WorkDir $workDir `
        -ExeArgs @("play", $GameExe, "--series-s", "--res", "1440", "--dlss", "balanced", "--framegen", "3", "--fg-type", "dlss", "--fps", "1000", "--vram-8gb") `
        -WorldSeconds $WorldSeconds -OutJson $outJson
    }

    "Explore_8GB_5Min" {
      Write-VictorySettings @(
        "VICTORY_DLSS_PRESET=k","VICTORY_PANEL=1","VICTORY_FULLSCREEN=1",
        "VICTORY_MENU_CONSOLE=series-s","VICTORY_MENU_RES=1440","VICTORY_MENU_DLSS=quality","VICTORY_MENU_S_RES=720",
        "VICTORY_MENU_FRAMEGEN=3","VICTORY_MENU_FG_TYPE=dlss",
        "VICTORY_VRAM_BUDGET_MB=5800","VICTORY_TEXTURE_BUDGET_MB=2200","VICTORY_TEXTURE_ROOM_PERCENT=52",
        "VICTORY_SWEEP_EVERY_MS=2500","VICTORY_TEXTURE_KEEP=0","VICTORY_SAMPLED_EVICT=1","VICTORY_WATER_LIGHT=0","VICTORY_SKIP_BINK=1"
      )
      & $bot -Mode explore -ProfileName $prof -ExePath $VictoryExe -WorkDir $workDir `
        -ExeArgs @("play", $GameExe, "--series-s", "--res", "1440", "--dlss", "quality", "--framegen", "3", "--fg-type", "dlss", "--fps", "1000", "--vram-8gb") `
        -WorldSeconds $WorldSeconds -OutJson $outJson
      Write-Output "[Explore_8GB_5Min] Warming newly discovered pipelines in parallel..."
      & $VictoryExe warm --used --jobs ([Environment]::ProcessorCount)
    }
  }

  if (Test-Path $outJson) {
    $allResults += (Get-Content $outJson -Raw | ConvertFrom-Json)
  }
  Start-Sleep -Seconds 3
}

if (Test-Path $vSettingsBak) { Copy-Item $vSettingsBak $vSettings -Force }

Write-Output "`n================ MOISESVI BENCHMARK SUMMARY ================"
$allResults | Select-Object Profile, EnteredWorld, BaseFPS_Avg, BaseFPS_Median, BaseFPS_P10, BaseFPS_Max, Prep_ms, GPU_ms, CopyBack_ms, VRAM_Peak_MB, ExceededVRAM, Stutter100ms_Sec | Format-Table -AutoSize
