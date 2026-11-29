<#
.SYNOPSIS
  MoisesVI Autonomous Bot Explorer & Scientific A/B Auto-Tuner
  - Drives menus & deterministic 3D open-world exploration using native VICTORY_KEYS_FILE
    (zero focus stealing, works reliably in exclusive fullscreen or background)
  - Detects exact 3D world entry from live emulator logs (draws/frame > 1000)
  - Samples nvidia-smi VRAM, GPU utilization, temperature, and power draw
  - Gracefully closes game windows via WM_CLOSE so host-pipelines.bin flushes cleanly
  - Outputs structured JSON telemetry for reproducible A/B comparisons
#>
param(
  [ValidateSet("benchmark", "explore")]
  [string]$Mode = "benchmark",
  [string]$ProfileName = "MoisesVI_8GB",
  [Parameter(Mandatory = $true)]
  [string]$ExePath,
  [string]$WorkDir = "",
  [string[]]$ExeArgs = @(),
  [hashtable]$EnvVars = @{},
  [int]$WorldSeconds = 60,
  [int]$MaxBootSeconds = 180,
  [string]$OutJson = ""
)

$ErrorActionPreference = "Continue"
if (-not $WorkDir) { $WorkDir = Split-Path -Parent $ExePath }

Add-Type -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public static class MoisesVictoryCloser {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")]
    static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")]
    static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll")]
    static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
    const uint WM_CLOSE = 0x0010;

    public static int ClosePids(uint[] pids) {
        var set = new HashSet<uint>(pids);
        int sent = 0;
        EnumWindows((hWnd, lParam) => {
            uint pid;
            GetWindowThreadProcessId(hWnd, out pid);
            if (set.Contains(pid)) {
                PostMessage(hWnd, WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
                sent++;
            }
            return true;
        }, IntPtr.Zero);
        return sent;
    }
}
"@

function Append-KeyCmd([string]$file, [string]$cmd) {
  [System.IO.File]::AppendAllText($file, "$cmd`n", [System.Text.Encoding]::ASCII)
}

function Get-LatestLogFile($sinceTime) {
  $f = Get-ChildItem "$env:LOCALAPPDATA\victory\logs" -Filter "*.log" -ErrorAction SilentlyContinue |
       Where-Object { $_.CreationTime -ge $sinceTime.AddSeconds(-3) } |
       Sort-Object CreationTime -Descending | Select-Object -First 1
  if ($f) { return $f.FullName }
  return $null
}

function Test-InWorld($logFile) {
  if (-not $logFile -or -not (Test-Path $logFile)) { return $false }
  try {
    $fs = [System.IO.File]::Open($logFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    $sr = New-Object System.IO.StreamReader($fs)
    if ($fs.Length -gt 131072) { $fs.Seek(-131072, [System.IO.SeekOrigin]::End) | Out-Null }
    $tail = $sr.ReadToEnd()
    $sr.Close(); $fs.Close()
    foreach ($m in [regex]::Matches($tail, "(\d+) draws/frame")) {
      if ([int]$m.Groups[1].Value -gt 1000) { return $true }
    }
  } catch {}
  return $false
}

function Sample-Gpu {
  $nv = (& nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null)
  if ($nv) {
    $parts = $nv -split ","
    if ($parts.Count -ge 4) {
      return [pscustomobject]@{
        vram_mb  = [double]$parts[0].Trim()
        gpu_util = [double]$parts[1].Trim()
        temp_c   = [double]$parts[2].Trim()
        power_w  = [double]$parts[3].Trim()
      }
    }
  }
  return $null
}

Get-Process -Name "victory" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

$runDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$keysFile = Join-Path $runDir "${ProfileName}_${stamp}_keys.txt"
[System.IO.File]::WriteAllText($keysFile, "", [System.Text.Encoding]::ASCII)

$effectiveArgs = @($ExeArgs)
if ($effectiveArgs.Count -gt 0 -and $effectiveArgs[0] -eq "play") {
  $effectiveArgs += @(
    "--set", "VICTORY_KEYS_FILE=$keysFile",
    "--set", "VICTORY_MNK=0",
    "--set", "VICTORY_DUALSENSE=0",
    "--set", "VICTORY_ONE_PAD=1"
  )
}

$savedEnv = @{}
foreach ($k in $EnvVars.Keys) {
  $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
  [Environment]::SetEnvironmentVariable($k, [string]$EnvVars[$k], "Process")
}

$startTime = Get-Date
Write-Output "[$ProfileName] Starting: $ExePath $($effectiveArgs -join ' ')"
$null = Start-Process -FilePath $ExePath -ArgumentList $effectiveArgs -WorkingDirectory $WorkDir -PassThru

$inWorld = $false
$crashed = $false
$bootElapsed = 0
$activeLog = $null

Write-Output "[$ProfileName] Phase 1: Booting & advancing menus (max ${MaxBootSeconds}s)..."
while ($bootElapsed -lt $MaxBootSeconds) {
  Start-Sleep -Seconds 3
  $bootElapsed += 3
  if (-not (Get-Process -Name "victory" -ErrorAction SilentlyContinue)) {
    Write-Output "[$ProfileName] Process exited early at ${bootElapsed}s!"
    $crashed = $true
    break
  }
  $activeLog = Get-LatestLogFile $startTime
  if (Test-InWorld $activeLog) {
    $inWorld = $true
    Write-Output "[$ProfileName] ENTERED 3D WORLD at ${bootElapsed}s! (Log: $activeLog)"
    break
  }
  if ($bootElapsed -ge 12 -and ($bootElapsed % 6 -eq 0)) {
    Append-KeyCmd $keysFile "Enter 0.25"
  }
}

$gpuSamples = @()
if ($inWorld -and -not $crashed) {
  Start-Sleep -Seconds 6
  $worldStart = Get-Date
  Write-Output "[$ProfileName] Phase 2 ($Mode): Autonomous 3D route for ${WorldSeconds}s..."
  $cycle = 0
  $nextCycleAt = 0

  while (((Get-Date) - $worldStart).TotalSeconds -lt $WorldSeconds) {
    if (-not (Get-Process -Name "victory" -ErrorAction SilentlyContinue)) {
      Write-Output "[$ProfileName] Process crashed during 3D phase!"
      $crashed = $true
      break
    }

    $elapsedWorld = ((Get-Date) - $worldStart).TotalSeconds
    if ($elapsedWorld -ge $nextCycleAt) {
      if ($Mode -eq "explore") {
        $pat = $cycle % 4
        Write-Output "[$ProfileName] EXPLORE cycle #$($cycle+1) pattern=$pat (t=$([int]$elapsedWorld)s)..."
        if ($pat -eq 0) {
          Append-KeyCmd $keysFile "L 4.5 0"; Append-KeyCmd $keysFile "W 12 4.5"; Append-KeyCmd $keysFile "Enter 10 5"
          Append-KeyCmd $keysFile "I 2 10"; Append-KeyCmd $keysFile "K 2 13"; Append-KeyCmd $keysFile "L 6 17"; Append-KeyCmd $keysFile "W 8 23"
        } elseif ($pat -eq 1) {
          Append-KeyCmd $keysFile "L 2.2 0"; Append-KeyCmd $keysFile "W 14 2.5"; Append-KeyCmd $keysFile "Enter 12 3"
          Append-KeyCmd $keysFile "D 4 8"; Append-KeyCmd $keysFile "J 5 17"; Append-KeyCmd $keysFile "W 9 22"; Append-KeyCmd $keysFile "I 1.5 25"
        } elseif ($pat -eq 2) {
          Append-KeyCmd $keysFile "J 2.2 0"; Append-KeyCmd $keysFile "W 14 2.5"; Append-KeyCmd $keysFile "Enter 12 3"
          Append-KeyCmd $keysFile "A 4 8"; Append-KeyCmd $keysFile "L 5.5 17"; Append-KeyCmd $keysFile "K 1.5 22"; Append-KeyCmd $keysFile "W 8 23"
        } else {
          Append-KeyCmd $keysFile "J 4.5 0"; Append-KeyCmd $keysFile "W 13 5"; Append-KeyCmd $keysFile "Enter 11 5.5"
          Append-KeyCmd $keysFile "L 2.5 10"; Append-KeyCmd $keysFile "J 2.5 14"; Append-KeyCmd $keysFile "I 2 19"; Append-KeyCmd $keysFile "L 6 22"
        }
      } else {
        Write-Output "[$ProfileName] BENCHMARK cycle #$($cycle+1) (t=$([int]$elapsedWorld)s)..."
        Append-KeyCmd $keysFile "L 5 0"; Append-KeyCmd $keysFile "W 7 5"; Append-KeyCmd $keysFile "L 2 6"; Append-KeyCmd $keysFile "J 2 9"
        Append-KeyCmd $keysFile "W 4 12"; Append-KeyCmd $keysFile "D 3 12"; Append-KeyCmd $keysFile "I 1.5 13"
        Append-KeyCmd $keysFile "W 4 16"; Append-KeyCmd $keysFile "A 3 16"; Append-KeyCmd $keysFile "K 1.5 17"
        Append-KeyCmd $keysFile "J 5 20"; Append-KeyCmd $keysFile "W 6 25"; Append-KeyCmd $keysFile "Enter 4 26"
      }
      $nextCycleAt += 32
      $cycle++
    }

    $s = Sample-Gpu
    if ($s) { $gpuSamples += $s }
    Start-Sleep -Seconds 3
  }
}

Write-Output "[$ProfileName] Phase 3: Graceful shutdown (WM_CLOSE)..."
$vProcs = Get-Process -Name "victory" -ErrorAction SilentlyContinue
if ($vProcs) {
  $pids = [uint32[]]@($vProcs | ForEach-Object { [uint32]$_.Id })
  [MoisesVictoryCloser]::ClosePids($pids) | Out-Null
}
for ($w = 0; $w -lt 12; $w++) {
  Start-Sleep -Seconds 1
  if (-not (Get-Process -Name "victory" -ErrorAction SilentlyContinue)) { break }
}
Get-Process -Name "victory" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

foreach ($k in $savedEnv.Keys) {
  [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
}

$activeLog = Get-LatestLogFile $startTime
$result = [ordered]@{
  Profile = $ProfileName; Mode = $Mode; BootSec = $bootElapsed
  EnteredWorld = $inWorld; Crashed = $crashed; LogFile = $activeLog
  Samples = 0; BaseFPS_Avg = 0; BaseFPS_Median = 0; BaseFPS_P10 = 0; BaseFPS_Max = 0
  DisplayedFPS_Avg = 0; DisplayedFPS_Max = 0; FG_Active_Sec = 0; DLSS_Ok_Count = 0; DLSS_Fail_Count = 0
  Prep_ms = 0; Copies_ms = 0; GPU_ms = 0; CopyBack_ms = 0; Draws_Avg = 0
  VRAM_Peak_MB = 0; VRAM_Avg_MB = 0; GPU_Util_Avg = 0; ExceededVRAM = 0
  Stutter100ms_Sec = 0; TotalFrameTime_Sec = 0
}

if ($gpuSamples.Count -gt 0) {
  $result.VRAM_Peak_MB = [math]::Round(($gpuSamples | Measure-Object vram_mb -Maximum).Maximum, 0)
  $result.VRAM_Avg_MB  = [math]::Round(($gpuSamples | Measure-Object vram_mb -Average).Average, 0)
  $result.GPU_Util_Avg = [math]::Round(($gpuSamples | Measure-Object gpu_util -Average).Average, 1)
}

if ($activeLog -and (Test-Path $activeLog)) {
  $fpsMatches = Select-String -Path $activeLog -Pattern "(\d+\.\d+) fps, (\d+\.\d+) ms/frame \((\d+\.\d+) preparing: copies (\d+\.\d+) ms.*?; (\d+\.\d+) on the GPU; (\d+\.\d+) copying back.*?(\d+) draws/frame" -ErrorAction SilentlyContinue
  $game = $fpsMatches | ForEach-Object {
    $m = $_.Matches[0].Groups
    [pscustomobject]@{
      fps=[double]$m[1].Value; ms=[double]$m[2].Value; prep=[double]$m[3].Value
      copies=[double]$m[4].Value; gpu=[double]$m[5].Value; back=[double]$m[6].Value; draws=[int]$m[7].Value
    }
  } | Where-Object { $_.draws -gt 1000 }
  if ($game.Count -ge 5) { $game = $game | Select-Object -Skip 1 }

  if ($game.Count -gt 0) {
    $sorted = $game | Sort-Object fps
    $result.Samples        = $game.Count
    $result.BaseFPS_Avg    = [math]::Round(($game | Measure-Object fps -Average).Average, 2)
    $result.BaseFPS_Median = [math]::Round($sorted[[int]($sorted.Count * 0.5)].fps, 2)
    $result.BaseFPS_P10    = [math]::Round($sorted[[int]($sorted.Count * 0.1)].fps, 2)
    $result.BaseFPS_Max    = [math]::Round(($game | Measure-Object fps -Maximum).Maximum, 2)
    $result.Prep_ms        = [math]::Round(($game | Measure-Object prep -Average).Average, 1)
    $result.Copies_ms      = [math]::Round(($game | Measure-Object copies -Average).Average, 1)
    $result.GPU_ms         = [math]::Round(($game | Measure-Object gpu -Average).Average, 1)
    $result.CopyBack_ms    = [math]::Round(($game | Measure-Object back -Average).Average, 1)
    $result.Draws_Avg      = [int](($game | Measure-Object draws -Average).Average)
  }

  $fgMatches = Select-String -Path $activeLog -Pattern "DLSS Frame Generation: (\d+) presents with it on, \d+ off, (\d+) frames shown" -ErrorAction SilentlyContinue | ForEach-Object {
    [pscustomobject]@{ on=[int]$_.Matches[0].Groups[1].Value; shown=[int]$_.Matches[0].Groups[2].Value }
  } | Where-Object { $_.on -gt 0 -and $_.shown -gt 0 }
  if ($fgMatches.Count -gt 0) {
    $result.FG_Active_Sec    = $fgMatches.Count
    $result.DisplayedFPS_Avg = [math]::Round(($fgMatches | Measure-Object shown -Average).Average, 1)
    $result.DisplayedFPS_Max = [int](($fgMatches | Measure-Object shown -Maximum).Maximum)
  }

  $dlssLines = Select-String -Path $activeLog -Pattern "DLSS per frame: (\d+\.\d+) upscalings by DLSS, (\d+\.\d+) failed" -ErrorAction SilentlyContinue
  $result.DLSS_Ok_Count   = ($dlssLines | Where-Object { [double]$_.Matches[0].Groups[1].Value -gt 0 }).Count
  $result.DLSS_Fail_Count = ($dlssLines | Where-Object { [double]$_.Matches[0].Groups[2].Value -gt 0 }).Count
  $result.ExceededVRAM    = (Select-String -Path $activeLog -Pattern "Exceeded VRAM budget" -ErrorAction SilentlyContinue).Count

  $ft = Select-String -Path $activeLog -Pattern "frame times:.*?(\d+) over 100 ms" -ErrorAction SilentlyContinue | ForEach-Object { [int]$_.Matches[0].Groups[1].Value }
  $result.TotalFrameTime_Sec = $ft.Count
  $result.Stutter100ms_Sec   = ($ft | Where-Object { $_ -gt 0 }).Count
}

$json = ($result | ConvertTo-Json -Depth 3)
Write-Output "=== RESULT [$ProfileName] ==="
Write-Output $json
if ($OutJson) {
  [System.IO.File]::WriteAllText($OutJson, $json, [System.Text.UTF8Encoding]::new($false))
}
