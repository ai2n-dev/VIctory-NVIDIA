# MoisesVI

**MoisesVI** is an open-source **8 GB GPU-optimized** fork of [VIctory](https://github.com/Marvisak/VIctory) / [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) / [VIctory-NVIDIA-LowStutter](https://github.com/tiadiff/VIctory-NVIDIA-LowStutter), engineered specifically to eliminate VRAM budget overflows (`out of VRAM (39)`), restore **100% DLSS 4 + Frame Generation uptime**, and slash open-world stutter on **8 GB NVIDIA GPUs** (RTX 3060 Ti / 4060 / 4060 Ti 8 GB / **RTX 5060 8 GB Blackwell**) — without sacrificing shadows, foliage, or lighting fidelity.

> **Legal & Asset Policy Notice:** This repository contains **zero copyrighted game files, assets, keys, saves, or binaries**. You must supply your own legal console dump. Licensed under **GPL-3.0** (see [`LICENSE`](LICENSE)) in full compliance with upstream.

---

## What MoisesVI Adds

### 1. Native Rust `8GB VRAM-Guard` Auto-Optimizer (`apps/victory/src/play.rs`, `crates/victory-gpu/src/streamline.rs`)
On 8 GB GPUs, Windows DXGI caps the dedicated VRAM budget at **~6.6–7.1 GB**. Standard defaults (`VICTORY_TEXTURE_ROOM_PERCENT=80` with no explicit texture pool ceiling and a 15-second eviction interval) routinely spill over 7.6–8.3 GB in dense open-world scenes, triggering Streamline `out of VRAM (39)`, disabling DLSS Super Resolution & Frame Generation, and quadrupling PCIe `CopyBack` stalls.

**MoisesVI** queries DXGI (`adapter_vram_mb()`) at launch and automatically activates its A/B-verified **8GB VRAM-Guard** on any GPU reporting `<= 8,704 MiB` dedicated VRAM (or manually via `--vram-8gb`; disable anytime with `--set VICTORY_8GB_AUTO=0`):

| Parameter | Value | Measured Effect on RTX 5060 8 GB |
|---|---|---|
| `VICTORY_VRAM_BUDGET_MB` | `5800` | Reserves `~1.3 GB` DXGI headroom for Windows + DLSS 4 + FrameGen |
| `VICTORY_TEXTURE_BUDGET_MB` | `2200` | Caps texture copies cleanly so geometry/compute buffers never thrash (`6.44 → 21.24 Base FPS`) |
| `VICTORY_TEXTURE_ROOM_PERCENT` | `52` | Prevents over-admission spikes above the DXGI budget cliff |
| `VICTORY_SWEEP_EVERY_MS` | `2500` | 6× faster dead-resource eviction vs default `15,000 ms` |
| `VICTORY_TEXTURE_KEEP` | `0` | Releases idle textures after 5s instead of hoarding until 85% full |
| `VICTORY_SAMPLED_EVICT` | `1` | Reclaims off-screen sampled texture slots dynamically |
| `VICTORY_WATER_LIGHT` | `0` | Removes heavy 32-lane tiled water lighting overhead |
| `VICTORY_SKIP_BINK` | `1` | Skips non-looping intro videos (`-9s` faster boot) |
| `VICTORY_DLSS_PRESET` | `k` | Forces sharp NVIDIA DLSS 4 Transformer Preset K |

All individual switches remain 100% overridable via `F1` (`victory-settings.txt`) or `--set`. MoisesVI also warns if known 8 GB regressions (`VICTORY_WC_BAR=1` or `VICTORY_CARD_BUFFERS_MIN_MB`) are manually set.

### 2. Autonomous Bot Explorer & Scientific A/B Auto-Tuner (`tools/moises-autotuner/`)
Included in the repository so anyone can reproduce benchmarks or pre-warm open-world shader/pipeline caches automatically:
- Uses native `VICTORY_KEYS_FILE` input (zero focus stealing, works reliably in exclusive fullscreen).
- Detects exact 3D open-world entry from live logs (`draws/frame > 1000`).
- Runs deterministic 360° pan / sprint / strafe / vertical-pitch routes while logging `nvidia-smi` VRAM/GPU telemetry and parsing Base FPS (Avg / Median / P10 / Max), `Prep_ms`, `Copies_ms`, `GPU_ms`, `CopyBack_ms`, `ExceededVRAM`, DLSS success rate, and `>100 ms` stutter seconds into JSON.
- Includes **`Explore_8GB_5Min`** mode to autonomously roam open-world city blocks for 5 minutes and run parallel `victory.exe warm --used` to pre-compile discovered pipelines.

---

## Verified Benchmarks (RTX 5060 8 GB + ReBAR + Ryzen 7 5700X + 32 GB DDR4)

All runs executed on **Windows 10 Pro (19045)**, **NVIDIA Driver 621.1.0**, **Resizable BAR 8192 MiB**, **32 GB NVMe Pagefile**, **HAGS ON**, using the identical deterministic 3D open-world route in [`tools/moises-autotuner`](tools/moises-autotuner):

| Profile | Config Summary | Base FPS Avg | Base Median | Base P10 | Base Max | Prep (ms) | GPU (ms) | CopyBack (ms) | VRAM Peak | VRAM Errors | DLSS Ok/Fail | Stutter >100 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`P1`) | Stock 626p Balanced (`ROOM=80%`) | `9.05` | `9.5` | `8.1` | `11.0` | `85.6` | `13.7` | `33.2` | `7860 MB` | `524` | Failed | `63/110s` (57%) |
| `WC_BAR` (`P2`) | `VICTORY_WC_BAR=1` + `2048 MB BAR` | `6.65` | `6.7` | `5.9` | `8.5` | `113.8` | `32.8` | `49.1` | `7847 MB` | `426` | Failed | `64/109s` (59%) |
| `CARD_BUF` (`P8`) | `VICTORY_CARD_BUFFERS_MIN_MB=1` | `5.55` | `5.7` | `4.3` | `6.5` | `143.7` | `32.3` | `58.8` | `7769 MB` | `357` | Failed | `64/97s` (66%) |
| `VRAM5800` only (`F5`) | `VRAM=5800` **without** `TexCap` | `6.44` | `6.3` | `5.7` | `8.6` | `125.6` | `25.6` | `62.9` | `6798 MB` | `0` | `64/0` | `68/100s` (68%) |
| **MoisesVI `F6` (Default 8 GB)** | **720p DLSS 4 Quality Preset K + FG 3x + VRAM-Guard** | **`21.24`** | **`23.4`** | **`15.5`** | **`25.5`** | **`39.0`** | **`1.0`** | **`7.4`** | **`6719 MB`** | **`0`** | **`67/0` (100%)** | **`14/102s` (13.7%)** |
| **MoisesVI `F7` (Blackwell 4x)** | **626p DLSS 4 Balanced Preset K + FG 4x + VRAM-Guard** | **`21.35`** | **`23.0`** | **`16.2`** | **`25.5`** | **`38.5`** | **`1.3`** | **`7.2`** | **`6604 MB`** | **`0`** | **`66/0` (100%)** | **`11/102s` (10.8%)** |
| **MoisesVI `F8` (Ultra-Safe)** | **626p Balanced + `VRAM=5600 / Tex=1800` + FG 3x** | **`21.05`** | **`23.3`** | **`15.9`** | **`25.6`** | **`39.6`** | **`1.3`** | **`7.5`** | **`6228 MB`** | **`0`** | **`68/0` (100%)** | **`8/103s` (7.8%)** |
| **4.5-Min Endurance (`270s`)** | **Continuous 9-cycle 360° city roam (`F6`)** | **`20.52`** | **`22.5`** | **`14.7`** | **`26.2`** | **`39.5`** | **`1.3`** | **`7.2`** | **`6681 MB`** | **`0`** | **`276/0` (100%)** | **`32/312s` (10.3%)** |
| **Live Foreground + OBS 1080p60 (`178s`)** | **Interactive city play (`6,961 draws/frame`, `F6` + FG 3x + OBS NVENC)** | **`13.59`** | — | — | **`18.4`** | **`53.2`** | **`6.4`** | — | `<7127 MB` | **`0`** | **100%** | **40.5 avg / 72 max FG 3x** |

> **Unedited Live Gameplay Proof (1080p60 NVENC, `F3` overlay visible):** [Download / Watch `MoisesVI-RTX5060-8GB-Unedited-1080p60.mp4`](https://github.com/moisessalescarvalho123456-create/MoisesVI/releases/download/v0.1.0-moisesvi/MoisesVI-RTX5060-8GB-Unedited-1080p60.mp4) (`40.5 FPS` avg / `72 FPS` peak displayed with DLSS Frame Generation `3x` over `178s` continuous heavy-draw gameplay while recording 1080p60 simultaneously, **`0` VRAM errors**).
> Running `victory.exe warm --used --jobs 16` after the explorer pass pre-compiled **3,702 host D3D12 pipelines** (`4,280 s` / `71.3 min` of cumulative single-thread shader compilation saved!).

---

## Quick Start (English & Português)

### Recommended Launch (8 GB GPUs)
1. Download the latest `MoisesVI-windows-x64.zip` from **Releases** (built with official Windows MSVC + D3D12 Agility SDK).
2. Extract next to your own `game_scarlett_master.exe` (or pass its path to `Play-MoisesVI-8GB.cmd`).
3. Double-click **`Play-MoisesVI-8GB.cmd`** — or run:
   ```powershell
   .\victory.exe play "C:\Path\To\game_scarlett_master.exe" --series-s --res 1440 --dlss quality --framegen 3 --fg-type dlss --fps 1000 --vram-8gb
   ```
4. Press **`F1`** in-game for the live settings menu, **`F3`** for the telemetry overlay. Keep the game window in foreground so Windows DXGI Direct-Flip activates full 3x/4x DLSS Frame Generation.

### Running the Autonomous Bot Explorer / A/B Benchmark Suite
```powershell
# 5-minute autonomous city exploration + parallel pipeline warming:
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\moises-autotuner\Run-AB-Suite.ps1 `
  -VictoryExe ".\victory.exe" `
  -GameExe "C:\Path\To\game_scarlett_master.exe" `
  -ProfilesCsv "Explore_8GB_5Min" `
  -WorldSeconds 300
```

### Resumo Rápido (PT-BR)
- **Feito por Moises** para destravar placas de **8 GB** (como RTX 5060 / 4060 / 3060 Ti) com qualidade nítida (**720p + DLSS 4 Quality Preset K + FrameGen 3x**), **0 erros de VRAM** e **-82% de stutters**.
- Detecta automaticamente placas `<= 8 GB` via DXGI ao iniciar (`--vram-8gb` força manualmente; `--set VICTORY_8GB_AUTO=0` desativa).
- Inclui o **Bot Explorador de Shaders** (`tools/moises-autotuner/`) para aquecer o cache da cidade sozinho e rodar testes científicos A/B.

---

## Credits & License
- Upstream core architecture: [**Marvisak/VIctory**](https://github.com/Marvisak/VIctory)
- NVIDIA DLSS / FrameGen / Streamline & performance stack: [**trustno1-coder/VIctory-NVIDIA**](https://github.com/trustno1-coder/VIctory-NVIDIA)
- LowStutter base patches: [**tiadiff/VIctory-NVIDIA-LowStutter**](https://github.com/tiadiff/VIctory-NVIDIA-LowStutter)
- **MoisesVI** 8GB VRAM-Guard auto-optimizer, DXGI VRAM detection, and BotAutoTuner suite: **Moises**
- License: **GNU General Public License v3.0 ([`LICENSE`](LICENSE))**
