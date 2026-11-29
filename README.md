# MoisesVI

**MoisesVI** is an open-source **8 GB GPU-engineered** fork of [VIctory](https://github.com/Marvisak/VIctory) / [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) / [VIctory-NVIDIA-LowStutter](https://github.com/tiadiff/VIctory-NVIDIA-LowStutter), built with original Rust engine fixes to eliminate 8 GB VRAM overflows (`out of VRAM (39)`), cure the **6 FPS world-load shader-buffer starvation race**, compress giant environment textures by **~85%** while keeping **100% native faces/weapons/UI**, and deliver **100% DLSS 4 + Frame Generation uptime** on 8 GB NVIDIA GPUs (RTX 3060 Ti / 4060 / 4060 Ti 8 GB / **RTX 5060 8 GB Blackwell**).

> **Legal & Asset Policy Notice:** This repository contains **zero copyrighted game files, assets, keys, saves, or binaries**. You must supply your own legal console dump. Licensed under **GPL-3.0** (see [`LICENSE`](LICENSE)) in full compliance with upstream.

---

## What MoisesVI Adds (v0.2.1 Engine Innovations)

### 1. Card-Buffer Real-Budget Gate — Eliminates the 8 GB "6 FPS RNG Boot" Bug (`crates/victory-gpu/src/shadow.rs`)
During world load (~frame 7951), ~3,500 critical title shader buffers (`~900 MB`) are allocated in a single burst. When 8 GB users cap `VICTORY_VRAM_BUDGET_MB=5800` to restrain texture streaming, upstream `card_room_for()` also compared against `97%` of that artificial cap (`5,626 MB`) — even with `~7,200 MB` real DXGI budget available. Whenever textures + render targets touched `5,683 MB`, `card_room_for()` **permanently refused ~870 MB of shader buffers**, locking the session to **500 MB/frame CPU snapshots** and **~6 FPS**.

- **MoisesVI Fix (`VICTORY_CARD_REAL_BUDGET`, on by default, `=0` opt-out):** Texture streaming continues obeying the strict 8 GB `VICTORY_VRAM_BUDGET_MB` ceiling, while `card_room_for()` evaluates critical shader-buffer admission against **92% of the adapter's real DXGI local VRAM budget** (`~6,624 MB` on an 8 GB card).
- **Verified Isolated A/B Impact on RTX 5060 8 GB:**
  - Before (`v0.2.0` starved runs `V2E/V2F/V2G`): `174 MB` on GPU, `500 MB/frame` CPU snapshots (`55.3 ms`), `41–49 ms` GPU → **`5.58–6.07 Base FPS`** (3/3 boots starved).
  - After (`v0.2.1` Real-Budget Gate, 3 consecutive out-of-the-box boots): **`~900 MB` (~3,500 buffers) on GDDR7**, `<5 MB/frame` CPU snapshots (`0.5 ms`), **`2.0–2.8 ms` GPU** → **`20.97–21.68 Base FPS` avg / `28.5 Base FPS` peak (`+261%`, 3/3 wins)**.

### 2. Selective Resolution Mip-Drop (`crates/victory-gpu/src/resource.rs`, `crates/victory-gpu/src/descriptor/host.rs`)
- **`VICTORY_TEXTURE_DROP_MIN_DIM`** (`1024` in 8 GB Guard; `0` = off; `2048` = ultra-sharp): Drops Mip 0 **only** on giant `>= 1024px` read-only streamed 2D textures (`>= 3` mips) via the existing `host.base` / `levels_from` pipeline and `placed_bytes_from`, cutting giant-texture VRAM, detiling CPU work, and PCIe upload bytes by **~75%**.
- **100% Native Fidelity Where Eyes Look:** All `<= 512px` textures (**faces, eyes, clothes, weapons, car interiors, HUD/UI**), 1–2 mip LUTs/atlases, render targets, depth buffers, UAVs, and cubemaps/arrays remain untouched at **full native resolution**. Exact GPU-to-GPU copy destinations (`want_level(..., 0)`) are automatically pinned to `base = 0` so `CopyResource` / `CopyTextureRegion` never mismatch.
- **Live 120s City Soak Telemetry:** **66,554** streamed textures compressed from **`32,795 MB` → `4,880 MB` (`-85.1%`)** with **`1,373 MB` of texture pool blocks still free**.

### 3. Native Rust `8GB VRAM-Guard` + VRAM-Aware RT Aliasing (`apps/victory/src/play.rs`, `crates/victory-gpu/src/streamline.rs`)
Queries DXGI (`adapter_vram_mb()`) at launch and automatically activates its A/B-verified 8 GB profile on GPUs reporting `<= 8,704 MiB` dedicated VRAM (manual force: `--vram-8gb`; opt-out: `--set VICTORY_8GB_AUTO=0`):

| Parameter | Value (`<= 8 GB`) | Measured Effect on RTX 5060 8 GB |
|---|---|---|
| `VICTORY_VRAM_BUDGET_MB` | `5800` | Reserves `~1.3 GB` DXGI headroom for Windows + DLSS 4 + FrameGen |
| `VICTORY_TEXTURE_BUDGET_MB` | `2000` | Explicit texture pool ceiling with fast eviction |
| `VICTORY_TEXTURE_ROOM_PERCENT` | `50` | Keeps texture admission safely below the DXGI paging cliff |
| `VICTORY_TEXTURE_DROP_MIN_DIM` | `1024` | Selective Mip-0 drop on `>= 1024px` giant textures (`-85.1%` total footprint, native `<= 512px`) |
| `VICTORY_CARD_BUFFERS_MB` | `1280` | Holds 100% of ~900 MB title shader buffers in GDDR7 VRAM (paired with `VICTORY_CARD_REAL_BUDGET=1`) |
| `VICTORY_ALIAS_TARGETS` | `1` *(auto on `<= 8 GB`; `0` on `12–32 GB`)* | A/B-proven **`-321 MB` VRAM** and **`37 → 0` VRAM errors** on 8 GB cards |
| `VICTORY_LAZY_TWINS` | `0` | Allocates depth-UAV colour twins immediately to prevent stale block artifacts |
| `VICTORY_SWEEP_EVERY_MS` | `2500` | 6× faster dead-resource eviction vs default `15,000 ms` |
| `VICTORY_TEXTURE_KEEP` / `SAMPLED_EVICT` | `0` / `1` | Reclaims idle & off-screen sampled textures aggressively |
| `VICTORY_WATER_LIGHT` / `SKIP_BINK` | `0` / `1` | Removes 32-lane tiled water light cost & cuts boot time (`51s → 30s`) |
| `VICTORY_DLSS_PRESET` | `k` | Forces sharp NVIDIA DLSS 4 Transformer Preset K |

All individual switches remain 100% overridable via `F1` (`victory-settings.txt`) or `--set`.

### 4. Audited Upstream Visual, Memory & Save-Safety Backports (GPL-3.0)
- **Block-Artifact Visual Fix** ([`trustno1-coder/VIctory-NVIDIA @ 4ffb47bb`](https://github.com/trustno1-coder/VIctory-NVIDIA/commit/4ffb47bb)): `VICTORY_LAZY_TWINS` off by default everywhere; `VICTORY_ALIAS_TARGETS` off by default on 12–32 GB cards (automatically kept `1` on `<= 8 GB` cards to avoid `+321 MB` VRAM spill).
- **Pressure-Only Idle & Scratch Reclamation** ([`trustno1-coder/VIctory-NVIDIA @ 1b4b6cd4` / PR #479](https://github.com/trustno1-coder/VIctory-NVIDIA/commit/1b4b6cd4)): `VICTORY_IDLE_RECLAIM` retires stale idle host lists & shrinks oversized fetch buffers under memory pressure; `VICTORY_SCRATCH_AT_LANDING` returns scratch chunks immediately when submissions land instead of holding them through the bury lag.
- **Old-Layout Save-Corruption Guard** ([`deynesdev/Protonida @ 270bda3a`](https://github.com/deynesdev/Protonida/commit/270bda3a)): Aborts old-layout game save migration without deleting the old folder if any blob fails to read.

### 5. Autonomous Bot Explorer & Scientific A/B Auto-Tuner (`tools/moises-autotuner/`)
- Uses native `VICTORY_KEYS_FILE` input (zero focus stealing, works reliably in exclusive fullscreen).
- Detects exact 3D open-world entry (`draws/frame > 1000`), runs deterministic 360° city routes, samples `nvidia-smi`, and outputs structured JSON telemetry + parallel `victory.exe warm --used` pipeline warming.

---

## Verified Benchmarks (RTX 5060 8 GB + ReBAR + Ryzen 7 5700X + 32 GB DDR4)

All runs executed on **Windows 10 Pro (19045)**, **NVIDIA Driver 621.1.0**, **Resizable BAR 8192 MiB**, **32 GB NVMe Pagefile**, **HAGS ON**, using the identical deterministic 3D open-world route in [`tools/moises-autotuner`](tools/moises-autotuner). **Base Rendered FPS** and **DLSS Frame Generation Displayed FPS** are always reported separately.

| Build / Profile | Config Summary | Base FPS Avg | Base Median | Base P10 | Base Max | Prep (ms) | GPU (ms) | CopyBack (ms) | VRAM Peak | VRAM Errors | DLSS Ok/Fail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`P1`, Stock) | Stock 626p Balanced (`ROOM=80%`) | `9.05` | `9.5` | `8.1` | `11.0` | `85.6` | `13.7` | `33.2` | `7860 MB` | `524` | Failed |
| `WC_BAR` (`P2`) | `VICTORY_WC_BAR=1` + `2048 MB BAR` | `6.65` | `6.7` | `5.9` | `8.5` | `113.8` | `32.8` | `49.1` | `7847 MB` | `426` | Failed |
| `v0.2.0` Starved (`V2E`) | `VRAM=5800` **without** Real-Budget Gate | `6.07` | `5.9` | `5.3` | `7.9` | `121.7` | `41.3` | `67.8` | `6112 MB` | `0` | `61/0` |
| `v0.1.0` Champion (`F6`) | `720p DLSS Quality K + FG 3x` (60s) | `21.24` | `23.4` | `15.5` | `25.5` | `39.0` | `1.0` | `7.4` | `6719 MB` | `0` | `67/0` |
| `v0.1.0` Endurance (`270s`) | Continuous 9-cycle roam (`F6`) | `20.52` | `22.5` | `14.7` | `26.2` | `39.5` | `1.3` | `7.2` | `6681 MB` | `0` | `276/0` |
| **`MoisesVI v0.2.1` Run 1 (60s)** | **Out-of-the-box Auto 8GB Guard (Zero overrides)** | **`20.97`** | **`22.9`** | **`13.7`** | **`25.9`** | **`37.2`** | **`2.8`** | **`9.7`** | **`7123 MB`** | **`0`** | **`71/0` (100%)** |
| **`MoisesVI v0.2.1` Run 2 (60s)** | **Out-of-the-box Consistency Check (`0` buf refusals)** | **`21.68`** | **`23.2`** | **`13.5`** | **`28.5`** | **`34.7`** | **`2.8`** | **`9.2`** | **`6663 MB`** | **`0`** | **`71/0` (100%)** |
| **`MoisesVI v0.2.1` Run 3 (120s Soak)** | **Continuous 2-min city roam (`-85.1%` tex VRAM)** | **`21.47`** | **`22.7`** | **`15.1`** | **`28.2`** | **`34.4`** | **`2.0`** | **`9.8`** | **`7299 MB`** | **`0`** | **`128/0` (100%)** |
| **Live Foreground + OBS 1080p60 (`178s`)** | **Interactive city play (`6,961 draws/frame`, FG 3x + OBS NVENC)** | **`13.59`** | — | — | **`18.4`** | **`53.2`** | **`6.4`** | — | `<7127 MB` | **`0`** | **100% (`40.5 avg / 72 max FG 3x`)** |

> **Unedited Live Gameplay Proof (1080p60 NVENC, `F3` overlay visible):** [Download / Watch `MoisesVI-RTX5060-8GB-Unedited-1080p60.mp4`](https://github.com/moisessalescarvalho123456-create/MoisesVI/releases/download/v0.1.0-moisesvi/MoisesVI-RTX5060-8GB-Unedited-1080p60.mp4) (`40.5 FPS` avg / `72 FPS` peak displayed with DLSS Frame Generation `3x` over `178s` continuous heavy-draw gameplay while recording 1080p60 simultaneously, **`0` VRAM errors**).
> Running `victory.exe warm --used --jobs 16` pre-compiled **3,718 host D3D12 pipelines** (`0` crashes, `3,411 s` / `56.9 min` of cumulative single-thread shader compilation saved!).

---

## Quick Start (English & Português)

### Recommended Launch (8 GB GPUs)
1. Download the latest `MoisesVI-windows-x64.zip` from [**Releases (`v0.2.1-moisesvi`)**](https://github.com/moisessalescarvalho123456-create/MoisesVI/releases/latest) (built with official Windows MSVC + Microsoft D3D12 Agility SDK 1.614.1, SHA-256 verified).
2. Extract next to your own `game_scarlett_master.exe` (or pass its path to `Play-MoisesVI-8GB.cmd`).
3. Double-click **`Play-MoisesVI-8GB.cmd`** — or run:
   ```powershell
   .\victory.exe play "C:\Path\To\game_scarlett_master.exe" --series-s --res 1440 --dlss quality --framegen 3 --fg-type dlss --fps 1000 --vram-8gb
   ```
4. Press **`F1`** in-game for the live settings menu, **`F3`** for the telemetry overlay. Keep the game window in foreground so Windows DXGI Direct-Flip activates full 3x/4x DLSS Frame Generation.

### Running the Autonomous Bot Explorer / A/B Benchmark Suite
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\moises-autotuner\Run-AB-Suite.ps1 `
  -VictoryExe ".\victory.exe" `
  -GameExe "C:\Path\To\game_scarlett_master.exe" `
  -ProfilesCsv "Explore_8GB_5Min" `
  -WorldSeconds 300
```

### Resumo Rápido (PT-BR)
- **Feito por Moises** para destravar placas de **8 GB** (RTX 5060 / 4060 / 3060 Ti) com qualidade nítida (**720p + DLSS 4 Quality Preset K + FrameGen 3x**), **0 erros de VRAM** e **até `28,5` Base FPS (`~85 FPS` com FG 3x)**.
- **v0.2.1:** Corrige o bug de 8 GB que derrubava boots para `6 FPS` (*Card-Buffer Real-Budget Gate*), adiciona **Selective Mip-Drop (`>= 1024px`)** reduzindo o peso das texturas gigantes em **85%** mantendo rostos/olhos/armas/UI 100% nativos, além de fixes visuais (`LAZY_TWINS=0`), reciclagem de memória (PR `#479`) e proteção contra perda de save.
- Detecta automaticamente placas `<= 8 GB` via DXGI ao iniciar (`--vram-8gb` força manualmente; `--set VICTORY_8GB_AUTO=0` desativa).

---

## Credits & License
- Upstream core architecture: [**Marvisak/VIctory**](https://github.com/Marvisak/VIctory)
- NVIDIA DLSS / FrameGen / Streamline, block-artifact fix (`4ffb47bb`) & pressure memory reclaim (`1b4b6cd4` / PR `#479`): [**trustno1-coder/VIctory-NVIDIA**](https://github.com/trustno1-coder/VIctory-NVIDIA)
- LowStutter base patches: [**tiadiff/VIctory-NVIDIA-LowStutter**](https://github.com/tiadiff/VIctory-NVIDIA-LowStutter)
- Old-layout save migration guard (`270bda3a`): [**deynesdev/Protonida**](https://github.com/deynesdev/Protonida)
- **MoisesVI** Card-Buffer Real-Budget Gate, Selective Mip-Drop, 8GB VRAM-Guard auto-optimizer, DXGI VRAM detection, and BotAutoTuner suite: **Moises**
- License: **GNU General Public License v3.0 ([`LICENSE`](LICENSE))**
