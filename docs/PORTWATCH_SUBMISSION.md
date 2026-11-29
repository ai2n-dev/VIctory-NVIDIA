## Project

**Repository:** https://github.com/moisessalescarvalho123456-create/MoisesVI
**Official Release (MSVC x64 + D3D12 Agility SDK + SHA-256):** https://github.com/moisessalescarvalho123456-create/MoisesVI/releases/tag/v0.1.0-moisesvi
**Unedited 1080p60 Gameplay Proof (with `F3` telemetry overlay):** https://github.com/moisessalescarvalho123456-create/MoisesVI/releases/download/v0.1.0-moisesvi/MoisesVI-RTX5060-8GB-Unedited-1080p60.mp4
**Maintainer:** Moises (`moisessalescarvalho123456-create`)
**Fork Lineage & Credits:** Based on `tiadiff/VIctory-NVIDIA-LowStutter` (`trustno1-coder/VIctory-NVIDIA` / `Marvisak/VIctory`), preserving full upstream attribution and **GPL-3.0** license (`LICENSE`).
**Asset Policy Compliance:** Zero copyrighted game files, assets, keys, saves, or game executables. Enforced by `cargo xtask policy` (`426 files ok`, `Fork CI` GREEN on `main`, `Build & Release MoisesVI (MSVC x64)` GREEN on `v0.1.0-moisesvi`).

## Original Engineering Contributions

1. **Native Rust DXGI `8GB VRAM-Guard` Auto-Optimizer (`crates/victory-gpu/src/streamline.rs` + `apps/victory/src/play.rs`):**
   - Queries dedicated VRAM via DXGI (`adapter_vram_mb()`) at startup and automatically activates MoisesVI's A/B-verified 8 GB profile on GPUs reporting `<= 8,704 MiB` VRAM (or manually via `--vram-8gb`; opt-out anytime via `VICTORY_8GB_AUTO=0`, with full user override via `F1` or `--set`).
   - Pairs `VICTORY_VRAM_BUDGET_MB=5800` with an explicit texture pool ceiling (`VICTORY_TEXTURE_BUDGET_MB=2200`), `VICTORY_TEXTURE_ROOM_PERCENT=52`, fast 2.5s resource eviction (`VICTORY_SWEEP_EVERY_MS=2500`, `VICTORY_TEXTURE_KEEP=0`, `VICTORY_SAMPLED_EVICT=1`), `VICTORY_WATER_LIGHT=0`, `VICTORY_SKIP_BINK=1`, and `VICTORY_DLSS_PRESET=k`.
   - Eliminates DXGI budget overflow (`out of VRAM (39)`) and buffer-pool thrashing on 8 GB cards without removing shadows, foliage, or lighting, and emits startup warnings when known 8 GB footguns (`VICTORY_WC_BAR=1` or `VICTORY_CARD_BUFFERS_MIN_MB`) are manually set.
   - Covered by unit tests (`moises_vi_8gb_vram_guard_*`, `81/81` launcher tests passing in `Fork CI`).
2. **Built-in Autonomous Bot Explorer & Scientific A/B Auto-Tuner (`tools/moises-autotuner/`):**
   - Uses native `VICTORY_KEYS_FILE` input to autonomously pass menus, roam open-world city blocks on deterministic 360° routes, log `nvidia-smi` + emulator telemetry into JSON, and run parallel `victory.exe warm --used` pipeline pre-compilation.

## Status (self-reported on RTX 5060 8 GB, Windows 10 Pro)

| Milestone | Status |
|---|---|
| Exe runs | Yes (Windows 10 Pro 19045 + D3D12 Agility SDK 1.614.1, SM 6.8) |
| First frame | Yes |
| Main menu | Yes |
| In the world | Yes (Series S `720p` internal -> `1440p` output via NVIDIA DLSS 4 Quality Preset K) |
| Playable | Yes — `20.5–21.2` Base FPS avg (`22.5–23.4` median, `26.2` max) rendered; **`40.5 FPS` avg / `72 FPS` peak** live with DLSS FrameGen `3x` while recording 1080p60 |
| Stability | 276 s continuous autonomous soak + 178 s interactive recording session: **0 crashes, 0 VRAM budget errors, 100% DLSS success rate** |

## Measurements (Base Rendered FPS reported separately from Frame Generation)

**Test Machine:** AMD Ryzen 7 5700X (8C/16T), NVIDIA GeForce RTX 5060 8 GB Blackwell (Driver `621.1.0`, Resizable BAR `8192 MiB`), 32 GB DDR4-3200 + 32 GB fixed NVMe pagefile, Windows 10 Pro (19045), HAGS ON.

| Session | Config / Method | Base FPS Avg | Base Median | Base P10 | Base Max | GPU (ms) | VRAM Peak | VRAM Errors | DLSS Ok/Fail | >100 ms Stutter | Displayed FG 3x |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`P1`) | Default 626p Balanced (`ROOM=80%`) | `9.05` | `9.5` | `8.1` | `11.0` | `13.7` | `7860 MB` | `524` | Failed | `63/110s` (57%) | Disabled (OOVRAM) |
| `WC_BAR` (`P2`) | `VICTORY_WC_BAR=1` + `2048 MB BAR` | `6.65` | `6.7` | `5.9` | `8.5` | `32.8` | `7847 MB` | `426` | Failed | `64/109s` (59%) | Disabled (OOVRAM) |
| `VRAM5800` only (`F5`) | `VRAM=5800` **without** `TexCap` | `6.44` | `6.3` | `5.7` | `8.6` | `25.6` | `6798 MB` | `0` | `64/0` | `68/100s` (68%) | — |
| **MoisesVI `F6` (`60s`)** | **720p DLSS 4 Quality Preset K + VRAM-Guard** | **`21.24`** | **`23.4`** | **`15.5`** | **`25.5`** | **`1.0`** | **`6719 MB`** | **`0`** | **`67/0` (100%)** | **`14/102s` (13.7%)** | — (background bot) |
| **MoisesVI `F6` Endurance (`276s`)** | **9-cycle 360° city roam (`3,695` avg draws)** | **`20.52`** | **`22.5`** | **`14.7`** | **`26.2`** | **`1.3`** | **`6681 MB`** | **`0`** | **`276/0` (100%)** | **`32/312s` (10.3%)** | — (background bot) |
| **Live Video Proof (`178s`)** | **Interactive city play (`6,961` avg draws) + OBS 1080p60 NVENC** | **`13.59`** | — | — | **`18.4`** | **`6.4`** | `<7127 MB` | **`0`** | **100%** | Low | **`40.5` avg / `72` peak** |

> All automated A/B numbers are strictly **rendered Base FPS** (no frame generation multiplier). Foreground interactive session (`178s`, heavy `6,961 draws/frame` street scene with OBS recording 1080p60 simultaneously) is reported separately with both Base FPS (`13.59` avg / `18.4` max) and Streamline DLSS Frame Generation `3x` output (`40.5` avg / `72` peak, **`0` VRAM errors**).
