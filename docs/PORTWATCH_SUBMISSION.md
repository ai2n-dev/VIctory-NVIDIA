# PortWatch VI Submission Kit — MoisesVI

Use this template when opening a submission issue on [`4lwayz/portwatch-vi`](https://github.com/4lwayz/portwatch-vi/issues/new) after pushing `MoisesVI` to GitHub and recording a short unedited gameplay clip with the `F3` telemetry panel visible.

## Suggested Issue Title
`[Add Project] MoisesVI — 8GB VRAM-Guard Auto-Optimizer + Autonomous BotAutoTuner (21.2 Base FPS / ~64-70 FPS FG 3x on RTX 5060 8GB)`

## Suggested Issue Body

```markdown
### Project Name
**MoisesVI**

### Repository URL
https://github.com/<YOUR-GITHUB-USERNAME>/MoisesVI

### Fork Lineage & License
- Based on `tiadiff/VIctory-NVIDIA-LowStutter` (`trustno1-coder/VIctory-NVIDIA` / `Marvisak/VIctory`)
- License: **GPL-3.0** (zero copyrighted game assets; passes `cargo xtask policy`)

### Key Original Contributions
1. **Native Rust DXGI 8GB VRAM-Guard (`adapter_vram_mb` + `apply_8gb_vram_guard` + `--vram-8gb`):**
   - Automatically detects `<= 8 GB` GPUs via DXGI and applies a verified VRAM budget + texture ceiling + 2.5s eviction sweep (`VRAM=5800 MB`, `Tex=2200 MB`, `Room=52%`, `Sweep=2500 ms`, `DLSS 4 Preset K`), eliminating `out of VRAM (39)` stalls and keeping DLSS Super Resolution at **100% success rate (`276/276s`)** on 8 GB cards without removing shadows, foliage, or lighting.
   - Includes unit tests (`cargo test --locked -p victory --bin victory`) and warnings for known 8 GB footguns (`VICTORY_WC_BAR=1`, `VICTORY_CARD_BUFFERS_MIN_MB`).
2. **Built-in Autonomous Bot Explorer & Scientific A/B Auto-Tuner (`tools/moises-autotuner/`):**
   - Uses native `VICTORY_KEYS_FILE` to autonomously navigate menus, roam open-world streets on deterministic 360° routes, log `nvidia-smi` + frame telemetry into JSON, and warm discovered pipelines (`warm --used`).

### Verified Benchmark Evidence (RTX 5060 8 GB + ReBAR + Ryzen 7 5700X, Windows 10)
- **Baseline (`ROOM=80%`):** `9.05` Base FPS, `7860 MB` VRAM, `524` VRAM errors, `57%` >100 ms stutters
- **MoisesVI Default 8GB (`720p DLSS 4 Quality Preset K + FG 3x`):** **`21.24` Base FPS avg (`23.4` median / `26.2` max → `~64–70 FPS` FG 3x)**, **`1.0 ms` GPU**, **`6719 MB` VRAM**, **`0` VRAM errors**, **`100%` DLSS success**, **`10.3%` >100 ms stutters** in a 4.5-minute continuous open-world endurance run.

### Unedited Video Proof
<Paste your YouTube / Streamable / GitHub clip link showing F3 overlay in open-world gameplay here>
```
