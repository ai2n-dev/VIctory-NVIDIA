<p align="center">
  <img src="branding/logo-mark.png" alt="Mandy Port logo" width="160">
</p>

<h1 align="center">Mandy Port</h1>

<p align="center">
  <b>Run an Xbox Series title natively on a Windows PC — tuned for mid-range 8 GB graphics cards.</b><br>
  A performance- and image-focused fork of <a href="https://github.com/Marvisak/VIctory">VIctory</a>.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-AA2E8F"></a>
  <img alt="Platform: Windows 10/11 x64" src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-471574">
  <img alt="Status: work in progress" src="https://img.shields.io/badge/status-work%20in%20progress-F84C6D">
  <a href="README.es.md"><img alt="Leer en español" src="https://img.shields.io/badge/leer-en%20espa%C3%B1ol-FEAC7F"></a>
</p>

---

> **No game files, code or assets are included, and none ever will be.** You need your own,
> legally obtained copy of the game. Mandy Port is not affiliated with, endorsed by or connected to
> the game's developer or publisher, nor to Microsoft. All trademarks belong to their owners.

## What it is

Mandy Port is a compatibility layer: the title's own x86-64 code runs natively inside the process,
while the console's system services, its Direct3D 12.X graphics and its unified CPU/GPU memory are
provided on top of Windows and a regular PC graphics card. Console GPU shaders (RDNA 2 / GFX10) are
recompiled to DXIL and cached.

Upstream VIctory and its forks are developed and measured mostly on 12 GB+ cards. Mandy Port
targets the opposite end: **an RTX 4060 with 8 GB of video memory and a Ryzen 7 5800X**, using the
lighter **Xbox Series S profile**, with the goal of a stable, good-looking prologue at a playable
frame rate.

## Status

Measured on Windows 11, Ryzen 7 5800X, RTX 4060 8 GB, 32 GB RAM, NVMe, Series S profile.

| Area | State |
|------|-------|
| Boot, intro, logos, loading screens | ✅ Shown — both presentation planes (3D + 4K UI) are composited |
| Prologue (first interior) | ✅ Loads and plays; interiors lit by an ambient stand-in for ray-traced light |
| Time to world | ~62–69 s from launch |
| Frame rate in the world | **~7 fps** (135–150 ms/frame median) — the target is 15 fps |
| Stability | 5-minute sessions run without errors; one device removal seen in a long test day |
| Known image issues | Grainy glass, stippled hair edges, some black surfaces from textures not yet resident |

Where the time goes (one frame, ~135 ms): about 66 ms preparing GPU submissions on the CPU
(copying changed console memory to the card, descriptor sync, textures), ~36 ms copying shader
writes back to console memory, ~30 ms of full waits for the card, while the card itself is busy
only ~68 % of the frame. The bottleneck is keeping the emulated unified memory coherent, not
drawing. See [docs/performance.md](docs/performance.md).

## What Mandy Port adds

- **Both presentation planes** of the console's present: the intro, logos and loading art are
  visible instead of a black screen.
- **Ambient light where no rays run** and an exact translation of a shadow shader that left
  16×16 px blocks, so interiors are readable.
- **Texture memory sized for 8 GB cards**: room kept for render targets scales with the card's
  budget, and idle textures are kept while there is room (no more surfaces vanishing when the
  camera turns).
- **Submission-thread work**: batched validation, card-side hashing, merged copies, fewer full
  waits — each behind a `VICTORY_*` switch so it can be measured on and off.
- **Faster start-up**: a DirectStorage file handle per worker thread and reads that start only at
  the title's submit (also a correctness fix) — world ~66 s instead of ~71 s.
- **The latest fxceless work merged**: a lookup cache for host copies (on by default, ~8–15 ms a
  frame), texture uploads on their own thread (`VICTORY_HEAP_WORKER`, off), a built-in frame
  capture (`VICTORY_SHOT`), constant-buffer and render-target fixes, richer device-removal reports.
- Ports of the best measured work from other forks (fxceless, avatarmanz, Steenax6, Belobug and
  others) — see [CREDITS.md](CREDITS.md).

## Requirements

- Windows 10/11 x64, a CPU with AVX2
- A Direct3D 12 GPU with shader model 6.6 and mesh shaders (tested: RTX 4060 8 GB)
- 32 GB RAM recommended; the title needs several GiB of available commit at start-up
  (if `crashes.log` reports Windows error 1455, enlarge the paging file)
- Rust, the version pinned in [`rust-toolchain.toml`](rust-toolchain.toml)
- Optional: **Resizable BAR** enabled in the BIOS, for direct CPU writes into video memory

## Getting started

```powershell
git clone https://github.com/bolado-dev/mandy-port
cd mandy-port
cargo xtask install-hooks                # asset-policy check on every commit
copy victory.example.toml victory.toml   # then set your paths (outside the repo)
cargo test --workspace                   # needs no game data
cargo run -p victory -- config           # check your paths
```

Build and run (the binary keeps the upstream name, `victory.exe`, so upstream fixes merge cleanly):

```powershell
cargo build --release -p victory
target\release\victory.exe run <game dir>\<the title's exe> --execute --console series-s
```

The first launch translates and caches every shader (about 5 minutes on 4 threads with
`victory translate ... --warm all`); later launches reuse the cache. The window caption shows the
frame rate.

Input: XInput pads. With none connected, the keyboard acts as a pad while the window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

## Recommended settings for 8 GB cards

These switches are the set measured as fastest on the reference PC (set them in the environment
before launching):

```powershell
$env:VICTORY_TEXTURE_NO_WAIT='1';  $env:VICTORY_ASYNC_SUBMIT='1';  $env:VICTORY_QUEUE2='1'
$env:VICTORY_INDIRECT_BATCH='1';   $env:VICTORY_COPY_FAST='1';     $env:VICTORY_REFRESH_EDGES='1'
$env:VICTORY_WATCH_4K='1';         $env:VICTORY_GUARD_CACHE='1';   $env:VICTORY_ALIAS_BACK='1'
$env:VICTORY_GUARD_WALK='1';       $env:VICTORY_MERGE_RUNS='4096'; $env:VICTORY_HEAP_SYNC_BATCH='1'
```

Everything new is off by default unless measured to be both correct and faster; each change
documents its switch in the code and in [docs/fork-history.md](docs/fork-history.md).

## Commands

```
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--validate] [--pipelines] [--list] [--jobs N] [--warm all]
victory run <exe> [--execute] [--console series-x|series-s] [-- <title arguments>]
victory config
```

Logging: `VICTORY_LOG=victory_loader=trace,info` (a release build logs info and above).

## Roadmap

1. **Textures on 8 GB cards** (in testing) — least-recently-used eviction with hysteresis, the
   small mip levels kept resident so a texture let go shows blurry instead of black, reserved card
   memory handed back after loading.
2. **Page ownership** — shader writes the CPU never reads stop being copied back every frame
   (guarded pages, fetched on first touch, as RPCS3 and Xenia do).
3. **CPU/GPU overlap** — prepare frame N+1 while the card runs frame N; card busy from ~68 % to >90 %.
4. **Faster start-up** — parallel DirectStorage reads, pipeline library warmed during the intro.
5. The three compute shaders that still do not translate (glass prefilter, two VFX passes).

Realistic target after 1–3: 80–90 ms per frame (11–12 fps); 15 fps also needs lighter
layer-side GPU passes. Details: [docs/roadmap.md](docs/roadmap.md).

## Repository layout

| Path | What |
|------|------|
| `apps/victory` | the command-line front end (`victory.exe`) |
| `crates/victory-loader`, `victory-pe` | loading the title's executable and modules |
| `crates/victory-hle` | the console's system services, high-level emulated |
| `crates/victory-gpu` | Direct3D 12.X on host D3D12, unified memory, textures, presentation |
| `crates/victory-shader` | GFX10 → DXIL shader recompiler |
| `crates/victory-pipeline` | pipeline creation and the on-disk pipeline library |
| `crates/victory-formats`, `victory-game`, `victory-core` | file formats, title glue, shared code |
| `docs/` | architecture, performance notes, roadmap, fork history |
| `tests/`, `xtask/` | integration tests, repo tooling (asset policy) |

## Contributing

Issues and pull requests are welcome — read [CONTRIBUTING.md](CONTRIBUTING.md) first. The one hard
rule: **never attach or commit game data**, not even small dumps or screenshots of copyrighted
assets in tests.

## Credits

Mandy Port stands on the work of [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and its
contributors, and of the fork authors listed in [CREDITS.md](CREDITS.md). Developed with
[Claude Code](https://claude.com/claude-code).

## License

[GPL-3.0-or-later](LICENSE), the same as upstream VIctory. Any distributed build must come with its
source.
