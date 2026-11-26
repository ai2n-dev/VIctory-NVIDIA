# Credits

Mandy Port is licensed GPL-3.0-or-later and keeps the full history of the projects it builds on.
Commit authors are preserved in `git log`.

## Base

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its contributors — the loader,
  the runtime services, the Direct3D 12 back end and the shader recompiler. Everything here starts
  from it.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — the fork Mandy Port branched
  from: the submission thread, card-side copies, frame log and many fixes. Its history is kept below
  this fork's commits. Its notes are preserved in [docs/fork-history.md](docs/fork-history.md).

## Code ported from other forks

| Source | What was taken |
|--------|----------------|
| [avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX) | descriptor heap sync per draw, 64-bit card hash, quick lookup (behind switches) |
| [Steenax6/VIctory-NVID](https://github.com/Steenax6/VIctory-NVID) | ambient light stand-in where no rays run (`6e133159`) |
| [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD) | the ambient stand-in's origin, tint and corner shading |
| [myokex/victory-amd](https://github.com/myokex/victory-amd) | the guard over every view of a memory page (`c6dc4d8`, adapting work by Spexivus, joroyt and tightfall) |
| Joshua Odom | the read-beside fix for kernel reads into title memory (`10ea38e`) |

## Studied for ideas

[DexNom/VIctory](https://github.com/DexNom/VIctory),
[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY),
[NitricAcidDev/VIctory-Omega-Fork](https://github.com/NitricAcidDev/VIctory-Omega-Fork) and
[XCL](https://github.com/ivall/xcl) (GPL-2.0-only; used only as a behavioural reference — nothing
was copied). Techniques from RPCS3, Xenia, shadPS4, DXVK and VKD3D-Proton informed the memory and
submission work.

## Tools

Developed with [Claude Code](https://claude.com/claude-code). Logo: Mandy Port artwork.
