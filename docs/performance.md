# Performance notes

Reference PC: Windows 11, Ryzen 7 5800X, RTX 4060 8 GB (PCIe 4.0 ×8), 32 GB RAM, NVMe.
Profile: Xbox Series S. Scene: the prologue's first interior, ~4,500 draws per frame.

## Best measured so far

Median **139 ms/frame (7.2 fps)**, p90 181 ms, 5-minute run, no errors, with the recommended
switches from the README plus the ambient light and shadow fixes.

## One frame, by part (~135 ms)

Parts overlap, so they do not add up exactly to the frame.

| Part | ms/frame | What it is |
|------|----------|------------|
| Preparing submissions (CPU) | ~66 | copying console memory the title changed to the card (~30 ms, ~108 MB), descriptor sync (~15), textures (~6), rest |
| Copy-back | ~36 | shader writes found on the card and copied back to console memory (~50 MB) |
| Full waits for the card | ~30–35 | the title touches memory a shader just wrote (~20) or reads it (~11–16) |
| Card work | ~33–46 | the title's draws plus the layer's own copy/compare passes |

The card is busy about 68 % of the frame: the CPU side, keeping the emulated unified memory
coherent, is the bottleneck. Raw bandwidth is not (160 MB at ~16 GB/s is ~10 ms).

## Measured and not adopted

| Switch | Result |
|--------|--------|
| `VICTORY_MERGE_SCATTER=1` | removes "changed under shader writes" waits, but read waits and preparation grow: 214 vs 150 ms |
| `VICTORY_CARD_HASH64` + `VICTORY_QUICK_FIND` | 188 vs 164–169 ms |
| `VICTORY_HEAP_SYNC_DRAWS=1` | 158 vs 164–169 ms — inside the noise |
| `VICTORY_FRAME_SCALE` | no gain |

## How to measure

Alternate base and change at least twice each, same scene, same switches otherwise; report median
and p90 of the world frames (frames with >300 draws), the count of frames over 1 s and the card's
busy share. Do not measure while anything else compiles: it moved results by 20–30 ms here.
