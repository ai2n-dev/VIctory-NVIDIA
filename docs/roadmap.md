# Roadmap

Goal: a stable, good-looking prologue at **15 fps (66 ms/frame)** on an RTX 4060 8 GB with the
Series S profile. Today: ~140 ms.

## 1. Port the latest fxceless work

Texture uploads on their own thread (`VICTORY_HEAP_WORKER`, +40 % world fps reported on an RTX
4070), the lookup cache (`VICTORY_LOOKUP_CACHE`, ~14 ms/frame), a built-in frame capture
(`VICTORY_SHOT`), constant-buffer and render-target fixes, richer device-removal reports.

## 2. Page ownership (lazy copy-back)

Shader writes are copied back every frame in case the CPU reads them; on another fork's
measurements ~60 % of that is never read. Plan: pages written by the card stay protected and are
fetched only on the first CPU touch (with neighbours, and an eager fallback for hot pieces), as
RPCS3 and Xenia do. Applies first to section-view memory, where the layer already has its own view.
Expected: 135–150 → 120–135 ms.

## 3. CPU/GPU overlap

What blocks overlap today are the full waits with no work in flight. Removing them, then splitting
submission into prepare/send stages on two threads, leaves the frame at `max(CPU, card)` ≈
85–100 ms with the card >90 % busy.

## 4. Faster start-up

One DirectStorage file handle per worker thread, the queue auto-submit fix, memory mapping on
worker threads, and the pipeline library warmed during the intro so the first minute has no
1–6 s frames.

## 5. Image

The three compute shaders that still do not translate (glass transmission prefilter and two VFX
passes share LDS across waves with barriers in divergent branches); hair stipple; texture residency
on 8 GB cards.

## Beyond

Realistic after 1–3: 80–90 ms (11–12 fps). Reaching 66 ms also needs the layer's own card passes
(~39 ms of ~94 ms card time) cut down. Resizable BAR (GPU upload heaps) can trim the CPU→GPU copies.
