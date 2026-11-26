# Contributing to Mandy Port

Thanks for helping. A few rules keep the project legal, measurable and easy to merge with upstream.

## Never commit game data

No executables, archives, shaders, textures, audio, video, dumps or screenshots of the game's
copyrighted assets — not in code, tests, issues or pull requests. `cargo xtask install-hooks`
installs a pre-commit check that enforces the asset policy ([docs/asset-policy.md](docs/asset-policy.md)).
Logs must be scrubbed of personal paths before sharing.

## Every change is measurable

- New behaviour goes behind a `VICTORY_*` environment switch, **off by default**, until it is shown
  to be both correct and faster. Document the switch where it is read.
- Report measurements as median and p90 ms/frame over at least two alternating runs (base vs
  change), with the GPU, the console profile (`series-s`/`series-x`) and the switches used.
- Say what a failure would look like on screen (flicker, black surface, device removal).

## Code

- `cargo fmt`, `cargo clippy --workspace`, `cargo test --workspace` must pass. GPU tests run on
  WARP; run the `victory-gpu` tests one at a time (`-- --test-threads=1`).
- Keep crate and binary names (`victory-*`, `victory.exe`) — it keeps upstream merges cheap.
- A change to `crates/victory-shader` invalidates the shader cache: mention it in the PR.

## Pull requests

Keep them focused, explain the why, link measurements, and credit any code taken from another
fork (author, repository, commit) in the PR and in [CREDITS.md](CREDITS.md).
