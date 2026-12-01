//! Local, demand-driven pipeline recipe book. No title data enters the repository.
//! A bounded CPU writer records complete, pointer-free recipes independently of
//! compilation success. Offline PSO creation is an explicit, gated test only.
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::{Arc, OnceLock, mpsc::{SyncSender, sync_channel}};
use super::{Shader, host::GraphicsState, make::Pending};

const MAGIC: &[u8; 4] = b"VPR1";
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];
const MAX_SHADER: usize = 16 * 1024 * 1024;
const MAX_RECIPE: usize = 64 * 1024;

pub(super) struct Capture {
    bytes: Vec<u8>,
    shaders: Vec<Arc<Shader>>,
}

impl Capture {
    pub(super) fn new(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> Option<Self> {
        if shaders.is_empty() || shaders.len() > 8 { return None; }
        let mut bytes = MAGIC.to_vec();
        bytes.push(shaders.len() as u8);
        for s in shaders {
            if s.container.is_empty() || s.container.len() > MAX_SHADER { return None; }
            bytes.push(STAGES.iter().position(|&stage| stage == s.stage)? as u8);
            bytes.extend_from_slice(blake3::hash(&s.container).as_bytes());
        }
        bytes.push(u8::from(graphics.is_some()));
        if let Some(g) = graphics { g.encode_recipe(&mut bytes)?; }
        (bytes.len() <= MAX_RECIPE).then(|| Self { bytes, shaders: shaders.to_vec() })
    }

    fn write(&self, dir: &Path) -> std::io::Result<()> {
        // Publish shader blobs first, so a visible recipe never references
        // a partially written shader. Identical shaders share one file.
        for s in &self.shaders {
            let hash = blake3::hash(&s.container);
            let path = dir.join("shaders").join(format!("{hash}.dxbc"));
            if !path.exists() { super::library::write_atomically(&path, &s.container)?; }
        }
        let path = dir.join("recipes").join(format!("{}.pso", blake3::hash(&self.bytes)));
        if !path.exists() { super::library::write_atomically(&path, &self.bytes)?; }
        Ok(())
    }
}

fn writer() -> Option<&'static SyncSender<Capture>> {
    static WRITER: OnceLock<Option<SyncSender<Capture>>> = OnceLock::new();
    WRITER.get_or_init(|| {
        if cfg!(test) || std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "0") { return None; }
        let dir = super::library::folder()?.join("book-v1");
        let (tx, rx) = sync_channel::<Capture>(512);
        std::thread::Builder::new().name("victory-recipe-book".into()).spawn(move || {
            if let Err(e) = std::fs::create_dir_all(dir.join("shaders"))
                .and_then(|()| std::fs::create_dir_all(dir.join("recipes"))) {
                tracing::warn!(error = %e, "pipeline book unavailable");
                return;
            }
            let mut written = 0u64;
            while let Ok(capture) = rx.recv() {
                match capture.write(&dir) {
                    Ok(()) => {
                        written += 1;
                        if written == 1 || written % 256 == 0 {
                            tracing::info!(written, path = %dir.display(), "pipeline recipe book");
                        }
                    }
                    Err(e) => { tracing::warn!(error = %e, "pipeline recipe write failed"); }
                }
            }
        }).ok()?;
        Some(tx)
    }).as_ref()
}

// Full queue: retry on later demand rather than blocking a rendering thread.
pub(super) fn record(p: &Arc<Pending>) -> bool {
    let Some(w) = writer() else { return true; };
    let Some(c) = p.recipe() else { return true; };
    match w.try_send(c) {
        Ok(()) => true,
        Err(std::sync::mpsc::TrySendError::Full(_)) => false,
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
            tracing::warn!("pipeline recipe writer stopped");
            true
        }
    }
}

#[cfg(test)]
fn read_recipe(dir: &Path, path: &Path) -> anyhow::Result<(Vec<Arc<Shader>>, Option<GraphicsState>)> {
    use anyhow::{Context, ensure};
    ensure!(std::fs::metadata(path)?.len() <= MAX_RECIPE as u64, "oversized recipe");
    let bytes = std::fs::read(path)?;
    let name = blake3::hash(&bytes).to_hex().to_string();
    ensure!(path.file_stem().and_then(|s| s.to_str()) == Some(name.as_str()), "recipe hash mismatch");
    let mut rest = bytes.strip_prefix(MAGIC).context("unknown recipe format")?;
    let (&count, next) = rest.split_first().context("missing stage count")?;
    rest = next;
    ensure!((1..=8).contains(&count), "invalid stage count");
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (header, next) = rest.split_first_chunk::<33>().context("short stage")?;
        rest = next;
        let stage = *STAGES.get(usize::from(header[0])).context("unknown stage")?;
        let hash = blake3::Hash::from_bytes(header[1..].try_into()?);
        let path = dir.join("shaders").join(format!("{hash}.dxbc"));
        ensure!(std::fs::metadata(&path)?.len() <= MAX_SHADER as u64, "oversized shader");
        let code = std::fs::read(path)?;
        ensure!(blake3::hash(&code) == hash, "shader hash mismatch");
        shaders.push(super::shader(stage, &code));
    }
    let (&kind, rest) = rest.split_first().context("missing graphics state")?;
    let graphics = match kind {
        0 if rest.is_empty() => None,
        1 => Some(GraphicsState::decode_recipe(rest).context("invalid graphics state")?),
        _ => anyhow::bail!("invalid recipe graphics marker"),
    };
    Ok((shaders, graphics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::host::HostPipeline;

    #[test]
    fn graphics_recipe_roundtrip() {
        let g = GraphicsState::default();
        let mut data = Vec::new();
        g.encode_recipe(&mut data).unwrap();
        let decoded = GraphicsState::decode_recipe(&data).unwrap();
        assert_eq!(g.describe(), decoded.describe());
        data.push(0);
        assert!(GraphicsState::decode_recipe(&data).is_none());
    }

    #[test]
    fn recipe_roundtrip_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        for d in ["recipes", "shaders"] { std::fs::create_dir(dir.path().join(d)).unwrap(); }
        let shader = super::super::shader("compute", b"synthetic recipe shader");
        let c = Capture::new(&[shader], None).unwrap();
        c.write(dir.path()).unwrap();
        let path = dir.path().join("recipes").join(format!("{}.pso", blake3::hash(&c.bytes)));
        let (shaders, graphics) = read_recipe(dir.path(), &path).unwrap();
        assert_eq!(shaders[0].container, b"synthetic recipe shader");
        assert!(graphics.is_none());
        std::fs::write(&path, b"corrupt").unwrap();
        assert!(read_recipe(dir.path(), &path).is_err());
    }

    // No normal test run creates a GPU device here. Explicit opt-in, existing
    // gpu-gate supervision, one bounded batch, no dispatch and no title launch.
    #[test]
    fn warm_recorded_pipelines() -> anyhow::Result<()> {
        if std::env::var_os("VICTORY_WARM_BOOK").is_none_or(|v| v != "1") { return Ok(()); }
        anyhow::ensure!(std::env::var_os("VICTORY_LAST_OP_FILE").is_some_and(|v| !v.is_empty()), "use cargo xtask gpu-gate run");
        let cfg = victory_core::Config::load()?;
        let shader_dir = cfg.cache_subdir("shaders")?;
        let pipeline_dir = shader_dir.with_file_name("pipelines");
        let dir = pipeline_dir.join("book-v1");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir.join("recipes"))?
            .filter_map(Result::ok).map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|v| v == "pso")).collect();
        paths.sort();
        let offset = std::env::var("VICTORY_WARM_OFFSET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let limit = std::env::var("VICTORY_WARM_LIMIT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).clamp(1, 1024);
        anyhow::ensure!(offset < paths.len(), "no recipes in requested range");
        super::super::library::use_pipeline_cache(pipeline_dir);
        crate::shader_cache::open_shader_cache(shader_dir)?;
        let host = crate::host::host().ok_or_else(|| anyhow::anyhow!("no host GPU"))?;
        crate::descriptor::host::clamp_shader_indices(&host.device);
        let started = std::time::Instant::now();
        let mut ready = 0;
        let mut refused = 0;
        for path in paths.iter().skip(offset).take(limit) {
            let (shaders, graphics) = read_recipe(&dir, path)?;
            eprintln!("warm recipe {}", path.display());
            crate::preflight::record_last_op(format_args!("warm_recipe:{}", path.display()));
            if HostPipeline::new(&shaders, graphics.as_ref()).is_some() { ready += 1; } else { refused += 1; }
            // Do not serialise hundreds of MiB of library data per PSO.
            // Keep the gate's external timeout; stop requesting new PSOs
            // after a bounded interval and publish the completed batch.
            if (ready + refused) % 32 == 0 { super::super::library::save(false); }
            if started.elapsed() >= std::time::Duration::from_secs(60) { break; }
        }
        super::super::library::save(true);
        let (hits, misses) = crate::shader_cache::counts();
        eprintln!("warm: ready={ready} refused={refused} shader_hits={hits} shader_misses={misses} pso_loaded={} pso_created={} total={} next={} elapsed_ms={}", super::super::library::LOADED.load(std::sync::atomic::Ordering::Relaxed), super::super::library::MADE.load(std::sync::atomic::Ordering::Relaxed), paths.len(), offset + ready + refused, started.elapsed().as_millis());
        anyhow::ensure!(refused == 0, "one or more recipes refused");
        Ok(())
    }
}
