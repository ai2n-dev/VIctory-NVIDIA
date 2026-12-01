//! Runtime identity is embedded in the executable, not supplied by START.cmd.
//! The title's separate "build" hash is not the runtime Git revision.

use std::io::{Read, Write};
use anyhow::{Context, Result};

static IDENTITY: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn identity() -> Result<&'static str> {
    if let Some(identity) = IDENTITY.get() {
        return Ok(identity);
    }
    let path = std::env::current_exe().context("locating running victory executable")?;
    let mut file = std::fs::File::open(&path).context("reading victory executable identity")?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 { break; }
        hasher.update(&buf[..n]);
    }
    let identity = format!(
        "runtime_build=OUR ai2n-dev/VIctory-NVIDIA\nruntime_commit={}\nruntime_tree={}\nruntime_branch={}\nruntime_source={}\nruntime_version={}\nruntime_profile={} target={} diagnostics={} mimalloc={}\nruntime_exe={}\nruntime_exe_blake3={}",
        env!("VICTORY_BUILD_GIT_SHA"), env!("VICTORY_BUILD_GIT_TREE"),
        env!("VICTORY_BUILD_GIT_BRANCH"), env!("VICTORY_BUILD_SOURCE_STATE"),
        env!("CARGO_PKG_VERSION"), env!("VICTORY_BUILD_PROFILE"), env!("VICTORY_BUILD_TARGET"),
        cfg!(feature = "diagnostics"), cfg!(feature = "mimalloc"), path.display(),
        hasher.finalize().to_hex());
    Ok(IDENTITY.get_or_init(|| identity).as_str())
}

pub(crate) fn print() -> Result<()> {
    println!("{}", identity()?);
    std::io::stdout().flush()?;
    Ok(())
}

/// Record requested overrides, not inferred effective device capabilities.
/// Only known runtime tuning variables, never dump arbitrary environment.
pub(crate) fn print_run_settings() {
    for key in [
        "VICTORY_ADAPTER", "VICTORY_D3D12_ADAPTER", "VICTORY_D3D12_DEBUG",
        "VICTORY_UNIFIED_MEMORY", "VICTORY_UM_DIRECT_MB",
        "VICTORY_PIPELINE_RESERVE_WORKER", "VICTORY_PIPELINE_WAIT_ONCE",
        "VICTORY_PIPELINE_WAIT_MS", "VICTORY_PIPELINE_WORKERS",
        "VICTORY_LIBRARY_STORE_LATER", "VICTORY_LIBRARY_SAVE_S",
        "VICTORY_ASYNC_SUBMIT", "VICTORY_ASYNC_CARD_COMPARE", "VICTORY_REAPER",
        "VICTORY_RETIRE_LEAN", "VICTORY_PARALLEL_FILLS", "VICTORY_PARALLEL_REFRESH",
        "VICTORY_PARALLEL_SNAPSHOTS", "VICTORY_PARALLEL_DENSE_COMPARE",
        "VICTORY_FPS", "VICTORY_FRAME_LOG", "VICTORY_PROFILE", "VICTORY_FRAMEGEN_FRAMES",
        "VICTORY_DYNAMIC_SLOTS", "VICTORY_LEAVE_OUT", "VICTORY_SHADER_CACHE_DIR",
    ] {
        match std::env::var(key) {
            Ok(value) => println!("runtime_setting {key}={value:?}"),
            Err(_) => println!("runtime_setting {key}=<default>"),
        }
    }
    let _ = std::io::stdout().flush();
}
