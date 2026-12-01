//! Runtime identity is embedded in the executable, not supplied by START.cmd.
//! The title's separate "build" hash is not the runtime Git revision.

use std::io::{Read, Write};
use anyhow::{Context, Result};

pub(crate) fn print() -> Result<()> {
    let path = std::env::current_exe().context("locating running victory executable")?;
    let mut file = std::fs::File::open(&path).context("reading victory executable identity")?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 { break; }
        hasher.update(&buf[..n]);
    }
    println!("runtime_build=OUR ai2n-dev/VIctory-NVIDIA");
    println!("runtime_commit={}", env!("VICTORY_BUILD_GIT_SHA"));
    println!("runtime_tree={}", env!("VICTORY_BUILD_GIT_TREE"));
    println!("runtime_branch={}", env!("VICTORY_BUILD_GIT_BRANCH"));
    println!("runtime_source={}", env!("VICTORY_BUILD_SOURCE_STATE"));
    println!("runtime_version={}", env!("CARGO_PKG_VERSION"));
    println!("runtime_profile={} target={} diagnostics={} mimalloc={}",
        env!("VICTORY_BUILD_PROFILE"), env!("VICTORY_BUILD_TARGET"),
        cfg!(feature = "diagnostics"), cfg!(feature = "mimalloc"));
    println!("runtime_exe={}", path.display());
    println!("runtime_exe_blake3={}", hasher.finalize().to_hex());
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
        "VICTORY_FRAME_LOG", "VICTORY_PROFILE", "VICTORY_FRAMEGEN_FRAMES",
    ] {
        match std::env::var(key) {
            Ok(value) => println!("runtime_setting {key}={value:?}"),
            Err(_) => println!("runtime_setting {key}=<default>"),
        }
    }
    let _ = std::io::stdout().flush();
}
