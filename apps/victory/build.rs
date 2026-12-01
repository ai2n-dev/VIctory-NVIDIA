//! Link settings and compile-time runtime identity.

use std::{path::Path, process::Command};

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("--no-optional-locks").arg("-C").arg(dir)
        .args(args).output().ok()?;
    if !out.status.success() { return None; }
    String::from_utf8(out.stdout).ok()
}

fn identity() {
    let here = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    println!("cargo:rerun-if-changed=build.rs");
    let root = git(&here, &["rev-parse", "--show-toplevel"])
        .map(|s| std::path::PathBuf::from(s.trim()));
    let mut sha = "unknown".to_owned();
    let mut tree = "unknown".to_owned();
    let mut state = "unknown";
    let mut branch = "unknown".to_owned();
    if let Some(root) = root.as_ref() {
        // Cargo must rerun when HEAD moves, even for a commit changing
        // another crate or an empty commit. Resolve actual Git paths so
        // linked worktrees and packed refs also work.
        for name in ["HEAD", "index", "refs", "packed-refs"] {
            if let Some(path) = git(root, &["rev-parse", "--path-format=absolute", "--git-path", name]) {
                let path = Path::new(path.trim());
                if path.exists() {
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            }
        }
        if let Some(files) = git(root, &["ls-files", "-z"]) {
            for path in files.split('\0').filter(|p| !p.is_empty()) {
                if !path.contains(['\n', '\r']) {
                    println!("cargo:rerun-if-changed={}", root.join(path).display());
                }
            }
        }
        let oid = |s: String| {
            let s = s.trim();
            if (s.len() == 40 || s.len() == 64) && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                s.to_owned()
            } else {
                "unknown".to_owned()
            }
        };
        sha = git(root, &["rev-parse", "HEAD"]).map(oid).unwrap_or(sha);
        tree = git(root, &["rev-parse", "HEAD^{tree}"]).map(oid).unwrap_or(tree);
        branch = git(root, &["symbolic-ref", "--quiet", "--short", "HEAD"])
            .map(|s| s.trim().to_owned()).unwrap_or_else(|| "detached-or-unknown".into());
        // Explicitly distinguish tracked modifications from a clean HEAD.
        // Untracked/ignored files and external toolchains are not attested.
        state = match git(root, &["status", "--porcelain", "--untracked-files=no"]) {
            Some(s) if s.is_empty() && sha != "unknown" => "tracked-clean",
            Some(_) if sha != "unknown" => "tracked-dirty",
            _ => "unknown",
        };
    }
    for (key, value) in [
        ("VICTORY_BUILD_GIT_SHA", sha),
        ("VICTORY_BUILD_GIT_TREE", tree),
        ("VICTORY_BUILD_GIT_BRANCH", branch),
        ("VICTORY_BUILD_SOURCE_STATE", state.into()),
        ("VICTORY_BUILD_PROFILE", std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into())),
        ("VICTORY_BUILD_TARGET", std::env::var("TARGET").unwrap_or_else(|_| "unknown".into())),
    ] {
        println!("cargo:rustc-env={key}={value}");
    }
}

fn main() {
    identity();
    // Threads created without a stack size take the executable's default.
    // Reserve 4 MiB rather than MSVC's 1 MiB so host drivers compiling large
    // shaders do not overflow, without burning ~555 MiB of `< 4 GiB` virtual
    // address space across 37+ threads like 16 MiB did (blocks 32-bit title
    // reservations on Windows + NVIDIA).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:4194304");
    }
}
