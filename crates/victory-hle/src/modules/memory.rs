//! The host's memory calls, for the title, through wrappers that tell the
//! GPU side which title memory may show something else once they return
//! (`victory_gpu::guard_cache`, `VICTORY_GUARD_CACHE=1`).
//!
//! The title imports `VirtualAlloc`, `VirtualFree` and `VirtualQueryEx`
//! from `api-ms-win-core-memory-l1-1-0.dll` (nothing NT-level, no
//! `VirtualProtect`, no `MapViewOfFile*`), and its other images none of
//! them; everything else here can only be reached with `GetProcAddress`,
//! which looks host modules up in the registry first
//! (`kernel::host_override`). These are every call of the host's that can
//! commit, map, reshape or free memory at an address the caller names:
//! the reservations, commits, frees and views of kernelbase and the NT
//! calls under them. A query or a protection change cannot commit
//! anything and stays the host's.
//!
//! Without the switch nothing here is bound: [`module`] is not in the
//! registry, and the title gets the host's own functions, as before.
//! Each wrapper calls the host's function with the title's arguments,
//! keeps its result and last error, and tells the GPU side after it
//! returned (an answer the guards keep before the change is let go then;
//! one they ask for after it sees the change).

#![allow(non_snake_case)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{GetLastError, HANDLE, SetLastError};

use crate::{HleExport, HleModule};

const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
const MEM_RELEASE: u32 = 0x8000;

/// The host's function `name` of `dll` as `T` (a function pointer type),
/// looked up once; `None` if the host has none.
fn host<T: Copy>(at: &OnceLock<usize>, dll: &str, name: &str) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    let at = *at.get_or_init(|| crate::host::function(dll, name).unwrap_or(0));
    // SAFETY: a non-zero address is the host's export of that name, whose
    // type the caller names.
    (at != 0).then(|| unsafe { std::mem::transmute_copy::<usize, T>(&at) })
}

/// Tells the GPU side, keeping the caller's last error.
fn tell(f: impl FnOnce()) {
    // SAFETY: plain thread state.
    let error = unsafe { GetLastError() };
    f();
    // SAFETY: as above.
    unsafe { SetLastError(error) };
}

/// `[at, at + len)` may show something else (`len` 0: not known).
fn changed(at: usize, len: usize) {
    tell(|| victory_gpu::title_memory_changed(at, if len == 0 { usize::MAX } else { len }));
}

/// `[at, at + len)` was freed or unmapped (`len` 0: not known).
fn released(at: usize, len: usize) {
    tell(|| victory_gpu::title_memory_released(at, (len != 0).then_some(len)));
}

/// A free call's flags: what it did to `[at, at + len)`.
fn freed(at: usize, len: usize, kind: u32) {
    if kind & MEM_RELEASE != 0 && kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        released(at, len);
    } else {
        changed(at, len);
    }
}

/// An unmap call's flags: a placeholder left behind is still reserved.
fn unmapped(at: usize, flags: u32) {
    if flags & MEM_PRESERVE_PLACEHOLDER != 0 {
        changed(at, 0);
    } else {
        released(at, 0);
    }
}

macro_rules! kernelbase {
    ($name:literal, $ty:ty) => {{
        static AT: OnceLock<usize> = OnceLock::new();
        host::<$ty>(&AT, "kernelbase.dll", $name)
    }};
}

macro_rules! ntdll {
    ($name:literal, $ty:ty) => {{
        static AT: OnceLock<usize> = OnceLock::new();
        host::<$ty>(&AT, "ntdll.dll", $name)
    }};
}

type Alloc = unsafe extern "system" fn(*mut c_void, usize, u32, u32) -> *mut c_void;
type AllocEx = unsafe extern "system" fn(HANDLE, *mut c_void, usize, u32, u32) -> *mut c_void;
type AllocExNuma = unsafe extern "system" fn(HANDLE, *mut c_void, usize, u32, u32, u32) -> *mut c_void;
type Alloc2 = unsafe extern "system" fn(HANDLE, *mut c_void, usize, u32, u32, *mut c_void, u32) -> *mut c_void;
type Free = unsafe extern "system" fn(*mut c_void, usize, u32) -> i32;
type FreeEx = unsafe extern "system" fn(HANDLE, *mut c_void, usize, u32) -> i32;
type MapEx = unsafe extern "system" fn(HANDLE, u32, u32, u32, usize, *mut c_void) -> *mut c_void;
type MapExNuma = unsafe extern "system" fn(HANDLE, u32, u32, u32, usize, *mut c_void, u32) -> *mut c_void;
type Map3 =
    unsafe extern "system" fn(HANDLE, HANDLE, *mut c_void, u64, usize, u32, u32, *mut c_void, u32) -> *mut c_void;
type MapNuma2 = unsafe extern "system" fn(HANDLE, HANDLE, u64, *mut c_void, usize, u32, u32, u32) -> *mut c_void;
type Unmap = unsafe extern "system" fn(*mut c_void) -> i32;
type UnmapEx = unsafe extern "system" fn(*mut c_void, u32) -> i32;
type Unmap2 = unsafe extern "system" fn(HANDLE, *mut c_void, u32) -> i32;
type NtAlloc = unsafe extern "system" fn(HANDLE, *mut *mut c_void, usize, *mut usize, u32, u32) -> i32;
type NtAllocEx = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32, u32, *mut c_void, u32) -> i32;
type NtFree = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32) -> i32;
type NtMap =
    unsafe extern "system" fn(HANDLE, HANDLE, *mut *mut c_void, usize, usize, *mut i64, *mut usize, u32, u32, u32) -> i32;
type NtMapEx =
    unsafe extern "system" fn(HANDLE, HANDLE, *mut *mut c_void, *mut i64, *mut usize, u32, u32, *mut c_void, u32) -> i32;
type NtUnmap = unsafe extern "system" fn(HANDLE, *mut c_void) -> i32;
type NtUnmapEx = unsafe extern "system" fn(HANDLE, *mut c_void, u32) -> i32;

/// What a call returns when the host has no such function (never bound:
/// [`module`] lists only what the host has).
const NONE: *mut c_void = std::ptr::null_mut();
const STATUS_PROCEDURE_NOT_FOUND: i32 = 0xC000_007Au32 as i32;

/// The address a call that allocated or mapped names, or the one it got.
fn place(asked: *mut c_void, got: *mut c_void) -> usize {
    if got.is_null() { asked as usize } else { got as usize }
}

pub extern "system" fn VirtualAlloc(at: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAlloc", Alloc) else { return NONE };
    // SAFETY: the title's call, as it made it.
    let got = unsafe { f(at, len, kind, protect) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualAllocFromApp(at: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAllocFromApp", Alloc) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(at, len, kind, protect) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualAllocEx(
    process: HANDLE,
    at: *mut c_void,
    len: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAllocEx", AllocEx) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(process, at, len, kind, protect) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualAllocExNuma(
    process: HANDLE,
    at: *mut c_void,
    len: usize,
    kind: u32,
    protect: u32,
    node: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAllocExNuma", AllocExNuma) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(process, at, len, kind, protect, node) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualAlloc2(
    process: HANDLE,
    at: *mut c_void,
    len: usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAlloc2", Alloc2) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(process, at, len, kind, protect, parameters, count) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualAlloc2FromApp(
    process: HANDLE,
    at: *mut c_void,
    len: usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("VirtualAlloc2FromApp", Alloc2) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(process, at, len, kind, protect, parameters, count) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn VirtualFree(at: *mut c_void, len: usize, kind: u32) -> i32 {
    let Some(f) = kernelbase!("VirtualFree", Free) else { return 0 };
    // SAFETY: as above.
    let ok = unsafe { f(at, len, kind) };
    freed(at as usize, len, kind);
    ok
}

pub extern "system" fn VirtualFreeEx(process: HANDLE, at: *mut c_void, len: usize, kind: u32) -> i32 {
    let Some(f) = kernelbase!("VirtualFreeEx", FreeEx) else { return 0 };
    // SAFETY: as above.
    let ok = unsafe { f(process, at, len, kind) };
    freed(at as usize, len, kind);
    ok
}

pub extern "system" fn MapViewOfFileEx(
    section: HANDLE,
    access: u32,
    high: u32,
    low: u32,
    len: usize,
    at: *mut c_void,
) -> *mut c_void {
    let Some(f) = kernelbase!("MapViewOfFileEx", MapEx) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(section, access, high, low, len, at) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn MapViewOfFileExNuma(
    section: HANDLE,
    access: u32,
    high: u32,
    low: u32,
    len: usize,
    at: *mut c_void,
    node: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("MapViewOfFileExNuma", MapExNuma) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(section, access, high, low, len, at, node) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn MapViewOfFile3(
    section: HANDLE,
    process: HANDLE,
    at: *mut c_void,
    offset: u64,
    len: usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("MapViewOfFile3", Map3) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(section, process, at, offset, len, kind, protect, parameters, count) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn MapViewOfFile3FromApp(
    section: HANDLE,
    process: HANDLE,
    at: *mut c_void,
    offset: u64,
    len: usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("MapViewOfFile3FromApp", Map3) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(section, process, at, offset, len, kind, protect, parameters, count) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn MapViewOfFileNuma2(
    section: HANDLE,
    process: HANDLE,
    offset: u64,
    at: *mut c_void,
    len: usize,
    kind: u32,
    protect: u32,
    node: u32,
) -> *mut c_void {
    let Some(f) = kernelbase!("MapViewOfFileNuma2", MapNuma2) else { return NONE };
    // SAFETY: as above.
    let got = unsafe { f(section, process, offset, at, len, kind, protect, node) };
    changed(place(at, got), len);
    got
}

pub extern "system" fn UnmapViewOfFile(at: *mut c_void) -> i32 {
    let Some(f) = kernelbase!("UnmapViewOfFile", Unmap) else { return 0 };
    // SAFETY: as above.
    let ok = unsafe { f(at) };
    unmapped(at as usize, 0);
    ok
}

pub extern "system" fn UnmapViewOfFileEx(at: *mut c_void, flags: u32) -> i32 {
    let Some(f) = kernelbase!("UnmapViewOfFileEx", UnmapEx) else { return 0 };
    // SAFETY: as above.
    let ok = unsafe { f(at, flags) };
    // (Its only flags say how to write back, never to keep a placeholder.)
    unmapped(at as usize, 0);
    ok
}

pub extern "system" fn UnmapViewOfFile2(process: HANDLE, at: *mut c_void, flags: u32) -> i32 {
    let Some(f) = kernelbase!("UnmapViewOfFile2", Unmap2) else { return 0 };
    // SAFETY: as above.
    let ok = unsafe { f(process, at, flags) };
    unmapped(at as usize, flags);
    ok
}

/// The base and size an NT call left in its in-out arguments.
///
/// # Safety
/// Both point at what the call wrote on success.
unsafe fn range_of(base: *mut *mut c_void, len: *mut usize) -> (usize, usize) {
    // SAFETY: the caller's.
    unsafe { (*base as usize, *len) }
}

pub extern "system" fn NtAllocateVirtualMemory(
    process: HANDLE,
    base: *mut *mut c_void,
    zero_bits: usize,
    len: *mut usize,
    kind: u32,
    protect: u32,
) -> i32 {
    let Some(f) = ntdll!("NtAllocateVirtualMemory", NtAlloc) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(process, base, zero_bits, len, kind, protect) };
    if status >= 0 {
        // SAFETY: written by the call that succeeded.
        let (at, n) = unsafe { range_of(base, len) };
        changed(at, n);
    }
    status
}

pub extern "system" fn NtAllocateVirtualMemoryEx(
    process: HANDLE,
    base: *mut *mut c_void,
    len: *mut usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> i32 {
    let Some(f) = ntdll!("NtAllocateVirtualMemoryEx", NtAllocEx) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(process, base, len, kind, protect, parameters, count) };
    if status >= 0 {
        // SAFETY: as above.
        let (at, n) = unsafe { range_of(base, len) };
        changed(at, n);
    }
    status
}

pub extern "system" fn NtFreeVirtualMemory(process: HANDLE, base: *mut *mut c_void, len: *mut usize, kind: u32) -> i32 {
    let Some(f) = ntdll!("NtFreeVirtualMemory", NtFree) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(process, base, len, kind) };
    if status >= 0 {
        // SAFETY: the call wrote the range it freed.
        let (at, n) = unsafe { range_of(base, len) };
        freed(at, n, kind);
    }
    status
}

pub extern "system" fn NtMapViewOfSection(
    section: HANDLE,
    process: HANDLE,
    base: *mut *mut c_void,
    zero_bits: usize,
    commit: usize,
    offset: *mut i64,
    len: *mut usize,
    inherit: u32,
    kind: u32,
    protect: u32,
) -> i32 {
    let Some(f) = ntdll!("NtMapViewOfSection", NtMap) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(section, process, base, zero_bits, commit, offset, len, inherit, kind, protect) };
    if status >= 0 {
        // SAFETY: as above.
        let (at, n) = unsafe { range_of(base, len) };
        changed(at, n);
    }
    status
}

pub extern "system" fn NtMapViewOfSectionEx(
    section: HANDLE,
    process: HANDLE,
    base: *mut *mut c_void,
    offset: *mut i64,
    len: *mut usize,
    kind: u32,
    protect: u32,
    parameters: *mut c_void,
    count: u32,
) -> i32 {
    let Some(f) = ntdll!("NtMapViewOfSectionEx", NtMapEx) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(section, process, base, offset, len, kind, protect, parameters, count) };
    if status >= 0 {
        // SAFETY: as above.
        let (at, n) = unsafe { range_of(base, len) };
        changed(at, n);
    }
    status
}

pub extern "system" fn NtUnmapViewOfSection(process: HANDLE, at: *mut c_void) -> i32 {
    let Some(f) = ntdll!("NtUnmapViewOfSection", NtUnmap) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(process, at) };
    unmapped(at as usize, 0);
    status
}

pub extern "system" fn NtUnmapViewOfSectionEx(process: HANDLE, at: *mut c_void, flags: u32) -> i32 {
    let Some(f) = ntdll!("NtUnmapViewOfSectionEx", NtUnmapEx) else { return STATUS_PROCEDURE_NOT_FOUND };
    // SAFETY: as above.
    let status = unsafe { f(process, at, flags) };
    unmapped(at as usize, flags);
    status
}

/// Only what the host has (a title that looks up one it lacks gets the
/// host's answer, none).
fn present(dll: &str, exports: Vec<HleExport>) -> Vec<HleExport> {
    exports
        .into_iter()
        .filter(|e| {
            let host = if e.name.starts_with("Zw") { e.name.replacen("Zw", "Nt", 1) } else { e.name.to_owned() };
            crate::host::function(dll, &host).is_some()
        })
        .collect()
}

/// The wrappers, for the registry with `VICTORY_GUARD_CACHE=1` only.
pub(crate) fn modules() -> Vec<HleModule> {
    use crate::hle_export;
    let zw = |name: &'static str, f: usize| HleExport { name, address: f };
    vec![
        HleModule {
            name: "memory",
            dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
            exports: present(
                "kernelbase.dll",
                vec![
                    hle_export!(VirtualAlloc),
                    hle_export!(VirtualAllocFromApp),
                    hle_export!(VirtualAllocEx),
                    hle_export!(VirtualAllocExNuma),
                    hle_export!(VirtualAlloc2),
                    hle_export!(VirtualAlloc2FromApp),
                    hle_export!(VirtualFree),
                    hle_export!(VirtualFreeEx),
                    hle_export!(MapViewOfFileEx),
                    hle_export!(MapViewOfFileExNuma),
                    hle_export!(MapViewOfFile3),
                    hle_export!(MapViewOfFile3FromApp),
                    hle_export!(MapViewOfFileNuma2),
                    hle_export!(UnmapViewOfFile),
                    hle_export!(UnmapViewOfFileEx),
                    hle_export!(UnmapViewOfFile2),
                ],
            ),
        },
        HleModule {
            name: "memory-nt",
            dlls: &["ntdll.dll"],
            exports: present(
                "ntdll.dll",
                vec![
                    hle_export!(NtAllocateVirtualMemory),
                    hle_export!(NtAllocateVirtualMemoryEx),
                    hle_export!(NtFreeVirtualMemory),
                    hle_export!(NtMapViewOfSection),
                    hle_export!(NtMapViewOfSectionEx),
                    hle_export!(NtUnmapViewOfSection),
                    hle_export!(NtUnmapViewOfSectionEx),
                    zw("ZwAllocateVirtualMemory", NtAllocateVirtualMemory as *const () as usize),
                    zw("ZwAllocateVirtualMemoryEx", NtAllocateVirtualMemoryEx as *const () as usize),
                    zw("ZwFreeVirtualMemory", NtFreeVirtualMemory as *const () as usize),
                    zw("ZwMapViewOfSection", NtMapViewOfSection as *const () as usize),
                    zw("ZwMapViewOfSectionEx", NtMapViewOfSectionEx as *const () as usize),
                    zw("ZwUnmapViewOfSection", NtUnmapViewOfSection as *const () as usize),
                    zw("ZwUnmapViewOfSectionEx", NtUnmapViewOfSectionEx as *const () as usize),
                ],
            ),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's imports and lookups reach the wrappers with the switch
    /// only; without it they stay the host's.
    #[test]
    fn bound_only_with_the_switch() {
        let ours = crate::registry::lookup("api-ms-win-core-memory-l1-1-0.dll", "VirtualFree");
        assert_eq!(ours.is_some(), victory_gpu::guard_cache());
        if let Some(at) = ours {
            assert_eq!(at, VirtualFree as *const () as usize);
            assert!(crate::registry::lookup("ntdll.dll", "ZwFreeVirtualMemory").is_some());
            assert!(crate::registry::lookup("kernel32.dll", "MapViewOfFile3").is_some());
        }
    }

    /// The wrappers do what the host's functions do, last error included.
    #[test]
    fn wrappers_pass_through() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_READWRITE: u32 = 4;
        let p = VirtualAlloc(std::ptr::null_mut(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert!(!p.is_null());
        // SAFETY: committed above.
        unsafe { p.cast::<u8>().write(7) };
        assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
        // A failing call keeps the host's error.
        assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 0);
        // SAFETY: plain thread state.
        assert_eq!(unsafe { GetLastError() }, 487, "ERROR_INVALID_ADDRESS");
        let mut base: *mut c_void = std::ptr::null_mut();
        let mut len = 1usize << 16;
        let me: HANDLE = -1isize as HANDLE;
        assert!(NtAllocateVirtualMemory(me, &mut base, 0, &mut len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) >= 0);
        assert!(!base.is_null());
        let mut zero = 0usize;
        assert!(NtFreeVirtualMemory(me, &mut base, &mut zero, MEM_RELEASE) >= 0);
        let names: Vec<&str> = modules().iter().flat_map(|m| m.exports.iter().map(|e| e.name)).collect();
        for name in ["VirtualAlloc", "VirtualFree", "VirtualAlloc2", "MapViewOfFile3", "NtFreeVirtualMemory", "ZwFreeVirtualMemory"] {
            assert!(names.contains(&name), "{name}");
        }
    }
}
