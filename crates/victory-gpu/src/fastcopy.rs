//! `VICTORY_COPY_FAST=1`: copies out of title memory into host memory with
//! the CPU's own string copy, not through the kernel (`ReadProcessMemory`).
//!
//! Why: the submitting thread is the frame's bound, and the kernel's read
//! was the largest piece of it (39.6 ms of a 153 ms world frame: a system
//! call for each of some 13,000 fills of about 500 bytes, and for every
//! refresh). The kernel read is used because an unmapped or protected page
//! must give an error, not a fault: the title frees, decommits and remaps
//! memory a copy may name at any time, from any thread.
//!
//! How a fault is taken. The copy is one `rep movsb` in a routine of its own
//! (assembly below, with unwind data, so stack walks through it, ours or the
//! profiler's, stay right). A vectored handler that sees an access violation,
//! an in-page error or a guard-page hit whose instruction pointer is exactly
//! that `rep movsb` moves the thread to the routine's recovery exit, which
//! returns "not copied"; nothing else is touched, anything else is passed
//! on. The instruction pointer alone says the fault is ours (no other code
//! runs those bytes), so no thread-local record is needed, and the handler
//! reads nothing but the exception record: it cannot fault or lock.
//!
//! Why this mechanism and not the others:
//! - A vectored handler runs before any frame-based (SEH) handler, so the
//!   title's own SEH never sees our faults, and it is registered first in
//!   the list (`AddVectoredExceptionHandler(1, ..)`) ahead of the crash
//!   reporter (registered last), which would otherwise print a first-chance
//!   report for every one. The write guards' handler (`watch::install`, also
//!   first) takes only writes it guarded and passes the rest on: our faults
//!   are reads of the source (the destination is host memory).
//! - SEH (`__try`) would need a C shim and the build compiles none of its own;
//!   and every vectored handler (the crash reporter's too) sees an exception
//!   before SEH does.
//! - Asking `VirtualQuery` first is what made copies slow before (it walks
//!   the page tables to the end of the region: milliseconds in the title's
//!   big pools, see `host::copy_mapped`), and it would still race with a
//!   thread unmapping the page between the question and the copy.
//!
//! What it changes, and what it does not. A copy that faults returns false
//! exactly where the kernel's read returns false (a page not committed, not
//! readable or guarded: a guard page's guard, which our access takes, is put
//! back, see `rearm_guard`), and the caller then goes on as
//! after a failed kernel read: piece by piece through the kernel, zeros for
//! what cannot be read. It is used only where that fallback rewrites the
//! whole destination (`copy_mapped` into host memory), so what a failed copy
//! left in the destination is never seen. Another thread unmapping or
//! protecting a page in the middle of the copy is a fault like any other
//! (the `rep movsb` restarts nowhere: the recovery exit is taken), and the
//! kernel's read racing the same change would also have failed or not.

use std::sync::OnceLock;

// The copy: `victory_fastcopy(dst, src, len)` returns 0 when all `len` bytes
// were copied, 1 when the `rep movsb` faulted (and the handler moved the
// thread to `victory_fastcopy_recover`). rdi and rsi are callee-saved on
// Windows: pushed, with unwind codes. The direction flag is clear on entry
// (the calling convention).
core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl victory_fastcopy",
    "victory_fastcopy:",
    ".seh_proc victory_fastcopy",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    ".globl victory_fastcopy_at",
    "victory_fastcopy_at:",
    "rep movsb",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl victory_fastcopy_recover",
    "victory_fastcopy_recover:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
);

unsafe extern "C" {
    fn victory_fastcopy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Labels inside `victory_fastcopy`; never called.
    fn victory_fastcopy_at();
    fn victory_fastcopy_recover();
}

/// Whether `VICTORY_COPY_FAST=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_FAST").is_some_and(|v| v == "1"))
}

/// Copies `len` bytes from `src` to `dst` unless a page of the source is
/// not readable (false; then what the destination holds is not said). The
/// destination must be host memory, mapped and writable.
pub(crate) fn copy(src: *const u8, dst: *mut u8, len: usize) -> bool {
    install();
    // SAFETY: the destination is the caller's writable memory of `len`
    // bytes; a fault on the source returns through the recovery exit.
    unsafe { victory_fastcopy(dst, src, len) == 0 }
}

fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception record and changes only the
    // instruction pointer of a fault at our own copy instruction.
    ONCE.call_once(|| unsafe {
        let handle = AddVectoredExceptionHandler(1, Some(on_fault));
        assert!(!handle.is_null(), "the fast copy's fault handler could not be registered");
    });
}

unsafe extern "system" fn on_fault(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    const ACCESS_VIOLATION: i32 = 0xC000_0005_u32 as i32;
    const IN_PAGE_ERROR: i32 = 0xC000_0006_u32 as i32;
    const GUARD_PAGE_VIOLATION: i32 = 0x8000_0001_u32 as i32;
    // SAFETY: the system passes the exception being dispatched.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if context.Rip as usize != victory_fastcopy_at as *const () as usize
            || !matches!(record.ExceptionCode, ACCESS_VIOLATION | IN_PAGE_ERROR | GUARD_PAGE_VIOLATION)
        {
            return CONTINUE_SEARCH;
        }
        if record.ExceptionCode == GUARD_PAGE_VIOLATION && record.NumberParameters >= 2 {
            rearm_guard(record.ExceptionInformation[1]);
        }
        // Same stack as at the `rep movsb` (after the prologue's pushes):
        // the recovery exit pops them and returns 1.
        context.Rip = victory_fastcopy_recover as *const () as usize as u64;
    }
    CONTINUE_EXECUTION
}

/// A guard page (`PAGE_GUARD`) loses its guard to the first access from
/// user mode, before the exception is raised; the kernel's read fails on it
/// and leaves the guard on (measured: `fastcopy_guard_pages_behave_as_the_
/// kernel_read`). So the guard is put back at once, over the protection the
/// page has now. The one thing that is not as with the kernel's read: in the
/// microseconds between the fault and this, another thread touching that
/// same page would not fault, and one changing its protection would have it
/// overwritten. The title can ask for guard pages (`XMemVirtualAlloc` keeps
/// `PAGE_GUARD`, and `VirtualProtect` is the host's), none seen in GPU
/// memory so far.
fn rearm_guard(at: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    GUARDS_REARMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let page = at & !0xfff;
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0 {
        return;
    }
    let mut old = 0;
    // SAFETY: only the protection of the page that held the guard changes,
    // back to what it was before our access took the guard.
    unsafe { VirtualProtect(page as *const _, 0x1000, info.Protect | PAGE_GUARD, &mut old) };
}

/// Diagnostics: guard pages a fast copy met (and put back), since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static GUARDS_REARMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };

    const PAGE: usize = 4096;

    /// `pages` committed read-write pages, filled with a pattern.
    fn region(pages: usize) -> usize {
        // SAFETY: a fresh allocation of ours.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        for i in 0..pages * PAGE {
            // SAFETY: inside the allocation.
            unsafe { ((p + i) as *mut u8).write((i * 7 + i / PAGE) as u8 | 1) };
        }
        p
    }

    fn free(p: usize) {
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    fn protect(at: usize, len: usize, how: u32) {
        let mut old = 0;
        // SAFETY: pages of our allocation.
        assert_ne!(unsafe { VirtualProtect(at as *const _, len, how, &mut old) }, 0);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    }

    fn decommit(at: usize, len: usize) {
        // SAFETY: pages of our allocation.
        assert_ne!(unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) }, 0);
    }

    /// The kernel's read and the fast copy of `[src, src + len)`: whether
    /// each copied all of it, and, where both did, the same bytes.
    fn both_reads(src: usize, len: usize) -> (bool, bool) {
        let mut kernel = vec![0xaau8; len];
        let mut fast = vec![0x55u8; len];
        let k = crate::host::read_into(src as *const u8, &mut kernel);
        let f = copy(src as *const u8, fast.as_mut_ptr(), len);
        if k && f {
            assert!(kernel == fast, "the same bytes");
        }
        (k, f)
    }

    /// `copy_mapped` into host memory as it is (kernel) and with the fast
    /// copy: the bytes it leaves.
    fn both_copies(src: usize, len: usize) -> (Vec<u8>, Vec<u8>) {
        let mut kernel = vec![0xaau8; len];
        let mut fast = vec![0x55u8; len];
        crate::host::copy_mapped_as(kernel.as_mut_ptr(), src as *const u8, len, false, false);
        crate::host::copy_mapped_as(fast.as_mut_ptr(), src as *const u8, len, false, true);
        (kernel, fast)
    }

    #[test]
    fn fastcopy_clean_region_copies_identically() {
        let p = region(20);
        for (at, len) in [(0, 20 * PAGE), (13, 3 * PAGE + 77), (PAGE - 1, 2), (5 * PAGE + 9, 1), (7, 0)] {
            assert_eq!(both_reads(p + at, len), (true, true), "{at:#x}+{len:#x}");
            let (k, f) = both_copies(p + at, len);
            assert!(k == f, "{at:#x}+{len:#x}");
            // SAFETY: inside the allocation.
            assert!(k[..] == *unsafe { std::slice::from_raw_parts((p + at) as *const u8, len) });
        }
        free(p);
    }

    /// One page in the middle not readable: no access, then decommitted;
    /// small copies (pieces) and large ones (`read_sparse`, from 64 KiB).
    #[test]
    fn fastcopy_fault_in_the_middle_behaves_as_the_kernel_read() {
        for pages in [4, 40] {
            for hole in ["noaccess", "decommit"] {
                let p = region(pages);
                let bad = p + pages / 2 * PAGE;
                if hole == "noaccess" {
                    protect(bad, PAGE, PAGE_NOACCESS);
                } else {
                    decommit(bad, PAGE);
                }
                for (at, len) in [(0, pages * PAGE), (pages / 2 * PAGE - 100, 300), (pages / 2 * PAGE + 5, 10)] {
                    assert_eq!(both_reads(p + at, len), (false, false), "{hole} {pages} {at:#x}+{len:#x}");
                    let (k, f) = both_copies(p + at, len);
                    assert!(k == f, "{hole} {pages} {at:#x}+{len:#x}");
                    // The unreadable page reads as zeros, the rest as it is.
                    let zero_from = bad.max(p + at) - (p + at);
                    let zero_to = (bad + PAGE).min(p + at + len) - (p + at);
                    assert!(f[zero_from..zero_to].iter().all(|&b| b == 0));
                    assert!(f[..zero_from].iter().chain(&f[zero_to..]).all(|&b| b & 1 == 1));
                }
                // Next to the hole, all readable: both copy.
                assert_eq!(both_reads(p, pages / 2 * PAGE), (true, true));
                free(p);
            }
        }
    }

    /// Guard pages lose their guard to the first touch, kernel or not, so
    /// each way is run on its own fresh region of the same layout: two guard
    /// pages in one 64 KiB piece, and a large copy over them.
    #[test]
    fn fastcopy_guard_pages_behave_as_the_kernel_read() {
        let layout = || {
            let p = region(40);
            protect(p + 3 * PAGE, PAGE, PAGE_READWRITE | PAGE_GUARD);
            protect(p + 5 * PAGE, PAGE, PAGE_READWRITE | PAGE_GUARD);
            protect(p + 30 * PAGE, PAGE, PAGE_READWRITE | PAGE_GUARD);
            p
        };
        for len in [8 * PAGE, 40 * PAGE] {
            let (a, b) = (layout(), layout());
            let mut kernel = vec![0xaau8; len];
            let mut fast = vec![0x55u8; len];
            crate::host::copy_mapped_as(kernel.as_mut_ptr(), a as *const u8, len, false, false);
            crate::host::copy_mapped_as(fast.as_mut_ptr(), b as *const u8, len, false, true);
            assert!(kernel == fast, "{len:#x}");
            // And each left the guards as they were.
            for page in 0..40 {
                assert_eq!(protection(a + page * PAGE), protection(b + page * PAGE), "page {page}");
            }
            assert_eq!(protection(b + 5 * PAGE), PAGE_READWRITE | PAGE_GUARD);
            free(a);
            free(b);
        }
    }

    /// With the write guards' handler of `watch` registered (ahead of ours
    /// or behind it): a guarded, read-only view block copies (a read does
    /// not fault), and a fault on a page with no access still comes back as
    /// "not copied", as from the kernel's read.
    #[test]
    fn fastcopy_with_the_write_guards_handler() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of three pages, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (3 * PAGE) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        for i in 0..3 * PAGE {
            // SAFETY: inside the view.
            unsafe { ((view + i) as *mut u8).write(i as u8 | 1) };
        }
        assert!(crate::watch::guard_for_tests(view, view + 3 * PAGE), "the view is guarded");
        assert_eq!(both_reads(view, 3 * PAGE), (true, true));
        let (k, f) = both_copies(view + 1, 3 * PAGE - 2);
        assert!(k == f);

        let p = region(6);
        protect(p + 2 * PAGE, PAGE, PAGE_NOACCESS);
        assert_eq!(both_reads(p, 6 * PAGE), (false, false));
        let (k, f) = both_copies(p, 6 * PAGE);
        assert!(k == f);
        // A guarded view page next to the hole: still copies.
        protect(p + 3 * PAGE, PAGE, PAGE_READONLY);
        assert_eq!(both_reads(p + 3 * PAGE, 3 * PAGE), (true, true));
        free(p);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ })
        };
    }

    /// Another thread takes a page away and gives it back while copies run:
    /// every copy either copies all or fails, never crashes, and what
    /// `copy_mapped` leaves is, page by page, the bytes or zeros.
    #[test]
    fn fastcopy_page_taken_away_during_copies() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = 32;
        let p = region(pages);
        // SAFETY: inside the allocation.
        let want: Vec<u8> = unsafe { std::slice::from_raw_parts(p as *const u8, pages * PAGE) }.to_vec();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let flipper = {
            let stop = stop.clone();
            let bad = p + 17 * PAGE;
            std::thread::spawn(move || {
                let mut n = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    let how = if n % 2 == 0 { PAGE_NOACCESS } else { PAGE_READWRITE };
                    let mut old = 0;
                    // SAFETY: a page of the test's allocation.
                    unsafe { VirtualProtect(bad as *const _, PAGE, how, &mut old) };
                    n += 1;
                }
                let mut old = 0;
                // SAFETY: as above.
                unsafe { VirtualProtect(bad as *const _, PAGE, PAGE_READWRITE, &mut old) };
            })
        };
        let (mut whole, mut failed) = (0, 0);
        let mut out = vec![0u8; pages * PAGE];
        for _ in 0..3000 {
            if copy(p as *const u8, out.as_mut_ptr(), out.len()) {
                assert!(out == want);
                whole += 1;
            } else {
                failed += 1;
            }
            crate::host::copy_mapped_as(out.as_mut_ptr(), p as *const u8, out.len(), false, true);
            for (i, (o, w)) in out.chunks(PAGE).zip(want.chunks(PAGE)).enumerate() {
                assert!(o == w || o.iter().all(|&b| b == 0), "page {i}");
            }
        }
        stop.store(true, Ordering::Relaxed);
        flipper.join().unwrap();
        assert_eq!(whole + failed, 3000);
        free(p);
    }
}

