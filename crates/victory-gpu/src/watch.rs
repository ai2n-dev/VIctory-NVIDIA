//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;
/// Kernel pages in a tracked page.
pub(crate) const SMALL: usize = PAGE / KERNEL_PAGE;
/// A mask of all of a page's kernel pages ([`small_written`]).
pub(crate) const ALL_SMALL: u16 = u16::MAX;

/// Whether refreshes of write-watched memory copy only the 4 KiB pages the
/// kernel found written since the copy took them (`VICTORY_WATCH_4K=1`; off
/// by default), not the whole 64 KiB page.
///
/// The kernel answers per 4 KiB page; the journal kept only the 64 KiB page
/// (`ask_kernel` folded the answer), so a page with one 4 KiB page written
/// was copied whole by every copy of it (run exp-h: 5,447 4 KiB pages
/// written a frame in 574 64 KiB pages, 22 MB against 38 MB). With the
/// switch the journal also keeps, per page, the asking that last found each
/// of its 4 KiB pages written ([`Journal::small`]): every reader still sees
/// the page's stamp as before (`written` is noted as it was), and a refresh
/// (`crate::shadow`) that knows when its copy took the page asks
/// [`small_written`] which of its 4 KiB pages were written since, copies
/// those, and notes the page taken as before. Why that is exact: a 4 KiB
/// page left out was found written by no asking after the copy took the
/// page, so it holds what it held then (as a 64 KiB page no asking found
/// written does without the switch); other copies of the same memory read
/// the same stamps against their own. Everything that notes a page written
/// other than the kernel's answer (the guards of view memory and so a
/// remap's opening of them, our own writes told with `ours`, `wrote`) notes
/// all sixteen; and a page whose 4 KiB stamps are not in step with its
/// stamp (a note out of order) is read as written whole.
pub(crate) fn small() -> bool {
    #[cfg(test)]
    if SMALL_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_4K").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`small`] for this test thread.
    pub(crate) static SMALL_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Notes `page` written at asking `now`: in `written`, as always, and with
/// [`small`] in `small`, the 4 KiB pages of `mask` at `now`. A page not yet
/// in `small` starts with all its 4 KiB pages at the stamp it had (all of
/// it counted written then). A note of part of a page at a lower stamp than
/// it had (out of order) leaves the higher stamps of the rest: the page is
/// no longer in step and reads as written whole.
fn note(j: &mut Journal, page: usize, now: u64, mask: u16) {
    let before = j.written.insert(page, now).unwrap_or(0);
    if !small() {
        return;
    }
    let stamps = j.small.entry(page).or_insert([before; SMALL]);
    for (k, stamp) in stamps.iter_mut().enumerate() {
        if mask & (1 << k) != 0 {
            *stamp = now;
        }
    }
}

/// The bit of the 4 KiB page holding `at` in its page's mask.
fn small_bit(at: usize) -> u16 {
    1 << (at % PAGE / KERNEL_PAGE)
}

/// With [`small`]: of `page`, the 4 KiB pages (bit `k` for the `k`-th) the
/// journal found written after asking `since`. All of them if the journal
/// keeps no 4 KiB stamps for the page or they are not in step with its
/// stamp, or without the switch: the safe answer, the whole page.
pub(crate) fn small_written(page: usize, since: u64) -> u16 {
    if !small() || since == 0 {
        return ALL_SMALL;
    }
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(&stamp), Some(stamps)) = (j.written.get(&page), j.small.get(&page)) else {
        return ALL_SMALL;
    };
    if stamps.iter().copied().max() != Some(stamp) {
        return ALL_SMALL;
    }
    stamps
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s > since)
        .fold(0, |m, (k, _)| m | 1 << k)
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// With [`burst`]: page ranges asked (by the kernel or the guards) since
    /// the epoch `burst_epoch` began, in order, apart; refreshes of the
    /// title's submissions answer for a range inside one from the journal.
    burst: Vec<(usize, usize)>,
    burst_epoch: u64,
    /// With [`small`]: per page of `written`, the asking that last found
    /// each of its sixteen 4 KiB pages written (what the kernel answers;
    /// every other source notes all sixteen). Kept only beside `written`
    /// ([`note`]); a page whose stamps here do not end at its stamp there
    /// is read as written whole ([`small_written`]).
    small: BTreeMap<usize, [u64; SMALL]>,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    small: BTreeMap::new(),
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    burst: Vec::new(),
    burst_epoch: 0,
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Since the last frame line, for [`sync_line`] (counted in every build;
/// nothing reads them but the line): the title's submit calls
/// (`crate::queue` `execute`); [`guard`] calls; `VirtualQuery` calls made
/// here; `VirtualProtect` calls made here; bytes refreshed of pages only
/// partly in their range (`crate::shadow` `copy_stale` does not note such
/// a page copied, so every refresh reads it again). Then, with [`burst`]:
/// epochs whose asked ranges were let go at a submission; refreshes
/// answered from those ranges; ranges asked and kept; ranges let go
/// otherwise (title memory remapped, written behind the guards, written by a
/// step of ours that does not say where); writes of ours noted; and the
/// epoch's moves by cause ([`MOVED_BY_SUBMIT`]..).
pub(crate) static SYNC: [std::sync::atomic::AtomicU64; 33] = [const { std::sync::atomic::AtomicU64::new(0) }; 33];
pub(crate) const SYNC_EXECUTES: usize = 0;
const SYNC_GUARDS: usize = 1;
const SYNC_QUERIES: usize = 2;
const SYNC_PROTECTS: usize = 3;
pub(crate) const SYNC_EDGE_BYTES: usize = 4;
const BURST_EPOCHS: usize = 5;
const BURST_ANSWERS: usize = 6;
const BURST_KEPT: usize = 7;
const BURST_DROPS: usize = 8;
const BURST_OURS: usize = 9;
/// Why the epoch moved ([`epoch_moves`]): a title submit call; a present;
/// a fence signalled by the title's processor; a queue passing a wait for a
/// memory value that memory met but had not when the title submitted; a
/// queue passing a wait it was forced past.
pub(crate) const MOVED_BY_SUBMIT: usize = 10;
pub(crate) const MOVED_BY_PRESENT: usize = 11;
pub(crate) const MOVED_BY_SIGNAL: usize = 12;
pub(crate) const MOVED_BY_WAIT: usize = 13;
pub(crate) const MOVED_BY_FORCE: usize = 14;
/// With `VICTORY_REFRESH_EDGES=1`: bytes of pages only partly in their
/// range that the copy's notes of such parts found current, and left.
pub(crate) const SYNC_EDGE_LEFT: usize = 15;
/// With [`small`]: bytes of pages a refresh found written since its copy
/// took them that lay in 4 KiB pages not written since, and were left.
pub(crate) const SYNC_SMALL_LEFT: usize = 16;
/// The guards' work in detail (the line "guard detail per frame:"):
/// `VirtualQuery` calls [`guard`] made for blocks noted absent; the same
/// answered from [`guard_cache`]'s ranges instead; answers kept there;
/// ranges let go by a change of title memory the runtime was told of;
/// `VirtualQuery` calls of [`is_view`]; those of [`protect_here`] for blocks
/// it could not make read-only.
const G_ABSENT_ASKS: usize = 17;
const G_CACHE_ANSWERS: usize = 18;
const G_CACHE_KEPT: usize = 19;
const G_CACHE_DROPPED: usize = 20;
const G_VIEW_ASKS: usize = 21;
const G_PROTECT_ASKS: usize = 22;
/// Blocks given write access back (one `VirtualProtect` each, their other
/// views' included) because: the title wrote one (a fault); we were about to
/// write title memory (`writing`: what shaders wrote put back, our copies
/// into title memory); the title's kernel was about to read into it
/// (`kernel_will_write`); a write through a view of the runtime's own landed
/// there (`title_memory_written`); another view of its pages was mapped.
const G_OPEN_FAULT: usize = 23;
const G_OPEN_OURS: usize = 24;
const G_OPEN_KERNEL: usize = 25;
const G_OPEN_PAGES: usize = 26;
const G_OPEN_MAPPED: usize = 27;
/// `VirtualProtect` calls making blocks read-only again ([`protect_here`],
/// each try of a run or a block) and for other views ([`protect_alias`]);
/// with diagnostics, blocks made read-only again whose last opening was
/// `G_OPEN_OURS`.
const G_PROTECT_CALLS: usize = 28;
const G_PROTECT_ALIAS: usize = 29;
const G_REPROTECT_OURS: usize = 30;
/// With [`alias_back`]: our writes into view memory made through a view of
/// our own, and the guarded blocks under them left read-only (each would
/// have been opened, and made read-only again at its next copy).
const G_ALIAS_BACK: usize = 31;
const G_ALIAS_KEPT: usize = 32;

/// Adds `n` to [`SYNC`]'s place `at`.
pub(crate) fn count(at: usize, n: u64) {
    SYNC[at].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// The frame line's look at the memory sync (prefix "memory sync per
/// frame:"), [`SYNC`] taken.
pub(crate) fn sync_line(frames: f64) {
    let s = SYNC
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "memory sync per frame: {:.1} title submit calls; {:.0} guard calls, {:.0} VirtualQuery and {:.0} VirtualProtect \
         calls by the guards; {:.2} MB refreshed of pages only partly in their range (never noted copied); \
         {:.2} MB of such parts found current by the copy's notes of them and left (VICTORY_REFRESH_EDGES=1); \
         {:.2} MB of written pages left in 4 KiB pages not written since their copy took them (VICTORY_WATCH_4K=1)",
        s[SYNC_EXECUTES],
        s[SYNC_GUARDS],
        s[SYNC_QUERIES],
        s[SYNC_PROTECTS],
        s[SYNC_EDGE_BYTES] / 1e6,
        s[SYNC_EDGE_LEFT] / 1e6,
        s[SYNC_SMALL_LEFT] / 1e6,
    );
    // Blocks asked about as absent since the last line, each once.
    let distinct = {
        let mut g = guards();
        let n = g.asked.len();
        g.asked.clear();
        n as f64 / frames
    };
    tracing::info!(
        "guard detail per frame: VirtualQuery for absent blocks {:.0} ({:.0} distinct blocks), {:.0} answered from the \
         cache instead, {:.0} answers kept, {:.0} kept ranges let go (VICTORY_GUARD_CACHE=1); VirtualQuery by the view \
         test {:.0}, by failed protects {:.0}; blocks opened by title writes {:.0}, by our writes {:.0}, by the title's \
         kernel reads {:.0}, by writes through the runtime's views {:.0}, by another view mapped {:.0}; VirtualProtect \
         back to read-only {:.0} and for other views {:.0}; blocks made read-only again last opened by our writes {:.0} \
         (diagnostics); our writes through a view of our own {:.0}, guarded blocks under them left read-only {:.0} \
         (VICTORY_ALIAS_BACK=1)",
        s[G_ABSENT_ASKS],
        distinct,
        s[G_CACHE_ANSWERS],
        s[G_CACHE_KEPT],
        s[G_CACHE_DROPPED],
        s[G_VIEW_ASKS],
        s[G_PROTECT_ASKS],
        s[G_OPEN_FAULT],
        s[G_OPEN_OURS],
        s[G_OPEN_KERNEL],
        s[G_OPEN_PAGES],
        s[G_OPEN_MAPPED],
        s[G_PROTECT_CALLS],
        s[G_PROTECT_ALIAS],
        s[G_REPROTECT_OURS],
        s[G_ALIAS_BACK],
        s[G_ALIAS_KEPT],
    );
    if burst() {
        tracing::info!(
            "ask burst per frame (VICTORY_ASK_BURST=1): {:.1} epochs let go, {:.0} refreshes answered from the burst's \
             askings, {:.0} ranges asked and kept, {:.1} let go by a remap or a write behind the guards, {:.0} writes of \
             ours noted; the epoch moved for {:.1} submit calls, {:.1} presents, {:.1} fence signals, {:.1} waits met in \
             memory since their submission, {:.1} waits forced",
            s[BURST_EPOCHS],
            s[BURST_ANSWERS],
            s[BURST_KEPT],
            s[BURST_DROPS],
            s[BURST_OURS],
            s[MOVED_BY_SUBMIT],
            s[MOVED_BY_PRESENT],
            s[MOVED_BY_SIGNAL],
            s[MOVED_BY_WAIT],
            s[MOVED_BY_FORCE],
        );
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ask_once_end();
    if live() {
        ask_burst(ranges);
        return;
    }
    ask_ahead(ranges);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// [`ask_once`] for a title submission with [`burst`] ([`burst_begin`]):
/// only the ranges the epoch's askings do not hold are asked, as
/// `ask_once` asks; what is asked is kept for the epoch. The asking stands
/// for the submission even if nothing was asked (`kept`: no flush asks
/// ahead again, and our buffer copies are noted, [`wrote`]).
fn ask_burst(ranges: &[(usize, usize)]) {
    let left: Vec<(usize, usize)> = {
        let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        ranges
            .iter()
            .copied()
            .filter(|&(start, end)| start < end && !covered(&j.burst, start / PAGE, end.div_ceil(PAGE)))
            .collect()
    };
    ask_ahead(&left);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if j.ahead.is_empty() {
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    for &(start, end) in &left {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    for k in 0..j.ahead.len() {
        let (a, b) = j.ahead[k];
        keep(&mut j.burst, a, b);
        count(BURST_KEPT, 1);
    }
    j.kept = true;
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        note(&mut j, page, now, ALL_SMALL);
    }
}

/// Whether the title's submissions ask the kernel and the guards once per
/// burst, not once per submission (`VICTORY_ASK_BURST=1`; off by default;
/// only with `VICTORY_ASYNC_SUBMIT=1` and [`once`]).
///
/// Our thread prepares some 28 title submissions a frame one after the
/// other, and each asked again for what it refreshes: the write watch over
/// the same big heaps (13.9 ms a frame) and, for view memory, a guard pass
/// per refresh (2,085 a frame, with their `VirtualQuery` and
/// `VirtualProtect` calls: some 20 ms). With the switch, what one of them
/// asked stands for the next ones while the epoch ([`epoch_moves`]) stays
/// the same.
///
/// Why that is exact: a title submission reads what the title wrote before
/// its submit call (what `crate::queue::behind` already assumes), or, for
/// one held at a wait, before what let it pass. The epoch moves at every
/// such moment: each submit call, each present, each fence the title's
/// processor signals, each wait for a memory value that memory met only
/// after the submission was made (the title may have written the value, so
/// its data too), and each wait passed by force. A submission prepared in
/// an epoch was made, or let pass, before the epoch began, and every asking
/// kept for the epoch was made after it began: a title write the asking
/// missed came after that, and the next epoch's asking finds it (the kernel
/// keeps its bit, a block written stays opened, not clean).
///
/// What is not the title's is told: our own writes into title memory
/// ([`ours`]) are noted in the journal once they are there, which the
/// refreshes then see; a step of ours that writes title memory without
/// saying where lets every kept range go ([`unknown_written`]), and so does
/// a remap or a write behind the guards for the ranges it touches
/// ([`burst_drop`]). Only the shader-copy refreshes of title submissions
/// use the kept ranges (`refresh_writes`, on the thread preparing one); the
/// texture refreshes, the descriptor heaps and our own submissions ask as
/// before.
pub(crate) fn burst() -> bool {
    #[cfg(test)]
    if burst_tests::BURST_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_ASK_BURST").is_some_and(|v| v == "1") && once() && crate::queue::behind()
    })
}

/// The epoch of [`burst`]: moved at each moment from which the title's
/// submissions may read what the title wrote before it.
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With [`burst`]: a new epoch begins (`why`, one of the `MOVED_BY_`
/// places). Called before the submission it lets in is put in its queue's
/// line, or let pass there.
pub(crate) fn epoch_moves(why: usize) {
    if burst() {
        EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        count(why, 1);
    }
}

thread_local! {
    /// This thread prepares a title submission (`crate::host` `execute_late`).
    static TITLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread prepares a title submission with [`burst`] and its
    /// refreshes may use the burst's askings ([`burst_begin`]).
    static LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Held while this thread prepares and sends one of the title's
/// submissions ([`title_submission`]).
pub(crate) struct TitleSubmission(bool);

impl Drop for TitleSubmission {
    fn drop(&mut self) {
        TITLE.with(|t| t.set(self.0));
    }
}

/// What this thread prepares until the result is dropped is a title
/// submission, made or let pass before the epoch read at [`burst_begin`].
pub(crate) fn title_submission() -> TitleSubmission {
    TitleSubmission(TITLE.with(|t| t.replace(true)))
}

/// At a submission's one asking ([`ask_once`] follows): with [`burst`], for
/// a title submission, the epoch is read; a new one lets go of the ranges
/// kept for the last, and the submission's refreshes on this thread use
/// those kept until [`burst_end`].
pub(crate) fn burst_begin() {
    if !burst() || !TITLE.with(std::cell::Cell::get) {
        return;
    }
    // After the dequeue of the submission (or the pass of its wait), which
    // came after the epoch's move for it.
    let epoch = EPOCH.load(std::sync::atomic::Ordering::SeqCst);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.burst_epoch != epoch {
        j.burst_epoch = epoch;
        if !j.burst.is_empty() {
            count(BURST_EPOCHS, 1);
        }
        j.burst.clear();
    }
    LIVE.with(|l| l.set(true));
}

/// The submission's refreshes are done ([`burst_begin`]).
pub(crate) fn burst_end() {
    LIVE.with(|l| l.set(false));
}

fn live() -> bool {
    LIVE.with(std::cell::Cell::get)
}

/// Whether page range `[first, last)` lies in one of `set`'s (in order,
/// apart).
fn covered(set: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = set.partition_point(|&(a, _)| a <= first);
    i > 0 && set[i - 1].1 >= last
}

/// Adds page range `[first, last)` to `set` (in order, apart).
fn keep(set: &mut Vec<(usize, usize)>, first: usize, last: usize) {
    if first >= last {
        return;
    }
    // The ranges that touch it, joined with it.
    let from = set.partition_point(|&(_, b)| b < first);
    let to = set.partition_point(|&(a, _)| a <= last);
    let (mut a, mut b) = (first, last);
    if from < to {
        a = a.min(set[from].0);
        b = b.max(set[to - 1].1);
    }
    set.splice(from..to, [(a, b)]);
}

/// Takes page range `[first, last)` out of `set` (in order, apart); whether
/// anything was in it.
fn let_go(set: &mut Vec<(usize, usize)>, first: usize, last: usize) -> bool {
    let from = set.partition_point(|&(_, b)| b <= first);
    let to = set.partition_point(|&(a, _)| a < last);
    if from >= to {
        return false;
    }
    let mut rest = Vec::new();
    if set[from].0 < first {
        rest.push((set[from].0, first));
    }
    if set[to - 1].1 > last {
        rest.push((last, set[to - 1].1));
    }
    set.splice(from..to, rest);
    true
}

/// With [`burst`]: what was asked of `[at, at + len)` stands no longer (the
/// runtime remapped it, or wrote it behind the guards).
pub(crate) fn burst_drop(at: usize, len: usize) {
    if !burst() || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if let_go(&mut j.burst, first, last) {
        count(BURST_DROPS, 1);
    }
}

/// With [`burst`]: a step of ours wrote title memory, where is not known
/// (`crate::host` `Step::Run`): nothing asked stands.
pub(crate) fn unknown_written() {
    if !burst() {
        return;
    }
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.burst.is_empty() {
        j.burst.clear();
        count(BURST_DROPS, 1);
    }
}

/// With [`burst`]: we have written title memory `[at, at + len)` (what
/// shaders wrote put back, a read-back, a bottom-of-pipe value, a title
/// buffer copy), from any thread. Once the bytes are there, not before: a
/// refresh between a note and the write would take the old bytes as new.
/// The pages count as written after every asking so far, so the refreshes
/// that answer from the burst's askings copy them; the kernel and the
/// guards still say so to askings made later (nothing is reset here).
pub(crate) fn ours(at: usize, len: usize) {
    if !burst() || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    if JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).burst.is_empty() {
        // Nothing kept: an asking made from now on finds the write itself.
        return;
    }
    // The same physical pages at the title's other views of them changed
    // too: there `open` opened the guards (`writing`, before the write),
    // and the asking a refresh of those views no longer makes would have
    // found them. Not a page of more views than [`MANY_VIEWS`]: its other
    // views are not opened either. (Looked up before the journal's lock.)
    let mut aliases: Vec<usize> = Vec::new();
    if view_guard() {
        for page in first..last {
            let shown = crate::inplace::pages_of(page * PAGE);
            if (2..=MANY_VIEWS).contains(&shown.len()) {
                aliases.extend(shown.into_iter().map(|a| a / PAGE).filter(|a| !(first..last).contains(a)));
            }
        }
    }
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it, as in `wrote`.
    j.ahead_asked = now;
    for page in (first..last).chain(aliases) {
        note(&mut j, page, now, ALL_SMALL);
    }
    count(BURST_OURS, 1);
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
        crate::copystat::kernel_answer(&j.found[..count]);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let at = j.found[k];
        note(j, at / PAGE, now, small_bit(at));
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    // (With [`burst`], on the thread preparing a title submission: the
    // epoch's askings too.)
    (j.ahead.iter().any(|&(a, b)| a <= first && last <= b) || (live() && covered(&j.burst, first, last)))
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_as(start, end, guarded, false)
}

/// [`writes`], for a refresh of a host copy (`crate::shadow`): on the
/// thread preparing a title submission with [`burst`], answered from the
/// epoch's askings where they hold the range, and what it asks is kept.
pub(crate) fn refresh_writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_as(start, end, guarded, true)
}

fn writes_as(start: usize, end: usize, guarded: bool, refresh: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    let burst_here = refresh && live();
    // Asked by the epoch's askings ([`burst`]): the journal has it.
    if burst_here && covered(&j.burst, first, last) {
        count(BURST_ANSWERS, 1);
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    let known_view = guarded && known_view(first * PAGE);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = known_view
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    let guarded = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        written?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
        // (`count` is 0 where the guards answered.)
        crate::copystat::kernel_answer(&j.found[..count]);
    }
    j.asked += 1;
    let now = j.asked;
    // The kernel's answer by 4 KiB page; the guards' by whole page.
    let pages = j.found[..count]
        .iter()
        .map(|&at| (at / PAGE, small_bit(at)))
        .chain(guarded.into_iter().map(|page| (page, ALL_SMALL)));
    for (page, mask) in pages.collect::<Vec<_>>() {
        note(j, page, now, mask);
    }
    if burst() {
        // The asking that stands moves with it (as in `wrote`): the
        // epoch's askings outlast the submission, and a page found here
        // would stay stale for every copy that answers from them.
        j.ahead_asked = now;
        if burst_here {
            keep(&mut j.burst, first, last);
            self::count(BURST_KEPT, 1);
        }
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    });
    if ask {
        return false;
    }
    let g = guards();
    let first = start / BLOCK;
    g.protected.contains(&first) || g.absent.contains(&first)
}

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BTreeSet<usize>,
    /// With [`guard_cache`]: block ranges `[start, end)` (by start, apart)
    /// that a query found wholly reserved, not committed and not a view,
    /// inside one of `placeholders`. What only commits there can change is
    /// told by the runtime ([`title_memory_changed`], [`title_memory_released`],
    /// [`title_memory_remapped`]), which lets the ranges it touches go.
    still: BTreeMap<usize, usize>,
    /// With [`guard_cache`]: the title's placeholder reservations
    /// ([`title_placeholder_reserved`]), by start address: their end.
    placeholders: BTreeMap<usize, usize>,
    /// Diagnostics: blocks asked about as absent since the frame line.
    asked: BTreeSet<usize>,
    /// Diagnostics: blocks opened last by our own writes (`G_OPEN_OURS`)
    /// and not read-only again since.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    ours: BTreeSet<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    aliased: BTreeSet::new(),
    still: BTreeMap::new(),
    placeholders: BTreeMap::new(),
    asked: BTreeSet::new(),
    ours: BTreeSet::new(),
});

/// Whether what [`guard`] learns of blocks noted absent is kept
/// (`VICTORY_GUARD_CACHE=1`; off by default).
///
/// View memory lies in the title's placeholders, mapped piece by piece, and
/// a host copy of it spans the holes between views: every guard of such a
/// copy asked Windows again whether each hole was still uncommitted (run
/// exp-h: 11,665 `VirtualQuery` calls a frame, some 13 ms of the submitting
/// thread). With the switch an answer "reserved, not committed" is kept for
/// the blocks it covers when they lie inside a placeholder the title
/// reserved through `XMemVirtualAlloc`.
///
/// Why that is exact: a placeholder's pages become committed only by a call
/// naming their address that replaces the placeholder (`VirtualAlloc2`,
/// `MapViewOfFile3` and their kin, the runtime's own mappings) or that
/// frees it (after which anyone may take the address). The runtime's
/// mappings tell [`title_memory_remapped`]; with the switch the title's
/// calls of the host's memory functions go through wrappers that tell
/// [`title_memory_changed`] or [`title_memory_released`] once they return
/// (`victory-hle` `modules::memory`), and `XMemVirtualAlloc` at an address
/// tells too. Each takes the guards' lock, which a guard holds from its
/// query to keeping the answer: an answer kept before a change is let go
/// by its notice, one asked after it sees it. Nothing of ours commits at a
/// title address (our allocations take addresses of the system's choice).
/// Free memory and views reserved but not committed are not kept: the
/// first can be taken by any allocator in the process, the second is
/// committed by a commit through any view of its section.
pub fn guard_cache() -> bool {
    #[cfg(test)]
    if CACHE_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_CACHE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`guard_cache`] for this test thread.
    static CACHE_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`alias_back`] for this test thread.
    static ALIAS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// With [`guard_cache`]: the title reserved `[at, at + len)` as a
/// placeholder (`XMemVirtualAlloc`), which only calls naming its addresses
/// can change.
pub fn title_placeholder_reserved(at: usize, len: usize) {
    if !guard_cache() || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut g = guards();
    // A record overlapping it is stale (its release went unseen): gone.
    forget_placeholders(&mut g, at, end);
    g.placeholders.insert(at, end);
}

/// Title memory `[at, at + len)` may show something else now: a host
/// memory call of the title's that commits, maps or reshapes it returned
/// (`len` `usize::MAX` for "from `at` to wherever it ends"). What the guards
/// kept of the blocks there ([`guard_cache`]) is let go.
pub fn title_memory_changed(at: usize, len: usize) {
    let mut g = guards();
    if g.still.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    // A call whose length is not known lets go of the whole placeholder.
    let (from, to) = if len == usize::MAX {
        g.placeholders
            .range(..=at)
            .next_back()
            .filter(|&(_, &e)| e > at)
            .map_or((at, end), |(&s, &e)| (s, e))
    } else {
        (at, end)
    };
    let_go_still(&mut g, from / BLOCK, to.div_ceil(BLOCK));
}

/// Title memory `[at, at + len)` was freed or unmapped (`len` `None`: not
/// known, the whole placeholder holding `at`): anyone may take the
/// addresses now, so they are no placeholder of the title's any more, and
/// nothing kept of them stands.
pub fn title_memory_released(at: usize, len: Option<usize>) {
    let mut g = guards();
    if g.placeholders.is_empty() && g.still.is_empty() {
        return;
    }
    let (from, to) = match len {
        Some(len) if len > 0 => (at, at.saturating_add(len)),
        _ => g
            .placeholders
            .range(..=at)
            .next_back()
            .filter(|&(_, &e)| e > at)
            .map_or((at, at.saturating_add(1)), |(&s, &e)| (s, e)),
    };
    let (from, to) = forget_placeholders(&mut g, from, to);
    let_go_still(&mut g, from / BLOCK, to.div_ceil(BLOCK));
}

/// Takes every placeholder record that overlaps `[from, to)` out; the
/// span of what was taken and the range, together.
fn forget_placeholders(g: &mut Guards, from: usize, to: usize) -> (usize, usize) {
    let mut gone: Vec<usize> = g.placeholders.range(from..to).map(|(&s, _)| s).collect();
    if let Some((&s, &e)) = g.placeholders.range(..from).next_back()
        && e > from
    {
        gone.push(s);
    }
    let (mut lo, mut hi) = (from, to);
    for s in gone {
        if let Some(e) = g.placeholders.remove(&s) {
            (lo, hi) = (lo.min(s), hi.max(e));
        }
    }
    (lo, hi)
}

/// Lets go of the kept ranges that touch blocks `[first, last)`.
fn let_go_still(g: &mut Guards, first: usize, last: usize) {
    if g.still.is_empty() || first >= last {
        return;
    }
    let mut gone: Vec<usize> = g.still.range(first..last).map(|(&s, _)| s).collect();
    if let Some((&s, &e)) = g.still.range(..first).next_back()
        && e > first
    {
        gone.push(s);
    }
    for s in gone {
        g.still.remove(&s);
        count(G_CACHE_DROPPED, 1);
    }
}

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    count(SYNC_GUARDS, 1);
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
        let g = guards();
        let first = start / BLOCK;
        g.protected.contains(&first) || g.absent.contains(&first)
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(written);
    }
    let mut next_clean = 0;
    // With [`guard_walk`], the range's absent blocks read off the same way
    // (what the loop takes out of the set is the block it stands at, what
    // it adds lies before it).
    let walk = guard_walk();
    let absent: Vec<usize> = if walk { g.absent.range(first..last).copied().collect() } else { Vec::new() };
    let mut next_absent = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        let is_absent = open
            && if walk {
                while next_absent < absent.len() && absent[next_absent] < block {
                    next_absent += 1;
                }
                next_absent < absent.len() && absent[next_absent] == block
            } else {
                g.absent.contains(&block)
            };
        if is_absent {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = absent_end(&mut g, block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(&mut g, from, block);
        }
    }
    Some(written)
}

/// Whether [`guard`] reads a range's absent blocks off the set in one pass
/// with its clean ones, not looked up one block at a time
/// (`VICTORY_GUARD_WALK=1`; off by default). A copy over view memory with
/// holes is never all clean (an absent block never is), so every guard of
/// one walked all its blocks, each hole block a lookup in the set: the
/// same answers, read in order.
fn guard_walk() -> bool {
    #[cfg(test)]
    if CACHE_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_WALK").is_some_and(|v| v == "1"))
}

/// For tests elsewhere in the crate: guards `[start, end)` as a copy would;
/// whether it is view memory.
#[cfg(test)]
pub(crate) fn guard_for_tests(start: usize, end: usize) -> bool {
    guard(start, end).is_some()
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        count(SYNC_QUERIES, 1);
        count(G_VIEW_ASKS, 1);
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    if !view_guard() {
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 || shown.len() > MANY_VIEWS {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias != block {
                    protect_alias(g, alias);
                }
            }
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &mut Guards, block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if g.protected.contains(&block) {
        return;
    }
    let mut old = 0;
    count(SYNC_PROTECTS, 1);
    count(G_PROTECT_ALIAS, 1);
    // SAFETY: title view memory; only its protection changes.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        if g.ours.remove(&block) {
            count(G_REPROTECT_OURS, 1);
        }
    }
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        count(SYNC_PROTECTS, 1);
        count(G_PROTECT_CALLS, 1);
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        #[cfg(feature = "diagnostics")]
        if !g.ours.is_empty() {
            let ours: Vec<usize> = g.ours.range(from..to).copied().collect();
            for block in ours {
                g.ours.remove(&block);
                count(G_REPROTECT_OURS, 1);
            }
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else {
            count(G_PROTECT_ASKS, 1);
            if block < uncommitted_end_in(g, block) {
                g.absent.insert(block);
            }
        }
    }
}

/// [`uncommitted_end_in`] for a block noted absent, counted as such.
fn absent_end(g: &mut Guards, block: usize) -> usize {
    count(G_ABSENT_ASKS, 1);
    #[cfg(feature = "diagnostics")]
    g.asked.insert(block);
    uncommitted_end_in(g, block)
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`:
/// from the ranges kept with [`guard_cache`] if one holds `block`, else
/// asked (and kept, with the switch, if it may be). Under the guards' lock,
/// which every notice of a change takes ([`title_memory_changed`]).
fn uncommitted_end_in(g: &mut Guards, block: usize) -> usize {
    if let Some((_, &end)) = g.still.range(..=block).next_back()
        && end > block
    {
        count(G_CACHE_ANSWERS, 1);
        return end;
    }
    let (end, keep) = uncommitted_end(block);
    if keep && end > block && guard_cache() {
        let (from, to) = (block * BLOCK, end * BLOCK);
        let inside = g
            .placeholders
            .range(..=from)
            .next_back()
            .is_some_and(|(_, &e)| e >= to);
        if inside {
            // Kept apart: joined with the kept ranges it touches (all of
            // them uncommitted, so their union is).
            let mut last = end;
            let touching: Vec<usize> = g.still.range(block..=end).map(|(&s, _)| s).collect();
            for s in touching {
                if let Some(e) = g.still.remove(&s) {
                    last = last.max(e);
                }
            }
            g.still.insert(block, last);
            count(G_CACHE_KEPT, 1);
        }
    }
    end
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`,
/// and whether the answer may be kept ([`guard_cache`]): reserved memory
/// that is not a view (a placeholder), not free memory.
fn uncommitted_end(block: usize) -> (usize, bool) {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    count(SYNC_QUERIES, 1);
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (
            (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK,
            info.State == MEM_RESERVE && info.Type != MEM_MAPPED,
        )
    } else {
        (block, false)
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again.
fn open(g: &mut Guards, start: usize, end: usize, why: usize) -> bool {
    let any = open_here(g, start, end, why);
    if start >= end || g.aliased.is_empty() {
        return any;
    }
    let aliased: Vec<usize> = g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
        for alias in crate::inplace::pages_of(block * BLOCK) {
            if alias / BLOCK != block && open_here(g, alias, alias.saturating_add(BLOCK), why) {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g.aliased.remove(&(alias / BLOCK));
        }
    }
    any
}

/// [`open`] for one range, without the other views of its pages; `why`
/// the counter of the cause (`G_OPEN_`..).
fn open_here(g: &mut Guards, start: usize, end: usize, why: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        #[cfg(feature = "diagnostics")]
        if why == G_OPEN_OURS {
            g.ours.insert(block);
        } else {
            g.ours.remove(&block);
        }
        let mut old = 0;
        count(SYNC_PROTECTS, 1);
        count(why, 1);
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    !blocks.is_empty()
}

/// Whether what shaders wrote is put back into title view memory through
/// views of our own of the same sections (`VICTORY_ALIAS_BACK=1`; off by
/// default): [`write_back`].
pub(crate) fn alias_back() -> bool {
    #[cfg(test)]
    if ALIAS_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_BACK").is_some_and(|v| v == "1"))
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory (as `crate::host` uses
    /// it): negative when a page of the range is not there or not writable.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// With [`alias_back`]: puts `pieces` (title address, bytes, length), all
/// inside `[at, at + len)`, into title memory through our own views of the
/// sections the title's views there show, and notes the range written;
/// true if done. False (nothing noted; some pieces may have landed) if the
/// switch is off, the range is not all title views, the runtime is
/// changing a mapping, or a write failed: the caller then does it as
/// before ([`writing`], then `crate::host::write_mapped`), which writes the
/// same bytes again.
///
/// What the shaders' bytes landing through the title's own view did: they
/// opened the guarded blocks under them (and the same pages at the title's
/// other views of them, [`open`]), so that every copy of that memory takes
/// them again, and each of those blocks was made read-only again at its
/// next copy: two `VirtualProtect` calls a block, and a pass of the guards
/// over it. Here the bytes land through another view of the same physical
/// pages, which no guard covers, and the blocks stay read-only: each
/// guarded one is only noted not clean, which [`guard`] reports as written
/// (and notes clean again) as it does a block the runtime wrote while
/// read-only. Why that is exact: a guard's answer for a block is "written"
/// unless it is clean; every block the old way opened (those under the
/// range and, of those guarded together with their other views, the other
/// views' blocks) is here not clean, and noted so after the bytes are
/// there, so a guard that finds it clean took it before the write, like a
/// copy made just before the write lands; the journal stamps every page a
/// guard reports, for every copy alike (the copy that made the bytes takes
/// them again too, as before). A title write to such a block still faults
/// and opens it. The mapping cannot change while the bytes go in: the
/// views are looked up and written under [`title_memory_reading_now`].
pub(crate) fn write_back(at: usize, len: usize, pieces: &[(usize, *const u8, usize)]) -> bool {
    if !alias_back() || len == 0 {
        return false;
    }
    let end = at.saturating_add(len);
    if pieces.iter().any(|&(dst, _, n)| dst < at || dst.saturating_add(n) > end) {
        return false;
    }
    let Some(_reading) = title_memory_reading_now() else {
        return false;
    };
    let Some(targets) = crate::inplace::alias_targets(at, len) else {
        return false;
    };
    for &(dst, src, n) in pieces {
        let mut done = 0;
        while done < n {
            let here = dst + done;
            // The target piece holding `here` (they cover the range in order).
            let i = targets.partition_point(|&(a, _, _)| a <= here) - 1;
            let (a, bytes, alias) = targets[i];
            let k = (a + bytes - here).min(n - done);
            let mut wrote = 0;
            // SAFETY: our own view, read-write, of section pages a title view
            // shows (committed there, and so in every view); `src` holds `n`
            // bytes.
            let status = unsafe {
                NtWriteVirtualMemory(
                    -1isize as *mut _,
                    (alias + (here - a)) as *mut _,
                    src.add(done).cast(),
                    k,
                    &mut wrote,
                )
            };
            if status < 0 {
                return false;
            }
            done += k;
        }
    }
    // The bytes are there: every guard over them (at any view) reports
    // them written from now on.
    {
        let mut g = guards();
        let mark = |g: &mut Guards, start: usize, end: usize| {
            let blocks: Vec<usize> = g.protected.range(start / BLOCK..end.div_ceil(BLOCK)).copied().collect();
            for block in blocks {
                if g.clean.remove(&block) {
                    count(G_ALIAS_KEPT, 1);
                }
            }
        };
        mark(&mut g, at, end);
        let aliased: Vec<usize> = g.aliased.range(at / BLOCK..end.div_ceil(BLOCK)).copied().collect();
        for block in aliased {
            for alias in crate::inplace::pages_of(block * BLOCK) {
                if alias / BLOCK != block {
                    mark(&mut g, alias, alias.saturating_add(BLOCK));
                }
            }
        }
    }
    count(G_ALIAS_BACK, 1);
    // As `writing` and `crate::host::write_mapped` tell.
    crate::descriptor::host::remapped(at, len);
    for &(dst, _, n) in pieces {
        ours(dst, n);
    }
    true
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub(crate) fn writing(at: usize, len: usize) {
    writing_as(at, len, G_OPEN_OURS);
}

fn writing_as(at: usize, len: usize, why: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    open(&mut guards(), at, at.saturating_add(len), why);
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// [`writing`], for the runtime: the title's kernel reads into its own
/// memory (`fread`, DirectStorage). With [`burst`] what was asked of the
/// range stands no longer (a length saturated by `fread` lets go of all
/// above `at`); DirectStorage's reads finish on a thread of the runtime,
/// at no moment the epoch knows, and say so with [`title_memory_written`].
pub fn kernel_will_write(at: usize, len: usize) {
    burst_drop(at, len);
    writing_as(at, len, G_OPEN_KERNEL);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    // Neither the kernel nor the guards may have seen it, and it lands at
    // no moment the epoch knows: what was asked of the range stands no
    // longer ([`burst`]), whatever `page_writes` says. A plain address
    // (DirectStorage's read into it is done) is let go here: the kernel's
    // bits hold the write. Physical pages are let go after their guards
    // are opened below (an asking between would find them clean).
    if !pages {
        burst_drop(at, len);
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end, G_OPEN_PAGES);
        }
    }
    if pages {
        burst_drop(at, len);
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let mut g = guards();
    for &(at, n) in &ranges {
        if open_here(&mut g, at, at.saturating_add(n), G_OPEN_MAPPED) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    drop(g);
    // The bytes guarded at those views can now be written through the new
    // one with no fault: what was asked of them stands no longer
    // ([`burst`]; after they are opened, as in `title_memory_remapped`).
    for &(at, n) in &ranges {
        burst_drop(at, n);
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    Remapping(MAPPING.write().unwrap_or_else(|e| e.into_inner()))
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
    }
    // What was kept of its holes ([`guard_cache`]) stands no longer.
    let_go_still(&mut g, at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    drop(g);
    // What the range shows changed with no write: nothing asked of it
    // stands ([`burst`]). After the guards forgot it: an asking between
    // the two found the blocks clean and kept the range again.
    burst_drop(at, len);
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        if open(&mut g, at, at + 1, G_OPEN_FAULT) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    pub(super) fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod burst_tests {
    use super::tests::two_views;
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    thread_local! {
        /// [`burst`] is on for this thread alone (a test's).
        pub(super) static BURST_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// One burst test at a time (the epoch and the kept ranges are shared),
    /// with [`burst`] on for its thread and a title submission prepared.
    struct BurstTest(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>, #[allow(dead_code)] TitleSubmission);

    impl Drop for BurstTest {
        fn drop(&mut self) {
            burst_end();
            BURST_HERE.with(|b| b.set(false));
        }
    }

    fn burst_test() -> BurstTest {
        static ONE: Mutex<()> = Mutex::new(());
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        BURST_HERE.with(|b| b.set(true));
        let title = title_submission();
        // A new epoch: nothing kept from another test.
        epoch_moves(MOVED_BY_SUBMIT);
        burst_begin();
        BurstTest(one, title)
    }

    /// The stamp `pages` gives `page`, if any.
    fn stamp(pages: &[(usize, u64)], page: usize) -> Option<u64> {
        pages.iter().find(|&&(p, _)| p == page).map(|&(_, w)| w)
    }

    #[test]
    fn kept_ranges_join_and_let_go() {
        let mut set = Vec::new();
        keep(&mut set, 10, 20);
        keep(&mut set, 30, 40);
        assert!(covered(&set, 12, 20) && covered(&set, 30, 31) && !covered(&set, 19, 21) && !covered(&set, 5, 6));
        keep(&mut set, 20, 30);
        assert_eq!(set, [(10, 40)], "touching ranges join");
        keep(&mut set, 50, 60);
        keep(&mut set, 5, 55);
        assert_eq!(set, [(5, 60)], "a range over several joins them all");
        assert!(let_go(&mut set, 20, 30));
        assert_eq!(set, [(5, 20), (30, 60)]);
        assert!(!let_go(&mut set, 20, 30), "nothing there");
        assert!(let_go(&mut set, 0, 35));
        assert_eq!(set, [(35, 60)]);
        assert!(let_go(&mut set, 0, usize::MAX));
        assert!(set.is_empty());
    }

    /// `VICTORY_ASK_BURST`, write-watched memory: within an epoch a refresh
    /// answers from the burst's asking, so a title write after it is not
    /// reported (not the business of the submissions let in before the
    /// epoch began) until the epoch moves; our own write is reported at
    /// once; a remap lets the range go.
    #[test]
    fn a_burst_answers_from_its_asking_until_the_epoch_moves() {
        let _burst = burst_test();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            as usize;
        assert_ne!(p, 0);
        let (start, end, first) = (p, p + 4 * PAGE, p / PAGE);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { (at as *mut u8).write_volatile(1) }
        };
        let (now, before) = refresh_writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        assert!(covered(&JOURNAL.lock().unwrap().burst, first, first + 4), "the asking is kept");
        // The title writes page 1 after the asking.
        write(p + PAGE + 8);
        let (_, after) = refresh_writes(start, end, false).expect("watched");
        assert_eq!(stamp(&after, first + 1), None, "a title write after the burst's asking waits for the next epoch");
        // A write of ours into page 2, told once its bytes are there.
        write(p + 2 * PAGE + 16);
        ours(p + 2 * PAGE + 16, 1);
        let (later, ours_seen) = refresh_writes(start, end, false).expect("watched");
        assert!(later > now);
        assert_eq!(stamp(&ours_seen, first + 2), Some(later), "our write is reported at once, as written at the answer's asking");
        assert_eq!(stamp(&ours_seen, first + 1), None);
        // A remap of page 1 lets it go: the next refresh asks the kernel.
        title_memory_remapped(p + PAGE, PAGE);
        assert!(!covered(&JOURNAL.lock().unwrap().burst, first, first + 4));
        let (asked, remapped) = refresh_writes(start, p + 2 * PAGE, false).expect("watched");
        assert_eq!(stamp(&remapped, first + 1), Some(asked), "asked again after the remap");
        // A write in page 3, then a new epoch: asked again, reported.
        write(p + 3 * PAGE);
        let (_, kept) = refresh_writes(start, end, false).expect("watched");
        assert_eq!(stamp(&kept, first + 3), None);
        burst_end();
        epoch_moves(MOVED_BY_SUBMIT);
        burst_begin();
        let (next, moved) = refresh_writes(start, end, false).expect("watched");
        assert_eq!(stamp(&moved, first + 3), Some(next), "the next epoch's asking finds the title's write");
        // Not on a thread that prepares no title submission, nor through
        // `writes`: asked each time, as before.
        write(p + 3 * PAGE);
        let (plain, asked_again) = writes(start, end, false).expect("watched");
        assert_eq!(stamp(&asked_again, first + 3), Some(plain));
        // A step of ours that does not say where it wrote: nothing stands.
        unknown_written();
        assert!(JOURNAL.lock().unwrap().burst.is_empty());
        // Not freed: the journal keeps its pages' last writes, and a test
        // given the same addresses would find them written.
    }

    /// `VICTORY_ASK_BURST`, two views of the same pages, each kept after a
    /// guard pass: a write of ours through one view is reported at the
    /// other from the journal (the guards are not asked again within the
    /// epoch); the title's write through a view after the asking waits for
    /// the next epoch, whose guard pass reports it.
    #[test]
    fn a_burst_reports_our_write_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let _burst = burst_test();
        let (section, one, two) = two_views(SIZE);
        let (p1, p2) = (one / PAGE, two / PAGE);
        let (_, taken) = refresh_writes(one, one + SIZE, true).expect("a view");
        assert_eq!(taken.len(), 2, "the first guard pass takes the pages in");
        refresh_writes(two, two + SIZE, true).expect("a view");
        {
            let j = JOURNAL.lock().unwrap();
            assert!(covered(&j.burst, p1, p1 + 2) && covered(&j.burst, p2, p2 + 2), "both views kept");
        }
        let (now, _) = refresh_writes(one, one + SIZE, true).expect("a view");
        // Ours through view two, block 1, as a landing writes: the guards
        // opened first, the bytes, then the journal told.
        writing(two + BLOCK, 8);
        // SAFETY: view two, opened just now.
        unsafe { ((two + BLOCK) as *mut u8).write_volatile(7) };
        ours(two + BLOCK, 8);
        let (later, at_one) = refresh_writes(one, one + SIZE, true).expect("a view");
        assert!(later > now);
        assert_eq!(stamp(&at_one, p1 + 1), Some(later), "our write through view two is reported at view one");
        assert!(stamp(&at_one, p1).is_none_or(|w| w <= now), "block 0 not written");
        // The title writes block 0 through view one (the fault opens it).
        // SAFETY: view one; the guard's handler opens the block.
        unsafe { (one as *mut u8).write_volatile(9) };
        let (_, within) = refresh_writes(one, one + SIZE, true).expect("a view");
        assert!(stamp(&within, p1).is_none_or(|w| w <= now), "the title's write after the asking waits for the next epoch");
        burst_end();
        epoch_moves(MOVED_BY_SUBMIT);
        burst_begin();
        let (next, moved) = refresh_writes(one, one + SIZE, true).expect("a view");
        assert_eq!(stamp(&moved, p1), Some(next), "the next epoch's guard pass reports it");
        // Told unmapped (and left mapped: the journal keeps the pages' last
        // writes, and a test given the same addresses would find them
        // written).
        title_memory_remapped(one, SIZE);
        title_memory_remapped(two, SIZE);
        let j = JOURNAL.lock().unwrap();
        assert!(!covered(&j.burst, p1, p1 + 1) && !covered(&j.burst, p2, p2 + 1), "unmapped views are let go");
        let _ = section;
    }
}

#[cfg(test)]
mod small_tests {
    use super::*;

    /// `VICTORY_WATCH_4K`: the journal's 4 KiB stamps follow the kernel's
    /// answers; a note of a whole page (the guards, our own writes) makes
    /// all of it written; a note out of order, or no stamps at all, reads
    /// as the whole page.
    #[test]
    fn small_stamps_follow_the_kernel_and_fall_back_whole() {
        SMALL_HERE.with(|s| s.set(true));
        // Pages no test maps.
        let (page, other) = (usize::MAX / PAGE - 10, usize::MAX / PAGE - 11);
        let with = |f: &dyn Fn(&mut Journal)| f(&mut JOURNAL.lock().unwrap());
        with(&|j| note(j, page, 10, 1 << 3));
        assert_eq!(small_written(page, 5), 1 << 3);
        assert_eq!(small_written(page, 10), 0);
        with(&|j| note(j, page, 12, 1 << 7));
        assert_eq!(small_written(page, 10), 1 << 7);
        assert_eq!(small_written(page, 5), 1 << 3 | 1 << 7);
        assert_eq!(small_written(page, 0), ALL_SMALL, "never taken: all of it");
        with(&|j| note(j, page, 14, ALL_SMALL));
        assert_eq!(small_written(page, 13), ALL_SMALL);
        // Out of order: a part noted lower than the page's stamp.
        with(&|j| note(j, page, 11, 1 << 1));
        assert_eq!(small_written(page, 12), ALL_SMALL);
        // No 4 KiB stamps for a page: all of it.
        with(&|j| {
            j.written.insert(other, 20);
        });
        assert_eq!(small_written(other, 15), ALL_SMALL);
        assert_eq!(small_bit(PAGE * 3 + 5 * KERNEL_PAGE + 7), 1 << 5);
        SMALL_HERE.with(|s| s.set(false));
        assert_eq!(small_written(page, 13), ALL_SMALL, "without the switch: all of it");
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_MAPPED, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc2, VirtualFree, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info
    }

    /// The kept ranges of blocks `[first, last)`.
    fn kept(first: usize, last: usize) -> Vec<(usize, usize)> {
        let g = guards();
        g.still.iter().filter(|&(&s, &e)| s < last && e > first).map(|(&s, &e)| (s, e)).collect()
    }

    /// Holes of a placeholder are kept once asked, answered from what is
    /// kept, and let go when a commit, a mapping or a free is told; a block
    /// committed through the told path is seen.
    #[test]
    fn kept_holes_follow_every_told_change() {
        CACHE_HERE.with(|c| c.set(true));
        // SAFETY: a fresh placeholder of four blocks and a section of four.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (4 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            (p, section)
        };
        title_placeholder_reserved(p, 4 * BLOCK);
        let b = p / BLOCK;
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        // SAFETY: splits the placeholder and maps block 1 of the section there.
        let middle = unsafe {
            VirtualFree((p + BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                (p + BLOCK) as *const _,
                BLOCK as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(middle.Value as usize, p + BLOCK);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 4 * BLOCK), Some((0..4).flat_map(pages).collect()));
        // The holes before and after the view are kept.
        assert_eq!(kept(b, b + 4), [(b, b + 1), (b + 2, b + 4)]);
        assert_eq!(guard(p, p + 4 * BLOCK), Some(Vec::new()), "nothing written since");
        // Block 3 committed by a call the runtime tells of (the title's
        // `VirtualAlloc2` through `victory-hle`'s wrapper).
        // SAFETY: splits off block 3 and replaces it with committed memory.
        unsafe {
            VirtualFree((p + 3 * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                (p + 3 * BLOCK) as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_eq!(at, p + 3 * BLOCK);
        }
        title_memory_changed(p + 3 * BLOCK, BLOCK);
        assert!(kept(b + 3, b + 4).is_empty(), "let go");
        assert_eq!(guard(p, p + 4 * BLOCK), Some(pages(3).collect()), "the commit is seen");
        assert_eq!(kept(b, b + 4), [(b, b + 1), (b + 2, b + 3)]);
        // The view unmapped by the runtime: its block is a hole again, and
        // the holes around it stay kept.
        // SAFETY: our view, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER) };
        title_memory_remapped(p + BLOCK, BLOCK);
        let gone_view = query(p + BLOCK);
        eprintln!("a placeholder left by a view: type {:#x} (MEM_MAPPED {MEM_MAPPED:#x})", gone_view.Type);
        assert_eq!(guard(p, p + 4 * BLOCK), Some(pages(1).collect()));
        assert!(kept(b + 1, b + 2).iter().any(|&(s, e)| s <= b + 1 && e >= b + 2), "the new hole is kept");
        assert_eq!(guard(p, p + 4 * BLOCK), Some(Vec::new()));
        // Freed: anyone may take the addresses now; nothing kept there.
        // SAFETY: the placeholder pieces and the committed block.
        unsafe {
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
        title_memory_released(p, None);
        assert!(kept(b, b + 4).is_empty());
        assert!(guards().placeholders.range(p..p + 4 * BLOCK).next().is_none());
        // Free memory is never kept.
        let _ = guard(p, p + 4 * BLOCK);
        assert!(kept(b, b + 4).is_empty());
        title_memory_remapped(p, 4 * BLOCK);
        // SAFETY: our section handle.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
        CACHE_HERE.with(|c| c.set(false));
    }

    /// Reservations that are no placeholder of the title's are never kept.
    #[test]
    fn holes_outside_the_titles_placeholders_are_asked_every_time() {
        CACHE_HERE.with(|c| c.set(true));
        // SAFETY: a fresh placeholder, not told.
        let p = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                2 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize
        };
        assert_ne!(p, 0);
        let _ = guard(p, p + 2 * BLOCK);
        let _ = guard(p, p + 2 * BLOCK);
        assert!(kept(p / BLOCK, p / BLOCK + 2).is_empty());
        // SAFETY: our placeholder.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        title_memory_remapped(p, 2 * BLOCK);
        CACHE_HERE.with(|c| c.set(false));
    }

    /// Shaders' bytes put back through a view of our own: a copy at the
    /// title's other view of the same pages sees them, the guarded block
    /// stays read-only, and the copy at the written view sees them too.
    #[test]
    fn a_write_through_the_alias_is_seen_and_opens_no_guard() {
        ALIAS_HERE.with(|a| a.set(true));
        const SIZE: usize = 2 * BLOCK;
        // SAFETY: a committed pagefile section, two views of it.
        let (section, a, b) = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let a = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            let b = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert!(a != 0 && b != 0);
            (section, a, b)
        };
        crate::inplace::title_memory_section(section as usize, SIZE as u64, true);
        crate::inplace::title_memory_view(a, SIZE, section as usize, 0);
        crate::inplace::title_memory_view(b, SIZE, section as usize, 0);
        // Both copies take everything; nothing written since.
        for view in [a, b] {
            assert!(guard(view, view + SIZE).is_some());
        }
        for view in [a, b] {
            assert_eq!(guard(view, view + SIZE), Some(Vec::new()));
        }
        assert_eq!(query(a).Protect, PAGE_READONLY);
        let bytes = *b"what the shaders wrote";
        assert!(write_back(a + 100, bytes.len(), &[(a + 100, bytes.as_ptr(), bytes.len())]));
        // Still read-only at both views: no guard was opened.
        assert_eq!(query(a).Protect, PAGE_READONLY);
        assert_eq!(query(b).Protect, PAGE_READONLY);
        // SAFETY: inside both views.
        let (at_a, at_b) = unsafe {
            (
                std::slice::from_raw_parts((a + 100) as *const u8, bytes.len()),
                std::slice::from_raw_parts((b + 100) as *const u8, bytes.len()),
            )
        };
        assert_eq!((at_a, at_b), (&bytes[..], &bytes[..]));
        // The copy at the other view and the one at the written view see it.
        assert_eq!(guard(b, b + SIZE), Some((b / PAGE..b / PAGE + 1).collect()));
        assert_eq!(guard(a, a + SIZE), Some((a / PAGE..a / PAGE + 1).collect()));
        assert_eq!(guard(a, a + SIZE), Some(Vec::new()));
        // A range that is no view is left to the caller.
        let plain = [0u8; 8];
        assert!(!write_back(plain.as_ptr() as usize, 8, &[(plain.as_ptr() as usize, bytes.as_ptr(), 8)]));
        for view in [a, b] {
            title_memory_remapped(view, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        }
        // SAFETY: our section handle.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
        ALIAS_HERE.with(|a| a.set(false));
    }
}
