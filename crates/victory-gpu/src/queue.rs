//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value; with
    /// `VICTORY_ASK_BURST=1`, whether memory met it when the title made the
    /// submission ([`held_value`]; false without the switch).
    Value(crate::list::ValueWait, bool),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
    /// With [`behind`]: the submission at the head of the line is being
    /// prepared and sent by our thread, with the line unlocked, so the
    /// title can add to its end meanwhile; whatever is added stays behind
    /// this (the line is not empty), signals too.
    Running,
    /// With [`present_queued`]: the title's present (its number), in every
    /// queue's line. A line stands at it until every line does; then what
    /// the lines held before it has been sent (forced as a present forces,
    /// [`forces`]) and the present runs ([`run_present`]).
    Present(u64),
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Every live queue (their addresses): a queued present goes into each
/// one's line ([`present_queued`]). Taken before a line and before
/// [`WAITING`] and [`PRESENTS`], never while one of them is held.
#[cfg(windows)]
static QUEUES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// A present the title made and the queues have not run yet
/// ([`present_queued`]).
#[cfg(windows)]
struct Queued {
    number: u64,
    /// The plane's first resource (a reference of ours), or null.
    resource: usize,
    /// The planes over it ([`Shown::over`]; references of ours).
    over: Vec<(usize, Option<[i32; 4]>)>,
    /// When the title called it.
    at: std::time::Instant,
}

#[cfg(windows)]
struct Presents {
    /// The one queued and not yet taken from the lines (at most one: the
    /// title waits for it before it queues the next).
    pending: Option<Queued>,
    /// Presents queued so far, and run so far.
    queued: u64,
    done: u64,
}

#[cfg(windows)]
static PRESENTS: std::sync::Mutex<Presents> = std::sync::Mutex::new(Presents { pending: None, queued: 0, done: 0 });
/// Notified when a queued present has run.
#[cfg(windows)]
static PRESENT_RAN: std::sync::Condvar = std::sync::Condvar::new();

/// Counters of the line "present queue per frame:" ([`present_line`]):
/// 0 µs the title waited in a present for the present before it, 1 such
/// presents, 2 µs from a queued present's call to its run, 3 presents run
/// from the lines, 4 submission parts the lines held when a present was
/// queued, 5 µs the submitting thread stood idle, 6 µs title waits at frame
/// events, page mappings and blocking fence waits for a queued present.
#[cfg(windows)]
static PRESENT_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The submitting thread ([`worker`]) is gone (it panicked): whoever
/// waits for a queued present runs the lines itself.
#[cfg(windows)]
static WORKER_GONE: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if !behind() && lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    // A frame shot learns that its frame's lists are being submitted.
    #[cfg(feature = "diagnostics")]
    if crate::shot::recording() {
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                crate::shot::submitted(h);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(held_value));
                held.push(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    // A frame shot learns that its frame's lists are being submitted.
    #[cfg(feature = "diagnostics")]
    if crate::shot::recording() {
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                crate::shot::submitted(h);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(held_value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if !all && behind() {
        // A thread of ours runs what is free to run ([`behind`]).
        wake();
        return;
    }
    release_held_now(all);
}

/// Whether a submission is only put in its queue's line by the thread
/// that submits it, and prepared and sent by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights and lists cut at their waits,
/// both defaults).
///
/// Why: the profile of run 213 (292 ms a frame) has the title's render
/// thread inside `queue::execute` for 202 ms of every frame: 155 ms in
/// `Host::submit` (preparing: the copies of title memory, the write
/// watch, descriptors, textures; and waiting for flights), while its five
/// recording threads stand idle 78 % of the time and the card 43 %. The
/// title's thread does nothing with the result of that work: it only has
/// to be done before the lists run, in order.
///
/// With the switch a submission's lists are taken from the title's lists
/// (as they already are when the queue holds anything) and put behind
/// the queue's line; one thread of ours ([`worker`]) runs the line in
/// order. A signal of the queue goes behind them, as it does behind
/// anything held. Everything that must see earlier submissions done runs
/// the line itself first: a present, and every submission of ours that
/// is waited for ([`before_sync`]).
///
/// What it assumes: title memory a submission reads is not rewritten by
/// the title between its submit call and the moment our thread prepares
/// it, some milliseconds later. On the console the card reads that
/// memory when it runs the list, later still, so a title that rewrote it
/// earlier would be wrong there too.
#[cfg(windows)]
pub(crate) fn behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") && crate::host::late() && cuts();
        if on {
            tracing::info!("submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)");
            let _ = std::thread::Builder::new().name("victory-submit".into()).spawn(worker);
        }
        on
    })
}

/// Whether there is something for [`worker`] to look at.
#[cfg(windows)]
static WORK: (std::sync::Mutex<bool>, std::sync::Condvar) = (std::sync::Mutex::new(false), std::sync::Condvar::new());

#[cfg(windows)]
fn wake() {
    *lock(&WORK.0) = true;
    WORK.1.notify_one();
}

/// The thread of [`behind`]: runs what queues hold as far as it is free
/// to run, each time something was added or a fence moved.
#[cfg(windows)]
fn worker() {
    struct Gone;
    impl Drop for Gone {
        fn drop(&mut self) {
            WORKER_GONE.store(true, Ordering::Release);
            let _p = lock(&PRESENTS);
            PRESENT_RAN.notify_all();
        }
    }
    let _gone = Gone;
    crate::framelog::keep_on_fast_cores("victory-submit");
    loop {
        {
            let mut work = lock(&WORK.0);
            let idle = std::time::Instant::now();
            while !*work {
                work = WORK.1.wait(work).unwrap_or_else(|e| e.into_inner());
            }
            *work = false;
            PRESENT_STATS[5].fetch_add(idle.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let started = std::time::Instant::now();
        let (user, kernel) = crate::framelog::thread_times();
        if crate::framelog::on() {
            crate::framelog::add(crate::framelog::T::WorkerLooks, 1);
            if crate::framelog::on_slow_core() {
                crate::framelog::add(crate::framelog::T::WorkerSlow, 1);
            }
        }
        release_held_now(false);
        let (user_now, kernel_now) = crate::framelog::thread_times();
        crate::framelog::add(crate::framelog::T::WorkerUs, started.elapsed().as_micros() as u64);
        crate::framelog::add(crate::framelog::T::WorkerUserUs, user_now.saturating_sub(user));
        crate::framelog::add(crate::framelog::T::WorkerKernelUs, kernel_now.saturating_sub(kernel));
    }
}

/// Whether the title's present is queued behind what its frame submitted
/// and runs on the submitting thread ([`worker`]) when that is sent, while
/// the title goes on with the next frame (`VICTORY_PRESENT_QUEUED=1`; off
/// by default; only with [`behind`] and the present sent ahead,
/// `crate::host::late_free_present`, both of which the default relay
/// gives; off while frames are captured or listed).
///
/// Why: with [`behind`] alone the title's present waited for our thread
/// to prepare and send every submission of the frame (135 of 155 ms a
/// frame in `lock`, profile of 2026-11-25): the title built frame N+1 only
/// after frame N was sent, and our thread stood idle while it did.
///
/// What a present did, and where it is now:
/// * what the queues hold before it runs first, in order, and what is
///   still held then is forced ([`forces`]): the queued present
///   ([`Held::Present`]) is in every queue's line, a line stands at it,
///   and when nothing else moves the lines are forced up to it, never
///   past it ([`release_held_now`]); what the title gives the queues after
///   the call stays behind it;
/// * fences: a signal the title gives a queue after the call is held
///   behind the present (the line is not empty), so it is set after the
///   frame before it has been sent, as before; nothing is signalled at a
///   present itself;
/// * the frame counter (`frames_presented`, the frame's statistics
///   and log lines, captures) moves when the present runs, on our thread:
///   the submissions of frame N are prepared with the counter as before;
///   the frame number (`crate::frame::current`) seen by the thread that
///   prepares is the one of the present's call while it is queued;
/// * back-pressure: the title never runs more than one frame ahead. A
///   present waits for the present before it to have run (not for what
///   was given after it), and so do the things that the console orders
///   behind the card's work or that tell the title a frame is done: page
///   mapping updates (`copy_page_mappings`, which run at once), frame
///   events other than the origin (a flip follows the frame's work on the
///   console), blocking fence waits, and every submission of ours that
///   waits (`before_sync` runs the lines through the present).
///
/// What it assumes beyond [`behind`]: title memory a submission of frame
/// N reads may now be rewritten by the title in frame N+1, before our
/// thread prepares it, only where the console lets the card read it then
/// too: there the card runs frame N while the title builds frame N+1, and
/// the title learns that it is done only from fences, bottom-of-pipe
/// writes and frame events, all of which come after it is prepared here.
#[cfg(windows)]
pub(crate) fn present_queued() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var_os("VICTORY_PRESENT_QUEUED").is_some_and(|v| v == "1") {
            return false;
        }
        let capture = ["VICTORY_CAPTURE", "VICTORY_CAPTURE_FRAMES", "VICTORY_CAPTURE_WORLD", "VICTORY_CAPTURE_WORLD_ALSO"]
            .iter()
            .any(|v| std::env::var_os(v).is_some());
        let on = behind() && crate::host::late_free_present() && !capture;
        if on {
            crate::frame::before_events(event_waits_for_present);
            tracing::info!("the title's present is queued behind its frame's submissions (VICTORY_PRESENT_QUEUED=1)");
        } else {
            tracing::warn!(
                async_submit = behind(),
                present_sent_ahead = crate::host::late_free_present(),
                capture,
                "VICTORY_PRESENT_QUEUED=1 does nothing here: it needs VICTORY_ASYNC_SUBMIT=1, the present sent ahead and no frame captures"
            );
        }
        on
    })
}

/// Waits (at most `timeout_ms`) until every queued present has run:
/// whether they have. Counted in `PRESENT_STATS[stat]` (µs).
#[cfg(windows)]
fn wait_for_presents(timeout_ms: u32, stat: usize) -> bool {
    let started = std::time::Instant::now();
    let limit = std::time::Duration::from_millis(u64::from(timeout_ms));
    let mut presents = lock(&PRESENTS);
    if presents.done >= presents.queued {
        return true;
    }
    let ran = loop {
        if WORKER_GONE.load(Ordering::Acquire) {
            // Nobody else runs the lines: this thread does.
            drop(presents);
            release_held_now(false);
            presents = lock(&PRESENTS);
            if presents.done >= presents.queued {
                break true;
            }
        }
        let left = limit.saturating_sub(started.elapsed());
        if left.is_zero() {
            break false;
        }
        presents = PRESENT_RAN
            .wait_timeout(presents, left.min(std::time::Duration::from_millis(50)))
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if presents.done >= presents.queued {
            break true;
        }
    };
    drop(presents);
    PRESENT_STATS[stat].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    ran
}

/// A wait of the title for a frame event other than the origin
/// (`crate::frame::wait`): first the queued present, if any.
#[cfg(windows)]
fn event_waits_for_present(timeout_ms: u32) -> bool {
    wait_for_presents(timeout_ms, 6)
}

/// With [`present_queued`]: before something the title does at once that
/// the console orders behind the frame before (see there), the queued
/// present runs.
#[cfg(windows)]
pub(crate) fn wait_for_queued_present() {
    if present_queued() {
        wait_for_presents(u32::MAX, 6);
    }
}

/// The present the title calls is queued ([`present_queued`]): first the
/// one before it has run (back-pressure), then this one goes into every
/// queue's line, and the submitting thread is woken. `resource` is the
/// plane's first resource or null.
#[cfg(windows)]
fn queue_present(shown: Shown) {
    // Kept until the present has run: the title may let them go first.
    for resource in std::iter::once(shown.base).chain(shown.over.iter().map(|&(r, _)| r as This)) {
        if !resource.is_null() {
            object::add_ref(resource);
        }
    }
    enqueue_present_over(shown);
    release_held(false);
}

/// [`queue_present`] but for the waking: the present before has run, then
/// this one goes into every queue's line. Its number.
#[cfg(all(windows, test))]
fn enqueue_present(resource: This) -> u64 {
    enqueue_present_over(Shown {
        base: resource,
        over: Vec::new(),
    })
}

/// The present before has run, then this one, with the planes over its
/// first, goes into every queue's line. Its number.
#[cfg(windows)]
fn enqueue_present_over(shown: Shown) -> u64 {
    let resource = shown.base;
    {
        let presents = lock(&PRESENTS);
        let ahead = presents.done < presents.queued;
        drop(presents);
        if ahead {
            PRESENT_STATS[1].fetch_add(1, Ordering::Relaxed);
            wait_for_presents(u32::MAX, 0);
        }
    }
    let queues = lock(&QUEUES);
    let number = {
        let mut presents = lock(&PRESENTS);
        presents.queued += 1;
        let number = presents.queued;
        presents.pending = Some(Queued {
            number,
            resource: resource as usize,
            over: shown.over,
            at: std::time::Instant::now(),
        });
        crate::frame::present_queued_in(crate::frame::begun());
        number
    };
    let mut parts = 0;
    for &q in queues.iter() {
        // SAFETY: a live queue (released ones leave the list).
        let mut held = lock(unsafe { &(*(q as *const Queue)).held });
        parts += held.iter().filter(|h| matches!(h, Held::Run(..))).count() as u64;
        held.push(Held::Present(number));
    }
    PRESENT_STATS[4].fetch_add(parts, Ordering::Relaxed);
    if queues.is_empty() {
        drop(queues);
        // No line to stand in (not reached: a present is a queue's).
        let _ = run_present(number);
        return number;
    }
    let mut waiting = lock(&WAITING);
    for &q in queues.iter() {
        if !waiting.contains(&q) {
            waiting.push(q);
        }
    }
    number
}

/// Runs the queued present `number` if every queue's line stands at it
/// (or has none): takes it from the lines and does what a present does
/// once the queues have run ([`present_now`]). Whether it ran. Called by
/// the one releaser ([`release_held_now`]).
#[cfg(windows)]
fn run_present(number: u64) -> bool {
    let queued = {
        let queues = lock(&QUEUES);
        let lines: Vec<&std::sync::Mutex<Vec<Held>>> = queues
            .iter()
            // SAFETY: live queues (released ones leave the list).
            .map(|&q| unsafe { &(*(q as *const Queue)).held })
            .collect();
        let at_it = |held: &Vec<Held>| matches!(held.first(), Some(&Held::Present(n)) if n == number);
        if !lines.iter().all(|line| {
            let held = lock(line);
            held.is_empty() || at_it(&held)
        }) {
            return false;
        }
        for (line, &q) in lines.iter().zip(queues.iter()) {
            let mut held = lock(line);
            if at_it(&held) {
                held.remove(0);
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        let mut presents = lock(&PRESENTS);
        let queued = presents.pending.take_if(|p| p.number == number);
        // Before the title can queue the next one (it waits for `done`).
        crate::frame::present_ran();
        queued
    };
    let resource = queued.as_ref().map_or(0, |q| q.resource) as This;
    let over = queued.as_ref().map(|q| q.over.clone()).unwrap_or_default();
    if let Some(q) = &queued {
        PRESENT_STATS[2].fetch_add(q.at.elapsed().as_micros() as u64, Ordering::Relaxed);
        PRESENT_STATS[3].fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(test)]
    tests::trace(format!("present {number}"));
    let shown = Shown { base: resource, over };
    present_now(&shown);
    // Ours, taken in `queue_present`.
    for resource in std::iter::once(resource).chain(shown.over.iter().map(|&(r, _)| r as This)) {
        if !resource.is_null() {
            object::release_through_table(resource);
        }
    }
    let mut presents = lock(&PRESENTS);
    presents.done = presents.done.max(number);
    PRESENT_RAN.notify_all();
    true
}

/// The present queued and not yet run, if any.
#[cfg(windows)]
fn pending_present() -> Option<u64> {
    lock(&PRESENTS).pending.as_ref().map(|p| p.number)
}

/// The line "present queue per frame:" (with [`behind`]), beside the
/// frame line's others; `frames` presented since the last.
#[cfg(windows)]
pub(crate) fn present_line(frames: f64) {
    if !behind() {
        return;
    }
    let s: Vec<u64> = PRESENT_STATS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let per = |v: u64| v as f64 / frames.max(1.0);
    let ran = s[3].max(1) as f64;
    tracing::info!(
        "present queue per frame: the title waited {:.1} ms in {:.2} presents for the present before it, {:.1} ms at frame events, \
         page mappings and fence waits for it; a present ran {:.1} ms after its call, the lines holding {:.1} submission parts at \
         the call; the submitting thread stood idle {:.1} ms (VICTORY_PRESENT_QUEUED {})",
        per(s[0]) / 1000.0,
        per(s[1]),
        per(s[6]) / 1000.0,
        s[2] as f64 / ran / 1000.0,
        s[4] as f64 / ran,
        per(s[5]) / 1000.0,
        if present_queued() { "on" } else { "off" }
    );
}

#[cfg(windows)]
thread_local! {
    /// This thread is inside [`release_held_now`].
    static RELEASING_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Before a submission of ours that is waited for, with [`behind`]: what
/// the queues hold and is free to run runs first, on this thread, so the
/// submission keeps its place behind them.
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind() && !RELEASING_HERE.get() {
        release_held_now(false);
    }
}

#[cfg(windows)]
fn release_held_now(all: bool) {
    // One caller at a time, so a queue's submissions keep their order.
    static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if lock(&WAITING).is_empty() {
        return;
    }
    let _one = lock(&RELEASING);
    let was_here = RELEASING_HERE.replace(true);
    // (What the frame counter says to this thread: `crate::frame::current`.)
    let was_preparing = crate::frame::preparing(true);
    struct Leave(bool, bool);
    impl Drop for Leave {
        fn drop(&mut self) {
            RELEASING_HERE.set(self.0);
            crate::frame::preparing(self.1);
        }
    }
    let _leave = Leave(was_here, was_preparing);
    loop {
        if drain(all, false) {
            continue;
        }
        // Nothing moves any more. A queued present ([`present_queued`])
        // runs now, as the title's present did: what is still held before
        // it is forced first ([`forces`]), never what was given after it.
        let Some(number) = pending_present() else {
            break;
        };
        if forces() {
            while drain(true, true) {}
        }
        if !run_present(number) {
            break;
        }
    }
}

/// One pass of [`release_held_now`] over the waiting queues: each line run
/// as far as it may (`all`: forced), never past a queued present. `open`:
/// a forced part is prepared and sent with its line open, as an unforced
/// one is with [`behind`]. Whether anything moved.
#[cfg(windows)]
fn drain(all: bool, open: bool) -> bool {
    {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let line = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(line);
            loop {
                // With `VICTORY_ASK_BURST=1`: the wait at the head is passed
                // because memory meets it (whoever wrote it), or passed by
                // force (`crate::watch::epoch_moves`).
                let (mut by_memory, mut forced) = (false, false);
                match held.first() {
                    None | Some(Held::Running) | Some(Held::Present(_)) => break,
                    Some(&Held::Wait(fence, value))
                        if (!all || crate::watch::burst()) && crate::fence::completed(fence as This) < value =>
                    {
                        if !all {
                            break;
                        }
                        forced = true;
                    }
                    Some(Held::Value(wait, _)) if !all => match value_met_how(wait) {
                        None => break,
                        Some(memory) => by_memory = memory,
                    },
                    Some(_) => {}
                }
                match held.remove(0) {
                    Held::Running => {}
                    Held::Wait(..) => {
                        if forced {
                            crate::watch::epoch_moves(crate::watch::MOVED_BY_FORCE);
                        }
                    }
                    Held::Value(wait, met_when_made) => {
                        // Met in memory only since the title made the
                        // submission (the title may have written the value,
                        // and what it guards, since), or passed by force:
                        // what was asked before now stands no longer for
                        // what follows (with `VICTORY_ASK_BURST=1`).
                        if !met_when_made && (by_memory || all) {
                            crate::watch::epoch_moves(if all {
                                crate::watch::MOVED_BY_FORCE
                            } else {
                                crate::watch::MOVED_BY_WAIT
                            });
                        }
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(..))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w, _) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            if behind() && (!all || open) {
                                // The line is open while this part is
                                // prepared and sent: only this thread takes
                                // from its head (one releaser at a time).
                                held.insert(0, Held::Running);
                                drop(held);
                                host.execute_late(lists, order);
                                held = lock(line);
                                if matches!(held.first(), Some(Held::Running)) {
                                    held.remove(0);
                                }
                            } else {
                                host.execute_late(lists, order);
                            }
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        #[cfg(test)]
                        tests::trace(format!("signal {fence:#x} {value}"));
                        if !crate::host::late_signal(fence, value) {
                            crate::fence::set(fence as This, value);
                        }
                    }
                    // (Not reached: a line stands at it, above.)
                    Held::Present(_) => {}
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        moved
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

/// [`value_met`], and if so whether memory meets it (true), or flights in
/// the air will (false). Without `VICTORY_ASK_BURST=1` it is `value_met`
/// alone (and says false). A flight's write found by `late_met` once it
/// settled them is in memory, by whoever: true.
#[cfg(windows)]
fn value_met_how(wait: &crate::list::ValueWait) -> Option<bool> {
    if !crate::watch::burst() {
        return value_met(wait).then_some(false);
    }
    if wait.met() {
        return Some(true);
    }
    if crate::host::late() && crate::host::late_met(wait) {
        return Some(wait.met());
    }
    None
}

/// A held wait for a memory value; with `VICTORY_ASK_BURST=1`, noted with
/// whether memory meets it now, as the title makes the submission.
#[cfg(windows)]
fn held_value(wait: crate::list::ValueWait) -> Held {
    let met = crate::watch::burst() && wait.met();
    Held::Value(wait, met)
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
    });
    let hr = object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out);
    #[cfg(windows)]
    if hr == S_OK
        // SAFETY: checked by the result: the title's out pointer, written.
        && let made = unsafe { *out }
        && !made.is_null()
    {
        let mut queues = lock(&QUEUES);
        // A present queued before the queue was made: what the title gives
        // it now is of the next frame, behind that present.
        if let Some(number) = pending_present() {
            // SAFETY: the queue just made.
            lock(&unsafe { &*made.cast::<Queue>() }.held).push(Held::Present(number));
            lock(&WAITING).push(made as usize);
        }
        queues.push(made as usize);
    }
    hr
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    let left = object::release_boxed::<Queue>(this);
    #[cfg(windows)]
    if left == 0 {
        lock(&QUEUES).retain(|&q| q != this as usize);
        lock(&WAITING).retain(|&q| q != this as usize);
    }
    left
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    #[cfg(windows)]
    let started = std::time::Instant::now();
    execute_now(this, count, lists);
    #[cfg(windows)]
    {
        let us = started.elapsed().as_micros() as u64;
        crate::framelog::add(crate::framelog::T::ExecuteUs, us);
        crate::framelog::here(crate::framelog::H::ExecuteUs, us);
    }
}

fn execute_now(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    crate::watch::count(crate::watch::SYNC_EXECUTES, 1);
    // What the title wrote before this call may be read by these lists:
    // with `VICTORY_ASK_BURST=1` askings made before now stand no longer
    // for them (before they are put in a queue's line).
    #[cfg(windows)]
    crate::watch::epoch_moves(crate::watch::MOVED_BY_SUBMIT);
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(held_value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// The first present plane (`D3D12XBOX_PRESENT_PLANE_PARAMETERS`): frame
/// token, the plane's resources, a source rectangle for each (or none:
/// all of it), where each goes on the screen, the colour space and flags.
/// These offsets are the title's (run exp-pl: plane 0 read as token 1,
/// one 1920x1080 resource, source [0, 0, 1920, 1080], colour space 0,
/// flags 0). How far the next plane lies is not 48 bytes, the size of
/// these fields: read so, the second plane held no resources and a code
/// address where its colour space and flags would be. The distance is
/// found from the title's own planes ([`plane_stride`]).
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    source_rects: *const [i32; 4],
    placement: *const u8,
    color_space: u32,
    flags: u32,
}

/// What a present shows: the first plane's first resource (null: nothing),
/// and to draw over it, bottom first, the other resources of the planes
/// with their source rectangles ([`present_planes`]).
pub(crate) struct Shown {
    pub(crate) base: This,
    pub(crate) over: Vec<(usize, Option<[i32; 4]>)>,
}

/// Planes and resources a plane past which a present is not read: more
/// than the console shows, and a bound on what a bad pointer would make
/// us read.
const MOST_PLANES: usize = 4;
const MOST_RESOURCES: usize = 4;

/// The distances between two plane descriptions tried, nearest first: at
/// least the 48 bytes of the fields read, in steps of 8.
const PLANE_STRIDES: [usize; 11] = [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128];

/// Whether `p` can be a pointer of the title's: not null, 8-byte aligned,
/// in user space.
fn plausible<T>(p: *const T) -> bool {
    let at = p as usize;
    at != 0 && at.is_multiple_of(8) && at < 0x0000_8000_0000_0000
}

/// Reads title memory without faulting: `(address, into)`, false if a page
/// of it is not there (`crate::host::read_into`; a test's own).
type Reader<'a> = &'a dyn Fn(usize, &mut [u8]) -> bool;

fn word(read: Reader, at: usize) -> Option<u64> {
    let mut bytes = [0; 8];
    read(at, &mut bytes).then(|| u64::from_le_bytes(bytes))
}

/// The resource count, resources and source rectangles of the plane
/// described at `at`.
fn plane_header(read: Reader, at: usize) -> Option<(u32, usize, usize)> {
    let mut bytes = [0; 32];
    if !read(at, &mut bytes) {
        return None;
    }
    let word = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap_or([0; 8]));
    Some((word(8) as u32, word(16) as usize, word(24) as usize))
}

/// Whether `resource` is one of ours: its first word is the function table
/// `table` every resource starts with.
fn ours(read: Reader, resource: usize, table: usize) -> bool {
    plausible(resource as *const u8) && word(read, resource) == Some(table as u64)
}

/// Resource `at` of a plane's list `resources` (with its source
/// rectangle, from `rects` if given) if it is one of ours.
fn plane_resource(read: Reader, (resources, rects): (usize, usize), at: usize, table: usize) -> Option<(usize, Option<[i32; 4]>)> {
    let resource = word(read, resources + 8 * at)? as usize;
    if !ours(read, resource, table) {
        return None;
    }
    let rect = plausible(rects as *const u8)
        .then(|| {
            let mut bytes = [0; 16];
            read(rects + 16 * at, &mut bytes).then(|| std::array::from_fn(|i| i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]))))
        })
        .flatten();
    Some((resource, rect))
}

/// How far apart the title's plane descriptions lie: the nearest of
/// [`PLANE_STRIDES`] at which the second plane lists 1 to 4 resources of
/// ours (`None`: none does).
fn plane_stride(read: Reader, params: usize, table: usize) -> Option<usize> {
    PLANE_STRIDES.into_iter().find(|&stride| {
        plane_header(read, params + stride).is_some_and(|(count, resources, rects)| {
            (1..=MOST_RESOURCES as u32).contains(&count)
                && plausible(resources as *const u8)
                && plane_resource(read, (resources, rects), 0, table).is_some()
        })
    })
}

/// Whether a present shows every plane it is given, each over the one
/// before (the default; `VICTORY_PRESENT_PLANES=0` turns it off), rather
/// than the first plane's first resource alone. With the Series S profile the title draws its logos,
/// start-up videos, loading screen and HUD into a 3840x2160 plane of their
/// own (two textures, one a frame) over the 1920x1080 plane of the 3D
/// picture: shown alone, that one is black until the world draws into it
/// (run exp-boot2: 1,424 black frames, 66 s). The other planes are blended
/// over it with premultiplied alpha, scaled to the whole screen (their
/// placement is not read).
pub(crate) fn present_planes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PRESENT_PLANES").is_some_and(|v| v == "0"))
}

/// The resources present `planes` of `plane_parameters` shows ([`Shown`]);
/// with `all` false, the first plane's first one alone.
#[cfg(windows)]
fn shown(planes: u32, plane_parameters: *const Plane, all: bool) -> Shown {
    let read = |at: usize, into: &mut [u8]| crate::host::read_into(at as *const u8, into);
    shown_with(planes, plane_parameters, all, &read, crate::resource::functions_table())
}

#[cfg(not(windows))]
fn shown(planes: u32, plane_parameters: *const Plane, _all: bool) -> Shown {
    shown_with(planes, plane_parameters, false, &|_, _| false, 0)
}

/// [`shown`] with title memory read by `read`, and `table` the function
/// table our resources start with. The first plane's first resource is
/// read as before; everything else only through `read`, and only
/// resources of ours are taken.
fn shown_with(planes: u32, plane_parameters: *const Plane, all: bool, read: Reader, table: usize) -> Shown {
    let mut shown = Shown {
        base: std::ptr::null(),
        over: Vec::new(),
    };
    if plane_parameters.is_null() || planes == 0 {
        return shown;
    }
    // SAFETY: the title passes `planes` plane descriptions, the first of
    // them as `Plane` reads it.
    let first = unsafe { &*plane_parameters };
    if first.count > 0 && !first.resources.is_null() {
        // SAFETY: the plane lists `count` resources.
        shown.base = unsafe { *first.resources };
    }
    if !all {
        return shown;
    }
    let params = plane_parameters as usize;
    let lists = (first.resources as usize, first.source_rects as usize);
    for at in 1..(first.count as usize).min(MOST_RESOURCES) {
        shown.over.extend(plane_resource(read, lists, at, table));
    }
    if planes < 2 {
        return shown;
    }
    let Some(stride) = plane_stride(read, params, table) else {
        return shown;
    };
    for index in 1..(planes as usize).min(MOST_PLANES) {
        let Some((count, resources, rects)) = plane_header(read, params + index * stride) else {
            continue;
        };
        if count as usize > MOST_RESOURCES || !plausible(resources as *const u8) {
            continue;
        }
        for at in 0..count as usize {
            shown.over.extend(plane_resource(read, (resources, rects), at, table));
        }
    }
    shown
}

/// Diagnostics: a line for each new shape of the title's presents (how
/// many planes, the first plane, where the next ones lie and the resources
/// found in them, and the description's first 192 bytes as words), up to
/// 16: what [`present_planes`] would draw.
#[cfg(windows)]
fn note_planes(planes: u32, plane_parameters: *const Plane) {
    static SEEN: std::sync::Mutex<Vec<(u32, u32, Option<usize>)>> = std::sync::Mutex::new(Vec::new());
    if plane_parameters.is_null() || planes == 0 {
        return;
    }
    let read = |at: usize, into: &mut [u8]| crate::host::read_into(at as *const u8, into);
    let table = crate::resource::functions_table();
    let params = plane_parameters as usize;
    // SAFETY: the title passes `planes` plane descriptions.
    let first = unsafe { &*plane_parameters };
    let stride = (planes > 1).then(|| plane_stride(&read, params, table)).flatten();
    {
        let mut seen = lock(&SEEN);
        let shape = (planes, first.count, stride);
        if seen.contains(&shape) || seen.len() >= 16 {
            return;
        }
        seen.push(shape);
    }
    let describe = |resource: usize| {
        crate::resource::host_resource(resource as This).map_or_else(
            || "no host copy".to_owned(),
            |t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            },
        )
    };
    use std::fmt::Write;
    let mut text = format!(
        "[plane 0: token {:#x}, {} resources, colour space {}, flags {:#x}, placement {}",
        first.token,
        first.count,
        first.color_space,
        first.flags,
        if first.placement.is_null() { "none" } else { "given" },
    );
    if first.count > 0 && !first.resources.is_null() {
        // SAFETY: the plane lists `count` resources.
        let base = unsafe { *first.resources } as usize;
        // SAFETY: as many source rectangles if it has any.
        let rect = (!first.source_rects.is_null()).then(|| unsafe { *first.source_rects });
        let _ = write!(text, "; {base:#x} {} source {rect:?}", describe(base));
    }
    text.push(']');
    let found = shown_with(planes, plane_parameters, true, &read, table);
    for (resource, rect) in &found.over {
        let _ = write!(text, " [over: {resource:#x} {} source {rect:?}]", describe(*resource));
    }
    let mut bytes = [0u8; 192];
    let words: Vec<String> = if read(params, &mut bytes) {
        bytes.chunks_exact(8).map(|w| format!("{:#x}", u64::from_le_bytes(w.try_into().unwrap_or([0; 8])))).collect()
    } else {
        Vec::new()
    };
    tracing::info!(
        planes,
        stride = ?stride,
        shown = if present_planes() { "every plane, each over the one before" } else { "the first plane's first resource alone (VICTORY_PRESENT_PLANES=0)" },
        words = %words.join(" "),
        "a present of a new shape: {text}"
    );
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::fence::pace::signal_called(fence as usize, value);
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(fence as usize, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // The value is there: with `VICTORY_ASK_BURST=1` the journal is told.
        #[cfg(windows)]
        crate::watch::ours(at as usize, bytes);
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far, in every build (the flights' places in their
/// frame, `crate::host`).
#[cfg(windows)]
pub(crate) fn frames_presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    let hr = present_title(planes, plane_parameters);
    #[cfg(windows)]
    {
        crate::framelog::add(crate::framelog::T::PresentUs, presenting.elapsed().as_micros() as u64);
        crate::framelog::frame();
        #[cfg(feature = "diagnostics")]
        crate::fence::pace::frame();
    }
    hr
}

fn present_title(planes: u32, plane_parameters: *const Plane) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    // A present reads what the title wrote before it, and forces what the
    // queues hold (`VICTORY_ASK_BURST=1`: a new epoch).
    #[cfg(windows)]
    crate::watch::epoch_moves(crate::watch::MOVED_BY_PRESENT);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::profile::frame();
    // Queued behind the frame's submissions, run by our thread once they
    // are sent; the title goes on (`VICTORY_PRESENT_QUEUED=1`).
    #[cfg(windows)]
    note_planes(planes, plane_parameters);
    let shown = shown(planes, plane_parameters, present_planes());
    #[cfg(windows)]
    if present_queued() && crate::host::host().is_some() {
        queue_present(shown);
        return S_OK;
    }
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if crate::host::late() && !crate::host::late_free_present() {
        // (With `behind`: what the queues hold runs here first, and what
        // it sent is settled with the rest.)
        if behind() {
            release_held_now(false);
        }
        crate::host::settle_for_present();
        release_held_now(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held_now(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    release_held(forces());
    #[cfg(windows)]
    crate::framelog::add(crate::framelog::T::PresentLineUs, presenting.elapsed().as_micros() as u64);
    present_now(&shown);
    S_OK
}

/// What a present does once the queues have run what was given before it:
/// counts the frame and shows what `shown` names (a null base: nothing).
/// On the title's thread, or with [`present_queued`] on the thread that
/// runs the lines.
fn present_now(shown: &Shown) {
    let resource = shown.base;
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        crate::renderdoc::frame_drew(frame, crate::draw::drawn());
        crate::shot::present(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    if !resource.is_null()
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        // The planes over it, each in the state it was in (our list puts
        // it back).
        let over: Vec<crate::host::Over> = shown
            .over
            .iter()
            .filter(|&&(over, _)| over as This != resource)
            .filter_map(|&(over, rect)| {
                let texture = crate::resource::host_resource(over as This)?;
                let state = crate::resource::host_transition(over as This, PIXEL_SHADER_RESOURCE)
                    .map_or(PIXEL_SHADER_RESOURCE, |(_, before)| before);
                Some(crate::host::Over { resource: over, texture, state, rect })
            })
            .collect();
        let shown = host.present(texture, state, &over, frame);
        for over in &over {
            crate::resource::host_transition(over.resource as This, over.state);
        }
        crate::resource::host_transition(resource, state);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    #[cfg(not(windows))]
    let _ = resource;
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
extern "system" fn copy_page_mappings(
    _: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    // A queue's operation on the console, behind the frame before: with a
    // present queued, that frame is sent first (`VICTORY_PRESENT_QUEUED`).
    #[cfg(windows)]
    wait_for_queued_present();
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    /// Tests that make queues or queue presents take it: a queued present
    /// goes into every live queue's line.
    pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the lines ran, in order, while a test follows them.
    static TRACE: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);

    pub(super) fn trace(what: String) {
        if let Some(t) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            t.push(what);
        }
    }

    fn follow() {
        *TRACE.lock().unwrap() = Some(Vec::new());
    }

    fn traced() -> Vec<String> {
        TRACE.lock().unwrap().take().unwrap_or_default()
    }

    /// With `VICTORY_ASYNC_SUBMIT=1` a thread of ours runs the lines when
    /// woken; these tests run them themselves.
    fn skipped() -> bool {
        let on = behind();
        if on {
            eprintln!("skipped: VICTORY_ASYNC_SUBMIT=1 runs the queues' lines on a thread of its own");
        }
        on
    }

    fn new_queue() -> This {
        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        q
    }

    fn new_fence() -> This {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
        f
    }

    fn value(f: This) -> u64 {
        crate::fence::completed(f)
    }

    fn signaled(f: This, v: u64) -> String {
        format!("signal {:#x} {v}", f as usize)
    }

    fn position(trace: &[String], what: &str) -> usize {
        trace.iter().position(|t| t == what).unwrap_or_else(|| panic!("{what} not in {trace:?}"))
    }

    /// Every present queued so far runs (forced), and the test's queues go.
    fn finish(queues: &[This]) {
        release_held_now(false);
        crate::host::settle_for_present();
        let p = lock(&PRESENTS);
        assert_eq!(p.done, p.queued);
        assert!(p.pending.is_none());
        drop(p);
        for &q in queues {
            assert!(lock(&queue(q).held).is_empty());
            assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
        }
    }

    /// A queued present runs after everything given to the queues before
    /// it, with what was still held then forced (the wait for `w` is never
    /// met); what is given after it, to any queue, even one made after the
    /// call, waits behind it, so its fences are not set before the present
    /// has run; and it forces nothing given after it.
    #[cfg(windows)]
    #[test]
    fn queued_present_runs_behind_its_frame_and_ahead_of_the_next() {
        let _one = test_lock();
        if skipped() {
            return;
        }
        let (q1, q2) = (new_queue(), new_queue());
        let [w, a, b, c, d, e, w2] = [(); 7].map(|_| new_fence());
        // Frame N: q1 waits for w (never signalled), then signals a.
        assert_eq!(wait(q1, w, 1), S_OK);
        assert_eq!(signal(q1, a, 1), S_OK);
        assert_eq!(value(a), 0, "held behind the wait");
        follow();
        let number = enqueue_present(std::ptr::null());
        // Frame N+1, before the present has run.
        assert_eq!(signal(q1, b, 1), S_OK);
        assert_eq!(signal(q2, c, 1), S_OK);
        let q3 = new_queue();
        assert_eq!(signal(q3, e, 1), S_OK);
        lock(&queue(q2).held).push(Held::Wait(w2 as usize, 5));
        assert_eq!(signal(q2, d, 1), S_OK);
        for f in [a, b, c, d, e] {
            assert_eq!(value(f), 0, "no fence is set before the present has run");
        }
        // Our thread's turn: frame N is forced, the present runs, then
        // frame N+1 as far as it may (the wait for w2 is not forced).
        release_held_now(false);
        // (Signals behind flights other tests left in the air are set
        // when those land.)
        crate::host::settle_for_present();
        let t = traced();
        let present = position(&t, &format!("present {number}"));
        assert!(position(&t, &signaled(a, 1)) < present, "{t:?}");
        for f in [b, c, e] {
            assert!(position(&t, &signaled(f, 1)) > present, "{t:?}");
            assert_eq!(value(f), 1);
        }
        assert_eq!(value(a), 1);
        assert_eq!(value(d), 0, "a wait after the present is not forced by it");
        assert!(matches!(lock(&queue(q2).held).first(), Some(&Held::Wait(f, 5)) if f == w2 as usize));
        // The next present forces it.
        follow();
        let next = enqueue_present(std::ptr::null());
        finish(&[q1, q2, q3]);
        let t = traced();
        assert!(position(&t, &signaled(d, 1)) < position(&t, &format!("present {next}")), "{t:?}");
    }

    /// The title is never more than one frame ahead: a present waits while
    /// the one before it has not run, and goes on once it has, whatever
    /// the lines hold behind it.
    #[cfg(windows)]
    #[test]
    fn queued_present_waits_for_the_present_before_it_only() {
        let _one = test_lock();
        if skipped() {
            return;
        }
        let q = new_queue();
        let [w, x] = [(); 2].map(|_| new_fence());
        let first = enqueue_present(std::ptr::null());
        // Frame N+1 holds a wait nothing meets, then a signal.
        lock(&queue(q).held).push(Held::Wait(w as usize, 1));
        assert_eq!(signal(q, x, 1), S_OK);
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let title = {
            let done = done.clone();
            std::thread::spawn(move || {
                let second = enqueue_present(std::ptr::null());
                done.store(true, Ordering::SeqCst);
                (second, std::time::Instant::now())
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(!done.load(Ordering::SeqCst), "the second present waited for the first");
        assert_eq!(value(x), 0);
        // Only the first present is run (the line stands at the wait).
        let running = std::time::Instant::now();
        assert!(run_present_alone(first));
        let (second, went_on) = title.join().unwrap();
        assert_eq!(second, first + 1);
        assert!(went_on >= running, "the second present went on only once the first ran");
        assert_eq!(value(x), 0, "behind the wait, forced only at the second present");
        finish(&[q]);
        assert_eq!(value(x), 1);
    }

    /// The title's call itself, with the switch on (`VICTORY_ASYNC_SUBMIT=1
    /// VICTORY_PRESENT_QUEUED=1`, else it does nothing): the present runs on
    /// our thread behind what was given before it, ahead of what was given
    /// after it, and the next present waits for it.
    #[cfg(windows)]
    #[test]
    fn queued_present_through_the_title_call_on_our_thread() {
        let _one = test_lock();
        if !present_queued() || crate::host::host().is_none() {
            eprintln!("skipped: needs VICTORY_ASYNC_SUBMIT=1 VICTORY_PRESENT_QUEUED=1 and a host device");
            return;
        }
        let q = new_queue();
        let [w, a, b] = [(); 3].map(|_| new_fence());
        follow();
        assert_eq!(wait(q, w, 1), S_OK);
        assert_eq!(signal(q, a, 1), S_OK);
        let after = lock(&PRESENTS).queued + 1;
        assert_eq!(present(q, 0, std::ptr::null(), std::ptr::null()), S_OK);
        assert_eq!(signal(q, b, 1), S_OK);
        // The next present waits for this one; then everything has run.
        assert_eq!(present(q, 0, std::ptr::null(), std::ptr::null()), S_OK);
        assert!(lock(&PRESENTS).done >= after);
        assert!(wait_for_presents(10_000, 6));
        crate::host::settle_for_present();
        let t = traced();
        let ran = position(&t, &format!("present {after}"));
        assert!(position(&t, &signaled(a, 1)) < ran, "{t:?}");
        assert!(position(&t, &signaled(b, 1)) > ran, "{t:?}");
        assert!(position(&t, &format!("present {}", after + 1)) > position(&t, &signaled(b, 1)), "{t:?}");
        assert_eq!((value(a), value(b)), (1, 1));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// Runs present `number` with the lines forced up to it, as the
    /// releaser does, and nothing after it.
    fn run_present_alone(number: u64) -> bool {
        while drain(true, true) {}
        run_present(number)
    }

    /// While a present is queued, the thread that prepares sees the frame
    /// of its call; the title, the frame begun last.
    #[cfg(windows)]
    #[test]
    fn queued_present_keeps_the_frame_of_its_call_for_the_preparing_thread() {
        let _one = test_lock();
        let begun = crate::frame::begun();
        crate::frame::present_queued_in(begun + 7);
        assert_eq!(crate::frame::current(), begun, "the title's view");
        let was = crate::frame::preparing(true);
        assert_eq!(crate::frame::current(), begun + 7);
        crate::frame::present_ran();
        assert_eq!(crate::frame::current(), begun);
        crate::frame::preparing(was);
    }

    #[test]
    fn queue_signals_complete_at_once() {
        #[cfg(windows)]
        let _one = test_lock();
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}

/// How a present's planes are read ([`shown_with`]).
#[cfg(test)]
mod plane_tests {
    use super::*;

    /// The function table the test's resources start with.
    const TABLE: usize = 0x7ff6_2ca9_86f8;

    /// Title memory of a test: buffers it reads, and nothing outside them.
    struct Memory(Vec<(usize, usize)>);

    impl Memory {
        fn read(&self, at: usize, into: &mut [u8]) -> bool {
            let inside = self.0.iter().any(|&(from, len)| at >= from && at + into.len() <= from + len);
            if inside {
                // SAFETY: inside a buffer the test keeps alive.
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, into.as_mut_ptr(), into.len()) };
            }
            inside
        }
    }

    /// Plane descriptions `stride` bytes apart, as the title writes them:
    /// token, count, resources, source rectangles, then other fields.
    fn planes(stride: usize, each: &[(u64, &[usize], Option<&[[i32; 4]]>)]) -> Vec<u64> {
        let mut words = vec![0u64; stride / 8 * each.len() + 24];
        for (i, (token, resources, rects)) in each.iter().enumerate() {
            let at = i * stride / 8;
            words[at] = *token;
            words[at + 1] = resources.len() as u64;
            words[at + 2] = resources.as_ptr() as u64;
            words[at + 3] = rects.map_or(0, |r| r.as_ptr() as u64);
            // Where the console's placement would be: an address in code,
            // as the title's second plane showed.
            words[at + 5] = 0x7ffb_d295_2df8;
        }
        words
    }

    fn span<T>(v: &[T]) -> (usize, usize) {
        (v.as_ptr() as usize, std::mem::size_of_val(v))
    }

    #[test]
    fn the_second_plane_is_found_wherever_the_title_puts_it() {
        // Three resources of ours: the 3D plane and the two UI targets.
        let world = [TABLE, 1];
        let ui_a = [TABLE, 2];
        let ui_b = [TABLE, 3];
        let first = [world.as_ptr() as usize];
        let second = [ui_a.as_ptr() as usize];
        let third = [ui_b.as_ptr() as usize];
        let rect_0 = [[0, 0, 1920, 1080]];
        let rect_1 = [[0, 0, 3840, 2160]];
        for stride in [56, 64, 80] {
            let words = planes(stride, &[(1, &first, Some(&rect_0)), (0, &second, Some(&rect_1))]);
            let memory = Memory(vec![span(&words), span(&world), span(&ui_a), span(&ui_b), span(&first), span(&second), span(&rect_1)]);
            let read = |at: usize, into: &mut [u8]| memory.read(at, into);
            let params = words.as_ptr().cast::<Plane>();
            assert_eq!(plane_stride(&read, params as usize, TABLE), Some(stride), "stride {stride}");
            let all = shown_with(2, params, true, &read, TABLE);
            assert_eq!(all.base, world.as_ptr().cast(), "stride {stride}");
            assert_eq!(all.over, vec![(ui_a.as_ptr() as usize, Some([0, 0, 3840, 2160]))], "stride {stride}");
            // Without the switch: the first plane's first resource alone.
            let one = shown_with(2, params, false, &read, TABLE);
            assert_eq!(one.base, world.as_ptr().cast());
            assert!(one.over.is_empty());
        }
        // The other UI target, the next frame: no source rectangles.
        let words = planes(56, &[(1, &first, None), (0, &third, None)]);
        let memory = Memory(vec![span(&words), span(&world), span(&ui_b), span(&first), span(&third)]);
        let read = |at: usize, into: &mut [u8]| memory.read(at, into);
        let all = shown_with(2, words.as_ptr().cast(), true, &read, TABLE);
        assert_eq!(all.over, vec![(ui_b.as_ptr() as usize, None)]);
    }

    #[test]
    fn what_is_not_a_resource_of_ours_is_not_drawn() {
        let world = [TABLE, 1];
        let stranger = [0x1234_5678usize, 0];
        let first = [world.as_ptr() as usize];
        let second = [stranger.as_ptr() as usize];
        let words = planes(56, &[(1, &first, None), (0, &second, None)]);
        let memory = Memory(vec![span(&words), span(&world), span(&stranger), span(&first), span(&second)]);
        let read = |at: usize, into: &mut [u8]| memory.read(at, into);
        let all = shown_with(2, words.as_ptr().cast(), true, &read, TABLE);
        assert_eq!(all.base, world.as_ptr().cast());
        assert!(all.over.is_empty(), "{:?}", all.over);
        assert_eq!(plane_stride(&read, words.as_ptr() as usize, TABLE), None);
        // A second plane whose memory cannot be read: none either.
        let unreadable = Memory(vec![span(&first[..])]);
        let read = |at: usize, into: &mut [u8]| unreadable.read(at, into);
        assert!(shown_with(2, words.as_ptr().cast(), true, &read, TABLE).over.is_empty());
        // No planes, or none given: nothing.
        assert!(shown_with(0, words.as_ptr().cast(), true, &read, TABLE).base.is_null());
        assert!(shown_with(2, std::ptr::null(), true, &read, TABLE).base.is_null());
    }

    #[test]
    fn the_first_planes_fields_lie_where_the_title_puts_them() {
        assert_eq!(std::mem::offset_of!(Plane, count), 8);
        assert_eq!(std::mem::offset_of!(Plane, resources), 16);
        assert_eq!(std::mem::offset_of!(Plane, source_rects), 24);
        assert_eq!(std::mem::offset_of!(Plane, placement), 32);
        assert_eq!(std::mem::offset_of!(Plane, color_space), 40);
        assert_eq!(std::mem::offset_of!(Plane, flags), 44);
    }
}
