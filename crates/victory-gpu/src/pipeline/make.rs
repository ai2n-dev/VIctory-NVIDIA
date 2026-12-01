//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and Grand
//! Theft Auto VI's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! Passes over the screen (no vertex input, no depth) have workers and a
//! longer budget of their own: the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth
//! of pipelines they waited minutes; a run that lost them had no diffuse
//! light at all.
//!
//! shortcut: the budgets (half a second of waiting per title frame, 20 s
//! for screen passes) are guesses; another pass the title runs only once
//! and whose pipeline takes longer is lost.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    demanded: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// Its worker was lost to it: it will not be made.
    lost: AtomicBool,
    /// A pass over the screen (see [`GraphicsState::screen_pass`]).
    screen: bool,
    /// Known one-shot scene producer, queued at creation in the opt-in profile.
    scene_input: bool,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    key: String,
    used: AtomicBool,
    recorded: AtomicBool,
    /// Reserved or spent lifetime wait in the optional bounded policy.
    wait_us: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// Weak interning: the index never extends the lifetime of a pipeline.
/// A live Pending owns its shader Arcs, so pointer identities cannot be
/// reused while an indexed job is alive.
struct Jobs<K> {
    jobs: HashMap<K, Weak<Pending>>,
}

impl<K> Default for Jobs<K> {
    fn default() -> Self {
        Self { jobs: HashMap::new() }
    }
}

type ComputeJobs = Jobs<usize>;

impl<K: Eq + std::hash::Hash> Jobs<K> {
    fn get_or_create(&mut self, id: K, create: impl FnOnce() -> Pending) -> Arc<Pending> {
        if let Some(p) = self.jobs.get(&id).and_then(Weak::upgrade) {
            if !p.lost.load(Ordering::Acquire) {
                return p;
            }
        }
        // Bound the index even if the title cycles through many shaders.
        // Dropping an index entry never drops a live job or GPU resource.
        const MAX: usize = 16384;
        if self.jobs.len() >= MAX {
            self.jobs.retain(|_, p| p.strong_count() != 0);
        }
        let p = Arc::new(create());
        if self.jobs.len() < MAX || self.jobs.contains_key(&id) {
            self.jobs.insert(id, Arc::downgrade(&p));
        }
        p
    }
}

/// Exact in-process graphics identity. Equality compares all shader
/// identities, in order, and the field-wise state bytes (including float
/// bit patterns and input semantic strings), never just a diagnostic hash.
#[derive(PartialEq, Eq, Hash)]
struct GraphicsJobKey {
    shaders: Vec<usize>,
    state: Vec<u8>,
}

impl GraphicsJobKey {
    fn new(shaders: &[Arc<Shader>], graphics: &GraphicsState) -> Option<Self> {
        if shaders.is_empty() {
            return None;
        }
        let mut state = Vec::new();
        graphics.encode_recipe(&mut state)?;
        Some(Self {
            shaders: shaders.iter().map(|s| Arc::as_ptr(s) as usize).collect(),
            state,
        })
    }
}

fn graphics_dedup_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GRAPHICS_PSO_DEDUP").is_some_and(|v| v == "1"))
}

pub(crate) fn shared(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Arc<Pending> {
    if graphics.is_none() {
        if let [s] = shaders.as_slice() {
            if s.stage == "compute" {
                static JOBS: OnceLock<Mutex<ComputeJobs>> = OnceLock::new();
                let id = Arc::as_ptr(s) as usize;
                return JOBS.get_or_init(Mutex::default)
                    .lock().unwrap_or_else(|e| e.into_inner())
                    .get_or_create(id, || Pending::new(shaders, None));
            }
        }
    }
    if graphics_dedup_enabled()
        && let Some(g) = graphics.as_deref()
        && let Some(key) = GraphicsJobKey::new(&shaders, g)
    {
        static JOBS: OnceLock<Mutex<Jobs<GraphicsJobKey>>> = OnceLock::new();
        return JOBS.get_or_init(Mutex::default)
            .lock().unwrap_or_else(|e| e.into_inner())
            .get_or_create(key, || Pending::new(shaders, graphics));
    }
    Arc::new(Pending::new(shaders, graphics))
}

// Scene-producer identities from BROADSIDE-RT 3c6961ebd (GPL-3.0).
// Match exact container hashes only; never infer equivalence from shader names.
// This affects scheduling, not shader identity or which commands execute.
fn scene_producer_hash(hash: &str) -> bool {
    matches!(hash,
        "970c4fbb3b017c0e" | "068c90badc86f1fd" | "e4a7e088c7780ce8" |
        "ebe4e53f031f5249" | "2cc4c197ee29e291" | "369cbe906ea72764" |
        "61e54e90adccaf6a")
}

fn scene_early_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_SCENE_EARLY").is_some_and(|v| v == "1"))
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let scene_input = scene_early_enabled() && shaders.iter().any(|s| scene_producer_hash(&s.hash));
        Pending {
            screen: scene_input || graphics.as_ref().is_some_and(|g| g.screen_pass()),
            scene_input,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            demanded: AtomicBool::new(false),
            made: OnceLock::new(),
            lost: AtomicBool::new(false),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            recorded: AtomicBool::new(false),
            wait_us: AtomicU64::new(0),
        }
    }

    pub(super) fn recipe(&self) -> Option<super::known::Capture> {
        super::known::Capture::new(&self.shaders, self.graphics.as_deref())
    }

    fn make(&self) {
        self.make_with(|| HostPipeline::new(&self.shaders, self.graphics.as_deref()));
    }

    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        // Not `get_or_init`: a worker lost in it would leave it locked.
        // Rust unwinding must complete the entry and let the worker retire it.
        // Native driver faults are still handled by the separate lost-worker path.
        if self.made.get().is_none() {
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build))
                .unwrap_or_else(|_| {
                    tracing::warn!(key = %self.key, "host pipeline build panicked");
                    None
                });
            let _ = self.made.set(made);
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None if p.lost.load(Ordering::Acquire) => Some("pipeline worker lost".into()),
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame (default 25 ms, override via `VICTORY_PIPELINE_WAIT_MS`).
const DEFAULT_WAIT_MS: u64 = 25;

/// Waiting allowed per title frame, over all threads.
fn ordinary_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let ms = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_WAIT_MS)
            .min(5_000);
        Duration::from_millis(ms)
    })
}

/// The same for passes over the screen (below the title's 30 s watchdog).
const SCREEN_BUDGET: Duration = Duration::from_secs(20);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Learn actual demand, including the very first draw/dispatch that
    // misses its deadline. Otherwise a one-shot lighting/compute pass
    // that is dropped is never added to the next run's prewarm manifest.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::AcqRel) {
        super::library::note_used(&p.key);
        super::library::request_save();
    }
    if !p.recorded.load(Ordering::Relaxed) && super::known::record(p) {
        p.recorded.store(true, Ordering::Relaxed);
    }
    if p.made.get().is_none() {
        start(p, true);
        if p.lost.load(Ordering::Acquire) {
            return None;
        }
        // Also with a world's worth queued: passes the title runs only once
        // set up what later ones loop over.
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Queue once; first actual use can promote an early queued job.
/// Release/acquire pairs with the insertion under the queue lock, so a
/// demand racing initial publication cannot be lost.
fn start(p: &Arc<Pending>, demand: bool) {
    let promoted = demand && !p.demanded.swap(true, Ordering::AcqRel);
    if !p.queued.load(Ordering::Acquire) && !p.queued.swap(true, Ordering::AcqRel) {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        queue(p.clone());
    } else if promoted {
        if let Some(receiver) = RECEIVER[usize::from(p.screen)].get() {
            let mut state = receiver.0.lock().unwrap_or_else(|e| e.into_inner());
            if state.promote(Arc::as_ptr(p) as usize) {
                PROMOTED.fetch_add(1, Ordering::Relaxed);
                receiver.1.notify_one();
                receiver.2.notify_one();
            }
        }
    }
}

/// At creation, schedule known one-shot scene producers before first use
/// in the experimental profile; otherwise retain historical demand prewarm.
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, p.scene_input);
    }
}

/// Inspired by trustno1-coder/VIctory-NVIDIA 77e13a97 (GPL-3.0).
/// Enabled by default (`VICTORY_PIPELINE_WAIT_ONCE=0` opts out): a pending
/// pipeline cannot consume a fresh full budget on every frame. Reserve both
/// budgets before sleeping so concurrent recording threads cannot stall the
/// render loop down to 2 FPS while background compilation drains.
fn bounded_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

#[derive(Default)]
struct WaitBudget {
    frame: Option<u64>,
    spent: u64,
}

impl WaitBudget {
    // Every access to own is under the same per-kind mutex.
    fn reserve(&mut self, frame: u64, budget: u64, own: &AtomicU64) -> u64 {
        if self.frame.is_some_and(|current| frame < current) {
            return 0;
        }
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.spent = 0;
        }
        let left = budget
            .saturating_sub(self.spent)
            .min(budget.saturating_sub(own.load(Ordering::Relaxed)));
        self.spent += left;
        own.fetch_add(left, Ordering::Relaxed);
        left
    }

    fn settle(&mut self, frame: u64, own: &AtomicU64, reserved: u64, elapsed: u64) {
        let unused = reserved.saturating_sub(elapsed);
        own.fetch_sub(unused, Ordering::Relaxed);
        // A waiter from a previous frame must never refund the new frame.
        if self.frame == Some(frame) {
            self.spent = self.spent.saturating_sub(unused);
        }
    }
}

fn wait_bounded(p: &Pending, frame: u64) {
    static SPENT: [Mutex<WaitBudget>; 2] =
        [const { Mutex::new(WaitBudget { frame: None, spent: 0 }) }; 2];
    let kind = usize::from(p.screen);
    let budget = [ordinary_budget(), SCREEN_BUDGET][kind].as_micros() as u64;
    if p.wait_us.load(Ordering::Relaxed) >= budget {
        return;
    }
    let reserved = SPENT[kind]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reserve(frame, budget, &p.wait_us);
    if reserved == 0 {
        return;
    }
    let elapsed = wait_for_pipeline(p, Duration::from_micros(reserved));
    SPENT[kind]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .settle(frame, &p.wait_us, reserved, elapsed);
}

/// Waits for `p` while frame `frame` has budget of its kind left.
fn wait(p: &Pending, frame: u64) {
    if bounded_wait_on() {
        wait_bounded(p, frame);
        return;
    }
    static FRAME: [AtomicU64; 2] = [const { AtomicU64::new(u64::MAX) }; 2];
    static WAITED_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let kind = usize::from(p.screen);
    let budget = [ordinary_budget(), SCREEN_BUDGET][kind];
    let waited = &WAITED_US[kind];
    if FRAME[kind].swap(frame, Ordering::Relaxed) != frame {
        waited.store(0, Ordering::Relaxed);
    }
    let left = budget.saturating_sub(Duration::from_micros(waited.load(Ordering::Relaxed)));
    // Spent: the loop cannot run, and time added to a spent budget changes
    // nothing, so neither the lock nor the clock is needed.
    if left.is_zero() {
        return;
    }
    let elapsed = wait_for_pipeline(p, left);
    waited.fetch_add(elapsed, Ordering::Relaxed);
}

fn wait_for_pipeline(p: &Pending, left: Duration) -> u64 {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() && !p.lost.load(Ordering::Acquire) {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    let elapsed = started.elapsed().as_micros() as u64;
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, elapsed);
    elapsed
}

/// Actual demand outranks speculative early work. A job is owned by
/// exactly one queue entry; promotion moves it, never duplicates it.
/// Keep FIFO ordering within both classes and allow one background job
/// after each 16 urgent jobs to avoid starvation under continuous demand.
struct PriorityQueue<T> {
    urgent: VecDeque<T>,
    background: BTreeMap<u64, (usize, T)>,
    by_id: HashMap<usize, u64>,
    next: u64,
    burst: u8,
}

impl<T> Default for PriorityQueue<T> {
    fn default() -> Self {
        Self { urgent: VecDeque::new(), background: BTreeMap::new(),
            by_id: HashMap::new(), next: 0, burst: 0 }
    }
}

impl<T> PriorityQueue<T> {
    fn push(&mut self, id: usize, item: T, demand: bool) {
        if demand {
            self.urgent.push_back(item);
        } else {
            let seq = self.next;
            self.next += 1;
            self.background.insert(seq, (id, item));
            self.by_id.insert(id, seq);
        }
    }

    fn promote(&mut self, id: usize) -> bool {
        let Some(seq) = self.by_id.remove(&id) else { return false };
        let (_, item) = self.background.remove(&seq).expect("queued background job");
        self.urgent.push_back(item);
        true
    }

    /// A reserved worker never starts speculative work that could occupy it
    /// when the render thread discovers a required pipeline.
    fn pop_urgent(&mut self) -> Option<T> {
        self.urgent.pop_front()
    }

    fn pop(&mut self) -> Option<T> {
        if self.burst < 16 || self.background.is_empty() {
            if let Some(item) = self.urgent.pop_front() {
                self.burst = self.burst.saturating_add(1);
                return Some(item);
            }
        }
        if let Some((_, (id, item))) = self.background.pop_first() {
            self.by_id.remove(&id);
            self.burst = 0;
            return Some(item);
        }
        None
    }
}

// Separate wakeups: a background enqueue must not wake only the reserved
// demand worker and strand ordinary workers asleep.
type Receiver = (Mutex<PriorityQueue<Arc<Pending>>>, Condvar, Condvar);

/// Independent scheduling domains: ordinary pipelines and screen passes.
static RECEIVER: [OnceLock<Receiver>; 2] = [const { OnceLock::new() }; 2];
static PROMOTED: AtomicU64 = AtomicU64::new(0);

fn receive(receiver: &Receiver, urgent_only: bool) -> Arc<Pending> {
    let mut state = receiver.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let next = if urgent_only { state.pop_urgent() } else { state.pop() };
        if let Some(p) = next {
            return p;
        }
        let wake = if urgent_only { &receiver.2 } else { &receiver.1 };
        state = wake.wait(state).unwrap_or_else(|e| e.into_inner());
    }
}

/// What the workers (by thread) are making.
static AT_WORK: Mutex<Vec<(u32, Arc<Pending>, bool)>> = Mutex::new(Vec::new());

/// Starts worker `i`, for screen passes or for the others.
fn worker(i: usize, screen: bool, urgent_only: bool) {
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{i}"))
        .spawn(move || {
            // Below the title's own threads (loading, recording).
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let Some(receiver) = RECEIVER[usize::from(screen)].get() else { return };
            loop {
                let p = receive(receiver, urgent_only);
                // SAFETY: a plain call.
                let id = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
                AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).push((id, p.clone(), urgent_only));
                p.make();
                AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.0 != id);
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    super::library::request_save();
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
    }
}

/// A worker is lost to a compile that crashed or never ends: another takes
/// its place (its pipeline stays unmade). With all of them lost, the rest of
/// a world's pipelines waited forever.
pub(super) fn worker_lost(id: u32) {
    static LOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(100);
    let mut lost = None;
    AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| {
        if w.0 == id {
            lost = Some((w.1.clone(), w.2));
        }
        w.0 != id
    });
    if let Some((p, urgent_only)) = lost {
        // Publish the terminal state under the condition variable's mutex.
        // Otherwise a waiter may miss the wake and spend the whole budget
        // (up to 20 s for screen passes) on a pipeline no worker can finish.
        mark_lost(&p);
        WAITING.fetch_sub(1, Ordering::Relaxed);
        worker(LOST.fetch_add(1, Ordering::Relaxed), p.screen, urgent_only);
    }
}

fn mark_lost(p: &Pending) {
    let (lock, done) = &DONE;
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    p.lost.store(true, Ordering::Release);
    done.notify_all();
}

/// Hands `p` to the workers (half the logical processors, 2 to 8, and two
/// for screen passes), started on first use.
fn queue(p: Arc<Pending>) {
    static STARTED: [OnceLock<()>; 2] = [const { OnceLock::new() }; 2];
    let screen = p.screen;
    let receiver = RECEIVER[usize::from(screen)].get_or_init(|| (Mutex::default(), Condvar::new(), Condvar::new()));
    STARTED[usize::from(screen)].get_or_init(|| {
        let workers = if screen {
            2
        } else {
            std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8))
        };
        // Reserve capacity without increasing the number of compiler
        // threads. Leave the two screen workers and small hosts unchanged.
        let reserve = !screen && workers >= 4
            && std::env::var_os("VICTORY_PIPELINE_RESERVE_WORKER").is_none_or(|v| v != "0");
        for i in 0..workers {
            worker(i + if screen { 50 } else { 0 }, screen, reserve && i == 0);
        }
        tracing::info!(workers, screen, reserved_for_demand = reserve, "pipeline workers started");
    });
    let mut state = receiver.0.lock().unwrap_or_else(|e| e.into_inner());
    let demand = p.demanded.load(Ordering::Acquire);
    state.push(Arc::as_ptr(&p) as usize, p, demand);
    receiver.1.notify_one();
    if demand {
        receiver.2.notify_one();
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            promoted = PROMOTED.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::request_save();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_jobs_share_only_exact_live_identity() {
        let shader = super::super::shader("vertex", b"synthetic graphics job identity");
        let other = super::super::shader("pixel", b"other synthetic graphics job identity");
        let g = GraphicsState::default();
        let key = || GraphicsJobKey::new(std::slice::from_ref(&shader), &g).unwrap();
        let mut jobs = Jobs::default();
        let a = jobs.get_or_create(key(), || Pending::new(vec![shader.clone()], Some(Box::new(GraphicsState::default()))));
        let b = jobs.get_or_create(key(), || panic!("duplicate graphics job"));
        assert!(Arc::ptr_eq(&a, &b));
        let mut different = GraphicsState::default();
        different.targets.NumRenderTargets = 1;
        let c = jobs.get_or_create(GraphicsJobKey::new(std::slice::from_ref(&shader), &different).unwrap(),
            || Pending::new(vec![shader.clone()], Some(Box::new(different))));
        assert!(!Arc::ptr_eq(&a, &c));
        let d = jobs.get_or_create(GraphicsJobKey::new(std::slice::from_ref(&other), &g).unwrap(),
            || Pending::new(vec![other.clone()], Some(Box::new(GraphicsState::default()))));
        assert!(!Arc::ptr_eq(&a, &d));
        a.lost.store(true, Ordering::Release);
        let replacement = jobs.get_or_create(key(), || Pending::new(vec![shader.clone()], Some(Box::new(GraphicsState::default()))));
        assert!(!Arc::ptr_eq(&a, &replacement));
        drop(replacement);
        assert!(jobs.jobs.get(&key()).unwrap().upgrade().is_none());
        assert!(GraphicsJobKey::new(&[], &g).is_none());
    }

    #[test]
    fn scene_producers_match_only_known_container_hashes() {
        assert!(scene_producer_hash("61e54e90adccaf6a"));
        assert!(scene_producer_hash("970c4fbb3b017c0e"));
        assert!(!scene_producer_hash("61e54e90adccaf6b"));
        assert!(!scene_producer_hash("61e54e90"));
        assert!(!scene_producer_hash(""));
    }

    #[test]
    fn lost_pipeline_does_not_consume_wait_budget() {
        let p = Pending::new(Vec::new(), None);
        mark_lost(&p);
        let elapsed = wait_for_pipeline(&p, Duration::from_secs(5));
        assert!(elapsed < 1_000_000, "terminal pipeline consumed wait: {elapsed} us");
        assert!(p.made.get().is_none());
    }

    #[test]
    fn identical_live_compute_jobs_share_one_pending_and_release_normally() {
        let mut jobs = ComputeJobs::default();
        let a = jobs.get_or_create(1, || Pending::new(Vec::new(), None));
        let b = jobs.get_or_create(1, || panic!("duplicate compute job"));
        assert!(Arc::ptr_eq(&a, &b));
        let c = jobs.get_or_create(2, || Pending::new(Vec::new(), None));
        assert!(!Arc::ptr_eq(&a, &c));
        a.lost.store(true, Ordering::Release);
        let fresh = jobs.get_or_create(1, || Pending::new(Vec::new(), None));
        assert!(!Arc::ptr_eq(&a, &fresh));
        drop(fresh);
        assert!(jobs.jobs.get(&1).unwrap().upgrade().is_none());
        let next = jobs.get_or_create(1, || Pending::new(Vec::new(), None));
        assert!(!Arc::ptr_eq(&a, &next));
    }

    #[test]
    fn demanded_pipeline_bypasses_2921_early_jobs_without_duplicate_build() {
        let mut q = PriorityQueue::default();
        for id in 0..2921 {
            q.push(id, id, false);
        }
        assert!(q.promote(2920));
        assert!(!q.promote(2920));
        assert_eq!(q.pop(), Some(2920));
        assert!(!q.promote(2920));
        for id in 0..2920 {
            assert_eq!(q.pop(), Some(id));
        }
        assert_eq!(q.pop(), None);
        assert!(q.by_id.is_empty());
    }

    #[test]
    fn reserved_worker_never_consumes_speculation() {
        let mut q = PriorityQueue::default();
        for id in 0..2921 {
            q.push(id, id, false);
        }
        assert_eq!(q.pop_urgent(), None);
        assert_eq!(q.pop(), Some(0));
        assert!(q.promote(2920));
        assert_eq!(q.pop_urgent(), Some(2920));
        assert_eq!(q.pop_urgent(), None);
        for id in 1..2920 {
            assert_eq!(q.pop(), Some(id));
        }
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn priority_queue_preserves_order_and_background_progress() {
        let mut q = PriorityQueue::default();
        q.push(0, 0, false);
        q.push(1, 1, false);
        q.push(2, 2, false);
        assert!(q.promote(2));
        for id in 3..20 {
            q.push(id, id, true);
        }
        assert_eq!(q.pop(), Some(2));
        for id in 3..18 {
            assert_eq!(q.pop(), Some(id));
        }
        assert_eq!(q.pop(), Some(0));
        assert_eq!(q.pop(), Some(18));
        assert_eq!(q.pop(), Some(19));
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn a_pipeline_build_panic_completes_the_entry() {
        let bad = Pending::new(Vec::new(), None);
        let next = Pending::new(Vec::new(), None);
        bad.make_with(|| panic!("synthetic pipeline build panic"));
        assert!(matches!(bad.made.get(), Some(None)));
        next.make_with(|| None);
        assert!(matches!(next.made.get(), Some(None)));
        bad.make_with(|| panic!("completed pipeline must not be rebuilt"));
    }

    #[test]
    fn bounded_wait_reserves_both_budgets_and_refunds_only_unused_time() {
        let mut shared = WaitBudget::default();
        let a = AtomicU64::new(0);
        let b = AtomicU64::new(0);
        assert_eq!(shared.reserve(1, 100, &a), 100);
        assert_eq!(shared.reserve(1, 100, &b), 0);
        shared.settle(1, &a, 100, 40);
        assert_eq!(shared.reserve(1, 100, &b), 60);
        shared.settle(1, &b, 60, 80);
        assert_eq!(shared.reserve(2, 100, &a), 60);
        shared.settle(2, &a, 60, 60);
        assert_eq!(shared.reserve(3, 100, &a), 0);
        assert_eq!(shared.reserve(3, 100, &b), 40);
    }

    #[test]
    fn old_waiter_does_not_refund_or_reopen_new_frame() {
        let mut shared = WaitBudget::default();
        let a = AtomicU64::new(0);
        let b = AtomicU64::new(0);
        assert_eq!(shared.reserve(1, 100, &a), 100);
        assert_eq!(shared.reserve(2, 100, &b), 100);
        shared.settle(1, &a, 100, 10);
        assert_eq!(a.load(Ordering::Relaxed), 10);
        assert_eq!(shared.reserve(2, 100, &a), 0);
        assert_eq!(shared.reserve(1, 100, &a), 0);
        shared.settle(2, &b, 100, 20);
        assert_eq!(shared.reserve(2, 100, &a), 80);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }
}
