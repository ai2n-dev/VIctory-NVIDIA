//! The title's calls into its own video library (`bink2scarlett.dll`, a
//! title DLL that decodes on the CPU into textures the title draws).
//!
//! One export is put between the title and the library ([`interpose`]):
//! `BinkOpenWithOptions`, which opens a video. Each open is logged with the
//! video's size, frames and length. With `VICTORY_SKIP_INTRO=1` a video
//! opened in the first seconds after the title starts (the start-up
//! logos and videos: `VICTORY_SKIP_INTRO_SECS`, 90 by default) is made one
//! frame long, so the title takes it as over after its first frame and
//! goes straight on. The prologue's cinematic is drawn by the engine (3D),
//! not by this library, and is not touched; nor is any video opened later.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The library's own `BinkOpenWithOptions`.
static OPEN: AtomicUsize = AtomicUsize::new(0);

/// When the title's imports were bound: the start the window of
/// [`VICTORY_SKIP_INTRO_SECS`](skip_window) counts from.
static BOUND: OnceLock<std::time::Instant> = OnceLock::new();

/// `HBINK BinkOpenWithOptions(const char* name, const BINK_OPEN_OPTIONS*,
/// U32 flags)`.
type OpenWithOptions = unsafe extern "system" fn(*const u8, *const u8, u32) -> *mut u32;

/// What the title's import `dll!symbol`, bound to the title DLL's export at
/// `real`, is bound to instead: ours, or `None` (the export itself).
pub fn interpose(dll: &str, symbol: &str, real: usize) -> Option<usize> {
    if !dll.eq_ignore_ascii_case("bink2scarlett.dll") || real == 0 {
        return None;
    }
    match symbol {
        "BinkOpenWithOptions" => {
            OPEN.store(real, Ordering::Relaxed);
            BOUND.get_or_init(std::time::Instant::now);
            tracing::info!(
                skip = skip_window().map(|w| w.as_secs()),
                "the title's video opens go through us (VICTORY_SKIP_INTRO=1: videos opened in the first seconds end after one frame)"
            );
            Some(open_with_options as OpenWithOptions as usize)
        }
        _ => None,
    }
}

/// With `VICTORY_SKIP_INTRO=1`: how long after the start a video opened
/// counts as a start-up one (`VICTORY_SKIP_INTRO_SECS`, 90 s by default:
/// the logos and videos end in the first 66 s, and the title's first
/// video of its own choosing comes minutes later).
fn skip_window() -> Option<std::time::Duration> {
    static WINDOW: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::env::var_os("VICTORY_SKIP_INTRO").is_some_and(|v| v == "1").then(|| {
            let secs = std::env::var("VICTORY_SKIP_INTRO_SECS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(90);
            std::time::Duration::from_secs(secs)
        })
    })
}

/// The start of the library's `BINK` record: width, height, frames,
/// the frame to be shown (from 1), and the frame rate as a fraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub frame: u32,
    pub rate: u32,
    pub rate_div: u32,
}

impl Header {
    /// From the record's first six words; `None` if they are not a video's.
    pub(crate) fn read(words: [u32; 6]) -> Option<Header> {
        let [width, height, frames, frame, rate, rate_div] = words;
        let plausible = (1..=16384).contains(&width)
            && (1..=16384).contains(&height)
            && frames >= 1
            && frame <= frames
            && rate > 0
            && rate_div > 0;
        plausible.then_some(Header {
            width,
            height,
            frames,
            frame,
            rate,
            rate_div,
        })
    }

    /// The video's length in seconds.
    pub(crate) fn seconds(&self) -> f64 {
        f64::from(self.frames) * f64::from(self.rate_div) / f64::from(self.rate)
    }

    /// Whether a video opened `since` the start is made one frame long
    /// with the window `window` ([`skip_window`]).
    pub(crate) fn skipped(&self, since: std::time::Duration, window: Option<std::time::Duration>) -> bool {
        window.is_some_and(|w| since <= w) && self.frames > 1
    }
}

/// Up to 200 bytes of the name the title opens, if it is one (printable
/// text up to its end); a flag may make it a handle or memory instead.
fn name(at: *const u8, flags: u32) -> String {
    // The library's flags for a file handle and for memory in place of a
    // name.
    const NOT_A_NAME: u32 = 0x0080_0000 | 0x0400_0000;
    if (at as usize) < 0x1_0000 || flags & NOT_A_NAME != 0 {
        return format!("({at:?}, flags {flags:#x})");
    }
    let mut text = String::new();
    for i in 0..200 {
        // SAFETY: a name the title passes: readable up to its end, which
        // the loop stops at.
        let byte = unsafe { at.add(i).read() };
        match byte {
            0 => return text,
            0x20..=0x7e => text.push(byte as char),
            _ => return format!("({at:?}, flags {flags:#x})"),
        }
    }
    text
}

unsafe extern "system" fn open_with_options(name_at: *const u8, options: *const u8, flags: u32) -> *mut u32 {
    let real = OPEN.load(Ordering::Relaxed);
    if real == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: the library's export, of this signature.
    let open: OpenWithOptions = unsafe { std::mem::transmute(real) };
    // SAFETY: the title's arguments, passed on as they are.
    let bink = unsafe { open(name_at, options, flags) };
    let name = name(name_at, flags);
    if bink.is_null() {
        tracing::info!(name, flags = format_args!("{flags:#x}"), "a video did not open");
        return bink;
    }
    // SAFETY: the library's record, which starts with these six words.
    let words = unsafe { std::array::from_fn(|i| bink.add(i).read()) };
    let since = BOUND.get().map_or(std::time::Duration::ZERO, |at| at.elapsed());
    let Some(header) = Header::read(words) else {
        tracing::warn!(name, ?words, "a video opened whose record does not read as one: left as it is");
        return bink;
    };
    let skipped = header.skipped(since, skip_window());
    tracing::info!(
        name,
        width = header.width,
        height = header.height,
        frames = header.frames,
        fps = f64::from(header.rate) / f64::from(header.rate_div),
        seconds = format_args!("{:.1}", header.seconds()),
        after_start_s = since.as_secs(),
        skipped,
        "a video opened"
    );
    if skipped {
        // One frame long: the title shows the first and takes the video as
        // over (VICTORY_SKIP_INTRO=1).
        // SAFETY: the record's frame count, a word the title only reads.
        unsafe { bink.add(2).write(1) };
    }
    bink
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_videos_record_reads_as_its_size_frames_and_rate() {
        let header = Header::read([3840, 2160, 1800, 1, 30000, 1001]).expect("a video");
        assert_eq!((header.width, header.height, header.frames, header.frame), (3840, 2160, 1800, 1));
        assert!((header.seconds() - 60.06).abs() < 0.01);
        // Not a video's record.
        assert_eq!(Header::read([0, 2160, 1800, 1, 30, 1]), None);
        assert_eq!(Header::read([3840, 2160, 0, 0, 30, 1]), None);
        assert_eq!(Header::read([3840, 2160, 10, 11, 30, 1]), None);
        assert_eq!(Header::read([3840, 2160, 10, 1, 0, 1]), None);
    }

    #[test]
    fn only_videos_opened_in_the_window_are_made_one_frame_long() {
        let header = Header::read([1920, 1080, 300, 1, 30, 1]).expect("a video");
        let window = Some(Duration::from_secs(90));
        assert!(header.skipped(Duration::from_secs(3), window));
        assert!(header.skipped(Duration::from_secs(90), window));
        assert!(!header.skipped(Duration::from_secs(91), window));
        // The switch off: never.
        assert!(!header.skipped(Duration::from_secs(3), None));
        // One frame long already: nothing to do.
        let still = Header::read([1920, 1080, 1, 1, 30, 1]).expect("a video");
        assert!(!still.skipped(Duration::from_secs(3), window));
    }

    #[test]
    fn a_name_is_read_as_text_and_a_handle_is_not() {
        assert_eq!(name(c"movies:/logo_r.bk2".as_ptr().cast(), 0), "movies:/logo_r.bk2");
        assert_eq!(name(0x1234 as *const u8, 0), "(0x1234, flags 0x0)");
        let handle = name(c"x".as_ptr().cast(), 0x0080_0000);
        assert!(handle.starts_with('('), "{handle}");
        let bytes = [0x41u8, 0x01, 0];
        assert!(name(bytes.as_ptr(), 0).starts_with('('));
    }

    #[test]
    fn only_the_librarys_open_is_put_between() {
        assert_eq!(interpose("kernel32.dll", "BinkOpenWithOptions", 0x1000), None);
        assert_eq!(interpose("Bink2Scarlett.dll", "BinkClose", 0x1000), None);
        assert_eq!(interpose("Bink2Scarlett.dll", "BinkOpenWithOptions", 0), None);
    }
}
