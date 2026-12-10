//! Stopping and memory: every loop that grows with the input asks the watch at least every TICKS iterations, so a
//! caller can stop the work (a flag, a deadline) within milliseconds, and the memory it builds is counted against a
//! quota from the sizes of what it builds (the same count on every machine), so a part too big for the budget stops
//! with a reason instead of running out of memory. (The design is untessellator-rs's watch.rs, by romanjumper,
//! MIT OR Apache-2.0; this is a smaller one written for this crate.)

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Why the work stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Cancelled,
    Deadline,
    OverQuota,
}

impl Stop {
    pub fn name(self) -> &'static str {
        match self {
            Stop::Cancelled => "cancelled",
            Stop::Deadline => "deadline",
            Stop::OverQuota => "over quota",
        }
    }
}

const TICKS: u32 = 1000;

pub struct Watch<'a> {
    cancel: Option<&'a AtomicBool>,
    /// milliseconds on `clock` past which work stops
    deadline: Option<f64>,
    clock: fn() -> f64,
    quota: usize,
    used: Cell<usize>,
    peak: Cell<usize>,
    ticks: Cell<u32>,
    stopped: Cell<Option<Stop>>,
}

/// Milliseconds since some fixed moment.
pub fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        #[link(wasm_import_module = "env")]
        extern "C" {
            fn brep_now() -> f64;
        }
        unsafe { brep_now() }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
}

impl<'a> Watch<'a> {
    /// No limits.
    pub fn none() -> Watch<'static> {
        Watch { cancel: None, deadline: None, clock: now_ms, quota: usize::MAX, used: Cell::new(0), peak: Cell::new(0), ticks: Cell::new(0), stopped: Cell::new(None) }
    }
    pub fn new(cancel: Option<&'a AtomicBool>, budget_ms: Option<f64>, quota_bytes: usize) -> Watch<'a> {
        let deadline = budget_ms.map(|b| now_ms() + b);
        Watch { cancel, deadline, clock: now_ms, quota: quota_bytes, used: Cell::new(0), peak: Cell::new(0), ticks: Cell::new(0), stopped: Cell::new(None) }
    }
    fn stop(&self, s: Stop) -> Result<(), Stop> {
        if self.stopped.get().is_none() {
            self.stopped.set(Some(s));
        }
        Err(self.stopped.get().unwrap_or(s))
    }
    /// Whether to stop now (asks the flag and the clock).
    pub fn check(&self) -> Result<(), Stop> {
        if let Some(s) = self.stopped.get() {
            return Err(s);
        }
        if self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return self.stop(Stop::Cancelled);
        }
        if self.deadline.is_some_and(|d| (self.clock)() > d) {
            return self.stop(Stop::Deadline);
        }
        Ok(())
    }
    /// n iterations done: asks `check` every TICKS of them.
    #[inline]
    pub fn tick(&self, n: u32) -> Result<(), Stop> {
        let t = self.ticks.get() + n;
        if t >= TICKS {
            self.ticks.set(0);
            return self.check();
        }
        self.ticks.set(t);
        Ok(())
    }
    /// bytes now held for a while (counted until `release`d).
    pub fn charge(&self, bytes: usize) -> Result<(), Stop> {
        let u = self.used.get().saturating_add(bytes);
        self.used.set(u);
        self.peak.set(self.peak.get().max(u));
        if u > self.quota {
            return self.stop(Stop::OverQuota);
        }
        Ok(())
    }
    pub fn release(&self, bytes: usize) {
        self.used.set(self.used.get().saturating_sub(bytes));
    }
    pub fn peak(&self) -> usize {
        self.peak.get()
    }
    pub fn stopped(&self) -> Option<Stop> {
        self.stopped.get()
    }
}
