//! Run probes for Postulate's run panel (Phase 5): copies, allocations, call
//! sites and function time, recorded on the executor's thread while a probe
//! session is open.
//!
//! # What is recorded
//!
//! | Event | Where it is raised | Bytes |
//! |---|---|---|
//! | [`CopyKind::SharedBuffer`] | [`crate::buffer::Buffer::make_unique`]: a write to a buffer another value still holds (copy-on-write) | the whole buffer |
//! | [`CopyKind::SharedArray`] | [`cow_array`]: a write to an array another value still holds | `len × size_of::<Value>()` (the array's slots; elements are shared, not copied) |
//! | [`CopyKind::ViewMaterialized`] | [`crate::tensor::Tensor::to_contiguous`] on a strided view | the new contiguous buffer |
//! | alloc / free | a `#[global_allocator]` that calls [`on_alloc`] / [`on_free`] (the `cjc-analyzer` binary installs one) | as requested |
//! | function enter / exit | the executors' existing `Tracker::enter_fn` / `exit_fn` hook | — |
//! | a mark (e.g. each backward pass) | [`mark`], from `Tracker` when a graph's `backward` returns | — |
//! | call site | both executors' `eval_call`, through [`site`] | — |
//!
//! The two copy-on-write kinds are copies **because another reference to the
//! same data was still alive**: the copy would not happen if that reference
//! were dead. A materialized view is a copy too, but not one that sharing
//! could avoid; the run panel says which is which.
//!
//! # Cost when off
//!
//! Every hook first reads one thread-local `Cell<bool>` and returns. Nothing
//! is allocated, nothing else is touched, and no computed value can change:
//! the probes only observe. While a session is open the log itself allocates;
//! those allocations are made under a re-entrancy guard and are not logged.
//!
//! # Determinism
//!
//! The probes never feed anything back into the program. Copy and allocation
//! events are a function of the program and the build (the same binary, the
//! same source, the same seed give the same events). Times are measured and
//! are not reproducible; they are kept apart in the log ([`RawEvent::Enter`],
//! [`RawEvent::Exit`] carry them) so a consumer can tell the two apart.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use crate::value::Value;

/// Why data was copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CopyKind {
    /// Copy-on-write of a tensor (or other) buffer still held elsewhere.
    SharedBuffer,
    /// Copy-on-write of an array still held elsewhere.
    SharedArray,
    /// A strided view turned into a new contiguous tensor.
    ViewMaterialized,
}

impl CopyKind {
    pub fn label(self) -> &'static str {
        match self {
            CopyKind::SharedBuffer => "shared buffer copied on write",
            CopyKind::SharedArray => "shared array copied on write",
            CopyKind::ViewMaterialized => "view materialized",
        }
    }

    /// Could sharing have avoided it? (Only the copy-on-write kinds.)
    pub fn avoidable(self) -> bool {
        !matches!(self, CopyKind::ViewMaterialized)
    }
}

/// The mark `Tracker` records at the end of every backward pass.
pub const BACKWARD_PASS: &str = "backward pass";

/// A call site: the byte span of the call in the source.
pub type Site = (u32, u32);

/// No call site: top level, before the first call.
pub const NO_SITE: Site = (u32::MAX, u32::MAX);

/// One entry of the probe log, in the order it happened.
#[derive(Clone, Debug, PartialEq)]
pub enum RawEvent {
    Alloc { ptr: usize, bytes: u64, site: Site },
    Free { ptr: usize, bytes: u64 },
    Copy { kind: CopyKind, bytes: u64, site: Site },
    /// A user function was entered; `ns` since the session opened (measured).
    Enter { name: u32, ns: u64 },
    /// The innermost open function returned (measured).
    Exit { ns: u64 },
    /// A named point in the run, e.g. the end of a backward pass;
    /// `name` indexes [`ProbeLog::names`].
    Mark { name: u32 },
}

/// What a closed session recorded.
#[derive(Clone, Debug, Default)]
pub struct ProbeLog {
    pub events: Vec<RawEvent>,
    /// Function and mark names, indexed by [`RawEvent::Enter::name`] and
    /// [`RawEvent::Mark::name`].
    pub names: Vec<String>,
    /// Session length in ns (measured).
    pub wall_ns: u64,
}

struct Session {
    start: Instant,
    events: Vec<RawEvent>,
    names: Vec<String>,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    /// Set while the probe itself runs, so its own allocations are not logged.
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static SITE: Cell<Site> = const { Cell::new(NO_SITE) };
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Is a session open on this thread?
#[inline]
pub fn on() -> bool {
    ON.try_with(Cell::get).unwrap_or(false)
}

/// Run `f` on the open session, with logging of the probe's own allocations
/// suppressed. Does nothing when off or when already inside the probe.
#[inline]
fn record(f: impl FnOnce(&mut Session)) {
    if !on() {
        return;
    }
    let _ = BUSY.try_with(|busy| {
        if busy.get() {
            return;
        }
        busy.set(true);
        let _ = SESSION.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                if let Some(s) = s.as_mut() {
                    f(s);
                }
            }
        });
        busy.set(false);
    });
}

/// Open a session on this thread (clearing any previous one).
pub fn start() {
    BUSY.with(|b| b.set(true));
    SESSION.with(|s| {
        *s.borrow_mut() = Some(Session { start: Instant::now(), events: Vec::with_capacity(1 << 16), names: Vec::new() })
    });
    SITE.with(|s| s.set(NO_SITE));
    BUSY.with(|b| b.set(false));
    ON.with(|o| o.set(true));
}

/// Close the session and return what it recorded (empty if none was open).
pub fn stop() -> ProbeLog {
    ON.with(|o| o.set(false));
    SITE.with(|s| s.set(NO_SITE));
    BUSY.with(|b| b.set(true));
    let log = SESSION.with(|s| s.borrow_mut().take()).map(|s| ProbeLog {
        wall_ns: s.start.elapsed().as_nanos() as u64,
        events: s.events,
        names: s.names,
    });
    BUSY.with(|b| b.set(false));
    log.unwrap_or_default()
}

/// The global allocator handed out `bytes` at `ptr`.
#[inline]
pub fn on_alloc(ptr: *mut u8, bytes: usize) {
    if !on() {
        return;
    }
    let site = SITE.try_with(Cell::get).unwrap_or(NO_SITE);
    record(|s| s.events.push(RawEvent::Alloc { ptr: ptr as usize, bytes: bytes as u64, site }));
}

/// The global allocator took back `bytes` at `ptr`.
#[inline]
pub fn on_free(ptr: *mut u8, bytes: usize) {
    if !on() {
        return;
    }
    record(|s| s.events.push(RawEvent::Free { ptr: ptr as usize, bytes: bytes as u64 }));
}

/// `bytes` of data were copied, for `kind`.
#[inline]
pub fn copied(kind: CopyKind, bytes: usize) {
    if !on() {
        return;
    }
    let site = SITE.try_with(Cell::get).unwrap_or(NO_SITE);
    record(|s| s.events.push(RawEvent::Copy { kind, bytes: bytes as u64, site }));
}

fn intern(s: &mut Session, name: &str) -> u32 {
    (match s.names.iter().position(|n| n == name) {
        Some(i) => i,
        None => {
            s.names.push(name.to_owned());
            s.names.len() - 1
        }
    }) as u32
}

/// A user function `name` was entered.
#[inline]
pub fn fn_enter(name: &str) {
    record(|s| {
        let ns = s.start.elapsed().as_nanos() as u64;
        let id = intern(s, name);
        s.events.push(RawEvent::Enter { name: id, ns });
    });
}

/// A named point in the run (`Tracker` marks the end of every backward pass).
#[inline]
pub fn mark(name: &str) {
    record(|s| {
        let id = intern(s, name);
        s.events.push(RawEvent::Mark { name: id });
    });
}

/// The innermost function entered with [`fn_enter`] returned.
#[inline]
pub fn fn_exit() {
    record(|s| {
        let ns = s.start.elapsed().as_nanos() as u64;
        s.events.push(RawEvent::Exit { ns });
    });
}

/// Restores the previous call site when dropped (see [`site`]).
pub struct SiteGuard(Site);

impl Drop for SiteGuard {
    fn drop(&mut self) {
        let _ = SITE.try_with(|s| s.set(self.0));
    }
}

/// Make `start..end` the current call site until the guard drops; `None`
/// (and no work) when no session is open.
#[inline]
pub fn site(start: usize, end: usize) -> Option<SiteGuard> {
    if !on() {
        return None;
    }
    SITE.try_with(|s| SiteGuard(s.replace((start as u32, end as u32)))).ok()
}

/// `Rc::make_mut` for an array, reporting the copy it makes when the array
/// is still held elsewhere ([`CopyKind::SharedArray`]).
#[inline]
pub fn cow_array(arr: &mut Rc<Vec<Value>>) -> &mut Vec<Value> {
    if on() && (Rc::strong_count(arr) > 1 || Rc::weak_count(arr) > 0) {
        copied(CopyKind::SharedArray, arr.len() * std::mem::size_of::<Value>());
    }
    Rc::make_mut(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_recorded_without_a_session() {
        copied(CopyKind::SharedBuffer, 8);
        fn_enter("f");
        assert!(site(0, 1).is_none());
        let log = stop();
        assert!(log.events.is_empty());
    }

    #[test]
    fn a_shared_array_write_is_a_copy_and_a_unique_one_is_not() {
        start();
        let mut a = Rc::new(vec![Value::Int(1), Value::Int(2)]);
        cow_array(&mut a).push(Value::Int(3)); // unique: in place
        let keep = a.clone();
        {
            let _g = site(10, 20);
            cow_array(&mut a).push(Value::Int(4)); // shared: copied
        }
        let log = stop();
        let copies: Vec<_> = log.events.iter().filter(|e| matches!(e, RawEvent::Copy { .. })).collect();
        assert_eq!(
            copies,
            vec![&RawEvent::Copy { kind: CopyKind::SharedArray, bytes: 3 * std::mem::size_of::<Value>() as u64, site: (10, 20) }]
        );
        assert_eq!(keep.len(), 3);
        assert_eq!(a.len(), 4);
    }

    #[test]
    fn sites_nest_and_restore() {
        start();
        {
            let _a = site(1, 2);
            {
                let _b = site(3, 4);
                copied(CopyKind::SharedBuffer, 1);
            }
            copied(CopyKind::SharedBuffer, 2);
        }
        copied(CopyKind::SharedBuffer, 3);
        let sites: Vec<Site> = stop()
            .events
            .into_iter()
            .filter_map(|e| if let RawEvent::Copy { site, .. } = e { Some(site) } else { None })
            .collect();
        assert_eq!(sites, vec![(3, 4), (1, 2), NO_SITE]);
    }

    #[test]
    fn function_names_are_interned_in_order() {
        start();
        fn_enter("train");
        fn_enter("forward");
        fn_exit();
        fn_enter("forward");
        fn_exit();
        fn_exit();
        let log = stop();
        assert_eq!(log.names, vec!["train".to_string(), "forward".to_string()]);
        let names: Vec<u32> =
            log.events.iter().filter_map(|e| if let RawEvent::Enter { name, .. } = e { Some(*name) } else { None }).collect();
        assert_eq!(names, vec![0, 1, 1]);
    }
}
