//! How deep a CJC program may recurse, and a thread with enough stack for it.

/// The most function calls that may be active at once, in both executors. The next one fails with
/// `E8003`. It is a count, not a check of the free stack, so a program stops at the same call on
/// every machine. Tail calls do not add to it.
pub const MAX_CALL_DEPTH: usize = 10_000;

/// Stack for [`with_deep_stack`]. Ordinary code uses 5 to 16 KB per CJC call in release builds, so
/// [`MAX_CALL_DEPTH`] is reached first. This reserves addresses; memory is used as the stack grows.
const DEEP_STACK_BYTES: usize = 1 << 30;

/// The error message for a call to `name` beyond `limit`.
pub fn depth_error(name: &str, limit: usize) -> String {
    format!("stack overflow: more than {limit} nested calls, in `{}`", crate::value::shown_name(name))
}

/// Run `f` on a thread whose stack is large enough for [`MAX_CALL_DEPTH`], and return its result.
///
/// Use it around anything that executes a CJC program: a main thread has only 1 MB on Windows.
/// Thread-local state that `f` sets is gone when it returns. A panic in `f` continues in the
/// caller. If the thread cannot be created, `f` runs on the current one.
pub fn with_deep_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let mut f = Some(f);
    let mut result = None;
    let started = std::thread::scope(|scope| {
        let run = || result = f.take().map(|f| f());
        let name = std::thread::current().name().unwrap_or("cjc").to_string();
        match std::thread::Builder::new().name(name).stack_size(DEEP_STACK_BYTES).spawn_scoped(scope, run) {
            Ok(thread) => {
                if let Err(panic) = thread.join() {
                    std::panic::resume_unwind(panic);
                }
                true
            }
            Err(_) => false,
        }
    });
    match (started, result, f) {
        (true, Some(result), _) => result,
        (_, _, Some(f)) => f(),
        _ => unreachable!("the thread ran `f` or was not created"),
    }
}
