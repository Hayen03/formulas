//! Live-memory tracking for the engine's memory limit.
//!
//! The memory limit (see [`Engine::with_max_alloc`](crate::Engine::with_max_alloc)) is
//! *cumulative* by default: every byte an evaluation asks for counts, and frees are ignored.
//! A long formula that builds and discards many temporary values can then reach the limit
//! while holding little memory at any one time.
//!
//! To count live memory instead, install [`TrackingAllocator`] as the global allocator:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOCATOR: formulas::TrackingAllocator = formulas::TrackingAllocator::system();
//! ```
//!
//! The allocator keeps, per thread, the number of bytes allocated and not yet freed. The
//! engine reads it when an evaluation starts and measures the evaluation by its growth
//! since. Frees are subtracted, and allocations the engine's own estimates miss (host
//! built-ins, parser buffers, ...) count too.
//!
//! The engine detects whether the tracker is installed, and uses cumulative accounting
//! otherwise.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    // Bytes allocated minus bytes freed *by this thread*. It is signed because memory can
    // be freed by a different thread than the one that allocated it, which can drive one
    // thread's count below zero. Only differences between two readings on the same thread
    // are meaningful.
    //
    // `const` initialisation and a `Cell` with no destructor matter here: the allocator
    // runs inside every allocation, so reading this slot must neither allocate nor
    // register a thread-exit destructor (either would recurse into the allocator).
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

/// Set by the first allocation through a [`TrackingAllocator`]. Every Rust program
/// allocates before `main`, so by the time a formula runs this is `true` exactly when the
/// tracker is the global allocator.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// A global allocator that counts the bytes each thread holds, so the engine can measure
/// an evaluation's live memory.
///
/// It forwards every request to an inner allocator `A` (the system allocator by default)
/// and adds one thread-local counter update to each call. The engine reads the count when
/// an evaluation starts and measures the evaluation by its growth since; see
/// [`Engine::with_max_alloc`](crate::Engine::with_max_alloc).
///
/// ```ignore
/// // With the system allocator:
/// #[global_allocator]
/// static ALLOCATOR: formulas::TrackingAllocator = formulas::TrackingAllocator::system();
///
/// // Wrapping another allocator, for example mimalloc:
/// #[global_allocator]
/// static ALLOCATOR: formulas::TrackingAllocator<mimalloc::MiMalloc> =
///     formulas::TrackingAllocator::new(mimalloc::MiMalloc);
/// ```
pub struct TrackingAllocator<A = System> {
    inner: A,
}

impl TrackingAllocator<System> {
    /// A tracker over the platform's default allocator.
    pub const fn system() -> Self {
        Self { inner: System }
    }
}

impl<A> TrackingAllocator<A> {
    /// A tracker that forwards every request to `inner`.
    pub const fn new(inner: A) -> Self {
        Self { inner }
    }
}

/// Adds `delta` bytes to the calling thread's live count.
///
/// Uses `try_with`: during thread teardown the slot may be gone, and an allocator must never
/// panic. Missing a few bytes at thread exit is harmless.
#[inline]
fn record(delta: isize) {
    let _ = LIVE_BYTES.try_with(|live| live.set(live.get().wrapping_add(delta)));
    // A relaxed store is enough: the flag only ever goes from false to true, and the
    // engine reads it long after the first allocation of the program.
    if !ACTIVE.load(Ordering::Relaxed) {
        ACTIVE.store(true, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards to the inner allocator with the caller's arguments
// unchanged and returns its result unchanged. The only addition is bookkeeping on a
// thread-local integer, which neither allocates nor panics.
unsafe impl<A: GlobalAlloc> GlobalAlloc for TrackingAllocator<A> {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded under the caller's guarantees.
        let pointer = unsafe { self.inner.alloc(layout) };
        // Count only allocations that succeeded.
        if !pointer.is_null() {
            record(layout.size() as isize);
        }
        pointer
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded under the caller's guarantees.
        let pointer = unsafe { self.inner.alloc_zeroed(layout) };
        if !pointer.is_null() {
            record(layout.size() as isize);
        }
        pointer
    }

    #[inline]
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwarded under the caller's guarantees.
        unsafe { self.inner.dealloc(pointer, layout) };
        record(-(layout.size() as isize));
    }

    #[inline]
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded under the caller's guarantees.
        let moved = unsafe { self.inner.realloc(pointer, layout, new_size) };
        // On failure the old block is untouched and still owned by the caller, so the
        // count must not change.
        if !moved.is_null() {
            record((new_size as isize).wrapping_sub(layout.size() as isize));
        }
        moved
    }
}

/// Returns `true` when a [`TrackingAllocator`] is the program's global allocator, that is
/// when the engine measures live memory. Exported as `tracking_active`.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The calling thread's live-byte count, or `None` without the tracker. Only the
/// difference between two readings on the same thread is meaningful.
pub(crate) fn live_bytes() -> Option<isize> {
    if is_active() {
        LIVE_BYTES.try_with(Cell::get).ok()
    } else {
        None
    }
}
