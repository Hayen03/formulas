//! Optional live-memory tracking for formula evaluation.
//!
//! By default the engine's memory limit (see
//! [`FormulaEngine::with_max_alloc`](crate::FormulaEngine::with_max_alloc)) is *cumulative*:
//! every byte an evaluation asks for is counted, and memory freed during the evaluation is
//! never given back. That is safe, but a long formula that builds and discards many
//! temporary values can hit the limit while using very little memory at any one time.
//!
//! A host that wants freed memory to be refunded installs [`TrackingAllocator`] as its
//! global allocator:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOCATOR: formulas::TrackingAllocator = formulas::TrackingAllocator::system();
//! ```
//!
//! The allocator keeps, for each thread, the number of bytes that thread has allocated and
//! not yet freed. When it is installed, the engine notes that number when an evaluation
//! starts and measures the evaluation by how far it has grown since. Memory released
//! during the evaluation is subtracted automatically, and allocations the engine's own
//! size estimates do not know about (host builtins, parser caches, ...) are counted too.
//!
//! Nothing changes for hosts that do not install it: the engine detects that the tracker is
//! not running and falls back to cumulative accounting.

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

/// Set by the first allocation that goes through a [`TrackingAllocator`]. Because every
/// Rust program allocates before `main`, this is reliably `true` by the time a formula is
/// evaluated if, and only if, the tracker is the global allocator.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// A global allocator that counts the bytes each thread currently holds, so the formula
/// engine can measure an evaluation's live memory instead of its cumulative allocations.
///
/// It forwards every request to an inner allocator `A` (the system allocator by default)
/// and only adds a thread-local counter update to each call. See the
/// [module documentation](self) for how the engine uses it.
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
/// `try_with` instead of `with`: during thread teardown the slot may already be gone, and
/// an allocator must never panic. Missing a few bytes at thread exit is harmless.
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

/// Returns `true` when a [`TrackingAllocator`] is the program's global allocator, i.e.
/// when the engine can measure live memory rather than cumulative allocations.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The calling thread's current live-byte count, or `None` when the tracker is not
/// installed. Only the difference between two readings on the same thread is meaningful.
pub(crate) fn live_bytes() -> Option<isize> {
    if is_active() {
        LIVE_BYTES.try_with(Cell::get).ok()
    } else {
        None
    }
}
