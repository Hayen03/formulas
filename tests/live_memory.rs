//! Live memory accounting with the tracking allocator installed.
//!
//! This is an integration test, not a unit test, because installing a global allocator
//! affects the whole test binary: the unit tests check the cumulative accounting used
//! when no tracker is installed.

use formulas::{Env, Error, EvalValue, FormulaEngine, TrackingAllocator};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::system();

const MIB: usize = 1024 * 1024;

#[test]
fn freed_memory_is_refunded() {
    assert!(formulas::tracking::is_active());
    let env = Env::new();
    let mut engine = FormulaEngine::new(Some(1)).with_max_alloc(4 * MIB);
    // Each `range(50000)` is well over a megabyte and is dropped as soon as `len` returns.
    // Cumulative accounting would need more than 100 MiB in total; live accounting only
    // ever sees one list at a time.
    let source = "reduce(range(100), fn acc, _x -> acc + len(range(50000)), 0)";
    assert_eq!(engine.evaluate(source, &env).unwrap(), EvalValue::Int(5_000_000));
}

#[test]
fn live_values_still_count() {
    let env = Env::new();
    let mut engine = FormulaEngine::new(Some(1)).with_max_alloc(4 * MIB);
    // One list that is too large on its own is refused before it is allocated...
    let error = engine.evaluate("range(1000000)", &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::AllocationLimit { .. }), "{error:#}");
    // ...and so are lists that fit one by one (about 2.4 MB each) but are all kept
    // alive together.
    let error = engine
        .evaluate("[range(100000), range(100000), range(100000), range(100000)]", &env)
        .unwrap_err();
    assert!(matches!(error.without_context(), Error::AllocationLimit { .. }), "{error:#}");
}
