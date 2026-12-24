//! Allocation-free evaluation (`FormulaEngine::evalexpr_noalloc`).
//!
//! An integration test because it installs its own global allocator, which counts the heap
//! allocations made by the current thread while a measurement is running. Tests run on
//! separate threads, so they do not disturb each other's counts.
//!
//! Each case is measured on its *second* evaluation: the first run is a warm-up, so lazy
//! statics and capacity reserved by the engine itself are not counted. What is checked is
//! the steady state, which is what a real-time host (an audio callback) cares about.
//!
//! Three kinds of case:
//! - `ok!`: must succeed, return the same value as normal mode, and allocate nothing.
//! - `forbidden!`: needs memory by nature, so it must fail with `ForbiddenAllocation`,
//!   and allocate nothing on the way to that error.
//! - `err!`: a formula error (unknown variable, division by zero, ...) that must be reported
//!   without allocating.
//!
//! To see where a failing case allocates, run it with `NOALLOC_TRACE=1` and
//! `--nocapture`: the backtrace of the first few allocations is printed.
//!
//! ```text
//! NOALLOC_TRACE=1 cargo test --test noalloc let_simple -- --nocapture
//! ```

use formulas::{ArithmeticError, ConversionError, LimitError, LookupError, Env, Error, Value, Engine, Parser, Tokenizer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

// ---------------------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------------------

thread_local! {
    // `const` and `Cell`: reading these must neither allocate nor register a destructor,
    // since the allocator itself reads them.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static TRACE: Cell<usize> = const { Cell::new(0) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn record(&self) {
        if !COUNTING.get() || IN_HOOK.get() {
            return;
        }
        COUNT.set(COUNT.get() + 1);
        let remaining = TRACE.get();
        if remaining > 0 {
            TRACE.set(remaining - 1);
            // Capturing and printing allocate: let those through uncounted.
            IN_HOOK.set(true);
            let trace = std::backtrace::Backtrace::force_capture();
            eprintln!("---- allocation #{} ----\n{trace}", COUNT.get());
            IN_HOOK.set(false);
        }
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.record();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        self.record();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.record();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Runs `operation` and returns its result with the number of allocations it made.
fn count_allocations<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    let trace = if std::env::var_os("NOALLOC_TRACE").is_some() { 3 } else { 0 };
    COUNT.set(0);
    TRACE.set(trace);
    COUNTING.set(true);
    let result = operation();
    COUNTING.set(false);
    TRACE.set(0);
    (result, COUNT.get())
}

// ---------------------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------------------

fn parse(source: &str) -> formulas::Expr {
    let tokens = Tokenizer::new(source).tokenize().unwrap_or_else(|e| panic!("lexing `{source}`: {e}"));
    Parser::new(tokens).parse().unwrap_or_else(|e| panic!("parsing `{source}`: {e}"))
}

/// The variables every case can use. Everything here is built before measuring, the way
/// a host would prepare its environment outside the real-time thread.
fn fixture() -> Env<'static> {
    let mut engine = Engine::new(Some(1));
    let empty = Env::new();
    let mut env = Env::new();
    let mut set = |name: &str, value: Value| env.insert(name, value).unwrap();
    set("x", Value::Float(0.5));
    set("n", Value::Int(7));
    set("flag", Value::Bool(true));
    set("nothing", Value::Null);
    set("s", Value::String("hello".into()));
    set("xs", engine.evaluate("[1, 2, 3]", &empty).unwrap());
    set("pair", engine.evaluate("[10, 20]", &empty).unwrap());
    set("nested", engine.evaluate("[[1, 2], [3, 4]]", &empty).unwrap());
    set("d", engine.evaluate("{'a': 1, 'b': 2.5}", &empty).unwrap());
    set("double", engine.evaluate("fn v -> v * 2", &empty).unwrap());
    set("add", engine.evaluate("fn a, b -> a + b", &empty).unwrap());
    set("first", engine.evaluate("fn [a, *_] -> a", &empty).unwrap());
    set("scaled", engine.evaluate("let k = 3 for fn v -> v * k", &empty).unwrap());
    set("get_args", engine.evaluate("fn -> args", &empty).unwrap());
    set("twice", engine.evaluate("fn f, v -> f(f(v))", &empty).unwrap());
    // Resolves `countdown` from the caller's environment on each call.
    set("countdown", engine.evaluate("fn v -> 0 if v <= 0 else countdown(v - 1)", &empty).unwrap());
    // A namespaced environment, kept as an owned parent by `solidified`.
    let mut geo = Env::new();
    geo.insert("origin", Value::Int(3)).unwrap();
    let geo = geo.with_namespace(&["geo"]).unwrap();
    Env::new().with_parent(&env).with_parent(&geo).solidified()
}

fn noalloc_engine() -> Engine {
    Engine::new(Some(1)).with_max_rec(16)
}

/// Evaluates `source` without allocations, after one warm-up run, and returns the result
/// of the measured run with its allocation count.
fn measure(engine: &mut Engine, source: &str, env: &Env) -> (formulas::Result<Value>, usize) {
    let ast = parse(source);
    let _ = engine.evalexpr_noalloc(&ast, env);
    count_allocations(|| engine.evalexpr_noalloc(&ast, env))
}

/// Must succeed, agree with normal mode, and not allocate.
fn check_ok(source: &str) {
    let env = fixture();
    let expected = Engine::new(Some(1))
        .evalexpr(&parse(source), &env)
        .unwrap_or_else(|e| panic!("`{source}` fails even in normal mode: {e:#}"));
    let mut engine = noalloc_engine();
    let (result, allocations) = measure(&mut engine, source, &env);
    // Format only after measuring: formatting allocates.
    let value = result.unwrap_or_else(|e| panic!("`{source}` failed in noalloc mode: {e:#}"));
    assert_eq!(value, expected, "`{source}`: noalloc result differs from normal mode");
    assert_eq!(allocations, 0, "`{source}` allocated {allocations} time(s)");
}

/// Must be refused with `ForbiddenAllocation`, without allocating first.
fn check_forbidden(source: &str) {
    let env = fixture();
    let mut engine = noalloc_engine();
    let (result, allocations) = measure(&mut engine, source, &env);
    match result {
        Ok(value) => panic!("`{source}` succeeded with {value} ({allocations} allocation(s)); expected ForbiddenAllocation"),
        Err(error) => assert!(
            matches!(error.without_context(), Error::Limit(LimitError::ForbiddenAllocation(_))),
            "`{source}`: expected ForbiddenAllocation, got {error:#}"
        ),
    }
    assert_eq!(allocations, 0, "`{source}` allocated {allocations} time(s) before being refused");
}

/// Must fail with the expected error, without allocating to report it.
fn check_err(source: &str, expected: impl Fn(&Error) -> bool, description: &str) {
    let env = fixture();
    let mut engine = noalloc_engine();
    let (result, allocations) = measure(&mut engine, source, &env);
    match result {
        Ok(value) => panic!("`{source}` succeeded with {value}; expected {description}"),
        Err(error) => assert!(
            expected(error.without_context()),
            "`{source}`: expected {description}, got {error:#}"
        ),
    }
    assert_eq!(allocations, 0, "`{source}` allocated {allocations} time(s) to report its error");
}

macro_rules! ok {
    ($($name:ident: $source:expr,)*) => {$(
        #[test]
        fn $name() { check_ok($source) }
    )*};
}

macro_rules! forbidden {
    ($($name:ident: $source:expr,)*) => {$(
        #[test]
        fn $name() { check_forbidden($source) }
    )*};
}

macro_rules! err {
    ($($name:ident: $source:expr => $pattern:pat,)*) => {$(
        #[test]
        fn $name() {
            check_err($source, |error| matches!(error, $pattern), stringify!($pattern))
        }
    )*};
}

// ---------------------------------------------------------------------------------------
// Must succeed without allocating
// ---------------------------------------------------------------------------------------

mod scalars {
    use super::*;
    ok! {
        int_literal: "1",
        float_literal: "2.5",
        bool_literal: "True",
        null_literal: "null",
        string_literal: "'constant'",
        char_literal: "c'a'",
        variable: "x",
        string_variable: "s",
        list_variable: "xs",
    }
}

mod operators {
    use super::*;
    ok! {
        arithmetic: "x * 2 + 1",
        precedence: "1 + 2 * 3 - 4 / 2",
        floor_div_and_mod: "n // 2 + n % 3",
        power: "x ** 2",
        unary_minus: "-x",
        comparison: "x < 1",
        compare_chain: "0 < x < 1 <= n",
        equality: "n == 7 and x != 1",
        string_equality: "s == 'hello'",
        logic: "flag and not (x > 1) or False",
        short_circuit: "True or missing_variable",
        ternary: "1 if flag else 2",
        null_coalesce: "nothing ?? x",
        membership: "2 in xs",
        not_membership: "'z' not in s",
        type_check: "int === type(n)",
    }
}

mod access {
    use super::*;
    ok! {
        index: "xs[0]",
        negative_index: "xs[-1]",
        nested_index: "nested[1][0]",
        dict_key: "d['a']",
        dict_member: "d.b",
        list_len: "len(xs)",
        string_len: "len(s)",
        full_list_slice: "xs[:]",
        full_string_slice: "s[0:5:1]",
        clamped_full_slice: "xs[-10:10]",
        string_index: "s[0]",
        negative_string_index: "s[-1]",
        string_index_equals_string: "s[0] == 'h'",
    }
}

mod builtins {
    use super::*;
    ok! {
        sin: "sin(x)",
        nested_math: "abs(-x) + x.floor() + sqrt(4)",
        min_max: "min(1, n) + max(x, 2)",
        list_sum: "xs.sum()",
        list_max: "xs.max()",
        list_min: "xs.min()",
        list_any: "xs.any()",
        list_all: "xs.all()",
        sum_function: "sum(xs)",
        dict_len: "d.len()",
        string_starts_with: "s.startswith('he')",
        string_starts_with_char: "s.startswith(c'h')",
        char_in_string: "c'e' in s",
        char_order: "c'a' < c'b' and c'b' < 'c'",
        char_from_int: "char(97)",
        char_from_string: "char('a')",
        int_from_char: "int(s[0])",
        char_predicate: "c'a'.isalpha() and not c'a'.isdigit()",
        string_predicate: "s.isalpha() and s.islower()",
        int_conversion: "int(x)",
        float_conversion: "float(n)",
        bool_conversion: "bool(n)",
        list_identity_repeat: "xs * 1",
        string_identity_repeat: "s * 1",
        unchanged_trim: "s.trim()",
        time_date: "time::date(2026, 12, 24, 18, 30)",
        time_of_day: "time::date(2026, 12, 24) + time::time(18, 30)",
        time_parts: "time::year(n) + time::month(n) + time::weekday(n) + time::yearday(n)",
        time_duration: "time::hours(time::duration(1, 2, 30))",
        time_add_months: "time::add_months(time::date(2026, 1, 31), 1)",
        rooted_global: "::abs(n)",
        rooted_path: "::time::year(n)",
        path_beside_local: "let year = 1 for time::year(n) + year",
        full_slice_with_path_separator: "xs[::]",
        host_namespace: "geo::origin + n",
        rooted_host_namespace: "::geo::origin",
    }
}

mod let_bindings {
    use super::*;
    ok! {
        let_simple: "let y = x for y * y",
        let_several: "let a = 1, b = a + 1 for a + b",
        let_nested: "let a = 1 for let b = a + 1 for a * b",
        let_shadowing: "let x = 3 for x * 2",
        let_shadow_then_outer: "(let x = 3 for x) + x",
        let_in_argument: "sin(let y = x for y)",
        let_destructure: "let [a, b] = pair for a + b",
        let_destructure_joker: "let [a, _] = pair for a",
        let_destructure_rest_joker: "let [a, *_] = xs for a",
        let_destructure_nested: "let [[a, b], _] = nested for a + b",
        let_joker: "let _ = 1 for x",
        let_many: "let a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8, i = 9 for a + b + c + d + e + f + g + h + i",
    }
}

mod user_functions {
    use super::*;
    ok! {
        call_one_argument: "double(x)",
        call_two_arguments: "add(1, n)",
        call_nested: "double(double(n))",
        call_destructuring_parameter: "first(xs)",
        call_with_capture: "scaled(2)",
        higher_order: "twice(double, 3)",
        recursion: "countdown(5)",
        let_inside_call: "double(let y = n for y + 1)",
        call_inside_let: "let y = double(n) for y + 1",
    }
}

// ---------------------------------------------------------------------------------------
// Must be refused, without allocating first
// ---------------------------------------------------------------------------------------

mod refused {
    use super::*;
    forbidden! {
        list_literal: "[1, 2]",
        empty_list: "[]",
        dict_literal: "{'a': 1}",
        list_comprehension: "[v for v in xs]",
        dict_comprehension: "{v: v for v in xs}",
        string_concat: "s + '!'",
        list_concat: "xs + xs",
        dict_concat: "d + d",
        string_repeat: "s * 2",
        list_repeat: "xs * 2",
        list_repeat_zero: "xs * 0",
        string_repeat_zero: "s * 0",
        list_slice: "xs[0:2]",
        string_slice: "s[1:3]",
        closure_creation: "fn v -> v",
        to_str: "str(x)",
        str_to_list: "list(s)",
        char_concat: "c'a' + c'b'",
        char_string_concat: "s + c'!'",
        char_repeat: "c'a' * 2",
        char_upper: "c'a'.upper()",
        char_to_str: "str(c'a')",
        range_call: "range(3)",
        eval_call: "eval('1')",
        map_call: "xs.map(double)",
        upper_call: "s.upper()",
        changed_trim: "' a '.trim()",
        rest_capture: "let [a, *rest] = xs for a",
        args_capture: "get_args(1, 2)",
        time_fmtdt: "time::fmtdt(n, '%F')",
        time_to_parts: "time::to_parts(n)",
        stepped_slice: "xs[::2]",
    }
}

// ---------------------------------------------------------------------------------------
// Formula errors must be reported without allocating
// ---------------------------------------------------------------------------------------

mod errors {
    use super::*;
    err! {
        unknown_variable: "missing" => Error::Lookup(LookupError::UnknownVariable { .. }),
        unknown_in_let: "let y = 1 for missing" => Error::Lookup(LookupError::UnknownVariable { .. }),
        unknown_member: "d.missing" => Error::Lookup(LookupError::UnknownMember { .. }) | Error::Lookup(LookupError::UnknownKey { .. }),
        unknown_key: "d['missing']" => Error::Lookup(LookupError::UnknownKey { .. }) | Error::Lookup(LookupError::UnknownMember { .. }),
        index_out_of_bounds: "xs[10]" => Error::Lookup(LookupError::IndexOutOfBounds { .. }),
        division_by_zero: "1 / 0" => Error::Arithmetic(ArithmeticError::DivisionByZero(_)),
        type_mismatch: "1 + d" => Error::Type(_),
        not_callable: "n(1)" => Error::Type(_),
        builtin_arity: "sin()" => Error::Arity { .. },
        user_arity: "add(1)" => Error::Arity { .. },
        destructure_mismatch: "let [a, b] = xs for a" => Error::InvalidArgument(_),
        destructure_non_list: "let [a] = n for a" => Error::Type(_),
        user_error: "error('boom')" => Error::User(_),
        recursion_limit: "countdown(100)" => Error::Limit(LimitError::Recursion { .. }) | Error::Limit(LimitError::ForbiddenAllocation(_)),
        negative_sqrt: "sqrt(-1)" => Error::InvalidArgument(_),
        unknown_path: "time::missing" => Error::Lookup(LookupError::UnknownPath { .. }),
        unknown_namespace: "missing::year(n)" => Error::Lookup(LookupError::UnknownPath { .. }),
        shadowed_namespace: "let time = 1 for time::year(n)" => Error::Lookup(LookupError::ShadowedNamespace { .. }),
        shadowed_host_namespace: "let geo = 1 for geo::origin" => Error::Lookup(LookupError::ShadowedNamespace { .. }),
        invalid_date: "time::date(2026, 2, 30)" => Error::InvalidArgument(_),
        invalid_char_code: "char(-1)" => Error::Conversion(ConversionError::InvalidChar { .. }),
        invalid_char_text: "char(s)" => Error::Conversion(ConversionError::InvalidChar { .. }),
    }

    /// The step budget is part of the real-time story: a runaway formula must stop
    /// without allocating its error.
    #[test]
    fn step_limit() {
        let env = fixture();
        let mut engine = noalloc_engine().with_max_steps(50);
        let (result, allocations) = measure(&mut engine, "countdown(15)", &env);
        let error = result.expect_err("expected the step limit");
        assert!(matches!(error.without_context(), Error::Limit(LimitError::Steps { .. })), "{error:#}");
        assert_eq!(allocations, 0, "allocated {allocations} time(s) to report the step limit");
    }
}

// ---------------------------------------------------------------------------------------
// Mode semantics
// ---------------------------------------------------------------------------------------

/// `evalexpr_noalloc` puts the engine back in the mode it found it in, also on error.
#[test]
fn mode_is_restored_after_noalloc_call() {
    let env = fixture();
    let mut engine = Engine::new(Some(1));
    assert!(engine.evalexpr_noalloc(&parse("[1]"), &env).is_err());
    assert!(engine.evalexpr(&parse("[1]"), &env).is_ok(), "allocations stayed forbidden");
}

/// An engine built with `with_allow_alloc(false)` behaves like `evalexpr_noalloc`.
#[test]
fn engine_level_flag_applies_to_evalexpr() {
    let env = fixture();
    let mut engine = Engine::new(Some(1)).with_allow_alloc(false);
    let error = engine.evalexpr(&parse("[1]"), &env).unwrap_err();
    assert!(matches!(error.without_context(), Error::Limit(LimitError::ForbiddenAllocation(_))), "{error:#}");
    let (result, allocations) = {
        let ast = parse("let y = x for y * y");
        let _ = engine.evalexpr(&ast, &env);
        count_allocations(|| engine.evalexpr(&ast, &env))
    };
    assert!(result.is_ok());
    assert_eq!(allocations, 0, "allocated {allocations} time(s)");
}

/// Parsing allocates, so `evaluate` cannot honour the flag: it must refuse rather than
/// silently allocate.
#[test]
fn evaluate_refuses_when_allocations_are_forbidden() {
    let env = fixture();
    let mut engine = Engine::new(Some(1)).with_allow_alloc(false);
    match engine.evaluate("1 + 1", &env) {
        Ok(value) => panic!("evaluate succeeded with {value}; it parses, so it allocates"),
        Err(error) => assert!(matches!(error.without_context(), Error::Limit(LimitError::ForbiddenAllocation(_))), "{error:#}"),
    }
}

/// The same engine, evaluating the same formula many times, never starts allocating:
/// no hidden growth (call stack, scratch buffers) after the warm-up.
#[test]
fn repeated_evaluation_stays_allocation_free() {
    let env = fixture();
    let mut engine = noalloc_engine();
    let ast = parse("double(x) + let y = n for add(y, 1)");
    let _ = engine.evalexpr_noalloc(&ast, &env);
    let (results, allocations) = count_allocations(|| {
        (0..1000).all(|_| engine.evalexpr_noalloc(&ast, &env).is_ok())
    });
    assert!(results, "an evaluation failed");
    assert_eq!(allocations, 0, "allocated {allocations} time(s) over 1000 evaluations");
}

/// A fresh engine should be ready for real-time use without a warm-up evaluation: the
/// first evaluation must not allocate either.
#[test]
fn first_evaluation_does_not_allocate() {
    let env = fixture();
    let ast = parse("double(x) + let y = n for add(y, 1)");
    let mut engine = noalloc_engine();
    let (result, allocations) = count_allocations(|| engine.evalexpr_noalloc(&ast, &env));
    assert!(result.is_ok(), "{:?}", result.err().map(|e| e.to_string()));
    assert_eq!(allocations, 0, "the first evaluation allocated {allocations} time(s)");
}
