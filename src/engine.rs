use indexmap::IndexMap;
use rand::{SeedableRng, RngExt};
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;
use std::sync::Arc;

use crate::{builtins::GLOBAL_ENV, env::{BindingOrigin, BindingPattern, Env, format_patterns}, err::{ArgumentCount, Error, Result, ResultContext, bail}, expr::{Comprehension, Expr, Index}, func::{FormulaClosure, FormulaFunction, Function}, parser::{BinaryOperator, Parser, Tokenizer, UnaryOperator}, utils::{comprehension_rows, evaluate_binary, find_formula_end, full_formula, fully_wrapped_formula, is_word, slice_value, strip_formula_dollars, text_size_bound}, values::{EvalKey, EvalType, EvalValue, diagnostic_expression}};

/// Number of arguments a call holds without allocating, receiver included. Calls with more
/// arguments are refused when allocations are forbidden.
pub const INLINE_ARGUMENTS: usize = 8;

/// The evaluated arguments of one call. Held on the Rust stack up to [`INLINE_ARGUMENTS`].
type Arguments = SmallVec<[EvalValue; INLINE_ARGUMENTS]>;


/// One entry of the engine's call stack. Cheap to create: a user function's name, such as
/// `fn(a, b)`, is only formatted when an error displays it.
#[derive(Clone, Debug)]
pub(crate) enum CallName {
    /// A builtin or registered function.
    Named(Arc<str>),
    /// A type used as a conversion function, such as `int`.
    Static(&'static str),
    /// A user-defined function, named after its parameters.
    User(Option<Arc<[BindingPattern]>>),
}

impl std::fmt::Display for CallName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(name) => f.write_str(name),
            Self::Static(name) => f.write_str(name),
            Self::User(parameters) => write!(
                f,
                "fn({})",
                parameters.as_deref().map(format_patterns).unwrap_or_default()
            ),
        }
    }
}


/// Parses, formats, and evaluates formulas with deterministic random support.
pub struct FormulaEngine {
    /// Source of every random number (`dice`, `random`, `shuffle`, ...). Seeded from
    /// [`FormulaEngine::new`], so a fixed seed replays the same rolls.
    pub(crate) rng: ChaCha8Rng,
    /// Engine globals: the built-ins plus anything set with [`FormulaEngine::with_globals`].
    /// Every evaluation uses them as the outermost scope.
    globals: Env<'static>,
    /// Names of the functions currently being called, innermost last. Used to enforce
    /// `max_rec` and to show the call chain in recursion errors.
    call_stack: Vec<CallName>,
    /// Maximum depth of nested function calls. See [`FormulaEngine::with_max_rec`].
    max_rec: usize,
    /// Names that closures never capture. See [`FormulaEngine::with_capture_ignore`].
    capture_ignore: Arc<[Arc<str>]>,
    /// Memory limit of one top-level evaluation, in bytes; `None` disables it.
    /// See [`FormulaEngine::with_max_alloc`].
    max_alloc: Option<usize>,
    /// Cumulative accounting only: bytes charged since the outermost evaluation started.
    /// Unused while a [`TrackingAllocator`](crate::TrackingAllocator) measures live memory.
    alloc_used: usize,
    /// Live accounting only: the thread's live-byte count when the outermost evaluation
    /// started. `None` when the tracking allocator is not installed.
    alloc_base: Option<isize>,
    /// Step limit of one top-level evaluation; `None` disables it.
    /// See [`FormulaEngine::with_max_steps`].
    max_steps: Option<u64>,
    /// Steps taken since the outermost evaluation started.
    steps: u64,
    /// Nesting of evaluations and calls. Both budgets reset when it rises from zero, so a
    /// function called from inside an evaluation shares the caller's budgets.
    scope_depth: usize,
    /// Whether allocations are allowed by the engine.
    pub(crate) allow_alloc: bool,
}

impl FormulaEngine {
    /// Default memory limit of one top-level evaluation: 128 MiB.
    pub const DEFAULT_MAX_ALLOC: usize = 128 * 1024 * 1024;

    /// Default step limit of one top-level evaluation: ten million steps, well under a
    /// second of work on a desktop machine.
    pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;

    /// Default maximum active call depth shared by built-in and user-defined functions.
    pub const DEFAULT_MAX_REC: usize = 32;

    /// Creates a formula engine with deterministic randomness when `seed` is supplied.
    ///
    /// Parsed expressions are cached by normalized source text for reuse.
    pub fn new(seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(seed) => ChaCha8Rng::seed_from_u64(seed),
            None => ChaCha8Rng::from_rng(&mut rand::rng()),
        };
        Self {
            rng,
            globals: GLOBAL_ENV.clone().into_engine_globals(),
            call_stack: Vec::with_capacity(Self::DEFAULT_MAX_REC),
            max_rec: Self::DEFAULT_MAX_REC,
            capture_ignore: Arc::new([]),
            max_alloc: None,
            alloc_used: 0,
            alloc_base: None,
            max_steps: None,
            steps: 0,
            scope_depth: 0,
            allow_alloc: true,
        }
    }

    /// Replaces engine globals with a snapshot of every visible binding in `globals`.
    /// These bindings remain dynamic in closures unless a local binding shadows them.
    pub fn with_globals(
        self,
        globals: Env<'static>,
    ) -> Self {
        Self {
            globals: globals.into_engine_globals(),
            ..self
        }
    }
    /// Sets the maximum active call depth shared by built-in and user-defined functions.
    /// The default is 32.
    pub fn with_max_rec(mut self, max_rec: usize) -> Self {
        self.max_rec = max_rec;
        self.call_stack.reserve(self.max_rec.saturating_sub(self.call_stack.capacity()));
        self
    }
    /// Returns the maximum active call depth shared by built-in and user-defined functions.
    pub fn get_max_rec(&self) -> usize {
        self.max_rec
    }
    /// Sets whether allocations are allowed by the engine.
    /// The default is `true`.
    pub fn with_allow_alloc(mut self, allow_alloc: bool) -> Self {
        self.allow_alloc = allow_alloc;
        self
    }

    /// Returns a mutable reference to the engine's random number generator.
    pub fn rand(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    /// Sets the memory limit, in bytes, of one top-level evaluation, or disables it
    /// with `None`. There is no limit by default; [`DEFAULT_MAX_ALLOC`](Self::DEFAULT_MAX_ALLOC)
    /// (128 MiB) is a reasonable one for formulas written by users.
    ///
    /// ```
    /// # use formulas::FormulaEngine;
    /// let limited = FormulaEngine::new(None).with_max_alloc(16 * 1024 * 1024);
    /// let unlimited = FormulaEngine::new(None).with_max_alloc(None);
    /// ```
    ///
    /// Every operation whose result can be larger than its inputs (literals, comprehensions,
    /// `range`, `genlist`, concatenation, repetition, conversion to text, ...) works out the
    /// size of what it is about to build and checks it against the limit *before*
    /// allocating. Past the limit, it fails with [`Error::AllocationLimit`] instead of
    /// exhausting the host's memory.
    ///
    /// How memory is counted depends on the host:
    ///
    /// - With [`TrackingAllocator`](crate::TrackingAllocator) installed as the global
    ///   allocator, the limit applies to **live** memory: what the evaluation's thread holds
    ///   now minus what it held when the evaluation started. Freed memory no longer counts.
    /// - Otherwise the limit is **cumulative**: every size checked is added up and nothing
    ///   is refunded, which also roughly bounds the total work of an evaluation.
    ///
    /// Disabling the limit does not make evaluation infallible: allocations are still
    /// reserved with `try_reserve`, so a request the system refuses becomes
    /// [`Error::AllocationFailed`] instead of aborting the process. (Operating systems that
    /// overcommit memory may accept requests they cannot honour, which is what the limit is
    /// for.)
    ///
    /// The budget resets at the start of each outermost [`evaluate`](Self::evaluate),
    /// [`evalexpr`](Self::evalexpr), [`format`](Self::format) or function call.
    pub fn with_max_alloc(mut self, max_alloc: impl Into<Option<usize>>) -> Self {
        self.max_alloc = max_alloc.into();
        self
    }
    /// Returns the memory limit, in bytes, of one top-level evaluation (`None` if disabled).
    pub fn get_max_alloc(&self) -> Option<usize> {
        self.max_alloc
    }
    /// Returns the memory, in bytes, that the current (or last) top-level evaluation is
    /// using, measured the same way as the limit: live bytes with the tracking allocator,
    /// bytes charged so far without it.
    pub fn allocated(&self) -> usize {
        match (self.alloc_base, crate::tracking::live_bytes()) {
            // Freeing memory that existed before the evaluation can push the live count
            // below the starting point; that is not negative usage, just zero.
            (Some(base), Some(now)) => now.saturating_sub(base).max(0) as usize,
            _ => self.alloc_used,
        }
    }

    /// Sets the step limit of one top-level evaluation, or disables it with `None`.
    /// There is no limit by default; [`DEFAULT_MAX_STEPS`](Self::DEFAULT_MAX_STEPS) is a
    /// reasonable one for formulas written by users.
    ///
    /// ```
    /// # use formulas::FormulaEngine;
    /// let limited = FormulaEngine::new(None).with_max_steps(1_000_000);
    /// let unlimited = FormulaEngine::new(None).with_max_steps(None);
    /// ```
    ///
    /// The memory limit cannot stop a formula that runs for a long time in little memory,
    /// for example deep recursion that branches at every level, or (with the tracking
    /// allocator) a fold that keeps replacing one value with another. The step limit does:
    /// evaluating any expression node costs one step, entering any function costs one, and
    /// a builtin that loops internally (like rolling dice) costs one per iteration. Past
    /// the limit, evaluation fails with [`Error::StepLimit`].
    ///
    /// Like the memory limit, the count resets at the start of each outermost evaluation.
    ///
    /// Known gap: work done inside a single builtin over an existing value is not counted
    /// element by element. Comparing two deeply nested values that share their contents,
    /// for example, can take long without taking steps. Such values are bounded by the
    /// memory limit only when something copies them.
    pub fn with_max_steps(mut self, max_steps: impl Into<Option<u64>>) -> Self {
        self.max_steps = max_steps.into();
        self
    }
    /// Returns the step limit of one top-level evaluation (`None` if disabled).
    pub fn get_max_steps(&self) -> Option<u64> {
        self.max_steps
    }
    /// Returns the steps taken by the current (or last) top-level evaluation.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Runs `operation` as part of the current evaluation, starting fresh budgets when no
    /// evaluation is in progress.
    fn scoped<T>(&mut self, operation: impl FnOnce(&mut Self) -> T) -> T {
        if self.scope_depth == 0 {
            self.alloc_used = 0;
            self.steps = 0;
            // Reading the live count is cheap, but only worth doing when it will be used.
            self.alloc_base = if self.max_alloc.is_some() {
                crate::tracking::live_bytes()
            } else {
                None
            };
        }
        self.scope_depth += 1;
        // Errors are built far from the engine (in `EvalValue` methods, in builtins): they
        // learn that allocations are forbidden from this thread-local flag.
        let previous = crate::err::set_alloc_forbidden(!self.allow_alloc);
        let result = operation(self);
        crate::err::set_alloc_forbidden(previous);
        self.scope_depth -= 1;
        result
    }

    /// Checks that `bytes` more can be allocated within the evaluation's memory limit.
    ///
    /// Host builtins that build large values should call this (or
    /// [`try_vec`](Self::try_vec)) with the size they are about to allocate, before
    /// allocating it. With the limit disabled this always succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationLimit`] when the allocation would exceed the limit;
    /// nothing is charged then.
    pub fn charge_alloc(&mut self, bytes: usize) -> Result<()> {
        let Some(limit) = self.max_alloc else {
            return Ok(());
        };
        let used = self.allocated();
        if used.checked_add(bytes).is_none_or(|total| total > limit) {
            return Err(Error::AllocationLimit { requested: bytes, used, limit });
        }
        // In live mode the allocation itself will raise the measured usage once it
        // happens, so there is nothing to record. In cumulative mode the charge *is*
        // the record.
        if self.alloc_base.is_none() {
            self.alloc_used = used + bytes;
        }
        Ok(())
    }

    /// Counts `count` steps of work against the evaluation's step limit.
    ///
    /// Host builtins that loop many times without evaluating formula code should call
    /// this, for example once per element processed. With the limit disabled this always
    /// succeeds (the count is still kept for [`steps`](Self::steps)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::StepLimit`] once the evaluation has taken more steps than allowed.
    pub fn charge_steps(&mut self, count: u64) -> Result<()> {
        self.steps = self.steps.saturating_add(count);
        match self.max_steps {
            Some(limit) if self.steps > limit => Err(Error::StepLimit { limit }),
            _ => Ok(()),
        }
    }

    /// Checks `count` values of type `T` against the memory limit.
    pub fn charge_items<T>(&mut self, count: usize) -> Result<()> {
        // An overflowing size can never fit, so treat it as "everything".
        let bytes = count.checked_mul(size_of::<T>().max(1)).unwrap_or(usize::MAX);
        self.charge_alloc(bytes)
    }

    /// Returns an empty vector with room for `capacity` values, checked against the
    /// memory limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationLimit`] when over the limit, or [`Error::AllocationFailed`]
    /// when the system allocator refuses the reservation (this can happen even with the
    /// limit disabled).
    pub fn try_vec<T>(&mut self, capacity: usize) -> Result<Vec<T>> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(capacity)?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<T>()),
        })?;
        Ok(values)
    }

    /// Returns an empty string with room for `capacity` bytes, checked against the limit.
    pub fn try_string(&mut self, capacity: usize) -> Result<String> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a string when allocations are not allowed")));
        }
        self.charge_alloc(capacity)?;
        let mut text = String::new();
        text.try_reserve_exact(capacity)
            .map_err(|_| Error::AllocationFailed { requested: capacity })?;
        Ok(text)
    }

    /// Returns an empty dictionary with room for `capacity` entries, checked against the limit.
    pub fn try_map(&mut self, capacity: usize) -> Result<IndexMap<EvalKey, EvalValue>> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a map when allocations are not allowed")));
        }
        // IndexMap stores each entry with its hash, hence the extra u64.
        self.charge_items::<(EvalKey, EvalValue, u64)>(capacity)?;
        let mut map = IndexMap::new();
        map.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<(EvalKey, EvalValue, u64)>()),
        })?;
        Ok(map)
    }

    /// Checks one more element pushed into a growing vector, then reserves room for it.
    pub fn grow<T>(&mut self, values: &mut Vec<T>) -> Result<()> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to grow a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(1)?;
        values.try_reserve(1).map_err(|_| Error::AllocationFailed {
            requested: values.len().saturating_add(1).saturating_mul(size_of::<T>()),
        })
    }

    /// Checks the text that converting `value` to a string would produce against the
    /// memory limit, and returns its estimated length.
    ///
    /// Values share their contents, so a small value can stand for an enormous text.
    /// The walk stops as soon as the estimate exceeds what is left under the limit, so it
    /// never does more work than the text it guards against. With the limit disabled
    /// the walk is still bounded, by the largest string Rust can allocate.
    pub fn charge_text(&mut self, value: &EvalValue) -> Result<usize> {
        let remaining = match self.max_alloc {
            Some(limit) => limit.saturating_sub(self.allocated()),
            None => isize::MAX as usize,
        };
        let estimate = text_size_bound(value, remaining.saturating_add(1));
        self.charge_alloc(estimate)?;
        Ok(estimate)
    }

    /// Sets the list of variable names to ignore when capturing the environment for closures.
    pub fn with_capture_ignore(
        self,
        capture_ignore: Arc<[Arc<str>]>,
    ) -> Self {
        Self {
            capture_ignore,
            ..self
        }
    }

    /// Bounds nested function calls and restores the stack after success or an engine error.
    pub(crate) fn with_call_frame(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        self.scoped(|engine| engine.with_call_frame_inner(name, operation))
    }

    /// The body of [`with_call_frame`](Self::with_call_frame), run inside the evaluation scope.
    /// Counts one step, refuses the call past `max_rec`, and pushes `name` on the call stack for
    /// the duration of `operation`.
    fn with_call_frame_inner(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        // Entering a function is a step of its own, so that calls which do no other
        // work (an empty body, a cheap builtin) still count.
        self.charge_steps(1)?;
        if self.call_stack.len() >= self.max_rec {
            // Describing the chain allocates: leave it out when that is forbidden.
            let call_chain = if self.allow_alloc {
                self.call_stack
                    .iter()
                    .chain(std::iter::once(&name))
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" -> ")
            } else {
                String::new()
            };
            return Err(Error::RecursionLimit {
                limit: self.max_rec,
                call_chain,
            });
        }

        self.call_stack.push(name);
        // Do not propagate with `?` here: failed calls must also release their frame.
        let result = operation(self);
        self.call_stack.pop();
        result
    }
    /// Returns a pseudorandom floating-point percentage in the half-open range `0.0..100.0`.
    pub fn random_percent(&mut self) -> f64 {
        self.rng.random_range(0.0..=100.0)
    }
    /// Returns a pseudorandom d20 result in the inclusive range `1..=20`.
    pub fn d20(&mut self) -> i64 {
        self.rng.random_range(1..=20)
    }
    /// Parses `expression` and evaluates it against `env`.
    ///
    /// An optional outer `${...}` wrapper is stripped before parsing.
    ///
    /// # Errors
    ///
    /// Returns contextual tokenizer, parser, lookup, type, arithmetic, or evaluation errors.
    pub fn evaluate(&mut self, expression: &str, env: &Env) -> Result<EvalValue> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to compile a formula when allocations are not allowed")));
        }
        self.scoped(|engine| engine.evaluate_inner(expression, env))
    }

    /// The body of [`evaluate`](Self::evaluate), run inside the evaluation scope.
    ///
    /// Strips an outer `${...}` and the `$` sigils of `$name` variables, then parses the text
    /// and evaluates it with the engine globals as the outermost
    /// scope. Errors are wrapped with the formula's source text for context.
    fn evaluate_inner(&mut self, expression: &str, env: &Env) -> Result<EvalValue> {
        let expression = full_formula(expression).unwrap_or(expression);
        let expression = strip_formula_dollars(expression);
        let tokens = Tokenizer::new(&expression)
            .tokenize()
            .with_context(|| format!("Lexical error in formula '{expression}'"))?;
        let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    
        
        let globals = self.globals.clone();
        let env = env.clone().with_parent(&globals);
        return self
            .evaluate_ast(&ast, &env)
            .with_context(|| format!("Error in formula '{expression}'"));
    }
    /// Resolves one [`EvalValue`] against `env`.
    ///
    /// A string consisting entirely of `${...}` preserves the evaluated type; other strings are formatted as text. Non-string values are cloned unchanged. Formula-looking strings produced by evaluation are not recursively resolved.
    ///
    /// # Errors
    ///
    /// Propagates formatting or formula evaluation errors.
    pub fn resolve(&mut self, value: &EvalValue, env: &Env) -> Result<EvalValue> {
        match value {
            EvalValue::String(text) => {
                if let Some(expression) = fully_wrapped_formula(text) {
                    self.evaluate(expression, env)
                } else {
                    Ok(EvalValue::String(self.format(text.clone(), env)?))
                }
            }
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` once and converts the result to an integer.
    ///
    /// # Errors
    ///
    /// Returns an error when formula evaluation fails or the resolved value is not integer-compatible.
    pub fn resolve_int(&mut self, value: &EvalValue, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` once and converts the result to a floating-point number.
    ///
    /// # Errors
    ///
    /// Returns an error when formula evaluation fails or the resolved value is not numeric.
    pub fn resolve_float(&mut self, value: &EvalValue, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` once and returns its formula-language truthiness.
    ///
    /// # Errors
    ///
    /// Propagates formula evaluation errors.
    pub fn resolve_bool(&mut self, value: &EvalValue, env: &Env) -> Result<bool> {
        let resolved = self.resolve(value, env)?;
        Ok(resolved.truthy())
    }
    /// Expands `${...}` expressions and `$variable` substitutions embedded in display text.
    ///
    /// Each discovered expression is evaluated once; formula-looking text produced by an expression is not recursively expanded during the same call.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed substitutions or formula evaluation failures.
    pub fn format(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        self.scoped(|engine| engine.format_inner(text, env))
    }

    /// The body of [`format`](Self::format), run inside the evaluation scope.
    ///
    /// Scans `text` once, left to right:
    /// - `$$` becomes a literal `$`;
    /// - `${expression}` is evaluated and replaced by the result's [`Display`](std::fmt::Display)
    ///   form, so strings appear in double quotes (use `fmt` or [`EvalValue::display`] for bare
    ///   text);
    /// - `$name` is replaced by the variable's `Display` form, or by the type name when `name` is
    ///   a type; an unknown name is left as written;
    /// - an unterminated `${` and a lone `$` are copied unchanged.
    ///
    /// Returns the original `Arc` when nothing was substituted, so plain text costs no allocation.
    fn format_inner(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        let chars: Vec<char> = text.chars().collect();
        let mut output = String::new();
        let mut index = 0;

        let globals = self.globals.clone();
        let env = &env.clone().with_parent(&globals);

        while index < chars.len() {
            if chars[index] != '$' {
                output.push(chars[index]);
                index += 1;
                continue;
            }

            if chars.get(index + 1) == Some(&'$') {
                output.push('$');
                index += 2;
                continue;
            }

            if chars.get(index + 1) == Some(&'{') {
                let Some(end) = find_formula_end(&chars, index + 2) else {
                    output.push('$');
                    index += 1;
                    continue;
                };
                let expression: String = chars[index + 2..end].iter().collect();
                let value = self.evaluate(&expression, env)?;
                self.charge_text(&value)?;
                let text = value.display_raw();
                output.try_reserve(text.len()).map_err(|_| Error::AllocationFailed {
                    requested: output.len().saturating_add(text.len()),
                })?;
                output.push_str(&text);
                index = end + 1;
                continue;
            }

            let mut end = index + 1;
            while end < chars.len() && is_word(chars[end]) {
                end += 1;
            }
            if end == index + 1 {
                output.push('$');
                index += 1;
                continue;
            }

            let name: String = chars[index + 1..end].iter().collect();
            if name == "_" {
                return Err(Error::InvalidJoker);
            }
            if let Some(value_type) = EvalType::from_name(&name) {
                output.push_str(&value_type.to_string());
            } else if let Some(value) = env.get(&name) {
                output.push_str(&value.display_raw());
            } else {
                output.push('$');
                output.push_str(&name);
            }
            index = end;
        }

        if output == text.as_ref() {
            return Ok(text);
        }
        Ok(Arc::from(output))
    }
    /// Turns `value` into user-facing text: a function is first called with no arguments
    /// (see [`resolve_formula`](Self::resolve_formula)), then the result is rendered with
    /// [`EvalValue::display`], so strings appear without quotes.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn fmt_value(&mut self, value: &EvalValue, env: &Env) -> Result<Arc<str>> {
        Ok(self.resolve_formula(value, env)?.display_raw().into())
    }
    /// Evaluates a stored formula: a function value is called with no arguments and its
    /// result returned; any other value is returned unchanged.
    ///
    /// This is how a host stores a formula as a value (for example `fn -> 2d6 + bonus`) and
    /// evaluates it later. Unlike [`resolve`](Self::resolve), strings are *not* evaluated.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn resolve_formula(&mut self, value: &EvalValue, env: &Env) -> Result<EvalValue> {
        match value {
            EvalValue::Func(_) => {
                let globals = self.globals.clone();
                let env = env.clone().with_parent(&globals);
                value.clone().call(&[], self, &env)
            },
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the
    /// result to an integer with [`EvalValue::to_i64`] (floats are truncated; booleans and
    /// numeric strings are accepted).
    ///
    /// # Errors
    ///
    /// Fails when calling the function fails or the result is not integer-compatible.
    pub fn resolve_formula_int(&mut self, value: &EvalValue, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the result
    /// to a float with [`EvalValue::to_f64`] (integers, booleans and numeric strings are
    /// accepted).
    ///
    /// # Errors
    ///
    /// Fails when calling the function fails or the result is not numeric.
    pub fn resolve_formula_float(&mut self, value: &EvalValue, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and returns the result's
    /// truthiness.
    ///
    /// # Errors
    ///
    /// Propagates errors from calling the function.
    pub fn resolve_formula_bool(&mut self, value: &EvalValue, env: &Env) -> Result<bool> {
        Ok(self.resolve_formula(value, env)?.truthy())
    }

    /// Creates a lexical closure by copying only the free values used by its body.
    ///
    /// Engine globals stay dynamic. Local bindings are captured even when their
    /// values equal a global; capture depends on the binding's origin, never value equality.
    fn close_function(&self, function: &FormulaFunction, env: &Env) -> FormulaClosure {
        let mut captures = IndexMap::new();
        for name in function.free_variables() {
            let Some((value, origin)) = env.get_binding(name.as_ref()) else {
                // An unresolved free name may be supplied dynamically by the call environment.
                continue;
            };
            if self.capture_ignore.contains(&name) {
                // Skip capturing this variable as it is in the ignore list.
                continue;
            }
            match origin {
                BindingOrigin::EngineGlobal => {}
                BindingOrigin::Local => {
                    captures.insert(name, value.clone());
                }
            }
        }
        FormulaClosure {
            definition: function.clone(),
            captures: Arc::new(captures),
        }
    }

    /// Evaluates one parsed expression against the supplied environment.
    fn evaluate_ast(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        // Every node visited is one step. All formula code goes through here, so loops,
        // comprehensions and recursion are all bounded by the step limit.
        self.charge_steps(1)?;
        match expression {
            Expr::Literal(value) => Ok(value.clone()),
            Expr::Variable(jkr) if jkr.as_ref() == "_" => Err(Error::InvalidJoker),
            Expr::Variable(name) if EvalType::from_name(name).is_some() => {
                Ok(EvalValue::Type(EvalType::from_name(name).unwrap()))
            }
            Expr::Variable(name) => env
                .get(name)
                .cloned()
                .ok_or_else(|| {
                    Error::UnknownVariable {
                        name: name.clone(),
                        // Listing the visible names allocates: leave them out when forbidden.
                        available: if crate::err::alloc_forbidden() {
                            String::new()
                        } else {
                            env.visible_names_for_error()
                        },
                    }
                }),
            Expr::Let { bindings, body } => self.eval_let(bindings, body, env),
            Expr::Array(values) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use array when allocations are not allowed")));
                }
                let mut array = self.try_vec(values.len())?;
                for (index, value) in values.iter().enumerate() {
                    array.push(
                        self.evaluate_ast(value, env)
                            .with_context(|| format!("Evaluating list element {index}"))?,
                    );
                }
                Ok(EvalValue::Array(array.into()))
            }
            Expr::Object(entries) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use object when allocations are not allowed")));
                }
                let mut values = self.try_map(entries.len())?;
                for (index, (key, value)) in entries.iter().enumerate() {
                    let key = self
                        .evaluate_ast(key, env)
                        .with_context(|| format!("Evaluating dictionary key {index}"))?;
                    /*
                    let key = match key {
                        EvalValue::String(key) => key,
                        other => bail!(Type,
                            "Dictionary key {index} is {}: a key must be a string",
                            other.diagnostic()
                        ),
                    };
                    */
                    let resolved = self
                        .evaluate_ast(value, env)
                        .with_context(|| format!("Evaluating the value associated with key `{key}`"))?;
                    values.insert(EvalKey(key), resolved);
                }
                Ok(EvalValue::Object(Arc::from(values)))
            }
            Expr::ListComprehension {
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use list comprehension when allocations are not allowed")));
                }
                let bindings = self.comprehension_bindings(comprehension, env)?;
                let mut values = Vec::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env)?.truthy() {
                            continue;
                        }
                    }
                    let value = self.evaluate_ast(value, &local_env)?;
                    self.grow(&mut values)?;
                    values.push(value);
                }
                Ok(EvalValue::Array(Arc::from(values)))
            }
            Expr::ObjectComprehension {
                key,
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use object comprehension when allocations are not allowed")));
                }
                let bindings = self.comprehension_bindings(comprehension, env)?;
                let mut values = IndexMap::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env)?.truthy() {
                            continue;
                        }
                    }
                    /*
                    let resolved_key = match self.evaluate_ast(key, &local_env)? {
                        EvalValue::String(key) => key,
                        other => bail!(Type,
                            "The comprehension produced key {}: a dictionary key must be a string",
                            other.diagnostic()
                        ),
                    };
                    */
                    let resolved_key = EvalKey(self.evaluate_ast(key, &local_env)?);
                    let resolved = self.evaluate_ast(value, &local_env)?;
                    self.charge_items::<(EvalKey, EvalValue, u64)>(1)?;
                    values.try_reserve(1).map_err(|_| Error::AllocationFailed {
                        requested: values.len().saturating_add(1)
                            .saturating_mul(size_of::<(EvalKey, EvalValue, u64)>()),
                    })?;
                    values.insert(resolved_key, resolved);
                }
                Ok(EvalValue::Object(Arc::from(values)))
            }
            Expr::Unary(operator, value) => {
                let value = self.evaluate_ast(value, env)?;
                match operator {
                    UnaryOperator::Positive => match value {
                        EvalValue::Int(_) | EvalValue::Float(_) => Ok(value),
                        other => bail!(Type,
                            "Cannot apply unary operator + to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Negative => match value {
                        EvalValue::Int(value) => Ok(EvalValue::Int(value.checked_neg().ok_or_else(|| Error::Overflow("Overflow in integer negation".into()))?)),
                        EvalValue::Float(value) => Ok(EvalValue::Float(-value)),
                        other => bail!(Type,
                            "Cannot apply unary operator - to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Not => Ok(EvalValue::Bool(!value.truthy())),
                    UnaryOperator::BitwiseNot => match value {
                        EvalValue::Int(value) => Ok(EvalValue::Int(!value)),
                        EvalValue::Bool(value) => Ok(EvalValue::Int(!(value as i64))),
                        other => bail!(Type,
                            "Cannot apply unary operator ~ to {}: an integer is required",
                            other.diagnostic()
                        ),
                    },
                }
            }
            Expr::Binary(left, BinaryOperator::And, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy() {
                    self.evaluate_ast(right, env)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, BinaryOperator::Or, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy() {
                    Ok(left)
                } else {
                    self.evaluate_ast(right, env)
                }
            }
            Expr::Binary(left, BinaryOperator::Coalesce, right) => {
                let left = self.evaluate_ast(left, env)?;
                if matches!(left, EvalValue::Null) {
                    self.evaluate_ast(right, env)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, operator, right) => {
                let left = self.evaluate_ast(left, env)?;
                let right = self.evaluate_ast(right, env)?;
                self.charge_binary(operator, &left, &right)?;
                evaluate_binary(operator, left, right, self)
            }
            Expr::CompareChain(first, comparisons) => {
                let mut left = self.evaluate_ast(first, env)?;
                for (operator, right_expression) in comparisons.iter() {
                    let right = self.evaluate_ast(right_expression, env)?;
                    let result = evaluate_binary(operator, left.clone(), right.clone(), self)?;
                    if !result.truthy() {
                        return Ok(EvalValue::Bool(false));
                    }
                    left = right;
                }
                Ok(EvalValue::Bool(true))
            }
            Expr::Ternary {
                then_expression,
                condition,
                else_expression,
            } => {
                if self.evaluate_ast(condition, env)?.truthy() {
                    self.evaluate_ast(then_expression, env)
                } else {
                    self.evaluate_ast(else_expression, env)
                }
            }
            Expr::Function(_) if !self.allow_alloc => Err(Error::ForbiddenAllocation(Some(
                "Attempted to create a function when allocations are not allowed",
            ))),
            Expr::Function(function) => {
                Ok(EvalValue::Func(Arc::new(Function::User(
                    self.close_function(function, env),
                ))))
            }
            Expr::Call(callee, arguments) => {
                // A method call also passes its receiver: keep room for it.
                if !self.allow_alloc && arguments.len() >= INLINE_ARGUMENTS {
                    return Err(Error::ForbiddenAllocation(Some(
                        "Attempted to call a function with too many arguments to fit inline when allocations are not allowed",
                    )));
                }
                let mut evaluated = Arguments::new();
                for (index, argument) in arguments.iter().enumerate() {
                    evaluated.push(self.evaluate_ast(argument, env).with_context(|| {
                        format!(
                            "Evaluating argument {} of call `{}`",
                            index + 1,
                            diagnostic_expression(callee)
                        )
                    })?);
                }
                let arguments = evaluated;

                // Postfix member calls distinguish stored function values from registered
                // methods. Only the latter receive the object as their leading argument.
                if let Expr::Get(object, member) = callee.as_ref() {
                    let object = self
                        .evaluate_ast(object, env)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    let idx = match member {
                        Index::Int(i) => EvalValue::Int(*i),
                        Index::String(s) => EvalValue::String(s.clone()),
                    };
                    return self.call_member(
                        object,
                        idx,
                        &arguments,
                        env,
                    )
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }
                if let Expr::Index(object, member) = callee.as_ref() {
                    let object = self
                        .evaluate_ast(object, env)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    let member = self
                        .evaluate_ast(member, env)
                        .with_context(|| {
                            format!(
                                "Resolving the member of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    return self
                        .call_member(object, member, &arguments, env)
                        .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }

                self.evaluate_ast(callee, env)
                    .with_context(|| {
                        format!(
                            "Resolving function `{}`",
                            diagnostic_expression(callee)
                        )
                    })?
                    .call(&arguments, self, env)
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)))
            }
            Expr::Get(object, property) => {
                let resolved_object = self.evaluate_ast(object, env)?;
                let idx = match property {
                    Index::Int(i) => EvalValue::Int(*i),
                    Index::String(s) => EvalValue::String(s.clone()),
                };
                resolved_object
                    .get_member(&idx)
                    .with_context(|| {
                        format!(
                            "Accessing property `{property}` of {}",
                            resolved_object.diagnostic()
                        )
                    })
            }
            Expr::Index(object, index) => {
                let resolved_object = self.evaluate_ast(object, env)?;
                let resolved_index = self.evaluate_ast(index, env)?;
                resolved_object
                    .get_member(&resolved_index)
                    .with_context(|| {
                        format!(
                            "Indexing {} with {}",
                            resolved_object.diagnostic(),
                            resolved_index.diagnostic()
                        )
                    })
            }
            Expr::Slice { object, start, end, step } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to slice when allocations are not allowed")));
                }
                let object = self.evaluate_ast(object, env)?;
                let mut bound = |expr: &Option<Arc<Expr>>| -> Result<Option<i64>> {
                    match expr {
                        None => Ok(None),
                        Some(expr) => match self.evaluate_ast(expr, env)? {
                            EvalValue::Null => Ok(None),
                            EvalValue::Int(value) => Ok(Some(value)),
                            other => bail!(Type, "A slice bound or step must be an integer or null, got {}", other.diagnostic()),
                        },
                    }
                };
                let start = bound(start)?;
                let end = bound(end)?;
                let step = bound(step)?.unwrap_or(1);
                slice_value(&object, start, end, step)
            }
            Expr::Joker => Err(Error::InvalidJoker)
        }
    }

    /// Evaluates an expression in the given environment, using the engine's globals as the parent environment.
    pub fn evalexpr(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        let globals = self.globals.clone();
        self.scoped(|engine| engine.evaluate_ast(expression, &env.clone().with_parent(&globals)))
    }
    /// Evaluates an expression in the given environment without allowing any allocations.
    pub fn evalexpr_noalloc(&mut self, expression: &Expr, env: &Env) -> Result<EvalValue> {
        let old = self.allow_alloc;
        self.allow_alloc = false;
        let result = self.evalexpr(expression, env);
        self.allow_alloc = old;
        result
    }

    /// Calls a stored member or registered method with the correct receiver semantics.
    fn call_member(
        &mut self,
        object: EvalValue,
        member: EvalValue,
        arguments: &[EvalValue],
        env: &Env,
    ) -> Result<EvalValue> {
        if let Some(function) = object.direct_member(&member)? {
            return function.call(arguments, self, env);
        }

        let function = object.get_member(&member)?;
        if !self.allow_alloc && arguments.len() + 1 > INLINE_ARGUMENTS {
            return Err(Error::ForbiddenAllocation(Some(
                "Attempted to call a method with too many arguments to fit inline when allocations are not allowed",
            )));
        }
        let mut method_arguments = Arguments::new();
        method_arguments.push(object);
        method_arguments.extend(arguments.iter().cloned());
        function.call(&method_arguments, self, env)
    }
    
    /// Evaluates one user-defined function in its captured lexical environment.
    ///
    /// Parameters and `args` have highest priority, followed by captured lexical values,
    /// engine globals, and unresolved caller bindings. The caller in [`EvalValue::call`]
    /// enforces the shared function-call depth limit.
    pub(crate) fn call_user_function(
        &mut self,
        closure: &FormulaClosure,
        arguments: &[EvalValue],
        env: &Env,
        name: &CallName,
    ) -> Result<EvalValue> {
        let function = &closure.definition;
        let parameters = function.parameters.as_deref().unwrap_or(&[]);
        if function.parameters.is_some() && arguments.len() < parameters.len() {
            return Err(Error::Arity {
                function: if self.allow_alloc { name.to_string() } else { String::new() },
                expected: ArgumentCount::AtLeast(parameters.len()),
                actual: arguments.len(),
            });
        }

        // The captures were validated when the closure was created.
        let captured_env = Env::from_arc_unchecked(closure.captures.clone());
        // Globals are placed before the remaining caller environment. A local value that
        // shadowed one of them at closure creation was captured and therefore still wins.
        let globals = self.globals.clone();
        let mut local_env = Env::new()
            .with_parent(&captured_env)
            .with_parent(&globals)
            .with_parent(env);
        if function.uses_args {
            if !self.allow_alloc {
                return Err(Error::ForbiddenAllocation(Some(
                    "Attempted to call a function that reads `args` when allocations are not allowed",
                )));
            }
            // can discard the result as we know "args" is a valid identifier.
            let _ = local_env.insert("args", EvalValue::Array(arguments.to_vec().into()));
        }
        // Each parameter binds in a frame of its own on top of `local_env`, so that calling a
        // function does not allocate.
        self.bind_parameters(parameters, arguments, &local_env, name, &mut |engine, env| {
            engine.evaluate_ast(&function.body, env).with_context(|| {
                format!(
                    "In {name}, body `{}`",
                    diagnostic_expression(&function.body)
                )
            })
        })
    }

    /// Binds `patterns` to the leading `values`, one stack frame per name, then runs `body`
    /// in the resulting environment.
    fn bind_parameters(
        &mut self,
        patterns: &[BindingPattern],
        values: &[EvalValue],
        env: &Env,
        name: &CallName,
        body: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        let Some((pattern, rest)) = patterns.split_first() else {
            return body(self, env);
        };
        let mut in_body = false;
        let result = self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
            in_body = true;
            engine.bind_parameters(rest, &values[1..], env, name, body)
        });
        if in_body {
            result
        } else {
            result.with_context(|| format!("Parameter {pattern} of {name}"))
        }
    }

    /// Evaluates `let bindings for body`. Each name binds in a frame of its own, held on the
    /// Rust stack, so that `let` does not allocate.
    fn eval_let(&mut self, bindings: &[(BindingPattern, Expr)], body: &Expr, env: &Env) -> Result<EvalValue> {
        let Some(((pattern, value), rest)) = bindings.split_first() else {
            return self.evaluate_ast(body, env).context("Evaluating the let body");
        };
        let value = self
            .evaluate_ast(value, env)
            .with_context(|| format!("Evaluating binding `let {pattern}`"))?;
        let mut in_body = false;
        let result = self.bind_then(pattern, value, env, &mut |engine, env| {
            in_body = true;
            engine.eval_let(rest, body, env)
        });
        if in_body {
            result
        } else {
            result.with_context(|| format!("Destructuring `let {pattern}`"))
        }
    }

    /// Binds `value` to `pattern` on top of `env`, then runs `then` in the extended
    /// environment. Names bind in stack frames ([`Env::frame`]): only a `*rest` capture, which
    /// builds a new list, allocates.
    ///
    /// Same rules and errors as [`BindingPattern::bind`].
    fn bind_then(
        &mut self,
        pattern: &BindingPattern,
        value: EvalValue,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        match pattern {
            BindingPattern::Name(name) if name != "_" => {
                let frame = Env::frame(env, name, value);
                then(self, &frame)
            }
            BindingPattern::Joker | BindingPattern::Name(_) => then(self, env),
            BindingPattern::List(patterns) => {
                let extra = pattern.list_extra(patterns, &value)?;
                let EvalValue::Array(values) = &value else {
                    unreachable!("list_extra accepts only lists")
                };
                self.bind_list_then(patterns, values, extra, env, then)
            }
            BindingPattern::Rest { .. } => {
                bail!(InvalidArgument, "A rest capture must belong to a list pattern");
            }
            BindingPattern::RestJoker => {
                bail!(InvalidArgument, "A rest joker must belong to a list pattern");
            }
        }
    }

    /// Binds the elements of a list to `patterns`, where a rest capture takes `extra`
    /// elements, then runs `then`.
    fn bind_list_then(
        &mut self,
        patterns: &[BindingPattern],
        values: &[EvalValue],
        extra: usize,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<EvalValue>,
    ) -> Result<EvalValue> {
        let Some((pattern, rest)) = patterns.split_first() else {
            return then(self, env);
        };
        match pattern {
            BindingPattern::RestJoker => self.bind_list_then(rest, &values[extra..], extra, env, then),
            BindingPattern::Rest { rest: name } if name == "_" => {
                self.bind_list_then(rest, &values[extra..], extra, env, then)
            }
            BindingPattern::Rest { rest: name } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some(
                        "Attempted to capture `*rest` when allocations are not allowed",
                    )));
                }
                let frame = Env::frame(env, name, EvalValue::Array(values[..extra].into()));
                self.bind_list_then(rest, &values[extra..], extra, &frame, then)
            }
            _ => self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
                engine.bind_list_then(rest, &values[1..], extra, env, then)
            }),
        }
    }

    /// Charges the result of `+` and `*` on strings, lists and dictionaries before it is built.
    fn charge_binary(&mut self, operator: &BinaryOperator, left: &EvalValue, right: &EvalValue) -> Result<()> {
        match (operator, left, right) {
            (BinaryOperator::Add, EvalValue::String(a), EvalValue::String(b)) => {
                self.charge_alloc(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, EvalValue::Array(a), EvalValue::Array(b)) => {
                self.charge_items::<EvalValue>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, EvalValue::Object(a), EvalValue::Object(b)) => {
                self.charge_items::<(EvalKey, EvalValue, u64)>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Multiply, EvalValue::String(text), EvalValue::Int(count))
            | (BinaryOperator::Multiply, EvalValue::Int(count), EvalValue::String(text)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_alloc(text.len().saturating_mul(count))
            },
            (BinaryOperator::Multiply, EvalValue::Array(a), EvalValue::Int(count))
            | (BinaryOperator::Multiply, EvalValue::Int(count), EvalValue::Array(a)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_items::<EvalValue>(a.len().saturating_mul(count))
            },
            _ => Ok(()),
        }
    }

    /// Expands one comprehension source into local environments with bound loop variables.
    fn comprehension_bindings<'a>(
        &mut self,
        comprehension: &Comprehension,
        env: &Env<'a>,
    ) -> Result<Vec<Env<'a>>> {
        let iterable = self.evaluate_ast(&comprehension.iterable, env)?;
        let rows = comprehension_rows(iterable, comprehension.targets.len())?;
        let pattern = if comprehension.targets.len() == 1 {
            comprehension.targets[0].clone()
        } else {
            BindingPattern::List(comprehension.targets.to_vec())
        };
        rows.into_iter()
            .map(|row| {
                let mut local_env = env.clone();
                let value = if comprehension.targets.len() == 1 {
                    row[0].clone()
                } else {
                    EvalValue::Array(row.clone())
                };
                pattern.bind(value, &mut local_env)
                    .with_context(|| format!("Destructuring comprehension with {pattern}"))?;
                Ok(local_env)
            })
            .collect()
    }

    /// Finds a builtin function by name in the global environment.
    /// Returns an error if the builtin is missing or not defined.
    pub(crate) fn find_builtin(&self, name: &str) -> Result<Arc<dyn Fn(&[EvalValue], &mut FormulaEngine, &Env) -> Result<EvalValue>>> {
        for (_, builtin) in self.globals.iter() {
            match builtin {
                EvalValue::Func(f) => {
                    match f.as_ref() {
                        Function::Builtin(builtin_name, code) if builtin_name.as_ref() == name => {
                            return Ok(code.clone());
                        },
                        Function::Deferred(builtin_name) if builtin_name.as_ref() == name => {
                            return Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin exists but is not defined".into() });
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
        }
        Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin does not exist".into() })
    }
}
