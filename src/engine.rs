use std::{borrow::Cow, collections::HashMap};
use indexmap::IndexMap;
use rand::{SeedableRng, RngExt};
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;
use std::sync::Arc;

use crate::{BuiltinFn, builtins::GLOBAL_ENV, env::{BindingOrigin, BindingPattern, Env, format_patterns}, err::{ArgumentCount, Error, Result, ResultContext, bail}, expr::{Comprehension, Expr, Index}, func::{Closure, Function, UserFunction}, obj::{ObjInner, RegisteredObjType, TypeObj, UnresolvedObj}, parser::{BinaryOperator, Parser, Tokenizer, UnaryOperator}, utils::{FmtPiece, comprehension_rows, evaluate_binary, fmt_pieces, full_formula, fully_wrapped_formula, slice_value, strip_formula_dollars, text_size_bound}, values::{Key, Type, Value, diagnostic_expression}};

/// Number of arguments a call holds on the stack, receiver included. A call with more
/// arguments allocates, so it fails when allocations are forbidden.
pub const INLINE_ARGUMENTS: usize = 8;

/// The evaluated arguments of one call. Held on the Rust stack up to [`INLINE_ARGUMENTS`].
type Arguments = SmallVec<[Value; INLINE_ARGUMENTS]>;

/// One entry of the engine's call stack. Cheap to create: a user function's name, such as
/// `fn(a, b)`, is only formatted when an error displays it.
#[derive(Clone, Debug)]
pub(crate) enum CallName {
    /// A builtin or registered function.
    Named { name: Arc<str>, ty: Option<Type> },
    /// A user-defined function, named after its parameters.
    User(Option<Arc<[BindingPattern]>>),
}

impl std::fmt::Display for CallName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named { name, ty } => {
                if let Some(ty) = ty {
                    write!(f, "{}::{}", name, ty)
                } else {
                    write!(f, "{}", name)
                }
            },
            Self::User(parameters) => write!(
                f,
                "fn({})",
                parameters.as_deref().map(format_patterns).unwrap_or_default()
            ),
        }
    }
}


/// Parses, evaluates and formats formulas.
///
/// The engine owns the random number generator, the global environment, the call-depth,
/// memory and step limits, and the call stack. Every method that evaluates takes `&mut self`.
pub struct Engine {
    /// Source of every random number (`dice`, `random`, `shuffle`, ...). Seeded by
    /// [`Engine::new`], so a fixed seed replays the same rolls.
    pub(crate) rng: ChaCha8Rng,
    /// Engine globals: the built-ins, or the environment given to [`Engine::with_globals`].
    /// Every evaluation uses them as the outermost scope.
    globals: Env<'static>,
    /// Names of the functions currently being called, innermost last. Used to enforce
    /// `max_rec` and to show the call chain in recursion errors.
    call_stack: Vec<CallName>,
    /// Maximum depth of nested function calls. See [`Engine::with_max_rec`].
    max_rec: usize,
    /// Names that closures leave uncaptured. See [`Engine::with_capture_ignore`].
    capture_ignore: Arc<[Arc<str>]>,
    /// Memory limit of one top-level evaluation, in bytes; `None` disables it.
    /// See [`Engine::with_max_alloc`].
    max_alloc: Option<usize>,
    /// Cumulative accounting: bytes charged since the outermost evaluation started.
    /// Ignored while a [`TrackingAllocator`](crate::TrackingAllocator) measures live memory.
    alloc_used: usize,
    /// Live accounting: the thread's live-byte count when the outermost evaluation
    /// started, or `None` without the tracking allocator.
    alloc_base: Option<isize>,
    /// Step limit of one top-level evaluation; `None` disables it.
    /// See [`Engine::with_max_steps`].
    max_steps: Option<u64>,
    /// Steps taken since the outermost evaluation started.
    steps: u64,
    /// Nesting of evaluations and calls. Both budgets reset when it rises from zero, so a
    /// function called from inside an evaluation shares the caller's budgets.
    scope_depth: usize,
    /// Whether evaluation may allocate. See [`Engine::with_allow_alloc`].
    pub(crate) allow_alloc: bool,
    /// Registry of object types by name.
    /// Hold the (unique) name of the type as well as its constructor and resolver functions, and method registries.
    obj_registry: HashMap<Arc<str>, RegisteredObjType>,
}

impl Engine {
    /// Default memory limit of one top-level evaluation: 128 MiB.
    pub const DEFAULT_MAX_ALLOC: usize = 128 * 1024 * 1024;

    /// Default step limit of one top-level evaluation: ten million steps, a fraction of a
    /// second of work on a desktop machine.
    pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;

    /// Default maximum call depth, shared by built-in and user-defined functions.
    pub const DEFAULT_MAX_REC: usize = 32;

    /// Creates an engine with the default built-ins ([`GLOBAL_ENV`](crate::GLOBAL_ENV)), a
    /// call-depth limit of [`DEFAULT_MAX_REC`](Self::DEFAULT_MAX_REC), and the memory and step
    /// limits disabled.
    ///
    /// `seed` makes random results reproducible; `None` seeds from the operating system.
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
            obj_registry: HashMap::new(),
        }
    }

    /// Replaces the engine globals with a snapshot of every binding visible from `globals`,
    /// parents included.
    ///
    /// Closures look globals up when they run, and leave them uncaptured. To keep the built-ins, give `globals` the parent
    /// [`GLOBAL_ENV`](crate::GLOBAL_ENV):
    ///
    /// ```
    /// # use formulas::{Engine, Env, Value, GLOBAL_ENV};
    /// let mut env = Env::new();
    /// env.insert("gravity", Value::Float(9.81))?;
    /// let engine = Engine::new(None).with_globals(env.with_parent(&GLOBAL_ENV));
    /// # Ok::<(), formulas::Error>(())
    /// ```
    pub fn with_globals(
        self,
        globals: Env<'static>,
    ) -> Self {
        Self {
            globals: globals.into_engine_globals(),
            ..self
        }
    }
    /// Sets the maximum depth of nested function calls, shared by built-in and user-defined
    /// functions. Past it, a call fails with [`Error::RecursionLimit`]. The default is
    /// [`DEFAULT_MAX_REC`](Self::DEFAULT_MAX_REC).
    pub fn with_max_rec(mut self, max_rec: usize) -> Self {
        self.max_rec = max_rec;
        self.call_stack.reserve(self.max_rec.saturating_sub(self.call_stack.capacity()));
        self
    }
    /// Returns the maximum depth of nested function calls.
    pub fn get_max_rec(&self) -> usize {
        self.max_rec
    }
    /// Sets whether evaluation may allocate. The default is `true`.
    ///
    /// With `false`, [`evaluate`](Self::evaluate) fails, since parsing allocates, and
    /// [`evalexpr`](Self::evalexpr) fails with [`Error::ForbiddenAllocation`] at the first
    /// operation that needs the heap. See also [`evalexpr_noalloc`](Self::evalexpr_noalloc).
    pub fn with_allow_alloc(mut self, allow_alloc: bool) -> Self {
        self.allow_alloc = allow_alloc;
        self
    }

    /// Registers a new object type with the engine.
    /// Returns `Ok(self)` if the type was successfully registered, or `Err(self)` if the type was already registered.
    pub fn register<T: TypeObj>(mut self) -> std::result::Result<Self, Self> {
        if self.obj_registry.contains_key(T::NAME) {
            Err(self)
        } else {
            let entry = RegisteredObjType::new::<T>();
            self.obj_registry.insert(entry.name.clone(), entry);
            Ok(self)
        }
    }

    /// Returns the engine's random number generator, for host built-ins that draw from the
    /// same seeded stream.
    pub fn rand(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    /// Sets the memory limit, in bytes, of one top-level evaluation, or disables it with
    /// `None`. The limit starts disabled; [`DEFAULT_MAX_ALLOC`](Self::DEFAULT_MAX_ALLOC)
    /// (128 MiB) suits formulas written by users.
    ///
    /// ```
    /// # use formulas::Engine;
    /// let limited = Engine::new(None).with_max_alloc(16 * 1024 * 1024);
    /// let unlimited = Engine::new(None).with_max_alloc(None);
    /// ```
    ///
    /// Every operation whose result can outgrow its inputs (literals, comprehensions, `range`,
    /// `genlist`, concatenation, repetition, conversion to text, ...) computes the size of what
    /// it is about to build and checks it against the limit *before* allocating. Past the
    /// limit, it fails with [`Error::AllocationLimit`].
    ///
    /// How memory is counted depends on the host:
    ///
    /// - With [`TrackingAllocator`](crate::TrackingAllocator) as the global allocator, the
    ///   limit applies to **live** memory: what the evaluation's thread holds now, minus what
    ///   it held when the evaluation started. Freed memory is refunded.
    /// - Otherwise the limit is **cumulative**: every checked size adds up, and frees are
    ///   ignored. This also roughly bounds the total work of an evaluation.
    ///
    /// Collections are always reserved with `try_reserve`, so with or without the limit, a
    /// request the system refuses fails with [`Error::AllocationFailed`]. The limit is still
    /// needed on systems that overcommit memory and accept requests they cannot honour.
    ///
    /// The budget resets at the start of each outermost [`evaluate`](Self::evaluate),
    /// [`evalexpr`](Self::evalexpr), [`format`](Self::format) or function call.
    pub fn with_max_alloc(mut self, max_alloc: impl Into<Option<usize>>) -> Self {
        self.max_alloc = max_alloc.into();
        self
    }
    /// Returns the memory limit, in bytes, of one top-level evaluation, or `None` when
    /// disabled.
    pub fn get_max_alloc(&self) -> Option<usize> {
        self.max_alloc
    }
    /// Returns the memory used by the current or last top-level evaluation, in bytes,
    /// measured like the limit: live bytes with the tracking allocator, charged bytes
    /// otherwise.
    pub fn allocated(&self) -> usize {
        match (self.alloc_base, crate::tracking::live_bytes()) {
            // Freeing memory that existed before the evaluation can push the live count
            // below the starting point; that is not negative usage, just zero.
            (Some(base), Some(now)) => now.saturating_sub(base).max(0) as usize,
            _ => self.alloc_used,
        }
    }

    /// Sets the step limit of one top-level evaluation, or disables it with `None`. The
    /// limit starts disabled; [`DEFAULT_MAX_STEPS`](Self::DEFAULT_MAX_STEPS) suits formulas
    /// written by users.
    ///
    /// ```
    /// # use formulas::Engine;
    /// let limited = Engine::new(None).with_max_steps(1_000_000);
    /// let unlimited = Engine::new(None).with_max_steps(None);
    /// ```
    ///
    /// The step limit bounds time, as the memory limit bounds space: it stops recursion that
    /// branches at every level, or a fold that keeps replacing one value with another. Each
    /// expression node evaluated costs one step, each function entered costs one, and a
    /// built-in that loops (such as rolling dice) costs one per iteration. Past the limit,
    /// evaluation fails with [`Error::StepLimit`].
    ///
    /// The count resets at the start of each outermost evaluation.
    ///
    /// Known gap: a built-in that walks an existing value, such as comparing two deeply nested
    /// values that share their contents, costs one step in total. Such values are bounded by
    /// the memory limit only when something copies them.
    pub fn with_max_steps(mut self, max_steps: impl Into<Option<u64>>) -> Self {
        self.max_steps = max_steps.into();
        self
    }
    /// Returns the step limit of one top-level evaluation, or `None` when disabled.
    pub fn get_max_steps(&self) -> Option<u64> {
        self.max_steps
    }
    /// Returns the steps taken by the current or last top-level evaluation.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Runs `operation` as part of the current evaluation, or as a new top-level evaluation
    /// with fresh budgets when none is running.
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

    /// Checks that `bytes` more fit within the evaluation's memory limit, and charges them.
    ///
    /// Host built-ins that build large values call this, or [`try_vec`](Self::try_vec), with
    /// the size they are about to allocate, before allocating it. With the limit disabled it
    /// always succeeds.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationLimit`] when the allocation would exceed the limit; nothing is
    /// charged then.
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

    /// Counts `count` steps against the evaluation's step limit.
    ///
    /// Host built-ins that loop many times without evaluating formula code call this, for
    /// example once per element processed. With the limit disabled it always succeeds, and
    /// still counts for [`steps`](Self::steps).
    ///
    /// # Errors
    ///
    /// [`Error::StepLimit`] once the evaluation has taken more steps than allowed.
    pub fn charge_steps(&mut self, count: u64) -> Result<()> {
        self.steps = self.steps.saturating_add(count);
        match self.max_steps {
            Some(limit) if self.steps > limit => Err(Error::StepLimit { limit }),
            _ => Ok(()),
        }
    }

    /// Charges `count` values of type `T` against the memory limit, like
    /// [`charge_alloc`](Self::charge_alloc).
    pub fn charge_items<T>(&mut self, count: usize) -> Result<()> {
        // An overflowing size can never fit, so treat it as "everything".
        let bytes = count.saturating_mul(size_of::<T>().max(1));
        self.charge_alloc(bytes)
    }

    /// Returns an empty vector with room for `capacity` values, charged against the memory
    /// limit.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationLimit`] past the limit, or [`Error::AllocationFailed`] when the system
    /// allocator refuses the reservation, which can happen with the limit disabled too.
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

    /// Returns an empty string with room for `capacity` bytes, charged against the memory
    /// limit. Fails like [`try_vec`](Self::try_vec).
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

    /// Returns an empty dictionary with room for `capacity` entries, charged against the
    /// memory limit. Fails like [`try_vec`](Self::try_vec).
    pub fn try_map(&mut self, capacity: usize) -> Result<IndexMap<Key, Value>> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to allocate a map when allocations are not allowed")));
        }
        // IndexMap stores each entry with its hash, hence the extra u64.
        self.charge_items::<(Key, Value, u64)>(capacity)?;
        let mut map = IndexMap::new();
        map.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<(Key, Value, u64)>()),
        })?;
        Ok(map)
    }

    /// Charges one more element of a growing vector against the memory limit, then reserves
    /// room for it. Fails like [`try_vec`](Self::try_vec).
    pub fn grow<T>(&mut self, values: &mut Vec<T>) -> Result<()> {
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to grow a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(1)?;
        values.try_reserve(1).map_err(|_| Error::AllocationFailed {
            requested: values.len().saturating_add(1).saturating_mul(size_of::<T>()),
        })
    }

    /// Charges the text that converting `value` to a string would produce against the
    /// memory limit, and returns its estimated length.
    ///
    /// Values share their contents, so a small value can stand for an enormous text. The walk
    /// stops as soon as the estimate exceeds what is left under the limit, so its work is
    /// bounded by the text it guards against. With the limit disabled, the walk is bounded by
    /// the largest string Rust can allocate.
    pub fn charge_text(&mut self, value: &Value) -> Result<usize> {
        let remaining = match self.max_alloc {
            Some(limit) => limit.saturating_sub(self.allocated()),
            None => isize::MAX as usize,
        };
        let estimate = text_size_bound(value, remaining.saturating_add(1));
        self.charge_alloc(estimate)?;
        Ok(estimate)
    }

    /// Sets names that closures leave uncaptured: a closure looks them up when it runs, as it
    /// does globals.
    pub fn with_capture_ignore(
        self,
        capture_ignore: Arc<[Arc<str>]>,
    ) -> Self {
        Self {
            capture_ignore,
            ..self
        }
    }

    /// Runs `operation` as one function call: checks the call-depth limit, and restores the
    /// call stack whether `operation` succeeds or fails.
    pub(crate) fn with_call_frame(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<Value>,
    ) -> Result<Value> {
        self.scoped(|engine| engine.with_call_frame_inner(name, operation))
    }

    /// The body of [`with_call_frame`](Self::with_call_frame), run inside the evaluation scope.
    /// Counts one step, refuses the call past `max_rec`, and pushes `name` on the call stack for
    /// the duration of `operation`.
    fn with_call_frame_inner(
        &mut self,
        name: CallName,
        operation: impl FnOnce(&mut Self) -> Result<Value>,
    ) -> Result<Value> {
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
    /// Returns a pseudorandom percentage in `0.0..100.0`.
    pub fn random_percent(&mut self) -> f64 {
        self.rng.random_range(0.0..=100.0)
    }
    /// Returns a pseudorandom d20 roll in `1..=20`.
    pub fn d20(&mut self) -> i64 {
        self.rng.random_range(1..=20)
    }
    /// Parses `expression` and evaluates it against `env`, with the engine globals as the
    /// outermost scope.
    ///
    /// The source may be wrapped in `${...}`, and variables may be written `$name`. Each call
    /// parses the source again; to evaluate the same formula many times, parse it once with
    /// [`compile_expr`](crate::compile_expr) and use [`evalexpr`](Self::evalexpr).
    ///
    /// # Errors
    ///
    /// Any lexical, syntax or evaluation error, wrapped in context naming the formula.
    /// [`Error::ForbiddenAllocation`] when the engine forbids allocations, since parsing
    /// allocates.
    pub fn evaluate(&mut self, expression: &str, env: &Env) -> Result<Value> {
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
    fn evaluate_inner(&mut self, expression: &str, env: &Env) -> Result<Value> {
        let expression = full_formula(expression).unwrap_or(expression);
        let expression = strip_formula_dollars(expression);
        let tokens = Tokenizer::new(&expression)
            .tokenize()
            .with_context(|| format!("Lexical error in formula '{expression}'"))?;
        let ast = Parser::new(tokens).parse().with_context(|| format!("Syntax error in formula '{expression}'"))?;
    
        
        let globals = self.globals.clone();
        let env = env.clone().with_parent(&globals);
        self
            .evaluate_ast(&ast, &env)
            .with_context(|| format!("Error in formula '{expression}'"))
    }
    /// Resolves a host value that may hold a formula.
    ///
    /// - A string that is entirely one `${...}` formula evaluates to the formula's value, of
    ///   any type.
    /// - Any other string is formatted with [`format`](Self::format), and the result is a
    ///   string.
    /// - Other values are returned as they are.
    ///
    /// Resolution happens once: text that a formula produces is returned as is.
    ///
    /// # Errors
    ///
    /// Propagates formatting and evaluation errors.
    pub fn resolve(&mut self, value: &Value, env: &Env) -> Result<Value> {
        match value {
            Value::String(text) => {
                if let Some(expression) = fully_wrapped_formula(text) {
                    self.evaluate(expression, env)
                } else {
                    Ok(Value::String(self.format(text.clone(), env)?))
                }
            }
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` with [`resolve`](Self::resolve) and converts the result with
    /// [`Value::to_i64`].
    ///
    /// # Errors
    ///
    /// Fails when evaluation fails or the result has no integer reading.
    pub fn resolve_int(&mut self, value: &Value, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve`](Self::resolve) and converts the result with
    /// [`Value::to_f64`].
    ///
    /// # Errors
    ///
    /// Fails when evaluation fails or the result is not numeric.
    pub fn resolve_float(&mut self, value: &Value, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve(value, env)
            .context("Cannot resolve the value expected to be a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("Resolution produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve`](Self::resolve) and returns the result's truthiness.
    ///
    /// # Errors
    ///
    /// Propagates evaluation errors.
    pub fn resolve_bool(&mut self, value: &Value, env: &Env) -> Result<bool> {
        let resolved = self.resolve(value, env)?;
        resolved.truthy()
    }
    /// Expands the substitutions in `text`:
    ///
    /// - `${expression}` becomes its value as text ([`Value::display_raw`]): a string appears
    ///   bare, and strings inside lists and dictionaries keep their quotes;
    /// - `$name` becomes the variable's value, written the same way, or the type name when
    ///   `name` is a type; an unknown name stays as written;
    /// - `$$` becomes `$`;
    /// - an unterminated `${` and a lone `$` stay as written.
    ///
    /// Each expression is evaluated once, and text it produces is inserted as is. Text without
    /// substitutions is returned as the same `Arc`, without allocating.
    ///
    /// # Errors
    ///
    /// Fails when an expression is malformed or its evaluation fails.
    pub fn format(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        self.scoped(|engine| engine.format_inner(text, env))
    }

    /// The body of [`format`](Self::format), run inside the evaluation scope.
    ///
    /// Walks the pieces of [`fmt_pieces`]. The output string is allocated at the first
    /// substitution, holding the text before it; text without substitutions is returned as
    /// is.
    fn format_inner(&mut self, text: Arc<str>, env: &Env) -> Result<Arc<str>> {
        let globals = self.globals.clone();
        let env = &env.clone().with_parent(&globals);
        let mut output: Option<String> = None;
        let mut position = 0;

        for piece in fmt_pieces(&text) {
            let start = position;
            let replacement: Option<Cow<'_, str>> = match piece {
                FmtPiece::Text(literal) => {
                    position += literal.len();
                    None
                }
                FmtPiece::Unclosed => {
                    position += 1;
                    None
                }
                FmtPiece::Dollar => {
                    position += 2;
                    Some(Cow::Borrowed("$"))
                }
                FmtPiece::Formula(expression) => {
                    position += expression.len() + 3;
                    let value = self.evaluate(expression, env)?;
                    self.charge_text(&value)?;
                    Some(Cow::Owned(value.display_raw()))
                }
                FmtPiece::Name(name) => {
                    position += name.len() + 1;
                    if name == "_" {
                        return Err(Error::InvalidJoker);
                    }
                    if let Some(value_type) = Type::from_name(name) {
                        Some(Cow::Owned(value_type.to_string()))
                    } else {
                        env.get(name).map(|value| Cow::Owned(value.display_raw()))
                    }
                }
            };
            match (replacement, output.as_mut()) {
                // Verbatim text before the first substitution stays in `text`.
                (None, None) => {}
                (None, Some(output)) => output.push_str(&text[start..position]),
                (Some(replacement), output_slot) => {
                    let output = match output_slot {
                        Some(output) => output,
                        None => output.insert(text[..start].to_owned()),
                    };
                    output.try_reserve(replacement.len()).map_err(|_| Error::AllocationFailed {
                        requested: output.len().saturating_add(replacement.len()),
                    })?;
                    output.push_str(&replacement);
                }
            }
        }

        Ok(output.map_or(text, Arc::from))
    }
    /// Turns `value` into text for an end user: a function is first called with no
    /// arguments (see [`resolve_formula`](Self::resolve_formula)), then the result is rendered
    /// with [`Value::display`], so strings appear without quotes.
    ///
    /// # Errors
    ///
    /// Propagates errors from the call.
    pub fn fmt_value(&mut self, value: &Value, env: &Env) -> Result<Arc<str>> {
        Ok(self.resolve_formula(value, env)?.display_raw().into())
    }
    /// Evaluates a stored formula: a function is called with no arguments and its result
    /// returned; any other value is returned as it is.
    ///
    /// A host stores a formula as a value (for example `fn -> 2d6 + bonus`) and evaluates it
    /// later with this method. Strings are returned as they are; use
    /// [`resolve`](Self::resolve) to evaluate formula strings.
    ///
    /// # Errors
    ///
    /// Propagates errors from the call.
    pub fn resolve_formula(&mut self, value: &Value, env: &Env) -> Result<Value> {
        match value {
            Value::Func(_) => {
                let globals = self.globals.clone();
                let env = env.clone().with_parent(&globals);
                value.clone().call(&[], self, &env)
            },
            _ => Ok(value.clone()),
        }
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the
    /// result with [`Value::to_i64`]: floats are truncated; booleans and numeric strings are
    /// accepted.
    ///
    /// # Errors
    ///
    /// Fails when the call fails or the result has no integer reading.
    pub fn resolve_formula_int(&mut self, value: &Value, env: &Env) -> Result<i64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce an integer")?;
        resolved
            .to_i64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and converts the
    /// result with [`Value::to_f64`]: integers, booleans and numeric strings are accepted.
    ///
    /// # Errors
    ///
    /// Fails when the call fails or the result is not numeric.
    pub fn resolve_formula_float(&mut self, value: &Value, env: &Env) -> Result<f64> {
        let resolved = self
            .resolve_formula(value, env)
            .context("Cannot evaluate the formula expected to produce a number")?;
        resolved
            .to_f64()
            .with_context(|| format!("The formula produced {}", resolved.diagnostic()))
    }
    /// Resolves `value` with [`resolve_formula`](Self::resolve_formula) and returns the
    /// result's truthiness.
    ///
    /// # Errors
    ///
    /// Propagates errors from the call.
    pub fn resolve_formula_bool(&mut self, value: &Value, env: &Env) -> Result<bool> {
        self.resolve_formula(value, env)?.truthy()
    }

    /// Creates a closure that copies the local values its body references.
    ///
    /// Engine globals and [`capture_ignore`](Self::with_capture_ignore) names stay dynamic.
    /// Capture depends on where a binding comes from: a local binding is captured even when its
    /// value equals a global's.
    fn close_function(&self, function: &UserFunction, env: &Env) -> Closure {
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
        Closure {
            definition: function.clone(),
            captures: Arc::new(captures),
        }
    }

    /// Looks up a variable by name in the environment, globals, object registry, or type system.
    /// Returns an error if the variable is not found.
    fn lookup(&self, name: Arc<str>, env: &Env) -> Result<Value> {
        if let Some(value) = env.get(&name) {
            self.restore_value(value)
        } else if let Some(value) =  self.globals.get(&name) {
            self.restore_value(value)
        } else if let Some(typ) = self.obj_registry.get(&name) {
            Ok(Value::Type(Type::Obj(typ.name.clone())))
        } else if let Some(typ) = Type::from_name(&name) {
            Ok(Value::Type(typ))
        } else {
            Err(Error::UnknownVariable { name, available: String::new() })
        }
    }

    /// Evaluates one parsed expression against the supplied environment.
    fn evaluate_ast(&mut self, expression: &Expr, env: &Env) -> Result<Value> {
        // Every node visited is one step. All formula code goes through here, so loops,
        // comprehensions and recursion are all bounded by the step limit.
        self.charge_steps(1)?;
        match expression {
            Expr::Literal(value) => self.restore_value(value),
            Expr::Variable(jkr) if jkr.as_ref() == "_" => Err(Error::InvalidJoker),
            Expr::Variable(name) => self.lookup(name.clone(), env),
            Expr::Let { bindings, body } => self.eval_let(bindings, body, env),
            Expr::List(values) => {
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
                Ok(Value::List(array.into()))
            }
            Expr::Dict(entries) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to use object when allocations are not allowed")));
                }
                let mut values = self.try_map(entries.len())?;
                for (index, (key, value)) in entries.iter().enumerate() {
                    let key = self
                        .evaluate_ast(key, env)
                        .with_context(|| format!("Evaluating dictionary key {index}"))?;
                    let resolved = self
                        .evaluate_ast(value, env)
                        .with_context(|| format!("Evaluating the value associated with key `{key}`"))?;
                    values.insert(Key(key), resolved);
                }
                Ok(Value::Dict(Arc::from(values)))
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
                        if !self.evaluate_ast(filter, &local_env)?.truthy()? {
                            continue;
                        }
                    }
                    let value = self.evaluate_ast(value, &local_env)?;
                    self.grow(&mut values)?;
                    values.push(value);
                }
                Ok(Value::List(Arc::from(values)))
            }
            Expr::DictComprehension {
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
                        if !self.evaluate_ast(filter, &local_env)?.truthy()? {
                            continue;
                        }
                    }
                    let resolved_key = Key(self.evaluate_ast(key, &local_env)?);
                    let resolved = self.evaluate_ast(value, &local_env)?;
                    self.charge_items::<(Key, Value, u64)>(1)?;
                    values.try_reserve(1).map_err(|_| Error::AllocationFailed {
                        requested: values.len().saturating_add(1)
                            .saturating_mul(size_of::<(Key, Value, u64)>()),
                    })?;
                    values.insert(resolved_key, resolved);
                }
                Ok(Value::Dict(Arc::from(values)))
            }
            Expr::Unary(operator, value) => {
                let value = self.evaluate_ast(value, env)?;
                match operator {
                    UnaryOperator::Positive => match value {
                        Value::Int(_) | Value::Float(_) => Ok(value),
                        other => bail!(Type,
                            "Cannot apply unary operator + to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Negative => match value {
                        Value::Int(value) => Ok(Value::Int(value.checked_neg().ok_or_else(|| Error::Overflow("Overflow in integer negation".into()))?)),
                        Value::Float(value) => Ok(Value::Float(-value)),
                        other => bail!(Type,
                            "Cannot apply unary operator - to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Not => Ok(Value::Bool(!value.truthy()?)),
                    UnaryOperator::BitwiseNot => match value {
                        Value::Int(value) => Ok(Value::Int(!value)),
                        Value::Bool(value) => Ok(Value::Int(!(value as i64))),
                        other => bail!(Type,
                            "Cannot apply unary operator ~ to {}: an integer is required",
                            other.diagnostic()
                        ),
                    },
                }
            }
            Expr::Binary(left, BinaryOperator::And, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy()? {
                    self.evaluate_ast(right, env)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, BinaryOperator::Or, right) => {
                let left = self.evaluate_ast(left, env)?;
                if left.truthy()? {
                    Ok(left)
                } else {
                    self.evaluate_ast(right, env)
                }
            }
            Expr::Binary(left, BinaryOperator::Coalesce, right) => {
                let left = self.evaluate_ast(left, env)?;
                if matches!(left, Value::Null) {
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
                    if !result.truthy()? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Ok(Value::Bool(true))
            }
            Expr::Ternary {
                then_expression,
                condition,
                else_expression,
            } => {
                if self.evaluate_ast(condition, env)?.truthy()? {
                    self.evaluate_ast(then_expression, env)
                } else {
                    self.evaluate_ast(else_expression, env)
                }
            }
            Expr::Function(_) if !self.allow_alloc => Err(Error::ForbiddenAllocation(Some(
                "Attempted to create a function when allocations are not allowed",
            ))),
            Expr::Function(function) => {
                Ok(Value::Func(Arc::new(Function::User(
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
                    return self.call_member(
                        object,
                        member.clone(),
                        &arguments,
                        env,
                    )
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }
                // `value[member](args)` -- should it be treated as a method call with the receiver?
                // I think not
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
                        .call_index(object, &member, &arguments, env)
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
                resolved_object
                    .get_member(property)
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
                    .index(&resolved_index)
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
                            Value::Null => Ok(None),
                            Value::Int(value) => Ok(Some(value)),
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

    /// Evaluates a parsed expression against `env`, with the engine globals as the
    /// outermost scope.
    ///
    /// Parse once with [`compile_expr`](crate::compile_expr) or [`Parser`](crate::Parser), then
    /// call this as often as needed.
    ///
    /// # Errors
    ///
    /// Any evaluation error.
    pub fn evalexpr(&mut self, expression: &Expr, env: &Env) -> Result<Value> {
        let globals = self.globals.clone();
        self.scoped(|engine| engine.evaluate_ast(expression, &env.clone().with_parent(&globals)))
    }
    /// Like [`evalexpr`](Self::evalexpr), with allocations forbidden for this call: the first
    /// operation that needs the heap fails with [`Error::ForbiddenAllocation`].
    pub fn evalexpr_noalloc(&mut self, expression: &Expr, env: &Env) -> Result<Value> {
        let old = self.allow_alloc;
        self.allow_alloc = false;
        let result = self.evalexpr(expression, env);
        self.allow_alloc = old;
        result
    }

    /// Calls a dictionary member or a registered method, passing the receiver first to a
    /// method.
    fn call_member(
        &mut self,
        object: Value,
        member: Index,
        arguments: &[Value],
        env: &Env,
    ) -> Result<Value> {
        if let Ok(function) = object.index(&member.clone().into()) {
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

    /// Calls an indexed value, `object[index](args...)`. The receiver is not passed automatically.
    fn call_index(
        &mut self,
        object: Value,
        index: &Value,
        args: &[Value],
        env: &Env,
    ) -> Result<Value> {
        let function = object.index(index)?;
        return function.call(args, self, env);
    }
    
    /// Evaluates one user-defined function in its captured lexical environment.
    ///
    /// Lookup order: parameters and `args`, then captured values, then engine globals, then the
    /// caller's bindings. The caller, [`Value::call`], enforces the call-depth limit.
    pub(crate) fn call_user_function(
        &mut self,
        closure: &Closure,
        arguments: &[Value],
        env: &Env,
        name: &CallName,
    ) -> Result<Value> {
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
            let _ = local_env.insert("args", Value::List(arguments.to_vec().into()));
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
        values: &[Value],
        env: &Env,
        name: &CallName,
        body: &mut dyn FnMut(&mut Self, &Env) -> Result<Value>,
    ) -> Result<Value> {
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
    fn eval_let(&mut self, bindings: &[(BindingPattern, Expr)], body: &Expr, env: &Env) -> Result<Value> {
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
        value: Value,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<Value>,
    ) -> Result<Value> {
        match pattern {
            BindingPattern::Name(name) if name != "_" => {
                let frame = Env::frame(env, name, value);
                then(self, &frame)
            }
            BindingPattern::Joker | BindingPattern::Name(_) => then(self, env),
            BindingPattern::List(patterns) => {
                let extra = pattern.list_extra(patterns, &value)?;
                let Value::List(values) = &value else {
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
        values: &[Value],
        extra: usize,
        env: &Env,
        then: &mut dyn FnMut(&mut Self, &Env) -> Result<Value>,
    ) -> Result<Value> {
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
                let frame = Env::frame(env, name, Value::List(values[..extra].into()));
                self.bind_list_then(rest, &values[extra..], extra, &frame, then)
            }
            _ => self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
                engine.bind_list_then(rest, &values[1..], extra, env, then)
            }),
        }
    }

    /// Charges the result of `+` and `*` on strings, lists and dictionaries before it is built.
    fn charge_binary(&mut self, operator: &BinaryOperator, left: &Value, right: &Value) -> Result<()> {
        match (operator, left, right) {
            (BinaryOperator::Add, Value::String(a), Value::String(b)) => {
                self.charge_alloc(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, Value::List(a), Value::List(b)) => {
                self.charge_items::<Value>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, Value::Dict(a), Value::Dict(b)) => {
                self.charge_items::<(Key, Value, u64)>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Multiply, Value::String(text), Value::Int(count))
            | (BinaryOperator::Multiply, Value::Int(count), Value::String(text)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_alloc(text.len().saturating_mul(count))
            },
            (BinaryOperator::Multiply, Value::List(a), Value::Int(count))
            | (BinaryOperator::Multiply, Value::Int(count), Value::List(a)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_items::<Value>(a.len().saturating_mul(count))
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
        rows.iter()
            .map(|row| {
                let mut local_env = env.clone();
                let value = if comprehension.targets.len() == 1 {
                    row[0].clone()
                } else {
                    Value::List(row.clone())
                };
                pattern.bind(value, &mut local_env)
                    .with_context(|| format!("Destructuring comprehension with {pattern}"))?;
                Ok(local_env)
            })
            .collect()
    }

    /// Finds a built-in function by its registered name among the engine globals.
    ///
    /// # Errors
    ///
    /// [`Error::MissingBuiltin`] when no global built-in has that name.
    pub(crate) fn find_builtin(&self, typ: Option<Type>, name: &str) -> Result<Arc<BuiltinFn>> {
        if let Some(typ) = typ {
            if let Type::Obj(typ) = typ {
                // check the registry for the type
                if let Some(ctyp) = self.obj_registry.get(&typ) {
                    // check if the type has the requested built-in
                    if let Some(builtin) = ctyp.methods.get(name) {
                        return builtin.check_builtin(name);
                    } else if let Some(builtin) = ctyp.static_methods.get(name) {
                        return builtin.check_builtin(name);
                    } else {
                        return Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin does not exist for this type".into() });
                    }
                } else {
                    // not a registered type, so the builtin is missing
                    return Err(Error::UnregisteredObjType(typ));
                }
            } else {
                // check the type's method registry for the built-in
                // we know the type is primitive, so we can unwrap their method registries
                if let Some(builtin) = typ.method_registry().unwrap().get(name) {
                    return builtin.check_builtin(name);
                } else if let Some(builtin) = typ.static_method_registry().unwrap().get(name) {
                    return builtin.check_builtin(name);
                } else {
                    return Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin does not exist for this type".into() });
                }
            }
        } else {
            for (_, builtin) in self.globals.iter() {
                if let Value::Func(func) = builtin {
                    match func.as_ref() {
                        Function::Builtin { name, func, .. } => {
                            if name == name {
                                return Ok(func.clone());
                            }
                        },
                        Function::Deferred { name, .. } => {
                            if name == name {
                                return Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin exists but is not defined".into() });
                            }
                        },
                        _ => {},
                    }
                }
            }
            Err(Error::MissingBuiltin { name: name.to_string(), message: "The builtin does not exist".into() })
        }
    }

    /// Resolves a value to its canonical form.
    /// 
    /// Fails if a resolution cannot be performed.
    pub fn restore_value(&self, value: &Value) -> Result<Value> {
        if value.check_resolved() {
            return Ok(value.clone());
        }
        match value {
            Value::List(list) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a list while allocation is forbidden")));
                }
                let resolved_list = list.iter().map(|v| self.restore_value(v)).collect::<Result<Vec<_>>>()?;
                Ok(Value::List(resolved_list.into()))
            },
            Value::Dict(dict) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a dict while allocation is forbidden")));
                }
                let resolved_dict = dict.iter().map(|(k, v)| {
                    let resolved_key = self.restore_value(&k.0)?;
                    let resolved_value = self.restore_value(v)?;
                    Ok((resolved_key.into(), resolved_value))
                }).collect::<Result<IndexMap<_, _>>>()?;
                Ok(Value::Dict(resolved_dict.into()))
            },
            Value::Obj(obj) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve an object while allocation is forbidden")));
                }
                let ObjInner::Unresolved(unresolved) = &obj.inner else {
                    return Ok(value.clone());
                };
                let Some(resolver) = self.obj_registry.get(&obj.type_name()).map(|reg| &reg.resolver) else {
                    return Err(Error::UnregisteredObjType(obj.type_name()));
                };
                resolver(&unresolved.properties, self)
            },
            Value::Func(func) => {
                match func.as_ref() {
                    Function::Deferred { name, ty } => {
                        let body = self.find_builtin(ty.clone(), name)?;
                        Ok(Value::Func(Arc::new(Function::Builtin { name: name.clone(), ty: ty.clone(), func: body })))
                    },
                    _ => Ok(value.clone()),
                }
            }
            _ => Ok(value.clone()),
        }
    }

    pub fn restore_expr(&self, expr: &Expr) -> Result<Expr> {
        if expr.check_resolved() {
            return Ok(expr.clone());
        }
        match expr {
            Expr::Literal(value) => Ok(Expr::Literal(self.restore_value(value)?)),
            Expr::Variable(_) => Ok(expr.clone()),
            Expr::Function(user_function) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a function while allocation is forbidden")));
                }
                let resolved_body = self.restore_expr(&user_function.body)?;
                Ok(Expr::Function(UserFunction {
                    body: Arc::new(resolved_body),
                    ..user_function.clone()
                }))
            },
            Expr::Let { bindings, body } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a let expression while allocation is forbidden")));
                }
                let resolved_bindings = bindings.iter().map(|(name, value)| {
                    let resolved_value = self.restore_expr(value)?;
                    Ok((name.clone(), resolved_value))
                }).collect::<Result<Arc<[_]>>>()?;
                let resolved_body = self.restore_expr(body)?;
                Ok(Expr::Let {
                    bindings: resolved_bindings,
                    body: Arc::new(resolved_body),
                })
            },
            Expr::List(exprs) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a list while allocation is forbidden")));
                }
                let resolved_exprs = exprs.iter().map(|e| self.restore_expr(e)).collect::<Result<Arc<[_]>>>()?;
                Ok(Expr::List(resolved_exprs))
            },
            Expr::Dict(items) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a dict while allocation is forbidden")));
                }
                let resolved_items = items.iter().map(|(key, value)| {
                    let resolved_key = self.restore_expr(key)?;
                    let resolved_value = self.restore_expr(value)?;
                    Ok((resolved_key, resolved_value))
                }).collect::<Result<Arc<[_]>>>()?;
                Ok(Expr::Dict(resolved_items))
            },
            Expr::ListComprehension { value, comprehension } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a list comprehension while allocation is forbidden")));
                }
                let resolved_value = self.restore_expr(value)?;
                let resolved_iterable = self.restore_expr(&comprehension.iterable)?;
                let resolved_filter = if let Some(filter) = &comprehension.filter {
                    Some(self.restore_expr(filter)?)
                } else {
                    None
                };
                Ok(Expr::ListComprehension {
                    value: Arc::new(resolved_value),
                    comprehension: Comprehension {
                        targets: comprehension.targets.clone(),
                        iterable: Arc::new(resolved_iterable),
                        filter: resolved_filter.map(Arc::new),
                    },
                })
            },
            Expr::DictComprehension { key, value, comprehension } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a dict comprehension while allocation is forbidden")));
                }
                let resolved_key = self.restore_expr(key)?;
                let resolved_value = self.restore_expr(value)?;
                let resolved_iterable = self.restore_expr(&comprehension.iterable)?;
                let resolved_filter = if let Some(filter) = &comprehension.filter {
                    Some(self.restore_expr(filter)?)
                } else {
                    None
                };
                Ok(Expr::DictComprehension {
                    key: Arc::new(resolved_key),
                    value: Arc::new(resolved_value),
                    comprehension: Comprehension {
                        targets: comprehension.targets.clone(),
                        iterable: Arc::new(resolved_iterable),
                        filter: resolved_filter.map(Arc::new),
                    },
                })
            },
            Expr::Unary(unary_operator, expr) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a unary expression while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                Ok(Expr::Unary(*unary_operator, Arc::new(resolved_expr)))
            },
            Expr::Binary(expr, binary_operator, expr1) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a binary expression while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                let resolved_expr1 = self.restore_expr(expr1)?;
                Ok(Expr::Binary(Arc::new(resolved_expr), *binary_operator, Arc::new(resolved_expr1)))
            },
            Expr::CompareChain(expr, items) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a compare chain while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                let mut resolved_items = Vec::with_capacity(items.len());
                for (op, e) in items.iter() {
                    let resolved_e = self.restore_expr(e)?;
                    resolved_items.push((*op, resolved_e));
                }
                Ok(Expr::CompareChain(Arc::new(resolved_expr), resolved_items.into()))
            },
            Expr::Ternary { then_expression, condition, else_expression } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a ternary expression while allocation is forbidden")));
                }
                let resolved_then = self.restore_expr(then_expression)?;
                let resolved_condition = self.restore_expr(condition)?;
                let resolved_else = self.restore_expr(else_expression)?;
                Ok(Expr::Ternary {
                    then_expression: Arc::new(resolved_then),
                    condition: Arc::new(resolved_condition),
                    else_expression: Arc::new(resolved_else),
                })
            },
            Expr::Call(expr, exprs) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a call expression while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                let mut resolved_exprs = Vec::with_capacity(exprs.len());
                for e in exprs.iter() {
                    let resolved_e = self.restore_expr(e)?;
                    resolved_exprs.push(resolved_e);
                }
                Ok(Expr::Call(Arc::new(resolved_expr), resolved_exprs.into()))
            },
            Expr::Get(expr, index) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a get expression while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                Ok(Expr::Get(Arc::new(resolved_expr), index.clone()))
            },
            Expr::Index(expr, expr1) => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve an index expression while allocation is forbidden")));
                }
                let resolved_expr = self.restore_expr(expr)?;
                let resolved_expr1 = self.restore_expr(expr1)?;
                Ok(Expr::Index(Arc::new(resolved_expr), Arc::new(resolved_expr1)))
            },
            Expr::Slice { object, start, end, step } => {
                if !self.allow_alloc {
                    return Err(Error::ForbiddenAllocation(Some("Attempted to resolve a slice expression while allocation is forbidden")));
                }
                let resolved_object = self.restore_expr(object)?;
                let resolved_start = match start {
                    Some(e) => Some(Arc::new(self.restore_expr(e)?)),
                    None => None,
                };
                let resolved_end = match end {
                    Some(e) => Some(Arc::new(self.restore_expr(e)?)),
                    None => None,
                };
                let resolved_step = match step {
                    Some(e) => Some(Arc::new(self.restore_expr(e)?)),
                    None => None,
                };
                Ok(Expr::Slice {
                    object: Arc::new(resolved_object),
                    start: resolved_start,
                    end: resolved_end,
                    step: resolved_step,
                })
            },
            Expr::Joker => Ok(Expr::Joker),
        }
    }
    /// Restores an environment, resolving all its bindings.
    ///
    /// If the environment is already resolved, it is returned as-is.
    /// If allocation is forbidden, attempting to restore an unresolved environment will return an error.
    pub fn restore_env<'a>(&self, env: &Env<'a>) -> Result<Env<'a>> {
        if env.check_resolved() {
            return Ok(env.clone());
        }
        if !self.allow_alloc {
            return Err(Error::ForbiddenAllocation(Some("Attempted to restore an unresolved environment while allocation is forbidden")));
        }
        env.restore(self)
    }

}
