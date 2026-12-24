use crate::{Constructor, Namespace, NamespaceId, PathDisplay, Resolver, err::{ArithmeticError, LimitError, LookupError, RegistryError}, is_identifier, obj::Methods};
use std::{borrow::Cow, collections::HashMap};
use indexmap::IndexMap;
use rand::{SeedableRng, RngExt};
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;
use std::sync::Arc;

use crate::{BuiltinFn, builtins::GLOBAL_ENV, env::{BindingPattern, Env, format_patterns}, err::{ArgumentCount, Error, Result, ResultContext, bail}, expr::{Comprehension, Expr, Index}, func::{Closure, Function, UserFunction}, obj::{RegisteredObjType, TypeObj}, parser::{BinaryOperator, Parser, Tokenizer, UnaryOperator}, utils::{FmtPiece, comprehension_rows, evaluate_binary, fmt_pieces, full_formula, fully_wrapped_formula, strip_formula_dollars, text_size_bound}, values::{Dict, Key, List, Type, Value, diagnostic_arguments, diagnostic_expression}, restore::RestoreCache};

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
    Named { namespace: Namespace, name: Arc<str>, ty: Option<Type> },
    /// A registered type's constructor, or a callable object, by type path.
    Type(Namespace),
    /// A user-defined function, named after its parameters.
    User(Option<Arc<[BindingPattern]>>),
}

impl std::fmt::Display for CallName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named { namespace, name, ty } => crate::func::write_builtin_name(f, namespace, ty.as_ref(), name),
            Self::Type(path) => write!(f, "{}", PathDisplay(path)),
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
    /// Registry of object types, by namespace then by name.
    /// Hold the (unique) path of the type as well as its constructor and resolver functions, and method registries.
    pub(crate) obj_registry: HashMap<Namespace, HashMap<Arc<str>, RegisteredObjType>>,
    /// Globals of the namespaces other than the root, by namespace then by name. The root's
    /// globals are `globals`.
    namespaces: HashMap<Namespace, IndexMap<Arc<str>, Value>>,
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
            globals: GLOBAL_ENV.clone().into_engine_globals().0,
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
            namespaces: crate::builtins::GLOBAL_NAMESPACES.clone(),
        }
    }

    /// Replaces the engine globals of the root namespace with a snapshot of every binding
    /// visible from `globals`, parents included, that plain names read: free ones and those of
    /// the root namespace. The bindings of other namespaces are added to the engine's
    /// namespaces, as [`add_global`](Self::add_global) adds them; the namespaces already there
    /// are kept.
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
        mut self,
        globals: Env<'static>,
    ) -> Self {
        let (root, namespaced) = globals.into_engine_globals();
        self.globals = root;
        for (namespace, bindings) in namespaced {
            for (name, value) in bindings {
                self.insert_namespaced(namespace.clone(), name, value);
            }
        }
        self
    }
    /// Removes every global outside the root namespace, the built-in `time` functions included.
    /// Custom types stay registered. With [`with_globals`](Self::with_globals) and no
    /// [`GLOBAL_ENV`](crate::GLOBAL_ENV) parent, it gives an engine without any built-in:
    ///
    /// ```
    /// # use formulas::{Engine, Env};
    /// let mut engine = Engine::new(None).without_namespaces().with_globals(Env::new());
    /// assert!(engine.evaluate("time::year(0)", &Env::new()).is_err());
    /// ```
    pub fn without_namespaces(mut self) -> Self {
        self.namespaces.clear();
        self
    }
    /// Sets the maximum depth of nested function calls, shared by built-in and user-defined
    /// functions. Past it, a call fails with [`LimitError::Recursion`](crate::LimitError::Recursion). The default is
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
    /// [`evalexpr`](Self::evalexpr) fails with [`LimitError::ForbiddenAllocation`](crate::LimitError::ForbiddenAllocation) at the first
    /// operation that needs the heap. See also [`evalexpr_noalloc`](Self::evalexpr_noalloc).
    pub fn with_allow_alloc(mut self, allow_alloc: bool) -> Self {
        self.allow_alloc = allow_alloc;
        self
    }

    /// Registers the object type `T`, for engine building: formulas can then call its path
    /// (`T::NAME`, after `T::NAMESPACE`) to construct objects, and serialized objects of the
    /// type restore. Returns `Err(self)`, unchanged, when [`add_type`](Self::add_type) refuses
    /// the type.
    pub fn register<T: TypeObj>(mut self) -> std::result::Result<Self, Self> {
        match self.add_type::<T>() {
            Ok(()) => Ok(self),
            Err(_) => Err(self),
        }
    }

    /// Registers an object type at runtime, with the given path (its namespace, then its name), constructor, resolver, methods, and static methods.
    pub fn register_runtime(mut self, path: Namespace, constructor: Constructor, resolver: Resolver, methods: Methods, static_methods: Methods) -> std::result::Result<Self, Self> {
        if self.registered_type(&path).is_some() {
            return Err(self);
        }
        if crate::obj::check_type_path(&path).is_err() {
            return Err(self);
        }
        let entry = RegisteredObjType {
            path,
            constructor,
            resolver,
            methods,
            static_methods,
        };
        self.insert_type(entry);
        Ok(self)
    }

    /// Registers the object type `T`: see [`register`](Self::register).
    ///
    /// # Errors
    ///
    /// [`RegistryError::ReservedName`] when `T::NAME` or a segment of `T::NAMESPACE` is not an
    /// identifier ([`is_identifier`](crate::is_identifier)), or is `args`.
    /// [`RegistryError::DuplicateType`] when a type with that path is registered already.
    pub fn add_type<T: TypeObj>(&mut self) -> std::result::Result<(), RegistryError> {
        let entry = RegisteredObjType::new::<T>();
        crate::obj::check_type_path(&entry.path)?;
        if self.registered_type(&entry.path).is_some() {
            return Err(RegistryError::DuplicateType(entry.path));
        }
        self.insert_type(entry);
        Ok(())
    }

    /// Returns `true` when a type is registered under `path`, written as in formulas:
    /// `"Point"`, `"geo::Point"`.
    pub fn has_type(&self, path: &str) -> bool {
        crate::parse_path(path).is_some_and(|path| self.registered_type(&path).is_some())
    }

    /// Returns the type registered under `path`.
    pub(crate) fn registered_type(&self, path: &[NamespaceId]) -> Option<&RegisteredObjType> {
        let (name, namespace) = path.split_last()?;
        self.obj_registry.get(namespace)?.get(name)
    }

    /// Adds a registered type to its namespace.
    fn insert_type(&mut self, entry: RegisteredObjType) {
        let (name, namespace) = entry.path.split_last().expect("a type path ends with the type's name");
        let (name, namespace) = (name.clone(), Namespace::from(namespace));
        self.obj_registry.entry(namespace).or_default().insert(name, entry);
    }

    /// Binds `value` to `name` in `namespace`, outermost segment first, for engine building.
    /// Returns `Err(self)`, unchanged, when [`add_global`](Self::add_global) refuses it.
    pub fn with_global(mut self, namespace: &[&str], name: &str, value: Value) -> std::result::Result<Self, Self> {
        match self.add_global(namespace, name, value) {
            Ok(()) => Ok(self),
            Err(_) => Err(self),
        }
    }

    /// Binds `value` to `name` in `namespace`, outermost segment first, creating the
    /// namespace if needed and replacing a global of the same name. The root namespace, `&[]`,
    /// holds the built-ins. Formulas read the global as `namespace::name`.
    ///
    /// A built-in that belongs to no namespace and no type, such as one made with
    /// [`Value::func`], is given `namespace`, so that it serializes under it.
    ///
    /// # Errors
    ///
    /// [`RegistryError::ReservedName`] when `name` or a segment of `namespace` is not an
    /// identifier ([`is_identifier`](crate::is_identifier)).
    pub fn add_global(&mut self, namespace: &[&str], name: &str, value: Value) -> std::result::Result<(), RegistryError> {
        for segment in namespace.iter().chain(std::iter::once(&name)) {
            if !is_identifier(segment) {
                return Err(RegistryError::ReservedName((*segment).into()));
            }
        }
        if namespace.is_empty() {
            self.globals.insert(name, value).map_err(|error| RegistryError::ReservedName(error.name))?;
            return Ok(());
        }
        self.insert_namespaced(crate::namespace::from_static(namespace), name.into(), value);
        Ok(())
    }

    /// Binds `value` to `name` in `namespace`, which is not the root, giving a built-in that
    /// belongs to no namespace and no type `namespace`.
    fn insert_namespaced(&mut self, namespace: Namespace, name: Arc<str>, value: Value) {
        let tagged = match &value {
            Value::Func(function) => match function.as_ref() {
                Function::Builtin { namespace: home, name, ty: None, func } if home.is_empty() => Some(Value::Func(Arc::new(Function::Builtin {
                    namespace: namespace.clone(),
                    name: name.clone(),
                    ty: None,
                    func: func.clone(),
                }))),
                _ => None,
            },
            _ => None,
        };
        let value = tagged.unwrap_or(value);
        self.namespaces.entry(namespace).or_default().insert(name, value);
    }

    /// Returns the global `name` of `namespace`, outermost segment first.
    pub fn global(&self, namespace: &[NamespaceId], name: &str) -> Option<&Value> {
        if namespace.is_empty() {
            self.globals.get(name)
        } else {
            self.namespaces.get(namespace)?.get(name)
        }
    }

    pub fn allow_allocations(&self) -> bool {
        self.allow_alloc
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
    /// limit, it fails with [`LimitError::Memory`](crate::LimitError::Memory).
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
    /// request the system refuses fails with [`LimitError::AllocationFailed`](crate::LimitError::AllocationFailed). The limit is still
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
    /// evaluation fails with [`LimitError::Steps`](crate::LimitError::Steps).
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
    pub(crate) fn scoped<T>(&mut self, operation: impl FnOnce(&mut Self) -> T) -> T {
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
    /// [`LimitError::Memory`](crate::LimitError::Memory) when the allocation would exceed the limit; nothing is
    /// charged then.
    pub fn charge_alloc(&mut self, bytes: usize) -> std::result::Result<(), LimitError> {
        let Some(limit) = self.max_alloc else {
            return Ok(());
        };
        let used = self.allocated();
        if used.checked_add(bytes).is_none_or(|total| total > limit) {
            return Err(LimitError::Memory { requested: bytes, used, limit });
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
    /// [`LimitError::Steps`](crate::LimitError::Steps) once the evaluation has taken more steps than allowed.
    pub fn charge_steps(&mut self, count: u64) -> std::result::Result<(), LimitError> {
        self.steps = self.steps.saturating_add(count);
        match self.max_steps {
            Some(limit) if self.steps > limit => Err(LimitError::Steps { limit }),
            _ => Ok(()),
        }
    }

    /// Charges `count` values of type `T` against the memory limit, like
    /// [`charge_alloc`](Self::charge_alloc).
    pub fn charge_items<T>(&mut self, count: usize) -> std::result::Result<(), LimitError> {
        // An overflowing size can never fit, so treat it as "everything".
        let bytes = count.saturating_mul(size_of::<T>().max(1));
        self.charge_alloc(bytes)
    }

    /// Returns an empty vector with room for `capacity` values, charged against the memory
    /// limit.
    ///
    /// # Errors
    ///
    /// [`LimitError::Memory`](crate::LimitError::Memory) past the limit, or [`LimitError::AllocationFailed`](crate::LimitError::AllocationFailed) when the system
    /// allocator refuses the reservation, which can happen with the limit disabled too.
    pub fn try_vec<T>(&mut self, capacity: usize) -> std::result::Result<Vec<T>, LimitError> {
        if !self.allow_alloc {
            return Err(LimitError::ForbiddenAllocation(Some("Attempted to allocate a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(capacity)?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| LimitError::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<T>()),
        })?;
        Ok(values)
    }

    /// Returns an empty string with room for `capacity` bytes, charged against the memory
    /// limit. Fails like [`try_vec`](Self::try_vec).
    pub fn try_string(&mut self, capacity: usize) -> std::result::Result<String, LimitError> {
        if !self.allow_alloc {
            return Err(LimitError::ForbiddenAllocation(Some("Attempted to allocate a string when allocations are not allowed")));
        }
        self.charge_alloc(capacity)?;
        let mut text = String::new();
        text.try_reserve_exact(capacity)
            .map_err(|_| LimitError::AllocationFailed { requested: capacity })?;
        Ok(text)
    }

    /// Returns an empty dictionary with room for `capacity` entries, charged against the
    /// memory limit. Fails like [`try_vec`](Self::try_vec).
    pub fn try_map(&mut self, capacity: usize) -> std::result::Result<IndexMap<Key, Value>, LimitError> {
        if !self.allow_alloc {
            return Err(LimitError::ForbiddenAllocation(Some("Attempted to allocate a map when allocations are not allowed")));
        }
        // IndexMap stores each entry with its hash, hence the extra u64.
        self.charge_items::<(Key, Value, u64)>(capacity)?;
        let mut map = IndexMap::new();
        map.try_reserve_exact(capacity).map_err(|_| LimitError::AllocationFailed {
            requested: capacity.saturating_mul(size_of::<(Key, Value, u64)>()),
        })?;
        Ok(map)
    }

    /// Charges one more element of a growing vector against the memory limit, then reserves
    /// room for it. Fails like [`try_vec`](Self::try_vec).
    pub fn grow<T>(&mut self, values: &mut Vec<T>) -> std::result::Result<(), LimitError> {
        if !self.allow_alloc {
            return Err(LimitError::ForbiddenAllocation(Some("Attempted to grow a vector when allocations are not allowed")));
        }
        self.charge_items::<T>(1)?;
        values.try_reserve(1).map_err(|_| LimitError::AllocationFailed {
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
    pub fn charge_text(&mut self, value: &Value) -> std::result::Result<usize, LimitError> {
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
            return Err(Error::Limit(LimitError::Recursion {
                limit: self.max_rec,
                call_chain,
            }));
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
    /// [`LimitError::ForbiddenAllocation`](crate::LimitError::ForbiddenAllocation) when the engine forbids allocations, since parsing
    /// allocates.
    pub fn evaluate(&mut self, expression: &str, env: &Env) -> Result<Value> {
        if !self.allow_alloc {
            return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to compile a formula when allocations are not allowed"))));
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
        let cache = &mut RestoreCache::default();
        self
            .evaluate_ast(&ast, &env, cache)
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
        let mut restored = RestoreCache::default();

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
                    } else if let Some(value) = env.get(name) {
                        let value = self.restore_cached(value, &mut restored)?;
                        Some(Cow::Owned(value.display_raw()))
                    } else {
                        self.obj_registry
                            .get(&[][..])
                            .and_then(|types| types.get(name))
                            .map(|registered| Cow::Owned(registered.name().to_string()))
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
                    output.try_reserve(replacement.len()).map_err(|_| Error::Limit(LimitError::AllocationFailed {
                        requested: output.len().saturating_add(replacement.len()),
                    }))?;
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

    /// Returns the binding of `name` visible from `env`, unless it is one of the engine
    /// globals. The globals enter every lookup chain by reference, so a binding is a global
    /// exactly when it is stored at the global's address: a local binding is told apart even
    /// when its value equals a global's.
    fn local_binding<'e>(&self, env: &'e Env, name: &str) -> Option<&'e Value> {
        let value = env.get(name)?;
        let global = self.globals.get(name).is_some_and(|global| std::ptr::eq(global, value));
        (!global).then_some(value)
    }

    /// Creates a closure that copies the local values its body references.
    ///
    /// Engine globals and [`capture_ignore`](Self::with_capture_ignore) names stay dynamic.
    /// Capture depends on where a binding comes from: a local binding is captured even when its
    /// value equals a global's.
    fn close_function(&self, function: &UserFunction, env: &Env) -> Closure {
        let mut captures = IndexMap::new();
        for name in function.free_variables() {
            if self.capture_ignore.contains(&name) {
                // Skip capturing this variable as it is in the ignore list.
                continue;
            }
            // A free name bound nowhere may be supplied dynamically by the call environment.
            if let Some(value) = self.local_binding(env, &name) {
                captures.insert(name, value.clone());
            }
        }
        Closure {
            definition: function.clone(),
            captures: Arc::new(captures),
        }
    }

    /// Reads the variable `name`: from `env`, then the engine globals, then the registered
    /// object types and the built-in types. The value is restored if it needs to be: this is
    /// where values from the host's environments enter an evaluation.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownVariable`] when no binding or type has that name.
    fn lookup(&mut self, name: &Arc<str>, env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        if let Some(value) = env.get(name) {
            return self.restore_cached(value, cache);
        }
        if let Some(value) = self.globals.get(name) {
            let value = value.clone();
            return self.restore_cached(&value, cache);
        }
        if let Some(registered) = self.registered_type(std::slice::from_ref(name)) {
            return Ok(Value::Type(Type::Obj(registered.path.clone())));
        }
        if let Some(value_type) = Type::from_name(name) {
            return Ok(Value::Type(value_type));
        }
        Err(Error::Lookup(LookupError::UnknownVariable {
            name: name.clone(),
            // Listing the visible names allocates: leave them out when that is forbidden.
            available: if self.allow_alloc { env.visible_names_for_error() } else { String::new() },
        }))
    }

    /// Reads a path: `a::b`, or `::a` and `::a::b` when `rooted`. The last segment names a
    /// binding, global or type of the namespace the other segments name: first the bindings
    /// of `env` in exactly that namespace, then the engine's globals, then its types. A path
    /// without namespace segments reads the root namespace, skipping free bindings. The value
    /// is restored if it needs to be.
    ///
    /// # Errors
    ///
    /// [`LookupError::ShadowedNamespace`] when the path is not rooted and its first segment is
    /// a free binding, and [`LookupError::UnknownPath`] when nothing has the path.
    fn lookup_path(&mut self, path: &Namespace, rooted: bool, env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        let (name, namespace) = path.split_last().expect("a path has at least one segment");
        if !rooted && env.get_scoped(&path[0]).is_some_and(|(_, free)| free) {
            return Err(Error::Lookup(LookupError::ShadowedNamespace { path: path.clone() }));
        }
        if let Some(value) = env.get_path(namespace, name) {
            return self.restore_cached(value, cache);
        }
        if let Some(value) = self.global(namespace, name) {
            let value = value.clone();
            return self.restore_cached(&value, cache);
        }
        if let Some(registered) = self.registered_type(path) {
            return Ok(Value::Type(Type::Obj(registered.path.clone())));
        }
        if namespace.is_empty() && let Some(value_type) = Type::from_name(name) {
            return Ok(Value::Type(value_type));
        }
        Err(Error::Lookup(LookupError::UnknownPath { path: path.clone(), rooted }))
    }

    /// Evaluates one parsed expression against the supplied environment.
    fn evaluate_ast(&mut self, expression: &Expr, env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        // Every node visited is one step. All formula code goes through here, so loops,
        // comprehensions and recursion are all bounded by the step limit.
        self.charge_steps(1)?;
        match expression {
            Expr::Literal(value) => self.restore_cached(value, cache),
            Expr::Variable(jkr) if jkr.as_ref() == "_" => Err(Error::InvalidJoker),
            Expr::Variable(name) => self.lookup(name, env, cache),
            Expr::Path { path, rooted } => self.lookup_path(path, *rooted, env, cache),
            Expr::Let { bindings, body } => self.eval_let(bindings, body, env, cache),
            Expr::List(values) => {
                if !self.allow_alloc {
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use array when allocations are not allowed"))));
                }
                let mut array = self.try_vec(values.len())?;
                for (index, value) in values.iter().enumerate() {
                    array.push(
                        self.evaluate_ast(value, env, cache)
                            .with_context(|| format!("Evaluating list element {index}"))?,
                    );
                }
                Ok(Value::list(array.into()))
            }
            Expr::Dict(entries) => {
                if !self.allow_alloc {
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use object when allocations are not allowed"))));
                }
                let mut values = self.try_map(entries.len())?;
                for (index, (key, value)) in entries.iter().enumerate() {
                    let key = self
                        .evaluate_ast(key, env, cache)
                        .with_context(|| format!("Evaluating dictionary key {index}"))?;
                    let resolved = self
                        .evaluate_ast(value, env, cache)
                        .with_context(|| format!("Evaluating the value associated with key `{key}`"))?;
                    values.insert(Key(key), resolved);
                }
                Ok(Value::dict(Dict::from(values)))
            }
            Expr::ListComprehension {
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use list comprehension when allocations are not allowed"))));
                }
                let bindings = self.comprehension_bindings(comprehension, env, cache)?;
                let mut values = Vec::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env, cache)?.truthy()? {
                            continue;
                        }
                    }
                    let value = self.evaluate_ast(value, &local_env, cache)?;
                    self.grow(&mut values)?;
                    values.push(value);
                }
                Ok(Value::list(List::from(values)))
            }
            Expr::DictComprehension {
                key,
                value,
                comprehension,
            } => {
                if !self.allow_alloc {
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use object comprehension when allocations are not allowed"))));
                }
                let bindings = self.comprehension_bindings(comprehension, env, cache)?;
                let mut values = IndexMap::new();
                for local_env in bindings {
                    if let Some(filter) = &comprehension.filter {
                        if !self.evaluate_ast(filter, &local_env, cache)?.truthy()? {
                            continue;
                        }
                    }
                    let resolved_key = Key(self.evaluate_ast(key, &local_env, cache)?);
                    let resolved = self.evaluate_ast(value, &local_env, cache)?;
                    self.charge_items::<(Key, Value, u64)>(1)?;
                    values.try_reserve(1).map_err(|_| Error::Limit(LimitError::AllocationFailed {
                        requested: values.len().saturating_add(1)
                            .saturating_mul(size_of::<(Key, Value, u64)>()),
                    }))?;
                    values.insert(resolved_key, resolved);
                }
                Ok(Value::dict(Dict::from(values)))
            }
            Expr::Unary(operator, value) => {
                let value = self.evaluate_ast(value, env, cache)?;
                if let Value::Obj(obj) = &value {
                    // `not` reads the object's truthiness; the other operators are its own.
                    return match operator {
                        UnaryOperator::Not => Ok(Value::Bool(!obj.truthy()?)),
                        _ => obj.try_unary_checked(*operator, self),
                    };
                }
                match operator {
                    UnaryOperator::Positive => match value {
                        Value::Int(_) | Value::Float(_) => Ok(value),
                        other => bail!(Type,
                            "Cannot apply unary operator + to {}: a number is required",
                            other.diagnostic()
                        ),
                    },
                    UnaryOperator::Negative => match value {
                        Value::Int(value) => Ok(Value::Int(value.checked_neg().ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow in integer negation".into())))?)),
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
                let left = self.evaluate_ast(left, env, cache)?;
                if left.truthy()? {
                    self.evaluate_ast(right, env, cache)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, BinaryOperator::Or, right) => {
                let left = self.evaluate_ast(left, env, cache)?;
                if left.truthy()? {
                    Ok(left)
                } else {
                    self.evaluate_ast(right, env, cache)
                }
            }
            Expr::Binary(left, BinaryOperator::Coalesce, right) => {
                let left = self.evaluate_ast(left, env, cache)?;
                if matches!(left, Value::Null) {
                    self.evaluate_ast(right, env, cache)
                } else {
                    Ok(left)
                }
            }
            Expr::Binary(left, operator, right) => {
                let left = self.evaluate_ast(left, env, cache)?;
                let right = self.evaluate_ast(right, env, cache)?;
                self.charge_binary(operator, &left, &right)?;
                evaluate_binary(operator, left, right, self)
            }
            Expr::CompareChain(first, comparisons) => {
                let mut left = self.evaluate_ast(first, env, cache)?;
                for (operator, right_expression) in comparisons.iter() {
                    let right = self.evaluate_ast(right_expression, env, cache)?;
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
                if self.evaluate_ast(condition, env, cache)?.truthy()? {
                    self.evaluate_ast(then_expression, env, cache)
                } else {
                    self.evaluate_ast(else_expression, env, cache)
                }
            }
            Expr::Function(_) if !self.allow_alloc => Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                "Attempted to create a function when allocations are not allowed",
            )))),
            Expr::Function(function) => {
                Ok(Value::Func(Arc::new(Function::User(
                    self.close_function(function, env),
                ))))
            }
            Expr::Call(callee, arguments) => {
                // A method call also passes its receiver: keep room for it.
                if !self.allow_alloc && arguments.len() >= INLINE_ARGUMENTS {
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                        "Attempted to call a function with too many arguments to fit inline when allocations are not allowed",
                    ))));
                }
                let mut evaluated = Arguments::new();
                for (index, argument) in arguments.iter().enumerate() {
                    evaluated.push(self.evaluate_ast(argument, env, cache).with_context(|| {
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
                        .evaluate_ast(object, env, cache)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    return self.call_member(object, member, &arguments, env, cache)
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }
                // `value[index](args)` calls the indexed value, without passing the receiver.
                if let Expr::Index(object, member) = callee.as_ref() {
                    let object = self
                        .evaluate_ast(object, env, cache)
                        .with_context(|| {
                            format!(
                                "Resolving the receiver of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    let member = self
                        .evaluate_ast(member, env, cache)
                        .with_context(|| {
                            format!(
                                "Resolving the member of `{}`",
                                diagnostic_expression(callee)
                            )
                        })?;
                    return self
                        .call_index(object, &member, &arguments, env, cache)
                        .with_context(|| format!("Call `{}`", diagnostic_expression(callee)));
                }

                let function = self.evaluate_ast(callee, env, cache)
                    .with_context(|| {
                        format!(
                            "Resolving function `{}`",
                            diagnostic_expression(callee)
                        )
                    })?;
                self.call_value(function, &arguments, env, cache)
                    .with_context(|| format!("Call `{}`", diagnostic_expression(callee)))
            }
            Expr::Get(object, property) => {
                let resolved_object = self.evaluate_ast(object, env, cache)?;
                self.member(&resolved_object, property, cache)
                    .with_context(|| {
                        format!(
                            "Accessing property `{property}` of {}",
                            resolved_object.diagnostic()
                        )
                    })
            }
            Expr::Index(object, index) => {
                let resolved_object = self.evaluate_ast(object, env, cache)?;
                let resolved_index = self.evaluate_ast(index, env, cache)?;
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
                let object = self.evaluate_ast(object, env, cache)?;
                let start = start.as_ref().map(|start| self.evaluate_ast(&start, env, cache)).transpose()?;
                let end = end.as_ref().map(|end| self.evaluate_ast(&end, env, cache)).transpose()?;
                let step = step.as_ref().map(|step| self.evaluate_ast(&step, env, cache)).transpose()?;
                // slice_value(&object, start, end, step)
                object.slice(start, end, step)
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
        let cache = &mut RestoreCache::default();
        self.scoped(|engine| engine.evaluate_ast(expression, &env.clone().with_parent(&globals), cache))
    }
    /// Like [`evalexpr`](Self::evalexpr), with allocations forbidden for this call: the first
    /// operation that needs the heap fails with [`LimitError::ForbiddenAllocation`](crate::LimitError::ForbiddenAllocation).
    pub fn evalexpr_noalloc(&mut self, expression: &Expr, env: &Env) -> Result<Value> {
        let old = self.allow_alloc;
        self.allow_alloc = false;
        let result = self.evalexpr(expression, env);
        self.allow_alloc = old;
        result
    }

    /// Calls `function`. A closure called from a formula shares the evaluation's restore
    /// cache; other callables go through [`Value::call`].
    fn call_value(&mut self, function: Value, arguments: &[Value], env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        if let Value::Func(callee) = &function {
            if let Function::User(closure) = callee.as_ref() {
                return self.call_closure(closure, arguments, env, cache);
            }
        }
        function.call(arguments, self, env)
    }

    /// Calls a closure in a call frame of its own: see [`call_user_function`](Self::call_user_function).
    pub(crate) fn call_closure(&mut self, closure: &Closure, arguments: &[Value], env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        // The name is only formatted if an error needs it.
        let name = CallName::User(closure.definition.parameters.clone());
        self.with_call_frame(name.clone(), |engine| engine.call_user_function(closure, arguments, env, &name, cache))
            .with_context(|| format!("Function call failed with {}", diagnostic_arguments(arguments)))
    }

    /// Calls the constructor of the registered object type `type_name`, as calling the type
    /// value `TypeName(args...)` does.
    ///
    /// # Errors
    ///
    /// [`RegistryError::UnregisteredType`](crate::RegistryError::UnregisteredType) when the engine does not know the type, and the
    /// constructor's own errors.
    pub(crate) fn construct(&mut self, type_path: &Namespace, arguments: &[Value], env: &Env) -> Result<Value> {
        let constructor = match self.registered_type(type_path) {
            Some(registered) => registered.constructor.clone(),
            None => return Err(Error::Registry(RegistryError::UnregisteredType(type_path.clone()))),
        };
        let name = CallName::Type(type_path.clone());
        let value = self
            .with_call_frame(name, |engine| constructor(arguments, engine, env))
            .with_context(|| format!("Constructing `{}` failed with {}", PathDisplay(type_path), diagnostic_arguments(arguments)))?;
        self.restore_cached(&value, &mut RestoreCache::default())
    }

    /// Reads `object.member`. An object's own members come first, then the methods its type
    /// registered; a registered type's static methods are members of the type value. Other
    /// values use [`Value::get_member`].
    fn member(&mut self, object: &Value, member: &Index, cache: &mut RestoreCache) -> Result<Value> {
        match object {
            Value::Obj(obj) => match obj.get_member(member.clone()) {
                Ok(value) => self.restore_cached(&value, cache),
                Err(error) if error.is_unknown_member() => self
                    .registered_method(obj.type_path(), member, false)
                    .ok_or(error),
                Err(error) => Err(error),
            },
            Value::Type(Type::Obj(type_path)) => self
                .registered_method(type_path, member, true)
                .ok_or_else(|| Error::unknown_member(member, object)),
            _ => object.get_member(member),
        }
    }

    /// Returns the method `member` registered by the object type `type_path`: an instance
    /// method, or a static method when `on_type`.
    fn registered_method(&self, type_path: &[NamespaceId], member: &Index, on_type: bool) -> Option<Value> {
        let Index::String(name) = member else {
            return None;
        };
        let registered = self.registered_type(type_path)?;
        let methods = if on_type { &registered.static_methods } else { &registered.methods };
        methods.get(name).cloned()
    }

    /// Calls `object.member(arguments)`. A member stored in the value (a dictionary entry, an
    /// object's own member) is called with the arguments alone; a method of the value's type
    /// also receives the value as its first argument.
    fn call_member(
        &mut self,
        object: Value,
        member: &Index,
        arguments: &[Value],
        env: &Env,
        cache: &mut RestoreCache,
    ) -> Result<Value> {
        let method = match &object {
            Value::Obj(obj) => match obj.get_member(member.clone()) {
                Ok(function) => {
                    let function = self.restore_cached(&function, cache)?;
                    return self.call_value(function, arguments, env, cache);
                }
                Err(error) if error.is_unknown_member() => self
                    .registered_method(obj.type_path(), member, false)
                    .ok_or(error)?,
                Err(error) => return Err(error),
            },
            Value::Type(Type::Obj(type_path)) => self
                .registered_method(type_path, member, true)
                .ok_or_else(|| Error::unknown_member(member, &object))?,
            Value::Dict { dict: entries, .. } => {
                if let Some(function) = entries.get(&Key(member.clone().into())) {
                    let function = function.clone();
                    return self.call_value(function, arguments, env, cache);
                }
                object.get_member(member)?
            }
            _ => {
                // A list element called by position, `functions.0(x)`, takes no receiver.
                if let Ok(function) = object.index(&member.clone().into()) {
                    return self.call_value(function, arguments, env, cache);
                }
                object.get_member(member)?
            }
        };
        if !self.allow_alloc && arguments.len() + 1 > INLINE_ARGUMENTS {
            return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                "Attempted to call a method with too many arguments to fit inline when allocations are not allowed",
            ))));
        }
        let mut method_arguments = Arguments::new();
        method_arguments.push(object);
        method_arguments.extend(arguments.iter().cloned());
        self.call_value(method, &method_arguments, env, cache)
    }

    /// Calls an indexed value, `object[index](args...)`. The receiver is not passed.
    fn call_index(
        &mut self,
        object: Value,
        index: &Value,
        arguments: &[Value],
        env: &Env,
        cache: &mut RestoreCache,
    ) -> Result<Value> {
        let function = object.index(index)?;
        self.call_value(function, arguments, env, cache)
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
        cache: &mut RestoreCache,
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
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                    "Attempted to call a function that reads `args` when allocations are not allowed",
                ))));
            }
            // can discard the result as we know "args" is a valid identifier.
            let _ = local_env.insert("args", Value::list(arguments.to_vec().into()));
        }
        // Each parameter binds in a frame of its own on top of `local_env`, so that calling a
        // function does not allocate.
        self.bind_parameters(parameters, arguments, &local_env, name, &mut |engine, env| {
            engine.evaluate_ast(&function.body, env, cache).with_context(|| {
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
    fn eval_let(&mut self, bindings: &[(BindingPattern, Expr)], body: &Expr, env: &Env, cache: &mut RestoreCache) -> Result<Value> {
        let Some(((pattern, value), rest)) = bindings.split_first() else {
            return self.evaluate_ast(body, env, cache).context("Evaluating the let body");
        };
        let value = self
            .evaluate_ast(value, env, cache)
            .with_context(|| format!("Evaluating binding `let {pattern}`"))?;
        let mut in_body = false;
        let result = self.bind_then(pattern, value, env, &mut |engine, env| {
            in_body = true;
            engine.eval_let(rest, body, env, cache)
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
                let Value::List { list: values, .. } = &value else {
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
                    return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                        "Attempted to capture `*rest` when allocations are not allowed",
                    ))));
                }
                let frame = Env::frame(env, name, Value::list(values[..extra].into()));
                self.bind_list_then(rest, &values[extra..], extra, &frame, then)
            }
            _ => self.bind_then(pattern, values[0].clone(), env, &mut |engine, env| {
                engine.bind_list_then(rest, &values[1..], extra, env, then)
            }),
        }
    }

    /// Charges the result of `+` and `*` on strings, lists and dictionaries before it is built.
    fn charge_binary(&mut self, operator: &BinaryOperator, left: &Value, right: &Value) -> std::result::Result<(), LimitError> {
        match (operator, left, right) {
            (BinaryOperator::Add, Value::String(_) | Value::Char(_), Value::String(_) | Value::Char(_)) => {
                let (mut left_buffer, mut right_buffer) = ([0; 4], [0; 4]);
                let left = left.as_text(&mut left_buffer).map_or(0, str::len);
                let right = right.as_text(&mut right_buffer).map_or(0, str::len);
                self.charge_alloc(left.saturating_add(right))
            }
            (BinaryOperator::Add, Value::List { list: a, .. }, Value::List { list: b, .. }) => {
                self.charge_items::<Value>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Add, Value::Dict { dict: a, .. }, Value::Dict { dict: b, .. }) => {
                self.charge_items::<(Key, Value, u64)>(a.len().saturating_add(b.len()))
            }
            (BinaryOperator::Multiply, Value::String(text), Value::Int(count))
            | (BinaryOperator::Multiply, Value::Int(count), Value::String(text)) if *count > 1 => {
                let count = usize::try_from(*count).unwrap_or(usize::MAX);
                self.charge_alloc(text.len().saturating_mul(count))
            },
            (BinaryOperator::Multiply, Value::Char(character), Value::Int(count))
            | (BinaryOperator::Multiply, Value::Int(count), Value::Char(character)) => {
                let count = usize::try_from(*count).unwrap_or(0);
                self.charge_alloc(character.len_utf8().saturating_mul(count))
            },
            (BinaryOperator::Multiply, Value::List { list: a, .. }, Value::Int(count))
            | (BinaryOperator::Multiply, Value::Int(count), Value::List { list: a, .. }) if *count > 1 => {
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
        cache: &mut RestoreCache,
    ) -> Result<Vec<Env<'a>>> {
        let iterable = self.evaluate_ast(&comprehension.iterable, env, cache)?;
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
                    Value::list(row.clone())
                };
                pattern.bind(value, &mut local_env)
                    .with_context(|| format!("Destructuring comprehension with {pattern}"))?;
                Ok(local_env)
            })
            .collect()
    }

    /// Finds a built-in by the name and type it was registered under: a global built-in when
    /// `ty` is `None`, otherwise a method or static method of `ty`, for an object type among
    /// the methods it registered.
    ///
    /// # Errors
    ///
    /// [`RegistryError::MissingBuiltin`](crate::RegistryError::MissingBuiltin) when no built-in has that name, and
    /// [`RegistryError::UnregisteredType`](crate::RegistryError::UnregisteredType) for an object type the engine does not know.
    pub(crate) fn find_builtin(&self, namespace: &Namespace, ty: Option<&Type>, name: &str) -> std::result::Result<Arc<BuiltinFn>, RegistryError> {
        let missing = |reason: &'static str| RegistryError::MissingBuiltin { namespace: namespace.clone(), name: name.into(), ty: ty.cloned(), reason };
        let registries: [Option<&IndexMap<Arc<str>, Value>>; 2] = match ty {
            None => {
                return match self.global(namespace, name) {
                    Some(Value::Func(function)) => match function.as_ref() {
                        Function::Builtin { func, .. } => Ok(func.clone()),
                        _ => Err(missing("the global with this name is not a built-in")),
                    },
                    _ => Err(missing("no global built-in has this name")),
                };
            }
            Some(Type::Obj(type_path)) => match self.registered_type(type_path) {
                Some(registered) => [Some(&registered.methods), Some(&registered.static_methods)],
                None => return Err(RegistryError::UnregisteredType(type_path.clone())),
            },
            Some(ty) => [ty.method_registry(), ty.static_method_registry()],
        };
        for registry in registries.into_iter().flatten() {
            if let Some(Value::Func(function)) = registry.get(name) {
                if let Function::Builtin { func, .. } = function.as_ref() {
                    return Ok(func.clone());
                }
            }
        }
        Err(missing("the type has no method with this name"))
    }
}
