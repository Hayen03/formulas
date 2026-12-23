use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{engine::Engine, env::{BindingPattern, Env, format_patterns}, expr::{Expr, ExprSerializer, ReplaceJokerResult}, values::Value, err::Result};

/// Declares the parsed definition of one user-defined formula function.
///
/// When `parameters` is `Some`, calls must provide at least that many arguments and each
/// leading value is bound using the corresponding name or list pattern. Every call also exposes
/// the complete argument list through `args`. The body uses ordinary formula syntax and is
/// evaluated once per call in the closure environment extended with those bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct UserFunction {
    /// Ordered parameter patterns, or `None` when the function accepts any arity through `args`.
    pub(crate) parameters: Option<Arc<[BindingPattern]>>,
    /// Complete `${...}` formula resolved once for each call.
    pub(crate) body: Arc<Expr>,
    /// Whether the body reads `args`. Computed by [`FormulaFunction::new`], so that calls
    /// to the many functions that do not use it skip building the argument list.
    pub(crate) uses_args: bool,
}
/// Writes the function as formula source: `fn a, b -> body`, or `fn -> body` when it takes
/// its arguments only through `args`.
impl std::fmt::Display for UserFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(parameters) = &self.parameters {
            write!(f, "fn {} -> {}", format_patterns(parameters), self.body)
        } else {
            write!(f, "fn -> {}", self.body)
        }
    }
}

impl UserFunction {
    /// Creates a function definition from its parameter patterns and body.
    pub fn new(parameters: Option<Arc<[BindingPattern]>>, body: Arc<Expr>) -> Self {
        let mut bound = IndexSet::new();
        if let Some(parameters) = &parameters {
            for pattern in parameters.iter() {
                pattern.collect_names(&mut bound);
            }
        }
        let mut free = IndexSet::new();
        body.collect_free_variables(&bound, &mut free);
        Self {
            uses_args: free.contains("args"),
            parameters,
            body,
        }
    }

    pub fn get_params(&self) -> Option<Arc<[BindingPattern]>> {
        self.parameters.clone()
    }

    pub fn get_body(&self) -> Arc<Expr> {
        self.body.clone()
    }

    pub fn get_uses_args(&self) -> bool {
        self.uses_args
    }

    /// Returns a new `FormulaFunction` with all joker expressions replaced by the given `replacement`.
    /// The replacement is applied recursively to the body of the function.
    pub(crate) fn replace_joker(&self, replacement: &Expr) -> ReplaceJokerResult<Self> {
        let new_body = match self.body.replace_joker_inner(replacement) {
            ReplaceJokerResult::Replaced(expr) => expr,
            ReplaceJokerResult::Unchanged => return ReplaceJokerResult::Unchanged,
        };
        ReplaceJokerResult::Replaced(Self::new(self.parameters.clone(), Arc::new(new_body)))
    }
}

/// Serde-friendly mirror of [`FormulaFunction`]; the body is stored as an [`ExprSerializer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaFunctionSerializer {
    parameters: Option<Vec<BindingPattern>>,
    body: Box<ExprSerializer>,
}
/// Copies the function's parameters and converts its body.
impl From<&UserFunction> for FormulaFunctionSerializer {
    fn from(function: &UserFunction) -> Self {
        Self {
            parameters: function
                .parameters
                .as_ref()
                .map(|params| params.to_vec()),
            body: Box::new(ExprSerializer::from(function.body.as_ref())),
        }
    }
}
/// Rebuilds the function.
///
/// # Errors
///
/// Fails when the stored body is not a valid expression (see [`ExprSerializer`]).
impl TryFrom<FormulaFunctionSerializer> for UserFunction {
    type Error = crate::err::Error;
    fn try_from(serializer: FormulaFunctionSerializer) -> Result<Self, Self::Error> {
        Ok(Self::new(
            serializer.parameters.map(Arc::from),
            Arc::new((*serializer.body).try_into()?),
        ))
    }
}

/// Stores a function definition together with the lexical values captured when it was created.
///
/// Only referenced local values are captured. Engine globals remain dynamic and are
/// resolved at call time.
#[derive(Clone, Debug, PartialEq)]
pub struct Closure {
    /// Parsed function definition shared with the cached formula AST.
    pub definition: UserFunction,
    /// Free lexical bindings copied by value when the function expression was evaluated.
    pub captures: Arc<IndexMap<Arc<str>, Value>>,
}

/// Serde-friendly mirror of [`FormulaClosure`]: the definition and its captured values by name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaClosureSerializer {
    definition: FormulaFunctionSerializer,
    captures: IndexMap<String, Value>,
}
/// Copies the definition and every captured value.
impl From<&Closure> for FormulaClosureSerializer {
    fn from(closure: &Closure) -> Self {
        Self {
            definition: FormulaFunctionSerializer::from(&closure.definition),
            captures: closure
                .captures
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect(),
        }
    }
}
/// Rebuilds the closure.
///
/// # Errors
///
/// Fails when the stored definition is invalid.
impl TryFrom<FormulaClosureSerializer> for Closure {
    type Error = crate::err::Error;
    fn try_from(serializer: FormulaClosureSerializer) -> Result<Self, Self::Error> {
        Ok(Self {
            definition: serializer.definition.try_into()?,
            captures: Arc::from(
                serializer
                    .captures
                    .into_iter()
                    .map(|(key, value)| (Arc::from(key), value))
                    .collect::<IndexMap<_, _>>(),
            ),
        })
    }
}

impl Closure {
    /// Wraps a function definition that has no lexical creation environment.
    pub fn without_captures(definition: UserFunction) -> Self {
        Self {
            definition,
            captures: Arc::new(IndexMap::new()),
        }
    }
}
/// Writes the definition, preceded by its captures as `|name: value, ...|` when it has any.
impl std::fmt::Display for Closure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.captures.is_empty() {
            write!(f, "{}", self.definition)
        } else {
            write!(f, "|{}| {}",
                self.captures
                    .iter()
                    .map(|(key, value)| format!("{key}: {value}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                self.definition
            )
        }
    }
}

/// Signature of a built-in function.
///
/// It receives the already-evaluated arguments (for a method, the receiver comes first), the
/// engine (for randomness, limits and calling back into formulas) and the caller's
/// environment. It must be `Send + Sync` so that registries can be shared between threads.
pub type BuiltinFn = dyn Fn(&[Value], &mut Engine, &Env) -> Result<Value> + Send + Sync + 'static;

/// Callable formula value backed by either a lexical closure or a registered built-in.
#[derive(Clone)]
pub enum Function {
    /// A function written in the formula language, with its captured variables.
    User(Closure),
    /// A function implemented in Rust, with the name it is registered under. The name is what
    /// gets serialized and shown in errors.
    Builtin(Arc<str>, Arc<BuiltinFn>),
    /// A deserialized builtin with just the name it was registered under. Finds the associated builtin at runtime.
    Deferred(Arc<str>),
}
/// Writes `<closure source>` for user functions and `<builtin name>` for built-ins.
impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "<{}>", closure),
            Self::Builtin(name, _) | Self::Deferred(name) => write!(f, "<builtin {}>", name),
        }
    }
}

/// Like the derived `Debug`, except that built-ins show their name instead of a pointer.
impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "User({:?})", closure),
            Self::Builtin(name, _) | Self::Deferred(name) => write!(f, "Builtin({})", name),
        }
    }
}

/// User functions are equal when their definitions and captures are; built-ins when they
/// have the same name.
impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::User(left), Self::User(right)) => left == right,
            (Self::Builtin(keyl, _left), Self::Builtin(keyr, _right)) => keyl == keyr,
            (Self::Deferred(keyl), Self::Deferred(keyr)) => keyl == keyr,
            (Self::Builtin(keyl, _), Self::Deferred(keyr)) => keyl == keyr,
            (Self::Deferred(keyl), Self::Builtin(keyr, _)) => keyl == keyr,
            _ => false,
        }
    }
}

/// Serde-friendly mirror of [`Function`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FunctionSerializer {
    /// A user closure, stored in full.
    User(FormulaClosureSerializer),
    /// A built-in, stored by its registered name and looked up again when deserialized.
    Builtin(String),
}
/// Stores closures in full and built-ins by name.
impl From<&Function> for FunctionSerializer {
    fn from(function: &Function) -> Self {
        match function {
            Function::User(closure) => Self::User(FormulaClosureSerializer::from(closure)),
            Function::Builtin(name, _) => Self::Builtin(name.to_string()),
            Function::Deferred(name) => Self::Builtin(name.to_string()),
        }
    }
}
/// Rebuilds a function. A built-in is stored by name only, as [`Function::Deferred`]: it is
/// looked up in the engine's globals when it is called, and a name with no built-in fails
/// then, with [`Error::MissingBuiltin`].
///
/// # Errors
///
/// When a user function's body is not a valid expression.
impl TryFrom<FunctionSerializer> for Function {
    type Error = crate::err::Error;
    fn try_from(serializer: FunctionSerializer) -> Result<Self, Self::Error> {
        match serializer {
            FunctionSerializer::User(closure) => Ok(Self::User(closure.try_into()?)),
            FunctionSerializer::Builtin(name) => {
                Ok(Function::Deferred(Arc::from(name)))
            }
        }
    }
}

impl UserFunction {
    /// Returns the distinct free names referenced by this function, in source traversal order.
    pub(crate) fn free_variables(&self) -> IndexSet<Arc<str>> {
        let mut bound = IndexSet::new();
        bound.insert("args".into());
        if let Some(parameters) = &self.parameters {
            for pattern in parameters.iter() { pattern.collect_names(&mut bound); }
        }
        let mut free = IndexSet::new();
        self.body.collect_free_variables(&bound, &mut free);
        free
    }
}
