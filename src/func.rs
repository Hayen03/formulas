use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{Namespace, NamespaceId, PathDisplay, Type, engine::Engine, env::{BindingPattern, Env, format_patterns}, err::Result, expr::{Expr, ExprSerializer, ReplaceJokerResult}, values::Value};

/// The parsed definition of a user-defined function, `fn a, b -> body`.
///
/// With `parameters`, a call takes at least that many arguments and binds the leading ones
/// to the patterns. Every call also binds the complete argument list to `args`. The body is
/// evaluated once per call, in the closure's environment extended with those bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct UserFunction {
    /// Ordered parameter patterns, or `None` for `fn -> body`, which reads its arguments
    /// through `args`.
    pub(crate) parameters: Option<Arc<[BindingPattern]>>,
    /// The expression evaluated by each call.
    pub(crate) body: Arc<Expr>,
    /// Whether the body reads `args`. Computed by [`UserFunction::new`], so that calls to
    /// functions that ignore it skip building the argument list.
    pub(crate) uses_args: bool,
    /// Whether a literal of the body holds an unresolved value. Computed by
    /// [`UserFunction::new`].
    pub(crate) unresolved: bool,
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
            unresolved: !body.is_resolved(),
            parameters,
            body,
        }
    }

    /// Returns `false` when a literal of the body holds an unresolved value. O(1).
    pub fn is_resolved(&self) -> bool {
        !self.unresolved
    }

    /// Returns the parameter patterns, or `None` for `fn -> body`.
    pub fn get_params(&self) -> Option<Arc<[BindingPattern]>> {
        self.parameters.clone()
    }

    /// Returns the body expression.
    pub fn get_body(&self) -> Arc<Expr> {
        self.body.clone()
    }

    /// Returns whether the body reads `args`.
    pub fn get_uses_args(&self) -> bool {
        self.uses_args
    }

    /// Returns a copy with every joker in the body replaced by `replacement`.
    pub(crate) fn replace_joker(&self, replacement: &Expr) -> ReplaceJokerResult<Self> {
        let new_body = match self.body.replace_joker_inner(replacement) {
            ReplaceJokerResult::Replaced(expr) => expr,
            ReplaceJokerResult::Unchanged => return ReplaceJokerResult::Unchanged,
        };
        ReplaceJokerResult::Replaced(Self::new(self.parameters.clone(), Arc::new(new_body)))
    }
}

/// Serde-friendly mirror of [`UserFunction`]; the body is stored as an [`ExprSerializer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaFunctionSerializer {
    parameters: Option<Vec<BindingPattern>>,
    body: Box<ExprSerializer>,
}
/// Copies the function's parameters and converts its body.
impl TryFrom<&UserFunction> for FormulaFunctionSerializer {
    type Error = crate::err::Error;
    fn try_from(function: &UserFunction) -> Result<Self, crate::err::Error> {
        Ok(Self {
            parameters: function
                .parameters
                .as_ref()
                .map(|params| params.to_vec()),
            body: Box::new(ExprSerializer::try_from(function.body.as_ref())?),
        })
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

/// A function definition with the local values it captured when it was created.
///
/// A closure captures the local values its body references. Engine globals stay dynamic:
/// they are looked up when the closure runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Closure {
    /// The function definition, shared with the parsed formula it comes from.
    pub definition: UserFunction,
    /// Captured local bindings, copied by value when the `fn` expression was evaluated.
    pub captures: Arc<IndexMap<Arc<str>, Value>>,
}

/// Serde-friendly mirror of [`Closure`]: the definition and its captured values by name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaClosureSerializer {
    definition: FormulaFunctionSerializer,
    captures: IndexMap<String, Value>,
}
/// Copies the definition and every captured value.
impl TryFrom<&Closure> for FormulaClosureSerializer {
    type Error = crate::err::Error;
    fn try_from(closure: &Closure) -> Result<Self, Self::Error> {
        Ok(Self {
            definition: FormulaFunctionSerializer::try_from(&closure.definition)?,
            captures: closure
                .captures
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect(),
        })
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
    /// Returns `false` when the body or a captured value is unresolved. Checks the flag of
    /// each capture.
    pub fn is_resolved(&self) -> bool {
        self.definition.is_resolved() && self.captures.values().all(Value::is_resolved)
    }

    /// Wraps a function definition with no captures.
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
/// It receives the evaluated arguments (for a method, the receiver comes first), the engine
/// (for randomness, limits and calls back into formulas) and the caller's environment. It
/// is `Send + Sync`, so registries can be shared between threads.
pub type BuiltinFn = dyn Fn(&[Value], &mut Engine, &Env) -> Result<Value> + Send + Sync + 'static;

/// A callable formula value: a user closure or a Rust built-in.
#[derive(Clone)]
pub enum Function {
    /// A function written in the formula language, with its captured variables.
    User(Closure),
    /// A function implemented in Rust, with the namespace and name it is registered under and
    /// the type it is a method of (`None` for a global). A method has the root namespace: its
    /// type's path holds the type's namespace. All three are serialized; they are shown in
    /// errors.
    Builtin {
        namespace: Namespace,
        name: Arc<str>, 
        ty: Option<Type>,
        func: Arc<BuiltinFn>,
    },
    /// A deserialized built-in: its registered namespace and name, and the type it is a method
    /// of (`None` for a global). Evaluation resolves it as it reads it, among the engine globals
    /// of `namespace` or the methods of `ty`, and fails with
    /// [`RegistryError::MissingBuiltin`](crate::RegistryError::MissingBuiltin) when nothing has
    /// that name.
    Deferred {
        namespace: Namespace,
        name: Arc<str>,
        ty: Option<Type>,
    },
}
impl Function {
    /// Returns `false` for a deserialized built-in ([`Function::Deferred`]) and for a closure
    /// holding an unresolved value.
    pub fn is_resolved(&self) -> bool {
        match self {
            Self::User(closure) => closure.is_resolved(),
            Self::Builtin { .. } => true,
            Self::Deferred { .. } => false,
        }
    }
}

/// Writes a built-in's name as formulas reach it: `name`, `namespace::name` for a global in a
/// namespace, and `type.name` for a method.
pub(crate) fn write_builtin_name(f: &mut std::fmt::Formatter<'_>, namespace: &[NamespaceId], ty: Option<&Type>, name: &str) -> std::fmt::Result {
    if let Some(ty) = ty {
        write!(f, "{ty}.")?;
    } else if !namespace.is_empty() {
        write!(f, "{}::", PathDisplay(namespace))?;
    }
    f.write_str(name)
}

/// Displays a built-in's name with [`write_builtin_name`].
pub(crate) struct BuiltinName<'a>(pub &'a [NamespaceId], pub Option<&'a Type>, pub &'a str);

impl std::fmt::Display for BuiltinName<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write_builtin_name(f, self.0, self.1, self.2)
    }
}

/// Writes `<closure source>` for user functions and `<builtin name>` for built-ins.
impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "<{}>", closure),
            Self::Builtin { namespace, name, ty, .. } | Self::Deferred { namespace, name, ty, .. } => {
                f.write_str("<builtin ")?;
                write_builtin_name(f, namespace, ty.as_ref(), name)?;
                f.write_str(">")
            },
        }
    }
}

/// Like a derived `Debug`, with built-ins shown by name.
impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(closure) => write!(f, "<closure {:?}>", closure),
            Self::Builtin { namespace, name, ty, .. } | Self::Deferred { namespace, name, ty, .. } => {
                f.write_str("<builtin ")?;
                write_builtin_name(f, namespace, ty.as_ref(), name)?;
                f.write_str(">")
            },
        }
    }
}

/// User functions are equal when their definitions and captures are; built-ins when they
/// have the same namespace, name and type.
impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::User(left), Self::User(right)) => left == right,
            (
                Self::Builtin { namespace: nsl, name: keyl, ty: tyl, .. } | Self::Deferred { namespace: nsl, name: keyl, ty: tyl },
                Self::Builtin { namespace: nsr, name: keyr, ty: tyr, .. } | Self::Deferred { namespace: nsr, name: keyr, ty: tyr },
            ) => keyl == keyr && tyl == tyr && nsl == nsr,
            _ => false,
        }
    }
}

/// Serde-friendly mirror of [`Function`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FunctionSerializer {
    /// A user closure, stored in full.
    User(FormulaClosureSerializer),
    /// A built-in, stored by its registered namespace and name.
    Builtin {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        namespace: Vec<String>,
        name: String,
        ty: Option<Type>,
    },
}
/// Stores closures in full and built-ins by name.
impl TryFrom<&Function> for FunctionSerializer {
    type Error = crate::err::Error;
    fn try_from(function: &Function) -> Result<Self, Self::Error> {
        Ok(match function {
            Function::User(closure) => Self::User(FormulaClosureSerializer::try_from(closure)?),
            Function::Builtin { namespace, name, ty, .. } | Function::Deferred { namespace, name, ty } => Self::Builtin {
                namespace: namespace.iter().map(|segment| segment.to_string()).collect(),
                name: name.to_string(),
                ty: ty.clone(),
            },
        })
    }
}
/// Rebuilds a function. A built-in becomes a [`Function::Deferred`] holding its namespace and
/// name.
///
/// # Errors
///
/// Fails when a user function's body is not a valid expression.
impl TryFrom<FunctionSerializer> for Function {
    type Error = crate::err::Error;
    fn try_from(serializer: FunctionSerializer) -> Result<Self, Self::Error> {
        match serializer {
            FunctionSerializer::User(closure) => Ok(Self::User(closure.try_into()?)),
            FunctionSerializer::Builtin { namespace, name, ty } => {
                let namespace = if namespace.is_empty() { crate::root() } else { namespace.into_iter().map(Arc::from).collect() };
                Ok(Function::Deferred { namespace, name: Arc::from(name), ty })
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
