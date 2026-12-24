use indexmap::IndexSet;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{Error, Namespace, PathDisplay, env::{BindingPattern, format_patterns}, err::Result, func::{FormulaFunctionSerializer, UserFunction}, parser::{BinaryOperator, UnaryOperator}, values::{Type, Value, ValueSerializer}};

/// The member named after a dot in `value.member`: an identifier (`stats.hp`) or a
/// non-negative integer literal (`pair.0`).
#[derive(Clone, Debug, PartialEq)]
pub enum Index {
    /// A numeric member, `list.0`: indexes a list or string, or looks up an integer dictionary key.
    Int(i64),
    /// A named member, `dict.key`: looks up a string key, or a method of the value's type.
    String(Arc<str>),
}

/// Writes the member as it appears after the dot.
impl std::fmt::Display for Index {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Index::Int(i) => write!(f, "{}", i),
            Index::String(s) => write!(f, "{}", s),
        }
    }
}
/// A named member.
impl From<&str> for Index {
    fn from(s: &str) -> Self {
        Index::String(Arc::from(s))
    }
}
/// A named member.
impl From<String> for Index {
    fn from(s: String) -> Self {
        Index::String(Arc::from(s))
    }
}
/// A numeric member.
impl From<i64> for Index {
    fn from(i: i64) -> Self {
        Index::Int(i)
    }
}

impl From<Index> for Value {
    fn from(index: Index) -> Self {
        match index {
            Index::Int(i) => Value::Int(i),
            Index::String(s) => Value::String(s),
        }
    }
}

/// A node of a parsed formula.
///
/// Build one with [`compile_expr`](crate::compile_expr) or [`Parser`](crate::Parser), and
/// evaluate it with [`Engine::evalexpr`](crate::Engine::evalexpr). `Display` writes it back
/// as formula source.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A constant: number, string, boolean, `null`, or a value folded in by the host.
    Literal(Value),
    /// A name looked up in the environment when evaluated.
    Variable(Arc<str>),
    /// A path to a global or a type of a namespace, `a::b::c`, looked up in the engine when
    /// evaluated. `rooted` when written with a leading `::`, as in `::a::b` or `::max`: the
    /// path then skips local bindings. It holds at least one segment, and at least two when not
    /// rooted.
    Path {
        path: Namespace,
        rooted: bool,
    },
    /// An anonymous function, `fn ... -> ...`.
    Function(UserFunction),
    /// `let pattern = value, ... for body`: evaluates each binding in order (later bindings
    /// see earlier ones), then the body in the extended scope.
    Let {
        bindings: Arc<[(BindingPattern, Expr)]>,
        body: Arc<Expr>,
    },
    /// A list literal, `[a, b, c]`.
    List(Arc<[Expr]>),
    /// A dictionary literal, `{key: value, ...}`. Keys are expressions, evaluated in order.
    Dict(Arc<[(Expr, Expr)]>),
    /// `[value for pattern in iterable if filter]`.
    ListComprehension {
        value: Arc<Expr>,
        comprehension: Comprehension,
    },
    /// `{key: value for pattern in iterable if filter}`.
    DictComprehension {
        key: Arc<Expr>,
        value: Arc<Expr>,
        comprehension: Comprehension,
    },
    /// A prefix operator applied to an operand: `-x`, `not x`, `~x`, `+x`.
    Unary(UnaryOperator, Arc<Expr>),
    /// An infix operator. `and`, `or` and `??` short-circuit; the others evaluate both sides.
    Binary(Arc<Expr>, BinaryOperator, Arc<Expr>),
    /// A chain of comparisons such as `0 <= x < 10`, which means `0 <= x and x < 10` with each
    /// operand evaluated once and evaluation stopping at the first false comparison.
    CompareChain(Arc<Expr>, Arc<[(BinaryOperator, Expr)]>),
    /// `then_expression if condition else else_expression`. Only the chosen branch is evaluated.
    Ternary {
        then_expression: Arc<Expr>,
        condition: Arc<Expr>,
        else_expression: Arc<Expr>,
    },
    /// A call, `callee(arguments...)`. When the callee is a method looked up with `.`
    /// (`list.map(f)`), the receiver is passed as the first argument.
    Call(Arc<Expr>, Arc<[Expr]>),
    /// Member access with a dot, `value.member`. See [`Value::get_member`](crate::Value::get_member).
    Get(Arc<Expr>, Index),
    /// Indexing with brackets, `value[expression]`: list and string positions (negative ones
    /// count from the end) or dictionary keys of any type.
    Index(Arc<Expr>, Arc<Expr>),
    /// `value[start:end:step]`, with Python's slicing rules. Every part is optional.
    Slice {
        object: Arc<Expr>,
        start: Option<Arc<Expr>>,
        end: Option<Arc<Expr>>,
        step: Option<Arc<Expr>>,
    },
    /// `_` in expression position: a placeholder that [`Expr::replace_joker`] substitutes.
    /// Evaluating it directly is an error ([`Error::InvalidJoker`](crate::Error::InvalidJoker)).
    Joker,
}

/// Serde-friendly form of a dot member, used in [`ExprSerializer::Get`]: an integer
/// index or a member name.
#[derive(Debug, Clone, Serialize)]
pub enum AccessSerializer {
    Index(i64),
    Member(String),
}

/// Also reads the earlier format, where the member is a plain string. The parser makes
/// numeric members only for `value.0`, so a string of digits there is an index.
impl<'de> Deserialize<'de> for AccessSerializer {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        enum Tagged {
            Index(i64),
            Member(String),
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Legacy(String),
            Tagged(Tagged),
        }
        Ok(match Stored::deserialize(deserializer)? {
            Stored::Legacy(name) => match name.parse::<i64>() {
                Ok(index) if name.bytes().all(|b| b.is_ascii_digit()) => Self::Index(index),
                _ => Self::Member(name),
            },
            Stored::Tagged(Tagged::Index(index)) => Self::Index(index),
            Stored::Tagged(Tagged::Member(name)) => Self::Member(name),
        })
    }
}

/// Serde-friendly mirror of [`Expr`], used to save parsed formulas (for example closures
/// held in a value) and load them without parsing again.
///
/// Shared `Arc` children become boxes, and literals use [`ValueSerializer`](crate::ValueSerializer).
/// Each variant means the same as the [`Expr`] variant of the same name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExprSerializer {
    Literal(ValueSerializer),
    Variable(String),
    Path {
        path: Vec<String>,
        rooted: bool,
    },
    /// An anonymous function, `fn ... -> ...`.
    Function(FormulaFunctionSerializer),
    Let {
        bindings: Box<[(BindingPattern, ExprSerializer)]>,
        body: Box<ExprSerializer>,
    },
    List(Box<[ExprSerializer]>),
    Dict(Box<[(ExprSerializer, ExprSerializer)]>),
    ListComprehension {
        value: Box<ExprSerializer>,
        comprehension: ComprehensionSerializer,
    },
    DictComprehension {
        key: Box<ExprSerializer>,
        value: Box<ExprSerializer>,
        comprehension: ComprehensionSerializer,
    },
    Unary(UnaryOperator, Box<ExprSerializer>),
    Binary(Box<ExprSerializer>, BinaryOperator, Box<ExprSerializer>),
    CompareChain(Box<ExprSerializer>, Box<[(BinaryOperator, ExprSerializer)]>),
    Ternary {
        then_expression: Box<ExprSerializer>,
        condition: Box<ExprSerializer>,
        else_expression: Box<ExprSerializer>,
    },
    Call(Box<ExprSerializer>, Box<[ExprSerializer]>),
    Get(Box<ExprSerializer>, AccessSerializer),
    Index(Box<ExprSerializer>, Box<ExprSerializer>),
    Slice {
        object: Box<ExprSerializer>,
        start: Option<Box<ExprSerializer>>,
        end: Option<Box<ExprSerializer>>,
        step: Option<Box<ExprSerializer>>,
    },
    Joker,
}
/// Converts an expression tree, recursively. This copies the whole tree.
impl TryFrom<&Expr> for ExprSerializer {
    type Error = crate::err::Error;
    fn try_from(value: &Expr) -> Result<Self, Self::Error> {
        Ok(match value {
            Expr::Literal(val) => Self::Literal(ValueSerializer::try_from(val)?),
            Expr::Variable(name) => Self::Variable(name.to_string()),
            Expr::Path { path, rooted } => Self::Path { path: path.iter().map(|segment| segment.to_string()).collect(), rooted: *rooted },
            Expr::Function(func) => Self::Function(FormulaFunctionSerializer::try_from(func)?),
            Expr::Let { bindings, body } => Self::Let {
                bindings: bindings
                    .iter()
                    .map(|(name, value)| Ok::<_, Error>((name.clone(), ExprSerializer::try_from(value)?)))
                    .collect::<Result<_, _>>()?,
                body: Box::new(ExprSerializer::try_from(body.as_ref())?),
            },
            Expr::List(values) => Self::List(values.iter().map(|v| ExprSerializer::try_from(v)).collect::<Result<_, _>>()?),
            Expr::Dict(entries) => Self::Dict(
                entries
                    .iter()
                    .map(|(key, value)| Ok::<_, Error>((ExprSerializer::try_from(key)?, ExprSerializer::try_from(value)?)))
                    .collect::<Result<_, _>>()?,
            ),
            Expr::ListComprehension { value, comprehension } => Self::ListComprehension {
                value: Box::new(ExprSerializer::try_from(value.as_ref())?),
                comprehension: ComprehensionSerializer::try_from(comprehension)?,
            },
            Expr::DictComprehension { key, value, comprehension } => Self::DictComprehension {
                key: Box::new(ExprSerializer::try_from(key.as_ref())?),
                value: Box::new(ExprSerializer::try_from(value.as_ref())?),
                comprehension: ComprehensionSerializer::try_from(comprehension)?,
            },
            Expr::Unary(op, value) => Self::Unary(*op, Box::new(ExprSerializer::try_from(value.as_ref())?)),
            Expr::Binary(left, op, right) => Self::Binary(
                Box::new(ExprSerializer::try_from(left.as_ref())?),
                *op,
                Box::new(ExprSerializer::try_from(right.as_ref())?),
            ),
            Expr::CompareChain(first, comparisons) => Self::CompareChain(
                Box::new(ExprSerializer::try_from(first.as_ref())?),
                comparisons
                    .iter()
                    .map(|(op, value)| Ok::<_, Error>((*op, ExprSerializer::try_from(value)?)))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            ),
            Expr::Ternary { then_expression, condition, else_expression } => Self::Ternary {
                then_expression: Box::new(ExprSerializer::try_from(then_expression.as_ref())?),
                condition: Box::new(ExprSerializer::try_from(condition.as_ref())?),
                else_expression: Box::new(ExprSerializer::try_from(else_expression.as_ref())?),
            },
            Expr::Call(callee, arguments) => Self::Call(
                Box::new(ExprSerializer::try_from(callee.as_ref())?),
                arguments.iter().map(|arg| ExprSerializer::try_from(arg)).collect::<Result<_, _>>()?, 
            ),
            Expr::Get(object, key) => {
                let key = match key {
                    Index::Int(idx) => AccessSerializer::Index(*idx),
                    Index::String(name) => AccessSerializer::Member(name.to_string()),
                };
                Self::Get(Box::new(ExprSerializer::try_from(object.as_ref())?), key)
            },
            Expr::Index(object, index) => Self::Index(
                Box::new(ExprSerializer::try_from(object.as_ref())?),
                Box::new(ExprSerializer::try_from(index.as_ref())?),
            ),
            Expr::Slice { object, start, end, step } => Self::Slice {
                object: Box::new(ExprSerializer::try_from(object.as_ref())?),
                start: start.as_ref().map(|expr| Ok::<_, Error>(Box::new(ExprSerializer::try_from(expr.as_ref())?))).transpose()?,
                end: end.as_ref().map(|expr| Ok::<_, Error>(Box::new(ExprSerializer::try_from(expr.as_ref())?))).transpose()?,
                step: step.as_ref().map(|expr| Ok::<_, Error>(Box::new(ExprSerializer::try_from(expr.as_ref())?))).transpose()?,
            },
            Expr::Joker => Self::Joker,
        })
    }
}
/// Rebuilds an expression tree. A variable named `_` becomes [`Expr::Joker`].
///
/// # Errors
///
/// Fails when a literal holds a value that cannot be rebuilt (see
/// [`ValueSerializer`](crate::ValueSerializer)).
impl TryFrom<ExprSerializer> for Expr {
    type Error = crate::err::Error;
    fn try_from(value: ExprSerializer) -> Result<Self, Self::Error> {
        match value {
            ExprSerializer::Literal(val) => Ok(Self::Literal(Value::try_from(val)?)),
            ExprSerializer::Variable(name) if name == "_" => Ok(Self::Joker),
            ExprSerializer::Variable(name) if Type::from_name(&name).is_some() => {
                Ok(Self::Literal(Value::Type(Type::from_name(&name).unwrap())))
            }
            ExprSerializer::Variable(name) => Ok(Self::Variable(Arc::from(name))),
            ExprSerializer::Path { path, rooted } => {
                if path.is_empty() || (!rooted && path.len() < 2) {
                    return Err(Error::Misc { message: "A path needs two segments, or one after a leading `::`".into() });
                }
                Ok(Self::Path { path: path.into_iter().map(Arc::from).collect(), rooted })
            }
            ExprSerializer::Function(func) => Ok(Self::Function(UserFunction::try_from(func)?)),
            ExprSerializer::Let { bindings, body } => Ok(Self::Let {
                bindings: bindings
                    .into_vec()
                    .into_iter()
                    .map(|(name, value)| Ok::<_, Error>((name, Expr::try_from(value)?)))
                    .collect::<Result<Vec<_>, crate::err::Error>>()?
                    .into(),
                body: Arc::new(Expr::try_from(*body)?),
            }),
            ExprSerializer::List(values) => Ok(Self::List(values.into_vec().into_iter().map(Expr::try_from).collect::<Result<Vec<_>, _>>()?.into())),
            ExprSerializer::Dict(entries) => Ok(Self::Dict(
                entries
                    .into_vec()
                    .into_iter()
                    .map(|(key, value)| Ok::<_, Error>((Expr::try_from(key)?, Expr::try_from(value)?)))
                    .collect::<Result<Vec<(Expr, Expr)>, crate::err::Error>>()?
                    .into(),
            )),
            ExprSerializer::ListComprehension { value, comprehension } => Ok(Self::ListComprehension {
                value: Arc::new(Expr::try_from(*value)?),
                comprehension: Comprehension::try_from(comprehension)?,
            }),
            ExprSerializer::DictComprehension { key, value, comprehension } => Ok(Self::DictComprehension {
                key: Arc::new(Expr::try_from(*key)?),
                value: Arc::new(Expr::try_from(*value)?),
                comprehension: Comprehension::try_from(comprehension)?,
            }),
            ExprSerializer::Unary(op, value) => Ok(Self::Unary(op, Arc::new(Expr::try_from(*value)?))),
            ExprSerializer::Binary(left, op, right) => Ok(Self::Binary(
                Arc::new(Expr::try_from(*left)?),
                op,
                Arc::new(Expr::try_from(*right)?),
            )),
            ExprSerializer::CompareChain(first, comparisons) => Ok(Self::CompareChain(
                Arc::new(Expr::try_from(*first)?),
                comparisons
                    .into_vec()
                    .into_iter()
                    .map(|(op, value)| Ok::<_, Error>((op, Expr::try_from(value)?)))
                    .collect::<Result<Vec<_>, crate::err::Error>>()?
                    .into(),
            )),
            ExprSerializer::Ternary { then_expression, condition, else_expression } => Ok(Self::Ternary {
                then_expression: Arc::new(Expr::try_from(*then_expression)?),
                condition: Arc::new(Expr::try_from(*condition)?),
                else_expression: Arc::new(Expr::try_from(*else_expression)?),
            }),
            ExprSerializer::Call(callee, arguments) => Ok(Self::Call(
                Arc::new(Expr::try_from(*callee)?),
                arguments.into_vec().into_iter().map(Expr::try_from).collect::<Result<Vec<_>>>()?.into(),
            )),
            ExprSerializer::Get(object, key) => {
                let key = match key {
                    AccessSerializer::Member(name) => Index::String(name.into()),
                    AccessSerializer::Index(idx) => Index::Int(idx),
                };
                Ok(Self::Get(Arc::new(Expr::try_from(*object)?), key))
            },
            ExprSerializer::Index(object, index) => Ok(Self::Index(
                Arc::new(Expr::try_from(*object)?),
                Arc::new(Expr::try_from(*index)?),
            )),
            ExprSerializer::Slice { object, start, end, step } => Ok(Self::Slice {
                object: Arc::new(Self::try_from(*object)?),
                start: start.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
                end: end.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
                step: step.map(|expr| Self::try_from(*expr).map(Arc::new)).transpose()?,
            }),
            ExprSerializer::Joker => Ok(Self::Joker),
        }
    }
}

/// The loop clause shared by list and dictionary comprehensions:
/// `for targets in iterable if filter`.
#[derive(Clone, Debug, PartialEq)]
pub struct Comprehension {
    /// The loop variables, `x` or `k, v`, possibly destructuring patterns.
    pub(crate) targets: Arc<[BindingPattern]>,
    /// What is iterated over: a list, a dictionary or a string.
    pub(crate) iterable: Arc<Expr>,
    /// The optional `if` condition; rows for which it is falsy are skipped.
    pub(crate) filter: Option<Arc<Expr>>,
}

impl Comprehension {
    /// Returns a copy with every joker in the iterable and filter replaced by `replacement`.
    fn replace_joker(&self, replacement: &Expr) -> ReplaceJokerResult<Self> {
        let new_iterable = self.iterable.replace_joker_inner(replacement);
        let new_filter = self.filter.as_ref().map(|f| f.replace_joker_inner(replacement));
        match (new_iterable, new_filter) {
            (ReplaceJokerResult::Unchanged, None) | (ReplaceJokerResult::Unchanged, Some(ReplaceJokerResult::Unchanged)) => { ReplaceJokerResult::Unchanged },
            (ReplaceJokerResult::Replaced(new_iterable), None) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: None,
                })
            },
            (ReplaceJokerResult::Replaced(new_iterable), Some(ReplaceJokerResult::Replaced(new_filter))) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: Some(Arc::new(new_filter)),
                })
            }
            (ReplaceJokerResult::Unchanged, Some(ReplaceJokerResult::Replaced(new_filter))) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: self.iterable.clone(),
                    filter: Some(Arc::new(new_filter)),
                })
            }
            (ReplaceJokerResult::Replaced(new_iterable), Some(ReplaceJokerResult::Unchanged)) => {
                ReplaceJokerResult::Replaced(Self {
                    targets: self.targets.clone(),
                    iterable: Arc::new(new_iterable),
                    filter: self.filter.clone(),
                })
            }
        }
    }
}
/// Serde-friendly mirror of [`Comprehension`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComprehensionSerializer {
    targets: Box<[BindingPattern]>,
    iterable: Box<ExprSerializer>,
    filter: Option<Box<ExprSerializer>>,
}
/// Converts the clause and its expressions.
impl TryFrom<&Comprehension> for ComprehensionSerializer {
    type Error = Error;
    fn try_from(value: &Comprehension) -> Result<Self, Self::Error> {
        Ok(Self {
            targets: value.targets.iter().cloned().collect(),
            iterable: Box::new(ExprSerializer::try_from(value.iterable.as_ref())?),
            filter: value
                .filter
                .as_ref()
                .map(|expr| Ok::<_, Error>(Box::new(ExprSerializer::try_from(expr.as_ref())?)))
                .transpose()?,
        })
    }
}
/// Rebuilds the clause.
///
/// # Errors
///
/// Fails when one of its expressions cannot be rebuilt (see [`ExprSerializer`]).
impl TryFrom<ComprehensionSerializer> for Comprehension {
    type Error = crate::err::Error;
    fn try_from(value: ComprehensionSerializer) -> Result<Self, Self::Error> {
        Ok(Self {
            targets: value.targets.into(),
            iterable: Arc::new(Expr::try_from(*value.iterable)?),
            filter: value.filter.map(|expr| Ok::<Arc<Expr>, crate::err::Error>(Arc::new(Expr::try_from(*expr)?))).transpose()?,
        })
    }
}


/// Result of a joker replacement that avoids copying unchanged subtrees: only the path from
/// the root to a replaced joker is rebuilt, and every other subtree is shared.
pub(crate) enum ReplaceJokerResult<T> {
    /// At least one joker was replaced; this is the rebuilt node.
    Replaced(T),
    /// No joker in this subtree; the caller keeps (and shares) the original node.
    Unchanged,
}

impl Expr {
    /// Traverses an expression and records names not bound by its surrounding lexical scopes.
    pub(crate) fn collect_free_variables(
        &self,
        bound: &IndexSet<Arc<str>>,
        free: &mut IndexSet<Arc<str>>,
    ) {
        match self {
            Self::Literal(_) | Self::Path { .. } => {}
            Self::Variable(name) => {
                if name.as_ref() != "_" && Type::from_name(name).is_none() && !bound.contains(name) {
                    free.insert(name.clone());
                }
            }
            Self::Function(function) => {
                // Keep the outer scope visible while introducing the nested function's own
                // parameters. This lets an outer closure retain values needed only by a child.
                let mut nested_bound = bound.clone();
                nested_bound.insert("args".into());
                if let Some(parameters) = &function.parameters {
                    for pattern in parameters.iter() { pattern.collect_names(&mut nested_bound); }
                }
                function
                    .body
                    .collect_free_variables(&nested_bound, free);
            }
            Self::Let { bindings, body } => {
                let mut local_bound = bound.clone();
                for (name, value) in bindings.iter() {
                    value.collect_free_variables(&local_bound, free);
                    name.collect_names(&mut local_bound);
                }
                body.collect_free_variables(&local_bound, free);
            }
            Self::List(values) => {
                for value in values.iter() {
                    value.collect_free_variables(bound, free);
                }
            }
            Self::Dict(entries) => {
                for (key, value) in entries.iter() {
                    key.collect_free_variables(bound, free);
                    value.collect_free_variables(bound, free);
                }
            }
            Self::ListComprehension {
                value,
                comprehension,
            } => {
                comprehension
                    .iterable
                    .collect_free_variables(bound, free);
                let mut local_bound = bound.clone();
                for pattern in comprehension.targets.iter() {
                    pattern.collect_names(&mut local_bound);
                }
                if let Some(filter) = &comprehension.filter {
                    filter.collect_free_variables(&local_bound, free);
                }
                value.collect_free_variables(&local_bound, free);
            }
            Self::DictComprehension {
                key,
                value,
                comprehension,
            } => {
                comprehension
                    .iterable
                    .collect_free_variables(bound, free);
                let mut local_bound = bound.clone();
                for pattern in comprehension.targets.iter() {
                    pattern.collect_names(&mut local_bound);
                }
                if let Some(filter) = &comprehension.filter {
                    filter.collect_free_variables(&local_bound, free);
                }
                key.collect_free_variables(&local_bound, free);
                value.collect_free_variables(&local_bound, free);
            }
            Self::Unary(_, value) => value.collect_free_variables(bound, free),
            Self::Binary(left, _, right) => {
                left.collect_free_variables(bound, free);
                right.collect_free_variables(bound, free);
            }
            Self::CompareChain(first, comparisons) => {
                first.collect_free_variables(bound, free);
                for (_, value) in comparisons.iter() {
                    value.collect_free_variables(bound, free);
                }
            }
            Self::Ternary {
                then_expression,
                condition,
                else_expression,
            } => {
                then_expression.collect_free_variables(bound, free);
                condition.collect_free_variables(bound, free);
                else_expression.collect_free_variables(bound, free);
            }
            Self::Call(callee, arguments) => {
                callee.collect_free_variables(bound, free);
                for argument in arguments.iter() {
                    argument.collect_free_variables(bound, free);
                }
            }
            Self::Get(object, _) => object.collect_free_variables(bound, free),
            Self::Index(object, index) => {
                object.collect_free_variables(bound, free);
                index.collect_free_variables(bound, free);
            }
            Self::Slice { object, start, end, step } => {
                object.collect_free_variables(bound, free);
                for expr in [start, end, step].into_iter().flatten() {
                    expr.collect_free_variables(bound, free);
                }
            }
            Self::Joker => {},
        }
    }

    /// Returns a copy with every joker `_` replaced by `replacement`, in every
    /// sub-expression, function bodies and comprehension clauses included. Subtrees without a
    /// joker are shared with `self`.
    pub fn replace_joker(&self, replacement: &Self) -> Self {
        match self.replace_joker_inner(replacement) {
            ReplaceJokerResult::Replaced(expr) => expr,
            ReplaceJokerResult::Unchanged => self.clone(),
        }
    }
    /// Recursive worker of [`replace_joker`](Self::replace_joker). Function bodies and
    /// comprehension clauses are searched too.
    pub(crate) fn replace_joker_inner(&self, replacement: &Self) -> ReplaceJokerResult<Self> {
        match self {
            Self::Joker => {
                ReplaceJokerResult::Replaced(replacement.clone())
            }
            Expr::Literal(_) => {ReplaceJokerResult::Unchanged},
            Expr::Variable(var) if var.as_ref() == "_" => {
                ReplaceJokerResult::Replaced(replacement.clone())
            },
            Expr::Variable(_) | Expr::Path { .. } => { ReplaceJokerResult::Unchanged },
            Expr::Function(formula_function) => {
                let new_formula_function = formula_function.replace_joker(replacement);
                match new_formula_function {
                    ReplaceJokerResult::Replaced(new_formula_function) => ReplaceJokerResult::Replaced(Self::Function(new_formula_function)),
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                }
            },
            Expr::Let { bindings, body } => {
                let new_bindings: Vec<ReplaceJokerResult<Expr>> = bindings.iter().map(|(_, value)| value.replace_joker_inner(replacement)).collect();
                let binding_unchanged = new_bindings.iter().all(|value| matches!(value, ReplaceJokerResult::Unchanged));
                let new_body = body.replace_joker_inner(replacement);
                match (binding_unchanged, new_body) {
                    (true, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (true, ReplaceJokerResult::Replaced(new_body)) => ReplaceJokerResult::Replaced(Expr::Let { body: Arc::new(new_body), bindings: bindings.clone() }),
                    (false, new_body) => {
                        let replacement_bindings = new_bindings.into_iter().enumerate().map(|(index, value)| match value {
                            ReplaceJokerResult::Replaced(new_value) => (bindings[index].0.clone(), new_value),
                            ReplaceJokerResult::Unchanged => (bindings[index].0.clone(), bindings[index].1.clone()),
                        }).collect::<Arc<[(BindingPattern, Expr)]>>();
                        if let ReplaceJokerResult::Replaced(new_body) = new_body {
                            ReplaceJokerResult::Replaced(Expr::Let { body: Arc::new(new_body), bindings: replacement_bindings })
                        } else {
                            ReplaceJokerResult::Replaced(Expr::Let { body: body.clone(), bindings: replacement_bindings })
                        }
                    },
                }
            },
            Expr::List(exprs) => {
                let new_exprs: Vec<ReplaceJokerResult<Expr>> = exprs.iter().map(|expr| expr.replace_joker_inner(replacement)).collect();
                let unchanged = new_exprs.iter().all(|expr| matches!(expr, ReplaceJokerResult::Unchanged));
                if unchanged {
                    ReplaceJokerResult::Unchanged
                } else {
                    let replaced_exprs = new_exprs.into_iter().enumerate().map(|(index, expr)| match expr {
                        ReplaceJokerResult::Replaced(new_expr) => new_expr,
                        ReplaceJokerResult::Unchanged => exprs[index].clone(), // This line may need adjustment to correctly clone the original expression
                    }).collect::<Arc<[Expr]>>();
                    ReplaceJokerResult::Replaced(Expr::List(replaced_exprs))
                }
            },
            Expr::Dict(items) => {
                let new_items: Vec<(ReplaceJokerResult<Expr>, ReplaceJokerResult<Expr>)> = items.iter().map(|(key, value)| (key.replace_joker_inner(replacement), value.replace_joker_inner(replacement))).collect();
                let unchanged = new_items.iter().all(|(key, value)| matches!(key, ReplaceJokerResult::Unchanged) && matches!(value, ReplaceJokerResult::Unchanged));
                if unchanged {
                    ReplaceJokerResult::Unchanged
                } else {
                    let replaced_items = new_items.into_iter().enumerate().map(|(index, (key, value))| {
                        let key = match key {
                            ReplaceJokerResult::Replaced(new_key) => new_key,
                            ReplaceJokerResult::Unchanged => items[index].0.clone(),
                        };
                        let value = match value {
                            ReplaceJokerResult::Replaced(new_value) => new_value,
                            ReplaceJokerResult::Unchanged => items[index].1.clone(),
                        };
                        (key, value)
                    }).collect::<Arc<[(Expr, Expr)]>>();
                    ReplaceJokerResult::Replaced(Expr::Dict(replaced_items))
                }
            },
            Expr::ListComprehension { value, comprehension } => {
                let new_value = value.replace_joker_inner(replacement);
                let new_comprehension = comprehension.replace_joker(replacement);
                match (new_value, new_comprehension) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::ListComprehension { value: Arc::new(new_value), comprehension: new_comprehension }),
                }
            },
            Expr::DictComprehension { key, value, comprehension } => {
                let new_key = key.replace_joker_inner(replacement);
                let new_value = value.replace_joker_inner(replacement);
                let new_comprehension = comprehension.replace_joker(replacement);
                match (new_key, new_value, new_comprehension) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: key.clone(), value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: key.clone(), value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: key.clone(), value: Arc::new(new_value), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: Arc::new(new_key), value: value.clone(), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: Arc::new(new_key), value: value.clone(), comprehension: new_comprehension }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: Arc::new(new_key), value: Arc::new(new_value), comprehension: comprehension.clone() }),
                    (ReplaceJokerResult::Replaced(new_key), ReplaceJokerResult::Replaced(new_value), ReplaceJokerResult::Replaced(new_comprehension)) => ReplaceJokerResult::Replaced(Expr::DictComprehension { key: Arc::new(new_key), value: Arc::new(new_value), comprehension: new_comprehension }),
                }
            },
            Expr::Unary(unary_operator, expr) => {
                let new_expr = expr.replace_joker_inner(replacement);
                match new_expr {
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                    ReplaceJokerResult::Replaced(new_expr) => ReplaceJokerResult::Replaced(Expr::Unary(*unary_operator, Arc::new(new_expr))),
                }
            },
            Expr::Binary(expr, binary_operator, expr1) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_expr1 = expr1.replace_joker_inner(replacement);
                match (new_expr, new_expr1) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Replaced(new_expr1)) => ReplaceJokerResult::Replaced(Expr::Binary(expr.clone(), *binary_operator, Arc::new(new_expr1))),
                    (ReplaceJokerResult::Replaced(new_expr), ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Replaced(Expr::Binary(Arc::new(new_expr), *binary_operator, expr1.clone())),
                    (ReplaceJokerResult::Replaced(new_expr), ReplaceJokerResult::Replaced(new_expr1)) => ReplaceJokerResult::Replaced(Expr::Binary(Arc::new(new_expr), *binary_operator, Arc::new(new_expr1))),
                }
            },
            Expr::CompareChain(expr, items) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_items: Vec<(BinaryOperator, ReplaceJokerResult<Expr>)> = items.iter().map(|(op, e)| (*op, e.replace_joker_inner(replacement))).collect();
                let items_unchanged = new_items.iter().all(|(_, e)| matches!(e, ReplaceJokerResult::Unchanged));
                match (new_expr, items_unchanged) {
                    (ReplaceJokerResult::Unchanged, true) => ReplaceJokerResult::Unchanged,
                    (ReplaceJokerResult::Replaced(new_expr), true) => ReplaceJokerResult::Replaced(Self::CompareChain(Arc::new(new_expr), items.clone())),
                    (new_expr, false) => {
                        let replaced_items = new_items.into_iter().enumerate().map(|(i, (op, e))| {
                            match e {
                                ReplaceJokerResult::Unchanged => (op, items[i].1.clone()),
                                ReplaceJokerResult::Replaced(new_e) => (op, new_e),
                            }
                        }).collect();
                        if let ReplaceJokerResult::Replaced(new_expr) = new_expr {
                            ReplaceJokerResult::Replaced(Self::CompareChain(Arc::new(new_expr), replaced_items))
                        } else {
                            ReplaceJokerResult::Replaced(Self::CompareChain(expr.clone(), replaced_items))
                        }
                    },
                }
            },
            Expr::Ternary { then_expression, condition, else_expression } => {
                let new_then_expression = then_expression.replace_joker_inner(replacement);
                let new_condition = condition.replace_joker_inner(replacement);
                let new_else_expression = else_expression.replace_joker_inner(replacement);
                match (new_then_expression, new_condition, new_else_expression) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (new_then, new_cond, new_else) => {
                        let then_expression = match new_then {
                            ReplaceJokerResult::Unchanged => then_expression.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let condition = match new_cond {
                            ReplaceJokerResult::Unchanged => condition.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let else_expression = match new_else {
                            ReplaceJokerResult::Unchanged => else_expression.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        ReplaceJokerResult::Replaced(Self::Ternary { then_expression, condition, else_expression })
                    }
                }
            },
            Expr::Call(expr, args) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_args: Vec<ReplaceJokerResult<Expr>> = args.iter().map(|e| e.replace_joker_inner(replacement)).collect();
                let args_unchanged = new_args.iter().all(|e| matches!(e, ReplaceJokerResult::Unchanged));
                match (new_expr, args_unchanged) {
                    (ReplaceJokerResult::Unchanged, true) => ReplaceJokerResult::Unchanged,
                    (new_expr, args_unchanged) => {
                        let expr = match new_expr {
                            ReplaceJokerResult::Unchanged => expr.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let args: Arc<[Expr]> = if args_unchanged {
                            args.clone()
                        } else {
                            new_args.into_iter().enumerate().map(|(i, a)| match a {
                            ReplaceJokerResult::Unchanged => args[i].clone(),
                            ReplaceJokerResult::Replaced(e) => e,
                            }).collect()
                        };
                        ReplaceJokerResult::Replaced(Self::Call(expr, args))
                    }
                }
            },
            Expr::Get(expr, index) => {
                let new_expr = expr.replace_joker_inner(replacement);
                match new_expr {
                    ReplaceJokerResult::Unchanged => ReplaceJokerResult::Unchanged,
                    ReplaceJokerResult::Replaced(e) => ReplaceJokerResult::Replaced(Self::Get(Arc::new(e), index.clone())),
                }
            },
            Expr::Index(expr, idx) => {
                let new_expr = expr.replace_joker_inner(replacement);
                let new_idx = idx.replace_joker_inner(replacement);
                match (new_expr, new_idx) {
                    (ReplaceJokerResult::Unchanged, ReplaceJokerResult::Unchanged) => ReplaceJokerResult::Unchanged,
                    (new_expr, new_idx) => {
                        let expr = match new_expr {
                            ReplaceJokerResult::Unchanged => expr.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        let idx = match new_idx {
                            ReplaceJokerResult::Unchanged => idx.clone(),
                            ReplaceJokerResult::Replaced(e) => Arc::new(e),
                        };
                        ReplaceJokerResult::Replaced(Self::Index(expr, idx))
                    }
                }
            },
            Expr::Slice { object, start, end, step } => {
                let new_object = object.replace_joker_inner(replacement);
                let new_start = start.as_ref().map(|s| s.replace_joker_inner(replacement));
                let new_end = end.as_ref().map(|e| e.replace_joker_inner(replacement));
                let new_step = step.as_ref().map(|s| s.replace_joker_inner(replacement));
                let start_unchanged = new_start.as_ref().is_none_or(|s| matches!(s, ReplaceJokerResult::Unchanged));
                let end_unchanged = new_end.as_ref().is_none_or(|e| matches!(e, ReplaceJokerResult::Unchanged));
                let step_unchanged = new_step.as_ref().is_none_or(|s| matches!(s, ReplaceJokerResult::Unchanged));
                let object_unchanged = matches!(new_object, ReplaceJokerResult::Unchanged);
                let unchanged = object_unchanged && start_unchanged && end_unchanged && step_unchanged;
                if unchanged {
                    return ReplaceJokerResult::Unchanged;
                }
                let object = match new_object {
                    ReplaceJokerResult::Unchanged => object.clone(),
                    ReplaceJokerResult::Replaced(e) => Arc::new(e),
                };
                let start = match new_start {
                    Some(ReplaceJokerResult::Unchanged) => start.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                let end = match new_end {
                    Some(ReplaceJokerResult::Unchanged) => end.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                let step = match new_step {
                    Some(ReplaceJokerResult::Unchanged) => step.clone(),
                    Some(ReplaceJokerResult::Replaced(e)) => Some(Arc::new(e)),
                    None => None,
                };
                ReplaceJokerResult::Replaced(Self::Slice { object, start, end, step })
            },
        }
    }

    /// Returns `false` when a literal of the tree holds an unresolved value (see
    /// [`Value::is_resolved`]). Walks the tree, except for function bodies, whose flag is
    /// computed when the function is built.
    pub fn is_resolved(&self) -> bool {
        match self {
            Expr::Literal(value) => value.is_resolved(),
            Expr::Variable(_) | Expr::Path { .. } => true,
            Expr::Function(user_function) => user_function.is_resolved(),
            Expr::Let { bindings, body } => {
                bindings.iter().all(|(_, value)| value.is_resolved()) && body.is_resolved()
            },
            Expr::List(exprs) => exprs.iter().all(|expr| expr.is_resolved()),
            Expr::Dict(items) => items.iter().all(|(key, value)| key.is_resolved() && value.is_resolved()),
            Expr::ListComprehension { value, comprehension } => value.is_resolved() && comprehension.iterable.is_resolved() && comprehension.filter.as_ref().map_or(true, |f| f.is_resolved()),
            Expr::DictComprehension { key, value, comprehension } => key.is_resolved() && value.is_resolved() && comprehension.iterable.is_resolved() && comprehension.filter.as_ref().map_or(true, |f| f.is_resolved()),
            Expr::Unary(_unary_operator, expr) => expr.is_resolved(),
            Expr::Binary(expr, _binary_operator, expr1) => expr.is_resolved() && expr1.is_resolved(),
            Expr::CompareChain(expr, items) => expr.is_resolved() && items.iter().all(|(_op, e)| e.is_resolved()),
            Expr::Ternary { then_expression, condition, else_expression } => then_expression.is_resolved() && condition.is_resolved() && else_expression.is_resolved(),
            Expr::Call(expr, exprs) => expr.is_resolved() && exprs.iter().all(|e| e.is_resolved()),
            Expr::Get(expr, _index) => expr.is_resolved(),
            Expr::Index(expr, expr1) => expr.is_resolved() && expr1.is_resolved(),
            Expr::Slice { object, start, end, step } => object.is_resolved() && start.as_ref().map_or(true, |s| s.is_resolved()) && end.as_ref().map_or(true, |e| e.is_resolved()) && step.as_ref().map_or(true, |s| s.is_resolved()),
            Expr::Joker => true,
        }
    }

}

/// Writes an index or a slice bound. Directly inside brackets `::` separates slice bounds, so
/// a path there is written in parentheses.
struct BracketPart<'a>(&'a Expr);

impl std::fmt::Display for BracketPart<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Expr::Path { .. } | Expr::Literal(Value::Type(Type::Obj(_))) => write!(f, "({})", self.0),
            expression => write!(f, "{expression}"),
        }
    }
}

impl std::fmt::Display for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Literal(val) => write!(f, "{val}"),
            Self::Variable(name) => write!(f, "{name}"),
            Self::Path { path, rooted } => write!(f, "{}{}", if *rooted { "::" } else { "" }, PathDisplay(path)),
            Self::Function(func) => write!(f, "fn {} -> ({})", func.parameters.as_ref().map_or("".to_string(), |params| format_patterns(params)), func.body),
            Self::Let {bindings, body} => {
                write!(f, "let {} for ({})",
                    bindings.iter().map(|(name, value)| format!("{name} = {value}")).collect::<Vec<_>>().join(", "),
                    body
                )
            },
            Self::List(values) => {
                write!(f, "[{}]", values.iter().map(|value| format!("{value}")).collect::<Vec<_>>().join(", "))
            }
            Self::Dict(entries) => {
                write!(f, "{{{}}}", entries.iter().map(|(key, value)| format!("{key}: {value}")).collect::<Vec<_>>().join(", "))
            },
            Self::ListComprehension { value, comprehension } => {
                write!(f, "[({}) for {} in ({}){}]",
                    value,
                    format_patterns(&comprehension.targets),
                    comprehension.iterable,
                    if let Some(filter) = &comprehension.filter {
                        format!(" if ({filter})")
                    } else {
                        "".to_string()
                    }
                )
            },
            Self::DictComprehension { key, value, comprehension } => {
                write!(f, "{{({}): ({}) for {} in ({}){}}}",
                    key,
                    value,
                    format_patterns(&comprehension.targets),
                    comprehension.iterable,
                    if let Some(filter) = &comprehension.filter {
                        format!(" if ({filter})")
                    } else {
                        "".to_string()
                    }
                )
            },
            Self::Unary(op, value) => {
                let op_str = match op {
                    UnaryOperator::Positive => "+",
                    UnaryOperator::Negative => "-",
                    UnaryOperator::Not => "!",
                    UnaryOperator::BitwiseNot => "~",
                };
                write!(f, "{op_str}({value})")
            },
            Self::Binary(left, op, right) => {
                let op_str = op.symbol();
                write!(f, "({left}) {op_str} ({right})")
            },
            Self::CompareChain(first, comparisons) => {
                write!(f, "({first})")?;
                for (op, value) in comparisons.iter() {
                    let op_str = op.symbol();
                    write!(f, " {op_str} ({value})")?;
                }
                Ok(())
            },
            Self::Ternary { then_expression, condition, else_expression } => {
                write!(f, "({then_expression}) if ({condition}) else ({else_expression})")
            },
            Self::Call(callee, arguments) => {
                write!(f, "({callee})({})", arguments.iter().map(|arg| format!("{arg}")).collect::<Vec<_>>().join(", "))
            },
            Self::Get(object, property) => {
                write!(f, "({object}).{property}")
            },
            Self::Index(object, index) => {
                write!(f, "({object})[{}]", BracketPart(index))
            },
            Self::Slice { object, start, end, step } => {
                write!(f, "({object})[")?;
                if let Some(start) = start { write!(f, "{}", BracketPart(start))?; }
                write!(f, ":")?;
                if let Some(end) = end { write!(f, "{}", BracketPart(end))?; }
                if let Some(step) = step { write!(f, ":{}", BracketPart(step))?; }
                write!(f, "]")
            },
            Self::Joker => {
                write!(f, "_")
            }
        }
    }
}
