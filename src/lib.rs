//! A small, sandboxed expression language for tabletop tools: dice, arithmetic, lists,
//! dictionaries, strings, functions and comprehensions.
//!
//! ```
//! use formulas::{Engine, Env, Value};
//!
//! // A seed makes dice rolls reproducible; `None` seeds from the OS.
//! let mut engine = Engine::new(Some(42));
//!
//! // Host values reach formulas through an environment.
//! let mut env = Env::new();
//! env.insert("level", Value::Int(3))?;
//!
//! let value = engine.evaluate("level * 2 + max(1, 4)", &env)?;
//! assert_eq!(value, Value::Int(10));
//!
//! // `2d6` is dice notation for `dice(2, 6)`.
//! let roll = engine.evaluate("2d6 + level", &env)?.to_i64()?;
//! assert!((5..=15).contains(&roll));
//!
//! // Text with `${...}` substitutions.
//! let text = engine.format("Level ${level + 1}".into(), &env)?;
//! assert_eq!(&*text, "Level 4");
//! # Ok::<(), formulas::Error>(())
//! ```
//!
//! The language is described in `syntax.typ` / `syntax.pdf` in the repository.
//!
//! # Overview
//!
//! - [`Engine`] evaluates and formats formulas. It owns the random number generator, the
//!   globals and the resource limits.
//! - [`Env`] holds variables. An environment refers to parent environments without
//!   copying them.
//! - [`Value`] is a formula value: null, bool, int, float, string, character, list,
//!   dictionary, function or type. Collections are reference-counted and immutable, so cloning a value
//!   is cheap.
//! - [`Error`] is the single error type. Errors gather context as they pass through calls;
//!   match on [`Error::without_context`] to reach the underlying variant.
//!
//! # Parsing once
//!
//! [`Engine::evaluate`] parses its source on every call. To evaluate a formula many times,
//! parse it once and evaluate the [`Expr`]:
//!
//! ```
//! # use formulas::{compile_expr, Engine, Env, Value};
//! let expr = compile_expr("price * quantity")?;
//! let mut engine = Engine::new(None);
//! let mut env = Env::new();
//! env.insert("price", Value::Int(12))?;
//! for quantity in 1..=3 {
//!     env.insert("quantity", Value::Int(quantity))?;
//!     assert_eq!(engine.evalexpr(&expr, &env)?, Value::Int(12 * quantity));
//! }
//! # Ok::<(), formulas::Error>(())
//! ```
//!
//! [`validate_formula_syntax`] checks syntax only, and [`parse_next`] parses the formula at
//! the start of a longer text.
//!
//! # Host functions
//!
//! A built-in is a Rust function with the signature of [`BuiltinFn`]. [`Value::func`] wraps
//! one; add it to an environment, and give the engine that environment as its globals:
//!
//! ```
//! # use formulas::{Engine, Env, Result, Value, GLOBAL_ENV};
//! fn double(args: &[Value], _: &mut Engine, _: &Env) -> Result<Value> {
//!     args[0].try_mul(&Value::Int(2))
//! }
//! let mut globals = Env::new();
//! let (name, value) = Value::func("double", double);
//! globals.insert(name, value)?;
//! // `GLOBAL_ENV` as parent keeps the standard built-ins.
//! let mut engine = Engine::new(None).with_globals(globals.with_parent(&GLOBAL_ENV));
//! assert_eq!(engine.evaluate("double(max(2, 4))", &Env::new())?, Value::Int(8));
//! # Ok::<(), formulas::Error>(())
//! ```
//!
//! A built-in that builds large values charges them first, with [`Engine::charge_alloc`]
//! or [`Engine::try_vec`]; one that loops without evaluating formula code counts its work
//! with [`Engine::charge_steps`].
//!
//! # Resource limits
//!
//! Formulas may come from users, so each evaluation is bounded:
//!
//! - call depth ([`Engine::with_max_rec`], 32 by default);
//! - memory ([`Engine::with_max_alloc`], disabled by default), checked before large values
//!   are built. It counts live memory when [`TrackingAllocator`] is the global allocator,
//!   and cumulative allocations otherwise;
//! - steps ([`Engine::with_max_steps`], disabled by default), against runaway loops.
//!
//! Collections are reserved with `try_reserve`, so an allocation the system refuses fails
//! with [`LimitError::AllocationFailed`], with or without a memory limit.
//! [`Engine::evalexpr_noalloc`] evaluates a parsed formula without any heap allocation.
//!
//! # Serialization
//!
//! [`Value`] implements serde through [`ValueSerializer`]; an [`Expr`] converts to and from
//! [`ExprSerializer`], which implements serde. Closures serialize with their captures, and
//! built-ins by name; a deserialized built-in resolves its name among the engine globals
//! when called.

pub(crate) mod builtins;
pub(crate) mod engine;
pub(crate) mod env;
pub(crate) mod parser;
pub(crate) mod utils;
pub(crate) mod values;
pub(crate) mod expr;
pub(crate) mod func;
pub(crate) mod obj;
pub(crate) mod restore;
pub(crate) mod namespace;
pub(crate) mod time;
pub(crate) mod err;
pub(crate) mod tracking;

pub use utils::{split_fmt_str, validate_formula_syntax, has_formula_substitution, parse_next, full_formula, fully_wrapped_formula, is_identifier, value_or_formula};
pub use func::{UserFunction, Closure, Function, FunctionSerializer, BuiltinFn};
pub use values::{Key, Value, Type, List, ListInner, Dict, DictInner, ValueSerializer, DictSerializer};
pub use parser::{UnaryOperator, BinaryOperator, Token, Tokenizer, Parser, is_reserved_binding, compile_expr, compile_fmt};
pub use expr::{Index, Expr, Comprehension, ExprSerializer};
pub use env::{BindingPattern, Env, EnvIterator};
pub use engine::{Engine};
pub use err::{Error, Result, Message, EvalError, LexError, SyntaxError, ArgumentCount, HostError, IdentifierError, ArithmeticError, LookupError, ConversionError, LimitError, ObjError, RegistryError};
pub use obj::{TypeObj, Obj, UnresolvedObj, ObjSerializer, Properties, Constructor, Resolver, Methods};
pub use builtins::{GLOBAL_ENV};
pub use namespace::{Namespace, NamespaceId, PathDisplay, parse_path, root, namespace_eq, namespace_eq_static};
pub use tracking::{TrackingAllocator, is_active as tracking_active};


#[cfg(test)]
mod tests;
