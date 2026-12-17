//! A small, sandboxed expression language for tabletop tools: dice, arithmetic, lists,
//! dictionaries, strings, functions and comprehensions.
//!
//! ```
//! use formulas::{Env, EvalValue, FormulaEngine};
//!
//! // A seed makes dice rolls reproducible; `None` seeds from the OS.
//! let mut engine = FormulaEngine::new(Some(42));
//!
//! // Host values are passed in through an environment.
//! let mut env = Env::new();
//! env.insert("level", EvalValue::Int(3));
//!
//! let value = engine.evaluate("level * 2 + max(1, 4)", &env).unwrap();
//! assert_eq!(value, EvalValue::Int(10));
//!
//! // `2d6` is dice notation for `dice(2, 6)`.
//! let roll = engine.evaluate("2d6 + level", &env).unwrap().to_i64().unwrap();
//! assert!((5..=15).contains(&roll));
//!
//! // Text with `${...}` substitutions.
//! let text = engine.format("Level ${level + 1}".into(), &env).unwrap();
//! assert_eq!(&*text, "Level 4");
//! ```
//!
//! # Overview
//!
//! - [`FormulaEngine`] parses (with a cache), evaluates and formats. It owns the random
//!   number generator, the global functions and the resource limits.
//! - [`Env`] holds variables. Environments chain to parents without copying them.
//! - [`EvalValue`] is a formula value: null, bool, int, float, string, list, dictionary,
//!   function or type. Collections are reference-counted, so cloning a value is cheap.
//! - [`builtins`] contains every built-in function and method; [`builtins::GLOBAL_ENV`]
//!   is the default set of globals.
//! - [`err::Error`] is the single error type, with typed variants that hosts can match
//!   on through [`Error::without_context`].
//!
//! The language itself is described in `syntax.typ` / `syntax.pdf` in the repository.
//!
//! # Resource limits
//!
//! Formulas may come from users, so each evaluation is bounded:
//!
//! - a call depth limit ([`FormulaEngine::with_max_rec`]);
//! - a memory limit ([`FormulaEngine::with_max_alloc`]), checked before large values are
//!   built. It counts live memory when [`TrackingAllocator`] is the host's global
//!   allocator, and cumulative allocations otherwise;
//! - a step limit ([`FormulaEngine::with_max_steps`]) against runaway loops.
//!
//! The memory and step limits can each be turned off with `None`. Even then, an
//! allocation the system refuses returns [`Error::AllocationFailed`] instead of aborting
//! the process.

mod formula;
pub mod err;
pub mod tracking;

pub use self::formula::*;
pub use self::err::{Error, Result};
pub use self::tracking::TrackingAllocator;

#[cfg(test)]
mod tests;
