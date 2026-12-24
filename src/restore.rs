//! Restoring deserialized values: objects rebuilt by their registered type, built-ins looked
//! up by name.
//!
//! Deserialization runs without an engine, so it leaves two kinds of values unresolved: an
//! object stays an [`UnresolvedObj`] holding its type name and properties, and a built-in a
//! [`Function::Deferred`] holding its name. Lists, dictionaries and closures record whether
//! they hold such a value ([`Value::is_resolved`]), so checking costs O(1).
//!
//! Evaluation restores values as they enter it: literals of the parsed formula, variables read
//! from an environment, and results of host built-ins. Everything an evaluation computes with
//! is therefore resolved. A [`RestoreCache`] remembers what one evaluation restored, so a value
//! read many times is rebuilt once.

use crate::err::{LimitError, ObjError, RegistryError};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::sync::Arc;

use crate::engine::Engine;
use crate::env::Env;
use crate::err::{Error, Result, ResultContext};
use crate::expr::{Comprehension, Expr};
use crate::func::{Closure, Function, UserFunction};
use crate::obj::{ObjInner, Properties, UnresolvedObj};
use crate::values::{Key, Value};

/// The values one evaluation restored, by the address of their original.
///
/// Created empty when an evaluation starts and dropped when it ends, so evaluations never see
/// each other's entries. It only holds values that were unresolved: an evaluation that meets
/// none never touches the map, which then never allocates.
#[derive(Default)]
pub(crate) struct RestoreCache {
    /// Heap address of the original → (original, restored). Holding the original keeps it
    /// alive while it is cached, so its address cannot be reused by another value.
    entries: HashMap<usize, (Value, Value)>,
}

impl RestoreCache {
    /// Returns the restored form of `original`, if this evaluation restored it already.
    fn get(&self, original: &Value) -> Option<&Value> {
        let address = original.restore_addr()?;
        self.entries.get(&address).map(|(_, restored)| restored)
    }

    /// Records the restored form of `original`.
    fn insert(&mut self, original: &Value, restored: &Value) {
        if let Some(address) = original.restore_addr() {
            self.entries.insert(address, (original.clone(), restored.clone()));
        }
    }
}

impl Engine {
    /// Restores `value`: rebuilds every object of a registered type with its type's resolver,
    /// and turns every built-in stored by name back into the engine's built-in. A resolved
    /// value is returned as it is, at the cost of one flag check.
    ///
    /// Evaluation restores the values it reads on its own. Call this to pay the cost once, for
    /// a value evaluated many times, or before an evaluation that forbids allocations.
    ///
    /// # Errors
    ///
    /// - [`RegistryError::UnregisteredType`](crate::RegistryError::UnregisteredType) for an object whose type the engine does not know.
    /// - [`RegistryError::MissingBuiltin`](crate::RegistryError::MissingBuiltin) for a built-in name the engine does not know.
    /// - The resolver's own errors, such as invalid properties.
    /// - [`LimitError::ForbiddenAllocation`](crate::LimitError::ForbiddenAllocation) when the engine forbids allocations and `value` needs
    ///   restoring.
    pub fn restore_value(&mut self, value: &Value) -> Result<Value> {
        self.scoped(|engine| engine.restore_cached(value, &mut RestoreCache::default()))
    }

    /// Restores every literal of `expr`, as [`restore_value`](Self::restore_value) does, and
    /// returns the restored tree. A resolved tree is returned as a clone, without rebuilding.
    ///
    /// # Errors
    ///
    /// Those of [`restore_value`](Self::restore_value).
    pub fn restore_expr(&mut self, expr: &Expr) -> Result<Expr> {
        if expr.is_resolved() {
            return Ok(expr.clone());
        }
        self.scoped(|engine| engine.restore_expr_cached(expr, &mut RestoreCache::default()))
    }

    /// Restores the bindings of `env`, as [`restore_value`](Self::restore_value) does. Parents
    /// are kept as they are: restore them on their own.
    ///
    /// # Errors
    ///
    /// Those of [`restore_value`](Self::restore_value).
    pub fn restore_env<'a>(&mut self, env: &Env<'a>) -> Result<Env<'a>> {
        if env.is_resolved() {
            return Ok(env.clone());
        }
        self.scoped(|engine| {
            let mut cache = RestoreCache::default();
            env.restore_with(&mut |value| engine.restore_cached(value, &mut cache))
        })
    }

    /// Restores `value`, reusing what `cache` holds. The entry point of evaluation.
    pub(crate) fn restore_cached(&mut self, value: &Value, cache: &mut RestoreCache) -> Result<Value> {
        if value.is_resolved() {
            return Ok(value.clone());
        }
        if let Some(restored) = cache.get(value) {
            return Ok(restored.clone());
        }
        if !self.allow_alloc {
            return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                "Attempted to restore a deserialized value when allocations are not allowed",
            ))));
        }
        // Restoring is work done for the formula: bound it like the rest.
        self.charge_steps(1)?;
        let restored = match value {
            Value::List { list, .. } => {
                let mut items = self.try_vec(list.len())?;
                for item in list.iter() {
                    items.push(self.restore_cached(item, cache)?);
                }
                Value::list(items.into())
            }
            Value::Dict { dict, .. } => {
                let mut entries = self.try_map(dict.len())?;
                for (key, item) in dict.iter() {
                    let restored_key = self.restore_cached(&key.0, cache)?;
                    let restored_item = self.restore_cached(item, cache)?;
                    if entries.insert(Key(restored_key), restored_item).is_some() {
                        // Two keys distinct as stored became equal once rebuilt.
                        return Err(Error::Obj(ObjError::DuplicateKey { key: key.to_string() }));
                    }
                }
                Value::dict(entries.into())
            }
            Value::Func(function) => match function.as_ref() {
                Function::Deferred { namespace, name, ty } => {
                    let func = self.find_builtin(namespace, ty.as_ref(), name)?;
                    Value::Func(Arc::new(Function::Builtin { namespace: namespace.clone(), name: name.clone(), ty: ty.clone(), func }))
                }
                Function::User(closure) => {
                    Value::Func(Arc::new(Function::User(self.restore_closure(closure, cache)?)))
                }
                Function::Builtin { .. } => value.clone(),
            },
            Value::Obj(obj) => match &obj.inner {
                ObjInner::Unresolved(unresolved) => self
                    .restore_obj(unresolved, cache)
                    .with_context(|| format!("Restoring an object of type `{}`", unresolved.type_name()))?,
                ObjInner::Concrete(_) => value.clone(),
            },
            _ => value.clone(),
        };
        cache.insert(value, &restored);
        Ok(restored)
    }

    /// Rebuilds an object with its type's resolver, from its restored properties.
    fn restore_obj(&mut self, unresolved: &UnresolvedObj, cache: &mut RestoreCache) -> Result<Value> {
        let resolver = match self.registered_type(unresolved.type_path()) {
            Some(registered) => registered.resolver.clone(),
            None => return Err(Error::Registry(RegistryError::UnregisteredType(unresolved.type_path().clone()))),
        };
        let mut properties = Properties::with_capacity(unresolved.properties.len());
        for (name, property) in unresolved.properties.iter() {
            properties.insert(name.clone(), self.restore_cached(property, cache)?);
        }
        let restored = resolver(&properties, self)?;
        if !restored.is_resolved() {
            return Err(Error::Obj(ObjError::Unresolved(
                "The resolver returned a value that is still unresolved".into(),
            )));
        }
        Ok(restored)
    }

    /// Restores a closure's captures and the literals of its body.
    fn restore_closure(&mut self, closure: &Closure, cache: &mut RestoreCache) -> Result<Closure> {
        let captures = if closure.captures.values().all(Value::is_resolved) {
            closure.captures.clone()
        } else {
            let mut captures = IndexMap::with_capacity(closure.captures.len());
            for (name, captured) in closure.captures.iter() {
                captures.insert(name.clone(), self.restore_cached(captured, cache)?);
            }
            Arc::new(captures)
        };
        let definition = if closure.definition.is_resolved() {
            closure.definition.clone()
        } else {
            self.restore_function(&closure.definition, cache)?
        };
        Ok(Closure { definition, captures })
    }

    /// Restores the literals of a function body.
    fn restore_function(&mut self, function: &UserFunction, cache: &mut RestoreCache) -> Result<UserFunction> {
        let body = self.restore_expr_cached(&function.body, cache)?;
        Ok(UserFunction {
            parameters: function.parameters.clone(),
            unresolved: !body.is_resolved(),
            body: Arc::new(body),
            uses_args: function.uses_args,
        })
    }

    /// Restores `expr` if it holds an unresolved literal; otherwise shares it.
    fn restore_subexpr(&mut self, expr: &Arc<Expr>, cache: &mut RestoreCache) -> Result<Arc<Expr>> {
        if expr.is_resolved() {
            Ok(expr.clone())
        } else {
            Ok(Arc::new(self.restore_expr_cached(expr, cache)?))
        }
    }

    /// Restores an optional sub-expression, like [`restore_subexpr`](Self::restore_subexpr).
    fn restore_optional(&mut self, expr: &Option<Arc<Expr>>, cache: &mut RestoreCache) -> Result<Option<Arc<Expr>>> {
        expr.as_ref().map(|expr| self.restore_subexpr(expr, cache)).transpose()
    }

    /// Restores a comprehension clause.
    fn restore_comprehension(&mut self, comprehension: &Comprehension, cache: &mut RestoreCache) -> Result<Comprehension> {
        Ok(Comprehension {
            targets: comprehension.targets.clone(),
            iterable: self.restore_subexpr(&comprehension.iterable, cache)?,
            filter: self.restore_optional(&comprehension.filter, cache)?,
        })
    }

    /// Rebuilds `expr` with its literals restored. Resolved subtrees are shared, not rebuilt.
    pub(crate) fn restore_expr_cached(&mut self, expr: &Expr, cache: &mut RestoreCache) -> Result<Expr> {
        if !self.allow_alloc && !expr.is_resolved() {
            return Err(Error::Limit(LimitError::ForbiddenAllocation(Some(
                "Attempted to restore a deserialized formula when allocations are not allowed",
            ))));
        }
        Ok(match expr {
            Expr::Literal(value) => Expr::Literal(self.restore_cached(value, cache)?),
            Expr::Variable(_) | Expr::Path { .. } | Expr::Joker => expr.clone(),
            Expr::Function(function) if function.is_resolved() => expr.clone(),
            Expr::Function(function) => Expr::Function(self.restore_function(function, cache)?),
            Expr::Let { bindings, body } => {
                let mut restored = Vec::with_capacity(bindings.len());
                for (pattern, value) in bindings.iter() {
                    let value = if value.is_resolved() { value.clone() } else { self.restore_expr_cached(value, cache)? };
                    restored.push((pattern.clone(), value));
                }
                Expr::Let { bindings: restored.into(), body: self.restore_subexpr(body, cache)? }
            }
            Expr::List(items) => {
                let mut restored = Vec::with_capacity(items.len());
                for item in items.iter() {
                    restored.push(if item.is_resolved() { item.clone() } else { self.restore_expr_cached(item, cache)? });
                }
                Expr::List(restored.into())
            }
            Expr::Dict(entries) => {
                let mut restored = Vec::with_capacity(entries.len());
                for (key, value) in entries.iter() {
                    let key = if key.is_resolved() { key.clone() } else { self.restore_expr_cached(key, cache)? };
                    let value = if value.is_resolved() { value.clone() } else { self.restore_expr_cached(value, cache)? };
                    restored.push((key, value));
                }
                Expr::Dict(restored.into())
            }
            Expr::ListComprehension { value, comprehension } => Expr::ListComprehension {
                value: self.restore_subexpr(value, cache)?,
                comprehension: self.restore_comprehension(comprehension, cache)?,
            },
            Expr::DictComprehension { key, value, comprehension } => Expr::DictComprehension {
                key: self.restore_subexpr(key, cache)?,
                value: self.restore_subexpr(value, cache)?,
                comprehension: self.restore_comprehension(comprehension, cache)?,
            },
            Expr::Unary(operator, operand) => Expr::Unary(*operator, self.restore_subexpr(operand, cache)?),
            Expr::Binary(left, operator, right) => Expr::Binary(
                self.restore_subexpr(left, cache)?,
                *operator,
                self.restore_subexpr(right, cache)?,
            ),
            Expr::CompareChain(first, rest) => {
                let first = self.restore_subexpr(first, cache)?;
                let mut restored = Vec::with_capacity(rest.len());
                for (operator, operand) in rest.iter() {
                    let operand = if operand.is_resolved() { operand.clone() } else { self.restore_expr_cached(operand, cache)? };
                    restored.push((*operator, operand));
                }
                Expr::CompareChain(first, restored.into())
            }
            Expr::Ternary { then_expression, condition, else_expression } => Expr::Ternary {
                then_expression: self.restore_subexpr(then_expression, cache)?,
                condition: self.restore_subexpr(condition, cache)?,
                else_expression: self.restore_subexpr(else_expression, cache)?,
            },
            Expr::Call(callee, arguments) => {
                let callee = self.restore_subexpr(callee, cache)?;
                let mut restored = Vec::with_capacity(arguments.len());
                for argument in arguments.iter() {
                    restored.push(if argument.is_resolved() { argument.clone() } else { self.restore_expr_cached(argument, cache)? });
                }
                Expr::Call(callee, restored.into())
            }
            Expr::Get(object, member) => Expr::Get(self.restore_subexpr(object, cache)?, member.clone()),
            Expr::Index(object, index) => Expr::Index(
                self.restore_subexpr(object, cache)?,
                self.restore_subexpr(index, cache)?,
            ),
            Expr::Slice { object, start, end, step } => Expr::Slice {
                object: self.restore_subexpr(object, cache)?,
                start: self.restore_optional(start, cache)?,
                end: self.restore_optional(end, cache)?,
                step: self.restore_optional(step, cache)?,
            },
        })
    }
}
