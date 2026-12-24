use crate::err::{ArithmeticError, LimitError};
use std::{cmp::Ordering, collections::HashMap, sync::Arc};
use crate::Namespace;

use crate::engine::Engine;
use crate::env::Env;
use crate::err::{ArgumentCount, Error, Message, Result, ResultContext, bail, error};
use crate::func::Function;
use crate::utils::{compare_values, expect_arity, expect_arity_between, full_formula, get_path, has_path, indexof_object, indexof_str, minmax, mul_values, normalize_index, pop_values, power_values, python_round, range_values, shuffle, sum_values, try_i64_to_f64, zip_arrays};
use crate::values::{Dict, Key, List, Type, Value};
use indexmap::IndexMap;
use rand::RngExt;
use std::sync::LazyLock as Lazy;

/// Registers `func` as a global built-in called `name`.
fn build_env(env: &mut Env, name: &str, func: fn(&[Value], &mut Engine, &Env) -> Result<Value>) {
    let (key, f) = Value::func(name, func);
    env.insert(key, f).unwrap();
}
/// Registers `func` as the method `name` of the type `typ`. The built-in's own name is
/// `{typ}_{name}` (for example `list_sum`): unique, and the name it serializes under.
fn build_dict(dict: &mut IndexMap<Arc<str>, Value>, typ: &str, name: &str, func: fn(&[Value], &mut Engine, &Env) -> Result<Value>) {
    let typ = if let Some(t) = Type::from_name(typ) {
        t
    } else if typ == "null" {
        Type::Null
    } else {
        Type::Obj(Arc::from([Arc::from(typ)]))
    };
    dict.insert(name.into(), Value::Func(Function::Builtin { namespace: crate::root(), ty: Some(typ), name: name.into(), func: Arc::new(func) }.into()));
}

// ---- Namespaces ----

/// The namespaces every engine starts with besides the root, by namespace then by name:
/// `time`, the date and time functions. [`Engine::new`] copies them.
pub(crate) static GLOBAL_NAMESPACES: Lazy<HashMap<Namespace, IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    HashMap::from([(crate::namespace::from_static(&["time"]), crate::time::functions())])
});

// ---- Globals ----

/// The global functions of every formula: `dice`, `min`, `range`, `sum`, the math
/// functions, and so on. Type names such as `int` and `str` are literals, outside this
/// environment.
///
/// [`Engine::new`] uses it as its globals. [`Engine::with_globals`] replaces it, so give
/// the new environment the parent `GLOBAL_ENV` to keep the built-ins.
pub static GLOBAL_ENV: Lazy<Env<'static>> = Lazy::new(|| {
    let mut env = Env::new();

    build_env(&mut env, "dice", dice);
    build_env(&mut env, "min", min);
    build_env(&mut env, "max", max);
    build_env(&mut env, "abs", number_abs);
    build_env(&mut env, "pow", number_pow);
    build_env(&mut env, "round", number_round);
    /* for value_type in [Type::Bool, Type::Int, Type::Float, Type::Str,
        Type::List, Type::Dict, Type::Func, Type::Type] {
        env.insert(value_type.name(), Value::Type(value_type)).unwrap();
    } */
    build_env(&mut env, "zip", zip);
    build_env(&mut env, "len", len);
    build_env(&mut env, "exists", exists);
    build_env(&mut env, "fromentries", fromentries);
    build_env(&mut env, "random", random);
    build_env(&mut env, "range", range);
    build_env(&mut env, "eval", eval);
    build_env(&mut env, "error", error);
    build_env(&mut env, "sum", array_sum);
    build_env(&mut env, "mul", array_mul);
    build_env(&mut env, "indexof", indexof);
    build_env(&mut env, "enum", array_enum);
    build_env(&mut env, "flatten", array_flatten);
    build_env(&mut env, "map", array_map);
    build_env(&mut env, "filter", array_filter);
    build_env(&mut env, "drop", array_drop);
    build_env(&mut env, "cumul", array_cumul);
    build_env(&mut env, "reduce", array_reduce);
    build_env(&mut env, "apply", apply);
    build_env(&mut env, "nan", nan);
    build_env(&mut env, "inf", inf);
    build_env(&mut env, "order", order);
    build_env(&mut env, "try", fn_try);
    build_env(&mut env, "method", method);
    build_env(&mut env, "pi", pi);
    build_env(&mut env, "e", e);
    build_env(&mut env, "isclose", isclose);
    build_env(&mut env, "eps", eps);
    build_env(&mut env, "log", log);
    build_env(&mut env, "ln", ln);
    build_env(&mut env, "log2", log2);
    build_env(&mut env, "log10", log10);
    build_env(&mut env, "exp", exp);
    build_env(&mut env, "expm1", expm1);
    build_env(&mut env, "ln1p", ln1p);
    build_env(&mut env, "sin", sin);
    build_env(&mut env, "cos", cos);
    build_env(&mut env, "tan", tan);
    build_env(&mut env, "asin", asin);
    build_env(&mut env, "acos", acos);
    build_env(&mut env, "atan", atan);
    build_env(&mut env, "atan2", atan2);
    build_env(&mut env, "sec", sec);
    build_env(&mut env, "csc", csc);
    build_env(&mut env, "cot", cot);
    build_env(&mut env, "degrees", degrees);
    build_env(&mut env, "radians", radians);
    build_env(&mut env, "hypot", hypot);
    build_env(&mut env, "sqrt", sqrt);
    build_env(&mut env, "cbrt", cbrt);
    build_env(&mut env, "genlist", genlist);
    env
});

/// `dice(count, sides)`, also written `2d6`: the sum of `count` rolls of a die with
/// `sides` faces.
///
/// Up to [`DICE_EXACT_LIMIT`] dice, every die is rolled, one step each. Above it, the sum is
/// drawn in constant time from a normal approximation (see `approximate_dice_sum`).
/// Arguments are converted with [`Value::to_i64`].
///
/// # Errors
///
/// Fails for a negative count, fewer than one side, or a sum outside the integer range.
pub fn dice(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("dice", arguments, 2)?;
    let number = arguments[0].to_i64()?;
    let sides = arguments[1].to_i64()?;
    if number < 0 || sides <= 0 {
        bail!(InvalidArgument, "dice requires a nonnegative dice count and a positive number of sides")
    }
    if number > DICE_EXACT_LIMIT {
        // Constant time, so a single step whatever the number of dice.
        formula.charge_steps(1)?;
        return Ok(Value::Int(approximate_dice_sum(number, sides, formula)?));
    }
    // One step per die actually rolled.
    formula.charge_steps(number as u64)?;
    let mut total = 0_i64;
    for _ in 0..number {
        total = total
            .checked_add(formula.rng.random_range(1..=sides))
            .ok_or_else(|| error!(ArithmeticError::Overflow, "Numeric overflow while rolling dice"))?;
    }
    Ok(Value::Int(total))
}

/// Above this many dice, [`dice`] draws the sum from a normal approximation.
pub const DICE_EXACT_LIMIT: i64 = 100;

/// Samples the sum of `number` dice with `sides` sides in constant time.
///
/// By the central limit theorem the sum of many independent dice is close to a normal
/// distribution with mean `n(s+1)/2` and variance `n(s²-1)/12`. A standard normal value
/// drawn with the Box-Muller transform is scaled to that curve, rounded to the nearest
/// integer and clamped to the possible range `[n, n*s]`. Beyond about 30 dice the
/// difference from the exact distribution is negligible for game use.
fn approximate_dice_sum(number: i64, sides: i64, formula: &mut Engine) -> Result<i64> {
    let (n, s) = (number as f64, sides as f64);
    let mean = n * (s + 1.0) / 2.0;
    let deviation = (n * (s * s - 1.0) / 12.0).sqrt();
    // Box-Muller: u1 is in (0, 1] so that ln(u1) is finite.
    let u1 = 1.0 - formula.rng.random::<f64>();
    let u2 = formula.rng.random::<f64>();
    let normal = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    let total = (mean + deviation * normal).round().clamp(n, n * s);
    // i64::MAX as f64 rounds up to 2^63, which no i64 can hold.
    if !(total < i64::MAX as f64) {
        bail!(ArithmeticError::Overflow, "Numeric overflow while rolling dice");
    }
    Ok(total as i64)
}
/// `min(a, b, ...)`, or the method `x.min(y, ...)` on numbers: the smallest argument by
/// formula ordering. Arguments that cannot be compared with the current smallest are
/// skipped. For the smallest element of a list, use `list.min()`.
///
/// # Errors
///
/// Fails with no arguments.
pub fn min(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    minmax(arguments, Ordering::Less)
}
/// `max(a, b, ...)`, or the method `x.max(y, ...)` on numbers: the largest argument by
/// formula ordering. Arguments that cannot be compared with the current largest are
/// skipped. For the largest element of a list, use `list.max()`.
///
/// # Errors
///
/// Fails with no arguments.
pub fn max(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    minmax(arguments, Ordering::Greater)
}

/// `zip(list1, list2, ...)`: pairs up lists element by element, as a list of rows. Stops at
/// the shortest list. `zip([1, 2], ['a', 'b']) == [[1, 'a'], [2, 'b']]`.
///
/// # Errors
///
/// Fails with no arguments or when an argument is not a list.
pub fn zip(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    let mut args = Vec::new();
    for argument in arguments.iter() {
        match argument {
            Value::List { list: values, .. } => args.push(values.clone()),
            _ => bail!(Type, "zip requires lists as arguments"),
        }
    }
    if args.is_empty() {
        bail!(Type, "zip requires at least one list");
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `zip` when allocations are not allowed"))));
    }
    Ok(zip_arrays(&args))
}
/// `len(value)`: the number of elements of a list, entries of a dictionary, or characters
/// of a string.
///
/// # Errors
///
/// A type error for any other value.
pub fn len(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("len", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => Ok(Value::Int(values.len() as i64)),
        Value::Dict { dict: entries, .. } => Ok(Value::Int(entries.len() as i64)),
        Value::String(value) => Ok(Value::Int(value.chars().count() as i64)),
        Value::Char(_) => Ok(Value::Int(1)),
        _ => bail!(Type, "len requires a list, dictionary, string, or character"),
    }
}

/// `exists(name)`: whether a variable called `name` is visible from the caller.
///
/// # Errors
///
/// A type error when `name` is not a string.
pub fn exists(
    arguments: &[Value],
    _formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("exists", arguments, 1)?;
    match &arguments[0] {
        Value::String(name) => Ok(Value::Bool(env.get(name).is_some())),
        _ => bail!(Type, "exists requires a string"),
    }
}
/// `fromentries([[key, value], ...])`: builds a dictionary from key/value pairs, the inverse
/// of `dict.entries()`. Later pairs overwrite earlier ones with the same key.
///
/// # Errors
///
/// Fails unless the argument is a list of two-element lists.
pub fn fromentries(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("fromentries", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: entries, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `fromentries` when allocations are not allowed"))));
            }
            let mut obj = IndexMap::new();
            for entry in entries.iter() {
                match entry {
                    Value::List { list: pair, .. } if pair.len() == 2 => {
                        let key = Key(pair[0].clone());
                        obj.insert(key, pair[1].clone());
                    }
                    _ => bail!(Type, "fromentries requires a list of pairs"),
                }
            }
            Ok(Value::dict(Dict::from(obj)))
        }
        _ => bail!(Type, "fromentries requires a list"),
    }
}
/// `random()`: a float drawn uniformly from `[0.0, 1.0)` with the engine's RNG.
pub fn random(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("random", arguments, 0)?;
    Ok(Value::Float(formula.rng.random_range(0.0..1.0)))
}
/// `range(stop)`, `range(start, stop)`, `range(start, stop, step)`: the list of integers from
/// `start` (default 0) up to but excluding `stop`, every `step` (default 1, may be negative).
/// See `range_values` for the details and errors.
pub fn range(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `range` when allocations are not allowed"))));
    }
    range_values(&arguments.iter().collect::<Vec<_>>(), formula)
}
/// `eval(text)` or `eval(text, variables)`: evaluates text as a formula at run time.
///
/// A text that is entirely `${...}` is evaluated and its result returned with its own type;
/// any other text is formatted like a string with `${...}` substitutions, and the result is a
/// string. A non-string argument is returned unchanged. The optional dictionary adds
/// variables, which shadow the caller's.
///
/// # Errors
///
/// Fails when the text does not parse or evaluate, or when `variables` is not a dictionary
/// with string keys.
pub fn eval(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between("eval", arguments.len(), 1, 2)?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `eval` when allocations are not allowed"))));
    }
    let expr = &arguments[0];
    let expression = match expr {
        Value::String(s) => s.clone(),
        _ => return Ok(expr.clone()),
    };
    let local_env = if arguments.len() == 2 {
        let mut map = IndexMap::new();
        let Value::Dict { dict: obj, .. } = &arguments[1] else {
            bail!(Type, "eval requires a dictionary as its second argument")
        };
        for (key, value) in obj.iter() {
            match &key.0 {
                Value::String(s) => {
                    map.insert(s.clone(), value.clone());
                }
                _ => bail!(Type, "eval requires a dictionary with string keys"),
            }
        }
        Env::from_index_map(&map)?
    } else {
        Env::new()
    };
    let local_env = env.merged(&local_env);
    if let Some(full) = full_formula(&expression) {
        formula.evaluate(full, &local_env)
    } else {
        Ok(Value::String(formula.format(expression, &local_env)?))
    }
}
/// `error(message)`: fails on purpose with [`Error::User`] carrying the message (rendered
/// as formula source). Without a message, the text is `Error!`. Catch it with `try`.
pub fn error(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    if let Some(msg) = arguments.first() {
        if !formula.allow_alloc {
            // Formatting the value allocates. A string the formula already holds is
            // shared instead.
            return Err(match msg {
                Value::String(text) => Error::User(Message::Shared(text.clone())),
                _ => Error::User(Message::Static("error() was called with a value that cannot be shown without allocating")),
            });
        }
        formula.charge_text(msg)?;
        bail!(User, "{}", msg.display_raw());
    } else {
        bail!(User, "Error!")
    }
}
/// `indexof(container, value)`: the position of `value` in a list, of a substring in a
/// string, or the key of `value` in a dictionary; `null` when absent. See the methods
/// `list.indexof`, `str.indexof` and `dict.indexof`.
pub fn indexof(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("indexof", arguments, 2)?;
    match &arguments[0] {
        Value::List { .. } => array_indexof(arguments, formula, env),
        Value::String(haystack) => {
            let mut buffer = [0; 4];
            let Some(needle) = arguments[1].as_text(&mut buffer) else {
                bail!(Type, "indexof requires a string or a character to search for in a string")
            };
            Ok(indexof_str(haystack, needle))
        }
        Value::Dict { dict: values, .. } => Ok(indexof_object(values, &arguments[1])),
        value => bail!(Type,
            "indexof cannot search in {}: a list, string, or dictionary is required",
            value.diagnostic()
        ),
    }
}

/// `apply(f, list)`: calls `f` with the elements of `list` as its arguments.
pub fn apply(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("apply", arguments, 2)?;
    let Value::List { list: values, .. } = &arguments[1] else {
        bail!(Type, "apply requires a list as its second argument")
    };
    arguments[0].clone().call(values, formula, env)
}

/// `nan()`: a float NaN.
pub fn nan(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("nan", arguments, 0)?;
    Ok(Value::Float(f64::NAN))
}
/// `inf()`: positive infinity.
pub fn inf(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("inf", arguments, 0)?;
    Ok(Value::Float(f64::INFINITY))
}
/// `order(a, b)`: `-1`, `0` or `1` as `a` comes before, with or after `b` in the total
/// order of [`Value::total_cmp`]. Any two values can be ordered.
pub fn order(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("order", arguments, 2)?;
    let a = &arguments[0];
    let b = &arguments[1];
    Ok(Value::Int(a.total_cmp(b) as i64))
}
/// `try(f)` or `try(f, handler)`: calls `f` with no arguments and returns its result.
/// When the call fails, returns `handler(error)`, where `error` is the dictionary of
/// [`Error::to_dict`], or `null` without a handler.
///
/// # Errors
///
/// A type error when `f` or `handler` is not callable; errors from `handler` itself.
pub fn fn_try(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    if arguments.is_empty() || arguments.len() > 2 {
        return Err(Error::Arity { 
            function: "try".into(), 
            expected: crate::err::ArgumentCount::Between { min: 1, max: 2 }, 
            actual: arguments.len() 
        })
    }
    let f = &arguments[0];
    if !f.is_callable() {
        bail!(Type, "try requires a callable as its first argument");
    }
    let e = if arguments.len() == 2 {
        Some(&arguments[1])
    } else {
        None
    };

    let res = f.clone().call(&[], formula, env);
    match res {
        Ok(value) => Ok(value),
        Err(err) => {
            if let Some(e) = e {
                if !e.is_callable() {
                    bail!(Type, "try requires a callable as its second argument");
                }
                return e.clone().call(&[err.to_dict()], formula, env);
            }
            Ok(Value::Null)
        }
    }
    
}
/// `method(value, name)`: the method `name` of `value`'s type, or `null` when the type has
/// none. Reaches a method that a dictionary key of the same name shadows for
/// `value.name`.
pub fn method(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("method", arguments, 2)?;
    let obj = &arguments[0];
    let met = match &arguments[1] {
        Value::String(s) => s.clone(),
        _ => bail!(Type, "method requires a string as its second argument"),
    };
    let reg = match obj.method_registry() {
        Some(reg) => reg,
        None => return Ok(Value::Null),
    };
    match reg.get(&met) {
        Some(m) => Ok(m.clone()),
        None => Ok(Value::Null),
    }
}

/// `genlist(n, f)`: `[f(0), f(1), ..., f(n - 1)]`, like `range(n).map(f)` without
/// building the range.
///
/// # Errors
///
/// Fails when `n` is negative or not an integer, or a call to `f` fails.
pub fn genlist(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("genlist", arguments, 2)?;
    let n = match &arguments[0] {
        Value::Int(n) => *n,
        _ => bail!(Type, "genlist requires an integer as its first argument"),
    };
    if n < 0 {
        return Err(Error::InvalidArgument("genlist requires a non-negative integer as its first argument".into()));
    }
    let n = usize::try_from(n).unwrap_or(usize::MAX);
    let f = &arguments[1];

    let mut list = formula.try_vec(n)?;
    for i in 0..n {
        list.push(f.clone().call(&[Value::Int(i as i64)], formula, env)?);
    }
    Ok(Value::list(list.into()))
}

/// `sin(x)`, or `x.sin()`: the sine of `x` radians, as a float.
pub fn sin(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sin", arguments, 1)?;
    match &arguments[0] {
        Value::Int(n) => Ok(Value::Float((*n as f64).sin())),
        Value::Float(n) => Ok(Value::Float(n.sin())),
        _ => bail!(Type, "sin requires a number as its argument"),
    }
}
/// `cos(x)`, or `x.cos()`: the cosine of `x` radians, as a float.
pub fn cos(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("cos", arguments, 1)?;
    match &arguments[0] {
        Value::Int(n) => Ok(Value::Float((*n as f64).cos())),
        Value::Float(n) => Ok(Value::Float(n.cos())),
        _ => bail!(Type, "cos requires a number as its argument"),
    }
}
/// `tan(x)`, or `x.tan()`: the tangent of `x` radians, as a float.
///
/// # Errors
///
/// Fails when the result is not finite (an infinite or NaN argument).
pub fn tan(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("tan", arguments, 1)?;
    let res = match &arguments[0] {
        Value::Int(n) =>(*n as f64).tan(),
        Value::Float(n) => n.tan(),
        _ => bail!(Type, "tan requires a number as its argument"),
    };
    if !res.is_finite() {
        return Err(Error::InvalidArgument("tan argument resulted in non-finite value".into()));
    }
    Ok(Value::Float(res))
}
/// `cot(x)`, or `x.cot()`: the cotangent of `x` radians, `cos(x) / sin(x)`.
///
/// # Errors
///
/// Fails when the result is not finite, for example at `x = 0`.
pub fn cot(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("cot", arguments, 1)?;
    let res = match &arguments[0] {
        Value::Int(n) => {
            let n = *n as f64;
            n.cos() / n.sin()
        },
        Value::Float(n) => n.cos() / n.sin(),
        _ => bail!(Type, "cot requires a number as its argument"),
    };
    if !res.is_finite() {
        return Err(Error::InvalidArgument("cot argument resulted in non-finite value".into()));
    }
    Ok(Value::Float(res))
}
/// `asin(x)`, or `x.asin()`: the arcsine of `x`, in radians between `-pi/2` and `pi/2`.
///
/// # Errors
///
/// Fails when `x` is outside `[-1, 1]`.
pub fn asin(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("asin", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "asin requires a number as its argument"),
    };
    if x < -1.0 || x > 1.0 {
        return Err(Error::InvalidArgument("asin argument out of range".into()));
    }
    Ok(Value::Float(x.asin()))
}
/// `acos(x)`, or `x.acos()`: the arccosine of `x`, in radians between `0` and `pi`.
///
/// # Errors
///
/// Fails when `x` is outside `[-1, 1]`.
pub fn acos(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("acos", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "acos requires a number as its argument"),
    };
    if x < -1.0 || x > 1.0 {
        return Err(Error::InvalidArgument("acos argument out of range".into()));
    }
    Ok(Value::Float(x.acos()))
}
/// `atan(x)`, or `x.atan()`: the arctangent of `x`, in radians between `-pi/2` and `pi/2`.
pub fn atan(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("atan", arguments, 1)?;
    match &arguments[0] {
        Value::Int(n) => Ok(Value::Float((*n as f64).atan())),
        Value::Float(n) => Ok(Value::Float(n.atan())),
        _ => bail!(Type, "atan requires a number as its argument"),
    }
}
/// `atan2(y, x)`, or `y.atan2(x)`: the angle in radians of the point `(x, y)`, between
/// `-pi` and `pi`. Note the argument order: `y` comes first.
pub fn atan2(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("atan2", arguments, 2)?;
    let x = match &arguments[1] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "atan2 requires numbers as its arguments"),
    };
    let y = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "atan2 requires numbers as its arguments"),
    };
    Ok(Value::Float(y.atan2(x)))
}
/// `sec(x)`, or `x.sec()`: the secant of `x` radians, `1 / cos(x)`.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn sec(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sec", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "sec requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("sec argument must be a finite number".into()));
    }
    // error or nan when cos(x) is zero?
    Ok(Value::Float(1.0 / x.cos()))
}
/// `csc(x)`, or `x.csc()`: the cosecant of `x` radians, `1 / sin(x)`. At `x = 0` the
/// result is infinite.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn csc(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("csc", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "csc requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("csc argument must be a finite number".into()));
    }
    // error or nan when sin(x) is zero?
    Ok(Value::Float(1.0 / x.sin()))
}
/// `pi()`: the constant π. Also available as `float.pi()`.
pub fn pi(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("pi", arguments, 0)?;
    Ok(Value::Float(std::f64::consts::PI))
}
/// `e()`: Euler's number. Also available as `float.e()`.
pub fn e(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("e", arguments, 0)?;
    Ok(Value::Float(std::f64::consts::E))
}
/// `eps()`: the machine epsilon of floats, the gap between `1.0` and the next float. Also
/// available as `float.eps()`.
pub fn eps(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("eps", arguments, 0)?;
    Ok(Value::Float(f64::EPSILON))
}
/// `radians(degrees)`, or `x.radians()`: converts an angle from degrees to radians.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn radians(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("radians", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "radians requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("radians argument must be a finite number".into()));
    }
    Ok(Value::Float(x.to_radians()))
}
/// `degrees(radians)`, or `x.degrees()`: converts an angle from radians to degrees.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn degrees(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("degrees", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "degrees requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("degrees argument must be a finite number".into()));
    }
    Ok(Value::Float(x.to_degrees()))
}
/// `hypot(x, y)`, or `x.hypot(y)`: `sqrt(x² + y²)`, computed without intermediate overflow.
pub fn hypot(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("hypot", arguments, 2)?;
    let x = match &arguments[0] {
        Value::Float(f) => *f,
        Value::Int(i) => *i as f64,
        _ => bail!(Type, "hypot requires numbers as its arguments"),
    };
    let y = match &arguments[1] {
        Value::Float(f) => *f,
        Value::Int(i) => *i as f64,
        _ => bail!(Type, "hypot requires numbers as its arguments"),
    };
    Ok(Value::Float(x.hypot(y)))
}
/// `log(x, base)`, or `x.log(base)`: the logarithm of `x` in the given base.
///
/// # Errors
///
/// Fails unless both arguments are finite and positive and the base is not 1.
pub fn log(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("log", arguments, 2)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "log requires numbers as its arguments"),
    };
    let base = match &arguments[1] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "log requires numbers as its arguments"),
    };
    if !x.is_finite() || !base.is_finite() {
        return Err(Error::InvalidArgument("log arguments must be finite numbers".into()));
    }
    if x <= 0.0 || base <= 0.0 {
        return Err(Error::InvalidArgument("log arguments must be positive".into()));
    }
    if base == 1.0 {
        return Err(Error::InvalidArgument("log base must not be 1".into()));
    }
    Ok(Value::Float(x.log(base)))
}
/// `ln(x)`, or `x.ln()`: the natural logarithm of `x`.
///
/// # Errors
///
/// Fails unless `x` is finite and positive.
pub fn ln(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("ln", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "ln requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("ln argument must be a finite number".into()));
    }
    if x <= 0.0 {
        return Err(Error::InvalidArgument("ln argument must be positive".into()));
    }
    Ok(Value::Float(x.ln()))
}
/// `log2(x)`, or `x.log2()`: the base-2 logarithm of `x`.
///
/// # Errors
///
/// Fails unless `x` is finite and positive.
pub fn log2(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("log2", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "log2 requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("log2 argument must be a finite number".into()));
    }
    if x <= 0.0 {
        return Err(Error::InvalidArgument("log2 argument must be positive".into()));
    }
    Ok(Value::Float(x.log2()))
}
/// `log10(x)`, or `x.log10()`: the base-10 logarithm of `x`.
///
/// # Errors
///
/// Fails unless `x` is finite and positive.
pub fn log10(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("log10", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "log10 requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("log10 argument must be a finite number".into()));
    }
    if x <= 0.0 {
        return Err(Error::InvalidArgument("log10 argument must be positive".into()));
    }
    Ok(Value::Float(x.log10()))
}
/// `exp(x)`, or `x.exp()`: e raised to the power `x`. Large arguments give `inf`.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn exp(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("exp", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "exp requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("exp argument must be a finite number".into()));
    }
    Ok(Value::Float(x.exp()))
}
/// `expm1(x)`, or `x.expm1()`: `exp(x) - 1`, accurate even when `x` is close to zero.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn expm1(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("expm1", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "expm1 requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("expm1 argument must be a finite number".into()));
    }
    Ok(Value::Float(x.exp_m1()))
}
/// `ln1p(x)`, or `x.ln1p()`: `ln(1 + x)`, accurate even when `x` is close to zero.
///
/// # Errors
///
/// Fails unless `x` is finite and greater than `-1`.
pub fn ln1p(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("ln1p", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "ln1p requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("ln1p argument must be a finite number".into()));
    }
    if x <= -1.0 {
        return Err(Error::InvalidArgument("ln1p argument must be greater than -1".into()));
    }
    Ok(Value::Float(x.ln_1p()))
}
/// `sqrt(x)`, or `x.sqrt()`: the square root of `x`, as a float.
///
/// # Errors
///
/// Fails unless `x` is finite and non-negative.
pub fn sqrt(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sqrt", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "sqrt requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("sqrt argument must be a finite number".into()));
    }
    if x < 0.0 {
        return Err(Error::InvalidArgument("sqrt argument must be non-negative".into()));
    }
    Ok(Value::Float(x.sqrt()))
}
/// `cbrt(x)`, or `x.cbrt()`: the cube root of `x`, defined for negative numbers too.
///
/// # Errors
///
/// Fails for a non-finite argument.
pub fn cbrt(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("cbrt", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "cbrt requires a number as its argument"),
    };
    if !x.is_finite() {
        return Err(Error::InvalidArgument("cbrt argument must be a finite number".into()));
    }
    Ok(Value::Float(x.cbrt()))
}
/// `isclose(a, b, rel_tol = 1e-9, abs_tol = 0)`, or `a.isclose(b, ...)`: whether two numbers
/// are equal up to rounding errors, with the same rule as Python's `math.isclose`:
/// `|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)`. Pass `null` for a tolerance to keep
/// its default. Equal infinities are close; NaN is close to nothing.
///
/// # Errors
///
/// Fails for non-numeric arguments or a NaN tolerance.
pub fn isclose(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    if arguments.len() < 2 || arguments.len() > 4 {
        return Err(Error::Arity { function: "isclose".into(), expected: crate::err::ArgumentCount::Between { min: 2, max: 4 }, actual: arguments.len() });
    }
    let a = match &arguments[0] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "isclose requires numbers as its arguments"),
    };
    let b = match &arguments[1] {
        Value::Int(n) => *n as f64,
        Value::Float(n) => *n,
        _ => bail!(Type, "isclose requires numbers as its arguments"),
    };
    let rel_tol = if arguments.len() > 2 {
        match &arguments[2] {
            Value::Int(n) => *n as f64,
            Value::Float(n) => *n,
            Value::Null => 1e-9,
            _ => bail!(Type, "isclose requires numbers as its arguments"),
        }
    } else {
        1e-9
    };
    let abs_tol = if arguments.len() > 3 {
        match &arguments[3] {
            Value::Int(n) => *n as f64,
            Value::Float(n) => *n,
            Value::Null => 0.0,
            _ => bail!(Type, "isclose requires numbers as its arguments"),
        }
    } else {
        0.0
    };
    
    // Includes matching infinities and positive/negative zero.
    if a == b {
        return Ok(Value::Bool(true));
    }

    // Unequal infinities cannot be close.
    if a.is_infinite() || b.is_infinite() {
        return Ok(Value::Bool(false));
    }

    if a.is_nan() || b.is_nan() {
        return Ok(Value::Bool(false));
    }

    if rel_tol.is_nan() {
        bail!(InvalidArgument, "isclose requires non-NaN relative tolerance");
    }
    if abs_tol.is_nan() {
        bail!(InvalidArgument, "isclose requires non-NaN absolute tolerance");
    }

    let diff = (a - b).abs();
    Ok(Value::Bool(
        diff <= (rel_tol * a).abs()
            || diff <= (rel_tol * b).abs()
            || diff <= abs_tol
    ))
}

// ---- Bool Methods ----
pub static BOOL_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    map
});

// ---- Null Methods ----
pub static NULL_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    map
});

// ---- Func Methods ----
pub static FUNC_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    map
});

// ---- Type Methods ----
pub static TYPE_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    map
});

// ---- Array Methods ----
/// Methods of lists, called as `list.name(...)`: `sum`, `sort`, `map`, `filter`, `join`, ...
/// Each built-in receives the list as its first argument.
pub static LIST_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "list", "sum", array_sum);
    build_dict(&mut map, "list", "mul", array_mul);
    build_dict(&mut map, "list", "indexof", array_indexof);
    build_dict(&mut map, "list", "enum", array_enum);
    build_dict(&mut map, "list", "flatten", array_flatten);
    build_dict(&mut map, "list", "flat", array_flat);
    build_dict(&mut map, "list", "len", array_len);
    build_dict(&mut map, "list", "unique", array_unique);
    build_dict(&mut map, "list", "sort", array_sort);
    build_dict(&mut map, "list", "sortby", array_sort_by);
    build_dict(&mut map, "list", "minby", array_min_by);
    build_dict(&mut map, "list", "maxby", array_max_by);
    build_dict(&mut map, "list", "extremeby", array_extreme_by);
    build_dict(&mut map, "list", "groupby", array_group_by);
    build_dict(&mut map, "list", "reverse", array_reverse);
    build_dict(&mut map, "list", "take", array_take);
    build_dict(&mut map, "list", "skip", array_skip);
    build_dict(&mut map, "list", "slice", array_slice);
    build_dict(&mut map, "list", "chunks", array_chunks);
    build_dict(&mut map, "list", "windows", array_windows);
    build_dict(&mut map, "list", "all", array_all);
    build_dict(&mut map, "list", "any", array_any);
    build_dict(&mut map, "list", "join", array_join);
    build_dict(&mut map, "list", "choice", array_choice);
    build_dict(&mut map, "list", "weighted", array_weighted);
    build_dict(&mut map, "list", "shuffle", array_shuffle);
    build_dict(&mut map, "list", "coalesce", array_coalesce);
    build_dict(&mut map, "list", "tryget", array_tryget);
    build_dict(&mut map, "list", "pop", array_pop);
    build_dict(&mut map, "list", "remove", array_remove);
    build_dict(&mut map, "list", "map", array_map);
    build_dict(&mut map, "list", "filter", array_filter);
    build_dict(&mut map, "list", "drop", array_drop);
    build_dict(&mut map, "list", "cumul", array_cumul);
    build_dict(&mut map, "list", "reduce", array_reduce);
    build_dict(&mut map, "list", "apply", array_apply);
    build_dict(&mut map, "list", "find", array_find);
    build_dict(&mut map, "list", "fmt", array_fmt);
    build_dict(&mut map, "list", "max", array_max);
    build_dict(&mut map, "list", "min", array_min);
    map
});

/// `sum(list)`, or `list.sum()`: the sum of the elements. Integers stay integers (with
/// overflow checking) until a float appears; the sum of an empty list is `0`.
pub fn array_sum(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sum", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => sum_values(values),
        _ => bail!(Type, "sum requires a list"),
    }
}
/// `mul(list)`, or `list.mul()`: the product of the elements. The product of an empty list
/// is `1`.
pub fn array_mul(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("mul", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => mul_values(values),
        _ => bail!(Type, "mul requires a list"),
    }
}
/// `list.indexof(value)`: the position of the first element equal to `value` (by formula
/// `==`), or `null` when there is none.
pub fn array_indexof(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("indexof", arguments, 2)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            let target = &arguments[1];
            for (i, value) in values.iter().enumerate() {
                if value == target {
                    return Ok(Value::Int(i as i64));
                }
            }
            Ok(Value::Null)
        }
        _ => bail!(Type, "indexof requires a list as its first argument"),
    }
}
/// `enum(list)`, or `list.enum()`: the list of `[index, element]` pairs, for
/// `for i, x in list.enum()`.
pub fn array_enum(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("enum", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `enum` when allocations are not allowed"))));
            }
            let mut enumerated = Vec::new();
            for (i, value) in values.iter().enumerate() {
                enumerated.push(Value::list(List::from(vec![
                    Value::Int(i as i64),
                    value.clone(),
                ])));
            }
            Ok(Value::list(List::from(enumerated)))
        }
        _ => bail!(Type, "enum requires a list"),
    }
}
/// `flatten(list)`, or `list.flatten()`: flattens one level of nesting. Elements that are
/// lists are spliced in; other elements are kept as they are.
/// `flatten([1, [2, [3]]]) == [1, 2, [3]]`.
pub fn array_flatten(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("flatten", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `flatten` when allocations are not allowed"))));
            }
            let size = values.iter().fold(0_usize, |size, value| match value {
                Value::List { list: inner, .. } => size.saturating_add(inner.len()),
                _ => size.saturating_add(1),
            });
            let mut flattened = formula.try_vec(size)?;
            for value in values.iter() {
                match value {
                    Value::List { list: inner, .. } => {
                        flattened.extend(inner.iter().cloned());
                    }
                    _ => flattened.push(value.clone()),
                }
            }
            Ok(Value::list(List::from(flattened)))
        }
        _ => bail!(Type, "flatten requires a list"),
    }
}
/// `list.flat()`: flattens every level of nesting, in source order.
/// `[1, [2, [3]]].flat() == [1, 2, 3]`.
pub fn array_flat(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("flat", arguments, 1)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "flat requires a list");
    };
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `flat` when allocations are not allowed"))));
    }
    let mut flattened = Vec::new();
    let mut stack = vec![values.iter()];
    // Shared sublists can make the flat result far larger than the input: charge
    // every visited element, so the walk stops once the budget runs out.
    while let Some(items) = stack.last_mut() {
        match items.next() {
            Some(Value::List { list: inner, .. }) => {
                formula.charge_items::<Value>(1)?;
                stack.push(inner.iter());
            }
            Some(value) => {
                formula.grow(&mut flattened)?;
                flattened.push(value.clone());
            }
            None => {
                stack.pop();
            }
        }
    }
    Ok(Value::list(flattened.into()))
}

/// `list.len()`: the number of elements.
pub fn array_len(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("len", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => Ok(Value::Int(values.len() as i64)),
        _ => bail!(Type, "len requires a list"),
    }
}
/// `list.unique()`: the elements without duplicates, keeping the first occurrence of each.
/// Duplicates are found with formula `==`, so `1`, `1.0` and `true` count as the same value.
/// Takes time proportional to the square of the length.
pub fn array_unique(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("unique", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `unique` when allocations are not allowed"))));
            }
            let mut seen = Vec::new();
            for value in values.iter() {
                if !seen.contains(value) {
                    seen.push(value.clone());
                }
            }
            Ok(Value::list(List::from(seen)))
        }
        _ => bail!(Type, "unique requires a list"),
    }
}
/// `list.sort()`: a sorted copy of the list, by the total order of [`Value::total_cmp`],
/// so lists mixing types sort too. The sort is stable.
pub fn array_sort(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sort", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `sort` when allocations are not allowed"))));
            }
            let mut sorted = values.to_vec();
            sorted.sort_by(Value::total_cmp);
            Ok(Value::list(List::from(sorted)))
        }
        _ => bail!(Type, "sort requires a list"),
    }
}
/// Evaluates each sort key once, in list order, passing the callback the element and its
/// index.
fn keyed_values(
    name: &str,
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Vec<(Value, Value)>> {
    expect_arity(name, arguments, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "{name} requires a list");
    };
    if !arguments[1].is_callable() {
        bail!(Type, "{name} requires a key function");
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `keyed_values` when allocations are not allowed"))));
    }
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let key = arguments[1]
                .clone()
                .call(&[value.clone(), Value::Int(index as i64)], formula, env)
                .with_context(|| format!("Key for {name} at element {index}"))?;
            Ok((key, value.clone()))
        })
        .collect()
}

/// A stable merge sort that returns the first incomparable-key error.
fn sort_keyed(mut values: Vec<(Value, Value)>) -> Result<Vec<(Value, Value)>> {
    if values.len() < 2 {
        return Ok(values);
    }
    let right = values.split_off(values.len() / 2);
    let mut left = sort_keyed(values)?.into_iter().peekable();
    let mut right = sort_keyed(right)?.into_iter().peekable();
    let mut result = Vec::with_capacity(left.len() + right.len());
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        if compare_values(&a.0, &b.0)? != Ordering::Greater {
            result.push(left.next().unwrap());
        } else {
            result.push(right.next().unwrap());
        }
    }
    result.extend(left);
    result.extend(right);
    Ok(result)
}

/// `list.sortby(key)`: a copy sorted by `key(element)` (stable). The keys must be mutually
/// comparable with formula ordering.
///
/// # Errors
///
/// Fails when `key` fails or the keys cannot be compared with each other.
pub fn array_sort_by(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `sort_by` when allocations are not allowed"))));
    }
    let values = keyed_values("sortby", arguments, formula, env)?;
    for (key, _) in &values {
        compare_values(key, key)?;
    }
    let sorted = sort_keyed(values).context("Comparing sortby keys")?;
    Ok(Value::list(
        sorted.into_iter().map(|(_, value)| value).collect(),
    ))
}

/// Returns the elements with the smallest and largest key, by total order.
fn array_extreme_by_inner(
    name: &str,
    direction: Ordering,
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    let values = keyed_values(name, arguments, formula, env)?;
    let mut values = values.into_iter();
    let Some(mut best) = values.next() else {
        bail!(InvalidArgument, "{name} requires a nonempty list");
    };
    for candidate in values {
        if candidate.0.total_cmp(&best.0) == direction
        {
            best = candidate;
        }
    }
    Ok(best.1)
}

/// `list.extremeby(key)`: `[smallest, largest]`, the elements with the smallest and largest
/// `key(element)`, by total order. On ties, the first one wins.
///
/// # Errors
///
/// Fails on an empty list or when `key` fails.
pub fn array_extreme_by(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    let values = keyed_values("extremeby", arguments, formula, env)?;
    let mut values = values.into_iter();
    let Some(mut mn) = values.next() else {
        bail!(InvalidArgument, "extremeby requires a nonempty list");
    };
    let mut mx = mn.clone();
    for candidate in values {
        if candidate.0.total_cmp(&mn.0) == Ordering::Less {
            mn = candidate;
        }
        else if candidate.0.total_cmp(&mx.0) == Ordering::Greater {
            mx = candidate;
        }
    }
    Ok(Value::list(List::from(vec![mn.1, mx.1])))
}

/// `list.minby(key)`: the element with the smallest `key(element)`.
pub fn array_min_by(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    array_extreme_by_inner("minby", Ordering::Less, arguments, formula, env)
}

/// `list.maxby(key)`: the element with the largest `key(element)`.
pub fn array_max_by(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    array_extreme_by_inner  ("maxby", Ordering::Greater, arguments, formula, env)
}

/// `list.groupby(key)`: a dictionary from each distinct `key(element)` to the list of
/// elements with that key, in order of first appearance.
pub fn array_group_by(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `groupby` when allocations are not allowed"))));
    }
    let values = keyed_values("groupby", arguments, formula, env)?;
    let mut groups: IndexMap<Key, Vec<Value>> = IndexMap::new();
    for (key, value) in values {
        let key = Key(key);
        groups.entry(key).or_default().push(value);
    }
    Ok(Value::dict(Dict::from(
        groups
            .into_iter()
            .map(|(key, values)| (key, Value::list(values.into())))
            .collect::<IndexMap<_, _>>(),
    )))
}

/// `list.reverse()`: a copy of the list in reverse order.
pub fn array_reverse(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("reverse", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if !formula.allow_alloc {
                return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `reverse` when allocations are not allowed"))));
            }
            let mut reversed = values.to_vec();
            reversed.reverse();
            Ok(Value::list(List::from(reversed)))
        }
        _ => bail!(Type, "reverse requires a list"),
    }
}
/// `list.take(n)`: the first `n` elements (all of them if the list is shorter).
///
/// # Errors
///
/// Fails when `n` is negative or not an integer.
pub fn array_take(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("take", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "take requires a list as its first argument"),
    };
    let count = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "take requires an integer as its second argument"),
    };
    if count < 0 {
        bail!(InvalidArgument, "take requires a nonnegative integer as its second argument")
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `take` when allocations are not allowed"))));
    }
    Ok(Value::list(
        values.iter().take(count as usize).cloned().collect(),
    ))
}
/// `list.skip(n)`: the list without its first `n` elements (empty if it is shorter).
///
/// # Errors
///
/// Fails when `n` is negative or not an integer.
pub fn array_skip(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("skip", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "skip requires a list as its first argument"),
    };
    let count = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "skip requires an integer as its second argument"),
    };
    if count < 0 {
        bail!(InvalidArgument, "skip requires a nonnegative integer as its second argument")
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `skip` when allocations are not allowed"))));
    }
    Ok(Value::list(
        values.iter().skip(count as usize).cloned().collect(),
    ))
}
/// `list.slice(start, end)`: the elements from `start` up to but excluding `end`. A negative
/// `end` counts from the end of the list; `start` cannot be negative. Bounds past the end are
/// clamped. For Python-style slices with steps, use `list[start:end:step]`.
///
/// # Errors
///
/// Fails when `start` is negative or `end` comes before `start`.
pub fn array_slice(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("slice", arguments, 3)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "slice requires a list as its first argument"),
    };
    let start = arguments[1].to_i64()?;
    let end = arguments[2].to_i64()?;
    if start < 0 {
        bail!(InvalidArgument, "slice requires nonnegative integers as its first and second arguments")
    }
    let end = if end < 0 {
        values.len() as i64 + end
    } else {
        end
    };
    if end < start {
        bail!(InvalidArgument, "slice requires a first argument less than or equal to the second")
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `slice` when allocations are not allowed"))));
    }
    Ok(Value::list(
        values
            .iter()
            .skip(start as usize)
            .take((end - start) as usize)
            .cloned()
            .collect(),
    ))
}
/// `list.chunks(size)`: splits the list into consecutive pieces of `size` elements; the last
/// piece may be shorter. `[1, 2, 3].chunks(2) == [[1, 2], [3]]`.
///
/// # Errors
///
/// Fails unless `size` is a positive integer.
pub fn array_chunks(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("chunks", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "chunks requires a list as its first argument"),
    };
    let size = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "chunks requires an integer as its second argument"),
    };
    if size <= 0 {
        bail!(InvalidArgument, "chunks requires a positive integer as its second argument")
    }
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `chunks` when allocations are not allowed"))));
    }
    Ok(Value::list(
        values
            .chunks(size as usize)
            .map(|chunk| Value::list(List::from(chunk.to_vec())))
            .collect(),
    ))
}
/// `list.windows(size)`: every run of `size` consecutive elements, overlapping.
/// `[1, 2, 3].windows(2) == [[1, 2], [2, 3]]`. Empty when the list is shorter than `size`.
/// The result grows with length × size, which is checked against the memory limit first.
///
/// # Errors
///
/// Fails unless `size` is a positive integer.
pub fn array_windows(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("windows", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "windows requires a list as its first argument"),
    };
    let size = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "windows requires an integer as its second argument"),
    };
    if size <= 0 {
        bail!(InvalidArgument, "windows requires a positive integer as its second argument")
    }
    let size = usize::try_from(size).unwrap_or(usize::MAX);
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `windows` when allocations are not allowed"))));
    }
    // Every window copies `size` values: the result grows with len × size.
    let count = (values.len() + 1).saturating_sub(size);
    formula.charge_items::<Value>(count.saturating_mul(size.saturating_add(1)))?;
    Ok(Value::list(
        values
            .windows(size)
            .map(|window| Value::list(List::from(window.to_vec())))
            .collect(),
    ))
}
/// `list.all()` or `list.all(predicate)`: whether every element is truthy, or satisfies
/// `predicate(element, index)`. Stops at the first failure; `true` for an empty list.
pub fn array_all(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    array_quantify("all", true, arguments, formula, env)
}
/// `list.any()` or `list.any(predicate)`: whether some element is truthy, or satisfies
/// `predicate(element, index)`. Stops at the first success; `false` for an empty list.
pub fn array_any(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    array_quantify("any", false, arguments, formula, env)
}

/// Shared body of `all` (`all == true`) and `any` (`all == false`): scans until an element's
/// truth differs from `all`, then returns the opposite of `all`.
fn array_quantify(
    name: &str,
    all: bool,
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between(name, arguments.len(), 1, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "{name} requires a list");
    };
    let predicate = arguments.get(1);
    if predicate.is_some_and(|value| !value.is_callable()) {
        bail!(Type, "{name} requires a predicate function");
    }
    for (index, value) in values.iter().enumerate() {
        let truth = if let Some(predicate) = predicate {
            predicate
                .clone()
                .call(&[value.clone(), Value::Int(index as i64)], formula, env)
                .with_context(|| format!("Predicate for {name} at element {index}"))?
                .truthy()
        } else {
            value.truthy()
        }?;
        if truth != all {
            return Ok(Value::Bool(!all));
        }
    }
    Ok(Value::Bool(all))
}
/// `list.join(separator)`: the elements, separated by `separator`, as one string.
///
/// Each element is written as formula source ([`Value::repr`]), so string elements keep
/// their quotes: `['a', 'b'].join(', ')` gives the text `"a", "b"`. The result's size is
/// checked against the memory limit before it is built.
pub fn array_join(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("join", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "join requires a list as its first argument"),
    };
    let mut buffer = [0; 4];
    let Some(separator) = arguments[1].as_text(&mut buffer) else {
        bail!(Type, "join requires a string or a character as its second argument")
    };
    let mut size = separator.len().saturating_mul(values.len().saturating_sub(1));
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `join` when allocations are not allowed"))));
    }
    for value in values.iter() {
        size = size.saturating_add(formula.charge_text(value)?);
    }
    formula.charge_alloc(separator.len().saturating_mul(values.len().saturating_sub(1)))?;
    let mut joined = String::new();
    joined.try_reserve(size).map_err(|_| Error::Limit(LimitError::AllocationFailed { requested: size }))?;
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            joined.push_str(separator);
        }
        joined.push_str(&value.display_raw());
    }
    Ok(Value::String(joined.into()))
}
/// `list.choice()`: one element picked uniformly at random.
///
/// # Errors
///
/// Fails on an empty list.
pub fn array_choice(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("choice", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if values.is_empty() {
                bail!(InvalidArgument, "choice requires a nonempty list")
            }
            let index = formula.rng.random_range(0..values.len());
            Ok(values[index].clone())
        }
        _ => bail!(Type, "choice requires a list"),
    }
}
/// `[[value, weight], ...].weighted()`: one value picked at random, each with probability
/// proportional to its weight. Weights are converted to floats and may be zero.
///
/// # Errors
///
/// Fails unless the list is a non-empty list of pairs with finite, non-negative weights and a
/// positive total.
pub fn array_weighted(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("weighted", arguments, 1)?;
    match &arguments[0] {
        Value::List { list: values, .. } => {
            if values.is_empty() {
                bail!(InvalidArgument, "weighted requires a nonempty list")
            }
            let mut total_weight = 0.0;
            let mut weighted_values = Vec::new();
            for value in values.iter() {
                match value {
                    Value::List { list: pair, .. } if pair.len() == 2 => {
                        let weight = pair[1].to_f64()?;
                        if weight.is_nan() || weight.is_infinite() {
                            bail!(InvalidArgument, "weighted requires finite weights")
                        }
                        if weight < 0.0 {
                            bail!(InvalidArgument, "weighted_choice requires nonnegative weights")
                        }
                        total_weight += weight;
                        if !total_weight.is_finite() {
                            bail!(InvalidArgument, "weighted requires finite weights")
                        }
                        weighted_values.push((pair[0].clone(), weight));
                    }
                    _ => bail!(Type, "weighted_choice requires a list of pairs"),
                }
            }
            if total_weight == 0.0 {
                bail!(InvalidArgument, "weighted_choice requires a positive total weight")
            }
            let mut rng_value = formula.rng.random_range(0.0..total_weight);
            for (value, weight) in weighted_values.iter() {
                if rng_value < *weight {
                    return Ok(value.clone());
                }
                rng_value -= *weight;
            }
            unreachable!()
        }
        _ => bail!(Type, "weighted_choice requires a list"),
    }
}
/// `list.shuffle()`: a copy of the list in random order, every order equally likely.
pub fn array_shuffle(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("shuffle", arguments, 1)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "shuffle requires a list as its first argument"),
    };
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `shuffle` when allocations are not allowed"))));
    }
    let mut shuffled = values.to_vec();
    shuffle(&mut shuffled, &mut formula.rng);
    Ok(Value::list(shuffled.into()))
}
/// `list.coalesce()`: the first element that is not `null`, or `null` if there is none.
pub fn array_coalesce(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("coalesce", arguments, 1)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "coalesce requires a list as its first argument"),
    };
    for value in values.iter() {
        if value != &Value::Null {
            return Ok(value.clone());
        }
    }
    Ok(Value::Null)
}
/// `list.tryget(index)` or `list.tryget(index, default)`: the element at `index`
/// (negative counts from the end), or `default` (`null` if omitted) when the index is out
/// of range.
pub fn array_tryget(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("tryget", arguments.len(), 2, 3)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "tryget requires a list as its first argument"),
    };
    let arguments = &arguments[1..];
    let mut index = match &arguments[0] {
        Value::Int(i) => *i,
        _ => bail!(Type, "tryget requires an integer as its second argument"),
    };
    if index < 0 {
        index += values.len() as i64;
    }
    if index < 0 || index >= values.len() as i64 {
        let default = arguments.get(1).cloned().unwrap_or(Value::Null);
        Ok(default)
    } else {
        Ok(values[index as usize].clone())
    }
}
/// `list.pop()` or `list.pop(index)`: `[rest, popped]`, the list without the element at
/// `index` (the last one by default; negative counts from the end) and that element.
///
/// # Errors
///
/// Fails on an empty list or an index out of range.
pub fn array_pop(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("pop", arguments.len(), 1, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "pop requires a list as its first argument"),
    };
    let arguments = &arguments[1..];
    let index = arguments.first()
        .map(|v| match v {
            Value::Int(i) => Ok(*i),
            _ => bail!(Type, "pop requires an integer as its second argument"),
        })
        .transpose()?
        .map(|index| normalize_index(index, values.len()))
        .transpose()?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `pop` when allocations are not allowed"))));
    }
    pop_values(&values.iter().collect::<Vec<_>>(), index)
}

/// `list.remove(value)`: `[rest, value]`, where `rest` is the list without the first
/// element equal to `value`; `[list]` when `value` is absent.
pub fn array_remove(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("remove", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "remove requires a list as its first argument"),
    };
    let target = &arguments[1];
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `remove` when allocations are not allowed"))));
    }
    let mut found = false;
    let result: Vec<_> = values.iter().filter(|v| {
        if !found && *v == target {
            found = true;
            false
        } else {
            true
        }
    }).cloned().collect();
    if found {
        Ok(Value::list(vec![Value::list(result.into()), target.clone()].into()))
    } else {
        Ok(Value::list(vec![Value::list(result.into())].into()))
    }
}

/// `map(list, f)`, or `list.map(f)`: `[f(x, i) for each element x at index i]`.
pub fn array_map(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("map", arguments, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "map requires a list as its first argument")
    };
    let function = arguments[1].clone();
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `map` when allocations are not allowed"))));
    }
    let mut mapped = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        mapped.push(function.clone().call(
            &[value.clone(), Value::Int(index as i64)],
            formula,
            env,
        )?);
    }
    Ok(Value::list(mapped.into()))
}

/// `filter(list, f)`, or `list.filter(f)`: the elements `x` at index `i` for which
/// `f(x, i)` is truthy.
pub fn array_filter(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("filter", arguments, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "filter requires a list as its first argument")
    };
    let function = arguments[1].clone();
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `filter` when allocations are not allowed"))));
    }
    let mut filtered = Vec::new();
    for (index, value) in values.iter().enumerate() {
        if function
            .clone()
            .call(&[value.clone(), Value::Int(index as i64)], formula, env)?
            .truthy()?
        {
            filtered.push(value.clone());
        }
    }
    Ok(Value::list(filtered.into()))
}

/// `drop(list, count)`, or `list.drop(count)`: the list without its last `count`
/// elements; empty when `count` exceeds the length.
///
/// # Errors
///
/// Fails when `count` is negative or not an integer.
pub fn array_drop(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("drop", arguments, 2)?;
    let values = match &arguments[0] {
        Value::List { list: values, .. } => values,
        _ => bail!(Type, "drop requires a list as its first argument"),
    };
    let count = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "drop requires an integer as its second argument"),
    };
    if count < 0 {
        bail!(InvalidArgument, "drop requires a nonnegative integer as its second argument")
    }
    let rev_count = values.len() as i64 - count;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `drop` when allocations are not allowed"))));
    }
    if rev_count < 0 {
        return Ok(Value::list(Vec::new().into()));
    }
    Ok(Value::list(
        values.iter().take(rev_count as usize).cloned().collect(),
    ))
}

/// `cumul(list, f)` or `cumul(list, f, initial)`, or the method `list.cumul(...)`: every
/// intermediate accumulator of a fold. `f` receives the accumulator, the element and its
/// index.
///
/// Without `initial`, the first element is the first accumulator and the first output; an
/// empty list gives an empty list.
pub fn array_cumul(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between("cumul", arguments.len(), 2, 3)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "cumul requires a list as its first argument")
    };
    let function = arguments[1].clone();
    let (mut accumulator, start, mut output) = match arguments.get(2) {
        Some(initial) => (initial.clone(), 0, Vec::with_capacity(values.len())),
        None => {
            let Some(first) = values.first() else {
                return Ok(Value::list(Vec::new().into()));
            };
            (first.clone(), 1, vec![first.clone()])
        }
    };
    for (index, value) in values.iter().enumerate().skip(start) {
        accumulator = function.clone().call(
            &[accumulator, value.clone(), Value::Int(index as i64)],
            formula,
            env,
        )?;
        output.push(accumulator.clone());
    }
    Ok(Value::list(output.into()))
}

/// `list.reduce(f)` or `list.reduce(f, initial)`: folds the list into one value. `f`
/// receives the accumulator, the element and its index. Without `initial`, the first
/// element is the first accumulator.
///
/// # Errors
///
/// Fails on an empty list without `initial`, or when a call to `f` fails.
pub fn array_reduce(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between("reduce", arguments.len(), 2, 3)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "reduce requires a list as its first argument")
    };
    let function = arguments[1].clone();
    let (mut accumulator, start) = match arguments.get(2) {
        Some(initial) => (initial.clone(), 0),
        None => (
            values.first().cloned().ok_or_else(|| {
                error!(InvalidArgument, "reduce requires an initial value for an empty list")
            })?,
            1,
        ),
    };
    for (index, value) in values.iter().enumerate().skip(start) {
        accumulator = function.clone().call(
            &[accumulator, value.clone(), Value::Int(index as i64)],
            formula,
            env,
        )?;
    }
    Ok(accumulator)
}

/// `list.apply(f)`: calls `f` with the elements of the list as its arguments.
pub fn array_apply(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("apply", arguments, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "apply requires a list as its receiver")
    };
    arguments[1].clone().call(values, formula, env)
}

/// `list.find(f)` or `list.find(f, default)`: the first element `x` at index `i` for
/// which `f(x, i)` is truthy, or `default` (`null` if omitted).
pub fn array_find(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between("find", arguments.len(), 2, 3)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "find requires a list as its first argument")
    };
    let function = arguments[1].clone();
    for (index, value) in values.iter().enumerate() {
        if function
            .clone()
            .call(&[value.clone(), Value::Int(index as i64)], formula, env)?
            .truthy()?
        {
            return Ok(value.clone());
        }
    }
    Ok(arguments.get(2).cloned().unwrap_or(Value::Null))
}
/// `list.fmt()` or `list.fmt(variables)`: concatenates the elements as text. A function
/// is called with no arguments first; each value is written with [`Value::display_raw`].
/// The optional dictionary adds variables, which shadow the caller's, for those calls.
/// [`compile_fmt`](crate::compile_fmt) compiles format strings to this method.
///
/// # Errors
///
/// Fails when a call fails, or when `variables` is not a dictionary with string keys.
pub fn array_fmt(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity_between("fmt", arguments.len(), 1, 2)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "fmt requires a list as its first argument")
    };
    let env_dict = match arguments.get(1) {
        Some(Value::Dict { dict: d, .. }) => {
            let mut dict = IndexMap::new();
            for (k, v) in d.iter() {
                match &k.0 {
                    Value::String(key) => {
                        dict.insert(key.clone(), v.clone());
                    },
                    other => bail!(Type, "fmt requires string keys in the dictionary, got {:?}", other),
                }
            }
            Env::from_arc(Arc::new(dict))?
        },
        Some(_) => bail!(Type, "fmt requires a dictionary as its second argument"),
        None => Env::default(),
    }.with_parent(env);
    let mut formatted = formula.try_vec(values.len())?;
    for value in values.iter() {
        let formatted_value = match value {
            Value::Func(_) => {
                let value = value.clone().call(&[], formula, &env_dict)?;
                formula.charge_text(&value)?;
                value.display_raw()
            }
            _ => {
                formula.charge_text(value)?;
                value.display_raw()
            }
        };
        formatted.push(formatted_value);
    }
    let final_string = formatted
        .iter()
        .map(|s| s.as_ref())
        .collect::<Vec<_>>()
        .join("");
    Ok(Value::String(final_string.into()))
}

/// `list.max()`: the largest element by formula ordering. Incomparable elements count as
/// equal, so for lists mixing types or holding NaN the result depends on element order.
///
/// # Errors
///
/// Fails on an empty list.
pub fn array_max(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("max", arguments, 1)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "max requires a list as its first argument")
    };
    if values.is_empty() {
        bail!(InvalidArgument, "max requires a nonempty list")
    }
    let max_value = values
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal))
        .unwrap();
    Ok(max_value.clone())
}
/// `list.min()`: the smallest element by formula ordering. Incomparable elements count as
/// equal, so for lists mixing types or holding NaN the result depends on element order.
///
/// # Errors
///
/// Fails on an empty list.
pub fn array_min(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("min", arguments, 1)?;
    let Value::List { list: values, .. } = &arguments[0] else {
        bail!(Type, "min requires a list as its first argument")
    };
    if values.is_empty() {
        bail!(InvalidArgument, "min requires a nonempty list")
    }
    let min_value = values
        .iter()
        .min_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal))
        .unwrap();
    Ok(min_value.clone())
}

// ---- Object Methods ----
/// Methods of dictionaries, called as `dict.name(...)`: `keys`, `values`, `getpath`, ...
/// A key stored in the dictionary takes precedence over a method of the same name
/// for `dict.name`.
pub static DICT_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "dict", "len", object_len);
    build_dict(&mut map, "dict", "indexof", object_indexof);
    build_dict(&mut map, "dict", "keys", object_keys);
    build_dict(&mut map, "dict", "values", object_values);
    build_dict(&mut map, "dict", "entries", object_entries);
    build_dict(&mut map, "dict", "haspath", object_haspath);
    build_dict(&mut map, "dict", "getpath", object_getpath);
    build_dict(&mut map, "dict", "tryget", object_tryget);
    build_dict(&mut map, "dict", "remove", object_remove);
    build_dict(&mut map, "dict", "map", object_map);
    build_dict(&mut map, "dict", "filter", object_filter);
    map
});

/// Returns the method's receiver as a dictionary.
///
/// # Errors
///
/// A type error naming the method `name` when the receiver is not a dictionary.
fn object_argument<'a>(
    name: &str,
    arguments: &'a [Value],
) -> Result<&'a Dict> {
    match arguments.first() {
        Some(Value::Dict { dict: values, .. }) => Ok(values),
        _ => bail!(Type, "{name} requires a dictionary as its first argument"),
    }
}

/// `dict.len()`: the number of entries.
pub fn object_len(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("len", arguments, 1)?;
    Ok(Value::Int(
        object_argument("len", arguments)?.len() as i64
    ))
}

/// `dict.indexof(value)`: the key of the first entry whose value equals `value`, or `null`.
pub fn object_indexof(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("indexof", arguments, 2)?;
    Ok(indexof_object(
        object_argument("indexof", arguments)?,
        &arguments[1],
    ))
}

/// `dict.keys()`: the keys, in insertion order.
pub fn object_keys(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("keys", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `keys` when allocations are not allowed"))));
    }
    Ok(Value::list(
        object_argument("keys", arguments)?
            .keys()
            .cloned()
            .map(|k| k.0)
            .collect(),
    ))
}

/// `dict.values()`: the values, in insertion order.
pub fn object_values(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("values", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `values` when allocations are not allowed"))));
    }
    Ok(Value::list(
        object_argument("values", arguments)?
            .values()
            .cloned()
            .collect(),
    ))
}

/// `dict.entries()`: the `[key, value]` pairs, in insertion order. The inverse of
/// `fromentries`.
pub fn object_entries(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("entries", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `entries` when allocations are not allowed"))));
    }
    Ok(Value::list(
        object_argument("entries", arguments)?
            .iter()
            .map(|(key, value)| {
                Value::list(vec![key.0.clone(), value.clone()].into())
            })
            .collect(),
    ))
}

/// Splits a dotted path such as `"stats.hp"` into its segments.
///
/// # Errors
///
/// A type error when the path is not a string.
fn object_path<'a>(name: &str, value: &'a Value) -> Result<Vec<&'a str>> {
    let Value::String(path) = value else {
        bail!(Type, "{name} requires a string path")
    };
    Ok(path.split('.').collect())
}

/// `dict.haspath("a.b.0")`: whether the dotted path leads to a value. Numeric segments index
/// lists; other segments are string keys. Never fails on a missing segment.
pub fn object_haspath(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("haspath", arguments, 2)?;
    object_argument("haspath", arguments)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `haspath` when allocations are not allowed"))));
    }
    Ok(Value::Bool(has_path(
        &arguments[0],
        &object_path("haspath", &arguments[1])?,
    )))
}

/// `dict.getpath("a.b.0")` or `dict.getpath(path, default)`: the value at a dotted path.
/// Numeric segments index lists; other segments are string keys.
///
/// # Errors
///
/// Without a default, fails when a segment is missing; also fails when a segment meets a
/// value it cannot index.
pub fn object_getpath(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("getpath", arguments.len(), 2, 3)?;
    object_argument("getpath", arguments)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `getpath` when allocations are not allowed"))));
    }
    get_path(
        &arguments[0],
        &object_path("getpath", &arguments[1])?,
        arguments.get(2).cloned(),
    )
}

/// `dict.tryget(key)` or `dict.tryget(key, default)`: the value for `key`, or `default`
/// (`null` if omitted) when the key is absent.
pub fn object_tryget(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("tryget", arguments.len(), 2, 3)?;
    let values = object_argument("tryget", arguments)?;
    let key = Key(arguments[1].clone());
    Ok(values
        .get(&key)
        .cloned()
        .unwrap_or_else(|| arguments.get(2).cloned().unwrap_or(Value::Null)))
}

/// `dict.remove(key)`: a copy of the dictionary without `key` (unchanged if it was absent).
/// The remaining entries keep their order.
pub fn object_remove(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("remove", arguments, 2)?;
    let values = object_argument("remove", arguments)?;
    let key = Key(arguments[1].clone());
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `remove` when allocations are not allowed"))));
    }
    let mut result = values.clone();
    Arc::make_mut(&mut result).shift_remove(&key);
    Ok(Value::dict(result))
}

/// `dict.map(f)`: a dictionary with the same keys, each value `v` of key `k` replaced by
/// `f(v, k)`.
pub fn object_map(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("map", arguments, 2)?;
    let values = object_argument("map", arguments)?;
    let function = arguments[1].clone();
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `map` when allocations are not allowed"))));
    }
    let mut result = IndexMap::with_capacity(values.len());
    for (key, value) in values.iter() {
        result.insert(
            key.clone(),
            function.clone().call(
                &[value.clone(), key.0.clone()],
                formula,
                env,
            )?,
        );
    }
    Ok(Value::dict(result.into()))
}

/// `dict.filter(f)`: the entries for which `f(value, key)` is truthy, in order.
pub fn object_filter(
    arguments: &[Value],
    formula: &mut Engine,
    env: &Env,
) -> Result<Value> {
    expect_arity("filter", arguments, 2)?;
    let values = object_argument("filter", arguments)?;
    let function = arguments[1].clone();
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `filter` when allocations are not allowed"))));
    }
    let mut result = IndexMap::new();
    for (key, value) in values.iter() {
        if function
            .clone()
            .call(
                &[value.clone(), key.0.clone()],
                formula,
                env,
            )?
            .truthy()?
        {
            result.insert(key.clone(), value.clone());
        }
    }
    Ok(Value::dict(result.into()))
}

// ---- String Methods ----
/// Methods of strings, called as `str.name(...)`: `upper`, `split`, `replace`, `fmt`, ...
pub static STR_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "str", "len", string_len);
    build_dict(&mut map, "str", "indexof", string_indexof);
    build_dict(&mut map, "str", "lower", string_lower);
    build_dict(&mut map, "str", "upper", string_upper);
    build_dict(&mut map, "str", "trim", string_trim);
    build_dict(&mut map, "str", "replace", string_replace);
    build_dict(&mut map, "str", "split", string_split);
    build_dict(&mut map, "str", "startswith", string_startswith);
    build_dict(&mut map, "str", "endswith", string_endswith);
    build_dict(&mut map, "str", "capitalize", string_capitalize);
    build_dict(&mut map, "str", "title", string_title);
    build_dict(&mut map, "str", "slug", string_slug);
    build_dict(&mut map, "str", "zfill", string_zfill);
    build_dict(&mut map, "str", "fmt", string_fmt);
    build_dict(&mut map, "str", "slice", string_slice);
    build_dict(&mut map, "str", "isalpha", string_isalpha);
    build_dict(&mut map, "str", "isdigit", string_isdigit);
    build_dict(&mut map, "str", "isnumeric", string_isnumeric);
    build_dict(&mut map, "str", "isalnum", string_isalnum);
    build_dict(&mut map, "str", "isword", string_isword);
    build_dict(&mut map, "str", "isspace", string_isspace);
    build_dict(&mut map, "str", "isupper", string_isupper);
    build_dict(&mut map, "str", "islower", string_islower);
    build_dict(&mut map, "str", "isascii", string_isascii);
    build_dict(&mut map, "str", "ispunct", string_ispunct);
    map
});

// ---- Character Methods ----
/// Methods of characters, called as `char.name(...)`: `upper`, `lower`, and the tests
/// `isalpha`, `isdigit`, ... that strings share.
pub static CHAR_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "char", "lower", char_lower);
    build_dict(&mut map, "char", "upper", char_upper);
    build_dict(&mut map, "char", "isalpha", char_isalpha);
    build_dict(&mut map, "char", "isdigit", char_isdigit);
    build_dict(&mut map, "char", "isnumeric", char_isnumeric);
    build_dict(&mut map, "char", "isalnum", char_isalnum);
    build_dict(&mut map, "char", "isword", char_isword);
    build_dict(&mut map, "char", "isspace", char_isspace);
    build_dict(&mut map, "char", "isupper", char_isupper);
    build_dict(&mut map, "char", "islower", char_islower);
    build_dict(&mut map, "char", "isascii", char_isascii);
    build_dict(&mut map, "char", "ispunct", char_ispunct);
    map
});

/// Returns the method's receiver as a character.
///
/// # Errors
///
/// A type error naming the method `name` when the receiver is not a character.
fn char_argument(name: &str, arguments: &[Value]) -> Result<char> {
    match arguments.first() {
        Some(Value::Char(value)) => Ok(*value),
        _ => bail!(Type, "{name} requires a character as its first argument"),
    }
}

/// `char.lower()`: the character in lower case, as a string, following Unicode rules.
pub fn char_lower(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("lower", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `lower` when allocations are not allowed"))));
    }
    Ok(Value::String(char_argument("lower", arguments)?.to_lowercase().collect::<String>().into()))
}

/// `char.upper()`: the character in upper case, as a string, following Unicode rules
/// (`c'ß'.upper() == 'SS'`).
pub fn char_upper(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("upper", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `upper` when allocations are not allowed"))));
    }
    Ok(Value::String(char_argument("upper", arguments)?.to_uppercase().collect::<String>().into()))
}

/// Defines a character test as the method `char.name()` and as `str.name()`. A string passes
/// when it is not empty and every one of its characters passes.
macro_rules! char_predicate {
    ($char_fn:ident, $str_fn:ident, $name:literal, $description:literal, $test:expr) => {
        #[doc = concat!("`char.", $name, "()`: whether the character is ", $description, ".")]
        pub fn $char_fn(arguments: &[Value], _formula: &mut Engine, _env: &Env) -> Result<Value> {
            expect_arity($name, arguments, 1)?;
            Ok(Value::Bool(($test)(char_argument($name, arguments)?)))
        }

        #[doc = concat!("`str.", $name, "()`: whether the string is not empty and every character is ", $description, ".")]
        pub fn $str_fn(arguments: &[Value], _formula: &mut Engine, _env: &Env) -> Result<Value> {
            expect_arity($name, arguments, 1)?;
            let value = string_argument($name, arguments)?;
            Ok(Value::Bool(!value.is_empty() && value.chars().all($test)))
        }
    };
}

char_predicate!(char_isalpha, string_isalpha, "isalpha", "alphabetic", char::is_alphabetic);
char_predicate!(char_isdigit, string_isdigit, "isdigit", "an ASCII digit, `0` to `9`", |c: char| c.is_ascii_digit());
char_predicate!(char_isnumeric, string_isnumeric, "isnumeric", "numeric, following Unicode (`'½'` included)", char::is_numeric);
char_predicate!(char_isalnum, string_isalnum, "isalnum", "alphabetic or numeric", char::is_alphanumeric);
char_predicate!(char_isword, string_isword, "isword", "a word character: alphanumeric or `_`, as in names", crate::utils::is_word);
char_predicate!(char_isspace, string_isspace, "isspace", "whitespace", char::is_whitespace);
char_predicate!(char_isupper, string_isupper, "isupper", "upper case", char::is_uppercase);
char_predicate!(char_islower, string_islower, "islower", "lower case", char::is_lowercase);
char_predicate!(char_isascii, string_isascii, "isascii", "ASCII", |c: char| c.is_ascii());
char_predicate!(char_ispunct, string_ispunct, "ispunct", "ASCII punctuation", |c: char| c.is_ascii_punctuation());

/// Returns the method's receiver as a string.
///
/// # Errors
///
/// A type error naming the method `name` when the receiver is not a string.
fn string_argument<'a>(name: &str, arguments: &'a [Value]) -> Result<&'a Arc<str>> {
    match arguments.first() {
        Some(Value::String(value)) => Ok(value),
        _ => bail!(Type, "{name} requires a string as its first argument"),
    }
}

/// `str.len()`: the number of characters (Unicode scalar values).
pub fn string_len(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("len", arguments, 1)?;
    Ok(Value::Int(
        string_argument("len", arguments)?.chars().count() as i64,
    ))
}

/// `str.indexof(substring)`: the character position of the first occurrence, or `null`.
pub fn string_indexof(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("indexof", arguments, 2)?;
    let value = string_argument("indexof", arguments)?;
    let mut buffer = [0; 4];
    let Some(needle) = arguments[1].as_text(&mut buffer) else {
        bail!(Type, "indexof requires a string or a character argument")
    };
    Ok(indexof_str(value, needle))
}

/// `str.lower()`: the string in lower case, following Unicode rules.
pub fn string_lower(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("lower", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `lower` when allocations are not allowed"))));
    }
    Ok(Value::String(
        string_argument("lower", arguments)?.to_lowercase().into(),
    ))
}

/// `str.upper()`: the string in upper case, following Unicode rules (`'ß'.upper() == 'SS'`).
pub fn string_upper(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("upper", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `upper` when allocations are not allowed"))));
    }
    Ok(Value::String(
        string_argument("upper", arguments)?.to_uppercase().into(),
    ))
}

/// `str.trim()`: the string without leading and trailing whitespace.
pub fn string_trim(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("trim", arguments, 1)?;
    let value = string_argument("trim", arguments)?;
    let trimmed = value.trim();
    if trimmed == value.as_ref() {
        // Nothing to trim: the string is shared, not copied.
        return Ok(Value::String(value.clone()));
    }
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `trim` when allocations are not allowed"))));
    }
    Ok(Value::String(trimmed.into()))
}

/// `str.replace(from, to)`: every occurrence of `from` replaced by `to`. An empty `from`
/// matches between every character and at both ends. When the result can grow, its size is
/// checked against the memory limit first.
pub fn string_replace(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("replace", arguments, 3)?;
    let value = string_argument("replace", arguments)?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `replace` when allocations are not allowed"))));
    }
    let (mut from_buffer, mut to_buffer) = ([0; 4], [0; 4]);
    let (Some(from), Some(to)) = (arguments[1].as_text(&mut from_buffer), arguments[2].as_text(&mut to_buffer))
    else {
        bail!(Type, "replace requires two string or character arguments")
    };
    if to.len() > from.len() {
        // An empty pattern matches between every character, and once more at the end.
        let matches = if from.is_empty() {
            value.chars().count() + 1
        } else {
            value.matches(from).count()
        };
        formula.charge_alloc(
            value.len().saturating_add(matches.saturating_mul(to.len() - from.len())),
        )?;
    }
    Ok(Value::String(
        value.replace(from, to).into(),
    ))
}

/// `str.split(separator)`: the pieces between occurrences of `separator`, including empty
/// pieces. `'a,,b'.split(',') == ['a', '', 'b']`.
pub fn string_split(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("split", arguments, 2)?;
    let value = string_argument("split", arguments)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `split` when allocations are not allowed"))));
    }
    let mut buffer = [0; 4];
    let Some(separator) = arguments[1].as_text(&mut buffer) else {
        bail!(Type, "split requires a string or a character separator")
    };
    Ok(Value::list(
        value
            .split(separator)
            .map(|part| Value::String(part.into()))
            .collect(),
    ))
}

/// `str.startswith(prefix)`: whether the string starts with `prefix`.
pub fn string_startswith(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("startswith", arguments, 2)?;
    let value = string_argument("startswith", arguments)?;
    let mut buffer = [0; 4];
    let Some(prefix) = arguments[1].as_text(&mut buffer) else {
        bail!(Type, "startswith requires a string or a character prefix")
    };
    Ok(Value::Bool(value.starts_with(prefix)))
}

/// `str.endswith(suffix)`: whether the string ends with `suffix`.
pub fn string_endswith(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("endswith", arguments, 2)?;
    let value = string_argument("endswith", arguments)?;
    let mut buffer = [0; 4];
    let Some(suffix) = arguments[1].as_text(&mut buffer) else {
        bail!(Type, "endswith requires a string or a character suffix")
    };
    Ok(Value::Bool(value.ends_with(suffix)))
}

/// `str.capitalize()`: the string with its first character in upper case and the rest
/// kept as is.
pub fn string_capitalize(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("capitalize", arguments, 1)?;
    let value = string_argument("capitalize", arguments)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `capitalize` when allocations are not allowed"))));
    }
    let mut characters = value.chars();
    let result = characters.next().map_or_else(String::new, |first| {
        first.to_uppercase().collect::<String>() + characters.as_str()
    });
    Ok(Value::String(result.into()))
}

/// `str.title()`: every whitespace-separated word with its first character in upper case.
/// Runs of whitespace are collapsed into single spaces.
pub fn string_title(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("title", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `title` when allocations are not allowed"))));
    }
    let value = string_argument("title", arguments)?;
    let result = value
        .split_whitespace()
        .map(|word| {
            let mut characters = word.chars();
            characters.next().map_or_else(String::new, |first| {
                first.to_uppercase().collect::<String>() + characters.as_str()
            })
        })
        .collect::<Vec<_>>()
        .join(" ");
    Ok(Value::String(result.into()))
}

/// `str.slug()`: an identifier-friendly version of the string: lower case, with every
/// character other than an ASCII letter or digit replaced by `_`
/// (`'Fire Bolt!'.slug() == 'fire_bolt_'`). Accented letters become `_` as well.
pub fn string_slug(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("slug", arguments, 1)?;
    if !_formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `slug` when allocations are not allowed"))));
    }
    let result = string_argument("slug", arguments)?
        .to_lowercase()
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    Ok(Value::String(result.into()))
}

/// `str.zfill(width)` or `str.zfill(width, fill)`: pads the string on the left with `fill`
/// (default `'0'`) to at least `width` characters. Longer strings are unchanged.
///
/// # Errors
///
/// Fails for a negative width or a fill that is not exactly one character.
pub fn string_zfill(
    arguments: &[Value],
    formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("zfill", arguments.len(), 2, 3)?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `zfill` when allocations are not allowed"))));
    }
    let value = string_argument("zfill", arguments)?;
    let width = arguments[1].to_i64()?;
    if width < 0 {
        bail!(InvalidArgument, "zfill requires a nonnegative width")
    }
    let fill = match arguments.get(2) {
        Some(Value::String(fill)) if fill.chars().count() == 1 => {
            fill.chars().next().expect("one character")
        }
        Some(_) => bail!(InvalidArgument, "zfill requires a single-character fill string"),
        None => '0',
    };
    // Build the padding once: inserting at the front one character at a time
    // was quadratic in the width.
    let width = usize::try_from(width).unwrap_or(usize::MAX);
    let missing = width.saturating_sub(value.chars().count());
    let mut result =
        formula.try_string(value.len().saturating_add(missing.saturating_mul(fill.len_utf8())))?;
    result.extend(std::iter::repeat_n(fill, missing));
    result.push_str(value);
    Ok(Value::String(result.into()))
}

/// `text.fmt()` or `text.fmt(variables)`: expands `${...}` and `$name` substitutions in
/// the text, like [`Engine::format`]. The optional dictionary adds variables, which shadow
/// the caller's. Values are written as in [`Engine::format`]: a string bare, strings
/// inside collections quoted.
///
/// # Errors
///
/// Fails when an embedded formula fails, or when `variables` is not a dictionary with
/// string keys.
pub fn string_fmt(arguments: &[Value], formula: &mut Engine, env: &Env) -> Result<Value> {
    expect_arity_between("fmt", arguments.len(), 1, 2)?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `fmt` when allocations are not allowed"))));
    }
    let Some(Value::String(fmtstr)) = arguments.first() else {
        bail!(Type, "The first argument to fmt must be a string.");
    };
    let local_env = match arguments.get(1) {
        None => Env::new().with_parent(env),
        Some(Value::Dict { dict: obj, .. }) => {
            let mut map = IndexMap::new();
            for (k, v) in obj.iter() {
                match &k.0 {
                    Value::String(key) => {
                        map.insert(key.clone(), v.clone());
                    }
                    _ => bail!(Type, "fmt environment keys must be strings"),
                }
            }
            Env::from_index_map(&map)?.with_parent(env)
        },
        Some(_) => bail!(Type, "The environment for fmt must be a dictionary."),
    };
    let res = formula.format(fmtstr.clone(), &local_env)?;
    Ok(Value::String(res))
}

/// `str.slice(start, end)`: the characters from `start` up to but excluding `end`.
/// Negative indexes count from the end.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when an index falls outside the string or `start` comes after
/// `end`.
pub fn string_slice(arguments: &[Value], formula: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("slice", arguments, 3)?;
    if !formula.allow_alloc {
        return Err(Error::Limit(LimitError::ForbiddenAllocation(Some("Attempted to use `slice` when allocations are not allowed"))));
    }
    let value = string_argument("slice", arguments)?;
    let start = arguments[1].to_i64()?;
    let end = arguments[2].to_i64()?;
    let len = value.chars().count() as i64;
    let start = if start < 0 { len + start } else { start };
    let end = if end < 0 { len + end } else { end };
    if start < 0 || end < 0 || start > len || end > len || start > end {
        bail!(InvalidArgument, "slice indices are out of bounds");
    }
    let result: String = value.chars().skip(start as usize).take((end - start) as usize).collect();
    Ok(Value::String(result.into()))
}

// ---- Number Methods ----
/// Methods of integers, called as `n.name(...)`: `abs`, `pow`, `divmod`, the math
/// functions, ...
pub static INT_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "int", "abs", number_abs);
    build_dict(&mut map, "int", "pow", number_pow);
    build_dict(&mut map, "int", "clamp", number_clamp);
    build_dict(&mut map, "int", "round", number_round);
    build_dict(&mut map, "int", "ceil", number_ceil);
    build_dict(&mut map, "int", "floor", number_floor);
    build_dict(&mut map, "int", "sign", number_sign);
    build_dict(&mut map, "int", "lerp", number_lerp);
    build_dict(&mut map, "int", "divmod", int_divmod);
    build_dict(&mut map, "int", "tdivmod", int_tdivmod);
    build_dict(&mut map, "int", "max", max);
    build_dict(&mut map, "int", "min", min);
    build_dict(&mut map, "int", "rotr", int_rotr);
    build_dict(&mut map, "int", "rotl", int_rotl);
    build_dict(&mut map, "int", "bits", number_bits);
    build_dict(&mut map, "int", "log", log);
    build_dict(&mut map, "int", "ln", ln);
    build_dict(&mut map, "int", "exp", exp);
    build_dict(&mut map, "int", "log2", log2);
    build_dict(&mut map, "int", "log10", log10);
    build_dict(&mut map, "int", "expm1", expm1);
    build_dict(&mut map, "int", "ln1p", ln1p);
    build_dict(&mut map, "int", "sin", sin);
    build_dict(&mut map, "int", "cos", cos);
    build_dict(&mut map, "int", "tan", tan);
    build_dict(&mut map, "int", "asin", asin);
    build_dict(&mut map, "int", "acos", acos);
    build_dict(&mut map, "int", "atan", atan);
    build_dict(&mut map, "int", "atan2", atan2);
    build_dict(&mut map, "int", "sec", sec);
    build_dict(&mut map, "int", "csc", csc);
    build_dict(&mut map, "int", "cot", cot);
    build_dict(&mut map, "int", "sqrt", sqrt);
    build_dict(&mut map, "int", "cbrt", cbrt);
    build_dict(&mut map, "int", "hypot", hypot);
    build_dict(&mut map, "int", "degrees", degrees);
    build_dict(&mut map, "int", "radians", radians);
    build_dict(&mut map, "int", "isnan", number_isnan);
    build_dict(&mut map, "int", "isinf", number_isinf);
    build_dict(&mut map, "int", "isfin", number_isfin);
    build_dict(&mut map, "int", "trunc", number_trunc);
    build_dict(&mut map, "int", "fract", number_fract);
    build_dict(&mut map, "int", "isclose", isclose);
    map
});
/// Methods of floats, called as `x.name(...)`: `round`, `floor`, `isnan`, the math
/// functions, ...
pub static FLOAT_METHODS: Lazy<IndexMap<Arc<str>, Value>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "float", "round", number_round);
    build_dict(&mut map, "float",  "abs", number_abs);
    build_dict(&mut map, "float", "pow", number_pow);
    build_dict(&mut map, "float", "ceil", number_ceil);
    build_dict(&mut map, "float", "floor", number_floor);
    build_dict(&mut map, "float", "clamp", number_clamp);
    build_dict(&mut map, "float", "sign", number_sign);
    build_dict(&mut map, "float", "lerp", number_lerp);
    build_dict(&mut map, "float", "max", max);
    build_dict(&mut map, "float", "min", min);
    build_dict(&mut map, "float", "bits", number_bits);
    build_dict(&mut map, "float", "isnan", number_isnan);
    build_dict(&mut map, "float", "isinf", number_isinf);
    build_dict(&mut map, "float", "log", log);
    build_dict(&mut map, "float", "ln", ln);
    build_dict(&mut map, "float", "exp", exp);
    build_dict(&mut map, "float", "log2", log2);
    build_dict(&mut map, "float", "log10", log10);
    build_dict(&mut map, "float", "expm1", expm1);
    build_dict(&mut map, "float", "ln1p", ln1p);
    build_dict(&mut map, "float", "sqrt", sqrt);
    build_dict(&mut map, "float", "cbrt", cbrt);
    build_dict(&mut map, "float", "hypot", hypot);
    build_dict(&mut map, "float", "sin", sin);
    build_dict(&mut map, "float", "cos", cos);
    build_dict(&mut map, "float", "tan", tan);
    build_dict(&mut map, "float", "asin", asin);
    build_dict(&mut map, "float", "acos", acos);
    build_dict(&mut map, "float", "atan", atan);
    build_dict(&mut map, "float", "atan2", atan2);
    build_dict(&mut map, "float", "sec", sec);
    build_dict(&mut map, "float", "csc", csc);
    build_dict(&mut map, "float", "cot", cot);
    build_dict(&mut map, "float", "degrees", degrees);
    build_dict(&mut map, "float", "radians", radians);
    build_dict(&mut map, "float", "isfin", number_isfin);
    build_dict(&mut map, "float", "trunc", number_trunc);
    build_dict(&mut map, "float", "fract", number_fract);
    build_dict(&mut map, "float", "isclose", isclose);
    map
});

/// Returns the method's receiver as an integer (strictly: floats are refused).
fn int_argument(name: &str, arguments: &[Value]) -> Result<i64> {
    match arguments.first() {
        Some(Value::Int(value)) => Ok(*value),
        _ => bail!(Type, "{name} requires an integer as its first argument"),
    }
}

/// Returns the method's receiver as a float (strictly: integers are refused).
fn float_argument(name: &str, arguments: &[Value]) -> Result<f64> {
    match arguments.first() {
        Some(Value::Float(value)) => Ok(*value),
        _ => bail!(Type, "{name} requires a float as its first argument"),
    }
}

/// `abs(x)`, or `x.abs()`: the absolute value, keeping the type.
///
/// # Errors
///
/// Overflows for the smallest integer, whose absolute value does not fit.
pub fn number_abs(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("abs", arguments, 1)?;
    match &arguments[0] {
        Value::Int(value) => Ok(Value::Int(value.checked_abs().ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Integer absolute value overflow".into())))?)),
        Value::Float(value) => Ok(Value::Float(value.abs())),
        _ => bail!(Type, "abs requires a number as its first argument"),
    }
}
/// `x.sign()`: `-1`, `0` or `1` as an integer. For floats, `0.0` and `-0.0` give `1` and
/// `-1` (the sign bit), and NaN gives `0`.
pub fn number_sign(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("sign", arguments, 1)?;
    match &arguments[0] {
        Value::Int(value) => Ok(Value::Int(value.signum())),
        Value::Float(value) => Ok(Value::Int(value.signum() as i64)),
        _ => bail!(Type, "sign requires a number as its first argument"),
    }
}

/// `x.clamp(low, high)`: `x` limited to the range between the bounds. The bounds may be
/// given in either order. Integers stay integers; any float makes the result a float.
///
/// # Errors
///
/// Fails when a value is NaN, or an integer cannot be converted to a float exactly.
pub fn number_clamp(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("clamp", arguments, 3)?;
    match (&arguments[0], &arguments[1], &arguments[2]) {
        (Value::Int(val), Value::Int(min), Value::Int(max)) => {
            let (min, max) = (*min.min(max), *min.max(max));
            Ok(Value::Int((*val).clamp(min, max)))
        }
        (Value::Float(val), Value::Float(min), Value::Float(max)) => {
            let (min, max) = (min.min(*max), min.max(*max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float((*val).clamp(min, max)))
        }
        (Value::Float(val), Value::Int(min), Value::Int(max)) => {
            let min = try_i64_to_f64(*min)?;
            let max = try_i64_to_f64(*max)?;
            let (min, max) = (min.min(max), min.max(max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float((*val).clamp(min, max)))
        }
        (Value::Int(val), Value::Float(min), Value::Int(max)) => {
            let val = try_i64_to_f64(*val)?;
            let min = *min;
            let max = try_i64_to_f64(*max)?;
            let (min, max) = (min.min(max), min.max(max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float(val.clamp(min, max)))
        },
        (Value::Int(val), Value::Int(min), Value::Float(max)) => {
            let val = try_i64_to_f64(*val)?;
            let min = try_i64_to_f64(*min)?;
            let max = *max;
            let (min, max) = (min.min(max), min.max(max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float(val.clamp(min, max)))
        },
        (Value::Float(val), Value::Float(min), Value::Int(max)) => {
            let min = *min;
            let max = try_i64_to_f64(*max)?;
            let (min, max) = (min.min(max), min.max(max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float((*val).clamp(min, max)))
        },
        (Value::Float(val), Value::Int(min), Value::Float(max)) => {
            let min = try_i64_to_f64(*min)?;
            let max = *max;
            let (min, max) = (min.min(max), min.max(max));
            if val.is_nan() || min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float((*val).clamp(min, max)))
        },
        (Value::Int(val), Value::Float(min), Value::Float(max)) => {
            let val = try_i64_to_f64(*val)?;
            let min = *min;
            let max = *max;
            let (min, max) = (min.min(max), min.max(max));
            if min.is_nan() || max.is_nan() {
                bail!(InvalidArgument, "clamp requires non-NaN bounds and value")
            }
            Ok(Value::Float(val.clamp(min, max)))
        },
        _ => bail!(Type, "clamp requires a numbers as arguments"),
    }
}
/// `t.lerp(start, end)`: linear interpolation, `start + (end - start) * t`, as a float.
/// `t` is not clamped, so values outside `[0, 1]` extrapolate.
pub fn number_lerp(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("lerp", arguments, 3)?;
    let factor = match &arguments[0] {
        Value::Int(val) => try_i64_to_f64(*val)?,
        Value::Float(val) => *val,
        _ => bail!(Type, "lerp requires a number as the first argument"),
    };
    let start = match &arguments[1] {
        Value::Int(val) => try_i64_to_f64(*val)?,
        Value::Float(val) => *val,
        _ => bail!(Type, "lerp requires a number as the second argument"),
    };
    let end = match &arguments[2] {
        Value::Int(val) => try_i64_to_f64(*val)?,
        Value::Float(val) => *val,
        _ => bail!(Type, "lerp requires a number as the third argument"),
    };
    Ok(Value::Float(start + (end - start) * factor))
}

/// `pow(base, exponent)` or `pow(base, exponent, modulo)`, or `x.pow(...)`: `base ** exponent`,
/// optionally reduced modulo `modulo` (integers only, computed without building the full
/// power).
pub fn number_pow(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    if arguments.len() < 2 || arguments.len() > 3 {
        return Err(Error::Arity { function: "pow".into(), expected: ArgumentCount::Between { min: 2, max: 3 }, actual: arguments.len() })
    }
    let modulo = arguments.get(2);
    power_values(&arguments[0], &arguments[1], modulo)
}

/// `n.divmod(divisor)`: `[quotient, remainder]` of floor division, as in Python: the
/// quotient is rounded down and the remainder has the sign of the divisor, so
/// `(-7).divmod(2) == [-4, 1]`. See `tdivmod` for the truncating version.
///
/// # Errors
///
/// Fails for a zero divisor, or `i64::MIN` divided by `-1`.
pub fn int_divmod(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("divmod", arguments, 2)?;
    let value = int_argument("divmod", arguments)?;
    let divisor = arguments[1].to_i64()?;
    if divisor == 0 {
        bail!(ArithmeticError::DivisionByZero, "divmod cannot divide by zero")
    }
    let mut quo = value.checked_div(divisor).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow in integer divmod operation".into())))?;
    let mut rem = value.checked_rem(divisor).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow in integer divmod operation".into())))?;
    if rem != 0 && (value < 0) != (divisor < 0) {
        quo -= 1;
        rem += divisor;
    }
    Ok(Value::list(
        vec![
            Value::Int(quo),
            Value::Int(rem),
        ]
        .into(),
    ))
}
/// `n.tdivmod(divisor)`: `[quotient, remainder]` of truncating division: the quotient is
/// rounded towards zero and the remainder has the sign of `n`, so
/// `(-7).tdivmod(2) == [-3, -1]`. See `divmod` for floor division.
///
/// # Errors
///
/// Fails for a zero divisor, or `i64::MIN` divided by `-1`.
pub fn int_tdivmod(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("tdivmod", arguments, 2)?;
    let value = int_argument("tdivmod", arguments)?;
    let divisor = arguments[1].to_i64()?;
    if divisor == 0 {
        bail!(ArithmeticError::DivisionByZero, "tdivmod cannot divide by zero")
    }
    let quo = value.checked_div(divisor).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow in integer tdivmod operation".into())))?;
    let rem = value.checked_rem(divisor).ok_or_else(|| Error::Arithmetic(ArithmeticError::Overflow("Overflow in integer tdivmod operation".into())))?;
    Ok(Value::list(
        vec![
            Value::Int(quo),
            Value::Int(rem),
        ]
        .into(),
    ))
}
/// `n.rotr(shift)`: rotates the 64 bits of `n` right by `shift` places (bits leaving on the
/// right come back on the left).
///
/// # Errors
///
/// Fails for a negative shift.
pub fn int_rotr(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("rotr", arguments, 2)?;
    let value = int_argument("rotr", arguments)?;
    let shift = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "rotr requires an integer shift count"),
    };
    if shift < 0 {
        bail!(InvalidArgument, "rotr requires a nonnegative shift count")
    }
    let result = value.rotate_right(shift as u32);
    Ok(Value::Int(result))
}
/// `n.rotl(shift)`: rotates the 64 bits of `n` left by `shift` places.
///
/// # Errors
///
/// Fails for a negative shift.
pub fn int_rotl(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("rotl", arguments, 2)?;
    let value = int_argument("rotl", arguments)?;
    let shift = match &arguments[1] {
        Value::Int(i) => *i,
        _ => bail!(Type, "rotl requires an integer shift count"),
    };
    if shift < 0 {
        bail!(InvalidArgument, "rotl requires a nonnegative shift count")
    }
    let result = value.rotate_left(shift as u32);
    Ok(Value::Int(result))
}

/// `round(x)`, `round(x, digits)`, or `x.round(...)`: rounds to `digits` decimal places
/// (default 0), with ties to even like Python (`round(2.5) == 2`).
///
/// With `digits <= 0` the result is an integer; with positive `digits` it is a float. An
/// integer argument is returned unchanged but converted to a float.
///
/// # Errors
///
/// Fails for non-numeric values and for a number of digits so large that the scaling factor
/// overflows.
pub fn number_round(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity_between("round", arguments.len(), 1, 2)?;
    let value = match &arguments[0] {
        Value::Int(i) => return Ok(Value::Int(*i)),
        Value::Float(f) => *f,
        _ => bail!(Type, "round requires a numeric value"),
    };
    let digits = arguments
        .get(1)
        .map(Value::to_i64)
        .transpose()?
        .unwrap_or(0);
    let rounded = python_round(value, digits)?;
    if digits <= 0 {
        Ok(Value::Int(rounded as i64))
    } else {
        Ok(Value::Float(rounded))
    }
}
/// `x.ceil()`: the smallest integer not less than `x`, as an integer. Integers are returned
/// unchanged. Floats outside the integer range saturate, and NaN gives `0`.
pub fn number_ceil(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("ceil", arguments, 1)?;
    if let Value::Int(i) = &arguments[0] {
        return Ok(Value::Int(*i));
    }
    Ok(Value::Int(
        float_argument("ceil", arguments)?.ceil() as i64
    ))
}
/// `x.floor()`: the largest integer not greater than `x`, as an integer. Integers are
/// returned unchanged. Floats outside the integer range saturate, and NaN gives `0`.
pub fn number_floor(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("floor", arguments, 1)?;
    if let Value::Int(i) = &arguments[0] {
        return Ok(Value::Int(*i));
    }
    Ok(Value::Int(
        float_argument("floor", arguments)?.floor() as i64
    ))
}
/// `x.bits()`: the raw IEEE-754 bit pattern of a float, as an integer. Integers are returned
/// unchanged.
pub fn number_bits(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("bits", arguments, 1)?;
    if let Value::Int(i) = &arguments[0] {
        return Ok(Value::Int(*i));
    }
    let value = float_argument("bits", arguments)?;
    Ok(Value::Int(value.to_bits() as i64))
}
/// `x.isnan()`: whether `x` is NaN. Always `false` for integers.
pub fn number_isnan(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("isnan", arguments, 1)?;
    let x = match arguments[0] {
        Value::Float(f) => f,
        Value::Int(_) => return Ok(Value::Bool(false)),
        _ => return Err(Error::InvalidArgument("isnan requires a number argument".into())),
    };
    Ok(Value::Bool(x.is_nan()))
}
/// `x.isinf()`: whether `x` is `inf` or `-inf`. Always `false` for integers.
pub fn number_isinf(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("isinf", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Float(f) => *f,
        Value::Int(_) => return Ok(Value::Bool(false)),
        _ => return Err(Error::InvalidArgument("isinf requires a number argument".into())),
    };
    Ok(Value::Bool(x.is_infinite()))
}
/// `x.isfin()`: whether `x` is neither infinite nor NaN. Always `true` for integers.
pub fn number_isfin(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("isfin", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Float(f) => *f,
        Value::Int(_) => return Ok(Value::Bool(true)),
        _ => return Err(Error::InvalidArgument("isfin requires a number argument".into())),
    };
    Ok(Value::Bool(x.is_finite()))
}
/// `x.trunc()`: `x` rounded towards zero. Floats stay floats; integers are unchanged.
pub fn number_trunc(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("trunc", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Float(f) => *f,
        Value::Int(i) => return Ok(Value::Int(*i)),
        _ => return Err(Error::InvalidArgument("trunc requires a number argument".into())),
    };
    Ok(Value::Float(x.trunc()))
}
/// `x.fract()`: the fractional part of `x`, with the sign of `x` (`-1.25` gives `-0.25`).
/// `0.0` for integers.
pub fn number_fract(
    arguments: &[Value],
    _formula: &mut Engine,
    _env: &Env,
) -> Result<Value> {
    expect_arity("fract", arguments, 1)?;
    let x = match &arguments[0] {
        Value::Float(f) => *f,
        Value::Int(_) => return Ok(Value::Float(0.0)),
        _ => return Err(Error::InvalidArgument("fract requires a number argument".into())),
    };
    Ok(Value::Float(x.fract()))
}

// ---- Type Methods ----
/// Methods of the `int` type value: `int.min()` and `int.max()`, the integer bounds.
pub static T_INT_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "int", "min", t_int_min);
    build_dict(&mut map, "int", "max", t_int_max);
    Arc::new(map)
});
/// Methods of the `float` type value: the constants `float.pi()`, `float.e()`,
/// `float.eps()`, `float.inf()`, `float.nan()`, `float.min()` and `float.max()`.
pub static T_FLOAT_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "float", "pi", t_float_pi);
    build_dict(&mut map, "float", "e", t_float_e);
    build_dict(&mut map, "float", "eps", t_float_eps);
    build_dict(&mut map, "float", "inf", t_float_inf);
    build_dict(&mut map, "float", "nan", t_float_nan);
    build_dict(&mut map, "float", "min", t_float_min);
    build_dict(&mut map, "float", "max", t_float_max);
    Arc::new(map)
});
/// Methods of the `str` type value. Empty.
pub static T_STR_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the `char` type value. Empty.
pub static T_CHAR_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the `bool` type value. Empty.
pub static T_BOOL_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the `list` type value: `list.gen(n, f)`.
pub static T_LIST_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    build_dict(&mut map, "list", "gen", t_list_gen);
    Arc::new(map)
});
/// Methods of the `dict` type value. Empty.
pub static T_DICT_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the null type. Empty.
pub static T_NULL_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the `type` type value. Empty.
pub static T_TYPE_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods of the `func` type value. Empty.
pub static T_FUNC_METHODS: Lazy<Arc<IndexMap<Arc<str>, Value>>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut map = IndexMap::new();
    Arc::new(map)
});
/// Methods called on a type value (`float.pi()`, `list.gen(...)`), by type. The type
/// value itself is passed as the first argument.
pub static T_METHODS: Lazy<IndexMap<Type, Arc<IndexMap<Arc<str>, Value>>>> = Lazy::new(|| {
    let mut map = IndexMap::new();
    map.insert(Type::Int, Arc::clone(&T_INT_METHODS));
    map.insert(Type::Float, Arc::clone(&T_FLOAT_METHODS));
    map.insert(Type::Str, Arc::clone(&T_STR_METHODS));
    map.insert(Type::Char, Arc::clone(&T_CHAR_METHODS));
    map.insert(Type::Bool, Arc::clone(&T_BOOL_METHODS));
    map.insert(Type::List, Arc::clone(&T_LIST_METHODS));
    map.insert(Type::Dict, Arc::clone(&T_DICT_METHODS));
    map.insert(Type::Null, Arc::clone(&T_NULL_METHODS));
    map.insert(Type::Type, Arc::clone(&T_TYPE_METHODS));
    map.insert(Type::Func, Arc::clone(&T_FUNC_METHODS));
    map
});

/// `float.pi()`: the constant π.
pub fn t_float_pi(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("pi", arguments, 1)?;
    Ok(Value::Float(std::f64::consts::PI))
}
/// `float.e()`: Euler's number.
pub fn t_float_e(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("e", arguments, 1)?;
    Ok(Value::Float(std::f64::consts::E))
}
/// `float.eps()`: the machine epsilon of floats.
pub fn t_float_eps(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("eps", arguments, 1)?;
    Ok(Value::Float(f64::EPSILON))
}
/// `float.inf()`: positive infinity.
pub fn t_float_inf(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("inf", arguments, 1)?;
    Ok(Value::Float(f64::INFINITY))
}
/// `float.nan()`: a NaN value.
pub fn t_float_nan(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("nan", arguments, 1)?;
    Ok(Value::Float(f64::NAN))
}
/// `float.min()`: the most negative finite float, `-float.max()`.
pub fn t_float_min(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("min", arguments, 1)?;
    Ok(Value::Float(f64::MIN))
}
/// `float.max()`: the largest finite float.
pub fn t_float_max(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("max", arguments, 1)?;
    Ok(Value::Float(f64::MAX))
}
/// `int.min()`: the smallest integer, `-2**63`.
pub fn t_int_min(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("min", arguments, 1)?;
    Ok(Value::Int(i64::MIN))
}
/// `int.max()`: the largest integer, `2**63 - 1`.
pub fn t_int_max(arguments: &[Value], _engine: &mut Engine, _env: &Env) -> Result<Value> {
    expect_arity("max", arguments, 1)?;
    Ok(Value::Int(i64::MAX))
}

/// `list.gen(n, f)`: `[f(0), f(1), ..., f(n - 1)]`, like the global `genlist(n, f)`.
///
/// # Errors
///
/// Fails when `n` is negative or not an integer, `f` is not a function, or a call to `f` fails.
pub fn t_list_gen(arguments: &[Value], engine: &mut Engine, env: &Env) -> Result<Value> {
    // Same body as the global `genlist`, which reserves the list through the engine so
    // a huge `n` fails with `AllocationLimit` / `AllocationFailed` instead of aborting
    // the process (`Vec::with_capacity` aborts when the allocation is refused).
    genlist(&arguments[1..], engine, env)
}

